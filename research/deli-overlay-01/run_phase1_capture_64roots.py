#!/usr/bin/env python3
"""Phase 1: Sequential Q0 (24v) -> Q2 (44v) 64-Root DeliHookBus Capture on Spare XDNA2 NPU.

Captures per-visit projection/component contributions (`mixer_out`, `mlp_out`) and residuals
(`resid_post`, `final_norm`), exact shared physical-block SVD component usage projections,
and per-visit logit-lens candidate trajectories across ALL 64 pilot roots (32 Sudoku + 32 Stagecraft):
  - 128 Stagecraft plays (32 roots x 4-play BLC-21 quads)
  - 128 Sudoku intermediate step plays (32 roots x 4-play peer-elimination quads)
  -  96 Sudoku 9x9 grid plays (32 roots x 3-play clean/flip/ctrl triplets)
  = 352 total plays executed sequentially under Q0 first, then Q2, using the EXACT SAME Q4 weights
    derived bit-exact from Qwen/Qwen3.5-0.8B@2fc06364 (BF16 SHA-256 04b1c301...).

Strict host safety guarantees:
  - 0 MiB discrete GPU VRAM (`CUDA_VISIBLE_DEVICES=""`)
  - >= 4.0 GB free host RAM checked before load and every chunk
  - Yields politely to any active external NPU process (e.g., scale05_final_npu) before opening XDNA2
  - Atomic checkpointing per chunk so capture is 100% resumable without losing progress
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deli_overlay.instrumented_runner import (
    Q0_PHYSICAL_ORDER,
    Q2_PHYSICAL_ORDER,
    create_instrumented_q4_runner,
    ensure_npu_deli_importable,
    extract_physical_block_svd_bases,
    verify_bf16_model_dir,
    verify_q4_model_dir,
)
from deli_overlay.resources import (
    assert_ram_headroom,
    enforce_zero_gpu_env,
    snapshot_host_resources,
    wait_for_spare_npu,
)


def _compute_logit_lens_for_play(
    cap: dict[str, Any],
    fn_w1: np.ndarray,
    w_cand: np.ndarray,
    rms_eps: float,
) -> dict[str, np.ndarray]:
    """Compute exact per-visit logit-lens scores on candidate tokens (`[V, C]`).

    Uses exact zero-centered final RMSNorm for `resid_post` and linearized final-RMSNorm scaling
    for additive contributions `mixer_out` and `mlp_out` (so exact attribution decomposition
    matches `resid_post = resid_pre + mixer_out + mlp_out` in final-norm coordinates!).
    """
    rp = cap["resid_post"].astype(np.float64)    # [V, H]
    rm = cap["resid_mid"].astype(np.float64)     # [V, H]
    rpre = cap["resid_pre"].astype(np.float64)   # [V, H]
    mix = cap["mixer_out"].astype(np.float64)    # [V, H]
    mlp = cap["mlp_out"].astype(np.float64)      # [V, H]

    fn64 = fn_w1.astype(np.float64)[None, :]
    wc64 = w_cand.astype(np.float64)  # [C, H]

    def _norm(x: np.ndarray) -> np.ndarray:
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + rms_eps)
        return (x / rms) * fn64

    ll_pre = _norm(rpre) @ wc64.T
    ll_mid = _norm(rm) @ wc64.T
    ll_post = _norm(rp) @ wc64.T
    # Exact additive contribution to normalized logit lens across each sub-block:
    ll_delta_mix = ll_mid - ll_pre
    ll_delta_mlp = ll_post - ll_mid
    # Also unnormalized direct readout projection using the visit's post-norm scale (linearized attribution)
    rms_post = np.sqrt(np.mean(rp * rp, axis=-1, keepdims=True) + rms_eps)
    ll_lin_mix = ((mix / rms_post) * fn64) @ wc64.T
    ll_lin_mlp = ((mlp / rms_post) * fn64) @ wc64.T
    return {
        "resid_post": ll_post.astype(np.float32),
        "delta_mixer": ll_delta_mix.astype(np.float32),
        "delta_mlp": ll_delta_mlp.astype(np.float32),
        "lin_mixer": ll_lin_mix.astype(np.float32),
        "lin_mlp": ll_lin_mlp.astype(np.float32),
    }


def _evaluate_cand_logits(cand_logits: np.ndarray, cand_labels: list[str], gold_label: str) -> dict[str, Any]:
    gold_idx = cand_labels.index(gold_label)
    pred_idx = int(np.argmax(cand_logits))
    pred_label = cand_labels[pred_idx]
    other = [float(cand_logits[i]) for i in range(len(cand_labels)) if i != gold_idx]
    gold_margin = float(cand_logits[gold_idx] - max(other))
    signed_margin = float(cand_logits[0] - cand_logits[1]) if cand_labels == ["True", "False"] else gold_margin
    z = cand_logits - np.max(cand_logits)
    probs = np.exp(z) / np.sum(np.exp(z))
    return {
        "cand_logits": [round(float(x), 6) for x in cand_logits],
        "gold_label": gold_label,
        "pred_label": pred_label,
        "correct": bool(pred_label == gold_label),
        "gold_margin": round(gold_margin, 6),
        "signed_margin": round(signed_margin, 6),
        "gold_prob": round(float(probs[gold_idx]), 6),
    }


def ensure_svd_bases(bf16_dir: Path, cache_dir: Path, rank: int = 32) -> dict[str, np.ndarray]:
    svd_path = cache_dir / f"physical_block_svd_r{rank}.npz"
    if svd_path.is_file():
        data = np.load(svd_path)
        return {k: data[k] for k in ("U_mlp", "S_mlp", "U_mix", "S_mix")}
    print(f"[phase1] Extracting shared physical-block SVD parameter bases (rank={rank}) from BF16 04b1c301...", flush=True)
    t0 = time.perf_counter()
    bases = extract_physical_block_svd_bases(bf16_dir, rank=rank)
    np.savez_compressed(svd_path, **bases)
    print(f"[phase1] Saved shared physical-block SVD bases in {time.perf_counter() - t0:.1f}s -> {svd_path.name}", flush=True)
    return bases


def capture_arm(
    arm: str,
    plays: list[dict[str, Any]],
    tok,
    q4_dir: Path,
    svd_bases: dict[str, np.ndarray],
    cache_dir: Path,
    *,
    use_npu: bool = True,
    min_free_ram_gb: float = 4.0,
    yield_poll_s: float = 15.0,
) -> dict[str, Any]:
    """Run one arm ('Q0' or 'Q2') across all 352 plays with atomic chunk checkpointing & spare-NPU yield."""
    arm = arm.upper()
    V = 24 if arm == "Q0" else 44
    order = Q0_PHYSICAL_ORDER if arm == "Q0" else Q2_PHYSICAL_ORDER
    rank = int(svd_bases["U_mlp"].shape[2])
    U_mix = svd_bases["U_mix"]  # [24, 1024, R]
    U_mlp = svd_bases["U_mlp"]  # [24, 1024, R]

    out_npz = cache_dir / f"phase1_{arm.lower()}_bank.npz"
    out_json = cache_dir / f"phase1_{arm.lower()}_records.json"
    ckpt_npz = cache_dir / f"phase1_{arm.lower()}_ckpt.npz"
    ckpt_json = cache_dir / f"phase1_{arm.lower()}_ckpt.json"

    if out_npz.is_file() and out_json.is_file():
        print(f"[phase1 {arm}] Already completed -> {out_json.name}", flush=True)
        return json.loads(out_json.read_text(encoding="utf-8"))

    N = len(plays)
    H = 1024
    # Max candidate count across families is 9 (Sudoku digits 1..9); store padded [N, V, 9]
    C_MAX = 9

    if ckpt_npz.is_file() and ckpt_json.is_file():
        ck = np.load(ckpt_npz)
        mixer_out_arr = ck["mixer_out_f16"].copy()
        mlp_out_arr = ck["mlp_out_f16"].copy()
        resid_post_arr = ck["resid_post_f16"].copy()
        final_norm_arr = ck["final_norm_f16"].copy()
        mix_svd_arr = ck["mix_svd_f32"].copy()
        mlp_svd_arr = ck["mlp_svd_f32"].copy()
        ll_resid_arr = ck["ll_resid_f32"].copy()
        ll_dmix_arr = ck["ll_dmix_f32"].copy()
        ll_dmlp_arr = ck["ll_dmlp_f32"].copy()
        ll_lmix_arr = ck["ll_lmix_f32"].copy()
        ll_lmlp_arr = ck["ll_lmlp_f32"].copy()
        done_meta = json.loads(ckpt_json.read_text(encoding="utf-8"))
        records: dict[str, dict[str, Any]] = done_meta["records"]
        start_idx = int(done_meta["next_idx"])
        print(f"[phase1 {arm}] Resuming from play {start_idx}/{N}", flush=True)
    else:
        mixer_out_arr = np.zeros((N, V, H), dtype=np.float16)
        mlp_out_arr = np.zeros((N, V, H), dtype=np.float16)
        resid_post_arr = np.zeros((N, V, H), dtype=np.float16)
        final_norm_arr = np.zeros((N, H), dtype=np.float16)
        mix_svd_arr = np.zeros((N, V, rank), dtype=np.float32)
        mlp_svd_arr = np.zeros((N, V, rank), dtype=np.float32)
        ll_resid_arr = np.zeros((N, V, C_MAX), dtype=np.float32)
        ll_dmix_arr = np.zeros((N, V, C_MAX), dtype=np.float32)
        ll_dmlp_arr = np.zeros((N, V, C_MAX), dtype=np.float32)
        ll_lmix_arr = np.zeros((N, V, C_MAX), dtype=np.float32)
        ll_lmlp_arr = np.zeros((N, V, C_MAX), dtype=np.float32)
        records = {}
        start_idx = 0

    # Wait politely for spare NPU + RAM headroom before opening XDNA2 backend
    if use_npu:
        snap = wait_for_spare_npu(min_free_ram_gb=min_free_ram_gb, poll_interval_s=yield_poll_s)
        print(f"[phase1 {arm}] Spare NPU acquired! RAM avail={snap.ram_available_gb:.2f}GB", flush=True)
        ensure_npu_deli_importable()
        from npu_deli.xdna2_backend import Xdna2DeliBackend
        npu_backend = Xdna2DeliBackend()
    else:
        assert_ram_headroom(min_free_ram_gb, f"phase1_{arm}_cpu_start")
        npu_backend = None

    runner = None
    t_start = time.perf_counter()
    total_tokens = 0
    try:
        runner = create_instrumented_q4_runner(
            q4_dir, arm=arm, use_npu=use_npu, backend=npu_backend, fast_mode=True
        )
        # Precompute logit-lens rows for both candidate sets: ("True", "False") and ("1".."9")
        tf_ids = [tok.encode("True", add_special_tokens=False)[0], tok.encode("False", add_special_tokens=False)[0]]
        dig_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(1, 10)]
        fn_w1, w_tf = runner.project_logit_lens_rows(tf_ids)
        _, w_dig = runner.project_logit_lens_rows(dig_ids)

        for idx in range(start_idx, N):
            # Yield politely every 16 plays if an external NPU process appeared or RAM tightened
            if idx > start_idx and (idx % 16 == 0):
                snap = snapshot_host_resources(min_free_ram_gb=min_free_ram_gb)
                if (use_npu and not snap.npu_idle) or (not snap.ram_ok):
                    print(f"[phase1 {arm}] Yielding at play {idx}/{N} (npu_idle={snap.npu_idle}, ram={snap.ram_available_gb:.2f}GB)...", flush=True)
                    # Save checkpoint and release NPU cleanly before waiting
                    _save_ckpt(
                        ckpt_npz, ckpt_json, idx, records,
                        mixer_out_arr, mlp_out_arr, resid_post_arr, final_norm_arr,
                        mix_svd_arr, mlp_svd_arr, ll_resid_arr, ll_dmix_arr, ll_dmlp_arr, ll_lmix_arr, ll_lmlp_arr,
                    )
                    runner.close()
                    if npu_backend is not None:
                        npu_backend.close()
                    del runner
                    gc.collect()
                    wait_for_spare_npu(min_free_ram_gb=min_free_ram_gb, poll_interval_s=yield_poll_s)
                    if use_npu:
                        from npu_deli.xdna2_backend import Xdna2DeliBackend
                        npu_backend = Xdna2DeliBackend()
                    runner = create_instrumented_q4_runner(
                        q4_dir, arm=arm, use_npu=use_npu, backend=npu_backend, fast_mode=True
                    )

            pl = plays[idx]
            ids = tok.encode(pl["prompt"], add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long)
            total_tokens += len(ids)

            is_binary = pl["candidate_labels"] == ["True", "False"]
            cand_ids = tf_ids if is_binary else dig_ids
            w_cand = w_tf if is_binary else w_dig
            C = len(cand_ids)

            # Use exact candidate logits (fast, zero 248k lm_head matmul waste while exact via tied embed_q8_0!)
            # Wait: for bit-exact parity with Q4 lm_head on the candidate tokens, let's check:
            # In Qwen35GimmeNPURunner, lm_head uses Q4_1 weights (tied to embed_tokens) whereas embed uses Q8_0.
            # Using full_vocab_logits=True runs the EXACT NPU lm_head kernel (~4 ms on NPU for 1 token!)
            # so there is ZERO Q8_0 vs Q4_1 lm_head discrepancy!
            logits, cap = runner.forward_last_logits_and_capture(
                inp,
                use_npu=use_npu,
                capture_last_token=True,
                capture_glu_hidden=False,
                full_vocab_logits=True,
            )
            lg_np = logits.numpy()
            cand_logits = np.array([float(lg_np[tid]) for tid in cand_ids], dtype=np.float64)
            ev = _evaluate_cand_logits(cand_logits, pl["candidate_labels"], pl["gold_label"])
            ev["top1_vocab_id"] = int(np.argmax(lg_np))
            ev["root_id"] = pl["root_id"]
            ev["task_family"] = pl["task_family"]
            ev["stratum"] = pl["stratum"]
            ev["variant"] = pl["variant"]
            ev["is_rewrite"] = bool(pl["is_rewrite"])
            ev["is_constraint_flip"] = bool(pl["is_constraint_flip"])
            ev["twin_play_id"] = pl["twin_play_id"]
            ev["n_tokens"] = int(len(ids))
            ev["play_index"] = int(idx)
            records[pl["play_id"]] = ev

            mixer_out_arr[idx] = cap["mixer_out"].astype(np.float16)
            mlp_out_arr[idx] = cap["mlp_out"].astype(np.float16)
            resid_post_arr[idx] = cap["resid_post"].astype(np.float16)
            final_norm_arr[idx] = cap["final_norm"].astype(np.float16)

            # Shared physical-block SVD component usage projections (identical basis for Q0 and Q2!)
            for v_idx, phys in enumerate(order):
                mix_svd_arr[idx, v_idx] = cap["mixer_out"][v_idx] @ U_mix[phys]
                mlp_svd_arr[idx, v_idx] = cap["mlp_out"][v_idx] @ U_mlp[phys]

            # Per-visit logit-lens candidate trajectories
            ll = _compute_logit_lens_for_play(cap, fn_w1, w_cand, runner.rms_norm_eps)
            ll_resid_arr[idx, :, :C] = ll["resid_post"]
            ll_dmix_arr[idx, :, :C] = ll["delta_mixer"]
            ll_dmlp_arr[idx, :, :C] = ll["delta_mlp"]
            ll_lmix_arr[idx, :, :C] = ll["lin_mixer"]
            ll_lmlp_arr[idx, :, :C] = ll["lin_mlp"]

            if (idx + 1) % 32 == 0 or (idx + 1) == N:
                elapsed = time.perf_counter() - t_start
                tps = total_tokens / max(elapsed, 1e-6)
                snap = snapshot_host_resources(min_free_ram_gb=min_free_ram_gb)
                print(
                    f"[phase1 {arm}] {idx + 1:3d}/{N} plays | {elapsed:6.1f}s | {tps:5.1f} tok/s | RAM free={snap.ram_available_gb:.2f}GB",
                    flush=True,
                )
                _save_ckpt(
                    ckpt_npz, ckpt_json, idx + 1, records,
                    mixer_out_arr, mlp_out_arr, resid_post_arr, final_norm_arr,
                    mix_svd_arr, mlp_svd_arr, ll_resid_arr, ll_dmix_arr, ll_dmlp_arr, ll_lmix_arr, ll_lmlp_arr,
                )
    finally:
        if runner is not None:
            try:
                runner.close()
            except Exception:
                pass
            del runner
        if npu_backend is not None:
            try:
                npu_backend.close()
            except Exception:
                pass
            del npu_backend
        gc.collect()

    # Final atomic save
    np.savez_compressed(
        out_npz,
        play_ids=np.array([p["play_id"] for p in plays]),
        physical_order=np.array(order, dtype=np.int32),
        mixer_out_f16=mixer_out_arr,
        mlp_out_f16=mlp_out_arr,
        resid_post_f16=resid_post_arr,
        final_norm_f16=final_norm_arr,
        mix_svd_f32=mix_svd_arr,
        mlp_svd_f32=mlp_svd_arr,
        ll_resid_f32=ll_resid_arr,
        ll_dmix_f32=ll_dmix_arr,
        ll_dmlp_f32=ll_dmlp_arr,
        ll_lmix_f32=ll_lmix_arr,
        ll_lmlp_f32=ll_lmlp_arr,
    )
    # Remove checkpoint files after clean final save
    for p in (ckpt_npz, ckpt_json):
        if p.exists():
            p.unlink()

    # Summarize per-family accuracy
    acc_by_fam: dict[str, Any] = {}
    for fam in ("stagecraft", "sudoku_step", "sudoku_grid"):
        rows = [r for r in records.values() if r["task_family"] == fam]
        acc_by_fam[fam] = {
            "n_plays": len(rows),
            "n_correct": sum(1 for r in rows if r["correct"]),
            "accuracy": round(sum(1 for r in rows if r["correct"]) / max(1, len(rows)), 4),
            "mean_gold_margin": round(float(np.mean([r["gold_margin"] for r in rows])), 4),
            "mean_gold_prob": round(float(np.mean([r["gold_prob"] for r in rows])), 4),
        }

    summary = {
        "schema": "deli_overlay_01.phase1_capture.v1",
        "arm": arm,
        "num_visits": V,
        "use_npu": use_npu,
        "n_plays": N,
        "total_tokens": total_tokens,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "tokens_per_s": round(total_tokens / max(time.perf_counter() - t_start, 1e-6), 2),
        "accuracy_by_family": acc_by_fam,
        "bank_bytes": out_npz.stat().st_size,
        "records": records,
    }
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return summary


def _save_ckpt(
    ckpt_npz: Path,
    ckpt_json: Path,
    next_idx: int,
    records: dict[str, Any],
    mixer_out_arr: np.ndarray,
    mlp_out_arr: np.ndarray,
    resid_post_arr: np.ndarray,
    final_norm_arr: np.ndarray,
    mix_svd_arr: np.ndarray,
    mlp_svd_arr: np.ndarray,
    ll_resid_arr: np.ndarray,
    ll_dmix_arr: np.ndarray,
    ll_dmlp_arr: np.ndarray,
    ll_lmix_arr: np.ndarray,
    ll_lmlp_arr: np.ndarray,
) -> None:
    tmp_npz = ckpt_npz.with_suffix(".tmp.npz")
    np.savez(
        tmp_npz,
        mixer_out_f16=mixer_out_arr,
        mlp_out_f16=mlp_out_arr,
        resid_post_f16=resid_post_arr,
        final_norm_f16=final_norm_arr,
        mix_svd_f32=mix_svd_arr,
        mlp_svd_f32=mlp_svd_arr,
        ll_resid_f32=ll_resid_arr,
        ll_dmix_f32=ll_dmix_arr,
        ll_dmlp_f32=ll_dmlp_arr,
        ll_lmix_f32=ll_lmix_arr,
        ll_lmlp_f32=ll_lmlp_arr,
    )
    tmp_npz.replace(ckpt_npz)
    tmp_json = ckpt_json.with_suffix(".tmp.json")
    tmp_json.write_text(json.dumps({"next_idx": next_idx, "records": records}), encoding="utf-8")
    tmp_json.replace(ckpt_json)


def main() -> None:
    enforce_zero_gpu_env()
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["Q0", "Q2"], choices=["Q0", "Q2"])
    ap.add_argument("--bf16-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b")
    ap.add_argument("--q4-dir", type=Path, default=Path("D:/bonsai-npu-models/qwen-gimme-base-08b-npu"))
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/deli_overlay_01_cache")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--min-free-ram-gb", type=float, default=4.0)
    args = ap.parse_args()

    verify_bf16_model_dir(args.bf16_dir, strict=True)
    verify_q4_model_dir(args.q4_dir, strict=True)

    bundle = json.loads((args.cache_dir / "pilot64_bundle.json").read_text(encoding="utf-8"))
    plays = bundle["stagecraft_plays"] + bundle["sudoku_step_plays"] + bundle["sudoku_grid_plays"]
    print(f"[phase1] Loaded 64-root pilot bundle: {len(plays)} total plays (128 Stagecraft + 128 Sudoku step + 96 Sudoku grid)", flush=True)

    svd_bases = ensure_svd_bases(args.bf16_dir, args.cache_dir, rank=32)
    tok = AutoTokenizer.from_pretrained(str(args.q4_dir), local_files_only=True)

    receipts_summary: dict[str, Any] = {
        "schema": "deli_overlay_01.phase1_summary.v1",
        "n_roots": 64,
        "n_plays_per_arm": len(plays),
        "arms": {},
    }
    for arm in args.arms:
        res = capture_arm(
            arm, plays, tok, args.q4_dir, svd_bases, args.cache_dir,
            use_npu=(not args.cpu_only),
            min_free_ram_gb=args.min_free_ram_gb,
        )
        receipts_summary["arms"][arm] = {
            k: v for k, v in res.items() if k != "records"
        }

    out_sum = SCRIPT_DIR / "receipts" / "phase1_capture_summary.json"
    out_sum.write_text(json.dumps(receipts_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipts_summary, indent=2))


if __name__ == "__main__":
    main()
