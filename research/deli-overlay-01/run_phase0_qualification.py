#!/usr/bin/env python3
"""Phase 0 Qualification Gate: 3-Way Parity (BF16 CPU vs Q4 CPU vs Q4 XDNA2 NPU) & Task Accuracy.

Runs BEFORE any mechanistic claims or 64-root scaling:
  1. Verifies exact BF16 (`04b1c301...`) and derived Q4 SHA-256 locks (zero checkpoint substitution).
  2. Measures exact 3-way parity on identical Q0 (24v) and Q2 (44v) schedules across a stratified
     16-root parity subset (8 Stagecraft roots x 2 polarity plays + 8 Sudoku roots x 2 step plays
     + 8 Sudoku roots x 1 clean 9x9 grid play = 40 plays covering every stratum & domain):
       - Quantization drift:   BF16 CPU -> Q4 CPU (`use_npu=False`)
       - NPU kernel drift:     Q4 CPU   -> Q4 XDNA2 NPU (`use_npu=True`)
       - End-to-end drift:     BF16 CPU -> Q4 XDNA2 NPU
     Reports full-vocab logit cosine, global top-1 agreement, candidate-decision agreement,
     signed margin MAE/correlation, per-visit residual & component (`mixer_out`, `mlp_out`) cosine,
     and actual task accuracy on Stagecraft, Sudoku intermediate step, and Sudoku 9x9 grid!
  3. Verifies 0.000000 read-only hook parity (instrumented vs unhooked).
  4. Strictly enforces single-resident model discipline (>= 4 GB RAM free), 0 MiB GPU VRAM,
     and yields politely to any active external NPU process before running the NPU stage.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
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
    BF16Qwen35GimmeRefRunner,
    Q0_PHYSICAL_ORDER,
    Q2_PHYSICAL_ORDER,
    create_instrumented_q4_runner,
    ensure_npu_deli_importable,
    verify_bf16_model_dir,
    verify_q4_model_dir,
)
from deli_overlay.resources import (
    assert_ram_headroom,
    enforce_zero_gpu_env,
    snapshot_host_resources,
    wait_for_spare_npu,
)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a64, b64) / (na * nb))


def select_stratified_parity_plays(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Select 40 stratified plays across 16 independent roots (2 roots per stratum in both domains)."""
    sc_by_stratum: dict[str, list[str]] = {}
    su_by_stratum: dict[str, list[str]] = {}
    for r in bundle["roots"]:
        if r["domain"] == "stagecraft":
            sc_by_stratum.setdefault(r["stratum"], []).append(r["root_id"])
        else:
            su_by_stratum.setdefault(r["stratum"], []).append(r["root_id"])

    chosen_sc = {rid for rids in sc_by_stratum.values() for rid in rids[:2]}
    chosen_su = {rid for rids in su_by_stratum.values() for rid in rids[:2]}

    plays: list[dict[str, Any]] = []
    for pl in bundle["stagecraft_plays"]:
        if pl["root_id"] in chosen_sc and pl["variant"] in ("orig_sat", "orig_unsat"):
            plays.append(pl)
    for pl in bundle["sudoku_step_plays"]:
        if pl["root_id"] in chosen_su and pl["variant"] in ("orig_sat", "orig_unsat"):
            plays.append(pl)
    for pl in bundle["sudoku_grid_plays"]:
        if pl["root_id"] in chosen_su and pl["variant"] == "grid_clean":
            plays.append(pl)
    return plays


def evaluate_play_logits(logits: np.ndarray, cand_ids: list[int], cand_labels: list[str], gold_label: str) -> dict[str, Any]:
    cand_logits = np.array([float(logits[tid]) for tid in cand_ids], dtype=np.float64)
    gold_idx = cand_labels.index(gold_label)
    pred_idx = int(np.argmax(cand_logits))
    pred_label = cand_labels[pred_idx]
    other_logits = [cand_logits[i] for i in range(len(cand_ids)) if i != gold_idx]
    gold_margin = float(cand_logits[gold_idx] - max(other_logits))
    # Binary signed polarity margin (True - False) when binary
    signed_margin = float(cand_logits[0] - cand_logits[1]) if cand_labels == ["True", "False"] else gold_margin
    top1_vocab = int(np.argmax(logits))
    # Softmax prob among candidates
    z = cand_logits - np.max(cand_logits)
    probs = np.exp(z) / np.sum(np.exp(z))
    return {
        "top1_vocab_id": top1_vocab,
        "cand_logits": [round(float(x), 6) for x in cand_logits],
        "gold_label": gold_label,
        "pred_label": pred_label,
        "correct": bool(pred_label == gold_label),
        "gold_margin": round(gold_margin, 6),
        "signed_margin": round(signed_margin, 6),
        "gold_prob_cand": round(float(probs[gold_idx]), 6),
    }


def run_backend_stage(
    backend_name: str,
    plays: list[dict[str, Any]],
    tok,
    bf16_dir: Path,
    q4_dir: Path,
    out_npz: Path,
    out_json: Path,
    *,
    min_free_ram_gb: float = 4.0,
) -> dict[str, Any]:
    """Run one backend ('bf16_cpu', 'q4_cpu', 'q4_npu') sequentially across Q0 then Q2 and save outputs."""
    assert_ram_headroom(min_free_ram_gb, f"start_{backend_name}")
    t_stage = time.perf_counter()

    # Pre-tokenize plays and candidate IDs once
    encoded: list[tuple[dict[str, Any], torch.Tensor, list[int]]] = []
    for pl in plays:
        ids = tok.encode(pl["prompt"], add_special_tokens=False)
        cand_ids = [tok.encode(pl["prompt"] + c, add_special_tokens=False)[-1] for c in pl["candidate_labels"]]
        encoded.append((pl, torch.tensor([ids], dtype=torch.long), cand_ids))

    records: dict[str, dict[str, Any]] = {"Q0": {}, "Q2": {}}
    arrays: dict[str, np.ndarray] = {}

    npu_backend = None
    if backend_name == "q4_npu":
        wait_for_spare_npu(min_free_ram_gb=min_free_ram_gb, poll_interval_s=15.0)
        ensure_npu_deli_importable()
        from npu_deli.xdna2_backend import Xdna2DeliBackend
        npu_backend = Xdna2DeliBackend()

    try:
        if backend_name == "bf16_cpu":
            # Load BF16 weights ONCE (1.5 GB) and run Q0 then Q2 using identical weights!
            runner = BF16Qwen35GimmeRefRunner(bf16_dir, arm="Q0")
            for arm in ("Q0", "Q2"):
                t_arm = time.perf_counter()
                V = 24 if arm == "Q0" else 44
                n = len(encoded)
                logits_all = np.zeros((n, 248320), dtype=np.float32)
                resid_post_all = np.zeros((n, V, 1024), dtype=np.float16)
                mixer_out_all = np.zeros((n, V, 1024), dtype=np.float16)
                mlp_out_all = np.zeros((n, V, 1024), dtype=np.float16)
                for idx, (pl, inp, cand_ids) in enumerate(encoded):
                    if idx % 10 == 0:
                        assert_ram_headroom(min_free_ram_gb, f"{backend_name}_{arm}_{idx}")
                    logits, cap = runner.forward_last_logits_and_capture(
                        inp, arm=arm, capture_last_token=True, full_vocab_logits=True
                    )
                    lg_np = logits.numpy()
                    logits_all[idx] = lg_np
                    resid_post_all[idx] = cap["resid_post"].astype(np.float16)
                    mixer_out_all[idx] = cap["mixer_out"].astype(np.float16)
                    mlp_out_all[idx] = cap["mlp_out"].astype(np.float16)
                    ev = evaluate_play_logits(lg_np, cand_ids, pl["candidate_labels"], pl["gold_label"])
                    ev["task_family"] = pl["task_family"]
                    ev["root_id"] = pl["root_id"]
                    ev["stratum"] = pl["stratum"]
                    ev["variant"] = pl["variant"]
                    ev["n_tokens"] = int(inp.shape[1])
                    records[arm][pl["play_id"]] = ev
                    if (idx + 1) % 4 == 0 or (idx + 1) == n:
                        print(f"[{backend_name} {arm}] {idx + 1}/{n} ({time.perf_counter() - t_arm:.1f}s)", flush=True)
                arrays[f"{arm}_logits_top256_idx"] = np.argsort(logits_all, axis=1)[:, -256:].astype(np.int32)
                # Save full logits in FP16 for exact full-vocab cosine across stages (40 x 248320 x 2 B = ~19.8 MB)
                arrays[f"{arm}_logits_f16"] = logits_all.astype(np.float16)
                arrays[f"{arm}_resid_post_f16"] = resid_post_all
                arrays[f"{arm}_mixer_out_f16"] = mixer_out_all
                arrays[f"{arm}_mlp_out_f16"] = mlp_out_all
            del runner
            gc.collect()
        else:
            use_npu = backend_name == "q4_npu"
            hook_zero_drift: dict[str, float] = {}
            for arm in ("Q0", "Q2"):
                assert_ram_headroom(min_free_ram_gb, f"{backend_name}_{arm}_load")
                runner = create_instrumented_q4_runner(
                    q4_dir, arm=arm, use_npu=use_npu, backend=npu_backend, fast_mode=True
                )
                t_arm = time.perf_counter()
                V = 24 if arm == "Q0" else 44
                n = len(encoded)
                logits_all = np.zeros((n, 248320), dtype=np.float32)
                resid_post_all = np.zeros((n, V, 1024), dtype=np.float16)
                mixer_out_all = np.zeros((n, V, 1024), dtype=np.float16)
                mlp_out_all = np.zeros((n, V, 1024), dtype=np.float16)

                # Verify read-only hook zero-drift parity on first play!
                pl0, inp0, _ = encoded[0]
                raw_lg = runner.forward(inp0, logits_to_keep=1, use_npu=use_npu)[0, 0].float()
                inst_lg, _ = runner.forward_last_logits_and_capture(
                    inp0, use_npu=use_npu, capture_last_token=True, full_vocab_logits=True
                )
                hook_zero_drift[arm] = float((raw_lg - inst_lg).abs().max().item())
                print(f"[{backend_name} {arm}] unhooked vs instrumented max_abs_diff = {hook_zero_drift[arm]:.2e}", flush=True)

                for idx, (pl, inp, cand_ids) in enumerate(encoded):
                    if idx % 10 == 0:
                        assert_ram_headroom(min_free_ram_gb, f"{backend_name}_{arm}_{idx}")
                    logits, cap = runner.forward_last_logits_and_capture(
                        inp, use_npu=use_npu, capture_last_token=True, full_vocab_logits=True
                    )
                    lg_np = logits.numpy()
                    logits_all[idx] = lg_np
                    resid_post_all[idx] = cap["resid_post"].astype(np.float16)
                    mixer_out_all[idx] = cap["mixer_out"].astype(np.float16)
                    mlp_out_all[idx] = cap["mlp_out"].astype(np.float16)
                    ev = evaluate_play_logits(lg_np, cand_ids, pl["candidate_labels"], pl["gold_label"])
                    ev["task_family"] = pl["task_family"]
                    ev["root_id"] = pl["root_id"]
                    ev["stratum"] = pl["stratum"]
                    ev["variant"] = pl["variant"]
                    ev["n_tokens"] = int(inp.shape[1])
                    records[arm][pl["play_id"]] = ev
                    if (idx + 1) % 4 == 0 or (idx + 1) == n:
                        print(f"[{backend_name} {arm}] {idx + 1}/{n} ({time.perf_counter() - t_arm:.1f}s)", flush=True)

                arrays[f"{arm}_logits_f16"] = logits_all.astype(np.float16)
                arrays[f"{arm}_resid_post_f16"] = resid_post_all
                arrays[f"{arm}_mixer_out_f16"] = mixer_out_all
                arrays[f"{arm}_mlp_out_f16"] = mlp_out_all
                runner.close()
                del runner
                gc.collect()
            records["hook_zero_drift_max_abs"] = hook_zero_drift
    finally:
        if npu_backend is not None:
            try:
                npu_backend.close()
            except Exception:
                pass

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, **arrays)

    # Summarize per-arm per-family accuracy
    acc_summary: dict[str, Any] = {}
    for arm in ("Q0", "Q2"):
        acc_summary[arm] = {}
        for fam in ("stagecraft", "sudoku_step", "sudoku_grid"):
            rows = [v for v in records[arm].values() if v["task_family"] == fam]
            acc_summary[arm][fam] = {
                "n": len(rows),
                "correct": sum(1 for r in rows if r["correct"]),
                "accuracy": round(sum(1 for r in rows if r["correct"]) / max(1, len(rows)), 4),
                "mean_gold_margin": round(float(np.mean([r["gold_margin"] for r in rows])), 4),
                "mean_gold_prob": round(float(np.mean([r["gold_prob_cand"] for r in rows])), 4),
            }

    payload = {
        "backend": backend_name,
        "elapsed_s": round(time.perf_counter() - t_stage, 2),
        "n_plays": len(plays),
        "play_ids": [p["play_id"] for p in plays],
        "accuracy_summary": acc_summary,
        "hook_zero_drift_max_abs": records.get("hook_zero_drift_max_abs"),
        "records": {"Q0": records["Q0"], "Q2": records["Q2"]},
    }
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return payload


def compute_3way_parity_report(cache_dir: Path, receipts_dir: Path) -> dict[str, Any]:
    """Compute full 3-way parity (BF16 CPU vs Q4 CPU vs Q4 NPU) across Q0 and Q2."""
    stages = {}
    npzs = {}
    for name in ("bf16_cpu", "q4_cpu", "q4_npu"):
        jf = cache_dir / f"phase0_{name}.json"
        nf = cache_dir / f"phase0_{name}.npz"
        if jf.is_file() and nf.is_file():
            stages[name] = json.loads(jf.read_text(encoding="utf-8"))
            npzs[name] = np.load(nf)

    pairs = []
    if "bf16_cpu" in stages and "q4_cpu" in stages:
        pairs.append(("bf16_vs_q4_cpu_quantization_drift", "bf16_cpu", "q4_cpu"))
    if "q4_cpu" in stages and "q4_npu" in stages:
        pairs.append(("q4_cpu_vs_q4_npu_hardware_drift", "q4_cpu", "q4_npu"))
    if "bf16_cpu" in stages and "q4_npu" in stages:
        pairs.append(("bf16_vs_q4_npu_end_to_end_drift", "bf16_cpu", "q4_npu"))

    parity_out: dict[str, Any] = {
        "schema": "deli_overlay_01.phase0_parity_and_accuracy.v1",
        "stages_present": list(stages.keys()),
        "accuracy_by_stage": {k: v["accuracy_summary"] for k, v in stages.items()},
        "hook_zero_drift_max_abs": {k: v.get("hook_zero_drift_max_abs") for k, v in stages.items() if v.get("hook_zero_drift_max_abs")},
        "comparisons": {},
    }

    for label, a_name, b_name in pairs:
        sa, sb = stages[a_name], stages[b_name]
        na, nb = npzs[a_name], npzs[b_name]
        play_ids = sa["play_ids"]
        comp: dict[str, Any] = {}
        for arm in ("Q0", "Q2"):
            la = na[f"{arm}_logits_f16"].astype(np.float32)
            lb = nb[f"{arm}_logits_f16"].astype(np.float32)
            ra = na[f"{arm}_resid_post_f16"].astype(np.float32)
            rb = nb[f"{arm}_resid_post_f16"].astype(np.float32)
            ma = na[f"{arm}_mixer_out_f16"].astype(np.float32)
            mb = nb[f"{arm}_mixer_out_f16"].astype(np.float32)
            pa = na[f"{arm}_mlp_out_f16"].astype(np.float32)
            pb = nb[f"{arm}_mlp_out_f16"].astype(np.float32)

            logit_cos = [_cos(la[i], lb[i]) for i in range(len(play_ids))]
            top1_match = [
                int(sa["records"][arm][pid]["top1_vocab_id"] == sb["records"][arm][pid]["top1_vocab_id"])
                for pid in play_ids
            ]
            cand_match = [
                int(sa["records"][arm][pid]["pred_label"] == sb["records"][arm][pid]["pred_label"])
                for pid in play_ids
            ]
            m_a = np.array([sa["records"][arm][pid]["signed_margin"] for pid in play_ids], dtype=np.float64)
            m_b = np.array([sb["records"][arm][pid]["signed_margin"] for pid in play_ids], dtype=np.float64)
            margin_mae = float(np.mean(np.abs(m_a - m_b)))
            margin_corr = float(np.corrcoef(m_a, m_b)[0, 1]) if np.std(m_a) > 1e-9 and np.std(m_b) > 1e-9 else 0.0

            V = ra.shape[1]
            per_visit_resid_cos = [
                round(float(np.mean([_cos(ra[i, v], rb[i, v]) for i in range(len(play_ids))])), 5) for v in range(V)
            ]
            per_visit_mixer_cos = [
                round(float(np.mean([_cos(ma[i, v], mb[i, v]) for i in range(len(play_ids))])), 5) for v in range(V)
            ]
            per_visit_mlp_cos = [
                round(float(np.mean([_cos(pa[i, v], pb[i, v]) for i in range(len(play_ids))])), 5) for v in range(V)
            ]

            by_fam: dict[str, Any] = {}
            for fam in ("stagecraft", "sudoku_step", "sudoku_grid"):
                idxs = [i for i, pid in enumerate(play_ids) if sa["records"][arm][pid]["task_family"] == fam]
                by_fam[fam] = {
                    "n": len(idxs),
                    "mean_logit_cos": round(float(np.mean([logit_cos[i] for i in idxs])), 5),
                    "top1_vocab_match_rate": round(float(np.mean([top1_match[i] for i in idxs])), 4),
                    "cand_decision_match_rate": round(float(np.mean([cand_match[i] for i in idxs])), 4),
                    "margin_mae": round(float(np.mean(np.abs(m_a[idxs] - m_b[idxs]))), 4),
                }

            comp[arm] = {
                "n_plays": len(play_ids),
                "mean_full_vocab_logit_cos": round(float(np.mean(logit_cos)), 5),
                "min_full_vocab_logit_cos": round(float(np.min(logit_cos)), 5),
                "top1_vocab_match_rate": round(float(np.mean(top1_match)), 4),
                "cand_decision_match_rate": round(float(np.mean(cand_match)), 4),
                "signed_margin_mae": round(margin_mae, 4),
                "signed_margin_pearson_r": round(margin_corr, 5),
                "mean_resid_post_cos": round(float(np.mean(per_visit_resid_cos)), 5),
                "final_visit_resid_post_cos": per_visit_resid_cos[-1],
                "per_visit_resid_post_cos": per_visit_resid_cos,
                "per_visit_mixer_out_cos": per_visit_mixer_cos,
                "per_visit_mlp_out_cos": per_visit_mlp_cos,
                "by_task_family": by_fam,
            }
        parity_out["comparisons"][label] = comp

    receipts_dir.mkdir(parents=True, exist_ok=True)
    out_file = receipts_dir / "phase0_bf16_q4_parity_and_accuracy.json"
    out_file.write_text(json.dumps(parity_out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return parity_out


def main() -> None:
    enforce_zero_gpu_env()
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["bf16_cpu", "q4_cpu", "q4_npu", "cpu_both", "all", "report"], required=True)
    ap.add_argument("--bf16-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b")
    ap.add_argument("--q4-dir", type=Path, default=Path("D:/bonsai-npu-models/qwen-gimme-base-08b-npu"))
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/deli_overlay_01_cache")
    ap.add_argument("--min-free-ram-gb", type=float, default=4.0)
    args = ap.parse_args()

    verify_bf16_model_dir(args.bf16_dir, strict=True)
    verify_q4_model_dir(args.q4_dir, strict=True)

    bundle = json.loads((args.cache_dir / "pilot64_bundle.json").read_text(encoding="utf-8"))
    plays = select_stratified_parity_plays(bundle)
    tok = AutoTokenizer.from_pretrained(str(args.q4_dir), local_files_only=True)

    if args.stage in ("bf16_cpu", "cpu_both", "all"):
        run_backend_stage(
            "bf16_cpu", plays, tok, args.bf16_dir, args.q4_dir,
            args.cache_dir / "phase0_bf16_cpu.npz", args.cache_dir / "phase0_bf16_cpu.json",
            min_free_ram_gb=args.min_free_ram_gb,
        )
    if args.stage in ("q4_cpu", "cpu_both", "all"):
        run_backend_stage(
            "q4_cpu", plays, tok, args.bf16_dir, args.q4_dir,
            args.cache_dir / "phase0_q4_cpu.npz", args.cache_dir / "phase0_q4_cpu.json",
            min_free_ram_gb=args.min_free_ram_gb,
        )
    if args.stage in ("q4_npu", "all"):
        run_backend_stage(
            "q4_npu", plays, tok, args.bf16_dir, args.q4_dir,
            args.cache_dir / "phase0_q4_npu.npz", args.cache_dir / "phase0_q4_npu.json",
            min_free_ram_gb=args.min_free_ram_gb,
        )

    report = compute_3way_parity_report(args.cache_dir, SCRIPT_DIR / "receipts")
    print(json.dumps({
        "stages_present": report["stages_present"],
        "accuracy_by_stage": report["accuracy_by_stage"],
        "comparisons_headline": {
            k: {
                arm: {
                    "logit_cos": v[arm]["mean_full_vocab_logit_cos"],
                    "top1_match": v[arm]["top1_vocab_match_rate"],
                    "cand_match": v[arm]["cand_decision_match_rate"],
                    "margin_mae": v[arm]["signed_margin_mae"],
                    "margin_r": v[arm]["signed_margin_pearson_r"],
                    "final_resid_cos": v[arm]["final_visit_resid_post_cos"],
                }
                for arm in ("Q0", "Q2")
            }
            for k, v in report["comparisons"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
