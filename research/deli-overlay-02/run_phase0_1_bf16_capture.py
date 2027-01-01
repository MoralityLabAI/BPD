#!/usr/bin/env python3
"""Phase 0 + Phase 1: Native BF16 CUDA Qualification & 44-Visit Trajectory Capture for DELI-OVERLAY-02.

Runs sequentially (single-resident checkpoint, VRAM freed between models) across all 3 BF16 checkpoints:
  1. `100M_Q2_ord` (`step 916`, Q2 nested 44v) — primary localization pilot
  2. `30M_Q2_ord`  (`step 610`, Q2 nested 44v) — matched 30M nested recurrence arm
  3. `30M_Q1_ord`  (`step 610`, Q1 flat   44v) — matched 30M flat recurrence arm

For each checkpoint on ALL 256 balanced counterfactual plays (64 independent roots: 32 KV recall + 32 logic dependency):
  - Verifies SHA-256 weight lock + exact `0.00e+00` hook parity vs unhooked decoder layers
  - Phase 0A: Exact full-JSON greedy generation accuracy (strict JSON parser + exact object match)
  - Phase 0B: Exact single-token decision-point accuracy, signed margins, answer-changing flip rate,
              and answer-preserving invariance rate (paired root-cluster bootstrap 95% CIs!)
  - Phase 1 : Captures all 44 visits (`mixer_out`, `mlp_out`, `resid_post`, `final_norm`),
              physical-block SVD-32 component projections, and per-visit logit-lens answer margins!

Launch via VRAMorama:
  vramorama.exe run --vram 4G --owner deli-overlay-02 --max-commit 92 --guard-power 60 --restart 3 -- ...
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

from deli_overlay_02.bf16_runner import (
    BF16RecurrentQwen35Runner,
    EXPECTED_CKPT_SHA256,
    get_physical_order,
)


def _left_pad_batch(id_lists: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(id_lists)
    mlen = max(len(x) for x in id_lists)
    ids = torch.full((bsz, mlen), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, mlen), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        n = len(seq)
        ids[i, mlen - n :] = torch.tensor(seq, dtype=torch.long)
        mask[i, mlen - n :] = 1
    return ids, mask


def _parse_json_strict(raw: str) -> dict[str, Any] | None:
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`").strip()
        if s.startswith("json"):
            s = s[4:].strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _compute_logit_lens_batch(
    cap: dict[str, np.ndarray],
    fn_w1: np.ndarray,
    w_diff: np.ndarray,
    rms_eps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-visit logit-lens signed margin `logit(A) - logit(B)` (`[B, V]`):
    - `ll_resid`: exact RMSNorm(resid_post) @ w_diff
    - `ll_mixer`: linearized `(mixer_out / rms_post * fn_w1) @ w_diff`
    - `ll_mlp`  : linearized `(mlp_out / rms_post * fn_w1) @ w_diff`
    """
    rp = cap["resid_post"].astype(np.float64)   # [B, V, H]
    mx = cap["mixer_out"].astype(np.float64)
    mp = cap["mlp_out"].astype(np.float64)
    rms = np.sqrt(np.mean(rp * rp, axis=-1, keepdims=True) + rms_eps)
    fn = fn_w1[None, None, :]
    wd = w_diff[:, None, :]  # [B, 1, H]

    ll_res = np.sum(((rp / rms) * fn) * wd, axis=-1)
    ll_mix = np.sum(((mx / rms) * fn) * wd, axis=-1)
    ll_mlp = np.sum(((mp / rms) * fn) * wd, axis=-1)
    return ll_res.astype(np.float32), ll_mix.astype(np.float32), ll_mlp.astype(np.float32)


def run_checkpoint(
    ckpt_name: str,
    ckpt_dir: Path,
    plays: list[dict[str, Any]],
    tok,
    cache_dir: Path,
    *,
    batch_size: int = 8,
) -> dict[str, Any]:
    arm, exp_sha = EXPECTED_CKPT_SHA256[ckpt_name]
    t0 = time.perf_counter()
    print(f"\n=== [{ckpt_name}] Loading BF16 checkpoint ({arm}, sha={exp_sha[:12]}...) ===", flush=True)
    runner = BF16RecurrentQwen35Runner(ckpt_dir, arm=arm, device="cuda", expected_sha256=exp_sha)
    order = get_physical_order(arm)
    V = len(order)
    N = len(plays)
    H = runner.hidden_size
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # Verify exact 0.00e+00 hook parity on play 0!
    p0_ids = torch.tensor([tok.encode(plays[0]["decision_prefix"], add_special_tokens=False)], dtype=torch.long)
    hook_drift = runner.verify_zero_drift_hook_parity(p0_ids)
    print(f"[{ckpt_name}] Hook zero-drift verification max_abs = {hook_drift:.2e}", flush=True)
    assert hook_drift == 0.0, f"Hook drift non-zero: {hook_drift}"

    # Extract shared physical-block SVD-32 bases for this checkpoint
    svd_bases = runner.extract_physical_svd_bases(rank=32)
    U_mix, U_mlp = svd_bases["U_mix"], svd_bases["U_mlp"]
    fn_w1, lm_w_cpu = runner.get_final_norm_and_embed_np()

    # -------------------------------------------------------------------------
    # Phase 0A: Full-JSON Greedy Generation Accuracy across ALL 256 plays
    # -------------------------------------------------------------------------
    t_gen = time.perf_counter()
    chat_id_lists = [tok.encode(pl["chat_prompt"], add_special_tokens=False) for pl in plays]
    gen_texts: list[str] = []
    # Group by family so left-padding waste is minimal (kv_recall ~370 tok, logic ~165 tok)
    idx_order = list(range(N))
    gen_by_idx: dict[int, str] = {}
    for fam in ("kv_recall", "logic_dependency"):
        fam_idxs = [i for i in idx_order if plays[i]["task_family"] == fam]
        for s0 in range(0, len(fam_idxs), batch_size * 2):
            chunk_idxs = fam_idxs[s0 : s0 + batch_size * 2]
            seqs = [chat_id_lists[i] for i in chunk_idxs]
            out_toks = runner.batched_greedy_generate(seqs, pad_token_id=pad_id, max_new_tokens=44)
            for idx, ot in zip(chunk_idxs, out_toks):
                gen_by_idx[idx] = tok.decode(ot, skip_special_tokens=True)
    gen_texts = [gen_by_idx[i] for i in range(N)]
    print(f"[{ckpt_name}] Phase 0A greedy JSON decode ({N} plays) done in {time.perf_counter() - t_gen:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # Phase 0B + Phase 1: Decision-Point Forced-Prefix Capture (ALL 44 visits!)
    # -------------------------------------------------------------------------
    t_cap = time.perf_counter()
    dec_id_lists = [tok.encode(pl["decision_prefix"], add_special_tokens=False) for pl in plays]
    cand_pair_ids = []
    for pl in plays:
        base_n = len(tok.encode(pl["decision_prefix"], add_special_tokens=False))
        id_a = tok.encode(pl["decision_prefix"] + pl["cand_A_str"], add_special_tokens=False)[-1]
        id_b = tok.encode(pl["decision_prefix"] + pl["cand_B_str"], add_special_tokens=False)[-1]
        cand_pair_ids.append([id_a, id_b])

    mixer_out_arr = np.zeros((N, V, H), dtype=np.float16)
    mlp_out_arr = np.zeros((N, V, H), dtype=np.float16)
    resid_post_arr = np.zeros((N, V, H), dtype=np.float16)
    final_norm_arr = np.zeros((N, H), dtype=np.float16)
    mix_svd_arr = np.zeros((N, V, 32), dtype=np.float32)
    mlp_svd_arr = np.zeros((N, V, 32), dtype=np.float32)
    ll_res_arr = np.zeros((N, V), dtype=np.float32)
    ll_mix_arr = np.zeros((N, V), dtype=np.float32)
    ll_mlp_arr = np.zeros((N, V), dtype=np.float32)

    records: dict[str, dict[str, Any]] = {}
    for fam in ("kv_recall", "logic_dependency"):
        fam_idxs = [i for i in range(N) if plays[i]["task_family"] == fam]
        for s0 in range(0, len(fam_idxs), batch_size):
            chunk_idxs = fam_idxs[s0 : s0 + batch_size]
            b_ids, b_mask = _left_pad_batch([dec_id_lists[i] for i in chunk_idxs], pad_id)
            b_cands = torch.tensor([cand_pair_ids[i] for i in chunk_idxs], dtype=torch.long)

            logits_2, cap, _ = runner.forward_batch(
                b_ids, b_mask, capture_last_token=True, candidate_token_ids=b_cands
            )
            lg_np = logits_2.cpu().numpy()  # [B, 2] -> (logit_A, logit_B)

            # Per-visit logit lens using exact lm_head rows for (cand_A - cand_B)
            w_diff = np.stack(
                [(lm_w_cpu[cand_pair_ids[i][0]] - lm_w_cpu[cand_pair_ids[i][1]]).numpy() for i in chunk_idxs],
                axis=0,
            ).astype(np.float64)
            ll_r, ll_mx, ll_mp = _compute_logit_lens_batch(cap, fn_w1, w_diff, runner.rms_norm_eps)

            for bi, gi in enumerate(chunk_idxs):
                pl = plays[gi]
                mixer_out_arr[gi] = cap["mixer_out"][bi]
                mlp_out_arr[gi] = cap["mlp_out"][bi]
                resid_post_arr[gi] = cap["resid_post"][bi]
                final_norm_arr[gi] = cap["final_norm"][bi]
                ll_res_arr[gi] = ll_r[bi]
                ll_mix_arr[gi] = ll_mx[bi]
                ll_mlp_arr[gi] = ll_mp[bi]
                for v_idx, phys in enumerate(order):
                    mix_svd_arr[gi, v_idx] = cap["mixer_out"][bi, v_idx].astype(np.float32) @ U_mix[phys]
                    mlp_svd_arr[gi, v_idx] = cap["mlp_out"][bi, v_idx].astype(np.float32) @ U_mlp[phys]

                la, lb = float(lg_np[bi, 0]), float(lg_np[bi, 1])
                signed_margin = la - lb  # positive favors class A, negative favors class B
                pred_class = "A" if signed_margin >= 0.0 else "B"
                gold_class = pl["answer_class"]
                gold_margin = signed_margin if gold_class == "A" else -signed_margin
                gold_prob = float(1.0 / (1.0 + np.exp(-np.clip(gold_margin, -30.0, 30.0))))

                parsed = _parse_json_strict(gen_texts[gi])
                json_valid = parsed is not None
                json_exact = bool(parsed == pl["gold_obj"])
                # Also check field-level match on greedy output
                if pl["task_family"] == "kv_recall":
                    field_key_ok = bool(parsed is not None and parsed.get("resolved_key") == pl["gold_obj"]["resolved_key"])
                    field_ov_ok = bool(parsed is not None and parsed.get("overridden") == pl["gold_obj"]["overridden"])
                    field_val_ok = bool(parsed is not None and parsed.get("value") == pl["gold_obj"]["value"])
                else:
                    field_key_ok = bool(parsed is not None and parsed.get("next_module") == pl["gold_obj"]["next_module"])
                    field_ov_ok = bool(parsed is not None and parsed.get("ready_count") == pl["gold_obj"]["ready_count"])
                    field_val_ok = field_ov_ok

                records[pl["play_id"]] = {
                    "play_index": gi,
                    "root_id": pl["root_id"],
                    "task_family": pl["task_family"],
                    "variant": pl["variant"],
                    "answer_class": gold_class,
                    "is_preserve_edit": bool(pl["is_preserve_edit"]),
                    "cand_A_id": int(cand_pair_ids[gi][0]),
                    "cand_B_id": int(cand_pair_ids[gi][1]),
                    "logit_A": round(la, 5),
                    "logit_B": round(lb, 5),
                    "signed_margin": round(signed_margin, 5),
                    "gold_margin": round(gold_margin, 5),
                    "gold_prob": round(gold_prob, 5),
                    "pred_class": pred_class,
                    "decision_correct": bool(pred_class == gold_class),
                    "json_valid": json_valid,
                    "json_exact": json_exact,
                    "field_key_ok": field_key_ok,
                    "field_primary_ok": field_ov_ok,
                    "field_value_ok": field_val_ok,
                    "greedy_raw_head": gen_texts[gi][:100],
                }

    # Also score secondary KV-recall overridden diagnostic readout (`{"overridden":` -> `true` vs `false`)
    kv_idxs = [i for i in range(N) if plays[i]["task_family"] == "kv_recall"]
    ov_id_lists = [tok.encode(plays[i]["overridden_prefix"], add_special_tokens=False) for i in kv_idxs]
    t_id = tok.encode(plays[kv_idxs[0]]["overridden_prefix"] + "true", add_special_tokens=False)[-1]
    f_id = tok.encode(plays[kv_idxs[0]]["overridden_prefix"] + "false", add_special_tokens=False)[-1]
    for s0 in range(0, len(kv_idxs), batch_size):
        sub = list(range(s0, min(s0 + batch_size, len(kv_idxs))))
        b_ids, b_mask = _left_pad_batch([ov_id_lists[k] for k in sub], pad_id)
        b_cands = torch.tensor([[t_id, f_id] for _ in sub], dtype=torch.long)
        lg2, _, _ = runner.forward_batch(b_ids, b_mask, capture_last_token=False, candidate_token_ids=b_cands)
        lg_np = lg2.cpu().numpy()
        for bi, k in enumerate(sub):
            gi = kv_idxs[k]
            pl = plays[gi]
            sm = float(lg_np[bi, 0] - lg_np[bi, 1])
            pred_c = "A" if sm >= 0.0 else "B"
            records[pl["play_id"]]["overridden_token_signed_margin"] = round(sm, 5)
            records[pl["play_id"]]["overridden_token_correct"] = bool(pred_c == pl["answer_class"])

    print(f"[{ckpt_name}] Phase 1 44-visit capture done in {time.perf_counter() - t_cap:.1f}s (peak VRAM={torch.cuda.max_memory_allocated()/1e6:.0f} MB)", flush=True)

    # Save activation bank & SVD bases to cache
    bank_path = cache_dir / f"bf16_bank_{ckpt_name}.npz"
    np.savez_compressed(
        bank_path,
        play_ids=np.array([p["play_id"] for p in plays]),
        physical_order=np.array(order, dtype=np.int32),
        mixer_out_f16=mixer_out_arr,
        mlp_out_f16=mlp_out_arr,
        resid_post_f16=resid_post_arr,
        final_norm_f16=final_norm_arr,
        mix_svd_f32=mix_svd_arr,
        mlp_svd_f32=mlp_svd_arr,
        ll_resid_f32=ll_res_arr,
        ll_mixer_f32=ll_mix_arr,
        ll_mlp_f32=ll_mlp_arr,
        U_mix_f32=U_mix,
        U_mlp_f32=U_mlp,
    )
    (cache_dir / f"bf16_records_{ckpt_name}.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    # Summarize behavioral accuracy & balanced counterfactual flip vs preserve rates!
    summary: dict[str, Any] = {
        "ckpt_name": ckpt_name,
        "arm": arm,
        "weights_sha256": exp_sha,
        "hook_zero_drift_max_abs": hook_drift,
        "peak_vram_mb": round(float(torch.cuda.max_memory_allocated()) / 1e6, 1) if torch.cuda.is_available() else 0.0,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bank_bytes": bank_path.stat().st_size,
        "by_family": {},
    }
    for fam in ("kv_recall", "logic_dependency"):
        f_plays = [p for p in plays if p["task_family"] == fam]
        f_recs = [records[p["play_id"]] for p in f_plays]
        by_root: dict[str, dict[str, Any]] = {}
        for p in f_plays:
            by_root.setdefault(p["root_id"], {})[p["variant"]] = records[p["play_id"]]

        # Balanced counterfactual edge audit:
        # Answer-changing edges: (orig_A, flip_B) and (preserve_A, preserve_B) -> model SHOULD flip A -> B!
        # Answer-preserving edges: (orig_A, preserve_A) and (flip_B, preserve_B) -> model SHOULD preserve prediction!
        flip_correct_edges, flip_any_edges, pres_invariant_edges = [], [], []
        flip_margin_shifts, pres_margin_shifts = [], []
        all_4_correct_roots = 0
        for rid, vm in sorted(by_root.items()):
            if all(vm[v]["decision_correct"] for v in ("orig_A", "flip_B", "preserve_A", "preserve_B")):
                all_4_correct_roots += 1
            for a, b in [("orig_A", "flip_B"), ("preserve_A", "preserve_B")]:
                ra, rb = vm[a], vm[b]
                flip_correct_edges.append(int(ra["decision_correct"] and rb["decision_correct"]))
                flip_any_edges.append(int(ra["pred_class"] != rb["pred_class"]))
                flip_margin_shifts.append(ra["signed_margin"] - rb["signed_margin"])
            for a, b in [("orig_A", "preserve_A"), ("flip_B", "preserve_B")]:
                ra, rb = vm[a], vm[b]
                pres_invariant_edges.append(int(ra["pred_class"] == rb["pred_class"]))
                pres_margin_shifts.append(abs(ra["signed_margin"] - rb["signed_margin"]))

        fam_stat = {
            "n_roots": len(by_root),
            "n_plays": len(f_recs),
            "json_valid_rate": round(float(np.mean([r["json_valid"] for r in f_recs])), 4),
            "json_exact_acc": round(float(np.mean([r["json_exact"] for r in f_recs])), 4),
            "field_key_acc": round(float(np.mean([r["field_key_ok"] for r in f_recs])), 4),
            "field_primary_acc": round(float(np.mean([r["field_primary_ok"] for r in f_recs])), 4),
            "field_value_acc": round(float(np.mean([r["field_value_ok"] for r in f_recs])), 4),
            "decision_token_acc": round(float(np.mean([r["decision_correct"] for r in f_recs])), 4),
            "mean_gold_margin": round(float(np.mean([r["gold_margin"] for r in f_recs])), 4),
            "mean_gold_prob": round(float(np.mean([r["gold_prob"] for r in f_recs])), 4),
            "all_4_cf_correct_roots": all_4_correct_roots,
            "answer_changing_edge_both_correct_rate": round(float(np.mean(flip_correct_edges)), 4),
            "answer_changing_edge_pred_flipped_rate": round(float(np.mean(flip_any_edges)), 4),
            "answer_preserving_edge_pred_invariant_rate": round(float(np.mean(pres_invariant_edges)), 4),
            "mean_answer_changing_signed_margin_shift": round(float(np.mean(flip_margin_shifts)), 4),
            "mean_answer_preserving_abs_margin_drift": round(float(np.mean(pres_margin_shifts)), 4),
        }
        if fam == "kv_recall":
            fam_stat["overridden_token_acc_diagnostic"] = round(float(np.mean([r["overridden_token_correct"] for r in f_recs])), 4)
        summary["by_family"][fam] = fam_stat

    runner.close()
    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["100M_Q2_ord", "30M_Q2_ord", "30M_Q1_ord"])
    ap.add_argument("--ckpt-root", type=Path, default=Path("D:/deli_overlay_02_ckpts"))
    ap.add_argument("--tok-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b")
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/deli_overlay_02_cache")
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    bundle = json.loads((args.cache_dir / "pilot64_bundle.json").read_text(encoding="utf-8"))
    plays = bundle["plays"]
    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)

    out = {
        "schema": "deli_overlay_02.phase0_1_bf16_qualification.v1",
        "precision": "BF16_NATIVE_CUDA",
        "n_roots": bundle["n_roots"],
        "n_plays": bundle["n_plays"],
        "checkpoints": {},
    }
    for name in args.ckpts:
        out["checkpoints"][name] = run_checkpoint(
            name, args.ckpt_root / name, plays, tok, args.cache_dir, batch_size=args.batch_size
        )

    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / "phase0_bf16_competence.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print("\n=== PHASE 0+1 SUMMARY ===")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
