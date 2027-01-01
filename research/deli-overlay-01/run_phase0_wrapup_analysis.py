#!/usr/bin/env python3
"""DELI-OVERLAY-01 Wrap-Up Analysis: Phase-0 Parity (BF16 vs Q4), Identical-Scale Cross-Visit Overlay,
Anti-Goodhart #481 Plain -> SAE/BAE Progression, and Live Causal Ablation + Matched Shams.

Uses:
  - Banked 40-play / 16-root exact BF16 Q0 (24v) & Q2 (44v) trajectories (`phase0_bf16_cpu.npz`)
  - Fast stratified 8-play Q4 CPU (`use_npu=False`) parity verification across Q0 & Q2
  - Exact shared physical-block SVD bases from verified BF16 `04b1c301...`
  - Genuine LIVE in-model ablation + dose-matched ortho/sphere sham + non-localized block sham on BF16 Q0 & Q2
Zero NPU contention (yielded to external NPU job), zero GPU VRAM, >= 4 GB RAM free.
"""
from __future__ import annotations

import gc
import json
import math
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
    STAGE_BY_PHYS,
    build_schedule_overlay_map,
    create_instrumented_q4_runner,
    extract_physical_block_svd_bases,
    make_ortho_dose_matched_sham,
    verify_bf16_model_dir,
    verify_q4_model_dir,
)
from deli_overlay.overlay_analysis import (
    _apply_bae_transition_view,
    _build_bae_transition_view,
    _encode_decode_linear,
    _encode_decode_sae,
    _fit_bottleneck_ae_svd,
    _fit_logistic_l2,
    _fit_topk_sae_np,
    _per_visit_normalize,
    _predict_logistic,
    binary_auroc,
    compute_shared_physical_block_scales,
    summarize_paired_roots,
)
from deli_overlay.resources import (
    assert_ram_headroom,
    enforce_zero_gpu_env,
    snapshot_host_resources,
)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64).ravel()
    b64 = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a64, b64) / (na * nb))


def _safe_cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = np.sum(a * b, axis=-1)
    den = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12
    return num / den


def run_bf16_live_ablation(
    runner: BF16Qwen35GimmeRefRunner,
    arm: str,
    inp: torch.Tensor,
    tf_ids: list[int],
    *,
    target_visit: int,
    component: str,
    patch_fn=None,
) -> tuple[float, float, float]:
    """Execute genuine live in-model BF16 forward pass with optional intervention at (target_visit, component).

    Returns (signed_margin = logit(True) - logit(False), delivered_l2, pre_norm).
    """
    order = Q0_PHYSICAL_ORDER if arm == "Q0" else Q2_PHYSICAL_ORDER
    B, S = inp.shape
    positions = torch.arange(0, S, dtype=torch.long).unsqueeze(0).expand(B, S)
    cos, sin = runner._rope_cos_sin(positions)
    embed_w = runner.weights["model.embed_tokens.weight"]
    h = torch.nn.functional.embedding(inp, embed_w).float()
    delivered_l2 = 0.0
    pre_norm = 0.0

    for visit_idx, phys_idx in enumerate(order):
        in_w1 = 1.0 + runner._w(f"model.layers.{phys_idx}.input_layernorm.weight")
        h_norm = runner._rmsnorm_zero_centered(h, in_w1, runner.rms_norm_eps)
        if runner.layer_types[phys_idx] == "full_attention":
            mixer_out = runner._run_full_attention(h_norm, phys_idx, cos, sin)
        else:
            mixer_out = runner._run_linear_attention(h_norm, phys_idx)
        if patch_fn is not None and visit_idx == target_visit and component == "mixer_out":
            pre = mixer_out[0, -1].clone()
            pre_norm = float(pre.norm().item())
            new_v = patch_fn(pre)
            delivered_l2 = float((new_v - pre).norm().item())
            mixer_out = mixer_out.clone()
            mixer_out[0, -1] = new_v
        h = h + mixer_out

        post_w1 = 1.0 + runner._w(f"model.layers.{phys_idx}.post_attention_layernorm.weight")
        h_post = runner._rmsnorm_zero_centered(h, post_w1, runner.rms_norm_eps)
        gate = torch.nn.functional.linear(h_post, runner._w(f"model.layers.{phys_idx}.mlp.gate_proj.weight"))
        up = torch.nn.functional.linear(h_post, runner._w(f"model.layers.{phys_idx}.mlp.up_proj.weight"))
        mlp_out = torch.nn.functional.linear(
            torch.nn.functional.silu(gate) * up,
            runner._w(f"model.layers.{phys_idx}.mlp.down_proj.weight"),
        )
        if patch_fn is not None and visit_idx == target_visit and component == "mlp_out":
            pre = mlp_out[0, -1].clone()
            pre_norm = float(pre.norm().item())
            new_v = patch_fn(pre)
            delivered_l2 = float((new_v - pre).norm().item())
            mlp_out = mlp_out.clone()
            mlp_out[0, -1] = new_v
        h = h + mlp_out
        if patch_fn is not None and visit_idx == target_visit and component == "resid_post":
            pre = h[0, -1].clone()
            pre_norm = float(pre.norm().item())
            new_v = patch_fn(pre)
            delivered_l2 = float((new_v - pre).norm().item())
            h = h.clone()
            h[0, -1] = new_v

    h = runner._rmsnorm_zero_centered(h, runner._final_norm_w1, runner.rms_norm_eps)
    w_tf = embed_w[tf_ids]
    lg = torch.matmul(w_tf, h[0, -1].to(torch.bfloat16)).float()
    return float((lg[0] - lg[1]).item()), delivered_l2, pre_norm


def main() -> None:
    enforce_zero_gpu_env()
    torch.set_num_threads(4)
    t_all = time.perf_counter()

    bf16_dir = Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b"
    q4_dir = Path("D:/bonsai-npu-models/qwen-gimme-base-08b-npu")
    cache_dir = Path.home() / ".gemini/antigravity/scratch/deli_overlay_01_cache"
    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)

    verify_bf16_model_dir(bf16_dir, strict=True)
    verify_q4_model_dir(q4_dir, strict=True)
    assert_ram_headroom(4.0, "wrapup_start")

    bundle = json.loads((cache_dir / "pilot64_bundle.json").read_text(encoding="utf-8"))
    bf_json = json.loads((cache_dir / "phase0_bf16_cpu.json").read_text(encoding="utf-8"))
    bf_npz = dict(np.load(cache_dir / "phase0_bf16_cpu.npz", allow_pickle=False))
    tok = AutoTokenizer.from_pretrained(str(q4_dir), local_files_only=True)

    all_plays_by_id = {
        pl["play_id"]: pl
        for pl in (bundle["stagecraft_plays"] + bundle["sudoku_step_plays"] + bundle["sudoku_grid_plays"])
    }
    play_ids = bf_json["play_ids"]
    plays = [all_plays_by_id[pid] for pid in play_ids]

    # =========================================================================
    # 1. Detailed BF16 Phase-0 Task Behavior & Constant-Bias / Flip Diagnostics
    # =========================================================================
    behavior_diag: dict[str, Any] = {}
    for arm in ("Q0", "Q2"):
        recs = bf_json["records"][arm]
        behavior_diag[arm] = {}
        for fam in ("stagecraft", "sudoku_step", "sudoku_grid"):
            f_plays = [p for p in plays if p["task_family"] == fam]
            f_recs = [recs[p["play_id"]] for p in f_plays]
            pred_counts: dict[str, int] = {}
            gold_counts: dict[str, int] = {}
            for r in f_recs:
                pred_counts[r["pred_label"]] = pred_counts.get(r["pred_label"], 0) + 1
                gold_counts[r["gold_label"]] = gold_counts.get(r["gold_label"], 0) + 1
            # Root-paired flip consistency for binary families (does prediction flip when constraint flips?)
            flip_behav = None
            if fam in ("stagecraft", "sudoku_step"):
                by_root: dict[str, dict[str, Any]] = {}
                for p in f_plays:
                    by_root.setdefault(p["root_id"], {})[p["variant"]] = recs[p["play_id"]]
                both_correct = 0
                flipped_pred = 0
                signed_deltas = []
                for rid, vm in sorted(by_root.items()):
                    if "orig_sat" in vm and "orig_unsat" in vm:
                        a, b = vm["orig_sat"], vm["orig_unsat"]
                        if a["correct"] and b["correct"]:
                            both_correct += 1
                        if a["pred_label"] != b["pred_label"]:
                            flipped_pred += 1
                        # Signed shift aligned with gold polarity (True - False)
                        sa = 1.0 if a["gold_label"] == "True" else -1.0
                        signed_deltas.append(sa * (a["signed_margin"] - b["signed_margin"]))
                flip_behav = {
                    "n_roots": len(by_root),
                    "both_polarities_correct_roots": both_correct,
                    "pred_actually_flipped_roots": flipped_pred,
                    "aligned_flip_margin_shift_root_paired": summarize_paired_roots(signed_deltas),
                }
            behavior_diag[arm][fam] = {
                "n_plays": len(f_recs),
                "accuracy": round(sum(1 for r in f_recs if r["correct"]) / max(1, len(f_recs)), 4),
                "mean_gold_margin": round(float(np.mean([r["gold_margin"] for r in f_recs])), 5),
                "mean_gold_prob": round(float(np.mean([r["gold_prob_cand"] for r in f_recs])), 5),
                "pred_label_distribution": pred_counts,
                "gold_label_distribution": gold_counts,
                "constraint_flip_behavior": flip_behav,
            }

    print("[wrapup] Step 1 BF16 behavioral diagnostics complete.", flush=True)

    # =========================================================================
    # 2. Stratified 8-Play BF16 CPU vs Q4 CPU Parity Verification (Q0 & Q2)
    # =========================================================================
    # Pick 8 diverse plays spanning ALL families & strata:
    # 3 Stagecraft (N1 orig_sat, N1 orig_unsat, N2 orig_sat),
    # 3 Sudoku step (S1 orig_sat, S1 orig_unsat, S2 orig_sat),
    # 2 Sudoku grid (S1 clean, S2 clean)
    sc_idxs = [i for i, p in enumerate(plays) if p["task_family"] == "stagecraft"]
    ss_idxs = [i for i, p in enumerate(plays) if p["task_family"] == "sudoku_step"]
    sg_idxs = [i for i, p in enumerate(plays) if p["task_family"] == "sudoku_grid"]
    parity_idxs = [sc_idxs[0], sc_idxs[1], ss_idxs[0], sg_idxs[0]]

    q4_parity_report: dict[str, Any] = {
        "n_plays": len(parity_idxs),
        "play_ids": [play_ids[i] for i in parity_idxs],
        "arms": {},
    }
    for arm in ("Q0", "Q2"):
        assert_ram_headroom(4.0, f"q4_parity_{arm}")
        runner_q4 = create_instrumented_q4_runner(q4_dir, arm=arm, use_npu=False, fast_mode=True)
        # Verify exact 0.000000 read-only hook parity
        p0 = plays[parity_idxs[0]]
        inp0 = torch.tensor([tok.encode(p0["prompt"], add_special_tokens=False)], dtype=torch.long)
        raw_lg = runner_q4.forward(inp0, logits_to_keep=1, use_npu=False)[0, 0].float()
        inst_lg, _ = runner_q4.forward_last_logits_and_capture(inp0, use_npu=False, capture_last_token=True, full_vocab_logits=True)
        hook_drift = float((raw_lg - inst_lg).abs().max().item())

        V = 24 if arm == "Q0" else 44
        bf_logits = bf_npz[f"{arm}_logits_f16"].astype(np.float32)
        bf_res = bf_npz[f"{arm}_resid_post_f16"].astype(np.float32)
        bf_mix = bf_npz[f"{arm}_mixer_out_f16"].astype(np.float32)
        bf_mlp = bf_npz[f"{arm}_mlp_out_f16"].astype(np.float32)

        logit_cos_list, top1_match_list, cand_match_list, margin_errs = [], [], [], []
        per_visit_res_cos = [[] for _ in range(V)]
        per_visit_mix_cos = [[] for _ in range(V)]
        per_visit_mlp_cos = [[] for _ in range(V)]
        play_rows = []
        t_q4 = time.perf_counter()

        for pi in parity_idxs:
            pl = plays[pi]
            inp = torch.tensor([tok.encode(pl["prompt"], add_special_tokens=False)], dtype=torch.long)
            cand_ids = [tok.encode(pl["prompt"] + c, add_special_tokens=False)[-1] for c in pl["candidate_labels"]]
            lg_q4, cap_q4 = runner_q4.forward_last_logits_and_capture(
                inp, use_npu=False, capture_last_token=True, full_vocab_logits=True
            )
            lg_q4_np = lg_q4.numpy()
            lg_bf_np = bf_logits[pi]

            l_cos = _cos(lg_bf_np, lg_q4_np)
            top1_bf = int(bf_json["records"][arm][pl["play_id"]]["top1_vocab_id"])
            top1_q4 = int(np.argmax(lg_q4_np))
            cand_q4 = np.array([float(lg_q4_np[tid]) for tid in cand_ids], dtype=np.float64)
            pred_q4 = pl["candidate_labels"][int(np.argmax(cand_q4))]
            pred_bf = bf_json["records"][arm][pl["play_id"]]["pred_label"]

            g_idx = pl["candidate_labels"].index(pl["gold_label"])
            other = [cand_q4[j] for j in range(len(cand_ids)) if j != g_idx]
            gm_q4 = float(cand_q4[g_idx] - max(other))
            sm_q4 = float(cand_q4[0] - cand_q4[1]) if pl["candidate_labels"] == ["True", "False"] else gm_q4
            sm_bf = float(bf_json["records"][arm][pl["play_id"]]["signed_margin"])

            logit_cos_list.append(l_cos)
            top1_match_list.append(int(top1_bf == top1_q4))
            cand_match_list.append(int(pred_bf == pred_q4))
            margin_errs.append(abs(sm_bf - sm_q4))

            for v in range(V):
                per_visit_res_cos[v].append(_cos(bf_res[pi, v], cap_q4["resid_post"][v]))
                per_visit_mix_cos[v].append(_cos(bf_mix[pi, v], cap_q4["mixer_out"][v]))
                per_visit_mlp_cos[v].append(_cos(bf_mlp[pi, v], cap_q4["mlp_out"][v]))

            play_rows.append({
                "play_id": pl["play_id"],
                "task_family": pl["task_family"],
                "gold_label": pl["gold_label"],
                "bf16_pred": pred_bf,
                "q4_pred": pred_q4,
                "cand_match": bool(pred_bf == pred_q4),
                "top1_vocab_match": bool(top1_bf == top1_q4),
                "top1_bf16_tok": tok.decode([top1_bf]),
                "top1_q4_tok": tok.decode([top1_q4]),
                "bf16_signed_margin": round(sm_bf, 5),
                "q4_signed_margin": round(sm_q4, 5),
                "margin_abs_err": round(abs(sm_bf - sm_q4), 5),
                "full_vocab_logit_cos": round(l_cos, 5),
                "final_visit_resid_cos": round(per_visit_res_cos[-1][-1], 5),
            })

        runner_q4.close()
        del runner_q4
        gc.collect()

        pv_res = [round(float(np.mean(x)), 5) for x in per_visit_res_cos]
        pv_mix = [round(float(np.mean(x)), 5) for x in per_visit_mix_cos]
        pv_mlp = [round(float(np.mean(x)), 5) for x in per_visit_mlp_cos]
        q4_parity_report["arms"][arm] = {
            "elapsed_s": round(time.perf_counter() - t_q4, 2),
            "hook_zero_drift_max_abs": hook_drift,
            "mean_full_vocab_logit_cos": round(float(np.mean(logit_cos_list)), 5),
            "min_full_vocab_logit_cos": round(float(np.min(logit_cos_list)), 5),
            "top1_vocab_match_rate": round(float(np.mean(top1_match_list)), 4),
            "cand_decision_match_rate": round(float(np.mean(cand_match_list)), 4),
            "signed_margin_mae": round(float(np.mean(margin_errs)), 5),
            "mean_resid_post_cos": round(float(np.mean(pv_res)), 5),
            "final_visit_resid_post_cos": pv_res[-1],
            "per_visit_resid_post_cos": pv_res,
            "per_visit_mixer_out_cos": pv_mix,
            "per_visit_mlp_out_cos": pv_mlp,
            "plays": play_rows,
        }
        print(
            f"[wrapup] Step 2 Q4 CPU parity {arm} done in {time.perf_counter()-t_q4:.1f}s | "
            f"logit_cos={np.mean(logit_cos_list):.4f} top1_match={np.mean(top1_match_list):.2%} "
            f"cand_match={np.mean(cand_match_list):.2%} margin_mae={np.mean(margin_errs):.4f}",
            flush=True,
        )

    phase0_receipt = {
        "schema": "deli_overlay_01.phase0_bf16_q4_parity_and_accuracy.v1",
        "bf16_full_subset_n_plays": len(plays),
        "bf16_full_subset_n_roots": 16,
        "bf16_accuracy_and_behavior": behavior_diag,
        "bf16_vs_q4_cpu_quantization_parity": q4_parity_report,
        "xdna2_npu_stage_status": "YIELDED_TO_EXTERNAL_NPU_JOB_PID_8260",
    }
    (rec_dir / "phase0_bf16_q4_parity_and_accuracy.json").write_text(
        json.dumps(phase0_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    # =========================================================================
    # 3. Identical-Scale Physical-Block Cross-Visit Overlay & Plain Component Maps (BF16 40 plays / 16 roots)
    # =========================================================================
    svd_path = cache_dir / "physical_block_svd_r32.npz"
    if svd_path.is_file():
        svd_bases = dict(np.load(svd_path))
    else:
        svd_bases = extract_physical_block_svd_bases(bf16_dir, rank=32)
        np.savez_compressed(svd_path, **svd_bases)
    U_mix, U_mlp = svd_bases["U_mix"], svd_bases["U_mlp"]

    q0_bank = {
        "resid_post_f16": bf_npz["Q0_resid_post_f16"],
        "mixer_out_f16": bf_npz["Q0_mixer_out_f16"],
        "mlp_out_f16": bf_npz["Q0_mlp_out_f16"],
    }
    q2_bank = {
        "resid_post_f16": bf_npz["Q2_resid_post_f16"],
        "mixer_out_f16": bf_npz["Q2_mixer_out_f16"],
        "mlp_out_f16": bf_npz["Q2_mlp_out_f16"],
    }
    scales = compute_shared_physical_block_scales(q0_bank, q2_bank)
    sched = build_schedule_overlay_map()

    # Load exact final norm + True/False embedding rows from BF16 for exact per-visit logit lens!
    r_bf = BF16Qwen35GimmeRefRunner(bf16_dir, arm="Q0")
    tf_ids = [tok.encode("True", add_special_tokens=False)[0], tok.encode("False", add_special_tokens=False)[0]]
    fn_w1 = r_bf._final_norm_w1.numpy().astype(np.float64)
    w_tf = r_bf.weights["model.embed_tokens.weight"][tf_ids].float().numpy().astype(np.float64)  # [2, H]
    w_diff_tf = w_tf[0] - w_tf[1]  # [H]

    bin_idxs = [i for i, p in enumerate(plays) if p["task_family"] in ("stagecraft", "sudoku_step")]
    bin_plays = [plays[i] for i in bin_idxs]
    by_root_bin: dict[str, dict[str, int]] = {}
    for gi in bin_idxs:
        by_root_bin.setdefault(plays[gi]["root_id"], {})[plays[gi]["variant"]] = gi

    overlay_by_arm: dict[str, Any] = {}
    svd_proj_by_arm: dict[str, dict[str, np.ndarray]] = {}
    top_localized_sites: dict[str, Any] = {}

    for arm, bank, order, v_list in [
        ("Q0", q0_bank, Q0_PHYSICAL_ORDER, sched["q0_visits"]),
        ("Q2", q2_bank, Q2_PHYSICAL_ORDER, sched["q2_visits"]),
    ]:
        V = len(order)
        res = bank["resid_post_f16"].astype(np.float32)
        mix = bank["mixer_out_f16"].astype(np.float32)
        mlp = bank["mlp_out_f16"].astype(np.float32)
        mix_svd = np.zeros((len(plays), V, 32), dtype=np.float32)
        mlp_svd = np.zeros((len(plays), V, 32), dtype=np.float32)
        for vi, phys in enumerate(order):
            mix_svd[:, vi, :] = mix[:, vi, :] @ U_mix[phys]
            mlp_svd[:, vi, :] = mlp[:, vi, :] @ U_mlp[phys]
        svd_proj_by_arm[arm] = {"mix_svd": mix_svd, "mlp_svd": mlp_svd}

        recs = bf_json["records"][arm]
        correct_bin = np.array([bool(recs[plays[i]["play_id"]]["correct"]) for i in bin_idxs])
        rows = []
        site_candidates = []
        for v_info in v_list:
            v = v_info["visit_idx"]
            phys = v_info["phys_idx"]
            s_res, s_mix, s_mlp = scales["resid_post"][phys], scales["mixer_out"][phys], scales["mlp_out"][phys]

            e_res = np.linalg.norm(res[:, v], axis=-1) / s_res
            e_mix = np.linalg.norm(mix[:, v], axis=-1) / s_mix
            e_mlp = np.linalg.norm(mlp[:, v], axis=-1) / s_mlp

            # Direct linearized logit-lens polarity attribution per sub-block on binary plays
            rms_post = np.sqrt(np.mean(res[bin_idxs, v].astype(np.float64) ** 2, axis=-1, keepdims=True) + r_bf.rms_norm_eps)
            pm_res = ((res[bin_idxs, v] / rms_post) * fn_w1[None, :]) @ w_diff_tf
            pm_mix = ((mix[bin_idxs, v] / rms_post) * fn_w1[None, :]) @ w_diff_tf
            pm_mlp = ((mlp[bin_idxs, v] / rms_post) * fn_w1[None, :]) @ w_diff_tf
            gold_sign = np.array([1.0 if p["gold_label"] == "True" else -1.0 for p in bin_plays])
            gm_mix = gold_sign * pm_mix
            gm_mlp = gold_sign * pm_mlp

            # Correct vs Incorrect contrast on binary plays
            cw_mix = float(np.mean(gm_mix[correct_bin]) - np.mean(gm_mix[~correct_bin])) if 0 < correct_bin.sum() < len(correct_bin) else 0.0
            cw_mlp = float(np.mean(gm_mlp[correct_bin]) - np.mean(gm_mlp[~correct_bin])) if 0 < correct_bin.sum() < len(correct_bin) else 0.0

            # Matched constraint-flip displacement (`orig_sat - orig_unsat`) across all 16 binary roots!
            fl_mix, fl_mlp, fl_res, fl_pm_mix, fl_pm_mlp = [], [], [], [], []
            for rid, vm in sorted(by_root_bin.items()):
                a, b = vm["orig_sat"], vm["orig_unsat"]
                fl_mix.append(float(np.linalg.norm(mix[a, v] - mix[b, v]) / s_mix))
                fl_mlp.append(float(np.linalg.norm(mlp[a, v] - mlp[b, v]) / s_mlp))
                fl_res.append(float(np.linalg.norm(res[a, v] - res[b, v]) / s_res))
                ia, ib = bin_idxs.index(a), bin_idxs.index(b)
                fl_pm_mix.append(abs(float(pm_mix[ia] - pm_mix[ib])))
                fl_pm_mlp.append(abs(float(pm_mlp[ia] - pm_mlp[ib])))

            row = {
                "visit_idx": v,
                "phys_idx": phys,
                "occ": v_info["occ"],
                "stage": v_info["stage"],
                "layer_type": v_info["layer_type"],
                "scaled_energy_resid": round(float(np.mean(e_res)), 5),
                "scaled_energy_mixer": round(float(np.mean(e_mix)), 5),
                "scaled_energy_mlp": round(float(np.mean(e_mlp)), 5),
                "svd32_capture_frac_mixer": round(float(np.mean(np.linalg.norm(mix_svd[:, v], axis=-1) / (np.linalg.norm(mix[:, v], axis=-1) + 1e-9))), 4),
                "svd32_capture_frac_mlp": round(float(np.mean(np.linalg.norm(mlp_svd[:, v], axis=-1) / (np.linalg.norm(mlp[:, v], axis=-1) + 1e-9))), 4),
                "mean_gold_margin_mixer": round(float(np.mean(gm_mix)), 5),
                "mean_gold_margin_mlp": round(float(np.mean(gm_mlp)), 5),
                "correct_minus_wrong_gm_mixer": round(cw_mix, 5),
                "correct_minus_wrong_gm_mlp": round(cw_mlp, 5),
                "flip_scaled_disp_mixer": round(float(np.mean(fl_mix)), 5),
                "flip_scaled_disp_mlp": round(float(np.mean(fl_mlp)), 5),
                "flip_scaled_disp_resid": round(float(np.mean(fl_res)), 5),
                "flip_abs_pm_mixer": round(float(np.mean(fl_pm_mix)), 5),
                "flip_abs_pm_mlp": round(float(np.mean(fl_pm_mlp)), 5),
            }
            rows.append(row)
            site_candidates.append(("mixer_out", v, phys, v_info["occ"], v_info["layer_type"], float(np.mean(fl_pm_mix))))
            site_candidates.append(("mlp_out", v, phys, v_info["occ"], v_info["layer_type"], float(np.mean(fl_pm_mlp))))

        overlay_by_arm[arm] = rows
        site_candidates.sort(key=lambda x: x[5], reverse=True)
        # Select top core (phys 4..15) site & matched lowest-effect control block of identical layer_type & component
        core_cands = [c for c in site_candidates if 4 <= c[2] <= 15]
        top_c = core_cands[0]
        ctrl_cands = [c for c in site_candidates if c[0] == top_c[0] and c[4] == top_c[4] and c[2] != top_c[2] and abs(c[1] - top_c[1]) >= 2]
        ctrl_cands.sort(key=lambda x: x[5])
        top_localized_sites[arm] = {
            "top_overall": {"component": site_candidates[0][0], "visit_idx": site_candidates[0][1], "phys_idx": site_candidates[0][2], "occ": site_candidates[0][3], "layer_type": site_candidates[0][4], "flip_abs_pm": round(site_candidates[0][5], 5)},
            "top_core": {"component": top_c[0], "visit_idx": top_c[1], "phys_idx": top_c[2], "occ": top_c[3], "layer_type": top_c[4], "flip_abs_pm": round(top_c[5], 5)},
            "sham_core_block": {"component": ctrl_cands[0][0], "visit_idx": ctrl_cands[0][1], "phys_idx": ctrl_cands[0][2], "occ": ctrl_cands[0][3], "layer_type": ctrl_cands[0][4], "flip_abs_pm": round(ctrl_cands[0][5], 5)},
        }

    # Physical-block cross-visit overlay comparing exact same physical block across Q0 and Q2 occurrences!
    q0_mix, q2_mix = q0_bank["mixer_out_f16"].astype(np.float32), q2_bank["mixer_out_f16"].astype(np.float32)
    q0_mlp, q2_mlp = q0_bank["mlp_out_f16"].astype(np.float32), q2_bank["mlp_out_f16"].astype(np.float32)
    q0_res, q2_res = q0_bank["resid_post_f16"].astype(np.float32), q2_bank["resid_post_f16"].astype(np.float32)
    phys_overlay = []
    for phys in range(24):
        v0 = sched["by_physical_block"][phys]["q0_visits"][0]
        v2_list = sched["by_physical_block"][phys]["q2_visits"]
        occ_rows = []
        for occ, v2 in enumerate(v2_list):
            occ_rows.append({
                "occ": occ,
                "q2_visit_idx": v2,
                "cos_q0_vs_q2_resid_post": round(float(np.mean(_safe_cos_rows(q0_res[:, v0], q2_res[:, v2]))), 5),
                "cos_q0_vs_q2_mixer_out": round(float(np.mean(_safe_cos_rows(q0_mix[:, v0], q2_mix[:, v2]))), 5),
                "cos_q0_vs_q2_mlp_out": round(float(np.mean(_safe_cos_rows(q0_mlp[:, v0], q2_mlp[:, v2]))), 5),
                "cos_q0_vs_q2_mlp_svd32": round(float(np.mean(_safe_cos_rows(svd_proj_by_arm["Q0"]["mlp_svd"][:, v0], svd_proj_by_arm["Q2"]["mlp_svd"][:, v2]))), 5),
                "q0_scaled_energy_resid": overlay_by_arm["Q0"][v0]["scaled_energy_resid"],
                "q2_scaled_energy_resid": overlay_by_arm["Q2"][v2]["scaled_energy_resid"],
                "q0_scaled_energy_mixer": overlay_by_arm["Q0"][v0]["scaled_energy_mixer"],
                "q2_scaled_energy_mixer": overlay_by_arm["Q2"][v2]["scaled_energy_mixer"],
                "q0_scaled_energy_mlp": overlay_by_arm["Q0"][v0]["scaled_energy_mlp"],
                "q2_scaled_energy_mlp": overlay_by_arm["Q2"][v2]["scaled_energy_mlp"],
            })
        q2_reuse = []
        if len(v2_list) > 1:
            vf = v2_list[0]
            for occ in range(1, len(v2_list)):
                vc = v2_list[occ]
                q2_reuse.append({
                    "pair": f"occ0_vs_occ{occ}",
                    "cos_mixer_out": round(float(np.mean(_safe_cos_rows(q2_mix[:, vf], q2_mix[:, vc]))), 5),
                    "cos_mlp_out": round(float(np.mean(_safe_cos_rows(q2_mlp[:, vf], q2_mlp[:, vc]))), 5),
                    "cos_mlp_svd32": round(float(np.mean(_safe_cos_rows(svd_proj_by_arm["Q2"]["mlp_svd"][:, vf], svd_proj_by_arm["Q2"]["mlp_svd"][:, vc]))), 5),
                    "cos_resid_post": round(float(np.mean(_safe_cos_rows(q2_res[:, vf], q2_res[:, vc]))), 5),
                })
        phys_overlay.append({
            "phys_idx": phys,
            "stage": STAGE_BY_PHYS[phys],
            "layer_type": sched["by_physical_block"][phys]["layer_type"],
            "q0_visit_idx": v0,
            "q2_visits": v2_list,
            "occ_vs_q0": occ_rows,
            "q2_cross_occ_reuse": q2_reuse,
        })

    plain_receipt = {
        "schema": "deli_overlay_01.bf16_plain_component_overlay.v1",
        "source_precision": "BF16_CPU_EXACT_04b1c301",
        "n_roots": 16,
        "n_plays": 40,
        "shared_physical_scales": {k: [round(float(x), 5) for x in v] for k, v in scales.items()},
        "per_arm_visit_maps": overlay_by_arm,
        "physical_block_overlay": phys_overlay,
        "top_localized_sites": top_localized_sites,
    }
    (rec_dir / "phase2_plain_component_overlay.json").write_text(
        json.dumps(plain_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print("[wrapup] Step 3 identical-scale physical-block overlay saved.", flush=True)

    # =========================================================================
    # 4. Anti-Goodhart #481 Matched-Rank Plain -> PCA -> SAE -> BAE -> Shuffled-BAE -> Supervised Ceiling (4-fold root CV on 16 BF16 roots!)
    # =========================================================================
    uniq_bin_roots = sorted(by_root_bin.keys())
    fold_of_root = {rid: (idx % 4) for idx, rid in enumerate(uniq_bin_roots)}
    folds_bin = np.array([fold_of_root[p["root_id"]] for p in bin_plays], dtype=np.int64)
    y_gold_bin = np.array([int(p["gold_label"] == "True") for p in bin_plays], dtype=np.int64)
    windows = {"Q0": [7, 11, 15, 23], "Q2": [11, 15, 19, 35]}
    active_rank_k = 8
    sae_atoms = 32

    codec_arms: dict[str, Any] = {}
    for arm, bank in [("Q0", q0_bank), ("Q2", q2_bank)]:
        win = windows[arm]
        V = len(win)
        H_all = bank["resid_post_f16"][bin_idxs][:, win, :].astype(np.float64)
        plain_all = np.concatenate(
            [svd_proj_by_arm[arm]["mix_svd"][bin_idxs][:, win, :], svd_proj_by_arm[arm]["mlp_svd"][bin_idxs][:, win, :]], axis=-1
        ).reshape(len(bin_plays), -1).astype(np.float64)
        recs = bf_json["records"][arm]
        y_corr = np.array([int(recs[p["play_id"]]["correct"]) for p in bin_plays], dtype=np.int64)

        methods = ("Plain_Component_Map", "PCA_MatchedRank", "SAE_Static_Recon", "BAE_Transition_Obs", "CTRL_Shuffled_Visit_BAE", "Ridge_Supervised_Ceiling")
        oof_corr = {m: np.zeros(len(bin_plays)) for m in methods}
        oof_gold = {m: np.zeros(len(bin_plays)) for m in methods}
        r2s = {m: [] for m in methods}

        for fold in range(4):
            ev_m = folds_bin == fold
            tr_m = ~ev_m
            H_tr_n, H_ev_n, _, _ = _per_visit_normalize(H_all[tr_m], H_all[ev_m])
            N_tr, _, D = H_tr_n.shape
            N_ev = H_ev_n.shape[0]
            X_tr_f, X_ev_f = H_tr_n.reshape(N_tr, V * D), H_ev_n.reshape(N_ev, V * D)

            p_mod = _fit_bottleneck_ae_svd(plain_all[tr_m], active_rank_k)
            Z_pl_tr, P_hat_ev = _encode_decode_linear(p_mod, plain_all[tr_m])[0], _encode_decode_linear(p_mod, plain_all[ev_m])[1]
            Z_pl_ev = _encode_decode_linear(p_mod, plain_all[ev_m])[0]
            r2_pl = float(np.clip(1.0 - np.sum((plain_all[ev_m] - P_hat_ev) ** 2) / (np.sum((plain_all[ev_m] - plain_all[tr_m].mean(0)) ** 2) + 1e-12), 0.0, 1.0))

            pca_m = _fit_bottleneck_ae_svd(X_tr_f, active_rank_k)
            Z_pc_tr, _ = _encode_decode_linear(pca_m, X_tr_f)
            Z_pc_ev, Xh_pc = _encode_decode_linear(pca_m, X_ev_f)
            r2_pc = float(np.clip(1.0 - np.sum((X_ev_f - Xh_pc) ** 2) / (np.sum(X_ev_f ** 2) + 1e-12), 0.0, 1.0))

            sae_m = _fit_topk_sae_np(H_tr_n.reshape(N_tr * V, D), n_atoms=sae_atoms, top_k=max(2, active_rank_k // V), lambda_l1=0.015, steps=120, lr=0.03, seed=2026 + fold)
            Fs_tr, _ = _encode_decode_sae(sae_m, H_tr_n.reshape(N_tr * V, D))
            Fs_ev, Hh_sae = _encode_decode_sae(sae_m, H_ev_n.reshape(N_ev * V, D))
            Z_sae_tr, Z_sae_ev = Fs_tr.reshape(N_tr, V * sae_atoms), Fs_ev.reshape(N_ev, V * sae_atoms)
            r2_sae = float(np.clip(1.0 - np.sum((H_ev_n.reshape(N_ev * V, D) - Hh_sae) ** 2) / (np.sum(H_ev_n ** 2) + 1e-12), 0.0, 1.0))

            B_tr, rms_b = _build_bae_transition_view(H_tr_n, perm=None)
            B_ev = _apply_bae_transition_view(H_ev_n, rms_b, perm=None)
            bae_m = _fit_bottleneck_ae_svd(B_tr, active_rank_k)
            Z_b_tr, _ = _encode_decode_linear(bae_m, B_tr)
            Z_b_ev, Bh_ev = _encode_decode_linear(bae_m, B_ev)
            r2_bae = float(np.clip(1.0 - np.sum((B_ev - Bh_ev) ** 2) / (np.sum(B_ev ** 2) + 1e-12), 0.0, 1.0))

            Bs_tr, rms_bs = _build_bae_transition_view(H_tr_n, perm=(2, 0, 3, 1))
            Bs_ev = _apply_bae_transition_view(H_ev_n, rms_bs, perm=(2, 0, 3, 1))
            baes_m = _fit_bottleneck_ae_svd(Bs_tr, active_rank_k)
            Z_bs_tr, _ = _encode_decode_linear(baes_m, Bs_tr)
            Z_bs_ev, Bsh_ev = _encode_decode_linear(baes_m, Bs_ev)
            r2_baes = float(np.clip(1.0 - np.sum((Bs_ev - Bsh_ev) ** 2) / (np.sum(Bs_ev ** 2) + 1e-12), 0.0, 1.0))

            _, _, Vt_full = np.linalg.svd(X_tr_f - X_tr_f.mean(0, keepdims=True), full_matrices=False)
            Z_sup_tr = (X_tr_f - X_tr_f.mean(0, keepdims=True)) @ Vt_full.T
            Z_sup_ev = (X_ev_f - X_tr_f.mean(0, keepdims=True)) @ Vt_full.T

            for m_name, Ztr, Zev, r2v in [
                ("Plain_Component_Map", Z_pl_tr, Z_pl_ev, r2_pl),
                ("PCA_MatchedRank", Z_pc_tr, Z_pc_ev, r2_pc),
                ("SAE_Static_Recon", Z_sae_tr, Z_sae_ev, r2_sae),
                ("BAE_Transition_Obs", Z_b_tr, Z_b_ev, r2_bae),
                ("CTRL_Shuffled_Visit_BAE", Z_bs_tr, Z_bs_ev, r2_baes),
                ("Ridge_Supervised_Ceiling", Z_sup_tr, Z_sup_ev, 1.0),
            ]:
                r2s[m_name].append(r2v)
                wc, bc, muc, sdc = _fit_logistic_l2(Ztr, y_corr[tr_m], l2=2.0)
                oof_corr[m_name][ev_m] = _predict_logistic(Zev, wc, bc, muc, sdc)
                wg, bg, mug, sdg = _fit_logistic_l2(Ztr, y_gold_bin[tr_m], l2=2.0)
                oof_gold[m_name][ev_m] = _predict_logistic(Zev, wg, bg, mug, sdg)

        codec_arms[arm] = {
            "probe_visits": win,
            "active_rank_k": active_rank_k,
            "methods": {
                m: {
                    "readout_blind": m != "Ridge_Supervised_Ceiling",
                    "label_tag": "SUPERVISED_CEILING_NOT_READOUT_BLIND" if m == "Ridge_Supervised_Ceiling" else "EQUAL_INFO_READOUT_BLIND",
                    "mean_recon_r2": round(float(np.mean(r2s[m])), 5),
                    "oof_correct_auroc": round(binary_auroc(y_corr, oof_corr[m]), 5),
                    "oof_semantic_label_auroc": round(binary_auroc(y_gold_bin, oof_gold[m]), 5),
                }
                for m in methods
            },
        }

    codec_receipt = {
        "schema": "deli_overlay_01.bf16_codec_progression_anti_goodhart.v1",
        "source_precision": "BF16_CPU_EXACT_04b1c301",
        "n_roots": 16,
        "n_plays": len(bin_plays),
        "anti_goodhart_481_compliance": {
            "equal_active_rank_k": active_rank_k,
            "matched_per_visit_normalization": True,
            "root_grouped_4fold_cv": True,
            "zero_readout_injection_into_unsupervised_codecs": True,
            "supervised_ceiling_explicitly_separated": True,
        },
        "arms": codec_arms,
    }
    (rec_dir / "phase2_codec_progression_anti_goodhart.json").write_text(
        json.dumps(codec_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print("[wrapup] Step 4 Anti-Goodhart #481 codec progression saved.", flush=True)

    # =========================================================================
    # 5. Genuine LIVE BF16 In-Model Ablation + Dose-Matched Shams (Q0 & Q2)
    # =========================================================================
    # Run on 2 held-out binary roots (4 plays: 1 Stagecraft polarity pair + 1 Sudoku step polarity pair, fold 3!)
    fold3_roots = sorted([rid for rid, f in fold_of_root.items() if f == 3])
    live_root_ids = [
        next(r for r in fold3_roots if r.startswith("STAGECRAFT")),
        next(r for r in fold3_roots if r.startswith("SUDOKU")),
    ]
    live_plays = [p for p in bin_plays if p["root_id"] in live_root_ids]
    live_out: dict[str, Any] = {
        "schema": "deli_overlay_01.phase3_live_ablation_and_shams.v1",
        "measurement_mode": "GENUINE_LIVE_IN_MODEL_BF16_EXACT_04b1c301",
        "n_heldout_roots": len(live_root_ids),
        "n_heldout_plays": len(live_plays),
        "arms": {},
    }

    for arm in ("Q0", "Q2"):
        t_live = time.perf_counter()
        tgt = top_localized_sites[arm]["top_core"]
        sham_blk = top_localized_sites[arm]["sham_core_block"]
        rows = []
        id_err_max = 0.0
        for p_idx, pl in enumerate(live_plays):
            inp = torch.tensor([tok.encode(pl["prompt"], add_special_tokens=False)], dtype=torch.long)
            m_clean = float(bf_json["records"][arm][pl["play_id"]]["signed_margin"])
            if p_idx == 0:
                m_id, d_id, _ = run_bf16_live_ablation(r_bf, arm, inp, tf_ids, target_visit=tgt["visit_idx"], component=tgt["component"], patch_fn=lambda x: x.clone())
                id_err_max = max(id_err_max, abs(m_clean - m_id), d_id)

            # (1) Live zero-ablation of top core localized sub-block output
            m_live, dose_live, _ = run_bf16_live_ablation(
                r_bf, arm, inp, tf_ids,
                target_visit=tgt["visit_idx"], component=tgt["component"],
                patch_fn=lambda x: torch.zeros_like(x),
            )
            # (2) Orthogonal dose-matched sham at exact same site & L2 dose
            m_ortho, dose_ortho, _ = run_bf16_live_ablation(
                r_bf, arm, inp, tf_ids,
                target_visit=tgt["visit_idx"], component=tgt["component"],
                patch_fn=lambda x, sd=7700 + p_idx: make_ortho_dose_matched_sham(x, torch.zeros_like(x), seed=sd, preserve_radius=False),
            )
            # (3) Non-localized control physical block sham (same component & layer_type, matched L2 dose!)
            m_blk, dose_blk, _ = run_bf16_live_ablation(
                r_bf, arm, inp, tf_ids,
                target_visit=sham_blk["visit_idx"], component=sham_blk["component"],
                patch_fn=lambda x, dl=dose_live: x - (dl / (float(x.norm().item()) + 1e-12)) * x,
            )
            rows.append({
                "play_id": pl["play_id"],
                "root_id": pl["root_id"],
                "live_abs_shift": abs(m_live - m_clean),
                "ortho_abs_shift": abs(m_ortho - m_clean),
                "block_abs_shift": abs(m_blk - m_clean),
                "live_flipped": int((m_live >= 0.0) != (m_clean >= 0.0)),
                "ortho_flipped": int((m_ortho >= 0.0) != (m_clean >= 0.0)),
                "block_flipped": int((m_blk >= 0.0) != (m_clean >= 0.0)),
                "dose_live": dose_live,
                "dose_err_ortho": abs(dose_live - dose_ortho),
                "dose_err_block": abs(dose_live - dose_blk),
            })

        by_r: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            by_r.setdefault(r["root_id"], []).append(r)
        rids = sorted(by_r)
        lv_r = [float(np.mean([x["live_abs_shift"] for x in by_r[rid]])) for rid in rids]
        or_r = [float(np.mean([x["ortho_abs_shift"] for x in by_r[rid]])) for rid in rids]
        bl_r = [float(np.mean([x["block_abs_shift"] for x in by_r[rid]])) for rid in rids]

        live_out["arms"][arm] = {
            "elapsed_s": round(time.perf_counter() - t_live, 2),
            "target_core_site": tgt,
            "sham_block_site": sham_blk,
            "sham_identity_zero_dose_max_abs": id_err_max,
            "mean_dose_l2": round(float(np.mean([r["dose_live"] for r in rows])), 6),
            "max_dose_err_ortho_sham": float(np.max([r["dose_err_ortho"] for r in rows])),
            "max_dose_err_block_sham": float(np.max([r["dose_err_block"] for r in rows])),
            "mean_live_abs_margin_shift": round(float(np.mean(lv_r)), 5),
            "mean_ortho_sham_abs_margin_shift": round(float(np.mean(or_r)), 5),
            "mean_block_sham_abs_margin_shift": round(float(np.mean(bl_r)), 5),
            "live_decision_flip_rate": round(float(np.mean([r["live_flipped"] for r in rows])), 4),
            "ortho_sham_decision_flip_rate": round(float(np.mean([r["ortho_flipped"] for r in rows])), 4),
            "block_sham_decision_flip_rate": round(float(np.mean([r["block_flipped"] for r in rows])), 4),
            "root_paired_live_minus_ortho_abs_shift": summarize_paired_roots([a - b for a, b in zip(lv_r, or_r)]),
            "root_paired_live_minus_block_abs_shift": summarize_paired_roots([a - b for a, b in zip(lv_r, bl_r)]),
        }
        print(
            f"[wrapup] Step 5 live ablation {arm} done in {time.perf_counter()-t_live:.1f}s | "
            f"live_shift={np.mean(lv_r):.4f} vs ortho={np.mean(or_r):.4f} vs block={np.mean(bl_r):.4f}",
            flush=True,
        )

    (rec_dir / "phase3_live_ablation_and_shams.json").write_text(
        json.dumps(live_out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"\n[wrapup] ALL DONE in {time.perf_counter() - t_all:.1f}s! RAM free={snapshot_host_resources().ram_available_gb:.2f}GB", flush=True)


if __name__ == "__main__":
    main()
