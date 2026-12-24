"""BAE-01 Bounded BF16 Pilot: Qualification, Stage-1 (Core vs Prelude/Coda), Training, Calibration & Dev Audit.

STRICT SEAL DISCIPLINE:
- Operates ONLY on `qual`, `train`, `cal`, and `dev` splits.
- NEVER loads, generates predictions on, or inspects `sealed_confirm`.
- Fits all matched-storage arms strictly on `train` (zero oracle labels).
- Calibrates split-conformal envelopes strictly on `cal`.
- Evaluates Stage-1 diagnostics and arm metrics on `dev`, saving fitted weights locally for
  exact locked replay on `sealed_confirm` after preregistration is hashed and committed.
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bae01.src.basil_bf16 import FrozenBasilBF16Harness
from mechinterp.bae01.src.pipeline import (
    _gpu_peak_vram_mib,
    _rss_gb,
    collect_split_trajectories,
    evaluate_readonly_probes_for_suite,
    evaluate_suite_on_split,
    extract_active_tensors,
    fit_budget_suite,
    run_qual_benchmark,
    sha256_json,
    strip_private_arrays,
)
from mechinterp.bae01.src.representations import (
    calibrate_split_conformal,
    evaluate_conformal_envelope,
)
from mechinterp.bae01.src.stage1_geometry import (
    compute_stage1_geometry_report,
    run_stage1_fork_and_amplification_probes,
)
from mechinterp.bae01.src.stats_eval import holm_bonferroni, paired_difference_stats
from mechinterp.bae01.src.tasks import generate_all_splits, verify_split_disjointness


def _cross_stage_sae_transfer(
    prelude_sae: Any,
    core_sae: Any,
    coda_sae: Any,
    dev_act: dict[str, Any],
) -> dict[str, Any]:
    """Measure cross-stage SAE transfer NMSE (raw and norm-matched) across Prelude, Core v3, and Coda."""
    mats = {
        "prelude": dev_act["prelude"].float(),
        "core_v0": dev_act["core"][:, 0, :].float(),
        "core_v3": dev_act["core"][:, 3, :].float(),
        "coda": dev_act["coda"].float(),
    }
    saes = {"prelude_sae": prelude_sae, "core_sae": core_sae, "coda_sae": coda_sae}
    src_rms = {
        "prelude_sae": float(mats["prelude"].pow(2).mean(dim=-1).sqrt().mean().item()),
        "core_sae": float(dev_act["core"].float().pow(2).mean(dim=-1).sqrt().mean().item()),
        "coda_sae": float(mats["coda"].pow(2).mean(dim=-1).sqrt().mean().item()),
    }
    raw_tbl: dict[str, dict[str, float]] = {}
    scaled_tbl: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for s_name, sae in saes.items():
            raw_tbl[s_name] = {}
            scaled_tbl[s_name] = {}
            for t_name, x in mats.items():
                x_hat = sae.reconstruct(x)
                nmse_raw = float((x_hat - x).pow(2).sum().item() / max(x.pow(2).sum().item(), 1e-12))
                raw_tbl[s_name][t_name] = round(nmse_raw, 5)
                # Norm-matched transfer: scale target to source RMS, reconstruct, scale back
                tgt_rms = float(x.pow(2).mean(dim=-1).sqrt().mean().item())
                scale = src_rms[s_name] / max(tgt_rms, 1e-8)
                x_hat_s = sae.reconstruct(x * scale) / scale
                nmse_sc = float((x_hat_s - x).pow(2).sum().item() / max(x.pow(2).sum().item(), 1e-12))
                scaled_tbl[s_name][t_name] = round(nmse_sc, 5)
    return {"raw_nmse": raw_tbl, "rms_matched_nmse": scaled_tbl}


def _top_pc(X: torch.Tensor) -> torch.Tensor:
    Xf = X.float().cpu()
    Xc = Xf - Xf.mean(dim=0, keepdim=True)
    _, _, V = torch.svd_lowrank(Xc, q=4, niter=3)
    return V[:, 0].contiguous()


def main() -> None:
    t_start = time.perf_counter()
    bae_dir = ROOT / "mechinterp" / "bae01"
    res_dir = bae_dir / "results"
    local_ckpt_dir = Path(
        os.environ.get(
            "BAE01_LOCAL_CACHE",
            r"D:\bae01_pilot_models" if Path(r"D:\\").exists() else r"C:\Users\patri\.cache\bae01_pilot_models",
        )
    )
    res_dir.mkdir(parents=True, exist_ok=True)
    local_ckpt_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[BAE-01 Pilot] Loading frozen BF16 Basil-1B on {device}...", flush=True)
    harness = FrozenBasilBF16Harness(device=device, verify_sha256=True)
    custody = harness.custody_record()
    print(f"[BAE-01 Pilot] Loaded. VRAM={_gpu_peak_vram_mib()} MiB, RSS={_rss_gb()} GB", flush=True)

    # Generate all disjoint splits (STRICTLY NEVER ACCESS splits["sealed_confirm"] in this script!)
    splits = generate_all_splits()
    split_manifest = verify_split_disjointness(splits)

    # ------------------------------------------------------------------
    # Phase 0: Task Qualification on `qual` (18 items)
    # ------------------------------------------------------------------
    print("[BAE-01 Pilot] Phase 0: Running task qualification on `qual` (18 items)...", flush=True)
    qual_res = run_qual_benchmark(harness, splits["qual"], candidate_steps=(16, 32))
    print(f"[BAE-01 Pilot] Qual summary: steps_16={qual_res['steps_16']['accuracy_by_domain']} ({qual_res['steps_16']['overall_accuracy']}), "
          f"steps_32={qual_res['steps_32']['accuracy_by_domain']} ({qual_res['steps_32']['overall_accuracy']})", flush=True)

    # Pick diffusion_steps=16 unless 32 is strictly much better (> +8pp overall)
    if qual_res["steps_32"]["overall_accuracy"] > qual_res["steps_16"]["overall_accuracy"] + 0.08:
        diffusion_steps = 32
        capture_steps_train = (0, 5, 10, 15, 21, 25, 28, 31)
        capture_steps_eval = (0, 10, 21, 31)
    else:
        diffusion_steps = 16
        capture_steps_train = (0, 3, 5, 7, 10, 12, 14, 15)
        capture_steps_eval = (0, 5, 10, 15)
    eval_step_pos_in_train = [capture_steps_train.index(s) for s in capture_steps_eval]
    print(f"[BAE-01 Pilot] Selected diffusion_steps={diffusion_steps}, eval_capture={capture_steps_eval}", flush=True)

    # ------------------------------------------------------------------
    # Phase 1: Collect read-only trajectories for train, cal, dev
    # ------------------------------------------------------------------
    print("[BAE-01 Pilot] Phase 1: Collecting read-only BF16 trajectories (train, cal, dev)...", flush=True)
    train_col = collect_split_trajectories(
        harness, splits["train"], split_name="train",
        diffusion_steps=diffusion_steps, capture_steps=capture_steps_train,
    )
    cal_col = collect_split_trajectories(
        harness, splits["cal"], split_name="cal",
        diffusion_steps=diffusion_steps, capture_steps=capture_steps_eval,
    )
    dev_col = collect_split_trajectories(
        harness, splits["dev"], split_name="dev",
        diffusion_steps=diffusion_steps, capture_steps=capture_steps_eval,
    )
    print(
        f"[BAE-01 Pilot] Collected train({train_col.elapsed_s}s), cal({cal_col.elapsed_s}s), dev({dev_col.elapsed_s}s). "
        f"Peak VRAM={_gpu_peak_vram_mib()} MiB, RSS={_rss_gb()} GB",
        flush=True,
    )

    train_act = extract_active_tensors(train_col, active_window=12)  # 108 * 8 * 12 = 10,368 trajectories!
    dev_act = extract_active_tensors(dev_col, active_window=8)       # 72 * 4 * 8 = 2,304 trajectories

    # ------------------------------------------------------------------
    # Phase 2: Stage-1 Structural Diagnostic (Does Core differ from Prelude & Coda?)
    # ------------------------------------------------------------------
    print("[BAE-01 Pilot] Phase 2: Stage-1 diagnostic (Core vs Prelude vs Coda)...", flush=True)
    stage1_geom = compute_stage1_geometry_report(
        dev_act["prelude"], dev_act["core"], dev_act["coda"], dev_act["core_grid"],
        meta_diff_steps=dev_act["diff_steps"],
    )

    # Fork sensitivity & anisotropic readout amplification on 12 dev items (4 per domain) x 2 diff steps = 24 blocks
    probe_indices = [0, 1, 2, 3, 24, 25, 26, 27, 48, 49, 50, 51]
    probe_records = []
    for idx in probe_indices:
        it = dev_col.items[idx]
        _, cache = harness.build_clean_prefix_cache(it.prompt, think=False, seed_tag=it.item_id)
        for s_idx in (1, len(capture_steps_eval) - 1):
            probe_records.append({
                "item_id": it.item_id,
                "cap": dev_col.captures_per_item[idx][s_idx],
                "block_index": dev_col.block_indices[idx],
                "cache": cache,
            })

    prelude_pc1 = _top_pc(train_act["prelude"])
    core_pc1s = [_top_pc(train_act["core"][:, r, :]) for r in range(4)]
    coda_pc1 = _top_pc(train_act["coda"])
    stage1_probes = run_stage1_fork_and_amplification_probes(
        harness, probe_records,
        prelude_pc1=prelude_pc1, core_pc1s=core_pc1s, coda_pc1=coda_pc1,
        rel_eps=0.05, seed=20261224,
    )
    del probe_records

    # Compute unsupervised frozen-model Core observability Gramian basis on 18 train items (6 per domain)
    print("[BAE-01 Pilot] Computing unsupervised frozen-model Core observability Gramian G_{3,0}...", flush=True)
    gram_indices = list(range(0, 6)) + list(range(36, 42)) + list(range(72, 78))
    gram_ctx = []
    for idx in gram_indices:
        it = train_col.items[idx]
        _, cache = harness.build_clean_prefix_cache(it.prompt, think=False, seed_tag=it.item_id)
        # Use mid & late diffusion steps (indices 3 and 7 of 8)
        for s_idx in (3, 7):
            gram_ctx.append((train_col.captures_per_item[idx][s_idx], train_col.block_indices[idx], cache))
    t_g0 = time.perf_counter()
    sens_basis_core = harness.compute_frozen_core_observability_basis(gram_ctx, rank=64, n_sketches_per_block=4)
    gram_time_s = round(time.perf_counter() - t_g0, 3)
    del gram_ctx
    torch.save(sens_basis_core, local_ckpt_dir / "sens_basis_core_r64.pt")
    print(f"[BAE-01 Pilot] Core observability Gramian computed in {gram_time_s}s. Peak VRAM={_gpu_peak_vram_mib()} MiB", flush=True)

    # ------------------------------------------------------------------
    # Phase 3: Fit & Evaluate Matched-Budget Suites (Tight 256 B & Medium 512 B)
    # ------------------------------------------------------------------
    budgets = [
        ("tight_256B", 16, 4096),   # 64 B/single, 256 B/4-visit traj (64x compression)
        ("med_512B", 32, 4096),     # 128 B/single, 512 B/4-visit traj (32x compression)
    ]
    alpha_conformal = 0.10
    eps_grid_tv = (0.05, 0.10, 0.15, 0.25)

    pilot_by_budget: dict[str, Any] = {}
    stage1_cross_transfer: dict[str, Any] = {}

    # Evaluate train subset (36 items, 12 per domain) to fit conformal affine predictor strictly on train
    train_sub_idx = list(range(0, 12)) + list(range(36, 48)) + list(range(72, 84))
    train_sub_col = type(train_col)(
        split_name="train_sub_conformal",
        items=[train_col.items[i] for i in train_sub_idx],
        diffusion_steps=train_col.diffusion_steps,
        capture_steps=capture_steps_eval,
        prelude_h=train_col.prelude_h[train_sub_idx][:, eval_step_pos_in_train],
        core_visits=train_col.core_visits[train_sub_idx][:, eval_step_pos_in_train],
        coda_h=train_col.coda_h[train_sub_idx][:, eval_step_pos_in_train],
        clean_grades=[train_col.clean_grades[i] for i in train_sub_idx],
        decoded_texts=[train_col.decoded_texts[i] for i in train_sub_idx],
        active_lens=[train_col.active_lens[i] for i in train_sub_idx],
        captures_per_item=[[train_col.captures_per_item[i][j] for j in eval_step_pos_in_train] for i in train_sub_idx],
        block_indices=[train_col.block_indices[i] for i in train_sub_idx],
        clean_top1_margin=train_col.clean_top1_margin[train_sub_idx][:, eval_step_pos_in_train],
        clean_entropy=train_col.clean_entropy[train_sub_idx][:, eval_step_pos_in_train],
        elapsed_s=0.0,
    )

    for b_name, k_pv, dict_sz in budgets:
        print(f"[BAE-01 Pilot] Fitting matched budget `{b_name}` (k={k_pv}/visit, M={dict_sz})...", flush=True)
        suite = fit_budget_suite(
            train_act,
            k_per_visit=k_pv,
            dict_size=dict_sz,
            sens_basis_core=sens_basis_core,
            sae_steps=1400,
            bae_steps=700,
            device=device,
            seed=20261224 + k_pv,
        )
        # Save fitted models locally for exact locked replay on `sealed_confirm`
        torch.save(
            {
                "budget_name": b_name,
                "k_per_visit": k_pv,
                "dict_size": dict_sz,
                "diffusion_steps": diffusion_steps,
                "capture_steps_eval": capture_steps_eval,
                "models": suite["models"],
                "accounts": {k: v.to_dict() for k, v in suite["accounts"].items()},
                "fit_logs": suite["fit_logs"],
            },
            local_ckpt_dir / f"suite_{b_name}.pt",
        )

        # Stage-1 cross-stage SAE transfer diagnostic
        stage1_cross_transfer[b_name] = _cross_stage_sae_transfer(
            suite["models"]["prelude_sae"],
            suite["models"]["core_sae_per_visit"],
            suite["models"]["coda_sae"],
            dev_act,
        )

        print(f"[BAE-01 Pilot] Evaluating `{b_name}` on train_sub, cal (72 items), and dev (72 items)...", flush=True)
        eval_tr = evaluate_suite_on_split(
            harness, suite, train_sub_col, active_window=8, eval_continuation_items=0, eval_full_decode=False
        )
        eval_cal = evaluate_suite_on_split(
            harness, suite, cal_col, active_window=8, eval_continuation_items=0, eval_full_decode=False
        )
        eval_dev = evaluate_suite_on_split(
            harness, suite, dev_col, active_window=8, eval_continuation_items=18, eval_full_decode=True
        )
        probes_dev = evaluate_readonly_probes_for_suite(suite, train_act, dev_act)

        # Split-conformal calibration (strictly train_sub -> cal -> dev) identically for EVERY arm!
        conformal_envelopes: dict[str, Any] = {}
        conformal_dev_eval: dict[str, Any] = {}
        for arm in suite["models"].keys():
            env = calibrate_split_conformal(
                eval_tr[arm]["_root_arrays"]["root_cert_mean"],
                eval_tr[arm]["_root_arrays"]["root_tv_mean"],
                eval_cal[arm]["_root_arrays"]["root_cert_mean"],
                eval_cal[arm]["_root_arrays"]["root_tv_mean"],
                alpha=alpha_conformal,
            )
            conformal_envelopes[arm] = env.to_dict()
            conformal_dev_eval[arm] = evaluate_conformal_envelope(
                env,
                eval_dev[arm]["_root_arrays"]["root_cert_mean"],
                eval_dev[arm]["_root_arrays"]["root_tv_mean"],
                eps_bounds=eps_grid_tv,
                beta=0.05,
            )
        # Save calibrated conformal envelopes alongside models for locked sealed evaluation!
        torch.save(conformal_envelopes, local_ckpt_dir / f"conformal_{b_name}.pt")

        # Paired dev comparisons for Core BAE vs every Core baseline (independent roots, Holm-Bonferroni)
        core_baselines = [
            "core_sae_per_visit",
            "core_pca_per_visit",
            "core_pca_traj",
            "core_rnd_haar",
            "core_rnd_sparse",
            "core_bae_nogramian",
        ]
        paired_tv: dict[str, Any] = {}
        paired_linf: dict[str, Any] = {}
        paired_flip: dict[str, Any] = {}
        pvals_tv: dict[str, float] = {}
        for base in core_baselines:
            st_tv = paired_difference_stats(
                eval_dev["core_bae"]["_root_arrays"]["root_tv_mean"],
                eval_dev[base]["_root_arrays"]["root_tv_mean"],
            )
            st_li = paired_difference_stats(
                eval_dev["core_bae"]["_root_arrays"]["root_linf_mean"],
                eval_dev[base]["_root_arrays"]["root_linf_mean"],
            )
            st_fl = paired_difference_stats(
                eval_dev["core_bae"]["_root_arrays"]["root_verdict_flip"],
                eval_dev[base]["_root_arrays"]["root_verdict_flip"],
            )
            paired_tv[f"core_bae_vs_{base}"] = st_tv
            paired_linf[f"core_bae_vs_{base}"] = st_li
            paired_flip[f"core_bae_vs_{base}"] = st_fl
            if base != "core_bae_nogramian":
                pvals_tv[f"core_bae_vs_{base}"] = st_tv["wilcoxon_p"]

        pilot_by_budget[b_name] = {
            "single_bytes": suite["single_bytes"],
            "traj_bytes": suite["traj_bytes"],
            "k_per_visit": k_pv,
            "dict_size": dict_sz,
            "dev_arms": strip_private_arrays(eval_dev),
            "dev_readonly_probes": probes_dev,
            "conformal_envelopes_from_cal": conformal_envelopes,
            "dev_conformal_eval": conformal_dev_eval,
            "dev_paired_root_tv": paired_tv,
            "dev_paired_root_tv_holm_p": holm_bonferroni(pvals_tv),
            "dev_paired_root_linf": paired_linf,
            "dev_paired_root_oracle_flip": paired_flip,
        }

    harness.assert_frozen()

    # Clean summary of native BF16 clean accuracy on train/cal/dev
    def _clean_acc_summary(col):
        by_dom: dict[str, list[int]] = {}
        for g in col.clean_grades:
            by_dom.setdefault(g["domain"], []).append(1 if g["correct"] else 0)
        all_c = [1 if g["correct"] else 0 for g in col.clean_grades]
        return {
            "n_items": len(col.items),
            "overall": round(float(np.mean(all_c)), 4),
            "by_domain": {d: round(float(np.mean(v)), 4) for d, v in sorted(by_dom.items())},
        }

    stage1_receipt = {
        "schema": "BAE-01/stage1-core-vs-prelude-coda/v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "custody": custody,
        "diffusion_steps": diffusion_steps,
        "capture_steps_eval": list(capture_steps_eval),
        "geometry_and_variance": stage1_geom,
        "fork_and_amplification": stage1_probes,
        "cross_stage_sae_transfer": stage1_cross_transfer,
    }
    stage1_receipt["receipt_sha256"] = sha256_json(stage1_receipt)
    (res_dir / "stage1_core_vs_prelude_coda.json").write_text(json.dumps(stage1_receipt, indent=2), encoding="utf-8")

    pilot_receipt = {
        "schema": "BAE-01/bf16-pilot-dev-receipt/v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "sealed_confirm_touched": False,
        "custody": custody,
        "split_manifest": split_manifest,
        "qual_benchmark": qual_res,
        "selected_diffusion_steps": diffusion_steps,
        "capture_steps_train": list(capture_steps_train),
        "capture_steps_eval": list(capture_steps_eval),
        "clean_accuracy": {
            "train": _clean_acc_summary(train_col),
            "cal": _clean_acc_summary(cal_col),
            "dev": _clean_acc_summary(dev_col),
        },
        "gramian_compute_s": gram_time_s,
        "budgets": pilot_by_budget,
        "resource_telemetry": {
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
            "peak_gpu_vram_mib": _gpu_peak_vram_mib(),
            "final_host_rss_gb": _rss_gb(),
        },
    }
    pilot_receipt["receipt_sha256"] = sha256_json(pilot_receipt)
    (res_dir / "pilot_dev_receipt.json").write_text(json.dumps(pilot_receipt, indent=2), encoding="utf-8")

    print(
        f"[BAE-01 Pilot] COMPLETE in {pilot_receipt['resource_telemetry']['total_elapsed_s']}s. "
        f"Peak VRAM={pilot_receipt['resource_telemetry']['peak_gpu_vram_mib']} MiB, "
        f"RSS={pilot_receipt['resource_telemetry']['final_host_rss_gb']} GB. "
        f"Stage-1 SHA={stage1_receipt['receipt_sha256'][:12]}, Pilot SHA={pilot_receipt['receipt_sha256'][:12]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
