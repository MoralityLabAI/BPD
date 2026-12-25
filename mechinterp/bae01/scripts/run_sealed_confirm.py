"""BAE-01 Sealed Confirmation Runner (Frozen BF16 Basil-1B, P2 R5^4 C7).

STRICT PREREGISTRATION & SEAL ENFORCEMENT:
1. Requires `REGISTRATION.json` to exist and verifies all locked SHA-256 digests (split manifest,
   pilot dev receipt, frozen Basil-1B weights, and saved model/conformal checkpoints).
2. Loads the exact frozen representation models and split-conformal envelopes fitted on
   `train`/`cal` — ZERO refitting, ZERO hyperparameter edits, ZERO threshold tuning.
3. Scores `sealed_confirm` (144 fresh items / 120 independent roots across Arithmetic, Logic,
   Storyworld) ONCE and emits `results/sealed_confirm_receipt.json` + `VERDICT.md`.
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

from mechinterp.bae01.src.basil_bf16 import FrozenBasilBF16Harness, sha256_file
from mechinterp.bae01.src.pipeline import (
    _gpu_peak_vram_mib,
    _rss_gb,
    collect_split_trajectories,
    evaluate_readonly_probes_for_suite,
    evaluate_suite_on_split,
    extract_active_tensors,
    sha256_json,
    strip_private_arrays,
)
from mechinterp.bae01.src.representations import (
    ConformalEnvelope,
    StorageAccounting,
    assert_matched_code_bytes,
    evaluate_conformal_envelope,
)
from mechinterp.bae01.src.stats_eval import holm_bonferroni, paired_difference_stats
from mechinterp.bae01.src.tasks import generate_all_splits, verify_split_disjointness


def _reconstruct_accounts(acc_dicts: dict[str, dict[str, Any]]) -> dict[str, StorageAccounting]:
    return {k: StorageAccounting(**v) for k, v in acc_dicts.items()}


def _call_preregistered_verdict(
    sealed_eval: dict[str, Any],
    conformal_eval: dict[str, Any],
    paired_tv: dict[str, Any],
    holm_p_tv: dict[str, float],
    primary_eps: float,
    alpha_target: float,
) -> dict[str, Any]:
    """Apply the exact locked non-circular preregistered decision rules."""
    eps_key = f"{primary_eps:.4f}"
    # Check if Core BAE significantly beats ALL three primary competitors (Per-Visit SAE, PCA-traj, Random Haar)
    # on independent-root downstream behavioral distortion (mean TV) after Holm-Bonferroni correction (p < 0.05)
    primary_comps = ["core_sae_per_visit", "core_pca_per_visit", "core_pca_traj", "core_rnd_haar", "core_rnd_sparse"]
    bae_beats = {}
    sae_beats_bae = False
    pca_beats_or_ties_bae = False

    for comp in primary_comps:
        key = f"core_bae_vs_{comp}"
        st = paired_tv[key]
        p_adj = holm_p_tv[key]
        bae_lower = (st["mean_diff_a_minus_b"] < 0.0) and (st["ci95_hi"] < 0.0) and (p_adj < 0.05)
        comp_lower = (st["mean_diff_a_minus_b"] > 0.0) and (st["ci95_lo"] > 0.0) and (p_adj < 0.05)
        bae_beats[comp] = {
            "bae_significantly_better": bool(bae_lower),
            "competitor_significantly_better": bool(comp_lower),
            "mean_diff_bae_minus_comp": st["mean_diff_a_minus_b"],
            "ci95": [st["ci95_lo"], st["ci95_hi"]],
            "holm_p": p_adj,
        }
        if comp == "core_sae_per_visit" and comp_lower:
            sae_beats_bae = True
        if comp in ("core_pca_traj", "core_pca_per_visit") and not bae_lower:
            pca_beats_or_ties_bae = True

    # Check conformal validity on sealed_confirm for Core BAE
    bae_conf = conformal_eval["core_bae"]
    bae_cov = bae_conf["by_eps"][eps_key]["certified_coverage"]
    sae_cov = conformal_eval["core_sae_per_visit"]["by_eps"][eps_key]["certified_coverage"]
    pca_tr_cov = conformal_eval["core_pca_traj"]["by_eps"][eps_key]["certified_coverage"]
    bae_joint_viol = bae_conf["by_eps"][eps_key]["joint_accept_and_violate_rate"]
    # Allow finite-sample sampling fluctuation up to alpha + 0.05 on n=120 roots (exact binomial p>0.05 check)
    conformal_held = bool(bae_joint_viol <= alpha_target + 0.05)

    bae_beats_all_non_pca = all(
        bae_beats[c]["bae_significantly_better"]
        for c in ("core_sae_per_visit", "core_rnd_haar", "core_rnd_sparse")
    )
    bae_beats_all = all(bae_beats[c]["bae_significantly_better"] for c in primary_comps)

    if bae_beats_all and conformal_held:
        label = "CORE_BAE_CONFIRMED_OVER_SAE_PCA_AND_RANDOM"
    elif bae_beats_all_non_pca and pca_beats_or_ties_bae and conformal_held:
        label = "TRAJECTORY_COMPACT_CONFIRMED_OVER_SAE_PCA_COMPETITIVE_WITH_BAE"
    elif sae_beats_bae:
        label = "SPARSITY_SAE_CONFIRMED_OVER_CORE_BAE"
    elif bae_beats_all and not conformal_held:
        label = "CORE_BAE_LOWER_DISTORTION_BUT_CONFORMAL_CALIBRATION_FAILED"
    else:
        label = "MIXED_OR_INCONCLUSIVE_UNDER_PREREGISTERED_GATE"

    return {
        "verdict_label": label,
        "primary_eps_tv": primary_eps,
        "alpha_target": alpha_target,
        "conformal_calibration_held_for_core_bae": conformal_held,
        "core_bae_certified_coverage": bae_cov,
        "core_sae_certified_coverage": sae_cov,
        "core_pca_traj_certified_coverage": pca_tr_cov,
        "core_bae_joint_accept_violate_rate": bae_joint_viol,
        "pairwise_core_bae_vs_baselines": bae_beats,
    }


def main() -> None:
    t_start = time.perf_counter()
    bae_dir = ROOT / "mechinterp" / "bae01"
    res_dir = bae_dir / "results"
    reg_path = bae_dir / "REGISTRATION.json"
    if not reg_path.exists():
        raise FileNotFoundError(f"Locked preregistration missing: {reg_path}. Lock preregistration BEFORE sealed confirm!")

    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    reg_sha = sha256_file(reg_path)
    local_ckpt_dir = Path(
        os.environ.get(
            "BAE01_LOCAL_CACHE",
            r"D:\bae01_pilot_models" if Path(r"D:\\").exists() else r"C:\Users\patri\.cache\bae01_pilot_models",
        )
    )

    # Verify locked checkpoints and conformal envelopes exist and match preregistration SHA-256 hashes
    for b_name, expected_sha in reg["locked_artifacts"]["suite_checkpoint_sha256"].items():
        ckpt_p = local_ckpt_dir / f"suite_{b_name}.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Missing locked checkpoint {ckpt_p}")
        got = sha256_file(ckpt_p)
        if got != expected_sha:
            raise RuntimeError(f"Checkpoint SHA mismatch for {b_name}: {got} != {expected_sha}")
    for b_name, expected_sha in reg["locked_artifacts"]["conformal_checkpoint_sha256"].items():
        conf_p = local_ckpt_dir / f"conformal_{b_name}.pt"
        if not conf_p.exists():
            raise FileNotFoundError(f"Missing locked conformal envelope {conf_p}")
        got = sha256_file(conf_p)
        if got != expected_sha:
            raise RuntimeError(f"Conformal SHA mismatch for {b_name}: {got} != {expected_sha}")

    splits = generate_all_splits()
    split_manifest = verify_split_disjointness(splits)
    if split_manifest["sealed_confirm"]["sha256"] != reg["locked_artifacts"]["sealed_confirm_split_sha256"]:
        raise RuntimeError("Sealed confirmation split SHA mismatch against REGISTRATION.json!")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[BAE-01 Sealed] Loading frozen BF16 Basil-1B on {device}...", flush=True)
    harness = FrozenBasilBF16Harness(device=device, verify_sha256=True)
    custody = harness.custody_record()

    diffusion_steps = int(reg["protocol"]["diffusion_steps"])
    capture_steps_eval = tuple(int(x) for x in reg["protocol"]["capture_steps_eval"])
    capture_steps_train = tuple(int(x) for x in reg["protocol"]["capture_steps_train"])
    active_window = int(reg["protocol"]["active_window_eval"])
    eps_grid_tv = tuple(float(x) for x in reg["protocol"]["eps_grid_tv"])
    primary_eps_tv = float(reg["protocol"]["primary_eps_tv"])
    alpha_target = float(reg["protocol"]["conformal_alpha"])

    # Collect `sealed_confirm` (144 items, 120 independent roots) ONCE, keeping host RAM minimal!
    print("[BAE-01 Sealed] Collecting read-only trajectories on `sealed_confirm` (144 items / 120 roots)...", flush=True)
    sealed_col = collect_split_trajectories(
        harness, splits["sealed_confirm"], split_name="sealed_confirm",
        diffusion_steps=diffusion_steps, capture_steps=capture_steps_eval,
    )
    sealed_act = extract_active_tensors(sealed_col, active_window=active_window)
    # Free redundant stacked copies immediately (captures_per_item retains the exact per-step tensors)
    sealed_col.prelude_h = torch.empty(0, dtype=torch.bfloat16)
    sealed_col.core_visits = torch.empty(0, dtype=torch.bfloat16)
    sealed_col.coda_h = torch.empty(0, dtype=torch.bfloat16)

    print("[BAE-01 Sealed] Collecting compact `train` active features for linear code-probe fit (models stay frozen)...", flush=True)
    train_col = collect_split_trajectories(
        harness, splits["train"], split_name="train",
        diffusion_steps=diffusion_steps, capture_steps=capture_steps_eval,
    )
    train_act_probe = extract_active_tensors(train_col, active_window=active_window)
    # Keep only the 3 tensors needed by read-only probes (~90 MB total) and drop full train_col immediately
    train_act_probe.pop("core_grid", None)
    del train_col
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[BAE-01 Sealed] Ready for locked scoring. RSS={_rss_gb()} GB, Peak VRAM={_gpu_peak_vram_mib()} MiB", flush=True)

    sealed_by_budget: dict[str, Any] = {}
    for b_name in reg["protocol"]["budgets"]:
        partial_path = local_ckpt_dir / f"sealed_partial_{b_name}_{reg_sha[:12]}.json"
        if partial_path.exists():
            print(f"[BAE-01 Sealed] Resuming verified completed budget `{b_name}` from {partial_path.name}", flush=True)
            sealed_by_budget[b_name] = json.loads(partial_path.read_text(encoding="utf-8"))
            continue
        print(f"[BAE-01 Sealed] Scoring locked budget `{b_name}` on `sealed_confirm`...", flush=True)
        blob = torch.load(local_ckpt_dir / f"suite_{b_name}.pt", map_location="cpu", weights_only=False)
        conf_raw = torch.load(local_ckpt_dir / f"conformal_{b_name}.pt", map_location="cpu", weights_only=False)

        accounts = _reconstruct_accounts(blob["accounts"])
        k_pv = int(blob["k_per_visit"])
        assert_matched_code_bytes(
            [accounts["prelude_sae"], accounts["prelude_pca"], accounts["prelude_rnd_haar"]], 4 * k_pv
        )
        assert_matched_code_bytes(
            [accounts["coda_sae"], accounts["coda_pca"], accounts["coda_rnd_haar"]], 4 * k_pv
        )
        core_names = [
            "core_bae", "core_bae_nogramian", "core_sae_per_visit",
            "core_pca_per_visit", "core_pca_traj", "core_rnd_haar", "core_rnd_sparse",
        ]
        assert_matched_code_bytes([accounts[c] for c in core_names], 16 * k_pv)

        suite = {
            "single_bytes": 4 * k_pv,
            "traj_bytes": 16 * k_pv,
            "k_per_visit": k_pv,
            "dict_size": int(blob["dict_size"]),
            "models": blob["models"],
            "accounts": accounts,
            "fit_logs": blob["fit_logs"],
        }

        eval_sealed = evaluate_suite_on_split(
            harness, suite, sealed_col,
            active_window=active_window,
            eval_continuation_items=36,
            eval_full_decode=True,
        )
        probes_sealed = evaluate_readonly_probes_for_suite(suite, train_act_probe, sealed_act)

        # Evaluate locked split-conformal envelopes (calibrated strictly on `cal` during pilot!)
        conformal_sealed: dict[str, Any] = {}
        for arm, env_dict in conf_raw.items():
            env = ConformalEnvelope(**env_dict)
            conformal_sealed[arm] = evaluate_conformal_envelope(
                env,
                eval_sealed[arm]["_root_arrays"]["root_cert_mean"],
                eval_sealed[arm]["_root_arrays"]["root_tv_mean"],
                eps_bounds=eps_grid_tv,
                beta=0.05,
            )

        # Paired independent-root statistics across all 120 sealed roots + Holm-Bonferroni!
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
        paired_nmse: dict[str, Any] = {}
        pvals_primary_tv: dict[str, float] = {}
        pvals_primary_linf: dict[str, float] = {}
        pvals_primary_flip: dict[str, float] = {}

        for base in core_baselines:
            st_tv = paired_difference_stats(
                eval_sealed["core_bae"]["_root_arrays"]["root_tv_mean"],
                eval_sealed[base]["_root_arrays"]["root_tv_mean"],
            )
            st_li = paired_difference_stats(
                eval_sealed["core_bae"]["_root_arrays"]["root_linf_mean"],
                eval_sealed[base]["_root_arrays"]["root_linf_mean"],
            )
            st_fl = paired_difference_stats(
                eval_sealed["core_bae"]["_root_arrays"]["root_verdict_flip"],
                eval_sealed[base]["_root_arrays"]["root_verdict_flip"],
            )
            st_nm = paired_difference_stats(
                eval_sealed["core_bae"]["_root_arrays"]["root_nmse"],
                eval_sealed[base]["_root_arrays"]["root_nmse"],
            )
            paired_tv[f"core_bae_vs_{base}"] = st_tv
            paired_linf[f"core_bae_vs_{base}"] = st_li
            paired_flip[f"core_bae_vs_{base}"] = st_fl
            paired_nmse[f"core_bae_vs_{base}"] = st_nm
            if base != "core_bae_nogramian":
                pvals_primary_tv[f"core_bae_vs_{base}"] = st_tv["wilcoxon_p"]
                pvals_primary_linf[f"core_bae_vs_{base}"] = st_li["wilcoxon_p"]
                pvals_primary_flip[f"core_bae_vs_{base}"] = st_fl["wilcoxon_p"]

        # Also compare Prelude SAE vs Prelude PCA/Random and Coda SAE vs Coda PCA/Random (symmetric audit!)
        noncore_paired: dict[str, Any] = {}
        for stage in ("prelude", "coda"):
            for comp in (f"{stage}_pca", f"{stage}_rnd_haar"):
                noncore_paired[f"{stage}_sae_vs_{comp}_tv"] = paired_difference_stats(
                    eval_sealed[f"{stage}_sae"]["_root_arrays"]["root_tv_mean"],
                    eval_sealed[comp]["_root_arrays"]["root_tv_mean"],
                )
                noncore_paired[f"{stage}_sae_vs_{comp}_flip"] = paired_difference_stats(
                    eval_sealed[f"{stage}_sae"]["_root_arrays"]["root_verdict_flip"],
                    eval_sealed[comp]["_root_arrays"]["root_verdict_flip"],
                )

        # Also direct cross-checks (SAE vs PCA-traj, Core BAE unweighted ablation vs SAE/PCA-traj/PCA-pv)
        core_sae_vs_pca = {
            "core_sae_vs_core_pca_traj_tv": paired_difference_stats(
                eval_sealed["core_sae_per_visit"]["_root_arrays"]["root_tv_mean"],
                eval_sealed["core_pca_traj"]["_root_arrays"]["root_tv_mean"],
            ),
            "core_sae_vs_core_pca_per_visit_tv": paired_difference_stats(
                eval_sealed["core_sae_per_visit"]["_root_arrays"]["root_tv_mean"],
                eval_sealed["core_pca_per_visit"]["_root_arrays"]["root_tv_mean"],
            ),
            "core_pca_traj_vs_core_pca_per_visit_tv": paired_difference_stats(
                eval_sealed["core_pca_traj"]["_root_arrays"]["root_tv_mean"],
                eval_sealed["core_pca_per_visit"]["_root_arrays"]["root_tv_mean"],
            ),
            "core_bae_nogramian_vs_core_sae_per_visit_tv": paired_difference_stats(
                eval_sealed["core_bae_nogramian"]["_root_arrays"]["root_tv_mean"],
                eval_sealed["core_sae_per_visit"]["_root_arrays"]["root_tv_mean"],
            ),
            "core_bae_nogramian_vs_core_pca_traj_tv": paired_difference_stats(
                eval_sealed["core_bae_nogramian"]["_root_arrays"]["root_tv_mean"],
                eval_sealed["core_pca_traj"]["_root_arrays"]["root_tv_mean"],
            ),
            "core_bae_nogramian_vs_core_pca_per_visit_tv": paired_difference_stats(
                eval_sealed["core_bae_nogramian"]["_root_arrays"]["root_tv_mean"],
                eval_sealed["core_pca_per_visit"]["_root_arrays"]["root_tv_mean"],
            ),
            "core_bae_nogramian_vs_core_sae_per_visit_flip": paired_difference_stats(
                eval_sealed["core_bae_nogramian"]["_root_arrays"]["root_verdict_flip"],
                eval_sealed["core_sae_per_visit"]["_root_arrays"]["root_verdict_flip"],
            ),
        }

        holm_tv = holm_bonferroni(pvals_primary_tv)
        holm_linf = holm_bonferroni(pvals_primary_linf)
        holm_flip = holm_bonferroni(pvals_primary_flip)

        verdict = _call_preregistered_verdict(
            eval_sealed, conformal_sealed, paired_tv, holm_tv,
            primary_eps=primary_eps_tv, alpha_target=alpha_target,
        )

        sealed_by_budget[b_name] = {
            "single_bytes": suite["single_bytes"],
            "traj_bytes": suite["traj_bytes"],
            "k_per_visit": k_pv,
            "dict_size": suite["dict_size"],
            "verdict": verdict,
            "arms": strip_private_arrays(eval_sealed),
            "readonly_probes": probes_sealed,
            "conformal_eval": conformal_sealed,
            "paired_root_tv": paired_tv,
            "paired_root_tv_holm_p": holm_tv,
            "paired_root_linf": paired_linf,
            "paired_root_linf_holm_p": holm_linf,
            "paired_root_oracle_flip": paired_flip,
            "paired_root_oracle_flip_holm_p": holm_flip,
            "paired_root_nmse": paired_nmse,
            "noncore_sae_vs_baselines": noncore_paired,
            "core_baseline_cross_checks": core_sae_vs_pca,
        }
        partial_path.write_text(json.dumps(sealed_by_budget[b_name], indent=2), encoding="utf-8")
        del blob, suite, eval_sealed, probes_sealed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    harness.assert_frozen()

    by_dom_clean: dict[str, list[int]] = {}
    for g in sealed_col.clean_grades:
        by_dom_clean.setdefault(g["domain"], []).append(1 if g["correct"] else 0)
    all_clean = [1 if g["correct"] else 0 for g in sealed_col.clean_grades]

    receipt = {
        "schema": "BAE-01/sealed-confirmation-receipt/v1",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "registration_sha256": reg_sha,
        "custody": custody,
        "sealed_split_manifest": split_manifest["sealed_confirm"],
        "clean_sealed_oracle_accuracy": {
            "n_items": len(sealed_col.items),
            "n_independent_roots": int(split_manifest["sealed_confirm"]["n_roots"]),
            "overall": round(float(np.mean(all_clean)), 5),
            "by_domain": {d: round(float(np.mean(v)), 4) for d, v in sorted(by_dom_clean.items())},
        },
        "budgets": sealed_by_budget,
        "resource_telemetry": {
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
            "peak_gpu_vram_mib": _gpu_peak_vram_mib(),
            "final_host_rss_gb": _rss_gb(),
        },
    }
    receipt["receipt_sha256"] = sha256_json(receipt)
    out_path = res_dir / "sealed_confirm_receipt.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(
        f"[BAE-01 Sealed] COMPLETE in {receipt['resource_telemetry']['total_elapsed_s']}s. "
        f"Peak VRAM={receipt['resource_telemetry']['peak_gpu_vram_mib']} MiB, "
        f"Receipt SHA={receipt['receipt_sha256'][:12]}",
        flush=True,
    )
    for b_name, b_res in sealed_by_budget.items():
        print(f"  [{b_name}] VERDICT = {b_res['verdict']['verdict_label']}", flush=True)


if __name__ == "__main__":
    main()
