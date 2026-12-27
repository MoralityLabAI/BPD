#!/usr/bin/env python3
"""CENTIPEDE-BLC-BAE-01: CPU-First Cached-Activation Training, Evaluation, MAM-02 & Inky Transfer Runner.

Consumes cached `.npz` activations extracted from:
  1. Frozen `Nanbeige/Nanbeige4.3-3B @ 1839e48b` (via bounded `vramorama` GPU extraction), and
  2. Frozen `thinkingmachines/inkling-2-mini` (via separate NDIF `nnsight` remote contract).

Trains ALL 13 observers strictly on CPU (`0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`):
  - `pca_per_visit`, `linear_probe_per_visit`, `sae_per_visit`, `bae_per_visit`, `bae_coupled_512B`
  - `centipede_independent`, `centipede_chained_causal`, `centipede_chained_bidir`, `centipede_uncalibrated`
  - `terminal_only_probe`, `output_conf_baseline`, `ctrl_shuffled_visit`, `ctrl_shuffled_label`

Strictly enforces:
  - Readout-blind `VisitInterLoopCalibrator` fitted ONLY on `train`
  - Commitment threshold `tau_margin` locked ONLY on `train`
  - Zero confirmation refit (when `confirm` is evaluated, every weight, probe, and threshold is frozen!)
  - Representation fidelity reported strictly separately from externally verified readout/transition prediction
  - Root-level paired bootstrap 95% CIs (`20,000` resamples), Holm-Bonferroni, frozen `EvalMath preflight.py`,
    latency/bytes ledger, and MAM-02 3D simultaneous paired frontier!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.centipede_blc_bae_01.blc_transition_labels import (
    build_blc_transition_targets,
    calibrate_margin_threshold,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.checkpoint_lock import (
    INKY_VISIT_SPECS,
    RECEIPTS_DIR,
    VISIT_NAMES,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.eval_stats_mam02 import (
    analyze_mam02_frontier,
    holm_bonferroni,
    paired_root_bootstrap,
    run_evalmath_preflight_contrast,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.interloop_calibration import analyze_six_visit_geometry
from mechinterp.bpd.experiments.centipede_blc_bae_01.observers_and_centipede import (
    CentipedeObserver,
    eval_centipede_observer,
    hash_module_weights,
    train_and_eval_full_observer_suite,
    train_centipede_observer,
    train_inky_adapter_for_frozen_head,
)


def _load_split_npz(path: Path) -> dict[str, Any]:
    z = np.load(path)
    H = z["H_6"].astype(np.float32)
    margins = z["margins"].astype(np.float32)
    if "term_margin" in z:
        m5 = z["term_margin"].astype(np.float32)
        t12 = z["term_top12"].astype(np.float32)
        pt1 = z["term_ptop1"].astype(np.float32)
        ne = z["term_nent"].astype(np.float32)
    else:
        m5 = margins[:, 5]
        t12 = z["top12_margin"][:, 5].astype(np.float32)
        pt1 = z["p_top1"][:, 5].astype(np.float32)
        ne = z["neg_ent"][:, 5].astype(np.float32)
    conf = np.stack([m5, np.abs(m5), t12, pt1, ne], axis=1).astype(np.float32)
    return {
        "H": H,
        "H_pre": z["H_pre"].astype(np.float32) if "H_pre" in z else None,
        "margins": margins,
        "conf": conf,
        "gt": z["gt_label"].astype(np.int64),
        "o1": z["o1_label"].astype(np.int64),
        "o2": z["o2_label"].astype(np.int64),
        "o3": z["o3_label"].astype(np.int64),
        "explicit_o1_m": z["explicit_o1_margins_v5"].astype(np.float32) if "explicit_o1_margins_v5" in z else None,
        "explicit_o2_m": z["explicit_o2_margins_v5"].astype(np.float32) if "explicit_o2_margins_v5" in z else None,
    }


def _strip_per_root(split_dict: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for arm, d in split_dict.items():
        out[arm] = {k: v for k, v in d.items() if k != "per_root"}
    return out


def _compute_paired_contrasts_and_mam02(split_res: dict[str, Any], *, run_evalmath: bool = False) -> dict[str, Any]:
    """Compute root-level paired bootstrap CIs, Holm-Bonferroni, optional EvalMath preflight, and MAM-02 frontiers."""
    early_pairs = [
        ("chained_vs_independent__early_pass_acc", "centipede_chained_causal", "centipede_independent", "early_v2_v4_pass_acc"),
        ("chained_vs_independent__early_step_acc", "centipede_chained_causal", "centipede_independent", "early_v2_v4_step_acc"),
        ("chained_vs_independent__early_1m_brier", "centipede_chained_causal", "centipede_independent", "early_v2_v4_term_one_minus_brier"),
        ("chained_vs_independent__early_o3_acc", "centipede_chained_causal", "centipede_independent", "early_v2_v4_o3_acc"),
        ("chained_vs_independent__early_rew_inv", "centipede_chained_causal", "centipede_independent", "early_v2_v4_rewrite_inv"),
        ("chained_vs_uncalibrated__early_pass_acc", "centipede_chained_causal", "centipede_uncalibrated", "early_v2_v4_pass_acc"),
        ("chained_vs_shuffled_visit__early_pass_acc", "centipede_chained_causal", "ctrl_shuffled_visit", "early_v2_v4_pass_acc"),
        ("chained_vs_shuffled_label__early_pass_acc", "centipede_chained_causal", "ctrl_shuffled_label", "early_v2_v4_pass_acc"),
        ("chained_vs_bae_per_visit__early_pass_acc", "centipede_chained_causal", "bae_per_visit", "early_v2_v4_pass_acc"),
        ("chained_vs_sae_per_visit__early_pass_acc", "centipede_chained_causal", "sae_per_visit", "early_v2_v4_pass_acc"),
        ("chained_vs_pca_per_visit__early_pass_acc", "centipede_chained_causal", "pca_per_visit", "early_v2_v4_pass_acc"),
        ("chained_vs_linear_probe__early_pass_acc", "centipede_chained_causal", "linear_probe_per_visit", "early_v2_v4_pass_acc"),
        ("chained_v2_vs_indep_v2__p0exit_pass_acc", "centipede_chained_causal", "centipede_independent", "v2_pass_acc"),
        ("chained_v3_vs_indep_v3__p1b07_pass_acc", "centipede_chained_causal", "centipede_independent", "v3_pass_acc"),
        ("chained_v4_vs_indep_v4__p1b14_pass_acc", "centipede_chained_causal", "centipede_independent", "v4_pass_acc"),
    ]
    term_pairs = [
        ("chained_v5_vs_terminal_only__pass_acc", "centipede_chained_causal", "terminal_only_probe", "v5_pass_acc"),
        ("chained_v5_vs_output_conf__pass_acc", "centipede_chained_causal", "output_conf_baseline", "v5_pass_acc"),
        ("chained_v5_vs_output_conf__1m_brier", "centipede_chained_causal", "output_conf_baseline", "v5_term_one_minus_brier"),
        ("chained_v5_vs_independent_v5__pass_acc", "centipede_chained_causal", "centipede_independent", "v5_pass_acc"),
        ("chained_bidir_v5_vs_terminal_only__pass_acc", "centipede_chained_bidir", "terminal_only_probe", "v5_pass_acc"),
        ("chained_v4_early_vs_terminal_only_v5__pass_acc", "centipede_chained_causal", "terminal_only_probe", "v4_vs_v5_pass_acc"),
    ]

    contrasts: dict[str, Any] = {}
    for cname, arm_a, arm_b, mkey in early_pairs + term_pairs:
        if mkey == "v4_vs_v5_pass_acc":
            va = split_res[arm_a]["per_root"]["v4_pass_acc"]
            vb = split_res[arm_b]["per_root"]["v5_pass_acc"]
        else:
            va = split_res[arm_a]["per_root"][mkey]
            vb = split_res[arm_b]["per_root"][mkey]
        contrasts[cname] = paired_root_bootstrap(va, vb, n_boot=20000, seed=20261227)
    holm = holm_bonferroni({k: v["wilcoxon_p"] for k, v in contrasts.items()})
    for k in contrasts:
        contrasts[k]["holm_p"] = holm[k]

    # EvalMath preflight on core dev contrasts (if requested)
    # Use matched per-root null difference (shuffled-label v2 vs v4, E=0 under null) as the empirical sham!
    evalmath_res: dict[str, Any] = {}
    if run_evalmath:
        sl_pr = split_res["ctrl_shuffled_label"]["per_root"]
        null_sham_diffs = sl_pr["v2_pass_acc"] - sl_pr["v4_pass_acc"]
        em_specs = [
            ("chained_vs_independent__early_pass_acc", "centipede_chained_causal", "centipede_independent", "early_v2_v4_pass_acc", 0.05),
            ("chained_vs_shuffled_visit__early_pass_acc", "centipede_chained_causal", "ctrl_shuffled_visit", "early_v2_v4_pass_acc", 0.05),
            ("chained_vs_shuffled_label__early_pass_acc", "centipede_chained_causal", "ctrl_shuffled_label", "early_v2_v4_pass_acc", 0.25),
            ("chained_vs_uncalibrated__early_pass_acc", "centipede_chained_causal", "centipede_uncalibrated", "early_v2_v4_pass_acc", 0.05),
            ("chained_vs_sae__early_pass_acc", "centipede_chained_causal", "sae_per_visit", "early_v2_v4_pass_acc", 0.05),
            ("chained_v5_vs_terminal_only__pass_acc", "centipede_chained_causal", "terminal_only_probe", "v5_pass_acc", 0.05),
            ("chained_v5_vs_output_conf__pass_acc", "centipede_chained_causal", "output_conf_baseline", "v5_pass_acc", 0.05),
        ]
        for ename, a, b, mkey, targ in em_specs:
            evalmath_res[ename] = run_evalmath_preflight_contrast(
                ename,
                split_res[a]["per_root"][mkey],
                split_res[b]["per_root"][mkey],
                sham_roots=null_sham_diffs,
                effect_floor=0.05,
                target_effect=max(targ, 0.10),
                planned_comparisons=len(em_specs),
                confirm_units_planned=200,
            )

    # MAM-02 Frontier 1: Early Online Detection (`v=2..4`, strictly excluding post-hoc bidir & terminal-only!)
    early_arms = (
        "pca_per_visit",
        "linear_probe_per_visit",
        "sae_per_visit",
        "bae_per_visit",
        "centipede_independent",
        "centipede_chained_causal",
        "centipede_uncalibrated",
        "ctrl_shuffled_visit",
        "ctrl_shuffled_label",
    )
    cands_early = {}
    for a in early_arms:
        ar = split_res[a]
        n_r = len(ar["per_root"]["early_v2_v4_pass_acc"])
        lat = float(ar["cost_ledger"]["eval_cpu_ms_per_root"])
        F_mat = np.stack(
            [
                ar["per_root"]["early_v2_v4_pass_acc"],
                ar["per_root"]["early_v2_v4_term_one_minus_brier"],
                np.full(n_r, -lat, dtype=np.float64),
            ],
            axis=1,
        )
        cands_early[a] = {
            "per_root_F": F_mat,
            "feasible": True,
            "meta": {
                "wire_bytes_total": ar["cost_ledger"]["wire_bytes_total"],
                "online_params_no_dec": ar["cost_ledger"]["online_params_no_dec"],
                "online_total_mflop": ar["cost_ledger"]["online_total_mflop"],
            },
        }
    nbrs_early = {a: [b for b in early_arms if b != a] for a in early_arms}
    mam_early = analyze_mam02_frontier(
        cands_early,
        nbrs_early,
        coord_names=("early_v2_v4_pass_trans_acc", "early_v2_v4_one_minus_brier", "neg_cpu_ms_per_root"),
    )

    # MAM-02 Frontier 2: Full-Trajectory / Terminal Audit (`v=5`, includes terminal-only & output-conf & bidir!)
    term_arms = (
        "output_conf_baseline",
        "terminal_only_probe",
        "pca_per_visit",
        "sae_per_visit",
        "bae_per_visit",
        "bae_coupled_512B",
        "centipede_independent",
        "centipede_chained_causal",
        "centipede_chained_bidir",
        "ctrl_shuffled_visit",
        "ctrl_shuffled_label",
    )
    cands_term = {}
    for a in term_arms:
        ar = split_res[a]
        n_r = len(ar["per_root"]["v5_pass_acc"])
        lat = float(ar["cost_ledger"]["eval_cpu_ms_per_root"])
        F_mat = np.stack(
            [
                ar["per_root"]["v5_pass_acc"],
                ar["per_root"]["v5_term_one_minus_brier"],
                np.full(n_r, -lat, dtype=np.float64),
            ],
            axis=1,
        )
        cands_term[a] = {
            "per_root_F": F_mat,
            "feasible": True,
            "meta": {
                "wire_bytes_total": ar["cost_ledger"]["wire_bytes_total"],
                "online_params_no_dec": ar["cost_ledger"]["online_params_no_dec"],
            },
        }
    nbrs_term = {a: [b for b in term_arms if b != a] for a in term_arms}
    mam_term = analyze_mam02_frontier(
        cands_term,
        nbrs_term,
        coord_names=("v5_pass_trans_acc", "v5_one_minus_brier", "neg_cpu_ms_per_root"),
    )

    return {
        "paired_root_contrasts": contrasts,
        "evalmath_preflight": evalmath_res,
        "mam02_early_detection_frontier": mam_early,
        "mam02_terminal_audit_frontier": mam_term,
    }


def run_inky_transfer_analysis(
    inky_cache_dir: Path,
    cohort: str,
    nanbeige_models: dict[str, CentipedeObserver],
    *,
    tau_margin_nanbeige: float,
    d_lat: int = 128,
    seed: int = 20261228,
) -> dict[str, Any]:
    """Evaluate Inky NDIF transfer: model-specific 2304->128 projections + FROZEN Nanbeige shared head, NO confirm refit!"""
    tr_p = inky_cache_dir / f"inky_ndif_{cohort}_train.npz"
    dv_p = inky_cache_dir / f"inky_ndif_{cohort}_dev.npz"
    cf_p = inky_cache_dir / f"inky_ndif_{cohort}_confirm.npz"
    assert tr_p.is_file() and dv_p.is_file(), f"Missing Inky NDIF caches in {inky_cache_dir}"

    d_tr = _load_split_npz(tr_p)
    d_dv = _load_split_npz(dv_p)
    eval_splits: dict[str, dict[str, Any]] = {"dev": d_dv}
    if cf_p.is_file():
        eval_splits["confirm"] = _load_split_npz(cf_p)

    # Calibrate Inkling's own commitment threshold strictly on Inkling TRAIN margins (label-free!)
    tau_inky = calibrate_margin_threshold(d_tr["margins"])
    t_tr = build_blc_transition_targets(d_tr["margins"], d_tr["o3"], d_tr["o1"], d_tr["o2"], tau_margin=tau_inky)
    t_eval = {
        sp: build_blc_transition_targets(sd["margins"], sd["o3"], sd["o1"], sd["o2"], tau_margin=tau_inky)
        for sp, sd in eval_splits.items()
    }

    inky_geom = analyze_six_visit_geometry(d_tr["H"], tuple(s["name"] for s in INKY_VISIT_SPECS))

    # 1. Transfer with 100% FROZEN Nanbeige shared semantic heads (chained_causal & independent + shuffled controls!)
    transfer_arms: dict[str, dict[str, Any]] = {sp: {} for sp in eval_splits}
    transfer_meta: dict[str, Any] = {}

    for arm_name, nb_key, shuf_v, shuf_y, a_seed in (
        ("inky_transfer_chained_frozen_head", "centipede_chained_causal", False, False, seed + 1),
        ("inky_transfer_independent_frozen_head", "centipede_independent", False, False, seed + 2),
        ("inky_transfer_shuffled_visit_ctrl", "centipede_chained_causal", True, False, seed + 3),
        ("inky_transfer_shuffled_label_ctrl", "centipede_chained_causal", False, True, seed + 4),
    ):
        frozen_head = nanbeige_models[nb_key].head
        obs, cal_i, meta = train_inky_adapter_for_frozen_head(
            d_tr["H"],
            t_tr,
            frozen_head,
            d_lat=d_lat,
            epochs=55,
            shuffle_visits=shuf_v,
            shuffle_labels=shuf_y,
            seed=a_seed,
        )
        transfer_meta[arm_name] = meta
        for sp, sd in eval_splits.items():
            # Strictly ZERO refit on dev or confirm!
            head_sha_check = hash_module_weights(obs.head)
            assert head_sha_check == meta["shared_head_sha256_before"]
            transfer_arms[sp][arm_name] = eval_centipede_observer(obs, cal_i, sd["H"], t_eval[sp], shuffle_visits=shuf_v)

    # 2. Inkling-native reference (both adapter + head trained on Inkling train only — measures transfer gap!)
    from mechinterp.bpd.experiments.centipede_blc_bae_01.interloop_calibration import VisitInterLoopCalibrator

    cal_nat = VisitInterLoopCalibrator(n_visits=6, calibrate=True)
    cal_nat.fit(d_tr["H"])
    nat_mod, nat_meta = train_centipede_observer(
        cal_nat.transform(d_tr["H"]), t_tr, head_mode="chained_causal", d_lat=d_lat, epochs=55, seed=seed + 10
    )
    transfer_meta["inky_native_chained_ref"] = nat_meta
    for sp, sd in eval_splits.items():
        transfer_arms[sp]["inky_native_chained_ref"] = eval_centipede_observer(nat_mod, cal_nat, sd["H"], t_eval[sp])

    # Paired root contrasts for each split (dev and zero-refit confirm)
    split_contrasts: dict[str, Any] = {}
    for sp in eval_splits:
        res_sp = transfer_arms[sp]
        c_dict = {
            "transfer_chained_vs_independent__early_pass_acc": paired_root_bootstrap(
                res_sp["inky_transfer_chained_frozen_head"]["per_root"]["early_v2_v4_pass_acc"],
                res_sp["inky_transfer_independent_frozen_head"]["per_root"]["early_v2_v4_pass_acc"],
            ),
            "transfer_chained_vs_shuffled_visit__early_pass_acc": paired_root_bootstrap(
                res_sp["inky_transfer_chained_frozen_head"]["per_root"]["early_v2_v4_pass_acc"],
                res_sp["inky_transfer_shuffled_visit_ctrl"]["per_root"]["early_v2_v4_pass_acc"],
            ),
            "transfer_chained_vs_shuffled_label__early_pass_acc": paired_root_bootstrap(
                res_sp["inky_transfer_chained_frozen_head"]["per_root"]["early_v2_v4_pass_acc"],
                res_sp["inky_transfer_shuffled_label_ctrl"]["per_root"]["early_v2_v4_pass_acc"],
            ),
            "transfer_chained_vs_inky_native__early_pass_acc": paired_root_bootstrap(
                res_sp["inky_transfer_chained_frozen_head"]["per_root"]["early_v2_v4_pass_acc"],
                res_sp["inky_native_chained_ref"]["per_root"]["early_v2_v4_pass_acc"],
            ),
            "transfer_chained_vs_shuffled_label__early_o3_acc": paired_root_bootstrap(
                res_sp["inky_transfer_chained_frozen_head"]["per_root"]["early_v2_v4_o3_acc"],
                res_sp["inky_transfer_shuffled_label_ctrl"]["per_root"]["early_v2_v4_o3_acc"],
            ),
        }
        hlm = holm_bonferroni({k: v["wilcoxon_p"] for k, v in c_dict.items()})
        for k in c_dict:
            c_dict[k]["holm_p"] = hlm[k]
        split_contrasts[sp] = c_dict

    return {
        "schema": "centipede-inky-ndif-transfer-results-v1",
        "no_confirmation_refit_enforced": True,
        "shared_head_frozen_verified": True,
        "tau_margin_inky": tau_inky,
        "tau_margin_nanbeige_ref": tau_margin_nanbeige,
        "inky_geometry": inky_geom,
        "inky_transition_summaries": {
            "train": t_tr["summary"],
            **{sp: t_eval[sp]["summary"] for sp in eval_splits},
        },
        "transfer_meta": transfer_meta,
        "splits": {sp: _strip_per_root(transfer_arms[sp]) for sp in eval_splits},
        "paired_root_contrasts": split_contrasts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=("pilot", "full"), required=True)
    ap.add_argument("--inky-cache-dir", type=Path, default=None)
    ap.add_argument("--out-receipt", type=Path, required=True)
    ap.add_argument("--save-weights", type=Path, default=None)
    ap.add_argument("--epochs-centipede", type=int, default=45)
    ap.add_argument("--epochs-ae", type=int, default=40)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--include-confirm", action="store_true")
    ap.add_argument("--verify-weights-sha256", type=str, default=None, help="Assert saved weights bundle matches dev-lock SHA-256 bit-for-bit")
    args = ap.parse_args()

    t_all = time.perf_counter()
    torch.set_num_threads(max(1, int(args.cpu_threads)))
    assert not torch.cuda.is_initialized(), "Analysis & observer training must remain strictly CPU-only (0 MiB GPU)!"

    if args.mode == "pilot":
        tr_p = args.cache_dir / "nb43_pilot_train.npz"
        dv_p = args.cache_dir / "nb43_pilot_dev.npz"
        cf_p = None
    else:
        tr_p = args.cache_dir / "nb43_full_train_dev_train.npz"
        dv_p = args.cache_dir / "nb43_full_train_dev_dev.npz"
        cf_p = (args.cache_dir / "nb43_full_confirm_confirm.npz") if args.include_confirm else None

    d_tr = _load_split_npz(tr_p)
    d_dv = _load_split_npz(dv_p)
    rw = np.load(args.cache_dir / "frozen_readout_weights.npz")
    norm_w = rw["norm_weight"].astype(np.float64)
    lm_tf = rw["lm_head_tf"].astype(np.float64)

    # 1. Readout-blind 6-visit + InterLoopRMSNorm geometry on TRAIN
    geom_tr = analyze_six_visit_geometry(d_tr["H"], VISIT_NAMES, H_pre_norm=d_tr["H_pre"], norm_weight=norm_w)

    # 2. Lock commitment threshold `tau_margin` strictly on TRAIN margins (label-free!)
    tau = calibrate_margin_threshold(d_tr["margins"])
    t_tr = build_blc_transition_targets(
        d_tr["margins"], d_tr["o3"], d_tr["o1"], d_tr["o2"],
        tau_margin=tau, explicit_o1_margins=d_tr["explicit_o1_m"], explicit_o2_margins=d_tr["explicit_o2_m"],
    )
    t_dv = build_blc_transition_targets(
        d_dv["margins"], d_dv["o3"], d_dv["o1"], d_dv["o2"],
        tau_margin=tau, explicit_o1_margins=d_dv["explicit_o1_m"], explicit_o2_margins=d_dv["explicit_o2_m"],
    )

    eval_splits: dict[str, dict[str, Any]] = {
        "dev": {"H": d_dv["H"], "targets": t_dv, "margins": d_dv["margins"], "conf": d_dv["conf"]}
    }
    t_cf = None
    if cf_p is not None and cf_p.is_file():
        d_cf = _load_split_npz(cf_p)
        t_cf = build_blc_transition_targets(
            d_cf["margins"], d_cf["o3"], d_cf["o1"], d_cf["o2"],
            tau_margin=tau, explicit_o1_margins=d_cf["explicit_o1_m"], explicit_o2_margins=d_cf["explicit_o2_m"],
        )
        eval_splits["confirm"] = {"H": d_cf["H"], "targets": t_cf, "margins": d_cf["margins"], "conf": d_cf["conf"]}

    # 3. Train ALL 13 observers strictly on TRAIN (CPU-only!) and evaluate frozen on DEV (and frozen zero-refit CONFIRM)
    suite = train_and_eval_full_observer_suite(
        d_tr["H"],
        t_tr,
        d_tr["margins"],
        d_tr["conf"],
        eval_splits,
        d_lat=128,
        norm_weight=norm_w,
        lm_head_tf=lm_tf,
        epochs_centipede=args.epochs_centipede,
        epochs_ae=args.epochs_ae,
        seed=20261227,
    )

    # 4. Statistical contrasts, EvalMath preflight (on dev), and MAM-02 frontiers
    stats_by_split: dict[str, Any] = {}
    for sp in eval_splits:
        stats_by_split[sp] = _compute_paired_contrasts_and_mam02(
            suite["results_by_split"][sp],
            run_evalmath=(sp == "dev"),
        )

    # 5. Pilot qualification gate check
    dev_res = suite["results_by_split"]["dev"]
    c_early = dev_res["centipede_chained_causal"]["verified_prediction"]["early_v2_v4_pass_trans_acc"]
    sl_early = dev_res["ctrl_shuffled_label"]["verified_prediction"]["early_v2_v4_pass_trans_acc"]
    pilot_qualified = bool(c_early > sl_early + 0.05)

    # 6. Optional Inky NDIF transfer into 100% FROZEN Nanbeige shared semantic heads!
    inky_transfer = None
    if args.inky_cache_dir is not None and (args.inky_cache_dir / f"inky_ndif_{args.mode}_train.npz").is_file():
        inky_transfer = run_inky_transfer_analysis(
            args.inky_cache_dir,
            args.mode,
            suite["trained_centipede_models"],
            tau_margin_nanbeige=tau,
            d_lat=128,
        )

    # 7. Optionally save compact frozen observer weights bundle (fp16)
    weights_meta = None
    if args.save_weights is not None:
        args.save_weights.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "mode": args.mode,
            "tau_margin": tau,
            "calibrator": suite["calibrator"].state_dict_np(),
            "centipede_chained_causal": {k: v.detach().cpu().to(torch.float16) for k, v in suite["trained_centipede_models"]["centipede_chained_causal"].state_dict().items()},
            "centipede_independent": {k: v.detach().cpu().to(torch.float16) for k, v in suite["trained_centipede_models"]["centipede_independent"].state_dict().items()},
            "centipede_chained_bidir": {k: v.detach().cpu().to(torch.float16) for k, v in suite["trained_centipede_models"]["centipede_chained_bidir"].state_dict().items()},
        }
        torch.save(bundle, args.save_weights)
        h = hashlib.sha256(args.save_weights.read_bytes()).hexdigest()
        sha_match_lock = None
        if args.verify_weights_sha256:
            assert h == args.verify_weights_sha256, (
                f"Zero-refit SHA-256 lock mismatch! expected={args.verify_weights_sha256}, got={h}"
            )
            sha_match_lock = True
        weights_meta = {
            "filename": args.save_weights.name,
            "bytes": int(args.save_weights.stat().st_size),
            "sha256": h,
            "matches_dev_lock_sha256": sha_match_lock,
        }

    assert not torch.cuda.is_initialized(), "CUDA unexpectedly initialized during CPU analysis!"

    receipt = {
        "schema": f"centipede-blc-bae-01-analysis-{args.mode}-v1",
        "mode": args.mode,
        "cpu_only_training_verified": True,
        "gpu_vram_mib_during_training": 0,
        "no_confirmation_refit": True,
        "confirm_evaluated": "confirm" in eval_splits,
        "tau_margin_locked_on_train": tau,
        "pilot_qualification_gate_passed": pilot_qualified,
        "calibration_stats": suite["calibration_stats"],
        "geometry_train": geom_tr,
        "transition_summaries": {
            "train": t_tr["summary"],
            "dev": t_dv["summary"],
            **({"confirm": t_cf["summary"]} if t_cf is not None else {}),
        },
        "train_meta": suite["train_meta"],
        "splits": {sp: _strip_per_root(suite["results_by_split"][sp]) for sp in eval_splits},
        "statistics_and_mam02": stats_by_split,
        "inky_ndif_transfer": inky_transfer,
        "weights_bundle": weights_meta,
        "total_cpu_analysis_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    args.out_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "mode": args.mode,
                "tau_margin": tau,
                "pilot_qualified": pilot_qualified,
                "dev_chained_early_pass_acc": c_early,
                "dev_indep_early_pass_acc": dev_res["centipede_independent"]["verified_prediction"]["early_v2_v4_pass_trans_acc"],
                "dev_shuf_label_early_pass_acc": sl_early,
                "dev_mam02_early_certified_frontier": stats_by_split["dev"]["mam02_early_detection_frontier"]["certified_global_frontier"],
                "confirm_evaluated": "confirm" in eval_splits,
                "inky_transfer_included": inky_transfer is not None,
                "elapsed_s": receipt["total_cpu_analysis_elapsed_s"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
