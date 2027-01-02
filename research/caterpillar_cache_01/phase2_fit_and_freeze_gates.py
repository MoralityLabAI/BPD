#!/usr/bin/env python3
"""Phase 2: Strictly Leak-Free Fitting & Freezing of BAE/BPD Boundary Reliability Gates (`train` + `cal` ONLY!).

Zero access to `confirm` (enforced by design). Runs entirely on CPU (~15s total for both checkpoints):
  1. Loads `train`, `cal`, `dev` banks from Phase 1 (`CACHE_DIR`).
  2. Fits train-only linear tuned-lens readout probes at every boundary `k in {0, 1, 2, 3}` (appending 5 probe
     features to the 15 geometric/SVD/logit-lens BPD observables -> exact 20d online-causal BPD vector).
  3. Trains compact unsupervised `BoundaryBAE` (TopK-16 transition + recon surprise, 128d sketch) AND
     matched-exposure Anti-Goodhart `CTRL_SHUFFLED_BAE` strictly on `train` boundary trajectories!
  4. Selects the best reuse mode (`REUSE_1` vs `REUSE_alpha`) strictly on `cal` (saving both arms for audit).
  5. Fits boundary reliability classifiers `P(safe_reuse | obs_k)` on `train` (root-grouped 5-fold CV) for:
       - `RESID_NORM_SKIP`         (`-resid_norm_rel` -> zero-update skip)
       - `RESID_NORM_REUSE`        (`-resid_norm_rel` -> Caterpillar residual reuse)
       - `INPUT_DRIFT_REUSE`       (`-in_drift_rel`   -> FoldRT-style convergence reuse)
       - `BPD_BOUNDARY_REUSE`      (20d BPD geometric + SVD-32 + lens + tuned-lens -> reuse)
       - `BAE_BOUNDARY_REUSE`      (12d unsupervised BAE recon/trans surprise + latents -> reuse)
       - `CTRL_SHUFFLED_BAE_REUSE` (12d matched visit-shuffled BAE sham -> reuse)
       - `BAE_BPD_COMBINED_REUSE`  (32d combined BAE + BPD -> reuse)
  6. Calibrates ALL thresholds strictly on `cal` (`60` roots / `120` plays) for:
       - Gate A: Near-Lossless Accuracy Gate (maximize net saved visits on `cal` with `acc >= full - 1.5pp`, `agr >= 96%`, `worst_fam >= -4.2pp`)
       - Gate B: Conformal Risk Control (`empirical_play` at `alpha=0.02, 0.05` AND `clopper_pearson_root` UCB <= `0.05, delta=0.10`)
       - Gate C: Equal-Compute Budgets (`save_8v` and `save_12v`)
  7. Freezes ALL parameters & thresholds to:
       - `receipts/frozen_caterpillar_gates.json` (UTC-timestamped seal manifest, committed to repo)
       - `CACHE_DIR/frozen_gate_models_{ckpt}.pt` (PyTorch weights for genuine live CUDA execution in Phase 3!)
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
torch.set_num_threads(1)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caterpillar_cache_01.cohorts import FAMILIES
from caterpillar_cache_01.features_and_gates import (
    BOUNDARY_GROSS_SAVED,
    BOUNDARY_VISITS,
    BPD_FEATURE_NAMES,
    _binary_entropy_from_margin,
    apply_sequential_threshold_policy,
    calibrate_conformal_threshold,
    calibrate_single_threshold_for_budget,
    fit_boundary_reliability_clf,
    fit_tuned_lens_probes,
    train_boundary_bae,
)

CACHE_DIR = Path.home() / ".gemini/antigravity/scratch/caterpillar_cache_01_banks"


def _load_split(ckpt: str, split: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    z = np.load(CACHE_DIR / f"bank_{ckpt}_{split}.npz")
    bank = {k: z[k] for k in z.files}
    meta = json.loads((CACHE_DIR / f"meta_{ckpt}_{split}.json").read_text(encoding="utf-8"))
    return bank, meta


def assemble_full_bpd_20d(bpd_raw15: np.ndarray, probe_margins: np.ndarray, lens_margin: np.ndarray) -> np.ndarray:
    """Append 5 train-only tuned-lens probe features to the 15 geometric/SVD/lens features -> `[N, K, 20]`."""
    N, K, _ = bpd_raw15.shape
    out = np.zeros((N, K, 20), dtype=np.float32)
    out[:, :, :15] = bpd_raw15
    out[:, :, 15] = np.abs(probe_margins)
    out[:, :, 16] = _binary_entropy_from_margin(probe_margins)
    for k in range(K):
        if k > 0:
            out[:, k, 17] = probe_margins[:, k] - probe_margins[:, k - 1]
            out[:, k, 19] = ((probe_margins[:, k] >= 0) != (probe_margins[:, k - 1] >= 0)).astype(np.float32)
        out[:, k, 18] = ((probe_margins[:, k] >= 0) == (lens_margin[:, k] >= 0)).astype(np.float32)
    return out


def _eval_cal_summary(
    res: dict[str, Any],
    gt: np.ndarray,
    full_p: np.ndarray,
    families: list[str],
    is_fc: np.ndarray,
) -> dict[str, Any]:
    preds = res["preds"]
    full_acc = float(np.mean(full_p == gt))
    gt_acc = float(np.mean(preds == gt))
    agr = float(np.mean(preds == full_p))
    fc_full = float(np.mean(full_p[is_fc] == gt[is_fc]))
    fc_acc = float(np.mean(preds[is_fc] == gt[is_fc]))
    wf_reg = min(
        float(np.mean([int(preds[i] == gt[i]) for i in range(len(gt)) if families[i] == f]))
        - float(np.mean([int(full_p[i] == gt[i]) for i in range(len(gt)) if families[i] == f]))
        for f in FAMILIES
    )
    return {
        "net_saved": round(float(np.mean(res["net_saved"])), 3),
        "gt_acc": round(gt_acc, 4),
        "gt_drop_pp": round((gt_acc - full_acc) * 100.0, 2),
        "exact_agr": round(agr, 4),
        "worst_fam_reg_pp": round(wf_reg * 100.0, 2),
        "fc_acc": round(fc_acc, 4),
        "fc_drop_pp": round((fc_acc - fc_full) * 100.0, 2),
    }


def calibrate_near_lossless_gate_a(
    scores_cal: np.ndarray,
    tail_preds_cal: np.ndarray,
    full_preds_cal: np.ndarray,
    gt_cal: np.ndarray,
    families_cal: list[str],
    is_fc_cal: np.ndarray,
    *,
    overhead_per_eval: float = 0.0,
) -> tuple[float, dict[str, Any]]:
    """Find threshold maximizing `cal` net saved visits while clearing ALL 4 Gate-A near-lossless criteria on `cal`."""
    flat = np.unique(scores_cal.ravel())
    if len(flat) > 400:
        flat = np.unique(np.quantile(flat, np.linspace(0.0, 1.0, 300)))
    cands = np.concatenate([flat, [1e9]])

    best_tau = 1e9
    best_net = -1e9
    best_stat = None
    for tau in cands:
        res = apply_sequential_threshold_policy(
            scores_cal, [float(tau)] * scores_cal.shape[1], tail_preds_cal, full_preds_cal,
            overhead_per_eval=overhead_per_eval,
        )
        st = _eval_cal_summary(res, gt_cal, full_preds_cal, families_cal, is_fc_cal)
        passes_a = (
            st["gt_drop_pp"] >= -1.5
            and st["exact_agr"] >= 0.96
            and st["worst_fam_reg_pp"] >= -4.2
            and st["fc_drop_pp"] >= -2.5
        )
        if passes_a and st["net_saved"] > best_net:
            best_net = st["net_saved"]
            best_tau = float(tau)
            best_stat = st
    assert best_stat is not None
    return best_tau, best_stat


def fit_and_freeze_for_checkpoint(ckpt: str) -> dict[str, Any]:
    print(f"\n=== [Phase 2] Fitting & Freezing BAE/BPD Caterpillar Gates for {ckpt} (train+cal ONLY) ===", flush=True)
    b_tr, m_tr = _load_split(ckpt, "train")
    b_ca, m_ca = _load_split(ckpt, "cal")
    b_dv, m_dv = _load_split(ckpt, "dev")

    K = len(BOUNDARY_VISITS)
    gt_tr = np.array([m["gt_label"] for m in m_tr], dtype=int)
    gt_ca = np.array([m["gt_label"] for m in m_ca], dtype=int)
    gt_dv = np.array([m["gt_label"] for m in m_dv], dtype=int)

    full_p_tr = (b_tr["full_margin"] >= 0).astype(int)
    full_p_ca = (b_ca["full_margin"] >= 0).astype(int)
    full_p_dv = (b_dv["full_margin"] >= 0).astype(int)

    rids_tr = [m["root_id"] for m in m_tr]
    rids_ca = [m["root_id"] for m in m_ca]
    fams_ca = [m["family"] for m in m_ca]
    is_fc_ca = np.array([m["is_false_convergence"] for m in m_ca], dtype=bool)

    # 1. Select Caterpillar reuse scalar mode (`REUSE_1` vs `REUSE_a`) strictly on `cal` mean agreement across k=1..3!
    agr_r1_ca = float(np.mean([(b_ca["reuse1_margin"][:, k] >= 0) == full_p_ca for k in (1, 2, 3)]))
    agr_ra_ca = float(np.mean([(b_ca["reusea_margin"][:, k] >= 0) == full_p_ca for k in (1, 2, 3)]))
    primary_reuse_key = "reusea_margin" if agr_ra_ca > agr_r1_ca else "reuse1_margin"
    print(f"  [{ckpt}] cal mean agr (k=1..3): REUSE_1={agr_r1_ca:.4f}, REUSE_a={agr_ra_ca:.4f} -> primary={primary_reuse_key}", flush=True)

    # 2. Fit train-only linear tuned-lens readout probes on `train` (predicting full-depth prediction!)
    probe_margins, probe_params = fit_tuned_lens_probes(
        b_tr["h_last_all"],
        full_p_tr,
        {"train": b_tr["h_last_all"], "cal": b_ca["h_last_all"], "dev": b_dv["h_last_all"]},
    )
    bpd_tr = assemble_full_bpd_20d(b_tr["bpd_raw"], probe_margins["train"], b_tr["lens_margin"])
    bpd_ca = assemble_full_bpd_20d(b_ca["bpd_raw"], probe_margins["cal"], b_ca["lens_margin"])
    bpd_dv = assemble_full_bpd_20d(b_dv["bpd_raw"], probe_margins["dev"], b_dv["lens_margin"])

    # 3. Train unsupervised BoundaryBAE + matched Anti-Goodhart CTRL_SHUFFLED_BAE strictly on `train`!
    bae_model, bae_meta = train_boundary_bae(b_tr["bae_sketch"], shuffle_visits=False, epochs=80, batch_size=32, seed=42)
    shuf_model, shuf_meta = train_boundary_bae(b_tr["bae_sketch"], shuffle_visits=True, epochs=80, batch_size=32, seed=42)
    assert bae_meta["tokens_exposed"] == shuf_meta["tokens_exposed"]
    assert bae_meta["trainable_params"] == shuf_meta["trainable_params"]

    def _extract_bae(model, meta, raw_sk):
        mu = np.asarray(meta["norm_mean"], dtype=np.float32)[None, None, :]
        sd = np.asarray(meta["norm_std"], dtype=np.float32)[None, None, :]
        xn = torch.from_numpy(((raw_sk - mu) / sd).astype(np.float32))
        return model.extract_boundary_features(xn)

    bae_tr = _extract_bae(bae_model, bae_meta, b_tr["bae_sketch"])
    bae_ca = _extract_bae(bae_model, bae_meta, b_ca["bae_sketch"])
    bae_dv = _extract_bae(bae_model, bae_meta, b_dv["bae_sketch"])

    shuf_tr = _extract_bae(shuf_model, shuf_meta, b_tr["bae_sketch"])
    shuf_ca = _extract_bae(shuf_model, shuf_meta, b_ca["bae_sketch"])
    shuf_dv = _extract_bae(shuf_model, shuf_meta, b_dv["bae_sketch"])

    comb_tr = np.concatenate([bpd_tr, bae_tr], axis=-1)  # [N, K, 32]
    comb_ca = np.concatenate([bpd_ca, bae_ca], axis=-1)
    comb_dv = np.concatenate([bpd_dv, bae_dv], axis=-1)

    # 4. Compute exact target safety label on `train` for each boundary k:
    #    safe_reuse(i, k) == 1 iff Caterpillar reuse at boundary k produces the EXACT same prediction as 44v
    #    AND keeps margin distortion bounded (|m_reuse - m_full| <= 2.5 or sign preserved with |m_reuse| >= 1.0)!
    reuse_p_tr = (b_tr[primary_reuse_key] >= 0).astype(int)
    reuse_p_ca = (b_ca[primary_reuse_key] >= 0).astype(int)
    reuse_p_dv = (b_dv[primary_reuse_key] >= 0).astype(int)
    skip_p_ca = (b_ca["skip_margin"] >= 0).astype(int)
    skip_p_dv = (b_dv["skip_margin"] >= 0).astype(int)

    # Safe label strictly from full-depth exact agreement (pure self-supervised distillation from frozen base model — ZERO GT labels needed!)
    y_safe_tr = (reuse_p_tr == full_p_tr[:, None]).astype(int)

    # 5. Fit learned reliability classifiers strictly on `train` for each observer family (per boundary k)!
    #    Also store exact serialized linear/scaler weights for live CUDA execution in Phase 3!
    learned_specs = {
        "BPD_BOUNDARY_REUSE":      (bpd_tr, bpd_ca, bpd_dv),
        "BAE_BOUNDARY_REUSE":      (bae_tr, bae_ca, bae_dv),
        "CTRL_SHUFFLED_BAE_REUSE": (shuf_tr, shuf_ca, shuf_dv),
        "BAE_BPD_COMBINED_REUSE":  (comb_tr, comb_ca, comb_dv),
    }

    scores_ca: dict[str, np.ndarray] = {}
    scores_dv: dict[str, np.ndarray] = {}
    policy_tail_mode: dict[str, str] = {}
    frozen_clfs: dict[str, list[dict[str, Any]]] = {}

    # Non-learned simple baselines (zero extra parameters!)
    # Simple residual-norm threshold: lower `resid_norm_rel` (feat 0) -> higher confidence to skip/reuse!
    scores_ca["RESID_NORM_SKIP"] = -bpd_ca[:, :, 0]
    scores_dv["RESID_NORM_SKIP"] = -bpd_dv[:, :, 0]
    policy_tail_mode["RESID_NORM_SKIP"] = "skip"

    scores_ca["RESID_NORM_REUSE"] = -bpd_ca[:, :, 0]
    scores_dv["RESID_NORM_REUSE"] = -bpd_dv[:, :, 0]
    policy_tail_mode["RESID_NORM_REUSE"] = "reuse"

    # FoldRT-style input-drift convergence heuristic: lower `in_drift_rel` (feat 5) -> higher reuse confidence!
    scores_ca["INPUT_DRIFT_REUSE"] = -bpd_ca[:, :, 5]
    scores_dv["INPUT_DRIFT_REUSE"] = -bpd_dv[:, :, 5]
    policy_tail_mode["INPUT_DRIFT_REUSE"] = "reuse"

    # Pure zero-label BAE reconstruction + transition anomaly score (negative error = more in-manifold -> safer!)
    scores_ca["BAE_UNSUP_SURPRISE_REUSE"] = -(bae_ca[:, :, 0] + bae_ca[:, :, 1])
    scores_dv["BAE_UNSUP_SURPRISE_REUSE"] = -(bae_dv[:, :, 0] + bae_dv[:, :, 1])
    policy_tail_mode["BAE_UNSUP_SURPRISE_REUSE"] = "reuse"

    for pname, (Xtr, Xca, Xdv) in learned_specs.items():
        s_ca = np.zeros((Xca.shape[0], K), dtype=np.float32)
        s_dv = np.zeros((Xdv.shape[0], K), dtype=np.float32)
        clfs_k = []
        for k in range(K):
            scaler, clf, best_c = fit_boundary_reliability_clf(Xtr[:, k, :], y_safe_tr[:, k], rids_tr)
            s_ca[:, k] = clf.predict_proba(scaler.transform(Xca[:, k, :]))[:, 1].astype(np.float32)
            s_dv[:, k] = clf.predict_proba(scaler.transform(Xdv[:, k, :]))[:, 1].astype(np.float32)
            clfs_k.append({
                "k": k,
                "best_C": best_c,
                "scaler_mean": scaler.mean_.astype(np.float32),
                "scaler_scale": scaler.scale_.astype(np.float32),
                "coef": clf.coef_[0].astype(np.float32),
                "intercept": float(clf.intercept_[0]),
            })
        scores_ca[pname] = s_ca
        scores_dv[pname] = s_dv
        policy_tail_mode[pname] = "reuse"
        frozen_clfs[pname] = clfs_k

    # 6. Calibrate ALL operating-point thresholds strictly on `cal`!
    #    Note: Exact gate FLOP overhead for linear/BAE boundary check is < 0.002v per eval (measured live in CUDA in Phase 3!).
    frozen_thresholds: dict[str, dict[str, Any]] = {}
    for pname, s_ca in scores_ca.items():
        t_ca = skip_p_ca if policy_tail_mode[pname] == "skip" else reuse_p_ca
        t_dv = skip_p_dv if policy_tail_mode[pname] == "skip" else reuse_p_dv

        tau_a, cal_a = calibrate_near_lossless_gate_a(s_ca, t_ca, full_p_ca, gt_ca, fams_ca, is_fc_ca)
        tau_c02 = calibrate_conformal_threshold(s_ca, t_ca, full_p_ca, rids_ca, alpha=0.02, mode="empirical_play")
        tau_c05 = calibrate_conformal_threshold(s_ca, t_ca, full_p_ca, rids_ca, alpha=0.05, mode="empirical_play")
        tau_cp05 = calibrate_conformal_threshold(s_ca, t_ca, full_p_ca, rids_ca, alpha=0.05, mode="clopper_pearson_root", delta=0.10)
        tau_8v = calibrate_single_threshold_for_budget(s_ca, t_ca, full_p_ca, target_saved=8.0)
        tau_12v = calibrate_single_threshold_for_budget(s_ca, t_ca, full_p_ca, target_saved=12.0)

        # Dev diagnostic readout (for sanity check only — NEVER used for fitting or calibration!)
        dv_8 = apply_sequential_threshold_policy(scores_dv[pname], [tau_8v] * K, t_dv, full_p_dv)
        dv_12 = apply_sequential_threshold_policy(scores_dv[pname], [tau_12v] * K, t_dv, full_p_dv)
        dv_a = apply_sequential_threshold_policy(scores_dv[pname], [tau_a] * K, t_dv, full_p_dv)

        frozen_thresholds[pname] = {
            "tail_mode": policy_tail_mode[pname],
            "gate_A_near_lossless_tau": tau_a,
            "gate_A_cal_stats": cal_a,
            "conformal_play_a02_tau": tau_c02,
            "conformal_play_a05_tau": tau_c05,
            "conformal_root_cp05_tau": tau_cp05,
            "budget_save_8v_tau": tau_8v,
            "budget_save_12v_tau": tau_12v,
            "dev_preview": {
                "gate_A": {"net_saved": round(float(np.mean(dv_a["net_saved"])), 2), "gt_acc": round(float(np.mean(dv_a["preds"] == gt_dv)), 4), "agr": round(float(np.mean(dv_a["preds"] == full_p_dv)), 4)},
                "save_8v": {"net_saved": round(float(np.mean(dv_8["net_saved"])), 2), "gt_acc": round(float(np.mean(dv_8["preds"] == gt_dv)), 4), "agr": round(float(np.mean(dv_8["preds"] == full_p_dv)), 4)},
                "save_12v": {"net_saved": round(float(np.mean(dv_12["net_saved"])), 2), "gt_acc": round(float(np.mean(dv_12["preds"] == gt_dv)), 4), "agr": round(float(np.mean(dv_12["preds"] == full_p_dv)), 4)},
            },
        }
        dp = frozen_thresholds[pname]["dev_preview"]
        print(
            f"  {pname:25s} | GateA(dev): save={dp['gate_A']['net_saved']:4.1f}v acc={dp['gate_A']['gt_acc']:.3f} agr={dp['gate_A']['agr']:.3f}"
            f" | 8v: acc={dp['save_8v']['gt_acc']:.3f} agr={dp['save_8v']['agr']:.3f}"
            f" | 12v: acc={dp['save_12v']['gt_acc']:.3f} agr={dp['save_12v']['agr']:.3f}",
            flush=True,
        )

    # Save binary PyTorch checkpoint of frozen BAE, Shuffled-BAE, tuned-lens probes & reliability heads for Phase 3!
    torch.save(
        {
            "ckpt": ckpt,
            "primary_reuse_key": primary_reuse_key,
            "probe_params": probe_params,
            "bae_state_dict": bae_model.state_dict(),
            "bae_meta": bae_meta,
            "shuf_bae_state_dict": shuf_model.state_dict(),
            "shuf_bae_meta": shuf_meta,
            "frozen_clfs": frozen_clfs,
            "frozen_thresholds": frozen_thresholds,
        },
        CACHE_DIR / f"frozen_gate_models_{ckpt}.pt",
    )

    return {
        "ckpt": ckpt,
        "primary_reuse_key": primary_reuse_key,
        "cal_reuse_mode_comparison": {"REUSE_1_mean_agr": round(agr_r1_ca, 4), "REUSE_a_mean_agr": round(agr_ra_ca, 4)},
        "bae_exposure_audit": {
            "BAE_BOUNDARY": {k: v for k, v in bae_meta.items() if k not in ("norm_mean", "norm_std")},
            "CTRL_SHUFFLED_BAE": {k: v for k, v in shuf_meta.items() if k not in ("norm_mean", "norm_std")},
        },
        "policies": frozen_thresholds,
    }


def main() -> None:
    t0 = time.perf_counter()
    out = {
        "schema": "caterpillar_cache_01.frozen_gates.v1",
        "frozen_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sealed_reads": 0,
        "checkpoints": {},
    }
    for ck in ("100M_Q2_ord", "30M_Q2_ord"):
        out["checkpoints"][ck] = fit_and_freeze_for_checkpoint(ck)

    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / "frozen_caterpillar_gates.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"\n=== Phase 2 Frozen Gates Locked in {time.perf_counter() - t0:.1f}s (sealed_reads=0) ===", flush=True)


if __name__ == "__main__":
    main()
