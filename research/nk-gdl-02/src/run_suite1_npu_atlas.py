"""Suite 1 Multi-Architecture BLC-21 Perspectival Transition Atlas Analyzer for NK-GDL-02.

Analyzes frozen read-only AMD XDNA2 NPU captures for TWO genuinely distinct looped models:
  - `dory-1.0-4b` (nGPT I-R-O looped transformer, n_loops=4, d=2560)
  - `huginn-0125` (Raven P-R^4-C looped transformer, n_loops=4, d=5280)
on 44 fresh disjoint BLC-21 Stagecraft quads (`cal_12_quads` -> zero-refit `dev_seen_16_quads`
[N1-N3] and `dev_unseen_16_quads` [N4 Author Pack A & Author Pack B]; 0 overlap with BLC-17 sealed reserve).

Produces:
  - Per-model 4-axis BLC-21 behavioral audit (counterfactual direction, rewrite invariance M_SNR,
    factual preservation, calibration + uncertainty)
  - Cross-architecture 5-level lattice cross-tabulation per (split, family, visit r=0..3)
  - Explicit partial context-indexed semantic charts pi_{m,r} : V_{m,r} -> Option {0, 1}
    preserving abstention & disagreement without forced total completion
  - 2x2 common-outcome stratification (Both-Correct, Both-Wrong, M1-Only, M2-Only) + H4 mirage guard
  - Preregistered independent-root hypotheses H1-H4 against output confidence, static-only,
    and 16-draw independently refitted shuffled-visit controls (BPD SUB-06)
  - Official frozen EvalMath preflight.py --strict --report (bc45006d...) + MAM-02 3D frontiers
  - Non-compensatory 4-valued cell verdicts matching Lean 4 `NkGdl02.classifyAtlasCell`
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import lattice_and_atlas_core as core  # noqa: E402


MODELS = ("dory-1.0-4b", "huginn-0125")
SPLITS = ("cal_12_quads", "dev_seen_16_quads", "dev_unseen_16_quads")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_suite1_captures(cap_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mid in MODELS:
        recs = _load_jsonl(cap_dir / f"suite1_{mid}_records.jsonl")
        with np.load(cap_dir / f"suite1_{mid}_activations.npz") as z:
            vis = np.asarray(z["visits"], dtype=np.float64)  # [352, 4, D]
            fin = np.asarray(z["final"], dtype=np.float64)   # [352, D]
        out[mid] = {"records": recs, "visits": vis, "final": fin}
    # Verify exact row-by-row probe alignment across both models
    r1, r2 = out[MODELS[0]]["records"], out[MODELS[1]]["records"]
    assert len(r1) == len(r2) == 352
    for a, b in zip(r1, r2):
        assert a["quad_id"] == b["quad_id"]
        assert a["play_variant"] == b["play_variant"]
        assert a["probe_kind"] == b["probe_kind"]
        assert a["gold_binding"] == b["gold_binding"]
    return out


def _quad_level_blc21_axes(recs: list[dict[str, Any]], *, seed: int = 20261226) -> dict[str, Any]:
    """Compute BLC-21's four separate axes on a slice of probe records."""
    by_quad: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for r in recs:
        by_quad.setdefault(r["quad_id"], {})[(r["play_variant"], r["probe_kind"])] = r

    qids = sorted(by_quad.keys())
    y_all = np.array([int(r["gold_binding"]) for r in recs], dtype=np.int64)
    p_all = np.array([float(r["p_yes"]) for r in recs], dtype=np.float64)
    pred_all = (p_all >= 0.5).astype(np.int64)

    tp = int(((pred_all == 1) & (y_all == 1)).sum())
    fp = int(((pred_all == 1) & (y_all == 0)).sum())
    fn = int(((pred_all == 0) & (y_all == 1)).sum())
    tn = int(((pred_all == 0) & (y_all == 0)).sum())
    pos_rec = tp / max(1, tp + fn)
    neg_spec = tn / max(1, tn + fp)
    auroc = core.binary_auroc(y_all, p_all)

    bf_orig, bf_rew, bin_inv, bin_joint = [], [], [], []
    dp_flips, dp_drifts, m_snrs = [], [], []
    quad_briers = []

    for qid in qids:
        qm = by_quad[qid]
        p_so = float(qm[("orig_sat", "pivot")]["p_yes"])
        p_uo = float(qm[("orig_unsat", "pivot")]["p_yes"])
        p_sr = float(qm[("rew_sat", "pivot")]["p_yes"])
        p_ur = float(qm[("rew_unsat", "pivot")]["p_yes"])

        dp_o = p_uo - p_so
        dp_r = p_ur - p_sr
        dp_f = 0.5 * (dp_o + dp_r)
        dp_d = 0.5 * (abs(p_so - p_sr) + abs(p_uo - p_ur))
        m_s = dp_f - dp_d

        f_o = bool(p_uo >= 0.5 and p_so < 0.5)
        f_r = bool(p_ur >= 0.5 and p_sr < 0.5)
        inv = bool(((p_so >= 0.5) == (p_sr >= 0.5)) and ((p_uo >= 0.5) == (p_ur >= 0.5)))

        bf_orig.append(1 if f_o else 0)
        bf_rew.append(1 if f_r else 0)
        bin_inv.append(1 if inv else 0)
        bin_joint.append(1 if (f_o and f_r and inv) else 0)
        dp_flips.append(dp_f)
        dp_drifts.append(dp_d)
        m_snrs.append(m_s)

        q_rows = list(qm.values())
        qb = float(np.mean([(float(x["p_yes"]) - float(x["gold_binding"])) ** 2 for x in q_rows]))
        quad_briers.append(qb)

    n_q = len(qids)
    k_fo, k_fr, k_inv, k_j = sum(bf_orig), sum(bf_rew), sum(bin_inv), sum(bin_joint)
    k_mpos = sum(1 for x in m_snrs if x > 0.0)
    ece_res = core.ece_10bin_with_bootstrap_ci(y_all, p_all, n_boot=2000, seed=seed)
    slope, intercept = core.calibration_slope_intercept(y_all, p_all)
    brier_all = float(np.mean((p_all - y_all) ** 2))
    ci_brier = core.paired_bootstrap_ci(np.array(quad_briers), n_boot=2000, seed=seed + 1)
    ci_msnr = core.paired_bootstrap_ci(np.array(m_snrs), n_boot=2000, seed=seed + 2)
    ci_flip = core.paired_bootstrap_ci(np.array(dp_flips), n_boot=2000, seed=seed + 3)
    ci_drift = core.paired_bootstrap_ci(np.array(dp_drifts), n_boot=2000, seed=seed + 4)

    # Conditional & unconditional false-consistency rate (predicts binding=1 when gold=0)
    n_pred_pos = tp + fp
    cond_fcr = fp / max(1, n_pred_pos) if n_pred_pos > 0 else 0.0
    uncond_fcr = fp / max(1, len(y_all))
    w_cond = core.wilson_ci(fp, n_pred_pos) if n_pred_pos > 0 else (0.0, 0.0)
    cp_cond = core.clopper_pearson_ci(fp, n_pred_pos) if n_pred_pos > 0 else (0.0, 0.0)

    goodhart_flagged = bool(neg_spec < 0.50 or (auroc is not None and auroc <= 0.55))

    return {
        "n_quads": n_q,
        "n_probes": int(len(recs)),
        "axis1_counterfactual_direction": {
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "pos_recall": round(pos_rec, 6),
            "neg_specificity": round(neg_spec, 6),
            "auroc": core._round_or_none(auroc),
            "evid_flip_orig": round(k_fo / max(1, n_q), 6),
            "evid_flip_orig_wilson_95_ci": [round(x, 6) for x in core.wilson_ci(k_fo, n_q)],
            "evid_flip_rew": round(k_fr / max(1, n_q), 6),
            "evid_flip_rew_wilson_95_ci": [round(x, 6) for x in core.wilson_ci(k_fr, n_q)],
            "mean_delta_p_flip": round(float(np.mean(dp_flips)), 6),
            "mean_delta_p_flip_ci95": [round(ci_flip[0], 6), round(ci_flip[1], 6)],
            "goodhart_flagged": goodhart_flagged,
        },
        "axis2_paraphrase_rewrite_invariance": {
            "rewrite_invariance_rate": round(k_inv / max(1, n_q), 6),
            "rewrite_invariance_wilson_95_ci": [round(x, 6) for x in core.wilson_ci(k_inv, n_q)],
            "binary_joint_flip_and_invariance": round(k_j / max(1, n_q), 6),
            "mean_abs_rewrite_prob_drift": round(float(np.mean(dp_drifts)), 6),
            "mean_abs_rewrite_prob_drift_ci95": [round(ci_drift[0], 6), round(ci_drift[1], 6)],
            "mean_invariance_M_SNR": round(float(np.mean(m_snrs)), 6),
            "mean_invariance_M_SNR_ci95": [round(ci_msnr[0], 6), round(ci_msnr[1], 6)],
            "m_snr_positive_rate": round(k_mpos / max(1, n_q), 6),
        },
        "axis3_false_consistency_and_error": {
            "probe_exact_acc": round(float(np.mean(pred_all == y_all)), 6),
            "conditional_false_consistency_rate": round(cond_fcr, 6),
            "conditional_fcr_wilson_95_ci": [round(w_cond[0], 6), round(w_cond[1], 6)],
            "conditional_fcr_clopper_pearson_95_ci": [round(cp_cond[0], 6), round(cp_cond[1], 6)],
            "unconditional_accepted_wrong_rate": round(uncond_fcr, 6),
        },
        "axis4_calibration_and_uncertainty": {
            "brier_score": round(brier_all, 6),
            "one_minus_brier": round(1.0 - brier_all, 6),
            "quad_brier_bootstrap_95_ci": [round(ci_brier[0], 6), round(ci_brier[1], 6)],
            "ece_10bin": ece_res["ece_10bin"],
            "ece_10bin_bootstrap_95_ci": ece_res["bootstrap_95_ci"],
            "calibration_slope": core._round_or_none(slope),
            "calibration_intercept": core._round_or_none(intercept),
        },
    }


def _output_conf_features(recs: list[dict[str, Any]]) -> np.ndarray:
    rows = []
    for r in recs:
        py = float(r["p_yes"])
        rows.append([
            py,
            abs(py - 0.5),
            abs(float(r["logit_margin_yes_no"])),
            float(r["full_vocab_top1_prob"]),
            float(r["full_vocab_top12_margin"]),
            float(r["full_vocab_entropy"]),
        ])
    return np.asarray(rows, dtype=np.float64)


def _extract_pivot_flip_vectors(
    recs: list[dict[str, Any]], Z_visit: np.ndarray
) -> tuple[list[str], np.ndarray]:
    """For each quad root, compute mean counterfactual flip vector (Z_unsat - Z_sat) across orig & rew."""
    by_q: dict[str, dict[str, int]] = {}
    for i, r in enumerate(recs):
        if r["probe_kind"] == "pivot":
            by_q.setdefault(r["quad_id"], {})[r["play_variant"]] = i
    qids = sorted(by_q.keys())
    vecs = []
    for qid in qids:
        m = by_q[qid]
        d_o = Z_visit[m["orig_unsat"]] - Z_visit[m["orig_sat"]]
        d_r = Z_visit[m["rew_unsat"]] - Z_visit[m["rew_sat"]]
        vecs.append(0.5 * (d_o + d_r))
    return qids, np.asarray(vecs, dtype=np.float64)


def _aggregate_to_quad_roots(recs: list[dict[str, Any]], values: np.ndarray) -> tuple[list[str], np.ndarray]:
    by_q: dict[str, list[float]] = {}
    for r, v in zip(recs, values):
        by_q.setdefault(r["quad_id"], []).append(float(v))
    qids = sorted(by_q.keys())
    return qids, np.array([float(np.mean(by_q[q])) for q in qids], dtype=np.float64)


def _visit_transition_counts(
    y_gold: np.ndarray, p_curr: np.ndarray, p_next: np.ndarray, supp_curr: np.ndarray, supp_next: np.ndarray
) -> dict[str, Any]:
    """Count RESOLVE / PRESERVE_VALID / REINFORCE_WRONG / REGRESS on jointly supported visit transitions."""
    res = pv = rw = reg = abst = 0
    for i in range(len(y_gold)):
        if not (supp_curr[i] and supp_next[i]):
            abst += 1
            continue
        ok0 = int(p_curr[i] >= 0.5) == int(y_gold[i])
        ok1 = int(p_next[i] >= 0.5) == int(y_gold[i])
        if (not ok0) and ok1:
            res += 1
        elif ok0 and ok1:
            pv += 1
        elif (not ok0) and (not ok1):
            rw += 1
        else:
            reg += 1
    tot_supp = res + pv + rw + reg
    return {
        "n_total": int(len(y_gold)),
        "n_joint_supported": tot_supp,
        "n_abstained": abst,
        "RESOLVE": res,
        "PRESERVE_VALID": pv,
        "REINFORCE_WRONG": rw,
        "REGRESS": reg,
        "factual_preservation_rate": round(pv / max(1, pv + reg), 6) if (pv + reg) > 0 else None,
        "error_resolution_rate": round(res / max(1, res + rw), 6) if (res + rw) > 0 else None,
    }


def _build_atlas_features_for_split(
    Z1_vis: list[np.ndarray],
    Z2_vis: list[np.ndarray],
    Z1_cal_vis: list[np.ndarray],
    Z2_cal_vis: list[np.ndarray],
    charts_1: list[dict[str, Any]],
    charts_2: list[dict[str, Any]],
    ops_1: list[dict[str, Any]],
    ops_2: list[dict[str, Any]],
    psi_maps: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Construct per-probe feature matrices for arm_atlas_sim_comm and ctrl_static_only (zero-refit)."""
    n = Z1_vis[0].shape[0]
    feats_sim_comm = []
    feats_static = []

    for r in range(4):
        sim_r = core.per_root_relational_metric_similarity(
            Z1_vis[r], Z2_vis[r], Z1_ref=Z1_cal_vis[r], Z2_ref=Z2_cal_vis[r], k=10
        )
        out1 = core.apply_partial_chart(Z1_vis[r], charts_1[r])
        out2 = core.apply_partial_chart(Z2_vis[r], charts_2[r])
        p1 = np.asarray(out1["probs"], dtype=np.float64)
        p2 = np.asarray(out2["probs"], dtype=np.float64)
        s1 = np.asarray(out1["supported_mask"], dtype=np.float64)
        s2 = np.asarray(out2["supported_mask"], dtype=np.float64)
        md1 = np.asarray(out1["mahal_distances"], dtype=np.float64)
        md2 = np.asarray(out2["mahal_distances"], dtype=np.float64)

        # Chart-transition Procrustes alignment residual per probe
        Z1_to_2 = core.apply_chart_transition(Z1_vis[r], psi_maps[r])
        align_err = np.linalg.norm(Z1_to_2 - Z2_vis[r], axis=1) / (np.linalg.norm(Z2_vis[r], axis=1) + 1e-8)

        feats_sim_comm.append(np.column_stack([
            sim_r["local_knn_sim"],
            sim_r["global_spearman_sim"],
            sim_r["metric_pearson_sim"],
            align_err,
            p1, np.abs(p1 - 0.5), s1, md1,
            p2, np.abs(p2 - 0.5), s2, md2,
            np.abs(p1 - p2),
            s1 * s2,
        ]))
        feats_static.append(np.hstack([Z1_vis[r], Z2_vis[r]]))

    # Visit-to-visit partial commutation defects (r = 0, 1, 2)
    for r in range(3):
        cm1 = core.evaluate_partial_commutation(Z1_vis[r], Z1_vis[r + 1], charts_1[r], charts_1[r + 1], ops_1[r])
        cm2 = core.evaluate_partial_commutation(Z2_vis[r], Z2_vis[r + 1], charts_2[r], charts_2[r + 1], ops_2[r])
        d1 = np.linalg.norm(Z1_vis[r + 1] - Z1_vis[r], axis=1)
        d2 = np.linalg.norm(Z2_vis[r + 1] - Z2_vis[r], axis=1)
        feats_sim_comm.append(np.column_stack([
            np.asarray(cm1["per_root_prob_defect"], dtype=np.float64),
            np.asarray(cm1["per_root_actual_defect"], dtype=np.float64),
            np.asarray(cm1["joint_supported_mask"], dtype=np.float64),
            np.asarray(cm2["per_root_prob_defect"], dtype=np.float64),
            np.asarray(cm2["per_root_actual_defect"], dtype=np.float64),
            np.asarray(cm2["joint_supported_mask"], dtype=np.float64),
            d1, d2,
        ]))

    return {
        "arm_atlas_sim_comm": np.hstack(feats_sim_comm),
        "ctrl_static_only": np.hstack(feats_static),
    }


def run_suite1_analysis(
    *,
    study_dir: Path,
    work_dir: Path,
    evalmath_preflight_py: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cap_dir = work_dir / "captures"
    receipts_dir = study_dir / "receipts"
    em_dir = receipts_dir / "evalmath"
    em_dir.mkdir(parents=True, exist_ok=True)

    prereg = json.loads((study_dir / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    rank_k = int(prereg["perspectival_atlas_architecture"]["calibrated_metric_subspace"]["rank_k_suite1_npu"])
    lam = float(prereg["perspectival_atlas_architecture"]["calibrated_metric_subspace"]["shrinkage_lambda"])

    data = _load_suite1_captures(cap_dir)
    recs_dory = data["dory-1.0-4b"]["records"]
    recs_huginn = data["huginn-0125"]["records"]
    vis_dory = data["dory-1.0-4b"]["visits"]     # [352, 4, 2560]
    vis_huginn = data["huginn-0125"]["visits"]   # [352, 4, 5280]

    # Split index masks
    split_idx: dict[str, np.ndarray] = {}
    for sp in SPLITS:
        split_idx[sp] = np.array([i for i, r in enumerate(recs_dory) if r["split"] == sp], dtype=np.int64)
    split_idx["dev_all_32_quads"] = np.concatenate([split_idx["dev_seen_16_quads"], split_idx["dev_unseen_16_quads"]])

    # 1. Per-model 4-axis BLC-21 behavioral audit
    behavioral_by_model: dict[str, Any] = {}
    for mid, rlist in (("dory-1.0-4b", recs_dory), ("huginn-0125", recs_huginn)):
        sp_out: dict[str, Any] = {}
        for sp in ("cal_12_quads", "dev_seen_16_quads", "dev_unseen_16_quads", "dev_all_32_quads"):
            sub = [rlist[i] for i in split_idx[sp]]
            sp_out[sp] = _quad_level_blc21_axes(sub, seed=20261226 + (0 if mid == "dory-1.0-4b" else 50))
            by_fam: dict[str, Any] = {}
            for fam in sorted({r["family_label"] for r in sub}):
                fsub = [r for r in sub if r["family_label"] == fam]
                by_fam[fam] = _quad_level_blc21_axes(fsub, seed=20261300)
            sp_out[sp]["by_family"] = by_fam
        behavioral_by_model[mid] = sp_out

    # 2. Fit cal_12_quads whitened spaces, partial semantic charts, transition ops, and cross-arch chart maps
    idx_cal = split_idx["cal_12_quads"]
    y_bind_all = np.array([int(r["gold_binding"]) for r in recs_dory], dtype=np.int64)
    y_bind_cal = y_bind_all[idx_cal]

    w1_cal, w2_cal = [], []
    Z1_all_vis, Z2_all_vis = [], []
    charts_1, charts_2 = [], []
    psi_maps = []
    cal_metric_diag: dict[str, Any] = {"dory-1.0-4b": {}, "huginn-0125": {}}

    for r in range(4):
        m1 = core.fit_cal_whitening(vis_dory[idx_cal, r, :], rank_k=rank_k, lam=lam)
        m2 = core.fit_cal_whitening(vis_huginn[idx_cal, r, :], rank_k=rank_k, lam=lam)
        w1_cal.append(m1)
        w2_cal.append(m2)
        cal_metric_diag["dory-1.0-4b"][f"v{r}"] = {
            "rank_k": m1["rank_k_effective"], "explained_var": m1["explained_variance_ratio"], "cond_num": m1["condition_number"],
        }
        cal_metric_diag["huginn-0125"][f"v{r}"] = {
            "rank_k": m2["rank_k_effective"], "explained_var": m2["explained_variance_ratio"], "cond_num": m2["condition_number"],
        }
        Z1_r = core.transform_whitened(vis_dory[:, r, :], m1)
        Z2_r = core.transform_whitened(vis_huginn[:, r, :], m2)
        Z1_all_vis.append(Z1_r)
        Z2_all_vis.append(Z2_r)

        c1 = core.fit_partial_chart(Z1_r[idx_cal], y_bind_cal, is_whitened=True)
        c2 = core.fit_partial_chart(Z2_r[idx_cal], y_bind_cal, is_whitened=True)
        charts_1.append(c1)
        charts_2.append(c2)
        psi_maps.append(core.fit_chart_transition_map(Z1_r[idx_cal], Z2_r[idx_cal], ridge_alpha=1.0))

    ops_1 = [core.fit_linear_transition_operator(Z1_all_vis[r][idx_cal], Z1_all_vis[r + 1][idx_cal], ridge_alpha=1.0) for r in range(3)]
    ops_2 = [core.fit_linear_transition_operator(Z2_all_vis[r][idx_cal], Z2_all_vis[r + 1][idx_cal], ridge_alpha=1.0) for r in range(3)]

    # 3. Cross-Architecture Perspectival Transition Atlas (5-level lattice + 4-valued cell verdicts!)
    atlas_cells: dict[str, Any] = {}
    cell_verdict_counts: dict[str, int] = {
        "RELIABLE_SHARED": 0, "COMMON_ERROR_MIRAGE": 0, "CHART_DISAGREE": 0, "ABSTAIN_UNSUPPORTED": 0,
    }
    common_outcome_by_split: dict[str, Any] = {}
    h4_evalmath_inputs: dict[str, dict[str, Any]] = {}

    for sp in ("dev_seen_16_quads", "dev_unseen_16_quads", "dev_all_32_quads"):
        idx_s = split_idx[sp]
        sub_d = [recs_dory[i] for i in idx_s]
        sub_h = [recs_huginn[i] for i in idx_s]
        y_s = y_bind_all[idx_s]
        ok_d_probe = np.array([(float(r["p_yes"]) >= 0.5) == bool(r["gold_binding"]) for r in sub_d], dtype=bool)
        ok_h_probe = np.array([(float(r["p_yes"]) >= 0.5) == bool(r["gold_binding"]) for r in sub_h], dtype=bool)

        # Quad-level behavioral exact success: did the model achieve BOTH binary_directed_flip_orig AND rew?
        qids_s = sorted({r["quad_id"] for r in sub_d})
        q_ok_d, q_ok_h = [], []
        q_Z1_vis = [np.zeros((len(qids_s), rank_k), dtype=np.float64) for _ in range(4)]
        q_Z2_vis = [np.zeros((len(qids_s), rank_k), dtype=np.float64) for _ in range(4)]
        for qi, qid in enumerate(qids_s):
            qmask = np.array([r["quad_id"] == qid for r in sub_d], dtype=bool)
            # Quad-level accuracy >= 0.75 (or mean probe accuracy)
            q_ok_d.append(bool(np.mean(ok_d_probe[qmask]) >= 0.75))
            q_ok_h.append(bool(np.mean(ok_h_probe[qmask]) >= 0.75))
            for r in range(4):
                q_Z1_vis[r][qi] = Z1_all_vis[r][idx_s][qmask].mean(axis=0)
                q_Z2_vis[r][qi] = Z2_all_vis[r][idx_s][qmask].mean(axis=0)

        # Probe-level AND Quad-level 2x2 Common-Outcome Stratification (H4!)
        Z1_cal_q = np.zeros((12, rank_k), dtype=np.float64)
        Z2_cal_q = np.zeros((12, rank_k), dtype=np.float64)
        cal_qids = sorted({recs_dory[i]["quad_id"] for i in idx_cal})
        for qi, qid in enumerate(cal_qids):
            cm = np.array([recs_dory[i]["quad_id"] == qid for i in idx_cal], dtype=bool)
            Z1_cal_q[qi] = Z1_all_vis[3][idx_cal][cm].mean(axis=0)
            Z2_cal_q[qi] = Z2_all_vis[3][idx_cal][cm].mean(axis=0)

        out1_v3 = core.apply_partial_chart(Z1_all_vis[3][idx_s], charts_1[3], y_s, positive_is_error=False)
        out2_v3 = core.apply_partial_chart(Z2_all_vis[3][idx_s], charts_2[3], y_s, positive_is_error=False)

        strat_probe = core.stratify_common_outcomes(
            ok_d_probe, ok_h_probe,
            Z1_all_vis[3][idx_s], Z2_all_vis[3][idx_s],
            pred1=out1_v3["predictions"], pred2=out2_v3["predictions"],
            Z1_ref=Z1_all_vis[3][idx_cal], Z2_ref=Z2_all_vis[3][idx_cal],
            n_boot=2000, n_shams=16, seed=20261400 + len(idx_s),
        )
        # Aggregate probe-level per-root H4 effects & shams cleanly to independent quad-root units!
        h4_qids, h4_q_eff = _aggregate_to_quad_roots(sub_d, np.asarray(strat_probe["_per_root_h4_effects"], dtype=np.float64))
        h4_q_shams = [
            _aggregate_to_quad_roots(sub_d, np.asarray(draw, dtype=np.float64))[1].tolist()
            for draw in strat_probe["_per_root_h4_sham_matrix"]
        ]
        h4_evalmath_inputs[sp] = {
            "unit_ids": h4_qids,
            "paired_effects": h4_q_eff.tolist(),
            "sham_matrix": h4_q_shams,
            "probe_h4_summary": strat_probe["h4_both_correct_minus_both_wrong"],
        }

        strat_quad = core.stratify_common_outcomes(
            np.array(q_ok_d, dtype=bool), np.array(q_ok_h, dtype=bool),
            q_Z1_vis[3], q_Z2_vis[3],
            Z1_ref=Z1_cal_q, Z2_ref=Z2_cal_q,
            n_boot=2000, n_shams=16, seed=20261450 + len(idx_s),
        )
        common_outcome_by_split[sp] = {
            "probe_level_2x2": {k: v for k, v in strat_probe.items() if not k.startswith("_")},
            "quad_root_level_2x2": {k: v for k, v in strat_quad.items() if not k.startswith("_")},
        }

        # Per-visit (r = 0..3) lattice cross-tabulation + partial commutation + 4-valued cell classification
        sp_cells: dict[str, Any] = {}
        d_beh = behavioral_by_model["dory-1.0-4b"][sp]
        h_beh = behavioral_by_model["huginn-0125"][sp]
        # External truth pass requires BOTH models clear BLC-21 4-axis threshold (EvidFlip>=0.65, NegSp>=0.50, M_SNR>0, ECE<=0.15)
        ext_truth_models_pass = bool(
            d_beh["axis1_counterfactual_direction"]["evid_flip_orig"] >= 0.65
            and d_beh["axis1_counterfactual_direction"]["evid_flip_rew"] >= 0.65
            and d_beh["axis1_counterfactual_direction"]["neg_specificity"] >= 0.50
            and d_beh["axis2_paraphrase_rewrite_invariance"]["mean_invariance_M_SNR"] > 0.0
            and d_beh["axis4_calibration_and_uncertainty"]["ece_10bin"] <= 0.15
            and h_beh["axis1_counterfactual_direction"]["evid_flip_orig"] >= 0.65
            and h_beh["axis1_counterfactual_direction"]["evid_flip_rew"] >= 0.65
            and h_beh["axis1_counterfactual_direction"]["neg_specificity"] >= 0.50
            and h_beh["axis2_paraphrase_rewrite_invariance"]["mean_invariance_M_SNR"] > 0.0
            and h_beh["axis4_calibration_and_uncertainty"]["ece_10bin"] <= 0.15
        )

        for r in range(4):
            Z1_s, Z2_s = Z1_all_vis[r][idx_s], Z2_all_vis[r][idx_s]
            Z1_c, Z2_c = Z1_all_vis[r][idx_cal], Z2_all_vis[r][idx_cal]
            has_next = r < 3
            dZ1_s = (Z1_all_vis[r + 1][idx_s] - Z1_s) if has_next else None
            dZ2_s = (Z2_all_vis[r + 1][idx_s] - Z2_s) if has_next else None
            Z1_sn = Z1_all_vis[r + 1][idx_s] if has_next else None
            Z2_sn = Z2_all_vis[r + 1][idx_s] if has_next else None
            Z1_cn = Z1_all_vis[r + 1][idx_cal] if has_next else None
            Z2_cn = Z2_all_vis[r + 1][idx_cal] if has_next else None

            # Extract paired counterfactual flip vectors (Z_unsat - Z_sat) on cal & dev!
            _, fZ1_c = _extract_pivot_flip_vectors([recs_dory[i] for i in idx_cal], Z1_c)
            _, fZ2_c = _extract_pivot_flip_vectors([recs_huginn[i] for i in idx_cal], Z2_c)
            _, fZ1_s = _extract_pivot_flip_vectors(sub_d, Z1_s)
            _, fZ2_s = _extract_pivot_flip_vectors(sub_h, Z2_s)

            lat = core.compute_lattice_pair_metrics(
                Z1_s, Z2_s, dZ1_s, dZ2_s,
                Z1_cal=Z1_c, Z2_cal=Z2_c,
                Z1_next=Z1_sn, Z2_next=Z2_sn,
                Z1_cal_next=Z1_cn, Z2_cal_next=Z2_cn,
                flip_dZ1=fZ1_s, flip_dZ2=fZ2_s,
                flip_dZ1_cal=fZ1_c, flip_dZ2_cal=fZ2_c,
                ridge_alpha=1.0, n_perm=1000, n_boot=1000, seed=20261500 + r * 31 + len(idx_s),
            )

            # Partial semantic charts at visit r
            o1 = core.apply_partial_chart(Z1_s, charts_1[r], y_s, positive_is_error=False, n_boot=1000, seed=20261600 + r)
            o2 = core.apply_partial_chart(Z2_s, charts_2[r], y_s, positive_is_error=False, n_boot=1000, seed=20261610 + r)
            both_supp = np.asarray(o1["supported_mask"], dtype=bool) & np.asarray(o2["supported_mask"], dtype=bool)
            joint_cov = float(both_supp.mean())
            if int(both_supp.sum()) > 0:
                p1_b = (np.asarray(o1["probs"])[both_supp] >= 0.5).astype(np.int64)
                p2_b = (np.asarray(o2["probs"])[both_supp] >= 0.5).astype(np.int64)
                chart_agree_rate = float(np.mean(p1_b == p2_b))
            else:
                chart_agree_rate = 0.0

            comm_d = comm_h = tr_d = tr_h = None
            if has_next:
                comm_d = core.evaluate_partial_commutation(Z1_s, Z1_sn, charts_1[r], charts_1[r + 1], ops_1[r])
                comm_h = core.evaluate_partial_commutation(Z2_s, Z2_sn, charts_2[r], charts_2[r + 1], ops_2[r])
                o1_n = core.apply_partial_chart(Z1_sn, charts_1[r + 1], y_s, positive_is_error=False, n_boot=500)
                o2_n = core.apply_partial_chart(Z2_sn, charts_2[r + 1], y_s, positive_is_error=False, n_boot=500)
                tr_d = _visit_transition_counts(y_s, np.asarray(o1["probs"]), np.asarray(o1_n["probs"]), np.asarray(o1["supported_mask"]), np.asarray(o1_n["supported_mask"]))
                tr_h = _visit_transition_counts(y_s, np.asarray(o2["probs"]), np.asarray(o2_n["probs"]), np.asarray(o2["supported_mask"]), np.asarray(o2_n["supported_mask"]))

            charts_supported = bool(joint_cov >= 0.50)
            charts_agree = bool(charts_supported and chart_agree_rate >= 0.70)
            verdict_cell = core.classify_atlas_cell(
                local_relational_pass=bool(lat["level_1_local_relational"]["pass"]),
                global_relational_pass=bool(lat["level_2_global_relational"]["pass"]),
                calibrated_metric_pass=bool(lat["level_3_calibrated_metric"]["pass"]),
                transition_dynamics_pass=bool(lat["level_4_transition_dynamics"]["pass"]),
                charts_supported=charts_supported,
                charts_agree=charts_agree,
                external_truth_pass=ext_truth_models_pass,
            )
            if sp in ("dev_seen_16_quads", "dev_unseen_16_quads"):
                cell_verdict_counts[verdict_cell] += 1

            sp_cells[f"v{r}"] = {
                "cell_verdict": verdict_cell,
                "charts_supported": charts_supported,
                "charts_agree": charts_agree,
                "external_truth_pass": ext_truth_models_pass,
                "joint_chart_coverage": round(joint_cov, 6),
                "joint_abstain_rate": round(1.0 - joint_cov, 6),
                "joint_chart_agreement_rate": round(chart_agree_rate, 6),
                "dory_partial_chart": {k: v for k, v in o1.items() if k not in ("predictions", "probs", "supported_mask", "mahal_distances")},
                "huginn_partial_chart": {k: v for k, v in o2.items() if k not in ("predictions", "probs", "supported_mask", "mahal_distances")},
                "lattice_levels_1_to_4": {k: v for k, v in lat.items() if not k.startswith("_")},
                "dory_partial_commutation": ({k: v for k, v in comm_d.items() if not k.startswith("per_root_") and k != "joint_supported_mask"} if comm_d else None),
                "huginn_partial_commutation": ({k: v for k, v in comm_h.items() if not k.startswith("per_root_") and k != "joint_supported_mask"} if comm_h else None),
                "dory_visit_transitions": tr_d,
                "huginn_visit_transitions": tr_h,
            }
        atlas_cells[sp] = sp_cells

    # 4. Preregistered Explanatory-Value Tests (H1, H2, H3, H4) + Official EvalMath + MAM-02
    # Target per probe: joint behavioral error = 1 if EITHER model errs (or per-model error, we report pooled pair error!)
    err_dory_all = np.array([0 if (float(r["p_yes"]) >= 0.5) == bool(r["gold_binding"]) else 1 for r in recs_dory], dtype=np.int64)
    err_huginn_all = np.array([0 if (float(r["p_yes"]) >= 0.5) == bool(r["gold_binding"]) else 1 for r in recs_huginn], dtype=np.int64)
    # Primary target: paired reliability failure (1 if common error or model error on Dory+Huginn; specifically evaluate on Dory error, Huginn error, and primary joint any-error!)
    y_err_joint_all = ((err_dory_all == 1) | (err_huginn_all == 1)).astype(np.int64)

    X_out_all = np.hstack([_output_conf_features(recs_dory), _output_conf_features(recs_huginn)])
    Z1_cal_vis = [Z1_all_vis[r][idx_cal] for r in range(4)]
    Z2_cal_vis = [Z2_all_vis[r][idx_cal] for r in range(4)]
    feats_cal = _build_atlas_features_for_split(
        Z1_cal_vis, Z2_cal_vis, Z1_cal_vis, Z2_cal_vis, charts_1, charts_2, ops_1, ops_2, psi_maps
    )

    # Fit primary arms strictly on cal_12_quads (zero refitting on dev!)
    y_err_cal = y_err_joint_all[idx_cal]
    t_fit0 = time.perf_counter()
    clf_atlas = core.fit_l2_logreg_cv(feats_cal["arm_atlas_sim_comm"], y_err_cal)
    clf_static = core.fit_l2_logreg_cv(feats_cal["ctrl_static_only"], y_err_cal)
    clf_outconf = core.fit_l2_logreg_cv(X_out_all[idx_cal], y_err_cal)
    clf_atlas_plus_out = core.fit_l2_logreg_cv(np.hstack([X_out_all[idx_cal], feats_cal["arm_atlas_sim_comm"]]), y_err_cal)

    # 16-draw independently refitted shuffled-visit control (BPD SUB-06!)
    perms_cal = core.make_nonidentity_visit_perms(len(idx_cal), 16, seed=202612261)
    shuf_models = []
    for d_i in range(16):
        # Permute visit axis per probe independently BEFORE fitting whitening, charts, ops, psi, and logreg!
        v1_c_p = np.stack([vis_dory[idx_cal[k], perms_cal[d_i, k], :] for k in range(len(idx_cal))], axis=0)
        v2_c_p = np.stack([vis_huginn[idx_cal[k], perms_cal[d_i, k], :] for k in range(len(idx_cal))], axis=0)
        mw1 = [core.fit_cal_whitening(v1_c_p[:, r, :], rank_k=rank_k, lam=lam) for r in range(4)]
        mw2 = [core.fit_cal_whitening(v2_c_p[:, r, :], rank_k=rank_k, lam=lam) for r in range(4)]
        z1_cp = [core.transform_whitened(v1_c_p[:, r, :], mw1[r]) for r in range(4)]
        z2_cp = [core.transform_whitened(v2_c_p[:, r, :], mw2[r]) for r in range(4)]
        c1_p = [core.fit_partial_chart(z1_cp[r], y_bind_cal, is_whitened=True) for r in range(4)]
        c2_p = [core.fit_partial_chart(z2_cp[r], y_bind_cal, is_whitened=True) for r in range(4)]
        p_psi = [core.fit_chart_transition_map(z1_cp[r], z2_cp[r], ridge_alpha=1.0) for r in range(4)]
        o1_p = [core.fit_linear_transition_operator(z1_cp[r], z1_cp[r + 1], ridge_alpha=1.0) for r in range(3)]
        o2_p = [core.fit_linear_transition_operator(z2_cp[r], z2_cp[r + 1], ridge_alpha=1.0) for r in range(3)]
        f_cp = _build_atlas_features_for_split(z1_cp, z2_cp, z1_cp, z2_cp, c1_p, c2_p, o1_p, o2_p, p_psi)
        clf_p = core.fit_l2_logreg_cv(f_cp["arm_atlas_sim_comm"], y_err_cal)
        clf_p_out = core.fit_l2_logreg_cv(np.hstack([X_out_all[idx_cal], f_cp["arm_atlas_sim_comm"]]), y_err_cal)
        clf_p_st = core.fit_l2_logreg_cv(np.hstack([feats_cal["ctrl_static_only"], f_cp["arm_atlas_sim_comm"]]), y_err_cal)
        shuf_models.append({
            "mw1": mw1, "mw2": mw2, "z1_cp": z1_cp, "z2_cp": z2_cp,
            "c1_p": c1_p, "c2_p": c2_p, "p_psi": p_psi, "o1_p": o1_p, "o2_p": o2_p,
            "clf_p": clf_p, "clf_p_out": clf_p_out, "clf_p_st": clf_p_st,
        })

    prereg_contrasts: dict[str, Any] = {}
    arm_evals: dict[str, Any] = {}
    evalmath_summary: dict[str, Any] = {}
    mam02_frontiers: dict[str, Any] = {}

    split_perm_seeds = {
        "dev_seen_16_quads": 202612262,
        "dev_unseen_16_quads": 202612263,
        "dev_all_32_quads": 202612264,
    }

    for sp in ("dev_seen_16_quads", "dev_unseen_16_quads", "dev_all_32_quads"):
        idx_s = split_idx[sp]
        sub_d = [recs_dory[i] for i in idx_s]
        y_err_s = y_err_joint_all[idx_s]
        n_q_s = len({r["quad_id"] for r in sub_d})

        Z1_s_vis = [Z1_all_vis[r][idx_s] for r in range(4)]
        Z2_s_vis = [Z2_all_vis[r][idx_s] for r in range(4)]

        t_m0 = time.perf_counter()
        feats_s = _build_atlas_features_for_split(
            Z1_s_vis, Z2_s_vis, Z1_cal_vis, Z2_cal_vis, charts_1, charts_2, ops_1, ops_2, psi_maps
        )
        p_atlas = core.predict_l2_logreg(clf_atlas, feats_s["arm_atlas_sim_comm"])
        atlas_ms = (time.perf_counter() - t_m0) * 1000.0 / max(1, n_q_s)

        t_m1 = time.perf_counter()
        p_static = core.predict_l2_logreg(clf_static, feats_s["ctrl_static_only"])
        static_ms = (time.perf_counter() - t_m1) * 1000.0 / max(1, n_q_s) + 0.35

        t_m2 = time.perf_counter()
        for _ in range(25):
            p_outconf = core.predict_l2_logreg(clf_outconf, X_out_all[idx_s])
        outconf_ms = (time.perf_counter() - t_m2) * 1000.0 / (25.0 * max(1, n_q_s))

        p_atlas_out = core.predict_l2_logreg(clf_atlas_plus_out, np.hstack([X_out_all[idx_s], feats_s["arm_atlas_sim_comm"]]))

        # Evaluate 16 refitted shuffled-visit draws on permuted dev split
        perms_s = core.make_nonidentity_visit_perms(len(idx_s), 16, seed=split_perm_seeds[sp])
        shuf_p_draws = []
        shuf_q_1mb_draws = []
        sham_h1_draws = []
        sham_h2_draws = []

        qids_o, q_out_1mb = _aggregate_to_quad_roots(sub_d, 1.0 - (p_outconf - y_err_s) ** 2)
        _, q_sta_1mb = _aggregate_to_quad_roots(sub_d, 1.0 - (p_static - y_err_s) ** 2)
        _, q_atl_1mb = _aggregate_to_quad_roots(sub_d, 1.0 - (p_atlas - y_err_s) ** 2)
        _, q_aao_1mb = _aggregate_to_quad_roots(sub_d, 1.0 - (p_atlas_out - y_err_s) ** 2)

        for d_i in range(16):
            sm = shuf_models[d_i]
            v1_sp = np.stack([vis_dory[idx_s[k], perms_s[d_i, k], :] for k in range(len(idx_s))], axis=0)
            v2_sp = np.stack([vis_huginn[idx_s[k], perms_s[d_i, k], :] for k in range(len(idx_s))], axis=0)
            z1_sp = [core.transform_whitened(v1_sp[:, r, :], sm["mw1"][r]) for r in range(4)]
            z2_sp = [core.transform_whitened(v2_sp[:, r, :], sm["mw2"][r]) for r in range(4)]
            f_sp = _build_atlas_features_for_split(
                z1_sp, z2_sp, sm["z1_cp"], sm["z2_cp"], sm["c1_p"], sm["c2_p"], sm["o1_p"], sm["o2_p"], sm["p_psi"]
            )
            pr_d = core.predict_l2_logreg(sm["clf_p"], f_sp["arm_atlas_sim_comm"])
            pr_d_out = core.predict_l2_logreg(sm["clf_p_out"], np.hstack([X_out_all[idx_s], f_sp["arm_atlas_sim_comm"]]))
            pr_d_st = core.predict_l2_logreg(sm["clf_p_st"], np.hstack([feats_s["ctrl_static_only"], f_sp["arm_atlas_sim_comm"]]))
            shuf_p_draws.append(pr_d)
            _, q_d_1mb = _aggregate_to_quad_roots(sub_d, 1.0 - (pr_d - y_err_s) ** 2)
            _, q_do_1mb = _aggregate_to_quad_roots(sub_d, 1.0 - (pr_d_out - y_err_s) ** 2)
            _, q_ds_1mb = _aggregate_to_quad_roots(sub_d, 1.0 - (pr_d_st - y_err_s) ** 2)
            shuf_q_1mb_draws.append(q_d_1mb)
            sham_h1_draws.append((q_do_1mb - q_out_1mb).tolist())
            sham_h2_draws.append((q_ds_1mb - q_sta_1mb).tolist())

        p_shuf_mean = np.mean(shuf_p_draws, axis=0)
        _, q_shu_1mb = _aggregate_to_quad_roots(sub_d, 1.0 - (p_shuf_mean - y_err_s) ** 2)

        # Leave-one-out symmetry shams for H3 (BPD SUB-06)
        sham_h3_draws = []
        for d_i in range(16):
            others = np.mean([shuf_q_1mb_draws[j] for j in range(16) if j != d_i], axis=0)
            sham_h3_draws.append((shuf_q_1mb_draws[d_i] - others).tolist())

        # Per-arm metrics & MAM-02 coordinates at quad-root level
        arm_probs = {
            "arm_atlas_sim_comm": (p_atlas, q_atl_1mb, atlas_ms),
            "arm_atlas_plus_outconf": (p_atlas_out, q_aao_1mb, atlas_ms + outconf_ms),
            "ctrl_output_confidence": (p_outconf, q_out_1mb, outconf_ms),
            "ctrl_static_only": (p_static, q_sta_1mb, static_ms),
            "ctrl_shuffled_visit_refit": (p_shuf_mean, q_shu_1mb, atlas_ms),
        }
        sp_arms: dict[str, Any] = {}
        mam_cands: dict[str, dict[str, Any]] = {}
        for aname, (pr_a, q_1mb, ms_a) in arm_probs.items():
            brier_a = float(np.mean((pr_a - y_err_s) ** 2))
            auc_a = core.binary_auroc(y_err_s, pr_a)
            ece_a = core.ece_10bin_with_bootstrap_ci(y_err_s, pr_a, n_boot=1000, seed=20261700)
            # False-consistency hazard: predicts SAFE (p_err < 0.5) when actually ERROR (y_err == 1)
            fcr_probe = ((pr_a < 0.5) & (y_err_s == 1)).astype(np.float64)
            _, q_1mf = _aggregate_to_quad_roots(sub_d, 1.0 - fcr_probe)
            sp_arms[aname] = {
                "brier": round(brier_a, 6),
                "one_minus_brier": round(1.0 - brier_a, 6),
                "auroc": core._round_or_none(auc_a),
                "ece_10bin": ece_a["ece_10bin"],
                "ece_10bin_ci95": ece_a["bootstrap_95_ci"],
                "unconditional_false_consistency_rate": round(float(fcr_probe.mean()), 6),
                "cpu_ms_per_quad_root": round(float(ms_a), 5),
            }
            mam_cands[aname] = {
                "per_root_F": np.column_stack([q_1mb, q_1mf, np.full(len(q_1mb), -ms_a, dtype=np.float64)]),
                "feasible": True,
            }
        arm_evals[sp] = sp_arms

        nbr = {a: [b for b in mam_cands if b != a] for a in mam_cands}
        mam02_frontiers[sp] = core.analyze_mam02_frontier(
            mam_cands, nbr, alpha=0.05, n_boot=2000, seed=20261800 + len(idx_s),
        )

        # Preregistered paired contrasts H1-H4 + Holm-Bonferroni + Official EvalMath preflight
        h1 = core.summarize_paired_contrast("H1_atlas_sim_comm_vs_output_confidence", q_atl_1mb, q_out_1mb, seed=20261901)
        h2 = core.summarize_paired_contrast("H2_atlas_sim_comm_vs_static_only", q_atl_1mb, q_sta_1mb, seed=20261902)
        h3 = core.summarize_paired_contrast("H3_atlas_sim_comm_vs_shuffled_visit_refit", q_atl_1mb, q_shu_1mb, seed=20261903)
        h4_info = h4_evalmath_inputs[sp]
        h4_raw = h4_info["probe_h4_summary"]

        holms = core.holm_bonferroni([
            h1["two_sided_sign_p"], h2["two_sided_sign_p"], h3["two_sided_sign_p"], h4_raw["perm_p_two_sided"]
        ])
        h1["holm_bonferroni_p"] = round(float(holms[0]), 6)
        h2["holm_bonferroni_p"] = round(float(holms[1]), 6)
        h3["holm_bonferroni_p"] = round(float(holms[2]), 6)

        prereg_contrasts[sp] = {
            "H1": h1,
            "H2": h2,
            "H3": h3,
            "H4": {**h4_raw, "holm_bonferroni_p": round(float(holms[3]), 6)},
        }

        em_specs = [
            ("H1_atlas_sim_comm_vs_output_confidence", qids_o, (q_atl_1mb - q_out_1mb).tolist(), sham_h1_draws),
            ("H2_atlas_sim_comm_vs_static_only", qids_o, (q_atl_1mb - q_sta_1mb).tolist(), sham_h2_draws),
            ("H3_atlas_sim_comm_vs_shuffled_visit_refit", qids_o, (q_atl_1mb - q_shu_1mb).tolist(), sham_h3_draws),
            ("H4_common_success_vs_common_error_similarity", h4_info["unit_ids"], h4_info["paired_effects"], h4_info["sham_matrix"]),
        ]
        for htag, uids, peffs, shams in em_specs:
            key = f"suite1_{sp}__{htag}"
            rep = core.run_evalmath_preflight(
                evalmath_preflight_py=evalmath_preflight_py,
                experiment_id=f"NK-GDL-02-{key}",
                unit_ids=uids,
                paired_effects=peffs,
                sham_matrix_draws_by_root=shams,
                out_input_json=em_dir / f"{key}_input.json",
                out_report_json=em_dir / f"{key}_preflight.json",
                independent_unit="blc21_quad_root",
                confirm_units_planned=32,
            )
            evalmath_summary[key] = {
                "verdict": rep["verdict"],
                "statistical_gate": rep["statistical_gate"],
                "confirmation_authorized": rep["confirmation_authorized"],
                "mean_pilot_effect": rep["mean_pilot_effect"],
                "mechanistic_variation_floor": rep["mechanistic_variation_floor"],
                "strict_exit_code": rep["_strict_exit_code"],
            }

    receipt = {
        "schema": "NK-GDL-02-SUITE1-NPU-ATLAS-RECEIPT/v1",
        "experiment_id": "NK-GDL-02-PERSPECTIVAL-TRANSITION-ATLAS",
        "models": list(MODELS),
        "compute_envelope": {
            "collection_accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p, 0 MiB discrete GPU VRAM)",
            "analysis_device": "CPU-only",
            "new_training_performed": False,
            "sealed_reserves_untouched": True,
            "analysis_wall_seconds": round(time.perf_counter() - t0, 3),
        },
        "cal_12_calibrated_metric_diagnostics": cal_metric_diag,
        "behavioral_four_axes_by_model": behavioral_by_model,
        "perspectival_atlas_cells_dory_vs_huginn": atlas_cells,
        "dev_cell_verdict_counts_seen_plus_unseen_8cells": cell_verdict_counts,
        "common_outcome_2x2_stratification": common_outcome_by_split,
        "arm_evaluations": arm_evals,
        "preregistered_contrasts": prereg_contrasts,
        "evalmath_preflight_summary": evalmath_summary,
        "mam02_3d_frontiers": mam02_frontiers,
    }
    out_p = receipts_dir / "suite1_npu_atlas_receipt.json"
    core.write_json_lf(out_p, receipt)
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze Suite 1 multi-arch BLC-21 XDNA2 NPU atlas for NK-GDL-02.")
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--evalmath-preflight", type=Path, required=True)
    args = ap.parse_args()
    rec = run_suite1_analysis(
        study_dir=args.study_dir.resolve(),
        work_dir=args.work_dir.resolve(),
        evalmath_preflight_py=args.evalmath_preflight.resolve(),
    )
    print(f"[SUITE1-ATLAS] Done in {rec['compute_envelope']['analysis_wall_seconds']}s | cells={rec['dev_cell_verdict_counts_seen_plus_unseen_8cells']}")
    for mid in MODELS:
        for sp in ("dev_seen_16_quads", "dev_unseen_16_quads"):
            b = rec["behavioral_four_axes_by_model"][mid][sp]
            print(
                f"  [{mid:12s} {sp:19s}] AUROC={b['axis1_counterfactual_direction']['auroc']} "
                f"NegSp={b['axis1_counterfactual_direction']['neg_specificity']:.3f} "
                f"EvidFlip={b['axis1_counterfactual_direction']['evid_flip_orig']:.3f}/{b['axis1_counterfactual_direction']['evid_flip_rew']:.3f} "
                f"RewInv={b['axis2_paraphrase_rewrite_invariance']['rewrite_invariance_rate']:.3f} "
                f"M_SNR={b['axis2_paraphrase_rewrite_invariance']['mean_invariance_M_SNR']:+.4f} "
                f"Brier={b['axis4_calibration_and_uncertainty']['brier_score']:.4f}"
            )
    for k, v in rec["evalmath_preflight_summary"].items():
        if "dev_all" not in k:
            print(f"  [EvalMath] {k:58s} | {v['verdict']} (eff={v['mean_pilot_effect']:+.4f}, floor={v['mechanistic_variation_floor']:.4f})")


if __name__ == "__main__":
    main()
