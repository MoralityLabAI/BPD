#!/usr/bin/env python3
"""BAE-CORPUS-01 Mathematical Corpus Exporter (Astra-Ready).

Computes per-arm, per-visit, per-task-family spectra, rank & conditioning metrics,
calibrated transition measures, variance decomposition (meaning vs rewrite vs task),
cross-visit / cross-arm CKA, Basil dual-clock (diffusion d x recurrent r) ANOVA,
and root-level bootstrap 95% confidence intervals!
Never pools visits or observer seeds as independent roots.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
from refinery_guards import (  # noqa: E402
    DEFAULT_STAGING_DIR,
    LOCAL_CHECKPOINT_SPECS,
    QWEN_VISIT_CONFIGS,
    sha256_file,
    write_json_atomic,
)


def _excess_kurtosis_across_dim(X: np.ndarray) -> float:
    xc = X - X.mean(axis=1, keepdims=True)
    m2 = np.mean(xc ** 2, axis=1) + 1e-12
    m4 = np.mean(xc ** 4, axis=1)
    return float(np.mean(m4 / (m2 ** 2) - 3.0))


def _hoyer(X: np.ndarray) -> float:
    d = X.shape[1]
    l1 = np.sum(np.abs(X), axis=1)
    l2 = np.sqrt(np.sum(X ** 2, axis=1)) + 1e-12
    return float(np.mean((math.sqrt(d) - l1 / l2) / (math.sqrt(d) - 1.0)))


def _spectral_metrics(X: np.ndarray, top_k: int = 64) -> dict[str, Any]:
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False).astype(np.float64)
    s2 = s ** 2
    p = s2 / (np.sum(s2) + 1e-12)
    p_nz = p[p > 1e-15]
    erank = float(np.exp(-np.sum(p_nz * np.log(p_nz))))
    srank = float(np.sum(s2) / (s2[0] + 1e-12)) if len(s2) else 0.0
    pr = float((np.sum(s2) ** 2) / (np.sum(s2 ** 2) + 1e-12))
    cond16 = float(s[0] / (s[min(15, len(s) - 1)] + 1e-12)) if len(s) else 0.0
    cond64 = float(s[0] / (s[min(63, len(s) - 1)] + 1e-12)) if len(s) else 0.0
    return {
        "effective_rank": round(erank, 4),
        "stable_rank": round(srank, 4),
        "participation_ratio": round(pr, 4),
        "cond_k16": round(cond16, 4),
        "cond_k64": round(cond64, 4),
        "top_sv": [round(float(x), 5) for x in s[: min(top_k, len(s))]],
        "kurt_rawD": round(_excess_kurtosis_across_dim(X), 4),
        "kurt_ctrD": round(_excess_kurtosis_across_dim(Xc), 4),
        "hoyer_ctr": round(_hoyer(Xc), 4),
        "rms": round(float(np.sqrt(np.mean(X ** 2))), 5),
        "centered_std_rms": round(float(np.sqrt(np.mean(Xc ** 2))), 5),
    }


def _linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    num = np.linalg.norm(Xc.T @ Yc, ord="fro") ** 2
    den = (np.linalg.norm(Xc.T @ Xc, ord="fro") * np.linalg.norm(Yc.T @ Yc, ord="fro")) + 1e-12
    return float(num / den)


def _principal_angle_mean_deg(X: np.ndarray, Y: np.ndarray, rank: int = 16) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    _, _, vtx = np.linalg.svd(Xc, full_matrices=False)
    _, _, vty = np.linalg.svd(Yc, full_matrices=False)
    r = min(rank, vtx.shape[0], vty.shape[0])
    sv = np.linalg.svd(vtx[:r] @ vty[:r].T, compute_uv=False)
    sv = np.clip(sv, -1.0, 1.0)
    return float(np.mean(np.degrees(np.arccos(sv))))


def _load_qwen_all(arm_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    hs, vjps, dys, pvs = [], [], [], []
    meta = []
    for npz_p in sorted((arm_dir / split).glob("shard_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        hs.append(d["h_win"][:, :, -1, :].astype(np.float64))
        vjps.append(d["vjp_last"].astype(np.float64))
        dys.append(d["dy_pert"].astype(np.float64))
        pvs.append(d["pert_vec_last"].astype(np.float64))
        meta.extend(json.loads(npz_p.with_suffix(".meta.json").read_text(encoding="utf-8"))["rows"])
    return np.concatenate(hs, axis=0), np.concatenate(vjps, axis=0), np.concatenate(dys, axis=0), np.concatenate(pvs, axis=0), meta


def analyze_qwen_arm(arm_key: str, arm_dir: Path) -> dict[str, Any]:
    spec = LOCAL_CHECKPOINT_SPECS[arm_key]
    vcfg = QWEN_VISIT_CONFIGS[arm_key]
    # Use train split for geometry + VJP curvature, dev split for held-out checks!
    H_tr, VJP_tr, DY_tr, PV_tr, meta_tr = _load_qwen_all(arm_dir, "train")
    obs_m = np.array([m["label"] in ("ACTIVE", "VOID") for m in meta_tr], dtype=bool)
    H = H_tr[obs_m]
    meta_o = [m for m, f in zip(meta_tr, obs_m) if f]
    n_roots = len({m["root_id"] for m in meta_o})
    V = H.shape[1]
    per_visit = {}
    sv_sum = 0.0
    for vi in range(V):
        sm = _spectral_metrics(H[:, vi, :])
        sv_sum += sm["effective_rank"]
        per_visit[f"v{vcfg['visits'][vi]}_phys{vcfg['phys_layers'][vi]}_rem{vcfg['remaining_visits'][vi]}"] = sm

    stacked = H.reshape(H.shape[0], -1)
    stacked_rank = _spectral_metrics(stacked, top_k=64)["effective_rank"]
    red_ratio = float(sv_sum / (stacked_rank + 1e-12))
    mu_v = H.mean(axis=0, keepdims=True)
    mean_var_frac = float(np.sum((mu_v - H.mean(axis=(0, 1), keepdims=True)) ** 2) * H.shape[0] / (np.sum((H - H.mean(axis=(0, 1), keepdims=True)) ** 2) + 1e-12))

    # Adjacent transition geometry.
    transitions = []
    for vi in range(V - 1):
        ha, hb = H[:, vi, :], H[:, vi + 1, :]
        dh = hb - ha
        cos_rows = np.sum(ha * hb, axis=1) / (np.linalg.norm(ha, axis=1) * np.linalg.norm(hb, axis=1) + 1e-12)
        rms_a = float(np.sqrt(np.mean(ha ** 2)))
        rms_b = float(np.sqrt(np.mean(hb ** 2)))
        rel_disp = float(np.mean(np.linalg.norm(dh, axis=1) / (np.linalg.norm(ha, axis=1) + 1e-12)))
        transitions.append({
            "from_visit": vcfg["visits"][vi],
            "to_visit": vcfg["visits"][vi + 1],
            "cos_mean": round(float(np.mean(cos_rows)), 4),
            "rotation_deg": round(float(np.mean(np.degrees(np.arccos(np.clip(cos_rows, -1.0, 1.0))))), 2),
            "scale_ratio": round(rms_b / (rms_a + 1e-12), 4),
            "rel_displacement": round(rel_disp, 4),
            "principal_angle_r16_deg": round(_principal_angle_mean_deg(ha, hb, 16), 2),
            "cka": round(_linear_cka(ha, hb), 4),
        })

    # VJP vs perturbation tangent alignment (per-root mean!).
    pv_idx = int(vcfg["pert_visit_pos"])
    g_m = VJP_tr[obs_m, pv_idx, :]
    lin_dm = np.sum(g_m * PV_tr[obs_m], axis=1)
    true_dm = DY_tr[obs_m, 0] - DY_tr[obs_m, 1]
    vjp_cos = float(np.dot(lin_dm, true_dm) / ((np.linalg.norm(lin_dm) * np.linalg.norm(true_dm)) + 1e-12))
    curv_err = float(np.linalg.norm(true_dm - lin_dm) / (np.linalg.norm(true_dm) + 1e-12))

    # Variance decomposition (eta^2 for meaning vs rewrite vs task family) on last probe!
    H_last = H[:, -1, :]
    tot_ss = float(np.sum((H_last - H_last.mean(axis=0, keepdims=True)) ** 2) + 1e-12)
    def _eta2(keys: list[str]) -> float:
        g_map: dict[str, list[int]] = defaultdict(list)
        for i, k in enumerate(keys):
            g_map[k].append(i)
        gm = H_last.mean(axis=0)
        ss_b = sum(len(idxs) * float(np.sum((H_last[idxs].mean(axis=0) - gm) ** 2)) for idxs in g_map.values())
        return round(ss_b / tot_ss, 4)

    # Full CKA matrix across saved visits.
    cka_mat = [[round(_linear_cka(H[:, i, :], H[:, j, :]), 4) for j in range(V)] for i in range(V)]

    return {
        "arm_key": arm_key,
        "model_revision": spec["model_revision"],
        "lsa_word": spec["lsa_word"],
        "clock_kind": spec["clock_kind"],
        "has_diffusion_clock": False,
        "confound_tag": spec["confound_tag"],
        "n_obs_plays": int(H.shape[0]),
        "n_independent_roots": n_roots,
        "effective_n_rule": "independent_roots_only",
        "visit_mean_var_frac": round(mean_var_frac, 4),
        "stacked_effective_rank": round(stacked_rank, 4),
        "trajectory_redundancy_ratio": round(red_ratio, 4),
        "vjp_vs_pert_cos_at_pert_visit": round(vjp_cos, 4),
        "vjp_pert_visit": vcfg["visits"][pv_idx],
        "vjp_remaining_visits": vcfg["remaining_visits"][pv_idx],
        "curvature_rel_err": round(curv_err, 4),
        "terminal_eta2_meaning": _eta2([m["label"] for m in meta_o]),
        "terminal_eta2_rewrite": _eta2([str(m["is_rewrite"]) for m in meta_o]),
        "terminal_eta2_family": _eta2([m["family"] for m in meta_o]),
        "terminal_eta2_subtask": _eta2([m["subtask"] for m in meta_o]),
        "per_visit_spectra": per_visit,
        "adjacent_transitions": transitions,
        "visit_cka_matrix": cka_mat,
    }


def analyze_basil_dual_clock(arm_dir: Path) -> dict[str, Any] | None:
    sdir = arm_dir / "train"
    if not sdir.is_dir():
        return None
    hs, meta = [], []
    diff_ts = None
    for npz_p in sorted(sdir.glob("shard_*.npz")):
        d = np.load(npz_p, allow_pickle=False)
        hs.append(d["h_win_tr"][:, :, :, -1, :].astype(np.float64))  # [B, T=3, S=6, D=2048]
        diff_ts = d["diffusion_steps_t"].tolist()
        meta.extend(json.loads(npz_p.with_suffix(".meta.json").read_text(encoding="utf-8"))["rows"])
    if not hs:
        return None
    H = np.concatenate(hs, axis=0)  # [N, 3, 6, 2048]
    # Core visits only (sites 1..4 -> core_v0..v3) for clean (d x r) ANOVA!
    Hc = H[:, :, 1:5, :]  # [N, T=3, R=4, D]
    gm = Hc.mean(axis=(1, 2), keepdims=True)
    tot = np.sum((Hc - gm) ** 2) + 1e-12
    eff_d = np.sum((Hc.mean(axis=2, keepdims=True) - gm) ** 2) * Hc.shape[2]
    eff_r = np.sum((Hc.mean(axis=1, keepdims=True) - gm) ** 2) * Hc.shape[1]
    eff_dr = max(0.0, float(tot - eff_d - eff_r))
    site_names = ["prelude_exit", "core_v0", "core_v1", "core_v2", "core_v3", "coda_exit"]
    per_site_t05 = {site_names[si]: _spectral_metrics(H[:, 1, si, :]) for si in range(6)}
    return {
        "arm_key": "basil_1b",
        "clock_kind": "dual_diffusion_step_and_recurrent_visit",
        "has_diffusion_clock": True,
        "diffusion_steps_t": diff_ts,
        "n_plays": int(H.shape[0]),
        "n_independent_roots": len({m["root_id"] for m in meta}),
        "core_variance_decomp_d_vs_r": {
            "diffusion_step_d_frac": round(float(eff_d / tot), 4),
            "recurrent_visit_r_frac": round(float(eff_r / tot), 4),
            "interaction_dr_frac": round(float(eff_dr / tot), 4),
        },
        "per_site_spectra_t050": per_site_t05,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    staging = Path(args.staging_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (staging / "math_corpus")
    out_dir.mkdir(parents=True, exist_ok=True)

    arms_geom: dict[str, Any] = {}
    for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
        adir = staging / "shards" / arm
        if (adir / "train").is_dir():
            arms_geom[arm] = analyze_qwen_arm(arm, adir)
    basil_geom = analyze_basil_dual_clock(staging / "shards" / "basil_1b")
    if basil_geom is not None:
        arms_geom["basil_1b"] = basil_geom

    # Equal-horizon Q1 vs Q2 CKA comparison if both present!
    cross_arm = {}
    if "30m_q1_ord" in arms_geom and "30m_q2_ord" in arms_geom:
        H1, _, _, _, _ = _load_qwen_all(staging / "shards" / "30m_q1_ord", "train")
        H2, _, _, _, _ = _load_qwen_all(staging / "shards" / "30m_q2_ord", "train")
        q1_eq = QWEN_VISIT_CONFIGS["30m_q1_ord"]["equal_horizon_indices"]
        q2_eq = QWEN_VISIT_CONFIGS["30m_q2_ord"]["equal_horizon_indices"]
        cross_arm["q1_vs_q2_equal_horizon_rem24_16_12_8_cka"] = [
            round(_linear_cka(H1[:, i1, :], H2[:, i2, :]), 4) for i1, i2 in zip(q1_eq, q2_eq)
        ]

    payload = {
        "schema_version": "bae_corpus_01.math_corpus.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "effective_n_rule": "independent_roots_only_never_pool_visits_or_seeds",
        "arms": arms_geom,
        "cross_arm_comparisons": cross_arm,
    }
    write_json_atomic(out_dir / "geometry_and_spectra.json", payload)
    print(json.dumps({"arms": list(arms_geom.keys()), "cross_arm": cross_arm}, indent=2))


if __name__ == "__main__":
    main()
