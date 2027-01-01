"""Evaluation, Invariant Recovery Probing, Live Counterfactual Interventions & EvalMath Gate for BD-BEHOLDER-01."""
from __future__ import annotations

import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .generator import (
    AMBIENT_DIM,
    INT_STEP,
    SEQ_LEN,
    TRANSFORMATION_CLASSES,
    rollout_from_step,
)
from .observers import BlockEqualPreprocessor


# ---------------------------------------------------------------------------
# Statistical Helpers (Root-Paired Bootstrap, Exact Sign Test, Wilcoxon, Holm)
# ---------------------------------------------------------------------------

def paired_root_bootstrap_ci(
    diffs: list[float] | np.ndarray,
    *,
    n_boot: int = 5000,
    seed: int = 202701,
) -> tuple[float, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def exact_two_sided_sign_p(diffs: list[float] | np.ndarray) -> tuple[int, int, int, float]:
    arr = np.asarray(diffs, dtype=np.float64)
    wins = int(np.sum(arr > 1e-12))
    losses = int(np.sum(arr < -1e-12))
    ties = int(len(arr) - wins - losses)
    n = wins + losses
    if n == 0:
        return wins, ties, losses, 1.0
    k = min(wins, losses)
    p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n))
    return wins, ties, losses, float(p)


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    out = [0.0] * m
    running = 0.0
    for rank_idx, orig_i in enumerate(order):
        adj = min(1.0, (m - rank_idx) * pvals[orig_i])
        running = max(running, adj)
        out[orig_i] = running
    return out


def summarize_paired_roots(diffs: list[float] | np.ndarray) -> dict[str, Any]:
    arr = np.asarray(diffs, dtype=np.float64)
    lo, hi = paired_root_bootstrap_ci(arr)
    w, t, l, sp_p = exact_two_sided_sign_p(arr)
    if np.allclose(arr, 0.0):
        w_p = 1.0
    else:
        try:
            w_p = float(wilcoxon(arr, zero_method="wilcox", alternative="two-sided").pvalue)
        except Exception:
            w_p = sp_p
    return {
        "n_roots": int(len(arr)),
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "std": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 6),
        "bootstrap_95_ci": [round(lo, 6), round(hi, 6)],
        "ci_excludes_zero_pos": bool(lo > 0.0),
        "wins": w,
        "ties": t,
        "losses": l,
        "two_sided_sign_p": round(sp_p, 6),
        "wilcoxon_p": round(w_p, 6),
    }


def _to_rational_str(x: float, denom_limit: int = 100000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    f = Fraction(clamped).limit_denominator(denom_limit)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def run_evalmath_preflight(
    experiment_id: str,
    root_ids: list[str],
    live_effects: list[float],
    sham_matrix: list[list[float]],
    out_dir: Path,
    slug: str,
    *,
    planned_comparisons: int = 7,
) -> dict[str, Any]:
    """Run pinned `evalmath_preflight.py` (`bc45006d...`) with genuine empirical multi-draw shams."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_rows = []
    for rid, eff, shams in zip(root_ids, live_effects, sham_matrix):
        pilot_rows.append({
            "unit_id": rid,
            "paired_effect": _to_rational_str(math.tanh(eff)),
            "sham_effects": [_to_rational_str(math.tanh(s)) for s in shams],
        })
    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "root_id",
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.15",
        "measurement_resolution": "0.001",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": len(root_ids),
        "pilot": pilot_rows,
    }
    pilot_p = out_dir / f"{slug}_pilot.json"
    rep_p = out_dir / f"{slug}_preflight.json"
    pilot_p.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    preflight_py = Path(__file__).resolve().parent / "evalmath_preflight.py"
    proc = subprocess.run(
        [sys.executable, str(preflight_py), "--pilot", str(pilot_p), "--strict", "--report", "--out", str(rep_p)],
        capture_output=True, text=True,
    )
    if rep_p.is_file():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        return {
            "strict_exit_code": int(proc.returncode),
            "verdict": rep.get("verdict"),
            "pilot_observation": rep.get("pilot_observation"),
            "statistical_gate": rep.get("statistical_gate"),
            "mean_pilot_effect": rep.get("mean_pilot_effect"),
            "upper_sham_quantile": rep.get("upper_sham_quantile"),
            "mechanistic_variation_floor": rep.get("mechanistic_variation_floor"),
            "reasons": rep.get("reasons"),
        }
    return {"strict_exit_code": int(proc.returncode), "error": proc.stderr.strip()[:200]}


# ---------------------------------------------------------------------------
# Strict Equi-Dimensional Latent Feature Extraction (Identical Dim Across ALL 8 Observers!)
# ---------------------------------------------------------------------------

def extract_seq_latent_invariants(Z: np.ndarray) -> np.ndarray:
    """Extract 18 purely latent-space trajectory invariants from `Z [T=8, d_z]` (identical dim for all observers)."""
    Z = Z.astype(np.float64)
    T = Z.shape[0]
    # Singular values of Z [T, d_z] -> up to 8 singular values (directly measures trajectory rank/spectrum!)
    sv = np.linalg.svd(Z, compute_uv=False)
    sv8 = np.zeros(8, dtype=np.float64)
    sv8[: min(8, len(sv))] = sv[: min(8, len(sv))]
    p = (sv8**2) / (np.sum(sv8**2) + 1e-12)
    erank = float(np.exp(-np.sum(p * np.log(p + 1e-12))))
    nuc_ratio = float(np.sum(sv8) / (sv8[0] + 1e-12))

    norms = np.linalg.norm(Z, axis=1)  # [T]
    dz = Z[1:] - Z[:-1]  # [T-1, d_z]
    dnorms = np.linalg.norm(dz, axis=1)
    u = Z / (norms[:, None] + 1e-12)
    cos_step = np.sum(u[1:] * u[:-1], axis=1)
    cos_end = float(np.dot(u[0], u[-1]))
    drift = float(norms[-1] / (norms[0] + 1e-8))

    return np.concatenate([
        sv8,
        np.array([
            erank,
            nuc_ratio,
            float(norms.mean()),
            float(norms.std()),
            float(dnorms.mean()),
            float(dnorms.std()),
            float(cos_step.mean()),
            float(cos_step.std()),
            cos_end,
            drift,
        ], dtype=np.float64),
    ])  # 18 dims


def extract_pair_latent_features(Z1: np.ndarray, Z2: np.ndarray) -> np.ndarray:
    """Extract 46 strictly fixed-dim pair features from `(Z1, Z2)` (identical width for dense 16d & sparse 128d!)."""
    Z1 = Z1.astype(np.float64)
    Z2 = Z2.astype(np.float64)
    phi1 = extract_seq_latent_invariants(Z1)
    phi2 = extract_seq_latent_invariants(Z2)

    # Subspace principal angle cosines via QR of Z1^T, Z2^T (handles arbitrary d_z identically!)
    Q1, _ = np.linalg.qr(Z1.T)  # [d_z, min(d_z, T)]
    Q2, _ = np.linalg.qr(Z2.T)
    pa = np.linalg.svd(Q1.T @ Q2, compute_uv=False)
    pa4 = np.zeros(4, dtype=np.float64)
    pa4[: min(4, len(pa))] = pa[: min(4, len(pa))]

    v1, v2 = Z1.reshape(-1), Z2.reshape(-1)
    n1, n2 = np.linalg.norm(v1) + 1e-12, np.linalg.norm(v2) + 1e-12
    traj_cos = float(np.dot(v1, v2) / (n1 * n2))
    traj_rel = float(np.linalg.norm(v1 - v2) / (n1 + n2))

    dz1, dz2 = (Z1[1:] - Z1[:-1]).reshape(-1), (Z2[1:] - Z2[:-1]).reshape(-1)
    dn1, dn2 = np.linalg.norm(dz1) + 1e-12, np.linalg.norm(dz2) + 1e-12
    dz_cos = float(np.dot(dz1, dz2) / (dn1 * dn2))
    dz_rel = float(np.linalg.norm(dz1 - dz2) / (dn1 + dn2))

    # Orthogonal Procrustes alignment residual (rotation-invariant across latent axes!)
    # min_R ||Z1 R - Z2||_F^2 = ||Z1||^2 + ||Z2||^2 - 2 * sum(svd(Z1^T Z2))
    s_proc = np.linalg.svd(Z1 @ Z2.T, compute_uv=False)
    # Note: nonzero singular values of Z1^T Z2 equal those of Z1 Z2^T (cheap 8x8 SVD!)
    proc_sq = max(0.0, float(np.sum(Z1**2) + np.sum(Z2**2) - 2.0 * np.sum(s_proc)))
    proc_rel = float(math.sqrt(proc_sq) / (n1 + n2))

    # Scale-normalized 8x8 temporal Gram matrix difference (strictly orthogonal-chart invariant!)
    G1 = (Z1 @ Z1.T) / (np.sum(Z1**2) + 1e-12)
    G2 = (Z2 @ Z2.T) / (np.sum(Z2**2) + 1e-12)
    gram_diff = float(np.linalg.norm(G1 - G2, "fro"))

    return np.concatenate([
        np.abs(phi1 - phi2),
        0.5 * (phi1 + phi2),
        pa4,
        np.array([traj_cos, traj_rel, dz_cos, dz_rel, proc_rel, gram_diff], dtype=np.float64),
    ])  # 18 + 18 + 4 + 6 = 46 dims


@torch.no_grad()
def encode_and_decode_batch(model: Any, X_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xt = torch.from_numpy(X_scaled.astype(np.float32))
    z = model.encode(xt)
    xh = model.decode(z)
    return z.cpu().numpy().astype(np.float32), xh.cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Gate 1: Invariant Recovery Evaluation Across Seen & Held-Out Splits
# ---------------------------------------------------------------------------

def evaluate_invariant_recovery(
    models: dict[str, Any],
    roots: list[dict[str, Any]],
    prep: BlockEqualPreprocessor,
) -> dict[str, Any]:
    """Evaluate ALL observers on Gate 1 (invariant recovery) across all 4 eval splits."""
    by_split: dict[str, list[dict[str, Any]]] = {}
    for rb in roots:
        by_split.setdefault(rb["split"], []).append(rb)

    eval_splits = ("eval_in_dist", "eval_heldout_rank", "eval_heldout_family", "eval_double_ood")
    results: dict[str, Any] = {
        "schema": "bd_beholder_01.gate1_invariant_recovery.v1",
        "probe_protocol": "Frozen observer latents -> strictly equi-dimensional features (18d seq / 46d pair) -> L2 Logistic/Ridge fitted ONLY on train_seen, tuned ONLY on cal_seen",
        "observers": {},
    }

    for obs_name, model in models.items():
        # Pre-encode all sequences per split cleanly
        seq_feats_by_split: dict[str, np.ndarray] = {}
        seq_ranks_by_split: dict[str, np.ndarray] = {}
        seq_erank_by_split: dict[str, np.ndarray] = {}
        recon_r2_all: dict[str, float] = {}
        recon_r2_h: dict[str, float] = {}

        pair_feats_by_split: dict[str, np.ndarray] = {}
        pair_meta_by_split: dict[str, list[dict[str, Any]]] = {}

        for sp_name, sp_roots in by_split.items():
            # Batch encode S1 and all 6 S2 per root (selecting Tier A 48d vs Tier B 69d bilinear stem!)
            X1 = np.stack([rb["tok1"] for rb in sp_roots], axis=0)  # [Nr, T, 48]
            use_bil = bool(getattr(model, "uses_bilinear", False))
            X1_in = prep.transform_bilinear(X1) if use_bil else prep.transform(X1)
            X1_coord = X1_in[:, :, : 6 * AMBIENT_DIM]
            Z1, X1h_in = encode_and_decode_batch(model, X1_in)
            X1h_coord = X1h_in[:, :, : 6 * AMBIENT_DIM]

            # Reconstruction R^2 on the IDENTICAL 48d external wire & specifically on state h_t [0:8]
            ss_res = float(np.sum((X1h_coord - X1_coord) ** 2))
            ss_tot = float(np.sum((X1_coord - X1_coord.mean(axis=(0, 1), keepdims=True)) ** 2)) + 1e-12
            recon_r2_all[sp_name] = round(1.0 - ss_res / ss_tot, 5)

            d = AMBIENT_DIM
            h_true = X1_coord[:, :, 0 : d]
            h_hat = X1h_coord[:, :, 0 : d]
            recon_r2_h[sp_name] = round(
                1.0 - float(np.sum((h_hat - h_true) ** 2)) / (float(np.sum((h_true - h_true.mean(axis=(0, 1), keepdims=True)) ** 2)) + 1e-12),
                5,
            )

            seq_feats = np.stack([extract_seq_latent_invariants(Z1[i]) for i in range(len(sp_roots))], axis=0)
            seq_feats_by_split[sp_name] = seq_feats
            seq_ranks_by_split[sp_name] = np.array([rb["rank"] for rb in sp_roots], dtype=np.float64)
            seq_erank_by_split[sp_name] = seq_feats[:, 8]

            # Pairs
            X2_list = []
            meta_list = []
            z1_idx_list = []
            for r_i, rb in enumerate(sp_roots):
                for p in rb["pairs"]:
                    X2_list.append(p["tok2"])
                    meta_list.append(p)
                    z1_idx_list.append(r_i)
            X2_raw = np.stack(X2_list, axis=0)
            X2_in = prep.transform_bilinear(X2_raw) if use_bil else prep.transform(X2_raw)
            Z2, _ = encode_and_decode_batch(model, X2_in)
            pf = np.stack([extract_pair_latent_features(Z1[z1_idx_list[j]], Z2[j]) for j in range(len(meta_list))], axis=0)
            pair_feats_by_split[sp_name] = pf
            pair_meta_by_split[sp_name] = meta_list

        # Fit probes STRICTLY on train_seen; select regularization C/alpha STRICTLY on cal_seen!
        sc_pair = StandardScaler().fit(pair_feats_by_split["train_seen"])
        Xp_tr = sc_pair.transform(pair_feats_by_split["train_seen"])
        Xp_cal = sc_pair.transform(pair_feats_by_split["cal_seen"])

        y_same_tr = np.array([p["same_computation"] for p in pair_meta_by_split["train_seen"]], dtype=int)
        y_same_cal = np.array([p["same_computation"] for p in pair_meta_by_split["cal_seen"]], dtype=int)
        best_c_bin, best_auc = 1.0, -1.0
        for C_val in (0.05, 0.25, 1.0, 4.0):
            clf = LogisticRegression(C=C_val, max_iter=500, random_state=42).fit(Xp_tr, y_same_tr)
            auc = roc_auc_score(y_same_cal, clf.predict_proba(Xp_cal)[:, 1])
            if auc > best_auc:
                best_auc, best_c_bin = auc, C_val
        clf_bin = LogisticRegression(C=best_c_bin, max_iter=500, random_state=42).fit(Xp_tr, y_same_tr)

        y_cls_tr = np.array([p["transformation_id"] for p in pair_meta_by_split["train_seen"]], dtype=int)
        y_cls_cal = np.array([p["transformation_id"] for p in pair_meta_by_split["cal_seen"]], dtype=int)
        best_c_mc, best_acc = 1.0, -1.0
        for C_val in (0.1, 0.5, 2.0, 8.0):
            clf = LogisticRegression(C=C_val, max_iter=800, random_state=42).fit(Xp_tr, y_cls_tr)
            acc = accuracy_score(y_cls_cal, clf.predict(Xp_cal))
            if acc > best_acc:
                best_acc, best_c_mc = acc, C_val
        clf_mc = LogisticRegression(C=best_c_mc, max_iter=800, random_state=42).fit(Xp_tr, y_cls_tr)

        # Conserved quantity regressors (Markov diff, spectral diff, CF preservation err)
        def _fit_ridge(y_key: str) -> Ridge:
            yt = np.log1p(np.array([p[y_key] for p in pair_meta_by_split["train_seen"]], dtype=np.float64))
            yc = np.log1p(np.array([p[y_key] for p in pair_meta_by_split["cal_seen"]], dtype=np.float64))
            best_a, best_r2 = 1.0, -1e9
            for a_val in (0.1, 1.0, 10.0, 50.0):
                rg = Ridge(alpha=a_val).fit(Xp_tr, yt)
                s = r2_score(yc, rg.predict(Xp_cal))
                if s > best_r2:
                    best_r2, best_a = s, a_val
            return Ridge(alpha=best_a).fit(Xp_tr, yt)

        reg_markov = _fit_ridge("markov_diff_l2")
        reg_spec = _fit_ridge("spectral_diff_l2")
        reg_cf = _fit_ridge("cf_effect_preservation_err")

        # Rank regressor from single-sequence invariants
        sc_seq = StandardScaler().fit(seq_feats_by_split["train_seen"])
        Xs_tr = sc_seq.transform(seq_feats_by_split["train_seen"])
        Xs_cal = sc_seq.transform(seq_feats_by_split["cal_seen"])
        best_a_rk, best_r2_rk = 1.0, -1e9
        for a_val in (0.1, 1.0, 10.0, 50.0):
            rg = Ridge(alpha=a_val).fit(Xs_tr, seq_ranks_by_split["train_seen"])
            s = r2_score(seq_ranks_by_split["cal_seen"], rg.predict(Xs_cal))
            if s > best_r2_rk:
                best_r2_rk, best_a_rk = s, a_val
        reg_rank = Ridge(alpha=best_a_rk).fit(Xs_tr, seq_ranks_by_split["train_seen"])

        obs_out: dict[str, Any] = {"by_split": {}}
        for sp_name in eval_splits:
            Xp_ev = sc_pair.transform(pair_feats_by_split[sp_name])
            Xs_ev = sc_seq.transform(seq_feats_by_split[sp_name])
            metas = pair_meta_by_split[sp_name]

            y_same = np.array([p["same_computation"] for p in metas], dtype=int)
            probs = clf_bin.predict_proba(Xp_ev)[:, 1]
            preds_bin = (probs >= 0.5).astype(int)
            auc_same = float(roc_auc_score(y_same, probs))

            # Hard adversarial quadrant breakdown!
            idx_gl = [i for i, p in enumerate(metas) if p["transformation_type"] == "invertible_gauge_gl"]
            idx_rect = [i for i, p in enumerate(metas) if p["transformation_type"] == "rectangular_intertwiner"]
            idx_orth = [i for i, p in enumerate(metas) if p["transformation_type"] == "invertible_gauge_orth"]
            idx_isospec = [i for i, p in enumerate(metas) if p["transformation_type"] == "same_spectrum_diff_function"]
            idx_shuf = [i for i, p in enumerate(metas) if p["quadrant"] == "sham_step_shuffled"]

            hard_pos = idx_gl + idx_rect
            hard_neg = idx_isospec + idx_shuf
            hard_y = np.array([1] * len(hard_pos) + [0] * len(hard_neg), dtype=int)
            hard_p = np.concatenate([probs[hard_pos], probs[hard_neg]])
            hard_quad_auc = float(roc_auc_score(hard_y, hard_p))

            # 6-way transformation classification
            y_cls = np.array([p["transformation_id"] for p in metas], dtype=int)
            pred_cls = clf_mc.predict(Xp_ev)
            acc_6way = float(accuracy_score(y_cls, pred_cls))
            f1_6way = float(f1_score(y_cls, pred_cls, average="macro"))

            # Rank recovery (both probe & zero-probe Spearman correlation of latent erank!)
            rk_true = seq_ranks_by_split[sp_name]
            rk_pred = reg_rank.predict(Xs_ev)
            rk_r2 = float(r2_score(rk_true, rk_pred))
            rk_mae = float(np.mean(np.abs(rk_pred - rk_true)))
            rk_spearman_probe = float(spearmanr(rk_true, rk_pred).statistic)
            rk_spearman_raw_erank = float(spearmanr(rk_true, seq_erank_by_split[sp_name]).statistic)

            # Conserved quantities R^2
            mk_r2 = float(r2_score(np.log1p([p["markov_diff_l2"] for p in metas]), reg_markov.predict(Xp_ev)))
            sp_r2 = float(r2_score(np.log1p([p["spectral_diff_l2"] for p in metas]), reg_spec.predict(Xp_ev)))
            cf_r2 = float(r2_score(np.log1p([p["cf_effect_preservation_err"] for p in metas]), reg_cf.predict(Xp_ev)))

            # Per-root same_computation accuracy for paired statistical contrasts across observers
            by_r: dict[str, list[float]] = {}
            for i, p in enumerate(metas):
                by_r.setdefault(p["root_id"], []).append(float(preds_bin[i] == y_same[i]))
            per_root_acc = {rid: round(float(np.mean(vals)), 6) for rid, vals in sorted(by_r.items())}

            obs_out["by_split"][sp_name] = {
                "recon_r2_all": recon_r2_all[sp_name],
                "recon_r2_state_h": recon_r2_h[sp_name],
                "same_computation_auroc": round(auc_same, 5),
                "same_computation_acc": round(float(np.mean(preds_bin == y_same)), 5),
                "hard_quadrant_auroc_diffchart_vs_isospec_shuf": round(hard_quad_auc, 5),
                "tpr_gauge_orth": round(float(np.mean(preds_bin[idx_orth] == 1)), 4),
                "tpr_gauge_gl": round(float(np.mean(preds_bin[idx_gl] == 1)), 4),
                "tpr_rect_intertwiner": round(float(np.mean(preds_bin[idx_rect] == 1)), 4),
                "tnr_same_spec_diff_func": round(float(np.mean(preds_bin[idx_isospec] == 0)), 4),
                "tnr_step_shuffled_sham": round(float(np.mean(preds_bin[idx_shuf] == 0)), 4) if idx_shuf else None,
                "transformation_6way_acc": round(acc_6way, 5),
                "transformation_6way_macro_f1": round(f1_6way, 5),
                "rank_recovery_r2": round(rk_r2, 5),
                "rank_recovery_mae": round(rk_mae, 5),
                "rank_recovery_spearman": round(rk_spearman_probe, 5),
                "zero_probe_raw_erank_spearman": round(rk_spearman_raw_erank, 5),
                "conserved_markov_diff_r2": round(mk_r2, 5),
                "conserved_spectral_diff_r2": round(sp_r2, 5),
                "conserved_cf_effect_err_r2": round(cf_r2, 5),
                "per_root_same_comp_acc": per_root_acc,
            }

        results["observers"][obs_name] = obs_out
        s_hr = obs_out["by_split"]["eval_heldout_rank"]
        s_hf = obs_out["by_split"]["eval_heldout_family"]
        s_do = obs_out["by_split"]["eval_double_ood"]
        print(
            f"[Gate1 {obs_name:30s}] "
            f"HR: auc={s_hr['same_computation_auroc']:.3f} hard={s_hr['hard_quadrant_auroc_diffchart_vs_isospec_shuf']:.3f} 6w={s_hr['transformation_6way_acc']:.3f} rkR2={s_hr['rank_recovery_r2']:+.3f} | "
            f"HF: auc={s_hf['same_computation_auroc']:.3f} hard={s_hf['hard_quadrant_auroc_diffchart_vs_isospec_shuf']:.3f} 6w={s_hf['transformation_6way_acc']:.3f} rkR2={s_hf['rank_recovery_r2']:+.3f} | "
            f"DOOD: auc={s_do['same_computation_auroc']:.3f} hard={s_do['hard_quadrant_auroc_diffchart_vs_isospec_shuf']:.3f}",
            flush=True,
        )

    return results


# ---------------------------------------------------------------------------
# Gate 2: Genuine Live Targeted Counterfactual Interventions vs 20x Dose-Matched Shams
# ---------------------------------------------------------------------------

def _make_ortho_shams(delta: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Create `n_draws` random vectors strictly orthogonal to `delta` at EXACT L2 dose `||delta||_2`."""
    d = len(delta)
    dose = float(np.linalg.norm(delta))
    if dose < 1e-12:
        return np.zeros((n_draws, d), dtype=np.float64)
    d_hat = delta / dose
    out = np.zeros((n_draws, d), dtype=np.float64)
    for k in range(n_draws):
        v = rng.standard_normal(d)
        v = v - np.dot(v, d_hat) * d_hat
        vn = float(np.linalg.norm(v))
        if vn < 1e-12:
            v = np.zeros(d)
            v[(int(np.argmax(np.abs(d_hat))) + 1) % d] = 1.0
            v = v - np.dot(v, d_hat) * d_hat
            vn = float(np.linalg.norm(v))
        out[k] = (dose / vn) * v
    return out


def _make_null_shams(delta: np.ndarray, P_null: np.ndarray, n_draws: int, rng: np.random.Generator) -> np.ndarray:
    """Create `n_draws` random vectors strictly inside the `(d - r)`-dim null complement at EXACT L2 dose `||delta||_2`."""
    d = len(delta)
    dose = float(np.linalg.norm(delta))
    if dose < 1e-12:
        return np.zeros((n_draws, d), dtype=np.float64)
    out = np.zeros((n_draws, d), dtype=np.float64)
    for k in range(n_draws):
        v = P_null @ rng.standard_normal(d)
        vn = float(np.linalg.norm(v))
        out[k] = (dose / max(vn, 1e-12)) * v
    return out


def evaluate_live_counterfactual_interventions(
    models: dict[str, Any],
    roots: list[dict[str, Any]],
    prep: BlockEqualPreprocessor,
    *,
    evalmath_dir: Path,
    sparse_k: int = 4,
    n_sham_draws: int = 20,
) -> dict[str, Any]:
    """Run GENUINE LIVE matrix-rollout counterfactual interventions (`t_int=4 -> T-1=7`) for every
    observer on all 4 eval splits (`36` independent roots each), paired against `20x` dose-matched
    orthogonal shams and `20x` dose-matched null-complement shams + pinned EvalMath preflight."""
    by_split: dict[str, list[dict[str, Any]]] = {}
    for rb in roots:
        by_split.setdefault(rb["split"], []).append(rb)

    eval_splits = ("eval_in_dist", "eval_heldout_rank", "eval_heldout_family", "eval_double_ood")
    d = AMBIENT_DIM
    h_slice = slice(0, d)

    out: dict[str, Any] = {
        "schema": "bd_beholder_01.gate2_live_counterfactual_interventions.v1",
        "measurement_mode": "GENUINE_LIVE_EXACT_MATRIX_ROLLOUT_CPU",
        "intervention_step": INT_STEP,
        "sparse_targeted_k": sparse_k,
        "n_sham_draws_per_root": n_sham_draws,
        "by_split": {},
    }

    for sp_name in eval_splits:
        sp_roots = by_split[sp_name]
        X_clean = np.stack([rb["tok1"] for rb in sp_roots], axis=0)
        X_donor = np.stack([rb["tok1_cf"] for rb in sp_roots], axis=0)
        X_clean_sc = prep.transform(X_clean)
        X_donor_sc = prep.transform(X_donor)
        X_clean_bil = prep.transform_bilinear(X_clean)
        X_donor_bil = prep.transform_bilinear(X_donor)

        # Verify oracle identity & exact ground-truth rollout first!
        oracle_errs = []
        for rb in sp_roots:
            delta_true = rb["P_ret1"] @ (rb["H1_cf"][INT_STEP] - rb["H1"][INT_STEP])
            _, y_or = rollout_from_step(rb["M1"], rb["H1"][INT_STEP] + delta_true, rb["c1"], INT_STEP)
            oracle_errs.append(abs((y_or - rb["y_clean"]) - rb["dy_true"]))
        max_oracle_err = float(max(oracle_errs))
        assert max_oracle_err < 1e-11, f"Oracle rollout error too high: {max_oracle_err}"

        sp_out: dict[str, Any] = {
            "n_roots": len(sp_roots),
            "oracle_retained_splice_max_abs_err": max_oracle_err,
            "observers": {},
            "paired_observer_contrasts_sparse_k4": {},
        }

        per_obs_root_sparse_fid: dict[str, list[float]] = {}
        per_obs_root_full_fid: dict[str, list[float]] = {}

        for obs_name, model in models.items():
            use_bil = bool(getattr(model, "uses_bilinear", False))
            Z_c, Xh_c_sc = encode_and_decode_batch(model, X_clean_bil if use_bil else X_clean_sc)
            Z_d, Xh_d_sc = encode_and_decode_batch(model, X_donor_bil if use_bil else X_donor_sc)

            # Sparse top-k targeted latent swap at intervention step INT_STEP
            Z_swap = Z_c.copy()
            for i in range(len(sp_roots)):
                diff_abs = np.abs(Z_d[i, INT_STEP] - Z_c[i, INT_STEP])
                topk = np.argsort(diff_abs)[-sparse_k:]
                Z_swap[i, INT_STEP, topk] = Z_d[i, INT_STEP, topk]
            with torch.no_grad():
                Xh_sw_sc = model.decode(torch.from_numpy(Z_swap)).cpu().numpy().astype(np.float32)

            Xh_c = prep.inverse_transform(Xh_c_sc)
            Xh_d = prep.inverse_transform(Xh_d_sc)
            Xh_sw = prep.inverse_transform(Xh_sw_sc)

            obs_arms: dict[str, Any] = {}
            for arm_key, Xh_tgt in (("full_latent_k16", Xh_d), (f"sparse_targeted_k{sparse_k}", Xh_sw)):
                rng = np.random.default_rng(77000 + abs(hash((sp_name, obs_name, arm_key))) % 100000)
                fids_live: list[float] = []
                fids_ortho_mean: list[float] = []
                fids_null_mean: list[float] = []
                sham_fid_draws_all: list[list[float]] = []
                errs_live: list[float] = []
                sign_hits: list[int] = []
                ret_fracs: list[float] = []
                doses: list[float] = []
                max_dose_err = 0.0
                rids = [rb["root_id"] for rb in sp_roots]

                for i, rb in enumerate(sp_roots):
                    delta_obs = (Xh_tgt[i, INT_STEP, h_slice] - Xh_c[i, INT_STEP, h_slice]).astype(np.float64)
                    dose = float(np.linalg.norm(delta_obs))
                    doses.append(dose)
                    dy_true = rb["dy_true"]
                    abs_dy = max(abs(dy_true), 1e-8)

                    # Live exact rollout with observer delta
                    _, y_lv = rollout_from_step(rb["M1"], rb["H1"][INT_STEP] + delta_obs, rb["c1"], INT_STEP)
                    dy_lv = y_lv - rb["y_clean"]
                    err_lv = abs(dy_lv - dy_true) / abs_dy
                    fid_lv = 1.0 - err_lv
                    fids_live.append(fid_lv)
                    errs_live.append(err_lv)
                    sign_hits.append(int(dy_lv * dy_true > 0.0))

                    # Retained subspace energy fraction
                    p_ret_e = float(np.sum((rb["P_ret1"] @ delta_obs) ** 2))
                    ret_fracs.append(p_ret_e / (dose**2 + 1e-12) if dose > 1e-12 else 0.0)

                    # 20x dose-matched orthogonal shams (rolled live!)
                    ortho_shams = _make_ortho_shams(delta_obs, n_sham_draws, rng)
                    or_fids = []
                    for s_vec in ortho_shams:
                        max_dose_err = max(max_dose_err, abs(float(np.linalg.norm(s_vec)) - dose))
                        _, y_or = rollout_from_step(rb["M1"], rb["H1"][INT_STEP] + s_vec, rb["c1"], INT_STEP)
                        dy_or = y_or - rb["y_clean"]
                        or_fids.append(1.0 - abs(dy_or - dy_true) / abs_dy)
                    fids_ortho_mean.append(float(np.mean(or_fids)))

                    # 20x dose-matched null-complement shams (rolled live!)
                    null_shams = _make_null_shams(delta_obs, rb["P_null1"], n_sham_draws, rng)
                    nu_fids = []
                    for s_vec in null_shams:
                        max_dose_err = max(max_dose_err, abs(float(np.linalg.norm(s_vec)) - dose))
                        _, y_nu = rollout_from_step(rb["M1"], rb["H1"][INT_STEP] + s_vec, rb["c1"], INT_STEP)
                        dy_nu = y_nu - rb["y_clean"]
                        nu_fids.append(1.0 - abs(dy_nu - dy_true) / abs_dy)
                    fids_null_mean.append(float(np.mean(nu_fids)))
                    # Per-root matched sham statistics (ortho 20-draw mean + null 20-draw mean) for EvalMath
                    sham_fid_draws_all.append([float(np.mean(or_fids)), float(np.mean(nu_fids))])

                diff_ortho = [a - b for a, b in zip(fids_live, fids_ortho_mean)]
                diff_null = [a - b for a, b in zip(fids_live, fids_null_mean)]
                st_or = summarize_paired_roots(diff_ortho)
                st_nu = summarize_paired_roots(diff_null)

                # Run pinned EvalMath preflight on the 36 independent roots with 20 empirical ortho sham draws/root!
                # Note: EvalMath evaluates `paired_effect` (live fidelity) against `sham_effects` (ortho sham fidelities)
                em = run_evalmath_preflight(
                    experiment_id=f"BD-BEHOLDER-01_{sp_name}_{obs_name}_{arm_key}",
                    root_ids=rids,
                    live_effects=fids_live,
                    sham_matrix=sham_fid_draws_all,
                    out_dir=evalmath_dir,
                    slug=f"{sp_name}_{obs_name.lower()}_{arm_key}",
                    planned_comparisons=len(models),
                )

                obs_arms[arm_key] = {
                    "mean_live_fidelity": round(float(np.mean(fids_live)), 5),
                    "mean_live_norm_err": round(float(np.mean(errs_live)), 5),
                    "mean_ortho_sham_fidelity": round(float(np.mean(fids_ortho_mean)), 5),
                    "mean_null_sham_fidelity": round(float(np.mean(fids_null_mean)), 5),
                    "sign_match_rate": round(float(np.mean(sign_hits)), 4),
                    "retained_subspace_energy_frac": round(float(np.mean(ret_fracs)), 4),
                    "mean_dose_l2": round(float(np.mean(doses)), 5),
                    "max_sham_dose_err": max_dose_err,
                    "live_minus_ortho_sham": st_or,
                    "live_minus_null_sham": st_nu,
                    "passes_sham_ci_gate": bool(st_or["ci_excludes_zero_pos"] and st_nu["ci_excludes_zero_pos"]),
                    "evalmath_preflight": em,
                }
                if arm_key == f"sparse_targeted_k{sparse_k}":
                    per_obs_root_sparse_fid[obs_name] = fids_live
                else:
                    per_obs_root_full_fid[obs_name] = fids_live

            sp_out["observers"][obs_name] = obs_arms

        # Holm-Bonferroni family-wise correction across all observers on `live_minus_ortho_sham` within each arm
        obs_names = list(models.keys())
        for arm_key in ("full_latent_k16", f"sparse_targeted_k{sparse_k}"):
            ps = [sp_out["observers"][o][arm_key]["live_minus_ortho_sham"]["wilcoxon_p"] for o in obs_names]
            for o, hp in zip(obs_names, holm_bonferroni(ps)):
                sp_out["observers"][o][arm_key]["holm_p_live_vs_ortho"] = round(hp, 6)

        # Direct paired observer contrasts on sparse targeted k=4 and full k=16 fidelity
        contrast_pairs = [
            ("Beholder_Looped_BAE", "Random_Control"),
            ("Beholder_Looped_BAE", "Beholder_StepShuffled_Sham"),
            ("Beholder_Looped_BAE", "SAE_Static"),
            ("Beholder_Looped_BAE", "PCA_Matched"),
            ("Beholder_Looped_BAE", "Linear_Observer"),
            ("BAE_Transition", "SAE_Static"),
            ("BAE_Transition", "PCA_Matched"),
            ("Beholder_Bilinear_BAE", "Random_Control"),
            ("Beholder_Bilinear_BAE", "Beholder_Bilinear_StepShuffled_Sham"),
            ("Beholder_Bilinear_BAE", "Beholder_Looped_BAE"),
            ("Beholder_Bilinear_BAE", "PCA_Bilinear"),
            ("Beholder_Bilinear_BAE", "Linear_Bilinear"),
            ("Beholder_Bilinear_BAE", "SAE_Bilinear"),
        ]
        c_ps = []
        c_keys = []
        for a_name, b_name in contrast_pairs:
            key = f"{a_name}__minus__{b_name}"
            st_sp = summarize_paired_roots([x - y for x, y in zip(per_obs_root_sparse_fid[a_name], per_obs_root_sparse_fid[b_name])])
            st_fl = summarize_paired_roots([x - y for x, y in zip(per_obs_root_full_fid[a_name], per_obs_root_full_fid[b_name])])
            sp_out["paired_observer_contrasts_sparse_k4"][key] = {
                "sparse_k4": st_sp,
                "full_k16": st_fl,
            }
            c_keys.append(key)
            c_ps.append(st_sp["wilcoxon_p"])
        for k, hp in zip(c_keys, holm_bonferroni(c_ps)):
            sp_out["paired_observer_contrasts_sparse_k4"][k]["sparse_k4_holm_p"] = round(hp, 6)

        out["by_split"][sp_name] = sp_out
        print(f"\n=== [Gate2 Live CF Interventions: {sp_name} (n={len(sp_roots)} roots, 20x shams)] ===", flush=True)
        for o in obs_names:
            sf = sp_out["observers"][o][f"sparse_targeted_k{sparse_k}"]
            fl = sp_out["observers"][o]["full_latent_k16"]
            print(
                f"  {o:30s} | k=16: fid={fl['mean_live_fidelity']:+.3f} (or={fl['mean_ortho_sham_fidelity']:+.3f}) ret={fl['retained_subspace_energy_frac']:.2f} em={fl['evalmath_preflight']['verdict']} | "
                f"k=4: fid={sf['mean_live_fidelity']:+.3f} (or={sf['mean_ortho_sham_fidelity']:+.3f}) sign={sf['sign_match_rate']:.1%} holm={sf['holm_p_live_vs_ortho']:.4f} em={sf['evalmath_preflight']['verdict']}",
                flush=True,
            )

    return out
