"""Stage 2: Train-only Cross-Model Alignment, Held-Out Geometry & Controls (CPU-only).

Fits all 6 directed cross-model alignment maps across (basil, nanbeige, dory) strictly
on train roots, selects hyperparameters strictly on dev roots, evaluates held-out
concept geometry & zero-refit transported decoding against all three preregistered
controls on test roots, and freezes unit steering directions for Stage 3 live NPU
causal intervention transfer.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge

STUDY_DIR = Path(__file__).resolve().parents[1]
SUITE_PATH = STUDY_DIR / "receipts" / "elicitation_suite.json"
MODELS = ["basil", "nanbeige", "dory"]
PRIMARY_SITES = {
    "basil": "loop_exit_3",
    "nanbeige": "loop1_L16_pre",
    "dory": "output_L28_pre",
}
SUBDOMAINS = ["CAL_day", "CAL_month", "TEMP_order", "ARITH_int"]


def _flatten_rows(roots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r_idx, r in enumerate(roots):
        for role in ("src", "tgt"):
            other = "tgt" if role == "src" else "src"
            rows.append({
                "row_idx": len(rows),
                "root_idx": r_idx,
                "root_id": r["root_id"],
                "split": r["split"],
                "domain": r["domain"],
                "subdomain": r["subdomain"],
                "role": role,
                "class_idx": int(r[f"class_idx_{role}"]),
                "cf_class_idx": int(r[f"class_idx_{other}"]),
                "label": r[f"label_{role}"],
                "metadata": r["metadata"],
            })
    return rows


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    # Gram-space exact formula (fast for N <= 500)
    K = Xc @ Xc.T
    L = Yc @ Yc.T
    hsic = float(np.sum(K * L))
    denom = math.sqrt(max(float(np.sum(K * K)) * float(np.sum(L * L)), 1e-24))
    return hsic / denom


def rsa_spearman(X: np.ndarray, Y: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    Xn = Xc / np.maximum(np.linalg.norm(Xc, axis=-1, keepdims=True), 1e-12)
    Yn = Yc / np.maximum(np.linalg.norm(Yc, axis=-1, keepdims=True), 1e-12)
    Sx = Xn @ Xn.T
    Sy = Yn @ Yn.T
    iu = np.triu_indices(Sx.shape[0], k=1)
    rho, _ = spearmanr(Sx[iu], Sy[iu])
    return float(rho) if np.isfinite(rho) else 0.0


def fit_whitened_pca_procrustes(
    X_tr: np.ndarray, Y_tr: np.ndarray, k: int, eps: float = 1e-4
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Train-only whitened PCA Orthogonal Procrustes map T(x) = mu_y + (x - mu_x) @ W."""
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    n = Xc.shape[0]
    k_eff = min(k, n - 1, Xc.shape[1], Yc.shape[1])

    Ux, Sx, Vxt = np.linalg.svd(Xc, full_matrices=False)
    Uy, Sy, Vyt = np.linalg.svd(Yc, full_matrices=False)
    Vx = Vxt[:k_eff].T  # [Dx, k]
    Vy = Vyt[:k_eff].T  # [Dy, k]
    sx = np.sqrt((Sx[:k_eff] ** 2) / n + eps)
    sy = np.sqrt((Sy[:k_eff] ** 2) / n + eps)

    Zx = (Xc @ Vx) / sx[None, :]
    Zy = (Yc @ Vy) / sy[None, :]
    M = Zx.T @ Zy
    P, _, Rt = np.linalg.svd(M, full_matrices=False)
    Q = P @ Rt  # orthogonal [k, k]
    W = (Vx / sx[None, :]) @ Q @ (sy[:, None] * Vy.T)
    return mu_x, mu_y, W.astype(np.float64)


def fit_ridge_map(X_tr: np.ndarray, Y_tr: np.ndarray, alpha: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact SVD-based Ridge regression map T(x) = mu_y + (x - mu_x) @ W."""
    mu_x = X_tr.mean(axis=0)
    mu_y = Y_tr.mean(axis=0)
    Xc = X_tr - mu_x
    Yc = Y_tr - mu_y
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    filt = S / (S * S + alpha)
    W = (Vt.T * filt[None, :]) @ (U.T @ Yc)
    return mu_x, mu_y, W.astype(np.float64)


def fit_rrr_map(
    X_tr: np.ndarray, Y_tr: np.ndarray, rank: int, alpha: float = 10.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Regularized Reduced-Rank Regression map of exact rank <= r."""
    mu_x, mu_y, W_r = fit_ridge_map(X_tr, Y_tr, alpha=alpha)
    Y_hat = (X_tr - mu_x) @ W_r
    _, _, Vt = np.linalg.svd(Y_hat, full_matrices=False)
    r_eff = min(rank, Vt.shape[0])
    Vr = Vt[:r_eff].T  # [Dy, r]
    W_rrr = (W_r @ Vr) @ Vr.T
    return mu_x, mu_y, W_rrr.astype(np.float64)


def apply_map(X: np.ndarray, mu_x: np.ndarray, mu_y: np.ndarray, W: np.ndarray) -> np.ndarray:
    return mu_y[None, :] + (X - mu_x[None, :]) @ W


def compute_nmse(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    Y_tr: np.ndarray,
    anchor_k: int = 32,
) -> Tuple[float, float]:
    """Native NMSE and PDG-01 train-whitened top-32 anchor-space NMSE."""
    mu_y = Y_tr.mean(axis=0, keepdims=True)
    native_num = float(np.sum((Y_true - Y_pred) ** 2))
    native_den = max(float(np.sum((Y_true - mu_y) ** 2)), 1e-12)
    native_nmse = native_num / native_den

    Yc_tr = Y_tr - mu_y
    n = Yc_tr.shape[0]
    _, S, Vt = np.linalg.svd(Yc_tr, full_matrices=False)
    k = min(anchor_k, n - 1, Vt.shape[0])
    Vk = Vt[:k].T
    sk = np.sqrt((S[:k] ** 2) / n + 1e-4)
    Zt = ((Y_true - mu_y) @ Vk) / sk[None, :]
    Zp = ((Y_pred - mu_y) @ Vk) / sk[None, :]
    w_num = float(np.sum((Zt - Zp) ** 2))
    w_den = max(float(np.sum(Zt ** 2)), 1e-12)
    return native_nmse, w_num / w_den


def fit_target_decoders(
    H_tr: np.ndarray, rows_tr: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """Fit per-subdomain linear concept decoders + ARITH linear value probe strictly on train."""
    decoders: Dict[str, Any] = {}
    for sub in SUBDOMAINS:
        idx = [i for i, r in enumerate(rows_tr) if r["subdomain"] == sub]
        X = H_tr[idx]
        y = np.array([rows_tr[i]["class_idx"] for i in idx], dtype=int)
        # Standardize per-feature using train stats only
        mu = X.mean(axis=0)
        sd = np.maximum(X.std(axis=0), 1e-4)
        Xs = (X - mu) / sd
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        clf.fit(Xs, y)
        decoders[sub] = {"clf": clf, "mu": mu, "sd": sd}

    # ARITH continuous 1D linear value probe (1..9)
    a_idx = [i for i, r in enumerate(rows_tr) if r["subdomain"] == "ARITH_int"]
    Xa = H_tr[a_idx]
    ya = np.array([int(rows_tr[i]["label"]) for i in a_idx], dtype=np.float64)
    mu_a = Xa.mean(axis=0)
    sd_a = np.maximum(Xa.std(axis=0), 1e-4)
    reg = Ridge(alpha=100.0)
    reg.fit((Xa - mu_a) / sd_a, ya)
    decoders["ARITH_value_probe"] = {"reg": reg, "mu": mu_a, "sd": sd_a}

    # TEMP train-fit centroid difference directions for antisymmetric ordering check (present classes only)
    t_idx = [i for i, r in enumerate(rows_tr) if r["subdomain"] == "TEMP_order"]
    temp_centroids = {}
    for c in sorted({rows_tr[i]["class_idx"] for i in t_idx}):
        c_rows = [i for i in t_idx if rows_tr[i]["class_idx"] == c]
        temp_centroids[c] = H_tr[c_rows].mean(axis=0)
    decoders["TEMP_centroids"] = temp_centroids
    return decoders


def eval_zero_refit_decoding(
    H_eval: np.ndarray,
    rows_eval: List[Dict[str, Any]],
    decoders: Dict[str, Any],
) -> Dict[str, float]:
    """Evaluate zero-refit linear concept accuracy using target's train-fit decoders."""
    out: Dict[str, float] = {}
    all_ok: List[int] = []
    for sub in SUBDOMAINS:
        idx = [i for i, r in enumerate(rows_eval) if r["subdomain"] == sub]
        if not idx:
            continue
        dec = decoders[sub]
        Xs = (H_eval[idx] - dec["mu"]) / dec["sd"]
        preds = dec["clf"].predict(Xs)
        y = np.array([rows_eval[i]["class_idx"] for i in idx], dtype=int)
        hits = (preds == y).astype(int)
        out[sub] = float(hits.mean())
        all_ok.extend(hits.tolist())
    out["overall"] = float(np.mean(all_ok))
    out["CAL"] = float(0.5 * (out["CAL_day"] + out["CAL_month"]))
    out["TEMP"] = out["TEMP_order"]
    out["ARITH"] = out["ARITH_int"]
    return out


def eval_structured_geometry(
    H_eval: np.ndarray,
    rows_eval: List[Dict[str, Any]],
    decoders: Dict[str, Any],
) -> Dict[str, float]:
    """Compute domain-specific geometric fidelity metrics (cyclic ring, antisymmetry, linear R^2)."""
    res: Dict[str, float] = {}

    # 1. CAL cyclic ring geometry (Z_7 days & Z_12 months)
    for sub, mod in [("CAL_day", 7), ("CAL_month", 12)]:
        idx = [i for i, r in enumerate(rows_eval) if r["subdomain"] == sub]
        present = sorted({rows_eval[i]["class_idx"] for i in idx})
        centroids = []
        angles = []
        for c in present:
            c_idx = [i for i in idx if rows_eval[i]["class_idx"] == c]
            centroids.append(H_eval[c_idx].mean(axis=0))
            angles.append(2.0 * math.pi * c / mod)
        C = np.stack(centroids, axis=0)
        Cc = C - C.mean(axis=0, keepdims=True)
        # Circular Fourier fundamental (f=1) variance fraction R^2_ring
        B = np.stack([np.cos(angles), np.sin(angles)], axis=1)  # [m, 2]
        coef, _, _, _ = np.linalg.lstsq(B, Cc, rcond=None)
        C_hat = B @ coef
        ss_tot = max(float(np.sum(Cc ** 2)), 1e-12)
        r2_ring = float(np.sum(C_hat ** 2) / ss_tot)
        # Cyclic neighbor-vs-opposite cosine gap
        Cn = Cc / np.maximum(np.linalg.norm(Cc, axis=-1, keepdims=True), 1e-12)
        cos_mat = Cn @ Cn.T
        adj_vals, opp_vals = [], []
        for a_i, ca in enumerate(present):
            for b_i, cb in enumerate(present):
                if a_i >= b_i:
                    continue
                d_cyc = min((ca - cb) % mod, (cb - ca) % mod)
                if d_cyc == 1:
                    adj_vals.append(float(cos_mat[a_i, b_i]))
                elif d_cyc >= mod // 2:
                    opp_vals.append(float(cos_mat[a_i, b_i]))
        res[f"{sub}_ring_r2"] = r2_ring
        res[f"{sub}_cyc_cos_gap"] = float(np.mean(adj_vals) - np.mean(opp_vals)) if (adj_vals and opp_vals) else 0.0
    res["CAL_ring_r2_mean"] = 0.5 * (res["CAL_day_ring_r2"] + res["CAL_month_ring_r2"])
    res["CAL_cyc_cos_gap_mean"] = 0.5 * (res["CAL_day_cyc_cos_gap"] + res["CAL_month_cyc_cos_gap"])

    # 2. TEMP antisymmetric ordering score across exact order-flipped counterfactual pairs
    by_root: Dict[str, Dict[str, int]] = {}
    for i, r in enumerate(rows_eval):
        if r["subdomain"] == "TEMP_order":
            by_root.setdefault(r["root_id"], {})[r["role"]] = i
    t_cent = decoders["TEMP_centroids"]
    cos_list, pos_list = [], []
    for rid, mp in sorted(by_root.items()):
        if "src" in mp and "tgt" in mp:
            isrc, itgt = mp["src"], mp["tgt"]
            d_obs = H_eval[itgt] - H_eval[isrc]
            u_ref = t_cent[rows_eval[itgt]["class_idx"]] - t_cent[rows_eval[isrc]["class_idx"]]
            c_val = float(np.dot(d_obs, u_ref) / max(np.linalg.norm(d_obs) * np.linalg.norm(u_ref), 1e-12))
            cos_list.append(c_val)
            pos_list.append(1.0 if c_val > 0 else 0.0)
    res["TEMP_antisym_cos"] = float(np.mean(cos_list)) if cos_list else 0.0
    res["TEMP_antisym_sign_acc"] = float(np.mean(pos_list)) if pos_list else 0.0

    # 3. ARITH continuous integer linearity R^2 and Spearman rho (zero-refit using target's train probe!)
    a_idx = [i for i, r in enumerate(rows_eval) if r["subdomain"] == "ARITH_int"]
    ap = decoders["ARITH_value_probe"]
    Xa = (H_eval[a_idx] - ap["mu"]) / ap["sd"]
    ya = np.array([int(rows_eval[i]["label"]) for i in a_idx], dtype=np.float64)
    y_hat = ap["reg"].predict(Xa)
    ss_res = float(np.sum((ya - y_hat) ** 2))
    ss_tot = max(float(np.sum((ya - ya.mean()) ** 2)), 1e-12)
    r2_arith = 1.0 - ss_res / ss_tot
    rho_arith, _ = spearmanr(ya, y_hat)
    res["ARITH_linear_r2"] = float(r2_arith)
    res["ARITH_spearman_rho"] = float(rho_arith) if np.isfinite(rho_arith) else 0.0
    return res


def compute_train_centroids(
    H_tr: np.ndarray, rows_tr: List[Dict[str, Any]]
) -> Dict[Tuple[str, int], np.ndarray]:
    out: Dict[Tuple[str, int], np.ndarray] = {}
    for sub in SUBDOMAINS:
        sub_rows = [i for i, r in enumerate(rows_tr) if r["subdomain"] == sub]
        classes = sorted({rows_tr[i]["class_idx"] for i in sub_rows})
        for c in classes:
            c_idx = [i for i in sub_rows if rows_tr[i]["class_idx"] == c]
            out[(sub, c)] = H_tr[c_idx].mean(axis=0).astype(np.float64)

    # Train-only cyclic Fourier ring interpolation for any cyclic CAL_month class absent from train (e.g., month 1)
    obs_months = sorted([c for (s, c) in out.keys() if s == "CAL_month"])
    missing_months = [m for m in range(12) if m not in obs_months]
    if missing_months and len(obs_months) >= 4:
        angles = np.array([2.0 * math.pi * m / 12.0 for m in obs_months], dtype=np.float64)
        B = np.stack([np.ones_like(angles), np.cos(angles), np.sin(angles), np.cos(2 * angles), np.sin(2 * angles)], axis=1)
        C_obs = np.stack([out[("CAL_month", m)] for m in obs_months], axis=0)
        coef, _, _, _ = np.linalg.lstsq(B, C_obs, rcond=None)
        for m_miss in missing_months:
            th = 2.0 * math.pi * m_miss / 12.0
            b_vec = np.array([1.0, math.cos(th), math.sin(th), math.cos(2 * th), math.sin(2 * th)], dtype=np.float64)
            out[("CAL_month", m_miss)] = (b_vec @ coef).astype(np.float64)
    return out


def unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / max(n, 1e-12)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    args = ap.parse_args()

    roots = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    rows = _flatten_rows(roots)
    tr_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    dv_idx = [i for i, r in enumerate(rows) if r["split"] == "dev"]
    te_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
    rows_tr = [rows[i] for i in tr_idx]
    rows_dv = [rows[i] for i in dv_idx]
    rows_te = [rows[i] for i in te_idx]

    # Load all captured activations
    obs_all: Dict[str, Dict[str, np.ndarray]] = {}
    H_prim: Dict[str, np.ndarray] = {}
    for m in MODELS:
        z = np.load(args.cache_dir / f"obs_{m}.npz")
        obs_all[m] = {k: z[k].astype(np.float64) for k in z.files}
        H_prim[m] = obs_all[m][PRIMARY_SITES[m]]

    # 1. Native per-model held-out decoding, geometry, and PCA / random subspace controls
    decoders: Dict[str, Any] = {}
    centroids_tr: Dict[str, Dict[Tuple[str, int], np.ndarray]] = {}
    native_results: Dict[str, Any] = {}
    pca_nuisance_dirs: Dict[str, np.ndarray] = {}

    for m in MODELS:
        H_tr, H_dv, H_te = H_prim[m][tr_idx], H_prim[m][dv_idx], H_prim[m][te_idx]
        decoders[m] = fit_target_decoders(H_tr, rows_tr)
        centroids_tr[m] = compute_train_centroids(H_tr, rows_tr)

        dec_te = eval_zero_refit_decoding(H_te, rows_te, decoders[m])
        geo_te = eval_structured_geometry(H_te, rows_te, decoders[m])

        # Control (b): Unsupervised Top-k PCA subspace (k=32) & Control (c): 32 Random k=32 Subspaces
        mu_m = H_tr.mean(axis=0, keepdims=True)
        _, _, Vt_m = np.linalg.svd(H_tr - mu_m, full_matrices=False)
        k_sub = 32
        Vk = Vt_m[:k_sub].T  # [D, 32]
        H_te_pca = mu_m + ((H_te - mu_m) @ Vk) @ Vk.T
        pca_dec_te = eval_zero_refit_decoding(H_te_pca, rows_te, decoders[m])
        pca_geo_te = eval_structured_geometry(H_te_pca, rows_te, decoders[m])

        rng_sub = np.random.default_rng(7000 + MODELS.index(m))
        rand_accs = []
        rand_cal_r2 = []
        rand_temp_cos = []
        rand_arith_r2 = []
        D = H_tr.shape[1]
        for _ in range(32):
            G = rng_sub.standard_normal((D, k_sub))
            Q_rand, _ = np.linalg.qr(G)
            H_te_rnd = mu_m + ((H_te - mu_m) @ Q_rand) @ Q_rand.T
            rd = eval_zero_refit_decoding(H_te_rnd, rows_te, decoders[m])
            rg = eval_structured_geometry(H_te_rnd, rows_te, decoders[m])
            rand_accs.append(rd["overall"])
            rand_cal_r2.append(rg["CAL_ring_r2_mean"])
            rand_temp_cos.append(rg["TEMP_antisym_cos"])
            rand_arith_r2.append(rg["ARITH_linear_r2"])

        # Build PCA_nuisance direction orthogonal to ALL train concept class centroids of model m!
        cent_mat = np.stack(list(centroids_tr[m].values()), axis=0)
        cent_mat = cent_mat - cent_mat.mean(axis=0, keepdims=True)
        _, Sc, Vct = np.linalg.svd(cent_mat, full_matrices=False)
        keep_c = Sc > 1e-6 * Sc[0]
        Vc_span = Vct[keep_c].T  # [D, r_c]
        # Take top PC of H_tr projected orthogonal to Vc_span
        pc1 = Vt_m[0]
        nuis = pc1 - Vc_span @ (Vc_span.T @ pc1)
        if np.linalg.norm(nuis) < 1e-8:
            pc2 = Vt_m[1]
            nuis = pc2 - Vc_span @ (Vc_span.T @ pc2)
        pca_nuisance_dirs[m] = unit_vec(nuis)

        native_results[m] = {
            "primary_site": PRIMARY_SITES[m],
            "hidden_size": int(D),
            "test_linear_decoding": dec_te,
            "test_geometry": geo_te,
            "control_unsupervised_pca_k32": {
                "test_linear_decoding": pca_dec_te,
                "test_geometry": pca_geo_te,
            },
            "control_random_subspace_k32_32draws": {
                "overall_acc_mean": float(np.mean(rand_accs)),
                "overall_acc_std": float(np.std(rand_accs)),
                "overall_acc_max": float(np.max(rand_accs)),
                "CAL_ring_r2_mean": float(np.mean(rand_cal_r2)),
                "TEMP_antisym_cos_mean": float(np.mean(rand_temp_cos)),
                "ARITH_linear_r2_mean": float(np.mean(rand_arith_r2)),
            },
        }

    # 2. Recurrent depth continuity: CKA & RSA across all captured depths for each unordered pair
    depth_continuity: Dict[str, Any] = {}
    for i_a, ma in enumerate(MODELS):
        for mb in MODELS[i_a + 1 :]:
            mat_cka: Dict[str, Dict[str, float]] = {}
            mat_rsa: Dict[str, Dict[str, float]] = {}
            for sa, Xa in obs_all[ma].items():
                mat_cka[sa] = {}
                mat_rsa[sa] = {}
                for sb, Xb in obs_all[mb].items():
                    mat_cka[sa][sb] = round(linear_cka(Xa[te_idx], Xb[te_idx]), 6)
                    mat_rsa[sa][sb] = round(rsa_spearman(Xa[te_idx], Xb[te_idx]), 6)
            depth_continuity[f"{ma}__vs__{mb}"] = {"test_linear_cka": mat_cka, "test_rsa_spearman": mat_rsa}

    # 3. All 6 directed pairs: train-only fitting, dev selection, test evaluation + 32-perm shuffled control!
    pair_results: Dict[str, Any] = {}
    frozen_maps: Dict[str, Dict[str, Any]] = {}
    shuf0_maps: Dict[str, Dict[str, Any]] = {}

    # Root-level indices inside tr_idx (train has 108 roots = 216 contiguous pairs [2r, 2r+1])
    n_tr_roots = len(tr_idx) // 2
    assert all(rows_tr[2 * r]["root_id"] == rows_tr[2 * r + 1]["root_id"] for r in range(n_tr_roots))

    for src in MODELS:
        for tgt in MODELS:
            if src == tgt:
                continue
            pkey = f"{src}->{tgt}"
            X_tr, X_dv, X_te = H_prim[src][tr_idx], H_prim[src][dv_idx], H_prim[src][te_idx]
            Y_tr, Y_dv, Y_te = H_prim[tgt][tr_idx], H_prim[tgt][dv_idx], H_prim[tgt][te_idx]

            # Evaluate all three preregistered map families on dev (zero test peeking!)
            family_dev_best: Dict[str, Dict[str, Any]] = {}
            all_candidates: List[Tuple[Tuple[float, float], str, Dict[str, Any], Tuple[np.ndarray, np.ndarray, np.ndarray]]] = []

            # (1) Whitened PCA Procrustes
            best_p = None
            for k in [16, 32, 48, 64, 96]:
                mu_x, mu_y, W = fit_whitened_pca_procrustes(X_tr, Y_tr, k=k)
                Y_dv_hat = apply_map(X_dv, mu_x, mu_y, W)
                dec_dv = eval_zero_refit_decoding(Y_dv_hat, rows_dv, decoders[tgt])
                nat_dv, w_dv = compute_nmse(Y_dv, Y_dv_hat, Y_tr)
                score = (dec_dv["overall"], -w_dv)
                entry = (score, "procrustes_whitened_pca", {"k": k, "dev_acc": dec_dv["overall"], "dev_native_nmse": nat_dv, "dev_whitened_nmse": w_dv}, (mu_x, mu_y, W))
                all_candidates.append(entry)
                if best_p is None or score > best_p[0]:
                    best_p = entry
            family_dev_best["procrustes_whitened_pca"] = best_p[2]

            # (2) Ridge Regression
            best_r = None
            for alpha in [0.1, 1.0, 10.0, 100.0, 1000.0]:
                mu_x, mu_y, W = fit_ridge_map(X_tr, Y_tr, alpha=alpha)
                Y_dv_hat = apply_map(X_dv, mu_x, mu_y, W)
                dec_dv = eval_zero_refit_decoding(Y_dv_hat, rows_dv, decoders[tgt])
                nat_dv, w_dv = compute_nmse(Y_dv, Y_dv_hat, Y_tr)
                score = (dec_dv["overall"], -w_dv)
                entry = (score, "ridge_regression", {"alpha": alpha, "dev_acc": dec_dv["overall"], "dev_native_nmse": nat_dv, "dev_whitened_nmse": w_dv}, (mu_x, mu_y, W))
                all_candidates.append(entry)
                if best_r is None or score > best_r[0]:
                    best_r = entry
            family_dev_best["ridge_regression"] = best_r[2]

            # (3) Reduced-Rank Regression
            best_rrr = None
            best_alpha = best_r[2]["alpha"]
            for rk in [8, 16, 24, 32, 48, 64]:
                mu_x, mu_y, W = fit_rrr_map(X_tr, Y_tr, rank=rk, alpha=best_alpha)
                Y_dv_hat = apply_map(X_dv, mu_x, mu_y, W)
                dec_dv = eval_zero_refit_decoding(Y_dv_hat, rows_dv, decoders[tgt])
                nat_dv, w_dv = compute_nmse(Y_dv, Y_dv_hat, Y_tr)
                score = (dec_dv["overall"], -w_dv)
                entry = (score, "reduced_rank_regression", {"rank": rk, "alpha": best_alpha, "dev_acc": dec_dv["overall"], "dev_native_nmse": nat_dv, "dev_whitened_nmse": w_dv}, (mu_x, mu_y, W))
                all_candidates.append(entry)
                if best_rrr is None or score > best_rrr[0]:
                    best_rrr = entry
            family_dev_best["reduced_rank_regression"] = best_rrr[2]

            # Evaluate each family's dev-selected best on held-out TEST
            family_test: Dict[str, Any] = {}
            for fam_name, best_entry in [
                ("procrustes_whitened_pca", best_p),
                ("ridge_regression", best_r),
                ("reduced_rank_regression", best_rrr),
            ]:
                mu_x, mu_y, W = best_entry[3]
                Y_te_hat = apply_map(X_te, mu_x, mu_y, W)
                nat_te, w_te = compute_nmse(Y_te, Y_te_hat, Y_tr)
                dec_te = eval_zero_refit_decoding(Y_te_hat, rows_te, decoders[tgt])
                geo_te = eval_structured_geometry(Y_te_hat, rows_te, decoders[tgt])
                family_test[fam_name] = {
                    "dev_selected_params": best_entry[2],
                    "test_native_nmse": round(nat_te, 6),
                    "test_whitened_nmse": round(w_te, 6),
                    "test_transported_cka": round(linear_cka(Y_te_hat, Y_te), 6),
                    "test_transported_rsa": round(rsa_spearman(Y_te_hat, Y_te), 6),
                    "test_zero_refit_decoding": {k: round(v, 6) for k, v in dec_te.items()},
                    "test_geometry": {k: round(v, 6) for k, v in geo_te.items()},
                }

            # Winner strictly by dev selection!
            winner = max([best_p, best_r, best_rrr], key=lambda e: e[0])
            win_fam, win_meta, (w_mux, w_muy, w_W) = winner[1], winner[2], winner[3]
            frozen_maps[pkey] = {"family": win_fam, "params": win_meta, "W": w_W}

            # Control (a): 32 root-level shuffled-label train permutations using EXACT winning family & hyperparams!
            rng_sh = np.random.default_rng(9000 + 10 * MODELS.index(src) + MODELS.index(tgt))
            sh_accs, sh_nat_nmse, sh_w_nmse, sh_cal_r2, sh_temp_cos, sh_arith_r2 = [], [], [], [], [], []
            for p_i in range(32):
                rperm = rng_sh.permutation(n_tr_roots)
                row_perm = np.concatenate([[2 * r, 2 * r + 1] for r in rperm])
                Y_tr_sh = Y_tr[row_perm]
                if win_fam == "procrustes_whitened_pca":
                    smx, smy, sW = fit_whitened_pca_procrustes(X_tr, Y_tr_sh, k=int(win_meta["k"]))
                elif win_fam == "ridge_regression":
                    smx, smy, sW = fit_ridge_map(X_tr, Y_tr_sh, alpha=float(win_meta["alpha"]))
                else:
                    smx, smy, sW = fit_rrr_map(X_tr, Y_tr_sh, rank=int(win_meta["rank"]), alpha=float(win_meta["alpha"]))
                if p_i == 0:
                    shuf0_maps[pkey] = {"family": win_fam, "W": sW}
                Y_te_sh = apply_map(X_te, smx, smy, sW)
                snat, sw = compute_nmse(Y_te, Y_te_sh, Y_tr)
                sdec = eval_zero_refit_decoding(Y_te_sh, rows_te, decoders[tgt])
                sgeo = eval_structured_geometry(Y_te_sh, rows_te, decoders[tgt])
                sh_accs.append(sdec["overall"])
                sh_nat_nmse.append(snat)
                sh_w_nmse.append(sw)
                sh_cal_r2.append(sgeo["CAL_ring_r2_mean"])
                sh_temp_cos.append(sgeo["TEMP_antisym_cos"])
                sh_arith_r2.append(sgeo["ARITH_linear_r2"])

            pair_results[pkey] = {
                "source": src,
                "target": tgt,
                "raw_test_linear_cka": round(linear_cka(X_te, Y_te), 6),
                "raw_test_rsa_spearman": round(rsa_spearman(X_te, Y_te), 6),
                "dev_selected_winner_family": win_fam,
                "families": family_test,
                "winner_test": family_test[win_fam],
                "control_shuffled_32_root_perms": {
                    "overall_acc_mean": round(float(np.mean(sh_accs)), 6),
                    "overall_acc_std": round(float(np.std(sh_accs)), 6),
                    "overall_acc_p95": round(float(np.quantile(sh_accs, 0.95)), 6),
                    "overall_acc_max": round(float(np.max(sh_accs)), 6),
                    "native_nmse_mean": round(float(np.mean(sh_nat_nmse)), 6),
                    "whitened_nmse_mean": round(float(np.mean(sh_w_nmse)), 6),
                    "CAL_ring_r2_mean": round(float(np.mean(sh_cal_r2)), 6),
                    "TEMP_antisym_cos_mean": round(float(np.mean(sh_temp_cos)), 6),
                    "ARITH_linear_r2_mean": round(float(np.mean(sh_arith_r2)), 6),
                },
            }

    # 4. Build & freeze unit steering directions for Stage 3 live NPU causal interventions (dev & test roots!)
    steering_bundle: Dict[str, Any] = {
        "selected_maps": {k: {"family": v["family"], "params": v["params"]} for k, v in frozen_maps.items()},
        "targets": {},
    }
    for tgt in MODELS:
        D_t = H_prim[tgt].shape[1]
        sources = [m for m in MODELS if m != tgt]
        tgt_items: Dict[str, Dict[str, torch.Tensor]] = {}
        for r_idx, r in enumerate(roots):
            if r["split"] not in ("dev", "test"):
                continue
            rid = r["root_id"]
            sub = r["subdomain"]
            c_src = int(r["class_idx_src"])
            c_tgt = int(r["class_idx_tgt"])

            arms: Dict[str, torch.Tensor] = {}
            # Within-model positive control ceiling: B -> B (train centroids ONLY!)
            d_within = centroids_tr[tgt][(sub, c_tgt)] - centroids_tr[tgt][(sub, c_src)]
            arms[f"Within_{tgt}->{tgt}"] = torch.from_numpy(unit_vec(d_within))

            # Cross-model transported steering directions & shuffled-map controls
            for src in sources:
                pkey = f"{src}->{tgt}"
                d_src = centroids_tr[src][(sub, c_tgt)] - centroids_tr[src][(sub, c_src)]
                d_tr = d_src @ frozen_maps[pkey]["W"]
                d_sh = d_src @ shuf0_maps[pkey]["W"]
                arms[f"Transfer_{src}->{tgt}"] = torch.from_numpy(unit_vec(d_tr))
                arms[f"Shuffled_{src}->{tgt}"] = torch.from_numpy(unit_vec(d_sh))

            # PCA nuisance orthogonal to concept span
            arms["PCA_nuisance"] = torch.from_numpy(pca_nuisance_dirs[tgt].copy())

            # 5 deterministic matched-L2 random unit directions per root
            rng_r = np.random.default_rng(50000 + 1000 * MODELS.index(tgt) + r_idx)
            for s_i in range(5):
                arms[f"Random_sham_{s_i}"] = torch.from_numpy(unit_vec(rng_r.standard_normal(D_t)))

            tgt_items[rid] = arms
        steering_bundle["targets"][tgt] = tgt_items

    torch.save(steering_bundle, args.cache_dir / "steering_vectors.pt")

    out_json = {
        "experiment_id": "NK-SPIRAL-06A-STAGE2-OBSERVATIONAL-ALIGNMENT",
        "splits": {"train_prompts": len(tr_idx), "dev_prompts": len(dv_idx), "test_prompts": len(te_idx)},
        "native_models": native_results,
        "depth_continuity": depth_continuity,
        "directed_pairs": pair_results,
    }
    out_path = STUDY_DIR / "receipts" / "stage2_observational_alignment.json"
    out_path.write_text(json.dumps(out_json, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print("=== STAGE 2 OBSERVATIONAL ALIGNMENT SUMMARY ===")
    for m in MODELS:
        d = native_results[m]
        print(
            f"Native {m:8s} | test_acc={d['test_linear_decoding']['overall']:.3f} "
            f"(CAL={d['test_linear_decoding']['CAL']:.3f}, TEMP={d['test_linear_decoding']['TEMP']:.3f}, ARITH={d['test_linear_decoding']['ARITH']:.3f}) | "
            f"PCA32={d['control_unsupervised_pca_k32']['test_linear_decoding']['overall']:.3f} | "
            f"Rand32={d['control_random_subspace_k32_32draws']['overall_acc_mean']:.3f}"
        )
    for pkey, pr in pair_results.items():
        w = pr["winner_test"]
        sh = pr["control_shuffled_32_root_perms"]
        print(
            f"Pair {pkey:18s} ({pr['dev_selected_winner_family'][:6]}) | "
            f"CKA={pr['raw_test_linear_cka']:.3f} RSA={pr['raw_test_rsa_spearman']:.3f} | "
            f"ZeroRefitAcc={w['test_zero_refit_decoding']['overall']:.3f} vs Shuf32={sh['overall_acc_mean']:.3f} (p95={sh['overall_acc_p95']:.3f}) | "
            f"wNMSE={w['test_whitened_nmse']:.3f} vs Shuf={sh['whitened_nmse_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
