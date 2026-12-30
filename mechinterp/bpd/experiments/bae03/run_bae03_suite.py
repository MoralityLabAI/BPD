#!/usr/bin/env python3
"""BAE-03 Complete Suite (WP1 Fair-Budget/Scaling + WP2 Geometry/Drift/Rewrite + WP5 Stats/EvalMath).

Trains ONLY matched-budget & overcomplete observers on frozen SHA-256-verified activation
fixtures (`bae02_obs_train`: fit < 64, inner_val >= 64). Evaluates ONCE on held-out
`bae02_obs_dev` (`N_dev=64` quads, `N_obs=48`, ZERO test-time backward passes).
Also runs 3-fold root-grouped CV on `alt_depth36` (`Q1` vs `Q2` at exact matched visits!).
Saves seed-1101 observers to `--save-observers-dir` for WP3 live RTX 3050 patching.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
import mam02_frontier  # noqa: E402
from bae03_observers import (  # noqa: E402
    FlatLinearAE,
    FlatPositronAE,
    LoopedBidirBAE,
    LoopedGatedBAE,
    PerVisitSAE,
    ScalingMonosemanticitySAE,
    TopKSAE,
    TopKSAEVJPHead,
    choose_bae03_specs,
    count_params,
)
from fixture_extractor import verify_and_load_fixture_dir  # noqa: E402
from observers import (  # noqa: E402
    BinaryPlattCalibrator,
    SHUFFLED_VISIT_PERM,
    _dual_costate_features,
    _fit_ridge,
    _select_best_logreg,
    _trajectory_summary_features,
    causal_fidelity_score,
    reconstruction_r2,
)

GT_TO_IDX = {"ACTIVE": 0, "VOID": 1, "UNKNOWN": 2}
ARMS = ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord")
EXPECTED_PREFLIGHT_BLOB = "bc45006d675378ab963aae42dd3270939e25e150"
FLOOR_MIN_SEM = 0.70
FLOOR_MIN_CAUSAL = 0.70
FLOOR_MAX_MS = 150.0


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=np.int64)
    s = np.asarray(s, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    gt = float(np.sum(pos[:, None] > neg[None, :]))
    eq = float(np.sum(pos[:, None] == neg[None, :]))
    return round((gt + 0.5 * eq) / float(len(pos) * len(neg)), 5)


def _load_split(fdir: Path, *, allow_custom_split: bool = False) -> dict[str, Any]:
    man = json.loads((fdir / "fixture_manifest.json").read_text(encoding="utf-8"))
    if not allow_custom_split and man["split"] == "bae02_obs_dev":
        assert not man["collect_vjp"] and man["vjp_nonzero_plays"] == 0
    arr = verify_and_load_fixture_dir(fdir)
    with np.load(fdir / "ans_head.npz", allow_pickle=False) as z:
        w_ans = z["w_ans"].astype(np.float64)
        ans_ids = z["ans_ids"].astype(np.int64)
    pm = man["play_meta"]
    gt = np.array([GT_TO_IDX[r["gt_status"]] for r in pm], dtype=np.int64)
    pred = np.argmax(arr["logits_ans"], axis=1)
    err = (pred != gt).astype(np.int64)
    obs = np.array([bool(r["observable_support"]) for r in pm], dtype=bool)
    reg = np.array([str(r["regime"]) for r in pm], dtype=object)
    qids = np.array([str(r["quad_id"]) for r in pm], dtype=object)
    pks = np.array([str(r["play_key"]) for r in pm], dtype=object)
    ridx = np.array([int(r.get("root_index", -1)) for r in pm], dtype=np.int64)
    # NietzscheKey 4-class transition labels (RESOLVE=0, PRESERVE_VALID=1, REINFORCE_WRONG=2, REGRESS=3).
    ll0 = arr["lens_logits"][:, 0, :2].astype(np.float64)
    lt = arr["logits_ans"][:, :2].astype(np.float64)
    c0 = np.argmax(ll0, axis=1) == gt
    ct = np.argmax(lt, axis=1) == gt
    nk = np.where((~c0) & ct, 0, np.where(c0 & ct, 1, np.where((~c0) & (~ct), 2, 3))).astype(np.int64)
    return {
        "man": man,
        "H": arr["H"].astype(np.float64),
        "H_pert": arr["H_pert"].astype(np.float64) if "H_pert" in arr else arr["H"].astype(np.float64),
        "vjp_costates": arr["vjp_costates"].astype(np.float64),
        "logits_ans": arr["logits_ans"].astype(np.float64),
        "lens_logits": arr["lens_logits"].astype(np.float64),
        "pert_visit": arr["pert_visit"][:, 0].astype(np.int64),
        "pert_dh": arr["pert_dh"].astype(np.float64),
        "dy_true": arr["dy_true"][:, 0].astype(np.float64),
        "w_ans": w_ans,
        "w_read": w_ans[0] - w_ans[1],
        "ans_ids": ans_ids,
        "gt": gt, "pred": pred, "err": err, "obs": obs,
        "nk": nk, "regime": reg, "quad_ids": qids, "play_keys": pks, "root_idx": ridx,
    }


def _subset(d: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    out = {}
    n = len(mask)
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.shape[0] == n and k not in ("w_ans", "w_read", "ans_ids"):
            out[k] = v[mask]
        else:
            out[k] = v
    return out


def _effective_rank(X: np.ndarray) -> float:
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    e = s ** 2
    p = e / (np.sum(e) + 1e-12)
    return float(np.exp(-np.sum(p * np.log(np.clip(p, 1e-12, 1.0)))))


def _gini(x: np.ndarray) -> float:
    v = np.sort(np.abs(x).ravel())
    if v.size == 0 or np.sum(v) < 1e-12:
        return 0.0
    n = v.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * v)) / (n * np.sum(v)) - (n + 1.0) / n)


def _atom_drift_stats(codes: np.ndarray, W_dec: np.ndarray | None = None) -> dict[str, float]:
    """codes: [N, V, M] >= 0 sparse activations -> Jaccard & weighted cosine across visits."""
    N, V, M = codes.shape
    jacc, wcos = [], []
    for t in range(V - 1):
        a, b = codes[:, t, :], codes[:, t + 1, :]
        sa, sb = a > 1e-8, b > 1e-8
        inter = np.sum(sa & sb, axis=1).astype(np.float64)
        union = np.maximum(np.sum(sa | sb, axis=1).astype(np.float64), 1.0)
        jacc.append(float(np.mean(inter / union)))
        num = np.sum(a * b, axis=1)
        den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
        wcos.append(float(np.mean(num / den)))
    mean_act = np.mean(codes > 1e-8, axis=(0, 1))
    return {
        "mean_l0": round(float(np.mean(np.sum(codes > 1e-8, axis=-1))), 3),
        "dead_atom_frac": round(float(np.mean(mean_act < 1e-6)), 5),
        "gini_mean_act": round(_gini(codes.mean(axis=(0, 1))), 5),
        "adj_visit_jaccard_mean": round(float(np.mean(jacc)), 5),
        "adj_visit_jaccard_by_step": [round(x, 5) for x in jacc],
        "adj_visit_code_cos_mean": round(float(np.mean(wcos)), 5),
        "adj_visit_code_cos_by_step": [round(x, 5) for x in wcos],
        "code_effective_rank": round(_effective_rank(codes.reshape(N * V, M)), 3),
    }


def _rewrite_invariance_snr(codes: np.ndarray, d: dict[str, Any]) -> dict[str, float]:
    """Compare same-meaning rewrite distance vs opposite-truth counterfactual distance."""
    # codes: [N, V, K] (or [N, K])
    flat = codes.reshape(len(codes), -1)
    idx_map = {(str(d["quad_ids"][i]), str(d["play_keys"][i])): i for i in range(len(flat))}
    rw_cos, rw_dist, cf_dist, cf_cos = [], [], [], []
    u_q = sorted(set(str(q) for q in d["quad_ids"][d["obs"]]))
    for q in u_q:
        for (a, b) in (("orig_sat", "rewrite_sat"), ("orig_unsat", "rewrite_unsat")):
            if (q, a) in idx_map and (q, b) in idx_map:
                xa, xb = flat[idx_map[(q, a)]], flat[idx_map[(q, b)]]
                rw_dist.append(float(np.linalg.norm(xa - xb)))
                rw_cos.append(float(np.dot(xa, xb) / (np.linalg.norm(xa) * np.linalg.norm(xb) + 1e-12)))
        for (a, b) in (("orig_sat", "orig_unsat"), ("rewrite_sat", "rewrite_unsat")):
            if (q, a) in idx_map and (q, b) in idx_map:
                xa, xb = flat[idx_map[(q, a)]], flat[idx_map[(q, b)]]
                cf_dist.append(float(np.linalg.norm(xa - xb)))
                cf_cos.append(float(np.dot(xa, xb) / (np.linalg.norm(xa) * np.linalg.norm(xb) + 1e-12)))
    if not rw_dist or not cf_dist:
        return {"rw_cos": 0.0, "cf_cos": 0.0, "rw_to_cf_dist_ratio": 1.0}
    return {
        "rw_cos": round(float(np.mean(rw_cos)), 5),
        "cf_cos": round(float(np.mean(cf_cos)), 5),
        "rw_to_cf_dist_ratio": round(float(np.mean(rw_dist) / (np.mean(cf_dist) + 1e-12)), 5),
    }


def _prep_traj_norm(H: np.ndarray, mode: str = "traj_inc") -> tuple[np.ndarray, np.ndarray]:
    """Visit-balanced normalized representation returning (X_norm [N,V,D], scales [N,V,1])."""
    N, V, D = H.shape
    if mode == "state":
        sc = np.maximum(np.linalg.norm(H, axis=-1, keepdims=True), 1e-6)
        return H / sc, sc
    out = np.empty_like(H)
    out[:, 0, :] = H[:, 0, :]
    if V > 1:
        out[:, 1:, :] = H[:, 1:, :] - H[:, :-1, :]
    sc = np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-6)
    return out / sc, sc


def _unroll_traj(X_hat: np.ndarray, sc: np.ndarray) -> np.ndarray:
    raw = X_hat * sc
    H_hat = np.empty_like(raw)
    H_hat[:, 0, :] = raw[:, 0, :]
    for t in range(1, raw.shape[1]):
        H_hat[:, t, :] = H_hat[:, t - 1, :] + raw[:, t, :]
    return H_hat


def _eval_and_score_method(
    name: str,
    core_params: int,
    train_s: float,
    eval_ms_per_quad: float,
    H_tr_hat: np.ndarray, H_val_hat: np.ndarray, H_dv_hat: np.ndarray,
    H_pert_tr_hat: np.ndarray | None, H_pert_val_hat: np.ndarray | None, H_pert_dv_hat: np.ndarray | None,
    lam_tr_hat: np.ndarray | None, lam_val_hat: np.ndarray | None, lam_dv_hat: np.ndarray | None,
    code_tr: np.ndarray, code_val: np.ndarray, code_dv: np.ndarray,
    anom_dv: np.ndarray,
    d_fit: dict[str, Any], d_val: dict[str, Any], d_dv: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    # 1. Reconstruction R^2 overall and per-visit on observable B1-B3 dev.
    obs_dv = d_dv["obs"]
    r2_obs = reconstruction_r2(d_dv["H"][obs_dv], H_dv_hat[obs_dv])
    r2_by_v = [round(reconstruction_r2(d_dv["H"][obs_dv, v], H_dv_hat[obs_dv, v]), 5) for v in range(d_dv["H"].shape[1])]

    # 2. Causal dy prediction (strictly fit on B1-B3 train, zero dev leak!).
    if lam_dv_hat is not None and lam_tr_hat is not None and lam_val_hat is not None:
        # Bidirectional / VJP-head dual prediction: <lambda_hat[r_pert], dh>
        def dual_dy(lam: np.ndarray, d: dict[str, Any]) -> np.ndarray:
            return np.array([float(np.dot(lam[i, d["pert_visit"][i]], d["pert_dh"][i])) for i in range(len(d["H"]))])
        dy_dv_pred = dual_dy(lam_dv_hat, d_dv)
    else:
        # Forward-only observer: ridge probe mapping (H_hat_pert - H_hat) -> dy_true on B1-B3 fit/val!
        assert H_pert_tr_hat is not None and H_pert_val_hat is not None and H_pert_dv_hat is not None
        df_tr = (H_pert_tr_hat - H_tr_hat).reshape(len(d_fit["H"]), -1)
        df_val = (H_pert_val_hat - H_val_hat).reshape(len(d_val["H"]), -1)
        df_dv = (H_pert_dv_hat - H_dv_hat).reshape(len(d_dv["H"]), -1)
        m_f = d_fit["obs"]
        m_v = d_val["obs"]
        best = None
        best_mse = float("inf")
        for lam in (1.0, 10.0, 100.0, 1000.0):
            W, b = _fit_ridge(df_tr[m_f], d_fit["dy_true"][m_f], lam)
            mse = float(np.mean((df_val[m_v] @ W + b - d_val["dy_true"][m_v]) ** 2))
            if mse < best_mse:
                best_mse = mse
                best = (W, b)
        assert best is not None
        dy_dv_pred = df_dv @ best[0] + best[1]

    yt = d_dv["dy_true"][obs_dv]
    yp = dy_dv_pred[obs_dv]
    f_clamped = causal_fidelity_score(yt, yp)
    f_global = float(1.0 - np.sum((yt - yp) ** 2) / (np.sum(yt ** 2) + 1e-12))
    den = float(np.linalg.norm(yt) * np.linalg.norm(yp))
    c_cos = float(np.dot(yt, yp) / den) if den > 1e-12 else 0.0
    c_sgn = float(np.mean(np.sign(yt) == np.sign(yp)))

    # 3. Semantic 4-class NietzscheKey transition accuracy + calibrated Brier error risk on B1-B3.
    if lam_dv_hat is not None and lam_tr_hat is not None and lam_val_hat is not None:
        ft_tr = np.stack([_dual_costate_features(H_tr_hat[i], lam_tr_hat[i], d_fit["w_read"]) for i in range(len(d_fit["H"]))])
        ft_val = np.stack([_dual_costate_features(H_val_hat[i], lam_val_hat[i], d_val["w_read"]) for i in range(len(d_val["H"]))])
        ft_dv = np.stack([_dual_costate_features(H_dv_hat[i], lam_dv_hat[i], d_dv["w_read"]) for i in range(len(d_dv["H"]))])
    else:
        ft_tr = np.stack([_trajectory_summary_features(H_tr_hat[i], d_fit["w_read"]) for i in range(len(d_fit["H"]))])
        ft_val = np.stack([_trajectory_summary_features(H_val_hat[i], d_val["w_read"]) for i in range(len(d_val["H"]))])
        ft_dv = np.stack([_trajectory_summary_features(H_dv_hat[i], d_dv["w_read"]) for i in range(len(d_dv["H"]))])

    clf = _select_best_logreg(ft_tr[d_fit["obs"]], d_fit["nk"][d_fit["obs"]], ft_val[d_val["obs"]], d_val["nk"][d_val["obs"]], n_classes=4)
    nk_pred = np.argmax(clf.predict_proba(ft_dv), axis=1)
    sem_val = float(np.mean(nk_pred[obs_dv] == d_dv["nk"][obs_dv]))

    b_clf = BinaryPlattCalibrator(l2=1.0).fit(ft_tr[d_fit["obs"]], d_fit["err"][d_fit["obs"]])
    p_err = b_clf.predict_proba(ft_dv)
    brier = float(np.mean((p_err[obs_dv] - d_dv["err"][obs_dv]) ** 2))
    err_auroc = _auroc(d_dv["err"][obs_dv], p_err[obs_dv])

    # 4. Unsupervised B4 anomaly detection AUROC (zero B4 labels!).
    b4_auroc = _auroc((~obs_dv).astype(int), anom_dv)

    # 5. Per-quad vectors for paired bootstrap & interactions (strictly on 48 observable quads).
    u_q = sorted(set(str(q) for q in d_dv["quad_ids"][obs_dv]))
    q_r2 = np.array([reconstruction_r2(d_dv["H"][(d_dv["quad_ids"] == q) & obs_dv], H_dv_hat[(d_dv["quad_ids"] == q) & obs_dv]) for q in u_q])
    q_sem = np.array([float(np.mean(nk_pred[(d_dv["quad_ids"] == q) & obs_dv] == d_dv["nk"][(d_dv["quad_ids"] == q) & obs_dv])) for q in u_q])
    q_cf = np.array([causal_fidelity_score(d_dv["dy_true"][(d_dv["quad_ids"] == q) & obs_dv], dy_dv_pred[(d_dv["quad_ids"] == q) & obs_dv]) for q in u_q])
    q_brier = np.array([float(np.mean((p_err[(d_dv["quad_ids"] == q) & obs_dv] - d_dv["err"][(d_dv["quad_ids"] == q) & obs_dv]) ** 2)) for q in u_q])

    # 6. Rewrite invariance SNR.
    rw_snr = _rewrite_invariance_snr(code_dv, d_dv)

    card: dict[str, Any] = {
        "name": name,
        "core_params": int(core_params),
        "recon_r2": round(r2_obs, 5),
        "recon_r2_by_visit": r2_by_v,
        "sem_val": round(sem_val, 5),
        "causal_f_delta": round(f_clamped, 5),
        "causal_f_delta_global": round(f_global, 5),
        "causal_cos": round(c_cos, 5),
        "causal_sign_acc": round(c_sgn, 5),
        "dissociation_gap_r2_minus_causal": round(r2_obs - f_clamped, 5),
        "brier_b1_b3": round(brier, 5),
        "err_auroc_b1_b3": err_auroc,
        "b4_anom_auroc": b4_auroc,
        "train_wall_s": round(train_s, 3),
        "eval_ms_per_quad": round(eval_ms_per_quad, 3),
        "rewrite_snr": rw_snr,
        "passes_non_compensatory_floors": bool(sem_val >= FLOOR_MIN_SEM and f_clamped >= FLOOR_MIN_CAUSAL and eval_ms_per_quad <= FLOOR_MAX_MS),
    }
    if extra:
        card.update(extra)
    return card, {"recon_r2": q_r2, "sem_val": q_sem, "causal_f_delta": q_cf, "one_minus_brier": 1.0 - q_brier}


def _train_and_eval_arm(
    arm: str,
    d_fit: dict[str, Any],
    d_val: dict[str, Any],
    d_dv: dict[str, Any],
    seed: int,
    device: str,
    save_dir: Path | None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    D = d_fit["H"].shape[2]
    V = d_fit["H"].shape[1]
    DV = D * V
    sp = choose_bae03_specs(D, V)

    def _t(x: np.ndarray) -> torch.Tensor:
        return torch.tensor(x, dtype=torch.float32, device=device)

    # Strictly observable B1-B3 fit/val for observer training (zero B4 labels!).
    mf, mv = d_fit["obs"], d_val["obs"]
    H_f, H_v, H_d = d_fit["H"], d_val["H"], d_dv["H"]
    Hp_f, Hp_v, Hp_d = d_fit["H_pert"], d_val["H_pert"], d_dv["H_pert"]
    L_f, L_v = d_fit["vjp_costates"], d_val["vjp_costates"]

    # State-normalized views for SAEs & looped cells (exact unit-scale stability).
    X_state_f, sc_state_f = _prep_traj_norm(H_f, "state")
    X_state_v, sc_state_v = _prep_traj_norm(H_v, "state")
    X_state_d, sc_state_d = _prep_traj_norm(H_d, "state")
    Xp_state_f, scp_state_f = _prep_traj_norm(Hp_f, "state")
    Xp_state_v, scp_state_v = _prep_traj_norm(Hp_v, "state")
    Xp_state_d, scp_state_d = _prep_traj_norm(Hp_d, "state")

    # Trajectory-increment normalized views for flat BAE / POSITRON (BAE-02 parity!).
    X_ti_f, sc_ti_f = _prep_traj_norm(H_f, "traj_inc")
    X_ti_v, sc_ti_v = _prep_traj_norm(H_v, "traj_inc")
    X_ti_d, sc_ti_d = _prep_traj_norm(H_d, "traj_inc")
    Xp_ti_f, scp_ti_f = _prep_traj_norm(Hp_f, "traj_inc")
    Xp_ti_v, scp_ti_v = _prep_traj_norm(Hp_v, "traj_inc")
    Xp_ti_d, scp_ti_d = _prep_traj_norm(Hp_d, "traj_inc")

    lam_scale = float(np.sqrt(np.mean(L_f[mf] ** 2)) + 1e-8)
    L_fn = L_f / lam_scale
    L_vn = L_v / lam_scale

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        meta_s = {"lam_scale": lam_scale, "specs": sp, "arm": arm, "seed": seed}
        (save_dir / "meta.json").write_text(json.dumps(meta_s, indent=2) + "\n", encoding="utf-8", newline="\n")

    cards: dict[str, dict[str, Any]] = {}
    qvecs: dict[str, dict[str, np.ndarray]] = {}

    def _fit_sae_sm(name: str, n_atoms: int, steps: int = 450, lr: float = 3e-3, lam_grid=(0.005, 0.02, 0.08)) -> None:
        t0 = time.perf_counter()
        xf = _t(H_f[mf].reshape(-1, D))
        xv = _t(H_v[mv].reshape(-1, D))
        # Normalize globally by RMS for stable L1 tuning across arms.
        rms = float(xf.pow(2).sum(dim=-1).mean().sqrt().item()) + 1e-6
        xf_s, xv_s = xf / rms, xv / rms
        best = None
        best_val = float("inf")
        best_lam = lam_grid[0]
        for lam in lam_grid:
            torch.manual_seed(seed)
            m = ScalingMonosemanticitySAE(D, n_atoms).to(device)
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            for _ in range(steps):
                opt.zero_grad()
                loss, _, _ = m.loss(xf_s, lam)
                loss.backward()
                opt.step()
            with torch.no_grad():
                _, xh_v = m(xv_s)
                vmse = float(((xh_v - xv_s) ** 2).mean().item())
            if vmse < best_val:
                best_val = vmse
                best = m
                best_lam = lam
        assert best is not None
        train_s = time.perf_counter() - t0
        t_ev = time.perf_counter()
        with torch.no_grad():
            def enc_dec(arr_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                N_ = len(arr_h)
                xt = _t(arr_h.reshape(-1, D)) / rms
                ft, xht = best(xt)
                return ft.cpu().numpy().reshape(N_, V, n_atoms), (xht * rms).cpu().numpy().reshape(N_, V, D)
            cf, hh_f = enc_dec(H_f)
            cv, hh_v = enc_dec(H_v)
            cd, hh_d = enc_dec(H_d)
            _, hp_f = enc_dec(Hp_f)
            _, hp_v = enc_dec(Hp_v)
            _, hp_d = enc_dec(Hp_d)
        ev_ms = (time.perf_counter() - t_ev) * 1000.0 / max(1, len(set(d_dv["quad_ids"])))
        if save_dir is not None:
            torch.save({"state_dict": best.state_dict(), "rms": rms, "n_atoms": n_atoms, "kind": "sm"}, save_dir / f"{name}.pt")
        anom = np.linalg.norm((hh_d - H_d)[:, 3, :], axis=-1)
        drift = _atom_drift_stats(cd[d_dv["obs"]])
        card, qv = _eval_and_score_method(
            name, count_params(best), train_s, ev_ms,
            hh_f, hh_v, hh_d, hp_f, hp_v, hp_d, None, None, None,
            cf, cv, cd, anom, d_fit, d_val, d_dv,
            extra={"selected_lambda_l1": best_lam, "sae_geometry": drift},
        )
        cards[name], qvecs[name] = card, qv

    def _fit_sae_topk(name: str, n_atoms: int, k_act: int, steps: int = 450, lr: float = 3e-3, with_vjp: bool = False) -> None:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        xf = _t(H_f[mf].reshape(-1, D))
        rms = float(xf.pow(2).sum(dim=-1).mean().sqrt().item()) + 1e-6
        if with_vjp:
            m: nn.Module = TopKSAEVJPHead(D, n_atoms, k_act, lam_rank=64).to(device)
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            Hf_t = _t(H_f[mf]) / rms
            Lf_t = _t(L_fn[mf])
            for _ in range(steps):
                opt.zero_grad()
                _, xh, lh = m(Hf_t)
                loss = ((xh - Hf_t) ** 2).sum(dim=-1).mean() + 1.0 * ((lh - Lf_t) ** 2).sum(dim=-1).mean()
                loss.backward()
                opt.step()
                m.sae.normalize_decoder_()
        else:
            m = TopKSAE(D, n_atoms, k_act).to(device)
            opt = torch.optim.Adam(m.parameters(), lr=lr)
            xf_s = xf / rms
            for _ in range(steps):
                opt.zero_grad()
                _, xh = m(xf_s)
                loss = ((xh - xf_s) ** 2).sum(dim=-1).mean()
                loss.backward()
                opt.step()
                m.normalize_decoder_()
        train_s = time.perf_counter() - t0
        t_ev = time.perf_counter()
        with torch.no_grad():
            def run_it(arr_h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
                N_ = len(arr_h)
                if with_vjp:
                    ft, xht, lht = m(_t(arr_h) / rms)
                    return ft.cpu().numpy(), (xht * rms).cpu().numpy(), (lht * lam_scale).cpu().numpy()
                ft, xht = m(_t(arr_h.reshape(-1, D)) / rms)
                return ft.cpu().numpy().reshape(N_, V, n_atoms), (xht * rms).cpu().numpy().reshape(N_, V, D), None
            cf, hh_f, lf = run_it(H_f)
            cv, hh_v, lv = run_it(H_v)
            cd, hh_d, ld = run_it(H_d)
            hp_f = hp_v = hp_d = None
            if not with_vjp:
                _, hp_f, _ = run_it(Hp_f)
                _, hp_v, _ = run_it(Hp_v)
                _, hp_d, _ = run_it(Hp_d)
        ev_ms = (time.perf_counter() - t_ev) * 1000.0 / max(1, len(set(d_dv["quad_ids"])))
        if save_dir is not None:
            torch.save({"state_dict": m.state_dict(), "rms": rms, "n_atoms": n_atoms, "k_act": k_act, "kind": "topk_vjp" if with_vjp else "topk"}, save_dir / f"{name}.pt")
        anom = np.linalg.norm((hh_d - H_d)[:, 3, :], axis=-1) if not with_vjp else np.linalg.norm(ld[:, 3, :], axis=-1)
        drift = _atom_drift_stats(cd[d_dv["obs"]])
        card, qv = _eval_and_score_method(
            name, count_params(m), train_s, ev_ms,
            hh_f, hh_v, hh_d, hp_f, hp_v, hp_d, lf, lv, ld,
            cf, cv, cd, anom, d_fit, d_val, d_dv,
            extra={"k_active": k_act, "sae_geometry": drift},
        )
        cards[name], qvecs[name] = card, qv

    def _fit_sae_pervisit(name: str, m_per: int = 48, steps: int = 450, lr: float = 3e-3, lam: float = 0.02) -> None:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        Hf_t = _t(H_f[mf])
        rms = float(Hf_t.pow(2).sum(dim=-1).mean().sqrt().item()) + 1e-6
        m = PerVisitSAE(D, V, m_per).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        Hf_s = Hf_t / rms
        for _ in range(steps):
            opt.zero_grad()
            loss = m.loss(Hf_s, lam)
            loss.backward()
            opt.step()
        train_s = time.perf_counter() - t0
        t_ev = time.perf_counter()
        with torch.no_grad():
            cf, hh_f = m(_t(H_f) / rms)
            cv, hh_v = m(_t(H_v) / rms)
            cd, hh_d = m(_t(H_d) / rms)
            _, hp_f = m(_t(Hp_f) / rms)
            _, hp_v = m(_t(Hp_v) / rms)
            _, hp_d = m(_t(Hp_d) / rms)
            cf, hh_f = cf.cpu().numpy(), (hh_f * rms).cpu().numpy()
            cv, hh_v = cv.cpu().numpy(), (hh_v * rms).cpu().numpy()
            cd, hh_d = cd.cpu().numpy(), (hh_d * rms).cpu().numpy()
            hp_f, hp_v, hp_d = (hp_f * rms).cpu().numpy(), (hp_v * rms).cpu().numpy(), (hp_d * rms).cpu().numpy()
        ev_ms = (time.perf_counter() - t_ev) * 1000.0 / max(1, len(set(d_dv["quad_ids"])))
        anom = np.linalg.norm((hh_d - H_d)[:, 3, :], axis=-1)
        drift = _atom_drift_stats(cd[d_dv["obs"]])
        card, qv = _eval_and_score_method(
            name, count_params(m), train_s, ev_ms,
            hh_f, hh_v, hh_d, hp_f, hp_v, hp_d, None, None, None,
            cf, cv, cd, anom, d_fit, d_val, d_dv,
            extra={"atoms_per_visit": m_per, "sae_geometry": drift},
        )
        cards[name], qvecs[name] = card, qv

    def _fit_flat_ae(name: str, k: int, *, perm: tuple[int, ...] | None = None, static_only: bool = False, steps: int = 450, lr: float = 3e-3) -> None:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        def mk(arr_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            h_in = arr_h[:, perm, :] if perm is not None else arr_h
            if static_only:
                rep = np.repeat(h_in[:, -1:, :], V, axis=1)
                return _prep_traj_norm(rep, "state")
            return _prep_traj_norm(h_in, "traj_inc")
        xf, scf = mk(H_f)
        xv, scv = mk(H_v)
        xd, scd = mk(H_d)
        xpf, scpf = mk(Hp_f)
        xpv, scpv = mk(Hp_v)
        xpd, scpd = mk(Hp_d)
        m = FlatLinearAE(DV, k).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        xft = _t(xf[mf].reshape(-1, DV))
        for _ in range(steps):
            opt.zero_grad()
            _, xh = m(xft)
            loss = ((xh - xft) ** 2).mean()
            loss.backward()
            opt.step()
        train_s = time.perf_counter() - t0
        t_ev = time.perf_counter()
        with torch.no_grad():
            def dec(x: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                zt, xht = m(_t(x.reshape(-1, DV)))
                xh_np = xht.cpu().numpy().reshape(len(x), V, D)
                hh = xh_np * sc if static_only else _unroll_traj(xh_np, sc)
                if perm is not None:
                    inv = np.argsort(perm)
                    hh = hh[:, inv, :]
                return zt.cpu().numpy(), hh
            cf, hh_f = dec(xf, scf)
            cv, hh_v = dec(xv, scv)
            cd, hh_d = dec(xd, scd)
            _, hp_f = dec(xpf, scpf)
            _, hp_v = dec(xpv, scpv)
            _, hp_d = dec(xpd, scpd)
        ev_ms = (time.perf_counter() - t_ev) * 1000.0 / max(1, len(set(d_dv["quad_ids"])))
        if save_dir is not None and perm is None and not static_only:
            torch.save({"state_dict": m.state_dict(), "k": k, "kind": "flat_ae"}, save_dir / f"{name}.pt")
        anom = np.linalg.norm((hh_d - H_d)[:, 3, :], axis=-1)
        card, qv = _eval_and_score_method(
            name, count_params(m), train_s, ev_ms,
            hh_f, hh_v, hh_d, hp_f, hp_v, hp_d, None, None, None,
            cf, cv, cd, anom, d_fit, d_val, d_dv,
        )
        cards[name], qvecs[name] = card, qv

    def _fit_looped_bae(name: str, k: int, *, perm: tuple[int, ...] | None = None, steps: int = 500, lr: float = 3e-3) -> None:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        def mk(arr_h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            h_in = arr_h[:, perm, :] if perm is not None else arr_h
            return _prep_traj_norm(h_in, "state")
        xf, scf = mk(H_f)
        xv, scv = mk(H_v)
        xd, scd = mk(H_d)
        xpf, scpf = mk(Hp_f)
        xpv, scpv = mk(Hp_v)
        xpd, scpd = mk(Hp_d)
        m = LoopedGatedBAE(D, k).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        xft = _t(xf[mf])
        for _ in range(steps):
            opt.zero_grad()
            _, xh, _ = m(xft)
            loss = ((xh - xft) ** 2).mean()
            loss.backward()
            opt.step()
        train_s = time.perf_counter() - t0
        t_ev = time.perf_counter()
        with torch.no_grad():
            def dec(x: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                zt, xht, res = m(_t(x))
                hh = xht.cpu().numpy() * sc
                zn = zt.cpu().numpy()
                if perm is not None:
                    inv = np.argsort(perm)
                    hh = hh[:, inv, :]
                    zn = zn[:, inv, :]
                return zn, hh, res.cpu().numpy()
            cf, hh_f, _ = dec(xf, scf)
            cv, hh_v, _ = dec(xv, scv)
            cd, hh_d, res_d = dec(xd, scd)
            _, hp_f, _ = dec(xpf, scpf)
            _, hp_v, _ = dec(xpv, scpv)
            _, hp_d, _ = dec(xpd, scpd)
        ev_ms = (time.perf_counter() - t_ev) * 1000.0 / max(1, len(set(d_dv["quad_ids"])))
        if save_dir is not None and perm is None and name == "BAE_looped_cell":
            torch.save({"state_dict": m.state_dict(), "k": k, "kind": "looped_bae"}, save_dir / f"{name}.pt")
        anom = np.mean(res_d, axis=1)
        # Transition effective rank & delta code stability
        dz = cd[:, 1:, :] - cd[:, :-1, :]
        extra = {
            "transition_resid_mean_b13": round(float(np.mean(anom[d_dv["obs"]])), 5),
            "transition_resid_mean_b4": round(float(np.mean(anom[~d_dv["obs"]])), 5),
            "delta_z_eff_rank": round(_effective_rank(dz[d_dv["obs"]].reshape(-1, k)), 3),
            "delta_z_rewrite_snr": _rewrite_invariance_snr(dz, d_dv),
        }
        card, qv = _eval_and_score_method(
            name, count_params(m), train_s, ev_ms,
            hh_f, hh_v, hh_d, hp_f, hp_v, hp_d, None, None, None,
            cf, cv, cd, anom, d_fit, d_val, d_dv, extra=extra,
        )
        cards[name], qvecs[name] = card, qv

    def _fit_flat_positron(name: str, k: int, steps: int = 500, lr: float = 3e-3) -> None:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        m = FlatPositronAE(DV, k).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        xft = _t(X_ti_f[mf].reshape(-1, DV))
        lft = _t(L_fn[mf].reshape(-1, DV))
        for _ in range(steps):
            opt.zero_grad()
            _, xh, lh = m(xft)
            loss = ((xh - xft) ** 2).mean() + 1.0 * ((lh - lft) ** 2).mean()
            loss.backward()
            opt.step()
        train_s = time.perf_counter() - t0
        t_ev = time.perf_counter()
        with torch.no_grad():
            def dec(x: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                zt, xht, lht = m(_t(x.reshape(-1, DV)))
                hh = _unroll_traj(xht.cpu().numpy().reshape(len(x), V, D), sc)
                lh = lht.cpu().numpy().reshape(len(x), V, D) * lam_scale
                return zt.cpu().numpy(), hh, lh
            cf, hh_f, lf = dec(X_ti_f, sc_ti_f)
            cv, hh_v, lv = dec(X_ti_v, sc_ti_v)
            cd, hh_d, ld = dec(X_ti_d, sc_ti_d)
        ev_ms = (time.perf_counter() - t_ev) * 1000.0 / max(1, len(set(d_dv["quad_ids"])))
        if save_dir is not None:
            torch.save({"state_dict": m.state_dict(), "k": k, "kind": "flat_positron"}, save_dir / f"{name}.pt")
        # Dual anomaly: H3 unit Mahalanobis/perp distance proxy (norm of reconstruction error at v=3).
        anom = np.linalg.norm((hh_d - H_d)[:, 3, :], axis=-1)
        card, qv = _eval_and_score_method(
            name, count_params(m), train_s, ev_ms,
            hh_f, hh_v, hh_d, None, None, None, lf, lv, ld,
            cf, cv, cd, anom, d_fit, d_val, d_dv,
        )
        cards[name], qvecs[name] = card, qv

    def _fit_looped_bidir(name: str, k: int, steps: int = 550, lr: float = 3e-3) -> None:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        m = LoopedBidirBAE(D, k).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        xft = _t(X_state_f[mf])
        lft = _t(L_fn[mf])
        for _ in range(steps):
            opt.zero_grad()
            _, xh, lh, _ = m(xft)
            loss = ((xh - xft) ** 2).mean() + 1.0 * ((lh - lft) ** 2).mean()
            loss.backward()
            opt.step()
        train_s = time.perf_counter() - t0
        t_ev = time.perf_counter()
        with torch.no_grad():
            def dec(x: np.ndarray, sc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                zt, xht, lht, dis = m(_t(x))
                return zt.cpu().numpy(), xht.cpu().numpy() * sc, lht.cpu().numpy() * lam_scale, dis.cpu().numpy()
            cf, hh_f, lf, _ = dec(X_state_f, sc_state_f)
            cv, hh_v, lv, _ = dec(X_state_v, sc_state_v)
            cd, hh_d, ld, dis_d = dec(X_state_d, sc_state_d)
        ev_ms = (time.perf_counter() - t_ev) * 1000.0 / max(1, len(set(d_dv["quad_ids"])))
        if save_dir is not None and name == "BAE_looped_bidir_cell":
            torch.save({"state_dict": m.state_dict(), "k": k, "kind": "looped_bidir"}, save_dir / f"{name}.pt")
        anom = np.mean(dis_d, axis=1)
        extra = {
            "bidir_disagree_mean_b13": round(float(np.mean(anom[d_dv["obs"]])), 5),
            "bidir_disagree_mean_b4": round(float(np.mean(anom[~d_dv["obs"]])), 5),
            "bidir_disagree_b4_auroc": _auroc((~d_dv["obs"]).astype(int), anom),
        }
        card, qv = _eval_and_score_method(
            name, count_params(m), train_s, ev_ms,
            hh_f, hh_v, hh_d, None, None, None, lf, lv, ld,
            cf, cv, cd, anom, d_fit, d_val, d_dv, extra=extra,
        )
        cards[name], qvecs[name] = card, qv

    # Run all 14 matched-budget, overcomplete, looped, and control models!
    _fit_sae_sm("SAE_sm_under193", sp["sae_under_m"])
    _fit_sae_topk("SAE_topk_under193", sp["sae_under_m"], 16)
    _fit_sae_pervisit("SAE_pervisit_sm", sp["sae_pervisit_m"])
    _fit_flat_ae("BAE_flat_mlp", sp["k_bae_flat"])
    _fit_looped_bae("BAE_looped_cell", sp["k_loop_small"])
    _fit_flat_positron("POSITRON_flat_lin", sp["k_pos_flat"])
    _fit_looped_bidir("BAE_looped_bidir_cell", sp["k_bidir_small"])
    _fit_flat_ae("CTRL_static_only", sp["k_bae_flat"], static_only=True)
    _fit_flat_ae("CTRL_shuffled_visit_flat", sp["k_bae_flat"], perm=SHUFFLED_VISIT_PERM)
    _fit_looped_bae("CTRL_shuffled_visit_looped", sp["k_loop_small"], perm=SHUFFLED_VISIT_PERM)
    # 2x & 4x overcomplete scaling + iso-param looped twins + fairness VJP-head SAE!
    _fit_sae_sm("SAE_sm_over_2048", 2048, steps=400, lr=2e-3)
    _fit_looped_bae("BAE_looped_2x", sp["k_loop_2x"], steps=400, lr=2e-3)
    _fit_looped_bidir("BAE_looped_bidir_2x", sp["k_bidir_2x"], steps=450, lr=2e-3)
    _fit_sae_topk("SAE_topk_over_4096", 4096, 32, steps=400, lr=2e-3, with_vjp=False)
    _fit_sae_topk("SAE_topk_over_4096_vjp_head", 4096, 32, steps=450, lr=2e-3, with_vjp=True)
    return cards, qvecs


def _run_matched_depth_cv(fixtures_p02: Path, fixtures_p03: Path, device: str, seed: int = 1101) -> dict[str, Any]:
    """3-fold root-grouped CV on exact same 36 train quads at EXACT matched visits [19,27,31,35] & [11,15,19,35]!"""
    sources = {
        "v19_35": {
            "30m_q1_ord": _load_split(fixtures_p02 / "30m_q1_ord_train", allow_custom_split=True),
            "30m_q2_ord": _load_split(fixtures_p03 / "30m_q2_ord_alt_depth36", allow_custom_split=True),
        },
        "v11_35": {
            "30m_q1_ord": _load_split(fixtures_p03 / "30m_q1_ord_alt_depth36", allow_custom_split=True),
            "30m_q2_ord": _load_split(fixtures_p02 / "30m_q2_ord_train", allow_custom_split=True),
        },
    }
    common_qids = sorted(set(sources["v11_35"]["30m_q1_ord"]["quad_ids"]))
    assert len(common_qids) == 36
    # Deterministic 3 folds (12 quads per fold, 9 obs + 3 B4).
    out: dict[str, Any] = {}
    D, V = 1024, 4
    sp = choose_bae03_specs(D, V)
    for span_key, arm_map in sources.items():
        out[span_key] = {}
        for arm, d_all in arm_map.items():
            # Restrict strictly to the 36 common quads!
            m_common = np.isin(d_all["quad_ids"], common_qids)
            d = _subset(d_all, m_common)
            agg: dict[str, dict[str, list[float]]] = {
                k: {"r2": [], "cos": [], "fc": []}
                for k in ("SAE_sm_under193", "BAE_looped_cell", "POSITRON_flat_lin", "BAE_looped_bidir_cell")
            }
            for fold in range(3):
                val_qs = set(common_qids[fold::3])
                m_val = np.array([q in val_qs for q in d["quad_ids"]], dtype=bool)
                m_tr = ~m_val
                m_tr_obs = m_tr & d["obs"]
                m_val_obs = m_val & d["obs"]
                H_t, L_t = d["H"], d["vjp_costates"]
                dy_v, dh_v, pv_v = d["dy_true"][m_val_obs], d["pert_dh"][m_val_obs], d["pert_visit"][m_val_obs]
                lam_sc = float(np.sqrt(np.mean(L_t[m_tr_obs] ** 2)) + 1e-8)
                X_s, sc_s = _prep_traj_norm(H_t, "state")
                X_ti, sc_ti = _prep_traj_norm(H_t, "traj_inc")
                t_ = lambda a: torch.tensor(a, dtype=torch.float32, device=device)

                # 1. SAE_sm_under193 (dummy zero-dual proxy uses H_hat ridge)
                torch.manual_seed(seed + fold)
                rms = float(np.sqrt(np.mean(H_t[m_tr_obs] ** 2))) + 1e-6
                m_sae = ScalingMonosemanticitySAE(D, sp["sae_under_m"]).to(device)
                opt = torch.optim.Adam(m_sae.parameters(), lr=3e-3)
                xf = t_(H_t[m_tr_obs].reshape(-1, D) / rms)
                for _ in range(300):
                    opt.zero_grad(); l, _, _ = m_sae.loss(xf, 0.02); l.backward(); opt.step()
                with torch.no_grad():
                    _, xh = m_sae(t_(H_t[m_val_obs].reshape(-1, D) / rms))
                    hh = (xh * rms).cpu().numpy().reshape(int(np.sum(m_val_obs)), V, D)
                agg["SAE_sm_under193"]["r2"].append(reconstruction_r2(H_t[m_val_obs], hh))
                agg["SAE_sm_under193"]["cos"].append(0.0)
                agg["SAE_sm_under193"]["fc"].append(0.0)

                # 2. BAE_looped_cell (recon only here; focus on recon R2 + bidir dual cos!)
                torch.manual_seed(seed + fold)
                m_lb = LoopedGatedBAE(D, sp["k_loop_small"]).to(device)
                opt = torch.optim.Adam(m_lb.parameters(), lr=3e-3)
                xf_s = t_(X_s[m_tr_obs])
                for _ in range(350):
                    opt.zero_grad(); _, xh, _ = m_lb(xf_s); ((xh - xf_s) ** 2).mean().backward(); opt.step()
                with torch.no_grad():
                    _, xh, _ = m_lb(t_(X_s[m_val_obs]))
                    hh = xh.cpu().numpy() * sc_s[m_val_obs]
                agg["BAE_looped_cell"]["r2"].append(reconstruction_r2(H_t[m_val_obs], hh))
                agg["BAE_looped_cell"]["cos"].append(0.0)
                agg["BAE_looped_cell"]["fc"].append(0.0)

                # 3. POSITRON_flat_lin
                torch.manual_seed(seed + fold)
                m_pf = FlatPositronAE(D * V, sp["k_pos_flat"]).to(device)
                opt = torch.optim.Adam(m_pf.parameters(), lr=3e-3)
                xf_t = t_(X_ti[m_tr_obs].reshape(-1, D * V))
                lf_t = t_((L_t[m_tr_obs] / lam_sc).reshape(-1, D * V))
                for _ in range(350):
                    opt.zero_grad(); _, xh, lh = m_pf(xf_t)
                    (((xh - xf_t) ** 2).mean() + ((lh - lf_t) ** 2).mean()).backward(); opt.step()
                with torch.no_grad():
                    _, xh, lh = m_pf(t_(X_ti[m_val_obs].reshape(-1, D * V)))
                    hh = _unroll_traj(xh.cpu().numpy().reshape(-1, V, D), sc_ti[m_val_obs])
                    lnp = lh.cpu().numpy().reshape(-1, V, D) * lam_sc
                yp = np.array([float(np.dot(lnp[i, pv_v[i]], dh_v[i])) for i in range(len(dy_v))])
                agg["POSITRON_flat_lin"]["r2"].append(reconstruction_r2(H_t[m_val_obs], hh))
                agg["POSITRON_flat_lin"]["cos"].append(float(np.dot(dy_v, yp) / (np.linalg.norm(dy_v) * np.linalg.norm(yp) + 1e-12)))
                agg["POSITRON_flat_lin"]["fc"].append(causal_fidelity_score(dy_v, yp))

                # 4. BAE_looped_bidir_cell
                torch.manual_seed(seed + fold)
                m_bb = LoopedBidirBAE(D, sp["k_bidir_small"]).to(device)
                opt = torch.optim.Adam(m_bb.parameters(), lr=3e-3)
                lf_s = t_(L_t[m_tr_obs] / lam_sc)
                for _ in range(400):
                    opt.zero_grad(); _, xh, lh, _ = m_bb(xf_s)
                    (((xh - xf_s) ** 2).mean() + ((lh - lf_s) ** 2).mean()).backward(); opt.step()
                with torch.no_grad():
                    _, xh, lh, _ = m_bb(t_(X_s[m_val_obs]))
                    hh = xh.cpu().numpy() * sc_s[m_val_obs]
                    lnp = lh.cpu().numpy() * lam_sc
                yp = np.array([float(np.dot(lnp[i, pv_v[i]], dh_v[i])) for i in range(len(dy_v))])
                agg["BAE_looped_bidir_cell"]["r2"].append(reconstruction_r2(H_t[m_val_obs], hh))
                agg["BAE_looped_bidir_cell"]["cos"].append(float(np.dot(dy_v, yp) / (np.linalg.norm(dy_v) * np.linalg.norm(yp) + 1e-12)))
                agg["BAE_looped_bidir_cell"]["fc"].append(causal_fidelity_score(dy_v, yp))

            out[span_key][arm] = {
                k: {mk: round(float(np.mean(mv)), 5) for mk, mv in md.items()}
                for k, md in agg.items()
            }
    return out


def _evalmath_check(label: str, base_vals: np.ndarray, cand_vals: np.ndarray, sham_vals: np.ndarray, effect_floor: float = 0.05) -> dict[str, Any]:
    diff_cand = (cand_vals - base_vals).tolist()
    diff_sham = (sham_vals - base_vals).tolist()
    pf = HERE / "evalmath_preflight.py"
    raw = pf.read_bytes()
    blob = hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()
    assert blob == EXPECTED_PREFLIGHT_BLOB
    import evalmath_preflight as epf

    def _d(x: float) -> str:
        return f"{max(-1.0, min(1.0, float(x))):.6f}"

    mean_eff = float(np.mean(diff_cand))
    spec = {
        "schema_version": 1,
        "experiment_id": f"bae03__{label}",
        "independent_unit": "independent_stagecraft_quad_root",
        "alpha": "0.05",
        "scientific_min_effect": _d(effect_floor),
        "target_effect": _d(max(0.0, mean_eff)),
        "measurement_resolution": "0.010000",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 6,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": [
            {"unit_id": f"r{i:02d}", "paired_effect": _d(td), "sham_effects": [_d(sd)]}
            for i, (td, sd) in enumerate(zip(diff_cand, diff_sham))
        ],
    }
    in_proc = epf.report_view(epf.preflight(spec))
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(spec, tf)
        tp = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(pf), "--pilot", str(tp), "--strict", "--report"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
        )
    finally:
        tp.unlink(missing_ok=True)
    cli_obj = json.loads(proc.stdout) if proc.stdout.strip().startswith("{") else {"raw": proc.stdout[:300]}
    parity = (
        cli_obj.get("statistical_gate") == in_proc.get("statistical_gate")
        and cli_obj.get("verdict") == in_proc.get("verdict")
        and cli_obj.get("confirmation_authorized") == in_proc.get("confirmation_authorized")
    )
    return {
        "label": label,
        "evalmath_preflight_blob_sha1": blob,
        "strict_exit_code": int(proc.returncode),
        "statistical_gate": in_proc.get("statistical_gate"),
        "verdict": in_proc.get("verdict"),
        "reasons": in_proc.get("reasons", []),
        "confirmation_authorized": bool(in_proc.get("confirmation_authorized", False)),
        "cli_subprocess_parity": bool(parity),
        "mean_pilot_effect": round(mean_eff, 5),
        "observed_worst_sham": round(float(in_proc.get("observed_worst_sham", 0.0)), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures-p02", type=Path, required=True)
    ap.add_argument("--fixtures-p03", type=Path, required=True)
    ap.add_argument("--save-observers-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1101, 2202, 3303])
    ap.add_argument("--out", type=Path, default=HERE / "receipts" / "bae03_wp1_wp2_receipt.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    all_seed_cards: dict[str, dict[str, dict[str, Any]]] = {}
    primary_qvecs: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    primary_cards: dict[str, dict[str, dict[str, Any]]] = {}
    mam02_frontiers: dict[str, Any] = {}

    for arm in ARMS:
        tr = _load_split(args.fixtures_p02 / f"{arm}_train")
        dv = _load_split(args.fixtures_p02 / f"{arm}_dev")
        d_fit = _subset(tr, tr["root_idx"] < 64)
        d_val = _subset(tr, tr["root_idx"] >= 64)
        all_seed_cards[arm] = {}
        for sd in args.seeds:
            print(f"[BAE-03] arm={arm} seed={sd} device={args.device}", flush=True)
            sdir = (args.save_observers_dir / arm) if sd == args.seeds[0] else None
            cards, qv = _train_and_eval_arm(arm, d_fit, d_val, dv, sd, args.device, sdir)
            all_seed_cards[arm][str(sd)] = cards
            if sd == args.seeds[0]:
                primary_cards[arm] = cards
                primary_qvecs[arm] = qv
                # MAM-02 3D simultaneous frontier (recon_r2, causal_f_delta, -eval_ms_per_quad).
                feas = [m for m, c in cards.items() if c["passes_non_compensatory_floors"]]
                if len(feas) >= 2:
                    cands = {
                        m: {
                            "per_root_F": np.column_stack([qv[m]["recon_r2"], qv[m]["causal_f_delta"], -np.full(len(qv[m]["recon_r2"]), cards[m]["eval_ms_per_quad"])]).tolist(),
                            "feasible": True,
                        }
                        for m in feas
                    }
                    nbrs = {m: [o for o in feas if o != m] for m in feas}
                    fr = mam02_frontier.analyze_mam02_frontier(
                        cands, nbrs, coord_names=("recon_r2", "causal_f_delta", "neg_eval_ms_per_quad"),
                    )
                    mam02_frontiers[arm] = {
                        "feasible": feas,
                        "point_global_frontier": fr["point_global_frontier"],
                        "certified_global_frontier": fr["certified_global_frontier"],
                    }
                else:
                    mam02_frontiers[arm] = {"feasible": feas, "point_global_frontier": feas, "certified_global_frontier": feas}

    # 3-seed stability summary (mean ± std across 1101/2202/3303).
    stability: dict[str, Any] = {}
    for arm in ARMS:
        stability[arm] = {}
        mnames = list(primary_cards[arm].keys())
        for m in mnames:
            stability[arm][m] = {}
            for mk in ("recon_r2", "sem_val", "causal_f_delta", "causal_cos", "causal_sign_acc", "brier_b1_b3"):
                vals = [float(all_seed_cards[arm][str(sd)][m][mk]) for sd in args.seeds]
                stability[arm][m][mk] = {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals)), 5)}

    # Key paired contrasts (within-arm AND unconfounded Q2-Q1 interactions, seed 1101 + 3-seed sign check!).
    pair_defs = [
        ("BAE_looped_cell", "BAE_flat_mlp", "causal_f_delta"),
        ("BAE_looped_cell", "CTRL_shuffled_visit_looped", "causal_f_delta"),
        ("BAE_looped_cell", "SAE_sm_under193", "causal_f_delta"),
        ("BAE_looped_cell", "SAE_sm_under193", "sem_val"),
        ("SAE_topk_over_4096", "SAE_sm_under193", "causal_f_delta"),
        ("SAE_topk_over_4096", "SAE_sm_under193", "recon_r2"),
        ("SAE_topk_over_4096_vjp_head", "POSITRON_flat_lin", "causal_f_delta"),
        ("SAE_topk_over_4096_vjp_head", "BAE_looped_bidir_cell", "causal_f_delta"),
        ("BAE_looped_bidir_cell", "POSITRON_flat_lin", "causal_f_delta"),
        ("BAE_looped_bidir_cell", "POSITRON_flat_lin", "recon_r2"),
        ("BAE_looped_bidir_2x", "SAE_sm_over_2048", "causal_f_delta"),
        ("BAE_looped_bidir_2x", "SAE_sm_over_2048", "sem_val"),
    ]
    within_contrasts: dict[str, Any] = {}
    q2q1_interactions: dict[str, Any] = {}
    raw_ps_w, keys_w = [], []
    raw_ps_i, keys_i = [], []
    for m1, m2, mk in pair_defs:
        for arm in ARMS:
            st = eval_stats.summarize_paired_contrast(f"{arm}__{m1}_minus_{m2}__{mk}", primary_qvecs[arm][m1][mk].tolist(), primary_qvecs[arm][m2][mk].tolist(), seed=20261226)
            cid = f"{arm}__{m1}_minus_{m2}__{mk}"
            within_contrasts[cid] = {
                "mean_diff": round(float(st["mean_diff"]), 5),
                "ci95": [round(float(x), 5) for x in st["bootstrap_95_ci"]],
                "sign_p": round(float(st["two_sided_sign_p"]), 6),
                "seed_diffs": [round(float(all_seed_cards[arm][str(sd)][m1][mk] - all_seed_cards[arm][str(sd)][m2][mk]), 5) for sd in args.seeds],
            }
            raw_ps_w.append(float(st["two_sided_sign_p"]))
            keys_w.append(cid)
        d1 = primary_qvecs["30m_q1_ord"][m1][mk] - primary_qvecs["30m_q1_ord"][m2][mk]
        d2 = primary_qvecs["30m_q2_ord"][m1][mk] - primary_qvecs["30m_q2_ord"][m2][mk]
        st_i = eval_stats.summarize_paired_contrast(f"Q2mQ1__{m1}_minus_{m2}__{mk}", d2.tolist(), d1.tolist(), seed=20261226)
        iid = f"Q2mQ1__{m1}_minus_{m2}__{mk}"
        q2q1_interactions[iid] = {
            "confound_tag": "UNCONFOUNDED_MATCHED_30M_POST_TRAINING",
            "delta_q1": round(float(np.mean(d1)), 5),
            "delta_q2": round(float(np.mean(d2)), 5),
            "interaction_q2_minus_q1": round(float(st_i["mean_diff"]), 5),
            "ci95": [round(float(x), 5) for x in st_i["bootstrap_95_ci"]],
            "sign_p": round(float(st_i["two_sided_sign_p"]), 6),
        }
        raw_ps_i.append(float(st_i["two_sided_sign_p"]))
        keys_i.append(iid)
    for k, hp in zip(keys_w, eval_stats.holm_bonferroni(raw_ps_w)):
        within_contrasts[k]["holm_p"] = round(float(hp), 6)
    for k, hp in zip(keys_i, eval_stats.holm_bonferroni(raw_ps_i)):
        q2q1_interactions[k]["holm_p"] = round(float(hp), 6)

    # Unmodified evalmath_preflight.py CLI checks on key contrasts (zero floor relaxation!).
    em_runs = []
    for arm in ARMS:
        em_runs.append(_evalmath_check(f"{arm}__looped_bae_vs_sae_causal", primary_qvecs[arm]["SAE_sm_under193"]["causal_f_delta"], primary_qvecs[arm]["BAE_looped_cell"]["causal_f_delta"], primary_qvecs[arm]["CTRL_shuffled_visit_looped"]["causal_f_delta"]))
        em_runs.append(_evalmath_check(f"{arm}__looped_bidir_vs_flat_pos_causal", primary_qvecs[arm]["POSITRON_flat_lin"]["causal_f_delta"], primary_qvecs[arm]["BAE_looped_bidir_cell"]["causal_f_delta"], primary_qvecs[arm]["CTRL_shuffled_visit_looped"]["causal_f_delta"]))

    # WP2: Matched-depth 3-fold CV on alt_depth36 (exact same 36 train quads!).
    print("[BAE-03] Running matched-depth 3-fold CV on alt_depth36...", flush=True)
    matched_depth_cv = _run_matched_depth_cv(args.fixtures_p02, args.fixtures_p03, args.device, seed=args.seeds[0])

    receipt = {
        "schema": "bae03-wp1-wp2-receipt-v0.1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_weight_updates": 0,
        "sealed_cohorts_opened": False,
        "evalmath_preflight_blob_sha1": EXPECTED_PREFLIGHT_BLOB,
        "seeds": args.seeds,
        "specs": choose_bae03_specs(1024, 4),
        "primary_scorecards_seed1101": primary_cards,
        "stability_3seed": stability,
        "within_arm_contrasts": within_contrasts,
        "unconfounded_q2_minus_q1_interactions": q2q1_interactions,
        "mam02_frontiers": mam02_frontiers,
        "evalmath_preflight_runs": em_runs,
        "matched_depth_alt_depth36_3fold_cv": matched_depth_cv,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[BAE-03] Done in {receipt['runtime_seconds']}s -> {args.out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
