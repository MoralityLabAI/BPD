#!/usr/bin/env python3
"""NK-RIVER-01 representations.py: visit-conditioned PCA / BAE / transport-aware families.

All families are fitted STRICTLY on train-fit roots (root-disjoint from every eval stratum) in
per-visit standardized space: x_std = (x - mu_v) / rms_v with mu_v, rms_v fitted on train-fit
plays of visit v.  Standardization removes activation-RMS growth across visits (the RMS clock)
before any family is computed; token position enters only through the explicit clock baseline.

Families
  pca_visit   per-visit top-k PCA chart in standardized space; per-visit scores standardized
              across train-fit plays, concatenated over visits.
  bae_64b     BAEForwardCodec recipe (BEHOLDER-HIVE-02 audit_real_codec_causal_fidelity.py):
              per-visit SVD of stacked [sqrt(.55) Z_v; sqrt(.45) dZ_v], k=32 (64 B wire),
              codes standardized and concatenated over visits.
  transport   per-visit-pair Gaussian optimal-transport (Bures) map A_v between visit score
              distributions (32-d PCA charts), polar rotation R_v / contraction C_v; per-play
              features = OT displacement residual, rotation alignment, contraction stretch per
              visit-pair, concatenated; global rotation/contraction discontinuity scalars are
              returned separately as bank invariants.
  clock       explicit clock baseline: per-visit RMS profile, visit index, pass index, token
              position bucket, diffusion step where present.
CPU numpy only; deterministic seeds.
"""
from __future__ import annotations

import math

import numpy as np


def per_visit_standardize(H: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, v, d = H.shape
    mu = H.mean(axis=0)                 # (v, d)
    rms = np.sqrt((H ** 2).mean(axis=(0, 2))) + 1e-8   # (v,)
    Xs = (H - mu[None]) / rms[None, :, None]
    return Xs, mu, rms


def topk_svd(X: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Deterministic top-k right singular vectors (randomized subspace iteration for tall inputs,
    exact thin SVD below 400 rows; recipe mirrors BEHOLDER-HIVE-02 audit _fast_top_svd)."""
    Xc = np.asarray(X, dtype=np.float64) - X.mean(axis=0)
    n, d = Xc.shape
    kk = min(k, n, d)
    if min(n, d) <= 400:
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        return Vt[:kk].T.copy()
    r = min(kk + 24, n, d)
    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((d, r))
    Y = Xc @ omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(3):
        Z = Xc.T @ Q
        Qz, _ = np.linalg.qr(Z, mode="reduced")
        Y = Xc @ Qz
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B = Q.T @ Xc
    _, S, Vt = np.linalg.svd(B, full_matrices=False)
    return Vt[:kk].T.copy()


class VisitPCA:
    def __init__(self, k: int = 32) -> None:
        self.k = k

    def fit(self, H_fit: np.ndarray) -> None:
        Xs, mu, rms = per_visit_standardize(H_fit)
        n, v, d = Xs.shape
        self.mu, self.rms = mu, rms
        self.Q = np.zeros((v, d, min(self.k, d)))
        self.sd = np.ones((v, min(self.k, d)))
        for vv in range(v):
            Qv = topk_svd(Xs[:, vv, :], self.k)
            self.Q[vv] = Qv
            sc = Xs[:, vv, :] @ Qv
            self.sd[vv] = sc.std(axis=0) + 1e-8

    def codes(self, H: np.ndarray) -> np.ndarray:
        Xs, _, _ = per_visit_standardize(H)
        # re-standardize with fitted mu/rms
        n, v, d = H.shape
        out = []
        for vv in range(v):
            xs = (H[:, vv, :] - self.mu[vv]) / self.rms[vv]
            z = xs @ self.Q[vv]
            out.append((z / self.sd[vv]))
        return np.stack(out, axis=1)    # (n, v, k)


class BAE64B:
    def __init__(self, k: int = 32) -> None:
        self.k = k

    def fit(self, H_fit: np.ndarray) -> None:
        Xs, mu, rms = per_visit_standardize(H_fit)
        n, v, d = Xs.shape
        self.mu, self.rms = mu, rms
        self.W = np.zeros((v, d, min(self.k, d)))
        self.sd = np.ones((v, min(self.k, d)))
        w_s, w_d = math.sqrt(0.55), math.sqrt(0.45)
        for vv in range(v):
            zv = Xs[:, vv, :]
            dz = (Xs[:, vv + 1, :] - zv) if (vv + 1 < v) else (zv - Xs[:, vv - 1, :])
            stacked = np.vstack([w_s * zv, w_d * dz])
            Wv = topk_svd(stacked, self.k)
            self.W[vv] = Wv
            c = (Xs[:, vv, :] @ Wv)
            self.sd[vv] = c.std(axis=0) + 1e-8

    def codes(self, H: np.ndarray) -> np.ndarray:
        n, v, d = H.shape
        out = []
        for vv in range(v):
            xs = (H[:, vv, :] - self.mu[vv]) / self.rms[vv]
            z = xs @ self.W[vv]
            out.append(z / self.sd[vv])
        return np.stack(out, axis=1)


def procrustes_rot(Z0: np.ndarray, Z1: np.ndarray) -> np.ndarray:
    """Orthogonal rotation R minimizing ||Z1c - Z0c R||_F on centered scores."""
    Z0c = Z0 - Z0.mean(axis=0)
    Z1c = Z1 - Z1.mean(axis=0)
    M = Z0c.T @ Z1c
    U, S, Vt = np.linalg.svd(M)
    R = Vt.T @ U.T
    return R


def bures_map(S0: np.ndarray, S1: np.ndarray) -> np.ndarray:
    """Gaussian OT map A with A S0 A^T = S1 (Bures): A = S0^{-1/2} (S0^{1/2} S1 S0^{1/2})^{1/2} S0^{-1/2}."""
    ev0, Q0 = np.linalg.eigh(S0)
    ev0 = np.clip(ev0, 1e-12, None)
    s0_inv_h = (Q0 * ev0 ** -0.5) @ Q0.T
    s0_h = (Q0 * ev0 ** 0.5) @ Q0.T
    M = s0_h @ S1 @ s0_h
    M = 0.5 * (M + M.T)
    evm, Qm = np.linalg.eigh(M)
    evm = np.clip(evm, 1e-12, None)
    Mh = (Qm * evm ** 0.5) @ Qm.T
    A = s0_inv_h @ Mh @ s0_inv_h
    return A


def polar_rot_contr(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    U, S, Vt = np.linalg.svd(A)
    R = U @ Vt
    C = Vt.T @ np.diag(S) @ Vt
    C = 0.5 * (C + C.T)
    return R, C


class TransportVisits:
    """Bures OT between visit score distributions in a fixed chart; per-play features."""

    def __init__(self, chart_k: int = 32) -> None:
        self.k = chart_k

    def fit(self, H_fit: np.ndarray) -> None:
        Xs, mu, rms = per_visit_standardize(H_fit)
        n, v, d = Xs.shape
        self.mu, self.rms = mu, rms
        kk = min(self.k, d, n - 1)
        self.Qc = topk_svd(Xs.reshape(-1, d), kk)     # shared chart
        Z = np.einsum("nvd,dk->nvk", Xs, self.Qc)
        self.Zsd = Z.std(axis=(0, 1)) + 1e-8
        self.maps: list[np.ndarray] = []
        self.prots: list[np.ndarray] = []
        self.conts: list[np.ndarray] = []
        for vv in range(v - 1):
            S0 = np.cov(Z[:, vv, :].T)
            S1 = np.cov(Z[:, vv + 1, :].T)
            A = bures_map(S0, S1)
            R, C = polar_rot_contr(A)
            Rp = procrustes_rot(Z[:, vv, :], Z[:, vv + 1, :])
            self.maps.append(A)
            self.prots.append(Rp)
            self.conts.append(C)
        self.v = v

    def codes(self, H: np.ndarray) -> np.ndarray:
        n, v, d = H.shape
        feats = []
        for vv in range(v - 1):
            z0 = ((H[:, vv, :] - self.mu[vv]) / self.rms[vv]) @ self.Qc / self.Zsd
            z1 = ((H[:, vv + 1, :] - self.mu[vv + 1]) / self.rms[vv + 1]) @ self.Qc / self.Zsd
            A = self.maps[vv]
            R, C = self.prots[vv], self.conts[vv]
            resid = z1 - z0 @ A.T
            rot_al = np.abs(z0 @ R.T * z1).sum(axis=1) / (np.linalg.norm(z0, axis=1) * np.linalg.norm(z1, axis=1) + 1e-12)
            contr_st = np.einsum("nk,kl,nl->n", z1, C, z1) / (np.linalg.norm(z1, axis=1) ** 2 + 1e-12)
            feats.append(np.stack([np.linalg.norm(resid, axis=1), rot_al, contr_st], axis=1))
        F = np.stack(feats, axis=1)      # (n, v-1, 3)
        n2 = F.shape[0]
        sd = F.std(axis=(0, 1)) + 1e-8
        return F / sd[None, None, :]

    def discontinuities(self) -> dict:
        out = {}
        for i in range(len(self.maps) - 1):
            Ra, Rb = self.prots[i], self.prots[i + 1]
            M = Rb @ Ra.T
            dR = np.linalg.norm(Rb - Ra) / math.sqrt(Ra.shape[0])
            Ca, Cb = self.conts[i], self.conts[i + 1]
            la = np.linalg.eigvalsh(Ca)
            lb = np.linalg.eigvalsh(Cb)
            dC = float(np.abs(np.log(np.clip(lb, 1e-12, None)) - np.log(np.clip(la, 1e-12, None))).max())
            out[f"step{i}->{i+1}"] = {"rot_disp_frob_rel": float(dR), "contr_logratio_max": dC}
        return out
