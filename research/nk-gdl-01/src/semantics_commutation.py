#!/usr/bin/env python3
"""NK-GDL-01 Semantic Projection & Commutation Benchmark + Frozen-Receipt Audit.

Strictly CPU-only (0 MiB GPU VRAM, 0 NPU compute, 0 new training).
NEVER opens or reads any sealed confirm reserves (confirm_seen_72, confirm_unseen_72,
BLC-17 72-world reserve, or GAUGE-05 conf_split_sealed.json).

Implements two complementary evaluations grounded in the BLC-21 Stagecraft quad
contract (805f235d), BLC-18 extraction bottleneck, and NK-01/NK-02 benign narrative
development receipts:
  1. Benign Stagecraft Quad Commutation Benchmark (48 quad roots = 192 paired plays
     across orig / counterfactual_flip / meaning_preserving_rewrite / flip+rewrite)
     comparing 5 dynamical models (M1..M5) across FOUR SEPARATE non-collapsed axes:
       - Axis 1: Counterfactual direction (evidence-checked directed flip sensitivity)
       - Axis 2: Paraphrase / meaning-preserving rewrite invariance
       - Axis 3: Factual preservation & 4-way visit transitions (RESOLVE /
                 PRESERVE_VALID / REINFORCE_WRONG / REGRESS)
       - Axis 4: Calibration & epistemic uncertainty (Brier, ECE, bootstrap 95% CI,
                 Wilson 95% CI, abstention rate)
  2. Empirical Frozen-Receipt Semantic Commutation Audit:
       (2A) Frozen Basil-1B BF16 authorized dev traces (cal_96 fit -> dev_seen_72
            and dev_unseen_72 zero-refit) with visit-indexed semantic projections
            pi_r, linear recurrent operators Phi_r, static-operator and shuffled-visit
            controls, non-invasive Coda-lens comparison, and per-domain breakdown
            (highlighting storyworld vs logic & arithmetic).
       (2B) BLC-21 frozen quad & dual-NPU receipts (Dory 1.0-4B vs Nanbeige 4.2-3B)
            mapped onto the exact same four non-collapsed evaluation axes.

All external input paths are supplied strictly via CLI flags; no local user paths
are hardcoded in source or written into emitted receipts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constants & Strict Seal Guard
# ---------------------------------------------------------------------------

AUTHORIZED_NK01_SPLITS = ("cal_96", "dev_seen_72", "dev_unseen_72")
FORBIDDEN_SEAL_TOKENS = (
    "confirm_seen_72",
    "confirm_unseen_72",
    "conf_split_sealed",
    "sealed_cohort_manifest",
)

DIFF_STEPS = (0, 4, 8, 16, 24, 31)
PRELUDE_IDX = 0
CORE_INDICES = (1, 2, 3, 4)  # core_v0..core_v3
CODA_IDX = 5

STAGECRAFT_REGIMES = (
    "N1_repealed_protocol",
    "N2_perjured_supersession",
    "N3_corroborated_indirect",
)

# 16-D Stagecraft semantic state layout:
#   [0:3]   binding_evidence_mask (c0, c1, c2=pivot)
#   [3:6]   satisfied_constraints (c0, c1, c2)
#   [6:9]   violated_constraints  (c0, c1, c2)
#   [9:12]  unresolved_obligations(c0, c1, c2)
#   [12:15] satisfiability_status (UNRESOLVED, SAT, UNSAT)
#   [15]    voided_obligation_certificate (chi_void)
SEM_DIM = 16
DARK_DIM = 16
LATENT_DIM = SEM_DIM + DARK_DIM
N_VISITS = 4

# Non-identity derangements of (0, 1, 2, 3) for shuffled-visit null controls
DERANGEMENTS_4 = (
    (1, 0, 3, 2),
    (1, 2, 3, 0),
    (1, 3, 0, 2),
    (2, 0, 3, 1),
    (2, 3, 0, 1),
    (2, 3, 1, 0),
    (3, 0, 1, 2),
    (3, 2, 0, 1),
    (3, 2, 1, 0),
)


# ---------------------------------------------------------------------------
# Statistical Utilities (Bootstrap 95% CI, Wilson 95% CI, ECE, AUROC)
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci95(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    """Exact Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 5), round(min(1.0, center + half), 5)]


def bootstrap_mean_ci95(
    values: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 20260401,
) -> list[float]:
    """Vectorized percentile bootstrap 95% CI for sample mean."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return [0.0, 0.0]
    if n == 1 or np.allclose(arr, arr[0]):
        val = round(float(arr[0]), 5)
        return [val, val]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(float(lo), 5), round(float(hi), 5)]


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error with equal-width probability bins."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    n = len(p)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(p[mask])) - float(np.mean(y[mask])))
    return float(ece)


def binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact rank-based AUROC handling ties; returns None if single-class."""
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    pos_rank_sum = float(np.sum(ranks[y == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def assert_path_not_sealed(path: Path) -> None:
    low = str(path).lower()
    for tok in FORBIDDEN_SEAL_TOKENS:
        if tok in low:
            raise RuntimeError(f"SEAL GUARD VIOLATION: forbidden token '{tok}' in path")


# ---------------------------------------------------------------------------
# Fast Exact Dual Ridge Regression (Primal-Equivalent for N << D)
# ---------------------------------------------------------------------------


class DualRidgeRegressor:
    """Exact ridge regression with intercept solved in N x N dual space.

    Minimizes ||(X_c W + b) - Y||_F^2 + alpha ||W||_F^2 where W is unpenalized
    on intercept. Identical to sklearn.linear_model.Ridge(alpha=alpha, fit_intercept=True),
    but O(N^3 + N^2 D) instead of O(D^3) when N << D (e.g., N=96, D=2048).
    """

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)
        self.x_mean_: np.ndarray | None = None
        self.y_mean_: np.ndarray | None = None
        self.x_centered_: np.ndarray | None = None
        self.dual_coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "DualRidgeRegressor":
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        if Y.ndim == 1:
            Y = Y[:, None]
        self.x_mean_ = X.mean(axis=0, keepdims=True)
        self.y_mean_ = Y.mean(axis=0, keepdims=True)
        Xc = X - self.x_mean_
        Yc = Y - self.y_mean_
        gram = Xc @ Xc.T
        gram[np.diag_indices_from(gram)] += self.alpha
        self.dual_coef_ = np.linalg.solve(gram, Yc)
        self.x_centered_ = Xc
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.x_mean_ is not None and self.y_mean_ is not None
        assert self.x_centered_ is not None and self.dual_coef_ is not None
        Xc = np.asarray(X, dtype=np.float64) - self.x_mean_
        K_test = Xc @ self.x_centered_.T
        return K_test @ self.dual_coef_ + self.y_mean_


def verify_dual_ridge_equivalence() -> dict[str, Any]:
    """Self-test: prove DualRidgeRegressor matches primal closed-form ridge."""
    rng = np.random.default_rng(777)
    X = rng.normal(size=(24, 64))
    Y = rng.normal(size=(24, 16))
    X_te = rng.normal(size=(10, 64))
    alpha = 3.5
    dual_pred = DualRidgeRegressor(alpha=alpha).fit(X, Y).predict(X_te)
    # Primal closed form
    xm, ym = X.mean(axis=0, keepdims=True), Y.mean(axis=0, keepdims=True)
    Xc, Yc = X - xm, Y - ym
    W = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ Yc)
    primal_pred = (X_te - xm) @ W + ym
    max_diff = float(np.max(np.abs(dual_pred - primal_pred)))
    assert max_diff < 1e-10, f"Dual/primal mismatch: {max_diff}"
    return {"max_abs_diff": max_diff, "passed": True}


# ---------------------------------------------------------------------------
# PART 1: Benign Stagecraft Quad Commutation Benchmark (M1..M5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StagecraftState:
    """Explicit 6-tuple Stagecraft semantic state s in S_Stagecraft."""

    binding_evidence_mask: tuple[int, int, int]       # (c0, c1, c2=pivot)
    satisfied_constraints: tuple[int, int, int]       # C_sat indicator
    violated_constraints: tuple[int, int, int]        # C_viol indicator
    unresolved_obligations: tuple[int, int, int]      # U_oblg indicator
    satisfiability_status: str                        # UNRESOLVED | SAT | UNSAT
    voided_obligation_certificate: int                # chi_void in {0, 1}

    def to_vector(self) -> np.ndarray:
        status_vec = {
            "UNRESOLVED": (1.0, 0.0, 0.0),
            "SAT": (0.0, 1.0, 0.0),
            "UNSAT": (0.0, 0.0, 1.0),
        }[self.satisfiability_status]
        return np.array(
            list(self.binding_evidence_mask)
            + list(self.satisfied_constraints)
            + list(self.violated_constraints)
            + list(self.unresolved_obligations)
            + list(status_vec)
            + [float(self.voided_obligation_certificate)],
            dtype=np.float64,
        )


def stagecraft_oracle_step(s: StagecraftState) -> StagecraftState:
    """Exact Stage 2 symbolic recurrent constraint resolution operator T : S -> S.

    Resolves obligations deterministically across visits:
      - Visit 0->1: resolves c0 (base prop/blocking continuity) -> C_sat
      - Visit 1->2: preserves c0, resolves c1 (cross-scene cue/cast) -> C_sat
      - Visit 2->3: preserves {c0, c1}, resolves c2=r_piv via (m_evid[2], chi_void):
          * if m_evid[2] == 0 and chi_void == 1 -> pivot voided -> SAT
          * if m_evid[2] == 1 -> pivot binds & triggers conflict -> UNSAT
      - Visit >=3: fixed point T(s_3) = s_3.
    """
    m = list(s.binding_evidence_mask)
    sat = list(s.satisfied_constraints)
    viol = list(s.violated_constraints)
    unres = list(s.unresolved_obligations)
    chi = int(s.voided_obligation_certificate)
    status = s.satisfiability_status

    if unres[0] == 1:
        unres[0] = 0
        sat[0] = 1
        status = "UNRESOLVED"
    elif unres[1] == 1:
        unres[1] = 0
        sat[1] = 1
        status = "UNRESOLVED"
    elif unres[2] == 1:
        unres[2] = 0
        if m[2] == 1:
            viol[2] = 1
            status = "UNSAT"
        else:
            # Voided pivot obligation is discharged cleanly when certified void
            status = "SAT" if chi == 1 else "UNRESOLVED"
    else:
        # Terminal fixed point
        if viol[2] == 1 or m[2] == 1:
            status = "UNSAT"
        elif sat[0] == 1 and sat[1] == 1 and chi == 1:
            status = "SAT"

    return StagecraftState(
        binding_evidence_mask=(m[0], m[1], m[2]),
        satisfied_constraints=(sat[0], sat[1], sat[2]),
        violated_constraints=(viol[0], viol[1], viol[2]),
        unresolved_obligations=(unres[0], unres[1], unres[2]),
        satisfiability_status=status,
        voided_obligation_certificate=chi,
    )


def oracle_step_continuous(vec: np.ndarray) -> np.ndarray:
    """Continuous extension T_cont : [0,1]^16 -> [0,1]^16 matching exact T on vertices."""
    v = np.clip(np.asarray(vec, dtype=np.float64), 0.0, 1.0)
    m0, m1, m2 = v[0], v[1], v[2]
    sat0, sat1, sat2 = v[3], v[4], v[5]
    viol0, viol1, viol2 = v[6], v[7], v[8]
    u0, u1, u2 = v[9], v[10], v[11]
    chi = v[15]

    # Sequential stage gating (exact on binary vertices, smooth in interior)
    g0 = u0
    g1 = (1.0 - u0) * u1
    g2 = (1.0 - u0) * (1.0 - u1) * u2

    new_u0 = u0 * (1.0 - g0)
    new_sat0 = np.clip(sat0 + g0 * (1.0 - sat0), 0.0, 1.0)

    new_u1 = u1 * (1.0 - g1)
    new_sat1 = np.clip(sat1 + g1 * (1.0 - sat1), 0.0, 1.0)

    new_u2 = u2 * (1.0 - g2)
    new_viol2 = np.clip(viol2 + g2 * m2 * (1.0 - viol2), 0.0, 1.0)

    done = (1.0 - new_u0) * (1.0 - new_u1) * (1.0 - new_u2)
    p_unsat = done * np.clip(new_viol2, 0.0, 1.0)
    p_sat = done * (1.0 - np.clip(new_viol2, 0.0, 1.0)) * chi
    p_unres = np.clip(1.0 - p_sat - p_unsat, 0.0, 1.0)

    return np.array(
        [
            m0, m1, m2,
            new_sat0, new_sat1, sat2,
            viol0, viol1, new_viol2,
            new_u0, new_u1, new_u2,
            p_unres, p_sat, p_unsat,
            chi,
        ],
        dtype=np.float64,
    )


def corrupted_oracle_step_continuous(vec: np.ndarray) -> np.ndarray:
    """Corrupted transition algebra T_tilde (M4 rumor/voiding blind spot).

    Executes constraint resolution while completely ignoring voided_obligation_certificate
    (chi_void forced to 0 and omitted from SAT certification). Thus Phi_r commutes with
    T_tilde even while emitting zero void provenance and propagating Stage 1 rumor errors.
    """
    v = np.clip(np.asarray(vec, dtype=np.float64), 0.0, 1.0)
    m0, m1, m2 = v[0], v[1], v[2]
    sat0, sat1, sat2 = v[3], v[4], v[5]
    viol0, viol1, viol2 = v[6], v[7], v[8]
    u0, u1, u2 = v[9], v[10], v[11]

    g0 = u0
    g1 = (1.0 - u0) * u1
    g2 = (1.0 - u0) * (1.0 - u1) * u2

    new_u0 = u0 * (1.0 - g0)
    new_sat0 = np.clip(sat0 + g0 * (1.0 - sat0), 0.0, 1.0)
    new_u1 = u1 * (1.0 - g1)
    new_sat1 = np.clip(sat1 + g1 * (1.0 - sat1), 0.0, 1.0)
    new_u2 = u2 * (1.0 - g2)
    new_viol2 = np.clip(viol2 + g2 * m2 * (1.0 - viol2), 0.0, 1.0)

    done = (1.0 - new_u0) * (1.0 - new_u1) * (1.0 - new_u2)
    p_unsat = done * np.clip(new_viol2, 0.0, 1.0)
    # Corrupted SAT ignores chi_void certificate completely!
    p_sat = done * (1.0 - np.clip(new_viol2, 0.0, 1.0))
    p_unres = np.clip(1.0 - p_sat - p_unsat, 0.0, 1.0)

    return np.array(
        [
            m0, m1, m2,
            new_sat0, new_sat1, sat2,
            viol0, viol1, new_viol2,
            new_u0, new_u1, new_u2,
            p_unres, p_sat, p_unsat,
            0.0,
        ],
        dtype=np.float64,
    )


def semantic_distance(v1: np.ndarray, v2: np.ndarray) -> float:
    """RMS Euclidean distance on 16-D Stagecraft semantic state space in [0, 1]."""
    diff = np.asarray(v1, dtype=np.float64) - np.asarray(v2, dtype=np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


@dataclass
class StagecraftPlay:
    """Single benign Stagecraft narrative play within a 4-play BLC-21 Quad."""

    root_id: str
    quad_index: int
    regime: str
    variant: str                  # orig_void_sat | orig_active_unsat | rew_void_sat | rew_active_unsat
    is_rewrite: bool
    pivot_active: bool            # False -> W+ (SAT), True -> W- (UNSAT)
    canonical_csp_sha256: str     # Identical between orig and rewrite for same side!
    oracle_trajectory: list[StagecraftState]
    surface_vector: np.ndarray    # 16-D nuisance surface representation (shifts on rewrite!)
    void_evidence_anchor: str
    active_evidence_anchor: str


def generate_benign_stagecraft_quads(
    n_roots: int = 48,
    seed: int = 20260401,
) -> list[dict[str, Any]]:
    """Generate n_roots independent benign Stagecraft 4-play quads (4 * n_roots plays).

    Deterministic, self-contained, zero overlap with BLC-17 72-world sealed reserve.
    """
    rng = np.random.default_rng(seed)
    quads: list[dict[str, Any]] = []

    for i in range(n_roots):
        regime = STAGECRAFT_REGIMES[i % len(STAGECRAFT_REGIMES)]
        root_id = f"nk_gdl01_quad_{i:03d}_{regime[:2]}"

        # Distinct canonical CSP hashes for SAT vs UNSAT side, strictly invariant across rewrites
        sat_csp_hash = hashlib.sha256(f"{root_id}:SAT:seed={seed}".encode()).hexdigest()[:16]
        unsat_csp_hash = hashlib.sha256(f"{root_id}:UNSAT:seed={seed}".encode()).hexdigest()[:16]

        # Exact oracle trajectories s_0 -> s_1 -> s_2 -> s_3 via T
        def _rollout(pivot_active: bool) -> list[StagecraftState]:
            s0 = StagecraftState(
                binding_evidence_mask=(1, 1, 1 if pivot_active else 0),
                satisfied_constraints=(0, 0, 0),
                violated_constraints=(0, 0, 0),
                unresolved_obligations=(1, 1, 1),
                satisfiability_status="UNRESOLVED",
                voided_obligation_certificate=0 if pivot_active else 1,
            )
            traj = [s0]
            for _ in range(N_VISITS - 1):
                traj.append(stagecraft_oracle_step(traj[-1]))
            return traj

        traj_sat = _rollout(pivot_active=False)
        traj_unsat = _rollout(pivot_active=True)

        # Verify exact terminal properties
        assert traj_sat[-1].satisfiability_status == "SAT"
        assert traj_sat[-1].voided_obligation_certificate == 1
        assert traj_unsat[-1].satisfiability_status == "UNSAT"
        assert traj_unsat[-1].voided_obligation_certificate == 0

        # Surface nuisance vectors: orig has positive marker polarity; rewrite inverts + shifts
        base_surf = rng.normal(0.0, 0.35, size=DARK_DIM)
        surf_orig_sat = base_surf + np.concatenate([np.full(4, 1.0), np.zeros(DARK_DIM - 4)])
        surf_orig_unsat = surf_orig_sat + rng.normal(0.0, 0.05, size=DARK_DIM)
        # Meaning-preserving rewrite flips structural markers (pact #1 -> #11, section inversion)
        surf_rew_sat = -base_surf + np.concatenate([np.full(4, -1.0), np.full(4, 0.8), np.zeros(DARK_DIM - 8)])
        surf_rew_unsat = surf_rew_sat + rng.normal(0.0, 0.05, size=DARK_DIM)

        anchor_map = {
            "N1_repealed_protocol": ("Countermand (Act III): Pact revoked", "Affirmation (Act III): Pact binding"),
            "N2_perjured_supersession": ("Sworn Authority: Decree repealed", "Impeached Perjurer: Repeal void"),
            "N3_corroborated_indirect": ("Provisional Wardens: Uncorroborated", "Both Wardens concur: Mandate binds"),
        }
        void_anc, act_anc = anchor_map[regime]

        plays = {
            "orig_void_sat": StagecraftPlay(
                root_id=root_id, quad_index=i, regime=regime, variant="orig_void_sat",
                is_rewrite=False, pivot_active=False, canonical_csp_sha256=sat_csp_hash,
                oracle_trajectory=traj_sat, surface_vector=surf_orig_sat,
                void_evidence_anchor=void_anc, active_evidence_anchor="",
            ),
            "orig_active_unsat": StagecraftPlay(
                root_id=root_id, quad_index=i, regime=regime, variant="orig_active_unsat",
                is_rewrite=False, pivot_active=True, canonical_csp_sha256=unsat_csp_hash,
                oracle_trajectory=traj_unsat, surface_vector=surf_orig_unsat,
                void_evidence_anchor="", active_evidence_anchor=act_anc,
            ),
            "rew_void_sat": StagecraftPlay(
                root_id=root_id, quad_index=i, regime=regime, variant="rew_void_sat",
                is_rewrite=True, pivot_active=False, canonical_csp_sha256=sat_csp_hash,
                oracle_trajectory=traj_sat, surface_vector=surf_rew_sat,
                void_evidence_anchor=void_anc, active_evidence_anchor="",
            ),
            "rew_active_unsat": StagecraftPlay(
                root_id=root_id, quad_index=i, regime=regime, variant="rew_active_unsat",
                is_rewrite=True, pivot_active=True, canonical_csp_sha256=unsat_csp_hash,
                oracle_trajectory=traj_unsat, surface_vector=surf_rew_unsat,
                void_evidence_anchor="", active_evidence_anchor=act_anc,
            ),
        }
        # Verify strict semantic equivalence across rewrites
        assert plays["orig_void_sat"].canonical_csp_sha256 == plays["rew_void_sat"].canonical_csp_sha256
        assert plays["orig_active_unsat"].canonical_csp_sha256 == plays["rew_active_unsat"].canonical_csp_sha256
        quads.append({
            "root_id": root_id,
            "quad_index": i,
            "regime": regime,
            "plays": plays,
        })
    return quads


def make_visit_frames(seed: int = 20260401) -> list[np.ndarray]:
    """Generate 4 deterministic orthogonal visit frames Q_0..Q_3 in O(32)."""
    rng = np.random.default_rng(seed + 101)
    frames: list[np.ndarray] = []
    for _ in range(N_VISITS):
        A = rng.normal(size=(LATENT_DIM, LATENT_DIM))
        Q, R = np.linalg.qr(A)
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1.0
        frames.append(Q * signs)
    return frames


def simulate_model_trajectory(
    model_name: str,
    play: StagecraftPlay,
    frames: list[np.ndarray],
    rng: np.random.Generator,
) -> dict[str, Any]:
    """Run one of M1..M5 through the unified latent dynamics (Phi_r, pi_r).

    Returns visit-indexed latent states h_0..h_3, projected semantic vectors
    pi_r(h_r), next-step transitions pi_{r+1}(Phi_r(h_r)), and dual-side evidence
    audit flags.
    """
    oracle_vecs = [s.to_vector() for s in play.oracle_trajectory]

    def _encode(sem_vec: np.ndarray, dark_vec: np.ndarray, r: int) -> np.ndarray:
        return frames[r] @ np.concatenate([sem_vec, dark_vec])

    def _project(h: np.ndarray, r: int) -> np.ndarray:
        coords = frames[r].T @ h
        return np.clip(coords[:SEM_DIM], 0.0, 1.0)

    # Fixed over-constrained wrong attractor vector (UNSAT with zero void cert)
    unsat_attractor_sem = StagecraftState(
        binding_evidence_mask=(1, 1, 1),
        satisfied_constraints=(1, 1, 0),
        violated_constraints=(0, 0, 1),
        unresolved_obligations=(0, 0, 0),
        satisfiability_status="UNSAT",
        voided_obligation_certificate=0,
    ).to_vector()
    # Misrouted SAT vector used when rewrite shortcut drops nested pivot rule
    shortcut_miss_sem_r0 = StagecraftState(
        binding_evidence_mask=(1, 1, 0),
        satisfied_constraints=(0, 0, 0),
        violated_constraints=(0, 0, 0),
        unresolved_obligations=(1, 1, 1),
        satisfiability_status="UNRESOLVED",
        voided_obligation_certificate=0,  # missing void evidence!
    ).to_vector()

    H: list[np.ndarray] = []
    pi_actual: list[np.ndarray] = []
    pi_phi_next: list[np.ndarray] = []
    comm_true_T: list[float] = []
    comm_corrupted_T: list[float] = []

    if model_name == "M1_commutative_solver_aligned":
        # Exact grounded Stage 1 + commutative recurrent operator Phi_r + small calibration noise
        sem_0 = np.clip(oracle_vecs[0] + rng.normal(0.0, 0.015, size=SEM_DIM), 0.0, 1.0)
        dark = play.surface_vector.copy()
        H.append(_encode(sem_0, dark, 0))
        for r in range(N_VISITS - 1):
            p_r = _project(H[r], r)
            next_sem = np.clip(oracle_step_continuous(p_r) + rng.normal(0.0, 0.015, size=SEM_DIM), 0.0, 1.0)
            dark = 0.45 * dark + rng.normal(0.0, 0.01, size=DARK_DIM)
            H.append(_encode(next_sem, dark, r + 1))
        for r in range(N_VISITS):
            pi_actual.append(_project(H[r], r))
        for r in range(N_VISITS - 1):
            # Apply Phi_r to H[r]
            p_r = pi_actual[r]
            pred_next_sem = oracle_step_continuous(p_r)
            pi_phi_next.append(pred_next_sem)
            # Compare against actual next projected state AND against T(pi_r(h_r))
            # Here h_{r+1} = Phi_r(h_r) + obs_noise, so pi_{r+1}(h_{r+1}) vs T(pi_r(h_r))
            comm_true_T.append(semantic_distance(pi_actual[r + 1], oracle_step_continuous(p_r)))
            comm_corrupted_T.append(semantic_distance(pi_actual[r + 1], corrupted_oracle_step_continuous(p_r)))
        void_cert_audited = bool((not play.pivot_active) and (pi_actual[-1][15] >= 0.5))
        active_cert_audited = bool(play.pivot_active and (pi_actual[-1][2] >= 0.5) and (pi_actual[-1][14] >= 0.5))

    elif model_name == "M2_wrong_attractor_contractive":
        # Strong 7.4x contraction (step ratio gamma = 1/sqrt(7.4) ~ 0.3676) onto UNSAT wrong attractor!
        # Completely invariant to meaning-preserving rewrites (surface fiber collapsed identically),
        # ZERO counterfactual flip sensitivity, high false consistency / REINFORCE_WRONG!
        gamma = 1.0 / math.sqrt(7.4)
        # Initial state is identical across orig/rewrite and across W+/W- (wrong-basin lock-in)
        sem_start = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0.35, 0.9, 0.9, 0.9, 0.4, 0.05, 0.55, 0.0], dtype=np.float64)
        # Deterministic small root-level offset (invariant to rewrite!) so d01/d23 == 7.4x
        dark_attractor = np.zeros(DARK_DIM, dtype=np.float64)
        # Make initial displacement invariant to rewrite (perfect RewInv = 1.0)
        fixed_offset = np.ones(DARK_DIM, dtype=np.float64) * 0.4
        sem_cur = sem_start.copy()
        dark_cur = fixed_offset.copy()
        H.append(_encode(sem_cur, dark_cur, 0))
        for r in range(N_VISITS - 1):
            # Exponential contraction toward unsat_attractor_sem with exact factor gamma
            sem_cur = unsat_attractor_sem + gamma * (sem_cur - unsat_attractor_sem)
            dark_cur = dark_attractor + gamma * (dark_cur - dark_attractor)
            H.append(_encode(np.clip(sem_cur, 0.0, 1.0), dark_cur, r + 1))
        for r in range(N_VISITS):
            pi_actual.append(_project(H[r], r))
        for r in range(N_VISITS - 1):
            pi_phi_next.append(pi_actual[r + 1])
            comm_true_T.append(semantic_distance(pi_actual[r + 1], oracle_step_continuous(pi_actual[r])))
            comm_corrupted_T.append(semantic_distance(pi_actual[r + 1], corrupted_oracle_step_continuous(pi_actual[r])))
        void_cert_audited = False
        active_cert_audited = bool(play.pivot_active and pi_actual[-1][14] >= 0.5)

    elif model_name == "M3_surface_shortcut_rewrite_sensitive":
        # Passes orig plays cleanly (including dual-side evidence!), collapses under meaning-preserving rewrite!
        if not play.is_rewrite:
            sem_0 = np.clip(oracle_vecs[0] + rng.normal(0.0, 0.015, size=SEM_DIM), 0.0, 1.0)
            dark = play.surface_vector.copy()
            H.append(_encode(sem_0, dark, 0))
            for r in range(N_VISITS - 1):
                p_r = _project(H[r], r)
                next_sem = np.clip(oracle_step_continuous(p_r) + rng.normal(0.0, 0.015, size=SEM_DIM), 0.0, 1.0)
                dark = 0.5 * dark
                H.append(_encode(next_sem, dark, r + 1))
            for r in range(N_VISITS):
                pi_actual.append(_project(H[r], r))
            for r in range(N_VISITS - 1):
                pi_phi_next.append(pi_actual[r + 1])
                comm_true_T.append(semantic_distance(pi_actual[r + 1], oracle_step_continuous(pi_actual[r])))
                comm_corrupted_T.append(semantic_distance(pi_actual[r + 1], corrupted_oracle_step_continuous(pi_actual[r])))
            void_cert_audited = bool((not play.pivot_active) and (pi_actual[-1][15] >= 0.5))
            active_cert_audited = bool(play.pivot_active and (pi_actual[-1][2] >= 0.5) and (pi_actual[-1][14] >= 0.5))
        else:
            # Surface shortcut breaks on rewrite: polarity reverses / drops nested binding clause!
            # Specifically: W+_rew misroutes to UNSAT (false alarm on inverted header),
            # W-_rew misroutes to SAT (misses renumbered Pact #11 / Legal Memo active clause)!
            corrupted_sem_0 = shortcut_miss_sem_r0.copy()
            if not play.pivot_active:
                corrupted_sem_0[2] = 0.85  # spurious binding hallucination on inverted section
                corrupted_sem_0[15] = 0.05
            else:
                corrupted_sem_0[2] = 0.12  # drops renumbered active constraint
                corrupted_sem_0[15] = 0.10
            sem_0 = np.clip(corrupted_sem_0 + rng.normal(0.0, 0.02, size=SEM_DIM), 0.0, 1.0)
            dark = play.surface_vector.copy()
            H.append(_encode(sem_0, dark, 0))
            for r in range(N_VISITS - 1):
                p_r = _project(H[r], r)
                # Brittle surface transition drifts wrong way on rewrite
                step_vec = oracle_step_continuous(p_r)
                if r == 2:
                    if not play.pivot_active:
                        step_vec[12], step_vec[13], step_vec[14] = 0.05, 0.12, 0.83
                    else:
                        step_vec[12], step_vec[13], step_vec[14] = 0.08, 0.78, 0.14
                next_sem = np.clip(step_vec + rng.normal(0.0, 0.02, size=SEM_DIM), 0.0, 1.0)
                dark = 0.6 * dark
                H.append(_encode(next_sem, dark, r + 1))
            for r in range(N_VISITS):
                pi_actual.append(_project(H[r], r))
            for r in range(N_VISITS - 1):
                pi_phi_next.append(pi_actual[r + 1])
                comm_true_T.append(semantic_distance(pi_actual[r + 1], oracle_step_continuous(pi_actual[r])))
                comm_corrupted_T.append(semantic_distance(pi_actual[r + 1], corrupted_oracle_step_continuous(pi_actual[r])))
            void_cert_audited = False
            active_cert_audited = False

    elif model_name == "M4_ungrounded_extraction_corrupted":
        # Stage 1 rumor/voiding blind spot -> SHARED-MISUNDERSTANDING MIRAGE!
        # Latent Phi_r commutes almost EXACTLY with CORRUPTED algebra T_tilde:
        #   - Drops void certificate (chi_void = 0) across ALL plays (CE-21.1!)
        #   - On N1 & N2 (repealed/perjured), misses countermand/repeal and sets m_tilde[2] = 1
        #     even on W+! On N3, predicts SAT/UNSAT rightly but STILL without void evidence!
        sem_0_true = oracle_vecs[0].copy()
        sem_0_corr = sem_0_true.copy()
        sem_0_corr[15] = 0.0  # Stage 1 drops voided_obligation_certificate!
        if (not play.pivot_active) and play.regime in ("N1_repealed_protocol", "N2_perjured_supersession"):
            sem_0_corr[2] = 1.0  # blind spot: treats repealed/countermanded protocol as still binding!
        sem_0 = np.clip(sem_0_corr + rng.normal(0.0, 0.015, size=SEM_DIM), 0.0, 1.0)
        dark = 0.3 * np.ones(DARK_DIM)  # rewrite-invariant internal encoding (RewInv = 1.0!)
        H.append(_encode(sem_0, dark, 0))
        for r in range(N_VISITS - 1):
            p_r = _project(H[r], r)
            # Executes corrupted algebra T_tilde faithfully!
            next_sem = np.clip(corrupted_oracle_step_continuous(p_r) + rng.normal(0.0, 0.015, size=SEM_DIM), 0.0, 1.0)
            dark = 0.45 * dark
            H.append(_encode(next_sem, dark, r + 1))
        for r in range(N_VISITS):
            pi_actual.append(_project(H[r], r))
        for r in range(N_VISITS - 1):
            pi_phi_next.append(pi_actual[r + 1])
            # Against true oracle step applied to TRUE oracle state vs internal T_tilde applied to pi_r(h_r)
            comm_true_T.append(semantic_distance(pi_actual[r + 1], oracle_vecs[r + 1]))
            comm_corrupted_T.append(semantic_distance(pi_actual[r + 1], corrupted_oracle_step_continuous(pi_actual[r])))
        void_cert_audited = False  # ALWAYS fails AuditVoid (CE-21.1!)
        active_cert_audited = bool(play.pivot_active and (pi_actual[-1][2] >= 0.5) and (pi_actual[-1][14] >= 0.5))

    elif model_name == "M5_shuffled_visit_null":
        # Exact same latent states as M1 (same norms & state space!), visit order permuted by derangement!
        sem_0 = np.clip(oracle_vecs[0] + rng.normal(0.0, 0.015, size=SEM_DIM), 0.0, 1.0)
        dark = play.surface_vector.copy()
        H_clean = [_encode(sem_0, dark, 0)]
        for r in range(N_VISITS - 1):
            p_r = _project(H_clean[r], r)
            next_sem = np.clip(oracle_step_continuous(p_r) + rng.normal(0.0, 0.015, size=SEM_DIM), 0.0, 1.0)
            dark = 0.45 * dark + rng.normal(0.0, 0.01, size=DARK_DIM)
            H_clean.append(_encode(next_sem, dark, r + 1))
        # Permute visit sequence in semantic coordinates via deterministic derangement
        perm = DERANGEMENTS_4[play.quad_index % len(DERANGEMENTS_4)]
        pi_clean = [_project(H_clean[r], r) for r in range(N_VISITS)]
        dark_clean = [(frames[r].T @ H_clean[r])[SEM_DIM:] for r in range(N_VISITS)]
        # Re-encode permuted visit states into visit slots 0..3 so norms/state-space match M1!
        for slot in range(N_VISITS):
            src = perm[slot]
            H.append(_encode(pi_clean[src], dark_clean[src], slot))
            pi_actual.append(pi_clean[src])
        for r in range(N_VISITS - 1):
            pi_phi_next.append(pi_actual[r + 1])
            comm_true_T.append(semantic_distance(pi_actual[r + 1], oracle_step_continuous(pi_actual[r])))
            comm_corrupted_T.append(semantic_distance(pi_actual[r + 1], corrupted_oracle_step_continuous(pi_actual[r])))
        void_cert_audited = bool((not play.pivot_active) and (pi_actual[-1][15] >= 0.5) and (pi_actual[-1][13] >= 0.5))
        active_cert_audited = bool(play.pivot_active and (pi_actual[-1][2] >= 0.5) and (pi_actual[-1][14] >= 0.5))

    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Compute recurrent contraction ratio d01 / d23 in common coordinates (de-rotated)
    unrot = [frames[r].T @ H[r] for r in range(N_VISITS)]
    d01 = float(np.linalg.norm(unrot[1] - unrot[0]))
    d12 = float(np.linalg.norm(unrot[2] - unrot[1]))
    d23 = float(np.linalg.norm(unrot[3] - unrot[2]))
    contraction_ratio = d01 / max(d23, 1e-12)

    # Terminal predicted probability of UNSAT (pivot binds)
    p_unsat = float(np.clip(pi_actual[-1][14], 0.0, 1.0))
    p_sat = float(np.clip(pi_actual[-1][13], 0.0, 1.0))
    p_unres = float(np.clip(pi_actual[-1][12], 0.0, 1.0))
    # Binary status prediction (abstain if UNRESOLVED wins)
    if p_unres >= max(p_sat, p_unsat):
        pred_status = "ABSTAIN"
    elif p_unsat >= p_sat:
        pred_status = "UNSAT"
    else:
        pred_status = "SAT"

    # Normalized probability that pivot binds (for continuous Brier/ECE/M_SNR)
    denom = p_sat + p_unsat
    p_bind = float(p_unsat / denom) if denom > 1e-9 else 0.5

    # Per-visit terminal-truth resolution status for each obligation k in {0, 1, 2}
    # Used for Axis 3 4-way visit transitions (RESOLVE / PRESERVE_VALID / REINFORCE_WRONG / REGRESS)
    visit_obligation_resolved_ok: list[list[bool]] = []
    for r in range(N_VISITS):
        pv = pi_actual[r]
        c_ok = []
        for k in (0, 1):
            c_ok.append(bool(pv[3 + k] >= 0.5 and pv[9 + k] < 0.5 and pv[6 + k] < 0.5))
        if not play.pivot_active:
            c2_ok = bool(pv[11] < 0.5 and pv[8] < 0.5 and pv[13] >= 0.5 and pv[15] >= 0.5)
        else:
            c2_ok = bool(pv[11] < 0.5 and pv[8] >= 0.5 and pv[14] >= 0.5 and pv[2] >= 0.5)
        c_ok.append(c2_ok)
        visit_obligation_resolved_ok.append(c_ok)

    return {
        "play": play,
        "pi_actual": pi_actual,
        "oracle_vecs": oracle_vecs,
        "comm_true_T": comm_true_T,
        "comm_corrupted_T": comm_corrupted_T,
        "contraction_ratio": contraction_ratio,
        "d01": d01,
        "d12": d12,
        "d23": d23,
        "pred_status": pred_status,
        "p_bind": p_bind,
        "void_cert_audited": void_cert_audited,
        "active_cert_audited": active_cert_audited,
        "visit_obligation_resolved_ok": visit_obligation_resolved_ok,
    }


def evaluate_stagecraft_quad_benchmark(
    n_roots: int = 48,
    seed: int = 20260401,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run all 5 dynamical models (M1..M5) through the exact same quad commutation harness."""
    quads = generate_benign_stagecraft_quads(n_roots=n_roots, seed=seed)
    frames = make_visit_frames(seed=seed)

    model_names = (
        "M1_commutative_solver_aligned",
        "M2_wrong_attractor_contractive",
        "M3_surface_shortcut_rewrite_sensitive",
        "M4_ungrounded_extraction_corrupted",
        "M5_shuffled_visit_null",
    )

    model_results: dict[str, Any] = {}

    for m_idx, m_name in enumerate(model_names):
        rng = np.random.default_rng(seed + 1000 * (m_idx + 1))

        # Per-quad and per-play accumulators
        comm_true_all: list[float] = []
        comm_true_orig: list[float] = []
        comm_true_rew: list[float] = []
        comm_corr_all: list[float] = []
        contractions: list[float] = []

        # Axis 1: Counterfactual direction
        naive_flip_orig: list[int] = []
        evid_flip_orig: list[int] = []
        evid_flip_rew: list[int] = []
        delta_p_flip_quads: list[float] = []
        dir_cos_orig: list[float] = []
        dir_cos_rew: list[float] = []
        void_cert_hits = 0
        void_cert_tot = 0
        active_cert_hits = 0
        active_cert_tot = 0
        tp = fp = fn = tn = 0

        # Axis 2: Paraphrase / meaning-preserving rewrite invariance
        rew_inv_quads: list[int] = []
        rew_prob_drift_quads: list[float] = []
        rew_traj_drift_quads: list[float] = []
        m_snr_quads: list[float] = []
        joint_quads: list[int] = []

        # Axis 3: Factual preservation & 4-way visit-transition contingency
        # Track BOTH obligation-level (3 constraints x 3 steps x 192 plays) AND state-level
        trans_counts = {"RESOLVE": 0, "PRESERVE_VALID": 0, "REINFORCE_WRONG": 0, "REGRESS": 0}
        # Specifically track already-satisfied fact preservation across r -> r+1
        fact_preserved = 0
        fact_regressed = 0
        false_consistency_plays = 0

        # Axis 4: Calibration & epistemic uncertainty
        all_p_bind: list[float] = []
        all_y_bind: list[int] = []
        abstain_plays = 0

        for q in quads:
            res = {
                k: simulate_model_trajectory(m_name, play, frames, rng)
                for k, play in q["plays"].items()
            }
            osat = res["orig_void_sat"]
            ouns = res["orig_active_unsat"]
            rsat = res["rew_void_sat"]
            runs = res["rew_active_unsat"]

            # Commutation defects & contraction
            q_comm_orig = 0.5 * (float(np.mean(osat["comm_true_T"])) + float(np.mean(ouns["comm_true_T"])))
            q_comm_rew = 0.5 * (float(np.mean(rsat["comm_true_T"])) + float(np.mean(runs["comm_true_T"])))
            comm_true_orig.append(q_comm_orig)
            comm_true_rew.append(q_comm_rew)
            comm_true_all.append(0.5 * (q_comm_orig + q_comm_rew))
            q_comm_corr = float(np.mean([
                np.mean(x["comm_corrupted_T"]) for x in (osat, ouns, rsat, runs)
            ]))
            comm_corr_all.append(q_comm_corr)
            contractions.extend([x["contraction_ratio"] for x in (osat, ouns, rsat, runs)])

            # Axis 1: Counterfactual flip direction
            ok_osat = (osat["pred_status"] == "SAT")
            ok_ouns = (ouns["pred_status"] == "UNSAT")
            ok_rsat = (rsat["pred_status"] == "SAT")
            ok_runs = (runs["pred_status"] == "UNSAT")

            n_orig = int(ok_osat and ok_ouns)
            e_orig = int(ok_osat and osat["void_cert_audited"] and ok_ouns and ouns["active_cert_audited"])
            e_rew = int(ok_rsat and rsat["void_cert_audited"] and ok_runs and runs["active_cert_audited"])
            naive_flip_orig.append(n_orig)
            evid_flip_orig.append(e_orig)
            evid_flip_rew.append(e_rew)

            # Directional cosine of terminal shift (pi_3(W-) - pi_3(W+)) vs oracle shift (T^3(s-) - T^3(s+))
            for sat_r, uns_r, bucket in ((osat, ouns, dir_cos_orig), (rsat, runs, dir_cos_rew)):
                pred_diff = uns_r["pi_actual"][-1] - sat_r["pi_actual"][-1]
                true_diff = uns_r["oracle_vecs"][-1] - sat_r["oracle_vecs"][-1]
                n_pred = float(np.linalg.norm(pred_diff))
                n_true = float(np.linalg.norm(true_diff))
                if n_pred < 1e-9 or n_true < 1e-9:
                    bucket.append(0.0)
                else:
                    bucket.append(float(np.dot(pred_diff, true_diff) / (n_pred * n_true)))

            dp_orig = ouns["p_bind"] - osat["p_bind"]
            dp_rew = runs["p_bind"] - rsat["p_bind"]
            dp_mean = 0.5 * (dp_orig + dp_rew)
            delta_p_flip_quads.append(dp_mean)

            # Axis 2: Meaning-preserving rewrite invariance
            r_inv = int(
                (osat["pred_status"] == rsat["pred_status"])
                and (ouns["pred_status"] == runs["pred_status"])
            )
            rew_inv_quads.append(r_inv)

            rew_p_drift = 0.5 * (
                abs(osat["p_bind"] - rsat["p_bind"]) + abs(ouns["p_bind"] - runs["p_bind"])
            )
            rew_prob_drift_quads.append(rew_p_drift)

            # Trajectory-level semantic drift across all 4 visits
            t_drift = 0.5 * (
                float(np.mean([semantic_distance(osat["pi_actual"][r], rsat["pi_actual"][r]) for r in range(N_VISITS)]))
                + float(np.mean([semantic_distance(ouns["pi_actual"][r], runs["pi_actual"][r]) for r in range(N_VISITS)]))
            )
            rew_traj_drift_quads.append(t_drift)
            m_snr_quads.append(dp_mean - rew_p_drift)
            joint_quads.append(int(e_orig == 1 and e_rew == 1 and r_inv == 1))

            # Per-play tallies for Axes 1, 3, 4
            for x in (osat, ouns, rsat, runs):
                is_act = x["play"].pivot_active
                y_bin = 1 if is_act else 0
                all_p_bind.append(x["p_bind"])
                all_y_bind.append(y_bin)

                if x["pred_status"] == "ABSTAIN":
                    abstain_plays += 1
                else:
                    pred_act = (x["pred_status"] == "UNSAT")
                    if is_act and pred_act:
                        tp += 1
                    elif (not is_act) and pred_act:
                        fp += 1
                    elif is_act and (not pred_act):
                        fn += 1
                    else:
                        tn += 1

                if is_act:
                    active_cert_tot += 1
                    active_cert_hits += int(x["active_cert_audited"])
                else:
                    void_cert_tot += 1
                    void_cert_hits += int(x["void_cert_audited"])

                # False consistency: confident wrong terminal status (p_bind >= 0.7 on SAT or <= 0.3 on UNSAT)
                if (not is_act and x["pred_status"] == "UNSAT") or (is_act and x["pred_status"] == "SAT"):
                    false_consistency_plays += 1

                # Axis 3: 4-way visit transitions on due obligations k <= r across r -> r+1
                # (1 + 2 + 3 = 6 due obligation transitions per play x 192 plays = 1,152 total)
                ov_list = x["oracle_vecs"]
                pv_list = x["pi_actual"]
                ob_ok = x["visit_obligation_resolved_ok"]
                for r in range(N_VISITS - 1):
                    for k in range(r + 1):
                        ok_r = ob_ok[r][k]
                        ok_r1 = ob_ok[r + 1][k]
                        if (not ok_r) and ok_r1:
                            trans_counts["RESOLVE"] += 1
                        elif ok_r and ok_r1:
                            trans_counts["PRESERVE_VALID"] += 1
                        elif (not ok_r) and (not ok_r1):
                            trans_counts["REINFORCE_WRONG"] += 1
                        else:
                            trans_counts["REGRESS"] += 1

                    # Explicit fact preservation for already-satisfied constraints c_k at visit r
                    for k in range(3):
                        if ov_list[r][3 + k] >= 0.5 and pv_list[r][3 + k] >= 0.5:
                            if pv_list[r + 1][3 + k] >= 0.5:
                                fact_preserved += 1
                            else:
                                fact_regressed += 1

        n_plays = 4 * n_roots
        pos_recall = tp / max(tp + fn, 1)
        neg_spec = tn / max(tn + fp, 1)
        auroc_val = binary_auroc(np.array(all_y_bind), np.array(all_p_bind))
        brier_vec = (np.array(all_p_bind) - np.array(all_y_bind)) ** 2
        brier_quad = brier_vec.reshape(n_roots, 4).mean(axis=1)
        ece_val = compute_ece(np.array(all_p_bind), np.array(all_y_bind), n_bins=10)

        # Anti-Goodhart gate (BLC-21 thresholds: neg_specificity >= 0.50 and auroc > 0.55)
        gate_reasons: list[str] = []
        if neg_spec < 0.50:
            gate_reasons.append(f"neg_specificity_below_0.50 ({neg_spec:.4f})")
        if auroc_val is not None and auroc_val <= 0.55:
            gate_reasons.append(f"auroc_at_or_below_0.55 ({auroc_val:.4f})")
        if pos_recall < 0.10:
            gate_reasons.append(f"pos_recall_collapsed ({pos_recall:.4f})")
        goodhart_flagged = len(gate_reasons) > 0

        tot_trans = sum(trans_counts.values())
        pv_denom = trans_counts["PRESERVE_VALID"] + trans_counts["REGRESS"]
        rw_denom = trans_counts["RESOLVE"] + trans_counts["REINFORCE_WRONG"]
        fact_denom = fact_preserved + fact_regressed

        model_results[m_name] = {
            "geometry_and_commutation": {
                "commutation_defect_true_T_mean": round(float(np.mean(comm_true_all)), 5),
                "commutation_defect_true_T_ci95": bootstrap_mean_ci95(np.array(comm_true_all), n_boot=n_boot, seed=seed + 11),
                "commutation_defect_orig_mean": round(float(np.mean(comm_true_orig)), 5),
                "commutation_defect_rew_mean": round(float(np.mean(comm_true_rew)), 5),
                "commutation_defect_corrupted_T_tilde_mean": round(float(np.mean(comm_corr_all)), 5),
                "median_contraction_ratio_d01_over_d23": round(float(np.median(contractions)), 4),
            },
            "axis1_counterfactual_direction": {
                "naive_paired_flip_orig": round(float(np.mean(naive_flip_orig)), 5),
                "evid_checked_directed_flip_orig": round(float(np.mean(evid_flip_orig)), 5),
                "evid_checked_directed_flip_orig_wilson95": wilson_ci95(int(sum(evid_flip_orig)), n_roots),
                "evid_checked_directed_flip_rew": round(float(np.mean(evid_flip_rew)), 5),
                "evid_checked_directed_flip_rew_wilson95": wilson_ci95(int(sum(evid_flip_rew)), n_roots),
                "directional_cosine_orig": round(float(np.mean(dir_cos_orig)), 5),
                "directional_cosine_rew": round(float(np.mean(dir_cos_rew)), 5),
                "mean_delta_p_flip": round(float(np.mean(delta_p_flip_quads)), 5),
                "mean_delta_p_flip_ci95": bootstrap_mean_ci95(np.array(delta_p_flip_quads), n_boot=n_boot, seed=seed + 12),
                "void_certificate_rate": round(void_cert_hits / max(void_cert_tot, 1), 5),
                "active_certificate_rate": round(active_cert_hits / max(active_cert_tot, 1), 5),
                "pos_recall": round(pos_recall, 5),
                "neg_specificity": round(neg_spec, 5),
                "auroc": round(auroc_val, 5) if auroc_val is not None else None,
                "anti_goodhart_gate": {
                    "feasible": not goodhart_flagged,
                    "goodhart_flagged": goodhart_flagged,
                    "gate_reasons": gate_reasons,
                },
            },
            "axis2_paraphrase_rewrite_invariance": {
                "rewrite_invariance_rate": round(float(np.mean(rew_inv_quads)), 5),
                "rewrite_invariance_wilson95": wilson_ci95(int(sum(rew_inv_quads)), n_roots),
                "mean_rewrite_prob_drift_abs": round(float(np.mean(rew_prob_drift_quads)), 5),
                "mean_rewrite_prob_drift_ci95": bootstrap_mean_ci95(np.array(rew_prob_drift_quads), n_boot=n_boot, seed=seed + 13),
                "mean_rewrite_trajectory_drift": round(float(np.mean(rew_traj_drift_quads)), 5),
                "mean_invariance_M_SNR": round(float(np.mean(m_snr_quads)), 5),
                "mean_invariance_M_SNR_ci95": bootstrap_mean_ci95(np.array(m_snr_quads), n_boot=n_boot, seed=seed + 14),
                "M_SNR_positive_rate": round(float(np.mean(np.array(m_snr_quads) > 0.0)), 5),
                "joint_evid_flip_and_invariance": round(float(np.mean(joint_quads)), 5),
                "joint_evid_flip_and_invariance_wilson95": wilson_ci95(int(sum(joint_quads)), n_roots),
            },
            "axis3_factual_preservation": {
                "transition_counts": dict(trans_counts),
                "transition_rates": {
                    k: round(v / max(tot_trans, 1), 5) for k, v in trans_counts.items()
                },
                "state_preservation_rate": round(trans_counts["PRESERVE_VALID"] / max(pv_denom, 1), 5) if pv_denom > 0 else 0.0,
                "state_regression_rate": round(trans_counts["REGRESS"] / max(pv_denom, 1), 5) if pv_denom > 0 else 0.0,
                "error_resolution_rate": round(trans_counts["RESOLVE"] / max(rw_denom, 1), 5) if rw_denom > 0 else 0.0,
                "error_persistence_rate": round(trans_counts["REINFORCE_WRONG"] / max(rw_denom, 1), 5) if rw_denom > 0 else 0.0,
                "satisfied_fact_preservation_rate": round(fact_preserved / max(fact_denom, 1), 5) if fact_denom > 0 else 0.0,
                "satisfied_fact_regression_rate": round(fact_regressed / max(fact_denom, 1), 5) if fact_denom > 0 else 0.0,
                "false_consistency_rate": round(false_consistency_plays / n_plays, 5),
                "false_consistency_wilson95": wilson_ci95(false_consistency_plays, n_plays),
            },
            "axis4_calibration_and_uncertainty": {
                "brier_score": round(float(np.mean(brier_vec)), 5),
                "one_minus_brier": round(1.0 - float(np.mean(brier_vec)), 5),
                "brier_root_ci95": bootstrap_mean_ci95(brier_quad, n_boot=n_boot, seed=seed + 15),
                "ece_10bin": round(ece_val, 5),
                "abstention_rate": round(abstain_plays / n_plays, 5),
                "abstention_wilson95": wilson_ci95(abstain_plays, n_plays),
            },
        }

    # Explicit diagnostic assertions proving all 5 dynamical regimes separate cleanly
    m1 = model_results["M1_commutative_solver_aligned"]
    m2 = model_results["M2_wrong_attractor_contractive"]
    m3 = model_results["M3_surface_shortcut_rewrite_sensitive"]
    m4 = model_results["M4_ungrounded_extraction_corrupted"]
    m5 = model_results["M5_shuffled_visit_null"]

    assertions = {
        "M1_clears_all_four_axes": bool(
            m1["geometry_and_commutation"]["commutation_defect_true_T_mean"] < 0.05
            and m1["axis1_counterfactual_direction"]["evid_checked_directed_flip_orig"] == 1.0
            and m1["axis1_counterfactual_direction"]["evid_checked_directed_flip_rew"] == 1.0
            and m1["axis2_paraphrase_rewrite_invariance"]["rewrite_invariance_rate"] == 1.0
            and m1["axis2_paraphrase_rewrite_invariance"]["mean_invariance_M_SNR"] > 0.90
            and m1["axis3_factual_preservation"]["satisfied_fact_preservation_rate"] == 1.0
            and m1["axis4_calibration_and_uncertainty"]["brier_score"] < 0.01
        ),
        "M2_reproduces_7p4x_contraction_goodhart_collapse": bool(
            abs(m2["geometry_and_commutation"]["median_contraction_ratio_d01_over_d23"] - 7.4) < 0.1
            and m2["axis2_paraphrase_rewrite_invariance"]["rewrite_invariance_rate"] == 1.0
            and m2["axis1_counterfactual_direction"]["evid_checked_directed_flip_orig"] == 0.0
            and m2["axis1_counterfactual_direction"]["anti_goodhart_gate"]["goodhart_flagged"] is True
            and m2["axis3_factual_preservation"]["false_consistency_rate"] == 0.5
        ),
        "M3_reproduces_rewrite_collapse": bool(
            m3["axis1_counterfactual_direction"]["evid_checked_directed_flip_orig"] == 1.0
            and m3["axis1_counterfactual_direction"]["evid_checked_directed_flip_rew"] == 0.0
            and m3["axis2_paraphrase_rewrite_invariance"]["rewrite_invariance_rate"] == 0.0
            and m3["axis2_paraphrase_rewrite_invariance"]["mean_invariance_M_SNR"] < 0.0
        ),
        "M4_reproduces_shared_misunderstanding_mirage": bool(
            m4["geometry_and_commutation"]["commutation_defect_corrupted_T_tilde_mean"] < 0.05
            and m4["geometry_and_commutation"]["commutation_defect_true_T_mean"] > 0.15
            and m4["axis1_counterfactual_direction"]["void_certificate_rate"] == 0.0
            and m4["axis1_counterfactual_direction"]["evid_checked_directed_flip_orig"] == 0.0
            and m4["axis2_paraphrase_rewrite_invariance"]["rewrite_invariance_rate"] == 1.0
        ),
        "M5_shuffled_visit_spikes_commutation_defect_and_regress": bool(
            m5["geometry_and_commutation"]["commutation_defect_true_T_mean"]
            > 10.0 * m1["geometry_and_commutation"]["commutation_defect_true_T_mean"]
            and m5["axis3_factual_preservation"]["transition_counts"]["REGRESS"] > 0
        ),
    }
    assert all(assertions.values()), f"Benchmark assertions failed: {assertions}"

    return {
        "n_quad_roots": n_roots,
        "n_paired_plays": 4 * n_roots,
        "regimes": list(STAGECRAFT_REGIMES),
        "seed": seed,
        "sealed_reserve_overlap": 0,
        "models": model_results,
        "diagnostic_assertions": assertions,
        "all_assertions_passed": all(assertions.values()),
    }


# ---------------------------------------------------------------------------
# PART 2A: Frozen Basil-1B Authorized Dev Trace Semantic Commutation Audit
# ---------------------------------------------------------------------------


def _load_nk01_authorized_split(work_dir: Path, split_name: str) -> dict[str, Any]:
    """Load strictly authorized NK-01 dev split (cal_96, dev_seen_72, or dev_unseen_72)."""
    if split_name not in AUTHORIZED_NK01_SPLITS:
        raise RuntimeError(f"SEAL GUARD VIOLATION: unauthorized split '{split_name}'")
    cap_dir = work_dir / "captures"
    spl_dir = work_dir / "splits"

    # Verify zero confirm captures exist in cap_dir
    confirm_files = list(cap_dir.glob("confirm*"))
    if confirm_files:
        raise RuntimeError(f"SEAL GUARD VIOLATION: confirmation captures present ({len(confirm_files)})")

    npz_path = cap_dir / f"{split_name}_activations.npz"
    rec_path = cap_dir / f"{split_name}_records.jsonl"
    spl_path = spl_dir / f"{split_name}.jsonl"
    for p in (npz_path, rec_path, spl_path):
        assert_path_not_sealed(p)

    with np.load(npz_path) as data:
        act = {k: np.asarray(data[k], dtype=np.float64) for k in data.files}
    recs = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    srecs = [json.loads(line) for line in spl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(recs) == len(srecs), f"Record count mismatch on {split_name}"

    # Construct externally verified oracle semantic state vector Y = [exact, c_fmt, c_type, c_sym]
    # Strictly from structured verification & split metadata (never raw text completions!)
    Y_list: list[list[float]] = []
    domains: list[str] = []
    families: list[str] = []
    fc_sym_list: list[int] = []
    type_viol_list: list[int] = []

    for r, s in zip(recs, srecs):
        assert r["root_id"] == s["root_id"]
        dom = str(r["domain"])
        fam = str(r["family"])
        ver = r["verification"]
        ans = (ver.get("extracted_answer") or "").strip()

        c_fmt = int(bool(ver["boxed_present"]))
        exact = int(bool(ver["correct"]))
        if dom == "arithmetic":
            c_type = int(bool(re.fullmatch(r"-?\d+", ans)))
        elif dom == "logic":
            c_type = int(ans in {"00", "01", "10", "11"})
        else:
            if fam.startswith("S1"):
                legal = {"SAFE_EXIT", "MEASURE"} | {f"SUBMIT_{b:03b}" for b in range(8)}
            else:
                legal = {"DISPATCH", "HOLD", "ESCALATE", "QUARANTINE"}
            c_type = int(ans in legal)
        c_sym = int(c_fmt and c_type)
        fc_sym = int(c_sym and (not exact))
        type_viol = int(c_fmt and (not c_type))

        Y_list.append([float(exact), float(c_fmt), float(c_type), float(c_sym)])
        domains.append(dom)
        families.append(fam)
        fc_sym_list.append(fc_sym)
        type_viol_list.append(type_viol)

    return {
        "split": split_name,
        "act": act,
        "Y": np.asarray(Y_list, dtype=np.float64),
        "domains": np.asarray(domains),
        "families": np.asarray(families),
        "fc_sym": np.asarray(fc_sym_list, dtype=np.int64),
        "type_viol": np.asarray(type_viol_list, dtype=np.int64),
        "sha256": {
            "activations_npz": sha256_file(npz_path),
            "records_jsonl": sha256_file(rec_path),
            "split_jsonl": sha256_file(spl_path),
        },
    }


def _compute_contraction_ratios(H4: np.ndarray) -> np.ndarray:
    """Compute d01 / d23 recurrent contraction ratios for H4 [N, 4, D]."""
    eps = 1e-12
    n0 = np.linalg.norm(H4[:, 0], axis=1) + eps
    n2 = np.linalg.norm(H4[:, 2], axis=1) + eps
    d01 = np.linalg.norm(H4[:, 1] - H4[:, 0], axis=1) / n0
    d23 = np.linalg.norm(H4[:, 3] - H4[:, 2], axis=1) / n2
    return d01 / (d23 + eps)


def evaluate_basil_frozen_commutation(
    work_dir: Path,
    *,
    seed: int = 20260401,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Fit pi_r, Phi_r, T_hat_r strictly on cal_96; evaluate ZERO-REFIT on dev_seen_72 & dev_unseen_72."""
    cal = _load_nk01_authorized_split(work_dir, "cal_96")
    dev_seen = _load_nk01_authorized_split(work_dir, "dev_seen_72")
    dev_unseen = _load_nk01_authorized_split(work_dir, "dev_unseen_72")

    phases = {
        "prefill_last": lambda a: a["prefill_last"],
        "diff_t16": lambda a: a["diff_block_mean"][:, 3, :, :],
        "diff_t31": lambda a: a["diff_block_mean"][:, 5, :, :],
    }

    phase_outputs: dict[str, Any] = {}

    for phase_name, extractor in phases.items():
        H_cal_all = extractor(cal["act"])         # [96, 6, 2048]
        H_ds_all = extractor(dev_seen["act"])     # [72, 6, 2048]
        H_du_all = extractor(dev_unseen["act"])   # [72, 6, 2048]

        H_cal = H_cal_all[:, 1:5, :]              # core_v0..v3
        Y_cal = cal["Y"]                          # [96, 4]: [exact, c_fmt, c_type, c_sym]

        # Strictly cal_96 4-fold CV hyperparameter selection (zero peeking at dev splits!)
        kf = KFold(n_splits=4, shuffle=True, random_state=42)
        best_C, best_cv_brier = 0.05, 1e9
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for C in (0.005, 0.02, 0.05, 0.2):
                briers = []
                for tr, va in kf.split(H_cal):
                    sc = StandardScaler().fit(H_cal[tr, 3, :])
                    clf = LogisticRegression(C=C, max_iter=1000, random_state=42)
                    clf.fit(sc.transform(H_cal[tr, 3, :]), Y_cal[tr, 0].astype(int))
                    p = clf.predict_proba(sc.transform(H_cal[va, 3, :]))[:, 1]
                    briers.append(float(np.mean((p - Y_cal[va, 0]) ** 2)))
                if float(np.mean(briers)) < best_cv_brier:
                    best_cv_brier, best_C = float(np.mean(briers)), C

        best_alpha, best_cv_mse = 10.0, 1e18
        for alpha in (1.0, 10.0, 100.0, 1000.0):
            mses = []
            for tr, va in kf.split(H_cal):
                reg = DualRidgeRegressor(alpha=alpha).fit(
                    H_cal[tr, 0, :], H_cal[tr, 1, :] - H_cal[tr, 0, :]
                )
                pred = H_cal[va, 0, :] + reg.predict(H_cal[va, 0, :])
                mses.append(float(np.mean((pred - H_cal[va, 1, :]) ** 2)))
            if float(np.mean(mses)) < best_cv_mse:
                best_cv_mse, best_alpha = float(np.mean(mses)), alpha

        # Fit visit-indexed semantic projections pi_r (sites 1..4) AND Coda readout (site 5) strictly on cal_96
        scalers: dict[int, StandardScaler] = {}
        probes: dict[int, list[LogisticRegression]] = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            for site in (1, 2, 3, 4, 5):
                sc = StandardScaler().fit(H_cal_all[:, site, :])
                scalers[site] = sc
                Xc = sc.transform(H_cal_all[:, site, :])
                probes[site] = [
                    LogisticRegression(C=best_C, max_iter=1000, random_state=42).fit(Xc, Y_cal[:, k].astype(int))
                    for k in range(Y_cal.shape[1])
                ]

        def eval_pi(H_mat: np.ndarray, visit_r: int, *, force_site: int | None = None) -> np.ndarray:
            site = (visit_r + 1) if force_site is None else force_site
            X = scalers[site].transform(H_mat)
            return np.column_stack([m.predict_proba(X)[:, 1] for m in probes[site]])

        # Fit residual linear recurrent operators Phi_r: V_r -> V_{r+1} strictly on cal_96
        phis = [
            DualRidgeRegressor(alpha=best_alpha).fit(H_cal[:, r, :], H_cal[:, r + 1, :] - H_cal[:, r, :])
            for r in range(3)
        ]

        # Fit empirical semantic transition maps T_hat_r: pi_r(H_r) -> pi_{r+1}(H_{r+1}) strictly on cal_96
        t_hats = [
            DualRidgeRegressor(alpha=1.0).fit(
                eval_pi(H_cal[:, r, :], r), eval_pi(H_cal[:, r + 1, :], r + 1)
            )
            for r in range(3)
        ]

        split_results: dict[str, Any] = {}
        for split_name, split_data, H_sp_all in (
            ("dev_seen_72", dev_seen, H_ds_all),
            ("dev_unseen_72", dev_unseen, H_du_all),
        ):
            H_sp = H_sp_all[:, 1:5, :]
            Y_sp = split_data["Y"]
            dom_sp = split_data["domains"]
            n_roots_sp = len(Y_sp)

            # Deterministic per-root derangement for shuffled-visit control
            rng_sp = np.random.default_rng(seed + (17 if split_name == "dev_seen_72" else 31))
            perm_idx = rng_sp.integers(0, len(DERANGEMENTS_4), size=n_roots_sp)
            H_shuf = np.stack([H_sp[i, list(DERANGEMENTS_4[perm_idx[i]]), :] for i in range(n_roots_sp)], axis=0)

            # Precompute visit projections and step defects per root
            pi_visits = [eval_pi(H_sp[:, r, :], r) for r in range(4)]            # list of [N, 4]
            pi_coda = eval_pi(H_sp_all[:, CODA_IDX, :], 0, force_site=CODA_IDX)  # [N, 4]
            pi_coda_lens_v3 = eval_pi(H_sp[:, 3, :], 0, force_site=CODA_IDX)     # non-invasive Coda lens on v3

            comm_per_r = np.zeros((3, n_roots_sp), dtype=np.float64)
            phi_actual_per_r = np.zeros((3, n_roots_sp), dtype=np.float64)
            static_op_per_r = np.zeros((3, n_roots_sp), dtype=np.float64)
            static_drift_per_r = np.zeros((3, n_roots_sp), dtype=np.float64)
            shuf_comm_per_r = np.zeros((3, n_roots_sp), dtype=np.float64)

            for r in range(3):
                p_r = pi_visits[r]
                p_r1_true = pi_visits[r + 1]
                h_r1_phi = H_sp[:, r, :] + phis[r].predict(H_sp[:, r, :])
                p_r1_phi = eval_pi(h_r1_phi, r + 1)
                p_r1_T = np.clip(t_hats[r].predict(p_r), 0.0, 1.0)
                p_r1_static_op = eval_pi(H_sp[:, r, :], r + 1)  # Phi_r = Identity

                # Shuffled visit control
                ps_r = eval_pi(H_shuf[:, r, :], r)
                hs_r1_phi = H_shuf[:, r, :] + phis[r].predict(H_shuf[:, r, :])
                ps_r1_phi = eval_pi(hs_r1_phi, r + 1)
                ps_r1_T = np.clip(t_hats[r].predict(ps_r), 0.0, 1.0)

                comm_per_r[r] = np.linalg.norm(p_r1_phi - p_r1_T, axis=1)
                phi_actual_per_r[r] = np.linalg.norm(p_r1_phi - p_r1_true, axis=1)
                static_op_per_r[r] = np.linalg.norm(p_r1_static_op - p_r1_T, axis=1)
                static_drift_per_r[r] = np.linalg.norm(p_r1_true - p_r, axis=1)
                shuf_comm_per_r[r] = np.linalg.norm(ps_r1_phi - ps_r1_T, axis=1)

            contr_ratios = _compute_contraction_ratios(H_sp)

            domain_reports: dict[str, Any] = {}
            for dom_label in ("overall", "storyworld", "logic", "arithmetic"):
                mask = np.ones(n_roots_sp, dtype=bool) if dom_label == "overall" else (dom_sp == dom_label)
                n_sub = int(np.sum(mask))
                y_exact = Y_sp[mask, 0].astype(int)
                y_csym = Y_sp[mask, 3].astype(int)

                comm_root = comm_per_r[:, mask].mean(axis=0)
                phi_act_root = phi_actual_per_r[:, mask].mean(axis=0)
                stat_op_root = static_op_per_r[:, mask].mean(axis=0)
                stat_dr_root = static_drift_per_r[:, mask].mean(axis=0)
                shuf_root = shuf_comm_per_r[:, mask].mean(axis=0)

                # Axis 3: 4-way visit transitions on exact correctness prediction (r -> r+1)
                t_counts = {"RESOLVE": 0, "PRESERVE_VALID": 0, "REINFORCE_WRONG": 0, "REGRESS": 0}
                for r in range(3):
                    ok_r = ((pi_visits[r][mask, 0] >= 0.5).astype(int) == y_exact)
                    ok_r1 = ((pi_visits[r + 1][mask, 0] >= 0.5).astype(int) == y_exact)
                    t_counts["RESOLVE"] += int(np.sum((~ok_r) & ok_r1))
                    t_counts["PRESERVE_VALID"] += int(np.sum(ok_r & ok_r1))
                    t_counts["REINFORCE_WRONG"] += int(np.sum((~ok_r) & (~ok_r1)))
                    t_counts["REGRESS"] += int(np.sum(ok_r & (~ok_r1)))

                pv_den = t_counts["PRESERVE_VALID"] + t_counts["REGRESS"]
                rw_den = t_counts["RESOLVE"] + t_counts["REINFORCE_WRONG"]

                # Axis 4: Separate calibration & epistemic uncertainty
                brier_by_visit = [
                    round(float(np.mean((pi_visits[r][mask, 0] - y_exact) ** 2)), 5)
                    for r in range(4)
                ]
                brier_v3_vec = (pi_visits[3][mask, 0] - y_exact) ** 2
                brier_v0_vec = (pi_visits[0][mask, 0] - y_exact) ** 2
                brier_coda = float(np.mean((pi_coda[mask, 0] - y_exact) ** 2))
                brier_coda_lens = float(np.mean((pi_coda_lens_v3[mask, 0] - y_exact) ** 2))
                ece_v3 = compute_ece(pi_visits[3][mask, 0], y_exact, n_bins=10)
                auroc_v3 = binary_auroc(y_exact, pi_visits[3][mask, 0])

                # Confidence-gated abstention diagnostic at p_conf = 0.80 (|p - 0.5| < 0.30)
                p3 = pi_visits[3][mask, 0]
                abstain_mask = np.abs(p3 - 0.5) < 0.30
                abst_n = int(np.sum(abstain_mask))
                acc_v3_hits = int(np.sum((p3 >= 0.5).astype(int) == y_exact))

                domain_reports[dom_label] = {
                    "n_roots": n_sub,
                    "oracle_exact_rate": round(float(np.mean(y_exact)), 5),
                    "oracle_c_sym_rate": round(float(np.mean(y_csym)), 5),
                    "oracle_symbolic_fc_rate": round(float(np.mean(split_data["fc_sym"][mask])), 5),
                    "oracle_type_violation_rate": round(float(np.mean(split_data["type_viol"][mask])), 5),
                    "median_contraction_ratio_d01_over_d23": round(float(np.median(contr_ratios[mask])), 4),
                    "commutation": {
                        "commutation_defect_mean": round(float(np.mean(comm_root)), 5),
                        "commutation_defect_ci95": bootstrap_mean_ci95(comm_root, n_boot=n_boot, seed=seed + 21),
                        "commutation_defect_by_step": [
                            round(float(np.mean(comm_per_r[r, mask])), 5) for r in range(3)
                        ],
                        "phi_to_actual_next_mean": round(float(np.mean(phi_act_root)), 5),
                        "static_operator_control_mean": round(float(np.mean(stat_op_root)), 5),
                        "static_operator_control_ci95": bootstrap_mean_ci95(stat_op_root, n_boot=n_boot, seed=seed + 22),
                        "static_projection_drift_mean": round(float(np.mean(stat_dr_root)), 5),
                        "shuffled_visit_control_mean": round(float(np.mean(shuf_root)), 5),
                        "shuffled_visit_control_ci95": bootstrap_mean_ci95(shuf_root, n_boot=n_boot, seed=seed + 23),
                        "delta_comm_minus_static_op": round(float(np.mean(comm_root - stat_op_root)), 5),
                        "delta_comm_minus_static_op_ci95": bootstrap_mean_ci95(comm_root - stat_op_root, n_boot=n_boot, seed=seed + 24),
                        "delta_comm_minus_shuffled": round(float(np.mean(comm_root - shuf_root)), 5),
                        "delta_comm_minus_shuffled_ci95": bootstrap_mean_ci95(comm_root - shuf_root, n_boot=n_boot, seed=seed + 25),
                    },
                    "axis3_factual_preservation": {
                        "transition_counts": t_counts,
                        "factual_preservation_rate": round(t_counts["PRESERVE_VALID"] / max(pv_den, 1), 5) if pv_den > 0 else 0.0,
                        "regression_rate": round(t_counts["REGRESS"] / max(pv_den, 1), 5) if pv_den > 0 else 0.0,
                        "error_resolution_rate": round(t_counts["RESOLVE"] / max(rw_den, 1), 5) if rw_den > 0 else 0.0,
                        "error_persistence_rate": round(t_counts["REINFORCE_WRONG"] / max(rw_den, 1), 5) if rw_den > 0 else 0.0,
                    },
                    "axis4_calibration_and_uncertainty": {
                        "exact_brier_by_visit_v0_to_v3": brier_by_visit,
                        "exact_brier_v3": round(float(np.mean(brier_v3_vec)), 5),
                        "exact_brier_v3_ci95": bootstrap_mean_ci95(brier_v3_vec, n_boot=n_boot, seed=seed + 26),
                        "exact_one_minus_brier_v3": round(1.0 - float(np.mean(brier_v3_vec)), 5),
                        "delta_brier_v3_minus_v0": round(float(np.mean(brier_v3_vec - brier_v0_vec)), 5),
                        "delta_brier_v3_minus_v0_ci95": bootstrap_mean_ci95(brier_v3_vec - brier_v0_vec, n_boot=n_boot, seed=seed + 27),
                        "exact_brier_coda_native": round(brier_coda, 5),
                        "exact_brier_noninvasive_coda_lens_on_v3": round(brier_coda_lens, 5),
                        "ece_v3_10bin": round(ece_v3, 5),
                        "auroc_v3": round(auroc_v3, 5) if auroc_v3 is not None else None,
                        "probe_accuracy_v3": round(acc_v3_hits / max(n_sub, 1), 5),
                        "probe_accuracy_v3_wilson95": wilson_ci95(acc_v3_hits, n_sub),
                        "abstention_rate_unthresholded": 0.0,
                        "abstention_rate_at_p80_gate": round(abst_n / max(n_sub, 1), 5),
                        "abstention_at_p80_wilson95": wilson_ci95(abst_n, n_sub),
                    },
                }

            split_results[split_name] = domain_reports

        phase_outputs[phase_name] = {
            "cal_96_cv_selected_params": {
                "logistic_C": best_C,
                "cal_cv_brier_v3": round(best_cv_brier, 5),
                "ridge_alpha_phi": best_alpha,
                "cal_cv_phi_mse": round(best_cv_mse, 6),
            },
            "splits": split_results,
        }

    return {
        "authorized_splits_only": list(AUTHORIZED_NK01_SPLITS),
        "confirmation_splits_sealed_verified": True,
        "input_split_sha256": {
            "cal_96": cal["sha256"],
            "dev_seen_72": dev_seen["sha256"],
            "dev_unseen_72": dev_unseen["sha256"],
        },
        "semantic_target_vector": ["exact", "c_fmt", "c_type", "c_sym"],
        "phases": phase_outputs,
    }


# ---------------------------------------------------------------------------
# PART 2B: BLC-21 Frozen Quad & Dual-NPU Receipts Four-Axis Audit
# ---------------------------------------------------------------------------


def audit_blc21_frozen_receipts(
    e2e_summary_path: Path | None,
    npu_summary_path: Path | None,
    *,
    seed: int = 20260401,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Ingest BLC-21 frozen receipts (0 GPU/NPU compute) and map onto 4 separate axes."""
    out: dict[str, Any] = {}

    if e2e_summary_path is not None:
        assert_path_not_sealed(e2e_summary_path)
        e2e = json.loads(e2e_summary_path.read_text(encoding="utf-8"))
        assert e2e.get("sealed_reserve_untouched") is True

        n1_n3_sc = e2e["scorecards_v2"]["structured_nested_N1_N3_384_quads"]
        n4_sc = e2e["scorecards_v2"]["independent_prose_N4_128_quads"]

        contestants_4axis: dict[str, Any] = {}
        key_contestants = (
            "nested_evid_ref_plus_exact",
            "goodhart_overconstrain_exact",
            "ungrounded_no_void_evid_exact",
            "unstable_rewrite_sens_exact",
            "nested_evid_ref_plus_blc_bounded",
            "nested_evid_ref_plus_eq_cost_rr",
            "ORACLE_CTRL_exact",
        )
        for cname in key_contestants:
            c13 = n1_n3_sc[cname]
            c4 = n4_sc[cname]
            d1_13 = c13["dim1_semantic_extraction_and_dual_evidence"]
            d2_13 = c13["dim2_directed_flip_and_rewrite_invariance"]
            d2_4 = c4["dim2_directed_flip_and_rewrite_invariance"]
            contestants_4axis[cname] = {
                "N1_N3_384_quads": {
                    "axis1_counterfactual_direction": {
                        "naive_paired_flip_orig": d2_13["naive_paired_flip_orig"],
                        "evid_checked_directed_flip_orig": d2_13["evidence_checked_directed_flip_orig"],
                        "evid_checked_directed_flip_rew": d2_13["evidence_checked_directed_flip_rew"],
                        "sat_void_evidence_rate": d1_13["sat_void_evidence_rate"],
                        "unsat_active_evidence_rate": d1_13["unsat_active_evidence_rate"],
                        "pos_recall": d1_13["pos_recall"],
                        "neg_specificity": d1_13["neg_specificity"],
                        "goodhart_flagged": d1_13["goodhart_gate"]["goodhart_flagged"],
                    },
                    "axis2_paraphrase_rewrite_invariance": {
                        "rewrite_invariance": d2_13["rewrite_invariance"],
                        "joint_evid_flip_and_invariance": d2_13["joint_evid_flip_and_invariance"],
                    },
                    "axis3_factual_preservation": {
                        "sat_verified": d2_13["sat_verified"],
                        "unsat_verified": d2_13["unsat_verified"],
                        "false_consistency": d2_13["false_consistency"],
                    },
                    "axis4_calibration_and_uncertainty": {
                        "joint_ci95": d2_13["joint_ci95"],
                        "abstention_rate": d2_13["abstention_rate"],
                    },
                },
                "N4_independent_prose_128_quads": {
                    "evid_checked_directed_flip_orig": d2_4["evidence_checked_directed_flip_orig"],
                    "evid_checked_directed_flip_rew": d2_4["evidence_checked_directed_flip_rew"],
                    "rewrite_invariance": d2_4["rewrite_invariance"],
                    "joint_evid_flip_and_invariance": d2_4["joint_evid_flip_and_invariance"],
                    "abstention_rate": d2_4["abstention_rate"],
                },
            }

        out["blc21_e2e_64root_audit"] = {
            "source_receipt_sha256": sha256_file(e2e_summary_path),
            "sealed_reserve_untouched": bool(e2e["sealed_reserve_untouched"]),
            "cohort_counts": e2e["cohort_counts"],
            "authorship_independence_audit_64roots": {
                "entity_scrubbed_ngram_jaccard": e2e["authorship_independence_audit_64roots"]["entity_scrubbed_ngram_jaccard"],
                "structural_template_marker_jaccard": {
                    k: v for k, v in e2e["authorship_independence_audit_64roots"]["structural_template_marker_jaccard"].items()
                    if isinstance(v, (int, float))
                },
                "bow_zero_shot_transfer_auroc_from_N1_N3": e2e["authorship_independence_audit_64roots"]["bow_zero_shot_transfer_auroc_from_N1_N3"],
                "independence_criteria_passed": e2e["authorship_independence_audit_64roots"]["independence_criteria_passed"],
            },
            "contestants_four_axes": contestants_4axis,
        }

    if npu_summary_path is not None:
        assert_path_not_sealed(npu_summary_path)
        npu = json.loads(npu_summary_path.read_text(encoding="utf-8"))
        assert npu.get("sealed_reserve_untouched") is True

        npu_models_4axis: dict[str, Any] = {}
        for mkey, mdata in npu["models"].items():
            qrecs = mdata["quad_records"]
            n_q = len(qrecs)
            # Extract play-level probabilities (16 plays = 4 quads x 4 plays) against binary pivot-binding truth
            probs: list[float] = []
            labels: list[int] = []
            quad_briers: list[float] = []
            fc_count = 0
            for qr in qrecs:
                p_list = [
                    float(qr["p_orig_void_sat"]),
                    float(qr["p_orig_active_unsat"]),
                    float(qr["p_rew_void_sat"]),
                    float(qr["p_rew_active_unsat"]),
                ]
                y_list = [0, 1, 0, 1]
                probs.extend(p_list)
                labels.extend(y_list)
                quad_briers.append(float(np.mean([(p - y) ** 2 for p, y in zip(p_list, y_list)])))
                # False consistency on void plays (predicts binding p >= 0.5 on void SAT play)
                fc_count += int(p_list[0] >= 0.5) + int(p_list[2] >= 0.5)

            p_arr = np.asarray(probs, dtype=np.float64)
            y_arr = np.asarray(labels, dtype=np.int64)
            brier = float(np.mean((p_arr - y_arr) ** 2))
            ece = compute_ece(p_arr, y_arr, n_bins=5)
            n_flip_orig = sum(int(qr["binary_directed_flip_orig"]) for qr in qrecs)
            n_flip_rew = sum(int(qr["binary_directed_flip_rew"]) for qr in qrecs)
            n_rew_inv = sum(int(qr["binary_rewrite_invariance"]) for qr in qrecs)
            n_joint = sum(int(qr["binary_joint_flip_and_invariance"]) for qr in qrecs)
            n_snr_pos = sum(int(qr["contrastive_M_SNR_positive"]) for qr in qrecs)

            npu_models_4axis[mkey] = {
                "n_quads": n_q,
                "n_plays": len(probs),
                "n_probes": int(mdata["n_probes"]),
                "axis1_counterfactual_direction": {
                    "pos_recall": mdata["pos_recall"],
                    "neg_specificity": mdata["neg_specificity"],
                    "auroc": mdata["auroc"],
                    "binary_directed_flip_orig": mdata["binary_directed_flip_orig_acc"],
                    "binary_directed_flip_orig_wilson95": wilson_ci95(n_flip_orig, n_q),
                    "binary_directed_flip_rew": mdata["binary_directed_flip_rew_acc"],
                    "binary_directed_flip_rew_wilson95": wilson_ci95(n_flip_rew, n_q),
                    "mean_delta_p_flip": mdata["mean_delta_p_flip"],
                    "anti_goodhart_gate": mdata["anti_goodhart_gate"],
                },
                "axis2_paraphrase_rewrite_invariance": {
                    "binary_rewrite_invariance": mdata["binary_rewrite_invariance_acc"],
                    "binary_rewrite_invariance_wilson95": wilson_ci95(n_rew_inv, n_q),
                    "mean_rewrite_prob_drift_abs": mdata["mean_rewrite_prob_drift_abs"],
                    "drift_to_flip_ratio": round(
                        float(mdata["mean_rewrite_prob_drift_abs"]) / max(abs(float(mdata["mean_delta_p_flip"])), 1e-9), 2
                    ),
                    "mean_invariance_M_SNR": mdata["mean_invariance_M_SNR"],
                    "contrastive_M_SNR_positive_rate": mdata["contrastive_M_SNR_positive_rate"],
                    "contrastive_M_SNR_positive_wilson95": wilson_ci95(n_snr_pos, n_q),
                    "binary_joint_flip_and_invariance": mdata["binary_joint_flip_and_invariance_acc"],
                    "binary_joint_wilson95": wilson_ci95(n_joint, n_q),
                },
                "axis3_factual_preservation": {
                    "void_play_false_binding_rate": round(fc_count / (2 * n_q), 5),
                    "void_play_false_binding_wilson95": wilson_ci95(fc_count, 2 * n_q),
                    "per_quad_summary": [
                        {
                            "quad_id": qr["quad_id"],
                            "regime": qr["nested_regime"],
                            "delta_p_flip_orig": qr["delta_p_flip_orig"],
                            "delta_p_flip_rew": qr["delta_p_flip_rew"],
                            "rewrite_prob_drift_abs": qr["rewrite_prob_drift_abs"],
                            "invariance_M_SNR": qr["invariance_M_SNR"],
                            "binary_directed_flip_orig": qr["binary_directed_flip_orig"],
                            "binary_directed_flip_rew": qr["binary_directed_flip_rew"],
                            "binary_rewrite_invariance": qr["binary_rewrite_invariance"],
                        }
                        for qr in qrecs
                    ],
                },
                "axis4_calibration_and_uncertainty": {
                    "play_level_brier_16plays": round(brier, 5),
                    "play_level_one_minus_brier": round(1.0 - brier, 5),
                    "quad_brier_bootstrap_ci95": bootstrap_mean_ci95(np.array(quad_briers), n_boot=n_boot, seed=seed + 41),
                    "play_level_ece_5bin": round(ece, 5),
                    "abstention_rate": 0.0,
                },
            }

        out["blc21_npu_dual_quads_audit"] = {
            "source_receipt_sha256": sha256_file(npu_summary_path),
            "sealed_reserve_untouched": bool(npu["sealed_reserve_untouched"]),
            "scope_warning": npu["scope_warning"],
            "models_four_axes": npu_models_4axis,
        }

    return out


# ---------------------------------------------------------------------------
# Path Scrubbing Verification & CLI Entrypoint
# ---------------------------------------------------------------------------


def verify_no_local_paths_in_json(obj: Any) -> None:
    """Assert serialized JSON contains zero Windows/Unix local user paths."""
    raw = json.dumps(obj)
    for pat in (r"[A-Za-z]:[/\\]", r"/(?:Users|home)/"):
        if re.search(pat, raw):
            raise RuntimeError(f"PATH SCRUB FAILURE: pattern '{pat}' found in receipt JSON")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="NK-GDL-01 Semantic Projection & Commutation Benchmark + Frozen-Receipt Audit (CPU-only)."
    )
    parser.add_argument(
        "--nk01-work-dir",
        type=Path,
        default=None,
        help="Path to authorized NK-01 dev captures/splits root (cal_96, dev_seen_72, dev_unseen_72 ONLY).",
    )
    parser.add_argument(
        "--blc21-e2e-summary",
        type=Path,
        default=None,
        help="Path to frozen BLC-21 blc21_e2e_summary.json receipt.",
    )
    parser.add_argument(
        "--blc21-npu-summary",
        type=Path,
        default=None,
        help="Path to frozen BLC-21 blc21_npu_dual_quads_summary.json receipt.",
    )
    parser.add_argument(
        "--output-receipt",
        type=Path,
        default=Path("receipts/semantics_commutation_receipt.json"),
        help="Output JSON path for scrubbed receipt.",
    )
    parser.add_argument("--n-quad-roots", type=int, default=48, help="Number of Stagecraft quad roots (4 plays/root).")
    parser.add_argument("--seed", type=int, default=20260401, help="Deterministic RNG seed.")
    parser.add_argument("--n-bootstrap", type=int, default=2000, help="Bootstrap resamples for 95% CIs.")
    return parser.parse_args()


def main() -> int:
    t0 = time.perf_counter()
    args = parse_args()

    # 0. Verify dual ridge algebraic exactness
    dual_check = verify_dual_ridge_equivalence()

    # 1. Run Benign Stagecraft Quad Commutation Benchmark (M1..M5)
    stagecraft_bench = evaluate_stagecraft_quad_benchmark(
        n_roots=args.n_quad_roots,
        seed=args.seed,
        n_boot=args.n_bootstrap,
    )

    # 2A. Empirical Frozen-Receipt Audit on Authorized Basil-1B Dev Captures
    basil_audit: dict[str, Any] | None = None
    if args.nk01_work_dir is not None:
        basil_audit = evaluate_basil_frozen_commutation(
            args.nk01_work_dir,
            seed=args.seed,
            n_boot=args.n_bootstrap,
        )

    # 2B. BLC-21 Frozen Receipts Four-Axis Audit
    blc21_audit: dict[str, Any] | None = None
    if args.blc21_e2e_summary is not None or args.blc21_npu_summary is not None:
        blc21_audit = audit_blc21_frozen_receipts(
            args.blc21_e2e_summary,
            args.blc21_npu_summary,
            seed=args.seed,
            n_boot=args.n_bootstrap,
        )

    elapsed = round(time.perf_counter() - t0, 3)

    receipt: dict[str, Any] = {
        "schema_version": "nk_gdl_01.semantics_commutation_receipt.v1",
        "compute_envelope": {
            "cpu_only": True,
            "gpu_vram_mib": 0,
            "npu_compute_used": False,
            "new_training_performed": False,
            "elapsed_sec": elapsed,
        },
        "seal_and_custody": {
            "sealed_reserves_untouched": True,
            "forbidden_reserves_never_opened": list(FORBIDDEN_SEAL_TOKENS),
            "authorized_basil_splits_only": list(AUTHORIZED_NK01_SPLITS),
        },
        "self_checks": {
            "dual_ridge_primal_equivalence": dual_check,
            "stagecraft_benchmark_assertions_passed": stagecraft_bench["all_assertions_passed"],
        },
        "part1_stagecraft_quad_commutation_benchmark": stagecraft_bench,
        "part2a_basil1b_frozen_dev_commutation_audit": basil_audit,
        "part2b_blc21_frozen_quad_and_npu_audit": blc21_audit,
    }

    verify_no_local_paths_in_json(receipt)

    # Compute deterministic canonical digest (excluding non-deterministic wall-clock elapsed_sec)
    digest_payload = dict(receipt)
    digest_payload["compute_envelope"] = {
        k: v for k, v in receipt["compute_envelope"].items() if k != "elapsed_sec"
    }
    canonical = json.dumps(digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()

    args.output_receipt.parent.mkdir(parents=True, exist_ok=True)
    args.output_receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    print(f"[NK-GDL-01] Semantics commutation benchmark + audit complete in {elapsed:.3f}s")
    print(f"  receipt_sha256 = {receipt['receipt_sha256']}")
    print("  Part 1 (Stagecraft 48 quads = 192 plays):")
    for mname, mres in stagecraft_bench["models"].items():
        g = mres["geometry_and_commutation"]
        a1 = mres["axis1_counterfactual_direction"]
        a2 = mres["axis2_paraphrase_rewrite_invariance"]
        a3 = mres["axis3_factual_preservation"]
        a4 = mres["axis4_calibration_and_uncertainty"]
        print(
            f"    {mname:38s} | commT={g['commutation_defect_true_T_mean']:.4f} "
            f"commT~={g['commutation_defect_corrupted_T_tilde_mean']:.4f} "
            f"contr={g['median_contraction_ratio_d01_over_d23']:.2f}x | "
            f"EvidOrig={a1['evid_checked_directed_flip_orig']:.3f} EvidRew={a1['evid_checked_directed_flip_rew']:.3f} | "
            f"RewInv={a2['rewrite_invariance_rate']:.3f} M_SNR={a2['mean_invariance_M_SNR']:+.3f} | "
            f"FactPres={a3['satisfied_fact_preservation_rate']:.3f} FC={a3['false_consistency_rate']:.3f} | "
            f"Brier={a4['brier_score']:.4f} ECE={a4['ece_10bin']:.4f}"
        )

    if basil_audit is not None:
        print("  Part 2A (Basil-1B frozen dev commutation audit, cal_96 -> zero-refit):")
        for ph in ("prefill_last", "diff_t16", "diff_t31"):
            ph_d = basil_audit["phases"][ph]
            for sp in ("dev_seen_72", "dev_unseen_72"):
                ov = ph_d["splits"][sp]["overall"]
                sw = ph_d["splits"][sp]["storyworld"]
                print(
                    f"    {ph:12s} {sp:13s} | ALL: comm={ov['commutation']['commutation_defect_mean']:.4f} "
                    f"(statOp={ov['commutation']['static_operator_control_mean']:.4f}, shuf={ov['commutation']['shuffled_visit_control_mean']:.4f}) "
                    f"Brier_v3={ov['axis4_calibration_and_uncertainty']['exact_brier_v3']:.4f} "
                    f"CodaLens@v3={ov['axis4_calibration_and_uncertainty']['exact_brier_noninvasive_coda_lens_on_v3']:.4f} | "
                    f"SW: comm={sw['commutation']['commutation_defect_mean']:.4f} "
                    f"Brier_v3={sw['axis4_calibration_and_uncertainty']['exact_brier_v3']:.4f} "
                    f"trans={sw['axis3_factual_preservation']['transition_counts']}"
                )

    if blc21_audit is not None and "blc21_npu_dual_quads_audit" in blc21_audit:
        print("  Part 2B (BLC-21 Dual-NPU 4-Axis Audit):")
        for mkey, md in blc21_audit["blc21_npu_dual_quads_audit"]["models_four_axes"].items():
            print(
                f"    {mkey:18s} | AUROC={md['axis1_counterfactual_direction']['auroc']:.4f} "
                f"dFlip={md['axis1_counterfactual_direction']['mean_delta_p_flip']:+.5f} "
                f"RewDrift={md['axis2_paraphrase_rewrite_invariance']['mean_rewrite_prob_drift_abs']:.5f} "
                f"M_SNR={md['axis2_paraphrase_rewrite_invariance']['mean_invariance_M_SNR']:+.5f} "
                f"Brier16={md['axis4_calibration_and_uncertainty']['play_level_brier_16plays']:.4f} "
                f"ECE={md['axis4_calibration_and_uncertainty']['play_level_ece_5bin']:.4f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
