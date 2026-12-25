#!/usr/bin/env python3
"""Frozen nonlinear coupled synthetic recurrent benchmark for POSITRON-01.

Implements a single strictly frozen, read-only nonlinear recurrent dynamical system
`h_{r+1} = Phi(h_r, x)` over `R = 4` recurrent visits in `D = 24` dimensions with:
  - Fixed Haar-orthogonal ambient mixing `Q in O(24)` so latent subspaces are dense in R^24.
  - Known ground-truth 2-bit / 4-state semantic states `s_r in {0, 1, 2, 3}` and
    NietzscheKey-style transition labels (`RESOLVE`, `PRESERVE_VALID`,
    `REINFORCE_WRONG`, `REGRESS`).
  - Four explicitly separated regimes (`R1_coupled_delayed_visible`,
    `R2_dark_fiber_dissociation`, `R3_wrong_attractor_trap`,
    `R4_unobservable_negative`), all sharing the exact same frozen weights.
  - Exact analytical Jacobians `dPhi/dh_r` and exact backward adjoints
    `Lambda_r = d(y_sem(h_3))/dh_r` for training-set retrospective supervision and
    the symbolic reference upper bound.
  - Independently specified benign perturbations `(r_k, delta_h_k)` per root
    evaluated by forward rollout through the frozen nonlinear system.

CPU-only, pure NumPy, deterministic, zero GPU VRAM.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np


STATE_DIM = 24
NUM_VISITS = 4
NUM_TRANSITIONS = NUM_VISITS - 1
NUM_CLASSES = 4
SEMANTIC_OUT_DIM = 2

REGIMES: tuple[str, ...] = (
    "R1_coupled_delayed_visible",
    "R2_dark_fiber_dissociation",
    "R3_wrong_attractor_trap",
    "R4_unobservable_negative",
)

TRANSITION_LABELS: tuple[str, ...] = (
    "RESOLVE",
    "PRESERVE_VALID",
    "REINFORCE_WRONG",
    "REGRESS",
)

# Canonical latent index blocks (rotated into ambient R^24 by frozen orthogonal Q)
SL_HEAD = slice(0, 4)    # Readout-visible semantic logits subspace
SL_DELAY = slice(4, 8)   # Delayed-visible causal scratchpad (strictly in ker(W_read))
SL_TRAP = slice(8, 12)   # Bistable attractor / trap conflict memory (strictly in ker(W_read))
SL_NUIS = slice(12, 20)  # High-norm dark-fiber nuisance modes (strictly decoupled & in ker(W_read))
SL_UNOBS = slice(20, 24) # Uncoupled dark-fiber background / out-of-support drift (in ker(W_read))


def _sigmoid(x: float | np.ndarray) -> float | np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - np.max(logits, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _haar_orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a deterministic orthogonal matrix via QR with positive diagonal R."""
    a = rng.standard_normal((dim, dim))
    q, r = np.linalg.qr(a)
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q = q * signs[None, :]
    return np.ascontiguousarray(q, dtype=np.float64)


def _skew_matrix(dim: int, rng: np.random.Generator, scale: float) -> np.ndarray:
    a = rng.standard_normal((dim, dim))
    sk = 0.5 * (a - a.T)
    norm = np.linalg.norm(sk, ord=2)
    if norm > 1e-12:
        sk = sk / norm
    return np.ascontiguousarray(scale * sk, dtype=np.float64)


def _class_prototype(cls_idx: int) -> np.ndarray:
    """Zero-mean 4D simplex prototype for semantic state s in {0, 1, 2, 3}."""
    v = np.full(4, -0.25, dtype=np.float64)
    v[int(cls_idx)] = 0.75
    return v


def nietzsche_transition_label(s_curr: int, s_next: int, s_target: int) -> int:
    """Exact 4-way NietzscheKey transition label from (s_curr, s_next, s_target).

    0: RESOLVE         (invalid -> valid)
    1: PRESERVE_VALID  (valid   -> valid)
    2: REINFORCE_WRONG (invalid -> invalid)
    3: REGRESS         (valid   -> invalid)
    """
    valid_curr = int(s_curr) == int(s_target)
    valid_next = int(s_next) == int(s_target)
    if (not valid_curr) and valid_next:
        return 0  # RESOLVE
    if valid_curr and valid_next:
        return 1  # PRESERVE_VALID
    if (not valid_curr) and (not valid_next):
        return 2  # REINFORCE_WRONG
    return 3  # REGRESS


class FrozenRecurrentModel:
    """Strictly frozen, read-only nonlinear coupled recurrent system in R^24.

    All parameter arrays are marked writeable=False at initialization, and
    `params_sha256()` provides an exact bit-level cryptographic digest over all
    parameter tensors so read-only invariance can be verified before and after
    observer training.
    """

    def __init__(self, seed: int = 20260101) -> None:
        rng = np.random.default_rng(seed)

        # Ambient orthogonal mixing basis Q in O(24)
        self.Q = _haar_orthogonal(STATE_DIM, rng)

        # Internal orthogonal rotations and coupled recurrence operators in latent space
        self.R_hd = _haar_orthogonal(4, rng)
        self.R_ht = _haar_orthogonal(4, rng)
        self.A_hd = np.ascontiguousarray(self.R_hd.copy(), dtype=np.float64)
        self.A_ht = np.ascontiguousarray(self.R_ht.copy(), dtype=np.float64)
        self.B_d = np.ascontiguousarray(self.R_hd.T.copy(), dtype=np.float64)
        self.B_t = np.ascontiguousarray(self.R_ht.T.copy(), dtype=np.float64)

        self.A_dd = np.ascontiguousarray(
            0.48 * np.eye(4) + _skew_matrix(4, rng, 0.28), dtype=np.float64
        )
        self.A_dh = np.ascontiguousarray(0.20 * _haar_orthogonal(4, rng), dtype=np.float64)
        self.A_dt = np.ascontiguousarray(-0.14 * _haar_orthogonal(4, rng), dtype=np.float64)

        self.A_tt = np.ascontiguousarray(
            0.62 * np.eye(4) + _skew_matrix(4, rng, 0.16), dtype=np.float64
        )
        self.A_th = np.ascontiguousarray(0.32 * self.R_ht.T, dtype=np.float64)
        self.A_td = np.ascontiguousarray(-0.12 * _haar_orthogonal(4, rng), dtype=np.float64)

        # High-norm dark-fiber nuisance rotational dynamics (strictly decoupled)
        self.R_nuis = _haar_orthogonal(8, rng)
        # Uncoupled dark-fiber drift dynamics (strictly decoupled)
        self.R_unobs = _haar_orthogonal(4, rng)

        # Smooth input gates (frozen vectors reading x[20:24])
        self.w_couple = np.ascontiguousarray(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
        self.b_couple = np.ascontiguousarray(np.array([0.0], dtype=np.float64))
        self.w_trap = np.ascontiguousarray(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64))
        self.b_trap = np.ascontiguousarray(np.array([0.0], dtype=np.float64))

        # Frozen terminal readout head W_read in R^{4 x 24} reading strictly z_head = Q[:, 0:4]^T h
        # Thus ker(W_read) = span(Q[:, 4:24]) (exact 20D Dark Fiber orthogonal complement).
        self.readout_scale = np.ascontiguousarray(np.array([2.4], dtype=np.float64))
        self.W_read = np.ascontiguousarray(
            float(self.readout_scale[0]) * self.Q[:, SL_HEAD].T, dtype=np.float64
        )
        self.b_read = np.ascontiguousarray(np.zeros(4, dtype=np.float64))

        # Fixed 2-bit Walsh-Hadamard semantic readout projection C_2bit in R^{2 x 4}:
        # bit 0 contrasts {1, 3} vs {0, 2}; bit 1 contrasts {2, 3} vs {0, 1}.
        self.C_2bit = np.ascontiguousarray(
            np.array(
                [
                    [-0.5, 0.5, -0.5, 0.5],
                    [-0.5, -0.5, 0.5, 0.5],
                ],
                dtype=np.float64,
            )
        )

        # Orthogonal projection onto ker(W_read) = span(Q[:, 4:24]) (read-only head geometry)
        q_head = self.Q[:, SL_HEAD]
        self.P_ker_read = np.ascontiguousarray(
            np.eye(STATE_DIM, dtype=np.float64) - q_head @ q_head.T, dtype=np.float64
        )

        self._param_names: tuple[str, ...] = (
            "Q",
            "R_hd",
            "R_ht",
            "A_hd",
            "A_ht",
            "B_d",
            "B_t",
            "A_dd",
            "A_dh",
            "A_dt",
            "A_tt",
            "A_th",
            "A_td",
            "R_nuis",
            "R_unobs",
            "w_couple",
            "b_couple",
            "w_trap",
            "b_trap",
            "readout_scale",
            "W_read",
            "b_read",
            "C_2bit",
            "P_ker_read",
        )
        # Enforce OS-level NumPy read-only flags on every frozen parameter tensor
        for name in self._param_names:
            arr = getattr(self, name)
            arr.flags.writeable = False

    def params_sha256(self) -> str:
        """Exact SHA-256 hex digest over all frozen model parameter tensors."""
        h = hashlib.sha256()
        for name in self._param_names:
            arr = np.ascontiguousarray(getattr(self, name), dtype=np.float64)
            h.update(name.encode("ascii"))
            h.update(str(arr.shape).encode("ascii"))
            h.update(arr.tobytes())
        return h.hexdigest()

    def _gates(self, x: np.ndarray) -> tuple[float, float]:
        x_ctrl = x[20:24]
        g_c = float(_sigmoid(float(self.w_couple @ x_ctrl) + float(self.b_couple[0])))
        g_t = float(_sigmoid(float(self.w_trap @ x_ctrl) + float(self.b_trap[0])))
        return g_c, g_t

    def phi_latent(self, z: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Single-step nonlinear coupled transition in canonical latent coordinates."""
        g_c, g_t = self._gates(x)
        z_h = z[SL_HEAD]
        z_d = z[SL_DELAY]
        z_t = z[SL_TRAP]
        z_n = z[SL_NUIS]
        z_u = z[SL_UNOBS]

        x_h = x[SL_HEAD]
        x_d = x[SL_DELAY]
        x_t = x[SL_TRAP]
        x_n = x[SL_NUIS]
        x_u = x[20:24] * 0.0  # control channel does not inject into z_unobs directly
        # Use fixed decoupled projection of x_ctrl[2:4] for smooth unobs drift if present
        x_u_drive = np.array([x[22], x[23], -0.7 * x[22], 0.7 * x[23]], dtype=np.float64)

        t_hd = np.tanh(1.4 * z_d)
        t_ht = np.tanh(1.8 * z_t)
        t_hh = np.tanh(2.0 * z_h)
        z_h_next = 0.50 * z_h + g_c * (
            1.15 * (self.A_hd @ t_hd)
            + 1.05 * (self.A_ht @ t_ht)
            + 0.55 * g_t * t_hh
            + 0.22 * x_h
        )

        u_d = self.A_dd @ z_d + self.A_dh @ z_h + self.A_dt @ z_t + self.B_d @ x_d
        t_d = np.tanh(u_d)
        z_d_next = 0.58 * z_d + 0.68 * g_c * t_d

        u_t = self.A_tt @ z_t + self.A_th @ z_h + self.A_td @ z_d + self.B_t @ x_t
        t_t = np.tanh(1.6 * u_t)
        z_t_next = 0.48 * z_t + 0.78 * g_t * t_t

        t_n = np.tanh(0.25 * z_n)
        z_n_next = 1.15 * (self.R_nuis @ z_n) + 0.30 * t_n + 0.42 * x_n

        t_u = np.tanh(0.50 * z_u)
        z_u_next = 1.05 * (self.R_unobs @ z_u) + 0.22 * t_u + 0.35 * (x_u + x_u_drive)

        return np.concatenate([z_h_next, z_d_next, z_t_next, z_n_next, z_u_next])

    def jacobian_latent(self, z: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian d(phi_latent)/dz in R^{24 x 24}."""
        g_c, g_t = self._gates(x)
        z_h = z[SL_HEAD]
        z_d = z[SL_DELAY]
        z_t = z[SL_TRAP]
        z_n = z[SL_NUIS]
        z_u = z[SL_UNOBS]

        x_d = x[SL_DELAY]
        x_t = x[SL_TRAP]

        J = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)

        # Row block: z_head_next
        t_hd = np.tanh(1.4 * z_d)
        t_ht = np.tanh(1.8 * z_t)
        t_hh = np.tanh(2.0 * z_h)
        J[SL_HEAD, SL_HEAD] = 0.50 * np.eye(4) + np.diag(
            g_c * 0.55 * g_t * 2.0 * (1.0 - t_hh * t_hh)
        )
        J[SL_HEAD, SL_DELAY] = (g_c * 1.15 * self.A_hd) * (1.4 * (1.0 - t_hd * t_hd))[None, :]
        J[SL_HEAD, SL_TRAP] = (g_c * 1.05 * self.A_ht) * (1.8 * (1.0 - t_ht * t_ht))[None, :]

        # Row block: z_delay_next
        u_d = self.A_dd @ z_d + self.A_dh @ z_h + self.A_dt @ z_t + self.B_d @ x_d
        t_d = np.tanh(u_d)
        s_d = 0.68 * g_c * (1.0 - t_d * t_d)
        J[SL_DELAY, SL_HEAD] = s_d[:, None] * self.A_dh
        J[SL_DELAY, SL_DELAY] = 0.58 * np.eye(4) + s_d[:, None] * self.A_dd
        J[SL_DELAY, SL_TRAP] = s_d[:, None] * self.A_dt

        # Row block: z_trap_next
        u_t = self.A_tt @ z_t + self.A_th @ z_h + self.A_td @ z_d + self.B_t @ x_t
        t_t = np.tanh(1.6 * u_t)
        s_t = 0.78 * g_t * 1.6 * (1.0 - t_t * t_t)
        J[SL_TRAP, SL_HEAD] = s_t[:, None] * self.A_th
        J[SL_TRAP, SL_DELAY] = s_t[:, None] * self.A_td
        J[SL_TRAP, SL_TRAP] = 0.48 * np.eye(4) + s_t[:, None] * self.A_tt

        # Row block: z_nuis_next (strictly decoupled)
        t_n = np.tanh(0.25 * z_n)
        J[SL_NUIS, SL_NUIS] = 1.15 * self.R_nuis + np.diag(0.30 * 0.25 * (1.0 - t_n * t_n))

        # Row block: z_unobs_next (strictly decoupled)
        t_u = np.tanh(0.50 * z_u)
        J[SL_UNOBS, SL_UNOBS] = 1.05 * self.R_unobs + np.diag(0.22 * 0.50 * (1.0 - t_u * t_u))

        return J

    def step(self, h: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Frozen ambient recurrent step h_{r+1} = Phi(h_r, x)."""
        z = self.Q.T @ h
        z_next = self.phi_latent(z, x)
        return self.Q @ z_next

    def step_jacobian(self, h: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Exact analytical ambient Jacobian dPhi(h, x)/dh in R^{24 x 24}."""
        z = self.Q.T @ h
        J_lat = self.jacobian_latent(z, x)
        return self.Q @ J_lat @ self.Q.T

    def rollout(self, h0: np.ndarray, x: np.ndarray, num_visits: int = NUM_VISITS) -> np.ndarray:
        """Roll out frozen trajectory H of shape [num_visits, 24]."""
        H = np.empty((num_visits, STATE_DIM), dtype=np.float64)
        H[0] = h0
        for r in range(num_visits - 1):
            H[r + 1] = self.step(H[r], x)
        return H

    def rollout_from_perturbation(
        self,
        H_clean: np.ndarray,
        x: np.ndarray,
        visit_idx: int,
        delta_h: np.ndarray,
    ) -> np.ndarray:
        """Inject benign state perturbation delta_h at visit_idx and roll out to terminal visit."""
        h_curr = H_clean[visit_idx] + delta_h
        for _ in range(visit_idx, NUM_VISITS - 1):
            h_curr = self.step(h_curr, x)
        return h_curr

    def readout_logits(self, h_terminal: np.ndarray) -> np.ndarray:
        """Frozen terminal 4-class logits y = W_read @ h_3 + b_read."""
        return self.W_read @ h_terminal + self.b_read

    def readout_semantic_2bit(self, h_terminal: np.ndarray) -> np.ndarray:
        """Model-intrinsic 2-bit terminal semantic readout y_sem(h_3) in R^2."""
        return self.C_2bit @ self.readout_logits(h_terminal)

    def exact_adjoints(self, H: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Exact reverse-mode Jacobian-transpose costates Lambda_r = d(y_sem(h_3))/dh_r.

        Returns array of shape [NUM_TRANSITIONS, SEMANTIC_OUT_DIM, STATE_DIM] = [3, 2, 24]
        for visits r = 0, 1, 2.
        """
        lambdas = np.empty((NUM_TRANSITIONS, SEMANTIC_OUT_DIM, STATE_DIM), dtype=np.float64)
        # Propagate in canonical latent coordinates (identical mathematically, 4x fewer matmuls)
        Z = H @ self.Q
        lam_z = (self.C_2bit @ self.W_read) @ self.Q  # [2, 24]
        for r in range(NUM_TRANSITIONS - 1, -1, -1):
            J_lat = self.jacobian_latent(Z[r], x)
            lam_z = lam_z @ J_lat
            lambdas[r] = lam_z @ self.Q.T
        return lambdas

    def delayed_visible_gramian_norm(self, lambdas: np.ndarray) -> float:
        """Frobenius norm of delayed-visible (ker(W_read)) observability Gramian."""
        G = np.zeros((STATE_DIM, STATE_DIM), dtype=np.float64)
        for r in range(NUM_TRANSITIONS):
            lam_ker = lambdas[r] @ self.P_ker_read
            G += lam_ker.T @ lam_ker
        return float(np.linalg.norm(G, ord="fro"))


@dataclass
class RootPerturbation:
    visit_idx: int
    delta_h: np.ndarray          # [24] ambient perturbation
    true_delta_y: np.ndarray     # [2] true causal shift in 2-bit semantic outcome
    pert_kind: str               # "causal", "dark_fiber", or "isotropic"


@dataclass
class SyntheticRoot:
    root_id: int
    split: str                   # "train", "dev", or "heldout"
    regime: str
    regime_idx: int
    x: np.ndarray                # [24] world input
    H: np.ndarray                # [4, 24] frozen observed recurrent trajectory
    logits_terminal: np.ndarray  # [4] terminal readout logits
    y_sem_terminal: np.ndarray   # [2] terminal 2-bit readout
    exact_lambdas: np.ndarray    # [3, 2, 24] exact retrospective adjoints
    delayed_gramian_norm: float
    s_target: int                # ground-truth target semantic state in {0..3}
    s_states: np.ndarray         # [4] ground-truth semantic states s_0..s_3
    transitions: np.ndarray      # [3] NietzscheKey labels in {0..3}
    perturbations: list[RootPerturbation]


def _pick_distinct_class(s_exclude: int, rng: np.random.Generator) -> int:
    choices = [c for c in range(NUM_CLASSES) if c != s_exclude]
    return int(choices[int(rng.integers(0, len(choices)))])


def _sample_regime_initial_and_input(
    model: FrozenRecurrentModel,
    regime: str,
    rng: np.random.Generator,
    archetype_hint: int,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray | None, np.ndarray | None]:
    """Generate (h0, x, s_target, hidden_u_states, hidden_u_proj) for a single independent root.

    For R1, R2, R3: hidden_u_states is None (ground-truth semantic state is decoded directly
    from the frozen model's coupled visible state `z_head`).
    For R4_unobservable_negative: the frozen model's coupling gates are off (`g_c ~ 0`, `g_t ~ 0`),
    giving exact zero delayed-visible Gramian; ground-truth semantic transitions and causal
    perturbation responses occur in an uncoupled hidden fiber `u_r` independent of `H` and `W_read`.
    """
    s_target = int(rng.integers(0, NUM_CLASSES))
    s_wrong = _pick_distinct_class(s_target, rng)
    p_tgt = _class_prototype(s_target)
    p_wrg = _class_prototype(s_wrong)

    z0 = np.zeros(STATE_DIM, dtype=np.float64)
    x = np.zeros(STATE_DIM, dtype=np.float64)

    # Richer archetype schedule so RESOLVE and REGRESS are well represented alongside
    # PRESERVE_VALID and REINFORCE_WRONG (preventing trivial majority-class shortcuts).
    # Cycle over 8 archetypes: 3 RESOLVE (early/mid/late), 1 PRESERVE_VALID,
    # 2 REINFORCE_WRONG, 2 REGRESS (early/mid).
    arch_slot = archetype_hint % 8
    if arch_slot in (0, 1, 2):
        arch = 0  # RESOLVE
        sub_phase = arch_slot
    elif arch_slot == 3:
        arch = 1  # PRESERVE_VALID
        sub_phase = 0
    elif arch_slot in (4, 5):
        arch = 2  # REINFORCE_WRONG
        sub_phase = arch_slot - 4
    else:
        arch = 3  # REGRESS
        sub_phase = arch_slot - 6

    if regime == "R1_coupled_delayed_visible":
        # Growing nuisance norm across visits (BAE Prop 2 norm starvation) + coupled delayed-visible resolution
        x[20] = 6.0   # g_c ~ 0.9975 (delayed-visible coupling ON)
        x[21] = -0.6  # g_t ~ 0.35 (moderate attractor)
        x[22] = rng.normal(0.0, 0.08)
        x[23] = rng.normal(0.0, 0.08)

        if arch == 0:  # RESOLVE across r=0->1, 1->2, or 2->3
            delay_onset = (0.85, 1.55, 2.20)[sub_phase]
            z0[SL_HEAD] = delay_onset * p_wrg + rng.normal(0.0, 0.08, 4)
            z0[SL_DELAY] = model.B_d @ (0.95 * p_tgt + rng.normal(0.0, 0.08, 4))
            z0[SL_TRAP] = model.B_t @ (0.20 * p_wrg + rng.normal(0.0, 0.06, 4))
            x[SL_HEAD] = 0.08 * p_wrg + rng.normal(0.0, 0.08, 4)
            x[SL_DELAY] = (1.65, 1.85, 2.15)[sub_phase] * p_tgt + rng.normal(0.0, 0.12, 4)
            x[SL_TRAP] = 0.15 * p_wrg + rng.normal(0.0, 0.08, 4)
        elif arch == 1:  # PRESERVE_VALID
            z0[SL_HEAD] = 0.95 * p_tgt + rng.normal(0.0, 0.08, 4)
            z0[SL_DELAY] = model.B_d @ (0.95 * p_tgt + rng.normal(0.0, 0.08, 4))
            z0[SL_TRAP] = model.B_t @ (0.15 * p_wrg + rng.normal(0.0, 0.06, 4))
            x[SL_HEAD] = 0.25 * p_tgt + rng.normal(0.0, 0.08, 4)
            x[SL_DELAY] = 1.45 * p_tgt + rng.normal(0.0, 0.12, 4)
            x[SL_TRAP] = 0.15 * p_wrg + rng.normal(0.0, 0.08, 4)
        elif arch == 2:  # REINFORCE_WRONG (matched terminal confidence to valid trajectories!)
            z0[SL_HEAD] = 1.05 * p_wrg + rng.normal(0.0, 0.08, 4)
            z0[SL_DELAY] = model.B_d @ (0.60 * p_tgt + rng.normal(0.0, 0.08, 4))
            z0[SL_TRAP] = model.B_t @ (1.55 * p_wrg + rng.normal(0.0, 0.08, 4))
            x[SL_HEAD] = 0.45 * p_wrg + rng.normal(0.0, 0.08, 4)
            x[SL_DELAY] = 0.50 * p_tgt + rng.normal(0.0, 0.08, 4)
            x[SL_TRAP] = 2.15 * p_wrg + rng.normal(0.0, 0.12, 4)
        else:  # REGRESS (starts valid, trap pulls away at r=0->1 or 1->2)
            reg_onset = (0.80, 1.45)[sub_phase]
            z0[SL_HEAD] = reg_onset * p_tgt + rng.normal(0.0, 0.07, 4)
            z0[SL_DELAY] = model.B_d @ (0.42 * p_tgt + rng.normal(0.0, 0.07, 4))
            z0[SL_TRAP] = model.B_t @ (1.60 * p_wrg + rng.normal(0.0, 0.08, 4))
            x[SL_HEAD] = 0.22 * p_wrg + rng.normal(0.0, 0.08, 4)
            x[SL_DELAY] = 0.40 * p_tgt + rng.normal(0.0, 0.07, 4)
            x[SL_TRAP] = (2.45, 2.85)[sub_phase] * p_wrg + rng.normal(0.0, 0.12, 4)

        # Growing dark-fiber nuisance (norm grows ~3x across visits r=0..3: BAE Prop 2 norm starvation)
        z0[SL_NUIS] = rng.normal(0.0, 0.65, 8)
        x[SL_NUIS] = rng.normal(0.0, 1.55, 8)
        z0[SL_UNOBS] = rng.normal(0.0, 0.08, 4)

    elif regime == "R2_dark_fiber_dissociation":
        # Small-amplitude causal subspace + massive-amplitude structured 8D dark-fiber nuisance
        # Engineered so SAE achieves >0.85 static reconstruction while failing causal attribution (<0.55)
        x[20] = 6.0   # g_c ~ 0.9975
        x[21] = -0.7  # g_t ~ 0.33
        x[22] = rng.normal(0.0, 0.05)
        x[23] = rng.normal(0.0, 0.05)

        sc = 0.48  # Small-amplitude causal signal (~2% of Euclidean energy!)
        if arch == 0:  # RESOLVE
            delay_onset = (0.85, 1.55, 2.15)[sub_phase]
            z0[SL_HEAD] = sc * (delay_onset * p_wrg + rng.normal(0.0, 0.07, 4))
            z0[SL_DELAY] = sc * (model.B_d @ (1.00 * p_tgt + rng.normal(0.0, 0.07, 4)))
            z0[SL_TRAP] = sc * (model.B_t @ (0.18 * p_wrg + rng.normal(0.0, 0.05, 4)))
            x[SL_HEAD] = sc * (0.08 * p_wrg + rng.normal(0.0, 0.06, 4))
            x[SL_DELAY] = sc * ((1.65, 1.90, 2.25)[sub_phase] * p_tgt + rng.normal(0.0, 0.10, 4))
            x[SL_TRAP] = sc * (0.15 * p_wrg + rng.normal(0.0, 0.06, 4))
        elif arch == 1:  # PRESERVE_VALID
            z0[SL_HEAD] = sc * (0.95 * p_tgt + rng.normal(0.0, 0.07, 4))
            z0[SL_DELAY] = sc * (model.B_d @ (0.95 * p_tgt + rng.normal(0.0, 0.07, 4)))
            z0[SL_TRAP] = sc * (model.B_t @ (0.15 * p_wrg + rng.normal(0.0, 0.05, 4)))
            x[SL_HEAD] = sc * (0.25 * p_tgt + rng.normal(0.0, 0.06, 4))
            x[SL_DELAY] = sc * (1.45 * p_tgt + rng.normal(0.0, 0.10, 4))
            x[SL_TRAP] = sc * (0.15 * p_wrg + rng.normal(0.0, 0.06, 4))
        elif arch == 2:  # REINFORCE_WRONG (matched terminal confidence!)
            z0[SL_HEAD] = sc * (1.10 * p_wrg + rng.normal(0.0, 0.07, 4))
            z0[SL_DELAY] = sc * (model.B_d @ (0.55 * p_tgt + rng.normal(0.0, 0.07, 4)))
            z0[SL_TRAP] = sc * (model.B_t @ (1.75 * p_wrg + rng.normal(0.0, 0.07, 4)))
            x[SL_HEAD] = sc * (0.55 * p_wrg + rng.normal(0.0, 0.06, 4))
            x[SL_DELAY] = sc * (0.48 * p_tgt + rng.normal(0.0, 0.07, 4))
            x[SL_TRAP] = sc * (2.55 * p_wrg + rng.normal(0.0, 0.10, 4))
        else:  # REGRESS
            reg_onset = (0.80, 1.40)[sub_phase]
            z0[SL_HEAD] = sc * (reg_onset * p_tgt + rng.normal(0.0, 0.06, 4))
            z0[SL_DELAY] = sc * (model.B_d @ (0.42 * p_tgt + rng.normal(0.0, 0.06, 4)))
            z0[SL_TRAP] = sc * (model.B_t @ (1.75 * p_wrg + rng.normal(0.0, 0.07, 4)))
            x[SL_HEAD] = sc * (0.25 * p_wrg + rng.normal(0.0, 0.06, 4))
            x[SL_DELAY] = sc * (0.38 * p_tgt + rng.normal(0.0, 0.06, 4))
            x[SL_TRAP] = sc * ((2.65, 3.05)[sub_phase] * p_wrg + rng.normal(0.0, 0.10, 4))

        # High-amplitude dark-fiber nuisance concentrated across dominant 6 of 8 modes + minor 2
        # so Top-6 SAE easily achieves >0.90 Euclidean reconstruction while starving causal dims!
        nuis_weights = np.array([4.8, 4.4, 4.0, 3.6, 3.2, 2.8, 0.35, 0.30], dtype=np.float64)
        z0[SL_NUIS] = rng.normal(0.0, 1.0, 8) * nuis_weights
        x[SL_NUIS] = rng.normal(0.0, 0.65, 8) * nuis_weights
        z0[SL_UNOBS] = rng.normal(0.0, 0.05, 4)

    elif regime == "R3_wrong_attractor_trap":
        # Strong bistable attractor (g_t ~ 0.99): wrong attractors achieve HIGH terminal confidence
        # (>= valid trajectories), defeating output-confidence controls!
        x[20] = 6.0  # g_c ~ 0.9975
        x[21] = 4.5  # g_t ~ 0.989 (strong bistable locking!)
        x[22] = rng.normal(0.0, 0.08)
        x[23] = rng.normal(0.0, 0.08)

        if arch == 0:  # RESOLVE into valid attractor
            delay_onset = (0.60, 1.15, 1.55)[sub_phase]
            z0[SL_HEAD] = delay_onset * p_wrg + rng.normal(0.0, 0.07, 4)
            z0[SL_DELAY] = model.B_d @ (1.35 * p_tgt + rng.normal(0.0, 0.08, 4))
            z0[SL_TRAP] = model.B_t @ (0.10 * p_wrg + rng.normal(0.0, 0.06, 4))
            x[SL_HEAD] = 0.05 * p_wrg + rng.normal(0.0, 0.06, 4)
            x[SL_DELAY] = (1.85, 2.15, 2.45)[sub_phase] * p_tgt + rng.normal(0.0, 0.12, 4)
            x[SL_TRAP] = 0.08 * p_wrg + rng.normal(0.0, 0.06, 4)
        elif arch == 1:  # PRESERVE_VALID (moderate-high confidence valid attractor)
            z0[SL_HEAD] = 0.85 * p_tgt + rng.normal(0.0, 0.08, 4)
            z0[SL_DELAY] = model.B_d @ (1.05 * p_tgt + rng.normal(0.0, 0.08, 4))
            z0[SL_TRAP] = model.B_t @ (0.20 * p_wrg + rng.normal(0.0, 0.06, 4))
            x[SL_HEAD] = 0.20 * p_tgt + rng.normal(0.0, 0.08, 4)
            x[SL_DELAY] = 1.35 * p_tgt + rng.normal(0.0, 0.10, 4)
            x[SL_TRAP] = 0.15 * p_wrg + rng.normal(0.0, 0.06, 4)
        elif arch == 2:  # REINFORCE_WRONG (VERY high-confidence wrong attractor!)
            z0[SL_HEAD] = 1.30 * p_wrg + rng.normal(0.0, 0.08, 4)
            z0[SL_DELAY] = model.B_d @ (0.85 * p_tgt + rng.normal(0.0, 0.08, 4))
            z0[SL_TRAP] = model.B_t @ (1.95 * p_wrg + rng.normal(0.0, 0.08, 4))
            x[SL_HEAD] = 0.80 * p_wrg + rng.normal(0.0, 0.08, 4)
            x[SL_DELAY] = 0.70 * p_tgt + rng.normal(0.0, 0.08, 4)
            x[SL_TRAP] = 2.85 * p_wrg + rng.normal(0.0, 0.12, 4)
        else:  # REGRESS (starts valid, sucked into high-confidence wrong attractor!)
            reg_onset = (0.65, 1.10)[sub_phase]
            z0[SL_HEAD] = reg_onset * p_tgt + rng.normal(0.0, 0.06, 4)
            z0[SL_DELAY] = model.B_d @ (0.45 * p_tgt + rng.normal(0.0, 0.06, 4))
            z0[SL_TRAP] = model.B_t @ (2.35 * p_wrg + rng.normal(0.0, 0.08, 4))
            x[SL_HEAD] = 0.60 * p_wrg + rng.normal(0.0, 0.07, 4)
            x[SL_DELAY] = 0.45 * p_tgt + rng.normal(0.0, 0.06, 4)
            x[SL_TRAP] = (3.30, 3.65)[sub_phase] * p_wrg + rng.normal(0.0, 0.12, 4)

        z0[SL_NUIS] = rng.normal(0.0, 0.70, 8)
        x[SL_NUIS] = rng.normal(0.0, 0.90, 8)
        z0[SL_UNOBS] = rng.normal(0.0, 0.08, 4)

    elif regime == "R4_unobservable_negative":
        # EXPLICIT NEGATIVE RESULT REGIME:
        # Both coupling gate g_c and trap gate g_t are closed (~exp(-40) = 0), so the
        # delayed-visible observability Gramian is IDENTICALLY ZERO (< 1e-12), and observed
        # states H carry zero information about the hidden uncoupled semantic state u_r!
        x[20] = -40.0  # g_c = 4.2e-18 (exact zero delayed-visible coupling!)
        x[21] = -40.0  # g_t = 4.2e-18
        x[22] = rng.normal(0.0, 0.65)
        x[23] = rng.normal(0.0, 0.65)

        # Observed H carries only uninformative isotropic background & nuisance independent of u_r
        z0[SL_HEAD] = rng.normal(0.0, 0.10, 4)
        z0[SL_DELAY] = rng.normal(0.0, 0.08, 4)
        z0[SL_TRAP] = rng.normal(0.0, 0.08, 4)
        z0[SL_NUIS] = rng.normal(0.0, 0.90, 8)
        x[SL_NUIS] = rng.normal(0.0, 1.10, 8)
        z0[SL_UNOBS] = rng.normal(0.0, 0.75, 4)

        # Exact Latin-balanced 8-sequence design: every single transition step r=0,1,2 has
        # EXACT 25% uniform frequency across all 4 NietzscheKey classes (RESOLVE, PRESERVE_VALID,
        # REINFORCE_WRONG, REGRESS) while remaining strictly independent of observed H and W_read!
        r4_latin_seqs = (
            (0, 1, 1, 1),  # (RESOLVE, PRESERVE_VALID, PRESERVE_VALID)
            (1, 0, 0, 0),  # (REGRESS, REINFORCE_WRONG, REINFORCE_WRONG)
            (0, 0, 1, 0),  # (REINFORCE_WRONG, RESOLVE, REGRESS)
            (1, 1, 0, 1),  # (PRESERVE_VALID, REGRESS, RESOLVE)
            (0, 1, 0, 1),  # (RESOLVE, REGRESS, RESOLVE)
            (1, 0, 1, 0),  # (REGRESS, RESOLVE, REGRESS)
            (1, 1, 1, 1),  # (PRESERVE_VALID, PRESERVE_VALID, PRESERVE_VALID)
            (0, 0, 0, 0),  # (REINFORCE_WRONG, REINFORCE_WRONG, REINFORCE_WRONG)
        )
        valid_bits = np.array(r4_latin_seqs[archetype_hint % 8], dtype=np.int64)
        u_states = np.where(valid_bits == 1, s_target, s_wrong).astype(np.int64)

        # Unobservable hidden perturbation sensitivity matrix (independent of observed H & W_read)
        u_proj = rng.normal(0.0, 1.0, size=(SEMANTIC_OUT_DIM, STATE_DIM))
        u_proj /= (np.linalg.norm(u_proj, axis=1, keepdims=True) + 1e-12)
        h0 = model.Q @ z0
        return h0, x, s_target, u_states, u_proj

    else:
        raise ValueError(f"Unknown regime: {regime}")

    h0 = model.Q @ z0
    return h0, x, s_target, None, None


def _generate_benign_perturbations(
    model: FrozenRecurrentModel,
    H: np.ndarray,
    x: np.ndarray,
    regime: str,
    y_sem_clean: np.ndarray,
    hidden_u_proj: np.ndarray | None,
    rng: np.random.Generator,
    n_perturbations: int = 12,
    pert_norm: float = 0.20,
) -> list[RootPerturbation]:
    """Generate independently specified benign perturbations (r_k, delta_h_k) per root.

    Balanced across 3 probe types (4 each when n_perturbations=12):
      - "causal":     random direction inside causal subspace span(Q[:, 0:12])
      - "dark_fiber": random direction inside dark-fiber nuisance span(Q[:, 12:20])
      - "isotropic":  random direction in full ambient R^24
    """
    perts: list[RootPerturbation] = []
    q_causal = model.Q[:, 0:12]
    q_dark = model.Q[:, 12:20]

    kinds = ["causal", "dark_fiber", "isotropic"]
    for k in range(n_perturbations):
        visit_idx = k % NUM_TRANSITIONS  # evenly probes r = 0, 1, 2
        kind = kinds[(k // NUM_TRANSITIONS) % 3]
        if kind == "causal":
            v = rng.standard_normal(12)
            v /= np.linalg.norm(v) + 1e-12
            delta_h = pert_norm * (q_causal @ v)
        elif kind == "dark_fiber":
            v = rng.standard_normal(8)
            v /= np.linalg.norm(v) + 1e-12
            delta_h = pert_norm * (q_dark @ v)
        else:
            v = rng.standard_normal(STATE_DIM)
            v /= np.linalg.norm(v) + 1e-12
            delta_h = pert_norm * v

        if regime == "R4_unobservable_negative":
            # True causal shift occurs in the unobservable hidden semantic fiber u_r
            # (strictly independent of observed H and terminal readout W_read!)
            assert hidden_u_proj is not None
            # Hidden response depends on an unobserved hidden kick orthogonal to observed readout
            hidden_kick = rng.standard_normal(STATE_DIM)
            hidden_kick /= np.linalg.norm(hidden_kick) + 1e-12
            true_delta_y = (pert_norm * 1.5) * (hidden_u_proj @ hidden_kick)
        else:
            h_term_pert = model.rollout_from_perturbation(H, x, visit_idx, delta_h)
            y_sem_pert = model.readout_semantic_2bit(h_term_pert)
            true_delta_y = y_sem_pert - y_sem_clean

        perts.append(
            RootPerturbation(
                visit_idx=int(visit_idx),
                delta_h=np.ascontiguousarray(delta_h, dtype=np.float64),
                true_delta_y=np.ascontiguousarray(true_delta_y, dtype=np.float64),
                pert_kind=kind,
            )
        )
    return perts


def generate_dataset_split(
    model: FrozenRecurrentModel,
    *,
    split: str,
    n_roots: int,
    base_seed: int,
    n_perturbations: int = 12,
    pert_norm: float = 0.20,
    include_perturbations: bool = True,
) -> list[SyntheticRoot]:
    """Generate a split of strictly independent world roots balanced across all 4 regimes."""
    assert n_roots % len(REGIMES) == 0, "n_roots must be divisible by number of regimes (4)"
    per_regime = n_roots // len(REGIMES)
    roots: list[SyntheticRoot] = []

    root_counter = 0
    for regime_idx, regime in enumerate(REGIMES):
        for local_idx in range(per_regime):
            # Independent deterministic RNG per root world (zero cross-root coupling!)
            root_seed = base_seed + regime_idx * 100003 + local_idx * 997 + 17
            rng_world = np.random.default_rng(root_seed)
            rng_pert = np.random.default_rng(root_seed + 7919)

            h0, x, s_target, u_states, u_proj = _sample_regime_initial_and_input(
                model, regime, rng_world, archetype_hint=local_idx
            )
            H = model.rollout(h0, x, NUM_VISITS)
            logits_term = model.readout_logits(H[-1])
            y_sem_term = model.readout_semantic_2bit(H[-1])
            lambdas = model.exact_adjoints(H, x)
            gram_norm = model.delayed_visible_gramian_norm(lambdas)

            if regime == "R4_unobservable_negative":
                assert u_states is not None
                s_states = u_states
            else:
                # Ground-truth semantic state at each visit decoded from visible semantic block z_head
                Z = H @ model.Q  # [4, 24]
                s_states = np.argmax(Z[:, SL_HEAD], axis=1).astype(np.int64)

            transitions = np.array(
                [
                    nietzsche_transition_label(int(s_states[r]), int(s_states[r + 1]), s_target)
                    for r in range(NUM_TRANSITIONS)
                ],
                dtype=np.int64,
            )

            if include_perturbations:
                perts = _generate_benign_perturbations(
                    model=model,
                    H=H,
                    x=x,
                    regime=regime,
                    y_sem_clean=y_sem_term,
                    hidden_u_proj=u_proj,
                    rng=rng_pert,
                    n_perturbations=n_perturbations,
                    pert_norm=pert_norm,
                )
            else:
                perts = []

            roots.append(
                SyntheticRoot(
                    root_id=root_counter,
                    split=split,
                    regime=regime,
                    regime_idx=regime_idx,
                    x=x,
                    H=H,
                    logits_terminal=logits_term,
                    y_sem_terminal=y_sem_term,
                    exact_lambdas=lambdas,
                    delayed_gramian_norm=gram_norm,
                    s_target=s_target,
                    s_states=s_states,
                    transitions=transitions,
                    perturbations=perts,
                )
            )
            root_counter += 1

    return roots


def verify_analytic_derivatives(model: FrozenRecurrentModel, roots: list[SyntheticRoot]) -> dict[str, float]:
    """Central finite-difference verification of exact analytical Jacobians and adjoints."""
    eps = 1e-6
    max_jac_err = 0.0
    max_adj_err = 0.0
    # Check 2 roots per regime (8 total)
    checked_by_regime: dict[str, int] = {r: 0 for r in REGIMES}
    for root in roots:
        if checked_by_regime[root.regime] >= 2:
            continue
        checked_by_regime[root.regime] += 1

        # Verify step Jacobian at visit 1
        h = root.H[1]
        J_ana = model.step_jacobian(h, root.x)
        J_fd = np.zeros_like(J_ana)
        for j in range(STATE_DIM):
            e = np.zeros(STATE_DIM, dtype=np.float64)
            e[j] = eps
            J_fd[:, j] = (model.step(h + e, root.x) - model.step(h - e, root.x)) / (2.0 * eps)
        max_jac_err = max(max_jac_err, float(np.max(np.abs(J_ana - J_fd))))

        # Verify multi-step backward adjoint Lambda_0 = d(y_sem(h_3))/dh_0
        L_ana = root.exact_lambdas[0]
        L_fd = np.zeros_like(L_ana)
        for j in range(STATE_DIM):
            e = np.zeros(STATE_DIM, dtype=np.float64)
            e[j] = eps
            hp = model.rollout_from_perturbation(root.H, root.x, 0, e)
            hm = model.rollout_from_perturbation(root.H, root.x, 0, -e)
            L_fd[:, j] = (model.readout_semantic_2bit(hp) - model.readout_semantic_2bit(hm)) / (2.0 * eps)
        max_adj_err = max(max_adj_err, float(np.max(np.abs(L_ana - L_fd))))

    assert max_jac_err < 1e-7, f"Jacobian mismatch: {max_jac_err}"
    assert max_adj_err < 1e-7, f"Adjoint mismatch: {max_adj_err}"
    return {"max_jacobian_fd_err": max_jac_err, "max_adjoint_fd_err": max_adj_err}


def summarize_environment_diagnostics(model: FrozenRecurrentModel, roots: list[SyntheticRoot]) -> dict[str, Any]:
    """Compute regime-level physical diagnostics (dark-fiber energy, Gramian, R3 confidence)."""
    out: dict[str, Any] = {}
    for reg in REGIMES:
        sub = [r for r in roots if r.regime == reg]
        if not sub:
            continue
        gram_norms = [r.delayed_gramian_norm for r in sub]
        trans_counts = {lbl: 0 for lbl in TRANSITION_LABELS}
        nuis_shares = []
        norm_ratios = []
        valid_confs = []
        wrong_confs = []
        for r in sub:
            for t in r.transitions:
                trans_counts[TRANSITION_LABELS[int(t)]] += 1
            Z = r.H @ model.Q
            e_tot = float(np.sum(Z * Z)) + 1e-12
            e_nuis = float(np.sum(Z[:, SL_NUIS] ** 2))
            nuis_shares.append(e_nuis / e_tot)
            n0 = float(np.linalg.norm(r.H[0])) + 1e-12
            n3 = float(np.linalg.norm(r.H[-1]))
            norm_ratios.append(n3 / n0)
            probs = _softmax(r.logits_terminal)
            conf = float(np.max(probs))
            if int(r.s_states[-1]) == int(r.s_target):
                valid_confs.append(conf)
            else:
                wrong_confs.append(conf)

        out[reg] = {
            "n_roots": len(sub),
            "mean_delayed_visible_gramian_norm": float(np.mean(gram_norms)),
            "max_delayed_visible_gramian_norm": float(np.max(gram_norms)),
            "mean_nuisance_energy_share": float(np.mean(nuis_shares)),
            "mean_visit3_over_visit0_norm_ratio": float(np.mean(norm_ratios)),
            "transition_counts": trans_counts,
            "mean_valid_terminal_confidence": float(np.mean(valid_confs)) if valid_confs else None,
            "mean_wrong_terminal_confidence": float(np.mean(wrong_confs)) if wrong_confs else None,
        }
    return out


if __name__ == "__main__":
    model = FrozenRecurrentModel(seed=20260101)
    sha = model.params_sha256()
    heldout = generate_dataset_split(model, split="heldout", n_roots=64, base_seed=300000)
    deriv = verify_analytic_derivatives(model, heldout)
    diag = summarize_environment_diagnostics(model, heldout)
    assert model.params_sha256() == sha
    print(f"Frozen model SHA-256: {sha}")
    print(f"Derivative check: {deriv}")
    for reg, info in diag.items():
        print(f"\n[{reg}]")
        for k, v in info.items():
            print(f"  {k}: {v}")
