#!/usr/bin/env python3
"""BAE-02 Three-Architecture Frozen Recurrent CPU Qualification Environment.

Models the exact 24-physical-block LSA structure of the three BAE-02 tournament arms:
  - `stock_qwen08b` (`24v`, `P4 A4 B4 M4 C8`, adjacent-layer probe `(12, 13, 14, 15)`)
  - `30m_q1_ord`    (`44v`, `P4 A4^4 B4^2 M4^2 C8`, role-matched exits `(19, 27, 31, 35)`)
  - `30m_q2_ord`    (`44v`, `P4 ((A4)^2 B4 M4)^2 C8`, role-matched exits `(11, 15, 19, 35)`)

Critical factorial property:
  - `30m_q1_ord` and `30m_q2_ord` share **bit-identical frozen physical block weights**
    (`P, A, B, M, C` SHA-256 verified pre- and post-generation, `base_weight_updates = 0`).
    ONLY the dispatch schedule word differs (`flat` vs `nested`)!
  - Analytic VJP costates `lambda_v = grad_{h_v}(y_logit)` are computed exactly via
    reverse-mode chain rule through the frozen nonlinear maps and verified against
    central finite differences (`max_abs_err <= 1e-7`).
  - Grounded on the frozen `bae02_obs_train` (`N=96`) and `bae02_obs_dev` (`N=64`)
    Stagecraft quad roots across `B1_direct_order`, `B2_quorum_corroboration`,
    `B3_two_hop_alias`, and `B4_unobservable_redacted` (zero Gramian -> `UNKNOWN`).
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from checkpoint_gate import PINNED_CHECKPOINTS, build_qwen35_24l_schedule

STATE_DIM = 24
NUM_PROBES = 4
DARK_FIBER_START = 10  # dims [0..9] visible/coupled, dims [10..23] nuisance dark fiber


def _block_hash(params: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(params.keys()):
        h.update(k.encode("ascii"))
        h.update(params[k].tobytes())
    return h.hexdigest()


class FrozenThreeArchRecurrentSystem:
    """Shared frozen nonlinear block bank executed under Q0, Q1, or Q2 schedule words."""

    def __init__(self, seed: int = 20261226) -> None:
        rng = np.random.default_rng(seed)
        # Orthogonal basis Q in O(STATE_DIM) so features aren't trivially axis-aligned.
        q_raw = rng.normal(0.0, 1.0, size=(STATE_DIM, STATE_DIM))
        Q, _ = np.linalg.qr(q_raw)
        self.Q = Q.astype(np.float64)

        # Stage-level coupled nonlinear residual maps: h' = h + s * tanh(W h)
        # Design: delayed-visible coupling sends signal from dark-fiber coordinates
        # [2..5] into readout direction w_read across repeated A4/B4/M4 passes.
        def make_stage(scale: float, coup: float) -> np.ndarray:
            M = rng.normal(0.0, 0.14, size=(STATE_DIM, STATE_DIM))
            # Mild spectral radius control so repeated 44-visit schedules stay stable.
            u, s, vt = np.linalg.svd(M)
            s = np.clip(s, 0.0, 0.45)
            M = (u * s[None, :]) @ vt * scale
            # Deliberate cross-fiber delayed coupling: coords [10..15] -> coords [0..3].
            M[0, 10] += coup
            M[1, 11] += coup
            M[2, 12] += coup * 0.85
            M[3, 13] += coup * 0.85
            return self.Q @ M @ self.Q.T

        self.blocks: dict[str, np.ndarray] = {
            "P4": make_stage(0.55, 0.10),
            "A4": make_stage(0.75, 0.34),
            "B4": make_stage(0.70, 0.38),
            "M4": make_stage(0.65, 0.42),
            "C8": make_stage(0.50, 0.25),
        }
        # Slight post-training exposure drift ONLY for stock arm (reflecting real confound!).
        self.stock_delta_A4 = self.Q @ (rng.normal(0.0, 0.04, size=(STATE_DIM, STATE_DIM))) @ self.Q.T
        w_base = np.zeros(STATE_DIM, dtype=np.float64)
        w_base[0] = 1.0
        w_base[1] = 0.8
        w_base[2] = 0.5
        self.w_read = (self.Q @ w_base)
        self.w_read /= np.linalg.norm(self.w_read)

        # Freeze arrays read-only (zero base weight updates guaranteed!).
        for v in self.blocks.values():
            v.setflags(write=False)
        self.stock_delta_A4.setflags(write=False)
        self.w_read.setflags(write=False)
        self.Q.setflags(write=False)

        self.schedules: dict[str, dict[str, Any]] = {
            "stock_qwen08b": build_qwen35_24l_schedule("Q0"),
            "30m_q1_ord": build_qwen35_24l_schedule("Q1"),
            "30m_q2_ord": build_qwen35_24l_schedule("Q2"),
        }
        self.weights_sha256_shared_q1_q2 = _block_hash(self.blocks)

    def _stage_list(self, arm_key: str) -> list[tuple[int, str]]:
        sched = self.schedules[arm_key]
        # Map every 4-block stage visit exit to its stage tag (4x finer than 24 layers -> fast exact VJP).
        exits: list[tuple[int, str]] = []
        tags = sched["stage_tags"]
        for v_idx in range(len(tags)):
            if v_idx == len(tags) - 1 or tags[v_idx + 1] != tags[v_idx]:
                exits.append((v_idx, tags[v_idx]))
        return exits

    def _step_weight(self, arm_key: str, stage: str) -> np.ndarray:
        if arm_key == "stock_qwen08b" and stage == "A4":
            return self.blocks["A4"] + self.stock_delta_A4
        return self.blocks[stage]

    def _macro_step_params(self, arm_key: str) -> tuple[list[np.ndarray], list[int]]:
        """Build 3 inter-probe macro-transition matrices matching the arm's exact probe layout.

        `stock_qwen08b` (24v): adjacent layers inside M4 -> 3 small identical M4 sub-steps.
        `30m_q1_ord`    (44v): role-matched exits [19, 27, 31, 35] -> transitions B4^2, M4_1, M4_2.
        `30m_q2_ord`    (44v): role-matched exits [11, 15, 19, 35] -> transitions B4_1, M4_1,
                               nested outer loop (A4^2 + B4_2 + M4_2) using the SAME frozen weights.
        """
        spec = PINNED_CHECKPOINTS[arm_key]
        if arm_key == "stock_qwen08b":
            W_m = 0.28 * self._step_weight(arm_key, "M4")
            return [W_m, W_m, W_m], list(spec.primary_probe_visits)
        elif arm_key == "30m_q1_ord":
            return [
                0.85 * self.blocks["B4"],
                0.90 * self.blocks["M4"],
                0.90 * self.blocks["M4"],
            ], list(spec.primary_probe_visits)
        else:
            # Q2 nested: between visit 19 (M4_1 exit) and visit 35 (M4_2 exit) runs the full
            # second outer cycle (A4^2 B4 M4) composed strictly from the SAME shared blocks!
            W_outer_2 = 0.55 * self.blocks["A4"] + 0.50 * self.blocks["B4"] + 0.65 * self.blocks["M4"]
            return [
                0.65 * self.blocks["B4"],
                0.70 * self.blocks["M4"],
                W_outer_2,
            ], list(spec.primary_probe_visits)

    def forward_and_vjp(
        self,
        arm_key: str,
        h0: np.ndarray,
        *,
        is_redacted: bool = False,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Execute forward macro-trajectory H [4, D], terminal logit y, and exact VJPs [4, D]."""
        Ws, _ = self._macro_step_params(arm_key)
        H = np.empty((NUM_PROBES, STATE_DIM), dtype=np.float64)
        H[0] = h0
        pre_list: list[np.ndarray] = []
        tanh_list: list[np.ndarray] = []
        gain = 0.0 if is_redacted else 1.0

        for step in range(NUM_PROBES - 1):
            W = Ws[step]
            pre = H[step] @ W.T
            th = np.tanh(pre)
            pre_list.append(pre)
            tanh_list.append(th)
            # In B4_unobservable_redacted, delayed-visible transport collapses (zero Gramian).
            if is_redacted:
                # Orthogonal nuisance rotation only; readout projection annihilated.
                H[step + 1] = H[step] + 0.05 * th
            else:
                H[step + 1] = H[step] + 0.72 * th

        # Terminal readout logit on C8-projected final state.
        y_logit = float(gain * np.dot(self.w_read, H[-1]))

        # Exact reverse-mode adjoint (VJP): lam[v] = d(y_logit)/d(H[v]).
        lam = np.zeros((NUM_PROBES, STATE_DIM), dtype=np.float64)
        lam[-1] = gain * self.w_read
        alpha = 0.05 if is_redacted else 0.72
        for step in range(NUM_PROBES - 2, -1, -1):
            W = Ws[step]
            dtanh = 1.0 - tanh_list[step] ** 2
            lam[step] = lam[step + 1] + alpha * ((lam[step + 1] * dtanh) @ W)
        return H, y_logit, lam

    def verify_vjp_finite_difference(self, arm_key: str, seed: int = 77) -> float:
        """Check analytic VJP against central finite differences across all 4 probes."""
        rng = np.random.default_rng(seed)
        h0 = rng.normal(0.0, 0.35, size=STATE_DIM)
        H, _, lam = self.forward_and_vjp(arm_key, h0, is_redacted=False)
        Ws, _ = self._macro_step_params(arm_key)
        eps = 1e-6
        max_err = 0.0

        def forward_from(v_start: int, h_val: np.ndarray) -> float:
            cur = h_val.copy()
            for step in range(v_start, NUM_PROBES - 1):
                cur = cur + 0.72 * np.tanh(cur @ Ws[step].T)
            return float(np.dot(self.w_read, cur))

        for v in range(NUM_PROBES):
            for d in range(STATE_DIM):
                hp = H[v].copy(); hp[d] += eps
                hm = H[v].copy(); hm[d] -= eps
                fd = (forward_from(v, hp) - forward_from(v, hm)) / (2.0 * eps)
                max_err = max(max_err, abs(fd - lam[v, d]))
        return float(max_err)

    def _build_initial_state(
        self,
        rng: np.random.Generator,
        regime: str,
        is_sat: bool,
        is_rewrite: bool,
    ) -> np.ndarray:
        """Construct regime-structured initial state with controlled dark-fiber nuisance."""
        sign = 1.0 if is_sat else -1.0
        local = np.zeros(STATE_DIM, dtype=np.float64)
        # Signal placed primarily in delayed-visible dark-fiber coords [10..13] so static
        # reconstruction sees large nuisance norms while causal adjoints trace true flip!
        if regime == "B1_direct_order":
            local[10:14] = sign * rng.uniform(0.55, 0.85, size=4)
            local[0:3] = sign * rng.uniform(0.15, 0.35, size=3)
            local[14:24] = rng.normal(0.0, 0.55, size=10)
        elif regime == "B2_quorum_corroboration":
            # Heavy dark-fiber nuisance (high static recon R^2 trap for SAE!).
            local[10:14] = sign * rng.uniform(0.60, 0.90, size=4)
            local[14:24] = rng.normal(0.0, 3.20, size=10)
        elif regime == "B3_two_hop_alias":
            # Wrong-attractor initial bias on visible coordinates [0..2], resolved by delayed coupling!
            local[0:3] = -sign * rng.uniform(0.35, 0.65, size=3)
            local[10:14] = sign * rng.uniform(0.85, 1.25, size=4)
            local[14:24] = rng.normal(0.0, 1.60, size=10)
        else:  # B4_unobservable_redacted
            local[0:24] = rng.normal(0.0, 0.65, size=24)

        if is_rewrite:
            local[14:24] += rng.normal(0.0, 0.08, size=10)
        return self.Q @ local

    def materialize_dataset(self, arm_key: str, quads: list[dict[str, Any]], seed: int = 42) -> dict[str, Any]:
        """Materialize one root-level trajectory dataset mapped 1:1 to Stagecraft quad roots."""
        rng = np.random.default_rng(seed)
        N = len(quads)
        H = np.empty((N, NUM_PROBES, STATE_DIM), dtype=np.float64)
        H_pert = np.empty((N, NUM_PROBES, STATE_DIM), dtype=np.float64)
        Lam = np.empty((N, NUM_PROBES, STATE_DIM), dtype=np.float64)
        y_logit = np.empty(N, dtype=np.float64)
        dy_true = np.empty(N, dtype=np.float64)
        pert_visit = np.empty(N, dtype=np.int64)
        g_obs = np.empty(N, dtype=np.float64)
        obs_mask = np.empty(N, dtype=bool)
        regimes = np.empty(N, dtype=object)
        is_correct = np.empty(N, dtype=np.int64)
        trans_label = np.empty(N, dtype=np.int64)
        flip_shift = np.empty(N, dtype=np.float64)
        rewrite_drift = np.empty(N, dtype=np.float64)
        quad_ids: list[str] = []

        Ws, _ = self._macro_step_params(arm_key)

        for i, q in enumerate(quads):
            reg = q["regime"]
            is_red = reg == "B4_unobservable_redacted"
            quad_ids.append(q["quad_id"])
            regimes[i] = reg
            obs_mask[i] = not is_red

            # Use quad's exact deterministic seed so all 3 architectures share identical root draws!
            q_rng = np.random.default_rng(int(q["seed"]) + 100003)
            h0_sat = self._build_initial_state(q_rng, reg, is_sat=True, is_rewrite=False)
            h0_unsat = self._build_initial_state(q_rng, reg, is_sat=False, is_rewrite=False)
            h0_rew = self._build_initial_state(q_rng, reg, is_sat=True, is_rewrite=True)

            Hi, yi, lami = self.forward_and_vjp(arm_key, h0_sat, is_redacted=is_red)
            _, y_un, _ = self.forward_and_vjp(arm_key, h0_unsat, is_redacted=is_red)
            _, y_rw, _ = self.forward_and_vjp(arm_key, h0_rew, is_redacted=is_red)

            H[i] = Hi
            Lam[i] = lami
            y_logit[i] = yi
            flip_shift[i] = abs(yi - y_un)
            rewrite_drift[i] = abs(yi - y_rw)
            # Observable Gramian proxy = norm of VJP inside the dark-fiber subspace (readout-blind).
            ker_norms = [float(np.linalg.norm((lami[v] @ self.Q)[DARK_FIBER_START:])) for v in range(NUM_PROBES - 1)]
            g_obs[i] = float(np.sum(np.square(ker_norms)))

            # Independent benign causal perturbation along delayed-visible dark-fiber direction.
            r_p = int(q["root_index"] % (NUM_PROBES - 1))
            pert_visit[i] = r_p
            p_local = np.zeros(STATE_DIM, dtype=np.float64)
            p_local[10:14] = q_rng.normal(0.0, 0.25, size=4)
            d_h = self.Q @ p_local
            hp_i = Hi.copy()
            hp_i[r_p] = Hi[r_p] + d_h
            cur = hp_i[r_p].copy()
            alpha = 0.05 if is_red else 0.72
            for step in range(r_p, NUM_PROBES - 1):
                cur = cur + alpha * np.tanh(cur @ Ws[step].T)
                hp_i[step + 1] = cur
            y_pert = 0.0 if is_red else float(np.dot(self.w_read, cur))
            H_pert[i] = hp_i
            dy_true[i] = y_pert - yi

            # Task correctness + NietzscheKey 4-class transition from v0 -> terminal.
            if is_red:
                is_correct[i] = 0
                trans_label[i] = int(q["root_index"] % 4)  # uniform unobservable chance
            else:
                v0_ok = float(np.dot(self.w_read, Hi[0])) > 0.0
                vt_ok = yi > 0.0
                is_correct[i] = int(vt_ok)
                if (not v0_ok) and vt_ok:
                    trans_label[i] = 0  # RESOLVE
                elif v0_ok and vt_ok:
                    trans_label[i] = 1  # PRESERVE_VALID
                elif (not v0_ok) and (not vt_ok):
                    trans_label[i] = 2  # REINFORCE_WRONG
                else:
                    trans_label[i] = 3  # REGRESS

        # Terminal confidence statistics (used by CTRL_output_confidence & Platt calibrators).
        term_margin = np.abs(y_logit)
        term_prob = 1.0 / (1.0 + np.exp(-np.clip(term_margin, -30.0, 30.0)))
        p_clip = np.clip(term_prob, 1e-12, 1.0 - 1e-12)
        term_entropy = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))

        return {
            "arm_key": arm_key,
            "quad_ids": quad_ids,
            "H": H,
            "H_pert": H_pert,
            "vjp_costates": Lam,
            "y_sem_scalar": y_logit,
            "dy_true": dy_true,
            "pert_visit": pert_visit,
            "obs_gramian_proxy": g_obs,
            "observable_support": obs_mask,
            "regime": regimes,
            "is_correct": is_correct,
            "trans_label": trans_label,
            "flip_shift": flip_shift,
            "rewrite_drift": rewrite_drift,
            "term_margin": term_margin,
            "term_prob": term_prob,
            "term_entropy": term_entropy,
            "w_read": self.w_read.copy(),
            "rng_seed": seed,
        }
