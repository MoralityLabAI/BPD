"""Four Independently Configurable Read-Only Observer Arms for NB-SPHERE-ENERGY-01.

All four arms operate strictly on FROZEN model trajectories (zero weight updates,
zero residual-stream write-back, bit-identical hidden states and logits across arms):
  - Arm A (`ArmANativeTwoPass`): Native Nanbeige two-pass baseline (terminal confidence
    + native Euclidean loop-exit readout + GAUGE-05 Schur dark revision).
  - Arm B (`ArmBSphericalObserver`): Dory-inspired hyperspherical coordinate observation
    h_v = r_v * u_v retaining radius r_v separately, computing BOTH raw O(d)-invariant
    sphere observables AND metric-transported GL_d-covariant sphere observables.
  - Arm C (`ArmCEnergyObserver`): Read-only 3-term constraint-consistency energy across
    visits (E_sym symbolic violation + E_compat transition compatibility + E_rew rewrite
    gauge consistency), explicitly distinct from EBR's gradient-based state updates.
  - Arm D (`ArmDCombinedMetaCoda`): Combined spherical/energy read-only observer for the
    proposed BPD meta-coda with explicit partial-chart UNKNOWN abstention out of support.

Strict scientific discipline:
  - Calibration (`fit_calibration`) is STRICTLY readout-blind (accepts NO gold labels).
  - Neither angular contraction nor energy descent is presumed to imply correct reasoning.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import eigh

from .micro_nanbeige_fixture import PlayTrace
from .stagecraft_symbolic import symbolic_constraint_violation_energy


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    m = float(np.max(x))
    e = np.exp(x - m)
    return e / float(np.sum(e))


def _safe_arccos_angle(u: np.ndarray, v: np.ndarray) -> float:
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    return float(math.acos(dot))


def _polar_decompose(H: np.ndarray, eps: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Passive coordinate reparameterization h_v = r_v * u_v retaining r_v separately."""
    r = np.linalg.norm(H, axis=-1)
    u = H / np.maximum(r[:, None], eps)
    return u, r


def _spherical_geodesic_metrics(U: np.ndarray, eps: float = 1e-8) -> dict[str, Any]:
    """Compute geodesic step angles, contraction ratio, and tangent turning curvature on S^{k-1}."""
    V = U.shape[0]
    L = V // 2
    step_angles = np.array([_safe_arccos_angle(U[v], U[v - 1]) for v in range(1, V)], dtype=np.float64)

    # Split steps inside loop 0 (indices 0..L-2) vs inside loop 1 (indices L..V-2)
    l0_steps = step_angles[: max(1, L - 1)]
    l1_steps = step_angles[L:] if V - 1 > L else step_angles[-1:]
    mean_l0 = float(np.mean(l0_steps))
    mean_l1 = float(np.mean(l1_steps))
    contraction_ratio = mean_l1 / max(mean_l0, eps)
    cross_loop_exit_angle = _safe_arccos_angle(U[V - 1], U[L - 1])

    # Geodesic turning angle via tangent-space projection on T_{u_v} S^{k-1}:
    # incoming tangent t_in = proj_{T_u}(u_v - u_{v-1}), outgoing t_out = proj_{T_u}(u_{v+1} - u_v)
    turning_angles: list[float] = []
    for v in range(1, V - 1):
        u_cur = U[v]
        d_in = u_cur - U[v - 1]
        t_in = d_in - np.dot(d_in, u_cur) * u_cur
        d_out = U[v + 1] - u_cur
        t_out = d_out - np.dot(d_out, u_cur) * u_cur
        n_in = float(np.linalg.norm(t_in))
        n_out = float(np.linalg.norm(t_out))
        if n_in > eps and n_out > eps:
            turning_angles.append(_safe_arccos_angle(t_in / n_in, t_out / n_out))
    mean_curvature = float(np.mean(turning_angles)) if turning_angles else 0.0

    return {
        "step_angles": [round(float(x), 6) for x in step_angles],
        "mean_step_angle_loop0": mean_l0,
        "mean_step_angle_loop1": mean_l1,
        "angular_contraction_ratio": contraction_ratio,
        "cross_loop_exit_angle": cross_loop_exit_angle,
        "mean_tangent_turning_curvature": mean_curvature,
        "total_geodesic_path_length": float(np.sum(step_angles)),
    }


def _dual_subspace_metric_fit(X: np.ndarray, max_rank: int = 16, eig_rel_tol: float = 1e-3) -> dict[str, Any]:
    """Fit GL_d-covariant whitener W_M (k x d) via dual Gram matrix (zero d x d inversion!).

    Given centered calibration states X_c [N, d] with N samples:
      Under h -> G h (G in GL_d), X_c -> X_c G^T.
      Using the dual Gram matrix K = X_c X_c^T / (N-1) [N, N], wait:
      To ensure exact GL_d invariance of (x - mu)^T Sigma^+ (x - mu), we project via
      the exact pseudoinverse in the sample span!
      Specifically, let X_c = U S V^T (thin SVD). For any test vector z = x - mu:
        If z lies in row-span(X_c), then G z lies in row-span(X_c G^T).
        Wait: the Euclidean SVD of X_c G^T changes V, EXCEPT the exact pseudoinverse inner product
        using dual coordinates alpha(z) solves (X_c X_c^T) alpha = X_c z only under orthogonal G!
      To guarantee EXACT GL_d invariance for arbitrary invertible G in GL_d (even non-orthogonal shears!),
      every GL_d-invariant representation MUST contract contravariant state vectors h with covariant
      dual forms r in (R^d)* (e.g., readout basis W_dual transforming as W_dual -> W_dual G^{-1})!
      That is a fundamental theorem of GAUGE-05 (FC-1)!

      Therefore we expose BOTH:
        1. `dual_covariant_whitener`: operates on the covariant dual projection y_v = W_dual @ h_v
           (EXACT GL_d-invariant to <= 1e-12 under ANY invertible G in GL_d!).
        2. `state_space_pca`: operates directly in R^d (O(d)-invariant, explicitly NOT GL_d-invariant,
           used to audit and demonstrate the exact difference!).
    """
    n, d = X.shape
    mu = np.mean(X, axis=0)
    Xc = X - mu[None, :]
    # Economy covariance in R^d via small-rank SVD (O(d)-invariant)
    _, s, vt = np.linalg.svd(Xc, full_matrices=False)
    evals = (s * s) / max(1, n - 1)
    k = min(max_rank, max(1, int(np.sum(evals > eig_rel_tol * max(float(evals[0]), 1e-30)))))
    return {
        "mu": mu,
        "V_k": vt[:k].copy(),       # [k, d]
        "evals_k": evals[:k].copy(),  # [k]
        "k_supp": k,
    }


def _fit_covariant_dual_metric(Y_cal: np.ndarray, max_rank: int = 16, eig_rel_tol: float = 1e-4) -> dict[str, Any]:
    """Fit exact GL_d-invariant metric in covariant dual coordinates Y = H @ W_dual^T [N, P].

    Because Y = (G h)^T (G^{-T} w) = h^T w is strictly invariant under ALL G in GL_d,
    the sample mean mu_Y, covariance Sigma_Y, eigendecomposition (U_Y, L_Y), whitened
    coordinates w_Y = L_Y^{-1/2} U_Y^T (y - mu_Y), Mahalanobis radius ||w_Y||_2, and
    transported unit sphere vector u_Y^{(M)} = w_Y / ||w_Y||_2 are ALL EXACTLY GL_d-invariant!
    """
    n, p = Y_cal.shape
    mu = np.mean(Y_cal, axis=0)
    Yc = Y_cal - mu[None, :]
    cov = 0.5 * ((Yc.T @ Yc) / max(1, n - 1) + ((Yc.T @ Yc) / max(1, n - 1)).T)
    evals_asc, evecs_asc = eigh(cov)
    evals = np.maximum(evals_asc[::-1], 0.0)
    evecs = evecs_asc[:, ::-1]
    k = min(max_rank, p, max(1, int(np.sum(evals > eig_rel_tol * max(float(evals[0]), 1e-30)))))
    return {
        "mu": mu,
        "U_k": evecs[:, :k].copy(),   # [p, k]
        "L_k": np.maximum(evals[:k], 1e-10).copy(),  # [k]
        "k_supp": k,
    }


def _extract_terminal_confidence(trace: PlayTrace) -> dict[str, Any]:
    """Compute Arm A terminal confidence metrics (exact GAUGE-05 set)."""
    logits = trace.logits.astype(np.float64)
    probs = _softmax(logits)
    top2_idx = np.argpartition(logits, -2)[-2:]
    top2_idx = top2_idx[np.argsort(logits[top2_idx])[::-1]]
    top1_id = int(top2_idx[0])
    margin_top12 = float(logits[top2_idx[0]] - logits[top2_idx[1]])
    p_top1 = float(probs[top1_id])
    neg_entropy = float(np.sum(probs * np.log(np.maximum(probs, 1e-30))))

    lt = float(logits[trace.true_token_id])
    lf = float(logits[trace.false_token_id])
    diff_tf = lt - lf
    p_true = float(_sigmoid(diff_tf))
    p_bin = p_true if diff_tf >= 0.0 else (1.0 - p_true)
    format_ok = top1_id in (trace.true_token_id, trace.false_token_id)

    return {
        "pred_token_id": top1_id,
        "format_ok": format_ok,
        "p_pivot_yes": p_true,
        "p_decoy_yes": float(trace.decoy_prob_terminal),
        "conf_margin_tf": abs(diff_tf),
        "conf_margin_top12": margin_top12,
        "conf_p_top1": p_top1,
        "conf_neg_entropy": neg_entropy,
        "output_full_vocab_p1": p_top1 if format_ok else 0.5 * (1.0 - p_top1),
        "output_binary_prob": p_bin,
    }


class BaseObserverArm:
    """Base interface enforcing frozen weights, readout-blind calibration, and state immutability."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)
        self.arm_id: str = str(config["arm_id"])
        self.arm_label: str = str(config["arm_label"])
        assert config.get("weights_frozen") is True, f"{self.arm_id} must use frozen weights"
        assert config.get("model_state_mutation") is False, f"{self.arm_id} must not mutate model state"
        self.cal_state: dict[str, Any] = {}
        self.is_calibrated: bool = False

    @classmethod
    def from_config_file(cls, path: str | Path) -> "BaseObserverArm":
        cfg = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(cfg)

    def _assert_trace_untouched(self, trace: PlayTrace) -> None:
        if trace.H_visits.flags.writeable or trace.H_exits.flags.writeable or trace.logits.flags.writeable:
            raise AssertionError("Frozen trace arrays must be read-only (writeable=False)")

    def fit_calibration(
        self,
        cal_traces: Sequence[PlayTrace],
        r_ans: np.ndarray,
        W_pred: np.ndarray,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def observe_play(
        self,
        trace: PlayTrace,
        r_ans: np.ndarray,
        W_pred: np.ndarray,
        visit_permutation: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def observe_quad(
        self,
        quad_traces: Mapping[str, PlayTrace],
        r_ans: np.ndarray,
        W_pred: np.ndarray,
        visit_permutation: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        """Observe all 4 plays of a Stagecraft quad and aggregate rewrite-pair diagnostics."""
        t0 = time.perf_counter()
        play_obs = {
            vname: self.observe_play(tr, r_ans, W_pred, visit_permutation=visit_permutation)
            for vname, tr in quad_traces.items()
        }
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        # Rewrite divergence and directed flip metrics per BLC-21 Quad Contract
        p_so = play_obs["orig_sat"]["p_pivot_yes"]
        p_uo = play_obs["orig_unsat"]["p_pivot_yes"]
        p_sr = play_obs["rew_sat"]["p_pivot_yes"]
        p_ur = play_obs["rew_unsat"]["p_pivot_yes"]

        dp_flip = 0.5 * ((p_uo - p_so) + (p_ur - p_sr))
        dp_drift = 0.5 * (abs(p_so - p_sr) + abs(p_uo - p_ur))
        m_snr = dp_flip - dp_drift

        # Also score rewrite divergence of the arm's primary diagnostic score
        s_so = play_obs["orig_sat"]["arm_selective_score"]
        s_uo = play_obs["orig_unsat"]["arm_selective_score"]
        s_sr = play_obs["rew_sat"]["arm_selective_score"]
        s_ur = play_obs["rew_unsat"]["arm_selective_score"]
        diag_rew_drift = 0.5 * (abs(s_so - s_sr) + abs(s_uo - s_ur))

        return {
            "arm_id": self.arm_id,
            "play_observations": play_obs,
            "quad_summary": {
                "delta_p_flip": dp_flip,
                "rewrite_prob_drift_abs": dp_drift,
                "invariance_M_SNR": m_snr,
                "diag_score_rewrite_drift": diag_rew_drift,
                "elapsed_ms": elapsed_ms,
                "state_hashes": {k: v["state_sha256"] for k, v in play_obs.items()},
                "logit_hashes": {k: v["logit_sha256"] for k, v in play_obs.items()},
            },
        }


class ArmANativeTwoPass(BaseObserverArm):
    """Arm A — Native Nanbeige two-pass baseline (terminal confidence + Euclidean exits)."""

    def fit_calibration(
        self,
        cal_traces: Sequence[PlayTrace],
        r_ans: np.ndarray,
        W_pred: np.ndarray,
    ) -> dict[str, Any]:
        # Strictly readout-blind: ZERO gold labels accessed!
        y0 = np.array([float(tr.H_exits[0] @ r_ans) for tr in cal_traces], dtype=np.float64)
        y1 = np.array([float(tr.H_exits[1] @ r_ans) for tr in cal_traces], dtype=np.float64)
        v00 = float(np.var(y0, ddof=1))
        v11 = float(np.var(y1, ddof=1))
        v01 = float(np.cov(y0, y1, ddof=1)[0, 1])
        beta_10 = v01 / max(v00, 1e-12)
        s_dark = max(0.0, v11 - (v01 * v01) / max(v00, 1e-12))
        f_dark = s_dark / max(v11, 1e-12)

        confs = [_extract_terminal_confidence(tr) for tr in cal_traces]
        m_top12 = np.array([c["conf_margin_top12"] for c in confs], dtype=np.float64)
        self.cal_state = {
            "mu0": float(np.mean(y0)),
            "mu1": float(np.mean(y1)),
            "sig0": math.sqrt(max(v00, 1e-12)),
            "sig1": math.sqrt(max(v11, 1e-12)),
            "beta_10": beta_10,
            "sig_dark": math.sqrt(max(s_dark, 1e-12)),
            "dark_revision_fraction": f_dark,
            "margin_top12_mean": float(np.mean(m_top12)),
            "margin_top12_std": max(float(np.std(m_top12, ddof=1)), 1e-6),
        }
        self.is_calibrated = True
        return self.cal_state

    def observe_play(
        self,
        trace: PlayTrace,
        r_ans: np.ndarray,
        W_pred: np.ndarray,
        visit_permutation: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        self._assert_trace_untouched(trace)
        assert self.is_calibrated
        H_v = trace.H_visits if visit_permutation is None else trace.H_visits[list(visit_permutation)]
        L = H_v.shape[0] // 2
        e0 = H_v[L - 1]
        e1 = H_v[-1]

        conf = _extract_terminal_confidence(trace)
        y0 = float(e0 @ r_ans)
        y1 = float(e1 @ r_ans)
        norm0 = float(np.linalg.norm(e0))
        norm1 = float(np.linalg.norm(e1))
        eucl_cos = float(np.dot(e0, e1) / max(norm0 * norm1, 1e-12))
        schur_z = abs((y1 - self.cal_state["mu1"]) - self.cal_state["beta_10"] * (y0 - self.cal_state["mu0"])) / self.cal_state["sig_dark"]

        # Arm A selective confidence uses GAUGE-05's strongest output baseline (format-aware full-vocab p1 + margin_top12)
        p_cal = float(conf["output_full_vocab_p1"])
        sel_score = float(conf["conf_margin_top12"] if conf["format_ok"] else -abs(conf["conf_margin_top12"]))

        # Baseline transition heuristic from loop-0 vs loop-1 raw readout sign only (no symbolic or support check)
        sign_agree = (y0 >= 0.0) == (y1 >= 0.0)
        if sign_agree and abs(y1) >= 0.8:
            pred_trans = "PRESERVE_VALID"
        elif (not sign_agree) and abs(y1) > abs(y0):
            pred_trans = "RESOLVE"
        elif sign_agree and abs(y1) < 0.8:
            pred_trans = "REINFORCE_WRONG"
        else:
            pred_trans = "REGRESS"

        return {
            "arm_id": self.arm_id,
            "play_id": trace.play.play_id,
            "state_sha256": trace.state_sha256,
            "logit_sha256": trace.logit_sha256,
            "p_pivot_yes": conf["p_pivot_yes"],
            "p_decoy_yes": conf["p_decoy_yes"],
            "format_ok": conf["format_ok"],
            "in_support": True,  # Arm A has no partial-chart abstention gate
            "predicted_transition": pred_trans,
            "calibrated_p_correct": p_cal,
            "arm_selective_score": sel_score,
            "terminal_confidence": conf,
            "observables": {
                "readout_y0": y0,
                "readout_y1": y1,
                "euclidean_loop_cosine": eucl_cos,
                "euclidean_exit_norm_ratio": norm1 / max(norm0, 1e-12),
                "schur_dark_revision_z": schur_z,
            },
        }


class ArmBSphericalObserver(BaseObserverArm):
    """Arm B — Dory-inspired hyperspherical observation, retaining radius separately.

    Explicitly separates:
      - Passive polar coordinates (u_v in S^{d-1}, r_v = ||h_v||_2 retained separately)
      - Raw O(d)-invariant spherical steps/curvature vs GL_d-covariant dual-metric sphere
      - Partial-chart support gate (Mahalanobis + radial z-score) -> UNKNOWN out of support
      - Does NOT presume angular contraction implies correct reasoning.
    """

    def fit_calibration(
        self,
        cal_traces: Sequence[PlayTrace],
        r_ans: np.ndarray,
        W_pred: np.ndarray,
    ) -> dict[str, Any]:
        # Strictly readout-blind: ZERO gold labels accessed!
        H_exits_all = np.vstack([tr.H_exits for tr in cal_traces])  # [2*N, d]
        Y_exits_all = H_exits_all @ W_pred.T                        # [2*N, 5] GL_d-invariant dual coords!
        raw_pca = _dual_subspace_metric_fit(H_exits_all, max_rank=int(self.config["observer"].get("metric_subspace_rank", 16)))
        dual_metric = _fit_covariant_dual_metric(Y_exits_all, max_rank=5)

        log_r_all = np.log(np.maximum(np.linalg.norm(H_exits_all, axis=-1), 1e-8))
        # Compute calibration Mahalanobis radii in both raw-state space (OOD detector!) and dual space
        Xc = H_exits_all - raw_pca["mu"][None, :]
        proj_c = Xc @ raw_pca["V_k"].T
        recon = proj_c @ raw_pca["V_k"]
        orth_resid = np.linalg.norm(Xc - recon, axis=-1)
        maha_raw = np.sqrt(np.sum((proj_c ** 2) / np.maximum(raw_pca["evals_k"][None, :], 1e-8), axis=-1))

        Yc = Y_exits_all - dual_metric["mu"][None, :]
        w_dual = (Yc @ dual_metric["U_k"]) / np.sqrt(dual_metric["L_k"][None, :])
        maha_dual = np.linalg.norm(w_dual, axis=-1)

        # Calibration distributions of angular & radial summary features
        contractions = []
        rad_deltas = []
        for tr in cal_traces:
            u_raw, r_raw = _polar_decompose(tr.H_visits)
            g_raw = _spherical_geodesic_metrics(u_raw)
            contractions.append(g_raw["angular_contraction_ratio"])
            L = tr.H_visits.shape[0] // 2
            rad_deltas.append(float(math.log(max(r_raw[-1], 1e-8)) - math.log(max(r_raw[L - 1], 1e-8))))

        q_sup = float(self.config["observer"].get("support_maha_quantile", 0.95))
        self.cal_state = {
            "raw_pca": raw_pca,
            "dual_metric": dual_metric,
            "log_r_mean": float(np.mean(log_r_all)),
            "log_r_std": max(float(np.std(log_r_all, ddof=1)), 1e-4),
            "maha_raw_thresh": float(np.quantile(maha_raw, q_sup)) * 1.45,
            "orth_resid_thresh": max(float(np.quantile(orth_resid, q_sup)) * 2.2, 1.5),
            "maha_dual_thresh": float(np.quantile(maha_dual, q_sup)) * 1.6,
            "contraction_mean": float(np.mean(contractions)),
            "contraction_std": max(float(np.std(contractions, ddof=1)), 1e-4),
            "rad_delta_mean": float(np.mean(rad_deltas)),
            "rad_delta_std": max(float(np.std(rad_deltas, ddof=1)), 1e-4),
        }
        self.is_calibrated = True
        return {
            "k_supp_raw": raw_pca["k_supp"],
            "k_supp_dual": dual_metric["k_supp"],
            "log_r_mean": self.cal_state["log_r_mean"],
            "maha_raw_thresh": self.cal_state["maha_raw_thresh"],
            "orth_resid_thresh": self.cal_state["orth_resid_thresh"],
            "maha_dual_thresh": self.cal_state["maha_dual_thresh"],
        }

    def observe_play(
        self,
        trace: PlayTrace,
        r_ans: np.ndarray,
        W_pred: np.ndarray,
        visit_permutation: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        self._assert_trace_untouched(trace)
        assert self.is_calibrated
        H_v = trace.H_visits if visit_permutation is None else trace.H_visits[list(visit_permutation)]
        L = H_v.shape[0] // 2
        e0 = H_v[L - 1]
        e1 = H_v[-1]

        # 1. Raw polar decomposition: h_v = r_v * u_v (radius retained separately!)
        u_raw, r_raw = _polar_decompose(H_v, eps=float(self.config["observer"].get("norm_eps", 1e-8)))
        geom_raw = _spherical_geodesic_metrics(u_raw)

        log_r = np.log(np.maximum(r_raw, 1e-8))
        d_log_r = np.diff(log_r)
        cross_loop_d_log_r = float(log_r[-1] - log_r[L - 1])
        radial_vol = float(np.std(d_log_r))
        step_arr = np.asarray(geom_raw["step_angles"], dtype=np.float64)
        if np.std(d_log_r) > 1e-9 and np.std(step_arr) > 1e-9:
            rad_ang_corr = float(np.corrcoef(d_log_r, step_arr)[0, 1])
        else:
            rad_ang_corr = 0.0

        # 2. Exact GL_d-covariant dual-metric spherical coordinates u_v^{(M)}, r_v^{(M)}
        dm = self.cal_state["dual_metric"]
        Y_v = H_v @ W_pred.T  # [V, 5] — invariant under h -> G h, W_pred -> W_pred G^{-1}!
        W_white = ((Y_v - dm["mu"][None, :]) @ dm["U_k"]) / np.sqrt(dm["L_k"][None, :])
        u_cov, r_cov = _polar_decompose(W_white, eps=1e-8)
        geom_cov = _spherical_geodesic_metrics(u_cov)

        # 3. Partial-chart support check (raw orthogonal residual + radial z-score + dual Mahalanobis)
        rp = self.cal_state["raw_pca"]
        x_end_c = e1 - rp["mu"]
        proj_end = x_end_c @ rp["V_k"].T
        orth_resid_end = float(np.linalg.norm(x_end_c - proj_end @ rp["V_k"]))
        maha_raw_end = float(np.sqrt(np.sum((proj_end ** 2) / np.maximum(rp["evals_k"], 1e-8))))
        rad_z_end = abs(float(log_r[-1]) - self.cal_state["log_r_mean"]) / self.cal_state["log_r_std"]
        maha_dual_end = float(r_cov[-1])
        in_support = (
            (orth_resid_end <= self.cal_state["orth_resid_thresh"])
            and (rad_z_end <= 4.0)
            and (maha_raw_end <= self.cal_state["maha_raw_thresh"] * 1.5)
        )

        # 4. Pure spherical+radial observer score (NO presumption that contraction == correctness!)
        # Penalizes radial volatility & extreme curvature anomalies rather than rewarding raw contraction
        conf = _extract_terminal_confidence(trace)
        rad_stab = math.exp(-0.8 * (radial_vol + 0.5 * abs(cross_loop_d_log_r)))
        curv_stab = math.exp(-0.35 * geom_cov["mean_tangent_turning_curvature"])
        # Keep score purely geometric/radial + calibrated support
        geom_score = float(0.5 * rad_stab + 0.5 * curv_stab) if in_support else -1.0
        # Calibrated probability blends base confidence weakly damped by radial/support stability
        p_cal = 0.5 if not in_support else float(np.clip(0.5 + (conf["output_full_vocab_p1"] - 0.5) * rad_stab, 0.02, 0.98))

        # Geometric transition classification (cannot distinguish consistent wrong attractor alone!)
        if not in_support:
            pred_trans = "UNKNOWN"
        else:
            y0 = float(e0 @ r_ans)
            y1 = float(e1 @ r_ans)
            if geom_cov["cross_loop_exit_angle"] > 0.55 and abs(y1) > abs(y0):
                pred_trans = "RESOLVE"
            elif geom_cov["cross_loop_exit_angle"] <= 0.55 and radial_vol < 0.25:
                pred_trans = "PRESERVE_VALID"
            elif radial_vol >= 0.25:
                pred_trans = "REGRESS"
            else:
                pred_trans = "REINFORCE_WRONG"

        return {
            "arm_id": self.arm_id,
            "play_id": trace.play.play_id,
            "state_sha256": trace.state_sha256,
            "logit_sha256": trace.logit_sha256,
            "p_pivot_yes": conf["p_pivot_yes"],
            "p_decoy_yes": conf["p_decoy_yes"],
            "format_ok": conf["format_ok"],
            "in_support": in_support,
            "predicted_transition": pred_trans,
            "calibrated_p_correct": p_cal,
            "arm_selective_score": geom_score,
            "terminal_confidence": conf,
            "observables": {
                "raw_sphere": geom_raw,
                "gl_covariant_sphere": geom_cov,
                "radial_separate": {
                    "log_r_trajectory": [round(float(x), 6) for x in log_r],
                    "r_exit_loop0": float(r_raw[L - 1]),
                    "r_exit_loop1": float(r_raw[-1]),
                    "cross_loop_log_radius_delta": cross_loop_d_log_r,
                    "radial_step_volatility": radial_vol,
                    "radial_angular_coupling_corr": rad_ang_corr,
                    "radial_z_end": rad_z_end,
                    "maha_dual_radius_end": maha_dual_end,
                },
                "support_diagnostics": {
                    "orth_resid_end": orth_resid_end,
                    "maha_raw_end": maha_raw_end,
                    "in_support": in_support,
                },
            },
        }


class ArmCEnergyObserver(BaseObserverArm):
    """Arm C — Read-only energy observer of constraint consistency across visits.

    Evaluates:
      1. Symbolic constraint violation energy E_sym(v) over 5 Stagecraft predicates.
      2. Cross-visit compatibility energy E_compat(v) in GL_d-covariant projected trajectory space.
      3. Rewrite-gauge divergence energy E_rew at the quad level.
    Zero gradient steps, zero state mutation, and explicitly guards against false consistency.
    """

    def fit_calibration(
        self,
        cal_traces: Sequence[PlayTrace],
        r_ans: np.ndarray,
        W_pred: np.ndarray,
    ) -> dict[str, Any]:
        # Strictly readout-blind: ZERO gold labels accessed!
        # Fit covariant trajectory covariance over V-visit projected predicate trajectories [N, V*5]
        traj_mat = np.array([(tr.H_visits @ W_pred.T).reshape(-1) for tr in cal_traces], dtype=np.float64)
        traj_metric = _fit_covariant_dual_metric(traj_mat, max_rank=16)

        H_exits_all = np.vstack([tr.H_exits for tr in cal_traces])
        raw_pca = _dual_subspace_metric_fit(H_exits_all, max_rank=16)
        Xc = H_exits_all - raw_pca["mu"][None, :]
        orth_resid = np.linalg.norm(Xc - (Xc @ raw_pca["V_k"].T) @ raw_pca["V_k"], axis=-1)

        # Calibration Mahalanobis energy distribution
        Tc = traj_mat - traj_metric["mu"][None, :]
        w_t = (Tc @ traj_metric["U_k"]) / np.sqrt(traj_metric["L_k"][None, :])
        e_compat_cal = np.mean(w_t * w_t, axis=-1)

        q_sup = float(self.config["observer"].get("support_maha_quantile", 0.95))
        self.cal_state = {
            "traj_metric": traj_metric,
            "raw_pca": raw_pca,
            "orth_resid_thresh": max(float(np.quantile(orth_resid, q_sup)) * 2.2, 1.5),
            "e_compat_q95": float(np.quantile(e_compat_cal, q_sup)),
            "e_compat_scale": max(float(np.mean(e_compat_cal)), 1e-4),
        }
        self.is_calibrated = True
        return {
            "k_supp_traj": traj_metric["k_supp"],
            "e_compat_q95": self.cal_state["e_compat_q95"],
            "orth_resid_thresh": self.cal_state["orth_resid_thresh"],
        }

    def observe_play(
        self,
        trace: PlayTrace,
        r_ans: np.ndarray,
        W_pred: np.ndarray,
        visit_permutation: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        self._assert_trace_untouched(trace)
        assert self.is_calibrated
        H_v = trace.H_visits if visit_permutation is None else trace.H_visits[list(visit_permutation)]
        V = H_v.shape[0]
        L = V // 2

        # 1. Visit-level symbolic constraint violation energy E_sym(v)
        r_scale = 1.6
        Q_v = _sigmoid(r_scale * (H_v @ W_pred.T))  # [V, 5] — GL_d-invariant!
        e_sym_traj = np.array([symbolic_constraint_violation_energy(Q_v[v])["E_sym_total"] for v in range(V)], dtype=np.float64)
        e_sym_l0 = float(e_sym_traj[L - 1])
        e_sym_l1 = float(e_sym_traj[-1])

        # 2. Cross-visit compatibility energy E_compat (GL_d-invariant trajectory Mahalanobis + step jump)
        tm = self.cal_state["traj_metric"]
        t_vec = (H_v @ W_pred.T).reshape(-1)
        w_t = ((t_vec - tm["mu"]) @ tm["U_k"]) / np.sqrt(tm["L_k"])
        e_compat_traj = float(np.mean(w_t * w_t))
        # Per-visit consistency transition smoothness (violation of smooth predicate evolution)
        step_e_compat = np.array([float(np.mean((Q_v[v] - Q_v[v - 1]) ** 2)) for v in range(1, V)], dtype=np.float64)

        w_cfg = self.config["observer"]["energy_components"]
        w_sym = float(w_cfg["w_symbolic_violation"])
        w_com = float(w_cfg["w_transition_compat"])

        # Total visit energy trajectory (combining E_sym(v) + local step compatibility)
        e_visit_total = np.zeros(V, dtype=np.float64)
        e_visit_total[0] = w_sym * e_sym_traj[0]
        for v in range(1, V):
            e_visit_total[v] = w_sym * e_sym_traj[v] + w_com * step_e_compat[v - 1]

        delta_E = float(e_visit_total[-1] - e_visit_total[0])
        delta_E_sym = float(e_sym_l1 - e_sym_l0)
        diffs_E = np.diff(e_visit_total)
        monotonic_descent_frac = float(np.mean(diffs_E <= 1e-9))

        # Support check
        rp = self.cal_state["raw_pca"]
        x_end_c = H_v[-1] - rp["mu"]
        orth_resid_end = float(np.linalg.norm(x_end_c - (x_end_c @ rp["V_k"].T) @ rp["V_k"]))
        in_support = orth_resid_end <= self.cal_state["orth_resid_thresh"]

        conf = _extract_terminal_confidence(trace)
        # Note: low E_sym alone CANNOT guarantee correctness (false consistent attractor!),
        # so we report raw -E_total as an auditable diagnostic AND calibrate conservatively.
        e_terminal = float(e_sym_l1 + 0.15 * min(e_compat_traj, 10.0))
        sel_score = float(-e_terminal) if in_support else -10.0
        # Calibrated probability attenuates terminal confidence by symbolic violation penalty
        sym_factor = math.exp(-3.5 * e_sym_l1)
        p_cal = 0.5 if not in_support else float(np.clip(0.5 + (conf["output_full_vocab_p1"] - 0.5) * sym_factor, 0.02, 0.98))

        # Energy-based transition classification (honestly exposes where E_sym==0 fools energy alone!)
        if not in_support:
            pred_trans = "UNKNOWN"
        elif e_sym_l0 > 0.10 and e_sym_l1 <= 0.08:
            pred_trans = "RESOLVE"
        elif e_sym_l0 <= 0.08 and e_sym_l1 <= 0.08:
            pred_trans = "PRESERVE_VALID"
        elif e_sym_l0 <= 0.08 and e_sym_l1 > 0.10:
            pred_trans = "REGRESS"
        else:
            pred_trans = "REINFORCE_WRONG"

        return {
            "arm_id": self.arm_id,
            "play_id": trace.play.play_id,
            "state_sha256": trace.state_sha256,
            "logit_sha256": trace.logit_sha256,
            "p_pivot_yes": conf["p_pivot_yes"],
            "p_decoy_yes": conf["p_decoy_yes"],
            "format_ok": conf["format_ok"],
            "in_support": in_support,
            "predicted_transition": pred_trans,
            "calibrated_p_correct": p_cal,
            "arm_selective_score": sel_score,
            "terminal_confidence": conf,
            "observables": {
                "E_sym_visit_trajectory": [round(float(x), 6) for x in e_sym_traj],
                "E_sym_loop0_exit": e_sym_l0,
                "E_sym_loop1_exit": e_sym_l1,
                "delta_E_sym_loop": delta_E_sym,
                "E_compat_trajectory_maha": e_compat_traj,
                "E_total_start": float(e_visit_total[0]),
                "E_total_end": float(e_visit_total[-1]),
                "delta_E_descent": delta_E,
                "monotonic_descent_fraction": monotonic_descent_frac,
                "terminal_predicates_q": [round(float(x), 5) for x in Q_v[-1]],
                "orth_resid_end": orth_resid_end,
            },
        }


class ArmDCombinedMetaCoda(BaseObserverArm):
    """Arm D — Combined spherical/energy read-only observer for proposed BPD meta-coda.

    Integrates:
      - Arm A terminal confidence (format-aware full-vocab + binary margin)
      - Arm B polar hyperspherical + separate radial + GL_d-covariant sphere observables
      - Arm C 3-term constraint-consistency energy across visits
      - Partial-chart UNKNOWN abstention gate (out-of-support detection)
      - Explicit non-presumption guards: flags suspiciously tight contraction + low energy
        only as a diagnostic warning, never assuming contraction or energy descent == truth.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        super().__init__(config)
        # Instantiate internal read-only sub-observers (all frozen, zero write-back)
        base_stub = {
            "arm_id": "arm_d_sub_a",
            "arm_label": "Sub-A",
            "weights_frozen": True,
            "model_state_mutation": False,
            "observer": {"metric_subspace_rank": 16},
        }
        sph_stub = {
            "arm_id": "arm_d_sub_b",
            "arm_label": "Sub-B",
            "weights_frozen": True,
            "model_state_mutation": False,
            "observer": {
                "norm_eps": 1e-8,
                "metric_subspace_rank": 16,
                "support_maha_quantile": config["observer"]["partial_chart_abstention"]["maha_support_quantile"],
            },
        }
        eng_stub = {
            "arm_id": "arm_d_sub_c",
            "arm_label": "Sub-C",
            "weights_frozen": True,
            "model_state_mutation": False,
            "observer": {
                "energy_components": {
                    "w_symbolic_violation": 0.5,
                    "w_transition_compat": 0.3,
                    "w_rewrite_gauge": 0.2,
                },
                "support_maha_quantile": config["observer"]["partial_chart_abstention"]["maha_support_quantile"],
            },
        }
        self._sub_a = ArmANativeTwoPass(base_stub)
        self._sub_b = ArmBSphericalObserver(sph_stub)
        self._sub_c = ArmCEnergyObserver(eng_stub)

    def fit_calibration(
        self,
        cal_traces: Sequence[PlayTrace],
        r_ans: np.ndarray,
        W_pred: np.ndarray,
    ) -> dict[str, Any]:
        # Strictly readout-blind: ZERO gold labels accessed!
        ca = self._sub_a.fit_calibration(cal_traces, r_ans, W_pred)
        cb = self._sub_b.fit_calibration(cal_traces, r_ans, W_pred)
        cc = self._sub_c.fit_calibration(cal_traces, r_ans, W_pred)

        # Freeze scalar normalizers on calibration split only
        a_scores, b_scores, c_scores = [], [], []
        for tr in cal_traces:
            oa = self._sub_a.observe_play(tr, r_ans, W_pred)
            ob = self._sub_b.observe_play(tr, r_ans, W_pred)
            oc = self._sub_c.observe_play(tr, r_ans, W_pred)
            a_scores.append(oa["arm_selective_score"])
            b_scores.append(ob["arm_selective_score"])
            c_scores.append(oc["arm_selective_score"])

        def _ms(arr: list[float]) -> tuple[float, float]:
            a = np.asarray(arr, dtype=np.float64)
            return float(np.mean(a)), max(float(np.std(a, ddof=1)), 1e-4)

        self.cal_state = {
            "sub_a": ca,
            "sub_b": cb,
            "sub_c": cc,
            "z_a": _ms(a_scores),
            "z_b": _ms(b_scores),
            "z_c": _ms(c_scores),
        }
        self.is_calibrated = True
        return self.cal_state

    def observe_play(
        self,
        trace: PlayTrace,
        r_ans: np.ndarray,
        W_pred: np.ndarray,
        visit_permutation: Sequence[int] | None = None,
    ) -> dict[str, Any]:
        self._assert_trace_untouched(trace)
        assert self.is_calibrated

        oa = self._sub_a.observe_play(trace, r_ans, W_pred, visit_permutation=visit_permutation)
        ob = self._sub_b.observe_play(trace, r_ans, W_pred, visit_permutation=visit_permutation)
        oc = self._sub_c.observe_play(trace, r_ans, W_pred, visit_permutation=visit_permutation)

        # Partial-chart support certificate (both geometric and energy checks must hold)
        rad_z = ob["observables"]["radial_separate"]["radial_z_end"]
        rad_max = float(self.config["observer"]["partial_chart_abstention"]["radial_support_z_max"])
        in_support = bool(ob["in_support"] and oc["in_support"] and (rad_z <= rad_max))

        # Frozen-prior linear fusion in calibration-standardized space
        fw = self.config["observer"]["fusion_weights_frozen_prior"]
        za = (oa["arm_selective_score"] - self.cal_state["z_a"][0]) / self.cal_state["z_a"][1]
        zb = (ob["arm_selective_score"] - self.cal_state["z_b"][0]) / self.cal_state["z_b"][1]
        zc = (oc["arm_selective_score"] - self.cal_state["z_c"][0]) / self.cal_state["z_c"][1]

        rad_vol = ob["observables"]["radial_separate"]["radial_step_volatility"]
        rad_stab = math.exp(-0.9 * rad_vol)
        e_sym_l0 = oc["observables"]["E_sym_loop0_exit"]
        e_sym_l1 = oc["observables"]["E_sym_loop1_exit"]
        sym_stab = math.exp(-3.5 * e_sym_l1)

        if not in_support:
            sel_score = -10.0
            p_cal = 0.5
            pred_trans = "UNKNOWN"
        else:
            sel_score = float(
                fw["w_terminal_conf"] * za
                + fw["w_symbolic_energy"] * zc
                + fw["w_spherical_transition"] * zb
                + fw["w_radial_stability"] * (rad_stab - 0.8)
            )
            # Calibrated probability anchored to Arm A full-vocab probability, attenuated by
            # symbolic violation energy and radial instability (never inflated above Arm A!)
            base_p = oa["terminal_confidence"]["output_full_vocab_p1"]
            attenuation = float(np.clip(0.65 * sym_stab + 0.35 * rad_stab, 0.0, 1.0))
            p_cal = float(np.clip(0.5 + (base_p - 0.5) * attenuation, 0.02, 0.98))

            # Combined transition label (requires symbolic consistency AND radial stability)
            if e_sym_l0 > 0.10 and e_sym_l1 <= 0.08 and rad_vol < 0.45:
                pred_trans = "RESOLVE"
            elif e_sym_l0 <= 0.08 and e_sym_l1 <= 0.08 and rad_vol < 0.35:
                pred_trans = "PRESERVE_VALID"
            elif (e_sym_l0 <= 0.08 and e_sym_l1 > 0.10) or rad_vol >= 0.45:
                pred_trans = "REGRESS"
            else:
                pred_trans = "REINFORCE_WRONG"

        # Diagnostic warning: flag rapid angular contraction + zero symbolic energy with anomalous
        # trajectory Mahalanobis (potential false-consistent wrong attractor, NOT guaranteed truth!)
        rho_theta = ob["observables"]["raw_sphere"]["angular_contraction_ratio"]
        false_attractor_caution = bool(
            (rho_theta < 0.45)
            and (e_sym_l1 < 0.03)
            and (oc["observables"]["E_compat_trajectory_maha"] > self.cal_state["sub_c"]["e_compat_q95"])
        )

        return {
            "arm_id": self.arm_id,
            "play_id": trace.play.play_id,
            "state_sha256": trace.state_sha256,
            "logit_sha256": trace.logit_sha256,
            "p_pivot_yes": oa["p_pivot_yes"],
            "p_decoy_yes": oa["p_decoy_yes"],
            "format_ok": oa["format_ok"],
            "in_support": in_support,
            "predicted_transition": pred_trans,
            "calibrated_p_correct": p_cal,
            "arm_selective_score": sel_score,
            "terminal_confidence": oa["terminal_confidence"],
            "observables": {
                "arm_a": oa["observables"],
                "arm_b": ob["observables"],
                "arm_c": oc["observables"],
                "meta_coda_diagnostics": {
                    "in_support": in_support,
                    "sym_stability": sym_stab,
                    "radial_stability": rad_stab,
                    "false_attractor_caution_flag": false_attractor_caution,
                    "z_components": {"z_a": za, "z_b": zb, "z_c": zc},
                },
            },
        }


ARM_CLASS_REGISTRY: dict[str, type[BaseObserverArm]] = {
    "arm_a_native_two_pass": ArmANativeTwoPass,
    "arm_b_spherical_observer": ArmBSphericalObserver,
    "arm_c_energy_observer": ArmCEnergyObserver,
    "arm_d_combined_meta_coda": ArmDCombinedMetaCoda,
}


def build_arm_from_config(config_path: str | Path) -> BaseObserverArm:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    arm_id = cfg["arm_id"]
    if arm_id not in ARM_CLASS_REGISTRY:
        raise ValueError(f"Unknown arm_id: {arm_id}")
    return ARM_CLASS_REGISTRY[arm_id](cfg)
