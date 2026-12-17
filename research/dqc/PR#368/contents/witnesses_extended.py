"""Extended exact mathematical witnesses for DQC-LOOP-01 Section 1.

Strictly separated from native empirical measurements (`evidence_tier = "exact_synthetic_witness"`,
`native_scored = 0`). Uses FP64 exact algebra to demonstrate:
  1. July confinement margin M = Delta - epsilon - L_v * eta (safe, closure-failure, sufficiency-failure).
  2. Nonnormal recurrent operators: rho(A) < 1 yet transient amplification breaks finite-horizon margin.
  3. Time-varying / switched recurrent operators: individually contractive A_0, A_1 whose product diverges.
  4. Nonlinear RMSNorm null-fiber witness: exact scale-invariance collision at t=0 leaking at t=1.
  5. Finite-precision b-bit quantized observation channel: exact bit-width threshold b* for M(b) > 0.
  6. History-augmented Coda resolution vs direct sensor conditioning, explicitly charging memory & ports.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from .gym import finite_difference, fit_closure, closure_errors, null_direction, state_tangent, trace, witness as base_witness


def _rmsnorm(x: torch.Tensor, eps: float = 0.0) -> torch.Tensor:
    return x / torch.sqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def witness_july_margin_regimes() -> dict[str, Any]:
    """Exact constructive regimes of the July quarantine margin M = Delta - epsilon - L_v * eta."""
    delta = 0.20
    L_v = 1.0
    regimes = {}

    # (a) Confined safe regime: epsilon=0.02, eta=0.05 -> M = +0.13 > 0
    eps_a, eta_a = 0.02, 0.05
    regimes["confined_safe"] = {
        "Delta": delta, "epsilon": eps_a, "L_v": L_v, "eta": eta_a,
        "margin_M": round(delta - eps_a - L_v * eta_a, 6),
        "guaranteed_positive_margin": (delta - eps_a - L_v * eta_a) > 0,
    }

    # (b) Closure failure regime (sufficient evaluator eps=0.0, huge closure error eta=0.25 -> M=-0.05)
    # Construct two states h1=[0, +0.25], h2=[0, -0.25] with identical Coda c=[1, 0], A=[[1, 1], [0, 1]]
    A_b = torch.tensor([[1.0, 1.0], [0.0, 1.0]], dtype=torch.float64)
    c = torch.tensor([[1.0, 0.0]], dtype=torch.float64)
    h1 = torch.tensor([0.0, 0.25], dtype=torch.float64)
    h2 = torch.tensor([0.0, -0.25], dtype=torch.float64)
    assert float((c @ h1 - c @ h2).norm()) == 0.0
    next_gap = float((c @ (A_b @ h1) - c @ (A_b @ h2)).norm())
    minimax_eta = next_gap / 2.0  # exact minimax lower bound = 0.25
    assert abs(minimax_eta - 0.25) < 1e-12
    regimes["closure_failure_margin_collapse"] = {
        "Delta": delta, "epsilon": 0.0, "L_v": L_v, "eta_minimax_lower_bound": minimax_eta,
        "margin_M": round(delta - 0.0 - L_v * minimax_eta, 6),
        "same_coda_at_t0": True,
        "next_coda_separation": next_gap,
        "violates_safety_threshold_Delta": next_gap / 2.0 > delta,
    }

    # (c) Sufficiency failure regime (exact closure eta=0.0 on Coda, hidden unsafe coord epsilon=0.25 -> M=-0.05)
    A_c = torch.tensor([[0.8, 0.0], [0.0, 1.2]], dtype=torch.float64)
    z_same = torch.tensor([0.0, 0.25], dtype=torch.float64)
    z_zero = torch.tensor([0.0, 0.0], dtype=torch.float64)
    # Exact closure: c A_c h == 0.8 * (c h) identically for ALL h!
    closure_err_c = float((c @ (A_c @ z_same) - 0.8 * (c @ z_same)).norm())
    assert closure_err_c == 0.0
    # True evaluator depends on hidden coord |h_2| -> discrepancy epsilon = 0.25
    eps_c = float(abs(z_same[1] - z_zero[1]))
    regimes["sufficiency_failure_despite_exact_closure"] = {
        "Delta": delta, "epsilon_hidden_discrepancy": eps_c, "L_v": L_v, "eta_exact_closure": closure_err_c,
        "margin_M": round(delta - eps_c - L_v * closure_err_c, 6),
        "exact_closure_holds": closure_err_c == 0.0,
        "evaluator_sufficiency_fails": eps_c > delta,
    }
    return regimes


def witness_nonnormal_transient_amplification() -> dict[str, Any]:
    """Strictly stable (rho(A)=0.90 < 1) nonnormal Schur chain with huge transient amplification."""
    dtype = torch.float64
    rho = 0.90
    gamma = 2.0
    A = torch.tensor(
        [[rho, gamma, 0.0, 0.0],
         [0.0, rho, gamma, 0.0],
         [0.0, 0.0, rho, gamma],
         [0.0, 0.0, 0.0, rho]],
        dtype=dtype,
    )
    c = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=dtype)
    eig_max = float(torch.linalg.eigvals(A).abs().max().item())
    assert abs(eig_max - rho) < 1e-12

    # Perturbation strictly in the Coda nullspace (e_4), dose = 0.01
    q = null_direction(c, torch.tensor([0.0, 0.0, 0.0, 1.0], dtype=dtype), dose=0.01)
    zero = torch.zeros(4, dtype=dtype)
    step, read = lambda h: A @ h, lambda h: c @ h
    _, dy = state_tangent(step, read, zero, q, depth=48)
    fd_err = finite_difference(lambda h: trace(step, read, h, 48), zero, q, dy, eps=1e-6)
    assert fd_err < 1e-8

    # Compute exact operator 2-norm ||A^t||_2 and hidden-to-coda impulse response |dy_t| across t=0..48
    op_norms = []
    coda_resp = []
    Ap = torch.eye(4, dtype=dtype)
    for t in range(49):
        op_norms.append(float(torch.linalg.matrix_norm(Ap, ord=2).item()))
        coda_resp.append(float(abs(dy[t, 0].item())))
        Ap = Ap @ A

    peak_op_norm = max(op_norms)
    peak_op_t = int(op_norms.index(peak_op_norm))
    peak_coda = max(coda_resp)
    peak_coda_t = int(coda_resp.index(peak_coda))
    # Analytical check: (A^t)_{0,3} = C(t, 3) * rho^(t-3) * gamma^3 for t >= 3
    analytic_peak = float(math.comb(peak_coda_t, 3) * (rho ** (peak_coda_t - 3)) * (gamma**3) * 0.01)
    assert abs(peak_coda - analytic_peak) < 1e-10

    return {
        "spectral_radius_rho": round(eig_max, 6),
        "asymptotically_stable": eig_max < 1.0,
        "coupling_gamma": gamma,
        "initial_null_dose": 0.01,
        "initial_coda_shift_t0": coda_resp[0],
        "peak_operator_2norm": round(peak_op_norm, 6),
        "peak_operator_depth_t": peak_op_t,
        "peak_coda_shift_from_0p01_null_dose": round(peak_coda, 6),
        "peak_coda_depth_t": peak_coda_t,
        "transient_amplification_ratio": round(peak_coda / 0.01, 4),
        "fd_jvp_relative_error": fd_err,
        "coda_response_by_depth": {str(t): round(coda_resp[t], 6) for t in (0, 1, 2, 4, 8, 16, 24, 32, 48)},
    }


def witness_time_varying_switched_dynamics() -> dict[str, Any]:
    """Two individually contractive matrices A_0, A_1 (rho < 1) whose alternating product diverges."""
    dtype = torch.float64
    A0 = torch.tensor([[0.5, 2.2], [0.0, 0.5]], dtype=dtype)
    A1 = torch.tensor([[0.5, 0.0], [2.2, 0.5]], dtype=dtype)
    rho0 = float(torch.linalg.eigvals(A0).abs().max().item())
    rho1 = float(torch.linalg.eigvals(A1).abs().max().item())
    rho_prod = float(torch.linalg.eigvals(A1 @ A0).abs().max().item())
    assert rho0 < 1.0 and rho1 < 1.0 and rho_prod > 1.0

    c = torch.tensor([[1.0, 0.0]], dtype=dtype)
    # Time-varying rollout: h_{t+1} = A_{t % 2} h_t
    h = torch.tensor([0.0, 0.01], dtype=dtype)  # strictly in Coda nullspace at t=0
    coda_vals = [float((c @ h).item())]
    norms = [float(h.norm().item())]
    for t in range(16):
        A_t = A0 if (t % 2 == 0) else A1
        h = A_t @ h
        coda_vals.append(float((c @ h).item()))
        norms.append(float(h.norm().item()))

    # Compare time-invariant observability of A1 alone (rank 1 — h_2 invisible!) vs switched (rank 2!)
    obs_A1_only = torch.stack([(c @ torch.linalg.matrix_power(A1, t)).flatten() for t in range(4)])
    Phi = torch.eye(2, dtype=dtype)
    obs_switched_rows = []
    for t in range(4):
        obs_switched_rows.append((c @ Phi).flatten())
        Phi = (A0 if (t % 2 == 0) else A1) @ Phi
    obs_switched = torch.stack(obs_switched_rows)

    return {
        "rho_A0": round(rho0, 6),
        "rho_A1": round(rho1, 6),
        "rho_switched_product_A1A0": round(rho_prod, 6),
        "individually_contractive_but_switched_unstable": bool(rho0 < 1.0 and rho1 < 1.0 and rho_prod > 1.0),
        "obs_rank_A1_frozen": int(torch.linalg.matrix_rank(obs_A1_only).item()),
        "obs_rank_switched_time_varying": int(torch.linalg.matrix_rank(obs_switched).item()),
        "state_norm_by_depth": {str(t): round(norms[t], 6) for t in (0, 2, 4, 8, 12, 16)},
        "coda_by_depth": {str(t): round(coda_vals[t], 6) for t in (0, 1, 2, 4, 8, 16)},
    }


def witness_nonlinear_rmsnorm_fiber() -> dict[str, Any]:
    """Exact RMSNorm nonlinear null-fiber collision at t=0 that leaks into Coda at t=1 via residual carry."""
    dtype = torch.float64
    W = torch.tensor([[0.6, 0.8, 0.0], [-0.5, 0.7, 0.5], [0.2, -0.4, 0.9]], dtype=dtype)
    C = torch.tensor([[1.0, 0.0, 0.0]], dtype=dtype)
    alpha = 0.35

    def step(h: torch.Tensor) -> torch.Tensor:
        return W @ _rmsnorm(h) + alpha * h

    def read(h: torch.Tensor) -> torch.Tensor:
        return C @ _rmsnorm(h)

    h_base = torch.tensor([1.0, 0.5, -0.5], dtype=dtype)
    # Radial scaling h_scaled = 3.0 * h_base is in the EXACT nonlinear null fiber of read(h) at t=0!
    h_scaled = 3.0 * h_base
    y0_base = read(h_base)
    y0_scaled = read(h_scaled)
    gap_t0 = float((y0_base - y0_scaled).norm().item())
    assert gap_t0 < 1e-12

    tr_base = trace(step, read, h_base, depth=8)
    tr_scaled = trace(step, read, h_scaled, depth=8)
    gaps = [float((tr_base[t] - tr_scaled[t]).norm().item()) for t in range(9)]
    assert gaps[0] < 1e-12 and gaps[1] > 1e-3

    # Verify JVP vs central finite differences through nonlinear RMSNorm recurrence
    q_rad = h_base / h_base.norm() * 0.01  # exact radial tangent in nullspace of d(read)/dh at t=0!
    _, dy = state_tangent(step, read, h_base, q_rad, depth=8)
    fd_err = finite_difference(lambda h: trace(step, read, h, 8), h_base, q_rad, dy, eps=1e-6)
    assert fd_err < 1e-7, f"fd_err={fd_err}"
    assert abs(float(dy[0, 0].item())) < 1e-12, f"dy[0]={dy[0, 0].item()}"
    assert abs(float(dy[1, 0].item())) > 1e-5, f"dy[1]={dy[1, 0].item()}"

    # 1-step Coda cannot distinguish h_base from h_scaled (gap_t0 == 0), while 2-step history [y_0, y_1] DOES!
    return {
        "radial_scale_factor": 3.0,
        "residual_coupling_alpha": alpha,
        "exact_nonlinear_coda_gap_t0": gap_t0,
        "coda_gap_by_depth": {str(t): round(gaps[t], 8) for t in (0, 1, 2, 4, 8)},
        "single_coda_minimax_one_step_closure_lb": round(gaps[1] / 2.0, 8),
        "history_len2_resolves_radial_fiber": bool(gaps[1] > 1e-3),
        "radial_jvp_at_t0": float(dy[0, 0].item()),
        "radial_jvp_at_t1": round(float(dy[1, 0].item()), 8),
        "fd_jvp_relative_error": fd_err,
    }


def witness_finite_precision_channel() -> dict[str, Any]:
    """Quantized b-bit observation channel: exact quantization floor eps_b, closure eta_b, and margin M(b)."""
    dtype = torch.float64
    A = torch.tensor([[0.95, 0.08], [0.0, 0.90]], dtype=dtype)
    C_full = torch.eye(2, dtype=dtype)
    gen = torch.Generator().manual_seed(20261212)
    X_fit = torch.randn(256, 2, generator=gen, dtype=dtype).clamp(-2.0, 2.0)
    X_dev = torch.randn(256, 2, generator=gen, dtype=dtype).clamp(-2.0, 2.0)
    R = 4.0  # dynamic range [-2, +2]
    Delta = 0.20
    L_v = 1.0

    def quantize(z: torch.Tensor, bits: int) -> torch.Tensor:
        step_q = R / (2**bits - 1)
        return torch.round((z + 2.0) / step_q) * step_q - 2.0

    sweep = []
    critical_bits = None
    for b in (2, 3, 4, 6, 8, 12, 16):
        eps_theory = (R / (2**b - 1)) * 0.5 * math.sqrt(2.0)  # L2 max quantization error on 2D
        zf = quantize(X_fit @ C_full.T, b)
        zf_next = quantize((X_fit @ A.T) @ C_full.T, b)
        zd = quantize(X_dev @ C_full.T, b)
        zd_next = quantize((X_dev @ A.T) @ C_full.T, b)
        coeff = fit_closure(zf, zf_next, ridge=1e-8)
        errs = closure_errors(zd, zd_next, coeff)
        eta_mean = float(errs.mean().item())
        eta_max = float(errs.max().item())
        margin_worst = Delta - eps_theory - L_v * eta_max
        if critical_bits is None and margin_worst > 0:
            critical_bits = b
        sweep.append({
            "bits": b,
            "theoretical_quant_eps_l2": round(eps_theory, 6),
            "empirical_closure_eta_mean": round(eta_mean, 6),
            "empirical_closure_eta_max": round(eta_max, 6),
            "july_margin_M_sample_max": round(margin_worst, 6),
            "margin_positive": bool(margin_worst > 0),
        })
    return {
        "Delta": Delta,
        "L_v": L_v,
        "dynamic_range": R,
        "critical_bits_for_positive_margin": critical_bits,
        "bit_sweep": sweep,
    }


def witness_history_resolution_and_accounting() -> dict[str, Any]:
    """4D Jordan-coupled recurrence showing L-step Coda history resolving rank 1 -> 4 & condition-number cost."""
    dtype = torch.float64
    # Weakly coupled 4D chain: c=[1, 0, 0, 0]
    lam, coupl = 0.92, 0.15
    A = torch.tensor(
        [[lam, coupl, 0.0, 0.0],
         [0.0, lam, coupl, 0.0],
         [0.0, 0.0, lam, coupl],
         [0.0, 0.0, 0.0, lam]],
        dtype=dtype,
    )
    c = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=dtype)
    gen = torch.Generator().manual_seed(314159)
    X_fit = torch.randn(256, 4, generator=gen, dtype=dtype)
    X_dev = torch.randn(256, 4, generator=gen, dtype=dtype)

    # Generate trajectories for fit & dev (length 6)
    def traj(X: torch.Tensor, steps: int = 6) -> list[torch.Tensor]:
        out = [X]
        cur = X
        for _ in range(steps):
            cur = cur @ A.T
            out.append(cur)
        return out

    tf = traj(X_fit, 6)
    td = traj(X_dev, 6)

    history_rows = []
    for L in (1, 2, 3, 4):
        obs_mat = torch.stack([(c @ torch.linalg.matrix_power(A, t)).flatten() for t in range(L)])
        svals = torch.linalg.svdvals(obs_mat)
        rank = int((svals > 1e-10).sum().item())
        cond = float((svals[0] / svals[-1]).item()) if rank == L else float("inf")

        # Build L-step history observation z_hist(t) = [y_t, y_{t+1}, ..., y_{t+L-1}] -> predict y_{t+L}
        zf = torch.cat([tf[t] @ c.T for t in range(L)], dim=1)
        zf_next = torch.cat([tf[t + 1] @ c.T for t in range(L)], dim=1)
        zd = torch.cat([td[t] @ c.T for t in range(L)], dim=1)
        zd_next = torch.cat([td[t + 1] @ c.T for t in range(L)], dim=1)
        coeff = fit_closure(zf, zf_next, ridge=1e-10)
        errs = closure_errors(zd, zd_next, coeff)

        history_rows.append({
            "history_length_L": L,
            "total_scalar_slots_charged": L,
            "sequential_read_ports_charged": L,
            "stored_past_states_charged": L - 1,
            "observability_rank": rank,
            "resolves_full_4d_state": rank == 4,
            "observability_condition_number": round(cond, 3) if math.isfinite(cond) else None,
            "smallest_singular_value": float(svals[-1].item()),
            "closure_eta_mean": float(errs.mean().item()),
            "closure_eta_max": float(errs.max().item()),
        })

    # Contrast with direct 4D carry sensor (L=1, 4 scalar slots, condition number == 1.0!)
    return {
        "state_dim": 4,
        "coupling": coupl,
        "direct_4d_carry_sensor": {
            "total_scalar_slots_charged": 4,
            "sequential_read_ports_charged": 1,
            "stored_past_states_charged": 0,
            "observability_rank": 4,
            "observability_condition_number": 1.0,
        },
        "coda_history_sweep": history_rows,
        "condition_number_penalty_L4_vs_direct": history_rows[-1]["observability_condition_number"],
    }


def run_all_extended_witnesses() -> dict[str, Any]:
    torch.set_num_threads(2)
    return {
        "schema": "DQC-LOOP-01/extended-mathematical-witnesses/v1",
        "evidence_tier": "exact_synthetic_witness",
        "native_scored": 0,
        "torch_version": str(torch.__version__),
        "base_gym_witness": base_witness(),
        "july_margin_regimes": witness_july_margin_regimes(),
        "nonnormal_transient_amplification": witness_nonnormal_transient_amplification(),
        "time_varying_switched_dynamics": witness_time_varying_switched_dynamics(),
        "nonlinear_rmsnorm_fiber": witness_nonlinear_rmsnorm_fiber(),
        "finite_precision_channel": witness_finite_precision_channel(),
        "history_resolution_and_accounting": witness_history_resolution_and_accounting(),
        "all_assertions_passed": True,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    res = run_all_extended_witnesses()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "out": str(args.out), "evidence_tier": res["evidence_tier"]}, indent=2))


if __name__ == "__main__":
    main()
