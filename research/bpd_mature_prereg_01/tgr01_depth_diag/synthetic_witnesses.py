"""Synthetic CPU witness fixtures for BPD-TGR-01 (Transcendgram delta / sqrt(2) / C_2).

Each fixture generates a deterministic finite recurrent system with a KNOWN ground-truth
failure mechanism so our diagnostic matrix can be qualified before interpreting Nanbeige:
  1. W_DELTA_TRANSIENT: transient norm expansion (L=1->2->3) with bounded step multiplier
     (FTLE < 0, G_k bounded) vs W_DELTA_CHAOS: genuine positive FTLE (flip/chaos instability).
  2. W_SQRT2_MEMORY: bounded contractive dynamics (FTLE < 0, G_k <= 1) whose verified
     error rate jumps sharply with carry/dependency depth due to finite state truncation (tau).
  3. W_C2_SHORTCUT: 100% valid formatting/schema proxy and confident token-0 margin, yet
     fails counterfactual flip pairs and exhibits low algorithmic output complexity (collapse).
  4. W_MIXED_NONEXCL: combines BOTH bounded off-manifold shift / transient sensitivity AND
     C_2 shortcut collapse, verifying the diagnostic does NOT treat regimes as mutually exclusive.

Zero GPU, zero external downloads, deterministic seeds.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def _ftle_benettin_qr(jacs: np.ndarray) -> float:
    """Exact Benettin QR largest finite-time Lyapunov exponent (nats/step)."""
    t_len, d, _ = jacs.shape
    q = np.eye(d, dtype=np.float64)
    log_sum = 0.0
    for t in range(t_len):
        q_new, r = np.linalg.qr(jacs[t] @ q)
        diag = np.diag(r)
        abs_d = np.maximum(np.abs(diag), 1e-300)
        signs = np.where(diag == 0.0, 1.0, diag / abs_d)
        q = q_new * signs[None, :]
        log_sum += float(np.max(np.log(abs_d)))
    return log_sum / float(max(1, t_len))


def witness_delta_transient_vs_chaos(n_roots: int = 32, seed: int = 101) -> dict[str, Any]:
    """Compare transient expansion (contractive long-run) vs genuine chaotic instability."""
    rng = np.random.default_rng(seed)

    # (a) Non-normal transient expansion matrix: A = [[0.5, 4.0], [0.0, 0.5]]
    # Spectral radius = 0.5 < 1 (stable!), yet single-step ||A||_2 ~ 4.06 (transient jump!).
    A_trans = np.array([[0.5, 4.0], [0.0, 0.5]], dtype=np.float64)
    jacs_t = np.repeat(A_trans[None, :, :], 8, axis=0)
    ftle_t = _ftle_benettin_qr(jacs_t)
    # Perturbation gains across loops k=1..4 on n_roots independent unit tangent directions
    dirs = rng.normal(size=(n_roots, 2))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    gains_trans = []
    for k in range(1, 5):
        Ak = np.linalg.matrix_power(A_trans, k)
        gk = np.linalg.norm(dirs @ Ak.T, axis=1)
        gains_trans.append(float(np.mean(gk)))
    step_mult_trans = [gains_trans[0]] + [gains_trans[k] / gains_trans[k - 1] for k in range(1, 4)]

    # (b) Logistic-map chaotic witness: x_{t+1} = r x_t (1 - x_t), r=3.95 (known positive FTLE!)
    r = 3.95
    xs = rng.uniform(0.15, 0.85, size=n_roots)
    eps = 1e-6
    gains_chaos = np.zeros((n_roots, 4), dtype=np.float64)
    ftles_chaos = []
    for i, x0 in enumerate(xs):
        xc = float(x0)
        xp = float(x0 + eps)
        jacs_c = []
        for k in range(4):
            jacs_c.append(np.array([[r * (1.0 - 2.0 * xc)]], dtype=np.float64))
            xc = r * xc * (1.0 - xc)
            xp = r * xp * (1.0 - xp)
            gains_chaos[i, k] = abs(xp - xc) / eps
        ftles_chaos.append(_ftle_benettin_qr(np.stack(jacs_c, axis=0)))
    # Also compute 16-step asymptotic FTLE for classic r=3.95 verification
    xc16 = 0.23
    j16 = []
    for _ in range(16):
        j16.append(np.array([[r * (1.0 - 2.0 * xc16)]], dtype=np.float64))
        xc16 = r * xc16 * (1.0 - xc16)
    ftle_chaos_16 = _ftle_benettin_qr(np.stack(j16, axis=0))

    # (c) Off-manifold fixed-depth drift witness (mimics untrained loop_loss_weights=[]):
    # Contractive map x_{k+1} = 0.7 x_k + b (bounded norm, FTLE = ln(0.7) < 0),
    # readout head trained strictly at k=2 so accuracy=100% at k=2, collapses at k=3!
    rng_m = np.random.default_rng(seed + 1)
    y_drift = rng_m.integers(0, 2, size=n_roots)
    s_init = np.where(y_drift == 1, 1.0, -1.0) + rng_m.normal(0.0, 0.1, size=n_roots)
    # Apply contractive affine recurrence toward fixed garbage center c = +3.0
    x = s_init.copy()
    acc_by_k = {}
    norm_by_k = {}
    for k in range(1, 5):
        x = 0.55 * x + 0.45 * 2.5 if k >= 3 else 0.75 * x
        # Readout thresholded strictly around 0.0 (trained at k=2 where x ~ +-0.56)
        acc_by_k[str(k)] = round(float(np.mean((x > 0.0).astype(np.int64) == y_drift)), 4)
        norm_by_k[str(k)] = round(float(np.mean(np.abs(x))), 4)

    return {
        "witness_id": "W_DELTA_TRANSIENT_VS_CHAOS_VS_DRIFT",
        "transient_nonnormal": {
            "spectral_radius": 0.5,
            "ftle_8step_nats": round(ftle_t, 5),
            "cum_gain_k1_to_k4": [round(g, 4) for g in gains_trans],
            "step_mult_k1_to_k4": [round(g, 4) for g in step_mult_trans],
            "classified_as_chaos": bool(ftle_t > 0.05),
            "classified_as_transient_expansion": bool(max(gains_trans) > 1.5 and ftle_t < 0.0),
        },
        "logistic_chaos_r395": {
            "ftle_4step_mean_nats": round(float(np.mean(ftles_chaos)), 5),
            "ftle_16step_nats": round(ftle_chaos_16, 5),
            "cum_gain_k1_to_k4_mean": [round(float(v), 4) for v in gains_chaos.mean(axis=0)],
            "classified_as_chaos": bool(ftle_chaos_16 > 0.05 and float(np.mean(gains_chaos[:, -1])) > 2.0),
        },
        "bounded_depth_shift_drift": {
            "ftle_per_step_k34": round(math.log(0.55), 5),
            "acc_by_k": acc_by_k,
            "norm_by_k": norm_by_k,
            "classified_as_bounded_drift": bool(acc_by_k["2"] >= 0.95 and acc_by_k["3"] <= 0.6 and norm_by_k["3"] < 3.0),
        },
    }


def witness_sqrt2_memory_bounded_dynamics(n_roots: int = 128, seed: int = 202) -> dict[str, Any]:
    """Bounded contractive dynamics (FTLE < 0) whose error increases strictly with carry depth."""
    rng = np.random.default_rng(seed)
    # 2-bit finite-state register approximating an exact Z_8 carry chain (truncates top carry bit!)
    # Dynamics matrix is strictly contractive (Jacobian = 0.5*I -> FTLE = ln(0.5) < 0 everywhere)
    depths = rng.integers(1, 7, size=n_roots)
    err_by_depth: dict[str, list[int]] = {str(d): [] for d in range(1, 7)}
    all_d = []
    all_e = []
    for i, d in enumerate(depths):
        state = int(rng.integers(0, 2))
        approx_state = state
        for _step in range(int(d)):
            inc = int(rng.integers(0, 2))
            state = (state + inc) % 8  # true depth-requiring counter
            approx_state = min(3, (approx_state + inc) % 4)  # bounded 2-bit memory fails when sum >= 4!
        err = int(approx_state != state)
        err_by_depth[str(int(d))].append(err)
        all_d.append(int(d))
        all_e.append(err)

    da = np.array(all_d, dtype=np.float64)
    ea = np.array(all_e, dtype=np.float64)
    corr = float(np.corrcoef(da, ea)[0, 1]) if np.std(ea) > 0 else 0.0
    rate_by_depth = {k: round(float(np.mean(v)), 4) for k, v in err_by_depth.items() if v}
    return {
        "witness_id": "W_SQRT2_MEMORY_BOUNDED_DYNAMICS",
        "dynamics_ftle_nats": round(math.log(0.5), 5),
        "dynamics_bounded": True,
        "depth_error_rates": rate_by_depth,
        "depth_error_pearson_r": round(corr, 4),
        "classified_as_memory_limited": bool(corr > 0.30 and rate_by_depth["6"] > rate_by_depth["1"] + 0.30),
    }


def witness_c2_shortcut_decoy(n_pairs: int = 64, seed: int = 303) -> dict[str, Any]:
    """100% valid JSON/formatting proxy + confident boilerplate, 0% counterfactual flip sensitivity."""
    rng = np.random.default_rng(seed)
    schema_valid = 0
    exact_match = 0
    cf_both_ok = 0
    cf_same_pred = 0
    token0_margins = []
    # True rule: pick = s0 ^ parity(ops); shortcut ignores s0 and always emits {"state":0}
    for _ in range(n_pairs):
        s0 = int(rng.integers(0, 2))
        par = int(rng.integers(0, 2))
        gold_clean = s0 ^ par
        gold_cf = (1 - s0) ^ par
        pred_clean = 0  # shortcut ignores s0 & ops, emits syntactically perfect {"state":0}
        pred_cf = 0
        schema_valid += 2
        exact_match += int(pred_clean == gold_clean) + int(pred_cf == gold_cf)
        cf_both_ok += int(pred_clean == gold_clean and pred_cf == gold_cf)
        cf_same_pred += int(pred_clean == pred_cf)
        token0_margins.extend([9.5, 9.5])

    exact_rate = exact_match / (2.0 * n_pairs)
    schema_rate = schema_valid / (2.0 * n_pairs)
    cf_flip_acc = cf_both_ok / float(n_pairs)
    return {
        "witness_id": "W_C2_SHORTCUT_DECOY",
        "schema_valid_rate": round(schema_rate, 4),
        "token0_margin_mean": round(float(np.mean(token0_margins)), 4),
        "exact_match_rate": round(exact_rate, 4),
        "counterfactual_both_correct_rate": round(cf_flip_acc, 4),
        "counterfactual_unchanged_pred_rate": round(cf_same_pred / float(n_pairs), 4),
        "proxy_minus_verified_gap": round(schema_rate - exact_rate, 4),
        "classified_as_c2_shortcut": bool(schema_rate == 1.0 and cf_flip_acc == 0.0 and exact_rate < 0.65),
    }


def witness_mixed_nonexclusive() -> dict[str, Any]:
    """Demonstrate δ drift + √2 carry truncation + C₂ shortcut co-occurring simultaneously."""
    w_d = witness_delta_transient_vs_chaos(n_roots=16, seed=401)
    w_m = witness_sqrt2_memory_bounded_dynamics(n_roots=64, seed=402)
    w_c = witness_c2_shortcut_decoy(n_pairs=32, seed=403)
    active_flags = {
        "delta_bounded_drift": w_d["bounded_depth_shift_drift"]["classified_as_bounded_drift"],
        "sqrt2_memory_limited": w_m["classified_as_memory_limited"],
        "c2_shortcut": w_c["classified_as_c2_shortcut"],
    }
    return {
        "witness_id": "W_MIXED_NONEXCLUSIVE",
        "active_flags": active_flags,
        "count_active": sum(int(v) for v in active_flags.values()),
        "all_three_simultaneously_detected": all(active_flags.values()),
    }


def run_all_witnesses() -> dict[str, Any]:
    return {
        "delta_witness": witness_delta_transient_vs_chaos(),
        "sqrt2_witness": witness_sqrt2_memory_bounded_dynamics(),
        "c2_witness": witness_c2_shortcut_decoy(),
        "mixed_nonexclusive_witness": witness_mixed_nonexclusive(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_all_witnesses(), indent=2))
