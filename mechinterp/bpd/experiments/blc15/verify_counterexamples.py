#!/usr/bin/env python3
"""BLC-15 Explicit Counterexample Verification Suite (CE-1 through CE-4).

Constructs and programmatically verifies four concrete counterexample classes proving:
  CE-1: Local symbolic consistency is strictly insufficient for global correctness
        (4x4 Sudoku, 9x9 S4_stalled Sudoku, and non-bijective finite Horn/Boolean logic).
  CE-2: Constraint redundancy (V_C = 0 => Delta_NLL = 0 and Delta_same = 0 identically;
        extra native forward step strictly dominates).
  CE-3: Soft-prior harm (Theorem 3: sound-supported heuristic flips a 100% correct legal
        prediction) and weak-model external symbolic substitution (backward_only > joint).
  CE-4: Cold-start inverse-table overhead (Q = 1 < Q* where T_build + T_lookup > T_fwd)
        vs. amortized break-even (Q >= Q*, reconciling BLC-09B).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.dark_fiber_gyms.sudoku_roster import count_solutions  # noqa: E402
from mechinterp.loopscope02.scripts import sudoku_prop as SP  # noqa: E402


def verify_ce1_consistency_insufficient() -> dict[str, Any]:
    """CE-1: Locally consistent (Phi_C = 1) yet globally incorrect (y_hat != y*, Delta_FC > 0)."""
    # --- CE-1a: Minimal unique-solution 4x4 Sudoku ---
    # Take the first certified unique-solution 4x4 puzzle from BLC-14 fixture
    fix4 = json.loads((REPO_ROOT / "mechinterp/bpd/experiments/blc14/fixtures/sudoku4_benign_64roots.json").read_text(encoding="utf-8"))
    # Find an empty cell with >= 2 given-peer-legal digits (so a wrong legal candidate exists)
    ce1a = None
    for item in fix4["roots"][0]["eval"]:
        puz = [0 if ch in ".0" else int(ch) for ch in item["puzzle"]] if isinstance(item["puzzle"], str) else list(item["puzzle"])
        sol = [int(ch) for ch in item["solution"]] if isinstance(item["solution"], str) else list(item["solution"])
        for idx in range(16):
            if puz[idx] != 0:
                continue
            r, c = divmod(idx, 4)
            br, bc = (r // 2) * 2, (c // 2) * 2
            peers = (
                {r * 4 + cc for cc in range(4)}
                | {rr * 4 + c for rr in range(4)}
                | {(br + dr) * 4 + (bc + dc) for dr in range(2) for dc in range(2)}
            ) - {idx}
            used = {puz[p] for p in peers if puz[p] != 0}
            legal = sorted(d for d in range(1, 5) if d not in used)
            if len(legal) >= 2:
                wrong_legal = [d for d in legal if d != sol[idx]][0]
                ce1a = {
                    "puzzle_4x4": puz,
                    "true_solution_4x4": sol,
                    "cell_index": idx,
                    "true_digit": sol[idx],
                    "wrong_locally_consistent_digit": wrong_legal,
                    "given_peer_legal_set": legal,
                    "phi_1hop_given_legal": True,
                    "globally_correct": False,
                    "false_consistency_indicator": 1.0,
                }
                break
        if ce1a is not None:
            break
    assert ce1a is not None

    # --- CE-1b: Non-bijective finite symbolic logic (6-var Horn/Boolean DAG) ---
    # Inputs: x0=1, x1=0, x2=1, x3=0
    # Layer 1: u0 = x0 AND x1 (=0), u1 = x2 OR x3 (=1), u2 = x0 XOR x2 (=0)
    # Output goal: q = u0 OR (u1 AND u2) (=0)
    # Candidate internal state (u0=0, u1=0, u2=1) -> predicts q_hat = 0? No, let's produce WRONG q_hat=1
    # while satisfying the local output gate q_hat = (u0_hat OR (u1_hat AND u2_hat))!
    # Specifically, if model hallucinates u1_hat=1, u2_hat=1 (wrong on u2 since x0 XOR x2 = 0),
    # then output gate predicts q_hat = 0 OR (1 AND 1) = 1 != q_true = 0, YET local output-gate
    # consistency Phi_out(u_hat, q_hat) == 1 (100% locally consistent)!
    x_in = {"x0": 1, "x1": 0, "x2": 1, "x3": 0}
    u_true = {"u0": x_in["x0"] & x_in["x1"], "u1": x_in["x2"] | x_in["x3"], "u2": x_in["x0"] ^ x_in["x2"]}
    q_true = u_true["u0"] | (u_true["u1"] & u_true["u2"])
    assert q_true == 0
    u_hat = {"u0": 0, "u1": 1, "u2": 1}  # wrong upstream u2
    q_hat = u_hat["u0"] | (u_hat["u1"] & u_hat["u2"])
    phi_local_output_gate = int(q_hat == (u_hat["u0"] | (u_hat["u1"] & u_hat["u2"])))
    # Also check: backward obligation cone from q=1 admits multiple valid (u0,u1,u2) preimages
    preimages_q1 = [
        (a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1) if (a | (b & c)) == 1
    ]
    assert phi_local_output_gate == 1 and q_hat != q_true and len(preimages_q1) == 5
    ce1b = {
        "inputs": x_in,
        "true_hidden": u_true,
        "true_output": q_true,
        "model_hallucinated_hidden": u_hat,
        "model_output": q_hat,
        "phi_local_output_gate_consistent": bool(phi_local_output_gate),
        "globally_correct": bool(q_hat == q_true),
        "num_backward_preimages_for_q1": len(preimages_q1),
        "false_consistency_indicator": 1.0,
    }

    # --- CE-1c: 9x9 S4_stalled Sudoku where wrong digit passes BOTH m1 AND G_prop yet has 0 global solutions ---
    # Classic Arto Inkala / hard unique-solution 9x9 puzzle where round-0 G_prop makes 0 deductions (S4_stalled)
    hard_q = "8..........36......7..9.2...5...7.......457.....1...3...1....68..85...1..9....4.."
    assert count_solutions(hard_q, limit=2) == 1
    tr = SP.trace_propagation(hard_q)
    assert (not tr.solved) and tr.num_rounds == 0
    g0 = SP.parse_grid(hard_q)
    mask0 = SP.candidate_mask(g0)
    # Find the unique solution via simple MRV backtrack on hard_q
    sol_grid = _solve_sudoku9(hard_q)
    assert sol_grid is not None
    ce1c = None
    for idx in range(81):
        if g0[idx] != 0:
            continue
        legal = [d + 1 for d in range(9) if mask0[idx, d]]
        wrong_cands = [d for d in legal if d != sol_grid[idx]]
        for wc in wrong_cands:
            test_grid = list(g0)
            test_grid[idx] = wc
            _, _, conflict_1round = SP.step_propagation(test_grid)
            n_sols = count_solutions(SP.format_grid(test_grid), limit=2)
            if (not conflict_1round) and n_sols == 0:
                ce1c = {
                    "puzzle_9x9": hard_q,
                    "stratum": "S4_stalled",
                    "prop_rounds_from_givens": tr.num_rounds,
                    "cell_index": idx,
                    "true_digit": sol_grid[idx],
                    "wrong_digit": wc,
                    "given_peer_legal_set": legal,
                    "passes_1hop_m1": True,
                    "passes_1round_g_prop_without_conflict": True,
                    "global_solution_count_if_committed": n_sols,
                    "false_consistency_indicator": 1.0,
                }
                break
        if ce1c is not None:
            break
    assert ce1c is not None
    return {"ce1a_sudoku4": ce1a, "ce1b_horn_boolean_dag": ce1b, "ce1c_sudoku9_s4_stalled": ce1c}


def _solve_sudoku9(puzzle: str) -> list[int] | None:
    grid = [0 if c in ".0" else int(c) for c in puzzle]
    full = (1 << 9) - 1
    rm, cm, bm = [0] * 9, [0] * 9, [0] * 9
    for i, v in enumerate(grid):
        if v:
            r, c = divmod(i, 9)
            b = (r // 3) * 3 + c // 3
            bit = 1 << (v - 1)
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit

    def bt() -> bool:
        best, bmask, bcnt = -1, 0, 10
        for i, v in enumerate(grid):
            if v:
                continue
            r, c = divmod(i, 9)
            b = (r // 3) * 3 + c // 3
            m = full & ~(rm[r] | cm[c] | bm[b])
            cnt = m.bit_count()
            if cnt == 0:
                return False
            if cnt < bcnt:
                best, bmask, bcnt = i, m, cnt
                if cnt == 1:
                    break
        if best < 0:
            return True
        r, c = divmod(best, 9)
        b = (r // 3) * 3 + c // 3
        m = bmask
        while m:
            bit = m & -m
            m -= bit
            grid[best] = bit.bit_length()
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit
            if bt():
                return True
            rm[r] ^= bit
            cm[c] ^= bit
            bm[b] ^= bit
            grid[best] = 0
        return False

    return grid if bt() else None


def verify_ce2_redundancy_and_theorem1() -> dict[str, Any]:
    """CE-2: Verify Theorem 1 exact identities & zero gain when constraint is already internalized."""
    # Construct 1,000 synthetic instances with |Y|=9, |S_C|=4, y* in S_C
    rng = np.random.default_rng(20261225)
    n = 1000
    legal_masks = np.zeros((n, 9), dtype=np.float64)
    y_true = np.zeros(n, dtype=np.int64)
    for i in range(n):
        cands = rng.choice(9, size=4, replace=False)
        legal_masks[i, cands] = 1.0
        y_true[i] = int(cands[0])

    # Case A (Internalized / Redundant, V_C = 0, mu_viol = 0, yet 50% global error!):
    # Model puts 100% probability mass strictly inside S_C, getting 50% right and 50% wrong.
    p_redundant = np.zeros((n, 9), dtype=np.float64)
    p_next_step = np.zeros((n, 9), dtype=np.float64)
    for i in range(n):
        cands = np.where(legal_masks[i] > 0.5)[0]
        others = [c for c in cands if c != y_true[i]]
        if i < 500:
            p_redundant[i, y_true[i]] = 0.70
            for o in others:
                p_redundant[i, o] = 0.10
        else:
            p_redundant[i, others[0]] = 0.65
            p_redundant[i, y_true[i]] = 0.25
            p_redundant[i, others[1]] = 0.05
            p_redundant[i, others[2]] = 0.05
        # Extra forward step fixes 120 of the 500 errors (+12.0 pp)
        p_next_step[i] = p_redundant[i].copy()
        if 500 <= i < 620:
            p_next_step[i, y_true[i]] = 0.75
            p_next_step[i, others[0]] = 0.15

    # Exact sub-fiber projection
    def _eval_case(p: np.ndarray) -> dict[str, float]:
        p_sc = np.sum(p * legal_masks, axis=1)
        mu_viol = 1.0 - p_sc
        tilde = (p * legal_masks) / p_sc[:, None]
        pred_raw = np.argmax(p, axis=1)
        pred_proj = np.argmax(tilde, axis=1)
        v_c = float(np.mean(legal_masks[np.arange(n), pred_raw] < 0.5))
        acc_raw = float(np.mean(pred_raw == y_true))
        acc_proj = float(np.mean(pred_proj == y_true))
        nll_raw = float(np.mean(-np.log(p[np.arange(n), y_true])))
        nll_proj = float(np.mean(-np.log(tilde[np.arange(n), y_true])))
        delta_nll_emp = nll_raw - nll_proj
        delta_nll_theory = float(np.mean(-np.log(np.clip(1.0 - mu_viol, 1e-15, 1.0))))
        viol_idx = legal_masks[np.arange(n), pred_raw] < 0.5
        a_rec = float(np.mean(pred_proj[viol_idx] == y_true[viol_idx])) if np.any(viol_idx) else 0.0
        delta_same_emp = acc_proj - acc_raw
        delta_same_theory = v_c * a_rec
        return {
            "v_c": v_c,
            "mu_viol": float(np.mean(mu_viol)),
            "acc_raw": acc_raw,
            "acc_proj": acc_proj,
            "false_consistency_gap": float((1.0 - v_c) - acc_raw),
            "delta_same_empirical": delta_same_emp,
            "delta_same_theory_v_times_arec": delta_same_theory,
            "delta_same_abs_err": abs(delta_same_emp - delta_same_theory),
            "delta_nll_empirical": delta_nll_emp,
            "delta_nll_theory_gold_free": delta_nll_theory,
            "delta_nll_abs_err": abs(delta_nll_emp - delta_nll_theory),
        }

    res_red = _eval_case(p_redundant)
    acc_next = float(np.mean(np.argmax(p_next_step, axis=1) == y_true))
    assert res_red["v_c"] == 0.0 and res_red["delta_same_empirical"] == 0.0
    assert res_red["delta_nll_abs_err"] < 1e-12
    assert acc_next > res_red["acc_proj"]

    # Case B (Missing Constraint, V_C > 0): Verify exact Theorem 1 identities with nonzero violations
    logits_miss = rng.normal(0.0, 1.0, size=(n, 9))
    logits_miss[np.arange(n), y_true] += 0.9
    exp_l = np.exp(logits_miss - logits_miss.max(axis=1, keepdims=True))
    p_missing = exp_l / exp_l.sum(axis=1, keepdims=True)
    res_miss = _eval_case(p_missing)
    assert res_miss["v_c"] > 0.20
    assert res_miss["delta_same_abs_err"] < 1e-12
    assert res_miss["delta_nll_abs_err"] < 1e-12

    return {
        "redundant_internalized_case": {
            **res_red,
            "forward_next_step_acc": acc_next,
            "joint_minus_forward_next": res_red["acc_proj"] - acc_next,
            "winner": "forward_only",
        },
        "missing_constraint_case_theorem1_exact_check": res_miss,
    }


def verify_ce3_soft_prior_harm_and_substitution() -> dict[str, Any]:
    """CE-3: Exact soft-prior harm (Theorem 3) and weak-model external symbolic substitution."""
    # CE-3a: Pointwise zero-harm monotonicity breaks for non-indicator heuristic w
    # S_C = {0, 1, 2}, y* = 0; model is 100% legal and 100% correct: p_s = [0.55, 0.45, 0.00]
    p_s = np.array([0.55, 0.45, 0.00], dtype=np.float64)
    w_soft = np.array([1.0 / 3.0, 1.0 / 2.0, 1.0 / 6.0], dtype=np.float64)
    y_star = 0
    pred_fwd = int(np.argmax(p_s))
    pred_joint = int(np.argmax(p_s * w_soft))
    assert pred_fwd == y_star and pred_joint != y_star
    ce3a = {
        "p_s": p_s.tolist(),
        "w_soft_scarcity": w_soft.tolist(),
        "y_star": y_star,
        "pred_forward_only": pred_fwd,
        "pred_joint_weighted": pred_joint,
        "forward_correct": True,
        "joint_correct": False,
        "pointwise_harm": -1.0,
        "ratio_check_w_over_p": {
            "w_wrong_over_w_true": float(w_soft[1] / w_soft[0]),
            "p_true_over_p_wrong": float(p_s[0] / p_s[1]),
            "theorem3_flip_condition_holds": bool(w_soft[1] / w_soft[0] > p_s[0] / p_s[1]),
        },
    }

    # CE-3b: Population substitution: noisy weak neural model degrades strong symbolic heuristic
    rng = np.random.default_rng(20261226)
    n = 2000
    # 4 legal candidates; symbolic heuristic ranks y*=0 highest 75% of the time (w0=0.50 vs w1=0.30)
    # Weak neural model has accuracy only 35% (noisy logits std=1.2)
    w = np.zeros((n, 4), dtype=np.float64)
    for i in range(n):
        if i < int(0.75 * n):
            w[i] = [0.50, 0.25, 0.15, 0.10]
        else:
            w[i] = [0.25, 0.50, 0.15, 0.10]
    logits = rng.normal(0.0, 1.2, size=(n, 4))
    logits[:, 0] += 0.35
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    p = ex / ex.sum(axis=1, keepdims=True)
    acc_fwd = float(np.mean(np.argmax(p, axis=1) == 0))
    acc_bwd = float(np.mean(np.argmax(w, axis=1) == 0))
    acc_jnt = float(np.mean(np.argmax(p * w, axis=1) == 0))
    assert acc_bwd > acc_jnt > acc_fwd
    ce3b = {
        "n_instances": n,
        "forward_only_acc": acc_fwd,
        "backward_only_acc": acc_bwd,
        "joint_acc": acc_jnt,
        "joint_minus_forward": acc_jnt - acc_fwd,
        "joint_minus_backward": acc_jnt - acc_bwd,
        "winner": "backward_only",
    }
    return {"ce3a_pointwise_soft_prior_harm": ce3a, "ce3b_weak_model_substitution": ce3b}


def verify_ce4_cold_vs_amortized_inverse_table() -> dict[str, Any]:
    """CE-4: Cold-start inverse-table penalty (Q=1 < Q*) vs amortized break-even (Q >= Q*), Theorem 4."""
    # Realistic finite permutation group S_N composition (depth D) as in BLC-07/08/09B
    rng = np.random.default_rng(20261227)
    configs = [
        {"n_sym": 64, "depth": 8, "repeats": 200},
        {"n_sym": 256, "depth": 8, "repeats": 100},
        {"n_sym": 1024, "depth": 8, "repeats": 40},
    ]
    rows: list[dict[str, Any]] = []
    for cfg in configs:
        ns, d, reps = cfg["n_sym"], cfg["depth"], cfg["repeats"]
        perms = [rng.permutation(ns).tolist() for _ in range(d)]
        queries_u = rng.integers(0, ns, size=256).tolist()
        # Precompute true targets v = P_D(...P_1(u))
        queries_v = []
        for u in queries_u:
            cur = u
            for p in perms:
                cur = p[cur]
            queries_v.append(cur)

        # 1. Measure T_fwd (direct forward evaluation: D indexed lookups)
        t0 = time.perf_counter()
        for _ in range(reps):
            for u in queries_u:
                cur = u
                for p in perms:
                    cur = p[cur]
        t_fwd_us = (time.perf_counter() - t0) * 1e6 / (reps * len(queries_u))

        # 2. Measure T_unindexed_rev (BLC-07/08 reverse scan without inverse table: D linear scans)
        t0 = time.perf_counter()
        for _ in range(max(5, reps // 10)):
            for v in queries_v[:64]:
                cur = v
                for p in reversed(perms):
                    cur = p.index(cur)
        t_unindexed_rev_us = (time.perf_counter() - t0) * 1e6 / (max(5, reps // 10) * 64)

        # 3. Measure T_build (constructing D inverse tables + composed inverse table)
        t0 = time.perf_counter()
        inv_perms = []
        for _ in range(reps):
            inv_perms = []
            for p in perms:
                inv = [0] * ns
                for i, val in enumerate(p):
                    inv[val] = i
                inv_perms.append(inv)
        t_build_us = (time.perf_counter() - t0) * 1e6 / reps

        # 4. Measure T_build_composed (single composed inverse lookup table: O(D * N) build, O(1) lookup!)
        t0 = time.perf_counter()
        comp_inv = [0] * ns
        for _ in range(reps):
            comp_inv = [0] * ns
            for u in range(ns):
                cur = u
                for p in perms:
                    cur = p[cur]
                comp_inv[cur] = u
        t_build_comp_us = (time.perf_counter() - t0) * 1e6 / reps

        # 5. Measure T_lookup_layered (D indexed inverse lookups) and T_lookup_comp (1 lookup)
        t0 = time.perf_counter()
        for _ in range(reps):
            for v in queries_v:
                cur = v
                for inv in reversed(inv_perms):
                    cur = inv[cur]
        t_lookup_layered_us = (time.perf_counter() - t0) * 1e6 / (reps * len(queries_v))

        t0 = time.perf_counter()
        for _ in range(reps):
            for v in queries_v:
                _ = comp_inv[v]
        t_lookup_comp_us = (time.perf_counter() - t0) * 1e6 / (reps * len(queries_v))

        # Exact Theorem 4 break-even Q* for composed inverse table vs forward-only
        t_cold_comp_us = t_build_comp_us + t_lookup_comp_us
        q_star_vs_fwd = (
            math.ceil(t_build_comp_us / (t_fwd_us - t_lookup_comp_us))
            if t_fwd_us > t_lookup_comp_us
            else None
        )
        # Also break-even Q* for layered inverse table vs unindexed reverse search (BLC-09B vs BLC-07/08)
        q_star_vs_unindexed = (
            math.ceil(t_build_us / (t_unindexed_rev_us - t_lookup_layered_us))
            if t_unindexed_rev_us > t_lookup_layered_us
            else None
        )

        # Verify correctness of inverse tables
        for u, v in zip(queries_u[:16], queries_v[:16]):
            cur = v
            for inv in reversed(inv_perms):
                cur = inv[cur]
            assert cur == u and comp_inv[v] == u

        rows.append(
            {
                "n_sym": ns,
                "depth": d,
                "t_fwd_us": round(t_fwd_us, 4),
                "t_unindexed_rev_us": round(t_unindexed_rev_us, 4),
                "t_build_layered_inv_us": round(t_build_us, 4),
                "t_lookup_layered_inv_us": round(t_lookup_layered_us, 4),
                "t_cold_layered_inv_us": round(t_build_us + t_lookup_layered_us, 4),
                "t_build_composed_inv_us": round(t_build_comp_us, 4),
                "t_lookup_composed_inv_us": round(t_lookup_comp_us, 4),
                "t_cold_composed_inv_us": round(t_cold_comp_us, 4),
                "cold_composed_slower_than_fwd_ratio": round(t_cold_comp_us / max(t_fwd_us, 1e-9), 2),
                "amortized_q256_composed_us": round(t_build_comp_us / 256.0 + t_lookup_comp_us, 4),
                "amortized_q1024_composed_us": round(t_build_comp_us / 1024.0 + t_lookup_comp_us, 4),
                "q_star_composed_beats_fwd": q_star_vs_fwd,
                "q_star_layered_beats_unindexed_rev": q_star_vs_unindexed,
                "cold_winner_single_query": "forward_only" if t_cold_comp_us > t_fwd_us else "composed_inv",
            }
        )
    assert all(r["cold_composed_slower_than_fwd_ratio"] > 5.0 for r in rows)
    return {"schema": "blc15.ce4_amortization.v1", "benchmarks": rows}


def main() -> int:
    out_path = THIS_DIR / "receipts" / "counterexamples_verified.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "blc15.counterexamples.v1",
        "ce1_consistency_insufficient": verify_ce1_consistency_insufficient(),
        "ce2_redundancy_and_theorem1": verify_ce2_redundancy_and_theorem1(),
        "ce3_soft_prior_harm_and_substitution": verify_ce3_soft_prior_harm_and_substitution(),
        "ce4_cold_vs_amortized_inverse_table": verify_ce4_cold_vs_amortized_inverse_table(),
        "all_assertions_passed": True,
    }
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Verified all 4 counterexample classes (CE-1..CE-4) -> {out_path.name}")
    for r in payload["ce4_cold_vs_amortized_inverse_table"]["benchmarks"]:
        print(
            f"  CE-4 N={r['n_sym']:4d} D={r['depth']}: fwd={r['t_fwd_us']:.3f}us | "
            f"cold_comp={r['t_cold_composed_inv_us']:.2f}us ({r['cold_composed_slower_than_fwd_ratio']}x slower) | "
            f"Q*_vs_fwd={r['q_star_composed_beats_fwd']} | Q*_vs_unindexed={r['q_star_layered_beats_unindexed_rev']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
