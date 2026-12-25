#!/usr/bin/env python3
"""BLC-15 CPU Discovery & Held-Out Task-Family Fixtures (Frozen Models, 5 Arms, Zero Gold Leakage).

Implements four distinct benign CSP/logic task families with certified unique solutions:
  1. `sudoku9`: 9x9 benign Sudoku (30 givens, 9 classes, 81 cells, peer exclusion C = m1).
  2. `logic_csp`: Finite non-bijective 4-valued Horn/forbidden-pair logic CSP (12 vars, 4 values,
     18 binary forbidden-pair clauses + 4 anchor facts, unique solution certified).
  3. `latin6_csp` (HELD-OUT FAMILY A): 6x6 2x3-block Latin Square CSP (36 cells, 6 digits,
     12 givens, unique solution certified).
  4. `graph_3color` (HELD-OUT FAMILY B): 10-node anchored Graph 3-Coloring symbolic CSP
     (10 nodes, 3 colors, 3-4 anchors, unique 3-coloring certified).

Every family evaluates five arms at matched computation on strictly FROZEN models:
  - `forward_only`: frozen model step s+1
  - `backward_only`: exact sound constraint C alone (exact uniform-legal expectation U_C)
  - `joint`: frozen model step s + exact indicator sub-fiber projection Pi_C
  - `shuffled_1`, `shuffled_2`: frozen model step s + deranged-instance Pi_{C_shuf}
  - `exact_symbolic_verifier`: both budget-matched (capped at matched CPU node budget) and
    unbounded exact solver with explicit wall-clock accounting.

All gold-free observables (V_C, mu_viol, delta_nll_theory, U_C, H_in, margin_in) are computed
strictly without access to gold answers y*.
"""
from __future__ import annotations

import hashlib
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc14.cpu_fixtures import freeze_model, state_dict_sha256  # noqa: E402
from mechinterp.bpd.experiments.blc15.compute_accounting import budgeted_sudoku9_mrv_solve  # noqa: E402
from mechinterp.dark_fiber_gyms.sudoku_roster import delete_clues, generate_solution  # noqa: E402
from mechinterp.loopscope02.scripts.sudoku_prop import PEERS as PEERS9, UNITS as UNITS9  # noqa: E402


# ---------------------------------------------------------------------------
# Common Gold-Free Observables & Five-Arm Sub-Fiber Evaluator
# ---------------------------------------------------------------------------


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    perm = np.arange(n)
    for _ in range(100):
        rng.shuffle(perm)
        if np.all(perm != np.arange(n)):
            return perm.copy()
    return np.roll(np.arange(n), 1)


def evaluate_five_arms_projection(
    probs_s: list[np.ndarray],          # list of [E_i, K] float64 probs at step s
    probs_next: list[np.ndarray],       # list of [E_i, K] float64 probs at step s+1
    legal_masks: list[np.ndarray],      # list of [E_i, K] binary {0,1} sound masks S_C (ZERO gold leakage)
    y_trues: list[np.ndarray],          # list of [E_i] int64 true labels in 0..K-1 (evaluation ONLY)
    exact_sym_matched_accs: list[float],
    exact_sym_unbounded_accs: list[float],
    *,
    seed: int,
) -> dict[str, Any]:
    """Compute exact 5-arm accuracies, Theorem 1 identities, false-consistency gap, and gold-free observables."""
    n = len(probs_s)
    k_cls = int(probs_s[0].shape[1])
    rng1 = np.random.default_rng(seed + 17)
    rng2 = np.random.default_rng(seed + 31)
    don1 = _derangement(n, rng1)
    don2 = _derangement(n, rng2)

    acc_fs, acc_fn, acc_bwd, acc_jnt, acc_sh1, acc_sh2 = [], [], [], [], [], []
    v_c_list, mu_viol_list, u_c_list, h_in_list, margin_in_list = [], [], [], [], []
    fc_gap_list, a_rec_num, a_rec_den = [], 0.0, 0.0
    nll_raw_list, nll_proj_list, nll_gain_theory_list = [], [], []
    zero_harm_ok = True

    for i in range(n):
        ps = np.clip(probs_s[i].astype(np.float64), 1e-12, 1.0)
        ps = ps / ps.sum(axis=1, keepdims=True)
        pn = np.clip(probs_next[i].astype(np.float64), 1e-12, 1.0)
        pn = pn / pn.sum(axis=1, keepdims=True)
        m = legal_masks[i].astype(np.float64)
        y = y_trues[i]
        e = len(y)

        # Verify soundness of S_C (y* in S_C)
        assert np.all(m[np.arange(e), y] > 0.5), "Soundness violated: y* not in S_C!"

        # Gold-free observables at step s
        pred_s = np.argmax(ps, axis=1)
        pred_n = np.argmax(pn, axis=1)
        is_legal_s = m[np.arange(e), pred_s] > 0.5
        v_c = float(np.mean(~is_legal_s))
        p_sc = np.clip(np.sum(ps * m, axis=1), 1e-15, 1.0)
        mu_viol = float(np.mean(1.0 - p_sc))
        nll_gain_th = float(np.mean(-np.log(p_sc)))
        lc = np.maximum(m.sum(axis=1), 1.0)
        u_c = float(np.mean(1.0 / lc))

        # Exact indicator sub-fiber projection Pi_C
        prod = ps * m
        rs = prod.sum(axis=1, keepdims=True)
        tilde = np.where(rs > 1e-15, prod / np.maximum(rs, 1e-15), m / lc[:, None])
        pred_j = np.argmax(tilde, axis=1)

        # In-fiber entropy & margin (strictly gold-free!)
        h_in = float(np.mean(-np.sum(tilde * np.log(np.clip(tilde, 1e-12, 1.0)), axis=1) / math.log(k_cls)))
        sp = np.sort(tilde, axis=1)
        margin_in = float(np.mean(sp[:, -1] - sp[:, -2]))

        # Pointwise zero-harm verification (Theorem 1.2)
        corr_s = (pred_s == y)
        corr_j = (pred_j == y)
        if np.any(corr_s & (~corr_j)):
            zero_harm_ok = False

        # NLL verification (Theorem 1.1)
        nll_r = float(np.mean(-np.log(ps[np.arange(e), y])))
        nll_p = float(np.mean(-np.log(np.clip(tilde[np.arange(e), y], 1e-15, 1.0))))

        # Conditional recovery accuracy on violated predictions
        viol_mask = ~is_legal_s
        if np.any(viol_mask):
            a_rec_num += float(np.sum(corr_j[viol_mask]))
            a_rec_den += float(np.sum(viol_mask))

        # Shuffled constraints from deranged donor instances (marginal sparsity preserved)
        def _shuf_acc(donor_m: np.ndarray, rng: np.random.Generator) -> float:
            idx = rng.choice(donor_m.shape[0], size=e, replace=(donor_m.shape[0] < e))
            ms = donor_m[idx]
            pr = ps * ms
            rsum = pr.sum(axis=1, keepdims=True)
            eff = np.where(rsum > 1e-15, pr, ms)
            return float(np.mean(np.argmax(eff, axis=1) == y))

        acc_fs.append(float(np.mean(corr_s)))
        acc_fn.append(float(np.mean(pred_n == y)))
        acc_bwd.append(u_c)  # exact uniform-legal expectation equals E[1/|S_C|] since y* in S_C!
        acc_jnt.append(float(np.mean(corr_j)))
        acc_sh1.append(_shuf_acc(legal_masks[int(don1[i])], rng1))
        acc_sh2.append(_shuf_acc(legal_masks[int(don2[i])], rng2))

        v_c_list.append(v_c)
        mu_viol_list.append(mu_viol)
        u_c_list.append(u_c)
        h_in_list.append(h_in)
        margin_in_list.append(margin_in)
        fc_gap_list.append(float(np.mean(is_legal_s & (~corr_s))))
        nll_raw_list.append(nll_r)
        nll_proj_list.append(nll_p)
        nll_gain_theory_list.append(nll_gain_th)

    m_fs = float(np.mean(acc_fs))
    m_fn = float(np.mean(acc_fn))
    m_bwd = float(np.mean(acc_bwd))
    m_jnt = float(np.mean(acc_jnt))
    m_sh1 = float(np.mean(acc_sh1))
    m_sh2 = float(np.mean(acc_sh2))
    m_ex_m = float(np.mean(exact_sym_matched_accs))
    m_ex_u = float(np.mean(exact_sym_unbounded_accs))
    m_vc = float(np.mean(v_c_list))
    m_mu = float(np.mean(mu_viol_list))
    m_fc = float(np.mean(fc_gap_list))
    a_rec = float(a_rec_num / a_rec_den) if a_rec_den > 0 else 0.0
    d_nll_emp = float(np.mean(nll_raw_list) - np.mean(nll_proj_list))
    d_nll_th = float(np.mean(nll_gain_theory_list))

    return {
        "arms": {
            "forward_same": m_fs,
            "forward_only": m_fn,
            "backward_only": m_bwd,
            "joint": m_jnt,
            "shuffled_1": m_sh1,
            "shuffled_2": m_sh2,
            "shuffled_mean": 0.5 * (m_sh1 + m_sh2),
            "exact_sym_matched": m_ex_m,
            "exact_sym_unbounded": m_ex_u,
        },
        "gold_free_observables": {
            "v_c": m_vc,
            "mu_viol": m_mu,
            "delta_nll_theory": d_nll_th,
            "u_c": float(np.mean(u_c_list)),
            "h_in": float(np.mean(h_in_list)),
            "margin_in": float(np.mean(margin_in_list)),
            "k_classes": k_cls,
        },
        "diagnostics": {
            "delta_same": m_jnt - m_fs,
            "delta_joint_minus_fwd": m_jnt - m_fn,
            "delta_joint_minus_bwd": m_jnt - m_bwd,
            "delta_joint_minus_shuf": m_jnt - 0.5 * (m_sh1 + m_sh2),
            "delta_joint_minus_exact_matched": m_jnt - m_ex_m,
            "delta_fwd_step": m_fn - m_fs,
            "false_consistency_gap": m_fc,
            "conditional_recovery_a_rec": a_rec,
            "delta_nll_empirical": d_nll_emp,
            "delta_nll_abs_err": abs(d_nll_emp - d_nll_th),
            "zero_harm_monotonicity_verified": zero_harm_ok,
        },
    }


# ---------------------------------------------------------------------------
# Family 1: Benign 9x9 Sudoku (`sudoku9`, discovery + unseen same-family)
# ---------------------------------------------------------------------------


def _build_peer_adj9() -> torch.Tensor:
    adj = torch.zeros((81, 81), dtype=torch.float32)
    for i in range(81):
        for p in PEERS9[i]:
            adj[i, p] = 1.0
    return adj


PEER_ADJ9 = _build_peer_adj9()


class TiedSudoku9SpectrumRNN(nn.Module):
    """Pure neural peer-message-passing RNN for 9x9 Sudoku (LayerNorm-stabilized sum pooling)."""

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.val_emb = nn.Embedding(10, hidden_dim)
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim)
        self.msg_norm = nn.LayerNorm(hidden_dim)
        self.cell_upd = nn.Linear(3 * hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 9)

    def forward_trajectory(self, x_grid: torch.Tensor, steps: int = 3) -> list[torch.Tensor]:
        e = self.val_emb(x_grid)
        h = e.clone()
        adj = (PEER_ADJ9 / math.sqrt(20.0)).to(x_grid.device)
        out_logits: list[torch.Tensor] = []
        for _ in range(steps):
            msg = self.msg_norm(torch.matmul(adj, F.gelu(self.msg_proj(h))))
            upd = F.gelu(self.cell_upd(torch.cat([h, msg, e], dim=-1)))
            h = self.norm(h + upd)
            out_logits.append(self.head(h))
        return out_logits


def sudoku9_fast_m1_mask(puzzle: tuple[int, ...]) -> np.ndarray:
    """Fast gold-free 1-hop given peer-exclusion mask [81, 9] for 9x9 Sudoku."""
    mask = np.zeros((81, 9), dtype=np.float64)
    for i in range(81):
        v = puzzle[i]
        if v != 0:
            mask[i, v - 1] = 1.0
        else:
            used = {puzzle[p] for p in PEERS9[i] if puzzle[p] != 0}
            for d in range(1, 10):
                if d not in used:
                    mask[i, d - 1] = 1.0
    return mask


def run_sudoku9_root(
    root_id: int,
    tier: int,
    seen_hashes: set[str],
    *,
    seed_base: int,
    n_train: int = 24,
    n_eval: int = 16,
    clues: int = 30,
) -> dict[str, Any]:
    """Run one independent frozen 9x9 Sudoku root at maturity tier in {0, 1, 2, 3}."""
    rng = random.Random(seed_base + root_id * 997 + 13)
    puzzles: list[tuple[tuple[int, ...], tuple[int, ...], str]] = []
    attempts = 0
    while len(puzzles) < (n_train + n_eval):
        attempts += 1
        if attempts > 5000:
            raise RuntimeError(f"sudoku9 generator exhausted for root {root_id}")
        sol_s = generate_solution(rng)
        q_s = delete_clues(sol_s, clues, rng)
        if q_s is None:
            continue
        h = hashlib.sha256(q_s.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        puzzles.append(
            (
                tuple(0 if ch == "." else int(ch) for ch in q_s),
                tuple(int(ch) - 1 for ch in sol_s),
                q_s,
            )
        )

    tr_puz = puzzles[:n_train]
    ev_puz = puzzles[n_train:]

    # Train & freeze at specified maturity tier (zero fine-tuning during eval!)
    tier_cfg = {
        0: (4, 0.005),
        1: (22, 0.008),
        2: (65, 0.008),
        3: (180, 0.008),
    }
    train_steps, lr = tier_cfg[tier]
    torch.manual_seed(seed_base + root_id * 31 + 7)
    model = TiedSudoku9SpectrumRNN(hidden_dim=32)
    x_tr = torch.tensor([p[0] for p in tr_puz], dtype=torch.long)
    y_tr = torch.tensor([p[1] for p in tr_puz], dtype=torch.long)
    emp_tr = (x_tr == 0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(train_steps):
        opt.zero_grad()
        l_list = model.forward_trajectory(x_tr, steps=3)
        loss = 0.5 * F.cross_entropy(l_list[1][emp_tr], y_tr[emp_tr]) + 0.5 * F.cross_entropy(l_list[2][emp_tr], y_tr[emp_tr])
        loss.backward()
        opt.step()
    freeze_model(model)
    sd_before = state_dict_sha256(model)

    x_ev = torch.tensor([p[0] for p in ev_puz], dtype=torch.long)
    t0 = time.perf_counter()
    with torch.no_grad():
        ev_logits = model.forward_trajectory(x_ev, steps=3)
    t_fwd_ms = (time.perf_counter() - t0) * 1000.0 / n_eval

    p2_all = torch.softmax(ev_logits[1], dim=-1).numpy()
    p3_all = torch.softmax(ev_logits[2], dim=-1).numpy()

    probs_s, probs_n, masks, ys = [], [], [], []
    ex_matched_accs, ex_unb_accs = [], []
    t_bwd_sum, t_ex_m_sum, t_ex_u_sum = 0.0, 0.0, 0.0
    for i, (puz, sol, q_s) in enumerate(ev_puz):
        eidx = np.array([j for j, v in enumerate(puz) if v == 0], dtype=np.int64)
        y_e = np.array([sol[j] for j in eidx], dtype=np.int64)
        tb = time.perf_counter()
        m1 = sudoku9_fast_m1_mask(puz)
        t_bwd_sum += (time.perf_counter() - tb) * 1000.0

        # Exact symbolic verifier: budget-matched (max_nodes=0 => G_prop fixed-point only) & unbounded MRV
        res_m = budgeted_sudoku9_mrv_solve(q_s, max_nodes=0)
        t_ex_m_sum += res_m["elapsed_ms"]
        cm_m = res_m["candidate_mask"][eidx].astype(np.float64)
        ex_matched_accs.append(float(np.mean(cm_m[np.arange(len(eidx)), y_e] / np.maximum(cm_m.sum(axis=1), 1.0))))

        res_u = budgeted_sudoku9_mrv_solve(q_s, max_nodes=25000)
        t_ex_u_sum += res_u["elapsed_ms"]
        cm_u = res_u["candidate_mask"][eidx].astype(np.float64)
        ex_unb_accs.append(float(np.mean(cm_u[np.arange(len(eidx)), y_e] / np.maximum(cm_u.sum(axis=1), 1.0))))

        probs_s.append(p2_all[i, eidx])
        probs_n.append(p3_all[i, eidx])
        masks.append(m1[eidx])
        ys.append(y_e)

    assert state_dict_sha256(model) == sd_before
    ev = evaluate_five_arms_projection(
        probs_s, probs_n, masks, ys, ex_matched_accs, ex_unb_accs, seed=seed_base + root_id * 53
    )
    ev["root_id"] = f"sudoku9_r{root_id:03d}"
    ev["family"] = "sudoku9"
    ev["tier"] = tier
    ev["frozen_model_sha256"] = sd_before[:16]
    ev["timing_ms_per_instance"] = {
        "forward_only": round(t_fwd_ms, 4),
        "backward_m1": round(t_bwd_sum / n_eval, 4),
        "exact_sym_matched_gprop": round(t_ex_m_sum / n_eval, 4),
        "exact_sym_unbounded_mrv": round(t_ex_u_sum / n_eval, 4),
    }
    return ev


# ---------------------------------------------------------------------------
# Family 2: Finite Non-Bijective Symbolic Logic CSP (`logic_csp`, 12 vars, 4 vals)
# ---------------------------------------------------------------------------


def _solve_finite_csp(
    n_vars: int,
    k_vals: int,
    anchors: dict[int, int],
    forbid_edges: list[tuple[int, int, int, int]],  # (u, val_u, v, val_v) forbidden pair
    *,
    limit: int = 2,
    max_nodes: int = 100000,
) -> tuple[int, list[int] | None, int]:
    """Exact MRV backtracking solver for finite binary forbidden-pair symbolic logic CSP."""
    # Precompute neighbor forbidden bitmasks: forb[u][a] -> list of (v, bit_b)
    forb: list[list[list[tuple[int, int]]]] = [[[] for _ in range(k_vals)] for _ in range(n_vars)]
    for u, a, v, b in forbid_edges:
        forb[u][a].append((v, 1 << b))
        forb[v][b].append((u, 1 << a))

    full = (1 << k_vals) - 1
    dom = [full] * n_vars
    assign = [-1] * n_vars

    def assign_var(u: int, a: int, trail: list[tuple[int, int]]) -> bool:
        assign[u] = a
        for v, bit_b in forb[u][a]:
            if assign[v] == -1:
                if dom[v] & bit_b:
                    trail.append((v, dom[v]))
                    dom[v] &= ~bit_b
                    if dom[v] == 0:
                        return False
            elif (1 << assign[v]) == bit_b:
                return False
        return True

    init_trail: list[tuple[int, int]] = []
    for u, a in anchors.items():
        if not (dom[u] & (1 << a)):
            return 0, None, 0
        if not assign_var(u, a, init_trail):
            return 0, None, 0

    sols = 0
    first_sol: list[int] | None = None
    nodes = 0

    def bt() -> None:
        nonlocal sols, first_sol, nodes
        if sols >= limit or nodes >= max_nodes:
            return
        best, bcnt = -1, k_vals + 1
        for u in range(n_vars):
            if assign[u] != -1:
                continue
            cnt = dom[u].bit_count()
            if cnt == 0:
                return
            if cnt < bcnt:
                best, bcnt = u, cnt
                if cnt == 1:
                    break
        if best < 0:
            sols += 1
            if first_sol is None:
                first_sol = list(assign)
            return
        nodes += 1
        m = dom[best]
        while m and sols < limit and nodes < max_nodes:
            bit = m & -m
            m -= bit
            val = bit.bit_length() - 1
            trail: list[tuple[int, int]] = []
            if assign_var(best, val, trail):
                bt()
            assign[best] = -1
            for v, old_d in reversed(trail):
                dom[v] = old_d

    bt()
    return sols, first_sol, nodes


def logic_csp_1hop_mask(
    n_vars: int,
    k_vals: int,
    anchors: dict[int, int],
    forbid_edges: list[tuple[int, int, int, int]],
) -> np.ndarray:
    """Verified gold-free 1-hop anchor-clause legal mask [n_vars, k_vals] for finite logic CSP."""
    mask = np.ones((n_vars, k_vals), dtype=np.float64)
    for u, a in anchors.items():
        mask[u, :] = 0.0
        mask[u, a] = 1.0
    for u, a, v, b in forbid_edges:
        if u in anchors and anchors[u] == a and v not in anchors:
            mask[v, b] = 0.0
        if v in anchors and anchors[v] == b and u not in anchors:
            mask[u, a] = 0.0
    return mask


def generate_logic_csp_instance(
    rng: random.Random,
    seen_hashes: set[str],
    *,
    n_vars: int = 10,
    k_vals: int = 4,
    n_anchors: int = 3,
) -> dict[str, Any]:
    """Generate a certified unique-solution finite 4-valued non-bijective logic CSP instance."""
    for _ in range(2000):
        sol = [rng.randrange(k_vals) for _ in range(n_vars)]
        anchor_nodes = sorted(rng.sample(range(n_vars), n_anchors))
        anchors = {u: sol[u] for u in anchor_nodes}
        edges: list[tuple[int, int, int, int]] = []
        edge_set: set[tuple[int, int, int, int]] = set()
        non_anchors = [u for u in range(n_vars) if u not in anchors]
        # 1-hop anchor clauses (restrict 1-2 wrong values per non-anchor, preserving >=2 legal candidates)
        for v in non_anchors:
            u = rng.choice(anchor_nodes)
            wrong_bs = [b for b in range(k_vals) if b != sol[v]]
            for b in rng.sample(wrong_bs, k=rng.choice([1, 2])):
                e = (u, sol[u], v, b)
                if e not in edge_set:
                    edge_set.add(e)
                    edges.append(e)
        # Pre-generate all valid non-anchor-to-non-anchor forbidden pairs and batch-add before solving
        cand_edges = [
            (u, a, v, b)
            for idx_u, u in enumerate(non_anchors)
            for v in non_anchors[idx_u + 1 :]
            for a in range(k_vals)
            for b in range(k_vals)
            if not (a == sol[u] and b == sol[v])
        ]
        rng.shuffle(cand_edges)
        # Batch-add initial 42 clauses, then add in batches of 4 until unique solution (sols == 1)
        init_k = min(42, len(cand_edges))
        for e in cand_edges[:init_k]:
            edge_set.add(e)
            edges.append(e)
        pos = init_k
        while pos < len(cand_edges):
            sols, _, _ = _solve_finite_csp(n_vars, k_vals, anchors, edges, limit=2)
            if sols == 1:
                break
            nxt = min(pos + 4, len(cand_edges))
            for e in cand_edges[pos:nxt]:
                edge_set.add(e)
                edges.append(e)
            pos = nxt
        sols, found, _ = _solve_finite_csp(n_vars, k_vals, anchors, edges, limit=2)
        if sols != 1 or found != sol:
            continue
        m1 = logic_csp_1hop_mask(n_vars, k_vals, anchors, edges)
        ambig = sum(1 for v in non_anchors if m1[v].sum() >= 2.0) / len(non_anchors)
        if ambig < 0.70:
            continue
        sig = hashlib.sha256(
            f"{sorted(anchors.items())}|{sorted(edges)}".encode("utf-8")
        ).hexdigest()
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)
        return {
            "n_vars": n_vars,
            "k_vals": k_vals,
            "anchors": anchors,
            "edges": edges,
            "solution": sol,
            "hash": sig[:16],
        }
    raise RuntimeError("Failed to generate unique-solution logic CSP instance")


class TiedLogicCSP_GNN(nn.Module):
    """Batched weight-tied message-passing recurrent neural network for binary forbidden-pair CSPs."""

    def __init__(self, k_vals: int = 4, hidden_dim: int = 24):
        super().__init__()
        self.k_vals = k_vals
        self.val_emb = nn.Embedding(k_vals + 1, hidden_dim)  # 0 = unknown, 1..k_vals = anchor
        self.rel_w = nn.Parameter(torch.randn(k_vals * k_vals, hidden_dim, hidden_dim) * (0.5 / math.sqrt(hidden_dim)))
        self.msg_norm = nn.LayerNorm(hidden_dim)
        self.upd = nn.Linear(3 * hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, k_vals)

    def forward_batch(self, x_tokens: torch.Tensor, forb_adj_flat: torch.Tensor, steps: int = 3) -> list[torch.Tensor]:
        # x_tokens: [B, V], forb_adj_flat: [B, V, V, K*K]
        e = self.val_emb(x_tokens)  # [B, V, D]
        h = e.clone()
        out_logits: list[torch.Tensor] = []
        for _ in range(steps):
            h_rel = torch.einsum("bud,rde->bure", h, self.rel_w)  # [B, V, K^2, D]
            msg = self.msg_norm(torch.einsum("buvr,burd->bvd", forb_adj_flat, h_rel))
            h = self.norm(h + F.gelu(self.upd(torch.cat([h, msg, e], dim=-1))))
            out_logits.append(self.head(h))
        return out_logits


def _pack_logic_csp(insts: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(insts)
    nv, kv = insts[0]["n_vars"], insts[0]["k_vals"]
    tok = torch.zeros((b, nv), dtype=torch.long)
    adj = np.zeros((b, nv, nv, kv * kv), dtype=np.float32)
    y = torch.zeros((b, nv), dtype=torch.long)
    non_a_mask = torch.ones((b, nv), dtype=torch.bool)
    for bi, inst in enumerate(insts):
        for u, a in inst["anchors"].items():
            tok[bi, u] = a + 1
            non_a_mask[bi, u] = False
        for u, a, v, bv in inst["edges"]:
            adj[bi, u, v, a * kv + bv] = 1.0
            adj[bi, v, u, bv * kv + a] = 1.0
        for u, val in enumerate(inst["solution"]):
            y[bi, u] = val
    return tok, torch.from_numpy(adj), y, non_a_mask


def run_logic_csp_root(
    root_id: int,
    tier: int,
    seen_hashes: set[str],
    *,
    seed_base: int,
    n_train: int = 32,
    n_eval: int = 16,
) -> dict[str, Any]:
    """Run one independent frozen finite symbolic logic CSP root at maturity tier in {0, 1, 2, 3}."""
    rng = random.Random(seed_base + root_id * 991 + 23)
    insts = [generate_logic_csp_instance(rng, seen_hashes) for _ in range(n_train + n_eval)]
    tr_insts = insts[:n_train]
    ev_insts = insts[n_train:]
    x_tr, adj_tr, y_tr, m_tr = _pack_logic_csp(tr_insts)
    x_ev, adj_ev, y_ev, m_ev = _pack_logic_csp(ev_insts)

    tier_cfg = {
        0: (3, 0.005),
        1: (18, 0.008),
        2: (55, 0.008),
        3: (150, 0.008),
    }
    train_steps, lr = tier_cfg[tier]
    torch.manual_seed(seed_base + root_id * 37 + 11)
    model = TiedLogicCSP_GNN(k_vals=4, hidden_dim=24)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(train_steps):
        opt.zero_grad()
        l_list = model.forward_batch(x_tr, adj_tr, steps=3)
        loss = 0.5 * F.cross_entropy(l_list[1][m_tr], y_tr[m_tr]) + 0.5 * F.cross_entropy(l_list[2][m_tr], y_tr[m_tr])
        loss.backward()
        opt.step()
    freeze_model(model)
    sd_before = state_dict_sha256(model)

    tf = time.perf_counter()
    with torch.no_grad():
        ev_logits = model.forward_batch(x_ev, adj_ev, steps=3)
    t_fwd_ms = (time.perf_counter() - tf) * 1000.0 / n_eval
    p2_all = torch.softmax(ev_logits[1], dim=-1).numpy()
    p3_all = torch.softmax(ev_logits[2], dim=-1).numpy()

    probs_s, probs_n, masks, ys = [], [], [], []
    ex_matched_accs, ex_unb_accs = [], []
    t_bwd_sum, t_ex_m_sum, t_ex_u_sum = 0.0, 0.0, 0.0

    for i, inst in enumerate(ev_insts):
        non_a = np.array([u for u in range(inst["n_vars"]) if u not in inst["anchors"]], dtype=np.int64)
        y_e = np.array([inst["solution"][u] for u in non_a], dtype=np.int64)
        p2 = p2_all[i, non_a]
        p3 = p3_all[i, non_a]

        tb = time.perf_counter()
        m1 = logic_csp_1hop_mask(inst["n_vars"], inst["k_vals"], inst["anchors"], inst["edges"])[non_a]
        t_bwd_sum += (time.perf_counter() - tb) * 1000.0

        # Exact symbolic verifier: budget-matched (max_nodes=2) & unbounded
        tm = time.perf_counter()
        sols_m, found_m, _ = _solve_finite_csp(inst["n_vars"], inst["k_vals"], inst["anchors"], inst["edges"], limit=1, max_nodes=2)
        t_ex_m_sum += (time.perf_counter() - tm) * 1000.0
        if sols_m >= 1 and found_m is not None:
            ex_matched_accs.append(float(np.mean(np.array([found_m[u] for u in non_a]) == y_e)))
        else:
            ex_matched_accs.append(float(np.mean(1.0 / np.maximum(m1.sum(axis=1), 1.0))))

        tu = time.perf_counter()
        sols_u, found_u, _ = _solve_finite_csp(inst["n_vars"], inst["k_vals"], inst["anchors"], inst["edges"], limit=1, max_nodes=50000)
        t_ex_u_sum += (time.perf_counter() - tu) * 1000.0
        assert sols_u == 1 and found_u is not None
        ex_unb_accs.append(float(np.mean(np.array([found_u[u] for u in non_a]) == y_e)))

        probs_s.append(p2)
        probs_n.append(p3)
        masks.append(m1)
        ys.append(y_e)

    assert state_dict_sha256(model) == sd_before
    ev = evaluate_five_arms_projection(
        probs_s, probs_n, masks, ys, ex_matched_accs, ex_unb_accs, seed=seed_base + root_id * 59
    )
    ev["root_id"] = f"logic_csp_r{root_id:03d}"
    ev["family"] = "logic_csp"
    ev["tier"] = tier
    ev["frozen_model_sha256"] = sd_before[:16]
    ev["timing_ms_per_instance"] = {
        "forward_only": round(t_fwd_ms, 4),
        "backward_1hop": round(t_bwd_sum / n_eval, 4),
        "exact_sym_matched_cap2": round(t_ex_m_sum / n_eval, 4),
        "exact_sym_unbounded": round(t_ex_u_sum / n_eval, 4),
    }
    return ev


# ---------------------------------------------------------------------------
# Held-Out Family A: 6x6 2x3-Block Latin Square CSP (`latin6_csp`)
# ---------------------------------------------------------------------------


PEERS6: list[list[int]] = []
for _i in range(36):
    _r, _c = divmod(_i, 6)
    _br, _bc = (_r // 2) * 2, (_c // 3) * 3
    _ps = (
        {_r * 6 + cc for cc in range(6)}
        | {rr * 6 + _c for rr in range(6)}
        | {(_br + dr) * 6 + (_bc + dc) for dr in range(2) for dc in range(3)}
    )
    _ps.remove(_i)
    PEERS6.append(sorted(_ps))


def _build_peer_adj6() -> torch.Tensor:
    adj = torch.zeros((36, 36), dtype=torch.float32)
    for i in range(36):
        for p in PEERS6[i]:
            adj[i, p] = 1.0
    return adj


PEER_ADJ6 = _build_peer_adj6()


def _solve_latin6(grid_in: list[int], *, limit: int = 2, max_nodes: int = 100000) -> tuple[int, list[int] | None, int]:
    grid = list(grid_in)
    full = (1 << 6) - 1
    rm, cm, bm = [0] * 6, [0] * 6, [0] * 6
    for i, v in enumerate(grid):
        if v:
            r, c = divmod(i, 6)
            b = (r // 2) * 2 + (c // 3)
            bit = 1 << (v - 1)
            if (rm[r] | cm[c] | bm[b]) & bit:
                return 0, None, 0
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit
    sols = 0
    first_sol: list[int] | None = None
    nodes = 0

    def bt() -> None:
        nonlocal sols, first_sol, nodes
        if sols >= limit or nodes >= max_nodes:
            return
        best, bmask, bcnt = -1, 0, 7
        for i, v in enumerate(grid):
            if v:
                continue
            r, c = divmod(i, 6)
            b = (r // 2) * 2 + (c // 3)
            m = full & ~(rm[r] | cm[c] | bm[b])
            cnt = m.bit_count()
            if cnt == 0:
                return
            if cnt < bcnt:
                best, bmask, bcnt = i, m, cnt
                if cnt == 1:
                    break
        if best < 0:
            sols += 1
            if first_sol is None:
                first_sol = list(grid)
            return
        nodes += 1
        r, c = divmod(best, 6)
        b = (r // 2) * 2 + (c // 3)
        m = bmask
        while m and sols < limit and nodes < max_nodes:
            bit = m & -m
            m -= bit
            grid[best] = bit.bit_length()
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit
            bt()
            rm[r] ^= bit
            cm[c] ^= bit
            bm[b] ^= bit
            grid[best] = 0

    bt()
    return sols, first_sol, nodes


def latin6_1hop_mask(puzzle: tuple[int, ...]) -> np.ndarray:
    """Verified gold-free 1-hop peer legal mask [36, 6] for 6x6 2x3-block Latin CSP."""
    mask = np.zeros((36, 6), dtype=np.float64)
    for i in range(36):
        v = puzzle[i]
        if v != 0:
            mask[i, v - 1] = 1.0
        else:
            used = {puzzle[p] for p in PEERS6[i] if puzzle[p] != 0}
            for d in range(1, 7):
                if d not in used:
                    mask[i, d - 1] = 1.0
    return mask


def _generate_latin6_puzzle(rng: random.Random, seen_hashes: set[str], target_clues: int = 12) -> tuple[tuple[int, ...], tuple[int, ...]]:
    # Base valid 6x6 2x3-block solution, randomly permuted across bands/rows/stacks/cols/digits
    base = [
        [1, 2, 3, 4, 5, 6],
        [4, 5, 6, 1, 2, 3],
        [2, 3, 1, 5, 6, 4],
        [5, 6, 4, 2, 3, 1],
        [3, 1, 2, 6, 4, 5],
        [6, 4, 5, 3, 1, 2],
    ]
    for _ in range(2000):
        bands = rng.sample(range(3), 3)
        rows = [2 * b + r for b in bands for r in rng.sample(range(2), 2)]
        stacks = rng.sample(range(2), 2)
        cols = [3 * s + c for s in stacks for c in rng.sample(range(3), 3)]
        digs = rng.sample(range(1, 7), 6)
        sol = [digs[base[r][c] - 1] for r in rows for c in cols]
        grid = list(sol)
        idxs = list(range(36))
        rng.shuffle(idxs)
        for i in idxs:
            if sum(1 for v in grid if v != 0) <= target_clues:
                break
            old = grid[i]
            grid[i] = 0
            s_cnt, _, _ = _solve_latin6(grid, limit=2)
            if s_cnt != 1:
                grid[i] = old
        if sum(1 for v in grid if v != 0) > target_clues + 2:
            continue
        sig = hashlib.sha256(bytes(grid)).hexdigest()
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)
        return tuple(grid), tuple(v - 1 for v in sol)
    raise RuntimeError("Failed to generate unique 6x6 Latin CSP puzzle")


class TiedLatin6RNN(nn.Module):
    """Weight-tied sum-pooling recurrent model for held-out 6x6 Latin CSP."""

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.val_emb = nn.Embedding(7, hidden_dim)
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim)
        self.cell_upd = nn.Linear(3 * hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 6)

    def forward_trajectory(self, x_grid: torch.Tensor, steps: int = 3) -> list[torch.Tensor]:
        e = self.val_emb(x_grid)
        h = e.clone()
        adj = PEER_ADJ6.to(x_grid.device)
        out: list[torch.Tensor] = []
        for _ in range(steps):
            msg = torch.matmul(adj, F.gelu(self.msg_proj(h)))
            h = self.norm(h + F.gelu(self.cell_upd(torch.cat([h, msg, e], dim=-1))))
            out.append(self.head(h))
        return out


def run_latin6_root(
    root_id: int,
    tier: int,
    seen_hashes: set[str],
    *,
    seed_base: int,
    n_train: int = 24,
    n_eval: int = 16,
) -> dict[str, Any]:
    """Run one independent frozen held-out 6x6 Latin CSP root at maturity tier in {0, 1, 2, 3}."""
    rng = random.Random(seed_base + root_id * 977 + 29)
    puzzles = [_generate_latin6_puzzle(rng, seen_hashes) for _ in range(n_train + n_eval)]
    tr_puz = puzzles[:n_train]
    ev_puz = puzzles[n_train:]

    tier_cfg = {
        0: (5, 0.008),
        1: (22, 0.015),
        2: (65, 0.020),
        3: (160, 0.025),
    }
    train_steps, lr = tier_cfg[tier]
    torch.manual_seed(seed_base + root_id * 41 + 13)
    model = TiedLatin6RNN(hidden_dim=32)
    x_tr = torch.tensor([p[0] for p in tr_puz], dtype=torch.long)
    y_tr = torch.tensor([p[1] for p in tr_puz], dtype=torch.long)
    emp_tr = (x_tr == 0)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(train_steps):
        opt.zero_grad()
        l_list = model.forward_trajectory(x_tr, steps=3)
        loss = 0.5 * F.cross_entropy(l_list[1][emp_tr], y_tr[emp_tr]) + 0.5 * F.cross_entropy(l_list[2][emp_tr], y_tr[emp_tr])
        loss.backward()
        opt.step()
    freeze_model(model)
    sd_before = state_dict_sha256(model)

    x_ev = torch.tensor([p[0] for p in ev_puz], dtype=torch.long)
    t0 = time.perf_counter()
    with torch.no_grad():
        ev_logits = model.forward_trajectory(x_ev, steps=3)
    t_fwd_ms = (time.perf_counter() - t0) * 1000.0 / n_eval

    p2_all = torch.softmax(ev_logits[1], dim=-1).numpy()
    p3_all = torch.softmax(ev_logits[2], dim=-1).numpy()

    probs_s, probs_n, masks, ys = [], [], [], []
    ex_matched_accs, ex_unb_accs = [], []
    t_bwd_sum, t_ex_m_sum, t_ex_u_sum = 0.0, 0.0, 0.0
    for i, (puz, sol) in enumerate(ev_puz):
        eidx = np.array([j for j, v in enumerate(puz) if v == 0], dtype=np.int64)
        y_e = np.array([sol[j] for j in eidx], dtype=np.int64)
        tb = time.perf_counter()
        m1 = latin6_1hop_mask(puz)[eidx]
        t_bwd_sum += (time.perf_counter() - tb) * 1000.0

        # Exact symbolic verifier: budget-matched (max_nodes=2) & unbounded
        tm = time.perf_counter()
        sm, gm, _ = _solve_latin6(list(puz), limit=1, max_nodes=2)
        t_ex_m_sum += (time.perf_counter() - tm) * 1000.0
        if sm >= 1 and gm is not None:
            ex_matched_accs.append(float(np.mean(np.array([gm[j] - 1 for j in eidx]) == y_e)))
        else:
            ex_matched_accs.append(float(np.mean(1.0 / np.maximum(m1.sum(axis=1), 1.0))))

        tu = time.perf_counter()
        su, gu, _ = _solve_latin6(list(puz), limit=1, max_nodes=50000)
        t_ex_u_sum += (time.perf_counter() - tu) * 1000.0
        assert su == 1 and gu is not None
        ex_unb_accs.append(float(np.mean(np.array([gu[j] - 1 for j in eidx]) == y_e)))

        probs_s.append(p2_all[i, eidx])
        probs_n.append(p3_all[i, eidx])
        masks.append(m1)
        ys.append(y_e)

    assert state_dict_sha256(model) == sd_before
    ev = evaluate_five_arms_projection(
        probs_s, probs_n, masks, ys, ex_matched_accs, ex_unb_accs, seed=seed_base + root_id * 61
    )
    ev["root_id"] = f"latin6_r{root_id:03d}"
    ev["family"] = "heldout_latin6_csp"
    ev["tier"] = tier
    ev["frozen_model_sha256"] = sd_before[:16]
    ev["timing_ms_per_instance"] = {
        "forward_only": round(t_fwd_ms, 4),
        "backward_1hop": round(t_bwd_sum / n_eval, 4),
        "exact_sym_matched_cap2": round(t_ex_m_sum / n_eval, 4),
        "exact_sym_unbounded": round(t_ex_u_sum / n_eval, 4),
    }
    return ev


# ---------------------------------------------------------------------------
# Held-Out Family B: 10-Node Anchored Graph 3-Coloring CSP (`graph_3color`)
# ---------------------------------------------------------------------------


def _solve_graph_3color(
    n_nodes: int,
    edges: list[tuple[int, int]],
    anchors: dict[int, int],
    *,
    limit: int = 2,
    max_nodes: int = 50000,
) -> tuple[int, list[int] | None, int]:
    nbrs: list[list[int]] = [[] for _ in range(n_nodes)]
    for u, v in edges:
        nbrs[u].append(v)
        nbrs[v].append(u)
    assign = [-1] * n_nodes
    for u, c in anchors.items():
        assign[u] = c
    for u, v in edges:
        if assign[u] != -1 and assign[u] == assign[v]:
            return 0, None, 0
    sols = 0
    first_sol: list[int] | None = None
    nodes = 0

    def bt() -> None:
        nonlocal sols, first_sol, nodes
        if sols >= limit or nodes >= max_nodes:
            return
        best, bcands = -1, None
        for u in range(n_nodes):
            if assign[u] != -1:
                continue
            used = {assign[w] for w in nbrs[u] if assign[w] != -1}
            cands = [c for c in range(3) if c not in used]
            if not cands:
                return
            if bcands is None or len(cands) < len(bcands):
                best, bcands = u, cands
                if len(cands) == 1:
                    break
        if best < 0:
            sols += 1
            if first_sol is None:
                first_sol = list(assign)
            return
        nodes += 1
        for c in bcands:
            assign[best] = c
            bt()
            assign[best] = -1
            if sols >= limit or nodes >= max_nodes:
                return

    bt()
    return sols, first_sol, nodes


def graph_3color_1hop_mask(
    n_nodes: int,
    edges: list[tuple[int, int]],
    anchors: dict[int, int],
) -> np.ndarray:
    """Verified gold-free 1-hop anchor-neighbor color-exclusion mask [n_nodes, 3]."""
    mask = np.ones((n_nodes, 3), dtype=np.float64)
    for u, c in anchors.items():
        mask[u, :] = 0.0
        mask[u, c] = 1.0
    for u, v in edges:
        if u in anchors and v not in anchors:
            mask[v, anchors[u]] = 0.0
        if v in anchors and u not in anchors:
            mask[u, anchors[v]] = 0.0
    return mask


def _generate_graph_3color_instance(
    rng: random.Random,
    seen_hashes: set[str],
    *,
    n_nodes: int = 10,
    n_anchors: int = 3,
) -> dict[str, Any]:
    for _ in range(2000):
        # Balanced 3-coloring
        sol = [i % 3 for i in range(n_nodes)]
        rng.shuffle(sol)
        # Pick 3 anchors covering all 3 colors
        by_c = [[u for u in range(n_nodes) if sol[u] == c] for c in range(3)]
        anchors = {rng.choice(by_c[c]): c for c in range(3)}
        # Candidate valid edges (endpoints have different colors)
        cand_edges = [(u, v) for u in range(n_nodes) for v in range(u + 1, n_nodes) if sol[u] != sol[v]]
        rng.shuffle(cand_edges)
        edges: list[tuple[int, int]] = []
        for e in cand_edges:
            edges.append(e)
            if len(edges) >= 16:
                s_cnt, _, _ = _solve_graph_3color(n_nodes, edges, anchors, limit=2)
                if s_cnt == 1:
                    break
        s_cnt, found, _ = _solve_graph_3color(n_nodes, edges, anchors, limit=2)
        if s_cnt != 1 or found != sol:
            continue
        non_a = [u for u in range(n_nodes) if u not in anchors]
        m1 = graph_3color_1hop_mask(n_nodes, edges, anchors)
        # Keep instances where at least half of non-anchors are still 1-hop ambiguous (>= 2 legal colors)
        if sum(1 for u in non_a if m1[u].sum() >= 2.0) < 4:
            continue
        sig = hashlib.sha256(f"{sorted(anchors.items())}|{sorted(edges)}".encode("utf-8")).hexdigest()
        if sig in seen_hashes:
            continue
        seen_hashes.add(sig)
        return {"n_nodes": n_nodes, "edges": edges, "anchors": anchors, "solution": sol, "hash": sig[:16]}
    raise RuntimeError("Failed to generate unique Graph 3-Coloring instance")


class TiedGraph3ColorGNN(nn.Module):
    """Weight-tied sum-pooling GNN for held-out Graph 3-Coloring symbolic CSP."""

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.val_emb = nn.Embedding(4, hidden_dim)  # 0=unknown, 1..3=anchor color
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim)
        self.upd = nn.Linear(3 * hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 3)

    def forward_batch(self, x_tok: torch.Tensor, adj: torch.Tensor, steps: int = 3) -> list[torch.Tensor]:
        # x_tok: [B, N], adj: [B, N, N]
        e = self.val_emb(x_tok)
        h = e.clone()
        out: list[torch.Tensor] = []
        for _ in range(steps):
            msg = torch.bmm(adj, F.gelu(self.msg_proj(h)))
            h = self.norm(h + F.gelu(self.upd(torch.cat([h, msg, e], dim=-1))))
            out.append(self.head(h))
        return out


def run_graph_3color_root(
    root_id: int,
    tier: int,
    seen_hashes: set[str],
    *,
    seed_base: int,
    n_train: int = 32,
    n_eval: int = 24,
) -> dict[str, Any]:
    """Run one independent frozen held-out Graph 3-Coloring CSP root at maturity tier in {0, 1, 2, 3}."""
    rng = random.Random(seed_base + root_id * 967 + 41)
    insts = [_generate_graph_3color_instance(rng, seen_hashes) for _ in range(n_train + n_eval)]
    tr_insts = insts[:n_train]
    ev_insts = insts[n_train:]

    def _pack(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = len(batch)
        nn_ = batch[0]["n_nodes"]
        x = torch.zeros((b, nn_), dtype=torch.long)
        adj = torch.zeros((b, nn_, nn_), dtype=torch.float32)
        y = torch.zeros((b, nn_), dtype=torch.long)
        mask = torch.ones((b, nn_), dtype=torch.bool)
        for bi, it in enumerate(batch):
            for u, c in it["anchors"].items():
                x[bi, u] = c + 1
                mask[bi, u] = False
            for u, v in it["edges"]:
                adj[bi, u, v] = 1.0
                adj[bi, v, u] = 1.0
            for u, c in enumerate(it["solution"]):
                y[bi, u] = c
        return x, adj, y, mask

    x_tr, adj_tr, y_tr, m_tr = _pack(tr_insts)
    x_ev, adj_ev, y_ev, m_ev = _pack(ev_insts)

    tier_cfg = {
        0: (4, 0.006),
        1: (18, 0.014),
        2: (55, 0.020),
        3: (150, 0.025),
    }
    train_steps, lr = tier_cfg[tier]
    torch.manual_seed(seed_base + root_id * 43 + 19)
    model = TiedGraph3ColorGNN(hidden_dim=32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(train_steps):
        opt.zero_grad()
        l_list = model.forward_batch(x_tr, adj_tr, steps=3)
        loss = 0.5 * F.cross_entropy(l_list[1][m_tr], y_tr[m_tr]) + 0.5 * F.cross_entropy(l_list[2][m_tr], y_tr[m_tr])
        loss.backward()
        opt.step()
    freeze_model(model)
    sd_before = state_dict_sha256(model)

    t0 = time.perf_counter()
    with torch.no_grad():
        ev_logits = model.forward_batch(x_ev, adj_ev, steps=3)
    t_fwd_ms = (time.perf_counter() - t0) * 1000.0 / n_eval

    p2_all = torch.softmax(ev_logits[1], dim=-1).numpy()
    p3_all = torch.softmax(ev_logits[2], dim=-1).numpy()

    probs_s, probs_n, masks, ys = [], [], [], []
    ex_matched_accs, ex_unb_accs = [], []
    t_bwd_sum, t_ex_m_sum, t_ex_u_sum = 0.0, 0.0, 0.0
    for i, it in enumerate(ev_insts):
        non_a = np.array([u for u in range(it["n_nodes"]) if u not in it["anchors"]], dtype=np.int64)
        y_e = np.array([it["solution"][u] for u in non_a], dtype=np.int64)
        tb = time.perf_counter()
        m1 = graph_3color_1hop_mask(it["n_nodes"], it["edges"], it["anchors"])[non_a]
        t_bwd_sum += (time.perf_counter() - tb) * 1000.0

        # Exact symbolic verifier: budget-matched (max_nodes=2) & unbounded
        tm = time.perf_counter()
        sm, fm, _ = _solve_graph_3color(it["n_nodes"], it["edges"], it["anchors"], limit=1, max_nodes=2)
        t_ex_m_sum += (time.perf_counter() - tm) * 1000.0
        if sm >= 1 and fm is not None:
            ex_matched_accs.append(float(np.mean(np.array([fm[u] for u in non_a]) == y_e)))
        else:
            ex_matched_accs.append(float(np.mean(1.0 / np.maximum(m1.sum(axis=1), 1.0))))

        tu = time.perf_counter()
        su, fu, _ = _solve_graph_3color(it["n_nodes"], it["edges"], it["anchors"], limit=1, max_nodes=50000)
        t_ex_u_sum += (time.perf_counter() - tu) * 1000.0
        assert su == 1 and fu is not None
        ex_unb_accs.append(float(np.mean(np.array([fu[u] for u in non_a]) == y_e)))

        probs_s.append(p2_all[i, non_a])
        probs_n.append(p3_all[i, non_a])
        masks.append(m1)
        ys.append(y_e)

    assert state_dict_sha256(model) == sd_before
    ev = evaluate_five_arms_projection(
        probs_s, probs_n, masks, ys, ex_matched_accs, ex_unb_accs, seed=seed_base + root_id * 67
    )
    ev["root_id"] = f"graph3c_r{root_id:03d}"
    ev["family"] = "heldout_graph_3color"
    ev["tier"] = tier
    ev["frozen_model_sha256"] = sd_before[:16]
    ev["timing_ms_per_instance"] = {
        "forward_only": round(t_fwd_ms, 4),
        "backward_1hop": round(t_bwd_sum / n_eval, 4),
        "exact_sym_matched_cap2": round(t_ex_m_sum / n_eval, 4),
        "exact_sym_unbounded": round(t_ex_u_sum / n_eval, 4),
    }
    return ev
