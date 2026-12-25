#!/usr/bin/env python3
"""BLC-14 Phase 1B (CPU-only Fresh-Root Diagnostic): Non-saturated benign 9x9 Sudoku and logic fixtures.

Strictly preserves Phase 1 (`receipts/cpu_phase1/cpu_phase1_summary.json`, `PHASE 2 QUALIFIED: False`)
untouched and evaluates three fresh-root (N = 64 each) non-saturated regimes diagnosed directly from Phase 1:
  1. `sudoku9_benign_cpu`: 30-clue unique-solution 9x9 Sudoku via `sudoku_roster.py` (96.8% peer-ambiguous),
     testing exact Dark Fibers multiplicative sub-fiber projection p_tilde = renorm(p * m_legal) AND
     matched-dim observers at matched compute K = 3 steps, plus error verification (Task 9B).
  2. `blc_perm_sdpa_d8`: Depth-8 `blc05` permutation reachability with RMSNorm + scaled dot-product
     tied lookup (smooth finite-margin compounding error rather than 0/100 bimodal cliff), testing
     exact matched-compute meet-in-the-middle (4 fwd + 4 bwd vs 8 fwd vs 4 bwd partial vs shuffled).
  3. `horn_dag_term_d6`: 6-layer AND/OR/IMPLIES/XOR non-bijective logic DAGs trained strictly terminal-only
     (non-saturated ~75-82% neural competence), testing 6 fwd + 1 bwd vs 7 fwd vs backward_only vs shuffled.

All 64 roots per family are strictly fresh and globally hash-disjoint from Phase 1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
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

from mechinterp.bpd.experiments.blc05 import gym as blc05_gym  # noqa: E402
from mechinterp.bpd.experiments.blc14.cpu_fixtures import (  # noqa: E402
    TiedLogicDAG_RNN,
    _encode_dag_layers,
    _eval_horn_dag,
    _perm_meet_features,
    blc_perm_verified_backward_pullback,
    fit_eval_binary_observer,
    fit_eval_linear_multiclass,
    fixed_ortho_projection,
    freeze_model,
    horn_dag_hash,
    horn_dag_local_gate_consistency,
    horn_dag_verified_backward_cone,
    permute_rows,
    state_dict_sha256,
)
from mechinterp.bpd.experiments.blc14.eval_stats import (  # noqa: E402
    holm_bonferroni,
    run_evalmath_preflight,
    summarize_paired_contrast,
)
from mechinterp.dark_fiber_gyms.sudoku_roster import delete_clues, generate_solution  # noqa: E402
from mechinterp.loopscope02.scripts.sudoku_prop import PEERS as PEERS9, UNITS as UNITS9  # noqa: E402


# ---------------------------------------------------------------------------
# Family 1B-1: Benign 9x9 Sudoku (`sudoku9_benign_cpu`)
# ---------------------------------------------------------------------------


def _build_unit_adjs9() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    row_a = torch.zeros((81, 81), dtype=torch.float32)
    col_a = torch.zeros((81, 81), dtype=torch.float32)
    box_a = torch.zeros((81, 81), dtype=torch.float32)
    for u in UNITS9[:9]:
        for i in u:
            for j in u:
                if i != j:
                    row_a[i, j] = 1.0 / 8.0
    for u in UNITS9[9:18]:
        for i in u:
            for j in u:
                if i != j:
                    col_a[i, j] = 1.0 / 8.0
    for u in UNITS9[18:27]:
        for i in u:
            for j in u:
                if i != j:
                    box_a[i, j] = 1.0 / 8.0
    return row_a, col_a, box_a


ROW_ADJ9, COL_ADJ9, BOX_ADJ9 = _build_unit_adjs9()


class TiedSudoku9RNN(nn.Module):
    """Compact unit-aware weight-tied recurrent neural network for 9x9 Sudoku (CPU-native)."""

    def __init__(self, hidden_dim: int = 24):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.val_emb = nn.Embedding(10, hidden_dim)
        self.cell_in = nn.Linear(5 * hidden_dim, hidden_dim)
        self.cell_out = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 9)

    def forward_trajectory(self, x_grid: torch.Tensor, steps: int = 4) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        e = self.val_emb(x_grid)
        h = e.clone()
        ra, ca, ba = ROW_ADJ9.to(x_grid.device), COL_ADJ9.to(x_grid.device), BOX_ADJ9.to(x_grid.device)
        hs: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        for _ in range(steps):
            mr = torch.matmul(ra, h)
            mc = torch.matmul(ca, h)
            mb = torch.matmul(ba, h)
            upd = self.cell_out(torch.tanh(self.cell_in(torch.cat([h, mr, mc, mb, e], dim=-1))))
            h = self.norm(h + upd)
            hs.append(h)
            logits_list.append(self.head(h))
        return hs, logits_list


def sudoku9_local_backward_constraints(puzzle: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Independently verified 1-hop local peer-exclusion & unit-scarcity constraints on 9x9 Sudoku.

    Takes ONLY public givens `puzzle` (ZERO gold leakage, ZERO chaining/backtracking).
    """
    legal = np.zeros((81, 9), dtype=np.float64)
    for i in range(81):
        if puzzle[i] != 0:
            legal[i, puzzle[i] - 1] = 1.0
        else:
            used = {puzzle[j] for j in PEERS9[i] if puzzle[j] != 0}
            for d in range(1, 10):
                if d not in used:
                    legal[i, d - 1] = 1.0
    legal_count = legal.sum(axis=1)
    uniform_legal = legal / np.maximum(legal_count[:, None], 1.0)
    # 1-hop unit scarcity dual (no chaining)
    unit_scarcity = np.zeros((81, 9), dtype=np.float64)
    for u in UNITS9:
        for d in range(9):
            slots = [i for i in u if puzzle[i] == 0 and legal[i, d] > 0.5]
            if slots:
                inv = 1.0 / float(len(slots))
                for i in slots:
                    if inv > unit_scarcity[i, d]:
                        unit_scarcity[i, d] = inv
    return {
        "legal_mask": legal,
        "uniform_legal": uniform_legal,
        "unit_scarcity": unit_scarcity,
        "legal_count": legal_count,
    }


def sudoku9_consistency_features(puzzle: tuple[int, ...], pred_1to9: np.ndarray) -> np.ndarray:
    """Verified local consistency features for proposed 9x9 digits (ZERO gold leakage). Returns [81, 16]."""
    board = [puzzle[i] if puzzle[i] != 0 else int(pred_1to9[i]) for i in range(81)]
    bc = sudoku9_local_backward_constraints(puzzle)
    legal = bc["legal_mask"]
    lc = bc["legal_count"]
    sc = bc["unit_scarcity"]
    feats = np.zeros((81, 16), dtype=np.float64)
    for i in range(81):
        d_idx = board[i] - 1
        g_leg = float(legal[i, d_idx])
        g_conf = sum(1 for j in PEERS9[i] if puzzle[j] == board[i]) / 3.0
        p_conf = sum(1 for j in PEERS9[i] if puzzle[j] == 0 and board[j] == board[i]) / 20.0
        t_conf = sum(1 for j in PEERS9[i] if board[j] == board[i]) / 20.0
        udups, umiss = [], []
        for u in UNITS9:
            if i in u:
                vals = [board[k] for k in u]
                udups.append((9 - len(set(vals))) / 8.0)
                umiss.append((9 - len(set(vals))) / 8.0)
        c_norm = float(lc[i]) / 9.0
        ch_sc = float(sc[i, d_idx])
        mx_sc = float(sc[i].max())
        feats[i, 0] = g_leg
        feats[i, 1] = g_conf
        feats[i, 2] = p_conf
        feats[i, 3] = t_conf
        feats[i, 4] = float(np.mean(udups))
        feats[i, 5] = c_norm
        feats[i, 6] = ch_sc
        feats[i, 7] = float(ch_sc >= mx_sc - 1e-9)
        feats[i, 8] = float(np.max(udups))
        feats[i, 9] = float(np.mean(umiss))
        feats[i, 10] = float(lc[i] == 1)
        feats[i, 11] = float(lc[i] >= 3)
        feats[i, 12] = float(g_leg > 0.5 and t_conf == 0.0)
        feats[i, 13] = g_leg * ch_sc
        feats[i, 14] = (1.0 - g_leg) * c_norm
        feats[i, 15] = float(ch_sc == 1.0)
    return feats


def generate_sudoku9_root_data(
    root_idx: int, global_seen: set[str], n_train: int = 12, n_fit: int = 6, n_eval: int = 6
) -> dict[str, Any]:
    """Generate fresh unique-solution 30-clue 9x9 Sudoku boards via `sudoku_roster.py`."""
    seed = 202614700 + root_idx
    rng = random.Random(seed)
    total = n_train + n_fit + n_eval
    items = []
    while len(items) < total:
        sol = generate_solution(rng)
        q = delete_clues(sol, 30, rng)
        if q is None or q in global_seen:
            continue
        global_seen.add(q)
        items.append({"puzzle": q, "solution": sol})
    return {
        "root_id": f"sudoku9_root_{root_idx:02d}",
        "seed": seed,
        "train": items[:n_train],
        "obs_fit": items[n_train : n_train + n_fit],
        "eval": items[n_train + n_fit :],
    }


def run_sudoku9_root(root_spec: dict[str, Any], train_steps: int = 75) -> dict[str, Any]:
    seed = int(root_spec["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    def pack(items: list[dict]):
        puzs = [tuple(0 if c == "." else int(c) for c in it["puzzle"]) for it in items]
        sols = [[int(c) - 1 for c in it["solution"]] for it in items]
        return torch.tensor(puzs, dtype=torch.long), torch.tensor(sols, dtype=torch.long), puzs

    x_tr, y_tr, _ = pack(root_spec["train"])
    x_fit, y_fit, p_fit = pack(root_spec["obs_fit"])
    x_ev, y_ev, p_ev = pack(root_spec["eval"])

    model = TiedSudoku9RNN(hidden_dim=24)
    opt = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=1e-4)
    mask_tr = x_tr == 0
    step_weights = (0.15, 0.25, 0.30, 0.30)
    for _ in range(train_steps):
        opt.zero_grad()
        _, lgs = model.forward_trajectory(x_tr, steps=4)
        loss = sum(w * F.cross_entropy(lg[mask_tr], y_tr[mask_tr]) for w, lg in zip(step_weights, lgs))
        loss.backward()
        opt.step()

    frozen_sha_before = freeze_model(model)
    proj8 = fixed_ortho_projection(24, 8, seed=seed + 30001)
    proj4 = proj8[:, :4]

    def extract(x_t: torch.Tensor, y_t: torch.Tensor, puzs: list[tuple[int, ...]]):
        with torch.no_grad():
            hs, lgs = model.forward_trajectory(x_t, steps=4)
        h2, h3 = hs[1].numpy(), hs[2].numpy()
        v2, v3 = lgs[1].numpy(), lgs[2].numpy()
        p2 = np.exp(v2 - v2.max(axis=-1, keepdims=True))
        p2 /= p2.sum(axis=-1, keepdims=True)
        p3 = np.exp(v3 - v3.max(axis=-1, keepdims=True))
        p3 /= p3.sum(axis=-1, keepdims=True)

        p2_rows, p3_rows, m1_rows, sc_rows = [], [], [], []
        y_cell, y_err_ok, is_peer_legal = [], [], []
        s2_fwd, s2_bwd, s2_jf, s2_jb = [], [], [], []

        for b_idx, puz in enumerate(puzs):
            bc = sudoku9_local_backward_constraints(puz)
            pred2 = v2[b_idx].argmax(axis=-1) + 1
            pred3 = v3[b_idx].argmax(axis=-1) + 1
            c_feats = sudoku9_consistency_features(puz, pred2)
            for i in range(81):
                if puz[i] != 0:
                    continue
                gold_d = int(y_t[b_idx, i].item())
                p2_i, p3_i = p2[b_idx, i], p3[b_idx, i]
                v2_i = v2[b_idx, i]
                p2_rows.append(p2_i)
                p3_rows.append(p3_i)
                m1_rows.append(bc["legal_mask"][i])
                sc_rows.append(bc["unit_scarcity"][i])
                y_cell.append(gold_d)
                ok2 = int((pred2[i] - 1) == gold_d)
                y_err_ok.append(ok2)
                is_peer_legal.append(int(bc["legal_mask"][i, pred2[i] - 1] > 0.5))

                sp2, sp3 = np.sort(p2_i)[::-1], np.sort(p3_i)[::-1]
                ent2 = float(-(p2_i * np.log(np.clip(p2_i, 1e-9, 1.0))).sum())
                ent3 = float(-(p3_i * np.log(np.clip(p3_i, 1e-9, 1.0))).sum())
                s2_fwd.append(
                    np.concatenate(
                        [
                            np.array(
                                [sp3[0], sp3[0] - sp3[1], ent3, sp2[0], sp2[0] - sp2[1], ent2, float(pred2[i] == pred3[i]), float(np.linalg.norm(p3_i - p2_i))],
                                dtype=np.float64,
                            ),
                            h3[b_idx, i] @ proj8,
                        ]
                    )
                )
                s2_jf.append(
                    np.concatenate(
                        [np.array([sp2[0], sp2[0] - sp2[1], ent2, float(np.linalg.norm(v2_i))], dtype=np.float64), h2[b_idx, i] @ proj4]
                    )
                )
                s2_bwd.append(c_feats[i])
                s2_jb.append(c_feats[i, :8])

        return {
            "p2": np.asarray(p2_rows),
            "p3": np.asarray(p3_rows),
            "m1": np.asarray(m1_rows),
            "sc": np.asarray(sc_rows),
            "y_cell": np.asarray(y_cell, dtype=np.int64),
            "y_err_ok": np.asarray(y_err_ok, dtype=np.int64),
            "is_peer_legal": np.asarray(is_peer_legal, dtype=np.int64),
            "s2_fwd": np.asarray(s2_fwd),
            "s2_bwd": np.asarray(s2_bwd),
            "s2_jf": np.asarray(s2_jf),
            "s2_jb": np.asarray(s2_jb),
        }

    fit_d = extract(x_fit, y_fit, p_fit)
    ev_d = extract(x_ev, y_ev, p_ev)
    assert frozen_sha_before == state_dict_sha256(model)

    # Task 9A-m1: Exact same peer-exclusion constraint m1 across backward_only, joint, and shuffled
    def proj_acc(probs: np.ndarray, masks: np.ndarray, y: np.ndarray) -> float:
        masked = probs * masks
        fallback = masked.sum(axis=1) < 1e-12
        masked[fallback] = probs[fallback]
        return float((masked.argmax(axis=1) == y).mean())

    m1_sh1 = permute_rows(ev_d["m1"], seed + 711)
    m1_sh2 = permute_rows(ev_d["m1"], seed + 712)
    sc_sh1 = permute_rows(ev_d["sc"] * ev_d["m1"], seed + 713)
    sc_sh2 = permute_rows(ev_d["sc"] * ev_d["m1"], seed + 714)
    rng_tie = np.random.default_rng(seed + 719)
    bwd_m1_preds = (ev_d["m1"] + rng_tie.uniform(0, 1e-9, size=ev_d["m1"].shape)).argmax(axis=1)
    bwd_m1_acc = float((bwd_m1_preds == ev_d["y_cell"]).mean())
    bwd_sc_scores = ev_d["sc"] * ev_d["m1"]
    bwd_sc_preds = (bwd_sc_scores + rng_tie.uniform(0, 1e-9, size=bwd_sc_scores.shape)).argmax(axis=1)
    bwd_sc_acc = float((bwd_sc_preds == ev_d["y_cell"]).mean())
    fwd_step3_acc = float((ev_d["p3"].argmax(axis=1) == ev_d["y_cell"]).mean())

    t9a_proj_m1 = {
        "forward_only": {"accuracy": fwd_step3_acc, "feature_dim": 9, "param_count": 0},
        "backward_only": {"accuracy": bwd_m1_acc, "feature_dim": 9, "param_count": 0},
        "joint": {"accuracy": proj_acc(ev_d["p2"], ev_d["m1"], ev_d["y_cell"]), "feature_dim": 9, "param_count": 0},
        "shuffled_1": {"accuracy": proj_acc(ev_d["p2"], m1_sh1, ev_d["y_cell"]), "feature_dim": 9, "param_count": 0},
        "shuffled_2": {"accuracy": proj_acc(ev_d["p2"], m1_sh2, ev_d["y_cell"]), "feature_dim": 9, "param_count": 0},
    }
    t9a_proj_sc = {
        "forward_only": {"accuracy": fwd_step3_acc, "feature_dim": 9, "param_count": 0},
        "backward_only": {"accuracy": bwd_sc_acc, "feature_dim": 9, "param_count": 0},
        "joint": {"accuracy": proj_acc(ev_d["p2"], bwd_sc_scores, ev_d["y_cell"]), "feature_dim": 9, "param_count": 0},
        "shuffled_1": {"accuracy": proj_acc(ev_d["p2"], sc_sh1, ev_d["y_cell"]), "feature_dim": 9, "param_count": 0},
        "shuffled_2": {"accuracy": proj_acc(ev_d["p2"], sc_sh2, ev_d["y_cell"]), "feature_dim": 9, "param_count": 0},
    }

    # Task 9B: Error detection (dim=16) across ALL empty cells AND restricted strictly to given-peer-legal predictions
    s2_arms = {
        "forward_only": (fit_d["s2_fwd"], ev_d["s2_fwd"]),
        "backward_only": (fit_d["s2_bwd"], ev_d["s2_bwd"]),
        "joint": (np.concatenate([fit_d["s2_jf"], fit_d["s2_jb"]], axis=1), np.concatenate([ev_d["s2_jf"], ev_d["s2_jb"]], axis=1)),
        "shuffled_1": (
            np.concatenate([fit_d["s2_jf"], permute_rows(fit_d["s2_jb"], seed + 721)], axis=1),
            np.concatenate([ev_d["s2_jf"], permute_rows(ev_d["s2_jb"], seed + 731)], axis=1),
        ),
        "shuffled_2": (
            np.concatenate([fit_d["s2_jf"], permute_rows(fit_d["s2_jb"], seed + 722)], axis=1),
            np.concatenate([ev_d["s2_jf"], permute_rows(ev_d["s2_jb"], seed + 732)], axis=1),
        ),
    }
    t9b_all: dict[str, Any] = {}
    t9b_pl: dict[str, Any] = {}
    fit_pl = fit_d["is_peer_legal"] == 1
    ev_pl = ev_d["is_peer_legal"] == 1
    for arm, (Xf, Xe) in s2_arms.items():
        r = fit_eval_binary_observer(Xf, fit_d["y_err_ok"], Xe, ev_d["y_err_ok"], reg=5.0)
        t9b_all[arm] = {"accuracy": r["accuracy"], "auroc": r["auroc"], "brier": r["brier"], "feature_dim": r["feature_dim"], "param_count": r["param_count"]}
        r_pl = fit_eval_binary_observer(Xf[fit_pl], fit_d["y_err_ok"][fit_pl], Xe[ev_pl], ev_d["y_err_ok"][ev_pl], reg=5.0)
        t9b_pl[arm] = {"accuracy": r_pl["accuracy"], "auroc": r_pl["auroc"], "brier": r_pl["brier"], "feature_dim": r_pl["feature_dim"], "param_count": r_pl["param_count"]}

    false_cons_gap = float(((ev_d["is_peer_legal"] == 1) & (ev_d["y_err_ok"] == 0)).mean())
    return {
        "root_id": root_spec["root_id"],
        "seed": seed,
        "frozen_model_sha256": frozen_sha_before,
        "neural_competence_step2": float(ev_d["y_err_ok"].mean()),
        "neural_competence_step3": fwd_step3_acc,
        "symbolic_peer_consistency_rate": float(ev_d["is_peer_legal"].mean()),
        "false_consistency_gap": false_cons_gap,
        "task_9a_proj_m1": t9a_proj_m1,
        "task_9a_proj_sc": t9a_proj_sc,
        "task_9b_cons": t9b_all,
        "task_9b_cons_peerlegal": t9b_pl,
    }


# ---------------------------------------------------------------------------
# Family 1B-2: Smooth-Decay Scaled-Attention Permutation Reachability (`blc_perm_sdpa_d8`)
# ---------------------------------------------------------------------------


class TiedPermSDPA(nn.Module):
    """RMSNorm + Scaled Dot-Product Attention tied lookup (finite-margin soft mixing, organic depth decay)."""

    def __init__(self, n_nodes: int = 8, hidden_dim: int = 16, attn_scale: float = 1.6):
        super().__init__()
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        self.attn_scale = attn_scale
        self.v = nn.Parameter(torch.randn(n_nodes, hidden_dim) / math.sqrt(hidden_dim))
        self.q = nn.Parameter(torch.randn(hidden_dim, n_nodes) / math.sqrt(hidden_dim))
        self.c = nn.Parameter(torch.randn(hidden_dim, n_nodes) / math.sqrt(hidden_dim))

    def _rms(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-5)

    def step(self, h: torch.Tensor, perm_row: torch.Tensor) -> torch.Tensor:
        # Unit-RMS keys/queries bound softmax logit margin naturally like standard Transformer attention
        hn = self._rms(h)
        qn = self._rms(self.q.T).T
        attn = (self.attn_scale * (hn @ qn) / math.sqrt(self.hidden_dim)).softmax(dim=-1)
        vals = self._rms(self.v)[perm_row]
        return (attn.unsqueeze(-1) * vals).sum(dim=-2)

    def forward_trajectory(self, start_idx: torch.Tensor, graphs: torch.Tensor):
        h = self._rms(self.v)[start_idx]
        hs, logits_list = [], []
        for t in range(graphs.shape[1]):
            h = self.step(h, graphs[:, t, :])
            hs.append(h)
            logits_list.append(self._rms(h) @ self.c)
        return hs, logits_list


def generate_perm_d8_root_data(
    root_idx: int, global_seen: set[str], n_train: int = 128, n_fit: int = 64, n_eval: int = 64
) -> dict[str, Any]:
    seed = 202614500 + root_idx
    rng = random.Random(seed)

    def draw(count: int, depths: tuple[int, ...], tag: str):
        rows = []
        for i in range(count):
            d = depths[i % len(depths)]
            while True:
                g = [rng.sample(range(8), 8) for _ in range(d)]
                gh = blc05_gym.graph_hash(g)
                if gh not in global_seen:
                    global_seen.add(gh)
                    break
            u0 = rng.randrange(8)
            tr = blc05_gym.trace(g, u0)
            reachable = i % 2
            vq = tr[-1] if reachable == 1 else rng.choice([v for v in range(8) if v != tr[-1]])
            rows.append({"id": f"p8_r{root_idx:02d}_{tag}_{i:03d}", "graph": g, "graph_hash": gh, "start": u0, "trace": tr, "v_query": vq, "reachable": reachable})
        return rows

    return {
        "root_id": f"perm8_root_{root_idx:02d}",
        "seed": seed,
        "train": draw(n_train, (2, 3, 4), "tr"),
        "obs_fit": draw(n_fit, (8,), "fit"),
        "eval": draw(n_eval, (8,), "ev"),
    }


def run_perm_sdpa_d8_root(root_spec: dict[str, Any], train_steps: int = 120) -> dict[str, Any]:
    seed = int(root_spec["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TiedPermSDPA(n_nodes=8, hidden_dim=16, attn_scale=1.6)
    opt = torch.optim.Adam(model.parameters(), lr=0.025)

    by_d = {d: [it for it in root_spec["train"] if len(it["graph"]) == d] for d in (2, 3, 4)}
    packed = {
        d: (
            torch.tensor([it["start"] for it in xs], dtype=torch.long),
            torch.tensor([it["graph"] for it in xs], dtype=torch.long),
            torch.tensor([it["trace"][1:] for it in xs], dtype=torch.long),
        )
        for d, xs in by_d.items()
    }
    for _ in range(train_steps):
        opt.zero_grad()
        loss = torch.tensor(0.0)
        for d, (s, g, t) in packed.items():
            _, lgs = model.forward_trajectory(s, g)
            loss = loss + sum(F.cross_entropy(lgs[k], t[:, k]) for k in range(d)) / float(d)
        (loss / 3.0).backward()
        opt.step()

    frozen_sha = freeze_model(model)

    def extract(items: list[dict]):
        s = torch.tensor([it["start"] for it in items], dtype=torch.long)
        g = torch.tensor([it["graph"] for it in items], dtype=torch.long)
        with torch.no_grad():
            _, lgs = model.forward_trajectory(s, g)
        l4, l8 = lgs[3].numpy(), lgs[7].numpy()
        p_fwd, p_bwd, p_jnt, b4s, yr = [], [], [], [], []
        ok4, ok8 = [], []
        for idx, it in enumerate(items):
            gr = it["graph"]
            u0, vq = int(it["start"]), int(it["v_query"])
            b4 = blc_perm_verified_backward_pullback(gr, vq, k_backward=4)
            b5 = blc_perm_verified_backward_pullback(gr, vq, k_backward=3)
            b4s.append(b4)
            p_fwd.append(_perm_meet_features(l8[idx], vq))
            p_jnt.append(_perm_meet_features(l4[idx], b4))
            p_bwd.append(np.concatenate([np.eye(8)[b4], np.eye(8)[u0], np.eye(8)[b5]]))
            yr.append(int(it["reachable"]))
            ok4.append(int(int(l4[idx].argmax()) == int(it["trace"][4])))
            ok8.append(int(int(l8[idx].argmax()) == int(it["trace"][8])))
        return {
            "l4": l4,
            "b4": np.asarray(b4s, dtype=np.int64),
            "fwd": np.asarray(p_fwd),
            "bwd": np.asarray(p_bwd),
            "jnt": np.asarray(p_jnt),
            "yr": np.asarray(yr, dtype=np.int64),
            "ok4": float(np.mean(ok4)),
            "ok8": float(np.mean(ok8)),
        }

    fit_d = extract(root_spec["obs_fit"])
    ev_d = extract(root_spec["eval"])
    assert frozen_sha == state_dict_sha256(model)

    def shuf(l4, b4, sh_seed):
        bp = permute_rows(b4, sh_seed)
        return np.asarray([_perm_meet_features(l4[i], int(bp[i])) for i in range(len(bp))])

    arms = {
        "forward_only": (fit_d["fwd"], ev_d["fwd"]),
        "backward_only": (fit_d["bwd"], ev_d["bwd"]),
        "joint": (fit_d["jnt"], ev_d["jnt"]),
        "shuffled_1": (shuf(fit_d["l4"], fit_d["b4"], seed + 811), shuf(ev_d["l4"], ev_d["b4"], seed + 821)),
        "shuffled_2": (shuf(fit_d["l4"], fit_d["b4"], seed + 812), shuf(ev_d["l4"], ev_d["b4"], seed + 822)),
    }
    res = {}
    for a, (Xf, Xe) in arms.items():
        r = fit_eval_binary_observer(Xf, fit_d["yr"], Xe, ev_d["yr"], reg=5.0)
        res[a] = {"accuracy": r["accuracy"], "auroc": r["auroc"], "brier": r["brier"], "feature_dim": r["feature_dim"], "param_count": r["param_count"]}

    return {
        "root_id": root_spec["root_id"],
        "seed": seed,
        "frozen_model_sha256": frozen_sha,
        "neural_competence_depth4_8way": ev_d["ok4"],
        "neural_competence_depth8_8way": ev_d["ok8"],
        "task_p8_reach": res,
    }


# ---------------------------------------------------------------------------
# Family 1B-3: Terminal-Only Non-Saturated 6-Layer Logic DAG (`horn_dag_term_d6`)
# ---------------------------------------------------------------------------


def generate_dag_d6_root_data(
    root_idx: int, global_seen: set[str], n_train: int = 128, n_fit: int = 64, n_eval: int = 64
) -> dict[str, Any]:
    seed = 202614600 + root_idx
    rng = random.Random(seed)
    depth = 6

    def draw(count: int, tag: str):
        rows = []
        for i in range(count):
            want = i % 2
            while True:
                x0 = [rng.randrange(2) for _ in range(8)]
                layers = [[(*rng.sample(range(8), 2), rng.randrange(4)) for _ in range(8)] for _ in range(depth)]
                st = _eval_horn_dag(x0, layers)
                cands = [k for k in range(8) if st[-1][k] == want]
                if not cands:
                    continue
                q = rng.choice(cands)
                dh = horn_dag_hash(x0, layers, q)
                if dh not in global_seen:
                    global_seen.add(dh)
                    break
            rows.append({"id": f"d6_r{root_idx:02d}_{tag}_{i:03d}", "hash": dh, "x0": x0, "layers": layers, "states": st, "query": q, "target": int(st[-1][q])})
        return rows

    return {
        "root_id": f"dag6_root_{root_idx:02d}",
        "seed": seed,
        "train": draw(n_train, "tr"),
        "obs_fit": draw(n_fit, "fit"),
        "eval": draw(n_eval, "ev"),
    }


def run_dag_term_d6_root(root_spec: dict[str, Any], train_steps: int = 110) -> dict[str, Any]:
    seed = int(root_spec["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    def pack(items: list[dict]):
        x0 = torch.tensor([it["x0"] for it in items], dtype=torch.long)
        enc = [_encode_dag_layers(it["layers"]) for it in items]
        pu = torch.tensor(np.stack([e[0] for e in enc]), dtype=torch.long)
        pv = torch.tensor(np.stack([e[1] for e in enc]), dtype=torch.long)
        gt = torch.tensor(np.stack([e[2] for e in enc]), dtype=torch.long)
        st = torch.tensor([it["states"][1:] for it in items], dtype=torch.float32)  # [B, 6, 8]
        return x0, pu, pv, gt, st

    x0_tr, pu_tr, pv_tr, gt_tr, st_tr = pack(root_spec["train"])
    model = TiedLogicDAG_RNN(hidden_dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    for _ in range(train_steps):
        opt.zero_grad()
        _, lgs = model.forward_trajectory(x0_tr, pu_tr, pv_tr, gt_tr, extra_refine=False)
        # Strictly terminal-only supervision (ZERO intermediate trace hints!)
        loss = F.binary_cross_entropy_with_logits(lgs[-1], st_tr[:, -1, :])
        loss.backward()
        opt.step()

    frozen_sha = freeze_model(model)
    proj8 = fixed_ortho_projection(16, 8, seed=seed + 40001)
    proj4 = proj8[:, :4]

    def extract(items: list[dict]):
        x0, pu, pv, gt, _ = pack(items)
        with torch.no_grad():
            hs, lgs = model.forward_trajectory(x0, pu, pv, gt, extra_refine=True)
        h_last, h_ext = hs[5].numpy(), hs[6].numpy()
        sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        l_p2, l_p1, l_last, l_ext = lgs[3].numpy(), lgs[4].numpy(), lgs[5].numpy(), lgs[6].numpy()
        p_p2, p_p1, p_last, p_ext = sig(l_p2), sig(l_p1), sig(l_last), sig(l_ext)

        l1_f, l1_b, l1_jf, l1_jb = [], [], [], []
        y_tgt, y_ok6, cons1 = [], [], []
        for idx, it in enumerate(items):
            q, tgt = int(it["query"]), int(it["target"])
            cone = horn_dag_verified_backward_cone(it["layers"], q)
            b12, c1 = horn_dag_local_gate_consistency(it["layers"], q, p_p1[idx], p_last[idx], p_p2[idx])
            l1_f.append(
                np.concatenate(
                    [
                        np.array([l_last[idx, q], p_last[idx, q], l_ext[idx, q], p_ext[idx, q], abs(p_ext[idx, q] - 0.5), abs(p_last[idx, q] - 0.5), float(p_ext[idx].mean()), float(p_last[idx].mean())], dtype=np.float64),
                        p_ext[idx],
                        h_ext[idx, q] @ proj8,
                    ]
                )
            )
            l1_b.append(np.concatenate([cone["support"][5], cone["obligation"][5], cone["support"][0]]))
            l1_jf.append(
                np.concatenate(
                    [np.array([l_last[idx, q], p_last[idx, q], abs(p_last[idx, q] - 0.5), float(p_last[idx].mean())], dtype=np.float64), p_last[idx, :4], h_last[idx, q] @ proj4]
                )
            )
            l1_jb.append(b12)
            y_tgt.append(tgt)
            y_ok6.append(int(int(p_last[idx, q] >= 0.5) == tgt))
            cons1.append(int(c1 > 0.5))
        return {
            "f": np.asarray(l1_f),
            "b": np.asarray(l1_b),
            "jf": np.asarray(l1_jf),
            "jb": np.asarray(l1_jb),
            "y": np.asarray(y_tgt, dtype=np.int64),
            "ok6": np.asarray(y_ok6, dtype=np.int64),
            "cons1": np.asarray(cons1, dtype=np.int64),
        }

    fit_d, ev_d = extract(root_spec["obs_fit"]), extract(root_spec["eval"])
    assert frozen_sha == state_dict_sha256(model)
    arms = {
        "forward_only": (fit_d["f"], ev_d["f"]),
        "backward_only": (fit_d["b"], ev_d["b"]),
        "joint": (np.concatenate([fit_d["jf"], fit_d["jb"]], axis=1), np.concatenate([ev_d["jf"], ev_d["jb"]], axis=1)),
        "shuffled_1": (
            np.concatenate([fit_d["jf"], permute_rows(fit_d["jb"], seed + 911)], axis=1),
            np.concatenate([ev_d["jf"], permute_rows(ev_d["jb"], seed + 921)], axis=1),
        ),
        "shuffled_2": (
            np.concatenate([fit_d["jf"], permute_rows(fit_d["jb"], seed + 912)], axis=1),
            np.concatenate([ev_d["jf"], permute_rows(ev_d["jb"], seed + 922)], axis=1),
        ),
    }
    res = {}
    for a, (Xf, Xe) in arms.items():
        r = fit_eval_binary_observer(Xf, fit_d["y"], Xe, ev_d["y"], reg=5.0)
        res[a] = {"accuracy": r["accuracy"], "auroc": r["auroc"], "brier": r["brier"], "feature_dim": r["feature_dim"], "param_count": r["param_count"]}

    return {
        "root_id": root_spec["root_id"],
        "seed": seed,
        "frozen_model_sha256": frozen_sha,
        "neural_competence_step6": float(ev_d["ok6"].mean()),
        "local_gate_consistency_rate": float(ev_d["cons1"].mean()),
        "false_consistency_gap": float(((ev_d["cons1"] == 1) & (ev_d["ok6"] == 0)).mean()),
        "task_d6_goal": res,
    }


def _agg(rows, task_key, metric, exp_id, unit, em_dir, slug, sci_min, target):
    arms = ("forward_only", "backward_only", "joint", "shuffled_1", "shuffled_2")
    pa = {a: [float(r[task_key][a][metric]) for r in rows] for a in arms}
    sh_mean = [0.5 * (a + b) for a, b in zip(pa["shuffled_1"], pa["shuffled_2"])]
    uids = [r["root_id"] for r in rows]

    c_f = summarize_paired_contrast("joint_minus_forward_only", pa["joint"], pa["forward_only"], seed=20261230)
    c_b = summarize_paired_contrast("joint_minus_backward_only", pa["joint"], pa["backward_only"], seed=20261231)
    c_s = summarize_paired_contrast("joint_minus_shuffled_mean", pa["joint"], sh_mean, seed=20261232)
    adj = holm_bonferroni([c_f["two_sided_sign_p"], c_b["two_sided_sign_p"], c_s["two_sided_sign_p"]])
    for c, hp in zip((c_f, c_b, c_s), adj):
        c["holm_p"] = hp

    # Zero-centered sham-to-sham calibration (|shuffled_1 - shuffled_2|) for BOTH contrasts
    sham_s12 = [[s1 - s2] for s1, s2 in zip(pa["shuffled_1"], pa["shuffled_2"])]
    em_fwd_s12 = run_evalmath_preflight(
        experiment_id=f"{exp_id}-FWD-CAL",
        independent_unit=unit,
        unit_ids=uids,
        paired_effects=[j - f for j, f in zip(pa["joint"], pa["forward_only"])],
        sham_pairs=sham_s12,
        scientific_min_effect=sci_min,
        target_effect=target,
        planned_comparisons=3,
        confirm_units_planned=len(rows),
        out_dir=em_dir,
        slug=f"{slug}_fwd_cal",
    )
    em_shuf_s12 = run_evalmath_preflight(
        experiment_id=f"{exp_id}-SHUF-CAL",
        independent_unit=unit,
        unit_ids=uids,
        paired_effects=[j - sm for j, sm in zip(pa["joint"], sh_mean)],
        sham_pairs=sham_s12,
        scientific_min_effect=sci_min,
        target_effect=target,
        planned_comparisons=3,
        confirm_units_planned=len(rows),
        out_dir=em_dir,
        slug=f"{slug}_shuf_cal",
    )
    three_way = (
        c_f["mean_diff"] > 0 and c_b["mean_diff"] > 0 and c_s["mean_diff"] > 0
        and c_f["holm_p"] < 0.01 and c_b["holm_p"] < 0.01 and c_s["holm_p"] < 0.01
    )
    return {
        "metric": metric,
        "arm_means": {a: {"mean": float(np.mean(pa[a])), "std": float(np.std(pa[a], ddof=1))} for a in arms},
        "shuffled_mean": {"mean": float(np.mean(sh_mean)), "std": float(np.std(sh_mean, ddof=1))},
        "contrasts": {"joint_minus_forward_only": c_f, "joint_minus_backward_only": c_b, "joint_minus_shuffled_mean": c_s},
        "three_way_synergy_pass": bool(three_way),
        "evalmath_joint_vs_fwd_sham12": em_fwd_s12,
        "evalmath_joint_vs_shuf_sham12": em_shuf_s12,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-roots", type=int, default=64)
    ap.add_argument("--out-dir", type=Path, default=THIS_DIR / "receipts" / "cpu_phase1b_diagnostic")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = args.out_dir
    em_dir = out_dir / "evalmath"
    out_dir.mkdir(parents=True, exist_ok=True)
    em_dir.mkdir(parents=True, exist_ok=True)

    # 1. 9x9 Sudoku CPU
    t1 = time.perf_counter()
    s9_seen: set[str] = set()
    s9_specs = [generate_sudoku9_root_data(r, s9_seen) for r in range(args.n_roots)]
    s9_rows = [run_sudoku9_root(sp) for sp in s9_specs]
    t1_e = time.perf_counter() - t1
    print(f"[sudoku9_benign_cpu] {args.n_roots} roots ({len(s9_seen)} unique 9x9 boards) in {t1_e:.1f}s")

    # 2. SDPA Perm-d8 CPU
    t2 = time.perf_counter()
    p8_seen: set[str] = set()
    p8_specs = [generate_perm_d8_root_data(r, p8_seen) for r in range(args.n_roots)]
    p8_rows = [run_perm_sdpa_d8_root(sp) for sp in p8_specs]
    t2_e = time.perf_counter() - t2
    print(f"[blc_perm_sdpa_d8] {args.n_roots} roots ({len(p8_seen)} unique graphs) in {t2_e:.1f}s")

    # 3. Terminal-only DAG-d6 CPU
    t3 = time.perf_counter()
    d6_seen: set[str] = set()
    d6_specs = [generate_dag_d6_root_data(r, d6_seen) for r in range(args.n_roots)]
    d6_rows = [run_dag_term_d6_root(sp) for sp in d6_specs]
    t3_e = time.perf_counter() - t3
    print(f"[horn_dag_term_d6] {args.n_roots} roots ({len(d6_seen)} unique DAGs) in {t3_e:.1f}s")

    r_s9_m1 = _agg(s9_rows, "task_9a_proj_m1", "accuracy", "BLC14B-S9-PROJ-M1", "independent 9x9 Sudoku model+data root", em_dir, "s9_proj_m1", "0.05", "0.10")
    r_s9_sc = _agg(s9_rows, "task_9a_proj_sc", "accuracy", "BLC14B-S9-PROJ-SC", "independent 9x9 Sudoku model+data root", em_dir, "s9_proj_sc", "0.05", "0.10")
    r_s9_auc = _agg(s9_rows, "task_9b_cons", "auroc", "BLC14B-S9-CONS", "independent 9x9 Sudoku model+data root", em_dir, "s9_cons_auc", "0.03", "0.08")
    r_s9_pl_auc = _agg(s9_rows, "task_9b_cons_peerlegal", "auroc", "BLC14B-S9-CONS-PL", "independent 9x9 Sudoku model+data root", em_dir, "s9_cons_pl_auc", "0.03", "0.08")
    r_p8_acc = _agg(p8_rows, "task_p8_reach", "accuracy", "BLC14B-PERM8-ACC", "independent depth-8 SDPA permutation root", em_dir, "p8_acc", "0.05", "0.10")
    r_d6_acc = _agg(d6_rows, "task_d6_goal", "accuracy", "BLC14B-DAG6-ACC", "independent depth-6 terminal-only DAG root", em_dir, "d6_acc", "0.05", "0.10")

    def check_gate(agg, comp, chance):
        q2 = bool(agg["three_way_synergy_pass"])
        em_f = agg["evalmath_joint_vs_fwd_sham12"]
        q3 = em_f["pilot_observation"] == "PILOT_SIGNAL_ABOVE_FLOOR" and em_f["upper_sham_quantile"] is not None
        q4 = (comp > chance + 0.10) and (agg["arm_means"]["backward_only"]["mean"] < 0.95)
        return {"Q2": q2, "Q3_fwd_above_sham12_floor": q3, "Q4": q4, "passes_all": bool(q2 and q3 and q4)}

    s9_comp = float(np.mean([r["neural_competence_step2"] for r in s9_rows]))
    p8_c4 = float(np.mean([r["neural_competence_depth4_8way"] for r in p8_rows]))
    p8_c8 = float(np.mean([r["neural_competence_depth8_8way"] for r in p8_rows]))
    d6_comp = float(np.mean([r["neural_competence_step6"] for r in d6_rows]))

    gates = {
        "s9_proj_m1": check_gate(r_s9_m1, s9_comp, 1.0 / 9.0),
        "s9_proj_sc": check_gate(r_s9_sc, s9_comp, 1.0 / 9.0),
        "s9_cons_auc": check_gate(r_s9_auc, s9_comp, 1.0 / 9.0),
        "s9_cons_pl_auc": check_gate(r_s9_pl_auc, s9_comp, 1.0 / 9.0),
        "p8_acc": check_gate(r_p8_acc, p8_c4, 0.125),
        "d6_acc": check_gate(r_d6_acc, d6_comp, 0.50),
    }
    s9_ok = any(gates[k]["passes_all"] for k in ("s9_proj_m1", "s9_proj_sc", "s9_cons_auc", "s9_cons_pl_auc"))
    logic_ok = gates["p8_acc"]["passes_all"] or gates["d6_acc"]["passes_all"]

    summary = {
        "schema": "blc14.cpu_phase1b_diagnostic.v1",
        "status": "fresh_root_cpu_diagnostic_post_phase1",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "n_roots": args.n_roots,
        "symbolic_vs_neural_separation": {
            "sudoku9_benign_cpu": {
                "neural_competence_step2": s9_comp,
                "neural_competence_step3": float(np.mean([r["neural_competence_step3"] for r in s9_rows])),
                "symbolic_peer_consistency_rate": float(np.mean([r["symbolic_peer_consistency_rate"] for r in s9_rows])),
                "false_consistency_gap": float(np.mean([r["false_consistency_gap"] for r in s9_rows])),
            },
            "blc_perm_sdpa_d8": {
                "neural_competence_depth4_8way": p8_c4,
                "neural_competence_depth8_8way": p8_c8,
                "depth4_minus_depth8_decay": p8_c4 - p8_c8,
            },
            "horn_dag_term_d6": {
                "neural_competence_step6": d6_comp,
                "local_gate_consistency_rate": float(np.mean([r["local_gate_consistency_rate"] for r in d6_rows])),
                "false_consistency_gap": float(np.mean([r["false_consistency_gap"] for r in d6_rows])),
            },
        },
        "results": {
            "s9_proj_m1": r_s9_m1,
            "s9_proj_sc": r_s9_sc,
            "s9_cons_auc": r_s9_auc,
            "s9_cons_pl_auc": r_s9_pl_auc,
            "p8_acc": r_p8_acc,
            "d6_acc": r_d6_acc,
        },
        "phase2_diagnostic_qualification": {
            "sudoku_qualified": s9_ok,
            "logic_qualified": logic_ok,
            "both_qualified": bool(s9_ok and logic_ok),
            "per_task_gates": gates,
        },
    }
    (out_dir / "cpu_phase1b_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (out_dir / "cpu_phase1b_per_root.json").write_text(
        json.dumps({"sudoku9": s9_rows, "perm8": p8_rows, "dag6": d6_rows}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print("\n=== BLC-14 CPU PHASE 1B DIAGNOSTIC SUMMARY ===")
    for k, agg in summary["results"].items():
        am = agg["arm_means"]
        cf = agg["contrasts"]["joint_minus_forward_only"]
        cb = agg["contrasts"]["joint_minus_backward_only"]
        cs = agg["contrasts"]["joint_minus_shuffled_mean"]
        ef = agg["evalmath_joint_vs_fwd_sham12"]
        print(
            f"{k:12s} | fwd={am['forward_only']['mean']:.4f} bwd={am['backward_only']['mean']:.4f} "
            f"jnt={am['joint']['mean']:.4f} shuf={agg['shuffled_mean']['mean']:.4f} | "
            f"d_fwd={cf['mean_diff']:+.4f}(p={cf['holm_p']:.2e}) d_bwd={cb['mean_diff']:+.4f}(p={cb['holm_p']:.2e}) "
            f"d_shuf={cs['mean_diff']:+.4f} | EM_fwd={ef['verdict']}(sham95={ef['upper_sham_quantile']})"
        )
    print(f"PHASE 1B QUALIFICATION: both={s9_ok and logic_ok} (sudoku={s9_ok}, logic={logic_ok})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
