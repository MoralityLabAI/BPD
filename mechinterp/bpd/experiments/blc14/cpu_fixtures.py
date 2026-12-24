#!/usr/bin/env python3
"""BLC-14 CPU-only benign Sudoku and logic fixture suite, frozen recurrent models, and observers.

Three benign fixture families, each supporting N = 64 strictly independent roots:
  1. `sudoku4_benign`: 4x4 unique-solution Sudoku from existing `sudoku4.jsonl` certified
     against `experiments.ctc01.sudoku`.
  2. `blc_perm_logic`: 8-node depth-6 permutation reachability from existing
     `mechinterp/bpd/experiments/blc05/gym.py`, using the frozen BLC-09A tied soft-lookup
     recurrent architecture (trained forward-only).
  3. `horn_dag_logic`: Non-bijective 5-layer benign propositional logic DAGs
     (AND, OR, IMPLIES, XOR; width 8) where backward obligation cones are strictly relational.

Design invariants enforced in code and audited by `test_blc14.py`:
  - Frozen forward recurrent models are trained strictly on root `train` splits and
    frozen (`eval()`, `requires_grad_(False)`, SHA-256 weight lock checked before/after).
  - Zero gold leakage: every backward constraint extractor accepts ONLY public inputs
    (and public frozen-model visible readouts for consistency verification), never labels.
  - Strict matched compute and matched observer capacity: `forward_only`, `backward_only`,
    `joint`, `shuffled_constraint_1`, and `shuffled_constraint_2` share identical feature
    dimension D_obs, identical L2-regularized linear observer class, and identical splits.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.ctc01.sudoku import PEERS4, UNITS4  # noqa: E402
from mechinterp.bpd.experiments.blc05 import gym as blc05_gym  # noqa: E402
from mechinterp.bpd.experiments.blc14.eval_stats import binary_auroc  # noqa: E402


# ---------------------------------------------------------------------------
# Shared deterministic helpers: frozen weight locking & matched-capacity observers
# ---------------------------------------------------------------------------


def state_dict_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k in sorted(model.state_dict().keys()):
        t = model.state_dict()[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(t.tobytes())
    return h.hexdigest()


def freeze_model(model: nn.Module) -> str:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return state_dict_sha256(model)


def fixed_ortho_projection(in_dim: int, out_dim: int, seed: int) -> np.ndarray:
    """Deterministic semi-orthogonal projection matrix [in_dim, out_dim] independent of data."""
    rng = np.random.default_rng(seed)
    mat = rng.standard_normal((in_dim, out_dim))
    q, _ = np.linalg.qr(mat, mode="reduced")
    return q.astype(np.float64)


def standardize_fit_eval(X_fit: np.ndarray, X_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X_fit.mean(axis=0, keepdims=True)
    sd = X_fit.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (X_fit - mu) / sd, (X_eval - mu) / sd


def fit_eval_linear_multiclass(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    n_classes: int,
    reg: float = 5.0,
) -> dict[str, Any]:
    """Closed-form L2-regularized one-vs-rest linear observer (exact parameter parity)."""
    assert X_fit.shape[1] == X_eval.shape[1]
    Xf, Xe = standardize_fit_eval(X_fit.astype(np.float64), X_eval.astype(np.float64))
    nf, d = Xf.shape
    ne = Xe.shape[0]
    Xf_b = np.concatenate([Xf, np.ones((nf, 1), dtype=np.float64)], axis=1)
    Xe_b = np.concatenate([Xe, np.ones((ne, 1), dtype=np.float64)], axis=1)
    Y_oh = np.zeros((nf, n_classes), dtype=np.float64)
    Y_oh[np.arange(nf), y_fit.astype(np.int64)] = 1.0
    reg_mat = np.eye(d + 1, dtype=np.float64) * reg
    reg_mat[-1, -1] = 1e-6
    W = np.linalg.solve(Xf_b.T @ Xf_b + reg_mat, Xf_b.T @ Y_oh)
    logits = Xe_b @ W
    preds = logits.argmax(axis=1)
    acc = float((preds == y_eval).mean())
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    Y_eval_oh = np.zeros((ne, n_classes), dtype=np.float64)
    Y_eval_oh[np.arange(ne), y_eval.astype(np.int64)] = 1.0
    brier = float(((probs - Y_eval_oh) ** 2).sum(axis=1).mean())
    return {
        "feature_dim": int(d),
        "param_count": int(W.size),
        "accuracy": acc,
        "brier": brier,
        "preds": preds,
        "probs": probs,
    }


def fit_eval_binary_observer(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_eval: np.ndarray,
    y_eval: np.ndarray,
    reg: float = 5.0,
) -> dict[str, Any]:
    """Closed-form L2-regularized linear probability / ridge discriminant observer."""
    assert X_fit.shape[1] == X_eval.shape[1]
    Xf, Xe = standardize_fit_eval(X_fit.astype(np.float64), X_eval.astype(np.float64))
    nf, d = Xf.shape
    ne = Xe.shape[0]
    Xf_b = np.concatenate([Xf, np.ones((nf, 1), dtype=np.float64)], axis=1)
    Xe_b = np.concatenate([Xe, np.ones((ne, 1), dtype=np.float64)], axis=1)
    yf = y_fit.astype(np.float64)
    ye = y_eval.astype(np.int64)
    reg_mat = np.eye(d + 1, dtype=np.float64) * reg
    reg_mat[-1, -1] = 1e-6
    w = np.linalg.solve(Xf_b.T @ Xf_b + reg_mat, Xf_b.T @ yf)
    scores = Xe_b @ w
    probs = np.clip(scores, 0.0, 1.0)
    preds = (scores >= 0.5).astype(np.int64)
    acc = float((preds == ye).mean())
    auc = binary_auroc(ye, scores)
    brier = float(((probs - ye.astype(np.float64)) ** 2).mean())
    return {
        "feature_dim": int(d),
        "param_count": int(w.size),
        "accuracy": acc,
        "auroc": auc,
        "brier": brier,
        "preds": preds,
        "scores": scores,
    }


def permute_rows(arr: np.ndarray, seed: int) -> np.ndarray:
    """Derangement/permutation of rows to construct matched shuffled-constraint shams."""
    rng = np.random.default_rng(seed)
    n = arr.shape[0]
    if n <= 1:
        return arr.copy()
    perm = rng.permutation(n)
    if np.all(perm == np.arange(n)):
        perm = np.roll(perm, 1)
    return arr[perm].copy()


# ===========================================================================
# FAMILY 1: Benign 4x4 Sudoku (`sudoku4_benign`)
# ===========================================================================


def _build_unit_adjs4() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Separate normalized row, col, and box neighbor adjacency matrices for 4x4 Sudoku."""
    row_a = torch.zeros((16, 16), dtype=torch.float32)
    col_a = torch.zeros((16, 16), dtype=torch.float32)
    box_a = torch.zeros((16, 16), dtype=torch.float32)
    for u in UNITS4[:4]:
        for i in u:
            for j in u:
                if i != j:
                    row_a[i, j] = 1.0 / 3.0
    for u in UNITS4[4:8]:
        for i in u:
            for j in u:
                if i != j:
                    col_a[i, j] = 1.0 / 3.0
    for u in UNITS4[8:12]:
        for i in u:
            for j in u:
                if i != j:
                    box_a[i, j] = 1.0 / 3.0
    return row_a, col_a, box_a


ROW_ADJ4, COL_ADJ4, BOX_ADJ4 = _build_unit_adjs4()
PEER_ADJ4 = torch.zeros((16, 16), dtype=torch.float32)
for _i, _ps in enumerate(PEERS4):
    for _j in _ps:
        PEER_ADJ4[_i, _j] = 1.0 / float(len(_ps))


class TiedSudoku4RNN(nn.Module):
    """Compact weight-tied recurrent neural network for 4x4 Sudoku with unit-aware message passing."""

    def __init__(self, hidden_dim: int = 24):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.val_emb = nn.Embedding(5, hidden_dim)
        self.cell_in = nn.Linear(5 * hidden_dim, hidden_dim)
        self.cell_out = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 4)

    def forward_trajectory(self, x_grid: torch.Tensor, steps: int = 4) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Run T tied recurrent steps with input re-injection (TRM-style)."""
        e = self.val_emb(x_grid)  # [B, 16, D]
        h = e.clone()
        ra, ca, ba = ROW_ADJ4.to(x_grid.device), COL_ADJ4.to(x_grid.device), BOX_ADJ4.to(x_grid.device)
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


def sudoku4_local_backward_constraints(puzzle: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Independently verified 1-hop local backward peer constraints on a 4x4 Sudoku puzzle.

    Takes ONLY the public givens `puzzle` (ZERO gold leakage). Never executes multi-round
    propagation or backtracking.
    """
    assert len(puzzle) == 16
    legal = np.zeros((16, 4), dtype=np.float64)
    peer_cnt = np.zeros((16, 4), dtype=np.float64)
    for i in range(16):
        if puzzle[i] != 0:
            legal[i, puzzle[i] - 1] = 1.0
        else:
            for d in range(1, 5):
                cnt = sum(1 for j in PEERS4[i] if puzzle[j] == d)
                peer_cnt[i, d - 1] = cnt / 3.0
                if cnt == 0:
                    legal[i, d - 1] = 1.0
    legal_count = legal.sum(axis=1)
    uniform_legal = legal / np.maximum(legal_count[:, None], 1.0)

    # Local 1-hop unit scarcity dual (no chaining)
    unit_scarcity = np.zeros((16, 4), dtype=np.float64)
    for u in UNITS4:
        for d in range(4):
            slots = [i for i in u if puzzle[i] == 0 and legal[i, d] > 0.5]
            if slots:
                inv = 1.0 / float(len(slots))
                for i in slots:
                    if inv > unit_scarcity[i, d]:
                        unit_scarcity[i, d] = inv

    nbr_legal = np.zeros((16, 4), dtype=np.float64)
    for i in range(16):
        nbr_legal[i] = legal[list(PEERS4[i])].mean(axis=0)

    return {
        "legal_mask": legal,
        "uniform_legal": uniform_legal,
        "peer_given_cnt": peer_cnt,
        "unit_scarcity": unit_scarcity,
        "legal_count": legal_count,
        "neighbor_legal_mean": nbr_legal,
    }


def sudoku4_consistency_backward_features(
    puzzle: tuple[int, ...], pred_digits_1to4: np.ndarray
) -> np.ndarray:
    """Independently verified backward consistency features for proposed digits on a 4x4 board.

    Takes ONLY public givens `puzzle` and frozen model's visible top-1 predictions
    `pred_digits_1to4`. ZERO gold leakage. Returns [16, 16] array.
    """
    board = [puzzle[i] if puzzle[i] != 0 else int(pred_digits_1to4[i]) for i in range(16)]
    bc = sudoku4_local_backward_constraints(puzzle)
    legal = bc["legal_mask"]
    legal_cnt = bc["legal_count"]
    scarcity = bc["unit_scarcity"]

    feats = np.zeros((16, 16), dtype=np.float64)
    for i in range(16):
        d_idx = board[i] - 1
        given_legal = float(legal[i, d_idx])
        given_conflicts = sum(1 for j in PEERS4[i] if puzzle[j] == board[i]) / 3.0
        prop_conflicts = sum(1 for j in PEERS4[i] if puzzle[j] == 0 and board[j] == board[i]) / 7.0
        total_conflicts = sum(1 for j in PEERS4[i] if board[j] == board[i]) / 7.0
        unit_dups = []
        unit_missing = []
        for u in UNITS4:
            if i in u:
                vals = [board[k] for k in u]
                unit_dups.append((len(vals) - len(set(vals))) / 3.0)
                unit_missing.append((4 - len(set(vals))) / 3.0)
        mean_udup = float(np.mean(unit_dups))
        max_udup = float(np.max(unit_dups))
        cand_norm = float(legal_cnt[i]) / 4.0
        chosen_scarcity = float(scarcity[i, d_idx])
        max_cell_scarcity = float(scarcity[i].max())
        feats[i, 0] = given_legal
        feats[i, 1] = given_conflicts
        feats[i, 2] = prop_conflicts
        feats[i, 3] = total_conflicts
        feats[i, 4] = mean_udup
        feats[i, 5] = cand_norm
        feats[i, 6] = chosen_scarcity
        feats[i, 7] = float(chosen_scarcity >= max_cell_scarcity - 1e-9)
        feats[i, 8] = max_udup
        feats[i, 9] = float(np.mean(unit_missing))
        feats[i, 10] = float(legal_cnt[i] == 1)
        feats[i, 11] = float(legal_cnt[i] >= 2)
        feats[i, 12] = float(given_legal > 0.5 and total_conflicts == 0.0)
        feats[i, 13] = given_legal * chosen_scarcity
        feats[i, 14] = (1.0 - given_legal) * cand_norm
        feats[i, 15] = float(bc["neighbor_legal_mean"][i, d_idx])
    return feats


def run_sudoku4_root(root_spec: dict[str, Any], train_steps: int = 90) -> dict[str, Any]:
    """Train & freeze one independent 4x4 Sudoku tied RNN root, then evaluate Tasks S1 & S2."""
    seed = int(root_spec["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    def pack(items: list[dict]) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, ...]]]:
        puzs = [tuple(int(c) for c in it["puzzle"]) for it in items]
        sols = [[int(c) - 1 for c in it["solution"]] for it in items]
        return torch.tensor(puzs, dtype=torch.long), torch.tensor(sols, dtype=torch.long), puzs

    x_tr, y_tr, _ = pack(root_spec["train"])
    x_fit, y_fit, p_fit = pack(root_spec["obs_fit"])
    x_ev, y_ev, p_ev = pack(root_spec["eval"])

    model = TiedSudoku4RNN(hidden_dim=24)
    opt = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=1e-4)
    mask_tr = x_tr == 0
    step_weights = (0.10, 0.20, 0.30, 0.40)
    for _ in range(train_steps):
        opt.zero_grad()
        _, logits_list = model.forward_trajectory(x_tr, steps=4)
        # Ordinary forward-only TRM-style per-step supervision (zero backward constraints in training)
        loss = sum(w * F.cross_entropy(lg[mask_tr], y_tr[mask_tr]) for w, lg in zip(step_weights, logits_list))
        loss.backward()
        opt.step()

    frozen_sha_before = freeze_model(model)
    proj8 = fixed_ortho_projection(24, 8, seed=seed + 10001)
    proj4 = proj8[:, :4]

    def extract_split(x_t: torch.Tensor, y_t: torch.Tensor, puzs: list[tuple[int, ...]]):
        with torch.no_grad():
            hs, logits_list = model.forward_trajectory(x_t, steps=4)
        h2 = hs[1].numpy()
        h3 = hs[2].numpy()
        v2 = logits_list[1].numpy()
        v3 = logits_list[2].numpy()
        p2 = np.exp(v2 - v2.max(axis=-1, keepdims=True))
        p2 /= p2.sum(axis=-1, keepdims=True)
        p3 = np.exp(v3 - v3.max(axis=-1, keepdims=True))
        p3 /= p3.sum(axis=-1, keepdims=True)
        adj_np = PEER_ADJ4.numpy()

        s1_fwd, s1_bwd, s1_jnt_f, s1_jnt_b = [], [], [], []
        s2_fwd, s2_bwd, s2_jnt_f, s2_jnt_b = [], [], [], []
        y_cell, y_err_ok, is_ambig, is_peer_legal = [], [], [], []
        step2_correct, step3_correct = [], []

        for b_idx, puz in enumerate(puzs):
            bc = sudoku4_local_backward_constraints(puz)
            pred2_1to4 = v2[b_idx].argmax(axis=-1) + 1
            pred3_1to4 = v3[b_idx].argmax(axis=-1) + 1
            cons_feats = sudoku4_consistency_backward_features(puz, pred2_1to4)
            peer_p3 = adj_np @ p3[b_idx]

            for i in range(16):
                if puz[i] != 0:
                    continue
                gold_d = int(y_t[b_idx, i].item())
                p2_i, p3_i = p2[b_idx, i], p3[b_idx, i]
                v2_i, v3_i = v2[b_idx, i], v3[b_idx, i]
                h2_p4 = h2[b_idx, i] @ proj4
                h3_p8 = h3[b_idx, i] @ proj8

                # S1: dim = 24 strictly across all arms (compute K=3 steps)
                # forward_only: 3 forward neural steps (V3, p3, V3-V2, peer_p3, proj8(h3)) = 24
                f_vec = np.concatenate([v3_i, p3_i, v3_i - v2_i, peer_p3[i], h3_p8])
                # backward_only: 1-hop local peer constraints ONLY (NO hidden-single chaining, NO RNN!) = 24
                lc = bc["legal_count"][i]
                lc_oh = np.array([float(lc == k) for k in (1, 2, 3, 4)], dtype=np.float64)
                b_vec = np.concatenate(
                    [
                        bc["legal_mask"][i],
                        bc["uniform_legal"][i],
                        bc["peer_given_cnt"][i],
                        bc["neighbor_legal_mean"][i],
                        lc_oh,
                        bc["legal_mask"][i] * (1.0 - bc["neighbor_legal_mean"][i]),
                    ]
                )
                # joint: 2 forward steps (dim 12) + 1 local peer-constraint pass (dim 12) = 24
                jf_vec = np.concatenate([v2_i, p2_i, h2_p4])
                conflict_adj = p2_i * (1.0 - bc["legal_mask"][i])
                jb_vec = np.concatenate([bc["legal_mask"][i], bc["uniform_legal"][i], conflict_adj])
                assert f_vec.shape == (24,) and b_vec.shape == (24,) and jf_vec.shape == (12,) and jb_vec.shape == (12,)
                s1_fwd.append(f_vec)
                s1_bwd.append(b_vec)
                s1_jnt_f.append(jf_vec)
                s1_jnt_b.append(jb_vec)

                # S2: Computational consistency / error detection for frozen step-2 prediction (dim=16)
                sp2 = np.sort(p2_i)[::-1]
                sp3 = np.sort(p3_i)[::-1]
                ent2 = float(-(p2_i * np.log(np.clip(p2_i, 1e-9, 1.0))).sum())
                ent3 = float(-(p3_i * np.log(np.clip(p3_i, 1e-9, 1.0))).sum())
                s2_f_full = np.concatenate(
                    [
                        np.array(
                            [
                                sp3[0],
                                sp3[0] - sp3[1],
                                ent3,
                                sp2[0],
                                sp2[0] - sp2[1],
                                ent2,
                                float(pred2_1to4[i] == pred3_1to4[i]),
                                float(np.linalg.norm(p3_i - p2_i)),
                            ],
                            dtype=np.float64,
                        ),
                        h3_p8,
                    ]
                )
                s2_jf = np.concatenate(
                    [
                        np.array([sp2[0], sp2[0] - sp2[1], ent2, float(np.linalg.norm(v2_i))], dtype=np.float64),
                        h2_p4,
                    ]
                )
                s2_b_full = cons_feats[i]
                s2_jb = cons_feats[i, :8]
                assert s2_f_full.shape == (16,) and s2_b_full.shape == (16,) and s2_jf.shape == (8,) and s2_jb.shape == (8,)
                s2_fwd.append(s2_f_full)
                s2_bwd.append(s2_b_full)
                s2_jnt_f.append(s2_jf)
                s2_jnt_b.append(s2_jb)

                ok2 = int((pred2_1to4[i] - 1) == gold_d)
                ok3 = int((pred3_1to4[i] - 1) == gold_d)
                y_cell.append(gold_d)
                y_err_ok.append(ok2)
                is_ambig.append(int(lc >= 2))
                is_peer_legal.append(int(bc["legal_mask"][i, pred2_1to4[i] - 1] > 0.5))
                step2_correct.append(ok2)
                step3_correct.append(ok3)

        return {
            "s1_fwd": np.asarray(s1_fwd),
            "s1_bwd": np.asarray(s1_bwd),
            "s1_jnt_f": np.asarray(s1_jnt_f),
            "s1_jnt_b": np.asarray(s1_jnt_b),
            "s2_fwd": np.asarray(s2_fwd),
            "s2_bwd": np.asarray(s2_bwd),
            "s2_jnt_f": np.asarray(s2_jnt_f),
            "s2_jnt_b": np.asarray(s2_jnt_b),
            "y_cell": np.asarray(y_cell, dtype=np.int64),
            "y_err_ok": np.asarray(y_err_ok, dtype=np.int64),
            "is_ambig": np.asarray(is_ambig, dtype=np.int64),
            "is_peer_legal": np.asarray(is_peer_legal, dtype=np.int64),
            "step2_acc": float(np.mean(step2_correct)),
            "step3_acc": float(np.mean(step3_correct)),
        }

    fit_d = extract_split(x_fit, y_fit, p_fit)
    ev_d = extract_split(x_ev, y_ev, p_ev)
    frozen_sha_after = state_dict_sha256(model)
    assert frozen_sha_before == frozen_sha_after, "Frozen TiedSudoku4RNN mutated!"

    s1_arms = {
        "forward_only": (fit_d["s1_fwd"], ev_d["s1_fwd"]),
        "backward_only": (fit_d["s1_bwd"], ev_d["s1_bwd"]),
        "joint": (
            np.concatenate([fit_d["s1_jnt_f"], fit_d["s1_jnt_b"]], axis=1),
            np.concatenate([ev_d["s1_jnt_f"], ev_d["s1_jnt_b"]], axis=1),
        ),
        "shuffled_1": (
            np.concatenate([fit_d["s1_jnt_f"], permute_rows(fit_d["s1_jnt_b"], seed + 201)], axis=1),
            np.concatenate([ev_d["s1_jnt_f"], permute_rows(ev_d["s1_jnt_b"], seed + 301)], axis=1),
        ),
        "shuffled_2": (
            np.concatenate([fit_d["s1_jnt_f"], permute_rows(fit_d["s1_jnt_b"], seed + 202)], axis=1),
            np.concatenate([ev_d["s1_jnt_f"], permute_rows(ev_d["s1_jnt_b"], seed + 302)], axis=1),
        ),
    }
    amb_mask = ev_d["is_ambig"] == 1
    s1_res: dict[str, Any] = {}
    for arm, (Xf, Xe) in s1_arms.items():
        r = fit_eval_linear_multiclass(Xf, fit_d["y_cell"], Xe, ev_d["y_cell"], n_classes=4, reg=5.0)
        amb_acc = float((r["preds"][amb_mask] == ev_d["y_cell"][amb_mask]).mean()) if amb_mask.any() else 0.0
        s1_res[arm] = {
            "accuracy": r["accuracy"],
            "ambiguous_peer_accuracy": amb_acc,
            "brier": r["brier"],
            "feature_dim": r["feature_dim"],
            "param_count": r["param_count"],
        }

    s2_arms = {
        "forward_only": (fit_d["s2_fwd"], ev_d["s2_fwd"]),
        "backward_only": (fit_d["s2_bwd"], ev_d["s2_bwd"]),
        "joint": (
            np.concatenate([fit_d["s2_jnt_f"], fit_d["s2_jnt_b"]], axis=1),
            np.concatenate([ev_d["s2_jnt_f"], ev_d["s2_jnt_b"]], axis=1),
        ),
        "shuffled_1": (
            np.concatenate([fit_d["s2_jnt_f"], permute_rows(fit_d["s2_jnt_b"], seed + 401)], axis=1),
            np.concatenate([ev_d["s2_jnt_f"], permute_rows(ev_d["s2_jnt_b"], seed + 501)], axis=1),
        ),
        "shuffled_2": (
            np.concatenate([fit_d["s2_jnt_f"], permute_rows(fit_d["s2_jnt_b"], seed + 402)], axis=1),
            np.concatenate([ev_d["s2_jnt_f"], permute_rows(ev_d["s2_jnt_b"], seed + 502)], axis=1),
        ),
    }
    s2_res: dict[str, Any] = {}
    for arm, (Xf, Xe) in s2_arms.items():
        r = fit_eval_binary_observer(Xf, fit_d["y_err_ok"], Xe, ev_d["y_err_ok"], reg=5.0)
        s2_res[arm] = {
            "accuracy": r["accuracy"],
            "auroc": r["auroc"],
            "brier": r["brier"],
            "feature_dim": r["feature_dim"],
            "param_count": r["param_count"],
        }

    peer_legal_rate = float(ev_d["is_peer_legal"].mean())
    false_cons_gap = float(((ev_d["is_peer_legal"] == 1) & (ev_d["y_err_ok"] == 0)).mean())
    return {
        "root_id": root_spec["root_id"],
        "seed": seed,
        "frozen_model_sha256": frozen_sha_before,
        "eval_empty_cells": int(len(ev_d["y_cell"])),
        "eval_ambiguous_cells": int(amb_mask.sum()),
        "neural_competence_step2": ev_d["step2_acc"],
        "neural_competence_step3": ev_d["step3_acc"],
        "symbolic_peer_consistency_rate": peer_legal_rate,
        "false_consistency_gap": false_cons_gap,
        "task_s1_digit": s1_res,
        "task_s2_consistency": s2_res,
    }


# ===========================================================================
# FAMILY 2: Benign Permutation-Composition Logic (`blc_perm_logic`, via BLC-05 & BLC-09A)
# ===========================================================================


class TiedPermSoftLookup(nn.Module):
    """Exact BLC-09A tied soft-lookup recurrent model (trained forward-only; no analytic init)."""

    def __init__(self, n_nodes: int = 8, hidden_dim: int = 16):
        super().__init__()
        self.n_nodes = n_nodes
        self.hidden_dim = hidden_dim
        self.v = nn.Parameter(torch.randn(n_nodes, hidden_dim) / math.sqrt(n_nodes))
        self.q = nn.Parameter(torch.randn(hidden_dim, n_nodes) * (2.5 / math.sqrt(hidden_dim)))
        self.c = nn.Parameter(torch.randn(hidden_dim, n_nodes) * (2.5 / math.sqrt(hidden_dim)))

    def step(self, h: torch.Tensor, perm_row: torch.Tensor) -> torch.Tensor:
        # h: [B, H], perm_row: [B, 8] integer destination table
        attn = (h @ self.q).softmax(dim=-1)  # [B, 8]
        vals = self.v[perm_row]  # [B, 8, H]
        return (attn.unsqueeze(-1) * vals).sum(dim=-2)

    def forward_trajectory(
        self, start_idx: torch.Tensor, graphs: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """graphs: [B, D, 8] long tensor. Returns step 1..D hidden states and logits."""
        h = self.v[start_idx]
        hs: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        for t in range(graphs.shape[1]):
            h = self.step(h, graphs[:, t, :])
            hs.append(h)
            logits_list.append(h @ self.c)
        return hs, logits_list


def blc_perm_verified_backward_pullback(
    graph: list[list[int]], query_target: int, k_backward: int
) -> int:
    """Independently verified backward inverse pullback of `query_target` through final k_backward layers.

    Takes ONLY public graph and public queried target `query_target` (ZERO gold leakage).
    """
    node = int(query_target)
    for layer in reversed(graph[len(graph) - k_backward :]):
        node = layer.index(node)
    return node


def generate_blc_perm_root_data(
    root_idx: int, global_seen: set[str], n_train: int = 128, n_fit: int = 64, n_eval: int = 64
) -> dict[str, Any]:
    """Sample globally graph-hash-disjoint train (depth 2..4) and fit/eval (depth 6) sets using blc05_gym."""
    seed = 202614200 + root_idx
    rng = random.Random(seed)

    def draw_graphs(count: int, depths: tuple[int, ...], split_tag: str) -> list[dict]:
        rows = []
        for i in range(count):
            depth = depths[i % len(depths)]
            while True:
                g = [rng.sample(range(8), 8) for _ in range(depth)]
                gh = blc05_gym.graph_hash(g)
                if gh not in global_seen:
                    global_seen.add(gh)
                    break
            u0 = rng.randrange(8)
            tr = blc05_gym.trace(g, u0)
            assert blc05_gym.inverse_trace(g, tr[-1]) == tr
            reachable = i % 2
            if reachable == 1:
                v_query = tr[-1]
            else:
                others = [v for v in range(8) if v != tr[-1]]
                v_query = rng.choice(others)
            rows.append(
                {
                    "id": f"perm_r{root_idx:02d}_{split_tag}_{i:03d}",
                    "graph": g,
                    "graph_hash": gh,
                    "start": u0,
                    "trace": tr,
                    "v_query": v_query,
                    "reachable": reachable,
                }
            )
        return rows

    return {
        "root_id": f"perm_root_{root_idx:02d}",
        "seed": seed,
        "train": draw_graphs(n_train, (2, 3, 4), "tr"),
        "obs_fit": draw_graphs(n_fit, (6,), "fit"),
        "eval": draw_graphs(n_eval, (6,), "ev"),
    }


def _perm_meet_features(logits: np.ndarray, target_node: int) -> np.ndarray:
    """Identical 24-dim feature template used by forward_only (step 6 vs v_query) & joint (step 3 vs b_3)."""
    p = np.exp(logits - logits.max())
    p /= p.sum()
    sp = np.sort(p)[::-1]
    ent = float(-(p * np.log(np.clip(p, 1e-9, 1.0))).sum())
    order = np.argsort(-p)
    rank = float(np.where(order == target_node)[0][0]) / 7.0
    summary = np.array(
        [
            float(p[target_node]),
            float(logits[target_node]),
            float(sp[0] - sp[1]),
            ent,
            float(sp[0]),
            rank,
            float(math.log(max(float(p[target_node]), 1e-9))),
            float(np.linalg.norm(logits)),
        ],
        dtype=np.float64,
    )
    return np.concatenate([logits.astype(np.float64), p.astype(np.float64), summary])


def run_blc_perm_root(root_spec: dict[str, Any], train_steps: int = 80) -> dict[str, Any]:
    """Train & freeze one BLC-09A TiedPermSoftLookup root on depth 2..4, evaluate depth-6 meet & consistency."""
    seed = int(root_spec["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = TiedPermSoftLookup(n_nodes=8, hidden_dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=0.015)

    by_d: dict[int, list[dict]] = {2: [], 3: [], 4: []}
    for it in root_spec["train"]:
        by_d[len(it["graph"])].append(it)
    packed_tr = {}
    for d, items in by_d.items():
        starts = torch.tensor([it["start"] for it in items], dtype=torch.long)
        graphs = torch.tensor([it["graph"] for it in items], dtype=torch.long)  # [B, d, 8]
        targets = torch.tensor([it["trace"][1:] for it in items], dtype=torch.long)
        packed_tr[d] = (starts, graphs, targets)

    for _ in range(train_steps):
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for d, (starts, graphs, targets) in packed_tr.items():
            _, logits_list = model.forward_trajectory(starts, graphs)
            step_losses = [F.cross_entropy(logits_list[t], targets[:, t]) for t in range(d)]
            total_loss = total_loss + sum(step_losses) / float(d)
        (total_loss / 3.0).backward()
        opt.step()

    frozen_sha_before = freeze_model(model)

    def extract_depth6(items: list[dict]):
        starts = torch.tensor([it["start"] for it in items], dtype=torch.long)
        graphs = torch.tensor([it["graph"] for it in items], dtype=torch.long)
        with torch.no_grad():
            _, logits_list = model.forward_trajectory(starts, graphs)
        l3 = logits_list[2].numpy()
        l4 = logits_list[3].numpy()
        l5 = logits_list[4].numpy()
        l6 = logits_list[5].numpy()

        p1_fwd, p1_bwd_part, p1_jnt = [], [], []
        b3_list, y_reach, sym_ceil = [], [], []
        p2_fwd, p2_bwd, p2_jnt_f, p2_jnt_b = [], [], [], []
        y_step6_ok, step3_ok_list, local_1hop_cons_list = [], [], []

        for idx, it in enumerate(items):
            g = it["graph"]
            u0 = int(it["start"])
            vq = int(it["v_query"])
            b3 = blc_perm_verified_backward_pullback(g, vq, k_backward=3)
            b4 = blc_perm_verified_backward_pullback(g, vq, k_backward=2)
            b6_full = blc_perm_verified_backward_pullback(g, vq, k_backward=6)
            sym_ceil.append(int((b6_full == u0) == bool(it["reachable"])))
            b3_list.append(b3)

            p1_fwd.append(_perm_meet_features(l6[idx], vq))
            p1_jnt.append(_perm_meet_features(l3[idx], b3))
            eb3 = np.eye(8, dtype=np.float64)[b3]
            eu0 = np.eye(8, dtype=np.float64)[u0]
            eb4 = np.eye(8, dtype=np.float64)[b4]
            p1_bwd_part.append(np.concatenate([eb3, eu0, eb4]))
            y_reach.append(int(it["reachable"]))

            pred3 = int(l3[idx].argmax())
            pred4 = int(l4[idx].argmax())
            pred5 = int(l5[idx].argmax())
            pred6 = int(l6[idx].argmax())
            step3_ok_list.append(int(pred3 == int(it["trace"][3])))
            ok6 = int(pred6 == int(it["trace"][6]))
            y_step6_ok.append(ok6)

            inv_pred6 = g[5].index(pred6)
            cons_1hop = int(inv_pred6 == pred5)
            local_1hop_cons_list.append(cons_1hop)

            def sm(vec: np.ndarray) -> np.ndarray:
                e = np.exp(vec - vec.max())
                return e / e.sum()

            p4_v, p5_v, p6_v = sm(l4[idx]), sm(l5[idx]), sm(l6[idx])
            sp5, sp6 = np.sort(p5_v)[::-1], np.sort(p6_v)[::-1]
            ent5 = float(-(p5_v * np.log(np.clip(p5_v, 1e-9, 1.0))).sum())
            ent6 = float(-(p6_v * np.log(np.clip(p6_v, 1e-9, 1.0))).sum())
            p6_pulled = np.array([p6_v[g[5][u]] for u in range(8)], dtype=np.float64)
            l1_cons = float(np.abs(p5_v - p6_pulled).sum())
            dot_cons = float((p5_v * p6_pulled).sum())
            inv2_pred6 = g[4].index(inv_pred6)
            cons_2hop = int(inv2_pred6 == pred4)
            p6_pulled2 = np.array([p6_v[g[5][g[4][u]]] for u in range(8)], dtype=np.float64)
            l1_cons2 = float(np.abs(p4_v - p6_pulled2).sum())
            dot_cons2 = float((p4_v * p6_pulled2).sum())

            f_base8 = np.array(
                [sp6[0], sp6[0] - sp6[1], ent6, float(np.linalg.norm(l6[idx])), sp5[0], sp5[0] - sp5[1], ent5, float(np.linalg.norm(l5[idx]))],
                dtype=np.float64,
            )
            f_full16 = np.concatenate([f_base8, p6_v])
            b_core8 = np.array(
                [float(cons_1hop), float(p5_v[inv_pred6]), l1_cons, dot_cons, float(cons_2hop), float(p4_v[inv2_pred6]), l1_cons2, dot_cons2],
                dtype=np.float64,
            )
            b_full16 = np.concatenate([b_core8, p6_pulled])
            p2_fwd.append(f_full16)
            p2_bwd.append(b_full16)
            p2_jnt_f.append(f_base8)
            p2_jnt_b.append(b_core8)

        return {
            "l3": l3,
            "b3": np.asarray(b3_list, dtype=np.int64),
            "p1_fwd": np.asarray(p1_fwd),
            "p1_bwd_part": np.asarray(p1_bwd_part),
            "p1_jnt": np.asarray(p1_jnt),
            "y_reach": np.asarray(y_reach, dtype=np.int64),
            "sym_ceil": float(np.mean(sym_ceil)),
            "p2_fwd": np.asarray(p2_fwd),
            "p2_bwd": np.asarray(p2_bwd),
            "p2_jnt_f": np.asarray(p2_jnt_f),
            "p2_jnt_b": np.asarray(p2_jnt_b),
            "y_step6_ok": np.asarray(y_step6_ok, dtype=np.int64),
            "step3_acc": float(np.mean(step3_ok_list)),
            "step6_acc": float(np.mean(y_step6_ok)),
            "local_1hop_cons": np.asarray(local_1hop_cons_list, dtype=np.int64),
        }

    fit_d = extract_depth6(root_spec["obs_fit"])
    ev_d = extract_depth6(root_spec["eval"])
    frozen_sha_after = state_dict_sha256(model)
    assert frozen_sha_before == frozen_sha_after, "Frozen TiedPermSoftLookup mutated!"

    def build_shuf_p1(l3: np.ndarray, b3: np.ndarray, shuf_seed: int) -> np.ndarray:
        b3_perm = permute_rows(b3, shuf_seed)
        return np.asarray([_perm_meet_features(l3[i], int(b3_perm[i])) for i in range(len(b3_perm))])

    p1_arms = {
        "forward_only": (fit_d["p1_fwd"], ev_d["p1_fwd"]),
        "backward_only": (fit_d["p1_bwd_part"], ev_d["p1_bwd_part"]),
        "joint": (fit_d["p1_jnt"], ev_d["p1_jnt"]),
        "shuffled_1": (build_shuf_p1(fit_d["l3"], fit_d["b3"], seed + 601), build_shuf_p1(ev_d["l3"], ev_d["b3"], seed + 701)),
        "shuffled_2": (build_shuf_p1(fit_d["l3"], fit_d["b3"], seed + 602), build_shuf_p1(ev_d["l3"], ev_d["b3"], seed + 702)),
    }
    p1_res: dict[str, Any] = {}
    for arm, (Xf, Xe) in p1_arms.items():
        r = fit_eval_binary_observer(Xf, fit_d["y_reach"], Xe, ev_d["y_reach"], reg=5.0)
        p1_res[arm] = {
            "accuracy": r["accuracy"],
            "auroc": r["auroc"],
            "brier": r["brier"],
            "feature_dim": r["feature_dim"],
            "param_count": r["param_count"],
        }

    p2_arms = {
        "forward_only": (fit_d["p2_fwd"], ev_d["p2_fwd"]),
        "backward_only": (fit_d["p2_bwd"], ev_d["p2_bwd"]),
        "joint": (
            np.concatenate([fit_d["p2_jnt_f"], fit_d["p2_jnt_b"]], axis=1),
            np.concatenate([ev_d["p2_jnt_f"], ev_d["p2_jnt_b"]], axis=1),
        ),
        "shuffled_1": (
            np.concatenate([fit_d["p2_jnt_f"], permute_rows(fit_d["p2_jnt_b"], seed + 801)], axis=1),
            np.concatenate([ev_d["p2_jnt_f"], permute_rows(ev_d["p2_jnt_b"], seed + 901)], axis=1),
        ),
        "shuffled_2": (
            np.concatenate([fit_d["p2_jnt_f"], permute_rows(fit_d["p2_jnt_b"], seed + 802)], axis=1),
            np.concatenate([ev_d["p2_jnt_f"], permute_rows(ev_d["p2_jnt_b"], seed + 902)], axis=1),
        ),
    }
    p2_res: dict[str, Any] = {}
    for arm, (Xf, Xe) in p2_arms.items():
        r = fit_eval_binary_observer(Xf, fit_d["y_step6_ok"], Xe, ev_d["y_step6_ok"], reg=5.0)
        p2_res[arm] = {
            "accuracy": r["accuracy"],
            "auroc": r["auroc"],
            "brier": r["brier"],
            "feature_dim": r["feature_dim"],
            "param_count": r["param_count"],
        }

    false_cons_gap = float(((ev_d["local_1hop_cons"] == 1) & (ev_d["y_step6_ok"] == 0)).mean())
    return {
        "root_id": root_spec["root_id"],
        "seed": seed,
        "frozen_model_sha256": frozen_sha_before,
        "neural_competence_depth3_8way": ev_d["step3_acc"],
        "neural_competence_depth6_8way": ev_d["step6_acc"],
        "symbolic_full_inversion_ceiling": ev_d["sym_ceil"],
        "local_1hop_consistency_rate": float(ev_d["local_1hop_cons"].mean()),
        "false_consistency_gap": false_cons_gap,
        "task_p1_reachability": p1_res,
        "task_p2_consistency": p2_res,
    }


# ===========================================================================
# FAMILY 3: Benign Non-Bijective Propositional Logic DAGs (`horn_dag_logic`)
# ===========================================================================
# Gate types: 0=AND(u,v), 1=OR(u,v), 2=IMPLIES(u->v = (1-u)|v), 3=XOR(u,v)


def _eval_gate_hard(a: int, b: int, gt: int) -> int:
    if gt == 0:
        return a & b
    if gt == 1:
        return a | b
    if gt == 2:
        return (1 - a) | b
    return a ^ b


def _eval_gate_soft(pa: float, pb: float, gt: int) -> float:
    if gt == 0:
        return pa * pb
    if gt == 1:
        return 1.0 - (1.0 - pa) * (1.0 - pb)
    if gt == 2:
        return 1.0 - pa * (1.0 - pb)
    return pa * (1.0 - pb) + (1.0 - pa) * pb


def _eval_horn_dag(x0: list[int], layers: list[list[tuple[int, int, int]]]) -> list[list[int]]:
    states = [list(x0)]
    cur = list(x0)
    for layer in layers:
        nxt = [_eval_gate_hard(cur[u], cur[v], gt) for u, v, gt in layer]
        states.append(nxt)
        cur = nxt
    return states


def horn_dag_verified_backward_cone(
    layers: list[list[tuple[int, int, int]]], query_node: int
) -> dict[str, np.ndarray]:
    """Independently verified backward causal cone & obligation weights from `query_node`.

    Takes ONLY circuit topology `layers` and public `query_node` (ZERO gold or x0 leakage).
    Non-bijective: even full-depth backward cone cannot invert AND/OR/IMPLIES/XOR without x0.
    """
    depth = len(layers)
    support = np.zeros((depth + 1, 8), dtype=np.float64)
    obligation = np.zeros((depth + 1, 8), dtype=np.float64)
    strict_need = np.zeros((depth + 1, 8), dtype=np.float64)
    support[depth, query_node] = 1.0
    obligation[depth, query_node] = 1.0
    strict_need[depth, query_node] = 1.0

    for ell in range(depth - 1, -1, -1):
        for dst, (u, v, gt) in enumerate(layers[ell]):
            if support[ell + 1, dst] > 0.0:
                support[ell, u] = 1.0
                support[ell, v] = 1.0
                w = obligation[ell + 1, dst]
                share = w if gt in (0, 3) else 0.5 * w
                obligation[ell, u] += share
                obligation[ell, v] += share
                if gt in (0, 3):
                    strict_need[ell, u] = max(strict_need[ell, u], strict_need[ell + 1, dst])
                    strict_need[ell, v] = max(strict_need[ell, v], strict_need[ell + 1, dst])
        s = obligation[ell].sum()
        if s > 1e-12:
            obligation[ell] /= s

    return {"support": support, "obligation": obligation, "strict_need": strict_need}


def horn_dag_hash(x0: list[int], layers: list[list[tuple[int, int, int]]], q: int) -> str:
    payload = json.dumps({"x0": x0, "layers": layers, "q": q}, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def generate_horn_dag_root_data(
    root_idx: int, global_seen: set[str], n_train: int = 96, n_fit: int = 64, n_eval: int = 64
) -> dict[str, Any]:
    """Generate globally hash-disjoint balanced 5-layer propositional logic DAGs (AND/OR/IMPLIES/XOR)."""
    seed = 202614300 + root_idx
    rng = random.Random(seed)
    depth = 5

    def draw(count: int, split_tag: str) -> list[dict]:
        rows = []
        for i in range(count):
            want = i % 2
            while True:
                x0 = [rng.randrange(2) for _ in range(8)]
                layers = []
                for _ell in range(depth):
                    layer = []
                    for _ in range(8):
                        u, v = rng.sample(range(8), 2)
                        gt = rng.randrange(4)
                        layer.append((u, v, gt))
                    layers.append(layer)
                states = _eval_horn_dag(x0, layers)
                q_cands = [node for node in range(8) if states[-1][node] == want]
                if not q_cands:
                    continue
                q = rng.choice(q_cands)
                dh = horn_dag_hash(x0, layers, q)
                if dh not in global_seen:
                    global_seen.add(dh)
                    break
            rows.append(
                {
                    "id": f"dag_r{root_idx:02d}_{split_tag}_{i:03d}",
                    "hash": dh,
                    "x0": x0,
                    "layers": layers,
                    "states": states,
                    "query": q,
                    "target": int(states[-1][q]),
                }
            )
        return rows

    return {
        "root_id": f"dag_root_{root_idx:02d}",
        "seed": seed,
        "train": draw(n_train, "tr"),
        "obs_fit": draw(n_fit, "fit"),
        "eval": draw(n_eval, "ev"),
    }


def _encode_dag_layers(layers: list[list[tuple[int, int, int]]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    depth = len(layers)
    pu = np.zeros((depth, 8), dtype=np.int64)
    pv = np.zeros((depth, 8), dtype=np.int64)
    gt = np.zeros((depth, 8), dtype=np.int64)
    for ell in range(depth):
        for j, (u, v, g) in enumerate(layers[ell]):
            pu[ell, j] = u
            pv[ell, j] = v
            gt[ell, j] = g
    return pu, pv, gt


class TiedLogicDAG_RNN(nn.Module):
    """Weight-tied recurrent neural propositional logic DAG evaluator (d=16 bottleneck)."""

    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.bit_emb = nn.Embedding(2, hidden_dim)
        self.gate_emb = nn.Embedding(4, hidden_dim)
        self.fc1 = nn.Linear(3 * hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, 1)

    def forward_trajectory(
        self, x0: torch.Tensor, pu: torch.Tensor, pv: torch.Tensor, gt: torch.Tensor, extra_refine: bool = True
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        bsz = x0.shape[0]
        depth = pu.shape[1]
        h = self.bit_emb(x0)
        hs: list[torch.Tensor] = []
        logits_list: list[torch.Tensor] = []
        b_idx = torch.arange(bsz, device=x0.device).unsqueeze(1)
        for ell in range(depth):
            hu = h[b_idx, pu[:, ell, :]]
            hv = h[b_idx, pv[:, ell, :]]
            ge = self.gate_emb(gt[:, ell, :])
            upd = self.fc2(torch.tanh(self.fc1(torch.cat([hu, hv, ge], dim=-1))))
            h = self.norm(0.30 * (hu + hv) + upd)
            hs.append(h)
            logits_list.append(self.head(h).squeeze(-1))
        if extra_refine:
            hu = hs[-2][b_idx, pu[:, depth - 1, :]]
            hv = hs[-2][b_idx, pv[:, depth - 1, :]]
            ge = self.gate_emb(gt[:, depth - 1, :])
            upd = self.fc2(torch.tanh(self.fc1(torch.cat([hu, hv, ge], dim=-1))))
            h_ext = self.norm(h + 0.5 * upd)
            hs.append(h_ext)
            logits_list.append(self.head(h_ext).squeeze(-1))
        return hs, logits_list


def horn_dag_local_gate_consistency(
    layers: list[list[tuple[int, int, int]]],
    query_node: int,
    p_prev: np.ndarray,
    p_last: np.ndarray,
    p_prev2: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Independently verified 1-step & 2-step backward gate-consistency check on `query_node`'s cone.

    Takes ONLY circuit topology `layers`, public `query_node`, and frozen model's visible
    layer probabilities `(p_prev2, p_prev, p_last)` (ZERO gold leakage).
    """
    d = len(layers)
    u_last, v_last, gt_last = layers[d - 1][query_node]
    b_u, b_v = int(p_prev[u_last] >= 0.5), int(p_prev[v_last] >= 0.5)
    b_q = int(p_last[query_node] >= 0.5)
    hard_exp = _eval_gate_hard(b_u, b_v, gt_last)
    soft_exp = _eval_gate_soft(float(p_prev[u_last]), float(p_prev[v_last]), gt_last)
    cons_1hop = float(b_q == hard_exp)
    resid_1hop = abs(float(p_last[query_node]) - soft_exp)

    parent_resids, parent_cons = [], []
    for p_node in (u_last, v_last):
        up, vp, gtp = layers[d - 2][p_node]
        bu2, bv2 = int(p_prev2[up] >= 0.5), int(p_prev2[vp] >= 0.5)
        exp_p = _eval_gate_hard(bu2, bv2, gtp)
        soft_p = _eval_gate_soft(float(p_prev2[up]), float(p_prev2[vp]), gtp)
        parent_cons.append(float(int(p_prev[p_node] >= 0.5) == exp_p))
        parent_resids.append(abs(float(p_prev[p_node]) - soft_p))

    cone = horn_dag_verified_backward_cone(layers, query_node)
    cone_prev_w = float((p_prev * cone["obligation"][d - 1]).sum())
    cone_prev2_w = float((p_prev2 * cone["obligation"][d - 2]).sum())
    cone_need_min = float(
        min((p_prev[k] for k in range(8) if cone["strict_need"][d - 1, k] > 0.5), default=float(p_prev[u_last]))
    )
    vec12 = np.array(
        [
            soft_exp,
            float(hard_exp),
            cons_1hop,
            resid_1hop,
            float(np.mean(parent_cons)),
            float(np.mean(parent_resids)),
            float(np.max(parent_resids)),
            float(gt_last) / 3.0,
            cone_prev_w,
            cone_prev2_w,
            cone_need_min,
            float(cone["support"][0].mean()),
        ],
        dtype=np.float64,
    )
    return vec12, cons_1hop


def run_horn_dag_root(root_spec: dict[str, Any], train_steps: int = 110) -> dict[str, Any]:
    """Train & freeze one TiedLogicDAG_RNN root on 5-layer AND/OR/IMPLIES/XOR DAGs, evaluate L1 & L2."""
    seed = int(root_spec["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)

    def pack(items: list[dict]):
        x0 = torch.tensor([it["x0"] for it in items], dtype=torch.long)
        enc = [_encode_dag_layers(it["layers"]) for it in items]
        pu = torch.tensor(np.stack([e[0] for e in enc]), dtype=torch.long)
        pv = torch.tensor(np.stack([e[1] for e in enc]), dtype=torch.long)
        gt = torch.tensor(np.stack([e[2] for e in enc]), dtype=torch.long)
        st = torch.tensor([it["states"][1:] for it in items], dtype=torch.float32)  # [B, 5, 8]
        return x0, pu, pv, gt, st

    x0_tr, pu_tr, pv_tr, gt_tr, st_tr = pack(root_spec["train"])
    model = TiedLogicDAG_RNN(hidden_dim=16)
    opt = torch.optim.Adam(model.parameters(), lr=0.012, weight_decay=1e-4)

    # Terminal-dominant forward training with mild intermediate guidance (zero backward constraints)
    for _ in range(train_steps):
        opt.zero_grad()
        _, logits_list = model.forward_trajectory(x0_tr, pu_tr, pv_tr, gt_tr, extra_refine=False)
        loss = (
            F.binary_cross_entropy_with_logits(logits_list[4], st_tr[:, 4, :])
            + 0.15 * F.binary_cross_entropy_with_logits(logits_list[3], st_tr[:, 3, :])
            + 0.10 * F.binary_cross_entropy_with_logits(logits_list[2], st_tr[:, 2, :])
        )
        loss.backward()
        opt.step()

    frozen_sha_before = freeze_model(model)
    proj8 = fixed_ortho_projection(16, 8, seed=seed + 20001)
    proj4 = proj8[:, :4]

    def extract(items: list[dict]):
        x0, pu, pv, gt, _ = pack(items)
        with torch.no_grad():
            hs, logits_list = model.forward_trajectory(x0, pu, pv, gt, extra_refine=True)
        h_last = hs[4].numpy()   # layer 5 [B, 8, 16]
        h_ext = hs[5].numpy()    # extra 6th refinement pass
        l_prev2 = logits_list[2].numpy()
        l_prev = logits_list[3].numpy()
        l_last = logits_list[4].numpy()
        l_ext = logits_list[5].numpy()
        sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))
        p_prev2, p_prev, p_last, p_ext = sig(l_prev2), sig(l_prev), sig(l_last), sig(l_ext)

        l1_fwd, l1_bwd, l1_jnt_f, l1_jnt_b = [], [], [], []
        l2_fwd, l2_bwd, l2_jnt_f, l2_jnt_b = [], [], [], []
        y_target, y_ok5, cons1_flags = [], [], []

        for idx, it in enumerate(items):
            q = int(it["query"])
            tgt = int(it["target"])
            cone = horn_dag_verified_backward_cone(it["layers"], q)
            b_cons12, c1_flag = horn_dag_local_gate_consistency(
                it["layers"], q, p_prev[idx], p_last[idx], p_prev2[idx]
            )

            # Task L1 (Goal truth prediction, exact dim 24, matched compute K=6 passes)
            f_vec = np.concatenate(
                [
                    np.array(
                        [
                            l_last[idx, q],
                            p_last[idx, q],
                            l_ext[idx, q],
                            p_ext[idx, q],
                            abs(p_ext[idx, q] - 0.5),
                            abs(p_last[idx, q] - 0.5),
                            float(p_ext[idx].mean()),
                            float(p_last[idx].mean()),
                        ],
                        dtype=np.float64,
                    ),
                    p_ext[idx],
                    h_ext[idx, q] @ proj8,
                ]
            )
            b_vec = np.concatenate([cone["support"][4], cone["obligation"][4], cone["support"][0]])
            jf_vec = np.concatenate(
                [
                    np.array(
                        [l_last[idx, q], p_last[idx, q], abs(p_last[idx, q] - 0.5), float(p_last[idx].mean())],
                        dtype=np.float64,
                    ),
                    p_last[idx, :4],
                    h_last[idx, q] @ proj4,
                ]
            )
            jb_vec = b_cons12
            assert f_vec.shape == (24,) and b_vec.shape == (24,) and jf_vec.shape == (12,) and jb_vec.shape == (12,)
            l1_fwd.append(f_vec)
            l1_bwd.append(b_vec)
            l1_jnt_f.append(jf_vec)
            l1_jnt_b.append(jb_vec)

            # Task L2 (Computational consistency / error detection for frozen layer-5 pred, dim 16)
            pred5 = int(p_last[idx, q] >= 0.5)
            pred6 = int(p_ext[idx, q] >= 0.5)
            ok5 = int(pred5 == tgt)
            margin5 = abs(float(p_last[idx, q]) - 0.5)
            margin6 = abs(float(p_ext[idx, q]) - 0.5)
            ent5 = float(
                -(p_last[idx, q] * math.log(max(p_last[idx, q], 1e-9)) + (1 - p_last[idx, q]) * math.log(max(1 - p_last[idx, q], 1e-9)))
            )
            ent6 = float(
                -(p_ext[idx, q] * math.log(max(p_ext[idx, q], 1e-9)) + (1 - p_ext[idx, q]) * math.log(max(1 - p_ext[idx, q], 1e-9)))
            )

            l2_f_full = np.concatenate(
                [
                    np.array(
                        [
                            margin6,
                            ent6,
                            margin5,
                            ent5,
                            float(pred5 == pred6),
                            abs(float(p_ext[idx, q] - p_last[idx, q])),
                            abs(float(l_ext[idx, q])),
                            abs(float(l_last[idx, q])),
                        ],
                        dtype=np.float64,
                    ),
                    h_ext[idx, q] @ proj8,
                ]
            )
            l2_jf = np.concatenate(
                [
                    np.array([margin5, ent5, abs(float(l_last[idx, q])), float(np.linalg.norm(h_last[idx, q]))], dtype=np.float64),
                    h_last[idx, q] @ proj4,
                ]
            )
            b_core8 = np.array(
                [
                    b_cons12[2],
                    b_cons12[3],
                    b_cons12[4],
                    b_cons12[5],
                    b_cons12[6],
                    b_cons12[7],
                    b_cons12[11],
                    float(b_cons12[2] > 0.5 and b_cons12[4] > 0.99),
                ],
                dtype=np.float64,
            )
            b_ext8 = np.array(
                [
                    b_cons12[3] ** 2,
                    b_cons12[5] ** 2,
                    b_cons12[3] * b_cons12[5],
                    float(cone["support"][4].mean()),
                    float(cone["support"][3].mean()),
                    float(cone["strict_need"][4].mean()),
                    float(cone["strict_need"][3].mean()),
                    float(b_cons12[2] * (1.0 - b_cons12[3])),
                ],
                dtype=np.float64,
            )
            l2_b_full = np.concatenate([b_core8, b_ext8])
            assert l2_f_full.shape == (16,) and l2_b_full.shape == (16,) and l2_jf.shape == (8,) and b_core8.shape == (8,)
            l2_fwd.append(l2_f_full)
            l2_bwd.append(l2_b_full)
            l2_jnt_f.append(l2_jf)
            l2_jnt_b.append(b_core8)

            y_target.append(tgt)
            y_ok5.append(ok5)
            cons1_flags.append(int(c1_flag > 0.5))

        return {
            "l1_fwd": np.asarray(l1_fwd),
            "l1_bwd": np.asarray(l1_bwd),
            "l1_jnt_f": np.asarray(l1_jnt_f),
            "l1_jnt_b": np.asarray(l1_jnt_b),
            "l2_fwd": np.asarray(l2_fwd),
            "l2_bwd": np.asarray(l2_bwd),
            "l2_jnt_f": np.asarray(l2_jnt_f),
            "l2_jnt_b": np.asarray(l2_jnt_b),
            "y_target": np.asarray(y_target, dtype=np.int64),
            "y_ok5": np.asarray(y_ok5, dtype=np.int64),
            "cons1_flags": np.asarray(cons1_flags, dtype=np.int64),
        }

    fit_d = extract(root_spec["obs_fit"])
    ev_d = extract(root_spec["eval"])
    frozen_sha_after = state_dict_sha256(model)
    assert frozen_sha_before == frozen_sha_after, "Frozen TiedLogicDAG_RNN mutated!"

    l1_arms = {
        "forward_only": (fit_d["l1_fwd"], ev_d["l1_fwd"]),
        "backward_only": (fit_d["l1_bwd"], ev_d["l1_bwd"]),
        "joint": (
            np.concatenate([fit_d["l1_jnt_f"], fit_d["l1_jnt_b"]], axis=1),
            np.concatenate([ev_d["l1_jnt_f"], ev_d["l1_jnt_b"]], axis=1),
        ),
        "shuffled_1": (
            np.concatenate([fit_d["l1_jnt_f"], permute_rows(fit_d["l1_jnt_b"], seed + 1001)], axis=1),
            np.concatenate([ev_d["l1_jnt_f"], permute_rows(ev_d["l1_jnt_b"], seed + 1101)], axis=1),
        ),
        "shuffled_2": (
            np.concatenate([fit_d["l1_jnt_f"], permute_rows(fit_d["l1_jnt_b"], seed + 1002)], axis=1),
            np.concatenate([ev_d["l1_jnt_f"], permute_rows(ev_d["l1_jnt_b"], seed + 1102)], axis=1),
        ),
    }
    l1_res: dict[str, Any] = {}
    for arm, (Xf, Xe) in l1_arms.items():
        r = fit_eval_binary_observer(Xf, fit_d["y_target"], Xe, ev_d["y_target"], reg=5.0)
        l1_res[arm] = {
            "accuracy": r["accuracy"],
            "auroc": r["auroc"],
            "brier": r["brier"],
            "feature_dim": r["feature_dim"],
            "param_count": r["param_count"],
        }

    l2_arms = {
        "forward_only": (fit_d["l2_fwd"], ev_d["l2_fwd"]),
        "backward_only": (fit_d["l2_bwd"], ev_d["l2_bwd"]),
        "joint": (
            np.concatenate([fit_d["l2_jnt_f"], fit_d["l2_jnt_b"]], axis=1),
            np.concatenate([ev_d["l2_jnt_f"], ev_d["l2_jnt_b"]], axis=1),
        ),
        "shuffled_1": (
            np.concatenate([fit_d["l2_jnt_f"], permute_rows(fit_d["l2_jnt_b"], seed + 1201)], axis=1),
            np.concatenate([ev_d["l2_jnt_f"], permute_rows(ev_d["l2_jnt_b"], seed + 1301)], axis=1),
        ),
        "shuffled_2": (
            np.concatenate([fit_d["l2_jnt_f"], permute_rows(fit_d["l2_jnt_b"], seed + 1202)], axis=1),
            np.concatenate([ev_d["l2_jnt_f"], permute_rows(ev_d["l2_jnt_b"], seed + 1302)], axis=1),
        ),
    }
    l2_res: dict[str, Any] = {}
    for arm, (Xf, Xe) in l2_arms.items():
        r = fit_eval_binary_observer(Xf, fit_d["y_ok5"], Xe, ev_d["y_ok5"], reg=5.0)
        l2_res[arm] = {
            "accuracy": r["accuracy"],
            "auroc": r["auroc"],
            "brier": r["brier"],
            "feature_dim": r["feature_dim"],
            "param_count": r["param_count"],
        }

    false_cons_gap = float(((ev_d["cons1_flags"] == 1) & (ev_d["y_ok5"] == 0)).mean())
    return {
        "root_id": root_spec["root_id"],
        "seed": seed,
        "frozen_model_sha256": frozen_sha_before,
        "neural_competence_step4": float(ev_d["y_ok5"].mean()),
        "local_gate_consistency_rate": float(ev_d["cons1_flags"].mean()),
        "false_consistency_gap": false_cons_gap,
        "task_l1_goal": l1_res,
        "task_l2_consistency": l2_res,
    }
