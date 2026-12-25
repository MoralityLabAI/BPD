#!/usr/bin/env python3
"""BLC-16 Multi-Family Synthetic Complementarity & MAM-02 Frontier Suite (CPU-Only).

Across THREE benign combinatorial families (`sudoku4`, `latin6_csp`, `graph_3color`):
  - For each family, constructs 460 strictly disjoint, uniquely solvable puzzle/graph roots:
      * 300 disjoint training roots to train a 2-layer Riemannian sphere-manifold
        `MiniEBR` (with scalar energy head E_theta(z; x), projected gradient descent, and
        EBR's convergence supervision L_conv, arXiv:2611.08977 Eqs. 2-5, 7) and a
        capacity-matched 2-layer ordinary recurrent `MiniRNN`, then immediately FREEZES
        both models with SHA-256 weight checksums verified before and after evaluation.
      * 64 disjoint DEV roots strictly for fitting frozen diagnostic probes (L2 logistic CV).
      * 96 strictly unseen independent EVAL roots (N = 96 >= 59 for calibrated 95/95
        EvalMath preflight; ZERO refitting on eval roots!).
  - Evaluates:
      * Out-of-sample diagnostic complementarity predicting exact board/graph solution
        Y = 1[y_hat_t = y*] across trajectories (steps 1..6): `base` (output confidence +
        step residual norm + visit index) vs. `base + blc15` (gold-free 1-hop constraint
        deficit V_C, mu_viol, delta_NLL) vs. `base + energy` (E_t, Delta_E_t, ||grad_M E||,
        ||grad E||) vs. `base + blc15 + energy` vs. `base + shuffled_energy_1/2` vs.
        `base + matched_random`, with ECE/Brier calibration, Holm-Bonferroni sign-tests,
        and frozen EvalMath preflight (`confirmation_authorized = false`).
      * Low-energy wrong-attractor forensics (monotone energy descent into false-consistency
        attractors & energy inversion below solved median/max energy).
      * MAM-02 3D frontier comparing `mini_ebr_n1`, `mini_ebr_n1_plus_blc15`,
        `mini_ebr_n2_lowest_energy`, `mini_ebr_n2_exact_verified`, `mini_rnn`,
        `mini_rnn_plus_blc15`, `backward_only`, and `exact_symbolic_solver` at BOTH
        cold (Q = 1, including peer-table setup) and amortized (Q = 64, 1024) complete costs.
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

torch.set_num_threads(2)

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc14.cpu_fixtures import (  # noqa: E402
    freeze_model,
    state_dict_sha256,
    sudoku4_local_backward_constraints,
)
from mechinterp.bpd.experiments.blc15.cpu_suites import (  # noqa: E402
    PEER_ADJ6,
    _generate_graph_3color_instance,
    _generate_latin6_puzzle,
    _solve_graph_3color,
    _solve_latin6,
    graph_3color_1hop_mask,
    latin6_1hop_mask,
)
from mechinterp.bpd.experiments.blc16.eval_stats import (  # noqa: E402
    binary_auroc,
    holm_bonferroni,
    run_evalmath_preflight,
    summarize_paired_contrast,
)
from mechinterp.bpd.experiments.blc16.mam02_frontier import (  # noqa: E402
    analyze_mam02_frontier,
    compute_ece_and_brier,
)


# ---------------------------------------------------------------------------
# 1. Peer Adjacency & Frozen Models (2-Layer Riemannian MiniEBR vs MiniRNN)
# ---------------------------------------------------------------------------


def _build_peer_adj4() -> torch.Tensor:
    adj = torch.zeros((16, 16), dtype=torch.float32)
    for i in range(16):
        r, c = divmod(i, 4)
        br, bc = (r // 2) * 2, (c // 2) * 2
        peers = (
            {r * 4 + cc for cc in range(4)}
            | {rr * 4 + c for rr in range(4)}
            | {(br + dr) * 4 + (bc + dc) for dr in range(2) for dc in range(2)}
        ) - {i}
        for p in peers:
            adj[i, p] = 1.0
    return adj / math.sqrt(7.0)


PEER_ADJ4 = _build_peer_adj4()
PEER_ADJ6_NORM = PEER_ADJ6 / math.sqrt(12.0)


def _sphere_proj(z: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """EBR unit-RMS projection onto manifold M (models/energy.py sphere)."""
    rms = z.pow(2).mean(dim=(-2, -1), keepdim=True).add(eps).sqrt()
    return z / rms


def _tangent_proj(g: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Per-token tangential projection removing radial component along z."""
    dot = (g * z).sum(dim=-1, keepdim=True)
    den = z.pow(2).sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return g - (dot / den) * z


class MiniEBR(nn.Module):
    """2-layer Riemannian sphere-manifold Energy-Based Reasoner (arXiv:2611.08977 Eqs. 2-5, 7)."""

    def __init__(self, vocab_size: int, n_classes: int, hidden_dim: int = 32, step_size: float = 12.0):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.step_size = step_size
        self.val_emb = nn.Embedding(vocab_size, hidden_dim)
        self.msg1 = nn.Linear(hidden_dim, hidden_dim)
        self.mix1 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.msg2 = nn.Linear(hidden_dim, hidden_dim)
        self.mix2 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.e_out = nn.Linear(hidden_dim, 1, bias=False)
        self.readout = nn.Linear(hidden_dim, n_classes)

    def energy(self, z: torch.Tensor, x_emb: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        u = z + x_emb
        m1 = torch.matmul(adj, F.silu(self.msg1(u)))
        h1 = u + F.silu(self.mix1(torch.cat([u, m1], dim=-1)))
        m2 = torch.matmul(adj, F.silu(self.msg2(h1)))
        h2 = F.silu(self.mix2(torch.cat([h1, m2], dim=-1)))
        return self.e_out(h2).squeeze(-1).sum(dim=1)

    def rollout(
        self,
        x_tok: torch.Tensor,
        adj: torch.Tensor,
        *,
        n_steps: int = 6,
        grad_steps: int = 4,
        init_seed: int = 0,
    ) -> dict[str, Any]:
        bsz, seq = x_tok.shape
        x_emb = self.val_emb(x_tok)
        gen = torch.Generator(device=x_tok.device).manual_seed(int(init_seed) & 0xFFFFFFFF)
        z = _sphere_proj(torch.randn((bsz, seq, self.hidden_dim), generator=gen, dtype=torch.float32))

        logits_list, energies, gnorms, gtans, rel_moves = [], [], [], [], []
        ambient_grad = torch.is_grad_enabled()
        for t in range(n_steps):
            keep_graph = ambient_grad and (t >= n_steps - grad_steps)
            with torch.enable_grad():
                z_in = z if keep_graph else z.detach()
                if not z_in.requires_grad:
                    z_in = z_in.requires_grad_(True)
                e = self.energy(z_in, x_emb, adj)
                (g,) = torch.autograd.grad(e.sum(), z_in, create_graph=keep_graph)
            z_next = _sphere_proj(z_in - self.step_size * g)
            rel = (z_next - z_in).flatten(1).norm(dim=1) / z_in.flatten(1).norm(dim=1).clamp_min(1e-8)

            # Evaluate post-step energy & tangential gradient norm (matching EBR evaluators/common.py)
            with torch.enable_grad():
                zv = z_next.detach().requires_grad_(True)
                ev = self.energy(zv, x_emb.detach(), adj)
                (gv,) = torch.autograd.grad(ev.sum(), zv, create_graph=False)
                gtv = _tangent_proj(gv, zv)
            logits_list.append(self.readout(z_next))
            energies.append(ev.detach())
            gnorms.append(gv.detach().flatten(1).norm(dim=1))
            gtans.append(gtv.detach().flatten(1).norm(dim=1))
            rel_moves.append(rel)
            z = z_next if keep_graph else z_next.detach()

        return {
            "logits": logits_list,
            "energies": energies,
            "gnorms": gnorms,
            "gtans": gtans,
            "rel_moves": rel_moves,
        }


class MiniRNN(nn.Module):
    """Capacity-matched 2-layer ordinary weight-tied recurrent reasoner (direct state transition)."""

    def __init__(self, vocab_size: int, n_classes: int, hidden_dim: int = 32):
        super().__init__()
        self.val_emb = nn.Embedding(vocab_size, hidden_dim)
        self.msg1 = nn.Linear(hidden_dim, hidden_dim)
        self.mix1 = nn.Linear(3 * hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.msg2 = nn.Linear(hidden_dim, hidden_dim)
        self.mix2 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.readout = nn.Linear(hidden_dim, n_classes)

    def rollout(self, x_tok: torch.Tensor, adj: torch.Tensor, *, n_steps: int = 6) -> dict[str, Any]:
        e = self.val_emb(x_tok)
        h = e.clone()
        logits_list, rel_moves = [], []
        for _ in range(n_steps):
            h_prev = h
            m1 = torch.matmul(adj, F.silu(self.msg1(h)))
            h1 = self.norm1(h + F.silu(self.mix1(torch.cat([h, m1, e], dim=-1))))
            m2 = torch.matmul(adj, F.silu(self.msg2(h1)))
            h = self.norm2(h1 + F.silu(self.mix2(torch.cat([h1, m2], dim=-1))))
            rel = (h - h_prev).flatten(1).norm(dim=1) / h_prev.flatten(1).norm(dim=1).clamp_min(1e-8)
            logits_list.append(self.readout(h))
            rel_moves.append(rel)
        return {"logits": logits_list, "rel_moves": rel_moves}


# ---------------------------------------------------------------------------
# 2. Gold-Free Exact Symbolic Verifiers & Solvers
# ---------------------------------------------------------------------------


def _check_sudoku4_exact(grid_1to4: list[int], puzzle: tuple[int, ...]) -> bool:
    for i, pv in enumerate(puzzle):
        v = grid_1to4[i]
        if v < 1 or v > 4 or (pv != 0 and v != pv):
            return False
    for r in range(4):
        if len({grid_1to4[r * 4 + c] for c in range(4)}) != 4:
            return False
    for c in range(4):
        if len({grid_1to4[r * 4 + c] for r in range(4)}) != 4:
            return False
    for br in (0, 2):
        for bc in (0, 2):
            if len({grid_1to4[(br + dr) * 4 + (bc + dc)] for dr in range(2) for dc in range(2)}) != 4:
                return False
    return True


def _check_latin6_exact(grid_1to6: list[int], puzzle: tuple[int, ...]) -> bool:
    for i, pv in enumerate(puzzle):
        v = grid_1to6[i]
        if v < 1 or v > 6 or (pv != 0 and v != pv):
            return False
    for r in range(6):
        if len({grid_1to6[r * 6 + c] for c in range(6)}) != 6:
            return False
    for c in range(6):
        if len({grid_1to6[r * 6 + c] for r in range(6)}) != 6:
            return False
    return True


def _check_graph3c_exact(colors_0to2: list[int], edges: list[tuple[int, int]], anchors: dict[int, int]) -> bool:
    for u, ac in anchors.items():
        if colors_0to2[u] != ac:
            return False
    for u, v in edges:
        cu, cv = colors_0to2[u], colors_0to2[v]
        if cu < 0 or cu > 2 or cv < 0 or cv > 2 or cu == cv:
            return False
    return True


def _solve_sudoku4_exact(puzzle: list[int]) -> list[int]:
    grid = list(puzzle)
    full = (1 << 4) - 1
    rm, cm, bm = [0] * 4, [0] * 4, [0] * 4
    for i, v in enumerate(grid):
        if v:
            r, c = divmod(i, 4)
            b = (r // 2) * 2 + (c // 2)
            bit = 1 << (v - 1)
            rm[r] |= bit
            cm[c] |= bit
            bm[b] |= bit

    def bt() -> bool:
        best, bmask, bcnt = -1, 0, 5
        for i, v in enumerate(grid):
            if v:
                continue
            r, c = divmod(i, 4)
            b = (r // 2) * 2 + (c // 2)
            m = full & ~(rm[r] | cm[c] | bm[b])
            cnt = m.bit_count()
            if cnt == 0:
                return False
            if cnt < bcnt:
                best, bmask, bcnt = i, m, cnt
        if best < 0:
            return True
        r, c = divmod(best, 4)
        b = (r // 2) * 2 + (c // 2)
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

    assert bt()
    return grid


def _load_sudoku4_pool() -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    p = REPO_ROOT / "mechinterp/bpd/experiments/blc14/fixtures/sudoku4_benign_64roots.json"
    obj = json.loads(p.read_text(encoding="utf-8"))
    pool: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    seen: set[tuple[int, ...]] = set()
    for r in obj["roots"]:
        for sp in ("train", "obs_fit", "eval"):
            for it in r[sp]:
                puz = tuple(0 if ch in ".0" else int(ch) for ch in it["puzzle"])
                if puz in seen:
                    continue
                seen.add(puz)
                sol = tuple(int(ch) - 1 for ch in it["solution"])
                pool.append((puz, sol))
    return pool


# ---------------------------------------------------------------------------
# 3. Training & Freezing Pair + L2 Logistic Probe (Dev -> Eval, ZERO Refit)
# ---------------------------------------------------------------------------


def _train_and_freeze_family_models(
    x_tr: torch.Tensor,
    adj_tr: torch.Tensor,
    y_tr: torch.Tensor,
    emp_tr: torch.Tensor,
    *,
    vocab_size: int,
    n_classes: int,
    ebr_steps: int,
    rnn_steps: int,
    batch_size: int = 48,
    seed: int,
) -> tuple[MiniEBR, MiniRNN, str, str]:
    n_tr = int(x_tr.shape[0])
    torch.manual_seed(seed)
    ebr = MiniEBR(vocab_size=vocab_size, n_classes=n_classes, hidden_dim=32, step_size=12.0)
    opt_e = torch.optim.Adam(ebr.parameters(), lr=0.01)
    ebr.train()
    for st in range(ebr_steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        at = adj_tr[idx] if adj_tr.ndim == 3 else adj_tr
        opt_e.zero_grad()
        out = ebr.rollout(x_tr[idx], at, n_steps=6, grad_steps=4, init_seed=seed * 1000 + st)
        ce = 0.30 * F.cross_entropy(out["logits"][-2][emp_tr[idx]], y_tr[idx][emp_tr[idx]]) + 0.70 * F.cross_entropy(
            out["logits"][-1][emp_tr[idx]], y_tr[idx][emp_tr[idx]]
        )
        r_conv = 0.5 * (out["rel_moves"][-2] + out["rel_moves"][-1])
        conv_logit = (0.25 - r_conv) / 0.08
        preds_end = out["logits"][-1].argmax(dim=-1)
        exact_b = ((preds_end == y_tr[idx]) | (~emp_tr[idx])).all(dim=1).float()
        l_conv = F.binary_cross_entropy_with_logits(conv_logit, exact_b)
        (ce + 0.25 * l_conv).backward()
        torch.nn.utils.clip_grad_norm_(ebr.parameters(), 2.0)
        opt_e.step()
    freeze_model(ebr)
    ebr_sha = state_dict_sha256(ebr)

    torch.manual_seed(seed + 777)
    rnn = MiniRNN(vocab_size=vocab_size, n_classes=n_classes, hidden_dim=32)
    opt_r = torch.optim.Adam(rnn.parameters(), lr=0.01)
    rnn.train()
    for _ in range(rnn_steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        at = adj_tr[idx] if adj_tr.ndim == 3 else adj_tr
        opt_r.zero_grad()
        out_r = rnn.rollout(x_tr[idx], at, n_steps=6)
        loss_r = 0.30 * F.cross_entropy(out_r["logits"][-2][emp_tr[idx]], y_tr[idx][emp_tr[idx]]) + 0.70 * F.cross_entropy(
            out_r["logits"][-1][emp_tr[idx]], y_tr[idx][emp_tr[idx]]
        )
        loss_r.backward()
        torch.nn.utils.clip_grad_norm_(rnn.parameters(), 2.0)
        opt_r.step()
    freeze_model(rnn)
    rnn_sha = state_dict_sha256(rnn)
    return ebr, rnn, ebr_sha, rnn_sha


def _fit_l2_logistic_roots_cv(
    x_roots: list[np.ndarray], y_roots: list[np.ndarray], l2_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
    n = len(x_roots)
    val_set = {i for i in range(n) if (i % 4 == 3)}
    fit_idx = [i for i in range(n) if i not in val_set]
    val_idx = sorted(val_set)
    xf = np.vstack([x_roots[i] for i in fit_idx])
    yf = np.concatenate([y_roots[i] for i in fit_idx]).astype(np.float64)
    xv = np.vstack([x_roots[i] for i in val_idx])
    yv = np.concatenate([y_roots[i] for i in val_idx]).astype(np.float64)

    mu = xf.mean(axis=0)
    sd = np.maximum(xf.std(axis=0), 1e-6)
    xfs, xvs = (xf - mu) / sd, (xv - mu) / sd

    def _newton(xs: np.ndarray, ys: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
        m, d = xs.shape
        xa = np.hstack([xs, np.ones((m, 1))])
        w = np.zeros(d + 1)
        reg = np.eye(d + 1) * lam
        reg[d, d] = 1e-6
        for _ in range(25):
            z = np.clip(xa @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            g = (xa.T @ (p - ys)) / m + reg @ w
            wt = np.maximum(p * (1.0 - p), 1e-6)
            h = (xa.T * wt) @ xa / m + reg
            step = np.linalg.solve(h, g)
            w -= step
            if float(np.max(np.abs(step))) < 1e-7:
                break
        return w[:-1], float(w[-1])

    best_lam, best_brier = l2_grid[0], float("inf")
    for lam in l2_grid:
        w, b = _newton(xfs, yf, lam)
        pv = 1.0 / (1.0 + np.exp(-np.clip(xvs @ w + b, -30.0, 30.0)))
        br = float(np.mean((pv - yv) ** 2))
        if br < best_brier:
            best_brier = br
            best_lam = lam

    xa = np.vstack(x_roots)
    ya = np.concatenate(y_roots).astype(np.float64)
    mu_a = xa.mean(axis=0)
    sd_a = np.maximum(xa.std(axis=0), 1e-6)
    w_fin, b_fin = _newton((xa - mu_a) / sd_a, ya, best_lam)
    return w_fin, b_fin, mu_a, sd_a, best_lam


# ---------------------------------------------------------------------------
# 4. Per-Family Evaluation: Complementarity + Forensics + Cold/Amortized MAM-02
# ---------------------------------------------------------------------------


def _evaluate_family(
    *,
    family: str,
    ebr: MiniEBR,
    rnn: MiniRNN,
    ebr_sha_before: str,
    rnn_sha_before: str,
    x_dev: torch.Tensor,
    adj_dev: torch.Tensor,
    y_dev: torch.Tensor,
    emp_dev: torch.Tensor,
    masks_dev: list[np.ndarray],
    x_ev: torch.Tensor,
    adj_ev: torch.Tensor,
    y_ev: torch.Tensor,
    emp_ev: torch.Tensor,
    masks_ev: list[np.ndarray],
    m1_ms_ev: list[float],
    solve_ms_ev: list[float],
    check_ms_ev: list[float],
    cold_setup_ms: float,
    evalmath_dir: Path,
    seed: int,
) -> dict[str, Any]:
    n_steps = 6
    n_dev = int(x_dev.shape[0])
    n_ev = int(x_ev.shape[0])
    k_cls = int(masks_ev[0].shape[1])

    def _roll_extract(
        x_t: torch.Tensor, adj_t: torch.Tensor, y_t: torch.Tensor, emp_t: torch.Tensor, masks: list[np.ndarray], s_seed: int
    ) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        out = ebr.rollout(x_t, adj_t, n_steps=n_steps, grad_steps=0, init_seed=s_seed)
        ms_per = (time.perf_counter() - t0) * 1000.0 / int(x_t.shape[0])
        e_st = [out["energies"][t].numpy().astype(np.float64) for t in range(n_steps)]
        gn_st = [out["gnorms"][t].numpy().astype(np.float64) for t in range(n_steps)]
        gt_st = [out["gtans"][t].numpy().astype(np.float64) for t in range(n_steps)]
        rm_st = [out["rel_moves"][t].detach().numpy().astype(np.float64) for t in range(n_steps)]
        p_st = [torch.softmax(out["logits"][t].detach(), dim=-1).numpy().astype(np.float64) for t in range(n_steps)]
        y_np = y_t.numpy()
        emp_np = emp_t.numpy()

        recs = []
        for i in range(int(x_t.shape[0])):
            eidx = np.where(emp_np[i])[0]
            yi = y_np[i, eidx]
            mi = masks[i][eidx]
            lc = np.maximum(mi.sum(axis=1), 1.0)
            fb, fm, fe, fy = [], [], [], []
            end_info: dict[str, Any] = {}
            e_seq = [float(e_st[t][i]) for t in range(n_steps)]
            for t in range(n_steps):
                pi = np.clip(p_st[t][i, eidx], 1e-12, 1.0)
                pi = pi / pi.sum(axis=1, keepdims=True)
                pred = np.argmax(pi, axis=1)
                is_leg = mi[np.arange(len(eidx)), pred] > 0.5
                v_c = float(np.mean(~is_leg))
                p_sc = np.clip(np.sum(pi * mi, axis=1), 1e-15, 1.0)
                mu_v = float(np.mean(1.0 - p_sc))
                d_nll = float(np.mean(-np.log(p_sc)))
                exact = float(np.all(pred == yi))
                sp = np.sort(pi, axis=1)
                top1 = sp[:, -1]
                margin = sp[:, -1] - sp[:, -2]
                ent = -np.sum(pi * np.log(pi), axis=1) / math.log(k_cls)
                de = float(e_st[t - 1][i] - e_st[t][i]) if t > 0 else 0.0

                fb.append([float(np.mean(top1)), float(np.min(top1)), float(np.mean(margin)), float(np.mean(ent)), float(rm_st[t][i]), float(t + 1) / float(n_steps)])
                fm.append([v_c, mu_v, d_nll])
                fe.append([float(e_st[t][i]), de, float(gt_st[t][i]), float(gn_st[t][i])])
                fy.append(int(exact > 0.5))

                if t == n_steps - 1:
                    prod = pi * mi
                    rs = prod.sum(axis=1, keepdims=True)
                    tilde = np.where(rs > 1e-15, prod / np.maximum(rs, 1e-15), mi / lc[:, None])
                    ex_m1 = float(np.all(np.argmax(tilde, axis=1) == yi))
                    fc_raw = float((v_c == 0.0) and (exact < 0.5))
                    desc_steps = sum(1 for k in range(1, n_steps) if e_seq[k] < e_seq[k - 1])
                    end_info = {
                        "exact": exact,
                        "cell_acc": float(np.mean(pred == yi)),
                        "v_c": v_c,
                        "fc_raw": fc_raw,
                        "exact_m1": ex_m1,
                        "fc_m1": float(ex_m1 < 0.5),
                        "energy_start": e_seq[0],
                        "energy_end": e_seq[-1],
                        "net_energy_drop": e_seq[0] - e_seq[-1],
                        "descent_steps": desc_steps,
                        "monotone_descent": (desc_steps == n_steps - 1),
                        "gtan_end": float(gt_st[t][i]),
                        "conf_mean_end": float(np.mean(top1)),
                        "conf_min_end": float(np.min(top1)),
                        "bwd_exact_prob": float(np.prod(1.0 / lc)),
                    }
            recs.append(
                {
                    "base": np.asarray(fb, dtype=np.float64),
                    "blc": np.asarray(fm, dtype=np.float64),
                    "eng": np.asarray(fe, dtype=np.float64),
                    "y_exact": np.asarray(fy, dtype=np.int64),
                    "end": end_info,
                }
            )
        return recs, ms_per

    dev_s0, _ = _roll_extract(x_dev, adj_dev, y_dev, emp_dev, masks_dev, seed + 10)
    ev_s0, ebr_ms = _roll_extract(x_ev, adj_ev, y_ev, emp_ev, masks_ev, seed + 20)
    ev_s1, _ = _roll_extract(x_ev, adj_ev, y_ev, emp_ev, masks_ev, seed + 30)

    t_r0 = time.perf_counter()
    with torch.no_grad():
        out_rnn = rnn.rollout(x_ev, adj_ev, n_steps=n_steps)
    rnn_ms = (time.perf_counter() - t_r0) * 1000.0 / n_ev
    p_rnn_end = torch.softmax(out_rnn["logits"][-1].detach(), dim=-1).numpy().astype(np.float64)

    # Verify strict weight immutability
    assert state_dict_sha256(ebr) == ebr_sha_before
    assert state_dict_sha256(rnn) == rnn_sha_before

    # --- Diagnostic Complementarity (Strictly dev 64 -> eval 96, ZERO refitting!) ---
    def _deranged(n: int, rng: np.random.Generator) -> np.ndarray:
        p = np.arange(n)
        for _ in range(100):
            rng.shuffle(p)
            if np.all(p != np.arange(n)):
                return p.copy()
        return np.roll(np.arange(n), 1)

    def _build_arms(recs: list[dict[str, Any]], s_off: int) -> dict[str, list[np.ndarray]]:
        r1 = np.random.default_rng(seed + s_off + 1)
        r2 = np.random.default_rng(seed + s_off + 2)
        rr = np.random.default_rng(seed + s_off + 3)
        d1, d2 = _deranged(len(recs), r1), _deranged(len(recs), r2)
        return {
            "base": [r["base"] for r in recs],
            "base_plus_blc15": [np.hstack([r["base"], r["blc"]]) for r in recs],
            "base_plus_energy": [np.hstack([r["base"], r["eng"]]) for r in recs],
            "base_plus_blc15_plus_energy": [np.hstack([r["base"], r["blc"], r["eng"]]) for r in recs],
            "base_plus_shuffled_energy_1": [np.hstack([recs[i]["base"], recs[int(d1[i])]["eng"]]) for i in range(len(recs))],
            "base_plus_shuffled_energy_2": [np.hstack([recs[i]["base"], recs[int(d2[i])]["eng"]]) for i in range(len(recs))],
            "base_plus_matched_random": [np.hstack([r["base"], rr.normal(0.0, 1.0, size=r["eng"].shape)]) for r in recs],
        }

    arms_dev = _build_arms(dev_s0, 100)
    arms_ev = _build_arms(ev_s0, 200)
    y_dev_l = [r["y_exact"] for r in dev_s0]
    y_ev_l = [r["y_exact"] for r in ev_s0]

    per_root_1mBrier: dict[str, list[float]] = {}
    pooled_auc: dict[str, float] = {}
    calibration: dict[str, dict[str, float]] = {}
    for name in arms_dev:
        w, b, mu, sd, _ = _fit_l2_logistic_roots_cv(arms_dev[name], y_dev_l)
        sc, ps, ys = [], [], []
        for i in range(n_ev):
            xs = (arms_ev[name][i] - mu) / sd
            pr = 1.0 / (1.0 + np.exp(-np.clip(xs @ w + b, -30.0, 30.0)))
            sc.append(float(1.0 - np.mean((pr - y_ev_l[i]) ** 2)))
            ps.append(pr)
            ys.append(y_ev_l[i])
        per_root_1mBrier[name] = sc
        py, pp = np.concatenate(ys), np.concatenate(ps)
        pooled_auc[name] = binary_auroc(py, pp)
        calibration[name] = compute_ece_and_brier(py, pp)

    # Also compute raw uncalibrated model-confidence ECE/Brier at terminal step
    raw_y_end = np.array([r["end"]["exact"] for r in ev_s0], dtype=np.float64)
    raw_c_end = np.array([r["end"]["conf_mean_end"] for r in ev_s0], dtype=np.float64)
    raw_cmin_end = np.array([r["end"]["conf_min_end"] for r in ev_s0], dtype=np.float64)
    calibration["raw_ebr_mean_conf_step6"] = compute_ece_and_brier(raw_y_end, raw_c_end)
    calibration["raw_ebr_min_conf_step6"] = compute_ece_and_brier(raw_y_end, raw_cmin_end)

    shuf_mean = [
        0.5 * (a + b)
        for a, b in zip(per_root_1mBrier["base_plus_shuffled_energy_1"], per_root_1mBrier["base_plus_shuffled_energy_2"])
    ]
    c_eb = summarize_paired_contrast("energy_minus_base", per_root_1mBrier["base_plus_energy"], per_root_1mBrier["base"], seed=seed + 301)
    c_es = summarize_paired_contrast("energy_minus_shuffled", per_root_1mBrier["base_plus_energy"], shuf_mean, seed=seed + 302)
    c_er = summarize_paired_contrast("energy_minus_random", per_root_1mBrier["base_plus_energy"], per_root_1mBrier["base_plus_matched_random"], seed=seed + 303)
    c_bb = summarize_paired_contrast("blc15_minus_base", per_root_1mBrier["base_plus_blc15"], per_root_1mBrier["base"], seed=seed + 304)
    c_cb = summarize_paired_contrast("both_minus_blc15", per_root_1mBrier["base_plus_blc15_plus_energy"], per_root_1mBrier["base_plus_blc15"], seed=seed + 305)
    c_ce = summarize_paired_contrast("both_minus_energy", per_root_1mBrier["base_plus_blc15_plus_energy"], per_root_1mBrier["base_plus_energy"], seed=seed + 306)
    hps = holm_bonferroni([c["two_sided_sign_p"] for c in (c_eb, c_es, c_er, c_bb, c_cb, c_ce)])
    for c, hp in zip((c_eb, c_es, c_er, c_bb, c_cb, c_ce), hps):
        c["holm_p"] = hp

    # Frozen EvalMath preflight (N = 96 >= 59, calibrated 95/95 sham = shuf1 - shuf2)
    unit_ids = [f"{family}_ev_{i:03d}" for i in range(n_ev)]
    shams_cal = [
        [a - b]
        for a, b in zip(per_root_1mBrier["base_plus_shuffled_energy_1"], per_root_1mBrier["base_plus_shuffled_energy_2"])
    ]
    indep_unit = f"strictly disjoint unseen {family} puzzle/graph root under frozen MiniEBR"
    em_eng = run_evalmath_preflight(
        experiment_id=f"BLC16-Synth-{family}-energy-vs-base",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(per_root_1mBrier["base_plus_energy"], per_root_1mBrier["base"])],
        sham_pairs=shams_cal,
        scientific_min_effect="0.02",
        target_effect="0.04",
        confirm_units_planned=n_ev,
        out_dir=evalmath_dir,
        slug=f"synth_{family}_energy_vs_base",
    )
    em_blc = run_evalmath_preflight(
        experiment_id=f"BLC16-Synth-{family}-blc15-vs-base",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(per_root_1mBrier["base_plus_blc15"], per_root_1mBrier["base"])],
        sham_pairs=shams_cal,
        scientific_min_effect="0.02",
        target_effect="0.04",
        confirm_units_planned=n_ev,
        out_dir=evalmath_dir,
        slug=f"synth_{family}_blc15_vs_base",
    )
    em_both_vs_blc = run_evalmath_preflight(
        experiment_id=f"BLC16-Synth-{family}-both-vs-blc15",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(per_root_1mBrier["base_plus_blc15_plus_energy"], per_root_1mBrier["base_plus_blc15"])],
        sham_pairs=shams_cal,
        scientific_min_effect="0.02",
        target_effect="0.04",
        confirm_units_planned=n_ev,
        out_dir=evalmath_dir,
        slug=f"synth_{family}_both_vs_blc15",
    )

    # --- Low-Energy Wrong-Attractor Forensics ---
    sol_e = [r["end"]["energy_end"] for r in ev_s0 if r["end"]["exact"] > 0.5]
    wrg_e = [r["end"]["energy_end"] for r in ev_s0 if r["end"]["exact"] < 0.5]
    sol_med = float(np.median(sol_e)) if sol_e else None
    sol_max = float(max(sol_e)) if sol_e else None
    mono_fc = [r["end"] for r in ev_s0 if r["end"]["fc_raw"] > 0.5 and r["end"]["monotone_descent"]]
    wrong_below_med = sum(1 for e in wrg_e if sol_med is not None and e <= sol_med)
    wrong_below_max = sum(1 for e in wrg_e if sol_max is not None and e <= sol_max)

    # --- MAM-02 3D Frontier (Cold Q=1 AND Amortized Q=64 complete costs!) ---
    y_np = y_ev.numpy()
    emp_np = emp_ev.numpy()

    def _build_frontier(amort_q: int) -> dict[str, Any]:
        setup_amort = cold_setup_ms / float(amort_q)
        rows: dict[str, list[list[float]]] = {
            "mini_ebr_n1": [],
            "mini_ebr_n1_plus_blc15": [],
            "mini_ebr_n2_lowest_energy": [],
            "mini_ebr_n2_exact_verified": [],
            "mini_rnn": [],
            "mini_rnn_plus_blc15": [],
            "backward_only": [],
            "exact_symbolic_solver": [],
        }
        for i in range(n_ev):
            e0 = ev_s0[i]["end"]
            e1 = ev_s1[i]["end"]
            m1_c = m1_ms_ev[i] + setup_amort
            chk_c = check_ms_ev[i] + setup_amort
            sol_c = solve_ms_ev[i] + setup_amort

            rows["mini_ebr_n1"].append([e0["exact"], 1.0 - e0["fc_raw"], -ebr_ms])
            rows["mini_ebr_n1_plus_blc15"].append([e0["exact_m1"], 1.0 - e0["fc_m1"], -(ebr_ms + m1_c)])
            pick_e = e0 if e0["energy_end"] <= e1["energy_end"] else e1
            rows["mini_ebr_n2_lowest_energy"].append([pick_e["exact"], 1.0 - pick_e["fc_raw"], -2.0 * ebr_ms])
            if e0["exact"] > 0.5:
                rows["mini_ebr_n2_exact_verified"].append([1.0, 1.0, -(ebr_ms + chk_c)])
            elif e1["exact"] > 0.5:
                rows["mini_ebr_n2_exact_verified"].append([1.0, 1.0, -(2.0 * ebr_ms + 2.0 * chk_c)])
            else:
                rows["mini_ebr_n2_exact_verified"].append([0.0, 1.0, -(2.0 * ebr_ms + 2.0 * chk_c)])

            # Ordinary RNN at step 6 (+ BLC-15)
            eidx = np.where(emp_np[i])[0]
            yi = y_np[i, eidx]
            mi = masks_ev[i][eidx]
            lc = np.maximum(mi.sum(axis=1), 1.0)
            pr = np.clip(p_rnn_end[i, eidx], 1e-12, 1.0)
            pr = pr / pr.sum(axis=1, keepdims=True)
            pred_r = np.argmax(pr, axis=1)
            leg_r = mi[np.arange(len(eidx)), pred_r] > 0.5
            ex_r = float(np.all(pred_r == yi))
            fc_r = float(np.all(leg_r) and (ex_r < 0.5))
            rows["mini_rnn"].append([ex_r, 1.0 - fc_r, -rnn_ms])

            prod_r = pr * mi
            rs_r = prod_r.sum(axis=1, keepdims=True)
            tilde_r = np.where(rs_r > 1e-15, prod_r / np.maximum(rs_r, 1e-15), mi / lc[:, None])
            ex_rm1 = float(np.all(np.argmax(tilde_r, axis=1) == yi))
            rows["mini_rnn_plus_blc15"].append([ex_rm1, 1.0 - float(ex_rm1 < 0.5), -(rnn_ms + m1_c)])
            rows["backward_only"].append([e0["bwd_exact_prob"], e0["bwd_exact_prob"], -m1_c])
            rows["exact_symbolic_solver"].append([1.0, 1.0, -sol_c])

        cands = {k: {"per_root_F": np.asarray(v, dtype=np.float64), "feasible": True} for k, v in rows.items()}
        nbrs = {
            "mini_ebr_n1": ["mini_ebr_n1_plus_blc15", "mini_ebr_n2_lowest_energy", "mini_rnn", "exact_symbolic_solver"],
            "mini_ebr_n1_plus_blc15": ["mini_ebr_n1", "mini_ebr_n2_exact_verified", "mini_rnn_plus_blc15", "exact_symbolic_solver"],
            "mini_ebr_n2_lowest_energy": ["mini_ebr_n1", "mini_ebr_n2_exact_verified", "exact_symbolic_solver"],
            "mini_ebr_n2_exact_verified": ["mini_ebr_n2_lowest_energy", "mini_ebr_n1_plus_blc15", "exact_symbolic_solver"],
            "mini_rnn": ["mini_rnn_plus_blc15", "mini_ebr_n1", "exact_symbolic_solver"],
            "mini_rnn_plus_blc15": ["mini_rnn", "mini_ebr_n1_plus_blc15", "exact_symbolic_solver"],
            "backward_only": ["mini_ebr_n1_plus_blc15", "mini_rnn_plus_blc15", "exact_symbolic_solver"],
            "exact_symbolic_solver": ["mini_ebr_n2_exact_verified", "mini_rnn_plus_blc15", "backward_only"],
        }
        return analyze_mam02_frontier(cands, nbrs, seed=seed + 500 + amort_q)

    return {
        "family": family,
        "n_dev_roots": n_dev,
        "n_eval_roots": n_ev,
        "refit_on_eval": False,
        "models": {
            "mini_ebr_state_dict_sha256": ebr_sha_before,
            "mini_ebr_param_count": int(sum(p.numel() for p in ebr.parameters())),
            "mini_rnn_state_dict_sha256": rnn_sha_before,
            "mini_rnn_param_count": int(sum(p.numel() for p in rnn.parameters())),
            "weights_strictly_frozen": True,
        },
        "timings_ms": {
            "mini_ebr_per_instance": round(ebr_ms, 4),
            "mini_rnn_per_instance": round(rnn_ms, 4),
            "blc15_1hop_mask_mean": round(float(np.mean(m1_ms_ev)), 5),
            "exact_checker_mean": round(float(np.mean(check_ms_ev)), 5),
            "exact_solver_mean": round(float(np.mean(solve_ms_ev)), 4),
            "cold_peer_index_setup_ms": round(cold_setup_ms, 4),
        },
        "low_energy_wrong_attractor_forensics": {
            "n_solved_step6": len(sol_e),
            "n_wrong_step6": len(wrg_e),
            "ebr_step6_exact_rate": round(len(sol_e) / float(n_ev), 4),
            "ebr_step6_cell_acc": round(float(np.mean([r["end"]["cell_acc"] for r in ev_s0])), 4),
            "solved_energy_mean": round(float(np.mean(sol_e)), 3) if sol_e else None,
            "solved_energy_median": round(sol_med, 3) if sol_med is not None else None,
            "wrong_energy_mean": round(float(np.mean(wrg_e)), 3) if wrg_e else None,
            "n_monotone_energy_descent_false_consistent": len(mono_fc),
            "rate_monotone_energy_descent_false_consistent": round(len(mono_fc) / float(n_ev), 4),
            "n_wrong_below_solved_median_energy": wrong_below_med,
            "n_wrong_below_solved_max_energy": wrong_below_max,
            "example_monotone_fc_trajectories": mono_fc[:5],
        },
        "diagnostic_complementarity": {
            "mean_1mBrier": {k: float(np.mean(v)) for k, v in per_root_1mBrier.items()},
            "pooled_auroc": pooled_auc,
            "calibration": calibration,
            "contrasts": {
                "energy_minus_base": c_eb,
                "energy_minus_shuffled": c_es,
                "energy_minus_random": c_er,
                "blc15_minus_base": c_bb,
                "both_minus_blc15": c_cb,
                "both_minus_energy": c_ce,
            },
            "evalmath": {
                "energy_vs_base": em_eng,
                "blc15_vs_base": em_blc,
                "both_vs_blc15": em_both_vs_blc,
            },
        },
        "mam02_frontier_cold_Q1": _build_frontier(1),
        "mam02_frontier_amortized_Q64": _build_frontier(64),
    }


# ---------------------------------------------------------------------------
# 5. Family Drivers (`sudoku4`, `latin6_csp`, `graph_3color`)
# ---------------------------------------------------------------------------


def run_family_sudoku4(n_train: int, n_dev: int, n_eval: int, evalmath_dir: Path, seed: int) -> dict[str, Any]:
    pool = _load_sudoku4_pool()
    rng = random.Random(seed)
    rng.shuffle(pool)
    assert n_train + n_dev + n_eval <= len(pool)
    tr, dv, ev = pool[:n_train], pool[n_train : n_train + n_dev], pool[n_train + n_dev : n_train + n_dev + n_eval]

    x_tr = torch.tensor([p[0] for p in tr], dtype=torch.long)
    y_tr = torch.tensor([p[1] for p in tr], dtype=torch.long)
    x_dv = torch.tensor([p[0] for p in dv], dtype=torch.long)
    y_dv = torch.tensor([p[1] for p in dv], dtype=torch.long)
    x_ev = torch.tensor([p[0] for p in ev], dtype=torch.long)
    y_ev = torch.tensor([p[1] for p in ev], dtype=torch.long)

    # Measure cold peer-adjacency/verifier table setup cost
    ts0 = time.perf_counter()
    _ = _build_peer_adj4()
    cold_setup_ms = (time.perf_counter() - ts0) * 1000.0

    ebr, rnn, ebr_sha, rnn_sha = _train_and_freeze_family_models(
        x_tr, PEER_ADJ4, y_tr, (x_tr == 0), vocab_size=5, n_classes=4, ebr_steps=110, rnn_steps=110, seed=seed + 1
    )
    masks_dv = [sudoku4_local_backward_constraints(p[0])["legal_mask"] for p in dv]
    masks_ev, m1_ms, solve_ms, check_ms = [], [], [], []
    for puz, sol in ev:
        tm = time.perf_counter()
        masks_ev.append(sudoku4_local_backward_constraints(puz)["legal_mask"])
        m1_ms.append((time.perf_counter() - tm) * 1000.0)
        t0 = time.perf_counter()
        s_out = _solve_sudoku4_exact(list(puz))
        solve_ms.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        ok = _check_sudoku4_exact(s_out, puz)
        check_ms.append((time.perf_counter() - t1) * 1000.0)
        assert ok and all(s_out[k] == sol[k] + 1 for k in range(16))

    return _evaluate_family(
        family="sudoku4",
        ebr=ebr,
        rnn=rnn,
        ebr_sha_before=ebr_sha,
        rnn_sha_before=rnn_sha,
        x_dev=x_dv,
        adj_dev=PEER_ADJ4,
        y_dev=y_dv,
        emp_dev=(x_dv == 0),
        masks_dev=masks_dv,
        x_ev=x_ev,
        adj_ev=PEER_ADJ4,
        y_ev=y_ev,
        emp_ev=(x_ev == 0),
        masks_ev=masks_ev,
        m1_ms_ev=m1_ms,
        solve_ms_ev=solve_ms,
        check_ms_ev=check_ms,
        cold_setup_ms=cold_setup_ms,
        evalmath_dir=evalmath_dir,
        seed=seed + 100,
    )


def run_family_latin6(n_train: int, n_dev: int, n_eval: int, evalmath_dir: Path, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    seen: set[str] = set()
    # 19 clues (17 empty cells, uniquely solvable) -> non-trivial multi-hop regime (~60-85% EBR exactness)
    puzzles = [_generate_latin6_puzzle(rng, seen, target_clues=19) for _ in range(n_train + n_dev + n_eval)]
    tr, dv, ev = puzzles[:n_train], puzzles[n_train : n_train + n_dev], puzzles[n_train + n_dev :]

    x_tr = torch.tensor([p[0] for p in tr], dtype=torch.long)
    y_tr = torch.tensor([p[1] for p in tr], dtype=torch.long)
    x_dv = torch.tensor([p[0] for p in dv], dtype=torch.long)
    y_dv = torch.tensor([p[1] for p in dv], dtype=torch.long)
    x_ev = torch.tensor([p[0] for p in ev], dtype=torch.long)
    y_ev = torch.tensor([p[1] for p in ev], dtype=torch.long)

    ts0 = time.perf_counter()
    _ = [{r * 6 + cc for cc in range(6)} | {rr * 6 + c for rr in range(6)} - {r * 6 + c} for r in range(6) for c in range(6)]
    cold_setup_ms = (time.perf_counter() - ts0) * 1000.0

    ebr, rnn, ebr_sha, rnn_sha = _train_and_freeze_family_models(
        x_tr, PEER_ADJ6_NORM, y_tr, (x_tr == 0), vocab_size=7, n_classes=6, ebr_steps=140, rnn_steps=140, seed=seed + 2
    )
    masks_dv = [latin6_1hop_mask(p[0]) for p in dv]
    masks_ev, m1_ms, solve_ms, check_ms = [], [], [], []
    for puz, sol in ev:
        tm = time.perf_counter()
        masks_ev.append(latin6_1hop_mask(puz))
        m1_ms.append((time.perf_counter() - tm) * 1000.0)
        t0 = time.perf_counter()
        sc, gu, _ = _solve_latin6(list(puz), limit=1)
        solve_ms.append((time.perf_counter() - t0) * 1000.0)
        assert sc == 1 and gu is not None
        t1 = time.perf_counter()
        ok = _check_latin6_exact(gu, puz)
        check_ms.append((time.perf_counter() - t1) * 1000.0)
        assert ok and all(gu[k] == sol[k] + 1 for k in range(36))

    return _evaluate_family(
        family="latin6_csp",
        ebr=ebr,
        rnn=rnn,
        ebr_sha_before=ebr_sha,
        rnn_sha_before=rnn_sha,
        x_dev=x_dv,
        adj_dev=PEER_ADJ6_NORM,
        y_dev=y_dv,
        emp_dev=(x_dv == 0),
        masks_dev=masks_dv,
        x_ev=x_ev,
        adj_ev=PEER_ADJ6_NORM,
        y_ev=y_ev,
        emp_ev=(x_ev == 0),
        masks_ev=masks_ev,
        m1_ms_ev=m1_ms,
        solve_ms_ev=solve_ms,
        check_ms_ev=check_ms,
        cold_setup_ms=cold_setup_ms,
        evalmath_dir=evalmath_dir,
        seed=seed + 200,
    )


def run_family_graph3c(n_train: int, n_dev: int, n_eval: int, evalmath_dir: Path, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    seen: set[str] = set()
    insts = [_generate_graph_3color_instance(rng, seen) for _ in range(n_train + n_dev + n_eval)]
    tr, dv, ev = insts[:n_train], insts[n_train : n_train + n_dev], insts[n_train + n_dev :]

    def _pack(batch: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = len(batch)
        nn_ = batch[0]["n_nodes"]
        x = torch.zeros((b, nn_), dtype=torch.long)
        adj = torch.zeros((b, nn_, nn_), dtype=torch.float32)
        y = torch.zeros((b, nn_), dtype=torch.long)
        emp = torch.ones((b, nn_), dtype=torch.bool)
        for bi, it in enumerate(batch):
            for u, c in it["anchors"].items():
                x[bi, u] = c + 1
                emp[bi, u] = False
            for u, v in it["edges"]:
                adj[bi, u, v] = 1.0
                adj[bi, v, u] = 1.0
            for u, c in enumerate(it["solution"]):
                y[bi, u] = c
        return x, adj / 2.0, y, emp

    x_tr, adj_tr, y_tr, emp_tr = _pack(tr)
    x_dv, adj_dv, y_dv, emp_dv = _pack(dv)
    x_ev, adj_ev, y_ev, emp_ev = _pack(ev)

    ts0 = time.perf_counter()
    _ = {u: [] for u in range(ev[0]["n_nodes"])}
    cold_setup_ms = (time.perf_counter() - ts0) * 1000.0

    ebr, rnn, ebr_sha, rnn_sha = _train_and_freeze_family_models(
        x_tr, adj_tr, y_tr, emp_tr, vocab_size=4, n_classes=3, ebr_steps=110, rnn_steps=110, seed=seed + 3
    )
    masks_dv = [graph_3color_1hop_mask(it["n_nodes"], it["edges"], it["anchors"]) for it in dv]
    masks_ev, m1_ms, solve_ms, check_ms = [], [], [], []
    for it in ev:
        tm = time.perf_counter()
        masks_ev.append(graph_3color_1hop_mask(it["n_nodes"], it["edges"], it["anchors"]))
        m1_ms.append((time.perf_counter() - tm) * 1000.0)
        t0 = time.perf_counter()
        sc, fu, _ = _solve_graph_3color(it["n_nodes"], it["edges"], it["anchors"], limit=1)
        solve_ms.append((time.perf_counter() - t0) * 1000.0)
        assert sc == 1 and fu is not None
        t1 = time.perf_counter()
        ok = _check_graph3c_exact(fu, it["edges"], it["anchors"])
        check_ms.append((time.perf_counter() - t1) * 1000.0)
        assert ok

    return _evaluate_family(
        family="graph_3color",
        ebr=ebr,
        rnn=rnn,
        ebr_sha_before=ebr_sha,
        rnn_sha_before=rnn_sha,
        x_dev=x_dv,
        adj_dev=adj_dv,
        y_dev=y_dv,
        emp_dev=emp_dv,
        masks_dev=masks_dv,
        x_ev=x_ev,
        adj_ev=adj_ev,
        y_ev=y_ev,
        emp_ev=emp_ev,
        masks_ev=masks_ev,
        m1_ms_ev=m1_ms,
        solve_ms_ev=solve_ms,
        check_ms_ev=check_ms,
        cold_setup_ms=cold_setup_ms,
        evalmath_dir=evalmath_dir,
        seed=seed + 300,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="BLC-16 Multi-Family Synthetic Complementarity & MAM-02 Suite")
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-dev", type=int, default=64)
    ap.add_argument("--n-eval", type=int, default=96)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = THIS_DIR / "receipts" / "synthetic_complementarity"
    evalmath_dir = out_dir / "evalmath"
    out_dir.mkdir(parents=True, exist_ok=True)
    evalmath_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[BLC-16 Synthetic Suite] Running 3 families x (train={args.n_train}, dev={args.n_dev}, eval={args.n_eval}) on CPU...",
        flush=True,
    )
    f_s4 = run_family_sudoku4(args.n_train, args.n_dev, args.n_eval, evalmath_dir, args.seed + 1000)
    print(
        f"  Completed `sudoku4`: EBR exact={f_s4['low_energy_wrong_attractor_forensics']['ebr_step6_exact_rate']:.3f}, "
        f"AUC base={f_s4['diagnostic_complementarity']['pooled_auroc']['base']:.3f} "
        f"blc={f_s4['diagnostic_complementarity']['pooled_auroc']['base_plus_blc15']:.3f} "
        f"eng={f_s4['diagnostic_complementarity']['pooled_auroc']['base_plus_energy']:.3f} "
        f"both={f_s4['diagnostic_complementarity']['pooled_auroc']['base_plus_blc15_plus_energy']:.3f}",
        flush=True,
    )
    f_lat6 = run_family_latin6(args.n_train, args.n_dev, args.n_eval, evalmath_dir, args.seed + 2000)
    print(
        f"  Completed `latin6_csp`: EBR exact={f_lat6['low_energy_wrong_attractor_forensics']['ebr_step6_exact_rate']:.3f}, "
        f"AUC base={f_lat6['diagnostic_complementarity']['pooled_auroc']['base']:.3f} "
        f"blc={f_lat6['diagnostic_complementarity']['pooled_auroc']['base_plus_blc15']:.3f} "
        f"eng={f_lat6['diagnostic_complementarity']['pooled_auroc']['base_plus_energy']:.3f} "
        f"both={f_lat6['diagnostic_complementarity']['pooled_auroc']['base_plus_blc15_plus_energy']:.3f}",
        flush=True,
    )
    f_g3c = run_family_graph3c(args.n_train, args.n_dev, args.n_eval, evalmath_dir, args.seed + 3000)
    print(
        f"  Completed `graph_3color`: EBR exact={f_g3c['low_energy_wrong_attractor_forensics']['ebr_step6_exact_rate']:.3f}, "
        f"AUC base={f_g3c['diagnostic_complementarity']['pooled_auroc']['base']:.3f} "
        f"blc={f_g3c['diagnostic_complementarity']['pooled_auroc']['base_plus_blc15']:.3f} "
        f"eng={f_g3c['diagnostic_complementarity']['pooled_auroc']['base_plus_energy']:.3f} "
        f"both={f_g3c['diagnostic_complementarity']['pooled_auroc']['base_plus_blc15_plus_energy']:.3f}",
        flush=True,
    )

    summary = {
        "schema": "blc16.synthetic_complementarity.v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "confirmation_authorized": False,
        "n_train_per_family": args.n_train,
        "n_dev_roots_per_family": args.n_dev,
        "n_eval_roots_per_family": args.n_eval,
        "total_unseen_eval_roots": 3 * args.n_eval,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "gpu_vram_mib": 0,
        },
        "families": {
            "sudoku4": f_s4,
            "latin6_csp": f_lat6,
            "graph_3color": f_g3c,
        },
    }
    (out_dir / "synthetic_complementarity_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[BLC-16 Synthetic Suite] Done in {summary['elapsed_seconds']:.1f}s -> {out_dir / 'synthetic_complementarity_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
