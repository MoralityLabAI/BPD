#!/usr/bin/env python3
"""BLC-14 Phase 2 Conditional Sudoku Pilot: Frozen 7M Attention-TRM (CPU-only, float32).

Qualification basis (explicitly recorded in receipts):
  - Preregistered primary Phase 1 (`receipts/cpu_phase1/cpu_phase1_summary.json`):
    `PHASE 2 QUALIFIED: False (sudoku=False, logic=False)`.
  - Fresh-root diagnostic Phase 1B (`receipts/cpu_phase1b_diagnostic/cpu_phase1b_summary.json`):
    `sudoku=True` (`s9_proj_m1` passed Q1-Q4), `logic=False` (all 256 logic roots failed).
  - Accordingly, Basil-1B BF16 on logic is DISQUALIFIED / HELD, and this script executes ONLY
    the bounded, weight-frozen, CPU-only (`0 MiB` GPU VRAM) Attention-TRM Sudoku pilot on
    `gaoxin492/TinyRecursiveModels-Sudoku-Extreme-att` (`step_21700`) and independent replication
    `yagizdevre/trm-sudoku-extreme-att` (`model.pt`).

Experimental invariants:
  - Zero weight edits: models are frozen (`eval()`, `requires_grad_(False)`), state-dict SHA-256
    verified before and after execution.
  - Strict full-automorphism disjointness: all 120 boards (`48 train_obs` + `72 eval`, balanced
    across `WB-Prop`, `WB-Stall_partial`, `S4_stalled`) are drawn from untouched tail rows
    (`row >= 12000`) of `sapientinc/sudoku-extreme-1k:test_hard.csv`, solver-certified unique,
    and verified non-isomorphic under full Sudoku grid/transpose/digit automorphisms against each
    other and against `train.csv`, `test_sudoku_bench.csv`, and `loopscope02/benchmark_bundle.json`,
    plus exact/relabel-disjoint from `test_hard.csv` rows `0..11999`.
  - Zero gold leakage: every backward constraint (`m1`, `sc * m1`, `sudoku9_consistency_features`)
    uses strictly public puzzle givens and the frozen TRM's visible step-s predictions.
  - Matched computation & matched capacity:
      * P2-A1 (`trm_proj_m1`, s in {1, 2, 4}): `joint(p_s * m1)` vs `forward_next(p_{s+1})`
        (strict matched compute: 1 extra TRM ACT step vs 1-hop `O(81)` peer mask), `backward_only(m1)`,
        `shuffled_1/2(p_s * m1_shuf)`, plus same-step diagnostic `forward_same(p_s)`.
      * P2-A2 (`trm_proj_sc`, s in {1, 2, 4}): identical structure with 1-hop unit scarcity `sc * m1`.
      * P2-B (`trm_verify_s2`, `trm_verify_s4`): matched-dim `D_obs = 16` L2 logistic error verifier
        fit strictly on `train_obs` (`48` boards) and evaluated on `eval` (`72` boards), reporting
        per-board `1 - Brier`, accuracy, AUROC (all empty cells and peer-legal-only slice).
      * P2-C: Symbolic consistency vs neural competence and Dark Fibers sub-fiber error decomposition
        across `s in {1, 2, 4, 8, 16}` and across all three propagation strata.
  - EvalMath uncertainty: runs pinned `evalmath_preflight.py --strict --report` over `N = 72 >= 59`
    automorphism-disjoint eval boards (`confirmation_authorized = false`).
"""
from __future__ import annotations

import argparse
import csv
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

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc14.cpu_fixtures import (  # noqa: E402
    fixed_ortho_projection,
    freeze_model,
    state_dict_sha256,
)
from mechinterp.bpd.experiments.blc14.eval_stats import (  # noqa: E402
    binary_auroc,
    holm_bonferroni,
    run_evalmath_preflight,
    summarize_paired_contrast,
)
_ORIG_TORCH_THREADS = torch.get_num_threads()
from mechinterp.bpd.experiments.blc14.run_cpu_phase1b import (  # noqa: E402
    sudoku9_consistency_features,
    sudoku9_local_backward_constraints,
)
torch.set_num_threads(_ORIG_TORCH_THREADS)
from mechinterp.dark_fiber_gyms.core import project_visible, row_basis  # noqa: E402
from mechinterp.dark_fiber_gyms.loopscope04_trm import (  # noqa: E402
    are_sudoku_isomorphic,
    canonical_digit_relabel,
    sudoku_wl_signature,
)
from mechinterp.dark_fiber_gyms.sudoku_roster import count_solutions  # noqa: E402
from mechinterp.loopscope02.scripts import sudoku_prop as SP  # noqa: E402
from mechinterp.loopscope02.scripts import trm_sudoku as TS  # noqa: E402


STRATA = ("WB-Prop", "WB-Stall_partial", "S4_stalled")


# ---------------------------------------------------------------------------
# 1. Automorphism-disjoint 9x9 Sudoku roster builder (untouched tail rows)
# ---------------------------------------------------------------------------


def _register_excluded_puzzles(
    ds_paths: dict[str, Path],
    bundle_path: Path,
    start_row: int,
) -> tuple[set[str], dict[str, list[str]], dict[str, Any]]:
    """Build exact, digit-relabel, and WL full-automorphism exclusion indices."""
    banned_relabel: set[str] = set()
    banned_wl: dict[str, list[str]] = {}
    counts: dict[str, int] = {}

    def _add(q: str, *, with_wl: bool) -> None:
        qn = q.replace("0", ".")
        banned_relabel.add(canonical_digit_relabel(qn))
        if with_wl:
            wl = sudoku_wl_signature(qn)
            banned_wl.setdefault(wl, []).append(qn)

    for key in ("train.csv", "test_sudoku_bench.csv"):
        n = 0
        with ds_paths[key].open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                _add(row["question"], with_wl=True)
                n += 1
        counts[key] = n

    if bundle_path.exists():
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        nb = 0
        for bucket in ("shots", "items", "bench_boards"):
            for item in bundle.get(bucket, []):
                if "question" in item:
                    _add(item["question"], with_wl=True)
                    nb += 1
        counts["loopscope02_benchmark_bundle.json"] = nb

    # Also exclude exact + digit-relabel matches against test_hard.csv rows 0..start_row-1
    n_head = 0
    with ds_paths["test_hard.csv"].open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if idx >= start_row:
                break
            _add(row["question"], with_wl=False)
            n_head += 1
    counts[f"test_hard_head_0_to_{start_row - 1}_relabel"] = n_head

    audit_info = {
        "excluded_counts": counts,
        "dataset_sha256": {k: SP.sha256_file(p) for k, p in ds_paths.items()},
        "start_row": start_row,
    }
    return banned_relabel, banned_wl, audit_info


def build_disjoint_trm_roster(
    *,
    n_train_per_stratum: int = 16,
    n_eval_per_stratum: int = 24,
    start_row: int = 12000,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Select strictly solver-certified, full-automorphism-disjoint train_obs and eval boards."""
    ds_paths = SP.resolve_dataset_files()
    bundle_path = REPO_ROOT / "mechinterp" / "loopscope02" / "results" / "benchmark_bundle.json"
    banned_relabel, banned_wl, audit_info = _register_excluded_puzzles(ds_paths, bundle_path, start_row)

    raw_tail: list[dict[str, Any]] = []
    with ds_paths["test_hard.csv"].open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if idx < start_row:
                continue
            q = row["question"].replace("0", ".")
            a = row["answer"]
            if len(q) == 81 and len(a) == 81:
                raw_tail.append({"question": q, "answer": a, "source_row": idx})

    rng = random.Random(seed)
    rng.shuffle(raw_tail)

    need_per = n_train_per_stratum + n_eval_per_stratum
    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATA}
    inspected = 0
    rejected_iso = 0
    rejected_nonunique = 0

    for cand in raw_tail:
        if all(len(buckets[s]) >= need_per for s in STRATA):
            break
        inspected += 1
        q, a = cand["question"], cand["answer"]
        tr = SP.trace_propagation(q)
        stratum = "WB-Prop" if tr.solved else ("S4_stalled" if tr.num_rounds == 0 else "WB-Stall_partial")
        if len(buckets[stratum]) >= need_per:
            continue

        # Fast relabel check before solver + WL automorphism check
        rel = canonical_digit_relabel(q)
        if rel in banned_relabel:
            rejected_iso += 1
            continue
        if any(q[i] not in (".", a[i]) for i in range(81)):
            rejected_nonunique += 1
            continue
        if count_solutions(q, limit=2) != 1 or count_solutions(a, limit=2) != 1:
            rejected_nonunique += 1
            continue

        wl = sudoku_wl_signature(q)
        if any(are_sudoku_isomorphic(q, prev) for prev in banned_wl.get(wl, ())):
            rejected_iso += 1
            continue

        banned_relabel.add(rel)
        banned_wl.setdefault(wl, []).append(q)
        buckets[stratum].append(
            {
                "board_id": f"{stratum.lower().replace('-', '_')}_{len(buckets[stratum]):03d}",
                "origin": f"test_hard_row_{cand['source_row']}",
                "stratum": stratum,
                "prop_solved": bool(tr.solved),
                "prop_rounds": int(tr.num_rounds),
                "n_clues": int(sum(1 for ch in q if ch != ".")),
                "n_empty": int(sum(1 for ch in q if ch == ".")),
                "question": q,
                "answer": a,
                "question_sha256": hashlib.sha256(q.encode("utf-8")).hexdigest()[:16],
            }
        )

    for s in STRATA:
        if len(buckets[s]) < need_per:
            raise RuntimeError(f"Insufficient boards for stratum {s}: {len(buckets[s])}/{need_per}")

    train_obs: list[dict[str, Any]] = []
    eval_boards: list[dict[str, Any]] = []
    for s in STRATA:
        train_obs.extend(buckets[s][:n_train_per_stratum])
        eval_boards.extend(buckets[s][n_train_per_stratum : n_train_per_stratum + n_eval_per_stratum])

    return {
        "schema": "blc14.trm_phase2_roster.v1",
        "source_dataset": "sapientinc/sudoku-extreme-1k:test_hard.csv",
        "seed": seed,
        "start_row": start_row,
        "candidates_inspected": inspected,
        "rejected_isomorphic": rejected_iso,
        "rejected_nonunique": rejected_nonunique,
        "n_train_obs": len(train_obs),
        "n_eval": len(eval_boards),
        "eval_strata_counts": {s: n_eval_per_stratum for s in STRATA},
        "train_strata_counts": {s: n_train_per_stratum for s in STRATA},
        "full_automorphism_disjoint_verified": True,
        "exact_unique_solution_verified": True,
        "audit": audit_info,
        "train_obs_puzzle_sha256": hashlib.sha256(
            "".join(r["question"] for r in train_obs).encode("utf-8")
        ).hexdigest(),
        "eval_puzzle_sha256": hashlib.sha256(
            "".join(r["question"] for r in eval_boards).encode("utf-8")
        ).hexdigest(),
        "train_obs": train_obs,
        "eval": eval_boards,
    }


# ---------------------------------------------------------------------------
# 2. Frozen TRM Trajectory Extraction (float32, CPU-only, zero weight edits)
# ---------------------------------------------------------------------------


@torch.no_grad()
def extract_trm_trajectories(
    model: TS.PureSudokuTRM,
    boards: list[dict[str, Any]],
    *,
    n_steps: int,
    proj_steps: tuple[int, ...],
    q_orth: np.ndarray,
    head_basis: torch.Tensor,
    batch_size: int = 24,
) -> dict[str, Any]:
    """Run frozen PureSudokuTRM in float32 on CPU and collect probs + Dark Fiber z_H_perp features."""
    n = len(boards)
    qs = [b["question"] for b in boards]
    inp = TS.encode_questions(qs, "cpu")
    probs = np.zeros((n_steps, n, 81, 9), dtype=np.float32)
    orth_norms: dict[int, np.ndarray] = {s: np.zeros((n, 81), dtype=np.float32) for s in proj_steps}
    orth_projs: dict[int, np.ndarray] = {
        s: np.zeros((n, 81, q_orth.shape[1]), dtype=np.float32) for s in proj_steps
    }
    q_t = torch.from_numpy(q_orth).float()

    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        x = model.encode_inputs(inp[b0:b1])
        zh, zl = model.init_states(b1 - b0)
        for s in range(1, n_steps + 1):
            zh, zl = model.act_step(zh, zl, x)
            logits = model.digit_logits(zh)
            probs[s - 1, b0:b1] = torch.softmax(logits, dim=-1).numpy()
            if s in orth_norms:
                board_h = zh[:, model.puzzle_emb_len :, :].float()  # [B, 81, 512]
                vis = project_visible(board_h, head_basis)
                perp = board_h - vis
                orth_norms[s][b0:b1] = perp.norm(dim=-1).numpy()
                orth_projs[s][b0:b1] = (perp @ q_t).numpy()

    return {
        "probs": probs,
        "orth_norms": orth_norms,
        "orth_projs": orth_projs,
    }


# ---------------------------------------------------------------------------
# 3. Matched-Compute Projection & Scarcity Tasks (P2-A1 & P2-A2)
# ---------------------------------------------------------------------------


def _deranged_donor_order(n: int, rng: np.random.Generator) -> np.ndarray:
    """Return a guaranteed derangement perm[i] != i for all i in 0..n-1."""
    perm = np.arange(n)
    for _ in range(100):
        rng.shuffle(perm)
        if np.all(perm != np.arange(n)):
            return perm.copy()
    return np.roll(np.arange(n), 1)


def _sample_donor_empty_masks(
    donor_bc: dict[str, np.ndarray],
    donor_empty_idx: np.ndarray,
    target_n_empty: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `target_n_empty` empty-cell (legal_mask, unit_scarcity) rows from a deranged donor board."""
    idx = rng.choice(donor_empty_idx, size=target_n_empty, replace=(len(donor_empty_idx) < target_n_empty))
    return donor_bc["legal_mask"][idx], donor_bc["unit_scarcity"][idx]


def evaluate_projection_tasks(
    boards: list[dict[str, Any]],
    probs: np.ndarray,
    bcs: list[dict[str, np.ndarray]],
    *,
    steps: tuple[int, ...] = (1, 2, 4),
    seed: int = 20261224,
) -> dict[str, Any]:
    """Evaluate exact Dark Fibers sub-fiber projection P2-A1 (m1) and P2-A2 (sc * m1) at s in steps."""
    n = len(boards)
    empty_indices = [np.array([i for i, ch in enumerate(b["question"]) if ch == "."], dtype=np.int64) for b in boards]
    true_digits = [np.array([int(b["answer"][i]) - 1 for i in empty_indices[bi]], dtype=np.int64) for bi, b in enumerate(boards)]

    out: dict[str, Any] = {}
    for s in steps:
        rng1 = np.random.default_rng(seed + 1000 * s + 11)
        rng2 = np.random.default_rng(seed + 1000 * s + 29)
        don1 = _deranged_donor_order(n, rng1)
        don2 = _deranged_donor_order(n, rng2)

        per_board_m1 = {k: [] for k in ("forward_next", "forward_same", "backward_only", "joint", "shuffled_1", "shuffled_2")}
        per_board_sc = {k: [] for k in ("forward_next", "forward_same", "backward_only", "joint", "shuffled_1", "shuffled_2")}

        for bi in range(n):
            eidx = empty_indices[bi]
            y_true = true_digits[bi]
            ps = probs[s - 1, bi, eidx].astype(np.float64)     # [E, 9]
            pn = probs[s, bi, eidx].astype(np.float64)         # [E, 9] step s+1
            m1 = bcs[bi]["legal_mask"][eidx]                   # [E, 9]
            sc = bcs[bi]["unit_scarcity"][eidx]                # [E, 9]
            w_sc = m1 * (sc + 1e-6)

            m1_s1, sc_s1 = _sample_donor_empty_masks(bcs[int(don1[bi])], empty_indices[int(don1[bi])], len(eidx), rng1)
            m1_s2, sc_s2 = _sample_donor_empty_masks(bcs[int(don2[bi])], empty_indices[int(don2[bi])], len(eidx), rng2)
            w_sc_s1 = m1_s1 * (sc_s1 + 1e-6)
            w_sc_s2 = m1_s2 * (sc_s2 + 1e-6)

            # Tie-breaking jitter? NO: exact deterministic argmax on uniform legal mask is 1st legal digit,
            # which equals expected accuracy of uniform random draw over legal digits (1 / legal_count).
            # Use exact expected accuracy of uniform_legal for backward_only(m1) so it is permutation-invariant
            # and zero-variance across digit relabelings!
            lc = np.maximum(m1.sum(axis=1), 1.0)
            bwd_m1_exact = float(np.mean(m1[np.arange(len(eidx)), y_true] / lc))

            # For backward_only(sc*m1), also use exact expected accuracy over tied max-scarcity legal digits!
            max_sc = w_sc.max(axis=1, keepdims=True)
            is_top_sc = (w_sc >= max_sc - 1e-12) & (m1 > 0.5)
            bwd_sc_exact = float(np.mean(is_top_sc[np.arange(len(eidx)), y_true] / np.maximum(is_top_sc.sum(axis=1), 1.0)))

            def _proj_acc(p: np.ndarray, mask_w: np.ndarray) -> float:
                prod = p * mask_w
                # Fallback to mask_w if prod is zero (all prob mass outside mask)
                row_sum = prod.sum(axis=1, keepdims=True)
                eff = np.where(row_sum > 1e-15, prod, mask_w)
                pred = np.argmax(eff, axis=1)
                return float(np.mean(pred == y_true))

            acc_fn = float(np.mean(np.argmax(pn, axis=1) == y_true))
            acc_fs = float(np.mean(np.argmax(ps, axis=1) == y_true))

            per_board_m1["forward_next"].append(acc_fn)
            per_board_m1["forward_same"].append(acc_fs)
            per_board_m1["backward_only"].append(bwd_m1_exact)
            per_board_m1["joint"].append(_proj_acc(ps, m1))
            per_board_m1["shuffled_1"].append(_proj_acc(ps, m1_s1))
            per_board_m1["shuffled_2"].append(_proj_acc(ps, m1_s2))

            per_board_sc["forward_next"].append(acc_fn)
            per_board_sc["forward_same"].append(acc_fs)
            per_board_sc["backward_only"].append(bwd_sc_exact)
            per_board_sc["joint"].append(_proj_acc(ps, w_sc))
            per_board_sc["shuffled_1"].append(_proj_acc(ps, w_sc_s1))
            per_board_sc["shuffled_2"].append(_proj_acc(ps, w_sc_s2))

        out[f"proj_m1_s{s}"] = per_board_m1
        out[f"proj_sc_s{s}"] = per_board_sc

    return out


# ---------------------------------------------------------------------------
# 4. Matched-Capacity D=16 Cell Error Verification (P2-B)
# ---------------------------------------------------------------------------


def _build_verify_features_for_board(
    board: dict[str, Any],
    p_s: np.ndarray,
    p_next: np.ndarray,
    orth_norm_s: np.ndarray,
    orth_proj_s: np.ndarray,
    orth_norm_next: np.ndarray,
    orth_proj_next: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build exact D=16 matched-capacity feature matrices for empty cells of one board (ZERO gold leakage)."""
    puzzle = tuple(0 if ch == "." else int(ch) for ch in board["question"])
    empty_idx = np.array([i for i, v in enumerate(puzzle) if v == 0], dtype=np.int64)
    y_true = np.array([int(board["answer"][i]) - 1 for i in empty_idx], dtype=np.int64)

    pred_s_all = np.argmax(p_s, axis=1) + 1       # 1..9 for all 81 cells
    pred_next_all = np.argmax(p_next, axis=1) + 1
    pred_s_e = pred_s_all[empty_idx] - 1          # 0..8 on empty cells
    y_err = (pred_s_e != y_true).astype(np.int64) # 1 = TRM step-s prediction is WRONG

    # Exact backward consistency features (16 dims, zero gold leakage)
    bwd16_all = sudoku9_consistency_features(puzzle, pred_s_all)
    bwd16 = bwd16_all[empty_idx]                  # [E, 16]
    peer_legal = bwd16[:, 0] > 0.5                # given-peer legal indicator

    def _prob_stats(p: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sp = np.sort(p, axis=1)
        top1 = sp[:, -1]
        top2 = sp[:, -2]
        margin = top1 - top2
        ent = -np.sum(p * np.log(np.clip(p, 1e-12, 1.0)), axis=1) / math.log(9.0)
        return top1, top2, margin, ent

    ps_e = p_s[empty_idx].astype(np.float64)
    pn_e = p_next[empty_idx].astype(np.float64)
    t1_s, t2_s, mg_s, en_s = _prob_stats(ps_e)
    t1_n, t2_n, mg_n, en_n = _prob_stats(pn_e)
    p_next_at_pred_s = pn_e[np.arange(len(empty_idx)), pred_s_e]
    delta_t1 = np.abs(t1_n - t1_s)
    flipped = (pred_next_all[empty_idx] != pred_s_all[empty_idx]).astype(np.float64)

    on_s = orth_norm_s[empty_idx].astype(np.float64)
    op_s = orth_proj_s[empty_idx].astype(np.float64)   # [E, 4]
    on_n = orth_norm_next[empty_idx].astype(np.float64)
    op_n = orth_proj_next[empty_idx].astype(np.float64)
    d_on = np.abs(on_n - on_s)

    # Forward-only (D=16, compute s+1): uses step s+1 TRM logits + z_H_perp Dark Fiber state
    fwd16 = np.column_stack(
        [
            t1_n, t2_n, mg_n, en_n,
            t1_s, mg_s, en_s, p_next_at_pred_s,
            delta_t1, flipped, on_n, d_on,
            op_n[:, 0], op_n[:, 1], op_n[:, 2], op_n[:, 3],
        ]
    )

    # Step-s forward half (8 dims, strictly step s only - never peeks at s+1!)
    fwd8_s = np.column_stack([t1_s, t2_s, mg_s, en_s, on_s, op_s[:, 0], op_s[:, 1], op_s[:, 2]])
    # Step-s backward half (8 dims: g_leg, g_conf, p_conf, t_conf, mean_udups, c_norm, ch_sc, is_max_sc)
    bwd8_s = bwd16[:, :8].copy()

    assert fwd16.shape[1] == 16 and bwd16.shape[1] == 16
    assert fwd8_s.shape[1] == 8 and bwd8_s.shape[1] == 8
    return {
        "fwd16": fwd16,
        "bwd16": bwd16,
        "fwd8_s": fwd8_s,
        "bwd8_s": bwd8_s,
        "y_err": y_err,
        "peer_legal": peer_legal,
    }


def _fit_l2_logistic_board_cv(
    x_tr_list: list[np.ndarray],
    y_tr_list: list[np.ndarray],
    l2_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
    """Fit exact matched-dim D=16 L2 logistic observer with board-disjoint 36/12 CV on train_obs."""
    n_tr = len(x_tr_list)
    # Stratified 3/4 fit, 1/4 val across train_obs (12 fit + 4 val per stratum)
    val_idx = {i for i in range(n_tr) if (i % 4 == 3)}
    fit_idx = [i for i in range(n_tr) if i not in val_idx]
    val_list = sorted(val_idx)

    x_fit = np.vstack([x_tr_list[i] for i in fit_idx])
    y_fit = np.concatenate([y_tr_list[i] for i in fit_idx]).astype(np.float64)
    x_val = np.vstack([x_tr_list[i] for i in val_list])
    y_val = np.concatenate([y_tr_list[i] for i in val_list]).astype(np.float64)

    mu = x_fit.mean(axis=0)
    sd = np.maximum(x_fit.std(axis=0), 1e-6)
    xf_s = (x_fit - mu) / sd
    xv_s = (x_val - mu) / sd

    def _newton_fit(xs: np.ndarray, ys: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
        n_obs, d = xs.shape
        x_aug = np.hstack([xs, np.ones((n_obs, 1), dtype=np.float64)])
        w = np.zeros(d + 1, dtype=np.float64)
        reg = np.eye(d + 1, dtype=np.float64) * lam
        reg[d, d] = 1e-6  # minimal intercept ridge
        for _ in range(25):
            z = np.clip(x_aug @ w, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-z))
            g = (x_aug.T @ (p - ys)) / n_obs + reg @ w
            wt = np.maximum(p * (1.0 - p), 1e-6)
            h = (x_aug.T * wt) @ x_aug / n_obs + reg
            step = np.linalg.solve(h, g)
            w -= step
            if float(np.max(np.abs(step))) < 1e-7:
                break
        return w[:-1], float(w[-1])

    best_lam = l2_grid[0]
    best_brier = float("inf")
    for lam in l2_grid:
        w, b = _newton_fit(xf_s, y_fit, lam)
        pv = 1.0 / (1.0 + np.exp(-np.clip(xv_s @ w + b, -30.0, 30.0)))
        brier = float(np.mean((pv - y_val) ** 2))
        if brier < best_brier:
            best_brier = brier
            best_lam = lam

    # Refit on all 48 train_obs boards using selected best_lam
    x_all = np.vstack(x_tr_list)
    y_all = np.concatenate(y_tr_list).astype(np.float64)
    mu_all = x_all.mean(axis=0)
    sd_all = np.maximum(x_all.std(axis=0), 1e-6)
    xa_s = (x_all - mu_all) / sd_all
    w_fin, b_fin = _newton_fit(xa_s, y_all, best_lam)
    return w_fin, b_fin, mu_all, sd_all, best_lam


def evaluate_verification_task(
    train_boards: list[dict[str, Any]],
    eval_boards: list[dict[str, Any]],
    tr_traj: dict[str, Any],
    ev_traj: dict[str, Any],
    *,
    step: int,
    seed: int = 20261224,
) -> dict[str, Any]:
    """Fit matched D=16 error verifiers on train_obs (48 boards) and evaluate on eval (72 boards)."""
    tr_feats = [
        _build_verify_features_for_board(
            train_boards[i],
            tr_traj["probs"][step - 1, i],
            tr_traj["probs"][step, i],
            tr_traj["orth_norms"][step][i],
            tr_traj["orth_projs"][step][i],
            tr_traj["orth_norms"][step + 1][i],
            tr_traj["orth_projs"][step + 1][i],
        )
        for i in range(len(train_boards))
    ]
    ev_feats = [
        _build_verify_features_for_board(
            eval_boards[i],
            ev_traj["probs"][step - 1, i],
            ev_traj["probs"][step, i],
            ev_traj["orth_norms"][step][i],
            ev_traj["orth_projs"][step][i],
            ev_traj["orth_norms"][step + 1][i],
            ev_traj["orth_projs"][step + 1][i],
        )
        for i in range(len(eval_boards))
    ]

    def _make_shuffled_x(feats_list: list[dict[str, np.ndarray]], rng_seed: int) -> list[np.ndarray]:
        rng = np.random.default_rng(rng_seed)
        don = _deranged_donor_order(len(feats_list), rng)
        xs = []
        for i, f in enumerate(feats_list):
            donor_bwd = feats_list[int(don[i])]["bwd8_s"]
            m = f["fwd8_s"].shape[0]
            pick = rng.choice(donor_bwd.shape[0], size=m, replace=(donor_bwd.shape[0] < m))
            xs.append(np.hstack([f["fwd8_s"], donor_bwd[pick]]))
        return xs

    arms_tr = {
        "forward_only": [f["fwd16"] for f in tr_feats],
        "backward_only": [f["bwd16"] for f in tr_feats],
        "joint": [np.hstack([f["fwd8_s"], f["bwd8_s"]]) for f in tr_feats],
        "shuffled_1": _make_shuffled_x(tr_feats, seed + step * 101 + 1),
        "shuffled_2": _make_shuffled_x(tr_feats, seed + step * 101 + 2),
    }
    arms_ev = {
        "forward_only": [f["fwd16"] for f in ev_feats],
        "backward_only": [f["bwd16"] for f in ev_feats],
        "joint": [np.hstack([f["fwd8_s"], f["bwd8_s"]]) for f in ev_feats],
        "shuffled_1": _make_shuffled_x(ev_feats, seed + step * 202 + 1),
        "shuffled_2": _make_shuffled_x(ev_feats, seed + step * 202 + 2),
    }

    y_tr_list = [f["y_err"] for f in tr_feats]
    y_ev_list = [f["y_err"] for f in ev_feats]
    pl_ev_list = [f["peer_legal"] for f in ev_feats]

    one_minus_brier_all: dict[str, list[float]] = {a: [] for a in arms_ev}
    one_minus_brier_pl: dict[str, list[float]] = {a: [] for a in arms_ev}
    acc_all: dict[str, list[float]] = {a: [] for a in arms_ev}
    pooled_auc_all: dict[str, float] = {}
    pooled_auc_pl: dict[str, float] = {}
    per_board_auc_nondeg: dict[str, list[float]] = {a: [] for a in arms_ev}
    nondeg_mask = [int(y.sum()) > 0 and int(y.sum()) < len(y) for y in y_ev_list]
    chosen_lam: dict[str, float] = {}
    arm_dims: dict[str, int] = {}

    for arm in arms_ev:
        assert all(x.shape[1] == 16 for x in arms_tr[arm]) and all(x.shape[1] == 16 for x in arms_ev[arm])
        arm_dims[arm] = 16
        w, b, mu, sd, lam = _fit_l2_logistic_board_cv(arms_tr[arm], y_tr_list)
        chosen_lam[arm] = lam
        all_y, all_p = [], []
        pl_y, pl_p = [], []
        for i in range(len(ev_feats)):
            xs = (arms_ev[arm][i] - mu) / sd
            p_err = 1.0 / (1.0 + np.exp(-np.clip(xs @ w + b, -30.0, 30.0)))
            yi = y_ev_list[i]
            pli = pl_ev_list[i]
            one_minus_brier_all[arm].append(float(1.0 - np.mean((p_err - yi) ** 2)))
            acc_all[arm].append(float(np.mean((p_err >= 0.5).astype(np.int64) == yi)))
            if bool(np.any(pli)):
                one_minus_brier_pl[arm].append(float(1.0 - np.mean((p_err[pli] - yi[pli]) ** 2)))
                pl_y.append(yi[pli])
                pl_p.append(p_err[pli])
            else:
                one_minus_brier_pl[arm].append(1.0)
            if nondeg_mask[i]:
                per_board_auc_nondeg[arm].append(binary_auroc(yi, p_err))
            all_y.append(yi)
            all_p.append(p_err)
        pooled_auc_all[arm] = binary_auroc(np.concatenate(all_y), np.concatenate(all_p))
        pooled_auc_pl[arm] = binary_auroc(np.concatenate(pl_y), np.concatenate(pl_p)) if pl_y else 0.5

    return {
        "step": step,
        "observer_dim_parity": arm_dims,
        "param_count_per_arm": {a: 17 for a in arms_ev},
        "selected_l2_lambda": chosen_lam,
        "n_nondegenerate_auc_boards": int(sum(nondeg_mask)),
        "nondegenerate_board_indices": [i for i, ok in enumerate(nondeg_mask) if ok],
        "one_minus_brier_all": one_minus_brier_all,
        "one_minus_brier_pl": one_minus_brier_pl,
        "acc_all": acc_all,
        "per_board_auc_nondeg": per_board_auc_nondeg,
        "pooled_auc_all": pooled_auc_all,
        "pooled_auc_pl": pooled_auc_pl,
    }


# ---------------------------------------------------------------------------
# 5. Symbolic Consistency vs Neural Competence & Dark Fiber Decomposition (P2-C)
# ---------------------------------------------------------------------------


def analyze_symbolic_vs_neural(
    boards: list[dict[str, Any]],
    probs: np.ndarray,
    bcs: list[dict[str, np.ndarray]],
    steps: tuple[int, ...] = (1, 2, 4, 8, 16),
) -> dict[str, Any]:
    """Quantify neural competence, symbolic peer consistency, and false-consistency gap Delta_FC."""
    strata_groups: dict[str, list[int]] = {"all": list(range(len(boards)))}
    for st in STRATA:
        strata_groups[st] = [i for i, b in enumerate(boards) if b["stratum"] == st]

    summary: dict[str, Any] = {}
    for s in steps:
        per_step: dict[str, Any] = {}
        for gname, idxs in strata_groups.items():
            comp_list, exact_list, gcons_list, bcons_list = [], [], [], []
            fc_g_list, fc_b_list, err_in_m1_list = [], [], []
            for bi in idxs:
                b = boards[bi]
                puzzle = tuple(0 if ch == "." else int(ch) for ch in b["question"])
                eidx = np.array([i for i, v in enumerate(puzzle) if v == 0], dtype=np.int64)
                y_true = np.array([int(b["answer"][i]) - 1 for i in eidx], dtype=np.int64)
                pred_all = np.argmax(probs[s - 1, bi], axis=1) + 1  # 1..9
                pred_e = pred_all[eidx] - 1                         # 0..8

                correct = (pred_e == y_true)
                comp = float(np.mean(correct))
                exact = float(np.all(correct))

                # 1-hop given-peer consistency
                m1 = bcs[bi]["legal_mask"][eidx]
                g_ok = m1[np.arange(len(eidx)), pred_e] > 0.5
                g_cons = float(np.mean(g_ok))

                # Full proposed-board local peer consistency (zero peer duplicates on proposed board)
                proposed = [puzzle[i] if puzzle[i] != 0 else int(pred_all[i]) for i in range(81)]
                b_ok = np.array(
                    [all(proposed[p] != proposed[i] for p in SP.PEERS[i]) for i in eidx],
                    dtype=bool,
                )
                b_cons = float(np.mean(b_ok))

                comp_list.append(comp)
                exact_list.append(exact)
                gcons_list.append(g_cons)
                bcons_list.append(b_cons)
                fc_g_list.append(float(np.mean(g_ok & (~correct))))
                fc_b_list.append(float(np.mean(b_ok & (~correct))))
                n_err = int(np.sum(~correct))
                if n_err > 0:
                    err_in_m1_list.append(float(np.sum(g_ok & (~correct)) / n_err))

            per_step[gname] = {
                "n_boards": len(idxs),
                "neural_competence_empty": float(np.mean(comp_list)),
                "exact_board_solve_rate": float(np.mean(exact_list)),
                "given_peer_consistency_rate": float(np.mean(gcons_list)),
                "board_peer_consistency_rate": float(np.mean(bcons_list)),
                "false_consistency_gap_given": float(np.mean(fc_g_list)),
                "false_consistency_gap_board": float(np.mean(fc_b_list)),
                "error_inside_m1_fraction_mean_over_imperfect_boards": (
                    float(np.mean(err_in_m1_list)) if err_in_m1_list else 0.0
                ),
                "n_imperfect_boards": len(err_in_m1_list),
            }
        summary[f"step_{s}"] = per_step
    return summary


# ---------------------------------------------------------------------------
# 6. Statistical & EvalMath Summarization Helper
# ---------------------------------------------------------------------------


def summarize_task_with_evalmath(
    *,
    task_id: str,
    model_tag: str,
    metric: str,
    boards: list[dict[str, Any]],
    per_board_arms: dict[str, list[float]],
    primary_fwd_key: str,
    out_evalmath_dir: Path,
    scientific_min_effect: str,
    target_effect: str,
    seed: int,
) -> dict[str, Any]:
    """Compute paired contrasts, Holm p-values, per-stratum means, and EvalMath strict receipts."""
    n = len(boards)
    unit_ids = [b["board_id"] for b in boards]
    jnt = per_board_arms["joint"]
    fwd = per_board_arms[primary_fwd_key]
    bwd = per_board_arms["backward_only"]
    s1 = per_board_arms["shuffled_1"]
    s2 = per_board_arms["shuffled_2"]
    shuf_mean = [0.5 * (a + b) for a, b in zip(s1, s2)]

    c_fwd = summarize_paired_contrast(f"joint_minus_{primary_fwd_key}", jnt, fwd, seed=seed + 1)
    c_bwd = summarize_paired_contrast("joint_minus_backward_only", jnt, bwd, seed=seed + 2)
    c_shuf = summarize_paired_contrast("joint_minus_shuffled_mean", jnt, shuf_mean, seed=seed + 3)

    contrasts = {
        f"joint_minus_{primary_fwd_key}": c_fwd,
        "joint_minus_backward_only": c_bwd,
        "joint_minus_shuffled_mean": c_shuf,
    }
    holm_list = holm_bonferroni([c_fwd["two_sided_sign_p"], c_bwd["two_sided_sign_p"], c_shuf["two_sided_sign_p"]])
    c_fwd["holm_p"], c_bwd["holm_p"], c_shuf["holm_p"] = holm_list

    if "forward_same" in per_board_arms and primary_fwd_key != "forward_same":
        c_same = summarize_paired_contrast("joint_minus_forward_same", jnt, per_board_arms["forward_same"], seed=seed + 4)
        contrasts["joint_minus_forward_same"] = c_same

    three_way = bool(
        c_fwd["mean_diff"] > 0.0
        and c_bwd["mean_diff"] > 0.0
        and c_shuf["mean_diff"] > 0.0
        and c_fwd["holm_p"] < 0.01
        and c_bwd["holm_p"] < 0.01
        and c_shuf["holm_p"] < 0.01
    )

    # Calibrated EvalMath sham: zero-centered sham-to-sham variation (shuf_1 - shuf_2)
    # plus conservative raw sham (shuf_k - fwd) reported alongside for full transparency.
    shams_cal = [[a - b] for a, b in zip(s1, s2)]
    shams_raw = [[a - f, b - f] for a, b, f in zip(s1, s2, fwd)]

    indep_unit = f"automorphism-disjoint 9x9 Sudoku puzzle root under frozen {model_tag} TRM"
    em_fwd_cal = run_evalmath_preflight(
        experiment_id=f"BLC14-P2-{model_tag}-{task_id}-vs-fwd-cal",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(jnt, fwd)],
        sham_pairs=shams_cal,
        scientific_min_effect=scientific_min_effect,
        target_effect=target_effect,
        confirm_units_planned=n,
        out_dir=out_evalmath_dir,
        slug=f"{model_tag}_{task_id}_vs_fwd_cal",
    )
    em_fwd_raw = run_evalmath_preflight(
        experiment_id=f"BLC14-P2-{model_tag}-{task_id}-vs-fwd-raw",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(jnt, fwd)],
        sham_pairs=shams_raw,
        scientific_min_effect=scientific_min_effect,
        target_effect=target_effect,
        confirm_units_planned=n,
        out_dir=out_evalmath_dir,
        slug=f"{model_tag}_{task_id}_vs_fwd_raw",
    )
    em_shuf_cal = run_evalmath_preflight(
        experiment_id=f"BLC14-P2-{model_tag}-{task_id}-vs-shuf-cal",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(jnt, shuf_mean)],
        sham_pairs=shams_cal,
        scientific_min_effect=scientific_min_effect,
        target_effect=target_effect,
        confirm_units_planned=n,
        out_dir=out_evalmath_dir,
        slug=f"{model_tag}_{task_id}_vs_shuf_cal",
    )

    # Per-stratum means & paired diffs
    by_stratum: dict[str, Any] = {}
    for st in STRATA:
        idxs = [i for i, b in enumerate(boards) if b["stratum"] == st]
        st_arms = {a: float(np.mean([per_board_arms[a][i] for i in idxs])) for a in per_board_arms}
        st_arms["shuffled_mean"] = float(np.mean([shuf_mean[i] for i in idxs]))
        st_entry = {
            "n_boards": len(idxs),
            "arm_means": st_arms,
            f"mean_joint_minus_{primary_fwd_key}": float(np.mean([jnt[i] - fwd[i] for i in idxs])),
            "mean_joint_minus_backward_only": float(np.mean([jnt[i] - bwd[i] for i in idxs])),
            "mean_joint_minus_shuffled_mean": float(np.mean([jnt[i] - shuf_mean[i] for i in idxs])),
        }
        if "forward_same" in per_board_arms:
            st_entry["mean_joint_minus_forward_same"] = float(
                np.mean([jnt[i] - per_board_arms["forward_same"][i] for i in idxs])
            )
        by_stratum[st] = st_entry

    return {
        "metric": metric,
        "n_boards": n,
        "arm_means": {
            a: {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}
            for a, vals in per_board_arms.items()
        },
        "shuffled_mean": {
            "mean": float(np.mean(shuf_mean)),
            "std": float(np.std(shuf_mean, ddof=1)),
        },
        "contrasts": contrasts,
        "three_way_synergy_matched_compute": three_way,
        "evalmath_vs_fwd_sham12": em_fwd_cal,
        "evalmath_vs_fwd_raw_sham": em_fwd_raw,
        "evalmath_vs_shuf_sham12": em_shuf_cal,
        "by_stratum": by_stratum,
    }


# ---------------------------------------------------------------------------
# 7. Main Pilot Driver
# ---------------------------------------------------------------------------


def run_pilot(
    *,
    models: tuple[str, ...] = ("gaoxin492", "yagizdevre"),
    n_train_per_stratum: int = 16,
    n_eval_per_stratum: int = 24,
    start_row: int = 12000,
    seed: int = 20261224,
    out_dir: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir = out_dir or (THIS_DIR / "receipts" / "trm_phase2_pilot")
    evalmath_dir = out_dir / "evalmath"
    out_dir.mkdir(parents=True, exist_ok=True)
    evalmath_dir.mkdir(parents=True, exist_ok=True)

    print(f"[BLC-14 Phase 2 TRM Pilot] Building automorphism-disjoint roster (start_row={start_row})...", flush=True)
    roster = build_disjoint_trm_roster(
        n_train_per_stratum=n_train_per_stratum,
        n_eval_per_stratum=n_eval_per_stratum,
        start_row=start_row,
        seed=seed,
    )
    train_boards = roster["train_obs"]
    eval_boards = roster["eval"]
    print(
        f"  Roster ready: train_obs={len(train_boards)}, eval={len(eval_boards)}, "
        f"inspected={roster['candidates_inspected']}, rej_iso={roster['rejected_isomorphic']}",
        flush=True,
    )

    # Precompute verified 1-hop backward constraints (ZERO gold leakage) for eval boards
    eval_bcs = [
        sudoku9_local_backward_constraints(tuple(0 if ch == "." else int(ch) for ch in b["question"]))
        for b in eval_boards
    ]

    model_results: dict[str, Any] = {}
    per_board_dump: dict[str, Any] = {}

    for mi, tag in enumerate(models):
        tm = time.perf_counter()
        print(f"[BLC-14 Phase 2] Loading frozen TRM checkpoint `{tag}` (float32, CPU)...", flush=True)
        model, ckpt_sha = TS.load_trm_checkpoint(tag, device="cpu", dtype=torch.float32)
        freeze_model(model)
        sd_before = state_dict_sha256(model)
        assert all(not p.requires_grad for p in model.parameters())

        head_basis = row_basis(model.lm_head.weight)  # [512, 11]
        q_orth = fixed_ortho_projection(model.hidden_size, 4, seed=seed + 777 + mi)

        print(f"  Running frozen forward trajectories: train_obs={len(train_boards)}x5, eval={len(eval_boards)}x16...", flush=True)
        tr_traj = extract_trm_trajectories(
            model,
            train_boards,
            n_steps=5,
            proj_steps=(2, 3, 4, 5),
            q_orth=q_orth,
            head_basis=head_basis,
            batch_size=24,
        )
        ev_traj = extract_trm_trajectories(
            model,
            eval_boards,
            n_steps=16,
            proj_steps=(2, 3, 4, 5),
            q_orth=q_orth,
            head_basis=head_basis,
            batch_size=24,
        )
        sd_after = state_dict_sha256(model)
        assert sd_before == sd_after, f"Frozen model weights mutated for {tag}!"

        # P2-A1 & P2-A2: sub-fiber projection m1 and unit scarcity sc*m1 at s in {1, 2, 4}
        proj_raw = evaluate_projection_tasks(eval_boards, ev_traj["probs"], eval_bcs, steps=(1, 2, 4), seed=seed + 100 * mi)
        proj_summaries: dict[str, Any] = {}
        for tid, arms in proj_raw.items():
            tid_off = int(hashlib.sha256(tid.encode("utf-8")).hexdigest()[:8], 16) % 997
            proj_summaries[tid] = summarize_task_with_evalmath(
                task_id=tid,
                model_tag=tag,
                metric="empty_cell_accuracy",
                boards=eval_boards,
                per_board_arms=arms,
                primary_fwd_key="forward_next",
                out_evalmath_dir=evalmath_dir,
                scientific_min_effect="0.05",
                target_effect="0.10",
                seed=seed + 1000 * mi + tid_off,
            )

        # P2-B: Matched-dim D=16 cell error verification at s=2 and s=4
        verify_summaries: dict[str, Any] = {}
        verify_raw_dump: dict[str, Any] = {}
        for vs in (2, 4):
            vres = evaluate_verification_task(
                train_boards, eval_boards, tr_traj, ev_traj, step=vs, seed=seed + 300 * mi + vs
            )
            verify_raw_dump[f"verify_s{vs}"] = {
                "one_minus_brier_all": vres["one_minus_brier_all"],
                "one_minus_brier_pl": vres["one_minus_brier_pl"],
                "acc_all": vres["acc_all"],
                "per_board_auc_nondeg": vres["per_board_auc_nondeg"],
                "nondegenerate_board_indices": vres["nondegenerate_board_indices"],
            }
            sum_brier_all = summarize_task_with_evalmath(
                task_id=f"verify_s{vs}_1mBrier_all",
                model_tag=tag,
                metric="one_minus_brier",
                boards=eval_boards,
                per_board_arms=vres["one_minus_brier_all"],
                primary_fwd_key="forward_only",
                out_evalmath_dir=evalmath_dir,
                scientific_min_effect="0.03",
                target_effect="0.06",
                seed=seed + 2000 * mi + vs * 10 + 1,
            )
            sum_brier_pl = summarize_task_with_evalmath(
                task_id=f"verify_s{vs}_1mBrier_pl",
                model_tag=tag,
                metric="one_minus_brier_peer_legal",
                boards=eval_boards,
                per_board_arms=vres["one_minus_brier_pl"],
                primary_fwd_key="forward_only",
                out_evalmath_dir=evalmath_dir,
                scientific_min_effect="0.03",
                target_effect="0.06",
                seed=seed + 2000 * mi + vs * 10 + 2,
            )
            # Also paired AUROC over non-degenerate boards
            nd_auc = vres["per_board_auc_nondeg"]
            nd_shuf = [0.5 * (a + b) for a, b in zip(nd_auc["shuffled_1"], nd_auc["shuffled_2"])]
            auc_nondeg_contrasts = {
                "n_nondegenerate_boards": vres["n_nondegenerate_auc_boards"],
                "arm_means": {a: float(np.mean(v)) if v else 0.5 for a, v in nd_auc.items()},
                "joint_minus_forward_only": summarize_paired_contrast("auc_jnt_vs_fwd", nd_auc["joint"], nd_auc["forward_only"], seed=seed + vs)
                if nd_auc["joint"] else None,
                "joint_minus_backward_only": summarize_paired_contrast("auc_jnt_vs_bwd", nd_auc["joint"], nd_auc["backward_only"], seed=seed + vs + 1)
                if nd_auc["joint"] else None,
                "joint_minus_shuffled_mean": summarize_paired_contrast("auc_jnt_vs_shuf", nd_auc["joint"], nd_shuf, seed=seed + vs + 2)
                if nd_auc["joint"] else None,
            }
            verify_summaries[f"verify_s{vs}"] = {
                "step": vs,
                "observer_dim_parity": vres["observer_dim_parity"],
                "param_count_per_arm": vres["param_count_per_arm"],
                "selected_l2_lambda": vres["selected_l2_lambda"],
                "pooled_auc_all": vres["pooled_auc_all"],
                "pooled_auc_pl": vres["pooled_auc_pl"],
                "per_board_auc_nondeg": auc_nondeg_contrasts,
                "one_minus_brier_all": sum_brier_all,
                "one_minus_brier_pl": sum_brier_pl,
            }

        # P2-C: Symbolic consistency vs neural competence across steps 1, 2, 4, 8, 16
        sym_vs_neural = analyze_symbolic_vs_neural(eval_boards, ev_traj["probs"], eval_bcs, steps=(1, 2, 4, 8, 16))

        elapsed_m = round(time.perf_counter() - tm, 2)
        print(f"  Completed `{tag}` in {elapsed_m:.1f}s (weights SHA-256 unchanged: {sd_before[:12]}...)", flush=True)

        model_results[tag] = {
            "checkpoint": {
                "repo_id": TS.TRM_CHECKPOINTS[tag]["repo_id"],
                "filename": TS.TRM_CHECKPOINTS[tag]["filename"],
                "file_sha256": ckpt_sha,
                "state_dict_sha256_before": sd_before,
                "state_dict_sha256_after": sd_after,
                "weights_strictly_frozen": bool(sd_before == sd_after),
                "param_count": int(sum(p.numel() for p in model.parameters())),
                "head_rank": int(head_basis.shape[1]),
                "dark_fiber_dim": int(model.hidden_size - head_basis.shape[1]),
                "dtype": "float32",
                "device": "cpu",
            },
            "elapsed_seconds": elapsed_m,
            "projection_tasks": proj_summaries,
            "verification_tasks": verify_summaries,
            "symbolic_vs_neural_decomposition": sym_vs_neural,
        }
        per_board_dump[tag] = {
            "projection_tasks": proj_raw,
            "verification_tasks": verify_raw_dump,
        }

    # Save compact, zero-local-path roster & summary receipts
    roster_public = {k: v for k, v in roster.items() if k not in ("train_obs", "eval")}
    roster_public["train_obs_records"] = [
        {k: b[k] for k in ("board_id", "origin", "stratum", "prop_solved", "prop_rounds", "n_clues", "question_sha256")}
        for b in train_boards
    ]
    roster_public["eval_records"] = [
        {k: b[k] for k in ("board_id", "origin", "stratum", "prop_solved", "prop_rounds", "n_clues", "question_sha256")}
        for b in eval_boards
    ]
    (out_dir / "trm_phase2_roster.json").write_text(
        json.dumps(roster_public, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "trm_phase2_per_board.json").write_text(
        json.dumps(
            {
                "schema": "blc14.trm_phase2_per_board.v1",
                "eval_board_ids": [b["board_id"] for b in eval_boards],
                "eval_strata": [b["stratum"] for b in eval_boards],
                "models": per_board_dump,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    summary = {
        "schema": "blc14.trm_phase2_pilot.v1",
        "qualification_context": {
            "phase1_primary_qualified": False,
            "phase1b_diagnostic_sudoku_qualified": True,
            "phase1b_diagnostic_logic_qualified": False,
            "basil_bf16_logic_pilot_status": "DISQUALIFIED_HELD",
            "trm_sudoku_pilot_status": "CONDITIONAL_SUDOKU_LANE_ONLY",
            "confirmation_authorized": False,
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "gpu_vram_mib": 0,
            "dtype": "float32",
        },
        "roster_summary": {
            "source_dataset": roster["source_dataset"],
            "start_row": roster["start_row"],
            "seed": roster["seed"],
            "n_train_obs": roster["n_train_obs"],
            "n_eval": roster["n_eval"],
            "eval_strata_counts": roster["eval_strata_counts"],
            "train_obs_puzzle_sha256": roster["train_obs_puzzle_sha256"],
            "eval_puzzle_sha256": roster["eval_puzzle_sha256"],
            "full_automorphism_disjoint_verified": True,
            "exact_unique_solution_verified": True,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "models": model_results,
    }
    (out_dir / "trm_phase2_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[BLC-14 Phase 2 TRM Pilot] Done in {summary['elapsed_seconds']:.1f}s -> {out_dir / 'trm_phase2_summary.json'}", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="BLC-14 Phase 2 Frozen 7M TRM Sudoku Pilot (CPU-only)")
    ap.add_argument("--models", nargs="+", default=["gaoxin492", "yagizdevre"])
    ap.add_argument("--n-train-per-stratum", type=int, default=16)
    ap.add_argument("--n-eval-per-stratum", type=int, default=24)
    ap.add_argument("--start-row", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    run_pilot(
        models=tuple(args.models),
        n_train_per_stratum=args.n_train_per_stratum,
        n_eval_per_stratum=args.n_eval_per_stratum,
        start_row=args.start_row,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
