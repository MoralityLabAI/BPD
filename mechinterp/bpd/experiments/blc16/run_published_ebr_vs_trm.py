#!/usr/bin/env python3
"""BLC-16 Published Frozen Model Audit: EBR (sudoku.pth + gc10.pth) vs. TRM (gaoxin492 + yagizdevre)
vs. BLC-15 Diagnostic & Exact Symbolic Verifier on CPU (float32, 0 MiB GPU VRAM, 0 weight edits).

Evaluates:
  Part A — Benign 9x9 Sudoku (`start_row = 17000`, strictly full-automorphism-disjoint from
           train.csv, test_sudoku_bench.csv, benchmark_bundle.json, BLC-14, and BLC-15):
           48 dev boards (for fitting frozen diagnostic probes only) + 72 unseen eval boards
           (24 WB-Prop + 24 WB-Stall_partial + 24 S4_stalled; N = 72 >= 59 independent roots).
    * Published EBR `wxingxu/ebr:sudoku-extreme/sudoku.pth` (1.78M params, 2 samples x 6 segs)
    * Published TRM `gaoxin492` & `yagizdevre` (6.83M params, 6 ACT steps)
    * Exact symbolic verifiers: G_prop fixed-point, MRV cap-500, MRV unbounded, and exact checker
    * Diagnostic complementarity (dev -> eval, zero refitting on eval roots!) with
      shuffled_energy and matched_random controls + frozen EvalMath preflight
    * Low-energy wrong attractor forensic log + full MAM-02 3D frontier (cold & amortized costs)
  Part B — Benign 10-Vertex Graph Coloring (`N = 64 >= 59` fresh hard 3-colorable graphs):
    * Published EBR `wxingxu/ebr:graph-coloring/gc10.pth` (7.09M params, 3 segs) vs. exact solver
      & BLC-15 edge-conflict verifier on MAM-02 3D frontier.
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

os.environ["EBR_FUSED_ATTN_IMPL"] = "reference"

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
EBR_REF_DIR = REPO_ROOT.parent / "ebr-ref-5036bda8"
for p in (str(REPO_ROOT), str(EBR_REF_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from huggingface_hub import hf_hub_download  # noqa: E402
from dataset.common import PuzzleDatasetMetadata  # noqa: E402
from evaluators.common import eval_config, load_checkpoint, load_model, measure  # noqa: E402

from mechinterp.bpd.experiments.blc14.cpu_fixtures import freeze_model, state_dict_sha256  # noqa: E402
_ORIG_THREADS = torch.get_num_threads()
from mechinterp.bpd.experiments.blc15.compute_accounting import budgeted_sudoku9_mrv_solve  # noqa: E402
from mechinterp.bpd.experiments.blc15.cpu_suites import (  # noqa: E402
    _solve_graph_3color,
    sudoku9_fast_m1_mask,
)
torch.set_num_threads(_ORIG_THREADS)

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
from mechinterp.dark_fiber_gyms.loopscope04_trm import (  # noqa: E402
    are_sudoku_isomorphic,
    canonical_digit_relabel,
    sudoku_wl_signature,
)
from mechinterp.dark_fiber_gyms.sudoku_roster import count_solutions  # noqa: E402
from mechinterp.loopscope02.scripts import sudoku_prop as SP  # noqa: E402
from mechinterp.loopscope02.scripts import trm_sudoku as TS  # noqa: E402


STRATA = ("WB-Prop", "WB-Stall_partial", "S4_stalled")
EXPECTED_EBR_SHA256 = {
    "sudoku-extreme/sudoku.pth": "541e57489d8239e36f4124ab63e6ce1ca73322d352e64e8b507f35a83016bd7a",
    "graph-coloring/gc10.pth": "700ecf9f8ba974050e01716642c746a21b3c62f5c1790f9520d99f7a87de7d6f",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. Fresh Automorphism-Disjoint 9x9 Sudoku Roster (row >= 17000)
# ---------------------------------------------------------------------------


def build_blc16_sudoku_roster(
    *,
    n_dev_per_stratum: int = 16,
    n_eval_per_stratum: int = 24,
    start_row: int = 17000,
    seed: int = 20261225,
) -> dict[str, Any]:
    ds_paths = SP.resolve_dataset_files()
    bundle_path = REPO_ROOT / "mechinterp" / "loopscope02" / "results" / "benchmark_bundle.json"

    banned_relabel: set[str] = set()
    banned_wl: dict[str, list[str]] = {}
    excluded_counts: dict[str, int] = {}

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
        excluded_counts[key] = n

    if bundle_path.exists():
        bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        nb = 0
        for bucket in ("shots", "items", "bench_boards"):
            for item in bundle.get(bucket, []):
                if "question" in item:
                    _add(item["question"], with_wl=True)
                    nb += 1
        excluded_counts["loopscope02_benchmark_bundle.json"] = nb

    # Exclude all test_hard rows 0..start_row-1 (strictly excludes all BLC-14 & BLC-15 rows!)
    n_head = 0
    with ds_paths["test_hard.csv"].open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if idx >= start_row:
                break
            _add(row["question"], with_wl=False)
            n_head += 1
    excluded_counts[f"test_hard_head_0_to_{start_row - 1}_relabel"] = n_head

    # Also add WL signatures of BLC-14 + BLC-15 prior boards
    prior_origins: set[int] = set()
    for rp in (
        REPO_ROOT / "mechinterp/bpd/experiments/blc14/receipts/trm_phase2_pilot/trm_phase2_roster.json",
        REPO_ROOT / "mechinterp/bpd/experiments/blc15/receipts/trm_heldout/trm_heldout_roster.json",
    ):
        if rp.exists():
            obj = json.loads(rp.read_text(encoding="utf-8"))
            for bk in ("train_obs_records", "eval_records"):
                for rec in obj.get(bk, []):
                    orig = rec.get("origin", "")
                    if orig.startswith("test_hard_row_"):
                        prior_origins.add(int(orig.split("_")[-1]))
    if prior_origins:
        with ds_paths["test_hard.csv"].open("r", encoding="utf-8", newline="") as f:
            for idx, row in enumerate(csv.DictReader(f)):
                if idx in prior_origins:
                    _add(row["question"], with_wl=True)
    excluded_counts["blc14_plus_blc15_boards_wl"] = len(prior_origins)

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
    need_per = n_dev_per_stratum + n_eval_per_stratum
    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATA}
    inspected = rej_iso = 0

    for cand in raw_tail:
        if all(len(buckets[s]) >= need_per for s in STRATA):
            break
        inspected += 1
        q, a = cand["question"], cand["answer"]
        tr = SP.trace_propagation(q)
        stratum = "WB-Prop" if tr.solved else ("S4_stalled" if tr.num_rounds == 0 else "WB-Stall_partial")
        if len(buckets[stratum]) >= need_per:
            continue
        rel = canonical_digit_relabel(q)
        if rel in banned_relabel:
            rej_iso += 1
            continue
        if any(q[i] not in (".", a[i]) for i in range(81)):
            continue
        if count_solutions(q, limit=2) != 1 or count_solutions(a, limit=2) != 1:
            continue
        wl = sudoku_wl_signature(q)
        if any(are_sudoku_isomorphic(q, prev) for prev in banned_wl.get(wl, ())):
            rej_iso += 1
            continue
        banned_relabel.add(rel)
        banned_wl.setdefault(wl, []).append(q)
        buckets[stratum].append(
            {
                "board_id": f"blc16_{stratum.lower().replace('-', '_')}_{len(buckets[stratum]):03d}",
                "origin": f"test_hard_row_{cand['source_row']}",
                "stratum": stratum,
                "prop_solved": bool(tr.solved),
                "prop_rounds": int(tr.num_rounds),
                "n_clues": int(sum(1 for ch in q if ch != ".")),
                "question": q,
                "answer": a,
                "question_sha256": hashlib.sha256(q.encode("utf-8")).hexdigest()[:16],
            }
        )

    dev_boards, eval_boards = [], []
    for s in STRATA:
        assert len(buckets[s]) >= need_per, f"Insufficient boards for {s}: {len(buckets[s])}/{need_per}"
        dev_boards.extend(buckets[s][:n_dev_per_stratum])
        eval_boards.extend(buckets[s][n_dev_per_stratum:need_per])

    return {
        "schema": "blc16.sudoku_roster.v1",
        "source_dataset": "sapientinc/sudoku-extreme-1k:test_hard.csv",
        "start_row": start_row,
        "seed": seed,
        "candidates_inspected": inspected,
        "rejected_isomorphic": rej_iso,
        "excluded_counts": excluded_counts,
        "n_dev": len(dev_boards),
        "n_eval": len(eval_boards),
        "dev_strata_counts": {s: n_dev_per_stratum for s in STRATA},
        "eval_strata_counts": {s: n_eval_per_stratum for s in STRATA},
        "dev_puzzle_sha256": hashlib.sha256("".join(r["question"] for r in dev_boards).encode("utf-8")).hexdigest(),
        "eval_puzzle_sha256": hashlib.sha256("".join(r["question"] for r in eval_boards).encode("utf-8")).hexdigest(),
        "full_automorphism_disjoint_verified": True,
        "exact_unique_solution_verified": True,
        "dev": dev_boards,
        "eval": eval_boards,
    }


# ---------------------------------------------------------------------------
# 2. Official Frozen EBR Loader & Trajectory Recorder (CPU float32)
# ---------------------------------------------------------------------------


def load_official_ebr_cpu(hf_filename: str, *, vocab_size: int, seq_len: int) -> tuple[torch.nn.Module, Any, str, str]:
    p = Path(hf_hub_download(repo_id="wxingxu/ebr", filename=hf_filename))
    file_sha = sha256_file(p)
    exp = EXPECTED_EBR_SHA256[hf_filename]
    if file_sha != exp:
        raise RuntimeError(f"EBR checkpoint SHA-256 mismatch for {hf_filename}: {file_sha} != {exp}")
    ckpt = load_checkpoint(str(p), map_location="cpu")
    cfg = eval_config(ckpt, device=torch.device("cpu"))
    cfg.arch.attn_backend = "math"
    cfg.arch.attn_nograd_backend = "math"
    cfg.arch.rope_impl = "broadcast"
    cfg.arch.energy_compile = False
    cfg.arch.descent_wrapper_compile = False
    cfg.arch.forward_dtype = "float32"
    meta = PuzzleDatasetMetadata(
        pad_id=0,
        ignore_label_id=0,
        blank_identifier_id=0,
        vocab_size=vocab_size,
        seq_len=seq_len,
        num_puzzle_identifiers=1,
        total_groups=1,
        mean_puzzle_examples=1.0,
        total_puzzles=1,
        sets=["all"],
    )
    model, _ = load_model(ckpt, cfg, meta, device=torch.device("cpu"), build_device=torch.device("cpu"))
    freeze_model(model)
    sd_sha = state_dict_sha256(model)
    return model, cfg, file_sha, sd_sha


def _board_sudoku_metrics(puzzle: tuple[int, ...], answer_0to8: np.ndarray, probs_81x9: np.ndarray, m1_81x9: np.ndarray) -> dict[str, Any]:
    """Compute exact symbolic verification, BLC-15 m1 deficit, proposed-board conflict, false consistency, and confidence."""
    eidx = np.array([i for i, v in enumerate(puzzle) if v == 0], dtype=np.int64)
    pe = np.clip(probs_81x9[eidx].astype(np.float64), 1e-12, 1.0)
    pe = pe / pe.sum(axis=1, keepdims=True)
    me = m1_81x9[eidx]
    ye = answer_0to8[eidx]

    pred_all = np.argmax(probs_81x9, axis=1) + 1  # 1..9
    pred_e = pred_all[eidx] - 1                   # 0..8
    correct_e = (pred_e == ye)
    cell_acc = float(np.mean(correct_e))

    # Proposed board keeping givens fixed (and also check whether model preserved givens!)
    proposed = [puzzle[i] if puzzle[i] != 0 else int(pred_all[i]) for i in range(81)]
    givens_preserved = all(int(pred_all[i]) == puzzle[i] for i in range(81) if puzzle[i] != 0)
    exact_board = float(SP.is_valid_solution(proposed, puzzle) and np.all(correct_e))

    # BLC-15 1-hop given-peer deficit (gold-free!)
    g_leg = me[np.arange(len(eidx)), pred_e] > 0.5
    v_m1 = float(np.mean(~g_leg))
    p_sc = np.clip(np.sum(pe * me, axis=1), 1e-15, 1.0)
    mu_viol_m1 = float(np.mean(1.0 - p_sc))

    # Proposed-board peer conflict rate (exact full-board verifier signal!)
    b_conf_cells = SP.count_cell_peer_conflicts(proposed)
    v_board = float(b_conf_cells / 81.0)
    board_conflict_free = (b_conf_cells == 0)

    # Exact sub-fiber projection Pi_{m1} accuracy
    prod = pe * me
    rs = prod.sum(axis=1, keepdims=True)
    lc = np.maximum(me.sum(axis=1, keepdims=True), 1.0)
    tilde = np.where(rs > 1e-15, prod / np.maximum(rs, 1e-15), me / lc)
    cell_acc_m1 = float(np.mean(np.argmax(tilde, axis=1) == ye))

    # False-consistency indicators (locally consistent yet globally wrong!)
    fc_given_cell = float(np.mean(g_leg & (~correct_e)))
    fc_given_board = float((v_m1 == 0.0) and (exact_board < 0.5))
    fc_full_board = float(board_conflict_free and (exact_board < 0.5))

    # Confidence observables (gold-free)
    sp = np.sort(pe, axis=1)
    top1 = sp[:, -1]
    margin = sp[:, -1] - sp[:, -2]
    ent = -np.sum(pe * np.log(pe), axis=1) / math.log(9.0)

    return {
        "exact_board": exact_board,
        "cell_acc": cell_acc,
        "cell_acc_m1": cell_acc_m1,
        "givens_preserved": bool(givens_preserved),
        "v_m1": v_m1,
        "mu_viol_m1": mu_viol_m1,
        "v_board": v_board,
        "fc_given_cell": fc_given_cell,
        "fc_given_board": fc_given_board,
        "fc_full_board": fc_full_board,
        "conf_mean": float(np.mean(top1)),
        "conf_min": float(np.min(top1)),
        "margin_mean": float(np.mean(margin)),
        "entropy_mean": float(np.mean(ent)),
    }


def rollout_ebr_sudoku(
    model: torch.nn.Module,
    cfg: Any,
    boards: list[dict[str, Any]],
    m1_masks: list[np.ndarray],
    *,
    n_samples: int,
    n_segments: int,
    batch_size: int = 24,
    seed: int = 20261225,
) -> tuple[list[list[list[dict[str, Any]]]], float]:
    """Run official frozen EBR Sudoku for `n_samples` independent trajectories x `n_segments`.

    Returns `records[board_idx][sample_idx][seg_idx]` and mean CPU `ms_per_board_segment`.
    """
    n = len(boards)
    qs = [b["question"] for b in boards]
    ans = [b["answer"] for b in boards]
    puzzles = [tuple(0 if ch == "." else int(ch) for ch in q) for q in qs]
    ans_arr = [np.array([int(ch) - 1 for ch in a], dtype=np.int64) for a in ans]

    inp_all = torch.tensor([[1 if ch in ".0" else int(ch) + 1 for ch in q] for q in qs], dtype=torch.long)
    lbl_all = torch.tensor([[int(ch) + 1 for ch in a] for a in ans], dtype=torch.long)
    inner = model.model.inner
    cos_sin = inner.cos_sin()
    train_depth = int(cfg.arch.halt_max_steps)

    records: list[list[list[dict[str, Any]]]] = [[[] for _ in range(n_samples)] for _ in range(n)]
    total_time = 0.0
    torch.manual_seed(seed)

    for samp in range(n_samples):
        for b0 in range(0, n, batch_size):
            b1 = min(n, b0 + batch_size)
            bsz = b1 - b0
            batch = {
                "inputs": inp_all[b0:b1],
                "labels": lbl_all[b0:b1],
                "puzzle_identifiers": torch.zeros(bsz, dtype=torch.long),
            }
            t_b = time.perf_counter()
            x = inner.input_embeddings(batch["inputs"])
            carry = model.initial_carry(batch)
            prev_e = np.zeros(bsz, dtype=np.float64)
            for seg in range(n_segments):
                if seg >= train_depth:
                    carry.halted = torch.zeros_like(carry.halted)
                    carry.steps = torch.full_like(carry.steps, train_depth - 1)
                z_prev = carry.inner_carry.z.detach().clone()
                carry, _, _, outputs, _ = model(
                    carry=carry, batch=batch, return_keys=["logits", "preds", "convergence_logit"]
                )
                z_cur = carry.inner_carry.z.detach()
                e_t, gn_t, gt_t = measure(inner.level, z_cur, x, cos_sin)
                rel_t = (
                    (z_cur - z_prev).float().flatten(1).norm(dim=1)
                    / z_prev.float().flatten(1).norm(dim=1).clamp_min(1e-8)
                )
                probs = torch.softmax(outputs["logits"].float()[:, :, 2:11], dim=-1).detach().numpy()
                conv_l = outputs["convergence_logit"].float().reshape(-1).detach().numpy()
                e_np = e_t.numpy().astype(np.float64)
                gn_np = gn_t.numpy().astype(np.float64)
                gt_np = gt_t.numpy().astype(np.float64)
                rel_np = rel_t.numpy().astype(np.float64)

                for j in range(bsz):
                    bi = b0 + j
                    bm = _board_sudoku_metrics(puzzles[bi], ans_arr[bi], probs[j], m1_masks[bi])
                    de = float(prev_e[j] - e_np[j]) if seg > 0 else 0.0
                    bm.update(
                        {
                            "seg": seg + 1,
                            "energy": float(e_np[j]),
                            "delta_energy": de,
                            "gnorm": float(gn_np[j]),
                            "gtan": float(gt_np[j]),
                            "convergence_logit": float(conv_l[j]),
                            "rel_move": float(rel_np[j]),
                        }
                    )
                    records[bi][samp].append(bm)
                prev_e = e_np.copy()
            total_time += time.perf_counter() - t_b

    ms_per_board_seg = total_time * 1000.0 / (n * n_samples * n_segments)
    return records, ms_per_board_seg


@torch.no_grad()
def rollout_trm_sudoku(
    tag: str,
    boards: list[dict[str, Any]],
    m1_masks: list[np.ndarray],
    *,
    n_steps: int = 6,
    batch_size: int = 24,
) -> tuple[list[list[dict[str, Any]]], float, dict[str, Any]]:
    model, ckpt_sha = TS.load_trm_checkpoint(tag, device="cpu", dtype=torch.float32)
    freeze_model(model)
    sd_before = state_dict_sha256(model)
    n = len(boards)
    qs = [b["question"] for b in boards]
    ans = [b["answer"] for b in boards]
    puzzles = [tuple(0 if ch == "." else int(ch) for ch in q) for q in qs]
    ans_arr = [np.array([int(ch) - 1 for ch in a], dtype=np.int64) for a in ans]
    inp = TS.encode_questions(qs, "cpu")

    records: list[list[dict[str, Any]]] = [[] for _ in range(n)]
    t0 = time.perf_counter()
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        x = model.encode_inputs(inp[b0:b1])
        zh, zl = model.init_states(b1 - b0)
        for s in range(1, n_steps + 1):
            zh_prev = zh.clone()
            zh, zl = model.act_step(zh, zl, x)
            probs = torch.softmax(model.digit_logits(zh), dim=-1).numpy()
            rel = (
                (zh - zh_prev).float().flatten(1).norm(dim=1)
                / zh_prev.float().flatten(1).norm(dim=1).clamp_min(1e-8)
            ).numpy()
            for j in range(b1 - b0):
                bi = b0 + j
                bm = _board_sudoku_metrics(puzzles[bi], ans_arr[bi], probs[j], m1_masks[bi])
                bm["step"] = s
                bm["rel_move"] = float(rel[j])
                records[bi].append(bm)
    ms_per_board_step = (time.perf_counter() - t0) * 1000.0 / (n * n_steps)
    sd_after = state_dict_sha256(model)
    assert sd_before == sd_after
    info = {
        "repo_id": TS.TRM_CHECKPOINTS[tag]["repo_id"],
        "file_sha256": ckpt_sha,
        "state_dict_sha256": sd_before,
        "weights_strictly_frozen": True,
        "param_count": int(sum(p.numel() for p in model.parameters())),
        "ms_per_board_step": round(ms_per_board_step, 2),
    }
    return records, ms_per_board_step, info


# ---------------------------------------------------------------------------
# 3. Diagnostic Complementarity Probe (Strictly dev -> eval, ZERO Refitting!)
# ---------------------------------------------------------------------------


def _fit_l2_logistic_board_cv(
    x_by_board: list[np.ndarray],
    y_by_board: list[np.ndarray],
    l2_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0),
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
    n_b = len(x_by_board)
    val_set = {i for i in range(n_b) if (i % 4 == 3)}
    fit_idx = [i for i in range(n_b) if i not in val_set]
    val_idx = sorted(val_set)
    xf = np.vstack([x_by_board[i] for i in fit_idx])
    yf = np.concatenate([y_by_board[i] for i in fit_idx]).astype(np.float64)
    xv = np.vstack([x_by_board[i] for i in val_idx])
    yv = np.concatenate([y_by_board[i] for i in val_idx]).astype(np.float64)

    mu = xf.mean(axis=0)
    sd = np.maximum(xf.std(axis=0), 1e-6)
    xfs = (xf - mu) / sd
    xvs = (xv - mu) / sd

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

    xa = np.vstack(x_by_board)
    ya = np.concatenate(y_by_board).astype(np.float64)
    mu_a = xa.mean(axis=0)
    sd_a = np.maximum(xa.std(axis=0), 1e-6)
    w_fin, b_fin = _newton((xa - mu_a) / sd_a, ya, best_lam)
    return w_fin, b_fin, mu_a, sd_a, best_lam


def evaluate_ebr_complementarity(
    dev_recs: list[list[list[dict[str, Any]]]],
    eval_recs: list[list[list[dict[str, Any]]]],
    eval_boards: list[dict[str, Any]],
    evalmath_dir: Path,
    *,
    seed: int = 20261225,
) -> dict[str, Any]:
    """Fit diagnostic probes strictly on dev (48 boards, sample 0) and evaluate frozen on eval (72 boards, sample 0)."""
    def _extract_blocks(recs_list: list[list[list[dict[str, Any]]]]) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        base_b, m1_b, eng_b, y_b = [], [], [], []
        for b_rec in recs_list:
            segs = b_rec[0]  # sample 0 trajectory segs 1..6
            fb, fm, fe, fy = [], [], [], []
            for r in segs:
                fb.append([r["conf_mean"], r["conf_min"], r["margin_mean"], r["entropy_mean"], r["rel_move"], float(r["seg"]) / 6.0])
                fm.append([r["v_m1"], r["mu_viol_m1"]])
                fe.append([r["energy"], r["delta_energy"], r["gtan"], r["gnorm"]])
                fy.append(int(r["exact_board"] > 0.5))
            base_b.append(np.asarray(fb, dtype=np.float64))
            m1_b.append(np.asarray(fm, dtype=np.float64))
            eng_b.append(np.asarray(fe, dtype=np.float64))
            y_b.append(np.asarray(fy, dtype=np.int64))
        return base_b, m1_b, eng_b, y_b

    db, dm, de, dy = _extract_blocks(dev_recs)
    eb, em, ee, ey = _extract_blocks(eval_recs)

    def _deranged(n: int, rng: np.random.Generator) -> np.ndarray:
        p = np.arange(n)
        for _ in range(100):
            rng.shuffle(p)
            if np.all(p != np.arange(n)):
                return p.copy()
        return np.roll(np.arange(n), 1)

    rng_d1 = np.random.default_rng(seed + 11)
    rng_d2 = np.random.default_rng(seed + 23)
    rng_e1 = np.random.default_rng(seed + 37)
    rng_e2 = np.random.default_rng(seed + 53)
    dd1, dd2 = _deranged(len(db), rng_d1), _deranged(len(db), rng_d2)
    ed1, ed2 = _deranged(len(eb), rng_e1), _deranged(len(eb), rng_e2)

    rng_rd = np.random.default_rng(seed + 71)
    rng_re = np.random.default_rng(seed + 89)
    drand = [rng_rd.normal(0.0, 1.0, size=de[i].shape) for i in range(len(db))]
    erand = [rng_re.normal(0.0, 1.0, size=ee[i].shape) for i in range(len(eb))]

    arms_dev = {
        "base": db,
        "base_plus_blc15_m1": [np.hstack([db[i], dm[i]]) for i in range(len(db))],
        "base_plus_energy": [np.hstack([db[i], de[i]]) for i in range(len(db))],
        "base_plus_blc15_m1_plus_energy": [np.hstack([db[i], dm[i], de[i]]) for i in range(len(db))],
        "base_plus_shuffled_energy_1": [np.hstack([db[i], de[int(dd1[i])]]) for i in range(len(db))],
        "base_plus_shuffled_energy_2": [np.hstack([db[i], de[int(dd2[i])]]) for i in range(len(db))],
        "base_plus_matched_random": [np.hstack([db[i], drand[i]]) for i in range(len(db))],
    }
    arms_ev = {
        "base": eb,
        "base_plus_blc15_m1": [np.hstack([eb[i], em[i]]) for i in range(len(eb))],
        "base_plus_energy": [np.hstack([eb[i], ee[i]]) for i in range(len(eb))],
        "base_plus_blc15_m1_plus_energy": [np.hstack([eb[i], em[i], ee[i]]) for i in range(len(eb))],
        "base_plus_shuffled_energy_1": [np.hstack([eb[i], ee[int(ed1[i])]]) for i in range(len(eb))],
        "base_plus_shuffled_energy_2": [np.hstack([eb[i], ee[int(ed2[i])]]) for i in range(len(eb))],
        "base_plus_matched_random": [np.hstack([eb[i], erand[i]]) for i in range(len(eb))],
    }

    per_board_1mBrier: dict[str, list[float]] = {}
    pooled_auc: dict[str, float] = {}
    calibration: dict[str, dict[str, float]] = {}
    selected_lams: dict[str, float] = {}
    feature_dims: dict[str, int] = {}

    for name in arms_dev:
        feature_dims[name] = int(arms_dev[name][0].shape[1])
        w, b, mu, sd, lam = _fit_l2_logistic_board_cv(arms_dev[name], dy)
        selected_lams[name] = lam
        b_scores, all_p, all_y = [], [], []
        for i in range(len(eb)):
            xs = (arms_ev[name][i] - mu) / sd
            pr = 1.0 / (1.0 + np.exp(-np.clip(xs @ w + b, -30.0, 30.0)))
            b_scores.append(float(1.0 - np.mean((pr - ey[i]) ** 2)))
            all_p.append(pr)
            all_y.append(ey[i])
        per_board_1mBrier[name] = b_scores
        py = np.concatenate(all_y)
        pp = np.concatenate(all_p)
        pooled_auc[name] = binary_auroc(py, pp)
        calibration[name] = compute_ece_and_brier(py, pp)

    shuf_mean = [
        0.5 * (a + b)
        for a, b in zip(per_board_1mBrier["base_plus_shuffled_energy_1"], per_board_1mBrier["base_plus_shuffled_energy_2"])
    ]
    c_eng_base = summarize_paired_contrast("energy_minus_base", per_board_1mBrier["base_plus_energy"], per_board_1mBrier["base"], seed=seed + 1)
    c_eng_shuf = summarize_paired_contrast("energy_minus_shuffled_energy", per_board_1mBrier["base_plus_energy"], shuf_mean, seed=seed + 2)
    c_eng_rand = summarize_paired_contrast("energy_minus_matched_random", per_board_1mBrier["base_plus_energy"], per_board_1mBrier["base_plus_matched_random"], seed=seed + 3)
    c_m1_base = summarize_paired_contrast("blc15_m1_minus_base", per_board_1mBrier["base_plus_blc15_m1"], per_board_1mBrier["base"], seed=seed + 4)
    c_both_m1 = summarize_paired_contrast("both_minus_blc15_m1", per_board_1mBrier["base_plus_blc15_m1_plus_energy"], per_board_1mBrier["base_plus_blc15_m1"], seed=seed + 5)
    hps = holm_bonferroni([c_eng_base["two_sided_sign_p"], c_eng_shuf["two_sided_sign_p"], c_eng_rand["two_sided_sign_p"], c_m1_base["two_sided_sign_p"], c_both_m1["two_sided_sign_p"]])
    for c, hp in zip((c_eng_base, c_eng_shuf, c_eng_rand, c_m1_base, c_both_m1), hps):
        c["holm_p"] = hp

    # Frozen EvalMath preflight (N = 72 >= 59, calibrated sham = shuf1 - shuf2)
    unit_ids = [b["board_id"] for b in eval_boards]
    shams_cal = [
        [a - b]
        for a, b in zip(per_board_1mBrier["base_plus_shuffled_energy_1"], per_board_1mBrier["base_plus_shuffled_energy_2"])
    ]
    indep_unit = "automorphism-disjoint 9x9 Sudoku puzzle root under published frozen EBR sudoku.pth"
    em_eng_vs_base = run_evalmath_preflight(
        experiment_id="BLC16-EBR-Sudoku-energy-vs-base",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(per_board_1mBrier["base_plus_energy"], per_board_1mBrier["base"])],
        sham_pairs=shams_cal,
        scientific_min_effect="0.02",
        target_effect="0.04",
        confirm_units_planned=len(eval_boards),
        out_dir=evalmath_dir,
        slug="ebr_sudoku_energy_vs_base",
    )
    em_eng_vs_shuf = run_evalmath_preflight(
        experiment_id="BLC16-EBR-Sudoku-energy-vs-shuf",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(per_board_1mBrier["base_plus_energy"], shuf_mean)],
        sham_pairs=shams_cal,
        scientific_min_effect="0.02",
        target_effect="0.04",
        confirm_units_planned=len(eval_boards),
        out_dir=evalmath_dir,
        slug="ebr_sudoku_energy_vs_shuf",
    )
    em_m1_vs_base = run_evalmath_preflight(
        experiment_id="BLC16-EBR-Sudoku-blc15m1-vs-base",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(per_board_1mBrier["base_plus_blc15_m1"], per_board_1mBrier["base"])],
        sham_pairs=shams_cal,
        scientific_min_effect="0.02",
        target_effect="0.04",
        confirm_units_planned=len(eval_boards),
        out_dir=evalmath_dir,
        slug="ebr_sudoku_blc15m1_vs_base",
    )

    return {
        "n_dev_boards_fit": len(dev_recs),
        "n_eval_boards": len(eval_recs),
        "refit_on_eval": False,
        "feature_dims": feature_dims,
        "selected_l2_lambda": selected_lams,
        "mean_1mBrier": {k: float(np.mean(v)) for k, v in per_board_1mBrier.items()},
        "pooled_auroc": pooled_auc,
        "calibration": calibration,
        "contrasts": {
            "energy_minus_base": c_eng_base,
            "energy_minus_shuffled_energy": c_eng_shuf,
            "energy_minus_matched_random": c_eng_rand,
            "blc15_m1_minus_base": c_m1_base,
            "both_minus_blc15_m1": c_both_m1,
        },
        "evalmath": {
            "energy_vs_base": em_eng_vs_base,
            "energy_vs_shuffled_energy": em_eng_vs_shuf,
            "blc15_m1_vs_base": em_m1_vs_base,
        },
    }


# ---------------------------------------------------------------------------
# 4. Published EBR Graph-Coloring-10 Audit (N = 64 fresh hard 3-colorable graphs)
# ---------------------------------------------------------------------------


def run_ebr_gc10_audit(
    *,
    n_graphs: int = 64,
    n_segments: int = 3,
    batch_size: int = 32,
    seed: int = 20261226,
) -> dict[str, Any]:
    """Evaluate official frozen EBR gc10.pth (7.09M) vs. exact solver on N = 64 fresh 10-vertex 3-colorable graphs."""
    model, cfg, file_sha, sd_before = load_official_ebr_cpu("graph-coloring/gc10.pth", vocab_size=6, seq_len=45)
    rng = random.Random(seed)
    tri_i, tri_j = np.triu_indices(10, 1)
    seen: set[str] = set()
    graphs = []
    # Hard dense 3-colorable 10-vertex graphs (density ~0.60-0.75 across color classes, matching GRAM hardness!)
    while len(graphs) < n_graphs:
        col = [i % 3 for i in range(10)]
        rng.shuffle(col)
        p_edge = rng.uniform(0.58, 0.78)
        edges = []
        adj_bits = []
        for u, v in zip(tri_i, tri_j):
            if col[u] != col[v] and rng.random() < p_edge:
                edges.append((int(u), int(v)))
                adj_bits.append(2)
            else:
                adj_bits.append(1)
        if len(edges) < 16:
            continue
        sig = hashlib.sha256(bytes(adj_bits)).hexdigest()
        if sig in seen:
            continue
        seen.add(sig)
        graphs.append({"graph_id": f"gc10_{len(graphs):03d}", "inputs": adj_bits, "edges": edges, "hash": sig[:16]})

    inp_all = torch.tensor([g["inputs"] for g in graphs], dtype=torch.long)
    lbl_all = torch.zeros_like(inp_all)
    inner = model.model.inner
    cos_sin = inner.cos_sin()
    train_depth = int(cfg.arch.halt_max_steps)

    per_graph_segs: list[list[dict[str, Any]]] = [[] for _ in range(n_graphs)]
    torch.manual_seed(seed)
    t_ebr = time.perf_counter()
    for b0 in range(0, n_graphs, batch_size):
        b1 = min(n_graphs, b0 + batch_size)
        bsz = b1 - b0
        batch = {
            "inputs": inp_all[b0:b1],
            "labels": lbl_all[b0:b1],
            "puzzle_identifiers": torch.zeros(bsz, dtype=torch.long),
        }
        x = inner.input_embeddings(batch["inputs"])
        carry = model.initial_carry(batch)
        prev_e = np.zeros(bsz, dtype=np.float64)
        for seg in range(n_segments):
            if seg >= train_depth:
                carry.halted = torch.zeros_like(carry.halted)
                carry.steps = torch.full_like(carry.steps, train_depth - 1)
            z_prev = carry.inner_carry.z.detach().clone()
            carry, _, _, outputs, _ = model(carry=carry, batch=batch, return_keys=["logits", "preds", "convergence_logit"])
            z_cur = carry.inner_carry.z.detach()
            e_t, gn_t, gt_t = measure(inner.level, z_cur, x, cos_sin)
            rel_t = (
                (z_cur - z_prev).float().flatten(1).norm(dim=1)
                / z_prev.float().flatten(1).norm(dim=1).clamp_min(1e-8)
            )
            preds = outputs["preds"].numpy()[:, :10] - 3
            probs = torch.softmax(outputs["logits"].float()[:, :10, 3:6], dim=-1).detach().numpy()
            e_np = e_t.numpy().astype(np.float64)
            gt_np = gt_t.numpy().astype(np.float64)
            rel_np = rel_t.numpy().astype(np.float64)
            for j in range(bsz):
                gi = b0 + j
                edges = graphs[gi]["edges"]
                pr = preds[j]
                n_conf = sum(1 for u, v in edges if pr[u] == pr[v] or pr[u] < 0 or pr[v] < 0)
                valid = float(n_conf == 0)
                conf_mean = float(np.mean(probs[j].max(axis=1)))
                per_graph_segs[gi].append(
                    {
                        "seg": seg + 1,
                        "valid": valid,
                        "n_conflicts": int(n_conf),
                        "conflict_rate": float(n_conf / max(len(edges), 1)),
                        "energy": float(e_np[j]),
                        "delta_energy": float(prev_e[j] - e_np[j]) if seg > 0 else 0.0,
                        "gtan": float(gt_np[j]),
                        "rel_move": float(rel_np[j]),
                        "conf_mean": conf_mean,
                    }
                )
            prev_e = e_np.copy()
    ebr_ms_per_graph_seg = (time.perf_counter() - t_ebr) * 1000.0 / (n_graphs * n_segments)
    sd_after = state_dict_sha256(model)
    assert sd_before == sd_after

    # Exact symbolic verifier & exact solver CPU cost on the exact same 64 graphs
    exact_solve_ms, exact_check_ms, exact_valid = [], [], []
    for g in graphs:
        t0 = time.perf_counter()
        sols, found, _ = _solve_graph_3color(10, g["edges"], {}, limit=1)
        exact_solve_ms.append((time.perf_counter() - t0) * 1000.0)
        assert sols >= 1 and found is not None
        t1 = time.perf_counter()
        ok = all(found[u] != found[v] for u, v in g["edges"])
        exact_check_ms.append((time.perf_counter() - t1) * 1000.0)
        exact_valid.append(float(ok))

    # Build MAM-02 3D frontier on Graph Coloring 10 (N = 64 independent graphs!)
    # Note: on unanchored proper 3-coloring, local edge-conflict-free IS global validity (Delta_FC = 0 for valid;
    # false consistency is 0 when exact edge verifier is used, or non-zero if a policy accepts a wrong coloring!).
    # Track 3D F = (verified_valid_rate, 1 - accepted_wrong_rate_at_tau, -complete_cost_ms)
    def _ebr_adaptive(tau: float) -> np.ndarray:
        rows = []
        for gi in range(n_graphs):
            picked = per_graph_segs[gi][-1]
            segs_used = n_segments
            for r in per_graph_segs[gi]:
                if r["gtan"] < tau:
                    picked = r
                    segs_used = r["seg"]
                    break
            val = picked["valid"]
            wrong_stopped = float((picked["gtan"] < tau) and (val < 0.5))
            cost = segs_used * ebr_ms_per_graph_seg
            rows.append([val, 1.0 - wrong_stopped, -cost])
        return np.asarray(rows, dtype=np.float64)

    cands_gc = {
        "ebr_gc10_seg1": {
            "per_root_F": np.array([[per_graph_segs[i][0]["valid"], 1.0 - (1.0 - per_graph_segs[i][0]["valid"]), -ebr_ms_per_graph_seg] for i in range(n_graphs)]),
            "feasible": True,
        },
        "ebr_gc10_seg3": {
            "per_root_F": np.array([[per_graph_segs[i][2]["valid"], 1.0 - (1.0 - per_graph_segs[i][2]["valid"]), -3.0 * ebr_ms_per_graph_seg] for i in range(n_graphs)]),
            "feasible": True,
        },
        "ebr_gc10_adaptive_tau05": {
            "per_root_F": _ebr_adaptive(0.5),
            "feasible": True,
        },
        "exact_symbolic_solver": {
            "per_root_F": np.array([[exact_valid[i], 1.0, -exact_solve_ms[i]] for i in range(n_graphs)]),
            "feasible": True,
        },
    }
    nbrs_gc = {
        "ebr_gc10_seg1": ["ebr_gc10_seg3", "ebr_gc10_adaptive_tau05", "exact_symbolic_solver"],
        "ebr_gc10_seg3": ["ebr_gc10_seg1", "ebr_gc10_adaptive_tau05", "exact_symbolic_solver"],
        "ebr_gc10_adaptive_tau05": ["ebr_gc10_seg1", "ebr_gc10_seg3", "exact_symbolic_solver"],
        "exact_symbolic_solver": ["ebr_gc10_seg1", "ebr_gc10_seg3", "ebr_gc10_adaptive_tau05"],
    }
    frontier_gc = analyze_mam02_frontier(
        cands_gc,
        nbrs_gc,
        coord_names=("verified_valid_rate", "one_minus_wrong_accept", "neg_complete_cost_ms"),
        seed=seed + 500,
    )

    seg_summary = {}
    for s in range(n_segments):
        rs = [per_graph_segs[i][s] for i in range(n_graphs)]
        seg_summary[f"seg_{s+1}"] = {
            "valid_rate": float(np.mean([r["valid"] for r in rs])),
            "total_conflicts": int(sum(r["n_conflicts"] for r in rs)),
            "mean_energy": float(np.mean([r["energy"] for r in rs])),
            "mean_gtan": float(np.mean([r["gtan"] for r in rs])),
            "mean_conf": float(np.mean([r["conf_mean"] for r in rs])),
        }

    return {
        "n_graphs": n_graphs,
        "checkpoint": {
            "repo_id": "wxingxu/ebr",
            "filename": "graph-coloring/gc10.pth",
            "file_sha256": file_sha,
            "state_dict_sha256": sd_before,
            "weights_strictly_frozen": True,
            "param_count": int(sum(p.numel() for p in model.parameters())),
        },
        "ebr_ms_per_graph_seg": round(ebr_ms_per_graph_seg, 2),
        "exact_solver_mean_ms": round(float(np.mean(exact_solve_ms)), 4),
        "exact_checker_mean_ms": round(float(np.mean(exact_check_ms)), 5),
        "speedup_exact_solver_over_ebr_seg1": round(ebr_ms_per_graph_seg / max(float(np.mean(exact_solve_ms)), 1e-6), 1),
        "per_segment_summary": seg_summary,
        "mam02_frontier": frontier_gc,
    }


# ---------------------------------------------------------------------------
# 5. Main Driver
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="BLC-16 Published EBR vs TRM & MAM-02 Frontier Audit (CPU)")
    ap.add_argument("--start-row", type=int, default=17000)
    ap.add_argument("--n-dev-per-stratum", type=int, default=16)
    ap.add_argument("--n-eval-per-stratum", type=int, default=24)
    ap.add_argument("--n-gc10", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = THIS_DIR / "receipts" / "published_ebr_vs_trm"
    evalmath_dir = out_dir / "evalmath"
    out_dir.mkdir(parents=True, exist_ok=True)
    evalmath_dir.mkdir(parents=True, exist_ok=True)

    print(f"[BLC-16 Published Audit] Building fresh Sudoku roster (start_row={args.start_row})...", flush=True)
    roster = build_blc16_sudoku_roster(
        n_dev_per_stratum=args.n_dev_per_stratum,
        n_eval_per_stratum=args.n_eval_per_stratum,
        start_row=args.start_row,
        seed=args.seed,
    )
    dev_boards, eval_boards = roster["dev"], roster["eval"]
    print(f"  Roster ready: dev={len(dev_boards)}, eval={len(eval_boards)}, rej_iso={roster['rejected_isomorphic']}", flush=True)

    dev_m1 = [sudoku9_fast_m1_mask(tuple(0 if c == "." else int(c) for c in b["question"])) for b in dev_boards]
    eval_m1 = [sudoku9_fast_m1_mask(tuple(0 if c == "." else int(c) for c in b["question"])) for b in eval_boards]

    # Exact symbolic verifier timings & solution rates on eval_boards (cold & checker!)
    ex_gprop_exact, ex_gprop_ms = [], []
    ex_mrv500_exact, ex_mrv500_ms = [], []
    ex_unb_exact, ex_unb_ms = [], []
    exact_check_ms_list = []
    for b in eval_boards:
        q = b["question"]
        puz = tuple(0 if ch == "." else int(ch) for ch in q)
        ans_g = [int(ch) for ch in b["answer"]]
        tc = time.perf_counter()
        _ = SP.is_valid_solution(ans_g, puz)
        exact_check_ms_list.append((time.perf_counter() - tc) * 1000.0)

        r0 = budgeted_sudoku9_mrv_solve(q, max_nodes=0)
        ex_gprop_exact.append(float(r0["solved_exact"]))
        ex_gprop_ms.append(r0["elapsed_ms"])

        r5 = budgeted_sudoku9_mrv_solve(q, max_nodes=500)
        ex_mrv500_exact.append(float(r5["solved_exact"]))
        ex_mrv500_ms.append(r5["elapsed_ms"])

        ru = budgeted_sudoku9_mrv_solve(q, max_nodes=200000)
        ex_unb_exact.append(float(ru["solved_exact"]))
        ex_unb_ms.append(ru["elapsed_ms"])
    exact_check_ms = float(np.mean(exact_check_ms_list))

    # --- Official EBR Sudoku-Extreme (1.78M) ---
    print("[BLC-16] Loading & rolling out official frozen EBR sudoku.pth (CPU float32)...", flush=True)
    ebr_model, ebr_cfg, ebr_file_sha, ebr_sd_before = load_official_ebr_cpu(
        "sudoku-extreme/sudoku.pth", vocab_size=11, seq_len=81
    )
    ebr_dev_recs, _ = rollout_ebr_sudoku(
        ebr_model, ebr_cfg, dev_boards, dev_m1, n_samples=1, n_segments=6, batch_size=24, seed=args.seed + 1
    )
    ebr_ev_recs, ebr_ms_seg = rollout_ebr_sudoku(
        ebr_model, ebr_cfg, eval_boards, eval_m1, n_samples=2, n_segments=6, batch_size=24, seed=args.seed + 2
    )
    assert state_dict_sha256(ebr_model) == ebr_sd_before
    print(f"  Completed EBR Sudoku ({ebr_ms_seg:.1f} ms/board-seg, weights frozen SHA={ebr_sd_before[:12]})", flush=True)

    # --- Official Frozen TRMs (gaoxin492 & yagizdevre) on exact same 72 eval boards ---
    print("[BLC-16] Running frozen TRM gaoxin492 & yagizdevre (6 steps, CPU float32)...", flush=True)
    trm_g_recs, trm_g_ms, trm_g_info = rollout_trm_sudoku("gaoxin492", eval_boards, eval_m1, n_steps=6, batch_size=24)
    trm_y_recs, trm_y_ms, trm_y_info = rollout_trm_sudoku("yagizdevre", eval_boards, eval_m1, n_steps=6, batch_size=24)
    print(f"  Completed TRMs: gaoxin492={trm_g_ms:.1f} ms/step, yagizdevre={trm_y_ms:.1f} ms/step", flush=True)

    # --- Diagnostic Complementarity (dev 48 -> eval 72, zero refitting) ---
    comp_res = evaluate_ebr_complementarity(ebr_dev_recs, ebr_ev_recs, eval_boards, evalmath_dir, seed=args.seed + 100)

    # --- Forensic Log of Real EBR Low-Energy Wrong Attractors on eval_boards ---
    wrong_attractors = []
    solved_s6_energies, wrong_s6_energies = [], []
    solved_s6_gtans, wrong_s6_gtans = [], []
    for bi, b in enumerate(eval_boards):
        traj = ebr_ev_recs[bi][0]
        end = traj[-1]
        if end["exact_board"] > 0.5:
            solved_s6_energies.append(end["energy"])
            solved_s6_gtans.append(end["gtan"])
        else:
            wrong_s6_energies.append(end["energy"])
            wrong_s6_gtans.append(end["gtan"])
            e_desc_steps = sum(1 for k in range(1, len(traj)) if traj[k]["energy"] < traj[k - 1]["energy"])
            wrong_attractors.append(
                {
                    "board_id": b["board_id"],
                    "origin": b["origin"],
                    "stratum": b["stratum"],
                    "seg1_energy": round(traj[0]["energy"], 3),
                    "seg6_energy": round(end["energy"], 3),
                    "net_energy_drop": round(traj[0]["energy"] - end["energy"], 3),
                    "descent_steps_of_5": e_desc_steps,
                    "seg6_gtan": round(end["gtan"], 4),
                    "seg6_rel_move": round(end["rel_move"], 4),
                    "seg6_conf_mean": round(end["conf_mean"], 4),
                    "seg6_conf_min": round(end["conf_min"], 4),
                    "seg6_cell_acc": round(end["cell_acc"], 4),
                    "seg6_v_m1": round(end["v_m1"], 4),
                    "seg6_v_board": round(end["v_board"], 4),
                    "seg6_fc_given_board": bool(end["fc_given_board"] > 0.5),
                    "seg6_fc_full_board": bool(end["fc_full_board"] > 0.5),
                }
            )
    # Count how many wrong boards at seg 6 have lower energy than the MEDIAN (or MAX) solved board!
    solved_max_e = max(solved_s6_energies) if solved_s6_energies else None
    solved_med_e = float(np.median(solved_s6_energies)) if solved_s6_energies else None
    n_wrong_below_solved_max = sum(1 for e in wrong_s6_energies if solved_max_e is not None and e <= solved_max_e)
    n_wrong_below_solved_med = sum(1 for e in wrong_s6_energies if solved_med_e is not None and e <= solved_med_e)

    # --- Build MAM-02 3D Frontier on 9x9 Sudoku (N = 72 independent boards) ---
    # F(m) = (Verified Exact Board Rate U, 1 - Given-Peer False-Consistency Board Rate, -Complete Cost ms)
    n_ev = len(eval_boards)

    def _ebr_fixed_F(seg_idx: int) -> np.ndarray:
        return np.array(
            [
                [ebr_ev_recs[i][0][seg_idx]["exact_board"], 1.0 - ebr_ev_recs[i][0][seg_idx]["fc_given_board"], -(seg_idx + 1) * ebr_ms_seg]
                for i in range(n_ev)
            ],
            dtype=np.float64,
        )

    def _ebr_adaptive_F(tau: float) -> tuple[np.ndarray, float]:
        rows, segs_u = [], []
        for i in range(n_ev):
            picked = ebr_ev_recs[i][0][-1]
            used = 6
            for r in ebr_ev_recs[i][0]:
                if r["gtan"] < tau:
                    picked = r
                    used = r["seg"]
                    break
            segs_u.append(used)
            rows.append([picked["exact_board"], 1.0 - picked["fc_given_board"], -used * ebr_ms_seg])
        return np.asarray(rows, dtype=np.float64), float(np.mean(segs_u))

    def _ebr_best_of_2_energy_F() -> np.ndarray:
        rows = []
        for i in range(n_ev):
            r0, r1 = ebr_ev_recs[i][0][-1], ebr_ev_recs[i][1][-1]
            picked = r0 if r0["energy"] <= r1["energy"] else r1
            rows.append([picked["exact_board"], 1.0 - picked["fc_given_board"], -12.0 * ebr_ms_seg])
        return np.asarray(rows, dtype=np.float64)

    def _ebr_best_of_2_exact_check_F() -> np.ndarray:
        # Run sample 0; check with exact symbolic verifier (0.03 ms); run sample 1 ONLY if sample 0 fails!
        # Furthermore, if BOTH fail exact check, abstain (false-consistency acceptance = 0.0!).
        rows = []
        for i in range(n_ev):
            r0, r1 = ebr_ev_recs[i][0][-1], ebr_ev_recs[i][1][-1]
            if r0["exact_board"] > 0.5:
                rows.append([1.0, 1.0, -(6.0 * ebr_ms_seg + exact_check_ms)])
            elif r1["exact_board"] > 0.5:
                rows.append([1.0, 1.0, -(12.0 * ebr_ms_seg + 2.0 * exact_check_ms)])
            else:
                # Exact symbolic verifier catches both failures -> certified abstention (0 false-consistency!)
                rows.append([0.0, 1.0, -(12.0 * ebr_ms_seg + 2.0 * exact_check_ms)])
        return np.asarray(rows, dtype=np.float64)

    def _trm_fixed_F(recs: list[list[dict[str, Any]]], step_idx: int, ms_step: float) -> np.ndarray:
        return np.array(
            [
                [recs[i][step_idx]["exact_board"], 1.0 - recs[i][step_idx]["fc_given_board"], -(step_idx + 1) * ms_step]
                for i in range(n_ev)
            ],
            dtype=np.float64,
        )

    def _blc15_router_ebr_F() -> np.ndarray:
        # BLC-15 Step-0 exact fast-path (G_prop FP, 2.8 ms) -> if unsolved, EBR seg 6 + exact verifier check!
        rows = []
        for i in range(n_ev):
            if ex_gprop_exact[i] > 0.5:
                rows.append([1.0, 1.0, -ex_gprop_ms[i]])
            else:
                r0 = ebr_ev_recs[i][0][-1]
                rows.append([r0["exact_board"], 1.0, -(ex_gprop_ms[i] + 6.0 * ebr_ms_seg + exact_check_ms)])
        return np.asarray(rows, dtype=np.float64)

    ebr_ad02_F, mean_segs_ad02 = _ebr_adaptive_F(0.2)
    ebr_ad05_F, mean_segs_ad05 = _ebr_adaptive_F(0.5)

    sudoku_cands = {
        "ebr_n1_seg2": {"per_root_F": _ebr_fixed_F(1), "feasible": True, "meta": {"model": "ebr_1.8m", "segments": 2}},
        "ebr_n1_seg6": {"per_root_F": _ebr_fixed_F(5), "feasible": True, "meta": {"model": "ebr_1.8m", "segments": 6}},
        "ebr_n1_adaptive_tau02": {"per_root_F": ebr_ad02_F, "feasible": True, "meta": {"mean_segments": round(mean_segs_ad02, 2)}},
        "ebr_n1_adaptive_tau05": {"per_root_F": ebr_ad05_F, "feasible": True, "meta": {"mean_segments": round(mean_segs_ad05, 2)}},
        "ebr_n2_lowest_energy": {"per_root_F": _ebr_best_of_2_energy_F(), "feasible": True, "meta": {"selection": "lowest_energy"}},
        "ebr_n2_exact_verified": {"per_root_F": _ebr_best_of_2_exact_check_F(), "feasible": True, "meta": {"selection": "exact_symbolic_verifier"}},
        "trm_gaoxin_s6": {"per_root_F": _trm_fixed_F(trm_g_recs, 5, trm_g_ms), "feasible": True, "meta": {"model": "trm_6.8m"}},
        "trm_yagiz_s6": {"per_root_F": _trm_fixed_F(trm_y_recs, 5, trm_y_ms), "feasible": True, "meta": {"model": "trm_6.8m"}},
        "blc15_gprop_plus_ebr_verified": {"per_root_F": _blc15_router_ebr_F(), "feasible": True, "meta": {"router": "blc15_fastpath_plus_ebr"}},
        "exact_sym_gprop_fp": {
            "per_root_F": np.array([[ex_gprop_exact[i], 1.0, -ex_gprop_ms[i]] for i in range(n_ev)]),
            "feasible": True,
            "meta": {"verifier": "gprop_fixedpoint"},
        },
        "exact_sym_mrv_cap500": {
            "per_root_F": np.array([[ex_mrv500_exact[i], 1.0, -ex_mrv500_ms[i]] for i in range(n_ev)]),
            "feasible": True,
            "meta": {"verifier": "mrv_cap500"},
        },
        "exact_sym_mrv_unbounded": {
            "per_root_F": np.array([[ex_unb_exact[i], 1.0, -ex_unb_ms[i]] for i in range(n_ev)]),
            "feasible": True,
            "meta": {"verifier": "mrv_unbounded"},
        },
    }
    # Declared admissible 1-step neighborhood N(m) per MAM-02 §7.2
    sudoku_nbrs = {
        "ebr_n1_seg2": ["ebr_n1_seg6", "ebr_n1_adaptive_tau05", "trm_gaoxin_s6", "exact_sym_mrv_cap500"],
        "ebr_n1_seg6": ["ebr_n1_seg2", "ebr_n1_adaptive_tau02", "ebr_n2_lowest_energy", "trm_gaoxin_s6", "blc15_gprop_plus_ebr_verified"],
        "ebr_n1_adaptive_tau02": ["ebr_n1_seg6", "ebr_n1_adaptive_tau05", "blc15_gprop_plus_ebr_verified"],
        "ebr_n1_adaptive_tau05": ["ebr_n1_seg2", "ebr_n1_adaptive_tau02", "exact_sym_mrv_cap500"],
        "ebr_n2_lowest_energy": ["ebr_n1_seg6", "ebr_n2_exact_verified", "exact_sym_mrv_unbounded"],
        "ebr_n2_exact_verified": ["ebr_n2_lowest_energy", "blc15_gprop_plus_ebr_verified", "exact_sym_mrv_unbounded"],
        "trm_gaoxin_s6": ["trm_yagiz_s6", "ebr_n1_seg6", "exact_sym_mrv_unbounded"],
        "trm_yagiz_s6": ["trm_gaoxin_s6", "ebr_n1_seg6", "exact_sym_mrv_unbounded"],
        "blc15_gprop_plus_ebr_verified": ["ebr_n1_seg6", "ebr_n2_exact_verified", "exact_sym_gprop_fp", "exact_sym_mrv_unbounded"],
        "exact_sym_gprop_fp": ["exact_sym_mrv_cap500", "blc15_gprop_plus_ebr_verified"],
        "exact_sym_mrv_cap500": ["exact_sym_gprop_fp", "exact_sym_mrv_unbounded", "ebr_n1_seg2"],
        "exact_sym_mrv_unbounded": ["exact_sym_mrv_cap500", "ebr_n2_exact_verified", "blc15_gprop_plus_ebr_verified"],
    }
    sudoku_frontier = analyze_mam02_frontier(sudoku_cands, sudoku_nbrs, seed=args.seed + 300)

    # Per-segment EBR & TRM trajectory averages (and by stratum at seg 6)
    ebr_traj_summary = {}
    for seg in range(6):
        rs = [ebr_ev_recs[i][0][seg] for i in range(n_ev)]
        ebr_traj_summary[f"seg_{seg+1}"] = {
            "exact_board_rate": float(np.mean([r["exact_board"] for r in rs])),
            "cell_acc": float(np.mean([r["cell_acc"] for r in rs])),
            "cell_acc_m1": float(np.mean([r["cell_acc_m1"] for r in rs])),
            "v_m1": float(np.mean([r["v_m1"] for r in rs])),
            "v_board": float(np.mean([r["v_board"] for r in rs])),
            "fc_given_board": float(np.mean([r["fc_given_board"] for r in rs])),
            "fc_full_board": float(np.mean([r["fc_full_board"] for r in rs])),
            "mean_energy": float(np.mean([r["energy"] for r in rs])),
            "mean_gtan": float(np.mean([r["gtan"] for r in rs])),
            "mean_conf": float(np.mean([r["conf_mean"] for r in rs])),
            "mean_rel_move": float(np.mean([r["rel_move"] for r in rs])),
        }

    # --- Part B: Official EBR Graph-Coloring-10 (7.09M) on N = 64 fresh graphs ---
    print(f"[BLC-16] Running official frozen EBR gc10.pth on {args.n_gc10} fresh 10-vertex graphs (CPU)...", flush=True)
    gc10_res = run_ebr_gc10_audit(n_graphs=args.n_gc10, n_segments=3, batch_size=32, seed=args.seed + 900)
    print(f"  Completed EBR GC10 ({gc10_res['ebr_ms_per_graph_seg']} ms/graph-seg vs exact solver {gc10_res['exact_solver_mean_ms']} ms)", flush=True)

    roster_pub = {k: v for k, v in roster.items() if k not in ("dev", "eval")}
    roster_pub["dev_records"] = [{k: b[k] for k in ("board_id", "origin", "stratum", "n_clues", "question_sha256")} for b in dev_boards]
    roster_pub["eval_records"] = [{k: b[k] for k in ("board_id", "origin", "stratum", "n_clues", "question_sha256")} for b in eval_boards]
    (out_dir / "blc16_sudoku_roster.json").write_text(json.dumps(roster_pub, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    summary = {
        "schema": "blc16.published_ebr_vs_trm.v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "confirmation_authorized": False,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "gpu_vram_mib": 0,
            "dtype": "float32",
            "ebr_repo_commit": "5036bda850a3db12f0db381935d1a4cbbfda9c30",
        },
        "sudoku9_audit": {
            "roster_summary": {k: v for k, v in roster_pub.items() if k not in ("dev_records", "eval_records")},
            "ebr_checkpoint": {
                "repo_id": "wxingxu/ebr",
                "filename": "sudoku-extreme/sudoku.pth",
                "file_sha256": ebr_file_sha,
                "state_dict_sha256": ebr_sd_before,
                "weights_strictly_frozen": True,
                "param_count": int(sum(p.numel() for p in ebr_model.parameters())),
                "ms_per_board_segment": round(ebr_ms_seg, 2),
            },
            "trm_checkpoints": {"gaoxin492": trm_g_info, "yagizdevre": trm_y_info},
            "exact_verifier_costs_ms": {
                "exact_solution_checker_cold": round(exact_check_ms, 5),
                "gprop_fp_mean": round(float(np.mean(ex_gprop_ms)), 3),
                "mrv_cap500_mean": round(float(np.mean(ex_mrv500_ms)), 3),
                "mrv_unbounded_mean": round(float(np.mean(ex_unb_ms)), 3),
            },
            "ebr_per_segment_trajectory": ebr_traj_summary,
            "ebr_low_energy_wrong_attractor_forensics": {
                "n_solved_seg6": len(solved_s6_energies),
                "n_wrong_seg6": len(wrong_s6_energies),
                "solved_energy_mean": float(np.mean(solved_s6_energies)) if solved_s6_energies else None,
                "solved_energy_median": solved_med_e,
                "solved_energy_max": solved_max_e,
                "wrong_energy_mean": float(np.mean(wrong_s6_energies)) if wrong_s6_energies else None,
                "wrong_energy_min": float(min(wrong_s6_energies)) if wrong_s6_energies else None,
                "n_wrong_below_solved_max_energy": n_wrong_below_solved_max,
                "n_wrong_below_solved_median_energy": n_wrong_below_solved_med,
                "solved_gtan_mean": float(np.mean(solved_s6_gtans)) if solved_s6_gtans else None,
                "wrong_gtan_mean": float(np.mean(wrong_s6_gtans)) if wrong_s6_gtans else None,
                "wrong_trajectories": wrong_attractors,
            },
            "diagnostic_complementarity": comp_res,
            "mam02_frontier": sudoku_frontier,
        },
        "graph_coloring_10_audit": gc10_res,
    }
    (out_dir / "published_ebr_vs_trm_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[BLC-16 Published Audit] Done in {summary['elapsed_seconds']:.1f}s -> {out_dir / 'published_ebr_vs_trm_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
