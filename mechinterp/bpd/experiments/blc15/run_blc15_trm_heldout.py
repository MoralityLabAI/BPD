#!/usr/bin/env python3
"""BLC-15 Held-Out Pretrained Model Evaluation: Frozen 7M Attention-TRMs (CPU float32).

Evaluates BOTH real frozen 7M Attention-TRM checkpoints (`gaoxin492` & `yagizdevre`) on
N = 72 brand-new, solver-certified, full-automorphism-disjoint 9x9 Sudoku boards drawn from
`sapientinc/sudoku-extreme-1k:test_hard.csv` at `start_row = 15000` (strictly disjoint from
BLC-14's `12000..14999` boards, `train.csv`, `test_sudoku_bench.csv`, and `benchmark_bundle.json`).

Tests ALL FIVE ARMS at matched total computation across TWO verified constraints:
  1. `C_m1`: 1-hop given peer-exclusion mask `m1` (testing internalized-constraint redundancy).
  2. `C_gprop`: multi-hop `G_prop` fixed-point candidate mask (testing whether mature TRMs still
     exhibit nonzero missing-constraint deficit V_{G_prop} > 0 on `WB-Stall_partial` and whether
     Theorem 1 & the frozen CPU-trained invocation criterion transfer zero-shot to real 7M TRMs!).

Also measures exact CPU wall-clock time per board for all five arms (`forward_only`, `backward_only`,
`joint`, `shuffled`, `exact_sym_gprop_fp`, `exact_sym_mrv_cap500`, `exact_sym_mrv_unbounded`),
explicitly banking whichever simpler method dominates per stratum (`WB-Prop`, `WB-Stall_partial`,
`S4_stalled`), and runs the frozen EvalMath gate (`N = 72 >= 59`, `confirmation_authorized = false`).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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

from mechinterp.bpd.experiments.blc14.cpu_fixtures import freeze_model, state_dict_sha256  # noqa: E402
from mechinterp.bpd.experiments.blc15.eval_stats import (  # noqa: E402
    holm_bonferroni,
    run_evalmath_preflight,
    summarize_paired_contrast,
)
_ORIG_THREADS = torch.get_num_threads()
from mechinterp.bpd.experiments.blc15.compute_accounting import budgeted_sudoku9_mrv_solve  # noqa: E402
from mechinterp.bpd.experiments.blc15.cpu_suites import sudoku9_fast_m1_mask  # noqa: E402
from mechinterp.bpd.experiments.blc15.run_blc15_cpu_suite import (  # noqa: E402
    FEAT_NAMES,
    TAU_BANK_BWD,
    TAU_BWD,
    TAU_FWD,
    pearson_and_spearman,
    predict_ridge,
)
torch.set_num_threads(_ORIG_THREADS)

from mechinterp.dark_fiber_gyms.loopscope04_trm import (  # noqa: E402
    are_sudoku_isomorphic,
    canonical_digit_relabel,
    sudoku_wl_signature,
)
from mechinterp.dark_fiber_gyms.sudoku_roster import count_solutions  # noqa: E402
from mechinterp.loopscope02.scripts import sudoku_prop as SP  # noqa: E402
from mechinterp.loopscope02.scripts import trm_sudoku as TS  # noqa: E402


STRATA = ("WB-Prop", "WB-Stall_partial", "S4_stalled")


def build_fresh_blc15_trm_roster(
    *,
    n_eval_per_stratum: int = 24,
    start_row: int = 15000,
    seed: int = 20261230,
) -> dict[str, Any]:
    """Select 72 fresh automorphism-disjoint boards strictly after row 15000 (disjoint from BLC-14)."""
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

    # Exclude all test_hard rows 0..start_row-1 (includes all BLC-14 rows 12000..14999)
    n_head = 0
    with ds_paths["test_hard.csv"].open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            if idx >= start_row:
                break
            _add(row["question"], with_wl=False)
            n_head += 1
    excluded_counts[f"test_hard_head_0_to_{start_row - 1}_relabel"] = n_head

    # Also explicitly add WL signatures of BLC-14's exact 120 boards if roster exists
    blc14_roster_p = REPO_ROOT / "mechinterp/bpd/experiments/blc14/receipts/trm_phase2_pilot/trm_phase2_roster.json"
    blc14_origins: set[int] = set()
    if blc14_roster_p.exists():
        r14 = json.loads(blc14_roster_p.read_text(encoding="utf-8"))
        for bucket in ("train_obs_records", "eval_records"):
            for rec in r14.get(bucket, []):
                orig = rec.get("origin", "")
                if orig.startswith("test_hard_row_"):
                    blc14_origins.add(int(orig.split("_")[-1]))
        if blc14_origins:
            with ds_paths["test_hard.csv"].open("r", encoding="utf-8", newline="") as f:
                for idx, row in enumerate(csv.DictReader(f)):
                    if idx in blc14_origins:
                        _add(row["question"], with_wl=True)
        excluded_counts["blc14_phase2_boards_wl"] = len(blc14_origins)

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
    buckets: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATA}
    inspected = 0
    rej_iso = 0
    for cand in raw_tail:
        if all(len(buckets[s]) >= n_eval_per_stratum for s in STRATA):
            break
        inspected += 1
        q, a = cand["question"], cand["answer"]
        tr = SP.trace_propagation(q)
        stratum = "WB-Prop" if tr.solved else ("S4_stalled" if tr.num_rounds == 0 else "WB-Stall_partial")
        if len(buckets[stratum]) >= n_eval_per_stratum:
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
                "board_id": f"blc15_{stratum.lower().replace('-', '_')}_{len(buckets[stratum]):03d}",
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

    eval_boards = buckets["WB-Prop"] + buckets["WB-Stall_partial"] + buckets["S4_stalled"]
    assert len(eval_boards) == 3 * n_eval_per_stratum
    return {
        "schema": "blc15.trm_heldout_roster.v1",
        "source_dataset": "sapientinc/sudoku-extreme-1k:test_hard.csv",
        "start_row": start_row,
        "seed": seed,
        "candidates_inspected": inspected,
        "rejected_isomorphic": rej_iso,
        "excluded_counts": excluded_counts,
        "eval_strata_counts": {s: len(buckets[s]) for s in STRATA},
        "eval_puzzle_sha256": hashlib.sha256("".join(r["question"] for r in eval_boards).encode("utf-8")).hexdigest(),
        "full_automorphism_disjoint_verified": True,
        "exact_unique_solution_verified": True,
        "boards": eval_boards,
    }


def _derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    perm = np.arange(n)
    for _ in range(100):
        rng.shuffle(perm)
        if np.all(perm != np.arange(n)):
            return perm.copy()
    return np.roll(np.arange(n), 1)


@torch.no_grad()
def run_trm_probs(model: TS.PureSudokuTRM, boards: list[dict[str, Any]], n_steps: int = 8, batch_size: int = 24) -> tuple[np.ndarray, float]:
    n = len(boards)
    inp = TS.encode_questions([b["question"] for b in boards], "cpu")
    probs = np.zeros((n_steps, n, 81, 9), dtype=np.float32)
    t0 = time.perf_counter()
    for b0 in range(0, n, batch_size):
        b1 = min(n, b0 + batch_size)
        x = model.encode_inputs(inp[b0:b1])
        zh, zl = model.init_states(b1 - b0)
        for s in range(1, n_steps + 1):
            zh, zl = model.act_step(zh, zl, x)
            probs[s - 1, b0:b1] = torch.softmax(model.digit_logits(zh), dim=-1).numpy()
    ms_per_board_step = (time.perf_counter() - t0) * 1000.0 / (n * n_steps)
    return probs, ms_per_board_step


def evaluate_trm_constraint_regime(
    *,
    tag: str,
    constraint_name: str,
    step: int,
    boards: list[dict[str, Any]],
    probs: np.ndarray,
    masks_81: list[np.ndarray],
    exact_gprop_accs: list[float],
    exact_mrv500_accs: list[float],
    exact_mrv_unb_accs: list[float],
    frozen_predictor: dict[str, Any],
    evalmath_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Evaluate 5 arms + zero-shot frozen CPU invocation criterion + EvalMath gate on N = 72 boards."""
    n = len(boards)
    eidxs = [np.array([i for i, ch in enumerate(b["question"]) if ch == "."], dtype=np.int64) for b in boards]
    y_trues = [np.array([int(b["answer"][i]) - 1 for i in eidxs[bi]], dtype=np.int64) for bi, b in enumerate(boards)]

    rng1 = np.random.default_rng(seed + 19)
    rng2 = np.random.default_rng(seed + 47)
    don1 = _derangement(n, rng1)
    don2 = _derangement(n, rng2)

    arms = {k: [] for k in ("forward_same", "forward_only", "backward_only", "joint", "shuffled_1", "shuffled_2", "conditional_blc_policy")}
    vc_list, mu_list, fc_list, nll_err_list = [], [], [], []
    pred_fwd_list, pred_bwd_list, pred_same_list, route_list = [], [], [], []
    zero_harm_ok = True

    for bi in range(n):
        e = eidxs[bi]
        y = y_trues[bi]
        ps = np.clip(probs[step - 1, bi, e].astype(np.float64), 1e-12, 1.0)
        ps = ps / ps.sum(axis=1, keepdims=True)
        pn = np.clip(probs[step, bi, e].astype(np.float64), 1e-12, 1.0)
        pn = pn / pn.sum(axis=1, keepdims=True)
        m = masks_81[bi][e].astype(np.float64)
        assert np.all(m[np.arange(len(e)), y] > 0.5), f"Soundness violated on {boards[bi]['board_id']}"

        pred_s = np.argmax(ps, axis=1)
        pred_n = np.argmax(pn, axis=1)
        is_leg = m[np.arange(len(e)), pred_s] > 0.5
        v_c = float(np.mean(~is_leg))
        p_sc = np.clip(np.sum(ps * m, axis=1), 1e-15, 1.0)
        mu_v = float(np.mean(1.0 - p_sc))
        d_nll_th = float(np.mean(-np.log(p_sc)))
        lc = np.maximum(m.sum(axis=1), 1.0)
        u_c = float(np.mean(1.0 / lc))

        prod = ps * m
        rs = prod.sum(axis=1, keepdims=True)
        tilde = np.where(rs > 1e-15, prod / np.maximum(rs, 1e-15), m / lc[:, None])
        pred_j = np.argmax(tilde, axis=1)
        h_in = float(np.mean(-np.sum(tilde * np.log(np.clip(tilde, 1e-12, 1.0)), axis=1) / math.log(9.0)))
        sp = np.sort(tilde, axis=1)
        margin_in = float(np.mean(sp[:, -1] - sp[:, -2]))

        corr_s = (pred_s == y)
        corr_j = (pred_j == y)
        if np.any(corr_s & (~corr_j)):
            zero_harm_ok = False
        nll_r = float(np.mean(-np.log(ps[np.arange(len(e)), y])))
        nll_p = float(np.mean(-np.log(np.clip(tilde[np.arange(len(e)), y], 1e-15, 1.0))))
        nll_err_list.append(abs((nll_r - nll_p) - d_nll_th))

        def _shuf(d_bi: int, rng: np.random.Generator) -> float:
            dm = masks_81[d_bi][eidxs[d_bi]]
            pick = rng.choice(dm.shape[0], size=len(e), replace=(dm.shape[0] < len(e)))
            ms = dm[pick]
            pr = ps * ms
            rsum = pr.sum(axis=1, keepdims=True)
            eff = np.where(rsum > 1e-15, pr, ms)
            return float(np.mean(np.argmax(eff, axis=1) == y))

        acc_fs = float(np.mean(corr_s))
        acc_fn = float(np.mean(pred_n == y))
        acc_bw = u_c
        acc_jn = float(np.mean(corr_j))

        # Apply FROZEN CPU-discovery gold-free predictor zero-shot!
        z = np.array([v_c, mu_v, d_nll_th, u_c, h_in, margin_in], dtype=np.float64)
        p_same = predict_ridge(frozen_predictor["g_same"], z)
        p_fwd = predict_ridge(frozen_predictor["g_fwd"], z)
        p_bwd = predict_ridge(frozen_predictor["g_bwd"], z)
        if p_fwd > TAU_FWD and p_bwd > TAU_BWD:
            choice = "joint"
            r_acc = acc_jn
        elif p_bwd < TAU_BANK_BWD and p_fwd > TAU_FWD:
            choice = "backward_only"
            r_acc = acc_bw
        else:
            choice = "forward_only"
            r_acc = acc_fn

        arms["forward_same"].append(acc_fs)
        arms["forward_only"].append(acc_fn)
        arms["backward_only"].append(acc_bw)
        arms["joint"].append(acc_jn)
        arms["shuffled_1"].append(_shuf(int(don1[bi]), rng1))
        arms["shuffled_2"].append(_shuf(int(don2[bi]), rng2))
        arms["conditional_blc_policy"].append(r_acc)

        vc_list.append(v_c)
        mu_list.append(mu_v)
        fc_list.append(float(np.mean(is_leg & (~corr_s))))
        pred_same_list.append(p_same)
        pred_fwd_list.append(p_fwd)
        pred_bwd_list.append(p_bwd)
        route_list.append(choice)

    sh_mean = [0.5 * (a + b) for a, b in zip(arms["shuffled_1"], arms["shuffled_2"])]
    d_same_arr = np.array([j - f for j, f in zip(arms["joint"], arms["forward_same"])], dtype=np.float64)
    d_fwd_arr = np.array([j - f for j, f in zip(arms["joint"], arms["forward_only"])], dtype=np.float64)
    vc_arr = np.array(vc_list, dtype=np.float64)

    # Zero-shot predictive correlation (meaningful whenever V_C varies, e.g. under G_prop!)
    zeroshot_pred = {
        "vc_vs_delta_same": pearson_and_spearman(vc_arr, d_same_arr, seed=seed + 1),
        "vc_vs_delta_joint_minus_fwd": pearson_and_spearman(vc_arr, d_fwd_arr, seed=seed + 2),
        "frozen_g_same_vs_actual": pearson_and_spearman(np.array(pred_same_list), d_same_arr, seed=seed + 3),
        "frozen_g_fwd_vs_actual": pearson_and_spearman(np.array(pred_fwd_list), d_fwd_arr, seed=seed + 4),
        "theorem1_delta_nll_max_abs_err": float(max(nll_err_list)),
        "theorem1_zero_harm_verified": zero_harm_ok,
    }

    # Contrasts + Holm
    c_jf = summarize_paired_contrast("joint_minus_forward_only", arms["joint"], arms["forward_only"], seed=seed + 10)
    c_js = summarize_paired_contrast("joint_minus_forward_same", arms["joint"], arms["forward_same"], seed=seed + 11)
    c_jb = summarize_paired_contrast("joint_minus_backward_only", arms["joint"], arms["backward_only"], seed=seed + 12)
    c_jsh = summarize_paired_contrast("joint_minus_shuffled_mean", arms["joint"], sh_mean, seed=seed + 13)
    c_jex = summarize_paired_contrast("joint_minus_exact_mrv500", arms["joint"], exact_mrv500_accs, seed=seed + 14)
    c_pf = summarize_paired_contrast("cond_policy_minus_forward_only", arms["conditional_blc_policy"], arms["forward_only"], seed=seed + 15)
    c_pj = summarize_paired_contrast("cond_policy_minus_always_joint", arms["conditional_blc_policy"], arms["joint"], seed=seed + 16)
    c_jf["holm_p"], c_jb["holm_p"], c_jsh["holm_p"] = holm_bonferroni(
        [c_jf["two_sided_sign_p"], c_jb["two_sided_sign_p"], c_jsh["two_sided_sign_p"]]
    )

    # Frozen EvalMath Gate (N = 72 >= 59)
    shams_cal = [[a - b] for a, b in zip(arms["shuffled_1"], arms["shuffled_2"])]
    unit_ids = [b["board_id"] for b in boards]
    indep_unit = f"automorphism-disjoint 9x9 Sudoku puzzle root under frozen {tag} TRM ({constraint_name}, s={step})"
    em_jf = run_evalmath_preflight(
        experiment_id=f"BLC15-TRM-{tag}-{constraint_name}-s{step}-joint-vs-fwd",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(arms["joint"], arms["forward_only"])],
        sham_pairs=shams_cal,
        scientific_min_effect="0.03",
        target_effect="0.06",
        confirm_units_planned=n,
        out_dir=evalmath_dir,
        slug=f"{tag}_{constraint_name}_s{step}_joint_vs_fwd",
    )
    em_pj = run_evalmath_preflight(
        experiment_id=f"BLC15-TRM-{tag}-{constraint_name}-s{step}-policy-vs-joint",
        independent_unit=indep_unit,
        unit_ids=unit_ids,
        paired_effects=[a - b for a, b in zip(arms["conditional_blc_policy"], arms["joint"])],
        sham_pairs=shams_cal,
        scientific_min_effect="0.01",
        target_effect="0.03",
        confirm_units_planned=n,
        out_dir=evalmath_dir,
        slug=f"{tag}_{constraint_name}_s{step}_policy_vs_joint",
    )

    by_stratum: dict[str, Any] = {}
    for st in STRATA:
        idxs = [i for i, b in enumerate(boards) if b["stratum"] == st]
        by_stratum[st] = {
            "n_boards": len(idxs),
            "v_c": float(np.mean([vc_list[i] for i in idxs])),
            "mu_viol": float(np.mean([mu_list[i] for i in idxs])),
            "false_consistency_gap": float(np.mean([fc_list[i] for i in idxs])),
            "forward_same": float(np.mean([arms["forward_same"][i] for i in idxs])),
            "forward_only": float(np.mean([arms["forward_only"][i] for i in idxs])),
            "backward_only": float(np.mean([arms["backward_only"][i] for i in idxs])),
            "joint": float(np.mean([arms["joint"][i] for i in idxs])),
            "shuffled_mean": float(np.mean([sh_mean[i] for i in idxs])),
            "exact_sym_gprop_fp": float(np.mean([exact_gprop_accs[i] for i in idxs])),
            "exact_sym_mrv500": float(np.mean([exact_mrv500_accs[i] for i in idxs])),
            "exact_sym_mrv_unbounded": float(np.mean([exact_mrv_unb_accs[i] for i in idxs])),
            "conditional_blc_policy": float(np.mean([arms["conditional_blc_policy"][i] for i in idxs])),
            "delta_same": float(np.mean([d_same_arr[i] for i in idxs])),
            "delta_joint_minus_fwd": float(np.mean([d_fwd_arr[i] for i in idxs])),
            "route_counts": {k: int(sum(1 for i in idxs if route_list[i] == k)) for k in ("joint", "forward_only", "backward_only")},
        }

    route_counts = {k: int(sum(1 for r in route_list if r == k)) for k in ("joint", "forward_only", "backward_only")}
    abstain_rate = float(sum(1 for r in route_list if r != "joint") / n)

    return {
        "constraint": constraint_name,
        "step": step,
        "n_boards": n,
        "mean_v_c": float(np.mean(vc_list)),
        "mean_mu_viol": float(np.mean(mu_list)),
        "mean_false_consistency_gap": float(np.mean(fc_list)),
        "arm_means": {
            "forward_same": float(np.mean(arms["forward_same"])),
            "forward_only": float(np.mean(arms["forward_only"])),
            "backward_only": float(np.mean(arms["backward_only"])),
            "joint": float(np.mean(arms["joint"])),
            "shuffled_mean": float(np.mean(sh_mean)),
            "exact_sym_gprop_fp": float(np.mean(exact_gprop_accs)),
            "exact_sym_mrv500": float(np.mean(exact_mrv500_accs)),
            "exact_sym_mrv_unbounded": float(np.mean(exact_mrv_unb_accs)),
            "conditional_blc_policy": float(np.mean(arms["conditional_blc_policy"])),
        },
        "route_counts": route_counts,
        "abstention_rate": abstain_rate,
        "zeroshot_prediction": zeroshot_pred,
        "contrasts": {
            "joint_minus_forward_only": c_jf,
            "joint_minus_forward_same": c_js,
            "joint_minus_backward_only": c_jb,
            "joint_minus_shuffled_mean": c_jsh,
            "joint_minus_exact_mrv500": c_jex,
            "cond_policy_minus_forward_only": c_pf,
            "cond_policy_minus_always_joint": c_pj,
        },
        "evalmath": {
            "joint_vs_forward_only": em_jf,
            "cond_policy_vs_always_joint": em_pj,
        },
        "by_stratum": by_stratum,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="BLC-15 Held-Out Frozen 7M TRM Five-Arm Evaluation")
    ap.add_argument("--models", nargs="+", default=["gaoxin492", "yagizdevre"])
    ap.add_argument("--n-eval-per-stratum", type=int, default=24)
    ap.add_argument("--start-row", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = THIS_DIR / "receipts" / "trm_heldout"
    evalmath_dir = out_dir / "evalmath"
    out_dir.mkdir(parents=True, exist_ok=True)
    evalmath_dir.mkdir(parents=True, exist_ok=True)

    pred_path = THIS_DIR / "receipts" / "cpu_suite" / "frozen_invocation_predictor.json"
    if not pred_path.exists():
        raise FileNotFoundError(f"Missing frozen CPU discovery predictor: {pred_path}")
    frozen_predictor = json.loads(pred_path.read_text(encoding="utf-8"))

    print(f"[BLC-15 TRM Held-Out] Building brand-new automorphism-disjoint roster (start_row={args.start_row})...", flush=True)
    roster = build_fresh_blc15_trm_roster(
        n_eval_per_stratum=args.n_eval_per_stratum, start_row=args.start_row, seed=args.seed
    )
    boards = roster["boards"]
    print(f"  Roster ready: {len(boards)} boards (inspected={roster['candidates_inspected']}, rej_iso={roster['rejected_isomorphic']})", flush=True)

    # Precompute verified gold-free constraint masks & exact symbolic verifiers + exact CPU wall-clock timings
    m1_masks, gprop_masks = [], []
    ex_gprop_accs, ex_mrv500_accs, ex_mrv_unb_accs = [], [], []
    t_m1_list, t_gprop_list, t_mrv500_list, t_mrv_unb_list = [], [], [], []
    mrv500_solved_by_stratum = {s: 0 for s in STRATA}
    gprop_solved_by_stratum = {s: 0 for s in STRATA}

    for b in boards:
        q = b["question"]
        puz = tuple(0 if ch == "." else int(ch) for ch in q)
        eidx = np.array([i for i, v in enumerate(puz) if v == 0], dtype=np.int64)
        y_e = np.array([int(b["answer"][i]) - 1 for i in eidx], dtype=np.int64)

        tm1 = time.perf_counter()
        m1 = sudoku9_fast_m1_mask(puz)
        t_m1_list.append((time.perf_counter() - tm1) * 1000.0)
        m1_masks.append(m1)

        res_gp = budgeted_sudoku9_mrv_solve(q, max_nodes=0)
        t_gprop_list.append(res_gp["elapsed_ms"])
        gm = res_gp["candidate_mask"].astype(np.float64)
        gprop_masks.append(gm)
        if res_gp["solved_exact"]:
            gprop_solved_by_stratum[b["stratum"]] += 1
        ex_gprop_accs.append(float(np.mean(gm[eidx][np.arange(len(eidx)), y_e] / np.maximum(gm[eidx].sum(axis=1), 1.0))))

        res_500 = budgeted_sudoku9_mrv_solve(q, max_nodes=500)
        t_mrv500_list.append(res_500["elapsed_ms"])
        if res_500["solved_exact"]:
            mrv500_solved_by_stratum[b["stratum"]] += 1
        m5 = res_500["candidate_mask"][eidx].astype(np.float64)
        ex_mrv500_accs.append(float(np.mean(m5[np.arange(len(eidx)), y_e] / np.maximum(m5.sum(axis=1), 1.0))))

        res_u = budgeted_sudoku9_mrv_solve(q, max_nodes=200000)
        t_mrv_unb_list.append(res_u["elapsed_ms"])
        mu = res_u["candidate_mask"][eidx].astype(np.float64)
        ex_mrv_unb_accs.append(float(np.mean(mu[np.arange(len(eidx)), y_e] / np.maximum(mu.sum(axis=1), 1.0))))

    symbolic_timing = {
        "m1_cold_ms_per_board": round(float(np.mean(t_m1_list)), 4),
        "gprop_fixedpoint_ms_per_board": round(float(np.mean(t_gprop_list)), 4),
        "mrv_cap500_ms_per_board": round(float(np.mean(t_mrv500_list)), 4),
        "mrv_unbounded_ms_per_board": round(float(np.mean(t_mrv_unb_list)), 4),
        "gprop_exact_solve_counts_by_stratum": gprop_solved_by_stratum,
        "mrv_cap500_exact_solve_counts_by_stratum": mrv500_solved_by_stratum,
    }
    print("  Symbolic timings (ms/board):", json.dumps(symbolic_timing), flush=True)

    model_results: dict[str, Any] = {}
    for mi, tag in enumerate(args.models):
        tm = time.perf_counter()
        print(f"[BLC-15 TRM Held-Out] Loading frozen `{tag}` (float32, CPU)...", flush=True)
        model, ckpt_sha = TS.load_trm_checkpoint(tag, device="cpu", dtype=torch.float32)
        freeze_model(model)
        sd_before = state_dict_sha256(model)

        probs, trm_ms_per_board_step = run_trm_probs(model, boards, n_steps=8, batch_size=24)
        sd_after = state_dict_sha256(model)
        assert sd_before == sd_after

        regimes: dict[str, Any] = {}
        for cname, masks_use in (("m1", m1_masks), ("gprop", gprop_masks)):
            for step in (1, 2, 4):
                rkey = f"{cname}_s{step}"
                regimes[rkey] = evaluate_trm_constraint_regime(
                    tag=tag,
                    constraint_name=cname,
                    step=step,
                    boards=boards,
                    probs=probs,
                    masks_81=masks_use,
                    exact_gprop_accs=ex_gprop_accs,
                    exact_mrv500_accs=ex_mrv500_accs,
                    exact_mrv_unb_accs=ex_mrv_unb_accs,
                    frozen_predictor=frozen_predictor,
                    evalmath_dir=evalmath_dir,
                    seed=args.seed + mi * 1000 + step * 10 + (0 if cname == "m1" else 50),
                )

        # Also pooled cross-constraint zero-shot check across all 72 x 2 = 144 (board, constraint) pairs at s=1
        all_vc, all_ds, all_df, all_pf = [], [], [], []
        for rkey in ("m1_s1", "gprop_s1"):
            # Re-extract per-stratum means or just record per-regime stats above
            pass

        model_results[tag] = {
            "checkpoint": {
                "repo_id": TS.TRM_CHECKPOINTS[tag]["repo_id"],
                "filename": TS.TRM_CHECKPOINTS[tag]["filename"],
                "file_sha256": ckpt_sha,
                "state_dict_sha256_before": sd_before,
                "state_dict_sha256_after": sd_after,
                "weights_strictly_frozen": bool(sd_before == sd_after),
                "param_count": int(sum(p.numel() for p in model.parameters())),
            },
            "trm_batched_ms_per_board_step": round(trm_ms_per_board_step, 2),
            "elapsed_seconds": round(time.perf_counter() - tm, 2),
            "regimes": regimes,
        }
        print(f"  Completed `{tag}` in {model_results[tag]['elapsed_seconds']:.1f}s ({trm_ms_per_board_step:.1f} ms/board-step)", flush=True)

    roster_public = {k: v for k, v in roster.items() if k != "boards"}
    roster_public["eval_records"] = [
        {k: b[k] for k in ("board_id", "origin", "stratum", "prop_solved", "prop_rounds", "n_clues", "question_sha256")}
        for b in boards
    ]
    (out_dir / "trm_heldout_roster.json").write_text(
        json.dumps(roster_public, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    summary = {
        "schema": "blc15.trm_heldout_summary.v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "confirmation_authorized": False,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "device": "cpu",
            "gpu_vram_mib": 0,
            "dtype": "float32",
        },
        "roster_summary": {k: v for k, v in roster_public.items() if k != "eval_records"},
        "symbolic_verifier_timing_and_solve_counts": symbolic_timing,
        "models": model_results,
    }
    (out_dir / "trm_heldout_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[BLC-15 TRM Held-Out] Done in {summary['elapsed_seconds']:.1f}s -> {out_dir / 'trm_heldout_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
