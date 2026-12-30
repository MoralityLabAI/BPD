#!/usr/bin/env python3
"""NTH-NEST-WIRE20-01: Multi-Seed CPU-Only Nth-Degree Nesting (`N = 1..4`) & TGR-OMEGA-20 Benchmark.

Hard Constraints Enforced in Code:
  - Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_initialized() == False`, `0.0 MiB` GPU VRAM).
  - `$0.00` paid compute; `sealed_confirm_reserved` `[1408001..1409999]` strictly unopened.
  - Exact `V_tot = 30` visit parity, identical `(A:16, B:8, M:4, K:2)` block histogram, `0.000%` within-gate
    parameter & FLOP parity, and bitwise-identical step-0 weights across all `N = 1, 2, 3, 4` arms.
  - Unmodified `EvalMath preflight.py --report --strict` executed read-only via subprocess (pinned SHA-256).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("KMP_BLOCKTIME", "0")

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

from diagnostics_nth import (
    TAU_MARGIN,
    analyze_mam02_frontier,
    assert_hygiene_no_local_paths,
    audit_model_geometry_and_early_exit,
    audit_nth_trajectory_transitions,
    bootstrap_mean_ci,
    compute_nth_centipede_transition_loss,
    holm_bonferroni,
    round6,
    run_unmodified_evalmath_preflight,
    summarize_paired_contrast,
)
from models_nth_nest import (
    NthModelConfig,
    StagecraftNthModel,
    core_levels_to_d4_blocks,
    count_unique_parameters,
    estimate_forward_flops_per_example,
    verify_nth_degree_parity,
)
from omega20_scheduler import solve_omega20_minimax_hierarchy
from stagecraft_nth import (
    ALL_CELLS,
    CORE_VISITS,
    D_TASK_VALUES,
    NUM_CLASSES,
    StagecraftNthWorld,
    build_quad,
    cell_id_str,
    encode_world_tokens,
    exact_solver,
    generate_split_datasets,
    generate_world,
    heterogeneous_delay_cadence,
    semantic_fingerprint,
)

RECEIPTS_DIR = THIS_DIR / "receipts"
EVALMATH_DIR = RECEIPTS_DIR / "evalmath"

# 9 main neural arms (plus exact_solver = 10 main arms)
MAIN_ARM_SPECS: dict[str, dict[str, Any]] = {
    "D1_flat": {
        "degree": 1,
        "gate_mode": "positive_isotropic_gate",
        "use_transition": True,
        "shuffle_transition": False,
        "lambda_henrici": 0.0,
        "output_only": False,
        "group": "degree_ladder",
    },
    "D2_nest": {
        "degree": 2,
        "gate_mode": "positive_isotropic_gate",
        "use_transition": True,
        "shuffle_transition": False,
        "lambda_henrici": 0.0,
        "output_only": False,
        "group": "degree_ladder",
    },
    "D3_nest": {
        "degree": 3,
        "gate_mode": "positive_isotropic_gate",
        "use_transition": True,
        "shuffle_transition": False,
        "lambda_henrici": 0.0,
        "output_only": False,
        "group": "degree_ladder",
    },
    "D4_nest": {
        "degree": 4,
        "gate_mode": "positive_isotropic_gate",
        "use_transition": True,
        "shuffle_transition": False,
        "lambda_henrici": 0.0,
        "output_only": False,
        "group": "degree_ladder",
    },
    "D4_ordinary_ce": {
        "degree": 4,
        "gate_mode": "positive_isotropic_gate",
        "use_transition": False,
        "shuffle_transition": False,
        "lambda_henrici": 0.0,
        "output_only": False,
        "group": "supervision_control",
    },
    "D4_shuffled_transition": {
        "degree": 4,
        "gate_mode": "positive_isotropic_gate",
        "use_transition": True,
        "shuffle_transition": True,
        "lambda_henrici": 0.0,
        "output_only": False,
        "group": "supervision_control",
    },
    "D4_signed_gate": {
        "degree": 4,
        "gate_mode": "signed_per_channel_gate",
        "use_transition": True,
        "shuffle_transition": False,
        "lambda_henrici": 0.0,
        "output_only": False,
        "group": "gate_geometry",
    },
    "D4_henrici_reg": {
        "degree": 4,
        "gate_mode": "positive_isotropic_gate",
        "use_transition": True,
        "shuffle_transition": False,
        "lambda_henrici": 0.08,
        "output_only": False,
        "group": "henrici_reg",
    },
    "output_only_baseline": {
        "degree": 4,
        "gate_mode": "positive_isotropic_gate",
        "use_transition": False,
        "shuffle_transition": False,
        "lambda_henrici": 0.0,
        "output_only": True,
        "group": "baseline",
    },
}


def _derangement_perm(bsz: int, gen: torch.Generator) -> torch.Tensor:
    if bsz <= 1:
        return torch.arange(bsz, dtype=torch.long)
    perm = torch.randperm(bsz, generator=gen)
    if (perm == torch.arange(bsz, dtype=torch.long)).any():
        perm = torch.roll(torch.arange(bsz, dtype=torch.long), shifts=1)[perm]
        if (perm == torch.arange(bsz, dtype=torch.long)).any():
            perm = torch.roll(torch.arange(bsz, dtype=torch.long), shifts=1)
    return perm


def _compute_brier_and_ece(logits: np.ndarray, targets: np.ndarray, n_bins: int = 10) -> tuple[np.ndarray, float, float]:
    """Return per-example (1 - Brier), mean (1 - Brier), and 10-bin ECE."""
    z = np.asarray(logits, dtype=np.float64)
    z = z - np.max(z, axis=-1, keepdims=True)
    probs = np.exp(z)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    n, k = probs.shape
    onehot = np.zeros((n, k), dtype=np.float64)
    onehot[np.arange(n), targets] = 1.0
    brier_per_ex = np.sum((probs - onehot) ** 2, axis=-1) / 2.0  # bounded in [0, 1]
    assurance = 1.0 - brier_per_ex
    confs = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    accs = (preds == targets).astype(np.float64)
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        if mask.any():
            ece += (float(mask.sum()) / float(n)) * abs(float(accs[mask].mean()) - float(confs[mask].mean()))
    return assurance, float(assurance.mean()), float(ece)


def _train_and_eval_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Isolated single-thread CPU worker training and auditing one (arm, seed)."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    assert not torch.cuda.is_initialized(), "HARD CONSTRAINT: CUDA must not initialize in worker!"

    arm_name: str = payload["arm_name"]
    spec: dict[str, Any] = payload["spec"]
    seed: int = int(payload["seed"])
    steps: int = int(payload["steps"])
    batch_size: int = int(payload["batch_size"])
    lr: float = float(payload["lr"])
    weight_decay: float = float(payload["weight_decay"])
    lambda_trans: float = float(payload["lambda_trans"])
    cfg = NthModelConfig(**payload["model_cfg"])
    custom_schedule = tuple(payload["custom_schedule"]) if payload.get("custom_schedule") else None

    tr_tok = torch.from_numpy(payload["train_tokens"])
    tr_t = torch.from_numpy(payload["train_level_targets"])
    tr_lv = torch.from_numpy(payload["train_core_levels"])
    tr_y = tr_t[:, -1, 3]
    n_tr = tr_tok.shape[0]

    dev_orig = torch.from_numpy(payload["dev_orig"])
    dev_flip = torch.from_numpy(payload["dev_flip"])
    dev_rw = torch.from_numpy(payload["dev_rw"])
    dev_frw = torch.from_numpy(payload["dev_frw"])
    dev_t_orig = payload["dev_orig_level_targets"]  # [N_dev, 30, 4]
    dev_lv_orig = payload["dev_orig_core_levels"]   # [N_dev, 30]
    y_orig = payload["y_orig"]
    y_flip = payload["y_flip"]
    y_rw = payload["y_rw"]
    y_frw = payload["y_frw"]

    model = StagecraftNthModel(
        int(spec["degree"]),
        gate_mode=str(spec["gate_mode"]),
        output_only=bool(spec["output_only"]),
        custom_core_schedule=custom_schedule,
        cfg=cfg,
    )
    init_sha = model.reset_parameters_deterministic(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    use_trans = bool(spec["use_transition"])
    shuffle_trans = bool(spec["shuffle_transition"])
    lambda_henrici = float(spec["lambda_henrici"])
    warmup_steps = max(1, min(30, steps // 15))

    gen = torch.Generator(device="cpu").manual_seed(seed * 7919 + 17)
    t0 = time.perf_counter()
    last_loss = 0.0
    last_ce = 0.0
    last_tr = 0.0
    last_hen = 0.0

    model.train()
    for step in range(1, steps + 1):
        if step <= warmup_steps:
            cur_lr = lr * (step / float(warmup_steps))
        else:
            prog = (step - warmup_steps) / float(max(1, steps - warmup_steps))
            cur_lr = 1e-4 + 0.5 * (lr - 1e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_tr, (batch_size,), generator=gen)
        out = model(tr_tok[idx], return_all_visits=use_trans)
        loss_ce = F.cross_entropy(out["final_logits"], tr_y[idx])
        loss = loss_ce
        tr_val = 0.0
        if use_trans:
            sperm = _derangement_perm(batch_size, gen) if shuffle_trans else None
            loss_tr, _ = compute_nth_centipede_transition_loss(
                out["visit_logits"],
                tr_t[idx],
                tr_lv[idx],
                tau=TAU_MARGIN,
                shuffle_targets=shuffle_trans,
                shuffle_perm=sperm,
            )
            loss = loss + lambda_trans * loss_tr
            tr_val = float(loss_tr.item())
        hen_val = 0.0
        if lambda_henrici > 0.0:
            loss_h = model.compute_henrici_commutator_loss()
            loss = loss + lambda_henrici * loss_h
            hen_val = float(loss_h.item())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step == steps:
            last_loss = float(loss.item())
            last_ce = float(loss_ce.item())
            last_tr = tr_val
            last_hen = hen_val

    train_secs = time.perf_counter() - t0
    model.eval()

    # Exact timed inference on all 4-way dev quads
    n_dev = dev_orig.shape[0]
    with torch.no_grad():
        # Warmup one batch for stable CPU timing
        _ = model(dev_orig[:8], return_all_visits=False)
        t_inf0 = time.perf_counter()
        out_orig = model(dev_orig, return_all_visits=True)
        out_flip = model(dev_flip, return_all_visits=False)
        out_rw = model(dev_rw, return_all_visits=False)
        out_frw = model(dev_frw, return_all_visits=False)
        inf_ms_total = (time.perf_counter() - t_inf0) * 1000.0
        ms_per_quad = inf_ms_total / float(n_dev)

        lo = out_orig["final_logits"].cpu().numpy()
        lf = out_flip["final_logits"].cpu().numpy()
        lrw = out_rw["final_logits"].cpu().numpy()
        lfrw = out_frw["final_logits"].cpu().numpy()
        vl_orig = torch.stack(out_orig["visit_logits"], dim=1).cpu().numpy()  # [N_dev, V, 4, 4]

    po = np.argmax(lo, axis=-1)
    pf = np.argmax(lf, axis=-1)
    prw = np.argmax(lrw, axis=-1)
    pfrw = np.argmax(lfrw, axis=-1)

    orig_ok = (po == y_orig).astype(np.float64)
    flip_ok = (pf == y_flip).astype(np.float64)
    rw_ok = (prw == y_rw).astype(np.float64)
    frw_ok = (pfrw == y_frw).astype(np.float64)
    quad_exact = (orig_ok * flip_ok * rw_ok * frw_ok).astype(np.float64)
    cf_pair = (orig_ok * flip_ok).astype(np.float64)
    rw_cons = (po == prw).astype(np.float64)

    assur_o, mean_assur_o, ece_o = _compute_brier_and_ece(lo, y_orig)
    assur_f, _, _ = _compute_brier_and_ece(lf, y_flip)
    assur_r, _, _ = _compute_brier_and_ece(lrw, y_rw)
    assur_fr, _, _ = _compute_brier_and_ece(lfrw, y_frw)
    quad_assurance = 0.25 * (assur_o + assur_f + assur_r + assur_fr)

    # Multi-level Centipede transition audit
    trans_audit = audit_nth_trajectory_transitions(vl_orig, dev_t_orig, dev_lv_orig, tau=TAU_MARGIN)

    # Spectral / Schur / Henrici / live Jacobian / discrete p-curvature Psi_p / certified early-exit audit
    geom_audit = None
    if bool(payload.get("run_geometry_audit", True)) and not bool(spec["output_only"]):
        geom_audit = audit_model_geometry_and_early_exit(model, dev_orig)

    assert not torch.cuda.is_initialized(), "CUDA initialized unexpectedly!"

    return {
        "arm_name": arm_name,
        "seed": seed,
        "degree": int(spec["degree"]),
        "gate_mode": str(spec["gate_mode"]),
        "unique_params": count_unique_parameters(model),
        "forward_flops": estimate_forward_flops_per_example(
            int(spec["degree"]), output_only=bool(spec["output_only"]), cfg=cfg
        ),
        "step0_sha256_prefix": init_sha[:16],
        "train_secs": round6(train_secs),
        "ms_per_quad": round6(ms_per_quad),
        "final_train_loss": round6(last_loss),
        "final_train_ce": round6(last_ce),
        "final_train_trans_loss": round6(last_tr),
        "final_train_henrici_loss": round6(last_hen),
        "orig_acc": round6(float(orig_ok.mean())),
        "quad_exact": round6(float(quad_exact.mean())),
        "cf_pair_exact": round6(float(cf_pair.mean())),
        "rewrite_consistency": round6(float(rw_cons.mean())),
        "orig_assurance_1m_brier": round6(mean_assur_o),
        "quad_assurance_1m_brier": round6(float(quad_assurance.mean())),
        "orig_ece": round6(ece_o),
        "per_root_orig_ok": orig_ok.tolist(),
        "per_root_quad_exact": quad_exact.tolist(),
        "per_root_quad_assurance": quad_assurance.tolist(),
        "per_root_ms_per_quad": [round6(ms_per_quad)] * n_dev,
        "centipede_audit": {
            k: v
            for k, v in trans_audit.items()
            if not k.startswith("per_example_")
        },
        "geometry_audit": geom_audit,
    }


def generate_omega20_heterogeneous_dataset(
    wave_levels: tuple[int, ...],
    *,
    train_roots: int = 800,
    dev_roots: int = 48,
) -> dict[str, Any]:
    """Generate disjoint 4-level Stagecraft worlds driven by a TGR-OMEGA-20 wave cadence.

    Uses strictly reserved sub-band inside `[1404501..1405999]` (train) and `[1407501..1407999]` (dev),
    completely disjoint from canonical splits AND strictly untouched from sealed `[1408001..1409999]`.
    """
    seen: set[str] = set()
    tr_toks, tr_targs, tr_lvls = [], [], []
    cur = 1_404_501
    while len(tr_toks) < train_roots:
        nuis = "low" if len(tr_toks) % 2 == 0 else "high"
        w = generate_world(
            cur,
            split="train",
            d_task=4,
            nuisance=nuis,
            root_id=f"om20_tr_{len(tr_toks):04d}",
            custom_core_levels=wave_levels,
        )
        cur += 1
        fp = semantic_fingerprint(w)
        if fp in seen:
            continue
        seen.add(fp)
        tok = encode_world_tokens(w)
        tr = exact_solver(tok)
        tr_toks.append(tok)
        tr_targs.append(tr.level_trajectories)
        tr_lvls.append(tr.core_levels)

    dev_quads = []
    cur = 1_407_501
    while len(dev_quads) < dev_roots:
        nuis = "low" if len(dev_quads) % 2 == 0 else "high"
        w = generate_world(
            cur,
            split="dev",
            d_task=4,
            nuisance=nuis,
            root_id=f"om20_dev_{len(dev_quads):04d}",
            custom_core_levels=wave_levels,
        )
        cur += 1
        fp = semantic_fingerprint(w)
        if fp in seen:
            continue
        seen.add(fp)
        dev_quads.append(build_quad(w))

    return {
        "train_tokens": np.stack(tr_toks, axis=0),
        "train_level_targets": np.asarray(tr_targs, dtype=np.int64),
        "train_core_levels": np.asarray(tr_lvls, dtype=np.int64),
        "dev_quads": dev_quads,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NTH-NEST-WIRE20-01 CPU Benchmark Runner")
    ap.add_argument("--smoke", action="store_true", help="Fast 1-seed D1..D4 smoke run")
    ap.add_argument("--seeds", type=int, nargs="+", default=[14001, 14002, 14003])
    ap.add_argument("--steps", type=int, default=650)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=5e-3)
    ap.add_argument("--lambda-trans", type=float, default=1.0)
    ap.add_argument("--train-roots-per-cell", type=int, default=450)
    ap.add_argument("--dev-roots-per-cell", type=int, default=18)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t_start = time.perf_counter()
    assert not torch.cuda.is_initialized(), "HARD CONSTRAINT: CUDA must never initialize!"

    cfg = NthModelConfig()
    parity = verify_nth_degree_parity(cfg)
    omega20_exact = solve_omega20_minimax_hierarchy()

    ds = generate_split_datasets(
        train_roots_per_cell=args.train_roots_per_cell,
        dev_roots_per_cell=args.dev_roots_per_cell,
    )
    dev_quads = ds["dev_quads"]
    n_dev = len(dev_quads)

    dev_orig = np.stack([q.orig_tokens for q in dev_quads], axis=0)
    dev_flip = np.stack([q.flip_tokens for q in dev_quads], axis=0)
    dev_rw = np.stack([q.rewrite_tokens for q in dev_quads], axis=0)
    dev_frw = np.stack([q.flip_rewrite_tokens for q in dev_quads], axis=0)
    dev_orig_t = np.asarray([q.orig_trace.level_trajectories for q in dev_quads], dtype=np.int64)
    dev_orig_lv = np.asarray([q.orig_trace.core_levels for q in dev_quads], dtype=np.int64)
    y_orig = np.asarray([q.orig_trace.final_ruling for q in dev_quads], dtype=np.int64)
    y_flip = np.asarray([q.flip_trace.final_ruling for q in dev_quads], dtype=np.int64)
    y_rw = np.asarray([q.rewrite_trace.final_ruling for q in dev_quads], dtype=np.int64)
    y_frw = np.asarray([q.flip_rewrite_trace.final_ruling for q in dev_quads], dtype=np.int64)
    d_arr = np.asarray([q.d_task for q in dev_quads], dtype=np.int64)
    nuis_arr = np.asarray([q.nuisance for q in dev_quads])
    root_ids = [q.root_id for q in dev_quads]

    # Benchmark exact_solver latency on dev quads
    t_ex0 = time.perf_counter()
    for q in dev_quads:
        _ = exact_solver(q.orig_tokens)
        _ = exact_solver(q.flip_tokens)
        _ = exact_solver(q.rewrite_tokens)
        _ = exact_solver(q.flip_rewrite_tokens)
    exact_ms_per_quad = (time.perf_counter() - t_ex0) * 1000.0 / float(n_dev)

    if args.smoke:
        seeds = [args.seeds[0]]
        arm_list = ["D1_flat", "D2_nest", "D3_nest", "D4_nest"]
        steps = min(args.steps, 550)
    else:
        seeds = list(args.seeds)
        arm_list = list(MAIN_ARM_SPECS.keys())
        steps = args.steps

    print(
        f"[NTH-NEST] Parity OK (within_gate={parity['max_param_diff_pct_positive_gate']}%, "
        f"global={parity['max_param_diff_pct_global']}%, flops={parity['max_flop_diff_pct']}%, "
        f"params={parity['models']['D4_pos']['unique_params']})",
        flush=True,
    )
    print(
        f"[NTH-NEST] Dataset: train={ds['manifest']['train_roots']} dev={n_dev} "
        f"({n_dev * 4} quad plays) | arms={len(arm_list)} x seeds={len(seeds)} | workers={args.workers}",
        flush=True,
    )

    jobs: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in arm_list:
            jobs.append(
                {
                    "arm_name": arm,
                    "spec": MAIN_ARM_SPECS[arm],
                    "seed": seed,
                    "steps": steps,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "lambda_trans": args.lambda_trans,
                    "model_cfg": asdict(cfg),
                    "train_tokens": ds["train_tokens"],
                    "train_level_targets": ds["train_level_targets"],
                    "train_core_levels": ds["train_core_levels"],
                    "dev_orig": dev_orig,
                    "dev_flip": dev_flip,
                    "dev_rw": dev_rw,
                    "dev_frw": dev_frw,
                    "dev_orig_level_targets": dev_orig_t,
                    "dev_orig_core_levels": dev_orig_lv,
                    "y_orig": y_orig,
                    "y_flip": y_flip,
                    "y_rw": y_rw,
                    "y_frw": y_frw,
                    "run_geometry_audit": not args.smoke,
                }
            )

    raw_results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as ex:
        futs = [ex.submit(_train_and_eval_worker, j) for j in jobs]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            raw_results.append(res)
            q_vec = np.asarray(res["per_root_quad_exact"])
            o_vec = np.asarray(res["per_root_orig_ok"])
            q_by_d = {d: round(float(q_vec[d_arr == d].mean()), 3) for d in D_TASK_VALUES}
            a_by_d = {d: round(float(o_vec[d_arr == d].mean()), 3) for d in D_TASK_VALUES}
            print(
                f"  [DONE] {res['arm_name']:22s} s={res['seed']} ({res['train_secs']:5.1f}s) "
                f"acc={res['orig_acc']:.3f} quad={res['quad_exact']:.3f} "
                f"acc_D={a_by_d} quad_D={q_by_d}",
                flush=True,
            )

    if args.smoke:
        print(f"[SMOKE COMPLETE] Total wall time: {time.perf_counter() - t_start:.1f}s", flush=True)
        return

    # -------------------------------------------------------------------------
    # Empirical TGR-OMEGA-20 Heterogeneous-Delay Wave Experiment (3 seeds x 2 arms)
    # -------------------------------------------------------------------------
    direct_counts = tuple(omega20_exact["schedules"]["omega20_direct_minimax"]["counts"])
    direct_wave_lvls = heterogeneous_delay_cadence(direct_counts)  # (3, 6, 9, 12)
    direct_wave_blocks = core_levels_to_d4_blocks(direct_wave_lvls)
    om_ds = generate_omega20_heterogeneous_dataset(direct_wave_lvls, train_roots=900, dev_roots=48)
    om_dq = om_ds["dev_quads"]
    om_orig = np.stack([q.orig_tokens for q in om_dq], axis=0)
    om_flip = np.stack([q.flip_tokens for q in om_dq], axis=0)
    om_rw = np.stack([q.rewrite_tokens for q in om_dq], axis=0)
    om_frw = np.stack([q.flip_rewrite_tokens for q in om_dq], axis=0)
    om_t = np.asarray([q.orig_trace.level_trajectories for q in om_dq], dtype=np.int64)
    om_lv = np.asarray([q.orig_trace.core_levels for q in om_dq], dtype=np.int64)
    om_yo = np.asarray([q.orig_trace.final_ruling for q in om_dq], dtype=np.int64)
    om_yf = np.asarray([q.flip_trace.final_ruling for q in om_dq], dtype=np.int64)
    om_yr = np.asarray([q.rewrite_trace.final_ruling for q in om_dq], dtype=np.int64)
    om_yfr = np.asarray([q.flip_rewrite_trace.final_ruling for q in om_dq], dtype=np.int64)

    om_jobs: list[dict[str, Any]] = []
    om_specs = [
        ("omega20_direct_wave", direct_wave_blocks),
        ("canonical_d4_on_omega20", None),
    ]
    for seed in seeds:
        for om_arm, sched_blk in om_specs:
            om_jobs.append(
                {
                    "arm_name": om_arm,
                    "spec": MAIN_ARM_SPECS["D4_nest"],
                    "seed": seed,
                    "steps": 450,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "lambda_trans": args.lambda_trans,
                    "model_cfg": asdict(cfg),
                    "custom_schedule": list(sched_blk) if sched_blk is not None else None,
                    "train_tokens": om_ds["train_tokens"],
                    "train_level_targets": om_ds["train_level_targets"],
                    "train_core_levels": om_ds["train_core_levels"],
                    "dev_orig": om_orig,
                    "dev_flip": om_flip,
                    "dev_rw": om_rw,
                    "dev_frw": om_frw,
                    "dev_orig_level_targets": om_t,
                    "dev_orig_core_levels": om_lv,
                    "y_orig": om_yo,
                    "y_flip": om_yf,
                    "y_rw": om_yr,
                    "y_frw": om_yfr,
                    "run_geometry_audit": False,
                }
            )

    om_results: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(om_jobs))) as ex:
        for res in ex.map(_train_and_eval_worker, om_jobs):
            om_results.append(res)
            print(
                f"  [OMEGA20] {res['arm_name']:24s} s={res['seed']} ({res['train_secs']:4.1f}s) "
                f"acc={res['orig_acc']:.3f} quad={res['quad_exact']:.3f}",
                flush=True,
            )

    # -------------------------------------------------------------------------
    # Aggregate Results across Seeds & Build Full 4x4 Matrix, Contrasts & MAM-02
    # -------------------------------------------------------------------------
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_list}
    for r in raw_results:
        by_arm[r["arm_name"]].append(r)
    for a in by_arm:
        by_arm[a].sort(key=lambda x: x["seed"])

    arm_summaries: dict[str, Any] = {}
    root_quad_by_arm: dict[str, np.ndarray] = {}
    root_orig_by_arm: dict[str, np.ndarray] = {}
    root_assur_by_arm: dict[str, np.ndarray] = {}
    root_ms_by_arm: dict[str, np.ndarray] = {}
    seed_quad_by_arm: dict[str, list[float]] = {}

    for arm in arm_list:
        runs = by_arm[arm]
        q_mat = np.asarray([r["per_root_quad_exact"] for r in runs], dtype=np.float64)    # [S, N_dev]
        o_mat = np.asarray([r["per_root_orig_ok"] for r in runs], dtype=np.float64)
        a_mat = np.asarray([r["per_root_quad_assurance"] for r in runs], dtype=np.float64)
        ms_mat = np.asarray([r["per_root_ms_per_quad"] for r in runs], dtype=np.float64)

        q_root = q_mat.mean(axis=0)
        o_root = o_mat.mean(axis=0)
        a_root = a_mat.mean(axis=0)
        ms_root = ms_mat.mean(axis=0)

        root_quad_by_arm[arm] = q_root
        root_orig_by_arm[arm] = o_root
        root_assur_by_arm[arm] = a_root
        root_ms_by_arm[arm] = ms_root
        seed_quad_by_arm[arm] = [float(r["quad_exact"]) for r in runs]

        q_ci = bootstrap_mean_ci(q_root, n_boot=10000, seed=1409001)
        o_ci = bootstrap_mean_ci(o_root, n_boot=10000, seed=1409002)

        by_d_task = {}
        for d in D_TASK_VALUES:
            m = d_arr == d
            d_q_ci = bootstrap_mean_ci(q_root[m], n_boot=5000, seed=1409100 + d)
            by_d_task[f"D{d}"] = {
                "n_roots": int(m.sum()),
                "orig_acc": round6(float(o_root[m].mean())),
                "quad_exact": round6(float(q_root[m].mean())),
                "quad_exact_95_ci": [round6(d_q_ci[0]), round6(d_q_ci[1])],
                "quad_assurance": round6(float(a_root[m].mean())),
                "per_seed_quad_exact": [round6(float(q_mat[s_i, m].mean())) for s_i in range(len(seeds))],
            }

        by_cell = {}
        for d, nuis in ALL_CELLS:
            m = (d_arr == d) & (nuis_arr == nuis)
            by_cell[cell_id_str(d, nuis)] = {
                "n_roots": int(m.sum()),
                "orig_acc": round6(float(o_root[m].mean())),
                "quad_exact": round6(float(q_root[m].mean())),
            }

        # Aggregate Centipede & geometry metrics across seeds
        cent_keys = [
            "overall_resolution_rate",
            "overall_preservation_rate",
            "overall_regression_rate",
            "net_progress_res_minus_reg",
            "retention_all_reg_preservation_rate",
            "premature_convergence_rate",
        ]
        cent_agg = {
            k: round6(float(np.mean([r["centipede_audit"][k] for r in runs if k in r["centipede_audit"]])))
            for k in cent_keys
            if all(k in r["centipede_audit"] for r in runs)
        }

        geom_runs = [r["geometry_audit"] for r in runs if r["geometry_audit"] is not None]
        geom_agg = None
        if geom_runs:
            geom_agg = {
                "mean_operator_henrici_delta_f": round6(float(np.mean([g["mean_operator_henrici_delta_f"] for g in geom_runs]))),
                "mean_operator_commutator_fro": round6(float(np.mean([g["mean_operator_commutator_fro"] for g in geom_runs]))),
                "mean_gate_neg_channel_frac": round6(float(np.mean([g["mean_gate_neg_channel_frac"] for g in geom_runs]))),
                "mean_gate_std": round6(float(np.mean([g["mean_gate_std"] for g in geom_runs]))),
                "composed_henrici_delta_f": round6(float(np.mean([g["composed_cycle_operator"]["henrici_delta_f"] for g in geom_runs]))),
                "composed_peak_overshoot": round6(float(np.mean([g["composed_cycle_operator"]["peak_overshoot_ratio"] for g in geom_runs]))),
                "live_jac_rho": round6(float(np.mean([g["live_outer_jacobian"]["mean_rho"] for g in geom_runs]))),
                "live_jac_op_norm": round6(float(np.mean([g["live_outer_jacobian"]["mean_op_norm"] for g in geom_runs]))),
                "live_jac_henrici_delta_f": round6(float(np.mean([g["live_outer_jacobian"]["mean_henrici_delta_f"] for g in geom_runs]))),
                "live_jac_rel_schur_shear": round6(float(np.mean([g["live_outer_jacobian"]["mean_rel_schur_shear"] for g in geom_runs]))),
                "live_jac_kreiss_peak_12": round6(float(np.mean([g["live_outer_jacobian"]["mean_kreiss_peak_12"] for g in geom_runs]))),
                "live_jac_overshoot_12": round6(float(np.mean([g["live_outer_jacobian"]["mean_overshoot_ratio_12"] for g in geom_runs]))),
                "psi_1_mean": round6(float(np.mean([g["discrete_p_curvature"]["psi_1_mean"] for g in geom_runs]))),
                "psi_4_mean": round6(float(np.mean([g["discrete_p_curvature"]["psi_4_mean"] for g in geom_runs]))),
                "psi_8_mean": round6(float(np.mean([g["discrete_p_curvature"]["psi_8_mean"] for g in geom_runs]))),
                "orbit_bulge_8_mean": round6(float(np.mean([g["discrete_p_curvature"]["orbit_bulge_8_mean"] for g in geom_runs]))),
                "early_exit_naive_mismatches_total": int(sum(g["schur_kreiss_early_exit"]["naive_normal"]["mismatches"] for g in geom_runs)),
                "early_exit_naive_violations_total": int(sum(g["schur_kreiss_early_exit"]["naive_normal"]["bound_violations_all_steps"] for g in geom_runs)),
                "early_exit_schur_mismatches_total": int(sum(g["schur_kreiss_early_exit"]["schur_corrected"]["mismatches"] for g in geom_runs)),
                "early_exit_schur_violations_total": int(sum(g["schur_kreiss_early_exit"]["schur_corrected"]["bound_violations_all_steps"] for g in geom_runs)),
                "early_exit_schur_steps_saved_pct": round6(float(np.mean([g["schur_kreiss_early_exit"]["schur_corrected"]["steps_saved_pct"] for g in geom_runs]))),
                "early_exit_kreiss_mismatches_total": int(sum(g["schur_kreiss_early_exit"]["exact_kreiss"]["mismatches"] for g in geom_runs)),
                "early_exit_kreiss_violations_total": int(sum(g["schur_kreiss_early_exit"]["exact_kreiss"]["bound_violations_all_steps"] for g in geom_runs)),
                "early_exit_kreiss_steps_saved_pct": round6(float(np.mean([g["schur_kreiss_early_exit"]["exact_kreiss"]["steps_saved_pct"] for g in geom_runs]))),
            }

        arm_summaries[arm] = {
            "group": MAIN_ARM_SPECS[arm]["group"],
            "degree": MAIN_ARM_SPECS[arm]["degree"],
            "gate_mode": MAIN_ARM_SPECS[arm]["gate_mode"],
            "unique_params": runs[0]["unique_params"],
            "forward_flops": runs[0]["forward_flops"],
            "mean_train_secs": round6(float(np.mean([r["train_secs"] for r in runs]))),
            "mean_ms_per_quad": round6(float(np.mean([r["ms_per_quad"] for r in runs]))),
            "overall_orig_acc": round6(float(o_root.mean())),
            "overall_orig_acc_95_ci": [round6(o_ci[0]), round6(o_ci[1])],
            "overall_quad_exact": round6(float(q_root.mean())),
            "overall_quad_exact_95_ci": [round6(q_ci[0]), round6(q_ci[1])],
            "overall_quad_assurance": round6(float(a_root.mean())),
            "overall_orig_ece": round6(float(np.mean([r["orig_ece"] for r in runs]))),
            "per_seed_quad_exact": [round6(x) for x in seed_quad_by_arm[arm]],
            "per_seed_orig_acc": [round6(float(r["orig_acc"])) for r in runs],
            "by_d_task": by_d_task,
            "by_cell": by_cell,
            "centipede_summary": cent_agg,
            "geometry_summary": geom_agg,
        }

    # Add exact_solver summary
    arm_summaries["exact_solver"] = {
        "group": "oracle",
        "degree": 4,
        "gate_mode": "symbolic_exact",
        "unique_params": 0,
        "forward_flops": 0,
        "mean_ms_per_quad": round6(exact_ms_per_quad),
        "overall_orig_acc": 1.0,
        "overall_quad_exact": 1.0,
        "overall_quad_assurance": 1.0,
        "overall_orig_ece": 0.0,
        "by_d_task": {f"D{d}": {"n_roots": int((d_arr == d).sum()), "orig_acc": 1.0, "quad_exact": 1.0} for d in D_TASK_VALUES},
    }

    # 4x4 Degree x Task-Depth Matrix (Quad Exact & Orig Acc)
    ladder = ("D1_flat", "D2_nest", "D3_nest", "D4_nest")
    matrix_4x4 = {
        "quad_exact": {
            arm: {f"D{d}": arm_summaries[arm]["by_d_task"][f"D{d}"]["quad_exact"] for d in D_TASK_VALUES}
            for arm in ladder
        },
        "orig_acc": {
            arm: {f"D{d}": arm_summaries[arm]["by_d_task"][f"D{d}"]["orig_acc"] for d in D_TASK_VALUES}
            for arm in ladder
        },
    }

    # Paired Root Contrasts + Holm-Bonferroni
    def _slice_contrast(name: str, trt: str, ctl: str, mask: np.ndarray, bseed: int) -> dict[str, Any]:
        t_runs = np.asarray([r["per_root_quad_exact"] for r in by_arm[trt]], dtype=np.float64)[:, mask]
        c_runs = np.asarray([r["per_root_quad_exact"] for r in by_arm[ctl]], dtype=np.float64)[:, mask]
        return summarize_paired_contrast(
            name,
            t_runs.mean(axis=0),
            c_runs.mean(axis=0),
            treatment_per_seed=t_runs.mean(axis=1),
            control_per_seed=c_runs.mean(axis=1),
            seed=bseed,
        )

    m_all = np.ones(n_dev, dtype=bool)
    m_d1 = d_arr == 1
    m_d2 = d_arr == 2
    m_d3 = d_arr == 3
    m_d4 = d_arr == 4
    m_deep = d_arr >= 3

    contrasts = [
        _slice_contrast("D2_nest_vs_D1_flat__on_D2", "D2_nest", "D1_flat", m_d2, 1409201),
        _slice_contrast("D3_nest_vs_D1_flat__on_D3", "D3_nest", "D1_flat", m_d3, 1409202),
        _slice_contrast("D4_nest_vs_D1_flat__on_D4", "D4_nest", "D1_flat", m_d4, 1409203),
        _slice_contrast("D4_nest_vs_D2_nest__on_D4", "D4_nest", "D2_nest", m_d4, 1409204),
        _slice_contrast("D4_nest_vs_D3_nest__on_D4", "D4_nest", "D3_nest", m_d4, 1409205),
        _slice_contrast("D4_nest_vs_D1_flat__on_D1_overnest_check", "D4_nest", "D1_flat", m_d1, 1409206),
        _slice_contrast("D4_nest_vs_D1_flat__overall", "D4_nest", "D1_flat", m_all, 1409207),
        _slice_contrast("D4_nest_vs_D4_ordinary_ce__overall", "D4_nest", "D4_ordinary_ce", m_all, 1409208),
        _slice_contrast("D4_nest_vs_D4_shuffled__overall", "D4_nest", "D4_shuffled_transition", m_all, 1409209),
        _slice_contrast("D4_pos_gate_vs_D4_signed_gate__overall", "D4_nest", "D4_signed_gate", m_all, 1409210),
        _slice_contrast("D4_henrici_reg_vs_D4_nest__overall", "D4_henrici_reg", "D4_nest", m_all, 1409211),
        _slice_contrast("D4_nest_vs_output_only__overall", "D4_nest", "output_only_baseline", m_all, 1409212),
    ]
    holm_ps = holm_bonferroni([c["two_sided_sign_p"] for c in contrasts])
    for c, hp in zip(contrasts, holm_ps, strict=True):
        c["holm_bonferroni_p"] = float(hp)

    # Diagonal-matched vs Flat paired contrast across ALL 144 roots (assigning D_k to D_task=k!)
    diag_mat = np.zeros((len(seeds), n_dev), dtype=np.float64)
    for d_i, arm_d in enumerate(ladder, start=1):
        dm = d_arr == d_i
        diag_mat[:, dm] = np.asarray([r["per_root_quad_exact"] for r in by_arm[arm_d]], dtype=np.float64)[:, dm]
    flat_mat = np.asarray([r["per_root_quad_exact"] for r in by_arm["D1_flat"]], dtype=np.float64)
    diag_vs_flat = summarize_paired_contrast(
        "matched_degree_Dk_vs_D1_flat__all_144_roots",
        diag_mat.mean(axis=0),
        flat_mat.mean(axis=0),
        treatment_per_seed=diag_mat.mean(axis=1),
        control_per_seed=flat_mat.mean(axis=1),
        seed=1409299,
    )

    # Empirical Omega-20 wave contrast
    om_by_arm = {
        "omega20_direct_wave": sorted([r for r in om_results if r["arm_name"] == "omega20_direct_wave"], key=lambda x: x["seed"]),
        "canonical_d4_on_omega20": sorted([r for r in om_results if r["arm_name"] == "canonical_d4_on_omega20"], key=lambda x: x["seed"]),
    }
    om_trt = np.asarray([r["per_root_quad_exact"] for r in om_by_arm["omega20_direct_wave"]], dtype=np.float64)
    om_ctl = np.asarray([r["per_root_quad_exact"] for r in om_by_arm["canonical_d4_on_omega20"]], dtype=np.float64)
    om_contrast = summarize_paired_contrast(
        "omega20_direct_wave_vs_canonical_d4__heterogeneous_48_roots",
        om_trt.mean(axis=0),
        om_ctl.mean(axis=0),
        treatment_per_seed=om_trt.mean(axis=1),
        control_per_seed=om_ctl.mean(axis=1),
        seed=1409350,
    )

    # MAM-02 3D Frontiers (overall & deep D>=3; all arms & neural-only)
    def _build_mam02_dict(mask: np.ndarray, include_oracle: bool) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for arm in arm_list:
            out[arm] = np.stack(
                [root_quad_by_arm[arm][mask], root_assur_by_arm[arm][mask], -root_ms_by_arm[arm][mask]],
                axis=1,
            )
        if include_oracle:
            n_m = int(mask.sum())
            out["exact_solver"] = np.stack(
                [np.ones(n_m), np.ones(n_m), -np.full(n_m, exact_ms_per_quad)],
                axis=1,
            )
        return out

    mam02_overall_all = analyze_mam02_frontier(_build_mam02_dict(m_all, True), seed=1409401)
    mam02_overall_neural = analyze_mam02_frontier(_build_mam02_dict(m_all, False), seed=1409402)
    mam02_deep_neural = analyze_mam02_frontier(_build_mam02_dict(m_deep, False), seed=1409403)

    # Unmodified EvalMath preflight.py --report --strict (honest seed-vs-seed shams!)
    EVALMATH_DIR.mkdir(parents=True, exist_ok=True)
    evalmath_specs = [
        ("nth_nest_matched_Dk_vs_D1_flat", diag_mat, flat_mat, m_all, "matched_dk_vs_d1"),
        (
            "nth_nest_D4_vs_D1_on_D4",
            np.asarray([r["per_root_quad_exact"] for r in by_arm["D4_nest"]]),
            np.asarray([r["per_root_quad_exact"] for r in by_arm["D1_flat"]]),
            m_d4,
            "d4_vs_d1_on_d4",
        ),
        (
            "nth_nest_D4_vs_D4_ordinary_ce",
            np.asarray([r["per_root_quad_exact"] for r in by_arm["D4_nest"]]),
            np.asarray([r["per_root_quad_exact"] for r in by_arm["D4_ordinary_ce"]]),
            m_all,
            "d4_vs_ce",
        ),
        (
            "nth_nest_D4_pos_vs_signed_gate",
            np.asarray([r["per_root_quad_exact"] for r in by_arm["D4_nest"]]),
            np.asarray([r["per_root_quad_exact"] for r in by_arm["D4_signed_gate"]]),
            m_all,
            "d4_pos_vs_signed",
        ),
        (
            "nth_nest_D4_henrici_vs_D4_nest",
            np.asarray([r["per_root_quad_exact"] for r in by_arm["D4_henrici_reg"]]),
            np.asarray([r["per_root_quad_exact"] for r in by_arm["D4_nest"]]),
            m_all,
            "d4_henrici_vs_d4",
        ),
    ]
    evalmath_results: dict[str, Any] = {}
    for exp_id, trt_m, ctl_m, mask, slug in evalmath_specs:
        uids = [rid for rid, keep in zip(root_ids, mask, strict=True) if keep]
        t_sub = trt_m[:, mask]
        c_sub = ctl_m[:, mask]
        effs = (t_sub.mean(axis=0) - c_sub.mean(axis=0)).tolist()
        # Honest cross-seed shams on control arm: (s0-s1, s0-s2, s1-s2)
        shams = [
            [
                float(c_sub[0, i] - c_sub[1, i]),
                float(c_sub[0, i] - c_sub[2, i]),
                float(c_sub[1, i] - c_sub[2, i]),
            ]
            for i in range(c_sub.shape[1])
        ]
        evalmath_results[slug] = run_unmodified_evalmath_preflight(
            exp_id,
            "independent_stagecraft_nth_root",
            uids,
            effs,
            shams,
            out_dir=EVALMATH_DIR,
            slug=slug,
            planned_comparisons=len(evalmath_specs),
            confirm_units_planned=len(uids),
        )

    total_wall = time.perf_counter() - t_start
    receipt = {
        "schema": "nth_nest_wire20_01.nth_nesting_receipt.v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "governance": {
            "device": "cpu",
            "gpu_vram_mib": 0.0,
            "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
            "paid_compute_usd": 0.0,
            "sealed_confirm_opened": False,
            "confirmation_authorized": False,
            "total_wall_seconds": round6(total_wall),
        },
        "config": {
            "seeds": seeds,
            "steps": steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "lambda_trans": args.lambda_trans,
            "model_cfg": asdict(cfg),
        },
        "dataset_manifest": ds["manifest"],
        "parity_receipt": parity,
        "matrix_4x4": matrix_4x4,
        "arm_summaries": arm_summaries,
        "paired_contrasts": contrasts,
        "matched_degree_diagonal_vs_flat": diag_vs_flat,
        "omega20_exact_minimax": omega20_exact,
        "omega20_empirical_wave": {
            "direct_wave_counts": list(direct_counts),
            "direct_wave_levels": list(direct_wave_lvls),
            "dev_roots": len(om_dq),
            "omega20_direct_wave_quad_exact": round6(float(om_trt.mean())),
            "canonical_d4_on_omega20_quad_exact": round6(float(om_ctl.mean())),
            "omega20_direct_wave_orig_acc": round6(float(np.mean([r["orig_acc"] for r in om_by_arm["omega20_direct_wave"]]))),
            "canonical_d4_on_omega20_orig_acc": round6(float(np.mean([r["orig_acc"] for r in om_by_arm["canonical_d4_on_omega20"]]))),
            "paired_contrast": om_contrast,
        },
        "mam02_frontiers": {
            "overall_all_arms": mam02_overall_all,
            "overall_neural_only": mam02_overall_neural,
            "deep_D3_D4_neural_only": mam02_deep_neural,
        },
        "evalmath_preflight": evalmath_results,
    }

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    receipt_txt = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    assert_hygiene_no_local_paths(receipt_txt)
    receipt_path = RECEIPTS_DIR / "nth_nesting_receipt.json"
    receipt_path.write_text(receipt_txt, encoding="utf-8", newline="\n")

    print("\n=== 4x4 MATRIX (QUAD EXACT) ===", flush=True)
    for arm in ladder:
        print(f"  {arm:10s}: {matrix_4x4['quad_exact'][arm]} | overall={arm_summaries[arm]['overall_quad_exact']:.4f}", flush=True)
    print(f"  Matched D_k vs D1_flat (144r): diff={diag_vs_flat['mean_diff']:+.4f} CI={diag_vs_flat['world_bootstrap_95_ci']} p={diag_vs_flat['two_sided_sign_p']:.3e}", flush=True)
    print(f"  Omega20 empirical wave (48r):  direct={om_trt.mean():.4f} vs canon={om_ctl.mean():.4f} diff={om_contrast['mean_diff']:+.4f} p={om_contrast['two_sided_sign_p']:.3e}", flush=True)
    print(f"  EvalMath verdicts: { {k: (v['strict_exit_code'], v['verdict']) for k, v in evalmath_results.items()} }", flush=True)
    print(f"[COMPLETE] Wrote {receipt_path.name} in {total_wall:.1f}s (GPU VRAM = 0.0 MiB)", flush=True)


if __name__ == "__main__":
    main()
