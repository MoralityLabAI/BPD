"""End-to-end Parallel Benchmark -> Co-Integration -> Comparison Suite for LoopMask x BPD.

Phases:
  Phase 1A (Parallel Circuit Discovery):
    Train 3-seed converged multi-task LoopedTLTransformer (L_phys=2, K=2; plus K=3 scaling check).
    Compare unmodified upstream LoopMask (dmodel-ai/loopmask_circuits@02db8f8f), Edge Pruning
    (Step 1), EAP-IG (m=5), Random matched-size control, and co-integrated CALoopMask.
    Measure CircuitBench gated sparsity, held-out test accuracy, wall-clock / forward calls,
    recurrent visit anatomy, and BPD Conflict Atlas <-> LoopMask collision alignment.

  Phase 1B & Phase 2 (Parallel BPD -> Co-Integrated CircuitBPD Comparison):
    Train 3-seed OOD-pretrained LoopedTLTransformer (mastering ood_induct_copy & ood_mod_add).
    Compare 7 matched-budget adaptation arms on unseen recurrent targets (hop2_pointer, rel_trans_2hop)
    with ZERO OOD rehearsal:
      0. base
      1. tied_lora
      2. uniform_bpd
      3. conflict_atlas_bpd (standalone Recinterp BPD)
      4. random_mask_bpd (matched-budget sham control)
      5. circuit_bpd_shield (LoopMask C_OOD freeze + OOD-nullspace collision projection)
      6. cointegrated_caloopmask_bpd (full bidirectional CALoopMask + CircuitBPD)
    Report unrouted structural OOD retention, routed OOD retention, target accuracy, harmonic score,
    original-C_OOD preservation, post-adaptation Circuit IoU, paired McNemar/bootstrap CIs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from recinterp.loopmask_bridge import (  # noqa: E402
    ALL_TASKS,
    OOD_TASKS,
    TARGET_TASKS,
    LoopedTLConfig,
    LoopedTLTransformer,
    SequenceOODRouter,
    build_recurrent_circuit_suite,
    circuit_iou,
    compute_ood_input_projectors,
    compute_tl_conflict_atlas,
    concat_task_splits,
    eval_tl_task,
    load_upstream_loopmask,
    run_bpd_adaptation_arm,
    run_caloopmask_arm,
    run_eap_ig_arm,
    run_edge_pruning_arm,
    run_random_matched_circuit_control,
    run_upstream_loopmask_arm,
    train_looped_base_model,
)


def paired_mcnemar(ok_a: Sequence[int], ok_b: Sequence[int]) -> Dict[str, Any]:
    """Exact two-sided McNemar test + paired bootstrap 95% CI for mean(A) - mean(B)."""
    a = np.asarray(ok_a, dtype=np.int64)
    b = np.asarray(ok_b, dtype=np.int64)
    assert len(a) == len(b) and len(a) > 0
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    disc = n10 + n01
    pval = float(stats.binomtest(min(n10, n01), disc, 0.5).pvalue) if disc > 0 else 1.0
    diff = float(a.mean() - b.mean())
    rng = np.random.default_rng(20261218)
    n = len(a)
    d = (a - b).astype(np.float64)
    idx = rng.integers(0, n, size=(4000, n))
    boots = d[idx].mean(axis=1)
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "n": int(n),
        "mean_a": round(float(a.mean()), 4),
        "mean_b": round(float(b.mean()), 4),
        "delta": round(diff, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "n10_a_wins": n10,
        "n01_b_wins": n01,
        "mcnemar_exact_p": float(f"{pval:.3e}"),
    }


def _auroc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    y = np.asarray(labels, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    u, _ = stats.mannwhitneyu(pos, neg, alternative="two-sided")
    return float(u / (len(pos) * len(neg)))


def run_phase1a_circuit_benchmark(
    out_dir: Path,
    *,
    seeds: Sequence[int],
    device: str,
    d_model: int,
    n_train: int,
    batch_size: int,
    full_train_steps: int,
    lm_mask_steps: int,
    lm_retrain_steps: int,
    ca_mask_steps: int,
    ca_retrain_steps: int,
    lm_batch: int = 64,
    run_k3: bool = True,
) -> Dict[str, Any]:
    """Phase 1A: Parallel circuit discovery benchmark across seeds x tasks + K=3 scaling check."""
    print("=== PHASE 1A: PARALLEL CIRCUIT DISCOVERY BENCHMARK ===", flush=True)
    _, prov = load_upstream_loopmask()
    runs: List[Dict[str, Any]] = []
    model_summaries: List[Dict[str, Any]] = []

    for seed in seeds:
        suite = build_recurrent_circuit_suite(seed=20261218 + seed * 100, n_train=n_train, n_val=600, n_check=600, n_test=600)
        cfg = LoopedTLConfig(d_model=d_model, n_heads=4, d_head=d_model // 4, d_mlp=d_model * 2, n_phys_layers=2, n_visits=2)
        model, tr_info = train_looped_base_model(
            suite,
            task_weights={t: 0.25 for t in ALL_TASKS},
            cfg=cfg,
            steps=full_train_steps,
            batch_size=batch_size,
            lr=3.5e-3,
            weight_decay=1e-3,
            seed=seed,
            device=device,
        )
        # Held-out test check at K=2 vs K=1 (verifies causal recurrence!)
        test_recur = {}
        for t in ALL_TASKS:
            tx, ty = suite.tasks[t].test
            r2 = eval_tl_task(model, tx, ty, n_visits=2, use_adapters=False)
            r1 = eval_tl_task(model, tx, ty, n_visits=1, use_adapters=False)
            test_recur[t] = {
                "test_acc_k2": round(r2["accuracy"], 4),
                "test_acc_k1": round(r1["accuracy"], 4),
                "recurrence_gain": round(r2["accuracy"] - r1["accuracy"], 4),
            }
        print(f"[Phase 1A][seed={seed}] K=2 vs K=1 test: {json.dumps(test_recur)}", flush=True)
        model_summaries.append({"seed": seed, "train": tr_info, "test_recurrence": test_recur, "eval_contract_sha256": suite.eval_contract_sha256})

        for task in ALL_TASKS:
            ts = suite.tasks[task]
            full_val = tr_info["val_summary"][task]["val_acc_k2"]
            # Strictly val-derived accuracy floor (never touches test!)
            floor = round(min(0.90, max(0.70, full_val - 0.06)), 4)
            atlas = compute_tl_conflict_atlas(model, ts.train[0], ts.train[1], batch_size=256)

            r_up = run_upstream_loopmask_arm(
                model, ts, floor=floor, seed=seed, mask_steps=lm_mask_steps, retrain_steps=lm_retrain_steps, lm_batch=lm_batch
            )
            r_ep = run_edge_pruning_arm(model, ts, floor=floor, seed=seed, mask_steps=lm_mask_steps, lm_batch=lm_batch)
            r_ig = run_eap_ig_arm(model, ts, floor=floor, seed=seed, ig_steps=5, n_batches=4)
            r_rn = run_random_matched_circuit_control(
                model, ts, target_n_nodes=r_up["n_nodes"], target_n_edges=r_up["n_edges"], floor=floor, seed=seed
            )
            r_ca = run_caloopmask_arm(
                model,
                ts,
                floor=floor,
                seed=seed,
                mask_steps=ca_mask_steps,
                retrain_steps=ca_retrain_steps,
                lm_batch=lm_batch,
                atlas=atlas,
            )

            # Mechanistic alignment: does BPD's 1-pass Conflict Atlas predict LoopMask's causal nodes & collisions?
            all_nodes = model.all_unrolled_nodes()
            up_set = set(r_up["circuit"]["nodes"])
            ga_scores = [atlas["node_scores"][n]["grad_act_score"] for n in all_nodes]
            in_up = [1 if n in up_set else 0 for n in all_nodes]
            node_auroc = _auroc(ga_scores, in_up)
            node_rho = float(stats.spearmanr(ga_scores, in_up).statistic) if (0 < sum(in_up) < len(in_up)) else None

            phys_keys = sorted(atlas["phys_conflict"].keys())
            coll_set = set(r_up["collision_heads"]) | set(r_up["collision_mlps"])
            cf_scores = [atlas["phys_conflict"][pk]["conflict_score"] for pk in phys_keys]
            in_coll = [1 if pk in coll_set else 0 for pk in phys_keys]
            coll_auroc = _auroc(cf_scores, in_coll)

            iou_up_ca = circuit_iou(r_up["circuit"], r_ca["circuit"])
            rec = {
                "seed": seed,
                "task": task,
                "floor": floor,
                "full_val_acc": full_val,
                "full_test_acc_k2": test_recur[task]["test_acc_k2"],
                "full_test_acc_k1": test_recur[task]["test_acc_k1"],
                "methods": {
                    "upstream_loopmask": {k: v for k, v in r_up.items() if k != "logs"},
                    "edge_pruning_step1": r_ep,
                    "eap_ig": r_ig,
                    "random_matched_control": r_rn,
                    "caloopmask_cointegrated": {k: v for k, v in r_ca.items() if k != "logs"},
                },
                "bpd_alignment": {
                    "node_grad_act_vs_loopmask_auroc": None if node_auroc is None else round(node_auroc, 4),
                    "node_grad_act_vs_loopmask_spearman": None if (node_rho is None or math.isnan(node_rho)) else round(node_rho, 4),
                    "phys_conflict_vs_v0v1_collision_auroc": None if coll_auroc is None else round(coll_auroc, 4),
                    "upstream_vs_caloopmask_iou": iou_up_ca,
                },
            }
            runs.append(rec)
            print(
                f"[Phase 1A][s={seed}][{task}] "
                f"UpLM: {r_up['n_nodes']}n/{r_up['n_edges']}e sp={r_up['gated_sparsity_score']:.3f} test={r_up['test_acc']:.3f} ({r_up['elapsed_s']}s) | "
                f"CALM: {r_ca['n_nodes']}n/{r_ca['n_edges']}e sp={r_ca['gated_sparsity_score']:.3f} test={r_ca['test_acc']:.3f} ({r_ca['elapsed_s']}s) | "
                f"EP: sp={r_ep['gated_sparsity_score']:.3f} | EAP-IG: sp={r_ig['gated_sparsity_score']:.3f} | Rand: test={r_rn['test_acc']:.3f}",
                flush=True,
            )

    # K=3 depth scaling check (L_phys=2, K=3 -> 6 unrolled layers, 30 nodes, 1049 edges)
    k3_results: Dict[str, Any] = {}
    if run_k3:
        print("=== PHASE 1A SCALING CHECK: K=3 RECURRENT VISITS (30 nodes, 1,049 edges) ===", flush=True)
        suite_k3 = build_recurrent_circuit_suite(seed=20269999, n_train=n_train, n_val=600, n_check=600, n_test=600)
        cfg_k3 = LoopedTLConfig(d_model=d_model, n_heads=4, d_head=d_model // 4, d_mlp=d_model * 2, n_phys_layers=2, n_visits=3)
        model_k3, tr_k3 = train_looped_base_model(
            suite_k3,
            task_weights={"ood_induct_copy": 0.4, "hop2_pointer": 0.6},
            cfg=cfg_k3,
            steps=full_train_steps,
            batch_size=batch_size,
            lr=3.5e-3,
            weight_decay=1e-3,
            seed=99,
            device=device,
        )
        for task in ("ood_induct_copy", "hop2_pointer"):
            ts = suite_k3.tasks[task]
            fv = tr_k3["val_summary"][task]["val_acc_k3"]
            floor = round(min(0.90, max(0.70, fv - 0.06)), 4)
            atlas_k3 = compute_tl_conflict_atlas(model_k3, ts.train[0], ts.train[1], batch_size=256)
            up_k3 = run_upstream_loopmask_arm(model_k3, ts, floor=floor, seed=99, mask_steps=lm_mask_steps, retrain_steps=lm_retrain_steps, lm_batch=lm_batch)
            ca_k3 = run_caloopmask_arm(model_k3, ts, floor=floor, seed=99, mask_steps=ca_mask_steps, retrain_steps=ca_retrain_steps, lm_batch=lm_batch, atlas=atlas_k3)
            k3_results[task] = {
                "floor": floor,
                "val_acc_k3": fv,
                "val_acc_k1": tr_k3["val_summary"][task]["val_acc_k1"],
                "upstream_loopmask": {k: v for k, v in up_k3.items() if k != "logs"},
                "caloopmask_cointegrated": {k: v for k, v in ca_k3.items() if k != "logs"},
            }
            print(
                f"[Phase 1A][K=3][{task}] UpLM: {up_k3['n_nodes']}/30n {up_k3['n_edges']}/1049e sp={up_k3['gated_sparsity_score']:.3f} ({up_k3['elapsed_s']}s) | "
                f"CALM: {ca_k3['n_nodes']}/30n {ca_k3['n_edges']}/1049e sp={ca_k3['gated_sparsity_score']:.3f} ({ca_k3['elapsed_s']}s)",
                flush=True,
            )

    # Aggregate Phase 1A method leaderboard
    method_names = ("upstream_loopmask", "caloopmask_cointegrated", "edge_pruning_step1", "eap_ig", "random_matched_control")
    agg: Dict[str, Any] = {}
    for m in method_names:
        rows = [r["methods"][m] for r in runs]
        agg[m] = {
            "n_runs": len(rows),
            "pass_rate_test": round(float(np.mean([1.0 if x["passed_test"] else 0.0 for x in rows])), 4),
            "mean_gated_sparsity": round(float(np.mean([x["gated_sparsity_score"] for x in rows])), 4),
            "mean_raw_sparsity": round(float(np.mean([x["sparsity_score"] for x in rows])), 4),
            "mean_test_acc": round(float(np.mean([x["test_acc"] for x in rows])), 4),
            "mean_nodes": round(float(np.mean([x["n_nodes"] for x in rows])), 2),
            "mean_edges": round(float(np.mean([x["n_edges"] for x in rows])), 2),
            "mean_cross_visit_edge_frac": round(float(np.mean([x["cross_visit_internal_edge_frac"] for x in rows])), 4),
            "mean_collision_phys_count": round(float(np.mean([x["collision_phys_count"] for x in rows])), 2),
            "mean_elapsed_s": round(float(np.mean([x["elapsed_s"] for x in rows])), 3),
            "mean_forward_calls": round(float(np.mean([x["forward_calls"] for x in rows])), 1),
        }

    # Paired comparisons across the 12 (seed, task) runs
    up_sp = np.array([r["methods"]["upstream_loopmask"]["gated_sparsity_score"] for r in runs])
    ca_sp = np.array([r["methods"]["caloopmask_cointegrated"]["gated_sparsity_score"] for r in runs])
    ep_sp = np.array([r["methods"]["edge_pruning_step1"]["gated_sparsity_score"] for r in runs])
    ig_sp = np.array([r["methods"]["eap_ig"]["gated_sparsity_score"] for r in runs])
    up_t = np.array([r["methods"]["upstream_loopmask"]["elapsed_s"] for r in runs])
    ca_t = np.array([r["methods"]["caloopmask_cointegrated"]["elapsed_s"] for r in runs])

    def _paired_stat(a: np.ndarray, b: np.ndarray) -> Dict[str, Any]:
        diff = a - b
        try:
            p = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
        except ValueError:
            p = 1.0
        return {"mean_delta": round(float(diff.mean()), 4), "wilcoxon_p": float(f"{p:.3e}"), "wins_a": int((diff > 0).sum()), "wins_b": int((diff < 0).sum())}

    node_aurocs = [r["bpd_alignment"]["node_grad_act_vs_loopmask_auroc"] for r in runs if r["bpd_alignment"]["node_grad_act_vs_loopmask_auroc"] is not None]
    coll_aurocs = [r["bpd_alignment"]["phys_conflict_vs_v0v1_collision_auroc"] for r in runs if r["bpd_alignment"]["phys_conflict_vs_v0v1_collision_auroc"] is not None]

    out = {
        "upstream_provenance": prov,
        "model_summaries": model_summaries,
        "aggregate_methods": agg,
        "paired_comparisons": {
            "upstream_loopmask_vs_edge_pruning_gated_sparsity": _paired_stat(up_sp, ep_sp),
            "upstream_loopmask_vs_eap_ig_gated_sparsity": _paired_stat(up_sp, ig_sp),
            "caloopmask_vs_upstream_loopmask_gated_sparsity": _paired_stat(ca_sp, up_sp),
            "caloopmask_vs_edge_pruning_gated_sparsity": _paired_stat(ca_sp, ep_sp),
            "caloopmask_vs_eap_ig_gated_sparsity": _paired_stat(ca_sp, ig_sp),
            "caloopmask_wallclock_speedup_vs_upstream": round(float(up_t.mean() / max(1e-6, ca_t.mean())), 3),
            "caloopmask_forward_call_reduction_pct": round(
                100.0 * (1.0 - agg["caloopmask_cointegrated"]["mean_forward_calls"] / max(1.0, agg["upstream_loopmask"]["mean_forward_calls"])),
                2,
            ),
        },
        "bpd_alignment_summary": {
            "mean_node_grad_act_auroc": round(float(np.mean(node_aurocs)), 4) if node_aurocs else None,
            "mean_phys_conflict_collision_auroc": round(float(np.mean(coll_aurocs)), 4) if coll_aurocs else None,
            "mean_upstream_vs_caloopmask_node_iou": round(float(np.mean([r["bpd_alignment"]["upstream_vs_caloopmask_iou"]["node_iou"] for r in runs])), 4),
            "mean_upstream_vs_caloopmask_edge_iou": round(float(np.mean([r["bpd_alignment"]["upstream_vs_caloopmask_iou"]["edge_iou"] for r in runs])), 4),
        },
        "k3_scaling_check": k3_results,
        "runs": runs,
    }
    (out_dir / "phase1a_circuit_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_phase1b_and_phase2_bpd_comparison(
    out_dir: Path,
    *,
    seeds: Sequence[int],
    device: str,
    d_model: int,
    n_train: int,
    batch_size: int,
    base_steps: int,
    adapt_steps: int,
    param_budget: int,
    lm_mask_steps: int,
    lm_retrain_steps: int,
    ca_mask_steps: int,
    ca_retrain_steps: int,
    lm_batch: int = 64,
    run_post_audit: bool = True,
) -> Dict[str, Any]:
    """Phase 1B (Standalone BPD) & Phase 2 (Co-Integrated CircuitBPD) 7-arm matched-budget comparison."""
    print("=== PHASE 1B & PHASE 2: PARALLEL BPD vs CO-INTEGRATED CIRCUIT-BPD ===", flush=True)
    arms = (
        "base",
        "tied_lora",
        "uniform_bpd",
        "conflict_atlas_bpd",
        "random_mask_bpd",
        "circuit_bpd_shield",
        "cointegrated_caloopmask_bpd",
    )

    per_seed_records: List[Dict[str, Any]] = []
    pooled_target_ok: Dict[str, List[int]] = {a: [] for a in arms}
    pooled_ood_ok: Dict[str, List[int]] = {a: [] for a in arms}
    post_circuit_audit: Dict[str, Any] = {}

    for seed in seeds:
        suite = build_recurrent_circuit_suite(seed=20265500 + seed * 100, n_train=n_train, n_val=600, n_check=600, n_test=600)
        cfg = LoopedTLConfig(d_model=d_model, n_heads=4, d_head=d_model // 4, d_mlp=d_model * 2, n_phys_layers=2, n_visits=2)

        # 1. Pretrain Base Looped Transformer strictly on OOD retention tasks (zero target leakage!)
        base_model, base_tr = train_looped_base_model(
            suite,
            task_weights={"ood_induct_copy": 0.55, "ood_mod_add": 0.45},
            cfg=cfg,
            steps=base_steps,
            batch_size=batch_size,
            lr=3.5e-3,
            weight_decay=1e-3,
            seed=seed + 500,
            device=device,
        )
        print(f"[Phase 2][seed={seed}] Base OOD-pretrained val: {json.dumps(base_tr['val_summary'])}", flush=True)

        # 2. Discover OOD circuits strictly on OOD train/val/check (NEVER ood test!)
        ood_circuits_up: Dict[str, Any] = {}
        ood_circuits_ca: Dict[str, Any] = {}
        ood_nodes_up: set[str] = set()
        ood_nodes_ca: set[str] = set()
        for ot in OOD_TASKS:
            ts = suite.tasks[ot]
            fv = base_tr["val_summary"][ot]["val_acc_k2"]
            fl = round(min(0.90, max(0.75, fv - 0.05)), 4)
            up_o = run_upstream_loopmask_arm(base_model, ts, floor=fl, seed=seed, mask_steps=lm_mask_steps, retrain_steps=lm_retrain_steps, lm_batch=lm_batch, use_adapters=False)
            ca_o = run_caloopmask_arm(base_model, ts, floor=fl, seed=seed, mask_steps=ca_mask_steps, retrain_steps=ca_retrain_steps, lm_batch=lm_batch, use_adapters=False)
            ood_circuits_up[ot] = {k: v for k, v in up_o.items() if k != "logs"}
            ood_circuits_ca[ot] = {k: v for k, v in ca_o.items() if k != "logs"}
            ood_nodes_up.update(up_o["circuit"]["nodes"])
            ood_nodes_ca.update(ca_o["circuit"]["nodes"])

        # 3. Compute BPD Conflict Atlas on base model (target train split) + OOD activation nullspace projectors (OOD train split)
        tgt_tr_x, tgt_tr_y, tgt_tr_ids = concat_task_splits(suite, TARGET_TASKS, "train")
        ood_tr_x, _, _ = concat_task_splits(suite, OOD_TASKS, "train")
        atlas_tgt = compute_tl_conflict_atlas(base_model, tgt_tr_x, tgt_tr_y, batch_size=256)
        ood_projs, inter_ood_proj = compute_ood_input_projectors(base_model, ood_tr_x, energy_keep=0.92)
        router = SequenceOODRouter.fit(base_model, tgt_tr_x, tgt_tr_ids)

        # 4. Lightweight pilot target circuit discovery strictly on train/val/check (then reset to untouched base_model!)
        pilot_model, pilot_info = run_bpd_adaptation_arm(
            base_model,
            suite,
            arm="uniform_bpd",
            param_budget=param_budget,
            steps=max(400, adapt_steps // 2),
            batch_size=batch_size,
            lr=5e-3,
            seed=seed + 303,
            router=None,
            use_bridge=False,  # Exact TL unrollable for CALoopMask!
        )
        tgt_circuits_pilot: Dict[str, Any] = {}
        tgt_nodes_ca: set[str] = set()
        for tt in TARGET_TASKS:
            ts = suite.tasks[tt]
            va_p = eval_tl_task(pilot_model, ts.val[0], ts.val[1], use_adapters=True)["accuracy"]
            fl = round(min(0.88, max(0.55, va_p - 0.08)), 4)
            ca_t = run_caloopmask_arm(
                pilot_model,
                ts,
                floor=fl,
                seed=seed,
                mask_steps=max(250, ca_mask_steps),
                retrain_steps=max(80, ca_retrain_steps),
                lm_batch=lm_batch,
                use_adapters=True,
            )
            tgt_circuits_pilot[tt] = {k: v for k, v in ca_t.items() if k != "logs"}
            tgt_nodes_ca.update(ca_t["circuit"]["nodes"])
        del pilot_model

        print(
            f"[Phase 2][seed={seed}] Discovered |C_OOD(Up)|={len(ood_nodes_up)}, |C_OOD(CA)|={len(ood_nodes_ca)}, "
            f"|C_tgt(CA)|={len(tgt_nodes_ca)}, |C_tgt ∩ C_OOD|={len(tgt_nodes_ca & ood_nodes_ca)}",
            flush=True,
        )

        # 5. Run all 7 matched-budget arms cleanly from untouched `base_model`!
        seed_arms: Dict[str, Any] = {}
        seed_models_for_audit: Dict[str, LoopedTLTransformer] = {}
        for arm in arms:
            use_ood_nodes = sorted(ood_nodes_up) if arm == "circuit_bpd_shield" else sorted(ood_nodes_ca)
            m_arm, res = run_bpd_adaptation_arm(
                base_model,
                suite,
                arm=arm,
                ood_circuit_nodes=use_ood_nodes,
                target_circuit_nodes=sorted(tgt_nodes_ca),
                atlas=atlas_tgt,
                ood_projectors=ood_projs,
                inter_ood_projector=inter_ood_proj,
                param_budget=param_budget,
                steps=adapt_steps,
                batch_size=batch_size,
                lr=5e-3,
                seed=seed + 1000,
                router=router,
                use_bridge=True,
            )
            pooled_target_ok[arm].extend(res["target_correct"])
            pooled_ood_ok[arm].extend(res["ood_correct_unrouted"])
            # Strip huge per-item arrays from main per-seed dict (save compactly in separate receipt!)
            seed_arms[arm] = {k: v for k, v in res.items() if k not in ("target_correct", "ood_correct_unrouted")}
            print(
                f"[Phase 2][s={seed}][{arm:27s}] params={res['trainable_params']:5d} | "
                f"tgt_test={res['target_test_acc_unrouted']:.4f} | "
                f"ood_UNROUTED={res['ood_test_acc_unrouted']:.4f} | "
                f"ood_routed={res['ood_test_acc_routed']:.4f} | "
                f"H(tgt,ood)={res['harmonic_target_x_unrouted_ood']:.4f}",
                flush=True,
            )
            if seed == seeds[0] and arm in ("tied_lora", "uniform_bpd", "conflict_atlas_bpd", "circuit_bpd_shield", "cointegrated_caloopmask_bpd"):
                seed_models_for_audit[arm] = m_arm
            else:
                del m_arm

        # 6. Post-adaptation Circuit Integrity Audit (Seed 0, exact bridge-off unrolled companion!)
        if run_post_audit and seed == seeds[0]:
            print("=== PHASE 2 POST-ADAPTATION CIRCUIT INTEGRITY AUDIT (seed=0) ===", flush=True)
            for arm in ("tied_lora", "uniform_bpd", "conflict_atlas_bpd", "circuit_bpd_shield", "cointegrated_caloopmask_bpd"):
                # Train exact unrollable (use_bridge=False) companion to verify pure-adapter post-training circuit shift!
                use_ood_nodes = sorted(ood_nodes_up) if arm == "circuit_bpd_shield" else sorted(ood_nodes_ca)
                m_nobridge, res_nb = run_bpd_adaptation_arm(
                    base_model,
                    suite,
                    arm=arm,
                    ood_circuit_nodes=use_ood_nodes,
                    target_circuit_nodes=sorted(tgt_nodes_ca),
                    atlas=atlas_tgt,
                    ood_projectors=ood_projs,
                    inter_ood_projector=inter_ood_proj,
                    param_budget=param_budget,
                    steps=adapt_steps,
                    batch_size=batch_size,
                    lr=5e-3,
                    seed=seed + 1000,
                    router=router,
                    use_bridge=False,
                )
                lm_mod, _ = load_upstream_loopmask()
                ood_iou_post = {}
                for ot in OOD_TASKS:
                    ts = suite.tasks[ot]
                    va_now = eval_tl_task(m_nobridge, ts.val[0], ts.val[1], use_adapters=True)["accuracy"]
                    fl_now = round(min(0.90, max(0.50, va_now - 0.06)), 4)
                    # Evaluate ORIGINAL base C_OOD circuit mask directly on adapted model!
                    view_nb = m_nobridge.unroll_for_loopmask(use_adapters=True)
                    g_nb = lm_mod.build_graph(view_nb, "logits")
                    dev_nb = g_nb.sender.device
                    te_x, te_y = ts.test[0].to(dev_nb), ts.test[1].to(dev_nb)
                    te_split = lm_mod.Split(te_x, te_y, lm_mod.means(view_nb, te_x))
                    base_c = ood_circuits_ca[ot]["circuit"]
                    b_nmask = torch.tensor([n in set(base_c["nodes"]) for n in g_nb.nodes], dtype=torch.bool, device=dev_nb)
                    b_emask = torch.tensor([e in set(base_c["edges"]) for e in g_nb.edges], dtype=torch.bool, device=dev_nb)
                    ctx_tmp = lm_mod.Context(lm_mod.Target(fl_now), view_nb, g_nb, None, te_split, te_split, te_split, torch.Generator(dev_nb).manual_seed(0))
                    orig_ood_circuit_acc = float(lm_mod.accuracy(ctx_tmp, te_split, b_nmask, b_emask)) if b_emask.any() else 0.0

                    post_c = run_caloopmask_arm(
                        m_nobridge,
                        ts,
                        floor=fl_now,
                        seed=seed,
                        mask_steps=max(250, ca_mask_steps),
                        retrain_steps=max(80, ca_retrain_steps),
                        lm_batch=lm_batch,
                        use_adapters=True,
                    )
                    ood_iou_post[ot] = {
                        "post_ood_test_acc": round(eval_tl_task(m_nobridge, ts.test[0], ts.test[1], use_adapters=True)["accuracy"], 4),
                        "orig_ood_circuit_test_acc_on_adapted": round(orig_ood_circuit_acc, 4),
                        "post_circuit_test_acc": post_c["test_acc"],
                        "post_circuit_sparsity": post_c["gated_sparsity_score"],
                        **circuit_iou(base_c, post_c["circuit"]),
                    }
                    ood_iou_post[ot] = {
                        "post_ood_test_acc": round(eval_tl_task(m_nobridge, ts.test[0], ts.test[1], use_adapters=True)["accuracy"], 4),
                        "post_circuit_test_acc": post_c["test_acc"],
                        "post_circuit_sparsity": post_c["gated_sparsity_score"],
                        **circuit_iou(base_c, post_c["circuit"]),
                    }
                # Also extract post-adaptation target circuit on hop2_pointer to inspect cross-visit edges!
                ts_h = suite.tasks["hop2_pointer"]
                va_h = eval_tl_task(m_nobridge, ts_h.val[0], ts_h.val[1], use_adapters=True)["accuracy"]
                fl_h = round(min(0.88, max(0.50, va_h - 0.06)), 4)
                post_h = run_caloopmask_arm(
                    m_nobridge,
                    ts_h,
                    floor=fl_h,
                    seed=seed,
                    mask_steps=max(250, ca_mask_steps),
                    retrain_steps=max(80, ca_retrain_steps),
                    lm_batch=lm_batch,
                    use_adapters=True,
                )
                post_circuit_audit[arm] = {
                    "nobridge_target_test_acc": res_nb["target_test_acc_unrouted"],
                    "nobridge_ood_test_acc_unrouted": res_nb["ood_test_acc_unrouted"],
                    "nobridge_harmonic": res_nb["harmonic_target_x_unrouted_ood"],
                    "ood_post_circuits": ood_iou_post,
                    "hop2_post_circuit": {
                        "test_acc": post_h["test_acc"],
                        "n_nodes": post_h["n_nodes"],
                        "n_edges": post_h["n_edges"],
                        "gated_sparsity": post_h["gated_sparsity_score"],
                        "cross_visit_internal_edge_frac": post_h["cross_visit_internal_edge_frac"],
                        "visit_node_counts": post_h["visit_node_counts"],
                        "collision_phys_count": post_h["collision_phys_count"],
                    },
                }
                del m_nobridge

        per_seed_records.append({
            "seed": seed,
            "eval_contract_sha256": suite.eval_contract_sha256,
            "base_train": base_tr,
            "discovered_circuits": {
                "ood_nodes_upstream": sorted(ood_nodes_up),
                "ood_nodes_caloopmask": sorted(ood_nodes_ca),
                "target_nodes_pilot_caloopmask": sorted(tgt_nodes_ca),
                "collision_nodes_tgt_cap_ood": sorted(tgt_nodes_ca & ood_nodes_ca),
                "pilot_val_acc": pilot_info["best_val_acc"],
                "ood_circuits_upstream": ood_circuits_up,
                "ood_circuits_caloopmask": ood_circuits_ca,
                "target_circuits_pilot": tgt_circuits_pilot,
            },
            "arms": seed_arms,
        })

    # Aggregate 3-seed leaderboard + exact paired McNemar & bootstrap CIs
    agg_arms: Dict[str, Any] = {}
    for arm in arms:
        srows = [r["arms"][arm] for r in per_seed_records]
        agg_arms[arm] = {
            "n_seeds": len(srows),
            "mean_trainable_params": round(float(np.mean([x["trainable_params"] for x in srows])), 1),
            "mean_selected_nodes": round(float(np.mean([x["n_selected_nodes"] for x in srows])), 2),
            "mean_frozen_ood_nodes": round(float(np.mean([x["n_frozen_ood_nodes"] for x in srows])), 2),
            "mean_ood_projected_nodes": round(float(np.mean([x["n_ood_projected_nodes"] for x in srows])), 2),
            "max_zero_delta_init_err": float(max(x["zero_delta_init_err"] for x in srows)),
            "target_test_acc_unrouted_mean": round(float(np.mean([x["target_test_acc_unrouted"] for x in srows])), 4),
            "target_test_acc_unrouted_sd": round(float(np.std([x["target_test_acc_unrouted"] for x in srows], ddof=1)) if len(srows) > 1 else 0.0, 4),
            "ood_test_acc_unrouted_mean": round(float(np.mean([x["ood_test_acc_unrouted"] for x in srows])), 4),
            "ood_test_acc_unrouted_sd": round(float(np.std([x["ood_test_acc_unrouted"] for x in srows], ddof=1)) if len(srows) > 1 else 0.0, 4),
            "ood_test_acc_routed_mean": round(float(np.mean([x["ood_test_acc_routed"] for x in srows])), 4),
            "ood_routed_to_base_rate_mean": round(float(np.mean([x["ood_routed_to_base_rate"] for x in srows])), 4),
            "harmonic_target_x_unrouted_ood_mean": round(float(np.mean([x["harmonic_target_x_unrouted_ood"] for x in srows])), 4),
            "harmonic_target_x_unrouted_ood_sd": round(float(np.std([x["harmonic_target_x_unrouted_ood"] for x in srows], ddof=1)) if len(srows) > 1 else 0.0, 4),
            "mean_elapsed_s": round(float(np.mean([x["elapsed_s"] for x in srows])), 3),
        }

    # Exact paired statistics on pooled item-level held-out predictions (n = 3 seeds * 1200 items = 3600!)
    comparisons = [
        ("cointegrated_caloopmask_bpd", "conflict_atlas_bpd"),
        ("cointegrated_caloopmask_bpd", "uniform_bpd"),
        ("cointegrated_caloopmask_bpd", "tied_lora"),
        ("cointegrated_caloopmask_bpd", "random_mask_bpd"),
        ("cointegrated_caloopmask_bpd", "circuit_bpd_shield"),
        ("circuit_bpd_shield", "conflict_atlas_bpd"),
        ("circuit_bpd_shield", "uniform_bpd"),
        ("conflict_atlas_bpd", "tied_lora"),
    ]
    paired_stats: Dict[str, Any] = {}
    for a, b in comparisons:
        paired_stats[f"{a}__vs__{b}"] = {
            "target_test": paired_mcnemar(pooled_target_ok[a], pooled_target_ok[b]),
            "ood_unrouted_test": paired_mcnemar(pooled_ood_ok[a], pooled_ood_ok[b]),
        }

    out = {
        "param_budget": param_budget,
        "adapt_steps": adapt_steps,
        "aggregate_arms": agg_arms,
        "paired_mcnemar_pooled": paired_stats,
        "post_adaptation_circuit_audit": post_circuit_audit,
        "per_seed": per_seed_records,
    }
    (out_dir / "phase2_bpd_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    # Also save raw item-level correctness receipt for auditability & EvalMath verification
    (out_dir / "phase2_item_correctness_receipt.json").write_text(
        json.dumps({"target_correct": pooled_target_ok, "ood_correct_unrouted": pooled_ood_ok}),
        encoding="utf-8",
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LoopMask x BPD Parallel Benchmark -> Co-Integration -> Comparison.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--d-model", type=int, default=48)
    parser.add_argument("--n-train", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--full-train-steps", type=int, default=1600)
    parser.add_argument("--base-steps", type=int, default=1500)
    parser.add_argument("--adapt-steps", type=int, default=700)
    parser.add_argument("--param-budget", type=int, default=10240)
    parser.add_argument("--lm-mask-steps", type=int, default=600)
    parser.add_argument("--lm-retrain-steps", type=int, default=180)
    parser.add_argument("--ca-mask-steps", type=int, default=300)
    parser.add_argument("--ca-retrain-steps", type=int, default=90)
    parser.add_argument("--lm-batch", type=int, default=64)
    parser.add_argument("--skip-phase1a", action="store_true")
    parser.add_argument("--skip-k3", action="store_true")
    parser.add_argument("--skip-post-audit", action="store_true")
    args = parser.parse_args()

    if args.device == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)

    args.out.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    if torch.cuda.is_available() and args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    p1a_path = args.out / "phase1a_circuit_benchmark.json"
    if args.skip_phase1a and p1a_path.is_file():
        print(f"=== REUSING SAVED PHASE 1A FROM {p1a_path} ===", flush=True)
        p1a = json.loads(p1a_path.read_text(encoding="utf-8"))
    else:
        p1a = run_phase1a_circuit_benchmark(
            args.out,
            seeds=args.seeds,
            device=args.device,
            d_model=args.d_model,
            n_train=args.n_train,
            batch_size=args.batch_size,
            full_train_steps=args.full_train_steps,
            lm_mask_steps=args.lm_mask_steps,
            lm_retrain_steps=args.lm_retrain_steps,
            ca_mask_steps=args.ca_mask_steps,
            ca_retrain_steps=args.ca_retrain_steps,
            lm_batch=args.lm_batch,
            run_k3=not args.skip_k3,
        )
    p2 = run_phase1b_and_phase2_bpd_comparison(
        args.out,
        seeds=args.seeds,
        device=args.device,
        d_model=args.d_model,
        n_train=args.n_train,
        batch_size=args.batch_size,
        base_steps=args.base_steps,
        adapt_steps=args.adapt_steps,
        param_budget=args.param_budget,
        lm_mask_steps=args.lm_mask_steps,
        lm_retrain_steps=args.lm_retrain_steps,
        ca_mask_steps=args.ca_mask_steps,
        ca_retrain_steps=args.ca_retrain_steps,
        lm_batch=args.lm_batch,
        run_post_audit=not args.skip_post_audit,
    )

    peak_vram_mib = round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2) if (torch.cuda.is_available() and args.device == "cuda") else 0.0
    manifest = {
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if (torch.cuda.is_available() and args.device == "cuda") else "cpu",
        "peak_vram_mib": peak_vram_mib,
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
        "seeds": list(args.seeds),
        "phase1a_summary": p1a["aggregate_methods"],
        "phase1a_paired": p1a["paired_comparisons"],
        "phase1a_bpd_alignment": p1a["bpd_alignment_summary"],
        "phase2_summary": p2["aggregate_arms"],
        "phase2_paired": p2["paired_mcnemar_pooled"],
    }
    (args.out / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"=== COMPLETE in {manifest['total_elapsed_s']}s | peak_vram={peak_vram_mib} MiB ===", flush=True)


if __name__ == "__main__":
    main()
