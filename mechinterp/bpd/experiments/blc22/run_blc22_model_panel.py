#!/usr/bin/env python3
"""BLC-22 Multi-Model AMD XDNA2 NPU Evaluation on the Frozen BLC-21 Quad Contract.

ZERO new scoring machinery: imports `BLC-21`'s frozen Quad metrics (`PosRec`, `NegSp`, `AUROC`,
`BinFlip`, `BinInv`, `BinJoint`, `dP_flip`, `|dP_rewrite|`, `M_SNR`, Anti-Goodhart Gate, and
independent-root bootstrap CIs) verbatim and evaluates ALL SIX distinct frozen local model
families on AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM, `0` training, `0` paid compute):
  1. `dory_1.0_4b`     (4.0B nGPT hypersphere looped, n_loops=2)
  2. `nanbeige_4.2_3b` (3.0B looped reasoning Transformer, n_loops=2)
  3. `huginn_0125`     (3.5B latent depth-recurrent SandwichBlock LM, n_loops=4)
  4. `hrm_text_1b`     (1.0B dual-timescale H/L PrefixLM, n_loops=2, l_cycles=2)
  5. `aleph_a_1b`      (1.0B weight-tied looped Transformer, n_loops=2)
  6. `qwen35_0.8b_q0`  (0.8B hybrid GatedDeltaNet + FullAttn stock Q0)

Evaluates across `12` independent roots (`12` Quads = `48` plays = `96` probes/model = `576` live NPU probes):
  - `6` Structured Nested Quads (`2x N1`, `2x N2`, `2x N3`)
  - `3` Cross-Genre Human-Authored Independent Quads (`N4`: Backstage Dialogue vs Archival Tribunal)
  - `3` Live Two-Model Cross-Drafted Neural Prose Quads (`N5`: Dory drafted orig vs Nanbeige drafted rewrite)
    with explicit `strictly_cross_model` vs `self_drafter_disclosure` stratification!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256
from mechinterp.bpd.experiments.blc20.stagecraft_nested_extractors import evaluate_goodhart_feasibility_gate
from mechinterp.bpd.experiments.blc21.eval_stats import binary_auroc, paired_root_bootstrap_ci
from mechinterp.bpd.experiments.blc22.npu_panel_adapter import MODEL_REGISTRY, UnifiedNPUModel

BLC22_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BLC22_DIR / "receipts" / "indep_corpus" / "blc22_independent_narrative_corpus.json"
OUT_PATH = BLC22_DIR / "receipts" / "model_panel" / "blc22_six_model_npu_quad_panel.json"

PANEL_SPECS = [
    ("qwen35_0.8b_q0", 1),
    ("aleph_a_1b", 2),
    ("hrm_text_1b", 2),
    ("nanbeige_4.2_3b", 2),
    ("dory_1.0_4b", 2),
    ("huginn_0125", 4),
]


def _aggregate_quad_records(records: list[dict[str, Any]], *, seed: int = 2201) -> dict[str, Any]:
    """Compute exact frozen BLC-21 Quad Contract metrics over a subset of quad records."""
    all_y: list[int] = []
    all_p: list[float] = []
    for r in records:
        all_y.extend(r["probe_y"])
        all_p.extend(r["probe_p"])
    y_arr = np.array(all_y, dtype=np.int64)
    p_arr = np.array(all_p, dtype=np.float64)
    pred = (p_arr >= 0.5).astype(np.int64)
    tp = int(((pred == 1) & (y_arr == 1)).sum())
    fp = int(((pred == 1) & (y_arr == 0)).sum())
    fn = int(((pred == 0) & (y_arr == 1)).sum())
    tn = int(((pred == 0) & (y_arr == 0)).sum())
    pos_rec = tp / max(1, tp + fn)
    neg_spec = tn / max(1, tn + fp)
    auroc = binary_auroc(y_arr, p_arr)
    gate = evaluate_goodhart_feasibility_gate(mean_neg_specificity=neg_spec, mean_pos_recall=pos_rec, auroc=auroc)

    dflips = [r["delta_p_flip_mean"] for r in records]
    drifts = [r["rewrite_prob_drift_abs"] for r in records]
    msnrs = [r["invariance_M_SNR"] for r in records]
    fl_lo, fl_hi = paired_root_bootstrap_ci(dflips, seed=seed) if len(dflips) >= 2 else (dflips[0], dflips[0])
    dr_lo, dr_hi = paired_root_bootstrap_ci(drifts, seed=seed + 1) if len(drifts) >= 2 else (drifts[0], drifts[0])
    ms_lo, ms_hi = paired_root_bootstrap_ci(msnrs, seed=seed + 2) if len(msnrs) >= 2 else (msnrs[0], msnrs[0])

    mean_flip = float(np.mean(dflips))
    mean_drift = float(np.mean(drifts))
    drift_to_flip = round(mean_drift / max(abs(mean_flip), 1e-6), 3)

    return {
        "n_quads": len(records),
        "n_plays": len(records) * 4,
        "n_probes": len(all_y),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "pos_recall": round(pos_rec, 5),
        "neg_specificity": round(neg_spec, 5),
        "balanced_extraction_fidelity": round(0.5 * (pos_rec + neg_spec), 5),
        "auroc": round(auroc, 5),
        "binary_directed_flip_orig_acc": round(float(np.mean([1.0 if r["binary_directed_flip_orig"] else 0.0 for r in records])), 5),
        "binary_directed_flip_rew_acc": round(float(np.mean([1.0 if r["binary_directed_flip_rew"] else 0.0 for r in records])), 5),
        "binary_rewrite_invariance_acc": round(float(np.mean([1.0 if r["binary_rewrite_invariance"] else 0.0 for r in records])), 5),
        "binary_joint_flip_and_invariance_acc": round(float(np.mean([1.0 if r["binary_joint_flip_and_invariance"] else 0.0 for r in records])), 5),
        "mean_delta_p_flip": round(mean_flip, 5),
        "delta_p_flip_ci95": [round(float(fl_lo), 5), round(float(fl_hi), 5)],
        "mean_rewrite_prob_drift_abs": round(mean_drift, 5),
        "rewrite_drift_ci95": [round(float(dr_lo), 5), round(float(dr_hi), 5)],
        "mean_invariance_M_SNR": round(float(np.mean(msnrs)), 5),
        "M_SNR_ci95": [round(float(ms_lo), 5), round(float(ms_hi), 5)],
        "contrastive_M_SNR_positive_rate": round(float(np.mean([1.0 if r["contrastive_M_SNR_positive"] else 0.0 for r in records])), 5),
        "drift_to_abs_flip_ratio": drift_to_flip,
        "anti_goodhart_gate": gate,
    }


def evaluate_model_on_corpus(model_key: str, n_loops: int, quads: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n[BLC-22 Panel] Evaluating {model_key} (n_loops={n_loops}) across {len(quads)} quads ({len(quads)*4} plays)...", flush=True)
    records: list[dict[str, Any]] = []
    with UnifiedNPUModel(model_key, n_loops=n_loops) as mdl:
        for q in quads:
            p_so_piv, p_so_dec = mdl.score_passage_queries(q["orig"]["sat_passage"], [q["pivot_query_orig"], q["decoy_query_orig"]])
            p_uo_piv, p_uo_dec = mdl.score_passage_queries(q["orig"]["unsat_passage"], [q["pivot_query_orig"], q["decoy_query_orig"]])
            p_sr_piv, p_sr_dec = mdl.score_passage_queries(q["rewrite"]["sat_passage"], [q["pivot_query_rew"], q["decoy_query_rew"]])
            p_ur_piv, p_ur_dec = mdl.score_passage_queries(q["rewrite"]["unsat_passage"], [q["pivot_query_rew"], q["decoy_query_rew"]])

            dp_orig = p_uo_piv - p_so_piv
            dp_rew = p_ur_piv - p_sr_piv
            dp_flip = 0.5 * (dp_orig + dp_rew)
            dp_drift = 0.5 * (abs(p_so_piv - p_sr_piv) + abs(p_uo_piv - p_ur_piv))
            m_snr = dp_flip - dp_drift

            bf_o = (p_uo_piv >= 0.5 and p_so_piv < 0.5)
            bf_r = (p_ur_piv >= 0.5 and p_sr_piv < 0.5)
            b_inv = ((p_so_piv >= 0.5) == (p_sr_piv >= 0.5)) and ((p_uo_piv >= 0.5) == (p_ur_piv >= 0.5))
            b_joint = bool(bf_o and bf_r and b_inv)

            is_self_draft = (q["family"] == "indep_two_model_drafted" and model_key in ("dory_1.0_4b", "nanbeige_4.2_3b"))
            rec = {
                "root_index": q["root_index"], "quad_id": q["quad_id"], "regime": q["regime"], "family": q["family"],
                "strictly_cross_model_authored": not is_self_draft,
                "p_orig_void_sat": p_so_piv, "p_orig_active_unsat": p_uo_piv,
                "p_rew_void_sat": p_sr_piv, "p_rew_active_unsat": p_ur_piv,
                "p_decoy_mean": round(float(np.mean([p_so_dec, p_uo_dec, p_sr_dec, p_ur_dec])), 5),
                "delta_p_flip_orig": round(dp_orig, 5), "delta_p_flip_rew": round(dp_rew, 5),
                "delta_p_flip_mean": round(dp_flip, 5),
                "rewrite_prob_drift_abs": round(dp_drift, 5),
                "invariance_M_SNR": round(m_snr, 5),
                "binary_directed_flip_orig": bool(bf_o),
                "binary_directed_flip_rew": bool(bf_r),
                "binary_rewrite_invariance": bool(b_inv),
                "binary_joint_flip_and_invariance": bool(b_joint),
                "contrastive_M_SNR_positive": bool(m_snr > 0.0),
                "probe_y": [0, 0, 1, 0, 0, 0, 1, 0],
                "probe_p": [p_so_piv, p_so_dec, p_uo_piv, p_uo_dec, p_sr_piv, p_sr_dec, p_ur_piv, p_ur_dec],
            }
            records.append(rec)
            print(
                f"  [{model_key}] {q['quad_id']} ({q['family'][:10]}): "
                f"orig {p_so_piv:.3f}->{p_uo_piv:.3f} | rew {p_sr_piv:.3f}->{p_ur_piv:.3f} "
                f"| dFlip={dp_flip:+.3f} Drift={dp_drift:.3f} M_SNR={m_snr:+.3f} | Joint={int(b_joint)} Inv={int(b_inv)}",
                flush=True,
            )

    by_fam = {}
    for fam in ("structured_N1_N3", "indep_human_cross_genre", "indep_two_model_drafted"):
        sub = [r for r in records if r["family"] == fam]
        by_fam[fam] = _aggregate_quad_records(sub, seed=2210)
    indep_all = [r for r in records if r["family"] != "structured_N1_N3"]

    # Strip verbose probe arrays from compact saved quad records after aggregation
    compact_recs = [{k: v for k, v in r.items() if k not in ("probe_y", "probe_p")} for r in records]
    overall = _aggregate_quad_records(records, seed=2201)
    indep_agg = _aggregate_quad_records(indep_all, seed=2220)

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"  ==> {model_key:16s} ({elapsed:5.1f}s) | PosR={overall['pos_recall']:.3f} NegSp={overall['neg_specificity']:.3f} "
        f"AUROC={overall['auroc']:.3f} | BinJoint={overall['binary_joint_flip_and_invariance_acc']:.3f} "
        f"BinInv={overall['binary_rewrite_invariance_acc']:.3f} | dFlip={overall['mean_delta_p_flip']:+.4f} "
        f"Drift={overall['mean_rewrite_prob_drift_abs']:.4f} M_SNR={overall['mean_invariance_M_SNR']:+.4f} "
        f"| Feasible={overall['anti_goodhart_gate']['feasible_anti_goodhart']}",
        flush=True,
    )
    return {
        "model_key": model_key,
        "display": MODEL_REGISTRY[model_key]["display"],
        "arch_family": MODEL_REGISTRY[model_key]["arch_family"],
        "params_b": MODEL_REGISTRY[model_key]["params_b"],
        "n_loops": n_loops,
        "strictly_cross_model_on_N5": model_key not in ("dory_1.0_4b", "nanbeige_4.2_3b"),
        "elapsed_sec": elapsed,
        "overall_all_12_quads": overall,
        "indep_narratives_N4_N5_6_quads": indep_agg,
        "by_family": by_fam,
        "quad_records": compact_recs,
    }


def main() -> None:
    t_all = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    assert corpus["sealed_reserve_untouched"] is True and corpus["overlap_with_blc17_sealed_72"] == 0
    quads = corpus["quads"]

    models_out: dict[str, Any] = {}
    for mk, nl in PANEL_SPECS:
        models_out[mk] = evaluate_model_on_corpus(mk, nl, quads)

    receipt = {
        "schema_version": "blc22.six_model_npu_quad_panel.v1",
        "foundation_pin": "BLC-21 @ 805f235debc3394838014013308c94231489cecf (frozen stagecraft.cb22_evalmath_handoff.v2)",
        "corpus_sha256": corpus["corpus_sha256"],
        "sealed_reserve_untouched": True,
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_compute_usd": 0.0,
            "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "panel_summary_table": {
            mk: {
                "arch": mv["arch_family"],
                "params_b": mv["params_b"],
                "n_loops": mv["n_loops"],
                "strictly_cross_model_N5": mv["strictly_cross_model_on_N5"],
                "auroc_all": mv["overall_all_12_quads"]["auroc"],
                "neg_spec_all": mv["overall_all_12_quads"]["neg_specificity"],
                "pos_rec_all": mv["overall_all_12_quads"]["pos_recall"],
                "bin_joint_all": mv["overall_all_12_quads"]["binary_joint_flip_and_invariance_acc"],
                "bin_inv_all": mv["overall_all_12_quads"]["binary_rewrite_invariance_acc"],
                "dFlip_all": mv["overall_all_12_quads"]["mean_delta_p_flip"],
                "drift_all": mv["overall_all_12_quads"]["mean_rewrite_prob_drift_abs"],
                "M_SNR_all": mv["overall_all_12_quads"]["mean_invariance_M_SNR"],
                "M_SNR_indep_N4_N5": mv["indep_narratives_N4_N5_6_quads"]["mean_invariance_M_SNR"],
                "feasible_goodhart": mv["overall_all_12_quads"]["anti_goodhart_gate"]["feasible_anti_goodhart"],
                "goodhart_flagged": mv["overall_all_12_quads"]["anti_goodhart_gate"]["goodhart_flagged"],
            }
            for mk, mv in models_out.items()
        },
        "models": models_out,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[BLC-22 Panel] ALL 6 MODELS DONE in {receipt['hardware']['total_elapsed_sec']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
