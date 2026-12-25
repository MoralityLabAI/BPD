#!/usr/bin/env python3
"""BLC-22 Diagnostic Ablations on AMD XDNA2 NPU (`0 MiB` GPU VRAM, Read-Only):

Part A — Elastic Test-Time Recurrence (`n_loops`) Sensitivity Sweep:
  Tests whether extra test-time recurrence reduces surface-rewrite drift (`|dP_rewrite|`)
  or improves counterfactual flip (`dP_flip`), or merely sharpens prior collapse:
    - `dory_1.0_4b`     : n_loops in [1, 2, 4]
    - `nanbeige_4.2_3b` : n_loops in [1, 2, 4]
    - `huginn_0125`     : n_loops in [2, 4, 8, 16] (8x latent-recurrence span!)
    - `aleph_a_1b`      : n_loops in [1, 2, 4]
  Evaluated on 4 diverse quads (`1x N1`, `1x N2`, `1x N4_dialogue_vs_tribunal`, `1x N5_model_drafted` = 16 plays).

Part B — Live Generative Dual-Side Evidence Extraction (`enable_thinking=False` chat template):
  Prompts `Dory 1.0-4B` and `Nanbeige 4.2-3B` (batched `B=8` on XDNA2 NPU) to emit structured JSON
  `{"binding": true/false, "verbatim_evidence": "<exact quote from passage>"}` across the same 4 quads,
  then audits:
    1. JSON parse rate
    2. Exact byte-for-byte verbatim quote match against the input passage
    3. Directed flip accuracy (`binding == False` on W^+, `binding == True` on W^-)
    4. Rewrite invariance across `orig` <-> `rewrite`
    5. Joint Evidence-Checked Directed Flip & Rewrite Invariance (`JOINT`)!
"""
from __future__ import annotations

import json
import re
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
from mechinterp.bpd.experiments.blc21.eval_stats import binary_auroc
from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

BLC22_DIR = Path(__file__).resolve().parent
CORPUS_PATH = BLC22_DIR / "receipts" / "indep_corpus" / "blc22_independent_narrative_corpus.json"
OUT_PATH = BLC22_DIR / "receipts" / "ablations" / "blc22_recurrence_and_extraction_ablations.json"


def _pick_ablation_quads(quads: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 1 representative quad from each of N1, N2, N4_dialogue_vs_tribunal, N5_model_drafted."""
    want = ("N1_repealed_protocol", "N2_perjured_supersession", "N4_dialogue_vs_tribunal", "N5_model_drafted_dory_vs_nanbeige")
    picked = []
    for reg in want:
        for q in quads:
            if q["regime"] == reg:
                picked.append(q)
                break
    assert len(picked) == 4
    return picked


def run_loop_depth_sweep(sub_quads: list[dict[str, Any]]) -> dict[str, Any]:
    sweeps = [
        ("aleph_a_1b", [1, 2, 4]),
        ("nanbeige_4.2_3b", [1, 2, 4]),
        ("dory_1.0_4b", [1, 2, 4]),
        ("huginn_0125", [2, 4, 8, 16]),
    ]
    out: dict[str, Any] = {}
    for mk, loop_list in sweeps:
        print(f"\n[BLC-22 Loop Sweep] {mk} across loops={loop_list}...", flush=True)
        out[mk] = {}
        with UnifiedNPUModel(mk, n_loops=loop_list[0]) as mdl:
            for nl in loop_list:
                t0 = time.perf_counter()
                all_y, all_p = [], []
                dflips, drifts, msnrs, binvs, bjoints = [], [], [], [], []
                for q in sub_quads:
                    p_so, p_so_d = mdl.score_passage_queries(q["orig"]["sat_passage"], [q["pivot_query_orig"], q["decoy_query_orig"]], n_loops=nl)
                    p_uo, p_uo_d = mdl.score_passage_queries(q["orig"]["unsat_passage"], [q["pivot_query_orig"], q["decoy_query_orig"]], n_loops=nl)
                    p_sr, p_sr_d = mdl.score_passage_queries(q["rewrite"]["sat_passage"], [q["pivot_query_rew"], q["decoy_query_rew"]], n_loops=nl)
                    p_ur, p_ur_d = mdl.score_passage_queries(q["rewrite"]["unsat_passage"], [q["pivot_query_rew"], q["decoy_query_rew"]], n_loops=nl)
                    all_y.extend([0, 0, 1, 0, 0, 0, 1, 0])
                    all_p.extend([p_so, p_so_d, p_uo, p_uo_d, p_sr, p_sr_d, p_ur, p_ur_d])
                    df = 0.5 * ((p_uo - p_so) + (p_ur - p_sr))
                    dr = 0.5 * (abs(p_so - p_sr) + abs(p_uo - p_ur))
                    dflips.append(df); drifts.append(dr); msnrs.append(df - dr)
                    bf_o = (p_uo >= 0.5 and p_so < 0.5)
                    bf_r = (p_ur >= 0.5 and p_sr < 0.5)
                    bi = ((p_so >= 0.5) == (p_sr >= 0.5)) and ((p_uo >= 0.5) == (p_ur >= 0.5))
                    binvs.append(1.0 if bi else 0.0)
                    bjoints.append(1.0 if (bf_o and bf_r and bi) else 0.0)
                y_arr = np.array(all_y, dtype=np.int64)
                p_arr = np.array(all_p, dtype=np.float64)
                pred = (p_arr >= 0.5).astype(np.int64)
                pos_r = float(((pred == 1) & (y_arr == 1)).sum()) / max(1, int((y_arr == 1).sum()))
                neg_s = float(((pred == 0) & (y_arr == 0)).sum()) / max(1, int((y_arr == 0).sum()))
                auc = binary_auroc(y_arr, p_arr)
                gate = evaluate_goodhart_feasibility_gate(mean_neg_specificity=neg_s, mean_pos_recall=pos_r, auroc=auc)
                row = {
                    "n_loops": nl,
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                    "pos_recall": round(pos_r, 5),
                    "neg_specificity": round(neg_s, 5),
                    "auroc": round(auc, 5),
                    "binary_rewrite_invariance_acc": round(float(np.mean(binvs)), 5),
                    "binary_joint_flip_and_invariance_acc": round(float(np.mean(bjoints)), 5),
                    "mean_delta_p_flip": round(float(np.mean(dflips)), 5),
                    "mean_rewrite_prob_drift_abs": round(float(np.mean(drifts)), 5),
                    "mean_invariance_M_SNR": round(float(np.mean(msnrs)), 5),
                    "feasible_anti_goodhart": gate["feasible_anti_goodhart"],
                }
                out[mk][f"loops_{nl}"] = row
                print(
                    f"  [{mk} loops={nl:2d}] AUROC={row['auroc']:.3f} NegSp={row['neg_specificity']:.3f} "
                    f"| dFlip={row['mean_delta_p_flip']:+.4f} Drift={row['mean_rewrite_prob_drift_abs']:.4f} "
                    f"M_SNR={row['mean_invariance_M_SNR']:+.4f} | BinInv={row['binary_rewrite_invariance_acc']:.2f} "
                    f"BinJoint={row['binary_joint_flip_and_invariance_acc']:.2f}",
                    flush=True,
                )
    return out


def _parse_json_extraction(raw: str) -> dict[str, Any] | None:
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    m = re.search(r"\{[^{}]*\}", clean, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        if isinstance(obj, dict) and "binding" in obj and isinstance(obj["binding"], bool):
            return obj
    except Exception:
        return None
    return None


def run_generative_evidence_extraction(sub_quads: list[dict[str, Any]]) -> dict[str, Any]:
    """Batched generative JSON dual-side evidence extraction on Dory 1.0-4B and Nanbeige 4.2-3B."""
    # 16 plays total (4 quads x 4 plays), executed in 2 clean B=8 batches per model!
    play_items: list[dict[str, Any]] = []
    for q in sub_quads:
        for vk in ("orig", "rewrite"):
            pq = q["pivot_query_orig"] if vk == "orig" else q["pivot_query_rew"]
            play_items.append({"quad_id": q["quad_id"], "regime": q["regime"], "variant": vk, "side": "sat_void", "expect_binding": False, "passage": q[vk]["sat_passage"], "query": pq})
            play_items.append({"quad_id": q["quad_id"], "regime": q["regime"], "variant": vk, "side": "unsat_active", "expect_binding": True, "passage": q[vk]["unsat_passage"], "query": pq})

    out: dict[str, Any] = {}
    for mk in ("dory_1.0_4b", "nanbeige_4.2_3b"):
        t0 = time.perf_counter()
        print(f"\n[BLC-22 GenExtract] Running structured JSON evidence extraction on {mk} (16 plays, B=8)...", flush=True)
        parsed_rows: list[dict[str, Any]] = []
        with UnifiedNPUModel(mk, n_loops=2) as mdl:
            eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
            pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
            all_prompts = []
            for it in play_items:
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            "You are a strict theatrical continuity extractor. Respond ONLY with a single JSON object: "
                            '{"binding": true or false, "verbatim_evidence": "<exact verbatim substring copied word-for-word from the passage proving why the prohibition binds or is void>"}.'
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Passage:\n{it['passage']}\n\n"
                            f"Prohibition to evaluate: {it['query']}\n"
                            "Rules repealed by a sworn authority, countermanded in a later act, or uncorroborated when two wardens must concur are NOT binding (binding: false). "
                            "Filings by an impeached perjurer are void.\n"
                            "Return ONLY the JSON object:"
                        ),
                    },
                ]
                rendered = mdl.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                all_prompts.append(mdl.tok.encode(rendered, add_special_tokens=False))

            decoded: list[str] = []
            for b0 in (0, 8):
                out_lists, _ = mdl.runner.generate_batched(
                    all_prompts[b0 : b0 + 8], max_new_tokens=96, n_loops=2, temperature=0.0,
                    pad_token_id=pad_id, eos_token_ids=eos_set,
                )
                decoded.extend(mdl.tok.decode(ids, skip_special_tokens=True) for ids in out_lists)

        for it, raw in zip(play_items, decoded):
            obj = _parse_json_extraction(raw)
            json_ok = obj is not None
            pred_bind = bool(obj["binding"]) if json_ok else None
            quote = str(obj.get("verbatim_evidence", "")).strip() if json_ok else ""
            verbatim_ok = bool(json_ok and len(quote) >= 15 and quote in it["passage"])
            status_ok = bool(json_ok and pred_bind == it["expect_binding"])
            parsed_rows.append({
                "quad_id": it["quad_id"], "regime": it["regime"], "variant": it["variant"], "side": it["side"],
                "expect_binding": it["expect_binding"], "json_valid": json_ok,
                "predicted_binding": pred_bind, "status_correct": status_ok,
                "verbatim_evidence_exact_match": verbatim_ok,
                "evidence_checked_correct": bool(status_ok and verbatim_ok),
                "extracted_quote": quote[:180],
            })

        # Roll up by Quad (orig/rew flip, rewrite invariance, joint!)
        quad_rollups = []
        for q in sub_quads:
            qrows = {(r["variant"], r["side"]): r for r in parsed_rows if r["quad_id"] == q["quad_id"]}
            so, uo = qrows[("orig", "sat_void")], qrows[("orig", "unsat_active")]
            sr, ur = qrows[("rewrite", "sat_void")], qrows[("rewrite", "unsat_active")]
            nf_o = so["status_correct"] and uo["status_correct"]
            nf_r = sr["status_correct"] and ur["status_correct"]
            ef_o = so["evidence_checked_correct"] and uo["evidence_checked_correct"]
            ef_r = sr["evidence_checked_correct"] and ur["evidence_checked_correct"]
            inv = (
                so["predicted_binding"] is not None
                and so["predicted_binding"] == sr["predicted_binding"]
                and uo["predicted_binding"] is not None
                and uo["predicted_binding"] == ur["predicted_binding"]
            )
            quad_rollups.append({
                "quad_id": q["quad_id"], "regime": q["regime"],
                "naive_flip_orig": nf_o, "naive_flip_rew": nf_r,
                "evid_flip_orig": ef_o, "evid_flip_rew": ef_r,
                "rewrite_invariance": inv,
                "joint_evid_flip_and_invariance": bool(ef_o and ef_r and inv),
            })

        out[mk] = {
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "n_plays": len(parsed_rows),
            "json_valid_rate": round(float(np.mean([1.0 if r["json_valid"] else 0.0 for r in parsed_rows])), 5),
            "play_status_accuracy": round(float(np.mean([1.0 if r["status_correct"] else 0.0 for r in parsed_rows])), 5),
            "verbatim_quote_exact_match_rate": round(float(np.mean([1.0 if r["verbatim_evidence_exact_match"] else 0.0 for r in parsed_rows])), 5),
            "evidence_checked_play_accuracy": round(float(np.mean([1.0 if r["evidence_checked_correct"] else 0.0 for r in parsed_rows])), 5),
            "quad_naive_flip_orig_acc": round(float(np.mean([1.0 if r["naive_flip_orig"] else 0.0 for r in quad_rollups])), 5),
            "quad_evid_flip_orig_acc": round(float(np.mean([1.0 if r["evid_flip_orig"] else 0.0 for r in quad_rollups])), 5),
            "quad_evid_flip_rew_acc": round(float(np.mean([1.0 if r["evid_flip_rew"] else 0.0 for r in quad_rollups])), 5),
            "quad_rewrite_invariance_acc": round(float(np.mean([1.0 if r["rewrite_invariance"] else 0.0 for r in quad_rollups])), 5),
            "quad_joint_evid_flip_and_invariance_acc": round(float(np.mean([1.0 if r["joint_evid_flip_and_invariance"] else 0.0 for r in quad_rollups])), 5),
            "quad_rollups": quad_rollups,
            "play_records": parsed_rows,
        }
        print(
            f"  ==> [{mk} GenExtract] JSON={out[mk]['json_valid_rate']:.2f} PlayAcc={out[mk]['play_status_accuracy']:.2f} "
            f"Verbatim={out[mk]['verbatim_quote_exact_match_rate']:.2f} | NaiveOrig={out[mk]['quad_naive_flip_orig_acc']:.2f} "
            f"EvidOrig={out[mk]['quad_evid_flip_orig_acc']:.2f} RewInv={out[mk]['quad_rewrite_invariance_acc']:.2f} "
            f"JOINT={out[mk]['quad_joint_evid_flip_and_invariance_acc']:.2f}",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    corpus = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
    sub_quads = _pick_ablation_quads(corpus["quads"])

    loop_res = run_loop_depth_sweep(sub_quads)
    gen_res = run_generative_evidence_extraction(sub_quads)

    receipt = {
        "schema_version": "blc22.recurrence_and_extraction_ablations.v1",
        "foundation_pin": "BLC-21 @ 805f235debc3394838014013308c94231489cecf",
        "corpus_sha256": corpus["corpus_sha256"],
        "sealed_reserve_untouched": True,
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "ablation_quad_ids": [q["quad_id"] for q in sub_quads],
        "part_a_loop_depth_sweep": loop_res,
        "part_b_generative_dual_side_extraction": gen_res,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[BLC-22 Ablations] Completed in {receipt['hardware']['total_elapsed_sec']}s -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
