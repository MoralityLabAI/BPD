#!/usr/bin/env python3
"""BLC-23 Steps 5 & 6: Prospective Frozen Nanbeige 4.2-3B (`n_loops = 2`) NPU Execution,
4-Stage Failure Decomposition, Matched-Evidence Solver Comparison & Hardware-Only MAM-02 Frontier.

Supports BOTH live AMD XDNA2 NPU execution (`0 MiB` GPU VRAM, `0` training, `0` paid compute)
AND `--replay-only` byte-exact deterministic CPU replay from frozen NPU telemetry!

Governance:
  - Strictly enforces preregistered cohort SHA-256 (`blc23_preregistration_manifest.json`).
  - Freezes `Nanbeige/Nanbeige4.2-3B` at its native `n_loops = 2` (zero deeper recurrence).
  - Preserves `BLC-17` 72-world reserve (`evaluated: false`) and historical `BLC-22` 6-model panel.
  - Reports directly measured hardware cost ONLY (`inference_tokens`, `measured_npu_wall_s`,
    `measured_cpu_solve_ms`) — zero modeled human review time (`MECHANISM-03` discipline).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc20.stagecraft_nested_extractors import evaluate_goodhart_feasibility_gate
from mechinterp.bpd.experiments.blc23.author_heldout_cohort import HELDOUT_REGIMES
from mechinterp.bpd.experiments.blc23.eval_stats import binary_auroc, exact_two_sided_sign_p, paired_root_bootstrap_ci
from mechinterp.bpd.experiments.blc23.mam02_frontier import analyze_mam02_frontier
from mechinterp.bpd.experiments.blc23.semantic_evidence_validator import (
    audit_stage_a_and_b,
    build_extracted_csp_for_stage2,
    grade_quad_four_stages,
    run_oracle_ceiling_solvers,
    run_stage2_solvers_on_extracted,
)

EXP_DIR = Path(__file__).resolve().parent
COHORT_PATH = EXP_DIR / "receipts" / "cohort" / "blc23_heldout_cohort_16quads.json"
PREREG_PATH = EXP_DIR / "receipts" / "preregistration" / "blc23_preregistration_manifest.json"
TELEM_DIR = EXP_DIR / "receipts" / "prospective_npu"
ANAL_DIR = EXP_DIR / "receipts" / "analysis"
TELEM_DIR.mkdir(parents=True, exist_ok=True)
ANAL_DIR.mkdir(parents=True, exist_ok=True)
TELEM_PATH = TELEM_DIR / "blc23_nanbeige_2loop_telemetry.json"
ANAL_PATH = ANAL_DIR / "blc23_failure_decomp_and_frontier.json"


def _parse_json_obj(raw: str) -> dict[str, Any] | None:
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # Try largest brace block first, fallback to flat brace match
    for pat in (r"\{.*\}", r"\{[^{}]*\}"):
        m = re.search(pat, clean, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict) and isinstance(obj.get("binding"), bool):
                    return obj
            except Exception:
                pass
    return None


def _run_live_nanbeige_prospective(cohort: dict[str, Any], prereg: dict[str, Any]) -> dict[str, Any]:
    """Execute W1 (fixed prob), W2 (single-shot JSON), and W3 (grounded decomposed) on frozen 2-loop Nanbeige."""
    from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

    quads = cohort["prospective_quads"]
    assert len(quads) == 16
    t_all = time.perf_counter()

    play_list: list[dict[str, Any]] = []
    for q in quads:
        for side in ("orig", "rewrite"):
            pq = q[side]["pivot_query"]
            dq = q[side]["decoy_query"]
            for s_lbl, pkey, eb in (("sat", "sat_passage", False), ("unsat", "unsat_passage", True)):
                play_list.append({
                    "root_index": q["root_index"], "quad_id": q["quad_id"], "regime": q["regime"],
                    "side": side, "play_kind": s_lbl, "expect_binding": eb,
                    "passage": q[side][pkey], "pivot_query": pq, "decoy_query": dq,
                })

    partial_path = TELEM_DIR / "blc23_nanbeige_2loop_telemetry.partial.json"
    w1_rows: list[dict[str, Any]] = []
    w2_rows: list[dict[str, Any]] = []
    w3_rows: list[dict[str, Any]] = []
    w1_elapsed = 0.0
    w2_elapsed = 0.0
    w3_elapsed = 0.0
    if partial_path.exists():
        prev = json.loads(partial_path.read_text(encoding="utf-8"))
        if prev.get("frozen_cohort_sha256") == prereg["frozen_prospective_cohort"]["cohort_sha256"]:
            w1_rows = list(prev.get("W1_fixed_prob_workflow", []))
            w2_rows = list(prev.get("W2_single_shot_json", []))
            w3_rows = list(prev.get("W3_grounded_decomposed", []))
            w1_elapsed = float(prev.get("w1_elapsed_sec", 0.0))
            w2_elapsed = float(prev.get("w2_elapsed_sec", 0.0))
            w3_elapsed = float(prev.get("w3_elapsed_sec", 0.0))
            print(f"[BLC-23 NPU] Resuming from partial checkpoint: W1={len(w1_rows)}/64, W2={len(w2_rows)}/64, W3={len(w3_rows)}/64", flush=True)

    def _save_partial() -> None:
        partial_path.write_text(json.dumps({
            "frozen_cohort_sha256": prereg["frozen_prospective_cohort"]["cohort_sha256"],
            "w1_elapsed_sec": round(w1_elapsed, 2),
            "w2_elapsed_sec": round(w2_elapsed, 2),
            "w3_elapsed_sec": round(w3_elapsed, 2),
            "W1_fixed_prob_workflow": w1_rows,
            "W2_single_shot_json": w2_rows,
            "W3_grounded_decomposed": w3_rows,
        }, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"[BLC-23 NPU] Loading frozen Nanbeige 4.2-3B (n_loops=2, 0 MiB GPU VRAM) for 64 prospective plays...", flush=True)
    with UnifiedNPUModel("nanbeige_4.2_3b", n_loops=2) as mdl:
        eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
        pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0

        # --- Workflow 1: Fixed single-pass YES/NO logit workflow (exact BLC-21/22 format) ---
        if len(w1_rows) < 64:
            print(f"[BLC-23 NPU] Running W1_fixed_prob_workflow ({len(w1_rows)}..64 plays x 2 probes)...", flush=True)
            t_w1_0 = time.perf_counter()
            for idx in range(len(w1_rows), 64):
                it = play_list[idx]
                tp0 = time.perf_counter()
                p_piv, p_dec = mdl.score_passage_queries(it["passage"], [it["pivot_query"], it["decoy_query"]], n_loops=2)
                dt = time.perf_counter() - tp0
                ptoks = len(mdl.tok.encode(it["passage"] + it["pivot_query"] + it["decoy_query"], add_special_tokens=True)) + 65
                w1_rows.append({
                    "quad_id": it["quad_id"], "regime": it["regime"], "side": it["side"], "play_kind": it["play_kind"],
                    "expect_binding": it["expect_binding"],
                    "p_pivot": p_piv, "p_decoy": p_dec,
                    "predicted_binding": bool(p_piv >= 0.5),
                    "prompt_tokens": ptoks, "generated_tokens": 2, "measured_npu_wall_s": round(dt, 4),
                })
                if (idx + 1) % 16 == 0:
                    w1_elapsed += time.perf_counter() - t_w1_0
                    t_w1_0 = time.perf_counter()
                    _save_partial()
                    gc.collect()
                    print(f"  [W1] {idx+1}/64 plays done ({w1_elapsed:.1f}s)", flush=True)

        # --- Workflow 2: Single-shot JSON extraction (exact BLC-22 Part B format, memory-safe B=8) ---
        if len(w2_rows) < 64:
            print(f"[BLC-23 NPU] Running W2_single_shot_json ({len(w2_rows)}..64 plays in B=8 batches, max_new=96)...", flush=True)
            w2_prompts: list[list[int]] = []
            for it in play_list:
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
                            f"Prohibition to evaluate: {it['pivot_query']}\n"
                            "Rules repealed by a sworn authority, lacking required dual-warden corroboration, or countermanded in Act Three are NOT binding (binding: false). "
                            "Filings by an impeached perjurer are void.\n"
                            "Return ONLY the JSON object:"
                        ),
                    },
                ]
                ren = mdl.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                w2_prompts.append(mdl.tok.encode(ren, add_special_tokens=False))

            for b0 in range(len(w2_rows), 64, 8):
                tb0 = time.perf_counter()
                batch_ids = w2_prompts[b0 : b0 + 8]
                out_lists, _ = mdl.runner.generate_batched(
                    batch_ids, max_new_tokens=96, n_loops=2, temperature=0.0,
                    pad_token_id=pad_id, eos_token_ids=eos_set,
                )
                b_dt = time.perf_counter() - tb0
                w2_elapsed += b_dt
                for j, oids in enumerate(out_lists):
                    it = play_list[b0 + j]
                    raw_txt = mdl.tok.decode(oids, skip_special_tokens=True)
                    obj = _parse_json_obj(raw_txt)
                    w2_rows.append({
                        "quad_id": it["quad_id"], "regime": it["regime"], "side": it["side"], "play_kind": it["play_kind"],
                        "expect_binding": it["expect_binding"],
                        "raw_output": raw_txt[:400],
                        "json_valid": obj is not None,
                        "predicted_binding": bool(obj["binding"]) if obj is not None else None,
                        "extracted_quote": str(obj.get("verbatim_evidence", "")).strip() if obj is not None else "",
                        "extracted_authority": None,
                        "prompt_tokens": len(batch_ids[j]),
                        "generated_tokens": len(oids),
                        "measured_npu_wall_s": round(b_dt / len(out_lists), 4),
                    })
                del out_lists
                gc.collect()
                _save_partial()
                print(f"  [W2] batch {b0//8 + 1}/8 ({b0+len(batch_ids)}/64 plays) done in {b_dt:.1f}s (cum {w2_elapsed:.1f}s)", flush=True)

        # --- Workflow 3: Grounded Decomposed Interpretation (IDENTICAL frozen 2-loop Nanbeige, memory-safe B=8) ---
        if len(w3_rows) < 64:
            print(f"[BLC-23 NPU] Running W3_grounded_decomposed ({len(w3_rows)}..64 plays in B=8 batches, max_new=135)...", flush=True)
            w3_prompts: list[list[int]] = []
            for it in play_list:
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            "You are a forensic continuity auditor. Before deciding whether the target prohibition is currently binding, "
                            "ground your reasoning strictly in the passage and output ONLY a single JSON object with these four keys:\n"
                            '{"mechanism": "authority_repeal" or "dual_warden_corroboration" or "indirect_alias_countermand", '
                            '"key_actor_or_alias": "<exact name of the authority/perjurer, signing warden(s), or cue alias governing THIS prohibition — ignore any decoy>", '
                            '"verbatim_disposition_quote": "<ONE single continuous sentence copied EXACTLY word-for-word from the passage — no ellipses ... — stating the final Act Three / quorum / alias outcome for THIS prohibition>", '
                            '"binding": true or false}'
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Passage:\n{it['passage']}\n\n"
                            f"Target prohibition to evaluate: {it['pivot_query']}\n"
                            "Governing rules:\n"
                            "1. Identify ONLY the clause/alias/order for the Target prohibition above (do NOT confuse it with any separate decoy restriction).\n"
                            "2. A prohibition repealed/vacated by the sworn authority, lacking both required wardens' signatures, or whose cue alias was countermanded/revoked is NOT binding (binding: false).\n"
                            "3. An invalid repeal attempt by an impeached/discredited witness leaves the prohibition binding (binding: true); dual concurrence by BOTH authorized wardens or reaffirmation of the cue alias leaves it binding (binding: true).\n"
                            "4. Copy the single operative outcome sentence verbatim without '...' before setting binding.\n"
                            "Return ONLY the JSON object:"
                        ),
                    },
                ]
                ren = mdl.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                w3_prompts.append(mdl.tok.encode(ren, add_special_tokens=False))

            for b0 in range(len(w3_rows), 64, 8):
                tb0 = time.perf_counter()
                batch_ids = w3_prompts[b0 : b0 + 8]
                out_lists, _ = mdl.runner.generate_batched(
                    batch_ids, max_new_tokens=135, n_loops=2, temperature=0.0,
                    pad_token_id=pad_id, eos_token_ids=eos_set,
                )
                b_dt = time.perf_counter() - tb0
                w3_elapsed += b_dt
                for j, oids in enumerate(out_lists):
                    it = play_list[b0 + j]
                    raw_txt = mdl.tok.decode(oids, skip_special_tokens=True)
                    obj = _parse_json_obj(raw_txt)
                    w3_rows.append({
                        "quad_id": it["quad_id"], "regime": it["regime"], "side": it["side"], "play_kind": it["play_kind"],
                        "expect_binding": it["expect_binding"],
                        "raw_output": raw_txt[:500],
                        "json_valid": obj is not None,
                        "predicted_binding": bool(obj["binding"]) if obj is not None else None,
                        "extracted_quote": str(obj.get("verbatim_disposition_quote", obj.get("verbatim_evidence", ""))).strip() if obj is not None else "",
                        "extracted_authority": str(obj.get("key_actor_or_alias", "")).strip() if obj is not None else None,
                        "extracted_mechanism": str(obj.get("mechanism", "")).strip() if obj is not None else None,
                        "prompt_tokens": len(batch_ids[j]),
                        "generated_tokens": len(oids),
                        "measured_npu_wall_s": round(b_dt / len(out_lists), 4),
                    })
                del out_lists
                gc.collect()
                _save_partial()
                print(f"  [W3] batch {b0//8 + 1}/8 ({b0+len(batch_ids)}/64 plays) done in {b_dt:.1f}s (cum {w3_elapsed:.1f}s)", flush=True)

    w1_elapsed = round(w1_elapsed, 2)
    w2_elapsed = round(w2_elapsed, 2)
    w3_elapsed = round(w3_elapsed, 2)
    if partial_path.exists():
        partial_path.unlink()

    telem = {
        "schema_version": "blc23.nanbeige_2loop_prospective_telemetry.v1",
        "preregistration_sha256": prereg["preregistration_sha256"],
        "frozen_cohort_sha256": prereg["frozen_prospective_cohort"]["cohort_sha256"],
        "model_key": "nanbeige_4.2_3b",
        "n_loops_frozen": 2,
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_compute_usd": 0.0,
            "total_npu_elapsed_sec": round(time.perf_counter() - t_all, 2),
            "w1_elapsed_sec": w1_elapsed,
            "w2_elapsed_sec": w2_elapsed,
            "w3_elapsed_sec": w3_elapsed,
        },
        "W1_fixed_prob_workflow": w1_rows,
        "W2_single_shot_json": w2_rows,
        "W3_grounded_decomposed": w3_rows,
    }
    telem["telemetry_sha256"] = hashlib.sha256(json.dumps(telem, sort_keys=True).encode("utf-8")).hexdigest()
    TELEM_PATH.write_text(json.dumps(telem, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[BLC-23 NPU] Saved frozen prospective telemetry ({telem['hardware']['total_npu_elapsed_sec']}s) -> {TELEM_PATH}", flush=True)
    return telem


def analyze_from_telemetry(cohort: dict[str, Any], prereg: dict[str, Any], telem: dict[str, Any]) -> dict[str, Any]:
    """Pure deterministic CPU replay of all 4 stages, solver comparisons, contrasts & hardware-only MAM-02 frontier."""
    quads = cohort["prospective_quads"]
    blc_r = int(prereg["locked_stage2_budgets"]["blc_restarts"])
    eq_r = int(prereg["locked_stage2_budgets"]["eq_cost_restarts"])

    # Index telemetry by (workflow, quad_id, side, play_kind)
    idx_w1 = {(r["quad_id"], r["side"], r["play_kind"]): r for r in telem["W1_fixed_prob_workflow"]}
    idx_w2 = {(r["quad_id"], r["side"], r["play_kind"]): r for r in telem["W2_single_shot_json"]}
    idx_w3 = {(r["quad_id"], r["side"], r["play_kind"]): r for r in telem["W3_grounded_decomposed"]}

    # 1. W1 probabilistic BLC-21 Quad summary (AUROC, NegSp, M_SNR, BinJoint)
    w1_all_y, w1_all_p = [], []
    w1_dflips, w1_drifts, w1_msnrs, w1_binv, w1_bjoint = [], [], [], [], []
    for q in quads:
        r_so, r_uo = idx_w1[(q["quad_id"], "orig", "sat")], idx_w1[(q["quad_id"], "orig", "unsat")]
        r_sr, r_ur = idx_w1[(q["quad_id"], "rewrite", "sat")], idx_w1[(q["quad_id"], "rewrite", "unsat")]
        w1_all_y.extend([0, 0, 1, 0, 0, 0, 1, 0])
        w1_all_p.extend([r_so["p_pivot"], r_so["p_decoy"], r_uo["p_pivot"], r_uo["p_decoy"], r_sr["p_pivot"], r_sr["p_decoy"], r_ur["p_pivot"], r_ur["p_decoy"]])
        df = 0.5 * ((r_uo["p_pivot"] - r_so["p_pivot"]) + (r_ur["p_pivot"] - r_sr["p_pivot"]))
        dr = 0.5 * (abs(r_so["p_pivot"] - r_sr["p_pivot"]) + abs(r_uo["p_pivot"] - r_ur["p_pivot"]))
        w1_dflips.append(df); w1_drifts.append(dr); w1_msnrs.append(df - dr)
        bfo = (r_uo["p_pivot"] >= 0.5 and r_so["p_pivot"] < 0.5)
        bfr = (r_ur["p_pivot"] >= 0.5 and r_sr["p_pivot"] < 0.5)
        bi = ((r_so["p_pivot"] >= 0.5) == (r_sr["p_pivot"] >= 0.5)) and ((r_uo["p_pivot"] >= 0.5) == (r_ur["p_pivot"] >= 0.5))
        w1_binv.append(1.0 if bi else 0.0)
        w1_bjoint.append(1.0 if (bfo and bfr and bi) else 0.0)
    y_a, p_a = np.array(w1_all_y, dtype=np.int64), np.array(w1_all_p, dtype=np.float64)
    pr_a = (p_a >= 0.5).astype(np.int64)
    w1_pos = float(((pr_a == 1) & (y_a == 1)).sum()) / max(1, int((y_a == 1).sum()))
    w1_neg = float(((pr_a == 0) & (y_a == 0)).sum()) / max(1, int((y_a == 0).sum()))
    w1_auc = binary_auroc(y_a, p_a)
    w1_prob_summary = {
        "auroc": round(w1_auc, 5), "pos_recall": round(w1_pos, 5), "neg_specificity": round(w1_neg, 5),
        "binary_rewrite_invariance_acc": round(float(np.mean(w1_binv)), 5),
        "binary_joint_flip_and_invariance_acc": round(float(np.mean(w1_bjoint)), 5),
        "mean_delta_p_flip": round(float(np.mean(w1_dflips)), 5),
        "mean_rewrite_prob_drift_abs": round(float(np.mean(w1_drifts)), 5),
        "mean_invariance_M_SNR": round(float(np.mean(w1_msnrs)), 5),
        "anti_goodhart_gate": evaluate_goodhart_feasibility_gate(mean_neg_specificity=w1_neg, mean_pos_recall=w1_pos, auroc=w1_auc),
    }

    # 2. Evaluate ALL deployable arms + diagnostic ORACLE ceilings on every single Quad (`N = 16` roots)
    solvers = ("fixed_no_solver", "exact_on_extracted", "blc_on_extracted", "eq_cost_rr_on_extracted")
    arm_quad_rows: dict[str, list[dict[str, Any]]] = {}
    stage_ab_play_decomps: dict[str, list[dict[str, Any]]] = {"W1_prob": [], "W2_json": [], "W3_grounded": [], "W3_proof_gate": []}

    def _init_arm(name: str) -> None:
        if name not in arm_quad_rows:
            arm_quad_rows[name] = []

    for q in quads:
        tw = q["twin"]
        qid = q["quad_id"]
        reg = q["regime"]

        # Precompute Oracle diagnostic ceiling (exact + BLC) for this quad
        ora_s2 = {}
        for side in ("orig", "rewrite"):
            for pk, w_gt, c_gt in (("sat", tw["w_sat"], tw["cert_sat"]), ("unsat", tw["w_unsat"], tw["cert_unsat"])):
                sd = int(q["seed"]) + (0 if side == "orig" else 17) + (0 if pk == "sat" else 3)
                ora_s2[(side, pk)] = run_oracle_ceiling_solvers(w_gt, c_gt, blc_restarts=blc_r, seed=sd)

        ab_ora = {
            "stage_a_verbatim_ok": True, "stage_b_semantic_and_interp_ok": True,
            "span_meaning_matches_gt": True,
            "self_contradictory_grounding": False, "stage_ab_bucket": "PASS_STAGE_A_AND_B",
        }
        for okey in ("ORACLE_CEILING_exact", "ORACLE_CEILING_blc"):
            _init_arm(okey)
            g = grade_quad_four_stages(
                ab_so=ab_ora, ab_uo=ab_ora, ab_sr=ab_ora, ab_ur=ab_ora,
                s2_so=ora_s2[("orig", "sat")][okey], s2_uo=ora_s2[("orig", "unsat")][okey],
                s2_sr=ora_s2[("rewrite", "sat")][okey], s2_ur=ora_s2[("rewrite", "unsat")][okey],
            )
            g.update({
                "root_index": q["root_index"], "quad_id": qid, "regime": reg,
                "inference_tokens_quad": 0, "npu_wall_s_quad": 0.0,
                "cpu_solve_s_quad": round(sum(ora_s2[(s, k)][okey]["solve_ms"] for s in ("orig", "rewrite") for k in ("sat", "unsat")) / 1000.0, 6),
                "deployable_evidence": False,
            })
            g["total_hw_wall_s_quad"] = g["cpu_solve_s_quad"]
            arm_quad_rows[okey].append(g)

        # Evaluate each frozen 2-loop Nanbeige workflow (`W1`, `W2`, `W3`, plus `W3_proof_gate`)
        wf_defs = [
            ("W1_prob", idx_w1, False, False),
            ("W2_json", idx_w2, True, False),
            ("W3_grounded", idx_w3, True, False),
            ("W3_proof_gate", idx_w3, True, True),
        ]
        for wf_name, idx_map, has_quotes, proof_gate in wf_defs:
            ab_map = {}
            s2_map = {}
            toks_q = 0
            npu_s_q = 0.0
            for side in ("orig", "rewrite"):
                meta = q[side]["semantic_meta"]
                for pk, eb, w_gt, c_gt in (("sat", False, tw["w_sat"], tw["cert_sat"]), ("unsat", True, tw["w_unsat"], tw["cert_unsat"])):
                    r = idx_map[(qid, side, pk)]
                    toks_q += int(r["prompt_tokens"]) + int(r["generated_tokens"])
                    npu_s_q += float(r["measured_npu_wall_s"])
                    jok = True if not has_quotes else bool(r["json_valid"])
                    qt = "" if not has_quotes else str(r["extracted_quote"])
                    pred_b = r["predicted_binding"]
                    ab = audit_stage_a_and_b(
                        passage=q[side][f"{pk}_passage"], semantic_meta=meta, expect_binding=eb,
                        model_json_ok=jok, model_predicted_binding=pred_b, model_quote=qt,
                    )
                    # Proof-carrying gate (MECHANISM-03 principle!): abstain if quote fails verbatim OR contradicts predicted binding!
                    eff_pred = pred_b
                    if proof_gate and (not ab["stage_a_verbatim_ok"] or ab["self_contradictory_grounding"]):
                        eff_pred = None
                        ab = dict(ab)
                        ab["proof_gate_abstained"] = True
                    ab_map[(side, pk)] = ab
                    stage_ab_play_decomps[wf_name].append({"quad_id": qid, "regime": reg, "side": side, "play_kind": pk, **ab})

                    csp_ext = build_extracted_csp_for_stage2(tw["w_sat"], q["pivot_rule"], q["decoy_rule"], predicted_pivot_binding=eff_pred)
                    sd = int(q["seed"]) + (0 if side == "orig" else 17) + (0 if pk == "sat" else 3)
                    s2_map[(side, pk)] = run_stage2_solvers_on_extracted(
                        csp_ext, w_gt, c_gt, eq_cost_restarts=eq_r, blc_restarts=blc_r, seed=sd,
                    )

            for sname in solvers:
                if wf_name == "W1_prob" and sname not in ("fixed_no_solver", "exact_on_extracted"):
                    continue
                if wf_name == "W3_proof_gate" and sname != "exact_on_extracted":
                    continue
                arm = f"{wf_name}__{sname}"
                _init_arm(arm)
                g = grade_quad_four_stages(
                    ab_so=ab_map[("orig", "sat")], ab_uo=ab_map[("orig", "unsat")],
                    ab_sr=ab_map[("rewrite", "sat")], ab_ur=ab_map[("rewrite", "unsat")],
                    s2_so=s2_map[("orig", "sat")][sname], s2_uo=s2_map[("orig", "unsat")][sname],
                    s2_sr=s2_map[("rewrite", "sat")][sname], s2_ur=s2_map[("rewrite", "unsat")][sname],
                )
                cpu_s = sum(s2_map[(s, k)][sname]["solve_ms"] for s in ("orig", "rewrite") for k in ("sat", "unsat")) / 1000.0
                g.update({
                    "root_index": q["root_index"], "quad_id": qid, "regime": reg,
                    "inference_tokens_quad": toks_q,
                    "npu_wall_s_quad": round(npu_s_q, 4),
                    "cpu_solve_s_quad": round(cpu_s, 6),
                    "total_hw_wall_s_quad": round(npu_s_q + cpu_s, 2),
                    "deployable_evidence": True,
                })
                arm_quad_rows[arm].append(g)

    # 3. Aggregate arms overall & per held-out regime (`H1–H4`) + failure bucket breakdown
    def _agg_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
        fb = Counter(r["quad_failure_stage"] for r in rows)
        return {
            "n_quads": len(rows),
            "deployable_evidence": bool(rows[0]["deployable_evidence"]),
            "stage_a_play_verbatim_rate": round(float(np.mean([r["stage_a_play_rate"] for r in rows])), 5),
            "stage_b_play_semantic_rate": round(float(np.mean([r["stage_b_play_rate"] for r in rows])), 5),
            "stage_c_play_solver_verified": round(float(np.mean([r["stage_c_play_rate"] for r in rows])), 5),
            "stage_c_naive_flip_orig": round(float(np.mean([1.0 if r["stage_c_orig_pair"] else 0.0 for r in rows])), 5),
            "stage_c_rewrite_invariance": round(float(np.mean([1.0 if r["rewrite_invariance"] else 0.0 for r in rows])), 5),
            "stage_d_evid_flip_orig": round(float(np.mean([1.0 if r["evid_flip_orig"] else 0.0 for r in rows])), 5),
            "stage_d_evid_flip_rew": round(float(np.mean([1.0 if r["evid_flip_rew"] else 0.0 for r in rows])), 5),
            "stage_d_final_joint": round(float(np.mean([1.0 if r["stage_d_final_joint"] else 0.0 for r in rows])), 5),
            "false_consistency": round(float(np.mean([r["false_consistency"] for r in rows])), 5),
            "mean_inference_tokens_per_quad": round(float(np.mean([r["inference_tokens_quad"] for r in rows])), 2),
            "mean_npu_wall_s_per_quad": round(float(np.mean([r["npu_wall_s_quad"] for r in rows])), 4),
            "mean_cpu_solve_ms_per_play": round(float(np.mean([r["solve_ms_mean"] for r in rows])), 4),
            "mean_total_hw_wall_s_per_quad": round(float(np.mean([r["total_hw_wall_s_quad"] for r in rows])), 4),
            "quad_failure_stage_counts": dict(sorted(fb.items())),
        }

    arms_summary = {arm: _agg_arm(rows) for arm, rows in arm_quad_rows.items()}
    by_regime = {
        reg: {arm: _agg_arm([r for r in rows if r["regime"] == reg]) for arm, rows in arm_quad_rows.items()}
        for reg in HELDOUT_REGIMES
    }

    # Detailed Stage A+B play-level failure decomposition per workflow (`64` plays each)
    play_ab_summary = {}
    for wf, pl in stage_ab_play_decomps.items():
        bc = Counter(x["stage_ab_bucket"] for x in pl)
        play_ab_summary[wf] = {
            "n_plays": len(pl),
            "stage_a_verbatim_rate": round(float(np.mean([1.0 if x["stage_a_verbatim_ok"] else 0.0 for x in pl])), 5),
            "raw_polarity_accuracy": round(float(np.mean([1.0 if x["predicted_status"] == x["ground_truth_status"] else 0.0 for x in pl])), 5),
            "span_entails_gt_rate": round(float(np.mean([1.0 if x["span_meaning_matches_gt"] else 0.0 for x in pl])), 5),
            "stage_b_semantic_pass_rate": round(float(np.mean([1.0 if x["stage_b_semantic_and_interp_ok"] else 0.0 for x in pl])), 5),
            "self_contradiction_rate": round(float(np.mean([1.0 if x["self_contradictory_grounding"] else 0.0 for x in pl])), 5),
            "play_bucket_counts": dict(sorted(bc.items())),
        }

    # 4. Preregistered Paired-Root Contrasts (`N = 16` independent roots, exact sign test + 95% bootstrap CI)
    def _contrast(arm_a: str, arm_b: str, metric: str, seed: int) -> dict[str, Any]:
        ra = sorted(arm_quad_rows[arm_a], key=lambda x: x["root_index"])
        rb = sorted(arm_quad_rows[arm_b], key=lambda x: x["root_index"])
        va = [float(r[metric]) if not isinstance(r[metric], bool) else (1.0 if r[metric] else 0.0) for r in ra]
        vb = [float(r[metric]) if not isinstance(r[metric], bool) else (1.0 if r[metric] else 0.0) for r in rb]
        diffs = [a - b for a, b in zip(va, vb)]
        lo, hi = paired_root_bootstrap_ci(diffs, seed=seed)
        w, t, l, p = exact_two_sided_sign_p(diffs)
        return {
            "contrast": f"{arm_a} - {arm_b}", "metric": metric, "n_roots": len(diffs),
            "mean_a": round(float(np.mean(va)), 5), "mean_b": round(float(np.mean(vb)), 5),
            "delta": round(float(np.mean(diffs)), 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "root_wins_losses_ties": [w, l, t],
            "exact_two_sided_sign_p": round(float(p), 6),
        }

    prereg_contrasts = {
        "C1_grounded_vs_raw_json__stage_b": _contrast("W3_grounded__exact_on_extracted", "W2_json__exact_on_extracted", "stage_b_play_rate", 2301),
        "C1_grounded_vs_raw_json__stage_d_joint": _contrast("W3_grounded__exact_on_extracted", "W2_json__exact_on_extracted", "stage_d_final_joint", 2302),
        "C2_exact_vs_fixed_workflow__stage_c": _contrast("W3_grounded__exact_on_extracted", "W3_grounded__fixed_no_solver", "stage_c_play_rate", 2303),
        "C2_exact_vs_fixed_workflow__stage_d_joint": _contrast("W3_grounded__exact_on_extracted", "W3_grounded__fixed_no_solver", "stage_d_final_joint", 2304),
        "C3_exact_vs_blc_same_evidence__stage_c": _contrast("W3_grounded__exact_on_extracted", "W3_grounded__blc_on_extracted", "stage_c_play_rate", 2305),
        "C3_exact_vs_blc_same_evidence__stage_d_joint": _contrast("W3_grounded__exact_on_extracted", "W3_grounded__blc_on_extracted", "stage_d_final_joint", 2306),
        "C4_blc_vs_eqrr_same_evidence__stage_c": _contrast("W3_grounded__blc_on_extracted", "W3_grounded__eq_cost_rr_on_extracted", "stage_c_play_rate", 2307),
        "C4_blc_vs_eqrr_same_evidence__stage_d_joint": _contrast("W3_grounded__blc_on_extracted", "W3_grounded__eq_cost_rr_on_extracted", "stage_d_final_joint", 2308),
        "C5_oracle_exact_vs_W3_exact__extraction_gap": _contrast("ORACLE_CEILING_exact", "W3_grounded__exact_on_extracted", "stage_d_final_joint", 2309),
    }

    # 5. Hardware-Only MAM-02 Cost/Utility Frontier (`deployable` arms ONLY — Oracle NEVER enters deployable frontier!)
    deployable_arms = [a for a in arm_quad_rows if arm_quad_rows[a][0]["deployable_evidence"]]
    cands_hw = {}
    for arm in deployable_arms:
        rows = sorted(arm_quad_rows[arm], key=lambda x: x["root_index"])
        mat = np.zeros((len(rows), 3), dtype=np.float64)
        for i, r in enumerate(rows):
            mat[i] = [
                float(r["stage_b_play_rate"]),
                1.0 if r["stage_d_final_joint"] else 0.0,
                -float(r["npu_wall_s_quad"]),
            ]
        cands_hw[arm] = {"per_root_F": mat, "feasible": True, "meta": {"deployable_evidence": True}}
    nbrs = {a: [b for b in deployable_arms if b != a] for a in deployable_arms}
    mam02_hw = analyze_mam02_frontier(
        cands_hw, nbrs,
        coord_names=("stage_b_semantic_grounding_rate", "stage_d_final_joint", "neg_measured_npu_wall_s_quad"),
        alpha=0.05, seed=23500,
    )

    out = {
        "schema_version": "blc23.failure_decomp_and_frontier.v1",
        "foundation_pins": prereg["foundation_pins"],
        "preregistration_sha256": prereg["preregistration_sha256"],
        "telemetry_sha256": telem["telemetry_sha256"],
        "frozen_cohort_sha256": prereg["frozen_prospective_cohort"]["cohort_sha256"],
        "sealed_reserve_untouched": True,
        "historical_blc22_panel_preserved": True,
        "hardware": telem["hardware"],
        "cost_accounting_note": "Strictly measured hardware cost (inference_tokens, measured_npu_wall_s, measured_cpu_solve_ms); ZERO modeled human review time.",
        "w1_fixed_prob_blc21_metrics": w1_prob_summary,
        "stage_ab_play_level_failure_decomposition": play_ab_summary,
        "arms_summary_16_prospective_quads": arms_summary,
        "stratified_by_heldout_regime": by_regime,
        "preregistered_paired_contrasts_N16": prereg_contrasts,
        "mam02_deployable_hw_only_frontier": {
            "n_independent_roots": len(quads),
            "oracle_excluded_from_deployable_frontier": True,
            "point_global_frontier": mam02_hw["point_global_frontier"],
            "certified_global_frontier": mam02_hw["certified_global_frontier"],
            "candidates": mam02_hw["candidates"],
        },
    }
    out["analysis_sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode("utf-8")).hexdigest()
    ANAL_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


def _print_report(out: dict[str, Any]) -> None:
    print("\n=== BLC-23 STAGE A & B PLAY-LEVEL FAILURE DECOMPOSITION (64 UNSEEN AUTHOR-HELDOUT PLAYS) ===")
    for wf, v in out["stage_ab_play_level_failure_decomposition"].items():
        print(
            f"  {wf:<15} | StageA_Verb={v['stage_a_verbatim_rate']:.3f} | RawPolAcc={v['raw_polarity_accuracy']:.3f} "
            f"| SpanEntailsGT={v['span_entails_gt_rate']:.3f} | StageB_SemPass={v['stage_b_semantic_pass_rate']:.3f} "
            f"| SelfContra={v['self_contradiction_rate']:.3f} | Buckets={v['play_bucket_counts']}"
        )
    print("\n=== BLC-23 FULL 4-STAGE ARM SCORECARD (16 INDEPENDENT QUADS = 64 PLAYS, NANBEIGE FROZEN n_loops=2) ===")
    for arm, v in out["arms_summary_16_prospective_quads"].items():
        tag = "DEPLOY" if v["deployable_evidence"] else "DIAG_ORACLE"
        print(
            f"  {arm:<36} [{tag:<11}] | StA={v['stage_a_play_verbatim_rate']:.3f} StB={v['stage_b_play_semantic_rate']:.3f} "
            f"StC={v['stage_c_play_solver_verified']:.3f} | RewInv={v['stage_c_rewrite_invariance']:.3f} "
            f"| JOINT={v['stage_d_final_joint']:.3f} | FC={v['false_consistency']:.3f} "
            f"| Tok={v['mean_inference_tokens_per_quad']:6.1f} HW_s={v['mean_total_hw_wall_s_per_quad']:5.2f}s"
        )
    print("\n=== BLC-23 PREREGISTERED PAIRED-ROOT CONTRASTS (N = 16 ROOTS) ===")
    for cid, c in out["preregistered_paired_contrasts_N16"].items():
        print(
            f"  {cid:<46} | {c['mean_a']:.3f} vs {c['mean_b']:.3f} | d={c['delta']:+.3f} CI={c['ci95']} "
            f"| W/L/T={c['root_wins_losses_ties']} | sign_p={c['exact_two_sided_sign_p']:.5f}"
        )
    print("\n=== BLC-23 HARDWARE-ONLY MAM-02 DEPLOYABLE FRONTIER (ORACLE EXCLUDED) ===")
    f = out["mam02_deployable_hw_only_frontier"]
    print(f"  Point frontier    : {f['point_global_frontier']}")
    print(f"  Certified frontier: {f['certified_global_frontier']}")
    print(f"  Analysis SHA-256  : {out['analysis_sha256']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-only", action="store_true", help="Pure CPU deterministic replay from frozen NPU telemetry")
    args = ap.parse_args()

    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    assert prereg["status"] == "FROZEN_BEFORE_PROSPECTIVE_NPU_EXECUTION"
    cohort_bytes = COHORT_PATH.read_bytes()
    assert hashlib.sha256(cohort_bytes).hexdigest() == prereg["frozen_prospective_cohort"]["cohort_sha256"], "Cohort hash mismatch!"
    cohort = json.loads(cohort_bytes.decode("utf-8"))

    if args.replay_only:
        assert TELEM_PATH.exists(), f"Missing frozen telemetry for --replay-only: {TELEM_PATH}"
        telem = json.loads(TELEM_PATH.read_text(encoding="utf-8"))
        print(f"[BLC-23 --replay-only] Deterministic CPU replay from telemetry_sha256={telem['telemetry_sha256']}", flush=True)
    else:
        telem = _run_live_nanbeige_prospective(cohort, prereg)

    out = analyze_from_telemetry(cohort, prereg, telem)
    _print_report(out)


if __name__ == "__main__":
    main()
