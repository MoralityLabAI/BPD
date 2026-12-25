#!/usr/bin/env python3
"""BLC-24 Step 4: Prospective Frozen Nanbeige 4.2-3B (`n_loops = 2`) Head-to-Head NPU Comparison
(`W3_incumbent_blc23` vs `W4_strict_bound`) & Deterministic `--replay-only` CPU Verification.

Executes strictly read-only on AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM, `< 1` CPU core,
memory-safe `B=8`, `gc.collect()`, resumable partial checkpointing), comparing:
  - `W3_incumbent_blc23`: exact `BLC-23` `W3_grounded_decomposed` verbatim-copy contract + `W3_incumbent_proof_gate`
  - `W4_strict_bound`   : `BLC-24` deterministic indexed sentence-ID strict binding + mandatory two-hop alias linkage + zero-oracle `W4_strict_proof_gate`

on all `16` fresh unseen prose-rewrite quads (`64` plays across `R1–R4`), evaluating Stage A
(Extraction/Binding), Stage B (Semantic Grounding v2), Stage C (Conditional Solving across
`{fixed_no_solver, exact_on_extracted, blc_on_extracted, eq_cost_rr_on_extracted}`), Stage D
(Final Joint + Rewrite Invariance), False Consistency, paired `N = 16` root contrasts (`W4 - W3`),
and hardware-only `MAM-02` deployable frontier (Oracle strictly excluded; zero modeled human review time).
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

from mechinterp.bpd.experiments.blc24.eval_stats import exact_two_sided_sign_p, paired_root_bootstrap_ci
from mechinterp.bpd.experiments.blc24.fresh_prose_rewrites_cohort import BLC24_REGIMES
from mechinterp.bpd.experiments.blc24.mam02_frontier import analyze_mam02_frontier
from mechinterp.bpd.experiments.blc24.strict_evidence_binder import (
    audit_strict_stage_a_and_b,
    build_extracted_csp_for_stage2,
    build_w3_incumbent_messages,
    build_w4_strict_bound_messages,
    get_prompt_template_sha256s,
    grade_quad_four_stages,
    run_oracle_ceiling_solvers,
    run_stage2_solvers_on_extracted,
)

EXP_DIR = Path(__file__).resolve().parent
COHORT_PATH = EXP_DIR / "receipts" / "cohort" / "blc24_fresh_rewrites_16quads.json"
PREREG_PATH = EXP_DIR / "receipts" / "preregistration" / "blc24_preregistration_manifest.json"
TELEM_DIR = EXP_DIR / "receipts" / "prospective_npu"
ANAL_DIR = EXP_DIR / "receipts" / "analysis"
TELEM_DIR.mkdir(parents=True, exist_ok=True)
ANAL_DIR.mkdir(parents=True, exist_ok=True)
TELEM_PATH = TELEM_DIR / "blc24_nanbeige_2loop_telemetry.json"
PARTIAL_PATH = TELEM_DIR / "blc24_nanbeige_2loop_telemetry.partial.json"
ANAL_PATH = ANAL_DIR / "blc24_eval_and_frontier.json"

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"


def _git_blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def _parse_json_obj(raw: str) -> dict[str, Any] | None:
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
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


def _run_live_nanbeige_head_to_head(cohort: dict[str, Any], prereg: dict[str, Any]) -> dict[str, Any]:
    """Execute head-to-head W3_incumbent_blc23 vs W4_strict_bound on frozen Nanbeige 4.2-3B (`n_loops=2`, `B=8`)."""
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
                    "root_index": q["root_index"],
                    "quad_id": q["quad_id"],
                    "regime": q["regime"],
                    "side": side,
                    "play_kind": s_lbl,
                    "expect_binding": eb,
                    "passage": q[side][pkey],
                    "pivot_query": pq,
                    "decoy_query": dq,
                })

    w3_rows: list[dict[str, Any]] = []
    w4_rows: list[dict[str, Any]] = []
    w3_elapsed = 0.0
    w4_elapsed = 0.0
    if PARTIAL_PATH.exists():
        prev = json.loads(PARTIAL_PATH.read_text(encoding="utf-8"))
        if prev.get("frozen_cohort_sha256") == prereg["frozen_prospective_cohort"]["cohort_sha256"]:
            w3_rows = list(prev.get("W3_incumbent_blc23", []))
            w4_rows = list(prev.get("W4_strict_bound", []))
            w3_elapsed = float(prev.get("w3_elapsed_sec", 0.0))
            w4_elapsed = float(prev.get("w4_elapsed_sec", 0.0))
            print(f"[BLC-24 NPU] Resuming partial checkpoint: W3={len(w3_rows)}/64, W4={len(w4_rows)}/64", flush=True)

    def _save_partial() -> None:
        PARTIAL_PATH.write_text(
            json.dumps(
                {
                    "frozen_cohort_sha256": prereg["frozen_prospective_cohort"]["cohort_sha256"],
                    "w3_elapsed_sec": round(w3_elapsed, 2),
                    "w4_elapsed_sec": round(w4_elapsed, 2),
                    "W3_incumbent_blc23": w3_rows,
                    "W4_strict_bound": w4_rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )

    batch_size = int(prereg["frozen_model_under_test"]["batch_size_memory_safe"])
    w3_max_new = int(prereg["frozen_model_under_test"]["w3_max_new_tokens"])
    w4_max_new = int(prereg["frozen_model_under_test"]["w4_max_new_tokens"])

    print(
        f"[BLC-24 NPU] Loading frozen Nanbeige 4.2-3B (n_loops=2, B={batch_size}, 0 MiB GPU VRAM) "
        f"for head-to-head W3_incumbent vs W4_strict_bound on 64 fresh prose rewrites...",
        flush=True,
    )
    with UnifiedNPUModel("nanbeige_4.2_3b", n_loops=2) as mdl:
        eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
        pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0

        # --- Arm 1: W3_incumbent_blc23 (exact BLC-23 verbatim-copy prompt contract) ---
        if len(w3_rows) < 64:
            print(f"[BLC-24 NPU] Running W3_incumbent_blc23 ({len(w3_rows)}..64 plays, B={batch_size}, max_new={w3_max_new})...", flush=True)
            w3_prompts: list[list[int]] = []
            for it in play_list:
                msgs = build_w3_incumbent_messages(it["passage"], it["pivot_query"])
                ren = mdl.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                w3_prompts.append(mdl.tok.encode(ren, add_special_tokens=False))

            for b0 in range(len(w3_rows), 64, batch_size):
                tb0 = time.perf_counter()
                batch_ids = w3_prompts[b0 : b0 + batch_size]
                out_lists, _ = mdl.runner.generate_batched(
                    batch_ids,
                    max_new_tokens=w3_max_new,
                    n_loops=2,
                    temperature=0.0,
                    pad_token_id=pad_id,
                    eos_token_ids=eos_set,
                )
                b_dt = time.perf_counter() - tb0
                w3_elapsed += b_dt
                for j, oids in enumerate(out_lists):
                    it = play_list[b0 + j]
                    raw_txt = mdl.tok.decode(oids, skip_special_tokens=True)
                    obj = _parse_json_obj(raw_txt)
                    w3_rows.append({
                        "quad_id": it["quad_id"],
                        "regime": it["regime"],
                        "side": it["side"],
                        "play_kind": it["play_kind"],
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
                print(
                    f"  [W3_incumbent] batch {b0 // batch_size + 1}/{64 // batch_size} "
                    f"({b0 + len(batch_ids)}/64 plays) in {b_dt:.1f}s (cum {w3_elapsed:.1f}s)",
                    flush=True,
                )

        # --- Arm 2: W4_strict_bound (BLC-24 indexed sentence-ID strict binding + two-hop alias linkage) ---
        if len(w4_rows) < 64:
            print(f"[BLC-24 NPU] Running W4_strict_bound ({len(w4_rows)}..64 plays, B={batch_size}, max_new={w4_max_new})...", flush=True)
            w4_prompts: list[list[int]] = []
            for it in play_list:
                msgs, _ = build_w4_strict_bound_messages(it["passage"], it["pivot_query"])
                ren = mdl.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                w4_prompts.append(mdl.tok.encode(ren, add_special_tokens=False))

            for b0 in range(len(w4_rows), 64, batch_size):
                tb0 = time.perf_counter()
                batch_ids = w4_prompts[b0 : b0 + batch_size]
                out_lists, _ = mdl.runner.generate_batched(
                    batch_ids,
                    max_new_tokens=w4_max_new,
                    n_loops=2,
                    temperature=0.0,
                    pad_token_id=pad_id,
                    eos_token_ids=eos_set,
                )
                b_dt = time.perf_counter() - tb0
                w4_elapsed += b_dt
                for j, oids in enumerate(out_lists):
                    it = play_list[b0 + j]
                    raw_txt = mdl.tok.decode(oids, skip_special_tokens=True)
                    obj = _parse_json_obj(raw_txt)
                    raw_sids = obj.get("evidence_sentence_ids") if obj is not None else None
                    w4_rows.append({
                        "quad_id": it["quad_id"],
                        "regime": it["regime"],
                        "side": it["side"],
                        "play_kind": it["play_kind"],
                        "expect_binding": it["expect_binding"],
                        "raw_output": raw_txt[:500],
                        "json_valid": obj is not None,
                        "predicted_binding": bool(obj["binding"]) if obj is not None else None,
                        "evidence_sentence_ids": raw_sids,
                        "target_alias_or_actor": str(obj.get("target_alias_or_actor", "")).strip() if obj is not None else None,
                        "extracted_mechanism": str(obj.get("mechanism", "")).strip() if obj is not None else None,
                        "prompt_tokens": len(batch_ids[j]),
                        "generated_tokens": len(oids),
                        "measured_npu_wall_s": round(b_dt / len(out_lists), 4),
                    })
                del out_lists
                gc.collect()
                _save_partial()
                print(
                    f"  [W4_strict_bound] batch {b0 // batch_size + 1}/{64 // batch_size} "
                    f"({b0 + len(batch_ids)}/64 plays) in {b_dt:.1f}s (cum {w4_elapsed:.1f}s)",
                    flush=True,
                )

    w3_elapsed = round(w3_elapsed, 2)
    w4_elapsed = round(w4_elapsed, 2)
    if PARTIAL_PATH.exists():
        PARTIAL_PATH.unlink()

    telem = {
        "schema_version": "blc24.nanbeige_2loop_prospective_telemetry.v1",
        "preregistration_sha256": prereg["preregistration_sha256"],
        "frozen_cohort_sha256": prereg["frozen_prospective_cohort"]["cohort_sha256"],
        "frozen_prompt_template_sha256s": prereg["frozen_prompt_template_sha256s"],
        "model_key": "nanbeige_4.2_3b",
        "n_loops_frozen": 2,
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_compute_usd": 0.0,
            "batch_size_memory_safe": batch_size,
            "total_npu_elapsed_sec": round(time.perf_counter() - t_all, 2),
            "w3_elapsed_sec": w3_elapsed,
            "w4_elapsed_sec": w4_elapsed,
        },
        "W3_incumbent_blc23": w3_rows,
        "W4_strict_bound": w4_rows,
    }
    telem["telemetry_sha256"] = hashlib.sha256(json.dumps(telem, sort_keys=True).encode("utf-8")).hexdigest()
    TELEM_PATH.write_text(json.dumps(telem, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[BLC-24 NPU] Saved frozen prospective telemetry ({telem['hardware']['total_npu_elapsed_sec']}s) -> {TELEM_PATH.name}", flush=True)
    return telem


def analyze_from_telemetry(cohort: dict[str, Any], prereg: dict[str, Any], telem: dict[str, Any]) -> dict[str, Any]:
    """Pure deterministic CPU replay of Stage A/B/C/D, paired contrasts & hardware-only MAM-02 frontier."""
    quads = cohort["prospective_quads"]
    blc_r = int(prereg["locked_stage2_budgets"]["blc_restarts"])
    eq_r = int(prereg["locked_stage2_budgets"]["eq_cost_restarts"])

    idx_w3 = {(r["quad_id"], r["side"], r["play_kind"]): r for r in telem["W3_incumbent_blc23"]}
    idx_w4 = {(r["quad_id"], r["side"], r["play_kind"]): r for r in telem["W4_strict_bound"]}

    solvers = ("fixed_no_solver", "exact_on_extracted", "blc_on_extracted", "eq_cost_rr_on_extracted")
    arm_quad_rows: dict[str, list[dict[str, Any]]] = {}
    stage_ab_play_decomps: dict[str, list[dict[str, Any]]] = {
        "W3_incumbent": [],
        "W3_incumbent_proof_gate": [],
        "W4_strict_bound": [],
        "W4_strict_proof_gate": [],
    }
    failure_play_logs: dict[str, list[dict[str, Any]]] = {"W3_incumbent": [], "W4_strict_bound": []}

    def _init_arm(name: str) -> None:
        if name not in arm_quad_rows:
            arm_quad_rows[name] = []

    for q in quads:
        tw = q["twin"]
        qid = q["quad_id"]
        reg = q["regime"]

        # 1. Non-deployable diagnostic ORACLE ceilings
        ora_s2 = {}
        for side in ("orig", "rewrite"):
            for pk, w_gt, c_gt in (("sat", tw["w_sat"], tw["cert_sat"]), ("unsat", tw["w_unsat"], tw["cert_unsat"])):
                sd = int(q["seed"]) + (0 if side == "orig" else 17) + (0 if pk == "sat" else 3)
                ora_s2[(side, pk)] = run_oracle_ceiling_solvers(w_gt, c_gt, blc_restarts=blc_r, seed=sd)

        ab_ora = {
            "stage_a_ok": True,
            "stage_b_ok": True,
            "span_meaning_matches_gt": True,
            "self_contradictory_grounding": False,
            "stage_ab_bucket": "PASS_STAGE_A_AND_B",
        }
        for okey in ("ORACLE_CEILING_exact", "ORACLE_CEILING_blc"):
            _init_arm(okey)
            g = grade_quad_four_stages(
                ab_so=ab_ora, ab_uo=ab_ora, ab_sr=ab_ora, ab_ur=ab_ora,
                s2_so=ora_s2[("orig", "sat")][okey], s2_uo=ora_s2[("orig", "unsat")][okey],
                s2_sr=ora_s2[("rewrite", "sat")][okey], s2_ur=ora_s2[("rewrite", "unsat")][okey],
            )
            g.update({
                "root_index": q["root_index"],
                "quad_id": qid,
                "regime": reg,
                "inference_tokens_quad": 0,
                "npu_wall_s_quad": 0.0,
                "cpu_solve_s_quad": round(sum(ora_s2[(s, k)][okey]["solve_ms"] for s in ("orig", "rewrite") for k in ("sat", "unsat")) / 1000.0, 6),
                "deployable_evidence": False,
            })
            g["total_hw_wall_s_quad"] = g["cpu_solve_s_quad"]
            arm_quad_rows[okey].append(g)

        # 2. Evaluate head-to-head deployable workflows (`W3_incumbent`, `W3_incumbent_proof_gate`, `W4_strict_bound`, `W4_strict_proof_gate`)
        wf_defs = [
            ("W3_incumbent", "W3_incumbent", idx_w3, False),
            ("W3_incumbent_proof_gate", "W3_incumbent", idx_w3, True),
            ("W4_strict_bound", "W4_strict_bound", idx_w4, False),
            ("W4_strict_proof_gate", "W4_strict_bound", idx_w4, True),
        ]
        for wf_name, mode, idx_map, proof_gate in wf_defs:
            ab_map = {}
            s2_map = {}
            toks_q = 0
            npu_s_q = 0.0
            for side in ("orig", "rewrite"):
                meta = q[side]["semantic_meta"]
                pq = q[side]["pivot_query"]
                dq = q[side]["decoy_query"]
                for pk, eb, w_gt, c_gt in (("sat", False, tw["w_sat"], tw["cert_sat"]), ("unsat", True, tw["w_unsat"], tw["cert_unsat"])):
                    r = idx_map[(qid, side, pk)]
                    toks_q += int(r["prompt_tokens"]) + int(r["generated_tokens"])
                    npu_s_q += float(r["measured_npu_wall_s"])
                    pred_b = r["predicted_binding"]

                    if mode == "W3_incumbent":
                        ab = audit_strict_stage_a_and_b(
                            mode="W3_incumbent",
                            passage=q[side][f"{pk}_passage"],
                            pivot_query=pq,
                            decoy_query=dq,
                            semantic_meta=meta,
                            expect_binding=eb,
                            model_json_ok=bool(r["json_valid"]),
                            model_predicted_binding=pred_b,
                            model_quote=str(r["extracted_quote"]),
                            target_alias_or_actor=r.get("extracted_authority"),
                        )
                        eff_pred = pred_b
                        abstained = False
                        if proof_gate and (not ab["stage_a_ok"] or ab["self_contradictory_grounding"]):
                            eff_pred = None
                            abstained = True
                    else:
                        ab = audit_strict_stage_a_and_b(
                            mode="W4_strict_bound",
                            passage=q[side][f"{pk}_passage"],
                            pivot_query=pq,
                            decoy_query=dq,
                            semantic_meta=meta,
                            expect_binding=eb,
                            model_json_ok=bool(r["json_valid"]),
                            model_predicted_binding=pred_b,
                            evidence_sentence_ids=r.get("evidence_sentence_ids"),
                            target_alias_or_actor=r.get("target_alias_or_actor"),
                        )
                        eff_pred = pred_b
                        abstained = False
                        # ZERO-ORACLE deployable proof-carrying gate (`verify_deployable_proof`)!
                        if proof_gate and bool(ab["deployable_proof_gate"]["abstain"]):
                            eff_pred = None
                            abstained = True

                    ab_rec = dict(ab)
                    ab_rec["proof_gate_abstained"] = abstained
                    ab_map[(side, pk)] = ab_rec
                    stage_ab_play_decomps[wf_name].append({"quad_id": qid, "regime": reg, "side": side, "play_kind": pk, **ab_rec})

                    if not proof_gate and ab["stage_ab_bucket"] != "PASS_STAGE_A_AND_B":
                        failure_play_logs[wf_name].append({
                            "play_uid": f"{qid}__{side}__{pk}",
                            "regime": reg,
                            "expect_binding": eb,
                            "predicted_binding": pred_b,
                            "stage_ab_bucket": ab["stage_ab_bucket"],
                            "stage_a_ok": ab["stage_a_ok"],
                            "stage_a_reason": ab["stage_a_reason"],
                            "cited_span_entailed_status": ab["cited_span_entailed_status"],
                            "cited_span_semantic_reason": ab["cited_span_semantic_reason"],
                            "two_hop_alias_link_ok": ab["two_hop_alias_link_ok"],
                            "alias_swap_detected": ab["alias_swap_detected"],
                            "self_contradictory_grounding": ab["self_contradictory_grounding"],
                            "bound_sentence_ids": ab["bound_sentence_ids"],
                            "extracted_quote": r.get("extracted_quote"),
                            "evidence_sentence_ids": r.get("evidence_sentence_ids"),
                            "target_alias_or_actor": r.get("target_alias_or_actor", r.get("extracted_authority")),
                        })

                    csp_ext = build_extracted_csp_for_stage2(
                        tw["w_sat"], q["pivot_rule"], q["decoy_rule"], predicted_pivot_binding=eff_pred,
                    )
                    sd = int(q["seed"]) + (0 if side == "orig" else 17) + (0 if pk == "sat" else 3)
                    s2_map[(side, pk)] = run_stage2_solvers_on_extracted(
                        csp_ext, w_gt, c_gt, eq_cost_restarts=eq_r, blc_restarts=blc_r, seed=sd,
                    )

            for sname in solvers:
                if proof_gate and sname != "exact_on_extracted":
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
                    "root_index": q["root_index"],
                    "quad_id": qid,
                    "regime": reg,
                    "inference_tokens_quad": toks_q,
                    "npu_wall_s_quad": round(npu_s_q, 4),
                    "cpu_solve_s_quad": round(cpu_s, 6),
                    "total_hw_wall_s_quad": round(npu_s_q + cpu_s, 2),
                    "deployable_evidence": True,
                })
                arm_quad_rows[arm].append(g)

    # 3. Aggregate arm summaries & stratified by fresh regime (`R1–R4`)
    def _agg_arm(rows: list[dict[str, Any]]) -> dict[str, Any]:
        fb = Counter(r["quad_failure_stage"] for r in rows)
        return {
            "n_quads": len(rows),
            "deployable_evidence": bool(rows[0]["deployable_evidence"]),
            "stage_a_play_rate": round(float(np.mean([r["stage_a_play_rate"] for r in rows])), 5),
            "stage_b_play_rate": round(float(np.mean([r["stage_b_play_rate"] for r in rows])), 5),
            "stage_c_play_verified": round(float(np.mean([r["stage_c_play_rate"] for r in rows])), 5),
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
        for reg in BLC24_REGIMES
    }

    # Play-level Stage A/B decomposition (`64` plays per workflow)
    play_ab_summary = {}
    for wf, pl in stage_ab_play_decomps.items():
        bc = Counter(x["stage_ab_bucket"] for x in pl)
        r4_pl = [x for x in pl if x["regime"] == "R4_bulletin_vs_protocol"]
        play_ab_summary[wf] = {
            "n_plays": len(pl),
            "stage_a_rate": round(float(np.mean([1.0 if x["stage_a_ok"] else 0.0 for x in pl])), 5),
            "raw_polarity_accuracy": round(float(np.mean([1.0 if x["predicted_status"] == x["ground_truth_status"] else 0.0 for x in pl])), 5),
            "span_entails_gt_rate": round(float(np.mean([1.0 if x["span_meaning_matches_gt"] else 0.0 for x in pl])), 5),
            "stage_b_semantic_pass_rate": round(float(np.mean([1.0 if x["stage_b_ok"] else 0.0 for x in pl])), 5),
            "two_hop_alias_link_rate_r4": round(float(np.mean([1.0 if x["two_hop_alias_link_ok"] else 0.0 for x in r4_pl])), 5),
            "alias_swap_rate": round(float(np.mean([1.0 if x["alias_swap_detected"] else 0.0 for x in pl])), 5),
            "self_contradiction_rate": round(float(np.mean([1.0 if x["self_contradictory_grounding"] else 0.0 for x in pl])), 5),
            "proof_gate_abstention_rate": round(float(np.mean([1.0 if x["proof_gate_abstained"] else 0.0 for x in pl])), 5),
            "play_bucket_counts": dict(sorted(bc.items())),
        }

    # 4. Preregistered Paired-Root Contrasts (`N = 16` independent roots, `W4 - W3` + solver contrasts)
    def _contrast(arm_a: str, arm_b: str, metric: str, seed: int) -> dict[str, Any]:
        ra = sorted(arm_quad_rows[arm_a], key=lambda x: x["root_index"])
        rb = sorted(arm_quad_rows[arm_b], key=lambda x: x["root_index"])
        va = [float(r[metric]) if not isinstance(r[metric], bool) else (1.0 if r[metric] else 0.0) for r in ra]
        vb = [float(r[metric]) if not isinstance(r[metric], bool) else (1.0 if r[metric] else 0.0) for r in rb]
        diffs = [a - b for a, b in zip(va, vb)]
        lo, hi = paired_root_bootstrap_ci(diffs, seed=seed)
        w, t, l, p = exact_two_sided_sign_p(diffs)
        return {
            "contrast": f"{arm_a} - {arm_b}",
            "metric": metric,
            "n_roots": len(diffs),
            "mean_a": round(float(np.mean(va)), 5),
            "mean_b": round(float(np.mean(vb)), 5),
            "delta": round(float(np.mean(diffs)), 5),
            "ci95": [round(float(lo), 5), round(float(hi), 5)],
            "root_wins_losses_ties": [w, l, t],
            "exact_two_sided_sign_p": round(float(p), 6),
        }

    prereg_contrasts = {
        "C1_W4_vs_W3__stage_a": _contrast("W4_strict_bound__exact_on_extracted", "W3_incumbent__exact_on_extracted", "stage_a_play_rate", 2401),
        "C2_W4_vs_W3__stage_b": _contrast("W4_strict_bound__exact_on_extracted", "W3_incumbent__exact_on_extracted", "stage_b_play_rate", 2402),
        "C3_W4_vs_W3__stage_c": _contrast("W4_strict_bound__exact_on_extracted", "W3_incumbent__exact_on_extracted", "stage_c_play_rate", 2403),
        "C4_W4_vs_W3__stage_d_joint": _contrast("W4_strict_bound__exact_on_extracted", "W3_incumbent__exact_on_extracted", "stage_d_final_joint", 2404),
        "C5_W4_vs_W3__false_consistency": _contrast("W4_strict_bound__exact_on_extracted", "W3_incumbent__exact_on_extracted", "false_consistency", 2405),
        "C6_W4gate_vs_W3gate__stage_d_joint": _contrast("W4_strict_proof_gate__exact_on_extracted", "W3_incumbent_proof_gate__exact_on_extracted", "stage_d_final_joint", 2406),
        "C7_W4gate_vs_W3gate__false_consistency": _contrast("W4_strict_proof_gate__exact_on_extracted", "W3_incumbent_proof_gate__exact_on_extracted", "false_consistency", 2407),
        "C8_W4_exact_vs_fixed__stage_d_joint": _contrast("W4_strict_bound__exact_on_extracted", "W4_strict_bound__fixed_no_solver", "stage_d_final_joint", 2408),
        "C9_W4_exact_vs_blc__stage_c": _contrast("W4_strict_bound__exact_on_extracted", "W4_strict_bound__blc_on_extracted", "stage_c_play_rate", 2409),
        "C10_W4_blc_vs_eqrr__stage_c": _contrast("W4_strict_bound__blc_on_extracted", "W4_strict_bound__eq_cost_rr_on_extracted", "stage_c_play_rate", 2410),
        "C11_oracle_exact_vs_W4_exact__gap": _contrast("ORACLE_CEILING_exact", "W4_strict_bound__exact_on_extracted", "stage_d_final_joint", 2411),
    }

    # 5. Deterministic Hardware-Only `MAM-02` Deployable Frontier (Oracle strictly excluded!)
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
        cands_hw,
        nbrs,
        coord_names=("stage_b_semantic_grounding_rate", "stage_d_final_joint", "neg_measured_npu_wall_s_quad"),
        alpha=0.05,
        seed=24500,
    )

    out = {
        "schema_version": "blc24.eval_and_frontier.v1",
        "foundation_pins": prereg["foundation_pins"],
        "preregistration_sha256": prereg["preregistration_sha256"],
        "telemetry_sha256": telem["telemetry_sha256"],
        "frozen_cohort_sha256": prereg["frozen_prospective_cohort"]["cohort_sha256"],
        "sealed_reserve_untouched": True,
        "historical_blc22_panel_preserved": True,
        "historical_blc23_receipts_preserved": True,
        "hardware": telem["hardware"],
        "cost_accounting_note": "Strictly measured hardware cost (inference_tokens, measured_npu_wall_s, measured_cpu_solve_ms); ZERO modeled human review time.",
        "stage_ab_play_level_decomposition": play_ab_summary,
        "failure_play_diagnostics": failure_play_logs,
        "arms_summary_16_fresh_quads": arms_summary,
        "stratified_by_fresh_regime": by_regime,
        "preregistered_paired_contrasts_N16": prereg_contrasts,
        "mam02_deployable_hw_only_frontier": {
            "n_independent_roots": len(quads),
            "oracle_excluded_from_deployable_frontier": True,
            "point_global_frontier": mam02_hw["point_global_frontier"],
            "certified_global_frontier": mam02_hw["certified_global_frontier"],
            "candidates": mam02_hw["candidates"],
            "w4_vs_w3_simultaneous_dominance": mam02_hw["pairwise_simultaneous_differences"].get(
                "W4_strict_bound__exact_on_extracted__vs__W3_incumbent__exact_on_extracted"
            ),
            "w4gate_vs_w3gate_simultaneous_dominance": mam02_hw["pairwise_simultaneous_differences"].get(
                "W4_strict_proof_gate__exact_on_extracted__vs__W3_incumbent_proof_gate__exact_on_extracted"
            ),
        },
    }
    out["analysis_sha256"] = hashlib.sha256(json.dumps(out, sort_keys=True).encode("utf-8")).hexdigest()
    ANAL_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out


def _print_report(out: dict[str, Any]) -> None:
    print("\n=== BLC-24 STAGE A & B PLAY-LEVEL DECOMPOSITION (64 FRESH PROSE REWRITES, NANBEIGE FROZEN n_loops=2) ===")
    for wf, v in out["stage_ab_play_level_decomposition"].items():
        print(
            f"  {wf:<24} | StA={v['stage_a_rate']:.3f} | RawPol={v['raw_polarity_accuracy']:.3f} "
            f"| StB={v['stage_b_semantic_pass_rate']:.3f} | R4_2Hop={v['two_hop_alias_link_rate_r4']:.3f} "
            f"| Swap={v['alias_swap_rate']:.3f} | Contra={v['self_contradiction_rate']:.3f} "
            f"| Abst={v['proof_gate_abstention_rate']:.3f} | Buckets={v['play_bucket_counts']}"
        )
    print("\n=== BLC-24 FULL 4-STAGE ARM SCORECARD (16 FRESH QUADS = 64 PLAYS, ZERO MODELED HUMAN COST) ===")
    for arm, v in out["arms_summary_16_fresh_quads"].items():
        tag = "DEPLOY" if v["deployable_evidence"] else "DIAG_ORACLE"
        print(
            f"  {arm:<44} [{tag:<11}] | StA={v['stage_a_play_rate']:.3f} StB={v['stage_b_play_rate']:.3f} "
            f"StC={v['stage_c_play_verified']:.3f} | RewInv={v['stage_c_rewrite_invariance']:.3f} "
            f"| JOINT={v['stage_d_final_joint']:.3f} | FC={v['false_consistency']:.3f} "
            f"| Tok={v['mean_inference_tokens_per_quad']:6.1f} NPU_s={v['mean_npu_wall_s_per_quad']:5.2f}s"
        )
    print("\n=== BLC-24 PREREGISTERED PAIRED-ROOT CONTRASTS (N = 16 ROOTS) ===")
    for cid, c in out["preregistered_paired_contrasts_N16"].items():
        print(
            f"  {cid:<42} | {c['mean_a']:.3f} vs {c['mean_b']:.3f} | d={c['delta']:+.3f} CI={c['ci95']} "
            f"| W/L/T={c['root_wins_losses_ties']} | sign_p={c['exact_two_sided_sign_p']:.5f}"
        )
    print("\n=== BLC-24 HARDWARE-ONLY MAM-02 DEPLOYABLE FRONTIER (ORACLE EXCLUDED) ===")
    f = out["mam02_deployable_hw_only_frontier"]
    print(f"  Point frontier    : {f['point_global_frontier']}")
    print(f"  Certified frontier: {f['certified_global_frontier']}")
    print(f"  W4 vs W3 dominance: {f['w4_vs_w3_simultaneous_dominance']}")
    print(f"  Analysis SHA-256  : {out['analysis_sha256']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--replay-only", action="store_true", help="Pure CPU deterministic replay from frozen NPU telemetry")
    args = ap.parse_args()

    # Governance integrity guards
    assert _git_blob_sha1(EXP_DIR / "evalmath_preflight.py") == EXPECTED_PREFLIGHT_BLOB_SHA1
    blc17_res = json.loads((REPO_ROOT / "mechinterp" / "bpd" / "experiments" / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json").read_text(encoding="utf-8"))
    assert blc17_res.get("evaluated") is False and len(blc17_res["records"]) == 72

    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    assert prereg["status"] == "FROZEN_BEFORE_PROSPECTIVE_NPU_EXECUTION"
    assert get_prompt_template_sha256s() == prereg["frozen_prompt_template_sha256s"], "Prompt templates diverged from preregistration!"

    cohort_bytes = COHORT_PATH.read_bytes()
    assert hashlib.sha256(cohort_bytes).hexdigest() == prereg["frozen_prospective_cohort"]["cohort_sha256"], "Cohort hash mismatch!"
    cohort = json.loads(cohort_bytes.decode("utf-8"))

    if args.replay_only:
        assert TELEM_PATH.exists(), f"Missing frozen telemetry for --replay-only: {TELEM_PATH}"
        telem = json.loads(TELEM_PATH.read_text(encoding="utf-8"))
        print(f"[BLC-24 --replay-only] Deterministic CPU replay from telemetry_sha256={telem['telemetry_sha256']}", flush=True)
    else:
        telem = _run_live_nanbeige_head_to_head(cohort, prereg)

    out = analyze_from_telemetry(cohort, prereg, telem)
    _print_report(out)


if __name__ == "__main__":
    main()
