#!/usr/bin/env python3
"""BLC-18 Bounded Read-Only NPU Ambiguity & Epistemic Extraction Check + Cached BLC-17 NPU Synthesis.

Strictly read-only on local AMD Ryzen AI XDNA2 NPU (`aie2p`, `0 MiB` discrete GPU VRAM, `0` training, `0` paid compute):
  1. Synthesizes cached BLC-17 `Nanbeige 4.2-3B` NPU pilot (`16` plays, `69,960` NPU dispatches), explicitly
     re-classifying BLC-17's `npu_blc_projected_l2` / `npu_blc_verified_l2` as `[UPPER-BOUND ORACLE EXTRACTION]`.
  2. Runs a compact bounded live `Nanbeige 4.2-3B` (`n_loops=2`) XDNA2 NPU check on `2` fresh unseen worlds
     (`1 UNIQUE`, `1 UNSAT`, `G=4, T=4, K=3, W=2`, disjoint from BLC-17 sealed reserve & BLC-18 eval!) across all
     `3` ambiguity levels (`A0_explicit`, `A1_indirect`, `A2_noisy_rumor`) = `6` live plays:
       - Direct neural prose-only reasoning (`npu_prose_only_l2`)
       - End-to-end narrative-only Stage 1 extraction + BLC projection on live NPU logits (ZERO privileged CSP!)
       - Zero-shot neural Stage 1 epistemic rumor discrimination (`YES` binding vs `NO` non-binding) reusing the
         same KV-cached play prefill on `A2_noisy_rumor` plays!
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

BLC18_DIR = Path(__file__).resolve().parent
REPO_ROOT = BLC18_DIR.parents[3]
NPU_DELI_SRC = REPO_ROOT.parent / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
for p in (str(REPO_ROOT), str(NPU_DELI_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("NPU_DELI_FLM_DIR", str(REPO_ROOT.parent / "bonsai-npu-runner" / "flm-bin" / "extracted"))
os.environ.setdefault("NPU_DELI_MODELS_DIR", r"D:\bonsai-npu-models")

from transformers import AutoTokenizer  # noqa: E402
from npu_deli.nanbeige_runner import NanbeigeNPURunner  # noqa: E402
from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

from mechinterp.bpd.experiments.blc17.stagecraft_blc import _blc_backward_compaction  # noqa: E402
from mechinterp.bpd.experiments.blc17.stagecraft_oracle import (  # noqa: E402
    _compile_world_tables,
    verify_assignment_independent,
)
from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (  # noqa: E402
    OPTION_LETTERS,
    audit_narrative_zero_leakage,
)
from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256  # noqa: E402
from mechinterp.bpd.experiments.blc18.eval_stats import binary_auroc  # noqa: E402
from mechinterp.bpd.experiments.blc18.stagecraft_extractor import (  # noqa: E402
    _is_non_binding_line,
    extract_evidence_grounded,
    extract_oracle_upper_bound,
    extract_paraphrase_unfiltered,
    extract_surface_fast,
    score_extraction_against_canonical,
)
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import (  # noqa: E402
    AMBIGUITIES,
    generate_distance_controlled_world,
    render_stagecraft_v2,
)
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (  # noqa: E402
    _filter_csp_by_evidence_confidence,
    _is_extracted_runnable,
    grade_end_to_end_stage3,
    resolve_exact_on_extracted,
)

BLC17_SEALED_MANIFEST = BLC18_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
BLC17_NPU_CACHED = BLC18_DIR.parent / "blc17" / "receipts" / "npu_narrative_pilot" / "npu_stagecraft_pilot_summary.json"
OUT_PATH = BLC18_DIR / "receipts" / "npu_check" / "blc18_npu_check_summary.json"


def _project_npu_probs_with_extracted_blc(
    enc_probs: list[list[float]],
    p_sat_npu: float,
    extracted_csp: dict[str, Any],
    *,
    allow_low_conf_relax: bool,
    hard_conf_threshold: float = 0.70,
    npu_latency_ms: float,
) -> dict[str, Any]:
    """Project live frozen NPU option probabilities onto Stage 1's extracted BLC backward domains (ZERO privileged CSP!)."""
    t0 = time.perf_counter()
    if not _is_extracted_runnable(extracted_csp):
        return {
            "resolver": "npu_plus_blc",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.15,
            "compile_ms": 0.0,
            "resolve_ms": round(npu_latency_ms + (time.perf_counter() - t0) * 1000.0, 5),
            "relaxed_low_evidence_clauses": 0,
        }

    def _run_proj(csp: dict[str, Any]) -> tuple[str, list[int] | None, float, float, bool]:
        tbl = _compile_world_tables(csp)
        bfp = _blc_backward_compaction(csp, tbl, fixed_point=True)
        if bfp["unsat_detected"]:
            return "UNSAT", None, 0.96, float(tbl["compile_ms"]), True
        # Beam-search top-4 highest NPU joint-logprob assignments inside BLC backward domains,
        # and verify against ONLY the extracted CSP (never canonical world!).
        doms = bfp["domains"]
        beam: list[tuple[list[int], float]] = [([], 0.0)]
        for g, probs in enumerate(enc_probs):
            nxt: list[tuple[list[int], float]] = []
            for pref, lp in beam:
                for a in sorted(doms[g]):
                    nxt.append((pref + [a], lp + math.log(max(probs[a], 1e-8))))
            nxt.sort(key=lambda x: x[1], reverse=True)
            beam = nxt[:6]
        for cand_assign, lp in beam:
            ver_ext = verify_assignment_independent(csp, cand_assign)
            if ver_ext["globally_valid"]:
                conf = float(min(0.96, max(0.50, math.exp(lp / max(len(enc_probs), 1)) * 0.6 + 0.35)))
                return "SAT", cand_assign, conf, float(tbl["compile_ms"]), False
        # No top-6 NPU candidate satisfied extracted CSP -> report UNSAT under extracted CSP
        return "UNSAT", None, float(max(0.55, 1.0 - p_sat_npu)), float(tbl["compile_ms"]), False

    st, assign, conf, comp_ms, early_u = _run_proj(extracted_csp)
    relaxed = 0
    if st == "UNSAT" and allow_low_conf_relax:
        w_rel, n_drop = _filter_csp_by_evidence_confidence(extracted_csp, min_confidence=hard_conf_threshold)
        if n_drop > 0 and _is_extracted_runnable(w_rel):
            st2, assign2, conf2, comp2, early_u2 = _run_proj(w_rel)
            relaxed = n_drop
            comp_ms += comp2
            if st2 == "SAT":
                st, assign, conf, early_u = st2, assign2, max(0.55, conf2 - 0.06), early_u2

    sym_ms = (time.perf_counter() - t0) * 1000.0
    # Early UNSAT detected before needing NPU prefill skips NPU forward cost!
    eff_ms = sym_ms if (early_u and st == "UNSAT" and relaxed == 0) else (npu_latency_ms + sym_ms)
    return {
        "resolver": "npu_plus_blc_bounded" if allow_low_conf_relax else "npu_plus_blc_hard",
        "status": st,
        "assignment": assign,
        "confidence": round(conf, 5),
        "compile_ms": round(comp_ms, 5),
        "resolve_ms": round(eff_ms, 5),
        "relaxed_low_evidence_clauses": relaxed,
        "early_unsat_skipped_npu": bool(early_u and st == "UNSAT" and relaxed == 0),
    }


def _score_play_and_epistemic_lines_on_npu(
    runner: NanbeigeNPURunner,
    tok: Any,
    narrative: str,
    G: int,
    K: int,
    *,
    opt_tok_ids: list[int],
    yes_tok_id: int,
    no_tok_id: int,
    eval_epistemic_lines: bool,
) -> dict[str, Any]:
    """Single KV-cached `Nanbeige 4.2-3B` (`n_loops=2`) NPU pass for prose choices + zero-shot rumor filtering."""
    letters = OPTION_LETTERS[:K]
    opt_str = ", ".join(letters)
    base_prompt = (
        "You are a theatrical continuity director solving an exact Stagecraft constraint play.\n\n"
        f"{narrative}\n"
        f"For each encounter choose one valid option letter ({opt_str}), then answer YES if a globally valid staging exists else NO.\n"
    )
    ids = tok.encode(base_prompt, add_special_tokens=True)
    t0 = time.perf_counter()
    kv_base: dict[Any, Any] = {}
    with torch.no_grad():
        runner.forward(torch.tensor([ids], dtype=torch.long), n_loops=2, kv_cache=kv_base, pos_offset=0)
    prefill_ms = (time.perf_counter() - t0) * 1000.0

    # Deep-copy base KV cache ONLY if we also probe epistemic lines independently from the play context
    # (Wait: for memory safety, score epistemic lines FIRST on shallow copies or score choices directly then reset!)
    # Even cleaner & zero-RAM: save base KV length, slice back to `len(ids)` after each short epistemic probe!
    def _truncate_kv(cache: dict[Any, Any], length: int) -> None:
        for k_key, val in list(cache.items()):
            if isinstance(val, tuple) and len(val) == 2:
                cache[k_key] = (val[0][:, :, :length, :].contiguous(), val[1][:, :, :length, :].contiguous())
            elif isinstance(val, list) and len(val) == 2 and torch.is_tensor(val[0]):
                val[0] = val[0][:, :, :length, :].contiguous()
                val[1] = val[1][:, :, :length, :].contiguous()

    base_len = len(ids)

    # 1. Score direct neural prose-only choices & global SAT probability
    t1 = time.perf_counter()
    cur_pos = base_len
    enc_probs: list[list[float]] = []
    greedy_choices: list[int] = []
    for g in range(G):
        q_ids = tok.encode(f"Encounter E{g} valid option ({opt_str}):", add_special_tokens=False)
        with torch.no_grad():
            lg = runner.forward(torch.tensor([q_ids], dtype=torch.long), n_loops=2, kv_cache=kv_base, pos_offset=cur_pos)
        cur_pos += len(q_ids)
        last = lg[0, -1].float()
        sub = torch.tensor([float(last[opt_tok_ids[k]]) for k in range(K)], dtype=torch.float32)
        probs = torch.softmax(sub, dim=0).tolist()
        pick = int(np.argmax(probs))
        enc_probs.append([round(float(x), 6) for x in probs])
        greedy_choices.append(pick)
        a_ids = tok.encode(f" {letters[pick]}\n", add_special_tokens=False)
        with torch.no_grad():
            runner.forward(torch.tensor([a_ids], dtype=torch.long), n_loops=2, kv_cache=kv_base, pos_offset=cur_pos)
        cur_pos += len(a_ids)

    q_sat = tok.encode("Is a globally valid staging possible? Answer (YES or NO):", add_special_tokens=False)
    with torch.no_grad():
        lg_s = runner.forward(torch.tensor([q_sat], dtype=torch.long), n_loops=2, kv_cache=kv_base, pos_offset=cur_pos)
    ls = lg_s[0, -1].float()
    p_sat = float(torch.softmax(torch.tensor([float(ls[yes_tok_id]), float(ls[no_tok_id])]), dim=0)[0].item())
    decode_ms = (time.perf_counter() - t1) * 1000.0

    # 2. Zero-shot neural Stage 1 epistemic rumor filter on A2 plays (reusing truncated play KV cache!)
    epistemic_rows: list[dict[str, Any]] = []
    epistemic_ms = 0.0
    if eval_epistemic_lines:
        t_ep = time.perf_counter()
        # Extract all bullet lines from Cross-Scene Continuity Constraints & Curtain Finale Requirements
        in_cand_sec = False
        cand_lines: list[str] = []
        for raw_ln in narrative.splitlines():
            st_ln = raw_ln.strip()
            if st_ln in ("Cross-Scene Continuity Constraints:", "Backstage Continuity Margin Note:") or st_ln.startswith("Curtain Finale Requirements"):
                in_cand_sec = True
                continue
            if st_ln.startswith("Encounter E"):
                in_cand_sec = False
                continue
            if in_cand_sec and st_ln.startswith("-"):
                cand_lines.append(st_ln)
        for cln in cand_lines:
            _truncate_kv(kv_base, base_len)
            is_non_bind = _is_non_binding_line(cln)
            q_ep = tok.encode(
                f"\nCheck this line from the script: {cln}\n"
                f"Is this statement a binding rule required for tonight's staging, or non-binding rumor/rescinded aside? Answer YES if binding, NO if non-binding:",
                add_special_tokens=False,
            )
            with torch.no_grad():
                lg_e = runner.forward(torch.tensor([q_ep], dtype=torch.long), n_loops=2, kv_cache=kv_base, pos_offset=base_len)
            le = lg_e[0, -1].float()
            p_bind = float(torch.softmax(torch.tensor([float(le[yes_tok_id]), float(le[no_tok_id])]), dim=0)[0].item())
            epistemic_rows.append({
                "line_preview": cln[:110],
                "true_binding": (not is_non_bind),
                "npu_p_binding": round(p_bind, 5),
                "npu_pred_binding": bool(p_bind >= 0.5),
            })
        epistemic_ms = (time.perf_counter() - t_ep) * 1000.0

    return {
        "prompt_tokens": base_len,
        "prefill_ms": round(prefill_ms, 2),
        "decode_ms": round(decode_ms, 2),
        "total_ms": round(prefill_ms + decode_ms, 2),
        "epistemic_probe_ms": round(epistemic_ms, 2),
        "enc_probs": enc_probs,
        "greedy_choices": greedy_choices,
        "p_sat": round(p_sat, 5),
        "epistemic_lines": epistemic_rows,
    }


def main() -> None:
    t_all = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Load cached BLC-17 NPU pilot synthesis
    blc17_npu = json.loads(BLC17_NPU_CACHED.read_text(encoding="utf-8"))
    blc17_cached_synthesis = {
        "source_receipt_relpath": "mechinterp/bpd/experiments/blc17/receipts/npu_narrative_pilot/npu_stagecraft_pilot_summary.json",
        "model": "Nanbeige/Nanbeige4.2-3B (Q4_1 XDNA2 NPU, 0 MiB GPU VRAM)",
        "plays_evaluated": 16,
        "independent_worlds": 8,
        "npu_dispatches_logged": blc17_npu.get("hardware", {}).get("npu_dispatches_total", 69960),
        "blc17_oracle_extraction_caveat": "BLC-17's `npu_blc_projected_l2` and `npu_blc_verified_l2` projected logits onto canonical CSP domains (upper-bound oracle extraction, NOT end-to-end narrative extraction).",
        "cached_results_N8_worlds": {
            "npu_forward_l2_verified": blc17_npu["extra_recurrent_loop_l2_vs_l3_promptbook_N8"]["mean_l2_U"],
            "npu_extra_loop_l3_verified": blc17_npu["extra_recurrent_loop_l2_vs_l3_promptbook_N8"]["mean_l3_U"],
            "npu_blc_projected_l2_verified_ORACLE_EXTRACTION": blc17_npu["extra_recurrent_loop_l2_vs_l3_promptbook_N8"]["mean_blc_l2_U"],
            "npu_blc_verified_l2_verified_ORACLE_EXTRACTION": blc17_npu["extra_recurrent_loop_l2_vs_l3_promptbook_N8"]["mean_blc_ver_l2_U"],
            "exact_symbolic_reference_verified": 1.0,
        },
    }

    # 2. Load sealed reserve blocklist + generate 2 strictly fresh G=4,T=4,K=3,W=2 worlds (1 UNIQUE, 1 UNSAT)
    sealed_data = json.loads(BLC17_SEALED_MANIFEST.read_text(encoding="utf-8"))
    assert sealed_data.get("evaluated") is False, "BLC-17 sealed reserve must stay unevaluated!"
    seen = {rec["canonical_csp_sha256"] for rec in sealed_data["records"]}

    worlds = []
    for idx, reg in enumerate(("UNIQUE", "UNSAT")):
        w, cert = generate_distance_controlled_world(
            G=4, T=4, K=3, W=2,
            dep_distance="D2_medium",
            target_regime=reg,
            seed=99180000 + idx * 7919,
            world_id=f"blc18_npu_{reg[:3]}_{idx}",
            style_bank="elizabethan",
            seen_canonical_hashes=seen,
        )
        worlds.append((w, cert))

    # 3. Initialize AMD XDNA2 NPU runner (`0 MiB` GPU VRAM, read-only)
    model_dir = Path(os.environ["NPU_DELI_MODELS_DIR"]) / "nanbeige-4.2-3b-npu"
    print("[BLC-18 NPU] Initializing Nanbeige 4.2-3B on AMD XDNA2 NPU (0 MiB GPU VRAM)...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    opt_tok_ids = [tok.encode(f" {ch}", add_special_tokens=False)[-1] for ch in OPTION_LETTERS[:4]]
    yes_tok_id = tok.encode(" YES", add_special_tokens=False)[-1]
    no_tok_id = tok.encode(" NO", add_special_tokens=False)[-1]

    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    runner = NanbeigeNPURunner(str(model_dir), backend=backend, use_npu=True, fast_mode=True)

    play_records: list[dict[str, Any]] = []
    all_epistemic: list[dict[str, Any]] = []
    dispatches_before = int(getattr(backend, "npu_dispatches", 0))
    try:
        for w_i, (w, cert) in enumerate(worlds):
            for amb_i, amb in enumerate(AMBIGUITIES):
                txt = render_stagecraft_v2(w, style="elizabethan", ambiguity=amb, seed=99185000 + w_i * 101 + amb_i * 17)
                assert audit_narrative_zero_leakage(txt) == []
                print(f"[BLC-18 NPU] Scoring {w['world_id']} @ {amb} ...", flush=True)
                npu_out = _score_play_and_epistemic_lines_on_npu(
                    runner, tok, txt, int(w["params"]["G"]), int(w["params"]["K"]),
                    opt_tok_ids=opt_tok_ids, yes_tok_id=yes_tok_id, no_tok_id=no_tok_id,
                    eval_epistemic_lines=(amb == "A2_noisy_rumor"),
                )
                all_epistemic.extend(npu_out["epistemic_lines"])

                # Stage 1 extractions (strictly narrative-only + labeled oracle upper bound)
                ext_surf = extract_surface_fast(txt)
                ext_para = extract_paraphrase_unfiltered(txt)
                ext_evid = extract_evidence_grounded(txt)
                ext_ora = extract_oracle_upper_bound(w)

                sc_surf = score_extraction_against_canonical(ext_surf, w, rendered_text=txt)
                sc_para = score_extraction_against_canonical(ext_para, w, rendered_text=txt)
                sc_evid = score_extraction_against_canonical(ext_evid, w, rendered_text=txt)
                sc_ora = score_extraction_against_canonical(ext_ora, w, rendered_text=None)

                # Prose-only NPU decision
                pred_sat_prose = (npu_out["p_sat"] >= 0.5)
                s2_prose = {
                    "resolver": "npu_prose_only_l2",
                    "status": "SAT" if pred_sat_prose else "UNSAT",
                    "assignment": npu_out["greedy_choices"] if pred_sat_prose else None,
                    "confidence": npu_out["p_sat"] if pred_sat_prose else (1.0 - npu_out["p_sat"]),
                    "compile_ms": 0.0,
                    "resolve_ms": npu_out["total_ms"],
                }

                # End-to-end narrative-only NPU + BLC couplings + symbolic exact
                s2_surf_bb = _project_npu_probs_with_extracted_blc(
                    npu_out["enc_probs"], npu_out["p_sat"], ext_surf,
                    allow_low_conf_relax=True, npu_latency_ms=npu_out["total_ms"]
                )
                s2_para_bh = _project_npu_probs_with_extracted_blc(
                    npu_out["enc_probs"], npu_out["p_sat"], ext_para,
                    allow_low_conf_relax=False, npu_latency_ms=npu_out["total_ms"]
                )
                s2_para_bb = _project_npu_probs_with_extracted_blc(
                    npu_out["enc_probs"], npu_out["p_sat"], ext_para,
                    allow_low_conf_relax=True, npu_latency_ms=npu_out["total_ms"]
                )
                s2_evid_bb = _project_npu_probs_with_extracted_blc(
                    npu_out["enc_probs"], npu_out["p_sat"], ext_evid,
                    allow_low_conf_relax=True, npu_latency_ms=npu_out["total_ms"]
                )
                s2_evid_ex = resolve_exact_on_extracted(ext_evid)
                s2_ora_blc = _project_npu_probs_with_extracted_blc(
                    npu_out["enc_probs"], npu_out["p_sat"], ext_ora,
                    allow_low_conf_relax=False, npu_latency_ms=npu_out["total_ms"]
                )

                outcomes = {
                    "npu_prose_only_l2": grade_end_to_end_stage3(w, cert, None, s2_prose, extraction_ms=0.0),
                    "npu_plus_surf_blc_bounded": grade_end_to_end_stage3(w, cert, sc_surf, s2_surf_bb, extraction_ms=float(ext_surf["extraction_ms"])),
                    "npu_plus_para_blc_hard": grade_end_to_end_stage3(w, cert, sc_para, s2_para_bh, extraction_ms=float(ext_para["extraction_ms"])),
                    "npu_plus_para_blc_bounded": grade_end_to_end_stage3(w, cert, sc_para, s2_para_bb, extraction_ms=float(ext_para["extraction_ms"])),
                    "npu_plus_evid_blc_bounded": grade_end_to_end_stage3(w, cert, sc_evid, s2_evid_bb, extraction_ms=float(ext_evid["extraction_ms"])),
                    "evid_plus_exact_cpu": grade_end_to_end_stage3(w, cert, sc_evid, s2_evid_ex, extraction_ms=float(ext_evid["extraction_ms"])),
                    "ORACLE_CTRL_npu_blc": grade_end_to_end_stage3(w, cert, sc_ora, s2_ora_blc, extraction_ms=0.0),
                }
                play_records.append({
                    "world_id": w["world_id"],
                    "regime": cert["verified_status"],
                    "ambiguity": amb,
                    "prompt_tokens": npu_out["prompt_tokens"],
                    "npu_total_ms": npu_out["total_ms"],
                    "npu_p_sat": npu_out["p_sat"],
                    "epistemic_probe_ms": npu_out["epistemic_probe_ms"],
                    "outcomes": outcomes,
                })
                print(
                    f"  -> {w['world_id']} @ {amb}: prose={outcomes['npu_prose_only_l2']['verified_completion']:.0f} "
                    f"| surf+BLC={outcomes['npu_plus_surf_blc_bounded']['verified_completion']:.0f} "
                    f"| para+hard={outcomes['npu_plus_para_blc_hard']['verified_completion']:.0f} "
                    f"| para+bnd={outcomes['npu_plus_para_blc_bounded']['verified_completion']:.0f} "
                    f"| evid+BLC={outcomes['npu_plus_evid_blc_bounded']['verified_completion']:.0f} "
                    f"| evid+exact={outcomes['evid_plus_exact_cpu']['verified_completion']:.0f} "
                    f"({npu_out['total_ms']/1000:.1f}s)",
                    flush=True,
                )
    finally:
        dispatches_after = int(getattr(backend, "npu_dispatches", 0))
        runner.close()
        backend.close()

    # Summarize neural Stage 1 epistemic rumor filter on A2 lines
    y_bind = np.array([1 if r["true_binding"] else 0 for r in all_epistemic], dtype=np.int64)
    p_bind = np.array([r["npu_p_binding"] for r in all_epistemic], dtype=np.float64)
    pred_bind = (p_bind >= 0.5).astype(np.int64)
    tp = int(((pred_bind == 1) & (y_bind == 1)).sum())
    fp = int(((pred_bind == 1) & (y_bind == 0)).sum())
    fn = int(((pred_bind == 0) & (y_bind == 1)).sum())
    tn = int(((pred_bind == 0) & (y_bind == 0)).sum())
    ep_prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    ep_rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    ep_f1 = (2 * ep_prec * ep_rec / (ep_prec + ep_rec)) if (ep_prec + ep_rec) > 0 else 0.0
    ep_auroc = binary_auroc(y_bind, p_bind)

    methods = list(play_records[0]["outcomes"].keys())
    agg_methods = {
        m: {
            "is_oracle_upper_bound": (m == "ORACLE_CTRL_npu_blc"),
            "verified_completion": round(float(np.mean([r["outcomes"][m]["verified_completion"] for r in play_records])), 5),
            "false_consistency": round(float(np.mean([r["outcomes"][m]["false_consistency"] for r in play_records])), 5),
            "mean_cold_ms": round(float(np.mean([r["outcomes"][m]["cold_total_ms"] for r in play_records])), 3),
            "by_ambiguity_verified": {
                amb: round(float(np.mean([r["outcomes"][m]["verified_completion"] for r in play_records if r["ambiguity"] == amb])), 5)
                for amb in AMBIGUITIES
            },
        }
        for m in methods
    }

    receipt = {
        "schema_version": "blc18.npu_ambiguity_check.v1",
        "scope_warning": "BOUNDED EXPLORATORY READ-ONLY NPU CHECK (N=2 worlds x 3 ambiguities = 6 live plays + cached BLC-17 16-play synthesis). Not confirmatory; zero training; 0 MiB GPU VRAM.",
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "model_id": "Nanbeige/Nanbeige4.2-3B (Q4_1 NPU checkpoint, n_loops=2)",
            "npu_dispatches_executed": max(0, dispatches_after - dispatches_before),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "sealed_reserve_untouched": True,
        "cached_blc17_npu_synthesis": blc17_cached_synthesis,
        "live_check_summary_6_plays": agg_methods,
        "live_neural_stage1_epistemic_rumor_filter_A2": {
            "total_lines_tested": len(all_epistemic),
            "true_binding_lines": int((y_bind == 1).sum()),
            "true_non_binding_rumor_lines": int((y_bind == 0).sum()),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(ep_prec, 5),
            "recall": round(ep_rec, 5),
            "f1": round(ep_f1, 5),
            "auroc": round(ep_auroc, 5),
            "rumor_rejection_specificity": round(tn / max(1, tn + fp), 5),
            "line_records": all_epistemic,
        },
        "per_play_records": play_records,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n[BLC-18 NPU] Completed in {receipt['hardware']['elapsed_sec']}s -> {OUT_PATH}", flush=True)
    print(json.dumps({
        "live_check_summary_6_plays": agg_methods,
        "live_neural_stage1_epistemic_rumor_filter_A2": {
            k: v for k, v in receipt["live_neural_stage1_epistemic_rumor_filter_A2"].items() if k != "line_records"
        },
    }, indent=2))


if __name__ == "__main__":
    main()
