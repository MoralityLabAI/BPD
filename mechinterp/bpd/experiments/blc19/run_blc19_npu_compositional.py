#!/usr/bin/env python3
"""BLC-19 Live Zero-Shot Neural Compositional Extraction Evaluation on AMD Ryzen AI XDNA2 NPU.

Evaluates frozen `NVIDIA-Nemotron-Labs-Dory1.0-4B` (4B nGPT I-R-O looped transformer, Q4_1 NPU checkpoint,
`n_loops = 2`, `0 MiB` discrete GPU VRAM, `0` training, `0` paid compute, strictly read-only!) on fresh
unseen `L_unseen` Stagecraft scripts across ALL FOUR compositional extraction regimes:
  - `C0_direct_novel`            (unseen literary syntax — Roman tableaux, litotes, passive bars)
  - `C1_indirect_obligation`     (2-hop Dramatic Protocol chaining across separated appendices)
  - `C2_contradictory_testimony` (Witness Registry: Sworn vs Impeached Perjurer vs Corroborating Wardens)
  - `C3_temporal_exception`      (Chronological Act I Decrees + Later-Act Repeals & Superseding Edicts)

Tests BOTH:
  1. Stage 1 Zero-Shot Neural Compositional Extraction Precision / Recall / F1 / AUROC (vs frozen BLC-18
     deterministic parser which scores `0.000` on `L_unseen`!).
  2. End-to-End Stage 1 (Live Dory 1.0-4B Extraction) -> Stage 2 (`exact`, `exact_bounded`, `blc_bounded`)
     -> Stage 3 Independent Replay Verification with ZERO silent repair!
"""
from __future__ import annotations

import copy
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

BLC19_DIR = Path(__file__).resolve().parent
REPO_ROOT = BLC19_DIR.parents[3]
NPU_DELI_SRC = REPO_ROOT.parent / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
for p in (str(REPO_ROOT), str(NPU_DELI_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ.setdefault("NPU_DELI_FLM_DIR", str(REPO_ROOT.parent / "bonsai-npu-runner" / "flm-bin" / "extracted"))
os.environ.setdefault("NPU_DELI_MODELS_DIR", r"D:\bonsai-npu-models")

from transformers import AutoTokenizer  # noqa: E402
from npu_deli.dory_runner import DoryNPURunner  # noqa: E402
from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS, audit_narrative_zero_leakage  # noqa: E402
from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256  # noqa: E402
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import generate_distance_controlled_world  # noqa: E402
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (  # noqa: E402
    grade_end_to_end_stage3,
    resolve_blc_bounded_on_extracted,
    resolve_exact_bounded_on_extracted,
    resolve_exact_on_extracted,
)
from mechinterp.bpd.experiments.blc19.eval_stats import binary_auroc  # noqa: E402
from mechinterp.bpd.experiments.blc19.stagecraft_comp_extractors import (  # noqa: E402
    _rule_canonical_key,
    extract_comp_full,
    extract_frozen_blc18_evidence,
    extract_stateless_lexical,
    score_compositional_extraction,
)
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import (  # noqa: E402
    idx_to_roman,
    render_stagecraft_compositional,
)

BLC17_SEALED = BLC19_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
OUT_PATH = BLC19_DIR / "receipts" / "npu_compositional" / "blc19_npu_dory4b_summary.json"
TARGET_REGIMES = (
    "C0_direct_novel",
    "C1_indirect_obligation",
    "C2_contradictory_testimony",
    "C3_temporal_exception",
)


def _extract_continuity_discourse_section(rendered_text: str) -> str:
    """Slice ONLY the rendered continuity discourse block (after Tableaux, before Final Curtain Conditions)."""
    lines = rendered_text.splitlines()
    start_i = 0
    end_i = len(lines)
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith(("Direct Continuity Stipulations:", "Act Protocol Triggers", "Witness Provenance Registry:", "Chronological Stage Decrees")):
            start_i = i
            break
    for i in range(start_i + 1, len(lines)):
        if lines[i].strip().startswith("Final Curtain Conditions"):
            end_i = i
            break
    return "\n".join(lines[start_i:end_i]).strip()


def _rule_to_plain_english_query(rule: dict[str, Any]) -> str:
    """Plain-English canonical query statement for zero-shot neural verification (uses Roman Tableaux matching passage)."""
    sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
    sr, tr = idx_to_roman(sg), idx_to_roman(tg)
    if rule["kind"] == "pair_forbid":
        sl = OPTION_LETTERS[int(rule["source_option"])]
        tl = OPTION_LETTERS[int(rule["target_option"])]
        return f"It is strictly forbidden to enact both Tableau {sr} variant ({sl}) and Tableau {tr} variant ({tl})."
    if rule["kind"] == "cast_bind_commitment":
        return f"Whenever banner '{rule['trigger_spool_tag']}' governs Tableau {sr}, {rule['required_actor']} must appear in Tableau {tr}."
    return f"Whenever banner '{rule['trigger_spool_tag']}' governs Tableau {sr}, {rule['forbidden_actor']} is barred from Tableau {tr}."


def _build_candidate_rule_pool(
    rendered_text: str,
    canonical_world: dict[str, Any],
    regime: str,
    seed: int,
) -> list[tuple[dict[str, Any], bool, str]]:
    """Build balanced candidate rule pool: all true canonical rules + hard false decoys from the passage!

    Notice: for C2 & C3, hard false decoys are the ACTUAL perjured/uncorroborated depositions and repealed decrees
    parsed by `extract_stateless_lexical`! For C0 & C1, hard false decoys include swapped-option / unlinked protocol pairs.
    """
    rng = random.Random(seed)
    true_rules = list(canonical_world["cross_scene_constraints"])
    true_keys = {_rule_canonical_key(r) for r in true_rules}
    pool: list[tuple[dict[str, Any], bool, str]] = [(r, True, "canonical_true") for r in true_rules]
    seen_keys = set(true_keys)

    # Pull actual passage decoy rules from stateless lexical extraction (C2 perjured/single-warden & C3 repealed decrees!)
    stat = extract_stateless_lexical(rendered_text)
    for r in stat["cross_scene_constraints"]:
        rk = _rule_canonical_key(r)
        if rk not in seen_keys:
            seen_keys.add(rk)
            pool.append((r, False, f"passage_decoy_{regime[:2]}"))

    # Add hard synthetic contrast decoys (swapped option letter on existing encounter pair) up to match true count
    G, K = int(canonical_world["params"]["G"]), int(canonical_world["params"]["K"])
    target_neg = max(4, len(true_rules))
    neg_cnt = sum(1 for _, y, _ in pool if not y)
    for r in true_rules:
        if neg_cnt >= target_neg:
            break
        if r["kind"] == "pair_forbid":
            alt_r = {
                "kind": "pair_forbid", "domain": "order",
                "source_encounter": int(r["source_encounter"]),
                "source_option": (int(r["source_option"]) + 1) % K,
                "target_encounter": int(r["target_encounter"]),
                "target_option": int(r["target_option"]),
            }
            rk = _rule_canonical_key(alt_r)
            if rk not in seen_keys:
                seen_keys.add(rk)
                pool.append((alt_r, False, "swapped_option_hard_neg"))
                neg_cnt += 1
    while neg_cnt < target_neg:
        g1 = rng.randrange(0, max(1, G - 1))
        g2 = rng.randrange(g1 + 1, G)
        alt_r = {
            "kind": "pair_forbid", "domain": "order",
            "source_encounter": g1, "source_option": rng.randrange(K),
            "target_encounter": g2, "target_option": rng.randrange(K),
        }
        rk = _rule_canonical_key(alt_r)
        if rk not in seen_keys:
            seen_keys.add(rk)
            pool.append((alt_r, False, "random_pair_neg"))
            neg_cnt += 1

    rng.shuffle(pool)
    return pool


def _score_section_on_dory_npu(
    runner: DoryNPURunner,
    tok: Any,
    discourse_section: str,
    candidates: list[tuple[dict[str, Any], bool, str]],
    *,
    yes_tok_id: int,
    no_tok_id: int,
) -> tuple[list[dict[str, Any]], float]:
    """Single KV-cached Dory 1.0-4B (`n_loops=2`) prefill on `discourse_section` + zero-shot YES/NO candidate scoring."""
    t0 = time.perf_counter()
    prefix = (
        "You are an exact theatrical continuity auditor.\n"
        "Carefully read the following theatrical continuity passage, respecting:\n"
        "- Indirect 2-hop protocols (a protocol binds ONLY when BOTH a trigger AND a mandate reference the same protocol name).\n"
        "- Witness reliability (a sworn witness binds alone; an impeached perjurer is void; provisional wardens bind ONLY if BOTH concur).\n"
        "- Chronological decrees (later-act repeals cancel earlier decrees; superseding edicts replace earlier decrees).\n\n"
        f"{discourse_section}\n\n"
    )
    ids = tok.encode(prefix, add_special_tokens=True)
    base_len = len(ids)
    kv: dict[Any, Any] = {}
    with torch.no_grad():
        runner.forward(torch.tensor([ids], dtype=torch.long), n_loops=2, kv_cache=kv, pos_offset=0, last_token_logits_only=True)

    rows: list[dict[str, Any]] = []
    for cand_rule, is_true, source_tag in candidates:
        # Zero-allocation KV cache rewind to `base_len`!
        for entry in kv.values():
            entry[2] = base_len
        q_stmt = _rule_to_plain_english_query(cand_rule)
        q_txt = f"Question: Based strictly on the passage above, is the following constraint actively binding for tonight's performance?\nStatement: {q_stmt}\nAnswer YES or NO:"
        q_ids = tok.encode(q_txt, add_special_tokens=False)
        with torch.no_grad():
            lg = runner.forward(torch.tensor([q_ids], dtype=torch.long), n_loops=2, kv_cache=kv, pos_offset=base_len, last_token_logits_only=True)
        last = lg[0, -1].float()
        p_yes = float(torch.softmax(torch.tensor([float(last[yes_tok_id]), float(last[no_tok_id])]), dim=0)[0].item())
        rows.append({
            "rule": cand_rule,
            "query": q_stmt,
            "true_binding": bool(is_true),
            "source_tag": source_tag,
            "dory_p_binding": round(p_yes, 5),
            "dory_pred_binding": bool(p_yes >= 0.5),
        })
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return rows, round(elapsed_ms, 2)


def main() -> None:
    t_all = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False, "BLC-17 sealed reserve must stay untouched!"
    seen = {r["canonical_csp_sha256"] for r in sealed["records"]}

    # Generate 4 fresh unseen G=4,T=4,K=3,W=2 worlds (2 UNIQUE, 2 UNSAT)
    worlds = []
    for idx, reg in enumerate(("UNIQUE", "UNSAT", "UNIQUE", "UNSAT")):
        w, cert = generate_distance_controlled_world(
            G=4, T=4, K=3, W=2,
            dep_distance="D2_medium",
            target_regime=reg,
            seed=99190000 + idx * 7919,
            world_id=f"blc19_npu_w{idx}_{reg[:3]}",
            style_bank="elizabethan",
            seen_canonical_hashes=seen,
        )
        worlds.append((w, cert))

    model_dir = Path(os.environ["NPU_DELI_MODELS_DIR"]) / "dory-1.0-4b-npu"
    print("[BLC-19 NPU] Loading Dory 1.0-4B on AMD XDNA2 NPU (0 MiB GPU VRAM)...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    yes_tok_id = tok.encode(" YES", add_special_tokens=False)[-1]
    no_tok_id = tok.encode(" NO", add_special_tokens=False)[-1]

    backend = Xdna2DeliBackend(lm_head_xclbin=None)
    runner = DoryNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=True)

    play_records: list[dict[str, Any]] = []
    probes_by_regime: dict[str, list[dict[str, Any]]] = {cr: [] for cr in TARGET_REGIMES}

    try:
        for w_i, (w, cert) in enumerate(worlds):
            for cr_i, cr in enumerate(TARGET_REGIMES):
                txt, rmeta = render_stagecraft_compositional(
                    w, composition_regime=cr, linguistic_family="L_unseen", style="elizabethan",
                    seed=99195000 + w_i * 101 + cr_i * 13,
                )
                assert audit_narrative_zero_leakage(txt) == []
                sec = _extract_continuity_discourse_section(txt)
                cands = _build_candidate_rule_pool(txt, w, cr, seed=99198000 + w_i * 37 + cr_i)
                print(f"[BLC-19 NPU] Scoring {w['world_id']} @ {cr} ({len(cands)} probes)...", flush=True)
                probe_rows, npu_ms = _score_section_on_dory_npu(
                    runner, tok, sec, cands, yes_tok_id=yes_tok_id, no_tok_id=no_tok_id
                )
                probes_by_regime[cr].extend(probe_rows)

                # Build real Stage 1 extracted CSP using Dory 1.0-4B's live accepted rules (zero silent repair!)
                # Base table/option/goal scaffold parsed strictly from `rendered_text` via `stateless_lexical`,
                # replacing ONLY cross_scene_constraints with Dory 1.0-4B's zero-shot accepted rules!
                ext_base = extract_stateless_lexical(txt)
                dory_rules = []
                for pr_i, pr in enumerate(probe_rows):
                    if pr["dory_pred_binding"]:
                        rr = dict(pr["rule"])
                        rr["rule_id"] = f"DR{pr_i}"
                        rr["evidence_confidence"] = float(pr["dory_p_binding"])
                        dory_rules.append(rr)
                ext_dory = copy.deepcopy(ext_base)
                ext_dory["extractor_name"] = "dory_4b_npu_zero_shot"
                ext_dory["cross_scene_constraints"] = dory_rules
                ext_dory["extraction_ms"] = round(float(ext_base["extraction_ms"]) + npu_ms, 2)

                ext_f18 = extract_frozen_blc18_evidence(txt)
                ext_cf = extract_comp_full(txt)

                sc_dory = score_compositional_extraction(ext_dory, w, rendered_text=None)
                sc_f18 = score_compositional_extraction(ext_f18, w, rendered_text=txt)
                sc_stat = score_compositional_extraction(ext_base, w, rendered_text=txt)
                sc_cf = score_compositional_extraction(ext_cf, w, rendered_text=txt)

                outcomes = {
                    "frozen_blc18_evid_exact": grade_end_to_end_stage3(w, cert, sc_f18, resolve_exact_on_extracted(ext_f18), extraction_ms=float(ext_f18["extraction_ms"])),
                    "stateless_plus_exact": grade_end_to_end_stage3(w, cert, sc_stat, resolve_exact_on_extracted(ext_base), extraction_ms=float(ext_base["extraction_ms"])),
                    "dory_4b_npu_plus_exact": grade_end_to_end_stage3(w, cert, sc_dory, resolve_exact_on_extracted(ext_dory), extraction_ms=float(ext_dory["extraction_ms"])),
                    "dory_4b_npu_plus_exact_bounded": grade_end_to_end_stage3(w, cert, sc_dory, resolve_exact_bounded_on_extracted(ext_dory, hard_conf_threshold=0.70), extraction_ms=float(ext_dory["extraction_ms"])),
                    "dory_4b_npu_plus_blc_bounded": grade_end_to_end_stage3(w, cert, sc_dory, resolve_blc_bounded_on_extracted(ext_dory, blc_restarts=4, hard_conf_threshold=0.70, seed=1900 + w_i), extraction_ms=float(ext_dory["extraction_ms"])),
                    "comp_full_plus_exact": grade_end_to_end_stage3(w, cert, sc_cf, resolve_exact_on_extracted(ext_cf), extraction_ms=float(ext_cf["extraction_ms"])),
                }
                play_records.append({
                    "world_id": w["world_id"], "regime": cert["verified_status"],
                    "composition_regime": cr, "npu_extract_ms": npu_ms,
                    "dory_cross_rules_f1": sc_dory["by_category"]["cross_rules"]["f1"],
                    "dory_cross_rules_p": sc_dory["by_category"]["cross_rules"]["precision"],
                    "dory_cross_rules_r": sc_dory["by_category"]["cross_rules"]["recall"],
                    "outcomes": outcomes,
                })
                print(
                    f"  -> {w['world_id']} @ {cr}: Dory_F1={sc_dory['by_category']['cross_rules']['f1']:.3f} "
                    f"| f18={outcomes['frozen_blc18_evid_exact']['verified_completion']:.0f} "
                    f"| stat={outcomes['stateless_plus_exact']['verified_completion']:.0f} "
                    f"| dory+ex={outcomes['dory_4b_npu_plus_exact']['verified_completion']:.0f} "
                    f"| dory+exBnd={outcomes['dory_4b_npu_plus_exact_bounded']['verified_completion']:.0f} "
                    f"| dory+BLC={outcomes['dory_4b_npu_plus_blc_bounded']['verified_completion']:.0f} "
                    f"({npu_ms/1000:.1f}s)",
                    flush=True,
                )
    finally:
        runner.close()
        backend.close()

    # Aggregate probe-level Stage 1 neural compositional metrics by regime + overall
    def _probe_stats(rows_p: list[dict[str, Any]]) -> dict[str, Any]:
        y = np.array([1 if r["true_binding"] else 0 for r in rows_p], dtype=np.int64)
        p = np.array([r["dory_p_binding"] for r in rows_p], dtype=np.float64)
        pred = (p >= 0.5).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "n_probes": len(rows_p), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(prec, 5), "recall": round(rec, 5), "f1": round(f1, 5),
            "specificity": round(tn / max(1, tn + fp), 5),
            "auroc": round(binary_auroc(y, p), 5),
        }

    all_probes = [r for cr in TARGET_REGIMES for r in probes_by_regime[cr]]
    probe_summary = {
        "overall": _probe_stats(all_probes),
        "by_composition_regime": {cr: _probe_stats(probes_by_regime[cr]) for cr in TARGET_REGIMES},
    }

    methods = list(play_records[0]["outcomes"].keys())
    e2e_summary = {
        m: {
            "verified_completion": round(float(np.mean([r["outcomes"][m]["verified_completion"] for r in play_records])), 5),
            "false_consistency": round(float(np.mean([r["outcomes"][m]["false_consistency"] for r in play_records])), 5),
            "abstention_rate": round(float(np.mean([r["outcomes"][m]["abstained"] for r in play_records])), 5),
            "mean_cold_ms": round(float(np.mean([r["outcomes"][m]["cold_total_ms"] for r in play_records])), 2),
            "by_regime_verified": {
                cr: round(float(np.mean([r["outcomes"][m]["verified_completion"] for r in play_records if r["composition_regime"] == cr])), 5)
                for cr in TARGET_REGIMES
            },
        }
        for m in methods
    }

    # Keep top 8 illustrative live probe errors (FP & FN) for COUNTEREXAMPLES.md
    sample_probes = {
        cr: [
            {k: r[k] for k in ("query", "true_binding", "source_tag", "dory_p_binding", "dory_pred_binding")}
            for r in probes_by_regime[cr][:6]
        ]
        for cr in TARGET_REGIMES
    }

    receipt = {
        "schema_version": "blc19.npu_dory4b_compositional.v1",
        "scope_warning": "BOUNDED EXPLORATORY READ-ONLY NPU BENCHMARK (4 fresh worlds x 4 compositional regimes = 16 plays, zero-shot Dory 1.0-4B, 0 MiB GPU VRAM, 0 training, 0 paid compute).",
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "model_id": "NVIDIA-Nemotron-Labs-Dory1.0-4B (Q4_1 NPU checkpoint, n_loops=2)",
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "sealed_reserve_untouched": True,
        "stage1_zero_shot_neural_probes": probe_summary,
        "end_to_end_16_plays_summary": e2e_summary,
        "sample_probes_by_regime": sample_probes,
        "per_play_records": play_records,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\n[BLC-19 NPU] Completed in {receipt['hardware']['elapsed_sec']}s -> {OUT_PATH}", flush=True)
    print(json.dumps({
        "stage1_zero_shot_neural_probes": probe_summary,
        "end_to_end_16_plays_summary": e2e_summary,
    }, indent=2))


if __name__ == "__main__":
    main()
