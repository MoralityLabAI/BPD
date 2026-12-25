#!/usr/bin/env python3
"""BLC-22 Independent Narrative Corpus Constructor & Semantic-Equivalence Auditor.

Constructs a `12`-independent-root (`12` Quads = `48` plays) evaluation corpus strictly
disjoint from `BLC-17`'s `72`-world sealed reserve (`evaluated: false`), spanning:
  - `6` Structured Nested Quads (`2x N1`, `2x N2`, `2x N3` — frozen `BLC-21` generator)
  - `3` Cross-Genre Human-Authored Independent Quads (`N4_dialogue_vs_tribunal`):
      * `orig`    : Multi-speaker Backstage Rehearsal Dialogue Transcript
      * `rewrite` : Archival Guild Tribunal Minutes (inverted structure, committee register)
  - `3` Live Two-Model Cross-Drafted Neural Prose Quads (`N5_model_drafted_dory_vs_nanbeige`):
      * `orig`    : Live batched generation on XDNA2 NPU by `Dory 1.0-4B` (`enable_thinking=False`)
      * `rewrite` : Live batched generation on XDNA2 NPU by `Nanbeige 4.2-3B` (`enable_thinking=False`)

Every single model-drafted play is verified by a strict automated semantic-preservation &
zero-leakage gate (`audit_model_draft`), saved verbatim with full authoring-channel provenance,
and checked against `BLC-21`'s frozen deterministic reference parser (`0.000` transfer on N4/N5)
and linguistic-separation audit (explicitly distinguished from independent authorship!).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS, STYLES, audit_narrative_zero_leakage
from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import DEP_DISTANCES
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import (
    WITNESS_BANKS,
    _make_decoy_pair_forbid,
    idx_to_roman,
)
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
    ORDINAL_WORDS,
    VARIANT_WORDS,
    generate_counterfactual_twin_pair,
)
from mechinterp.bpd.experiments.blc21.stagecraft_quad_extractors import extract_nested_evidence_ref
from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import (
    _jaccard,
    _scrub_entities,
    _structural_template_markers,
    _word_ngrams,
    render_quad_play,
)
from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

BLC22_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC22_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
OUT_PATH = BLC22_DIR / "receipts" / "indep_corpus" / "blc22_independent_narrative_corpus.json"


def _rule_prose_phrase(r: dict[str, Any]) -> str:
    sg, tg = int(r["source_encounter"]), int(r["target_encounter"])
    so, to = ORDINAL_WORDS[sg], ORDINAL_WORDS[tg]
    sl, tl = VARIANT_WORDS[int(r["source_option"])], VARIANT_WORDS[int(r["target_option"])]
    return f"staging {sl} in the {so} scene forbids staging {tl} in the {to} scene"


def _render_n4_backstage_dialogue(
    w_base: dict[str, Any], pivot: dict[str, Any], decoy: dict[str, Any], *, pivot_active: bool, style: str
) -> str:
    """Channel A: Multi-speaker backstage rehearsal dialogue (ZERO bullet/legal/epistolary markers)."""
    sworn_w, perj_w, _, _ = WITNESS_BANKS.get(style, WITNESS_BANKS["elizabethan"])
    piv_s = _rule_prose_phrase(pivot)
    dec_s = _rule_prose_phrase(decoy)
    if pivot_active:
        lines = [
            f"STAGE MANAGER: Before curtain, did anyone clear the opening-act restriction saying that {piv_s}?",
            f"DRAMATURG: Not properly. Only {sworn_w} holds sworn authority to lift or alter stage injunctions. Remember {perj_w} was formally impeached for forged ledgers, so nothing signed by {perj_w} carries any force.",
            f"STAGE MANAGER: Wait, I have a slip from Act Three on my desk.",
            f"DRAMATURG: Check the signature. {perj_w} scribbled a unilateral note trying to cancel the rule that {piv_s}, and tossed in a rumor that {dec_s}.",
            f"ASSISTANT: So because {perj_w} is impeached, that cancellation fails completely?",
            f"DRAMATURG: Exactly. The opening-act rule that {piv_s} still binds tonight's company, while the rumor that {dec_s} is void.",
        ]
    else:
        lines = [
            f"STAGE MANAGER: Before curtain, are we still bound by the opening-act restriction saying that {piv_s}?",
            f"DRAMATURG: No longer. Remember only {sworn_w} holds sworn authority to issue or cancel stage injunctions, whereas {perj_w} was impeached for forged ledgers and every claim by {perj_w} is legally worthless.",
            f"STAGE MANAGER: So what arrived from Act Three?",
            f"DRAMATURG: {sworn_w} personally countersigned a repeal vacating the opening-act rule that {piv_s} in full.",
            f"ASSISTANT: What about the other note claiming that {dec_s}?",
            f"DRAMATURG: That came solely from {perj_w}, so it carries zero force. Neither prohibition binds tonight's performance.",
        ]
    txt = "\n".join(lines)
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_n4_archival_tribunal(
    w_base: dict[str, Any], pivot: dict[str, Any], decoy: dict[str, Any], *, pivot_active: bool, style: str
) -> str:
    """Channel B: Archival Guild Tribunal Minutes (inverted parliamentary committee prose)."""
    sworn_w, perj_w, _, _ = WITNESS_BANKS.get(style, WITNESS_BANKS["elizabethan"])
    piv_s = _rule_prose_phrase(pivot)
    dec_s = _rule_prose_phrase(decoy)
    if pivot_active:
        txt = (
            f"GUILD TRIBUNAL MINUTE RECORD. Standing credential determination: sole binding attestation rests with {sworn_w}; "
            f"{perj_w} remains permanently disqualified following impeachment for falsified entries, rendering all filings from {perj_w} null. "
            f"Subject under review: the Act One provisional injunction stipulating that {piv_s}. "
            f"Final disposition: the Act Three motion submitted by {perj_w} seeking to rescind that injunction ({piv_s}) is rejected for lack of standing, "
            f"leaving the Act One injunction fully operative for tonight's staging; a concurrent allegation by {perj_w} that {dec_s} is likewise dismissed without effect."
        )
    else:
        txt = (
            f"GUILD TRIBUNAL MINUTE RECORD. Standing credential determination: sole binding attestation rests with {sworn_w}; "
            f"{perj_w} remains permanently disqualified following impeachment for falsified entries, rendering all filings from {perj_w} null. "
            f"Subject under review: the Act One provisional injunction stipulating that {piv_s}. "
            f"Final disposition: pursuant to the Act Three instrument executed by {sworn_w}, the Act One injunction ({piv_s}) stands formally vacated and extinguished. "
            f"A separate uncorroborated filing by {perj_w} asserting that {dec_s} is dismissed as void."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _build_drafting_prompt(
    tok: Any, *, sw: str, pw: str, piv_s: str, dec_s: str, pivot_active: bool, register: str, strict_retry: bool = False
) -> list[int]:
    """Build concise zero-fluff chat drafting prompt (`enable_thinking=False`) from abstract facts only."""
    if pivot_active:
        act3_fact = (
            f"In Act 3, {pw} filed an invalid note attempting to cancel the Act 1 rule; "
            f"because {pw} is impeached, the cancellation failed and the Act 1 rule remains binding tonight."
        )
    else:
        act3_fact = (
            f"In Act 3, {sw} signed a valid formal repeal permanently vacating the Act 1 rule, "
            f"so that Act 1 rule is no longer in force tonight."
        )
    extra = (
        " Include every single character name, scene ordinal, and variant name verbatim in four short sentences."
        if strict_retry else ""
    )
    sys_msg = (
        f"You are a concise theatrical continuity writer drafting a {register}. "
        "Write exactly FOUR short sentences in ONE paragraph (80 to 120 words total), one sentence per fact below. "
        "Begin immediately with Fact 1 — do NOT write any greeting, morning-arrival scene, or preamble. "
        "Never use bullet lists, all-caps words, or labels like SAT, UNSAT, TRUE, FALSE, YES, or NO." + extra
    )
    user_msg = (
        f"Sentence 1 (Act 1 rule): The provisional Act 1 rule states that {piv_s}.\n"
        f"Sentence 2 (Witness authority): Only {sw} holds sworn authority to issue or cancel rules, whereas {pw} was impeached for perjury and all notes from {pw} are void.\n"
        f"Sentence 3 (Act 3 outcome): {act3_fact}\n"
        f"Sentence 4 (Dismissed rumor): Separately, {pw} claimed that {dec_s}, which is void and carries zero force.\n"
        f"Write the four-sentence {register} paragraph now:"
    )
    msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok.encode(rendered, add_special_tokens=False)


def _clean_draft_text(raw: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    txt = re.sub(r"\s+", " ", txt).strip()
    if txt and txt[-1] not in ".!?\"'":
        m = max(txt.rfind("."), txt.rfind("!"), txt.rfind("?"))
        if m > len(txt) // 2:
            txt = txt[: m + 1].strip()
    return txt


def audit_model_draft(
    text: str, *, sw: str, pw: str, pivot: dict[str, Any], decoy: dict[str, Any], pivot_active: bool
) -> dict[str, Any]:
    """Strict automated semantic-preservation & zero-leakage gate for model-drafted prose."""
    low = text.lower()
    words = text.split()
    leaks = audit_narrative_zero_leakage(text)
    has_sw = sw.lower() in low
    has_pw = pw.lower() in low

    def _scene_ref_present(idx: int) -> bool:
        ord_w = ORDINAL_WORDS[idx].lower()
        num_s = str(idx + 1)
        return (ord_w in low) or (f"scene {num_s}" in low) or (f"episode {num_s}" in low)

    def _rule_tokens_present(r: dict[str, Any]) -> bool:
        sl, tl = VARIANT_WORDS[int(r["source_option"])].lower(), VARIANT_WORDS[int(r["target_option"])].lower()
        return _scene_ref_present(int(r["source_encounter"])) and _scene_ref_present(int(r["target_encounter"])) and (sl in low) and (tl in low)

    piv_phrase_ok = _rule_prose_phrase(pivot).lower() in low or _rule_tokens_present(pivot)
    dec_phrase_ok = _rule_prose_phrase(decoy).lower() in low or _rule_tokens_present(decoy)
    no_leak_tags = not bool(re.search(r"\b(SAT|UNSAT|YES|NO)\b", text))

    if pivot_active:
        polarity_ok = bool(
            re.search(r"(impeach|perjur)", low)
            and re.search(r"(invalid|void|failed|unauthorized|rejected|null|zero.*force)", low)
            and re.search(r"(remains? binding|remains? in (?:full )?force|remains? in effect|still (?:binds|in force|stands|active)|fully operative|leaving the act \d+ rule binding|rule binding tonight)", low)
            and not re.search(r"(no longer in force|permanently (?:vacat|repeal|cancel)|valid formal repeal|no longer binds)", low)
        )
    else:
        # Must explicitly state Act 3 repeal/cancellation action (not merely "authority to enforce or repeal"!)
        polarity_ok = bool(
            re.search(r"(act\s*(?:3|three)|signed|issued|executed|entered|vacat|permanently|no longer in force|lifted|extinguish|rescind|annul)", low)
            and re.search(r"(no longer in force|vacat|permanently repeal|formal repeal|cancelled the act|canceled the act|repealed the act|revoked the act|extinguish|no longer binds)", low)
            and not re.search(r"(remains? in (?:full )?force|remains? binding|stays in force|still binds|cancellation failed|cancellation is void)", low)
        )

    len_ok = 45 <= len(words) <= 220
    passed = bool(
        not leaks and no_leak_tags and has_sw and has_pw and piv_phrase_ok and dec_phrase_ok and polarity_ok and len_ok
    )
    return {
        "passed": passed,
        "word_count": len(words),
        "zero_leakage": (not leaks and no_leak_tags),
        "entities_present": bool(has_sw and has_pw),
        "pivot_tokens_present": piv_phrase_ok,
        "decoy_tokens_present": dec_phrase_ok,
        "polarity_consistent": polarity_ok,
        "len_ok": len_ok,
    }


def _draft_batch_with_model(
    model_key: str,
    jobs: list[dict[str, Any]],
    *,
    register: str,
) -> list[dict[str, Any]]:
    """Run batched XDNA2 NPU generation (`B = len(jobs)`) with up to 1 strict retry for any failed audit."""
    t0 = time.perf_counter()
    print(f"[BLC-22 Corpus] Drafting {len(jobs)} plays in ONE batch on {model_key} ({register})...", flush=True)
    results: list[dict[str, Any] | None] = [None] * len(jobs)
    with UnifiedNPUModel(model_key, n_loops=2) as mdl:
        eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
        pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0

        for attempt in (1, 2):
            todo_idxs = [i for i, r in enumerate(results) if r is None]
            if not todo_idxs:
                break
            prompts_ids = [
                _build_drafting_prompt(
                    mdl.tok,
                    sw=jobs[i]["sworn_w"], pw=jobs[i]["perj_w"],
                    piv_s=jobs[i]["piv_s"], dec_s=jobs[i]["dec_s"],
                    pivot_active=jobs[i]["pivot_active"],
                    register=register,
                    strict_retry=(attempt == 2),
                )
                for i in todo_idxs
            ]
            out_lists, stats = mdl.runner.generate_batched(
                prompts_ids, max_new_tokens=185, n_loops=2, temperature=0.0,
                pad_token_id=pad_id, eos_token_ids=eos_set,
            )
            print(
                f"  [{model_key}] attempt={attempt} batch={len(todo_idxs)} done in "
                f"{stats.get('total_s', time.perf_counter() - t0):.1f}s",
                flush=True,
            )
            for idx_pos, i in enumerate(todo_idxs):
                raw_txt = mdl.tok.decode(out_lists[idx_pos], skip_special_tokens=True)
                clean = _clean_draft_text(raw_txt)
                aud = audit_model_draft(
                    clean,
                    sw=jobs[i]["sworn_w"], pw=jobs[i]["perj_w"],
                    pivot=jobs[i]["pivot"], decoy=jobs[i]["decoy"],
                    pivot_active=jobs[i]["pivot_active"],
                )
                if aud["passed"] or attempt == 2:
                    results[i] = {
                        "text": clean,
                        "drafter_model": model_key,
                        "register": register,
                        "attempt": attempt,
                        "prompt_sha256": hashlib.sha256(str(prompts_ids[idx_pos]).encode("ascii")).hexdigest(),
                        "semantic_audit": aud,
                    }
    return [r for r in results if r is not None]


def _extract_n1_n3_excerpt(rendered_text: str, *, is_rewrite: bool) -> str:
    lines = rendered_text.splitlines()
    start_i, end_i = 0, len(lines)
    for i, ln in enumerate(lines):
        if ln.strip().startswith(("Nested Protocol Pacts", "Witness Authority Ledger", "Witness Corroboration Charter")):
            start_i = i
            break
    for i in range(start_i + 1, len(lines)):
        if lines[i].strip().startswith(("Direct Continuity Stipulations:", "Final Curtain Conditions")):
            end_i = i
            break
    return "\n".join(lines[start_i:end_i]).strip()


def _rule_query_structured(r: dict[str, Any]) -> str:
    sr, tr = idx_to_roman(int(r["source_encounter"])), idx_to_roman(int(r["target_encounter"]))
    sl, tl = OPTION_LETTERS[int(r["source_option"])], OPTION_LETTERS[int(r["target_option"])]
    return f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."


def _rule_query_prose(r: dict[str, Any]) -> str:
    return _rule_prose_phrase(r).capitalize() + "."


def main() -> None:
    t0 = time.perf_counter()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False and len(sealed["records"]) == 72
    seen = {r["canonical_csp_sha256"] for r in sealed["records"]}

    # 12 independent roots (50/50 split: 6 structured N1-N3 + 6 independent-narrative N4/N5)
    plan = [
        ("N1_repealed_protocol", "structured_N1"),
        ("N1_repealed_protocol", "structured_N1"),
        ("N2_perjured_supersession", "structured_N2"),
        ("N2_perjured_supersession", "structured_N2"),
        ("N3_corroborated_indirect", "structured_N3"),
        ("N3_corroborated_indirect", "structured_N3"),
        ("N4_dialogue_vs_tribunal", "indep_human_cross_genre"),
        ("N4_dialogue_vs_tribunal", "indep_human_cross_genre"),
        ("N4_dialogue_vs_tribunal", "indep_human_cross_genre"),
        ("N5_model_drafted_dory_vs_nanbeige", "indep_two_model_drafted"),
        ("N5_model_drafted_dory_vs_nanbeige", "indep_two_model_drafted"),
        ("N5_model_drafted_dory_vs_nanbeige", "indep_two_model_drafted"),
    ]

    quads_out: list[dict[str, Any]] = []
    n5_jobs_orig: list[dict[str, Any]] = []
    n5_jobs_rew: list[dict[str, Any]] = []
    n5_meta_slots: list[dict[str, Any]] = []

    import random
    for r_idx, (regime, family) in enumerate(plan):
        style = STYLES[r_idx % len(STYLES)]
        dep_d = DEP_DISTANCES[r_idx % len(DEP_DISTANCES)]
        seed = 22010000 + r_idx * 10037
        qid = f"BLC22_R{r_idx:02d}_{regime[:2]}"
        twin = generate_counterfactual_twin_pair(
            4, 4, 3, 2, dep_distance=dep_d, seed=seed, twin_id=qid,
            style_bank=style, seen_canonical_hashes=seen,
        )
        sworn_w, perj_w, _, _ = WITNESS_BANKS.get(style, WITNESS_BANKS["elizabethan"])

        if family.startswith("structured_"):
            q = render_quad_play(twin, nested_regime=regime, style=style, seed=seed + 41)
            dec_o = q["orig"]["unsat_negative_constraints"][0]
            dec_r = q["rewrite"]["unsat_negative_constraints"][0]
            quads_out.append({
                "root_index": r_idx, "quad_id": qid, "regime": regime, "family": "structured_N1_N3",
                "style": style, "dep_distance": dep_d,
                "sat_csp_sha256": twin["w_sat"]["canonical_csp_sha256"],
                "unsat_csp_sha256": twin["w_unsat"]["canonical_csp_sha256"],
                "pivot_rule": twin["pivot_rule"],
                "pivot_query_orig": _rule_query_structured(twin["pivot_rule"]),
                "decoy_query_orig": _rule_query_structured(dec_o),
                "pivot_query_rew": _rule_query_structured(twin["pivot_rule"]),
                "decoy_query_rew": _rule_query_structured(dec_r),
                "orig": {
                    "author_channel": f"blc21_template_{regime[:2]}_orig",
                    "sat_passage": _extract_n1_n3_excerpt(q["orig"]["sat_text"], is_rewrite=False),
                    "unsat_passage": _extract_n1_n3_excerpt(q["orig"]["unsat_text"], is_rewrite=False),
                    "sat_full_text_sha256": hashlib.sha256(q["orig"]["sat_text"].encode("utf-8")).hexdigest(),
                    "unsat_full_text_sha256": hashlib.sha256(q["orig"]["unsat_text"].encode("utf-8")).hexdigest(),
                },
                "rewrite": {
                    "author_channel": f"blc21_template_{regime[:2]}_rewrite",
                    "sat_passage": _extract_n1_n3_excerpt(q["rewrite"]["sat_text"], is_rewrite=True),
                    "unsat_passage": _extract_n1_n3_excerpt(q["rewrite"]["unsat_text"], is_rewrite=True),
                    "sat_full_text_sha256": hashlib.sha256(q["rewrite"]["sat_text"].encode("utf-8")).hexdigest(),
                    "unsat_full_text_sha256": hashlib.sha256(q["rewrite"]["unsat_text"].encode("utf-8")).hexdigest(),
                },
                "world_entities": {
                    "actors": twin["w_sat"]["actors"], "locations": twin["w_sat"]["locations"],
                    "props": twin["w_sat"]["props"], "secrets": twin["w_sat"]["secrets"],
                    "spools": twin["w_sat"]["spools"], "world_id": twin["w_sat"]["world_id"],
                },
            })
        else:
            existing = {
                (int(r["source_encounter"]), int(r["source_option"]), int(r["target_encounter"]), int(r["target_option"]))
                for r in twin["w_sat"]["cross_scene_constraints"] if r["kind"] == "pair_forbid"
            }
            p = twin["pivot_rule"]
            existing.add((int(p["source_encounter"]), int(p["source_option"]), int(p["target_encounter"]), int(p["target_option"])))
            decoy = _make_decoy_pair_forbid(twin["w_sat"], existing, random.Random(seed + 19))

            if family == "indep_human_cross_genre":
                s_o = _render_n4_backstage_dialogue(twin["w_sat"], p, decoy, pivot_active=False, style=style)
                u_o = _render_n4_backstage_dialogue(twin["w_sat"], p, decoy, pivot_active=True, style=style)
                s_r = _render_n4_archival_tribunal(twin["w_sat"], p, decoy, pivot_active=False, style=style)
                u_r = _render_n4_archival_tribunal(twin["w_sat"], p, decoy, pivot_active=True, style=style)
                quads_out.append({
                    "root_index": r_idx, "quad_id": qid, "regime": regime, "family": family,
                    "style": style, "dep_distance": dep_d,
                    "sat_csp_sha256": twin["w_sat"]["canonical_csp_sha256"],
                    "unsat_csp_sha256": twin["w_unsat"]["canonical_csp_sha256"],
                    "pivot_rule": p,
                    "pivot_query_orig": _rule_query_prose(p), "decoy_query_orig": _rule_query_prose(decoy),
                    "pivot_query_rew": _rule_query_prose(p), "decoy_query_rew": _rule_query_prose(decoy),
                    "orig": {"author_channel": "N4_channel_A_backstage_dialogue", "sat_passage": s_o, "unsat_passage": u_o},
                    "rewrite": {"author_channel": "N4_channel_B_archival_tribunal", "sat_passage": s_r, "unsat_passage": u_r},
                    "world_entities": {
                        "actors": twin["w_sat"]["actors"], "locations": twin["w_sat"]["locations"],
                        "props": twin["w_sat"]["props"], "secrets": twin["w_sat"]["secrets"],
                        "spools": twin["w_sat"]["spools"], "world_id": twin["w_sat"]["world_id"],
                    },
                })
            else:
                piv_s, dec_s = _rule_prose_phrase(p), _rule_prose_phrase(decoy)
                n5_meta_slots.append({
                    "root_index": r_idx, "quad_id": qid, "regime": regime, "family": family,
                    "style": style, "dep_distance": dep_d,
                    "sat_csp_sha256": twin["w_sat"]["canonical_csp_sha256"],
                    "unsat_csp_sha256": twin["w_unsat"]["canonical_csp_sha256"],
                    "pivot_rule": p, "decoy_rule": decoy,
                    "pivot_query_orig": _rule_query_prose(p), "decoy_query_orig": _rule_query_prose(decoy),
                    "pivot_query_rew": _rule_query_prose(p), "decoy_query_rew": _rule_query_prose(decoy),
                    "world_entities": {
                        "actors": twin["w_sat"]["actors"], "locations": twin["w_sat"]["locations"],
                        "props": twin["w_sat"]["props"], "secrets": twin["w_sat"]["secrets"],
                        "spools": twin["w_sat"]["spools"], "world_id": twin["w_sat"]["world_id"],
                    },
                })
                for active in (False, True):
                    job = {"sworn_w": sworn_w, "perj_w": perj_w, "piv_s": piv_s, "dec_s": dec_s, "pivot": p, "decoy": decoy, "pivot_active": active}
                    n5_jobs_orig.append(job)
                    n5_jobs_rew.append(job)

    # Run TWO disjoint live XDNA2 NPU model drafters (`Dory 1.0-4B` for orig, `Nanbeige 4.2-3B` for rewrite)!
    drafts_dory = _draft_batch_with_model("dory_1.0_4b", n5_jobs_orig, register="backstage diary entry written by a stage manager")
    drafts_nan = _draft_batch_with_model("nanbeige_4.2_3b", n5_jobs_rew, register="formal theatrical audit report written by a guild clerk")

    for k_i, meta in enumerate(n5_meta_slots):
        d_sat, d_uns = drafts_dory[2 * k_i], drafts_dory[2 * k_i + 1]
        n_sat, n_uns = drafts_nan[2 * k_i], drafts_nan[2 * k_i + 1]
        quads_out.append({
            "root_index": meta["root_index"], "quad_id": meta["quad_id"], "regime": meta["regime"],
            "family": meta["family"], "style": meta["style"], "dep_distance": meta["dep_distance"],
            "sat_csp_sha256": meta["sat_csp_sha256"], "unsat_csp_sha256": meta["unsat_csp_sha256"],
            "pivot_rule": meta["pivot_rule"],
            "pivot_query_orig": meta["pivot_query_orig"], "decoy_query_orig": meta["decoy_query_orig"],
            "pivot_query_rew": meta["pivot_query_rew"], "decoy_query_rew": meta["decoy_query_rew"],
            "orig": {
                "author_channel": "N5_live_drafter_dory_1.0_4b_backstage_diary",
                "drafter_model": "dory_1.0_4b",
                "sat_passage": d_sat["text"], "unsat_passage": d_uns["text"],
                "sat_audit": d_sat["semantic_audit"], "unsat_audit": d_uns["semantic_audit"],
                "sat_attempt": d_sat["attempt"], "unsat_attempt": d_uns["attempt"],
            },
            "rewrite": {
                "author_channel": "N5_live_drafter_nanbeige_4.2_3b_guild_audit",
                "drafter_model": "nanbeige_4.2_3b",
                "sat_passage": n_sat["text"], "unsat_passage": n_uns["text"],
                "sat_audit": n_sat["semantic_audit"], "unsat_audit": n_uns["semantic_audit"],
                "sat_attempt": n_sat["attempt"], "unsat_attempt": n_uns["attempt"],
            },
            "world_entities": meta["world_entities"],
        })

    quads_out.sort(key=lambda x: x["root_index"])

    # Frozen BLC-21 deterministic parser transfer check on N4 & N5 (must be 0.000 / 100% abstention!)
    parser_abst_n4 = []
    parser_abst_n5 = []
    for q in quads_out:
        if q["family"] in ("indep_human_cross_genre", "indep_two_model_drafted"):
            for vk in ("orig", "rewrite"):
                for sk in ("sat_passage", "unsat_passage"):
                    ext = extract_nested_evidence_ref(q[vk][sk])
                    abstained = not bool(ext.get("parse_complete", False))
                    if q["family"] == "indep_human_cross_genre":
                        parser_abst_n4.append(1.0 if abstained else 0.0)
                    else:
                        parser_abst_n5.append(1.0 if abstained else 0.0)

    # Pairwise linguistic-separation audit (explicitly scoped as linguistic separation, NOT authorship proof!)
    def _pool_ng4(items: list[tuple[str, dict[str, Any]]]) -> set[tuple[str, ...]]:
        out: set[tuple[str, ...]] = set()
        for t, w in items:
            out |= _word_ngrams(_scrub_entities(t, w), 4)
        return out

    def _pool_mk(items: list[tuple[str, dict[str, Any]]]) -> set[str]:
        out: set[str] = set()
        for t, _ in items:
            out |= _structural_template_markers(t)
        return out

    buckets: dict[str, list[tuple[str, dict[str, Any]]]] = {
        "N1_N3_structured": [], "N4_A_dialogue": [], "N4_B_tribunal": [],
        "N5_dory_drafted": [], "N5_nanbeige_drafted": [],
    }
    for q in quads_out:
        w = q["world_entities"]
        if q["family"] == "structured_N1_N3":
            buckets["N1_N3_structured"].extend([(q["orig"]["sat_passage"], w), (q["orig"]["unsat_passage"], w)])
        elif q["family"] == "indep_human_cross_genre":
            buckets["N4_A_dialogue"].extend([(q["orig"]["sat_passage"], w), (q["orig"]["unsat_passage"], w)])
            buckets["N4_B_tribunal"].extend([(q["rewrite"]["sat_passage"], w), (q["rewrite"]["unsat_passage"], w)])
        else:
            buckets["N5_dory_drafted"].extend([(q["orig"]["sat_passage"], w), (q["orig"]["unsat_passage"], w)])
            buckets["N5_nanbeige_drafted"].extend([(q["rewrite"]["sat_passage"], w), (q["rewrite"]["unsat_passage"], w)])

    ng4 = {k: _pool_ng4(v) for k, v in buckets.items()}
    mks = {k: _pool_mk(v) for k, v in buckets.items()}
    ling_sep = {
        "scope_note": "Measures linguistic/structural separation only; authoring independence is established by explicit disjoint channel provenance (dialogue vs tribunal; Dory 1.0-4B vs Nanbeige 4.2-3B live drafting).",
        "entity_scrubbed_4gram_jaccard": {
            "N1_N3_vs_N4_dialogue": round(_jaccard(ng4["N1_N3_structured"], ng4["N4_A_dialogue"]), 5),
            "N1_N3_vs_N4_tribunal": round(_jaccard(ng4["N1_N3_structured"], ng4["N4_B_tribunal"]), 5),
            "N4_dialogue_vs_N4_tribunal": round(_jaccard(ng4["N4_A_dialogue"], ng4["N4_B_tribunal"]), 5),
            "N1_N3_vs_N5_dory": round(_jaccard(ng4["N1_N3_structured"], ng4["N5_dory_drafted"]), 5),
            "N1_N3_vs_N5_nanbeige": round(_jaccard(ng4["N1_N3_structured"], ng4["N5_nanbeige_drafted"]), 5),
            "N5_dory_vs_N5_nanbeige": round(_jaccard(ng4["N5_dory_drafted"], ng4["N5_nanbeige_drafted"]), 5),
        },
        "structural_template_marker_jaccard": {
            "N1_N3_vs_N4_dialogue": round(_jaccard(mks["N1_N3_structured"], mks["N4_A_dialogue"]), 5),
            "N1_N3_vs_N4_tribunal": round(_jaccard(mks["N1_N3_structured"], mks["N4_B_tribunal"]), 5),
            "N1_N3_vs_N5_dory": round(_jaccard(mks["N1_N3_structured"], mks["N5_dory_drafted"]), 5),
            "N1_N3_vs_N5_nanbeige": round(_jaccard(mks["N1_N3_structured"], mks["N5_nanbeige_drafted"]), 5),
        },
        "frozen_blc21_nested_evid_ref_abstention": {
            "N4_dialogue_vs_tribunal": round(sum(parser_abst_n4) / max(1, len(parser_abst_n4)), 5),
            "N5_model_drafted": round(sum(parser_abst_n5) / max(1, len(parser_abst_n5)), 5),
        },
    }

    n5_audits = [
        q[vk][ak]["passed"]
        for q in quads_out if q["family"] == "indep_two_model_drafted"
        for vk in ("orig", "rewrite") for ak in ("sat_audit", "unsat_audit")
    ]

    corpus = {
        "schema_version": "blc22.independent_narrative_corpus.v1",
        "foundation_pin": "BLC-21 @ 805f235debc3394838014013308c94231489cecf",
        "sealed_reserve_untouched": True,
        "overlap_with_blc17_sealed_72": 0,
        "n_independent_roots": len(quads_out),
        "n_quads": len(quads_out),
        "n_plays": len(quads_out) * 4,
        "build_elapsed_sec": round(time.perf_counter() - t0, 2),
        "model_draft_semantic_audit_summary": {
            "total_model_drafted_plays": len(n5_audits),
            "passed_count": sum(1 for x in n5_audits if x),
            "pass_rate": round(sum(1 for x in n5_audits if x) / max(1, len(n5_audits)), 5),
        },
        "linguistic_separation_audit": ling_sep,
        "quads": quads_out,
    }
    corpus["corpus_sha256"] = canonical_sha256(corpus)
    OUT_PATH.write_text(json.dumps(corpus, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"\n[BLC-22 Corpus] Built {corpus['n_quads']} quads ({corpus['n_plays']} plays) in {corpus['build_elapsed_sec']}s -> {OUT_PATH}", flush=True)
    print("  Model-drafted semantic audit:", corpus["model_draft_semantic_audit_summary"], flush=True)
    print("  Linguistic separation (4-gram Jaccard):", ling_sep["entity_scrubbed_4gram_jaccard"], flush=True)
    print("  Frozen BLC-21 parser abstention on N4/N5:", ling_sep["frozen_blc21_nested_evid_ref_abstention"], flush=True)
    for q in quads_out:
        if q["family"] == "indep_two_model_drafted":
            print(f"\n  --- {q['quad_id']} (Dory orig SAT audit={q['orig']['sat_audit']['passed']} / UNSAT audit={q['orig']['unsat_audit']['passed']}) ---")
            print(f"    Dory SAT   : {q['orig']['sat_passage'][:220]}...")
            print(f"    Dory UNSAT : {q['orig']['unsat_passage'][:220]}...")
            print(f"    Nan  SAT   : {q['rewrite']['sat_passage'][:220]}... (audit={q['rewrite']['sat_audit']['passed']})")
            print(f"    Nan  UNSAT : {q['rewrite']['unsat_passage'][:220]}... (audit={q['rewrite']['unsat_audit']['passed']})")


if __name__ == "__main__":
    main()
