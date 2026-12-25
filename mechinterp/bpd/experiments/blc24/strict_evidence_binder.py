#!/usr/bin/env python3
"""BLC-24 Strict Evidence-Binding (`B24`) & Independent Semantic Validation v2.

Directly addresses the exact two failure modes isolated in `BLC-23` forensics:
  1. Stage A Verbatim-Copy Drift (3/4 BLC-23 failures: 1-char clause-start capitalization
     and 2-char parenthesis-wrapper deletions) -> eliminated by construction via
     **Deterministic Indexed Sentence-ID Strict Binding (`[S1]..[Sk]`)** mapping cited
     `evidence_sentence_ids` to unmodified passage substrings `(span_start, span_end, sha256)`.
  2. Stage B Two-Hop Alias-Swap Self-Contradiction (1/4 BLC-23 failures: citing Act-3
     disposition verbatim while binding decoy alias) -> eliminated via **Multi-Span
     Two-Hop Binding** (requiring BOTH the alias-mapping sentence ID AND the Act-3
     disposition sentence ID + `target_alias_or_actor`) + **Independent Semantic Validator v2**
     + **Zero-Oracle Deployable Proof-Carrying Gate (`W4_strict_proof_gate`)**.

CRITICAL GOVERNANCE SEPARATION:
  - `verify_deployable_proof(passage, pivot_query, ...)` is strictly deployable: its
    signature accepts ZERO oracle labels (`expect_binding`) and ZERO hidden `semantic_meta`.
    It operates purely on `(passage, pivot_query, model_output)` to enforce `MECHANISM-03`
    proof-carrying abstention (`W4_strict_proof_gate`).
  - `audit_strict_stage_a_and_b(...)` grades Stage A & Stage B for evaluation reporting,
    combining independent blind entailment of cited spans with ground-truth comparison.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_oracle import (
    verify_assignment_independent as verify_assignment_independently,
)
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    resolve_blc_bounded_on_extracted,
    resolve_blc_hard_on_extracted,
    resolve_eq_cost_refinement_on_extracted,
    resolve_exact_on_extracted,
)
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import ORDINAL_WORDS, VARIANT_WORDS

ORDINAL_TO_NUM: dict[str, int] = {w.lower(): i + 1 for i, w in enumerate(ORDINAL_WORDS)}
VARIANT_SET: set[str] = {v.lower() for v in VARIANT_WORDS}

PROMPT_ECHO_MARKERS = (
    "rules repealed by a sworn authority",
    "you are a strict theatrical",
    "you are a forensic continuity",
    "return only the json",
    "binding: false",
    "evidence_sentence_ids",
)

SENT_ID_RE = re.compile(r"^\[?\s*[Ss]([1-9]\d*)\s*\]?$")


# ---------------------------------------------------------------------------
# 0. Canonical Frozen Prompt Builders (Locked by SHA-256 in Preregistration)
# ---------------------------------------------------------------------------


def build_w3_incumbent_messages(passage: str, pivot_query: str) -> list[dict[str, str]]:
    """Exact BLC-23 W3_grounded_decomposed prompt contract (verbatim copy baseline)."""
    return [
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
                f"Passage:\n{passage}\n\n"
                f"Target prohibition to evaluate: {pivot_query}\n"
                "Governing rules:\n"
                "1. Identify ONLY the clause/alias/order for the Target prohibition above (do NOT confuse it with any separate decoy restriction).\n"
                "2. A prohibition repealed/vacated by the sworn authority, lacking both required wardens' signatures, or whose cue alias was countermanded/revoked is NOT binding (binding: false).\n"
                "3. An invalid repeal attempt by an impeached/discredited witness leaves the prohibition binding (binding: true); dual concurrence by BOTH authorized wardens or reaffirmation of the cue alias leaves it binding (binding: true).\n"
                "4. Copy the single operative outcome sentence verbatim without '...' before setting binding.\n"
                "Return ONLY the JSON object:"
            ),
        },
    ]


def build_w4_strict_bound_messages(passage: str, pivot_query: str) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """BLC-24 W4_strict_bound prompt contract (indexed sentence-ID strict binding + two-hop alias linkage)."""
    indexed_txt, sentence_table = format_indexed_passage(passage)
    msgs = [
        {
            "role": "system",
            "content": (
                "You are a forensic continuity auditor using strict indexed evidence binding. "
                "Every passage sentence is numbered [S1], [S2], ..., [Sk]. "
                "Output ONLY a single JSON object with these four keys in order:\n"
                '{"mechanism": "authority_repeal" or "dual_warden_corroboration" or "indirect_alias_countermand", '
                '"evidence_sentence_ids": ["S..."], '
                '"target_alias_or_actor": "<exact cue alias or governing authority/censors for the Target prohibition ONLY — never a decoy>", '
                '"binding": true or false}'
            ),
        },
        {
            "role": "user",
            "content": (
                f"Indexed Passage:\n{indexed_txt}\n\n"
                f"Target prohibition to evaluate: {pivot_query}\n"
                "Strict Evidence-Binding Rules:\n"
                "1. Match ONLY the Target prohibition's exact scenes and variants above; ignore any separate decoy restriction or decoy alias.\n"
                "2. Put ONLY the minimal operative sentence ID(s) in \"evidence_sentence_ids\" (1 to 2 IDs; NEVER cite all sentences, header-only, or decoy-only sentences):\n"
                "   - For authority_repeal or dual_warden_corroboration: cite the final ruling / concurrence-tally sentence ID for the Target prohibition.\n"
                "   - For indirect_alias_countermand (named cue alias): cite BOTH the sentence ID mapping the Target prohibition to its cue alias AND the Act Three ruling sentence ID stating whether THAT exact cue alias is active or cancelled/rescinded.\n"
                "3. Set \"target_alias_or_actor\" to the exact cue alias (for indirect_alias_countermand) or governing authority/censors for the Target prohibition.\n"
                "4. Set \"binding\": false if repealed/discharged by the authorized official, lacking both censors' signatures, or if the Target prohibition's cue alias was cancelled/rescinded/deactivated; set \"binding\": true if an unauthorized/censured/suspended witness's attempt was rejected, if BOTH censors endorsed it, or if the Target prohibition's cue alias was upheld/affirmed active.\n"
                "Return ONLY the JSON object:"
            ),
        },
    ]
    return msgs, sentence_table


def get_prompt_template_sha256s() -> dict[str, str]:
    """Deterministic SHA-256 fingerprints of both frozen workflow prompt templates."""
    w3_m = build_w3_incumbent_messages("<PASSAGE>", "<TARGET_PROHIBITION>")
    w4_m, _ = build_w4_strict_bound_messages("Sentence one. Sentence two.", "<TARGET_PROHIBITION>")
    return {
        "W3_incumbent_blc23_template_sha256": hashlib.sha256(json.dumps(w3_m, sort_keys=True).encode("utf-8")).hexdigest(),
        "W4_strict_bound_template_sha256": hashlib.sha256(json.dumps(w4_m, sort_keys=True).encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# 1. Deterministic Passage Sentence Indexing & Strict Span Binding
# ---------------------------------------------------------------------------


def index_passage_sentences(passage: str) -> list[dict[str, Any]]:
    """Deterministically segment `passage` into indexed sentences `[S1]..[Sk]` with exact byte offsets & SHA-256."""
    units: list[dict[str, Any]] = []
    pos = 0
    for m in re.finditer(r"[^.!?]+[.!?]", passage):
        raw_s0, raw_s1 = m.span()
        raw = passage[raw_s0:raw_s1]
        txt = raw.strip()
        if not txt:
            pos = raw_s1
            continue
        lead = raw.find(txt)
        s0 = raw_s0 + lead
        s1 = s0 + len(txt)
        assert passage[s0:s1] == txt
        idx = len(units) + 1
        units.append({
            "id": f"S{idx}",
            "index": idx,
            "span_start": s0,
            "span_end": s1,
            "text": txt,
            "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        })
        pos = raw_s1
    if pos < len(passage) and passage[pos:].strip():
        txt = passage[pos:].strip()
        s0 = passage.find(txt, pos)
        s1 = s0 + len(txt)
        assert passage[s0:s1] == txt
        idx = len(units) + 1
        units.append({
            "id": f"S{idx}",
            "index": idx,
            "span_start": s0,
            "span_end": s1,
            "text": txt,
            "sha256": hashlib.sha256(txt.encode("utf-8")).hexdigest(),
        })
    return units


def format_indexed_passage(passage: str) -> tuple[str, list[dict[str, Any]]]:
    """Return `(formatted_indexed_text, sentence_table)` where each sentence is prefixed `[S1] ...`."""
    units = index_passage_sentences(passage)
    lines = [f"[{u['id']}] {u['text']}" for u in units]
    return "\n".join(lines), units


def bind_sentence_ids_strict(
    passage: str,
    raw_ids: Any,
    *,
    max_allowed_ids: int = 3,
) -> dict[str, Any]:
    """Stage A (B24 Strict Binding): Deterministically bind cited IDs to unmodified passage substrings.

    Anti-fabrication & anti-gaming checks:
      - Rejects non-list / empty `evidence_sentence_ids`.
      - Rejects any malformed, duplicate-only, or out-of-range sentence ID (`< 1` or `> k`).
      - Rejects full-passage stuffing (`len(unique_ids) >= k` or `len(unique_ids) > max_allowed_ids`).
      - Verifies every bound slice equals `passage[span_start:span_end]` byte-for-byte with SHA-256 receipt.
    """
    units = index_passage_sentences(passage)
    n_sents = len(units)
    if not isinstance(raw_ids, list) or len(raw_ids) == 0:
        return {
            "binding_ok": False,
            "reason": "empty_or_nonlist_sentence_ids",
            "bound_ids": [],
            "bound_spans": [],
            "combined_text": "",
            "combined_sha256": None,
            "n_passage_sentences": n_sents,
        }

    by_id = {u["id"]: u for u in units}
    seen_order: list[str] = []
    for item in raw_ids:
        if not isinstance(item, str):
            return {
                "binding_ok": False,
                "reason": "non_string_sentence_id",
                "bound_ids": [],
                "bound_spans": [],
                "combined_text": "",
                "combined_sha256": None,
                "n_passage_sentences": n_sents,
            }
        m = SENT_ID_RE.match(item.strip())
        if not m:
            return {
                "binding_ok": False,
                "reason": f"malformed_sentence_id:{item.strip()[:24]}",
                "bound_ids": [],
                "bound_spans": [],
                "combined_text": "",
                "combined_sha256": None,
                "n_passage_sentences": n_sents,
            }
        cid = f"S{int(m.group(1))}"
        if cid not in by_id:
            return {
                "binding_ok": False,
                "reason": f"out_of_range_sentence_id:{cid}_max_S{n_sents}",
                "bound_ids": [],
                "bound_spans": [],
                "combined_text": "",
                "combined_sha256": None,
                "n_passage_sentences": n_sents,
            }
        if cid not in seen_order:
            seen_order.append(cid)

    if len(seen_order) >= n_sents:
        return {
            "binding_ok": False,
            "reason": "full_passage_stuffing_rejected",
            "bound_ids": seen_order,
            "bound_spans": [],
            "combined_text": "",
            "combined_sha256": None,
            "n_passage_sentences": n_sents,
        }
    if len(seen_order) > max_allowed_ids:
        return {
            "binding_ok": False,
            "reason": f"too_many_sentence_ids:{len(seen_order)}_gt_{max_allowed_ids}",
            "bound_ids": seen_order,
            "bound_spans": [],
            "combined_text": "",
            "combined_sha256": None,
            "n_passage_sentences": n_sents,
        }

    bound_spans: list[dict[str, Any]] = []
    for cid in seen_order:
        u = by_id[cid]
        assert passage[u["span_start"] : u["span_end"]] == u["text"]
        bound_spans.append({
            "id": cid,
            "span_start": u["span_start"],
            "span_end": u["span_end"],
            "sha256": u["sha256"],
            "text": u["text"],
        })
    combined = " ".join(sp["text"] for sp in bound_spans)
    return {
        "binding_ok": True,
        "reason": "strict_indexed_span_bound",
        "bound_ids": seen_order,
        "bound_spans": bound_spans,
        "combined_text": combined,
        "combined_sha256": hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        "n_passage_sentences": n_sents,
    }


def locate_verbatim_span_w3(passage: str, quote: str) -> dict[str, Any]:
    """Stage A (W3 Incumbent exact BLC-23 contract): Byte-for-byte verbatim substring match."""
    q = (quote or "").strip()
    if len(q) < 18:
        return {"verbatim_ok": False, "reason": "quote_too_short_or_empty", "span": None, "quote_sha256": None}
    q_low = q.lower()
    if any(m in q_low for m in PROMPT_ECHO_MARKERS):
        return {"verbatim_ok": False, "reason": "prompt_echo_not_passage", "span": None, "quote_sha256": None}
    if "..." in q and q not in passage:
        return {"verbatim_ok": False, "reason": "ellipsis_splice_not_verbatim", "span": None, "quote_sha256": None}
    idx = passage.find(q)
    if idx < 0:
        return {"verbatim_ok": False, "reason": "not_verbatim_substring", "span": None, "quote_sha256": None}
    end = idx + len(q)
    assert passage[idx:end] == q
    return {
        "verbatim_ok": True,
        "reason": "exact_verbatim_match",
        "span": [idx, end],
        "quote_sha256": hashlib.sha256(q.encode("utf-8")).hexdigest(),
    }


# ---------------------------------------------------------------------------
# 2. Query & Rule Pair Parsing (Pure Input Parsing — ZERO Oracle Metadata!)
# ---------------------------------------------------------------------------


def parse_prohibition_tuple(text: str) -> tuple[str, int, str, int] | None:
    """Extract canonical `(src_variant, src_scene_1based, tgt_variant, tgt_scene_1based)` from prose or query."""
    low = text.lower()
    # Pattern A: ordinal phrasing ("playing/staging/choosing <var> in/during the <ord> scene/tableau ... <var> in/during the <ord> scene/tableau")
    ord_pat = r"\b(alpha|beta|gamma|delta|epsilon)\b[^.;:()]{0,24}\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b"
    ord_hits = re.findall(ord_pat, low)
    if len(ord_hits) >= 2:
        sv, so = ord_hits[0]
        tv, to = ord_hits[1]
        return (sv, ORDINAL_TO_NUM[so], tv, ORDINAL_TO_NUM[to])

    # Pattern B: numbered phrasing ("assigning/choosing <var> to/for Scene <N> ... <var> to/for Scene <M>")
    num_pat = r"\b(alpha|beta|gamma|delta|epsilon)\b[^.;:()]{0,24}\bscene\s+(\d+)\b"
    num_hits = re.findall(num_pat, low)
    if len(num_hits) >= 2:
        sv, sn = num_hits[0]
        tv, tn = num_hits[1]
        return (sv, int(sn), tv, int(tn))
    return None


def extract_all_prohibition_tuples(text: str) -> set[tuple[str, int, str, int]]:
    """Extract all `(src_var, src_scene, tgt_var, tgt_scene)` rule pairs appearing anywhere in `text`."""
    found: set[tuple[str, int, str, int]] = set()
    # Split on sentence or major clause boundaries to avoid pairing source of rule 1 with target of rule 2
    for seg in re.split(r"[.;]|(?:\bwhereas\b|\bwhile\b|\bin contrast\b|\bby contrast\b|\bconversely\b|\blikewise\b|\bsimilarly\b)", text, flags=re.IGNORECASE):
        t = parse_prohibition_tuple(seg)
        if t is not None:
            found.add(t)
    t_full = parse_prohibition_tuple(text)
    if t_full is not None and not found:
        found.add(t_full)
    return found


def extract_alias_definitions_from_text(text: str) -> list[dict[str, Any]]:
    """Pure text extraction of `(alias_name, prohibition_tuple)` definitions from passage sentences (ZERO oracle info!)."""
    defs: list[dict[str, Any]] = []
    for u in index_passage_sentences(text):
        st = u["text"]
        # Matches "Named cue entry (<Alias>): ..." or "Cue Specification (<Alias>): ..."
        m = re.search(r"(?:Named cue entry|Cue Specification)\s*\(([^()]+)\)\s*:", st)
        if m:
            alias = m.group(1).strip()
            pt = parse_prohibition_tuple(st)
            if pt is not None:
                defs.append({"sentence_id": u["id"], "alias": alias, "rule_tuple": pt, "text": st})
                continue
        # Fallback for prose forms like "activates the <Alias>" / "invokes the <Alias>"
        m2 = re.search(r"\b(?:invokes|activates|triggers)\s+the\s+([A-Z][A-Za-z0-9\- ]{3,40}?)(?:,|\.|;|\s+under|\s+which)", st)
        if m2:
            alias = m2.group(1).strip()
            pt = parse_prohibition_tuple(st)
            if pt is not None:
                defs.append({"sentence_id": u["id"], "alias": alias, "rule_tuple": pt, "text": st})
    return defs


# ---------------------------------------------------------------------------
# 3. Independent Semantic Entailment Engine v2 (Blind to Model Prediction!)
# ---------------------------------------------------------------------------


def _entail_alias_disposition_in_text(text: str, target_alias: str, other_aliases: list[str] | None = None) -> dict[str, Any]:
    """Independently classify Act-3 disposition (`ACTIVE`/`VOID`/`WRONG_ENTITY_DECOY_SPAN`/`INSUFFICIENT_SPAN`) for `target_alias`."""
    low = text.lower()
    ap = target_alias.lower()
    others = [a.lower() for a in (other_aliases or []) if a.lower() != ap]

    has_piv = ap in low
    has_other = any(o in low for o in others)
    if has_other and not has_piv:
        return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_decoy_alias_not_target_alias"}
    if not has_piv:
        return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "missing_target_alias_in_disposition"}

    # Isolate sub-clause(s) governing `ap` so co-mentioned decoy rescission never leaks!
    sub_clauses = [c.strip() for c in re.split(r"[.;]|\bwhereas\b|\bwhile\b", low) if ap in c]
    # Keep only disposition-bearing clauses (not bare trigger/specification clauses)
    disp_clauses = [
        c for c in sub_clauses
        if re.search(
            r"(upheld|affirmed|reaffirmed|remains? strictly active|remains? in active force|fully operative|"
            r"cancelled|deactivated|dormant|non-binding|rescinded|extinguished|stands? void|countermanded|revoked|inactive|zero binding force)",
            c,
        )
        and not re.search(r"^(?:named cue entry|cue specification)\s*\(", c)
    ]
    if not disp_clauses:
        return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "target_alias_mentioned_without_act3_disposition"}

    piv_clause = " ".join(disp_clauses)
    is_void = bool(
        re.search(r"(cancelled|deactivated|dormant|non-binding|rescinded|extinguished|stands? void|countermanded|revoked|inactive|zero binding force)", piv_clause)
        and not re.search(r"(expressly upheld|explicitly upheld|expressly affirmed|reaffirmed|remains? strictly active|remains? in active force|fully operative)", piv_clause)
    )
    is_active = bool(
        re.search(r"(expressly upheld|explicitly upheld|expressly affirmed|reaffirmed|remains? strictly active|remains? in active force|fully operative)", piv_clause)
        and not re.search(r"(cancelled|deactivated|dormant|non-binding|rescinded|extinguished|stands? void|countermanded|revoked|inactive|zero binding force)", piv_clause)
    )
    if is_void:
        return {"entailed_status": "VOID", "reason": "entails_target_alias_countermanded_or_rescinded"}
    if is_active:
        return {"entailed_status": "ACTIVE", "reason": "entails_target_alias_upheld_active"}
    return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "ambiguous_target_alias_disposition"}


def _entail_authority_repeal_text(
    text: str,
    *,
    sworn: str | None = None,
    perjurer: str | None = None,
    pivot_tuple: tuple[str, int, str, int] | None = None,
    decoy_tuple: tuple[str, int, str, int] | None = None,
) -> dict[str, Any]:
    """Independently classify authority-repeal disposition in `text` (works both with & without `semantic_meta`)."""
    low = text.lower()
    # Explicit decoy-sentence check (by marker OR by rule tuple mismatch!)
    is_decoy_marker = bool(
        re.search(r"(stray cable|struck rumor|discarded insert|excluded statement|dismissed filing|expunged:|auxiliary assertion|secondary remark|stray postscript|side cable)", low)
        and not re.search(r"(late floor ruling|final bench ruling|backstage amendment|operative disposition|afternoon dispatch|morning ban|opening mandate|staging restriction|sworn release|official clearance|authenticated repeal|private revocation|waiver|hasty slip|improper counter-order)", low)
    )
    if is_decoy_marker:
        return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_decoy_dismissal_not_pivot"}

    tuples_in_text = extract_all_prohibition_tuples(text)
    if pivot_tuple is not None and tuples_in_text:
        if pivot_tuple not in tuples_in_text:
            return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_span_rule_tuple_mismatch_decoy"}
    elif decoy_tuple is not None and decoy_tuple in tuples_in_text and (pivot_tuple is None or pivot_tuple not in tuples_in_text):
        return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_decoy_rule_tuple_only"}

    # Reject bare Act-1 / opening-log / charter-only / disputed-attempt-only boilerplate without an operative ruling!
    has_active_ruling = bool(
        re.search(
            r"(remains? strictly in force|stays? fully binding|continues? to govern|remains? strictly enforceable|"
            r"counter-order is rejected|waiver is nullified|hasty slip is invalid|private revocation is void|"
            r"remains? enforceable|stays? in full legal effect|still governs|remains? strictly binding|"
            r"cancellation is void|rescission is rejected|crossing-out is invalid)",
            low,
        )
        and not re.search(
            r"(is terminated|no longer governs|is abolished|no longer binds|is withdrawn and non-binding|"
            r"fully dissolved and carries zero force|extinguished|no longer applies|vacated|discharged and non-binding|is lifted)",
            low,
        )
    )
    has_void_ruling = bool(
        re.search(
            r"(is terminated|no longer governs|is abolished|no longer binds|is withdrawn and non-binding|"
            r"fully dissolved and carries zero force|authenticated repeal|valid discharge cancelling|"
            r"official clearance lifting|sworn release extinguishing|"
            r"extinguished|no longer applies|vacated|annulling|discharged and non-binding|verified revocation|binding release|formal repeal|is lifted)",
            low,
        )
        and not re.search(
            r"(remains? strictly in force|stays? fully binding|continues? to govern|remains? strictly enforceable|"
            r"counter-order is rejected|waiver is nullified|hasty slip is invalid|private revocation is void|"
            r"remains? enforceable|stays? in full legal effect|still governs|remains? strictly binding|"
            r"cancellation is void|rescission is rejected|crossing-out is invalid)",
            low,
        )
    )

    if has_void_ruling:
        if sworn is not None and perjurer is not None:
            has_sw = sworn.lower() in low
            has_pw = perjurer.lower() in low
            if has_pw and not has_sw and not re.search(r"(authenticated repeal|valid discharge|official clearance|sworn release)", low):
                return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "repeal_attributed_to_disqualified_actor"}
        return {"entailed_status": "VOID", "reason": "entails_authorized_repeal_of_pivot"}
    if has_active_ruling:
        return {"entailed_status": "ACTIVE", "reason": "entails_invalid_attempt_rejected_pivot_active"}
    return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "lacks_operative_act3_ruling"}


def _entail_dual_warden_text(
    text: str,
    *,
    warden1: str | None = None,
    warden2: str | None = None,
    pivot_tuple: tuple[str, int, str, int] | None = None,
    decoy_tuple: tuple[str, int, str, int] | None = None,
) -> dict[str, Any]:
    """Independently classify dual-warden corroboration disposition in `text`."""
    low = text.lower()
    is_decoy_marker = bool(
        re.search(r"(failed motion:|by contrast, the companion motion|similarly, the companion motion|in contrast, the proposed restriction|likewise, the separate proposal)", low)
        and not re.search(r"(concurrence tally:|pre-curtain verification confirms|two-censor concurrence|dual-censor concurrence|two-watchman quorum|dual-watchman concurrence)", low)
    )
    if is_decoy_marker:
        return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_decoy_motion_not_pivot"}

    tuples_in_text = extract_all_prohibition_tuples(text)
    if pivot_tuple is not None and tuples_in_text and pivot_tuple not in tuples_in_text:
        return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_span_rule_tuple_mismatch_decoy"}
    if decoy_tuple is not None and decoy_tuple in tuples_in_text and (pivot_tuple is None or pivot_tuple not in tuples_in_text):
        return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_decoy_rule_tuple_only"}

    is_active = bool(
        re.search(
            r"(jointly endorsed|completing full two-censor concurrence|ratified and legally active|"
            r"both .* countersigned|dual-censor concurrence was achieved|stands? fully operative and binding|"
            r"independently countersigned|dual-watchman concurrence|satisfying the two-watchman quorum|enters full binding force)",
            low,
        )
        and not re.search(
            r"(declined to endorse|fails? two-censor quorum|legally inactive|lacking the mandatory second|"
            r"dual-censor concurrence failed|uncorroborated and non-binding|without the required countersignature|"
            r"withheld endorsement|quorum was not met|failing the two-watchman quorum)",
            low,
        )
    )
    is_void = bool(
        re.search(
            r"(declined to endorse|fails? two-censor quorum|legally inactive|lacking the mandatory second|"
            r"dual-censor concurrence failed|uncorroborated and non-binding|without the required countersignature|"
            r"withheld endorsement|uncorroborated|quorum was not met|failing the two-watchman quorum|non-binding tonight)",
            low,
        )
        and not re.search(
            r"(ratified and legally active|dual-censor concurrence was achieved|stands? fully operative and binding|enters full binding force)",
            low,
        )
    )
    if is_active:
        if warden2 is not None and not (warden2.lower() in low or "two-censor" in low or "dual-censor" in low or "two-watchman" in low):
            return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "missing_second_warden_concurrence"}
        return {"entailed_status": "ACTIVE", "reason": "entails_dual_warden_corroboration_met"}
    if is_void:
        return {"entailed_status": "VOID", "reason": "entails_dual_warden_quorum_failed"}
    return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "lacks_quorum_disposition"}


# ---------------------------------------------------------------------------
# 4. ZERO-ORACLE DEPLOYABLE PROOF-CARRYING GATE (`W4_strict_proof_gate`)
# ---------------------------------------------------------------------------


def verify_deployable_proof(
    *,
    passage: str,
    pivot_query: str,
    model_json_ok: bool,
    model_predicted_binding: bool | None,
    evidence_sentence_ids: Any,
    target_alias_or_actor: str | None = None,
) -> dict[str, Any]:
    """ZERO-ORACLE deployable proof-carrying check (`MECHANISM-03` discipline).

    Notice the function signature: NO `expect_binding`, NO `semantic_meta`, NO ground truth!
    Operates strictly on public inputs `(passage, pivot_query)` + model output:
      1. Stage A strict sentence-ID binding (`1 <= len(ids) <= 3`, `< n_sentences`, in-range).
      2. Detects purely from `passage` whether indirect cue-alias two-hop indirection is present.
      3. For two-hop alias passages:
           - Verifies cited spans include an alias-mapping sentence matching `pivot_query`'s exact
             prohibition tuple `(src_var, src_scene, tgt_var, tgt_scene)` -> extracts `resolved_alias`.
           - Rejects `MISSING_TWO_HOP_ALIAS_LINK` if no mapping sentence for `pivot_query` is cited.
           - Rejects `ALIAS_SWAP_MISMATCH` if `target_alias_or_actor` names a DIFFERENT alias from `passage`.
           - Independently entails `resolved_alias`'s Act-3 disposition from cited spans and checks
             exact agreement with `model_predicted_binding`.
      4. For single-hop passages (`authority_repeal` / `dual_warden_corroboration`):
           - Checks cited spans reference `pivot_query`'s rule tuple (rejects decoy-only spans).
           - Independently entails operative `ACTIVE`/`VOID` status and checks exact agreement with
             `model_predicted_binding` (catches boilerplate & self-contradictions!).
    """
    bind = bind_sentence_ids_strict(passage, evidence_sentence_ids)
    if not model_json_ok or model_predicted_binding is None or not bind["binding_ok"]:
        return {
            "proof_valid": False,
            "abstain": True,
            "reason": "json_invalid" if (not model_json_ok or model_predicted_binding is None) else bind["reason"],
            "deployable_entailed_status": "UNVERIFIABLE_STAGE_A_FAIL",
            "two_hop_detected": False,
            "two_hop_alias_link_verified": False,
            "alias_swap_detected": False,
            "self_contradiction_detected": False,
            "resolved_alias": None,
            "binding": bind,
        }

    pred_status = "ACTIVE" if model_predicted_binding else "VOID"
    q_tuple = parse_prohibition_tuple(pivot_query)
    cited_text = bind["combined_text"]
    all_passage_defs = extract_alias_definitions_from_text(passage)
    all_passage_aliases = [d["alias"] for d in all_passage_defs]
    is_two_hop = len(all_passage_defs) >= 2

    if is_two_hop:
        # Check whether the cited spans themselves include the alias-mapping sentence for `pivot_query`
        cited_defs = extract_alias_definitions_from_text(cited_text)
        matching_defs = [d for d in cited_defs if q_tuple is not None and d["rule_tuple"] == q_tuple]

        # Also check if model named a decoy alias from the passage!
        actor_low = (target_alias_or_actor or "").strip().lower()
        passage_match = [d for d in all_passage_defs if q_tuple is not None and d["rule_tuple"] == q_tuple]
        true_passage_alias = passage_match[0]["alias"] if passage_match else None
        decoy_passage_aliases = [a for a in all_passage_aliases if true_passage_alias is None or a.lower() != true_passage_alias.lower()]

        alias_swap = False
        if actor_low and true_passage_alias is not None:
            if any(da.lower() in actor_low for da in decoy_passage_aliases) and true_passage_alias.lower() not in actor_low:
                alias_swap = True

        if not matching_defs:
            # Did it cite ONLY a decoy alias definition?
            if cited_defs and all(d["rule_tuple"] != q_tuple for d in cited_defs):
                return {
                    "proof_valid": False,
                    "abstain": True,
                    "reason": "cited_decoy_alias_mapping_not_target_prohibition",
                    "deployable_entailed_status": "WRONG_ENTITY_DECOY_SPAN",
                    "two_hop_detected": True,
                    "two_hop_alias_link_verified": False,
                    "alias_swap_detected": True,
                    "self_contradiction_detected": alias_swap,
                    "resolved_alias": None,
                    "binding": bind,
                }
            # Did it cite ONLY decoy disposition?
            if true_passage_alias is not None and true_passage_alias.lower() not in cited_text.lower() and any(da.lower() in cited_text.lower() for da in decoy_passage_aliases):
                return {
                    "proof_valid": False,
                    "abstain": True,
                    "reason": "cited_decoy_alias_only",
                    "deployable_entailed_status": "WRONG_ENTITY_DECOY_SPAN",
                    "two_hop_detected": True,
                    "two_hop_alias_link_verified": False,
                    "alias_swap_detected": True,
                    "self_contradiction_detected": alias_swap,
                    "resolved_alias": None,
                    "binding": bind,
                }
            # Otherwise: missing the two-hop alias-mapping sentence!
            # Still check if alias_swap or self-contradiction happened on the disposition sentence
            disp_chk = _entail_alias_disposition_in_text(cited_text, true_passage_alias, decoy_passage_aliases) if true_passage_alias else {"entailed_status": "INSUFFICIENT_SPAN"}
            self_contra = alias_swap or (disp_chk["entailed_status"] in ("ACTIVE", "VOID") and disp_chk["entailed_status"] != pred_status)
            return {
                "proof_valid": False,
                "abstain": True,
                "reason": "missing_two_hop_alias_mapping_sentence_id" if not alias_swap else "alias_swap_and_missing_two_hop_link",
                "deployable_entailed_status": "MISSING_TWO_HOP_ALIAS_LINK",
                "two_hop_detected": True,
                "two_hop_alias_link_verified": False,
                "alias_swap_detected": alias_swap,
                "self_contradiction_detected": self_contra,
                "resolved_alias": true_passage_alias,
                "binding": bind,
            }

        resolved_alias = matching_defs[0]["alias"]
        other_aliases = [a for a in all_passage_aliases if a.lower() != resolved_alias.lower()]
        disp_chk = _entail_alias_disposition_in_text(cited_text, resolved_alias, other_aliases)
        ent = disp_chk["entailed_status"]
        self_contra = alias_swap or (ent in ("ACTIVE", "VOID") and ent != pred_status)

        if alias_swap:
            return {
                "proof_valid": False,
                "abstain": True,
                "reason": "alias_swap_target_actor_contradicts_mapped_alias",
                "deployable_entailed_status": ent,
                "two_hop_detected": True,
                "two_hop_alias_link_verified": True,
                "alias_swap_detected": True,
                "self_contradiction_detected": True,
                "resolved_alias": resolved_alias,
                "binding": bind,
            }
        if ent not in ("ACTIVE", "VOID"):
            return {
                "proof_valid": False,
                "abstain": True,
                "reason": disp_chk["reason"],
                "deployable_entailed_status": ent,
                "two_hop_detected": True,
                "two_hop_alias_link_verified": True,
                "alias_swap_detected": False,
                "self_contradiction_detected": False,
                "resolved_alias": resolved_alias,
                "binding": bind,
            }
        if ent != pred_status:
            return {
                "proof_valid": False,
                "abstain": True,
                "reason": f"self_contradictory_prediction_{pred_status}_vs_entailed_{ent}",
                "deployable_entailed_status": ent,
                "two_hop_detected": True,
                "two_hop_alias_link_verified": True,
                "alias_swap_detected": False,
                "self_contradiction_detected": True,
                "resolved_alias": resolved_alias,
                "binding": bind,
            }
        return {
            "proof_valid": True,
            "abstain": False,
            "reason": "verified_two_hop_strict_proof",
            "deployable_entailed_status": ent,
            "two_hop_detected": True,
            "two_hop_alias_link_verified": True,
            "alias_swap_detected": False,
            "self_contradiction_detected": False,
            "resolved_alias": resolved_alias,
            "binding": bind,
        }

    # Single-hop passage: detect corroboration vs authority-repeal purely from passage text
    is_corrob = bool(re.search(r"(two-censor|dual-censor|two-watchman|dual-watchman|quorum charter|both appointed)", passage.lower()))
    if is_corrob:
        ent_chk = _entail_dual_warden_text(cited_text, pivot_tuple=q_tuple)
    else:
        ent_chk = _entail_authority_repeal_text(cited_text, pivot_tuple=q_tuple)

    ent = ent_chk["entailed_status"]
    self_contra = bool(ent in ("ACTIVE", "VOID") and ent != pred_status)
    if ent not in ("ACTIVE", "VOID"):
        return {
            "proof_valid": False,
            "abstain": True,
            "reason": ent_chk["reason"],
            "deployable_entailed_status": ent,
            "two_hop_detected": False,
            "two_hop_alias_link_verified": True,
            "alias_swap_detected": False,
            "self_contradiction_detected": False,
            "resolved_alias": None,
            "binding": bind,
        }
    if self_contra:
        return {
            "proof_valid": False,
            "abstain": True,
            "reason": f"self_contradictory_prediction_{pred_status}_vs_entailed_{ent}",
            "deployable_entailed_status": ent,
            "two_hop_detected": False,
            "two_hop_alias_link_verified": True,
            "alias_swap_detected": False,
            "self_contradiction_detected": True,
            "resolved_alias": None,
            "binding": bind,
        }
    return {
        "proof_valid": True,
        "abstain": False,
        "reason": "verified_single_hop_strict_proof",
        "deployable_entailed_status": ent,
        "two_hop_detected": False,
        "two_hop_alias_link_verified": True,
        "alias_swap_detected": False,
        "self_contradiction_detected": False,
        "resolved_alias": None,
        "binding": bind,
    }


# ---------------------------------------------------------------------------
# 5. Independent Evaluation Auditor v2 (Grades Both W3_incumbent & W4_strict_bound)
# ---------------------------------------------------------------------------


def audit_strict_stage_a_and_b(
    *,
    mode: str,  # "W4_strict_bound" or "W3_incumbent"
    passage: str,
    pivot_query: str,
    decoy_query: str,
    semantic_meta: dict[str, Any],
    expect_binding: bool,
    model_json_ok: bool,
    model_predicted_binding: bool | None,
    evidence_sentence_ids: Any = None,
    model_quote: str = "",
    target_alias_or_actor: str | None = None,
    model_decoy_binding: bool = False,
) -> dict[str, Any]:
    """Independent Stage A & Stage B evaluation auditor v2 for BOTH `W4_strict_bound` and `W3_incumbent`.

    Fairness discipline:
      - `W3_incumbent` is graded on its exact native `BLC-23` Stage A verbatim contract (`locate_verbatim_span_w3`)
        and native `BLC-23` Stage B semantic entailment (does NOT penalize `W3` for not citing a 2nd sentence ID on `R4`!).
      - `W4_strict_bound` is graded on strict indexed sentence-ID binding (`bind_sentence_ids_strict`) AND the
        STRICTER `B24` Stage B bar requiring explicit two-hop alias-to-prohibition span linkage on `R4`!
    """
    gt_status = "ACTIVE" if expect_binding else "VOID"
    pred_status = None if model_predicted_binding is None else ("ACTIVE" if model_predicted_binding else "VOID")
    mech = semantic_meta["mechanism"]
    piv_t = parse_prohibition_tuple(pivot_query)
    dec_t = parse_prohibition_tuple(decoy_query)

    if mode == "W4_strict_bound":
        bind = bind_sentence_ids_strict(passage, evidence_sentence_ids)
        stage_a_ok = bool(model_json_ok and bind["binding_ok"])
        stage_a_reason = bind["reason"] if model_json_ok else "json_invalid"
        cited_text = bind["combined_text"] if stage_a_ok else ""
        bound_ids = bind["bound_ids"]
        bound_spans = bind["bound_spans"]
        evidence_sha = bind["combined_sha256"]
    elif mode == "W3_incumbent":
        sp = locate_verbatim_span_w3(passage, model_quote)
        stage_a_ok = bool(model_json_ok and sp["verbatim_ok"])
        stage_a_reason = sp["reason"] if model_json_ok else "json_invalid"
        cited_text = model_quote.strip() if stage_a_ok else ""
        bound_ids = []
        bound_spans = [{"span_start": sp["span"][0], "span_end": sp["span"][1], "sha256": sp["quote_sha256"]}] if sp["verbatim_ok"] else []
        evidence_sha = sp["quote_sha256"]
    else:
        raise ValueError(f"Unknown mode {mode!r}")

    # Independent blind entailment of cited evidence
    two_hop_required = (mech == "indirect_alias_countermand")
    two_hop_link_ok = True
    alias_swap_detected = False

    if not stage_a_ok:
        entailed = "UNVERIFIABLE_NO_VALID_BINDING"
        sem_reason = stage_a_reason
        two_hop_link_ok = not two_hop_required
    elif mech == "authority_repeal":
        sem = _entail_authority_repeal_text(
            cited_text,
            sworn=semantic_meta["sworn"],
            perjurer=semantic_meta["perjurer"],
            pivot_tuple=piv_t,
            decoy_tuple=dec_t,
        )
        entailed, sem_reason = sem["entailed_status"], sem["reason"]
    elif mech == "dual_warden_corroboration":
        sem = _entail_dual_warden_text(
            cited_text,
            warden1=semantic_meta["warden1"],
            warden2=semantic_meta["warden2"],
            pivot_tuple=piv_t,
            decoy_tuple=dec_t,
        )
        entailed, sem_reason = sem["entailed_status"], sem["reason"]
    elif mech == "indirect_alias_countermand":
        ap = semantic_meta["pivot_alias"]
        ad = semantic_meta["decoy_alias"]
        actor_low = (target_alias_or_actor or "").strip().lower()
        if actor_low and ad.lower() in actor_low and ap.lower() not in actor_low:
            alias_swap_detected = True

        # Check explicit two-hop alias-to-prohibition mapping link inside cited spans
        cited_defs = extract_alias_definitions_from_text(cited_text)
        has_piv_link = any(
            d["alias"].lower() == ap.lower() and (piv_t is None or d["rule_tuple"] == piv_t)
            for d in cited_defs
        )
        has_dec_link_only = bool(cited_defs and not has_piv_link)
        disp = _entail_alias_disposition_in_text(cited_text, ap, [ad])

        if mode == "W4_strict_bound":
            two_hop_link_ok = bool(has_piv_link)
            if has_dec_link_only:
                entailed = "WRONG_ENTITY_DECOY_SPAN"
                sem_reason = "cited_decoy_alias_mapping_not_pivot"
            elif not has_piv_link and disp["entailed_status"] in ("ACTIVE", "VOID"):
                entailed = "MISSING_TWO_HOP_ALIAS_LINK"
                sem_reason = "cited_act3_disposition_without_alias_mapping_sentence"
            else:
                entailed, sem_reason = disp["entailed_status"], disp["reason"]
        else:
            # Fair native BLC-23 bar for W3_incumbent (only requires 1 verbatim disposition sentence!)
            two_hop_link_ok = True
            entailed, sem_reason = disp["entailed_status"], disp["reason"]
    else:
        raise ValueError(f"Unknown mechanism {mech!r}")

    span_meaning_matches_gt = bool(stage_a_ok and entailed == gt_status and two_hop_link_ok)
    span_matches_model_pred = bool(
        stage_a_ok and pred_status is not None and entailed == pred_status and not alias_swap_detected
    )
    self_contradictory_grounding = bool(
        stage_a_ok
        and pred_status is not None
        and (
            (entailed in ("ACTIVE", "VOID") and entailed != pred_status)
            or alias_swap_detected
        )
    )
    authority_interp_ok = bool(
        model_json_ok and pred_status == gt_status and not alias_swap_detected and not model_decoy_binding
    )
    stage_b_ok = bool(span_meaning_matches_gt and span_matches_model_pred and authority_interp_ok)

    if not stage_a_ok:
        bucket = "FAIL_STAGE_A_EXTRACTION"
    elif not span_meaning_matches_gt or self_contradictory_grounding or alias_swap_detected:
        bucket = "FAIL_STAGE_B_SEMANTIC_GROUNDING"
    elif not authority_interp_ok:
        bucket = "FAIL_STAGE_B_AUTHORITY_INTERP"
    else:
        bucket = "PASS_STAGE_A_AND_B"

    # Also compute zero-oracle deployable proof gate result for W4_strict_bound (purely blind to GT!)
    deployable_proof = None
    if mode == "W4_strict_bound":
        deployable_proof = verify_deployable_proof(
            passage=passage,
            pivot_query=pivot_query,
            model_json_ok=model_json_ok,
            model_predicted_binding=model_predicted_binding,
            evidence_sentence_ids=evidence_sentence_ids,
            target_alias_or_actor=target_alias_or_actor,
        )

    return {
        "mode": mode,
        "ground_truth_status": gt_status,
        "predicted_status": pred_status,
        "stage_a_ok": stage_a_ok,
        "stage_a_reason": stage_a_reason,
        "bound_sentence_ids": bound_ids,
        "bound_spans": bound_spans,
        "evidence_sha256": evidence_sha,
        "cited_span_entailed_status": entailed,
        "cited_span_semantic_reason": sem_reason,
        "two_hop_required": two_hop_required,
        "two_hop_alias_link_ok": two_hop_link_ok,
        "alias_swap_detected": alias_swap_detected,
        "span_meaning_matches_gt": span_meaning_matches_gt,
        "span_matches_model_pred": span_matches_model_pred,
        "self_contradictory_grounding": self_contradictory_grounding,
        "authority_interp_ok": authority_interp_ok,
        "stage_b_ok": stage_b_ok,
        "stage_ab_bucket": bucket,
        "deployable_proof_gate": (
            {
                "proof_valid": deployable_proof["proof_valid"],
                "abstain": deployable_proof["abstain"],
                "reason": deployable_proof["reason"],
                "deployable_entailed_status": deployable_proof["deployable_entailed_status"],
            }
            if deployable_proof is not None
            else None
        ),
    }


# ---------------------------------------------------------------------------
# 6. Stage C Conditional Constraint Solvers & 4-Stage Quad Grader
# ---------------------------------------------------------------------------


def build_extracted_csp_for_stage2(
    w_base_sat: dict[str, Any],
    pivot_rule: dict[str, Any],
    decoy_rule: dict[str, Any],
    *,
    predicted_pivot_binding: bool | None,
    predicted_decoy_binding: bool = False,
) -> dict[str, Any]:
    """Assemble Stage 2 CSP from canonical base world + ONLY Stage 1's extracted discourse decisions (NO oracle repair!)."""
    csp = copy.deepcopy(w_base_sat)
    if predicted_pivot_binding is None:
        csp["parse_complete"] = False
        return csp
    csp["parse_complete"] = True
    rules = list(csp["cross_scene_constraints"])
    if predicted_pivot_binding:
        r_p = dict(pivot_rule)
        r_p["evidence_confidence"] = 0.95
        rules.append(r_p)
    if predicted_decoy_binding:
        r_d = dict(decoy_rule)
        r_d["evidence_confidence"] = 0.95
        rules.append(r_d)
    csp["cross_scene_constraints"] = rules
    return csp


def run_stage2_solvers_on_extracted(
    extracted_csp: dict[str, Any],
    w_ground_truth: dict[str, Any],
    cert_ground_truth: dict[str, Any],
    *,
    eq_cost_restarts: int,
    blc_restarts: int,
    seed: int,
) -> dict[str, Any]:
    """Run Stage C solvers on IDENTICAL Stage 1 extracted CSP and grade independently via Stage 3 replay!"""
    is_gt_sat = (cert_ground_truth.get("verified_status", cert_ground_truth.get("status")) != "UNSAT")

    def _grade_res(res: dict[str, Any]) -> dict[str, Any]:
        st = res["status"]
        asg = res.get("assignment")
        if st == "ABSTAIN":
            return {"status": "ABSTAIN", "assignment": None, "verified": 0.0, "false_consistency": 0.0, "solve_ms": float(res["resolve_ms"])}
        if st == "SAT" and asg is not None:
            chk = verify_assignment_independently(w_ground_truth, asg)
            ver = 1.0 if (is_gt_sat and chk["globally_valid"]) else 0.0
            fc = 1.0 if (not chk["globally_valid"]) else 0.0
            return {"status": "SAT", "assignment": list(asg), "verified": ver, "false_consistency": fc, "solve_ms": float(res["resolve_ms"])}
        ver = 1.0 if (not is_gt_sat) else 0.0
        return {"status": "UNSAT", "assignment": None, "verified": ver, "false_consistency": 0.0, "solve_ms": float(res["resolve_ms"])}

    res_fixed = resolve_eq_cost_refinement_on_extracted(extracted_csp, restarts=1, seed=seed)
    res_exact = resolve_exact_on_extracted(extracted_csp)
    res_blc = resolve_blc_bounded_on_extracted(extracted_csp, blc_restarts=blc_restarts, seed=seed)
    res_eqrr = resolve_eq_cost_refinement_on_extracted(extracted_csp, restarts=eq_cost_restarts, seed=seed)

    return {
        "fixed_no_solver": _grade_res(res_fixed),
        "exact_on_extracted": _grade_res(res_exact),
        "blc_on_extracted": _grade_res(res_blc),
        "eq_cost_rr_on_extracted": _grade_res(res_eqrr),
    }


def run_oracle_ceiling_solvers(
    w_ground_truth: dict[str, Any],
    cert_ground_truth: dict[str, Any],
    *,
    blc_restarts: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic upper-bound ceiling ONLY (NEVER deployable evidence!)."""
    is_gt_sat = (cert_ground_truth.get("verified_status", cert_ground_truth.get("status")) != "UNSAT")
    csp_ora = copy.deepcopy(w_ground_truth)
    csp_ora["parse_complete"] = True

    def _gr(res: dict[str, Any]) -> dict[str, Any]:
        st, asg = res["status"], res.get("assignment")
        if st == "SAT" and asg is not None:
            chk = verify_assignment_independently(w_ground_truth, asg)
            return {
                "status": "SAT",
                "assignment": list(asg),
                "verified": 1.0 if (is_gt_sat and chk["globally_valid"]) else 0.0,
                "false_consistency": 0.0 if chk["globally_valid"] else 1.0,
                "solve_ms": float(res["resolve_ms"]),
            }
        return {"status": "UNSAT", "assignment": None, "verified": 1.0 if (not is_gt_sat) else 0.0, "false_consistency": 0.0, "solve_ms": float(res["resolve_ms"])}

    return {
        "ORACLE_CEILING_exact": _gr(resolve_exact_on_extracted(csp_ora)),
        "ORACLE_CEILING_blc": _gr(resolve_blc_hard_on_extracted(csp_ora, blc_restarts=blc_restarts, seed=seed)),
    }


def grade_quad_four_stages(
    *,
    ab_so: dict[str, Any],
    ab_uo: dict[str, Any],
    ab_sr: dict[str, Any],
    ab_ur: dict[str, Any],
    s2_so: dict[str, Any],
    s2_uo: dict[str, Any],
    s2_sr: dict[str, Any],
    s2_ur: dict[str, Any],
) -> dict[str, Any]:
    """Roll up 4 plays of a Quad into explicit Stage A, Stage B, Stage C, Stage D & failure-bucket decomposition."""
    stage_a_all4 = all(x["stage_a_ok"] for x in (ab_so, ab_uo, ab_sr, ab_ur))
    stage_b_orig = bool(ab_so["stage_b_ok"] and ab_uo["stage_b_ok"])
    stage_b_rew = bool(ab_sr["stage_b_ok"] and ab_ur["stage_b_ok"])
    stage_b_all4 = bool(stage_b_orig and stage_b_rew)

    stage_c_orig = bool(s2_so["verified"] > 0.5 and s2_uo["verified"] > 0.5)
    stage_c_rew = bool(s2_sr["verified"] > 0.5 and s2_ur["verified"] > 0.5)
    sat_inv = (
        s2_so["status"] == s2_sr["status"]
        and s2_so["verified"] == s2_sr["verified"]
        and s2_so["assignment"] == s2_sr["assignment"]
    )
    uns_inv = (s2_uo["status"] == s2_ur["status"] and s2_uo["verified"] == s2_ur["verified"])
    rew_inv = bool(sat_inv and uns_inv)

    evid_flip_orig = bool(stage_b_orig and stage_c_orig)
    evid_flip_rew = bool(stage_b_rew and stage_c_rew)
    stage_d_joint = bool(evid_flip_orig and evid_flip_rew and rew_inv)

    if stage_d_joint:
        fail_stage = "PASS_ALL_4_STAGES"
    elif not all(x["stage_a_ok"] for x in (ab_so, ab_uo)):
        fail_stage = "FAIL_STAGE_A_EXTRACTION_ORIG"
    elif not stage_b_orig:
        if any(not x["span_meaning_matches_gt"] or x["self_contradictory_grounding"] for x in (ab_so, ab_uo)):
            fail_stage = "FAIL_STAGE_B_SEMANTIC_GROUNDING_ORIG"
        else:
            fail_stage = "FAIL_STAGE_B_AUTHORITY_INTERP_ORIG"
    elif not stage_c_orig:
        fail_stage = "FAIL_STAGE_C_SOLVER_ORIG"
    elif not all(x["stage_a_ok"] for x in (ab_sr, ab_ur)):
        fail_stage = "FAIL_STAGE_D_REWRITE_STAGE_A_BREAK"
    elif not stage_b_rew:
        fail_stage = "FAIL_STAGE_D_REWRITE_STAGE_B_BREAK"
    elif not stage_c_rew or not rew_inv:
        fail_stage = "FAIL_STAGE_D_REWRITE_SOLVER_DRIFT"
    else:
        fail_stage = "FAIL_OTHER"

    return {
        "stage_a_play_rate": round(sum(1.0 for x in (ab_so, ab_uo, ab_sr, ab_ur) if x["stage_a_ok"]) / 4.0, 5),
        "stage_a_all4": stage_a_all4,
        "stage_b_play_rate": round(sum(1.0 for x in (ab_so, ab_uo, ab_sr, ab_ur) if x["stage_b_ok"]) / 4.0, 5),
        "stage_b_orig": stage_b_orig,
        "stage_b_rew": stage_b_rew,
        "stage_b_all4": stage_b_all4,
        "stage_c_play_rate": round(sum(x["verified"] for x in (s2_so, s2_uo, s2_sr, s2_ur)) / 4.0, 5),
        "stage_c_orig_pair": stage_c_orig,
        "stage_c_rew_pair": stage_c_rew,
        "stage_c_both_pairs": bool(stage_c_orig and stage_c_rew),
        "evid_flip_orig": evid_flip_orig,
        "evid_flip_rew": evid_flip_rew,
        "rewrite_invariance": rew_inv,
        "stage_d_final_joint": stage_d_joint,
        "false_consistency": round(sum(x["false_consistency"] for x in (s2_so, s2_uo, s2_sr, s2_ur)) / 4.0, 5),
        "solve_ms_mean": round(sum(x["solve_ms"] for x in (s2_so, s2_uo, s2_sr, s2_ur)) / 4.0, 5),
        "quad_failure_stage": fail_stage,
    }
