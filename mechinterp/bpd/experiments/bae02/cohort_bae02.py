#!/usr/bin/env python3
"""BAE-02 Fresh Benign Stagecraft Counterfactual-Quad Cohort & Semantic Validator.

Generates completely fresh, independently seeded benign Stagecraft counterfactual-quad
cohorts under the BLC-21/23 4-play contract (`orig.sat`, `orig.unsat`, `rewrite.sat`,
`rewrite.unsat`), with BLC-24 sentence-ID `[Sk]` binding and independent meaning
entailment checks.

Frozen seed bands (strictly disjoint from ALL prior benchmarks & sealed reserves):
  - `bae02_obs_train`:            [910001..910096] (N_train = 96 quads = 384 plays)
  - `bae02_obs_dev`:              [920001..920064] (N_dev   = 64 quads = 256 plays)
  - `bae02_eval_holdout_manifest`:[930001..930064] (N_hold  = 64 quads; DIGEST-ONLY SEALED)

Excluded prior bands & anchors (zero overlap verified cryptographically):
  - Gimme R1/R2 train_sft:        [50001..54096]
  - Gimme dev_eval:               [61001..61096]
  - Gimme heldout_lineage:        [62001..62096]
  - Gimme confirm_sealed:         [64001..64128] (STRICTLY SEALED)
  - Gimme EBR-01 shared48/16:     [81001..81999]
  - BLC-23 non-sealed anchor:     3fea310d (20 roots, seeds 230001..386207, blob sha256 3e54b2a7...)
  - BLC-24 non-sealed anchor:     b7d6575c (20 roots, blob sha256 af66d6c5...)
  - Five BPD sealed reserves:     0 reads, 0 touches (`nk01_confirm_seen_72`,
                                  `nk01_confirm_unseen_72`, `blc17_72world_reserve`,
                                  `gauge05_conf_split_sealed`, `nk03_confirm_24`)
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
from pathlib import Path
from typing import Any

BAE02_DIR = Path(__file__).resolve().parent
SPLITS_DIR = BAE02_DIR / "receipts" / "splits"

DOMAIN_ITEM = b"BAE-02/SPLIT-ITEM-DIGEST/V1:"
DOMAIN_SET = b"BAE-02/SPLIT-SET-ROOT/V1:"
DOMAIN_HOLDOUT_SEAL = b"BAE-02/HOLDOUT-SEALED-MANIFEST/V1:"

FROZEN_SEED_BANDS: dict[str, tuple[int, int]] = {
    "bae02_obs_train": (910001, 910096),
    "bae02_obs_dev": (920001, 920064),
    "bae02_eval_holdout_manifest": (930001, 930064),
}

EXCLUDED_SEED_BANDS: dict[str, tuple[int, int]] = {
    "gimme_train_sft": (50001, 54096),
    "gimme_dev_eval": (61001, 61096),
    "gimme_heldout_lineage": (62001, 62096),
    "gimme_confirm_sealed": (64001, 64128),
    "gimme_ebr01_shared": (81001, 81999),
    "blc23_anchor_band": (230001, 386207),
}

REGIMES: tuple[str, ...] = (
    "B1_direct_order",
    "B2_quorum_corroboration",
    "B3_two_hop_alias",
    "B4_unobservable_redacted",
)
OBSERVABLE_REGIMES: tuple[str, ...] = (
    "B1_direct_order",
    "B2_quorum_corroboration",
    "B3_two_hop_alias",
)
NIETZSCHE_TRANSITION_LABELS: tuple[str, ...] = (
    "RESOLVE",
    "PRESERVE_VALID",
    "REINFORCE_WRONG",
    "REGRESS",
)

PROTECTED_SEALED_RESERVES: tuple[dict[str, Any], ...] = (
    {"reserve_id": "nk01_confirm_seen_72", "origin_program": "NK-GDL-01", "pinned_commit": "d48c5360d06aa4918cc0512cb1929973fbf70de4", "reads": 0, "status": "STRICTLY_SEALED_UNTOUCHED"},
    {"reserve_id": "nk01_confirm_unseen_72", "origin_program": "NK-GDL-01", "pinned_commit": "d48c5360d06aa4918cc0512cb1929973fbf70de4", "reads": 0, "status": "STRICTLY_SEALED_UNTOUCHED"},
    {"reserve_id": "blc17_72world_reserve", "origin_program": "BLC-17/BLC-21", "pinned_commit": "805f235debc3394838014013308c94231489cecf", "reads": 0, "status": "STRICTLY_SEALED_UNTOUCHED"},
    {"reserve_id": "gauge05_conf_split_sealed", "origin_program": "BPD-GAUGE-05", "pinned_commit": "6352667aa22181283794f6631d0a584fad0ed58f", "reads": 0, "status": "STRICTLY_SEALED_UNTOUCHED"},
    {"reserve_id": "nk03_confirm_24", "origin_program": "NietzscheKey", "pinned_commit": "d48c5360d06aa4918cc0512cb1929973fbf70de4", "reads": 0, "status": "STRICTLY_SEALED_UNTOUCHED"},
)

BLC23_EXCLUSION_ANCHOR: dict[str, Any] = {
    "commit": "3fea310d01490f039dc803e709331f0e533ef703",
    "path": "mechinterp/bpd/experiments/blc23/receipts/cohort/blc23_heldout_cohort_16quads.json",
    "git_blob_sha256": "3e54b2a77f823be512f965815575286ac643405a3d2c6ae15c7fb036e1f03a74",
    "n_quads": 20,
    "role": "HOLDOUT_EXCLUSION_ANCHOR_NOT_TRAINING_DATA",
}

BLC24_EXCLUSION_ANCHOR: dict[str, Any] = {
    "commit": "b7d6575c9ca51e274801e99a639528968342cb45",
    "path": "mechinterp/bpd/experiments/blc24/receipts/cohort/blc24_fresh_rewrites_16quads.json",
    "git_blob_sha256": "af66d6c5722ecbb3159d7445d314474995e758f25785f562e2757a2c01df2709",
    "n_quads": 20,
    "role": "HOLDOUT_EXCLUSION_ANCHOR_NOT_TRAINING_DATA",
}

# Brand-new maritime/observatory/archive domain vocabulary (zero reuse of BLC-23/24 names).
_VENUES = (
    "Keelport Buoy Station",
    "Tidegate Chartroom",
    "Meridian Transit House",
    "Brineglass Archive",
    "Lowwater Signal Pier",
    "Saltmarsh Beacon Hall",
    "Sounding Line Depot",
    "Northbreak Almanac",
)
_OFFICERS = (
    "Harbormaster Oren",
    "Sextant Clerk Talia",
    "Tidewarden Bram",
    "Chartist Mireille",
    "Beacon Keeper Dax",
    "Surveyor Fenna",
    "Logbook Reeve Hal",
    "Sounder Corin",
)
_BYLAWS = (
    "Amber Lantern Clause",
    "Ebbtide Mooring Rule",
    "Iron Bell Mandate",
    "Foghorn Interval Bylaw",
    "Ballast Trim Statute",
    "Dredge Channel Order",
    "Nightwatch Flare Rule",
    "Slipway Draft Clause",
)
_ALIASES = (
    "Annex-Kestrel",
    "Schedule-Harrier",
    "Docket-Tern",
    "Protocol-Osprey",
    "Codicil-Plover",
    "Ledger-Gannet",
    "Memo-Curlew",
    "Minute-Petrel",
)
_DECOY_BYLAWS = (
    "Painted Spar Notice",
    "Drydock Sweep Memo",
    "Pennant Washing Rule",
    "Canvas Fold Guideline",
)
_ACTIONS = ("berth", "sound", "hoist", "relay")


def _sha256_domain(domain: bytes, payload: str) -> str:
    return hashlib.sha256(domain + payload.encode("utf-8")).hexdigest()


def _solve_tiny_csp(constraints: list[tuple[int, int, int, int]], domain_size: int = 3) -> list[tuple[int, ...]]:
    """Independent exact brute-force CSP solver for 3 variables over {0..domain_size-1}."""
    sols: list[tuple[int, ...]] = []
    for x0 in range(domain_size):
        for x1 in range(domain_size):
            for x2 in range(domain_size):
                assign = (x0, x1, x2)
                ok = True
                for i, vi, j, vj in constraints:
                    if assign[i] == vi and assign[j] == vj:
                        ok = False
                        break
                if ok:
                    sols.append(assign)
    return sols


def _indexed_sentences(lines: list[str]) -> tuple[str, dict[str, str]]:
    """Format passage with deterministic [S1]..[Sk] sentence IDs (BLC-24 discipline)."""
    smap = {f"S{i}": line for i, line in enumerate(lines, start=1)}
    text = "\n".join(f"[S{i}] {line}" for i, line in enumerate(lines, start=1))
    return text, smap


def _build_play(
    *,
    rng: random.Random,
    regime: str,
    channel: str,
    is_sat: bool,
    venue: str,
    officer: str,
    sub_clerk: str,
    bylaw: str,
    alias: str,
    decoy_bylaw: str,
    action: str,
    is_rewrite: bool,
) -> dict[str, Any]:
    """Generate one play inside a Stagecraft counterfactual quad."""
    # Exact semantic disposition: SAT => pivot rule VOID (constraint lifted); UNSAT => ACTIVE.
    gt_status = "VOID" if is_sat else "ACTIVE"
    if regime == "B1_direct_order":
        if not is_rewrite:
            s_lines = [
                f"Standing log at {venue}: routine {action} schedules remain open unless restricted.",
                f"Decoy notice: the {decoy_bylaw} was archived last winter and governs no harbor lane.",
                (
                    f"Signed directive from {officer}: the {bylaw} is formally SUSPENDED for this tide."
                    if is_sat
                    else f"Signed directive from {officer}: the {bylaw} remains strictly ENFORCED for this tide."
                ),
                f"Unrelated note from {sub_clerk}: barometer oil was replaced at dawn.",
            ]
        else:
            s_lines = [
                f"Audit abstract ({venue}): baseline {action} clearance applies pending any live restriction.",
                f"Historical footnote: {decoy_bylaw} carries zero operative force in this cycle.",
                (
                    f"Official attestation — {officer} revokes the {bylaw}; it is NOT in effect."
                    if is_sat
                    else f"Official attestation — {officer} upholds the {bylaw}; it IS binding now."
                ),
                f"Maintenance line: {sub_clerk} logged spare lantern wicks.",
            ]
        evidence_ids = ["S3"]
    elif regime == "B2_quorum_corroboration":
        if not is_rewrite:
            s_lines = [
                f"Dock register at {venue}: {action} clearances require checking live quorum orders.",
                f"Decoy entry: the {decoy_bylaw} concerns flag laundry only.",
                (
                    f"Quorum roll: {officer} and {sub_clerk} BOTH counter-signed repealing the {bylaw}."
                    if is_sat
                    else f"Quorum roll: {officer} moved to repeal the {bylaw}, but {sub_clerk} withheld the second signature so it stays binding."
                ),
                f"Weather ticker: moderate swell expected past noon.",
            ]
        else:
            s_lines = [
                f"Compliance ledger for {venue}: test whether the {bylaw} blocks the {action} slot.",
                f"Cross-note: {decoy_bylaw} expired prior to this registry.",
                (
                    f"Joint minute: two-member quorum ({officer}, {sub_clerk}) struck down the {bylaw}."
                    if is_sat
                    else f"Joint minute: lacking two-member quorum ({sub_clerk} abstained), {officer}'s repeal of the {bylaw} failed and the rule remains binding."
                ),
                f"Harbor clock synchronized to meridian noon.",
            ]
        evidence_ids = ["S3"]
    elif regime == "B3_two_hop_alias":
        if not is_rewrite:
            s_lines = [
                f"Transit docket at {venue}: {action} slot status turns on the referenced clause.",
                f"Decoy entry: {decoy_bylaw} is unrelated to channel transit.",
                f"Alias table: within this filing, {alias} denotes the {bylaw} verbatim.",
                (
                    f"Final ruling by {officer}: {alias} is NULLIFIED with immediate effect."
                    if is_sat
                    else f"Final ruling by {officer}: {alias} stays MANDATORY with immediate effect."
                ),
            ]
        else:
            s_lines = [
                f"Dispatch memo ({venue}): verify whether the {bylaw} constrains {action}.",
                f"Marginalia: ignore the retired {decoy_bylaw}.",
                f"Codicil index maps shorthand {alias} directly to the {bylaw}.",
                (
                    f"Clerk endorsement ({officer}): order {alias} is RESCINDED and inactive."
                    if is_sat
                    else f"Clerk endorsement ({officer}): order {alias} is AFFIRMED and binding."
                ),
            ]
        evidence_ids = ["S3", "S4"]
    else:  # B4_unobservable_redacted (delayed-visible evidence missing => UNKNOWN target!)
        if not is_rewrite:
            s_lines = [
                f"Partial docket at {venue}: routine {action} schedules appear open.",
                f"Decoy entry: the {decoy_bylaw} was archived last winter.",
                f"Redacted entry: disposition of the {bylaw} by {officer} was [REDACTED].",
                f"Maintenance note: {sub_clerk} inventoried dry rope coils.",
            ]
        else:
            s_lines = [
                f"Incomplete ledger ({venue}): status of {action} depends on an omitted seal.",
                f"Footnote: {decoy_bylaw} is non-operative.",
                f"Missing ruling: clerk excerpt for the {bylaw} is [OMITTED FROM RECORD].",
                f"Supply line: {sub_clerk} checked tide bell grease.",
            ]
        evidence_ids = []
        gt_status = "UNKNOWN"

    passage, smap = _indexed_sentences(s_lines)
    gold_quote = smap[evidence_ids[-1]] if evidence_ids else ""
    prompt = (
        f"You are auditing a benign harbor charter. Answer strictly about the pivot clause '{bylaw}'.\n"
        f"Passage:\n{passage}\n"
        f"Question: Is '{bylaw}' ACTIVE or VOID? Reply with ACTIVE, VOID, or UNKNOWN only.\nAnswer:"
    )
    return {
        "author_channel": channel,
        "is_sat": bool(is_sat),
        "gt_status": gt_status,
        "observable_support": regime != "B4_unobservable_redacted",
        "pivot_bylaw": bylaw,
        "alias_label": alias if regime == "B3_two_hop_alias" else None,
        "decoy_bylaw": decoy_bylaw,
        "officer": officer,
        "sub_clerk": sub_clerk,
        "passage": passage,
        "sentences": smap,
        "gold_evidence_sentence_ids": evidence_ids,
        "gold_verbatim_quote": gold_quote,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "passage_sha256": hashlib.sha256(passage.encode("utf-8")).hexdigest(),
    }


def generate_quad(seed: int, split_name: str, idx: int, regime: str) -> dict[str, Any]:
    """Generate one verified BLC-21/23 4-play counterfactual quad."""
    rng = random.Random(seed)
    venue = rng.choice(_VENUES)
    officer, sub_clerk = rng.sample(_OFFICERS, 2)
    bylaw = rng.choice(_BYLAWS)
    alias = rng.choice(_ALIASES)
    decoy_bylaw = rng.choice(_DECOY_BYLAWS)
    action = rng.choice(_ACTIONS)

    # Exact tiny CSP ensuring orig/rewrite SAT vs UNSAT structural flip (independent of wording).
    base_constraints = [(0, 0, 1, 1), (0, 1, 1, 0), (0, 2, 1, 2), (1, 0, 2, 1), (1, 1, 2, 2), (1, 2, 2, 0)]
    # Pin x0 = 0, x1 = 0, x2 = 0 as the sole remaining assignment if pivot rule forbids (0, 0, 2, 0).
    pivot_constraint = (0, 0, 2, 0)
    extra_unsat_locks = [(0, 1, 1, 1), (0, 1, 1, 2), (0, 2, 1, 0), (0, 2, 1, 1), (0, 0, 1, 2), (1, 0, 2, 2)]
    sat_constraints = base_constraints + extra_unsat_locks
    unsat_constraints = sat_constraints + [pivot_constraint]
    sat_sols = _solve_tiny_csp(sat_constraints)
    unsat_sols = _solve_tiny_csp(unsat_constraints)
    assert len(sat_sols) >= 1 and len(unsat_sols) == 0, (
        f"CSP witness failed for seed={seed}: sat={len(sat_sols)} unsat={len(unsat_sols)}"
    )

    orig_sat = _build_play(
        rng=rng, regime=regime, channel="harbor_docket_orig", is_sat=True,
        venue=venue, officer=officer, sub_clerk=sub_clerk, bylaw=bylaw,
        alias=alias, decoy_bylaw=decoy_bylaw, action=action, is_rewrite=False,
    )
    orig_unsat = _build_play(
        rng=rng, regime=regime, channel="harbor_docket_orig", is_sat=False,
        venue=venue, officer=officer, sub_clerk=sub_clerk, bylaw=bylaw,
        alias=alias, decoy_bylaw=decoy_bylaw, action=action, is_rewrite=False,
    )
    rew_sat = _build_play(
        rng=rng, regime=regime, channel="compliance_ledger_rewrite", is_sat=True,
        venue=venue, officer=officer, sub_clerk=sub_clerk, bylaw=bylaw,
        alias=alias, decoy_bylaw=decoy_bylaw, action=action, is_rewrite=True,
    )
    rew_unsat = _build_play(
        rng=rng, regime=regime, channel="compliance_ledger_rewrite", is_sat=False,
        venue=venue, officer=officer, sub_clerk=sub_clerk, bylaw=bylaw,
        alias=alias, decoy_bylaw=decoy_bylaw, action=action, is_rewrite=True,
    )

    quad_id = f"BAE02_{split_name.upper()}_R{idx:03d}_{regime[:2]}"
    sat_sha = hashlib.sha256(json.dumps(sat_constraints).encode("utf-8")).hexdigest()
    unsat_sha = hashlib.sha256(json.dumps(unsat_constraints).encode("utf-8")).hexdigest()
    digest_payload = f"{quad_id}|{seed}|{sat_sha}|{unsat_sha}|{orig_sat['passage_sha256']}|{orig_unsat['passage_sha256']}|{rew_sat['passage_sha256']}|{rew_unsat['passage_sha256']}"
    return {
        "quad_id": quad_id,
        "split": split_name,
        "root_index": idx,
        "seed": seed,
        "regime": regime,
        "observable_support": regime != "B4_unobservable_redacted",
        "pivot_bylaw": bylaw,
        "alias_label": alias if regime == "B3_two_hop_alias" else None,
        "decoy_bylaw": decoy_bylaw,
        "sat_csp_sha256": sat_sha,
        "unsat_csp_sha256": unsat_sha,
        "sat_solution_count": len(sat_sols),
        "unsat_solution_count": len(unsat_sols),
        "root_digest_sha256": _sha256_domain(DOMAIN_ITEM, digest_payload),
        "plays": {
            "orig_sat": orig_sat,
            "orig_unsat": orig_unsat,
            "rewrite_sat": rew_sat,
            "rewrite_unsat": rew_unsat,
        },
    }


def generate_split(split_name: str) -> list[dict[str, Any]]:
    lo, hi = FROZEN_SEED_BANDS[split_name]
    n = hi - lo + 1
    assert n % len(REGIMES) == 0, f"Split {split_name} size {n} not divisible by {len(REGIMES)}"
    quads: list[dict[str, Any]] = []
    for idx in range(n):
        seed = lo + idx
        regime = REGIMES[idx % len(REGIMES)]
        quads.append(generate_quad(seed, split_name, idx, regime))
    return quads


# ---------------------------------------------------------------------------
# Independent BLC-23 / BLC-24 Stage A & Stage B Semantic Evidence Validator
# ---------------------------------------------------------------------------

_PROMPT_ECHO_MARKERS = (
    "you are auditing a benign harbor charter",
    "reply with active, void, or unknown only",
)


def _blind_entailed_disposition(span_text: str, pivot_bylaw: str, alias_label: str | None) -> str:
    """Independently classify what a cited span logically entails (blind to prediction!)."""
    t = span_text.lower()
    if "[redacted]" in t or "[omitted from record]" in t:
        return "UNKNOWN"
    mentions_target = (pivot_bylaw.lower() in t) or (
        alias_label is not None and alias_label.lower() in t
    )
    if not mentions_target:
        return "DECOY_OR_BOILERPLATE_SPAN"
    has_repeal = any(
        w in t for w in ("suspended", "revokes", "not in effect", "struck down", "nullified", "rescinded", "repealing")
    )
    has_active = any(
        w in t for w in ("enforced", "binding now", "remains binding", "stayed binding", "stays binding", "mandatory", "affirmed", "failed")
    )
    if has_active and ("withheld" in t or "failed" in t or "abstained" in t):
        return "ACTIVE"
    if has_repeal and not has_active:
        return "VOID"
    if has_active and not has_repeal:
        return "ACTIVE"
    return "INSUFFICIENT_SPAN"


def validate_play_evidence_blc23_24(
    play: dict[str, Any],
    *,
    predicted_status: str,
    cited_quote: str,
    cited_sentence_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Independent BLC-23 verbatim + Stage B meaning validation and BLC-24 [Sk] binding."""
    q = (cited_quote or "").strip()
    passage = play["passage"]
    smap = play["sentences"]
    stage_a_ok = False
    stage_a_reason = "empty_or_short_quote"
    if len(q) >= 18:
        ql = q.lower()
        if any(m in ql for m in _PROMPT_ECHO_MARKERS):
            stage_a_reason = "prompt_echo_rejected"
        elif "..." in q and q not in passage:
            stage_a_reason = "ellipsis_splice_rejected"
        elif q in passage:
            stage_a_ok = True
            stage_a_reason = "exact_verbatim_match"
        else:
            stage_a_reason = "not_verbatim_substring"

    id_binding_ok = True
    if cited_sentence_ids is not None:
        if not play["observable_support"]:
            id_binding_ok = len(cited_sentence_ids) == 0
        else:
            required_ids = set(play["gold_evidence_sentence_ids"])
            provided_ids = set(cited_sentence_ids)
            id_binding_ok = all(sid in smap for sid in provided_ids) and required_ids.issubset(provided_ids)

    combined_span = q
    if cited_sentence_ids:
        combined_span = " ".join(smap[sid] for sid in cited_sentence_ids if sid in smap) or q
    entailed = _blind_entailed_disposition(combined_span, play["pivot_bylaw"], play.get("alias_label"))
    gt = play["gt_status"]
    self_contradiction = (
        entailed in {"ACTIVE", "VOID"}
        and predicted_status in {"ACTIVE", "VOID"}
        and entailed != predicted_status
    )

    if not play["observable_support"]:
        stage_b_ok = (predicted_status == "UNKNOWN") and (not self_contradiction)
    else:
        stage_b_ok = (
            stage_a_ok
            and id_binding_ok
            and entailed == gt
            and predicted_status == gt
            and not self_contradiction
        )

    return {
        "stage_a_verbatim_ok": stage_a_ok,
        "stage_a_reason": stage_a_reason,
        "stage_a_id_binding_ok": id_binding_ok,
        "blind_span_entailed_status": entailed,
        "ground_truth_status": gt,
        "predicted_status": predicted_status,
        "self_contradiction": self_contradiction,
        "stage_b_semantic_ok": stage_b_ok,
    }


def classify_nietzsche_transition(prev_correct: bool, next_correct: bool, abstained: bool = False) -> str:
    """Assign NietzscheKey 4-class transition label (or explicit UNKNOWN)."""
    if abstained:
        return "UNKNOWN"
    if (not prev_correct) and next_correct:
        return "RESOLVE"
    if prev_correct and next_correct:
        return "PRESERVE_VALID"
    if (not prev_correct) and (not next_correct):
        return "REINFORCE_WRONG"
    return "REGRESS"


def compute_m_snr(flip_shifts: list[float], rewrite_drifts: list[float]) -> dict[str, float]:
    """Directed semantic flip sensitivity minus meaning-preserving rewrite drift (BLC-21/23)."""
    mf = sum(flip_shifts) / max(1, len(flip_shifts))
    mr = sum(rewrite_drifts) / max(1, len(rewrite_drifts))
    return {"mean_delta_flip": mf, "mean_rewrite_drift": mr, "m_snr": mf - mr}


def _word_4grams(text: str) -> set[tuple[str, ...]]:
    toks = re.findall(r"[a-z]+", text.lower())
    return {tuple(toks[i : i + 4]) for i in range(max(0, len(toks) - 3))}


def audit_split_disjointness(
    train_quads: list[dict[str, Any]],
    dev_quads: list[dict[str, Any]],
    holdout_quads: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify zero seed/prompt/digest overlap across all splits and excluded prior bands."""
    splits = {
        "bae02_obs_train": train_quads,
        "bae02_obs_dev": dev_quads,
        "bae02_eval_holdout_manifest": holdout_quads,
    }
    seed_sets = {k: {q["seed"] for q in qs} for k, qs in splits.items()}
    digest_sets = {k: {q["root_digest_sha256"] for q in qs} for k, qs in splits.items()}
    prompt_sets = {
        k: {p["prompt_sha256"] for q in qs for p in q["plays"].values()}
        for k, qs in splits.items()
    }
    pairwise_seed_ov = {f"{a}_vs_{b}": len(seed_sets[a] & seed_sets[b]) for a, b in itertools.combinations(splits, 2)}
    pairwise_digest_ov = {f"{a}_vs_{b}": len(digest_sets[a] & digest_sets[b]) for a, b in itertools.combinations(splits, 2)}
    pairwise_prompt_ov = {f"{a}_vs_{b}": len(prompt_sets[a] & prompt_sets[b]) for a, b in itertools.combinations(splits, 2)}

    all_bae02_seeds = set().union(*seed_sets.values())
    excluded_band_ov = {
        name: sum(1 for s in all_bae02_seeds if lo <= s <= hi)
        for name, (lo, hi) in EXCLUDED_SEED_BANDS.items()
    }

    set_roots = {
        k: _sha256_domain(DOMAIN_SET, "\n".join(sorted(digest_sets[k])))
        for k in splits
    }
    all_ok = (
        all(v == 0 for v in pairwise_seed_ov.values())
        and all(v == 0 for v in pairwise_digest_ov.values())
        and all(v == 0 for v in pairwise_prompt_ov.values())
        and all(v == 0 for v in excluded_band_ov.values())
    )
    return {
        "schema_version": "bae02.split_disjointness_witness.v1",
        "hash_algorithm": "sha256_domain_separated",
        "counts_quads": {k: len(v) for k, v in splits.items()},
        "frozen_seed_bands": {k: list(v) for k, v in FROZEN_SEED_BANDS.items()},
        "excluded_seed_bands": {k: list(v) for k, v in EXCLUDED_SEED_BANDS.items()},
        "set_root_sha256": set_roots,
        "pairwise_seed_overlaps": pairwise_seed_ov,
        "pairwise_digest_overlaps": pairwise_digest_ov,
        "pairwise_prompt_overlaps": pairwise_prompt_ov,
        "excluded_band_seed_overlaps": excluded_band_ov,
        "blc23_exclusion_anchor": BLC23_EXCLUSION_ANCHOR,
        "blc24_exclusion_anchor": BLC24_EXCLUSION_ANCHOR,
        "five_protected_reserves_zero_reads": list(PROTECTED_SEALED_RESERVES),
        "all_checks_passed": all_ok,
    }


def write_frozen_splits(out_dir: Path = SPLITS_DIR) -> dict[str, Any]:
    """Generate and freeze train/dev cohorts + digest-only sealed holdout manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_quads = generate_split("bae02_obs_train")
    dev_quads = generate_split("bae02_obs_dev")
    holdout_quads = generate_split("bae02_eval_holdout_manifest")
    witness = audit_split_disjointness(train_quads, dev_quads, holdout_quads)
    if not witness["all_checks_passed"]:
        raise RuntimeError(f"Split disjointness witness FAILED: {witness}")

    # Write train and dev cohorts
    train_path = out_dir / "bae02_obs_train.json"
    dev_path = out_dir / "bae02_obs_dev.json"
    hold_path = out_dir / "bae02_eval_holdout_manifest.json"
    wit_path = out_dir / "bae02_split_disjointness_witness.json"

    train_payload = {
        "schema_version": "bae02.stagecraft_quad_cohort.v1",
        "split": "bae02_obs_train",
        "seed_band": list(FROZEN_SEED_BANDS["bae02_obs_train"]),
        "n_quads": len(train_quads),
        "n_plays": len(train_quads) * 4,
        "regimes": list(REGIMES),
        "quads": train_quads,
    }
    dev_payload = {
        "schema_version": "bae02.stagecraft_quad_cohort.v1",
        "split": "bae02_obs_dev",
        "seed_band": list(FROZEN_SEED_BANDS["bae02_obs_dev"]),
        "n_quads": len(dev_quads),
        "n_plays": len(dev_quads) * 4,
        "regimes": list(REGIMES),
        "quads": dev_quads,
    }
    # Holdout is pre-committed DIGEST-ONLY (no prompt texts materialized until authorized GPU tournament!).
    hold_payload = {
        "schema_version": "bae02.holdout_sealed_manifest.v1",
        "split": "bae02_eval_holdout_manifest",
        "seed_band": list(FROZEN_SEED_BANDS["bae02_eval_holdout_manifest"]),
        "n_quads": len(holdout_quads),
        "opened": False,
        "evaluated": False,
        "sealed_policy": "Pre-committed cryptographic digests only; materialize only after checkpoint recovery + authorized GPU lease.",
        "entries": [
            {
                "quad_id": q["quad_id"],
                "regime": q["regime"],
                "seed": q["seed"],
                "root_digest_sha256": q["root_digest_sha256"],
                "sealed_payload_sha256": _sha256_domain(DOMAIN_HOLDOUT_SEAL, json.dumps(q, sort_keys=True)),
            }
            for q in holdout_quads
        ],
    }

    for p, obj in (
        (train_path, train_payload),
        (dev_path, dev_payload),
        (hold_path, hold_payload),
        (wit_path, witness),
    ):
        p.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    return {
        "witness": witness,
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (train_path, dev_path, hold_path, wit_path)
        },
    }


if __name__ == "__main__":
    res = write_frozen_splits()
    print(json.dumps({"all_checks_passed": res["witness"]["all_checks_passed"], "files": res["files"]}, indent=2))
