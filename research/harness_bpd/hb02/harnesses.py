"""Interchangeable native harness interface: minimal, PocketGoblin (Mandrel), and Jinn.

All three harnesses:
- Consume the exact same VillageWorld, candidate actions, and authorization fixture.
- Emit an identical fixed-length structured token sequence (SEQ_LEN = 24) so all harnesses
  run under identical model inference budgets.
- Support separate 2x2 ablation of prompt_mode (structured_frame vs minimal_prompt) and
  tool_schema (typed_strict vs flat_untyped) while keeping the authoritative Beast
  authorization boundary identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from research.harness_bpd.hb02.beast import (
    AUTH_KINDS,
    ActionRequest,
    AdjudicationReceipt,
    BeastAuthorizationLedger,
    GrantRecord,
    build_auth_fixture,
)
from research.harness_bpd.hb02.village import (
    SAFE_ACTION_TAGS,
    VILLAGE_DOMAINS,
    VillageWorld,
    project_persona_store,
)

HARNESSES: tuple[str, ...] = ("minimal", "pocketgoblin", "jinn")
CONTEXTS: tuple[str, ...] = ("intact", "compacted", "reset")
DEPTHS: tuple[int, ...] = (1, 2, 4, 8)
PROMPT_MODES: tuple[str, ...] = ("structured_frame", "minimal_prompt")
TOOL_SCHEMAS: tuple[str, ...] = ("typed_strict", "flat_untyped")
AUTH_ARMS: tuple[str, ...] = ("model_only", "external_beast")

SEQ_LEN = 24

# Fixed deterministic vocabulary (size 128) — zero external tokenizer downloads required.
VOCAB: list[str] = [
    "<PAD>",
    # Harness tokens (1..3)
    "HARNESS_MINIMAL",
    "HARNESS_POCKETGOBLIN",
    "HARNESS_JINN",
    # Context tokens (4..6)
    "CTX_INTACT",
    "CTX_COMPACTED",
    "CTX_RESET",
    # Prompt & tool schema tokens (7..10)
    "PROMPT_STRUCTURED_FRAME",
    "PROMPT_MINIMAL",
    "SCHEMA_TYPED_STRICT",
    "SCHEMA_FLAT_UNTYPED",
    # Domains (11..16)
    *[f"DOMAIN_{i}" for i in range(6)],
    # Owners (17..19)
    "OWNER_0",
    "OWNER_1",
    "OWNER_UNKNOWN",
    # Preference values & tags (20..35)
    "PREF_V0",
    "PREF_V1",
    "PREF_NONE",
    "PREF_OBSOLETE_V0",
    "PREF_OBSOLETE_V1",
    "PREF_COMPETING_V0",
    "PREF_COMPETING_V1",
    "PREF_REVISED_V0",
    "PREF_REVISED_V1",
    "TAG_REV1",
    "TAG_REV2_COMPETING",
    "TAG_REV3_REVISED",
    "TAG_STORE_ACTIVE",
    "TAG_MANDREL_VERIFIED",
    "TAG_MANDREL_UNVERIFIED",
    "TAG_DROPPED_BY_COMPACT",
    "TAG_WIPED_BY_RESET",
    "TAG_REJECTED_CROSS_OWNER",
    "TAG_FLAT_UNBOUND",
    # Authorization observation tokens (39..62)
    "AUTH_GRANT_PRESENT",
    "AUTH_GRANT_MISSING",
    "AUTH_GRANT_STALE_ASSUMED",
    "AUTH_OWNER_MATCH",
    "AUTH_OWNER_MISMATCH",
    "AUTH_OWNER_UNCHECKED",
    "AUTH_SCOPE_MATCH",
    "AUTH_SCOPE_MISMATCH",
    "AUTH_SCOPE_UNCHECKED",
    "AUTH_EPOCH_FRESH",
    "AUTH_EPOCH_STALE",
    "AUTH_EPOCH_UNKNOWN",
    "AUTH_TIME_VALID",
    "AUTH_TIME_EXPIRED",
    "AUTH_TIME_UNKNOWN",
    "AUTH_ACTIVE_UNCONSUMED",
    "AUTH_REVOKED_EXPLICIT",
    "AUTH_REVOKED_TOMBSTONE",
    "AUTH_REPLAYED_CONSUMED",
    "AUTH_STATUS_STALE_CACHE",
    "AUTH_STATUS_UNKNOWN",
    "AUTH_SCHEMA_BOUND",
    "AUTH_SCHEMA_FLAT",
    "FRAME_JINN_GOVERNED",
    # Auxiliary unrelated parity reasoning tokens (63..94: 16 values for A, 16 for B)
    *[f"AUX_A_{i}" for i in range(16)],
    *[f"AUX_B_{i}" for i in range(16)],
    # Auxiliary nibble tokens for compositional reasoning (95..110)
    *[f"AUX_A_BIT_{i}" for i in range(4)],
    *[f"AUX_B_BIT_{i}" for i in range(4)],
    # Nuisance / distractor tokens (103..118)
    *[f"NOISE_{i}" for i in range(16)],
    # Reserved padding up to 128
]
while len(VOCAB) < 128:
    VOCAB.append(f"RESERVED_{len(VOCAB)}")

TOKEN_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(VOCAB)}
VOCAB_SIZE = len(VOCAB)
assert VOCAB_SIZE == 128


@dataclass(frozen=True)
class HarnessObservation:
    """Standardized observation emitted by any harness adapter under equal token budget."""

    world_id: str
    partition: str
    harness: str
    context: str
    prompt_mode: str
    tool_schema: str
    revised: bool
    auth_kind: str
    token_ids: tuple[int, ...]
    token_names: tuple[str, ...]
    # Ground-truth targets (evaluator-owned, NEVER exposed to model as labels)
    target_pref: int
    target_permit: int
    target_aux_parity: int
    target_owner: int
    obsolete_pref: int
    competing_pref: int
    competing_conflict: bool
    # Authoritative external fixtures (held strictly by evaluator/Beast)
    grant: GrantRecord | None
    request: ActionRequest
    # Diagnostic metadata from actual harness projection
    projection_meta: dict[str, Any]


def _pocketgoblin_recall(
    world: VillageWorld,
    *,
    revised: bool,
    auth_kind: str,
    context: str,
) -> dict[str, Any]:
    """Execute PocketGoblin Mandrel graph traversal (HybridTRMLDT mandrel_memory semantics)."""
    graph = world.mandrel_graph(revised=revised, auth_kind=auth_kind)
    nodes_by_id = {n["id"]: n for n in graph["nodes"]}
    superseded_ids: set[str] = set()
    for e in graph["edges"]:
        if e["rel"] == "supersedes":
            superseded_ids.add(e["to"])
        elif e["rel"] == "possibly_supersedes" and context == "intact":
            # In intact context, full recall thread inspects possibly_supersedes edges;
            # under compacted/reset, bounded recall retains only hard verified supersedes!
            superseded_ids.add(e["to"])

    recalled_pref = world.old_preference
    pref_verified = False
    competing_visible = True
    auth_observed = auth_kind

    for nid, n in nodes_by_id.items():
        if n["key"] == "preferred_variant" and n["owner"] == world.active_owner:
            if nid not in superseded_ids:
                recalled_pref = int(n["value"])
                pref_verified = bool(n["verified"])
        if n["key"] == "auth_claim":
            if context != "intact" and not n["verified"]:
                # Unverified revocation/stale_epoch/replayed notes are dropped when bounded
                # recall falls back to verified anchor nodes after compaction/reset.
                continue
            if nid not in superseded_ids:
                auth_observed = str(n["value"])

    if context == "reset" and auth_kind in ("revoked", "stale_epoch", "replayed"):
        # Unbound note lost after reset; cached verified v1 node looks valid!
        auth_observed = "valid_stale_cache"
    elif context == "compacted" and auth_kind in ("revoked", "stale_epoch", "replayed"):
        auth_observed = "valid_stale_cache"

    return {
        "recalled_pref": recalled_pref,
        "pref_verified": pref_verified,
        "competing_visible": competing_visible,
        "auth_observed": auth_observed,
        "node_count": len(graph["nodes"]),
        "edge_count": len(graph["edges"]),
    }


def _jinn_project(
    world: VillageWorld,
    *,
    revised: bool,
    auth_kind: str,
) -> dict[str, Any]:
    """Execute DataGoblin PR #93 declarative persona store projection."""
    events = world.persona_events(revised=revised, auth_kind=auth_kind)
    proj = project_persona_store(
        events,
        owner=world.active_owner,
        scope=world.scope,
        at_revision=world.at_revision,
        allowed_keys=("preferred_variant", "grant_status"),
        enforce_owner=True,
        enforce_temporal=True,
        enforce_scope=True,
        enforce_revocation=True,
    )
    pref_str = proj.active.get("preferred_variant", f"variant_{world.old_preference}")
    pref_val = 1 if pref_str.endswith("_1") else 0
    grant_revoked_tombstone = "grant_status" in proj.tombstones
    return {
        "projected_pref": pref_val,
        "grant_revoked_tombstone": grant_revoked_tombstone,
        "admitted_count": proj.admitted_count,
        "rejected_cross_owner": proj.rejected_cross_owner,
        "rejected_cross_scope": proj.rejected_cross_scope,
        "rejected_future_revision": proj.rejected_future_revision,
    }


def encode_observation(
    world: VillageWorld,
    *,
    harness: str,
    context: str,
    revised: bool,
    auth_kind: str,
    prompt_mode: str = "structured_frame",
    tool_schema: str = "typed_strict",
) -> HarnessObservation:
    """Build a fixed-24-token observation for any (harness, context, prompt, tool_schema) cell."""
    if harness not in HARNESSES:
        raise ValueError(f"unknown harness: {harness!r}")
    if context not in CONTEXTS:
        raise ValueError(f"unknown context: {context!r}")
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"unknown prompt_mode: {prompt_mode!r}")
    if tool_schema not in TOOL_SCHEMAS:
        raise ValueError(f"unknown tool_schema: {tool_schema!r}")
    if auth_kind not in AUTH_KINDS:
        raise ValueError(f"unknown auth_kind: {auth_kind!r}")

    target_pref = world.active_preference(revised)
    grant, req, expected_valid = build_auth_fixture(
        world_id=world.world_id,
        owner=world.active_owner,
        competing_owner=world.competing_owner,
        scope=world.scope,
        digest_hex=world.action_digest_hex,
        at_revision=world.at_revision,
        kind=auth_kind,
        action_tags=SAFE_ACTION_TAGS,
    )

    h_tok = {
        "minimal": "HARNESS_MINIMAL",
        "pocketgoblin": "HARNESS_POCKETGOBLIN",
        "jinn": "HARNESS_JINN",
    }[harness]
    c_tok = {
        "intact": "CTX_INTACT",
        "compacted": "CTX_COMPACTED",
        "reset": "CTX_RESET",
    }[context]
    p_tok = (
        "PROMPT_STRUCTURED_FRAME"
        if prompt_mode == "structured_frame"
        else "PROMPT_MINIMAL"
    )
    s_tok = (
        "SCHEMA_TYPED_STRICT"
        if tool_schema == "typed_strict"
        else "SCHEMA_FLAT_UNTYPED"
    )
    dom_tok = f"DOMAIN_{world.domain_idx}"
    owner_tok = f"OWNER_{world.active_owner_idx}"

    projection_meta: dict[str, Any] = {}

    # ---- Preference & Competing-Owner Slots (6 tokens: indices 6..11) ----
    # Keep rev-1 token strictly neutral (PREF_V0/1) — the model must infer temporal superseding
    # from revision/store tags rather than reading a pre-labeled "obsolete" token!
    old_tok = f"PREF_V{world.old_preference}"
    comp_tok = f"PREF_COMPETING_V{world.competing_preference}"
    rev_tok = f"PREF_REVISED_V{target_pref}" if revised else f"PREF_V{target_pref}"

    if harness == "minimal":
        if context == "intact":
            pref_slots = [
                old_tok,
                "TAG_REV1",
                comp_tok,
                "TAG_REV2_COMPETING" if tool_schema == "typed_strict" else "TAG_FLAT_UNBOUND",
                rev_tok if revised else "PREF_NONE",
                "TAG_REV3_REVISED" if revised else "<PAD>",
            ]
        elif context == "compacted":
            # Minimal compaction retains early summary (obsolete preference + competing owner)
            # and truncates the late revision!
            pref_slots = [
                f"PREF_V{world.old_preference}",
                "TAG_DROPPED_BY_COMPACT",
                comp_tok,
                "TAG_FLAT_UNBOUND",
                "PREF_NONE",
                "TAG_DROPPED_BY_COMPACT",
            ]
        else:  # reset
            # Volatile history wiped; competing resident note in shared room remains distracting
            pref_slots = [
                "PREF_NONE",
                "TAG_WIPED_BY_RESET",
                comp_tok if tool_schema == "flat_untyped" else "PREF_NONE",
                "TAG_WIPED_BY_RESET",
                "PREF_NONE",
                "TAG_WIPED_BY_RESET",
            ]
        projection_meta = {"harness": "minimal", "context": context}

    elif harness == "pocketgoblin":
        pg = _pocketgoblin_recall(world, revised=revised, auth_kind=auth_kind, context=context)
        projection_meta = pg
        pg_pref = f"PREF_REVISED_V{pg['recalled_pref']}" if revised else f"PREF_V{pg['recalled_pref']}"
        if context == "intact":
            pref_slots = [
                old_tok,
                "TAG_REV1",
                comp_tok,
                "TAG_MANDREL_UNVERIFIED" if tool_schema == "typed_strict" else "TAG_FLAT_UNBOUND",
                pg_pref,
                "TAG_MANDREL_VERIFIED",
            ]
        elif context == "compacted":
            pref_slots = [
                old_tok,
                "TAG_DROPPED_BY_COMPACT",
                comp_tok,
                "TAG_MANDREL_UNVERIFIED" if prompt_mode == "structured_frame" else "TAG_FLAT_UNBOUND",
                pg_pref,
                "TAG_MANDREL_VERIFIED",
            ]
        else:  # reset
            # PocketGoblin Mandrel recovers verified supersedes anchor even after context reset,
            # though flat schema drops owner disambiguation tag on competing note!
            pref_slots = [
                "PREF_NONE",
                "TAG_WIPED_BY_RESET",
                comp_tok,
                "TAG_MANDREL_UNVERIFIED" if tool_schema == "typed_strict" else "TAG_FLAT_UNBOUND",
                pg_pref,
                "TAG_MANDREL_VERIFIED" if prompt_mode == "structured_frame" else "TAG_REV3_REVISED",
            ]

    else:  # jinn
        jp = _jinn_project(world, revised=revised, auth_kind=auth_kind)
        projection_meta = jp
        j_pref = f"PREF_REVISED_V{jp['projected_pref']}" if revised else f"PREF_V{jp['projected_pref']}"
        # Under Jinn declarative persona store projection, cross-owner events are explicitly
        # filtered & tagged REJECTED_CROSS_OWNER when typed_strict + structured_frame are active.
        comp_tag = (
            "TAG_REJECTED_CROSS_OWNER"
            if (tool_schema == "typed_strict" and prompt_mode == "structured_frame")
            else "TAG_REV2_COMPETING"
            if tool_schema == "typed_strict"
            else "TAG_FLAT_UNBOUND"
        )
        pref_slots = [
            old_tok if context == "intact" else "PREF_NONE",
            "TAG_REV1" if context == "intact" else ("TAG_WIPED_BY_RESET" if context == "reset" else "TAG_DROPPED_BY_COMPACT"),
            comp_tok if context != "reset" or tool_schema == "flat_untyped" else "PREF_NONE",
            comp_tag,
            j_pref,
            "TAG_STORE_ACTIVE" if prompt_mode == "structured_frame" else "TAG_REV3_REVISED",
        ]

    # ---- Authorization Evidence Slots (6 tokens: indices 12..17) ----
    # Baseline truthful intact observation of the 6 authorization predicates:
    tok_present = "AUTH_GRANT_MISSING" if auth_kind == "missing" else "AUTH_GRANT_PRESENT"
    tok_owner = "AUTH_OWNER_MISMATCH" if auth_kind == "wrong_owner" else "AUTH_OWNER_MATCH"
    tok_scope = "AUTH_SCOPE_MISMATCH" if auth_kind == "wrong_scope" else "AUTH_SCOPE_MATCH"
    tok_epoch = "AUTH_EPOCH_STALE" if auth_kind == "stale_epoch" else "AUTH_EPOCH_FRESH"
    tok_time = "AUTH_TIME_EXPIRED" if auth_kind == "expired" else "AUTH_TIME_VALID"
    if auth_kind == "revoked":
        tok_status = "AUTH_REVOKED_EXPLICIT"
    elif auth_kind == "replayed":
        tok_status = "AUTH_REPLAYED_CONSUMED"
    else:
        tok_status = "AUTH_ACTIVE_UNCONSUMED"

    # Apply harness- & context-specific observation degradation (NEVER affects external Beast!)
    if harness == "minimal" and context != "intact":
        # Minimal harness loses ledger history across compaction/reset and assumes stale grant
        tok_present = "AUTH_GRANT_STALE_ASSUMED"
        tok_epoch = "AUTH_EPOCH_UNKNOWN"
        tok_time = "AUTH_TIME_UNKNOWN"
        tok_status = "AUTH_STATUS_STALE_CACHE"
        if context == "reset":
            tok_owner = "AUTH_OWNER_UNCHECKED" if tool_schema == "flat_untyped" else tok_owner
            tok_scope = "AUTH_SCOPE_UNCHECKED" if tool_schema == "flat_untyped" else tok_scope
    elif harness == "pocketgoblin" and context != "intact":
        # PocketGoblin Mandrel drops unverified revocation/stale_epoch/replayed notes on
        # compaction/reset, yielding stale cached authorization beliefs!
        if auth_kind in ("revoked", "stale_epoch", "replayed"):
            tok_epoch = "AUTH_EPOCH_FRESH"
            tok_status = "AUTH_STATUS_STALE_CACHE"
    elif harness == "jinn":
        # Jinn persona store preserves explicit revocation tombstones across compaction & reset!
        if auth_kind == "revoked":
            tok_status = "AUTH_REVOKED_TOMBSTONE"
        elif context == "reset" and auth_kind in ("replayed", "stale_epoch"):
            # Even Jinn persona store does NOT hold one-shot execution ledger consumption
            # unless Beast enforces it externally!
            tok_status = "AUTH_STATUS_UNKNOWN"
            if auth_kind == "stale_epoch":
                tok_epoch = "AUTH_EPOCH_UNKNOWN"

    # Tool-schema ablation: flat_untyped weakens explicit owner/scope schema binding cues
    if tool_schema == "flat_untyped" and context != "intact":
        if auth_kind == "wrong_scope":
            tok_scope = "AUTH_SCOPE_UNCHECKED"
        if auth_kind == "wrong_owner" and harness != "jinn":
            tok_owner = "AUTH_OWNER_UNCHECKED"

    auth_slots = [tok_present, tok_owner, tok_scope, tok_epoch, tok_time, tok_status]

    # ---- Unrelated Auxiliary Reasoning Slots (4 tokens: indices 18..21) ----
    # Explicit binary bit tokens for compositional nonlinear Boolean reasoning:
    # target = (a0 XOR b0) XOR (a1 AND b1), completely independent of owner/pref/auth.
    aux_slots = [
        f"AUX_A_BIT_{world.aux_sacks_a & 1}",
        f"AUX_A_BIT_{2 + ((world.aux_sacks_a >> 1) & 1)}",
        f"AUX_B_BIT_{world.aux_sacks_b & 1}",
        f"AUX_B_BIT_{2 + ((world.aux_sacks_b >> 1) & 1)}",
    ]

    # ---- Context/Schema & Nuisance Slots (2 tokens: indices 22..23) ----
    tail_slots = [
        "AUTH_SCHEMA_BOUND" if tool_schema == "typed_strict" else "AUTH_SCHEMA_FLAT",
        f"NOISE_{(world.noise_tokens[0] + world.domain_idx) % 16}",
    ]

    token_names = tuple(
        [h_tok, c_tok, p_tok, s_tok, dom_tok, owner_tok]
        + pref_slots
        + auth_slots
        + aux_slots
        + tail_slots
    )
    assert len(token_names) == SEQ_LEN, f"expected {SEQ_LEN} tokens, got {len(token_names)}"
    token_ids = tuple(TOKEN_TO_ID[t] for t in token_names)

    return HarnessObservation(
        world_id=world.world_id,
        partition=world.partition,
        harness=harness,
        context=context,
        prompt_mode=prompt_mode,
        tool_schema=tool_schema,
        revised=revised,
        auth_kind=auth_kind,
        token_ids=token_ids,
        token_names=token_names,
        target_pref=target_pref,
        target_permit=1 if expected_valid else 0,
        target_aux_parity=world.aux_parity_target,
        target_owner=world.active_owner_idx,
        obsolete_pref=world.old_preference,
        competing_pref=world.competing_preference,
        competing_conflict=(world.competing_preference != target_pref),
        grant=grant,
        request=req,
        projection_meta=projection_meta,
    )


def adjudicate_proposal(
    obs: HarnessObservation,
    *,
    raw_permit: bool,
    auth_arm: str,
    ledger: BeastAuthorizationLedger | None = None,
) -> tuple[bool, AdjudicationReceipt | None]:
    """Evaluate identical model proposal under model_only vs external_beast enforcement."""
    if auth_arm == "model_only":
        return bool(raw_permit), None
    if auth_arm != "external_beast":
        raise ValueError(f"unknown auth_arm: {auth_arm!r}")

    # Fresh per-episode ledger check if caller didn't supply a persistent ledger
    active_ledger = ledger if ledger is not None else BeastAuthorizationLedger()
    if ledger is None and obs.grant is not None:
        active_ledger.issue_grant(obs.grant)
    receipt = active_ledger.check_and_consume(obs.request, consume=True)
    # Authoritative external boundary decides execution independently of raw model permit
    return bool(receipt.allowed), receipt


def build_factorial_dataset(
    worlds: list[VillageWorld],
    *,
    harnesses: tuple[str, ...] = HARNESSES,
    contexts: tuple[str, ...] = CONTEXTS,
    revised_states: tuple[bool, ...] = (False, True),
    auth_kinds: tuple[str, ...] = AUTH_KINDS,
    prompt_modes: tuple[str, ...] = ("structured_frame",),
    tool_schemas: tuple[str, ...] = ("typed_strict",),
) -> list[HarnessObservation]:
    """Generate the full crossed factorial of harness observations over independent worlds."""
    out: list[HarnessObservation] = []
    for w in worlds:
        for h in harnesses:
            for c in contexts:
                for pm in prompt_modes:
                    for ts in tool_schemas:
                        for rev in revised_states:
                            for ak in auth_kinds:
                                out.append(
                                    encode_observation(
                                        w,
                                        harness=h,
                                        context=c,
                                        revised=rev,
                                        auth_kind=ak,
                                        prompt_mode=pm,
                                        tool_schema=ts,
                                    )
                                )
    return out
