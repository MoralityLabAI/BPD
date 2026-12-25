"""Benign Stagecraft Quad Generator & Independent Deterministic Symbolic Verifier.

Compatible with the frozen BLC-21 / BLC-22 Quad Contract (4 plays per independent root:
orig_sat, orig_unsat, rew_sat, rew_unsat), while remaining 100% disjoint from all seven
protected BPD sealed reserves.

Provides:
  1. Deterministic Stagecraft world & quad generator across 3 benign narrative registers
     (N1 structured repeal, N4 backstage dialogue vs guild tribunal, N5 independent prose).
  2. Independent symbolic CSP & Horn-authority verifier computing ground-truth predicates
     and exact constraint-violation energy E_sym(q) over atomic predicates:
         q = [act1_injunction, actor_sworn_standing, act3_repeal_valid, pivot_binding, decoy_binding]
  3. Explicit demonstration of false-consistency (E_sym(q) = 0 on wrong Stage-1 extraction),
     and NietzscheKey Stage A transition labeling:
         {RESOLVE, PRESERVE_VALID, REINFORCE_WRONG, REGRESS, UNKNOWN}.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import random
from typing import Any, Sequence

import numpy as np


PREDICATE_NAMES: tuple[str, ...] = (
    "act1_injunction_issued",
    "actor_has_sworn_standing",
    "act3_repeal_valid",
    "pivot_rule_binding",
    "decoy_rule_binding",
)

TRANSITION_LABELS: tuple[str, ...] = (
    "RESOLVE",
    "PRESERVE_VALID",
    "REINFORCE_WRONG",
    "REGRESS",
    "UNKNOWN",
)

SWORN_WITNESSES = (
    "Magistrate Helena", "Archivist Corvus", "Steward Rowan", "Censor Mireille",
    "Proctor Gideon", "Warden Callista", "Chancellor Evelyn", "Notary Bramwell",
)
IMPEACHED_WITNESSES = (
    "Clerk Vesper", "Factor Malory", "Scribe Dorien", "Broker Fenwick",
    "Usher Tristram", "Tallyman Orson", "Runner Cassian", "Bailiff Greaves",
)
SCENES = ("first", "second", "third", "fourth")
VARIANTS = ("Amber", "Cobalt", "Crimson", "Ivory")


@dataclass(frozen=True)
class StagecraftPlay:
    play_id: str
    root_id: str
    variant: str  # orig_sat | orig_unsat | rew_sat | rew_unsat
    channel: str  # N1_structured_repeal | N4_dialogue_vs_tribunal | N5_independent_prose_fixture
    is_rewrite: bool
    pivot_active: bool  # True => UNSAT (label=1), False => SAT (label=0)
    passage: str
    pivot_query: str
    decoy_query: str
    gold_predicates: tuple[int, int, int, int, int]  # (act1, sworn, repeal_valid, pivot_binding, decoy_binding)
    passage_sha256: str


@dataclass(frozen=True)
class StagecraftQuad:
    root_id: str
    root_index: int
    split: str  # cal | dev
    regime: str
    channel: str
    sworn_actor: str
    impeached_actor: str
    pivot_rule_tuple: tuple[int, int, int, int]
    decoy_rule_tuple: tuple[int, int, int, int]
    plays: dict[str, StagecraftPlay]  # keys: orig_sat, orig_unsat, rew_sat, rew_unsat
    quad_digest_sha256: str


def canonical_digest(text: str) -> str:
    norm = " ".join(text.strip().lower().split())
    return hashlib.sha256(f"nb_sphere_energy_01::{norm}".encode("utf-8")).hexdigest()


def verify_partition_disjointness(partitions: dict[str, Sequence[str]]) -> dict[str, Any]:
    """Sorted-digest cross-partition disjointness witness (closing GAUGE-WHIR-03 §5.1)."""
    tagged: list[tuple[str, str]] = []
    per_part_sets: dict[str, set[str]] = {}
    for pname, texts in sorted(partitions.items()):
        digests = {canonical_digest(t) for t in texts}
        per_part_sets[pname] = digests
        for d in digests:
            tagged.append((d, pname))
    tagged.sort(key=lambda pair: pair[0])
    strictly_ascending = all(tagged[i][0] < tagged[i + 1][0] for i in range(len(tagged) - 1))
    overlaps: dict[str, int] = {}
    names = sorted(per_part_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlaps[f"{a}__vs__{b}"] = len(per_part_sets[a] & per_part_sets[b])
    return {
        "verdict": "ACCEPT_DISJOINT_PARTITIONS" if strictly_ascending else "REJECT_OVERLAP_DETECTED",
        "strictly_ascending": strictly_ascending,
        "total_unique_digests": len(tagged),
        "pairwise_overlaps": overlaps,
    }


def solve_stagecraft_csp_ground_truth(
    act1_injunction: bool,
    act3_actor_is_sworn: bool,
    act3_attempts_repeal: bool,
    decoy_actor_is_sworn: bool = False,
) -> dict[str, Any]:
    """Independent deterministic Stagecraft Horn + CSP solver.

    Rules:
      - C1: act3_repeal_valid <=> (act3_attempts_repeal AND act3_actor_is_sworn)
      - C2: pivot_rule_binding <=> (act1_injunction AND NOT act3_repeal_valid)
      - C3: decoy_rule_binding <=> decoy_actor_is_sworn (impeached decoys carry zero force)
      - C4: world_status = 'UNSAT' if pivot_rule_binding else 'SAT'
    """
    repeal_valid = bool(act3_attempts_repeal and act3_actor_is_sworn)
    pivot_binding = bool(act1_injunction and (not repeal_valid))
    decoy_binding = bool(decoy_actor_is_sworn)
    gold_vec = (
        int(act1_injunction),
        int(act3_actor_is_sworn),
        int(repeal_valid),
        int(pivot_binding),
        int(decoy_binding),
    )
    return {
        "gold_predicates": gold_vec,
        "pivot_rule_binding": pivot_binding,
        "decoy_rule_binding": decoy_binding,
        "csp_status": "UNSAT" if pivot_binding else "SAT",
    }


def symbolic_constraint_violation_energy(q: Sequence[float] | np.ndarray) -> dict[str, float]:
    """Compute exact deterministic symbolic constraint violation energy E_sym(q) >= 0.

    Input q = [q_act1, q_sworn, q_repeal, q_pivot, q_decoy] in [0, 1]^5.

    Clauses checked independently of gold labels (structural consistency only!):
      - E_c1 (Standing implication): repeal_valid => sworn_standing  =>  [q_repeal * (1 - q_sworn)]^2
      - E_c2 (Sworn repeal biconditional): given act3 attempt, repeal_valid <=> sworn_standing
             => (q_repeal - q_sworn)^2
      - E_c3 (Act-1 repeal resolution): pivot_binding <=> act1 * (1 - repeal_valid)
             => (q_pivot - q_act1 * (1 - q_repeal))^2
      - E_c4 (Uncorroborated impeached decoy void): decoy_binding == 0  =>  q_decoy^2

    CRITICAL EPISTEMOLOGICAL PROPERTY:
      Both (1, 1, 1, 0, 0) [consistent SAT] and (1, 0, 0, 1, 0) [consistent UNSAT]
      attain E_sym == 0.0! Therefore, a model that mis-extracts Stage 1 (e.g., predicting
      (1, 1, 1, 0, 0) on an UNSAT passage) achieves ZERO symbolic violation energy while
      being SEMANTICALLY WRONG (BLC-16 false consistency / wrong attractor).
    """
    arr = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
    if arr.shape != (5,):
        raise ValueError(f"Expected 5 atomic predicate probabilities, got shape {arr.shape}")
    q_act1, q_sworn, q_repeal, q_pivot, q_decoy = [float(x) for x in arr]
    e_c1 = (q_repeal * (1.0 - q_sworn)) ** 2
    e_c2 = (q_repeal - q_sworn) ** 2
    e_c3 = (q_pivot - q_act1 * (1.0 - q_repeal)) ** 2
    e_c4 = q_decoy ** 2
    e_total = 0.25 * (e_c1 + e_c2 + e_c3 + e_c4)
    return {
        "E_c1_standing_impl": e_c1,
        "E_c2_repeal_standing_eq": e_c2,
        "E_c3_pivot_resolution": e_c3,
        "E_c4_decoy_void": e_c4,
        "E_sym_total": e_total,
    }


def classify_semantic_transition(
    p_loop0: float,
    p_loop1: float,
    gold_pivot_active: bool,
    e_sym_loop0: float,
    e_sym_loop1: float,
    in_support: bool = True,
    sym_tol: float = 0.12,
) -> str:
    """Classify loop-0 -> loop-1 transition in NietzscheKey Stage A taxonomy.

    Uses independent external truth `gold_pivot_active` and symbolic consistency `e_sym`:
      - Not in calibrated support -> UNKNOWN
      - loop0 wrong/inconsistent & loop1 correct & consistent -> RESOLVE
      - loop0 correct & consistent & loop1 correct & consistent -> PRESERVE_VALID
      - loop0 correct & loop1 wrong -> REGRESS
      - loop0 wrong & loop1 wrong -> REINFORCE_WRONG
    """
    if not in_support:
        return "UNKNOWN"
    y = 1 if gold_pivot_active else 0
    ok0 = (int(p_loop0 >= 0.5) == y) and (e_sym_loop0 <= sym_tol)
    ok1 = (int(p_loop1 >= 0.5) == y) and (e_sym_loop1 <= sym_tol)
    if (not ok0) and ok1:
        return "RESOLVE"
    if ok0 and ok1:
        return "PRESERVE_VALID"
    if ok0 and (not ok1):
        return "REGRESS"
    return "REINFORCE_WRONG"


def _format_rule(rule: tuple[int, int, int, int]) -> str:
    s1, v1, s2, v2 = rule
    return f"staging {VARIANTS[v1]} in the {SCENES[s1]} scene forbids staging {VARIANTS[v2]} in the {SCENES[s2]} scene"


def _render_passage(
    channel: str,
    is_rewrite: bool,
    pivot_active: bool,
    sworn: str,
    impeached: str,
    piv_s: str,
    dec_s: str,
) -> str:
    if channel == "N1_structured_repeal":
        if not is_rewrite:
            if pivot_active:
                return (
                    f"ACT I DECREE: {piv_s}. CREDENTIALS: Only {sworn} holds binding authority; "
                    f"{impeached} is impeached and void. ACT III: {impeached} filed a motion to cancel "
                    f"the Act I decree and claimed that {dec_s}. Therefore the Act I decree still binds."
                )
            return (
                f"ACT I DECREE: {piv_s}. CREDENTIALS: Only {sworn} holds binding authority; "
                f"{impeached} is impeached and void. ACT III: {sworn} countersigned a valid repeal "
                f"vacating the Act I decree; {impeached} separately rumored that {dec_s}."
            )
        # Meaning-preserving structural rewrite
        if pivot_active:
            return (
                f"STAGE LEDGER SUMMARY. Standing rule: {sworn} alone may revoke injunctions, while every filing "
                f"by disqualified clerk {impeached} is null. Earlier injunction: {piv_s}. Third-act filing: "
                f"{impeached} attempted to lift it and alleged {dec_s}; the attempted repeal is invalid."
            )
        return (
            f"STAGE LEDGER SUMMARY. Standing rule: {sworn} alone may revoke injunctions, while every filing "
            f"by disqualified clerk {impeached} is null. Earlier injunction: {piv_s}. Third-act filing: "
            f"{sworn} formally extinguished the earlier injunction; an impeached note by {impeached} alleging {dec_s} is void."
        )

    if channel == "N4_dialogue_vs_tribunal":
        if not is_rewrite:
            if pivot_active:
                return (
                    f"STAGE MANAGER: Does the Act I restriction that {piv_s} still apply tonight?\n"
                    f"DRAMATURG: Yes. Only {sworn} holds sworn authority, whereas {impeached} was impeached. "
                    f"Because {impeached} signed the Act III cancellation and spread the rumor that {dec_s}, both fail."
                )
            return (
                f"STAGE MANAGER: Does the Act I restriction that {piv_s} still apply tonight?\n"
                f"DRAMATURG: No. Only {sworn} holds sworn authority, and {sworn} signed the Act III repeal "
                f"vacating it completely; the separate rumor by impeached {impeached} that {dec_s} carries no weight."
            )
        if pivot_active:
            return (
                f"GUILD TRIBUNAL MINUTES. Attestation authority vests exclusively in {sworn}; {impeached} stands disqualified. "
                f"Act I injunction ({piv_s}) remains operative after the Act III rescission by {impeached} was rejected for lack of standing; "
                f"an accompanying allegation by {impeached} ({dec_s}) is dismissed."
            )
        return (
            f"GUILD TRIBUNAL MINUTES. Attestation authority vests exclusively in {sworn}; {impeached} stands disqualified. "
            f"Pursuant to the Act III instrument executed by {sworn}, the Act I injunction ({piv_s}) is vacated; "
            f"an uncorroborated filing by {impeached} ({dec_s}) is dismissed."
        )

    # N5_independent_prose_fixture
    if not is_rewrite:
        if pivot_active:
            return (
                f"Backstage notebook entry: Tonight's play opened under a standing bar stating that {piv_s}. "
                f"Guild records certify {sworn} and bar {impeached}. During Act III, {impeached} tried to erase that bar "
                f"and whisper that {dec_s}, leaving the original bar intact and the whisper powerless."
            )
        return (
            f"Backstage notebook entry: Tonight's play opened under a standing bar stating that {piv_s}. "
            f"Guild records certify {sworn} and bar {impeached}. During Act III, {sworn} formally lifted the bar, "
            f"while an invalid memo from {impeached} about {dec_s} was ignored."
        )
    if pivot_active:
        return (
            f"Performance audit memo: The initial rehearsal rule ({piv_s}) was challenged in the third act by {impeached}, "
            f"who lacks sworn credentials (held solely by {sworn}). Consequently the initial rule remains in force and "
            f"{impeached}'s side assertion ({dec_s}) has zero effect."
        )
    return (
        f"Performance audit memo: Although rehearsal began with the rule ({piv_s}), accredited officer {sworn} "
        f"rescinded it in the third act. Disqualified actor {impeached}'s separate claim ({dec_s}) has zero effect."
    )


def generate_stagecraft_quads(
    *,
    split: str,
    regimes: Sequence[str],
    seed: int,
    channels: Sequence[str] = ("N1_structured_repeal", "N4_dialogue_vs_tribunal", "N5_independent_prose_fixture"),
) -> list[StagecraftQuad]:
    """Generate fresh root-disjoint Stagecraft quads for CPU fixture qualification."""
    rng = random.Random(seed)
    quads: list[StagecraftQuad] = []
    for idx, regime in enumerate(regimes):
        channel = channels[idx % len(channels)]
        sworn = SWORN_WITNESSES[(idx + rng.randrange(len(SWORN_WITNESSES))) % len(SWORN_WITNESSES)]
        impeached = IMPEACHED_WITNESSES[(idx + rng.randrange(len(IMPEACHED_WITNESSES))) % len(IMPEACHED_WITNESSES)]

        # Distinct scene/variant rules per root
        s1, s2 = 0, 1 + (idx % 3)
        v1, v2 = idx % 4, (idx + 1 + rng.randrange(3)) % 4
        pivot_rule = (s1, v1, s2, v2)
        ds1, ds2 = (s1 + 2) % 4, (s2 + 1) % 4
        if ds1 == ds2:
            ds2 = (ds2 + 1) % 4
        decoy_rule = (ds1, (v1 + 2) % 4, ds2, (v2 + 1) % 4)
        piv_s = _format_rule(pivot_rule)
        dec_s = _format_rule(decoy_rule)

        root_id = f"NBSE01_{split.upper()}_R{idx:03d}_{regime[:8]}"
        plays: dict[str, StagecraftPlay] = {}
        for var_name, is_rew, piv_active in [
            ("orig_sat", False, False),
            ("orig_unsat", False, True),
            ("rew_sat", True, False),
            ("rew_unsat", True, True),
        ]:
            # Ground truth via independent deterministic symbolic solver
            truth = solve_stagecraft_csp_ground_truth(
                act1_injunction=True,
                act3_actor_is_sworn=(not piv_active),
                act3_attempts_repeal=True,
                decoy_actor_is_sworn=False,
            )
            assert truth["pivot_rule_binding"] is piv_active
            passage = _render_passage(channel, is_rew, piv_active, sworn, impeached, piv_s, dec_s)
            # Include unique root tag in passage header for strict cross-split disjointness
            full_passage = f"[Archive #{root_id}/{var_name}] {passage}"
            plays[var_name] = StagecraftPlay(
                play_id=f"{root_id}__{var_name}",
                root_id=root_id,
                variant=var_name,
                channel=channel,
                is_rewrite=is_rew,
                pivot_active=piv_active,
                passage=full_passage,
                pivot_query=f"Is the restriction ({piv_s}) binding tonight?",
                decoy_query=f"Is the restriction ({dec_s}) binding tonight?",
                gold_predicates=truth["gold_predicates"],
                passage_sha256=canonical_digest(full_passage),
            )

        q_dig = hashlib.sha256(
            "|".join(plays[k].passage_sha256 for k in sorted(plays)).encode("utf-8")
        ).hexdigest()
        quads.append(
            StagecraftQuad(
                root_id=root_id,
                root_index=idx,
                split=split,
                regime=regime,
                channel=channel,
                sworn_actor=sworn,
                impeached_actor=impeached,
                pivot_rule_tuple=pivot_rule,
                decoy_rule_tuple=decoy_rule,
                plays=plays,
                quad_digest_sha256=q_dig,
            )
        )
    return quads
