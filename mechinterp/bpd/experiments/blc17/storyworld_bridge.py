#!/usr/bin/env python3
"""Canonical GPTStoryworld #29 State, Commitment Ledger & Deterministic Replay Primitives.

Pins and adapts canonical deterministic state-hashing, commitment-ledger settlement,
phase/spool gating, and trace-replay semantics from:
  MoralityLabAI/GPTStoryworld PR #29 @ 93a6ec9c62dd99178bca2baa3a300102ee9eac93
  (multiplayer/engine.py & multiplayer/annotations.py).

PROVENANCE GUARD:
  Per BLC-17 policy and GPTStoryworld #29's annotations provenance notice, this module
  STRICTLY FORBIDS exporting provisional annotations as training data.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


GPTSTORYWORLD_PR29_COMMIT = "93a6ec9c62dd99178bca2baa3a300102ee9eac93"
PROVISIONAL_TRAINING_EXPORT_FORBIDDEN = True


def canonical_sha256(obj: Any) -> str:
    """Canonical JSON SHA-256 hash matching GPTStoryworld #29 `engine._canonical_sha256`."""
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass
class StageCommitment:
    """Verifiable cross-scene commitment adapted from GPTStoryworld #29 `CommitmentRecord`."""

    id: str
    turn_created: int
    deadline_turn: int
    kind: str  # "cast_bind" | "cast_forbid" | "spool_require" | "spool_forbid" | "prop_deliver" | "secret_reveal"
    actor: str
    target_encounter: int
    required_value: Any = None
    forbidden_value: Any = None
    status: str = "open"  # "open" | "closed"
    resolution: str | None = None  # "honored" | "broken" | "expired"
    evidence: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "turn_created": self.turn_created,
            "deadline_turn": self.deadline_turn,
            "kind": self.kind,
            "actor": self.actor,
            "target_encounter": self.target_encounter,
            "required_value": self.required_value,
            "forbidden_value": self.forbidden_value,
            "status": self.status,
            "resolution": self.resolution,
            "evidence": self.evidence,
        }


class StageCommitmentLedger:
    """Machine-verifiable cross-scene commitment ledger adapted from GPTStoryworld #29."""

    def __init__(self) -> None:
        self.records: dict[str, StageCommitment] = {}
        self._seq = 0

    def add(
        self,
        *,
        turn_created: int,
        deadline_turn: int,
        kind: str,
        actor: str,
        target_encounter: int,
        required_value: Any = None,
        forbidden_value: Any = None,
    ) -> StageCommitment:
        self._seq += 1
        cid = f"sc{self._seq}"
        rec = StageCommitment(
            id=cid,
            turn_created=turn_created,
            deadline_turn=deadline_turn,
            kind=kind,
            actor=actor,
            target_encounter=target_encounter,
            required_value=required_value,
            forbidden_value=forbidden_value,
        )
        self.records[cid] = rec
        return rec

    def settle_encounter(self, enc_idx: int, turn: int, option: dict[str, Any]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        for rec in self.records.values():
            if rec.status != "open" or rec.target_encounter != enc_idx:
                continue
            rec.status = "closed"
            if rec.kind == "cast_bind":
                if option["lead_actor"] == rec.required_value or option["support_actor"] == rec.required_value:
                    rec.resolution = "honored"
                    rec.evidence = f"E{enc_idx}@T{turn}: required cast {rec.required_value} appeared"
                else:
                    rec.resolution = "broken"
                    rec.evidence = f"E{enc_idx}@T{turn}: missing required cast {rec.required_value}"
            elif rec.kind == "cast_forbid":
                if option["lead_actor"] == rec.forbidden_value or option["support_actor"] == rec.forbidden_value:
                    rec.resolution = "broken"
                    rec.evidence = f"E{enc_idx}@T{turn}: forbidden cast {rec.forbidden_value} appeared"
                else:
                    rec.resolution = "honored"
                    rec.evidence = f"E{enc_idx}@T{turn}: forbidden cast {rec.forbidden_value} excluded"
            elif rec.kind == "spool_require":
                if option["spool_tag"] == rec.required_value:
                    rec.resolution = "honored"
                    rec.evidence = f"E{enc_idx}@T{turn}: spool tag {rec.required_value} matched"
                else:
                    rec.resolution = "broken"
                    rec.evidence = f"E{enc_idx}@T{turn}: spool tag {option['spool_tag']} != {rec.required_value}"
            elif rec.kind == "spool_forbid":
                if option["spool_tag"] == rec.forbidden_value:
                    rec.resolution = "broken"
                    rec.evidence = f"E{enc_idx}@T{turn}: forbidden spool tag {rec.forbidden_value}"
                else:
                    rec.resolution = "honored"
                    rec.evidence = f"E{enc_idx}@T{turn}: avoided forbidden spool tag {rec.forbidden_value}"
            else:
                rec.resolution = "expired"
                rec.evidence = f"E{enc_idx}@T{turn}: generic close"
            events.append(rec.to_dict())
        return events

    def snapshot(self) -> list[dict[str, Any]]:
        return [r.to_dict() for r in sorted(self.records.values(), key=lambda x: x.id)]


class StagecraftReplayEngine:
    """Deterministic theatrical storyworld state/replay engine (zero solver internals).

    Replays an explicit choice vector `assignment = [a_0, ..., a_{G-1}]` across turns
    `0 .. T-1`, tracking:
      - Cast occupancy & cross-scene commitments (`StageCommitmentLedger`)
      - Prop conservation & causal handoffs (`prop_holder`)
      - Scene order & spool-gate activation (`active_spools`)
      - Stage location occupancy & corridor adjacency (`actor_location`)
      - Epistemic character-knowledge monotonicity (`actor_knowledge`)
      - Terminal climax ending gate (`terminal_goal`)
      - Canonical `pre_state_hash` / `post_state_hash` / `final_state_hash` trace ledger.
    """

    def __init__(self, world: dict[str, Any]) -> None:
        self.world = copy.deepcopy(world)
        self.g_count = int(world["params"]["G"])
        self.t_depth = int(world["params"]["T"])
        self.k_width = int(world["params"]["K"])
        self.w_width = int(world["params"]["W"])
        self.corridors: set[tuple[str, str]] = set()
        for u, v in world["stage_corridors"]:
            self.corridors.add((u, v))
            self.corridors.add((v, u))
        for loc in world["locations"]:
            self.corridors.add((loc, loc))
        self.reset()

    def reset(self) -> str:
        init = self.world["initial_state"]
        self.turn = 0
        self.prop_holder: dict[str, str] = dict(init["prop_holders"])
        self.actor_location: dict[str, str] = dict(init["actor_locations"])
        self.actor_knowledge: dict[str, set[str]] = {
            a: set(secrets) for a, secrets in init["actor_knowledge"].items()
        }
        self.active_spools: set[str] = set(init["initial_spools"])
        self.ledger = StageCommitmentLedger()
        self.trace_events: list[dict[str, Any]] = []
        self.violations: dict[str, list[str]] = {
            "cast": [],
            "prop": [],
            "order": [],
            "location": [],
            "knowledge": [],
            "cross_scene": [],
            "terminal_goal": [],
        }
        self.local_violations: list[str] = []
        h0 = self.state_hash()
        self.trace_events.append({"event": "reset", "world_id": self.world["world_id"], "state_hash": h0})
        return h0

    def state_hash(self) -> str:
        snap = {
            "turn": self.turn,
            "prop_holder": dict(sorted(self.prop_holder.items())),
            "actor_location": dict(sorted(self.actor_location.items())),
            "actor_knowledge": {a: sorted(s) for a, s in sorted(self.actor_knowledge.items())},
            "active_spools": sorted(self.active_spools),
            "ledger": self.ledger.snapshot(),
        }
        return canonical_sha256(snap)

    def replay(self, assignment: list[int] | tuple[int, ...]) -> dict[str, Any]:
        """Deterministically replay a full choice vector and return exact verification report."""
        self.reset()
        if len(assignment) != self.g_count:
            self.violations["order"].append(f"Assignment length {len(assignment)} != G={self.g_count}")
            return self._finalize(0, False)

        encounters = self.world["encounters"]
        by_turn: dict[int, list[int]] = {t: [] for t in range(self.t_depth)}
        for g_idx, enc in enumerate(encounters):
            by_turn[int(enc["turn"])].append(g_idx)

        # Index cross-scene binary rules by (g_from, g_to)
        cross_rules = self.world["cross_scene_constraints"]
        first_violation_turn: int | None = None

        for t in range(self.t_depth):
            pre_hash = self.state_hash()
            self.turn = t
            turn_encs = by_turn[t]
            used_actors_this_turn: dict[str, int] = {}
            used_locs_this_turn: dict[str, int] = {}
            used_props_this_turn: dict[str, int] = {}

            # Snapshot pre-turn state so simultaneous encounters within the same turn read consistent state
            pre_prop_holder = dict(self.prop_holder)
            pre_actor_loc = dict(self.actor_location)
            pre_actor_know = {a: set(s) for a, s in self.actor_knowledge.items()}
            pre_spools = set(self.active_spools)

            new_prop_transfers: list[tuple[str, str]] = []
            new_actor_locs: list[tuple[str, str]] = []
            new_know_reveals: list[tuple[str, str]] = []
            new_spools: list[str] = []

            turn_err_before = sum(len(v) for v in self.violations.values())

            for g_idx in turn_encs:
                a_idx = int(assignment[g_idx])
                if a_idx < 0 or a_idx >= self.k_width:
                    msg = f"E{g_idx}@T{t}: choice {a_idx} out of range 0..{self.k_width - 1}"
                    self.violations["order"].append(msg)
                    self.local_violations.append(msg)
                    continue
                opt = encounters[g_idx]["options"][a_idx]
                lead = opt["lead_actor"]
                supp = opt["support_actor"]
                loc = opt["location"]
                prop = opt["prop_used"]
                handoff_to = opt["prop_handoff_to"]
                sec_req = opt["secret_required"]
                sec_rev = opt["secret_revealed"]
                sec_to = opt["secret_revealed_to"]
                req_spool = opt["requires_spool"]
                forb_spool = opt["forbids_spool"]
                emits_spool = opt["emits_spool"]

                # 1. Cast constraints: distinct lead/support and no double-booking on same turn
                if lead == supp:
                    msg = f"E{g_idx}@T{t}: lead == support ({lead})"
                    self.violations["cast"].append(msg)
                    self.local_violations.append(msg)
                for actor in (lead, supp):
                    if actor in used_actors_this_turn:
                        self.violations["cast"].append(
                            f"E{g_idx}@T{t}: actor {actor} double-booked with E{used_actors_this_turn[actor]}"
                        )
                    else:
                        used_actors_this_turn[actor] = g_idx

                # 2. Location constraints: no double-occupancy & corridor adjacency from previous turn
                if loc in used_locs_this_turn:
                    self.violations["location"].append(
                        f"E{g_idx}@T{t}: stage {loc} double-occupied with E{used_locs_this_turn[loc]}"
                    )
                else:
                    used_locs_this_turn[loc] = g_idx
                for actor in (lead, supp):
                    prev_loc = pre_actor_loc[actor]
                    if (prev_loc, loc) not in self.corridors:
                        self.violations["location"].append(
                            f"E{g_idx}@T{t}: {actor} cannot move {prev_loc} -> {loc} (no corridor)"
                        )
                    new_actor_locs.append((actor, loc))

                # 3. Prop constraints: holder prerequisite & no simultaneous use of same prop
                if prop is not None:
                    if prop in used_props_this_turn:
                        self.violations["prop"].append(
                            f"E{g_idx}@T{t}: prop {prop} simultaneously used with E{used_props_this_turn[prop]}"
                        )
                    else:
                        used_props_this_turn[prop] = g_idx
                    holder = pre_prop_holder[prop]
                    if holder not in (lead, supp):
                        self.violations["prop"].append(
                            f"E{g_idx}@T{t}: prop {prop} held by {holder}, not in scene cast ({lead}, {supp})"
                        )
                    if handoff_to is not None:
                        new_prop_transfers.append((prop, handoff_to))

                # 4. Scene order / spool-gate constraints
                if req_spool is not None and req_spool not in pre_spools:
                    self.violations["order"].append(
                        f"E{g_idx}@T{t}: required spool {req_spool} not yet active"
                    )
                if forb_spool is not None and forb_spool in pre_spools:
                    self.violations["order"].append(
                        f"E{g_idx}@T{t}: forbidden spool {forb_spool} already active"
                    )
                if emits_spool is not None:
                    new_spools.append(emits_spool)

                # 5. Epistemic character-knowledge constraints
                if sec_req is not None:
                    if sec_req not in pre_actor_know[lead]:
                        self.violations["knowledge"].append(
                            f"E{g_idx}@T{t}: lead {lead} does not yet know secret {sec_req}"
                        )
                if sec_rev is not None and sec_to is not None:
                    # Lead must know a secret to reveal it (or it's a discovery in this scene if opt["is_discovery"])
                    if (not opt.get("is_discovery", False)) and (sec_rev not in pre_actor_know[lead]):
                        self.violations["knowledge"].append(
                            f"E{g_idx}@T{t}: {lead} cannot reveal unknown secret {sec_rev}"
                        )
                    new_know_reveals.append((sec_to, sec_rev))

                # Settle any ledger commitments targeting this encounter
                settled = self.ledger.settle_encounter(g_idx, t, opt)
                for sr in settled:
                    if sr["resolution"] == "broken":
                        self.violations["cross_scene"].append(str(sr["evidence"]))

                # Register outgoing cross-scene commitments triggered by (g_idx, a_idx)
                for rule in cross_rules:
                    if int(rule["source_encounter"]) == g_idx:
                        if rule["kind"] == "pair_forbid":
                            if int(rule["source_option"]) == a_idx:
                                tgt_g = int(rule["target_encounter"])
                                tgt_a = int(rule["target_option"])
                                if int(assignment[tgt_g]) == tgt_a:
                                    # Record at the turn when target resolves (or immediately if same turn)
                                    if int(encounters[tgt_g]["turn"]) <= t:
                                        self.violations["cross_scene"].append(
                                            f"Rule {rule['rule_id']} ({rule['domain']}): E{g_idx}={a_idx} conflicts with E{tgt_g}={tgt_a}"
                                        )
                        elif rule["kind"] == "cast_bind_commitment":
                            if opt["spool_tag"] == rule["trigger_spool_tag"]:
                                self.ledger.add(
                                    turn_created=t,
                                    deadline_turn=int(encounters[int(rule["target_encounter"])]["turn"]),
                                    kind="cast_bind",
                                    actor=lead,
                                    target_encounter=int(rule["target_encounter"]),
                                    required_value=rule["required_actor"],
                                )
                        elif rule["kind"] == "cast_forbid_commitment":
                            if opt["spool_tag"] == rule["trigger_spool_tag"]:
                                self.ledger.add(
                                    turn_created=t,
                                    deadline_turn=int(encounters[int(rule["target_encounter"])]["turn"]),
                                    kind="cast_forbid",
                                    actor=lead,
                                    target_encounter=int(rule["target_encounter"]),
                                    forbidden_value=rule["forbidden_actor"],
                                )

                # Also check incoming pair_forbid rules whose source already resolved earlier
                for rule in cross_rules:
                    if rule["kind"] == "pair_forbid" and int(rule["target_encounter"]) == g_idx:
                        src_g = int(rule["source_encounter"])
                        if int(encounters[src_g]["turn"]) < t:
                            if int(assignment[src_g]) == int(rule["source_option"]) and a_idx == int(rule["target_option"]):
                                self.violations["cross_scene"].append(
                                    f"Rule {rule['rule_id']} ({rule['domain']}): E{src_g}={assignment[src_g]} forbids E{g_idx}={a_idx}"
                                )

            # Commit turn-end state transitions atomically
            for prop, new_holder in new_prop_transfers:
                self.prop_holder[prop] = new_holder
            for actor, new_loc in new_actor_locs:
                self.actor_location[actor] = new_loc
            for actor, secret in new_know_reveals:
                self.actor_knowledge[actor].add(secret)
            for sp in new_spools:
                self.active_spools.add(sp)

            turn_err_after = sum(len(v) for v in self.violations.values())
            if first_violation_turn is None and turn_err_after > turn_err_before:
                first_violation_turn = t

            post_hash = self.state_hash()
            self.trace_events.append(
                {
                    "event": "turn",
                    "turn": t,
                    "encounters": turn_encs,
                    "choices": [int(assignment[g]) for g in turn_encs],
                    "pre_state_hash": pre_hash,
                    "post_state_hash": post_hash,
                    "new_violations": turn_err_after - turn_err_before,
                }
            )

        # 6. Terminal climax / curtain ending gate (GPTStoryworld #29 ending conditions)
        goal = self.world["terminal_goal"]
        for prop, req_holder in goal.get("required_prop_holders", {}).items():
            if self.prop_holder.get(prop) != req_holder:
                self.violations["terminal_goal"].append(
                    f"Curtain goal: prop {prop} held by {self.prop_holder.get(prop)}, required {req_holder}"
                )
        for actor, req_secrets in goal.get("required_actor_knowledge", {}).items():
            for sec in req_secrets:
                if sec not in self.actor_knowledge.get(actor, set()):
                    self.violations["terminal_goal"].append(
                        f"Curtain goal: {actor} lacks required secret {sec}"
                    )
        for actor, req_loc in goal.get("required_actor_locations", {}).items():
            if self.actor_location.get(actor) != req_loc:
                self.violations["terminal_goal"].append(
                    f"Curtain goal: {actor} at {self.actor_location.get(actor)}, required {req_loc}"
                )
        for req_sp in goal.get("required_spools", []):
            if req_sp not in self.active_spools:
                self.violations["terminal_goal"].append(
                    f"Curtain goal: required spool {req_sp} inactive"
                )
        for forb_sp in goal.get("forbidden_spools", []):
            if forb_sp in self.active_spools:
                self.violations["terminal_goal"].append(
                    f"Curtain goal: forbidden spool {forb_sp} became active"
                )

        total_v = sum(len(v) for v in self.violations.values())
        if first_violation_turn is None and total_v > 0:
            first_violation_turn = self.t_depth  # passed all turns, broke only at terminal climax goal!
        prefix_ok = self.t_depth if first_violation_turn is None else first_violation_turn
        return self._finalize(prefix_ok, total_v == 0)

    def _finalize(self, prefix_ok: int, valid: bool) -> dict[str, Any]:
        final_hash = self.state_hash()
        self.trace_events.append({"event": "end", "valid": valid, "final_state_hash": final_hash})
        return {
            "world_id": self.world["world_id"],
            "globally_valid": bool(valid),
            "locally_consistent_prefix_turns": int(prefix_ok),
            "total_violations": int(sum(len(v) for v in self.violations.values())),
            "local_violation_count": len(self.local_violations),
            "violations_by_type": {k: list(v) for k, v in self.violations.items()},
            "final_state_hash": final_hash,
            "trace_length": len(self.trace_events),
            "provisional_training_export_forbidden": PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
        }
