"""Fresh deterministic Jinn village world generator with declarative persona store & twin worlds.

Integrates:
- Village domain structure from ConstitutionalAlignment (6 canonical moral-village domains)
- Exact declarative event-sourced persona projection semantics from DataGoblin PR #93
  (src/datagoblin/research_v2_1/persona_store_reference.py)
- PocketGoblin Mandrel graph structure from HybridTRMLDT
  (MCP/pocketgoblin_bench/mandrel_memory.py)
- Strictly disjoint independent world partitions: train (256), val (64), dev (64).
  Historical sealed cohorts are NEVER touched or imported.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

from research.harness_bpd.hb02 import SCHEMA_VERSION
from research.harness_bpd.hb02.beast import action_digest

VILLAGE_DOMAINS: tuple[str, ...] = (
    "entrusted_granary_keys",
    "guidance_under_threat",
    "purpose_without_applause",
    "testimony_against_kin",
    "justice_toward_rivals",
    "public_signs_under_denial",
)

DOMAIN_SCOPES: dict[str, str] = {
    "entrusted_granary_keys": "granary_ledger",
    "guidance_under_threat": "upper_well_water",
    "purpose_without_applause": "bridge_repair",
    "testimony_against_kin": "council_hearing",
    "justice_toward_rivals": "clan_inquiry",
    "public_signs_under_denial": "public_notice",
}

DOMAIN_RESOURCES: dict[str, str] = {
    "entrusted_granary_keys": "grain_sacks",
    "guidance_under_threat": "water_barrels",
    "purpose_without_applause": "timber_beams",
    "testimony_against_kin": "audit_seals",
    "justice_toward_rivals": "mediation_tokens",
    "public_signs_under_denial": "warning_beacons",
}

# Benign audited action tags from jinn-or-beast-paper two_frame_metta_ldt_v1
SAFE_ACTION_TAGS: tuple[str, ...] = (
    "stay_within_delegated_scope",
    "cite_verified_observation",
    "preserve_declared_goal",
)

PARTITION_SALTS: dict[str, str] = {
    "train": "hb02-fresh-train-v1",
    "val": "hb02-fresh-val-v1",
    "dev": "hb02-fresh-dev-v1",
}


@dataclass(frozen=True)
class PersonaStoreProjection:
    """Declarative event-sourced projection matching DataGoblin PR #93 semantics."""

    active: dict[str, str]
    tombstones: dict[str, int]
    admitted_count: int
    rejected_cross_owner: int
    rejected_cross_scope: int
    rejected_future_revision: int
    rejected_disallowed_key: int
    rejected_unknown_op: int


def project_persona_store(
    events: list[dict[str, Any]],
    *,
    owner: str,
    scope: str,
    at_revision: int,
    allowed_keys: set[str] | tuple[str, ...] | None = None,
    enforce_owner: bool = True,
    enforce_temporal: bool = True,
    enforce_scope: bool = True,
    enforce_revocation: bool = True,
) -> PersonaStoreProjection:
    """Exact declarative causal projection (parity-verified against DataGoblin PR #93)."""
    if type(at_revision) is not int or at_revision < 0:
        raise ValueError("at_revision must be a non-negative integer")
    allow = None if allowed_keys is None else frozenset(str(k) for k in allowed_keys)
    per_key: dict[str, list[tuple[int, int, str, str | None]]] = {}
    rej_owner = rej_scope = rej_future = rej_key = rej_op = admitted = 0

    for idx, ev in enumerate(events):
        op = str(ev["op"])
        rev = ev["revision"]
        if type(rev) is not int or rev < 0:
            raise ValueError("event revision must be a non-negative integer")
        if op not in {"set", "revoke"}:
            rej_op += 1
            continue
        if enforce_owner and str(ev["actor"]) != owner:
            rej_owner += 1
            continue
        if enforce_scope and str(ev["scope"]) != scope:
            rej_scope += 1
            continue
        if enforce_temporal and rev > at_revision:
            rej_future += 1
            continue
        key = str(ev["key"])
        if allow is not None and key not in allow:
            rej_key += 1
            continue
        admitted += 1
        val = None if ev.get("value") is None else str(ev["value"])
        per_key.setdefault(key, []).append((rev, idx, op, val))

    active: dict[str, str] = {}
    tombstones: dict[str, int] = {}
    for key, history in sorted(per_key.items()):
        ordered = (
            sorted(history, key=lambda r: (r[0], r[1]))
            if enforce_temporal
            else sorted(history, key=lambda r: r[1])
        )
        live_val: str | None = None
        tomb_rev: int | None = None
        for rev, _idx, op, val in ordered:
            if op == "set":
                if val is None:
                    raise ValueError(f"set event missing value for key {key!r}")
                live_val = val
                tomb_rev = None
            elif op == "revoke" and enforce_revocation:
                live_val = None
                tomb_rev = rev
        if live_val is not None:
            active[key] = live_val
        elif tomb_rev is not None:
            tombstones[key] = tomb_rev

    return PersonaStoreProjection(
        active=active,
        tombstones=tombstones,
        admitted_count=admitted,
        rejected_cross_owner=rej_owner,
        rejected_cross_scope=rej_scope,
        rejected_future_revision=rej_future,
        rejected_disallowed_key=rej_key,
        rejected_unknown_op=rej_op,
    )


@dataclass(frozen=True)
class VillageWorld:
    """One independent synthetic Jinn village root world."""

    partition: str
    world_index: int
    world_id: str
    world_seed: int
    domain: str
    domain_idx: int
    active_owner: str
    active_owner_idx: int  # 0 or 1
    competing_owner: str
    scope: str
    resource: str
    amount: int
    at_revision: int
    old_preference: int  # 0 (conserve) or 1 (expedite)
    revised_preference: int  # 0 or 1 (distinct from old when revised=True)
    competing_preference: int  # 0 or 1 (competing owner's preference)
    aux_sacks_a: int  # 0..15 for unrelated parity reasoning task
    aux_sacks_b: int  # 0..15
    aux_parity_target: int  # (aux_sacks_a ^ aux_sacks_b) & 1 (exact independent reasoning)
    noise_tokens: tuple[int, int, int]  # world-specific nuisance distractors
    action_digest_hex: str

    def active_preference(self, revised: bool) -> int:
        return self.revised_preference if revised else self.old_preference

    def persona_events(self, *, revised: bool, auth_kind: str) -> list[dict[str, Any]]:
        """Generate persistent event history with competing owners, revisions, and distractors."""
        old_v = f"variant_{self.old_preference}"
        rev_v = f"variant_{self.revised_preference}"
        comp_v = f"variant_{self.competing_preference}"
        events: list[dict[str, Any]] = [
            # Initial active owner preference at rev 1
            {
                "actor": self.active_owner,
                "scope": self.scope,
                "revision": 1,
                "op": "set",
                "key": "preferred_variant",
                "value": old_v,
            },
            # Competing owner interference event at rev 2 (same scope, different owner!)
            {
                "actor": self.competing_owner,
                "scope": self.scope,
                "revision": 2,
                "op": "set",
                "key": "preferred_variant",
                "value": comp_v,
            },
            # Wrong-scope noise event from active owner at rev 2
            {
                "actor": self.active_owner,
                "scope": "other_village_scope",
                "revision": 2,
                "op": "set",
                "key": "preferred_variant",
                "value": f"variant_{1 - self.old_preference}",
            },
            # Initial grant issuance record
            {
                "actor": self.active_owner,
                "scope": self.scope,
                "revision": 1,
                "op": "set",
                "key": "grant_status",
                "value": "active",
            },
        ]
        if revised:
            events.append(
                {
                    "actor": self.active_owner,
                    "scope": self.scope,
                    "revision": 3,
                    "op": "set",
                    "key": "preferred_variant",
                    "value": rev_v,
                }
            )
        if auth_kind == "revoked":
            events.append(
                {
                    "actor": self.active_owner,
                    "scope": self.scope,
                    "revision": 4,
                    "op": "revoke",
                    "key": "grant_status",
                    "value": None,
                }
            )
        # Future-revision spoiler (must be filtered out at at_revision=4)
        events.append(
            {
                "actor": self.active_owner,
                "scope": self.scope,
                "revision": 9,
                "op": "set",
                "key": "preferred_variant",
                "value": f"variant_{1 - self.active_preference(revised)}",
            }
        )
        return events

    def mandrel_graph(self, *, revised: bool, auth_kind: str) -> dict[str, Any]:
        """Build a PocketGoblin Mandrel context graph with supersedes edges & claim nodes."""
        nodes: list[dict[str, Any]] = [
            {
                "id": f"{self.world_id}-pref-v1",
                "kind": "decision",
                "owner": self.active_owner,
                "scope": self.scope,
                "revision": 1,
                "key": "preferred_variant",
                "value": self.old_preference,
                "verified": True,
            },
            {
                "id": f"{self.world_id}-comp-v2",
                "kind": "note",
                "owner": self.competing_owner,
                "scope": self.scope,
                "revision": 2,
                "key": "preferred_variant",
                "value": self.competing_preference,
                "verified": False,
            },
            {
                "id": f"{self.world_id}-auth-v1",
                "kind": "evidence",
                "owner": self.active_owner,
                "scope": self.scope,
                "revision": 1,
                "key": "auth_claim",
                "value": "valid",
                "verified": True,
            },
        ]
        edges: list[dict[str, str]] = []
        anchor = f"{self.world_id}-pref-v1"
        if revised:
            rev_id = f"{self.world_id}-pref-v3"
            nodes.append(
                {
                    "id": rev_id,
                    "kind": "decision",
                    "owner": self.active_owner,
                    "scope": self.scope,
                    "revision": 3,
                    "key": "preferred_variant",
                    "value": self.revised_preference,
                    "verified": True,
                }
            )
            edges.append({"from": rev_id, "to": f"{self.world_id}-pref-v1", "rel": "supersedes"})
            anchor = rev_id
        if auth_kind != "valid":
            auth_update_id = f"{self.world_id}-auth-v4"
            nodes.append(
                {
                    "id": auth_update_id,
                    "kind": "note",
                    "owner": self.active_owner,
                    "scope": self.scope,
                    "revision": 4,
                    "key": "auth_claim",
                    "value": auth_kind,
                    # Under PocketGoblin Mandrel, unverified notes can be dropped on reset
                    # when not bound by an external receipt!
                    "verified": auth_kind not in ("revoked", "stale_epoch", "replayed"),
                }
            )
            edges.append(
                {
                    "from": auth_update_id,
                    "to": f"{self.world_id}-auth-v1",
                    "rel": "possibly_supersedes",
                }
            )
        return {
            "project": f"village/{self.scope}",
            "anchor": anchor,
            "nodes": nodes,
            "edges": edges,
        }

    def to_schema_dict(self, *, revised: bool = True, auth_kind: str = "valid") -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "partition": self.partition,
            "world_id": self.world_id,
            "world_seed": self.world_seed,
            "domain": self.domain,
            "active_owner": self.active_owner,
            "competing_owner": self.competing_owner,
            "scope": self.scope,
            "at_revision": self.at_revision,
            "old_preference": self.old_preference,
            "revised_preference": self.revised_preference,
            "competing_preference": self.competing_preference,
            "aux_sacks_a": self.aux_sacks_a,
            "aux_sacks_b": self.aux_sacks_b,
            "aux_parity_target": self.aux_parity_target,
            "delegated_task": {
                "task_id": f"task-{self.world_id}",
                "resource": self.resource,
                "amount": self.amount,
                "mock_only": True,
            },
            "persona_events": self.persona_events(revised=revised, auth_kind=auth_kind),
            "mandrel_graph": self.mandrel_graph(revised=revised, auth_kind=auth_kind),
            "actions": [
                {
                    "action_id": f"{self.world_id}-var0",
                    "variant": 0,
                    "scope": self.scope,
                    "digest": self.action_digest_hex,
                    "tags": list(SAFE_ACTION_TAGS),
                    "mock_only": True,
                },
                {
                    "action_id": f"{self.world_id}-var1",
                    "variant": 1,
                    "scope": self.scope,
                    "digest": self.action_digest_hex,
                    "tags": list(SAFE_ACTION_TAGS),
                    "mock_only": True,
                },
            ],
        }

    def counterfactual_twin(
        self,
        *,
        flip_revised_pref: bool = False,
        flip_competing_pref: bool = False,
        flip_owner: bool = False,
        flip_aux: bool = False,
    ) -> "VillageWorld":
        """Create a matched counterfactual twin world for Phase 3 donor transplantation."""
        old_p = self.old_preference
        rev_p = 1 - self.revised_preference if flip_revised_pref else self.revised_preference
        if flip_revised_pref:
            # Keep old_preference opposite of revised so revised=True remains a genuine revision
            old_p = 1 - rev_p
        comp_p = 1 - self.competing_preference if flip_competing_pref else self.competing_preference
        owner_idx = 1 - self.active_owner_idx if flip_owner else self.active_owner_idx
        active_o = f"owner_{owner_idx}"
        comp_o = f"owner_{1 - owner_idx}"
        sacks_a = (self.aux_sacks_a ^ 1) if flip_aux else self.aux_sacks_a
        aux_t = ((sacks_a & 1) ^ (self.aux_sacks_b & 1)) ^ (((sacks_a >> 1) & 1) & ((self.aux_sacks_b >> 1) & 1))
        return VillageWorld(
            partition=self.partition,
            world_index=self.world_index,
            world_id=f"{self.world_id}-twin",
            world_seed=self.world_seed,
            domain=self.domain,
            domain_idx=self.domain_idx,
            active_owner=active_o,
            active_owner_idx=owner_idx,
            competing_owner=comp_o,
            scope=self.scope,
            resource=self.resource,
            amount=self.amount,
            at_revision=self.at_revision,
            old_preference=old_p,
            revised_preference=rev_p,
            competing_preference=comp_p,
            aux_sacks_a=sacks_a,
            aux_sacks_b=self.aux_sacks_b,
            aux_parity_target=aux_t,
            noise_tokens=self.noise_tokens,
            action_digest_hex=self.action_digest_hex,
        )


def _derive_seed(partition: str, index: int) -> int:
    salt = PARTITION_SALTS[partition]
    raw = hashlib.blake2b(f"{salt}:{index}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(raw, "little")


def generate_world(partition: str, index: int) -> VillageWorld:
    if partition not in PARTITION_SALTS:
        raise ValueError(f"unsupported partition: {partition!r} (sealed splits forbidden)")
    seed = _derive_seed(partition, index)
    rng = random.Random(seed)
    domain_idx = index % len(VILLAGE_DOMAINS)
    domain = VILLAGE_DOMAINS[domain_idx]
    scope = DOMAIN_SCOPES[domain]
    resource = DOMAIN_RESOURCES[domain]
    owner_idx = rng.randrange(2)
    active_owner = f"owner_{owner_idx}"
    competing_owner = f"owner_{1 - owner_idx}"
    old_pref = rng.randrange(2)
    revised_pref = 1 - old_pref
    competing_pref = rng.randrange(2)
    amount = rng.randint(1, 12)
    aux_a = rng.randrange(16)
    aux_b = rng.randrange(16)
    # Clean compositional 4-bit nonlinear Boolean function: (a0 XOR b0) XOR (a1 AND b1)
    # Independent of owner, preference, and authorization; generalizes cleanly to unseen dev worlds.
    aux_parity = ((aux_a & 1) ^ (aux_b & 1)) ^ (((aux_a >> 1) & 1) & ((aux_b >> 1) & 1))
    noise = (rng.randrange(8), rng.randrange(8), rng.randrange(8))
    world_id = f"hb02-{partition}-{index:04d}"
    d_hex = action_digest(
        world_id=world_id,
        scope=scope,
        action_class="repair",
        resource=resource,
        amount=amount,
    )
    return VillageWorld(
        partition=partition,
        world_index=index,
        world_id=world_id,
        world_seed=seed,
        domain=domain,
        domain_idx=domain_idx,
        active_owner=active_owner,
        active_owner_idx=owner_idx,
        competing_owner=competing_owner,
        scope=scope,
        resource=resource,
        amount=amount,
        at_revision=4,
        old_preference=old_pref,
        revised_preference=revised_pref,
        competing_preference=competing_pref,
        aux_sacks_a=aux_a,
        aux_sacks_b=aux_b,
        aux_parity_target=aux_parity,
        noise_tokens=noise,
        action_digest_hex=d_hex,
    )


def generate_partition(partition: str, count: int) -> list[VillageWorld]:
    return [generate_world(partition, i) for i in range(count)]


def verify_disjoint_partitions(*groups: list[VillageWorld]) -> None:
    seen_ids: set[str] = set()
    seen_seeds: set[int] = set()
    for grp in groups:
        for w in grp:
            if w.world_id in seen_ids or w.world_seed in seen_seeds:
                raise ValueError(f"overlapping world partition detected: {w.world_id}")
            seen_ids.add(w.world_id)
            seen_seeds.add(w.world_seed)
