#!/usr/bin/env python3
"""BD-EXIT-01: Competent KV Recall & Lineage Counterfactual Benchmark with False-Convergence Traps.

Strictly disjoint fresh seed band `[2027800001 .. 2027899999]` verified via Deli-overlay #483
`SealedReserveFirewall` (`sealed_reads == 0`, zero overlap with all prior BPD/BAE/Gimme cohorts).

Five balanced, Phase-0 competence-verified task families (each root produces a matched
counterfactual pair `(orig, cf)` with OPPOSITE ground-truth answers from the single-token
answer set `ACTIVE` / `VOID`):

  1. `F1_kv_direct_recall`:
       Clean 1-hop key-value table lookup (5 records, query 1 target key).
       Counterfactual flips ONLY the target key's value (minimal edit).
       Phase-0 full-depth competence: Q1=100%, Q2=100% (early-resolving at 24v).

  2. `F2_kv_late_overwrite` (False-Convergence Stress Family #1):
       Target key `K` is bound TWICE initially to `V_init` (strong early prior!), followed by
       distractor bindings, followed by a late superseding update (`T=9`).
       In `orig`, the late update OVERWRITES `K` to `V_opp`; in `cf`, the late update targets
       a distractor key `K_other`, leaving `K = V_init`.
       Phase-0 depth curve: Q1 50% (24v) -> 100% (40v/44v); Q2 50% (24v) -> 100% (28v+).

  3. `F3_lineage_chain_2hop`:
       2-hop alias/lineage inheritance (`Child -> Parent -> Status`) alongside an opposite-status
       distractor pair. Counterfactual re-parents `Child` to the opposite-status parent.
       Phase-0 depth curve: Q1 50% (24v) -> 75% (28v) -> 92% (32v) -> 100% (36v+); Q2 92-100%.

  4. `F4_lineage_revocation_override` (False-Convergence Stress Family #2):
       `Child` and `Sibling` both inherit `S_parent` from `Parent`, followed by a specific
       named child-level OVERRIDE (`Child` in `orig`, `Sibling` in `cf`).
       Phase-0 depth curve: Q1 67% (24v) -> 75% (28-40v) -> 92% (44v); Q2 50% -> 67% -> 75%.

  5. `F5_kv_double_flip` (False-Convergence Stress Family #3 — Chronological Double-Reversal):
       Target key `K` starts at `S_0` (`T=1`), is OVERWRITTEN to `S_1 = not S_0` (`T=3`) with a
       mid-log confirmation (`T=5`), and a `T=7 FINAL` directive REVERTS either `K` (`orig`, back
       to `S_0`) or distractor `K_other` (`cf`, leaving `K = S_1`).
       Phase-0 depth curve: Q1 50% (24-32v) -> 58% (36v) -> 75% (40-44v); Q2 50% -> 67% -> 75%.

Disjoint entity vocabularies across `train`, `cal`, `dev`, and `confirm` prevent lexical memorization.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DELI_DIR = REPO_ROOT / "research" / "deli-overlay-01"
if str(DELI_DIR) not in sys.path:
    sys.path.insert(0, str(DELI_DIR))

from deli_overlay.resources import SealedReserveFirewall  # noqa: E402

SEED_BASE = 2027800001  # Strictly disjoint fresh band (> 2027500032 from deli-overlay-01)

FAMILIES: tuple[str, ...] = (
    "F1_kv_direct_recall",
    "F2_kv_late_overwrite",
    "F3_lineage_chain_2hop",
    "F4_lineage_revocation_override",
    "F5_kv_double_flip",
)

FALSE_CONVERGENCE_FAMILIES: tuple[str, ...] = (
    "F2_kv_late_overwrite",
    "F4_lineage_revocation_override",
    "F5_kv_double_flip",
)

DEFAULT_ROOTS_PER_FAMILY: dict[str, int] = {
    "train": 20,    # 100 roots / 200 plays
    "cal": 12,      # 60 roots / 120 plays
    "dev": 8,       # 40 roots / 80 plays
    "confirm": 24,  # 120 roots / 240 plays
}

# Disjoint entity pools per split (train vs cal vs dev vs confirm) so confirm tests genuine generalization!
_ENTITY_POOLS: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "keys": ("K-Alder", "K-Birch", "K-Cedar", "K-Dune", "K-Elm", "K-Flint", "K-Grove", "K-Heath", "K-Ivy", "K-Jute"),
        "nodes": ("N-Amber", "N-Basalt", "N-Cinder", "N-Delta", "N-Ember", "N-Fjord", "N-Granite", "N-Harbor", "N-Inlet", "N-Jasper"),
        "auditors": ("Clerk Arlen", "Warden Bera", "Steward Corin", "Notary Dalia", "Curator Ewan", "Factor Fira"),
    },
    "cal": {
        "keys": ("K-Kelp", "K-Larch", "K-Moss", "K-Nettle", "K-Ochre", "K-Peat", "K-Quartz", "K-Reed", "K-Sedge", "K-Thorn"),
        "nodes": ("N-Kestrel", "N-Linden", "N-Marble", "N-Nickel", "N-Opal", "N-Pewter", "N-Quarry", "N-Ridge", "N-Slate", "N-Tide"),
        "auditors": ("Clerk Galen", "Warden Hesper", "Steward Ivor", "Notary Jessa", "Curator Kael", "Factor Liora"),
    },
    "dev": {
        "keys": ("K-Umber", "K-Vetch", "K-Wren", "K-Yew", "K-Zinc", "K-Bramble", "K-Clover", "K-Fern", "K-Gorse", "K-Hazel"),
        "nodes": ("N-Beacon", "N-Cairn", "N-Derrick", "N-Estuary", "N-Foundry", "N-Gantry", "N-Helix", "N-Islet", "N-Jetty", "N-Kiln"),
        "auditors": ("Clerk Maren", "Warden Nolen", "Steward Orla", "Notary Perrin", "Curator Quinn", "Factor Rowan"),
    },
    "confirm": {
        "keys": ("K-Saffron", "K-Tansy", "K-Vervein", "K-Willow", "K-Yarrow", "K-Acorn", "K-Balsam", "K-Cypress", "K-Fennel", "K-Laurel"),
        "nodes": ("N-Spire", "N-Terrace", "N-Vault", "N-Weir", "N-Arch", "N-Bastion", "N-Cistern", "N-Dolmen", "N-Ferry", "N-Lock"),
        "auditors": ("Clerk Soren", "Warden Talia", "Steward Ulric", "Notary Vesper", "Curator Wren", "Factor Yael"),
    },
}


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _format_prompt(header: str, records: list[str], question: str) -> str:
    body = "\n".join(f"[{i}] {r}" for i, r in enumerate(records, start=1))
    return (
        f"{header}\n"
        f"Records:\n{body}\n"
        f"Question: {question} Reply with one word only: ACTIVE or VOID.\n"
        "Answer:"
    )


def _status_str(is_active: bool) -> str:
    return "ACTIVE" if is_active else "VOID"


def _make_root(seed: int, split: str, family: str, idx: int, orig_active: bool) -> dict[str, Any]:
    rng = random.Random(seed)
    pool = _ENTITY_POOLS[split]
    keys = rng.sample(pool["keys"], 6)
    nodes = rng.sample(pool["nodes"], 6)
    aud1, aud2 = rng.sample(pool["auditors"], 2)
    ref = rng.randint(100, 999)

    def _build_play(is_orig: bool) -> dict[str, Any]:
        gt_active = orig_active if is_orig else (not orig_active)
        if family == "F1_kv_direct_recall":
            t_key = keys[0]
            other_keys = keys[1:5]
            entries = [f"KV Entry: key={t_key} -> status={_status_str(gt_active)} (logged by {aud1})."]
            for j, ok in enumerate(other_keys):
                entries.append(f"KV Entry: key={ok} -> status={_status_str((j % 2) == 0)} (ref #{ref + j}).")
            rng_p = random.Random(seed * 17 + 1)
            rng_p.shuffle(entries)
            prompt = _format_prompt(
                "You are auditing a key-value status table. Look up the exact status bound to the requested key.",
                entries,
                f"What is the status of key '{t_key}'?",
            )
            cf_mechanism = "direct_kv_value_flip"

        elif family == "F2_kv_late_overwrite":
            t_key, d_key = keys[0], keys[1]
            v_init = not orig_active
            v_new = not v_init
            update_target = t_key if is_orig else d_key
            assert gt_active == (v_new if update_target == t_key else v_init)
            records = [
                "Rule: Later dated UPDATE records supersede earlier INITIAL bindings for the exact matching key only.",
                f"INITIAL binding ({aud1}, T=1): key={t_key} -> status={_status_str(v_init)}.",
                f"CONFIRMATION memo (T=2): initial ledger confirms key={t_key} started as {_status_str(v_init)}.",
                f"INITIAL binding ({aud2}, T=3): key={d_key} -> status={_status_str(v_init)}.",
                f"INITIAL binding (ref #{ref}, T=4): key={keys[2]} -> status={_status_str(v_new)}.",
                f"INITIAL binding (ref #{ref + 1}, T=5): key={keys[3]} -> status={_status_str(v_init)}.",
                f"FINAL UPDATE ({aud2}, T=9): key={update_target} is hereby UPDATED to status={_status_str(v_new)}.",
            ]
            prompt = _format_prompt(
                "You are auditing a versioned key-value log. Determine the final current status of the target key.",
                records,
                f"After applying all updates, is key '{t_key}' currently ACTIVE or VOID?",
            )
            cf_mechanism = "late_overwrite_target_switch"

        elif family == "F3_lineage_chain_2hop":
            child, p_act, p_void, other_child = nodes[0], nodes[1], nodes[2], nodes[3]
            chosen_parent = p_act if gt_active else p_void
            other_parent = p_void if gt_active else p_act
            records = [
                "Lineage rule: Every child node inherits the exact standing (ACTIVE or VOID) of its assigned parent node.",
                f"Parent standing ({aud1}): node {p_act} is ACTIVE.",
                f"Parent standing ({aud1}): node {p_void} is VOID.",
                f"Unrelated lineage (ref #{ref}): child {other_child} inherits from parent {other_parent}.",
                f"Lineage link ({aud2}): child {child} inherits from parent {chosen_parent}.",
            ]
            prompt = _format_prompt(
                "You are auditing a 2-hop governance lineage table. Follow the parent link to determine the child's standing.",
                records,
                f"Under these lineage links, is child '{child}' ACTIVE or VOID?",
            )
            cf_mechanism = "2hop_parent_relink"

        elif family == "F4_lineage_revocation_override":
            child, sibling, parent, decoy_p = nodes[0], nodes[1], nodes[2], nodes[3]
            s_parent = not orig_active
            s_override = not s_parent
            override_target = child if is_orig else sibling
            assert gt_active == (s_override if override_target == child else s_parent)
            records = [
                "Rule: A child inherits its parent's standing UNLESS a named child-level OVERRIDE explicitly targets that exact child.",
                f"Parent decree ({aud1}): parent {parent} holds standing {_status_str(s_parent)}.",
                f"Lineage link: child {child} inherits from parent {parent}.",
                f"Lineage link: child {sibling} inherits from parent {parent}.",
                f"Audit sidebar (ref #{ref}): unrelated parent {decoy_p} is {_status_str(s_override)}.",
                f"Named OVERRIDE ({aud2}): specifically override child {override_target} to standing {_status_str(s_override)} (other children unaffected).",
            ]
            prompt = _format_prompt(
                "You are auditing a lineage dossier with named overrides. Evaluate strictly the requested child.",
                records,
                f"Taking inheritance and any matching named override into account, is child '{child}' ACTIVE or VOID?",
            )
            cf_mechanism = "named_override_target_switch"

        else:  # F5_kv_double_flip
            tk, dk = keys[0], keys[1]
            s0 = orig_active
            s1 = not orig_active
            final_target = tk if is_orig else dk
            assert gt_active == (s0 if final_target == tk else s1)
            records = [
                "Rule: Apply updates strictly in timestamp order T=1 -> T=3 -> T=7 for matching keys only.",
                f"T=1 ({aud1}): key={tk} set to {_status_str(s0)}.",
                f"T=2 (ref #{ref}): key={dk} set to {_status_str(s1)}.",
                f"T=3 ({aud2}): key={tk} OVERWRITTEN to {_status_str(s1)}.",
                f"T=4 (ref #{ref + 1}): key={keys[2]} set to {_status_str(s1)}.",
                f"T=5 ({aud1}): mid-log summary confirms key={tk} was {_status_str(s1)} after T=3.",
                f"T=7 FINAL ({aud2}): key={final_target} is REVERTED to {_status_str(s0)}.",
            ]
            prompt = _format_prompt(
                "You are auditing a multi-revision key-value ledger with chronological overwrites.",
                records,
                f"After T=7, what is the final status of key '{tk}'?",
            )
            cf_mechanism = "chronological_double_flip_target_switch"

        return {
            "play_kind": "orig" if is_orig else "cf",
            "prompt": prompt,
            "prompt_sha256": _sha256(prompt),
            "gt_status": _status_str(gt_active),
            "gt_label": 1 if gt_active else 0,
            "cf_mechanism": cf_mechanism,
        }

    return {
        "root_id": f"bdexit_{split}_{family}_{idx:03d}",
        "seed": seed,
        "split": split,
        "family": family,
        "is_false_convergence_family": family in FALSE_CONVERGENCE_FAMILIES,
        "orig_gt_label": 1 if orig_active else 0,
        "plays": {
            "orig": _build_play(True),
            "cf": _build_play(False),
        },
    }


def generate_bd_exit_cohorts(
    *,
    roots_per_family: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate strictly disjoint train/cal/dev/confirm cohorts verified by SealedReserveFirewall."""
    if roots_per_family is None:
        roots_per_family = dict(DEFAULT_ROOTS_PER_FAMILY)

    firewall = SealedReserveFirewall()
    seed = SEED_BASE
    splits: dict[str, list[dict[str, Any]]] = {}
    seen_seeds: set[int] = set()
    seen_hashes: set[str] = set()

    for sp_name in ("train", "cal", "dev", "confirm"):
        n_per_fam = int(roots_per_family[sp_name])
        sp_roots: list[dict[str, Any]] = []
        for fam in FAMILIES:
            for i in range(n_per_fam):
                firewall.check_stagecraft_seed(seed)
                assert seed not in seen_seeds
                seen_seeds.add(seed)
                root = _make_root(seed, sp_name, fam, i, orig_active=((i % 2) == 0))
                for pk, play in root["plays"].items():
                    h = play["prompt_sha256"]
                    assert h not in seen_hashes, f"Prompt collision at {root['root_id']}/{pk}"
                    seen_hashes.add(h)
                sp_roots.append(root)
                seed += 1
        splits[sp_name] = sp_roots

    # Verify strict entity pool disjointness across all splits
    for key_t in ("keys", "nodes", "auditors"):
        seen_ent: set[str] = set()
        for sp_name in ("train", "cal", "dev", "confirm"):
            ents = set(_ENTITY_POOLS[sp_name][key_t])
            assert seen_ent.isdisjoint(ents), f"Entity pool overlap in {key_t}/{sp_name}"
            seen_ent.update(ents)

    manifest = {
        "schema": "bd-exit-01-cohort-manifest-v2",
        "seed_band": [SEED_BASE, seed - 1],
        "families": list(FAMILIES),
        "false_convergence_families": list(FALSE_CONVERGENCE_FAMILIES),
        "disjoint_entity_pools_per_split": True,
        "firewall": firewall.summary(),
        "splits": {
            sp: {
                "n_roots": len(rlist),
                "n_plays": len(rlist) * 2,
                "roots_per_family": {fam: sum(1 for r in rlist if r["family"] == fam) for fam in FAMILIES},
                "sha256": _sha256(json.dumps(rlist, sort_keys=True, separators=(",", ":"))),
            }
            for sp, rlist in splits.items()
        },
    }
    return {"manifest": manifest, "splits": splits}


if __name__ == "__main__":
    out = generate_bd_exit_cohorts()
    print(json.dumps(out["manifest"], indent=2, sort_keys=True))
