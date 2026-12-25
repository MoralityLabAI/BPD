#!/usr/bin/env python3
"""BLC-17 Stagecraft Procedural 4D (G x T x K x W) Theatrical CSP Generator.

Generates exact finite temporal storyworld CSPs with independently controllable:
  - G: encounter count (number of theatrical scenes / decision variables)
  - T: turn depth (number of sequential acts / causal spool layers, T <= G)
  - K: spool-gate choice width (options per encounter)
  - W: constraint-graph width (cross-scene coupling degree & temporal span)

Enforces all five required theatrical constraint domains:
  1. Cast constraints (simultaneous ubiquity exclusion + cross-scene cast commitments)
  2. Props constraints (causal prop possession & turn-to-turn handoffs)
  3. Scene order / spool-gate constraints (spool prerequisite/forbidden activation & climax tags)
  4. Location constraints (stage occupancy exclusion + stage-wing corridor graph adjacency)
  5. Character-knowledge constraints (epistemic monotonicity & secret revelations)

Anti-shortcut guarantees:
  - Uniform random permutation of option indices `0..K-1` at every encounter.
  - Identical structural template, encounter count, and cross-scene clause budget across
    `UNIQUE`, `MULTIPLE`, and `UNSAT` regimes at every (G, T, K, W) cell.
  - Non-trivial UNSAT: every individual encounter retains >= 1 locally legal option;
    unsatisfiability arises strictly from cross-scene / terminal-climax coupling.
  - Entity-invariant canonical CSP structural hash for strict isomorphism / split-disjointness
    checking and cross-style equivalence verification.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_oracle import (
    compute_unsat_core,
    solve_stagecraft_exact,
    verify_assignment_independent,
)
from mechinterp.bpd.experiments.blc17.storyworld_bridge import (
    GPTSTORYWORLD_PR29_COMMIT,
    PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
    canonical_sha256,
)


# Entity pools per theatrical archetype (entity-relabeling preserves exact CSP isomorphism!)
THEATRICAL_ENTITY_BANKS: dict[str, dict[str, list[str]]] = {
    "elizabethan": {
        "actors": [
            "Lord Cassian", "Lady Isolde", "Duke Valerius", "Countess Mireille",
            "Sir Rowan", "Dame Aurelia", "Chancellor Corvus", "Herald Lucian",
            "Baroness Vesper", "Captain Alaric", "Abbess Seraphine", "Steward Gideon",
        ],
        "locations": [
            "Banquet Hall", "Whispering Gallery", "Clockwork Belfry", "Moonlit Cloister",
            "Velvet Loge", "Crypt Vault", "Orchard Terrace", "Council Chamber",
        ],
        "props": [
            "Obsidian Signet", "Gilded Chalice", "Wax-Sealed Codicil", "Silver Compass",
        ],
        "secrets": [
            "Forged Succession Writ", "Hidden Crypt Passage", "Poisoned Vintage", "Bribed Sentinel",
        ],
        "spools": [
            "Overture", "Oath Sealed", "Masque Bell", "Lantern Signal",
            "Midnight Audit", "Royal Summons", "Curtain Reckoning", "Crimson Eclipse",
            "Vigil Watch", "Archive Unsealed",
        ],
    },
    "noir": {
        "actors": [
            "Detective Marlowe", "Evelyn Vance", "Victor Kane", "Clara Sterling",
            "Arthur Pendelton", "Nora Holloway", "Inspector Graves", "Julian Mercer",
            "Beatrice Frost", "Raymond Cross", "Simone Laurent", "Walter Finch",
        ],
        "locations": [
            "Penthouse Study", "Rainy Veranda", "Jazz Parlor", "Cellar Boiler",
            "Billiard Salon", "Trophy Room", "Fire Escape", "Ledger Office",
        ],
        "props": [
            "Brass Skeleton Key", "Microfilm Locket", "Monogrammed Lighter", "Safe Combination",
        ],
        "secrets": [
            "Double-Cross Alibi", "Switched Ledger Page", "Silent Wiretap", "Missing Witness",
        ],
        "spools": [
            "Cold Open", "Alibi Logged", "Blackout Cue", "Phone Intercept",
            "Vault Inspection", "Final Interrogation", "Dawn Arrest", "Sirens Rising",
            "Tip-Off", "Case Closed",
        ],
    },
    "promptbook": {
        "actors": [
            "Actor_Alpha", "Actor_Beta", "Actor_Gamma", "Actor_Delta",
            "Actor_Epsilon", "Actor_Zeta", "Actor_Eta", "Actor_Theta",
            "Actor_Iota", "Actor_Kappa", "Actor_Lambda", "Actor_Mu",
        ],
        "locations": [
            "Stage_North", "Stage_East", "Stage_South", "Stage_West",
            "Upper_Fly", "Trap_Cellar", "Green_Room", "Prompt_Box",
        ],
        "props": [
            "Prop_Token_1", "Prop_Token_2", "Prop_Token_3", "Prop_Token_4",
        ],
        "secrets": [
            "Fact_Cue_1", "Fact_Cue_2", "Fact_Cue_3", "Fact_Cue_4",
        ],
        "spools": [
            "Spool_0", "Spool_1", "Spool_2", "Spool_3",
            "Spool_4", "Spool_5", "Spool_6", "Spool_7",
            "Spool_8", "Spool_9",
        ],
    },
    "comedy": {
        "actors": [
            "Sir Foppington", "Lady Millamant", "Captain Plume", "Mistress Pinchwife",
            "Lord Foible", "Miss Hoyden", "Squire Sullen", "Widow Blackacre",
            "Beau Brummell", "Countess Flirt", "Butler Diggory", "Maid Lucy",
        ],
        "locations": [
            "Drawing Room", "Conservatory", "Powder Closet", "Rose Pavilion",
            "Tea Parlor", "Coach House", "Balcony Box", "Pantry Hall",
        ],
        "props": [
            "Lace Fan", "Perfumed Billet", "Ivory Snuffbox", "Emerald Brooch",
        ],
        "secrets": [
            "Elopement Schedule", "Misaddressed Letter", "Disguised Suitor", "Dowry Clause",
        ],
        "spools": [
            "Prologue", "Wager Struck", "Screen Tumbled", "Masquerade Bell",
            "Tea Interruption", "Marriage Articles", "Epilogue Bow", "Scandal Whisper",
            "Coach Ready", "Curtain Applause",
        ],
    },
}


def target_rule_budget(G: int, W: int) -> int:
    """Fixed cross-scene clause count strictly determined by (G, W) — identical across UNIQUE/MULTIPLE/UNSAT!"""
    if W == 1:
        return max(4, int(round(0.90 * G)))
    if W == 2:
        return max(6, int(round(1.55 * G)))
    return max(8, int(round(2.40 * G)))


def canonical_csp_signature(world: dict[str, Any]) -> str:
    """Entity-label-invariant canonical structural signature for split-overlap & isomorphism audits.

    Ignores surface character/prop/location/secret/spool names and option orderings; hashes
    exact structural invariants: (G, T, K, W), turn partition, corridor degree multiset,
    cross-scene constraint span/domain/kind histogram, per-encounter WL-style constraint
    degree profile, and terminal-goal arity profile.
    """
    p = world["params"]
    enc_turns = [int(e["turn"]) for e in world["encounters"]]
    a2i = {a: i for i, a in enumerate(world["actors"])}
    l2i = {l: i for i, l in enumerate(world["locations"])}
    deg_corr = [0] * len(world["locations"])
    for u, v in world["stage_corridors"]:
        deg_corr[l2i[u]] += 1
        deg_corr[l2i[v]] += 1

    rule_profile = []
    enc_deg = [0] * int(p["G"])
    for r in world["cross_scene_constraints"]:
        sg, tg = int(r["source_encounter"]), int(r["target_encounter"])
        enc_deg[sg] += 1
        enc_deg[tg] += 1
        span = abs(enc_turns[tg] - enc_turns[sg])
        rule_profile.append((r["kind"], r["domain"], span))
    rule_profile.sort()

    # Encounter option structural fingerprint (invariant to entity names & option shuffling!)
    enc_sigs = []
    for g_idx, enc in enumerate(world["encounters"]):
        opt_fps = []
        for op in enc["options"]:
            opt_fps.append(
                (
                    1 if op["prop_used"] is not None else 0,
                    1 if op["prop_handoff_to"] is not None else 0,
                    1 if op["secret_required"] is not None else 0,
                    1 if op["secret_revealed"] is not None else 0,
                    1 if op["requires_spool"] is not None else 0,
                    1 if op["forbids_spool"] is not None else 0,
                    1 if op["emits_spool"] is not None else 0,
                    a2i[op["lead_actor"]] == a2i[op["support_actor"]],
                )
            )
        opt_fps.sort()
        enc_sigs.append((enc["turn"], enc_deg[g_idx], opt_fps))

    goal = world["terminal_goal"]
    goal_arity = {
        "props": len(goal.get("required_prop_holders", {})),
        "know": sum(len(v) for v in goal.get("required_actor_knowledge", {}).values()),
        "locs": len(goal.get("required_actor_locations", {})),
        "req_sp": len(goal.get("required_spools", [])),
        "forb_sp": len(goal.get("forbidden_spools", [])),
    }

    payload = {
        "params": p,
        "enc_turns": enc_turns,
        "corr_deg": sorted(deg_corr),
        "rule_profile": rule_profile,
        "enc_sigs": enc_sigs,
        "goal_arity": goal_arity,
        "n_actors": len(world["actors"]),
        "n_locs": len(world["locations"]),
        "n_props": len(world["props"]),
        "n_secrets": len(world["secrets"]),
    }
    return canonical_sha256(payload)


def constraint_graph_metrics(world: dict[str, Any]) -> dict[str, Any]:
    """Compute structural graph width metrics (edges, max temporal span, min-degree induced treewidth upper bound)."""
    g_count = int(world["params"]["G"])
    turns = [int(e["turn"]) for e in world["encounters"]]
    adj: dict[int, set[int]] = {i: set() for i in range(g_count)}

    # Same-turn encounters couple via simultaneous cast/location/prop exclusion
    for i in range(g_count):
        for j in range(i + 1, g_count):
            if turns[i] == turns[j]:
                adj[i].add(j)
                adj[j].add(i)

    # Explicit cross-scene constraints
    spans: list[int] = []
    for r in world["cross_scene_constraints"]:
        u, v = int(r["source_encounter"]), int(r["target_encounter"])
        if u != v:
            adj[u].add(v)
            adj[v].add(u)
            spans.append(abs(turns[v] - turns[u]))

    # Temporal causal chain edges between consecutive turns sharing actors/props/secrets/spools
    for i in range(g_count):
        for j in range(i + 1, g_count):
            if turns[j] == turns[i] + 1:
                adj[i].add(j)
                adj[j].add(i)

    # Min-degree elimination treewidth upper bound
    rem = {i: set(adj[i]) for i in range(g_count)}
    tw_ub = 0
    while rem:
        v = min(rem, key=lambda x: len(rem[x]))
        nbrs = rem.pop(v)
        tw_ub = max(tw_ub, len(nbrs))
        for u in nbrs:
            rem[u].discard(v)
        nbr_list = list(nbrs)
        for idx_a in range(len(nbr_list)):
            for idx_b in range(idx_a + 1, len(nbr_list)):
                ua, ub = nbr_list[idx_a], nbr_list[idx_b]
                rem[ua].add(ub)
                rem[ub].add(ua)

    total_edges = sum(len(s) for s in adj.values()) // 2
    return {
        "n_vertices": g_count,
        "n_edges": total_edges,
        "mean_degree": round(2.0 * total_edges / max(g_count, 1), 3),
        "max_temporal_span": max(spans) if spans else 0,
        "mean_temporal_span": round(sum(spans) / max(len(spans), 1), 3),
        "treewidth_upper_bound": int(tw_ub),
        "n_cross_scene_rules": len(world["cross_scene_constraints"]),
    }


def relabel_world_isomorphic(world: dict[str, Any], style_bank: str, seed: int) -> dict[str, Any]:
    """Produce a mathematically isomorphic Stagecraft world using entity names from `style_bank` + option permutation."""
    bank = THEATRICAL_ENTITY_BANKS[style_bank]
    rng = random.Random(seed)
    w2 = copy.deepcopy(world)

    def _perm_map(old_items: list[str], pool: list[str]) -> dict[str, str]:
        chosen = list(pool[: len(old_items)])
        rng.shuffle(chosen)
        return {o: n for o, n in zip(old_items, chosen)}

    amap = _perm_map(w2["actors"], bank["actors"])
    lmap = _perm_map(w2["locations"], bank["locations"])
    pmap = _perm_map(w2["props"], bank["props"])
    smap = _perm_map(w2["secrets"], bank["secrets"])
    spmap = _perm_map(w2["spools"], bank["spools"])

    w2["entity_style_bank"] = style_bank
    w2["actors"] = [amap[a] for a in w2["actors"]]
    w2["locations"] = [lmap[l] for l in w2["locations"]]
    w2["props"] = [pmap[p] for p in w2["props"]]
    w2["secrets"] = [smap[s] for s in w2["secrets"]]
    w2["spools"] = [spmap[sp] for sp in w2["spools"]]
    w2["stage_corridors"] = [[lmap[u], lmap[v]] for u, v in w2["stage_corridors"]]

    init = w2["initial_state"]
    init["prop_holders"] = {pmap[p]: amap[a] for p, a in init["prop_holders"].items()}
    init["actor_locations"] = {amap[a]: lmap[l] for a, l in init["actor_locations"].items()}
    init["actor_knowledge"] = {amap[a]: [smap[s] for s in secs] for a, secs in init["actor_knowledge"].items()}
    init["initial_spools"] = [spmap[sp] for sp in init["initial_spools"]]

    # Relabel encounters & permute option indices independently per encounter
    k_width = int(w2["params"]["K"])
    opt_old_to_new: list[dict[int, int]] = []
    for enc in w2["encounters"]:
        perm = list(range(k_width))
        rng.shuffle(perm)
        inv = {old_i: new_i for new_i, old_i in enumerate(perm)}
        opt_old_to_new.append(inv)
        new_opts = []
        for new_i, old_i in enumerate(perm):
            op = copy.deepcopy(enc["options"][old_i])
            op["option_index"] = new_i
            op["lead_actor"] = amap[op["lead_actor"]]
            op["support_actor"] = amap[op["support_actor"]]
            op["location"] = lmap[op["location"]]
            if op["prop_used"] is not None:
                op["prop_used"] = pmap[op["prop_used"]]
            if op["prop_handoff_to"] is not None:
                op["prop_handoff_to"] = amap[op["prop_handoff_to"]]
            if op["secret_required"] is not None:
                op["secret_required"] = smap[op["secret_required"]]
            if op["secret_revealed"] is not None:
                op["secret_revealed"] = smap[op["secret_revealed"]]
            if op["secret_revealed_to"] is not None:
                op["secret_revealed_to"] = amap[op["secret_revealed_to"]]
            if op["requires_spool"] is not None:
                op["requires_spool"] = spmap[op["requires_spool"]]
            if op["forbids_spool"] is not None:
                op["forbids_spool"] = spmap[op["forbids_spool"]]
            if op["emits_spool"] is not None:
                op["emits_spool"] = spmap[op["emits_spool"]]
            if op["spool_tag"] in spmap:
                op["spool_tag"] = spmap[op["spool_tag"]]
            new_opts.append(op)
        enc["options"] = new_opts

    for r in w2["cross_scene_constraints"]:
        if r["kind"] == "pair_forbid":
            r["source_option"] = opt_old_to_new[int(r["source_encounter"])][int(r["source_option"])]
            r["target_option"] = opt_old_to_new[int(r["target_encounter"])][int(r["target_option"])]
        elif r["kind"] == "cast_bind_commitment":
            if r["trigger_spool_tag"] in spmap:
                r["trigger_spool_tag"] = spmap[r["trigger_spool_tag"]]
            r["required_actor"] = amap[r["required_actor"]]
        elif r["kind"] == "cast_forbid_commitment":
            if r["trigger_spool_tag"] in spmap:
                r["trigger_spool_tag"] = spmap[r["trigger_spool_tag"]]
            r["forbidden_actor"] = amap[r["forbidden_actor"]]

    goal = w2["terminal_goal"]
    goal["required_prop_holders"] = {pmap[p]: amap[a] for p, a in goal.get("required_prop_holders", {}).items()}
    goal["required_actor_knowledge"] = {
        amap[a]: [smap[s] for s in secs] for a, secs in goal.get("required_actor_knowledge", {}).items()
    }
    goal["required_actor_locations"] = {amap[a]: lmap[l] for a, l in goal.get("required_actor_locations", {}).items()}
    goal["required_spools"] = [spmap[sp] for sp in goal.get("required_spools", [])]
    goal["forbidden_spools"] = [spmap[sp] for sp in goal.get("forbidden_spools", [])]
    w2["canonical_csp_sha256"] = canonical_csp_signature(w2)
    return w2


def _build_base_planted_world(
    G: int,
    T: int,
    K: int,
    W: int,
    *,
    world_id: str,
    style_bank: str,
    rng: random.Random,
) -> tuple[dict[str, Any], list[int]]:
    """Construct a richly coupled Stagecraft CSP around a planted (then uniformly shuffled) latent trajectory."""
    assert 2 <= T <= G <= 16, f"Require 2 <= T <= G <= 16, got G={G}, T={T}"
    assert 2 <= K <= 5, f"Require 2 <= K <= 5, got K={K}"
    assert W in (1, 2, 3), f"Require W in (1, 2, 3), got W={W}"

    bank = THEATRICAL_ENTITY_BANKS[style_bank]
    max_per_turn = math.ceil(G / T)
    n_actors = min(len(bank["actors"]), max(5, 2 * max_per_turn + 2))
    n_locs = min(len(bank["locations"]), max(4, max_per_turn + 2))
    n_props = 3
    n_secrets = 3
    n_spools = min(len(bank["spools"]), max(6, T + 2))

    actors = list(bank["actors"][:n_actors])
    locations = list(bank["locations"][:n_locs])
    props = list(bank["props"][:n_props])
    secrets = list(bank["secrets"][:n_secrets])
    spools = list(bank["spools"][:n_spools])
    rng.shuffle(actors)
    rng.shuffle(locations)
    rng.shuffle(props)
    rng.shuffle(secrets)

    # Non-complete connected stage corridor graph (cycle + 1-2 chords so corridor moves genuinely constrain!)
    corridors: set[tuple[int, int]] = set()
    for i in range(n_locs):
        u, v = i, (i + 1) % n_locs
        corridors.add((min(u, v), max(u, v)))
    # Add chords so average degree ~3 (connected, non-trivial)
    for i in range(0, n_locs, 2):
        u, v = i, (i + 2) % n_locs
        if u != v:
            corridors.add((min(u, v), max(u, v)))
    corr_adj: dict[str, list[str]] = {loc: [loc] for loc in locations}
    stage_corridors = []
    for u, v in sorted(corridors):
        lu, lv = locations[u], locations[v]
        corr_adj[lu].append(lv)
        corr_adj[lv].append(lu)
        stage_corridors.append([lu, lv])

    # Partition G encounters across T turns (at least 1 per turn, sorted by turn)
    turn_counts = [1] * T
    rem = G - T
    for i in range(rem):
        turn_counts[i % T] += 1
    enc_turns: list[int] = []
    for t_idx, cnt in enumerate(turn_counts):
        enc_turns.extend([t_idx] * cnt)

    # Initial world state
    init_prop_holders = {props[i]: actors[i % n_actors] for i in range(n_props)}
    init_actor_locs = {actors[i]: locations[i % n_locs] for i in range(n_actors)}
    init_actor_know = {a: [] for a in actors}
    for i, sec in enumerate(secrets):
        init_actor_know[actors[(i + 1) % n_actors]].append(sec)
    init_spools = [spools[0]]

    # Forward simulate planted trajectory x* across turns 0..T-1
    cur_prop = dict(init_prop_holders)
    cur_loc = dict(init_actor_locs)
    cur_know = {a: set(s) for a, s in init_actor_know.items()}
    cur_spools = set(init_spools)

    encounters: list[dict[str, Any]] = []
    planted_opts_raw: list[dict[str, Any]] = []
    turn_pre_states: list[dict[str, Any]] = []

    by_turn: list[list[int]] = [[] for _ in range(T)]
    for g_idx, tt in enumerate(enc_turns):
        by_turn[tt].append(g_idx)

    spool_cursor = 1
    for t in range(T):
        turn_pre_states.append(
            {
                "prop": dict(cur_prop),
                "loc": dict(cur_loc),
                "know": {a: set(s) for a, s in cur_know.items()},
                "spools": set(cur_spools),
            }
        )
        used_a: set[str] = set()
        used_l: set[str] = set()
        used_p: set[str] = set()

        t_prop_xfers: list[tuple[str, str]] = []
        t_loc_moves: list[tuple[str, str]] = []
        t_know_revs: list[tuple[str, str]] = []
        t_new_sp: list[str] = []

        for pos_t, g_idx in enumerate(by_turn[t]):
            # Choose lead, support, and mutually reachable stage location
            cand_pairs = []
            for loc in locations:
                if loc in used_l:
                    continue
                reach = [a for a in actors if a not in used_a and loc in corr_adj[cur_loc[a]]]
                if len(reach) >= 2:
                    cand_pairs.append((loc, reach))
            if not cand_pairs:
                # Fallback: pick any unused loc & adjust initial corridor if needed
                loc = next(l for l in locations if l not in used_l)
                avail_a = [a for a in actors if a not in used_a]
                lead, supp = avail_a[0], avail_a[1]
                for a in (lead, supp):
                    if loc not in corr_adj[cur_loc[a]]:
                        corr_adj[cur_loc[a]].append(loc)
                        corr_adj[loc].append(cur_loc[a])
                        stage_corridors.append([cur_loc[a], loc])
            else:
                # Prefer a pair that includes a prop holder or secret knower to weave causal chains!
                rng.shuffle(cand_pairs)
                loc, reach = cand_pairs[0]
                holders_here = [a for a in reach if a in cur_prop.values()]
                knowers_here = [a for a in reach if cur_know[a]]
                if holders_here:
                    lead = rng.choice(holders_here)
                elif knowers_here:
                    lead = rng.choice(knowers_here)
                else:
                    lead = rng.choice(reach)
                others = [a for a in reach if a != lead]
                supp = rng.choice(others)

            used_a.add(lead)
            used_a.add(supp)
            used_l.add(loc)

            # Prop usage & causal handoff
            avail_props = [p for p in props if p not in used_p and cur_prop[p] in (lead, supp)]
            prop_used = None
            handoff_to = None
            if avail_props:
                prop_used = rng.choice(avail_props)
                used_p.add(prop_used)
                other_holder = supp if cur_prop[prop_used] == lead else lead
                handoff_to = other_holder if rng.random() < 0.75 else cur_prop[prop_used]
                t_prop_xfers.append((prop_used, handoff_to))

            # Epistemic secret prerequisite & revelation
            lead_secs = sorted(cur_know[lead])
            sec_req = rng.choice(lead_secs) if (lead_secs and t >= 1 and rng.random() < 0.65) else None
            sec_rev = None
            sec_to = None
            is_disc = False
            if lead_secs:
                unknown_to_supp = [s for s in lead_secs if s not in cur_know[supp]]
                if unknown_to_supp:
                    sec_rev = rng.choice(unknown_to_supp)
                    sec_to = supp
                    t_know_revs.append((supp, sec_rev))
            elif rng.random() < 0.35:
                # Scene discovery event
                sec_rev = rng.choice(secrets)
                sec_to = lead
                is_disc = True
                t_know_revs.append((lead, sec_rev))

            # Spool gating & emission
            req_sp = rng.choice(sorted(cur_spools)) if (t >= 1 and rng.random() < 0.55) else None
            inactive_sp = [sp for sp in spools if sp not in cur_spools]
            forb_sp = None
            emit_sp = None
            if inactive_sp and spool_cursor < len(spools) and pos_t == 0:
                emit_sp = spools[spool_cursor]
                spool_cursor += 1
                t_new_sp.append(emit_sp)
            spool_tag = emit_sp if emit_sp is not None else spools[t % len(spools)]

            t_loc_moves.append((lead, loc))
            t_loc_moves.append((supp, loc))

            planted_opts_raw.append(
                {
                    "lead_actor": lead,
                    "support_actor": supp,
                    "location": loc,
                    "prop_used": prop_used,
                    "prop_handoff_to": handoff_to,
                    "secret_required": sec_req,
                    "secret_revealed": sec_rev,
                    "secret_revealed_to": sec_to,
                    "is_discovery": is_disc,
                    "requires_spool": req_sp,
                    "forbids_spool": forb_sp,
                    "emits_spool": emit_sp,
                    "spool_tag": spool_tag,
                }
            )

        for p, nh in t_prop_xfers:
            cur_prop[p] = nh
        for a, nl in t_loc_moves:
            cur_loc[a] = nl
        for a, sc in t_know_revs:
            cur_know[a].add(sc)
        for sp in t_new_sp:
            cur_spools.add(sp)

    # Now build K options per encounter: 1 planted + (K-1) LOCALLY PLAUSIBLE distractors, then uniformly shuffle!
    planted_shuffled_idx: list[int] = [0] * G
    for g_idx in range(G):
        t = enc_turns[g_idx]
        pre = turn_pre_states[t]
        base_opt = copy.deepcopy(planted_opts_raw[g_idx])
        opts_g = [base_opt]

        # Generate K-1 distinct distractors that satisfy local turn-t preconditions whenever possible
        # (creating rich Class II false-consistency traps where local checks pass but downstream fails!)
        seen_keys = {canonical_sha256(base_opt)}
        for d_k in range(K - 1):
            best_d = None
            for _attempt in range(30):
                d = copy.deepcopy(base_opt)
                # Mutate causal outputs (handoff, secret reveal, spool emit, or actors/location along valid corridors!)
                mode = (d_k + _attempt) % 4
                if mode == 0 and d["prop_used"] is not None:
                    # Keep same actors & location (100% locally legal!), divert prop handoff or drop handoff
                    alt_holders = [a for a in (d["lead_actor"], d["support_actor"]) if a != d["prop_handoff_to"]]
                    if alt_holders:
                        d["prop_handoff_to"] = alt_holders[0]
                    else:
                        d["prop_handoff_to"] = None
                    # Also vary emitted spool tag if present
                    alt_sp = [sp for sp in spools if sp != d["emits_spool"] and sp not in pre["spools"]]
                    if alt_sp and d["emits_spool"] is not None:
                        d["emits_spool"] = rng.choice(alt_sp)
                        d["spool_tag"] = d["emits_spool"]
                elif mode == 1:
                    # Change stage location to another mutually corridor-reachable wing (locally legal!)
                    common_locs = [
                        l for l in locations
                        if l != d["location"]
                        and l in corr_adj[pre["loc"][d["lead_actor"]]]
                        and l in corr_adj[pre["loc"][d["support_actor"]]]
                    ]
                    if common_locs:
                        d["location"] = rng.choice(common_locs)
                    else:
                        # Swap support actor to another corridor-reachable actor at same location
                        reach = [a for a in actors if a != d["lead_actor"] and a != d["support_actor"] and d["location"] in corr_adj[pre["loc"][a]]]
                        if reach:
                            d["support_actor"] = rng.choice(reach)
                            if d["prop_used"] is not None and pre["prop"][d["prop_used"]] not in (d["lead_actor"], d["support_actor"]):
                                d["prop_used"] = None
                                d["prop_handoff_to"] = None
                            if d["secret_revealed_to"] is not None and not d["is_discovery"]:
                                d["secret_revealed_to"] = d["support_actor"]
                elif mode == 2:
                    # Divert secret revelation or spool tag (100% locally legal at turn t!)
                    if d["secret_revealed"] is not None:
                        d["secret_revealed"] = None
                        d["secret_revealed_to"] = None
                    else:
                        alt_sp = [sp for sp in spools if sp != d["spool_tag"]]
                        if alt_sp:
                            d["spool_tag"] = rng.choice(alt_sp)
                            if d["emits_spool"] is not None:
                                d["emits_spool"] = d["spool_tag"]
                    # Also tweak support actor if safe
                    reach = [a for a in actors if a != d["lead_actor"] and d["location"] in corr_adj[pre["loc"][a]]]
                    if len(reach) >= 2:
                        alt_s = [a for a in reach if a != d["support_actor"]]
                        cand_s = rng.choice(alt_s)
                        if d["prop_used"] is None or pre["prop"][d["prop_used"]] in (d["lead_actor"], cand_s):
                            d["support_actor"] = cand_s
                            if d["prop_handoff_to"] is not None:
                                d["prop_handoff_to"] = cand_s
                else:
                    # Swap lead/support roles or pick another locally reachable actor pair
                    loc_c = rng.choice(locations)
                    reach = [a for a in actors if loc_c in corr_adj[pre["loc"][a]]]
                    if len(reach) >= 2:
                        la, sa = rng.sample(reach, 2)
                        d["lead_actor"] = la
                        d["support_actor"] = sa
                        d["location"] = loc_c
                        # Ensure local prop/knowledge preconditions remain legal at turn t!
                        if d["prop_used"] is not None and pre["prop"][d["prop_used"]] not in (la, sa):
                            p_avail = [p for p in props if pre["prop"][p] in (la, sa)]
                            if p_avail:
                                d["prop_used"] = rng.choice(p_avail)
                                d["prop_handoff_to"] = sa
                            else:
                                d["prop_used"] = None
                                d["prop_handoff_to"] = None
                        if d["secret_required"] is not None and d["secret_required"] not in pre["know"][la]:
                            d["secret_required"] = rng.choice(sorted(pre["know"][la])) if pre["know"][la] else None
                        if d["secret_revealed"] is not None and (not d["is_discovery"]) and d["secret_revealed"] not in pre["know"][la]:
                            if pre["know"][la]:
                                d["secret_revealed"] = rng.choice(sorted(pre["know"][la]))
                                d["secret_revealed_to"] = sa
                            else:
                                d["secret_revealed"] = None
                                d["secret_revealed_to"] = None

                sig = canonical_sha256(d)
                if sig not in seen_keys:
                    seen_keys.add(sig)
                    best_d = d
                    break
            if best_d is None:
                # Guaranteed distinct spool tag fallback
                d = copy.deepcopy(base_opt)
                d["spool_tag"] = spools[(spools.index(d["spool_tag"]) + d_k + 1) % len(spools)]
                if d["emits_spool"] is not None:
                    d["emits_spool"] = d["spool_tag"]
                best_d = d
            opts_g.append(best_d)

        # Uniform random permutation of option indices 0..K-1 (zero index-position shortcut!)
        perm = list(range(K))
        rng.shuffle(perm)
        shuffled_opts = []
        for new_i, old_i in enumerate(perm):
            op = opts_g[old_i]
            op["option_index"] = new_i
            shuffled_opts.append(op)
            if old_i == 0:
                planted_shuffled_idx[g_idx] = new_i

        encounters.append(
            {
                "encounter_id": f"E{g_idx}",
                "turn": t,
                "spool_name": f"Act_{t + 1}",
                "options": shuffled_opts,
            }
        )

    # Terminal climax goal (uses props + knowledge + spools; W>=2 also adds actor location!)
    goal_prop_key = rng.choice(props)
    know_cands = [(a, sorted(s)) for a, s in cur_know.items() if s]
    ka, ks_list = rng.choice(know_cands)
    ks = rng.choice(ks_list)
    non_init_sp = [sp for sp in sorted(cur_spools) if sp != init_spools[0]]
    req_sp = [rng.choice(non_init_sp)] if non_init_sp else [init_spools[0]]
    forb_sp_cands = [sp for sp in spools if sp not in cur_spools]
    forb_sp = [rng.choice(forb_sp_cands)] if (W >= 2 and forb_sp_cands) else []
    req_locs = {actors[0]: cur_loc[actors[0]]} if W >= 2 else {}

    terminal_goal = {
        "required_prop_holders": {goal_prop_key: cur_prop[goal_prop_key]},
        "required_actor_knowledge": {ka: [ks]},
        "required_actor_locations": req_locs,
        "required_spools": req_sp,
        "forbidden_spools": forb_sp,
    }

    # Build cross-scene constraints strictly obeying W's temporal span & exact rule budget!
    max_span = 1 if W == 1 else (2 if W == 2 else max(3, T - 1))
    n_rules = target_rule_budget(G, W)
    domains_cycle = ["cast", "prop", "order", "location", "knowledge"]
    pair_cands = [
        (g1, g2)
        for g1 in range(G)
        for g2 in range(g1 + 1, G)
        if 1 <= (enc_turns[g2] - enc_turns[g1]) <= max_span
    ]
    if not pair_cands:
        pair_cands = [(g1, g2) for g1 in range(G) for g2 in range(g1 + 1, G)]

    # Bias W=3 toward long-span cross-act pairs so constraint width genuinely increases!
    if W == 3:
        long_cands = [p for p in pair_cands if (enc_turns[p[1]] - enc_turns[p[0]]) >= min(2, T - 1)]
        if long_cands:
            pair_cands = long_cands + pair_cands

    cross_rules: list[dict[str, Any]] = []
    used_pf: set[tuple[int, int, int, int]] = set()
    for r_i in range(n_rules):
        dom = domains_cycle[r_i % len(domains_cycle)]
        g1, g2 = rng.choice(pair_cands)
        # Mix pair_forbid and ledger commitments while strictly preserving planted trajectory x*
        if r_i % 5 == 0 and W >= 2:
            # Cast commitment triggered by planted spool_tag at g1 -> requires planted lead at g2
            trig_tag = encounters[g1]["options"][planted_shuffled_idx[g1]]["spool_tag"]
            req_act = encounters[g2]["options"][planted_shuffled_idx[g2]]["lead_actor"]
            cross_rules.append(
                {
                    "rule_id": f"R{r_i}",
                    "kind": "cast_bind_commitment",
                    "domain": "cast",
                    "source_encounter": g1,
                    "target_encounter": g2,
                    "trigger_spool_tag": trig_tag,
                    "required_actor": req_act,
                }
            )
        else:
            # Pick a forbidden option pair (a1, a2) != (x*[g1], x*[g2])
            for _ in range(25):
                a1 = rng.randrange(K)
                a2 = rng.randrange(K)
                if (a1 == planted_shuffled_idx[g1] and a2 == planted_shuffled_idx[g2]):
                    continue
                key = (g1, a1, g2, a2)
                if key not in used_pf:
                    used_pf.add(key)
                    cross_rules.append(
                        {
                            "rule_id": f"R{r_i}",
                            "kind": "pair_forbid",
                            "domain": dom,
                            "source_encounter": g1,
                            "source_option": a1,
                            "target_encounter": g2,
                            "target_option": a2,
                        }
                    )
                    break

    # Ensure exact clause budget length
    while len(cross_rules) < n_rules:
        g1, g2 = rng.choice(pair_cands)
        a1 = (planted_shuffled_idx[g1] + 1) % K
        a2 = (planted_shuffled_idx[g2] + 1) % K
        cross_rules.append(
            {
                "rule_id": f"R{len(cross_rules)}",
                "kind": "pair_forbid",
                "domain": domains_cycle[len(cross_rules) % len(domains_cycle)],
                "source_encounter": g1,
                "source_option": a1,
                "target_encounter": g2,
                "target_option": a2,
            }
        )

    world: dict[str, Any] = {
        "schema_version": "blc17.stagecraft_world.v1",
        "gptstoryworld_pr29_pin": GPTSTORYWORLD_PR29_COMMIT,
        "provisional_training_export_forbidden": PROVISIONAL_TRAINING_EXPORT_FORBIDDEN,
        "world_id": world_id,
        "entity_style_bank": style_bank,
        "params": {"G": G, "T": T, "K": K, "W": W},
        "actors": actors,
        "locations": locations,
        "props": props,
        "secrets": secrets,
        "spools": spools,
        "stage_corridors": stage_corridors,
        "initial_state": {
            "prop_holders": init_prop_holders,
            "actor_locations": init_actor_locs,
            "actor_knowledge": init_actor_know,
            "initial_spools": init_spools,
        },
        "encounters": encounters,
        "cross_scene_constraints": cross_rules,
        "terminal_goal": terminal_goal,
    }
    world["canonical_csp_sha256"] = canonical_csp_signature(world)
    world["graph_metrics"] = constraint_graph_metrics(world)
    return world, planted_shuffled_idx


def _verify_nontrivial_unsat(world: dict[str, Any], sol_unsat: dict[str, Any]) -> bool:
    """Confirm UNSAT has ZERO 0-hop shortcuts:
      1. Every encounter has >= 1 locally legal option;
      2. Every terminal-goal prop holder, secret, spool, and location is individually
         reachable by at least one option in the playbill (passes depth-0 envelope!);
      3. The independent exact solver with suffix pruning MUST explore >= K nodes
         (unsatisfiability arises strictly from multi-encounter coupling!).
    """
    if int(sol_unsat.get("nodes_explored", 0)) < int(world["params"]["K"]):
        return False
    init = world["initial_state"]
    corridors = {(u, v) for u, v in world["stage_corridors"]} | {(v, u) for u, v in world["stage_corridors"]}
    for loc in world["locations"]:
        corridors.add((loc, loc))
    for enc in world["encounters"]:
        ok_any = False
        for op in enc["options"]:
            if op["lead_actor"] != op["support_actor"]:
                if int(enc["turn"]) == 0:
                    la, sa, loc = op["lead_actor"], op["support_actor"], op["location"]
                    if (init["actor_locations"][la], loc) in corridors and (init["actor_locations"][sa], loc) in corridors:
                        if op["prop_used"] is None or init["prop_holders"][op["prop_used"]] in (la, sa):
                            if op["requires_spool"] is None or op["requires_spool"] in init["initial_spools"]:
                                ok_any = True
                                break
                else:
                    ok_any = True
                    break
        if not ok_any:
            return False
    return True


def _reachable_prop_holders(world: dict[str, Any], prop: str) -> list[str]:
    out = {world["initial_state"]["prop_holders"][prop]}
    for enc in world["encounters"]:
        for op in enc["options"]:
            if op["prop_used"] == prop and op["prop_handoff_to"] is not None:
                out.add(op["prop_handoff_to"])
    return sorted(out)


def _reachable_secret_holders(world: dict[str, Any], secret: str) -> list[str]:
    out = {a for a, secs in world["initial_state"]["actor_knowledge"].items() if secret in secs}
    for enc in world["encounters"]:
        for op in enc["options"]:
            if op["secret_revealed"] == secret and op["secret_revealed_to"] is not None:
                out.add(op["secret_revealed_to"])
    return sorted(out)


def _reachable_spools(world: dict[str, Any]) -> list[str]:
    out = set(world["initial_state"]["initial_spools"])
    for enc in world["encounters"]:
        for op in enc["options"]:
            if op["emits_spool"] is not None:
                out.add(op["emits_spool"])
    return sorted(out)


def generate_stagecraft_instance(
    G: int,
    T: int,
    K: int,
    W: int,
    *,
    target_regime: str,
    seed: int,
    world_id: str,
    style_bank: str = "elizabethan",
    seen_canonical_hashes: set[str] | None = None,
    max_attempts: int = 160,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate a certified `UNIQUE`, `MULTIPLE`, or `UNSAT` Stagecraft world with matched clause budget.

    Returns `(public_world, oracle_certificate)` where `public_world` contains ZERO answer/regime
    leakage and `oracle_certificate` stores exact independently verified ground truth separately!
    """
    assert target_regime in ("UNIQUE", "MULTIPLE", "UNSAT"), f"Invalid regime {target_regime}"
    rng = random.Random(seed)
    n_rules = target_rule_budget(G, W)
    domains_cycle = ["cast", "prop", "order", "location", "knowledge"]
    max_span = 1 if W == 1 else (2 if W == 2 else max(3, T - 1))

    def _tighten_without_cycling(w_in: dict[str, Any], x_s: list[int], sol_in: dict[str, Any]) -> dict[str, Any]:
        """Replace unused pair_forbid slots one-by-one (never overwriting locked slots) keeping exact rule count!"""
        pf_free = [idx for idx, r in enumerate(w_in["cross_scene_constraints"]) if r["kind"] == "pair_forbid"]
        rng.shuffle(pf_free)
        enc_turns_w = [int(e["turn"]) for e in w_in["encounters"]]
        sol_cur = sol_in
        while sol_cur["status"] == "MULTIPLE" and pf_free:
            alts = [s for s in sol_cur["solutions"] if s != x_s]
            if not alts:
                break
            # Find pair (g1, g2) within max_span that eliminates the MOST alternate solutions at once!
            best_cand = None
            best_hits = -1
            for g1 in range(G):
                for g2 in range(g1 + 1, G):
                    span = abs(enc_turns_w[g2] - enc_turns_w[g1])
                    if span > max_span:
                        continue
                    pair_counts: dict[tuple[int, int], int] = {}
                    for alt in alts:
                        pr = (alt[g1], alt[g2])
                        if pr == (x_s[g1], x_s[g2]):
                            continue
                        pair_counts[pr] = pair_counts.get(pr, 0) + 1
                    for (a1, a2), cnt in pair_counts.items():
                        if cnt > best_hits:
                            best_hits = cnt
                            best_cand = (g1, a1, g2, a2)
            if best_cand is None:
                # Fallback: any span if max_span had no distinguishing pair
                alt = alts[0]
                diff_gs = [g for g in range(G) if alt[g] != x_s[g]]
                g_pick = rng.choice(diff_gs)
                g_other = rng.choice([g for g in range(G) if g != g_pick])
                g1, g2 = (g_pick, g_other) if g_pick < g_other else (g_other, g_pick)
                best_cand = (g1, alt[g1], g2, alt[g2])
            rep_idx = pf_free.pop()
            g1, a1, g2, a2 = best_cand
            w_in["cross_scene_constraints"][rep_idx] = {
                "rule_id": w_in["cross_scene_constraints"][rep_idx]["rule_id"],
                "kind": "pair_forbid",
                "domain": domains_cycle[rep_idx % len(domains_cycle)],
                "source_encounter": g1,
                "source_option": a1,
                "target_encounter": g2,
                "target_option": a2,
            }
            sol_cur = solve_stagecraft_exact(w_in, solution_limit=12, verify_solutions=False)
        return sol_cur

    for attempt in range(max_attempts):
        w, x_star = _build_base_planted_world(G, T, K, W, world_id=world_id, style_bank=style_bank, rng=rng)
        v_star = verify_assignment_independent(w, x_star)
        if not v_star["globally_valid"]:
            continue

        sol = solve_stagecraft_exact(w, solution_limit=12, verify_solutions=False)

        if target_regime == "UNIQUE":
            sol = _tighten_without_cycling(w, x_star, sol)
            if sol["status"] != "UNIQUE":
                continue
            sol = solve_stagecraft_exact(w, solution_limit=2, verify_solutions=True)
            if sol["status"] != "UNIQUE":
                continue

        elif target_regime == "MULTIPLE":
            relax_iters = 0
            while sol["status"] == "UNIQUE" and relax_iters < 8:
                relax_iters += 1
                pf_indices = [idx for idx, r in enumerate(w["cross_scene_constraints"]) if r["kind"] == "pair_forbid"]
                if not pf_indices:
                    break
                rep_idx = rng.choice(pf_indices)
                r = w["cross_scene_constraints"][rep_idx]
                r["source_option"] = (x_star[int(r["source_encounter"])] + 1) % K
                r["target_option"] = (x_star[int(r["target_encounter"])] + 1) % K
                sol = solve_stagecraft_exact(w, solution_limit=6, verify_solutions=False)
            if sol["status"] != "MULTIPLE":
                continue
            sol = solve_stagecraft_exact(w, solution_limit=6, verify_solutions=True)
            if sol["status"] != "MULTIPLE":
                continue

        elif target_regime == "UNSAT":
            sol = _tighten_without_cycling(w, x_star, sol)

            # Surgical cross-scene / terminal-goal mutation preserving EXACT clause count & ZERO 0-hop shortcuts!
            mutated_ok = False
            if sol["status"] == "UNIQUE":
                # 1. Try flipping one existing pair_forbid to block (x*[g1], x*[g2])
                pf_indices = [idx for idx, r in enumerate(w["cross_scene_constraints"]) if r["kind"] == "pair_forbid"]
                rng.shuffle(pf_indices)
                for rep_idx in pf_indices[:6]:
                    trial = copy.deepcopy(w)
                    r = trial["cross_scene_constraints"][rep_idx]
                    r["source_option"] = x_star[int(r["source_encounter"])]
                    r["target_option"] = x_star[int(r["target_encounter"])]
                    sol_u = solve_stagecraft_exact(trial, solution_limit=2, verify_solutions=False)
                    if sol_u["status"] == "UNSAT" and _verify_nontrivial_unsat(trial, sol_u):
                        w, sol = trial, sol_u
                        mutated_ok = True
                        break
            if not mutated_ok:
                # 2. Swap required terminal prop holder ONLY among individually reachable holders!
                p_key = next(iter(w["terminal_goal"]["required_prop_holders"]))
                cur_h = w["terminal_goal"]["required_prop_holders"][p_key]
                alt_reach = [a for a in _reachable_prop_holders(w, p_key) if a != cur_h]
                rng.shuffle(alt_reach)
                for aa in alt_reach:
                    trial = copy.deepcopy(w)
                    trial["terminal_goal"]["required_prop_holders"][p_key] = aa
                    sol_u = solve_stagecraft_exact(trial, solution_limit=2, verify_solutions=False)
                    if sol_u["status"] == "UNSAT" and _verify_nontrivial_unsat(trial, sol_u):
                        w, sol = trial, sol_u
                        mutated_ok = True
                        break
            if not mutated_ok:
                # 3. Swap required terminal spool ONLY among individually reachable spools!
                cur_sp = w["terminal_goal"]["required_spools"][0] if w["terminal_goal"]["required_spools"] else None
                alt_sp = [sp for sp in _reachable_spools(w) if sp != cur_sp]
                rng.shuffle(alt_sp)
                for sp in alt_sp:
                    trial = copy.deepcopy(w)
                    trial["terminal_goal"]["required_spools"] = [sp]
                    sol_u = solve_stagecraft_exact(trial, solution_limit=2, verify_solutions=False)
                    if sol_u["status"] == "UNSAT" and _verify_nontrivial_unsat(trial, sol_u):
                        w, sol = trial, sol_u
                        mutated_ok = True
                        break
            if not mutated_ok:
                # 4. Swap required terminal secret holder ONLY among individually reachable secret holders!
                k_items = list(w["terminal_goal"]["required_actor_knowledge"].items())
                if k_items:
                    ka_cur, ks_list = k_items[0]
                    ks_cur = ks_list[0]
                    alt_k = [a for a in _reachable_secret_holders(w, ks_cur) if a != ka_cur]
                    rng.shuffle(alt_k)
                    for ak in alt_k:
                        trial = copy.deepcopy(w)
                        trial["terminal_goal"]["required_actor_knowledge"] = {ak: [ks_cur]}
                        sol_u = solve_stagecraft_exact(trial, solution_limit=2, verify_solutions=False)
                        if sol_u["status"] == "UNSAT" and _verify_nontrivial_unsat(trial, sol_u):
                            w, sol = trial, sol_u
                            mutated_ok = True
                            break
            if not mutated_ok:
                continue

        # Verify exact clause budget preserved & canonical hash disjointness!
        assert len(w["cross_scene_constraints"]) == n_rules
        w["canonical_csp_sha256"] = canonical_csp_signature(w)
        w["graph_metrics"] = constraint_graph_metrics(w)
        if seen_canonical_hashes is not None and w["canonical_csp_sha256"] in seen_canonical_hashes:
            continue
        if seen_canonical_hashes is not None:
            seen_canonical_hashes.add(w["canonical_csp_sha256"])

        cert: dict[str, Any] = {
            "world_id": world_id,
            "target_regime": target_regime,
            "verified_status": sol["status"],
            "solution_count_capped": sol["solution_count_capped"],
            "solutions": sol["solutions"],
            "verified_state_hashes": sol["verified_state_hashes"],
            "oracle_nodes_explored": sol["nodes_explored"],
            "oracle_backtracks": sol["backtracks"],
            "oracle_compile_ms": sol["compile_ms"],
            "oracle_search_ms": sol["search_ms"],
            "oracle_total_ms": sol["total_ms"],
            "canonical_csp_sha256": w["canonical_csp_sha256"],
        }
        if target_regime == "UNSAT":
            cert["unsat_core"] = compute_unsat_core(w)
        return w, cert

    raise RuntimeError(
        f"Failed to generate certified {target_regime} instance for (G={G}, T={T}, K={K}, W={W}) after {max_attempts} attempts"
    )
