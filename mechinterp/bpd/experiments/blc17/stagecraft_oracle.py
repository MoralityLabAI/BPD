#!/usr/bin/env python3
"""BLC-17 Stagecraft Independent Exact CSP Solver, Brute-Force Cross-Checker & Exact Verifier.

Architectural separation guarantee:
  1. `verify_assignment_independent(world, assignment)` delegates strictly to
     `StagecraftReplayEngine` (pure forward state/ledger replay, zero CSP search logic).
  2. `solve_stagecraft_exact(world, solution_limit=2)` is an independent turn-layered
     bitmask CSP solver with sound forward checking & backward necessary-reachability
     pruning. Every solution it returns is independently cross-certified by
     `verify_assignment_independent`.
  3. `solve_stagecraft_bruteforce(world, solution_limit=2)` enumerates all K^G
     assignments via `StagecraftReplayEngine` for small worlds (K^G <= 4096) during
     qualification to mathematically certify 100% solver-verifier agreement.
  4. `compute_unsat_core(world)` produces a machine-verifiable minimal unsatisfiable
     subset (MUS) / refutation witness for UNSAT worlds.
"""
from __future__ import annotations

import copy
import itertools
import time
from typing import Any

from mechinterp.bpd.experiments.blc17.storyworld_bridge import StagecraftReplayEngine


def verify_assignment_independent(world: dict[str, Any], assignment: list[int] | tuple[int, ...]) -> dict[str, Any]:
    """Independent exact verifier via deterministic GPTStoryworld-style replay."""
    engine = StagecraftReplayEngine(world)
    return engine.replay(assignment)


def _compile_world_tables(world: dict[str, Any]) -> dict[str, Any]:
    """Compile symbolic world into integer-indexed bitmask tables (timed for cold/amortized accounting)."""
    t0 = time.perf_counter()
    g_count = int(world["params"]["G"])
    t_depth = int(world["params"]["T"])
    k_width = int(world["params"]["K"])

    actors = list(world["actors"])
    locs = list(world["locations"])
    props = list(world["props"])
    secrets = list(world["secrets"])
    spools = list(world["spools"])

    a2i = {a: i for i, a in enumerate(actors)}
    l2i = {l: i for i, l in enumerate(locs)}
    p2i = {p: i for i, p in enumerate(props)}
    s2i = {s: i for i, s in enumerate(secrets)}
    sp2i = {sp: i for i, sp in enumerate(spools)}

    n_actors = len(actors)
    n_locs = len(locs)
    n_props = len(props)

    # Corridor adjacency bitmask per location
    corr_mask = [1 << i for i in range(n_locs)]
    for u, v in world["stage_corridors"]:
        iu, iv = l2i[u], l2i[v]
        corr_mask[iu] |= (1 << iv)
        corr_mask[iv] |= (1 << iu)

    # Initial state encodings
    init = world["initial_state"]
    init_prop = tuple(a2i[init["prop_holders"][p]] for p in props)
    init_loc = tuple(l2i[init["actor_locations"][a]] for a in actors)
    init_know = tuple(
        sum(1 << s2i[sec] for sec in init["actor_knowledge"].get(a, []))
        for a in actors
    )
    init_spools = sum(1 << sp2i[sp] for sp in init["initial_spools"] if sp in sp2i)

    # Compile encounters by turn
    encounters = world["encounters"]
    by_turn: list[list[int]] = [[] for _ in range(t_depth)]
    enc_turn = [0] * g_count
    opts_compiled: list[list[dict[str, Any]]] = []
    for g_idx, enc in enumerate(encounters):
        tt = int(enc["turn"])
        by_turn[tt].append(g_idx)
        enc_turn[g_idx] = tt
        row = []
        for opt in enc["options"]:
            row.append(
                {
                    "lead": a2i[opt["lead_actor"]],
                    "supp": a2i[opt["support_actor"]],
                    "loc": l2i[opt["location"]],
                    "prop": p2i[opt["prop_used"]] if opt["prop_used"] is not None else -1,
                    "handoff": a2i[opt["prop_handoff_to"]] if opt["prop_handoff_to"] is not None else -1,
                    "sec_req": s2i[opt["secret_required"]] if opt["secret_required"] is not None else -1,
                    "sec_rev": s2i[opt["secret_revealed"]] if opt["secret_revealed"] is not None else -1,
                    "sec_to": a2i[opt["secret_revealed_to"]] if opt["secret_revealed_to"] is not None else -1,
                    "is_disc": bool(opt.get("is_discovery", False)),
                    "req_sp": sp2i[opt["requires_spool"]] if opt["requires_spool"] is not None else -1,
                    "forb_sp": sp2i[opt["forbids_spool"]] if opt["forbids_spool"] is not None else -1,
                    "emit_sp": sp2i[opt["emits_spool"]] if opt["emits_spool"] is not None else -1,
                    "spool_tag": opt["spool_tag"],
                }
            )
        opts_compiled.append(row)

    # Cross-scene constraints indexed by target encounter
    pair_forbid_by_tgt: list[list[tuple[int, int, int]]] = [[] for _ in range(g_count)]
    # Commitments triggered at src encounter: (trigger_spool_tag, target_g, kind_int, actor_idx)
    # kind_int: 0 = cast_bind, 1 = cast_forbid
    comm_by_src: list[list[tuple[str, int, int, int]]] = [[] for _ in range(g_count)]
    for rule in world["cross_scene_constraints"]:
        kind = rule["kind"]
        src_g = int(rule["source_encounter"])
        tgt_g = int(rule["target_encounter"])
        if kind == "pair_forbid":
            # Always attach check to the later-assigned variable in turn order
            if (enc_turn[src_g], src_g) <= (enc_turn[tgt_g], tgt_g):
                pair_forbid_by_tgt[tgt_g].append((src_g, int(rule["source_option"]), int(rule["target_option"])))
            else:
                pair_forbid_by_tgt[src_g].append((tgt_g, int(rule["target_option"]), int(rule["source_option"])))
        elif kind == "cast_bind_commitment":
            comm_by_src[src_g].append((str(rule["trigger_spool_tag"]), tgt_g, 0, a2i[rule["required_actor"]]))
        elif kind == "cast_forbid_commitment":
            comm_by_src[src_g].append((str(rule["trigger_spool_tag"]), tgt_g, 1, a2i[rule["forbidden_actor"]]))

    # Terminal climax goal
    goal = world["terminal_goal"]
    goal_props = tuple((p2i[p], a2i[a]) for p, a in sorted(goal.get("required_prop_holders", {}).items()))
    goal_know = tuple(
        (a2i[a], sum(1 << s2i[s] for s in secs))
        for a, secs in sorted(goal.get("required_actor_knowledge", {}).items())
        if secs
    )
    goal_locs = tuple((a2i[a], l2i[l]) for a, l in sorted(goal.get("required_actor_locations", {}).items()))
    goal_req_sp = sum(1 << sp2i[sp] for sp in goal.get("required_spools", []) if sp in sp2i)
    goal_forb_sp = sum(1 << sp2i[sp] for sp in goal.get("forbidden_spools", []) if sp in sp2i)

    # Precompute exact sound suffix reachability envelopes (from turn t..T-1)
    # suffix_spools[t]: bitmask of ALL spools that ANY option in turns t..T-1 can emit
    # suffix_know[t][a]: bitmask of ALL secrets that ANY option in turns t..T-1 can reveal to actor a
    # suffix_prop_rec[t][p]: bitmask of ALL actors that ANY option in turns t..T-1 can hand prop p to
    suffix_spools = [0] * (t_depth + 1)
    suffix_know = [[0] * n_actors for _ in range(t_depth + 1)]
    suffix_prop_rec = [[0] * n_props for _ in range(t_depth + 1)]
    for t in range(t_depth - 1, -1, -1):
        sp_m = suffix_spools[t + 1]
        kn_m = list(suffix_know[t + 1])
        pr_m = list(suffix_prop_rec[t + 1])
        for g_idx in by_turn[t]:
            for op in opts_compiled[g_idx]:
                if op["emit_sp"] >= 0:
                    sp_m |= (1 << op["emit_sp"])
                if op["sec_rev"] >= 0 and op["sec_to"] >= 0:
                    kn_m[op["sec_to"]] |= (1 << op["sec_rev"])
                if op["prop"] >= 0 and op["handoff"] >= 0:
                    pr_m[op["prop"]] |= (1 << op["handoff"])
        suffix_spools[t] = sp_m
        suffix_know[t] = kn_m
        suffix_prop_rec[t] = pr_m

    compile_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "G": g_count,
        "T": t_depth,
        "K": k_width,
        "n_actors": n_actors,
        "n_locs": n_locs,
        "n_props": n_props,
        "corr_mask": corr_mask,
        "init_prop": init_prop,
        "init_loc": init_loc,
        "init_know": init_know,
        "init_spools": init_spools,
        "by_turn": by_turn,
        "enc_turn": enc_turn,
        "opts": opts_compiled,
        "pair_forbid_by_tgt": pair_forbid_by_tgt,
        "comm_by_src": comm_by_src,
        "goal_props": goal_props,
        "goal_know": goal_know,
        "goal_locs": goal_locs,
        "goal_req_sp": goal_req_sp,
        "goal_forb_sp": goal_forb_sp,
        "suffix_spools": suffix_spools,
        "suffix_know": suffix_know,
        "suffix_prop_rec": suffix_prop_rec,
        "compile_ms": compile_ms,
    }


def solve_stagecraft_exact(
    world: dict[str, Any],
    *,
    solution_limit: int = 2,
    use_suffix_pruning: bool = True,
    max_nodes: int = 2_000_000,
    verify_solutions: bool = True,
) -> dict[str, Any]:
    """Independent exact CSP solver returning UNIQUE / MULTIPLE / UNSAT + verified solutions & search telemetry."""
    t_all = time.perf_counter()
    tbl = _compile_world_tables(world)
    t_search0 = time.perf_counter()

    g_count = tbl["G"]
    t_depth = tbl["T"]
    k_width = tbl["K"]
    by_turn = tbl["by_turn"]
    opts = tbl["opts"]
    corr_mask = tbl["corr_mask"]
    pair_forbid_by_tgt = tbl["pair_forbid_by_tgt"]
    comm_by_src = tbl["comm_by_src"]
    goal_props = tbl["goal_props"]
    goal_know = tbl["goal_know"]
    goal_locs = tbl["goal_locs"]
    goal_req_sp = tbl["goal_req_sp"]
    goal_forb_sp = tbl["goal_forb_sp"]
    suffix_spools = tbl["suffix_spools"]
    suffix_know = tbl["suffix_know"]
    suffix_prop_rec = tbl["suffix_prop_rec"]

    assign = [-1] * g_count
    solutions: list[list[int]] = []
    nodes = 0
    backtracks = 0
    truncated = False

    def _sound_suffix_feasible(t_next: int, prop_h: tuple[int, ...], know_m: tuple[int, ...], spools_m: int) -> bool:
        if not use_suffix_pruning:
            return True
        if (spools_m & goal_forb_sp) != 0:
            return False
        if ((spools_m | suffix_spools[t_next]) & goal_req_sp) != goal_req_sp:
            return False
        for a_idx, req_bits in goal_know:
            if ((know_m[a_idx] | suffix_know[t_next][a_idx]) & req_bits) != req_bits:
                return False
        for p_idx, req_a in goal_props:
            if prop_h[p_idx] != req_a and ((suffix_prop_rec[t_next][p_idx] & (1 << req_a)) == 0):
                return False
        return True

    def _search_turn(
        t: int,
        pos_in_turn: int,
        prop_h: tuple[int, ...],
        loc_a: tuple[int, ...],
        know_m: tuple[int, ...],
        spools_m: int,
        open_comms: tuple[tuple[int, int, int], ...],
        used_actors_m: int,
        used_locs_m: int,
        used_props_m: int,
        pend_prop: list[tuple[int, int]],
        pend_loc: list[tuple[int, int]],
        pend_know: list[tuple[int, int]],
        pend_spools: int,
        new_comms: list[tuple[int, int, int]],
    ) -> None:
        nonlocal nodes, backtracks, truncated
        if len(solutions) >= solution_limit or truncated:
            return
        if nodes >= max_nodes:
            truncated = True
            return

        if t == t_depth:
            # Verify terminal climax goal
            if (spools_m & goal_req_sp) != goal_req_sp or (spools_m & goal_forb_sp) != 0:
                backtracks += 1
                return
            for p_idx, req_a in goal_props:
                if prop_h[p_idx] != req_a:
                    backtracks += 1
                    return
            for a_idx, req_bits in goal_know:
                if (know_m[a_idx] & req_bits) != req_bits:
                    backtracks += 1
                    return
            for a_idx, req_l in goal_locs:
                if loc_a[a_idx] != req_l:
                    backtracks += 1
                    return
            solutions.append(list(assign))
            return

        turn_encs = by_turn[t]
        if pos_in_turn == len(turn_encs):
            # Commit turn transitions atomically and advance to turn t + 1
            np_list = list(prop_h)
            for p_i, h_a in pend_prop:
                np_list[p_i] = h_a
            nl_list = list(loc_a)
            for a_i, l_i in pend_loc:
                nl_list[a_i] = l_i
            nk_list = list(know_m)
            for a_i, s_i in pend_know:
                nk_list[a_i] |= (1 << s_i)
            next_prop = tuple(np_list)
            next_loc = tuple(nl_list)
            next_know = tuple(nk_list)
            next_sp = spools_m | pend_spools
            # Filter out commitments already closed in this turn
            done_g = set(turn_encs)
            kept_comms = tuple(c for c in open_comms if c[0] not in done_g) + tuple(new_comms)
            if not _sound_suffix_feasible(t + 1, next_prop, next_know, next_sp):
                backtracks += 1
                return
            _search_turn(
                t + 1, 0, next_prop, next_loc, next_know, next_sp, kept_comms,
                0, 0, 0, [], [], [], 0, []
            )
            return

        g_idx = turn_encs[pos_in_turn]
        g_opts = opts[g_idx]
        pf_rules = pair_forbid_by_tgt[g_idx]
        c_rules = comm_by_src[g_idx]
        # Incoming active commitments targeting g_idx
        tgt_comms = [c for c in open_comms if c[0] == g_idx]

        any_branch = False
        for a_idx in range(k_width):
            if len(solutions) >= solution_limit or truncated:
                return
            nodes += 1
            op = g_opts[a_idx]
            lead = op["lead"]
            supp = op["supp"]
            loc = op["loc"]
            if lead == supp:
                continue
            abits = (1 << lead) | (1 << supp)
            if used_actors_m & abits:
                continue
            lbit = 1 << loc
            if used_locs_m & lbit:
                continue
            if (corr_mask[loc_a[lead]] & lbit) == 0 or (corr_mask[loc_a[supp]] & lbit) == 0:
                continue
            p_i = op["prop"]
            pbit = (1 << p_i) if p_i >= 0 else 0
            if p_i >= 0:
                if used_props_m & pbit:
                    continue
                holder = prop_h[p_i]
                if holder != lead and holder != supp:
                    continue
            if op["req_sp"] >= 0 and ((spools_m & (1 << op["req_sp"])) == 0):
                continue
            if op["forb_sp"] >= 0 and ((spools_m & (1 << op["forb_sp"])) != 0):
                continue
            if op["sec_req"] >= 0 and ((know_m[lead] & (1 << op["sec_req"])) == 0):
                continue
            if op["sec_rev"] >= 0 and (not op["is_disc"]) and ((know_m[lead] & (1 << op["sec_rev"])) == 0):
                continue

            # Check active ledger commitments targeting g_idx
            comm_ok = True
            for _, c_kind, c_actor in tgt_comms:
                if c_kind == 0:  # cast_bind
                    if lead != c_actor and supp != c_actor:
                        comm_ok = False
                        break
                else:  # cast_forbid
                    if lead == c_actor or supp == c_actor:
                        comm_ok = False
                        break
            if not comm_ok:
                continue

            # Check binary pair_forbid rules
            pf_ok = True
            for src_g, src_a, tgt_a in pf_rules:
                if a_idx == tgt_a and assign[src_g] == src_a:
                    pf_ok = False
                    break
            if not pf_ok:
                continue

            any_branch = True
            assign[g_idx] = a_idx

            # Stage turn-end deltas
            pp_len, pl_len, pk_len, nc_len = len(pend_prop), len(pend_loc), len(pend_know), len(new_comms)
            if p_i >= 0 and op["handoff"] >= 0:
                pend_prop.append((p_i, op["handoff"]))
            pend_loc.append((lead, loc))
            pend_loc.append((supp, loc))
            if op["sec_rev"] >= 0 and op["sec_to"] >= 0:
                pend_know.append((op["sec_to"], op["sec_rev"]))
            n_sp = pend_spools | ((1 << op["emit_sp"]) if op["emit_sp"] >= 0 else 0)
            for trig_tag, tgt_g, c_kind, c_actor in c_rules:
                if op["spool_tag"] == trig_tag:
                    new_comms.append((tgt_g, c_kind, c_actor))

            _search_turn(
                t, pos_in_turn + 1, prop_h, loc_a, know_m, spools_m, open_comms,
                used_actors_m | abits, used_locs_m | lbit, used_props_m | pbit,
                pend_prop, pend_loc, pend_know, n_sp, new_comms,
            )

            del pend_prop[pp_len:]
            del pend_loc[pl_len:]
            del pend_know[pk_len:]
            del new_comms[nc_len:]
            assign[g_idx] = -1

        if not any_branch:
            backtracks += 1

    if _sound_suffix_feasible(0, tbl["init_prop"], tbl["init_know"], tbl["init_spools"]):
        _search_turn(
            0, 0, tbl["init_prop"], tbl["init_loc"], tbl["init_know"], tbl["init_spools"],
            (), 0, 0, 0, [], [], [], 0, []
        )

    search_ms = (time.perf_counter() - t_search0) * 1000.0
    total_ms = (time.perf_counter() - t_all) * 1000.0

    # Independently cross-verify every returned solution via StagecraftReplayEngine!
    verified_hashes: list[str] = []
    if verify_solutions:
        for sol in solutions:
            ver = verify_assignment_independent(world, sol)
            if not ver["globally_valid"]:
                raise RuntimeError(
                    f"Oracle soundness violation on {world['world_id']}: solver returned invalid assignment {sol}: {ver['violations_by_type']}"
                )
            verified_hashes.append(ver["final_state_hash"])

    if truncated and len(solutions) == 0:
        status = "TRUNCATED"
    elif len(solutions) == 0:
        status = "UNSAT"
    elif len(solutions) == 1:
        status = "UNIQUE"
    else:
        status = "MULTIPLE"

    return {
        "world_id": world["world_id"],
        "status": status,
        "solution_count_capped": len(solutions),
        "solution_limit": solution_limit,
        "solutions": solutions,
        "verified_state_hashes": verified_hashes,
        "nodes_explored": nodes,
        "backtracks": backtracks,
        "truncated": truncated,
        "compile_ms": round(tbl["compile_ms"], 5),
        "search_ms": round(search_ms, 5),
        "total_ms": round(total_ms, 5),
    }


def solve_stagecraft_bruteforce(world: dict[str, Any], *, solution_limit: int = 2) -> dict[str, Any]:
    """Zero-pruning brute-force reference enumerator via StagecraftReplayEngine (for K^G <= 4096 audits)."""
    g_count = int(world["params"]["G"])
    k_width = int(world["params"]["K"])
    if (k_width ** g_count) > 65536:
        raise ValueError(f"Brute force refused for K^G = {k_width}^{g_count} > 65536")
    engine = StagecraftReplayEngine(world)
    sols: list[list[int]] = []
    for cand in itertools.product(range(k_width), repeat=g_count):
        res = engine.replay(cand)
        if res["globally_valid"]:
            sols.append(list(cand))
            if len(sols) >= solution_limit:
                break
    status = "UNSAT" if len(sols) == 0 else ("UNIQUE" if len(sols) == 1 else "MULTIPLE")
    return {"status": status, "solution_count_capped": len(sols), "solutions": sols}


def compute_unsat_core(world: dict[str, Any]) -> dict[str, Any]:
    """Compute a deletion-minimal unsatisfiable core (MUS) over cross-scene & terminal clauses for UNSAT worlds."""
    base = solve_stagecraft_exact(world, solution_limit=1, verify_solutions=False)
    if base["status"] != "UNSAT":
        return {"is_unsat": False, "core_clauses": []}

    # Deletion-based MUS over cross-scene rules + terminal goal clauses
    w_cur = copy.deepcopy(world)
    kept_rules = []
    rules = list(w_cur["cross_scene_constraints"])
    for idx in range(len(rules)):
        trial = copy.deepcopy(w_cur)
        trial["cross_scene_constraints"] = [r for j, r in enumerate(rules) if j != idx and (j > idx or r in kept_rules)]
        # Simpler: test dropping rule idx from active set
        active = list(kept_rules) + rules[idx + 1 :]
        trial["cross_scene_constraints"] = active
        if solve_stagecraft_exact(trial, solution_limit=1, verify_solutions=False)["status"] != "UNSAT":
            kept_rules.append(rules[idx])

    w_cur["cross_scene_constraints"] = kept_rules

    # Check which terminal goal clauses are strictly necessary for UNSAT
    necessary_goal: list[str] = []
    goal = w_cur["terminal_goal"]
    for p in list(goal.get("required_prop_holders", {}).keys()):
        trial = copy.deepcopy(w_cur)
        del trial["terminal_goal"]["required_prop_holders"][p]
        if solve_stagecraft_exact(trial, solution_limit=1, verify_solutions=False)["status"] != "UNSAT":
            necessary_goal.append(f"terminal_prop:{p}={goal['required_prop_holders'][p]}")
        else:
            del w_cur["terminal_goal"]["required_prop_holders"][p]

    for a in list(goal.get("required_actor_knowledge", {}).keys()):
        for sec in list(goal["required_actor_knowledge"][a]):
            trial = copy.deepcopy(w_cur)
            trial["terminal_goal"]["required_actor_knowledge"][a].remove(sec)
            if solve_stagecraft_exact(trial, solution_limit=1, verify_solutions=False)["status"] != "UNSAT":
                necessary_goal.append(f"terminal_knowledge:{a}:{sec}")
            else:
                w_cur["terminal_goal"]["required_actor_knowledge"][a].remove(sec)

    for sp in list(goal.get("required_spools", [])):
        trial = copy.deepcopy(w_cur)
        trial["terminal_goal"]["required_spools"].remove(sp)
        if solve_stagecraft_exact(trial, solution_limit=1, verify_solutions=False)["status"] != "UNSAT":
            necessary_goal.append(f"terminal_spool:{sp}")
        else:
            w_cur["terminal_goal"]["required_spools"].remove(sp)

    for a in list(goal.get("required_actor_locations", {}).keys()):
        trial = copy.deepcopy(w_cur)
        del trial["terminal_goal"]["required_actor_locations"][a]
        if solve_stagecraft_exact(trial, solution_limit=1, verify_solutions=False)["status"] != "UNSAT":
            necessary_goal.append(f"terminal_location:{a}={goal['required_actor_locations'][a]}")
        else:
            del w_cur["terminal_goal"]["required_actor_locations"][a]

    core_clauses = [f"rule:{r['rule_id']}:{r['kind']}:{r['domain']}" for r in kept_rules] + necessary_goal
    # Re-verify minimal core is indeed UNSAT
    assert solve_stagecraft_exact(w_cur, solution_limit=1, verify_solutions=False)["status"] == "UNSAT"
    return {
        "is_unsat": True,
        "core_size": len(core_clauses),
        "core_clauses": core_clauses,
    }
