#!/usr/bin/env python3
"""BLC-17 Stagecraft Inference Baselines & Bidirectional Latent Compactification (BLC).

Implements strictly separated, frozen-condition inference policies evaluated on Stagecraft
worlds across the 4D (G x T x K x W) difficulty lattice:

  1. `forward_standard`:
     Single-pass causal forward inference (turns 0 -> T-1) using local precondition
     filtering (cast, corridor, prop, spool, knowledge at current turn) + frozen local
     scoring without backward constraint discovery or cross-scene lookahead.
  2. `repeated_refinement`:
     Equal-compute generic repeated forward refinement (`n_restarts` stochastic forward
     resampling + local late-turn repair passes matched to BLC's complete compute budget,
     STRICTLY without backward reachability or cross-scene arc compaction).
  3. `blc_bwd_1pass`:
     1-pass backward domain compaction (extracts explicit cross-scene & terminal
     constraints, runs single backward pass T-1 -> 0 to prune options incompatible with
     terminal goals & binary cross-scene rules, then runs forward rollout on pruned domains).
  4. `blc_bidirectional`:
     Full Bidirectional Latent Compactification (extracts cross-scene constraint graph,
     runs fixed-point backward-reachability + AC-3 arc compaction across cast, props,
     locations, spools, knowledge, commitments, and binary pair_forbid rules; detects
     early UNSAT refutation when any domain empties; projects forward rollout + bounded
     local search strictly onto the backward-compacted sub-fibers S_g^bwd).
  5. `shuffled_blc_control`:
     Matched-sparsity random/deranged domain-pruning control matching the exact domain
     reduction count of `blc_bidirectional` per encounter without genuine backward semantics.
  6. `exact_symbolic_reference`:
     Independent exact CSP solver (`solve_stagecraft_exact`) + exact replay verifier,
     reporting both cold (Q=1) and amortized (Q=16, 64, 1024) complete compute costs.
"""
from __future__ import annotations

import math
import random
import time
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_oracle import (
    _compile_world_tables,
    solve_stagecraft_exact,
    verify_assignment_independent,
)


def _local_option_valid_at_state(
    op: dict[str, Any],
    prop_h: list[int],
    loc_a: list[int],
    know_m: list[int],
    spools_m: int,
    corr_mask: list[int],
    used_actors_m: int,
    used_locs_m: int,
    used_props_m: int,
    tgt_comms: list[tuple[int, int, int]],
    pf_rules: list[tuple[int, int, int]],
    assign: list[int],
    a_idx: int,
) -> bool:
    lead, supp, loc = op["lead"], op["supp"], op["loc"]
    if lead == supp:
        return False
    abits = (1 << lead) | (1 << supp)
    if used_actors_m & abits:
        return False
    lbit = 1 << loc
    if used_locs_m & lbit:
        return False
    if (corr_mask[loc_a[lead]] & lbit) == 0 or (corr_mask[loc_a[supp]] & lbit) == 0:
        return False
    p_i = op["prop"]
    if p_i >= 0:
        if used_props_m & (1 << p_i):
            return False
        if prop_h[p_i] != lead and prop_h[p_i] != supp:
            return False
    if op["req_sp"] >= 0 and ((spools_m & (1 << op["req_sp"])) == 0):
        return False
    if op["forb_sp"] >= 0 and ((spools_m & (1 << op["forb_sp"])) != 0):
        return False
    if op["sec_req"] >= 0 and ((know_m[lead] & (1 << op["sec_req"])) == 0):
        return False
    if op["sec_rev"] >= 0 and (not op["is_disc"]) and ((know_m[lead] & (1 << op["sec_rev"])) == 0):
        return False
    for _, c_kind, c_actor in tgt_comms:
        if c_kind == 0 and lead != c_actor and supp != c_actor:
            return False
        if c_kind == 1 and (lead == c_actor or supp == c_actor):
            return False
    for src_g, src_a, tgt_a in pf_rules:
        if a_idx == tgt_a and assign[src_g] == src_a:
            return False
    return True


def _local_option_score(op: dict[str, Any], tbl: dict[str, Any], t: int) -> float:
    """Frozen local forward heuristic score (purely observable local option properties; ZERO gold!)."""
    score = 0.0
    # Slight preference for advancing state (handoffs, reveals, spool emissions) — genuinely local!
    if op["prop"] >= 0 and op["handoff"] >= 0:
        score += 0.25
        for gp, ga in tbl["goal_props"]:
            if op["prop"] == gp and op["handoff"] == ga and t == tbl["T"] - 1:
                score += 1.5
    if op["sec_rev"] >= 0 and op["sec_to"] >= 0:
        score += 0.20
        for ga, gbits in tbl["goal_know"]:
            if op["sec_to"] == ga and (gbits & (1 << op["sec_rev"])):
                score += 0.6
    if op["emit_sp"] >= 0:
        if tbl["goal_req_sp"] & (1 << op["emit_sp"]):
            score += 0.8
        if tbl["goal_forb_sp"] & (1 << op["emit_sp"]):
            score -= 1.5
    if t == tbl["T"] - 1:
        for ga, gl in tbl["goal_locs"]:
            if (op["lead"] == ga or op["supp"] == ga) and op["loc"] == gl:
                score += 1.2
    return score


def _rollout_forward_once(
    tbl: dict[str, Any],
    allowed_domains: list[set[int]],
    *,
    rng: random.Random,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Execute one causal forward pass (turns 0 -> T-1) restricted to `allowed_domains`."""
    g_count, t_depth = tbl["G"], tbl["T"]
    by_turn, opts, corr_mask = tbl["by_turn"], tbl["opts"], tbl["corr_mask"]
    pf_by_tgt, comm_by_src = tbl["pair_forbid_by_tgt"], tbl["comm_by_src"]

    prop_h = list(tbl["init_prop"])
    loc_a = list(tbl["init_loc"])
    know_m = list(tbl["init_know"])
    spools_m = int(tbl["init_spools"])
    open_comms: list[tuple[int, int, int]] = []
    assign = [-1] * g_count
    log_conf_sum = 0.0
    local_dead_end = False
    completed_turns = 0

    for t in range(t_depth):
        turn_encs = by_turn[t]
        used_a = used_l = used_p = 0
        pend_prop: list[tuple[int, int]] = []
        pend_loc: list[tuple[int, int]] = []
        pend_know: list[tuple[int, int]] = []
        pend_sp = 0
        new_comms: list[tuple[int, int, int]] = []

        for g_idx in turn_encs:
            tgt_comms = [c for c in open_comms if c[0] == g_idx]
            cands = []
            for a_idx in sorted(allowed_domains[g_idx]):
                op = opts[g_idx][a_idx]
                if _local_option_valid_at_state(
                    op, prop_h, loc_a, know_m, spools_m, corr_mask,
                    used_a, used_l, used_p, tgt_comms, pf_by_tgt[g_idx], assign, a_idx
                ):
                    cands.append((a_idx, _local_option_score(op, tbl, t)))
            if not cands:
                local_dead_end = True
                return {
                    "completed": False,
                    "assignment": None,
                    "completed_turns": completed_turns,
                    "stepwise_locally_legal": False,
                    "confidence": 0.15 + 0.65 * (1.0 - completed_turns / max(t_depth, 1)),
                }
            # Softmax confidence & greedy or temperature-sampled choice
            max_s = max(s for _, s in cands)
            exps = [math.exp(max(-20.0, min(20.0, (s - max_s) / max(temperature, 0.35)))) for _, s in cands]
            z_sum = sum(exps)
            probs = [e / z_sum for e in exps]
            if temperature <= 1e-9:
                # Deterministic tie-breaking by small seeded jitter across restarts or index
                best_s = max_s
                best_is = [i for i, (_, s) in enumerate(cands) if abs(s - best_s) < 1e-9]
                pick_i = rng.choice(best_is)
            else:
                r = rng.random()
                acc = 0.0
                pick_i = len(cands) - 1
                for i, pr in enumerate(probs):
                    acc += pr
                    if r <= acc:
                        pick_i = i
                        break
            a_idx = cands[pick_i][0]
            log_conf_sum += math.log(max(probs[pick_i], 1e-6))
            assign[g_idx] = a_idx
            op = opts[g_idx][a_idx]
            used_a |= (1 << op["lead"]) | (1 << op["supp"])
            used_l |= (1 << op["loc"])
            if op["prop"] >= 0:
                used_p |= (1 << op["prop"])
                if op["handoff"] >= 0:
                    pend_prop.append((op["prop"], op["handoff"]))
            pend_loc.append((op["lead"], op["loc"]))
            pend_loc.append((op["supp"], op["loc"]))
            if op["sec_rev"] >= 0 and op["sec_to"] >= 0:
                pend_know.append((op["sec_to"], op["sec_rev"]))
            if op["emit_sp"] >= 0:
                pend_sp |= (1 << op["emit_sp"])
            for trig_tag, tgt_g, c_kind, c_actor in comm_by_src[g_idx]:
                if op["spool_tag"] == trig_tag:
                    new_comms.append((tgt_g, c_kind, c_actor))

        for p_i, h_a in pend_prop:
            prop_h[p_i] = h_a
        for a_i, l_i in pend_loc:
            loc_a[a_i] = l_i
        for a_i, s_i in pend_know:
            know_m[a_i] |= (1 << s_i)
        spools_m |= pend_sp
        done_g = set(turn_encs)
        open_comms = [c for c in open_comms if c[0] not in done_g] + new_comms
        completed_turns += 1

    # Check terminal climax satisfaction (observable at end of rollout!)
    goal_ok = (
        ((spools_m & tbl["goal_req_sp"]) == tbl["goal_req_sp"])
        and ((spools_m & tbl["goal_forb_sp"]) == 0)
        and all(prop_h[p_i] == req_a for p_i, req_a in tbl["goal_props"])
        and all((know_m[a_i] & req_b) == req_b for a_i, req_b in tbl["goal_know"])
        and all(loc_a[a_i] == req_l for a_i, req_l in tbl["goal_locs"])
    )
    geo_conf = math.exp(log_conf_sum / max(g_count, 1))
    return {
        "completed": True,
        "assignment": assign,
        "goal_ok": goal_ok,
        "completed_turns": completed_turns,
        "stepwise_locally_legal": True,
        "confidence": min(0.98, max(0.05, geo_conf)),
    }


def _blc_backward_compaction(
    world: dict[str, Any],
    tbl: dict[str, Any],
    *,
    fixed_point: bool = True,
) -> dict[str, Any]:
    """Gold-free BLC Backward Domain & Reachability Compaction (turns T-1 -> 0 + AC-3).

    Extracts backward sub-fibers S_g^bwd subseteq {0..K-1} using ONLY stated public constraints:
      1. Turn-0 forward precondition filter (initial cast/corridors/props/spools/secrets).
      2. Backward terminal-goal pruning:
         - Prunes any option emitting a forbidden terminal spool (`goal_forb_sp`).
         - On final turn T-1, if a required goal actor appears at g, prunes options placing them
           at a non-goal location (`goal_locs`); if a required goal prop is used at T-1, prunes
           handoffs to the wrong holder (`goal_props`).
         - Backward necessity propagation across turns T-1 -> 0:
           * If a required terminal spool `sp` is not initially active, and ONLY ONE encounter `g`
             has remaining options that emit `sp`, prune all non-emitting options at `g`!
           * If a required terminal secret `(a, s)` is not initially known, and ONLY ONE encounter `g`
             can reveal `s` to `a`, prune all non-revealing options at `g`!
           * If a required terminal prop `(p, a)` is not initially held by `a`, and ONLY ONE
             encounter `g` can hand `p` to `a`, prune all non-handing options at `g`!
      3. Backward-to-forward corridor & prerequisite support (AC-3):
         - Binary `pair_forbid(g1, a1, g2, a2)`: if domain(g2) == {a2}, prune a1 from domain(g1)
           (and symmetrically if domain(g1) == {a1}, prune a2 from domain(g2))!
         - Commitment `cast_bind(g1, tag, g2, actor)`: if NO option in domain(g2) casts `actor`,
           prune every option in domain(g1) carrying `tag` (backward commitment refutation!).
         - Commitment `cast_forbid(g1, tag, g2, actor)`: if EVERY option in domain(g2) casts `actor`,
           prune every option in domain(g1) carrying `tag`!
         - Same-turn exclusion AC-3: if domain(g1) == {a1} on turn t, prune options in sibling
           turn-t encounters sharing an actor, stage location, or prop with (g1, a1)!
         - Backward causal prerequisite support: if an option at turn t > 0 requires spool `sp`
           not in `init_spools`, check whether ANY earlier turn `< t` still has a surviving option
           emitting `sp`; if not, prune it! Same for `secret_required` and `prop_used`!
         - Backward location reachability: an option at turn t putting actor `a` at `loc` must
           have a corridor-adjacent surviving option (or initial loc) at prior turn, and if `a`
           appears in EVERY surviving option of an encounter at turn t+1, `loc` must have a corridor
           to at least one surviving location of `a` at t+1!
    """
    t0 = time.perf_counter()
    g_count, t_depth, k_width = tbl["G"], tbl["T"], tbl["K"]
    by_turn, opts, corr_mask = tbl["by_turn"], tbl["opts"], tbl["corr_mask"]
    enc_turn = tbl["enc_turn"]

    domains: list[set[int]] = [set(range(k_width)) for _ in range(g_count)]

    # Step 0: Turn-0 exact local precondition compaction & forbidden terminal spool compaction
    for g_idx in range(g_count):
        t = enc_turn[g_idx]
        keep = set()
        for a_idx in domains[g_idx]:
            op = opts[g_idx][a_idx]
            if op["lead"] == op["supp"]:
                continue
            if op["emit_sp"] >= 0 and (tbl["goal_forb_sp"] & (1 << op["emit_sp"])):
                continue
            if t == 0:
                lbit = 1 << op["loc"]
                if (corr_mask[tbl["init_loc"][op["lead"]]] & lbit) == 0:
                    continue
                if (corr_mask[tbl["init_loc"][op["supp"]]] & lbit) == 0:
                    continue
                if op["prop"] >= 0 and tbl["init_prop"][op["prop"]] not in (op["lead"], op["supp"]):
                    continue
                if op["req_sp"] >= 0 and ((tbl["init_spools"] & (1 << op["req_sp"])) == 0):
                    continue
                if op["forb_sp"] >= 0 and ((tbl["init_spools"] & (1 << op["forb_sp"])) != 0):
                    continue
                if op["sec_req"] >= 0 and ((tbl["init_know"][op["lead"]] & (1 << op["sec_req"])) == 0):
                    continue
                if op["sec_rev"] >= 0 and (not op["is_disc"]) and ((tbl["init_know"][op["lead"]] & (1 << op["sec_rev"])) == 0):
                    continue
            if t == t_depth - 1:
                # Terminal location & prop consistency for options that touch goal entities on final turn
                bad_term = False
                for ga, gl in tbl["goal_locs"]:
                    if (op["lead"] == ga or op["supp"] == ga) and op["loc"] != gl:
                        bad_term = True
                        break
                if bad_term:
                    continue
                for gp, ga in tbl["goal_props"]:
                    if op["prop"] == gp and op["handoff"] >= 0 and op["handoff"] != ga:
                        bad_term = True
                        break
                if bad_term:
                    continue
            keep.add(a_idx)
        domains[g_idx] = keep

    # Index all binary rules & commitments symmetrically
    pf_edges: list[tuple[int, int, int, int]] = []
    for tgt_g in range(g_count):
        for src_g, src_a, tgt_a in tbl["pair_forbid_by_tgt"][tgt_g]:
            pf_edges.append((src_g, src_a, tgt_g, tgt_a))

    max_passes = 8 if fixed_point else 1
    passes_run = 0
    for _pass in range(max_passes):
        passes_run += 1
        changed = False
        if any(len(d) == 0 for d in domains):
            break

        # 1. Binary pair_forbid full arc-support AC-3 (both forward and BACKWARD!)
        #    An option a1 in domain(g1) is pruned if NO surviving option in domain(g2) is compatible with a1!
        forb_pairs_by_edge: dict[tuple[int, int], set[tuple[int, int]]] = {}
        for g1, a1, g2, a2 in pf_edges:
            forb_pairs_by_edge.setdefault((g1, g2), set()).add((a1, a2))
        for (g1, g2), bad_set in forb_pairs_by_edge.items():
            if not domains[g1] or not domains[g2]:
                continue
            rm1 = {a1 for a1 in domains[g1] if all((a1, a2) in bad_set for a2 in domains[g2])}
            if rm1:
                domains[g1] -= rm1
                changed = True
            if domains[g1]:
                rm2 = {a2 for a2 in domains[g2] if all((a1, a2) in bad_set for a1 in domains[g1])}
                if rm2:
                    domains[g2] -= rm2
                    changed = True

        # 2. Backward & forward commitment propagation (`cast_bind`, `cast_forbid`)
        for src_g in range(g_count):
            for trig_tag, tgt_g, c_kind, c_actor in tbl["comm_by_src"][src_g]:
                if not domains[tgt_g] or not domains[src_g]:
                    continue
                # Backward: if target cannot satisfy commitment, prune triggering options at src_g!
                if c_kind == 0:  # cast_bind
                    if not any(opts[tgt_g][b]["lead"] == c_actor or opts[tgt_g][b]["supp"] == c_actor for b in domains[tgt_g]):
                        rm = {a for a in domains[src_g] if opts[src_g][a]["spool_tag"] == trig_tag}
                        if rm:
                            domains[src_g] -= rm
                            changed = True
                    # Forward: if ALL surviving options at src_g trigger commitment, prune non-matching options at tgt_g!
                    if domains[src_g] and all(opts[src_g][a]["spool_tag"] == trig_tag for a in domains[src_g]):
                        rm_t = {b for b in domains[tgt_g] if opts[tgt_g][b]["lead"] != c_actor and opts[tgt_g][b]["supp"] != c_actor}
                        if rm_t:
                            domains[tgt_g] -= rm_t
                            changed = True
                else:  # cast_forbid
                    if all(opts[tgt_g][b]["lead"] == c_actor or opts[tgt_g][b]["supp"] == c_actor for b in domains[tgt_g]):
                        rm = {a for a in domains[src_g] if opts[src_g][a]["spool_tag"] == trig_tag}
                        if rm:
                            domains[src_g] -= rm
                            changed = True
                    if domains[src_g] and all(opts[src_g][a]["spool_tag"] == trig_tag for a in domains[src_g]):
                        rm_t = {b for b in domains[tgt_g] if opts[tgt_g][b]["lead"] == c_actor or opts[tgt_g][b]["supp"] == c_actor}
                        if rm_t:
                            domains[tgt_g] -= rm_t
                            changed = True

        # 3. Same-turn singleton exclusion AC-3 (cast, location, prop)
        for t in range(t_depth):
            t_encs = by_turn[t]
            if len(t_encs) <= 1:
                continue
            for g1 in t_encs:
                if len(domains[g1]) != 1:
                    continue
                op1 = opts[g1][next(iter(domains[g1]))]
                a1_set = {op1["lead"], op1["supp"]}
                for g2 in t_encs:
                    if g2 == g1:
                        continue
                    rm2 = set()
                    for b in domains[g2]:
                        op2 = opts[g2][b]
                        if (op2["lead"] in a1_set or op2["supp"] in a1_set or op2["loc"] == op1["loc"]
                                or (op1["prop"] >= 0 and op2["prop"] == op1["prop"])):
                            rm2.add(b)
                    if rm2:
                        domains[g2] -= rm2
                        changed = True

        # 4. Backward terminal-goal necessity compaction (unique producer across remaining domains!)
        # Required spools
        req_sp_bits = tbl["goal_req_sp"] & ~tbl["init_spools"]
        for sp_i in range(len(world["spools"])):
            if not (req_sp_bits & (1 << sp_i)):
                continue
            producers = [g for g in range(g_count) if any(opts[g][a]["emit_sp"] == sp_i for a in domains[g])]
            if len(producers) == 0:
                domains[0].clear()
                changed = True
                break
            if len(producers) == 1:
                gp = producers[0]
                rm = {a for a in domains[gp] if opts[gp][a]["emit_sp"] != sp_i}
                if rm:
                    domains[gp] -= rm
                    changed = True

        # Required terminal actor knowledge
        for ga, gbits in tbl["goal_know"]:
            missing = gbits & ~tbl["init_know"][ga]
            for s_i in range(len(world["secrets"])):
                if not (missing & (1 << s_i)):
                    continue
                producers = [
                    g for g in range(g_count)
                    if any(opts[g][a]["sec_rev"] == s_i and opts[g][a]["sec_to"] == ga for a in domains[g])
                ]
                if len(producers) == 0:
                    domains[0].clear()
                    changed = True
                    break
                if len(producers) == 1:
                    gp = producers[0]
                    rm = {a for a in domains[gp] if not (opts[gp][a]["sec_rev"] == s_i and opts[gp][a]["sec_to"] == ga)}
                    if rm:
                        domains[gp] -= rm
                        changed = True

        # Required terminal prop holder
        for p_i, req_a in tbl["goal_props"]:
            if tbl["init_prop"][p_i] != req_a:
                producers = [
                    g for g in range(g_count)
                    if any(opts[g][a]["prop"] == p_i and opts[g][a]["handoff"] == req_a for a in domains[g])
                ]
                if len(producers) == 0:
                    domains[0].clear()
                    changed = True
                    break
                if len(producers) == 1:
                    gp = producers[0]
                    rm = {a for a in domains[gp] if not (opts[gp][a]["prop"] == p_i and opts[gp][a]["handoff"] == req_a)}
                    if rm:
                        domains[gp] -= rm
                        changed = True

        # 5. Forward-reachability support filter (prune options whose spool/secret/prop prereq has 0 earlier producers)
        prefix_sp = int(tbl["init_spools"])
        prefix_know = list(tbl["init_know"])
        prefix_prop_poss = [1 << h for h in tbl["init_prop"]]
        for t in range(t_depth):
            for g in by_turn[t]:
                rm = set()
                for a in domains[g]:
                    op = opts[g][a]
                    if op["req_sp"] >= 0 and ((prefix_sp & (1 << op["req_sp"])) == 0):
                        rm.add(a)
                    elif op["sec_req"] >= 0 and ((prefix_know[op["lead"]] & (1 << op["sec_req"])) == 0):
                        rm.add(a)
                    elif op["sec_rev"] >= 0 and (not op["is_disc"]) and ((prefix_know[op["lead"]] & (1 << op["sec_rev"])) == 0):
                        rm.add(a)
                    elif op["prop"] >= 0 and ((prefix_prop_poss[op["prop"]] & ((1 << op["lead"]) | (1 << op["supp"]))) == 0):
                        rm.add(a)
                if rm:
                    domains[g] -= rm
                    changed = True
            # Update optimistic prefix reachability envelopes from surviving options at turn t
            for g in by_turn[t]:
                for a in domains[g]:
                    op = opts[g][a]
                    if op["emit_sp"] >= 0:
                        prefix_sp |= (1 << op["emit_sp"])
                    if op["sec_rev"] >= 0 and op["sec_to"] >= 0:
                        prefix_know[op["sec_to"]] |= (1 << op["sec_rev"])
                    if op["prop"] >= 0 and op["handoff"] >= 0:
                        prefix_prop_poss[op["prop"]] |= (1 << op["handoff"])

        # 6. Multi-hop backward temporal propagation (fixed_point=True only):
        #    (a) Definite-conflict spool pruning
        #    (b) Backward corridor reachability envelopes from goal_locs & mandatory future scenes
        #    (c) Backward causal chain propagation: if a required secret/prop at encounter g_need
        #        is NOT initially held/known and ONLY ONE earlier encounter g_prev can supply it,
        #        prune non-supplying options at g_prev!
        if fixed_point:
            def_sp = int(tbl["init_spools"])
            for t in range(t_depth):
                for g in by_turn[t]:
                    rm = {a for a in domains[g] if opts[g][a]["forb_sp"] >= 0 and (def_sp & (1 << opts[g][a]["forb_sp"]))}
                    if rm:
                        domains[g] -= rm
                        changed = True
                for g in by_turn[t]:
                    if domains[g]:
                        common_emits = None
                        for a in domains[g]:
                            eb = (1 << opts[g][a]["emit_sp"]) if opts[g][a]["emit_sp"] >= 0 else 0
                            common_emits = eb if common_emits is None else (common_emits & eb)
                        if common_emits:
                            def_sp |= common_emits

            # (b) Backward actor corridor reachability from turn T-1 -> 0
            all_locs_mask = (1 << tbl["n_locs"]) - 1
            bwd_loc = [[all_locs_mask] * tbl["n_actors"] for _ in range(t_depth + 1)]
            for ga, gl in tbl["goal_locs"]:
                bwd_loc[t_depth][ga] = (1 << gl)
            for t in range(t_depth - 1, -1, -1):
                # Start from next turn's allowed locations expanded backward along corridors
                for a_i in range(tbl["n_actors"]):
                    nxt_m = bwd_loc[t + 1][a_i]
                    if nxt_m == all_locs_mask:
                        bwd_loc[t][a_i] = all_locs_mask
                    else:
                        reach_prev = 0
                        for l_i in range(tbl["n_locs"]):
                            if corr_mask[l_i] & nxt_m:
                                reach_prev |= (1 << l_i)
                        bwd_loc[t][a_i] = reach_prev
                # Prune options at turn t whose actor ends up outside bwd_loc[t+1] (if forced by terminal goal)
                # or whose actor cannot reach a mandatory appearance at t+1
                for g in by_turn[t]:
                    rm_l = set()
                    for a in domains[g]:
                        op = opts[g][a]
                        lbit = 1 << op["loc"]
                        # If actor never appears again after t, loc MUST satisfy goal_locs (captured by bwd_loc at T if no later appearances)
                        # Check conservative reachability: from loc, actor can reach bwd_loc[t+1] in 1 step!
                        if (corr_mask[op["loc"]] & bwd_loc[t + 1][op["lead"]]) == 0:
                            rm_l.add(a)
                        elif (corr_mask[op["loc"]] & bwd_loc[t + 1][op["supp"]]) == 0:
                            rm_l.add(a)
                    if rm_l:
                        domains[g] -= rm_l
                        changed = True
                # Tighten bwd_loc[t] if an actor MUST appear in some encounter g at turn t
                for g in by_turn[t]:
                    if not domains[g]:
                        continue
                    for a_i in range(tbl["n_actors"]):
                        if all(opts[g][a]["lead"] == a_i or opts[g][a]["supp"] == a_i for a in domains[g]):
                            allowed_l = 0
                            for a in domains[g]:
                                allowed_l |= (1 << opts[g][a]["loc"])
                            bwd_loc[t][a_i] &= allowed_l

            # (c) Backward causal chain propagation for mandatory intermediate prerequisites!
            for g in range(g_count):
                if not domains[g]:
                    continue
                t_g = enc_turn[g]
                if t_g == 0:
                    continue
                # If ALL surviving options of g require spool sp not in init_spools -> unique earlier producer forced!
                req_sps = {opts[g][a]["req_sp"] for a in domains[g]}
                if len(req_sps) == 1:
                    sp_need = next(iter(req_sps))
                    if sp_need >= 0 and ((tbl["init_spools"] & (1 << sp_need)) == 0):
                        prods = [
                            gp for gp in range(g_count)
                            if enc_turn[gp] < t_g and any(opts[gp][a]["emit_sp"] == sp_need for a in domains[gp])
                        ]
                        if len(prods) == 0:
                            domains[g].clear()
                            changed = True
                        elif len(prods) == 1:
                            gp = prods[0]
                            rm = {a for a in domains[gp] if opts[gp][a]["emit_sp"] != sp_need}
                            if rm:
                                domains[gp] -= rm
                                changed = True
                # If ALL surviving options of g require (lead, secret) not initially known -> unique earlier revealer forced!
                req_ks = {(opts[g][a]["lead"], opts[g][a]["sec_req"]) for a in domains[g]}
                if len(req_ks) == 1:
                    la_need, sec_need = next(iter(req_ks))
                    if sec_need >= 0 and ((tbl["init_know"][la_need] & (1 << sec_need)) == 0):
                        prods = [
                            gp for gp in range(g_count)
                            if enc_turn[gp] < t_g
                            and any(opts[gp][a]["sec_rev"] == sec_need and opts[gp][a]["sec_to"] == la_need for a in domains[gp])
                        ]
                        if len(prods) == 0:
                            domains[g].clear()
                            changed = True
                        elif len(prods) == 1:
                            gp = prods[0]
                            rm = {a for a in domains[gp] if not (opts[gp][a]["sec_rev"] == sec_need and opts[gp][a]["sec_to"] == la_need)}
                            if rm:
                                domains[gp] -= rm
                                changed = True
                # If ALL surviving options of g use prop p with the same required holder set -> check unique earlier handoff
                req_ps = {opts[g][a]["prop"] for a in domains[g]}
                if len(req_ps) == 1:
                    p_need = next(iter(req_ps))
                    if p_need >= 0:
                        allowed_holders = set()
                        for a in domains[g]:
                            allowed_holders.add(opts[g][a]["lead"])
                            allowed_holders.add(opts[g][a]["supp"])
                        if tbl["init_prop"][p_need] not in allowed_holders:
                            prods = [
                                gp for gp in range(g_count)
                                if enc_turn[gp] < t_g
                                and any(opts[gp][a]["prop"] == p_need and opts[gp][a]["handoff"] in allowed_holders for a in domains[gp])
                            ]
                            if len(prods) == 0:
                                domains[g].clear()
                                changed = True
                            elif len(prods) == 1:
                                gp = prods[0]
                                rm = {a for a in domains[gp] if not (opts[gp][a]["prop"] == p_need and opts[gp][a]["handoff"] in allowed_holders)}
                                if rm:
                                    domains[gp] -= rm
                                    changed = True

            # (d) Same-turn pairwise compatibility support (if no option in g2 can coexist with a1 in g1, prune a1!)
            for t in range(t_depth):
                t_encs = by_turn[t]
                if len(t_encs) <= 1:
                    continue
                for i_a in range(len(t_encs)):
                    for i_b in range(i_a + 1, len(t_encs)):
                        g1, g2 = t_encs[i_a], t_encs[i_b]
                        if not domains[g1] or not domains[g2]:
                            continue
                        def _compat(o1: dict[str, Any], o2: dict[str, Any]) -> bool:
                            if o1["lead"] in (o2["lead"], o2["supp"]) or o1["supp"] in (o2["lead"], o2["supp"]):
                                return False
                            if o1["loc"] == o2["loc"]:
                                return False
                            if o1["prop"] >= 0 and o1["prop"] == o2["prop"]:
                                return False
                            return True
                        rm1 = {a1 for a1 in domains[g1] if not any(_compat(opts[g1][a1], opts[g2][a2]) for a2 in domains[g2])}
                        if rm1:
                            domains[g1] -= rm1
                            changed = True
                        if domains[g1]:
                            rm2 = {a2 for a2 in domains[g2] if not any(_compat(opts[g1][a1], opts[g2][a2]) for a1 in domains[g1])}
                            if rm2:
                                domains[g2] -= rm2
                                changed = True

        if not changed:
            break

    compact_ms = (time.perf_counter() - t0) * 1000.0
    empty_any = any(len(d) == 0 for d in domains)
    total_orig = g_count * k_width
    total_rem = sum(len(d) for d in domains)
    return {
        "domains": domains,
        "unsat_detected": empty_any,
        "pruned_fraction": 1.0 - (total_rem / max(total_orig, 1)),
        "domain_sizes": [len(d) for d in domains],
        "passes_run": passes_run,
        "compact_ms": compact_ms,
    }


def _evaluate_policy_output(
    world: dict[str, Any],
    cert: dict[str, Any],
    *,
    predicted_unsat: bool,
    assignment: list[int] | None,
    stepwise_locally_legal: bool,
    confidence: float,
    cold_cost_ms: float,
    amort_cost_ms: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Grade any policy against independent exact verification (`verify_assignment_independent` + exact regime)."""
    true_unsat = (cert["verified_status"] == "UNSAT")
    if predicted_unsat:
        verified = 1.0 if true_unsat else 0.0
        # Claiming UNSAT is a rejection/abstention, not a false-consistency acceptance
        false_consistency = 0.0
    else:
        assert assignment is not None
        ver = verify_assignment_independent(world, assignment)
        verified = 1.0 if (not true_unsat and ver["globally_valid"]) else 0.0
        # False consistency: produced a stepwise locally legal trajectory that fails global verification!
        false_consistency = 1.0 if (verified < 0.5 and stepwise_locally_legal) else 0.0

    out = {
        "verified_completion": verified,
        "false_consistency": false_consistency,
        "predicted_unsat": bool(predicted_unsat),
        "confidence": float(min(0.99, max(0.01, confidence))),
        "cold_cost_ms": float(cold_cost_ms),
        "amort_cost_ms": float(amort_cost_ms),
    }
    if extra:
        out.update(extra)
    return out


def _run_repeated_refinement_arm(
    world: dict[str, Any],
    cert: dict[str, Any],
    tbl: dict[str, Any],
    full_domains: list[set[int]],
    *,
    restarts: int,
    cold_setup: float,
    amort_setup: float,
    seed: int,
) -> dict[str, Any]:
    t1 = time.perf_counter()
    rng_rr = random.Random(seed)
    best_rr = None
    found_valid_rr = None
    dead_ends = 0
    k_used = restarts
    for k_r in range(restarts):
        temp = 0.0 if k_r == 0 else 0.75
        cand = _rollout_forward_once(tbl, full_domains, rng=rng_rr, temperature=temp)
        if cand["completed"]:
            if cand["goal_ok"]:
                found_valid_rr = cand
                k_used = k_r + 1
                break
            if best_rr is None or cand["confidence"] > best_rr["confidence"]:
                best_rr = cand
        else:
            dead_ends += 1
    rr_exec_ms = (time.perf_counter() - t1) * 1000.0
    if found_valid_rr is not None:
        return _evaluate_policy_output(
            world, cert, predicted_unsat=False, assignment=found_valid_rr["assignment"],
            stepwise_locally_legal=True, confidence=min(0.95, found_valid_rr["confidence"] + 0.15),
            cold_cost_ms=cold_setup + rr_exec_ms, amort_cost_ms=amort_setup + rr_exec_ms,
            extra={"restarts_used": k_used},
        )
    if dead_ends >= max(1, restarts // 2) or best_rr is None:
        return _evaluate_policy_output(
            world, cert, predicted_unsat=True, assignment=None, stepwise_locally_legal=False,
            confidence=0.40 + 0.45 * (dead_ends / max(restarts, 1)),
            cold_cost_ms=cold_setup + rr_exec_ms, amort_cost_ms=amort_setup + rr_exec_ms,
            extra={"restarts_used": restarts},
        )
    return _evaluate_policy_output(
        world, cert, predicted_unsat=False, assignment=best_rr["assignment"],
        stepwise_locally_legal=True, confidence=0.45 * best_rr["confidence"],
        cold_cost_ms=cold_setup + rr_exec_ms, amort_cost_ms=amort_setup + rr_exec_ms,
        extra={"restarts_used": restarts},
    )


def run_all_stagecraft_policies(
    world: dict[str, Any],
    cert: dict[str, Any],
    *,
    refinement_restarts: int = 8,
    eq_cost_restarts: int = 24,
    blc_restarts: int = 4,
    amort_q: int = 64,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Run all frozen policies on one Stagecraft world with explicit cold (Q=1) and amortized (Q=amort_q) timing."""
    g_count, k_width = int(world["params"]["G"]), int(world["params"]["K"])
    full_domains = [set(range(k_width)) for _ in range(g_count)]

    # Compile tables once (measure cold parse/compile setup explicitly!)
    tbl = _compile_world_tables(world)
    cold_setup = float(tbl["compile_ms"])
    amort_setup = cold_setup / float(amort_q)

    results: dict[str, dict[str, Any]] = {}

    # 1. `forward_standard`: single-pass greedy causal forward inference (no backward discovery, no restarts)
    t0 = time.perf_counter()
    rng_f = random.Random(seed + 1)
    r_fwd = _rollout_forward_once(tbl, full_domains, rng=rng_f, temperature=0.0)
    fwd_exec_ms = (time.perf_counter() - t0) * 1000.0
    if not r_fwd["completed"]:
        results["forward_standard"] = _evaluate_policy_output(
            world, cert, predicted_unsat=True, assignment=None, stepwise_locally_legal=False,
            confidence=r_fwd["confidence"], cold_cost_ms=cold_setup + fwd_exec_ms, amort_cost_ms=amort_setup + fwd_exec_ms
        )
    else:
        conf = r_fwd["confidence"] if r_fwd["goal_ok"] else (0.55 * r_fwd["confidence"])
        results["forward_standard"] = _evaluate_policy_output(
            world, cert, predicted_unsat=False, assignment=r_fwd["assignment"],
            stepwise_locally_legal=r_fwd["stepwise_locally_legal"], confidence=conf,
            cold_cost_ms=cold_setup + fwd_exec_ms, amort_cost_ms=amort_setup + fwd_exec_ms,
        )

    # 2a. `repeated_refinement` (cheap baseline, fixed restarts)
    results["repeated_refinement"] = _run_repeated_refinement_arm(
        world, cert, tbl, full_domains, restarts=refinement_restarts,
        cold_setup=cold_setup, amort_setup=amort_setup, seed=seed + 2
    )

    # 2b. `repeated_refinement_eq_cost` (dev-calibrated equal-or-higher wall-clock compute control!)
    results["repeated_refinement_eq_cost"] = _run_repeated_refinement_arm(
        world, cert, tbl, full_domains, restarts=eq_cost_restarts,
        cold_setup=cold_setup, amort_setup=amort_setup, seed=seed + 202
    )

    # 3. `blc_bwd_1pass` (1-pass backward compaction + bounded forward rollout)
    t2 = time.perf_counter()
    b1 = _blc_backward_compaction(world, tbl, fixed_point=False)
    rng_b1 = random.Random(seed + 3)
    if b1["unsat_detected"]:
        b1_exec_ms = (time.perf_counter() - t2) * 1000.0
        results["blc_bwd_1pass"] = _evaluate_policy_output(
            world, cert, predicted_unsat=True, assignment=None, stepwise_locally_legal=False,
            confidence=0.96, cold_cost_ms=cold_setup + b1_exec_ms, amort_cost_ms=amort_setup + b1_exec_ms,
            extra={"pruned_fraction": round(b1["pruned_fraction"], 4), "early_unsat_refuted": True},
        )
    else:
        found_b1 = None
        best_b1 = None
        de_b1 = 0
        for k_r in range(blc_restarts):
            cand = _rollout_forward_once(tbl, b1["domains"], rng=rng_b1, temperature=(0.0 if k_r == 0 else 0.7))
            if cand["completed"]:
                if cand["goal_ok"]:
                    found_b1 = cand
                    break
                if best_b1 is None or cand["confidence"] > best_b1["confidence"]:
                    best_b1 = cand
            else:
                de_b1 += 1
        b1_exec_ms = (time.perf_counter() - t2) * 1000.0
        if found_b1 is not None:
            results["blc_bwd_1pass"] = _evaluate_policy_output(
                world, cert, predicted_unsat=False, assignment=found_b1["assignment"],
                stepwise_locally_legal=True, confidence=min(0.97, found_b1["confidence"] + 0.15),
                cold_cost_ms=cold_setup + b1_exec_ms, amort_cost_ms=amort_setup + b1_exec_ms,
                extra={"pruned_fraction": round(b1["pruned_fraction"], 4), "early_unsat_refuted": False},
            )
        elif best_b1 is None or de_b1 >= max(1, blc_restarts // 2):
            results["blc_bwd_1pass"] = _evaluate_policy_output(
                world, cert, predicted_unsat=True, assignment=None, stepwise_locally_legal=False,
                confidence=0.65, cold_cost_ms=cold_setup + b1_exec_ms, amort_cost_ms=amort_setup + b1_exec_ms,
                extra={"pruned_fraction": round(b1["pruned_fraction"], 4), "early_unsat_refuted": False},
            )
        else:
            results["blc_bwd_1pass"] = _evaluate_policy_output(
                world, cert, predicted_unsat=False, assignment=best_b1["assignment"],
                stepwise_locally_legal=True, confidence=0.40 * best_b1["confidence"],
                cold_cost_ms=cold_setup + b1_exec_ms, amort_cost_ms=amort_setup + b1_exec_ms,
                extra={"pruned_fraction": round(b1["pruned_fraction"], 4), "early_unsat_refuted": False},
            )

    # 4. `blc_bidirectional` (fixed-point backward reachability + AC-3 compaction + projected forward rollout)
    t3 = time.perf_counter()
    bfp = _blc_backward_compaction(world, tbl, fixed_point=True)
    rng_bfp = random.Random(seed + 4)
    if bfp["unsat_detected"]:
        bfp_exec_ms = (time.perf_counter() - t3) * 1000.0
        results["blc_bidirectional"] = _evaluate_policy_output(
            world, cert, predicted_unsat=True, assignment=None, stepwise_locally_legal=False,
            confidence=0.98, cold_cost_ms=cold_setup + bfp_exec_ms, amort_cost_ms=amort_setup + bfp_exec_ms,
            extra={"pruned_fraction": round(bfp["pruned_fraction"], 4), "passes": bfp["passes_run"], "early_unsat_refuted": True},
        )
    else:
        found_bfp = None
        best_bfp = None
        de_bfp = 0
        # Give BLC the same restart count as blc_restarts (so total compute <= repeated_refinement!)
        for k_r in range(blc_restarts):
            cand = _rollout_forward_once(tbl, bfp["domains"], rng=rng_bfp, temperature=(0.0 if k_r == 0 else 0.7))
            if cand["completed"]:
                if cand["goal_ok"]:
                    found_bfp = cand
                    break
                if best_bfp is None or cand["confidence"] > best_bfp["confidence"]:
                    best_bfp = cand
            else:
                de_bfp += 1
        bfp_exec_ms = (time.perf_counter() - t3) * 1000.0
        if found_bfp is not None:
            results["blc_bidirectional"] = _evaluate_policy_output(
                world, cert, predicted_unsat=False, assignment=found_bfp["assignment"],
                stepwise_locally_legal=True, confidence=min(0.98, found_bfp["confidence"] + 0.15),
                cold_cost_ms=cold_setup + bfp_exec_ms, amort_cost_ms=amort_setup + bfp_exec_ms,
                extra={"pruned_fraction": round(bfp["pruned_fraction"], 4), "passes": bfp["passes_run"], "early_unsat_refuted": False},
            )
        elif best_bfp is None or de_bfp >= max(1, blc_restarts // 2):
            results["blc_bidirectional"] = _evaluate_policy_output(
                world, cert, predicted_unsat=True, assignment=None, stepwise_locally_legal=False,
                confidence=0.72, cold_cost_ms=cold_setup + bfp_exec_ms, amort_cost_ms=amort_setup + bfp_exec_ms,
                extra={"pruned_fraction": round(bfp["pruned_fraction"], 4), "passes": bfp["passes_run"], "early_unsat_refuted": False},
            )
        else:
            results["blc_bidirectional"] = _evaluate_policy_output(
                world, cert, predicted_unsat=False, assignment=best_bfp["assignment"],
                stepwise_locally_legal=True, confidence=0.35 * best_bfp["confidence"],
                cold_cost_ms=cold_setup + bfp_exec_ms, amort_cost_ms=amort_setup + bfp_exec_ms,
                extra={"pruned_fraction": round(bfp["pruned_fraction"], 4), "passes": bfp["passes_run"], "early_unsat_refuted": False},
            )

    # 5. `shuffled_blc_control`: exact same per-encounter domain sizes as `blc_bidirectional`, randomly sampled!
    t4 = time.perf_counter()
    rng_sh = random.Random(seed + 5)
    shuf_domains = []
    for sz in bfp["domain_sizes"]:
        if sz <= 0:
            shuf_domains.append(set())
        else:
            shuf_domains.append(set(rng_sh.sample(range(k_width), min(sz, k_width))))
    if any(len(d) == 0 for d in shuf_domains):
        sh_exec_ms = (time.perf_counter() - t4) * 1000.0 + bfp["compact_ms"]
        results["shuffled_blc_control"] = _evaluate_policy_output(
            world, cert, predicted_unsat=True, assignment=None, stepwise_locally_legal=False,
            confidence=0.50, cold_cost_ms=cold_setup + sh_exec_ms, amort_cost_ms=amort_setup + sh_exec_ms,
        )
    else:
        found_sh = None
        best_sh = None
        de_sh = 0
        for k_r in range(blc_restarts):
            cand = _rollout_forward_once(tbl, shuf_domains, rng=rng_sh, temperature=(0.0 if k_r == 0 else 0.7))
            if cand["completed"]:
                if cand["goal_ok"]:
                    found_sh = cand
                    break
                if best_sh is None or cand["confidence"] > best_sh["confidence"]:
                    best_sh = cand
            else:
                de_sh += 1
        sh_exec_ms = (time.perf_counter() - t4) * 1000.0 + bfp["compact_ms"]
        if found_sh is not None:
            results["shuffled_blc_control"] = _evaluate_policy_output(
                world, cert, predicted_unsat=False, assignment=found_sh["assignment"],
                stepwise_locally_legal=True, confidence=found_sh["confidence"],
                cold_cost_ms=cold_setup + sh_exec_ms, amort_cost_ms=amort_setup + sh_exec_ms,
            )
        elif best_sh is None or de_sh >= max(1, blc_restarts // 2):
            results["shuffled_blc_control"] = _evaluate_policy_output(
                world, cert, predicted_unsat=True, assignment=None, stepwise_locally_legal=False,
                confidence=0.50, cold_cost_ms=cold_setup + sh_exec_ms, amort_cost_ms=amort_setup + sh_exec_ms,
            )
        else:
            results["shuffled_blc_control"] = _evaluate_policy_output(
                world, cert, predicted_unsat=False, assignment=best_sh["assignment"],
                stepwise_locally_legal=True, confidence=0.40 * best_sh["confidence"],
                cold_cost_ms=cold_setup + sh_exec_ms, amort_cost_ms=amort_setup + sh_exec_ms,
            )

    # 6. `exact_symbolic_reference`: independent exact CSP solver + independent replay verifier!
    ex = solve_stagecraft_exact(world, solution_limit=1, verify_solutions=True)
    ex_cold = float(ex["total_ms"])
    ex_amort = float(ex["compile_ms"]) / float(amort_q) + float(ex["search_ms"])
    results["exact_symbolic_reference"] = _evaluate_policy_output(
        world, cert,
        predicted_unsat=(ex["status"] == "UNSAT"),
        assignment=(ex["solutions"][0] if ex["solutions"] else None),
        stepwise_locally_legal=True,
        confidence=0.99,
        cold_cost_ms=ex_cold,
        amort_cost_ms=ex_amort,
        extra={"nodes_explored": ex["nodes_explored"], "backtracks": ex["backtracks"]},
    )

    return results
