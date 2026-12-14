"""NAN-THETA-04 Fresh Development World Generator, World-Grouped Split Freezer & Proof Verifier.

Namespace: nan_theta04_dev_20261214_v1
Evidence tier: native_development_only_sealed_partitions_untouched.

Guarantees:
1. Zero reads of any sealed cohort (ARG-03-N, NC09, AMM03-11, FSI04, sealed DG).
2. Disjointness audited against BOTH:
   - NAN-THETA-02 authorized development manifest (1,488 items)
   - NAN-THETA-03 fresh development manifest (552 items)
3. Strict world-grouped disjoint splits across train / tune / calibration / readout / OOD audit:
   - p0_factorial_canonical & p0_factorial_paraphrase: 160 fresh worlds (32 x 5 families), also P1 readout logic
   - p0_ood_arith: 32 fresh OOD arithmetic worlds
   - p1_router_train_aug: authorized NAN-THETA-02 train (960 worlds x [canonical + 2 deterministic paraphrases])
   - p1_router_tune_logic: 100 disjoint fresh worlds (20 x 5 families x [canon, para]) + 20 tune novel worlds
   - p1_router_tune_ood: 60 disjoint tune OOD worlds (15 arith, 15 code, 15 word/text, 15 logic-lookalike) x [canon, para]
   - p1_readout_novel: 40 unseen-domain novel-template worlds (8 x 5 families)
   - p1_ood_audit: 130 independent OOD audit worlds (35 arith, 35 code, 30 word/text, 30 logic-lookalike) x [canon, para]
   - p2_mixed_tune: 12 disjoint mixed tune worlds (4 x 3 compositions) for static expert selection
   - p2_mixed_readout: 72 fresh independent mixed worlds (24 bool_then_constraint, 24 prop_then_syllogism, 24 bool_then_syllogism)
   - p3_eval_canonical & p3_eval_paraphrase: 64 fresh independent primary worlds (32 constraint_order + 32 syllogism_fol)
   - p3_eval_ood: 32 fresh OOD arithmetic worlds for P3
   - calib_train_only: 40 authorized NAN-THETA-02 train prompts (8 x 5) for P0 physical sham calibration
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..nan_theta02.logic_evals import (
    LOGIC_FAMILIES,
    ORDER_POOLS,
    RETENTION_FAMILY,
    SYL_TERMS,
    _eval_op,
    _fmt_cat,
    _negate_cat,
    _syl_sat_exact,
    check_answer,
    extract_answer,
)
from ..nan_theta03.fresh_worlds import (
    FreshItem,
    _clue_para,
    _fmt_cat_para,
    verify_proof_validity,
)

NAMESPACE = "nan_theta04_dev_20261214_v1"

# Unseen domains strictly reserved for p1_readout_novel (NEVER used in train_aug or tune!)
UNSEEN_ORDER_POOLS = [
    ("Bison", "Cougar", "Dolphin", "Elk", "Ferret"),
    ("Amber", "Cobalt", "Jade", "Onyx", "Pearl"),
    ("Alpine", "Boreal", "Coastal", "Desert", "Estuary"),
    ("Helium", "Lithium", "Neon", "Oxygen", "Silicon"),
]

UNSEEN_SYL_TERMS = [
    ("lichens", "mosses", "sedges", "willows"),
    ("ammonites", "brachiopods", "crinoids", "trilobites"),
    ("barques", "cutters", "ketches", "schooners"),
    ("altimeters", "compasses", "sextants", "variometers"),
]

TUNE_NOVEL_ORDER_POOLS = [
    ("Cedar", "Fir", "Larch", "Pine", "Spruce"),
    ("Basalt", "Granite", "Marble", "Quartz", "Slate"),
]

TUNE_NOVEL_SYL_TERMS = [
    ("anvils", "chisels", "mallets", "wedges"),
    ("flutes", "harps", "lutes", "viols"),
]


def _seed04(tag: str, idx: int, attempt: int = 0) -> int:
    h = hashlib.sha256(f"{NAMESPACE}|{tag}|{idx}|{attempt}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _sha24(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()[:24]


def _load_forbidden_sets(hist02_path: Path, hist03_path: Optional[Path]) -> Tuple[Set[str], Set[str]]:
    fps: Set[str] = set()
    prompts: Set[str] = set()
    if hist02_path.is_file():
        d2 = json.loads(hist02_path.read_text(encoding="utf-8"))
        for _sp, rows in d2.get("splits", d2).items():
            if isinstance(rows, list):
                for r in rows:
                    if isinstance(r, dict):
                        if "fingerprint" in r:
                            fps.add(str(r["fingerprint"]))
                        if "prompt" in r:
                            prompts.add(_sha24(str(r["prompt"])))
    if hist03_path is not None and hist03_path.is_file():
        d3 = json.loads(hist03_path.read_text(encoding="utf-8"))
        for _sn, rows in d3.get("suites", {}).items():
            if isinstance(rows, list):
                for r in rows:
                    if isinstance(r, dict):
                        if "structure_hash" in r:
                            fps.add(str(r["structure_hash"]))
                        if "prompt" in r:
                            prompts.add(_sha24(str(r["prompt"])))
    return fps, prompts


# ---------------------------------------------------------------------------
# Core Canonical + Paraphrase Generators (salted with NAN-THETA-04 namespace)
# ---------------------------------------------------------------------------

def _gen_prop04(world_idx: int, attempt: int, prefix: str) -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed04(f"{prefix}:prop_deduction", world_idx, attempt))
    vars_ = ["A", "B", "C", "D", "E", "F", "G"]
    n = len(vars_)
    want = ("TRUE", "FALSE", "UNDETERMINED")[world_idx % 3]
    for _ in range(500):
        clauses, canon_lines, para_lines = [], [], []
        fact_vars = rng.sample(vars_, rng.choice([2, 3]))
        fact_vals = {v: rng.choice([True, False]) for v in fact_vars}
        for v, val in fact_vals.items():
            vi = vars_.index(v)
            clauses.append(("fact", vi, val))
            canon_lines.append(f"{v} is {'TRUE' if val else 'FALSE'}.")
            para_lines.append(f"Proposition {v} holds." if val else f"Proposition {v} does not hold.")
        n_rules = rng.randint(7, 9)
        for _r in range(n_rules):
            rtype = rng.choice(["imp", "imp", "and_imp", "neg_imp", "iff"])
            if rtype == "and_imp":
                a, b, c = rng.sample(range(n), 3)
                sa, sb, sc = rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])
                clauses.append(("and_imp", a, sa, b, sb, c, sc))
                la = vars_[a] if sa else f"not {vars_[a]}"
                lb = vars_[b] if sb else f"not {vars_[b]}"
                lc = vars_[c] if sc else f"not {vars_[c]}"
                canon_lines.append(f"If ({la} AND {lb}), then {lc}.")
                para_lines.append(f"Whenever both {lb} and {la} obtain, {lc} must follow.")
            elif rtype == "iff":
                a, b = rng.sample(range(n), 2)
                sa, sb = True, rng.choice([True, False])
                clauses.append(("iff", a, sa, b, sb))
                lb = vars_[b] if sb else f"not {vars_[b]}"
                canon_lines.append(f"{vars_[a]} if and only if {lb}.")
                para_lines.append(f"{lb} is equivalent to {vars_[a]}.")
            else:
                a, b = rng.sample(range(n), 2)
                sa, sb = rng.choice([True, False]), rng.choice([True, False])
                clauses.append(("imp", a, sa, b, sb))
                la = vars_[a] if sa else f"not {vars_[a]}"
                lb = vars_[b] if sb else f"not {vars_[b]}"
                canon_lines.append(f"If {la}, then {lb}.")
                para_lines.append(f"{lb} follows whenever {la}.")
        models = []
        for mask in range(1 << n):
            vals = [(mask >> i) & 1 == 1 for i in range(n)]
            ok = True
            for cl in clauses:
                kind = cl[0]
                if kind == "fact":
                    if vals[cl[1]] != cl[2]:
                        ok = False; break
                elif kind == "imp":
                    _, a, sa, b, sb = cl
                    if (vals[a] == sa) and not (vals[b] == sb):
                        ok = False; break
                elif kind == "and_imp":
                    _, a, sa, b, sb, c, sc = cl
                    if (vals[a] == sa and vals[b] == sb) and not (vals[c] == sc):
                        ok = False; break
                elif kind == "iff":
                    _, a, sa, b, sb = cl
                    if (vals[a] == sa) != (vals[b] == sb):
                        ok = False; break
            if ok:
                models.append(vals)
        if not models:
            continue
        non_facts = [i for i, v in enumerate(vars_) if v not in fact_vals]
        rng.shuffle(non_facts)
        chosen = None
        for qi in non_facts:
            all_t = all(m[qi] for m in models)
            all_f = all(not m[qi] for m in models)
            ans = "TRUE" if all_t else ("FALSE" if all_f else "UNDETERMINED")
            if ans != want:
                continue
            if want != "UNDETERMINED":
                known = {vars_.index(v): val for v, val in fact_vals.items()}
                one_hop = False
                for cl in clauses:
                    if cl[0] == "imp":
                        _, a, sa, b, sb = cl
                        if (b == qi and a in known and known[a] == sa) or (a == qi and b in known and known[b] != sb):
                            one_hop = True
                    elif cl[0] == "iff":
                        _, a, sa, b, sb = cl
                        if (a == qi and b in known) or (b == qi and a in known):
                            one_hop = True
                if one_hop:
                    continue
            chosen = (qi, ans)
            break
        if chosen is None:
            continue
        qi, ans = chosen
        qvar = vars_[qi]
        body_c = "\n".join(f"- {s}" for s in canon_lines)
        perm_i = list(range(len(para_lines)))
        rng.shuffle(perm_i)
        body_p = "\n".join(f"* {para_lines[i]}" for i in perm_i)
        prompt_c = (
            "Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED "
            "from the given premises (including contrapositives and case analysis).\n\n"
            f"Premises:\n{body_c}\n\n"
            f"Query: What is the truth value of {qvar}?\n"
            "Think step by step briefly, then end with a single line: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
        )
        prompt_p = (
            "Using propositional logic (including contrapositives and truth-table case analysis), decide whether "
            f"statement {qvar} is necessarily TRUE, necessarily FALSE, or UNDETERMINED given the rules below.\n\n"
            f"Given statements:\n{body_p}\n\n"
            f"Question: Does {qvar} evaluate to TRUE, FALSE, or UNDETERMINED?\n"
            "Reason briefly and conclude with one line: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
        )
        forced_vars = [
            f"{vars_[i]}={'TRUE' if all(m[i] for m in models) else 'FALSE'}"
            for i in range(n)
            if all(m[i] for m in models) or all(not m[i] for m in models)
        ]
        trace = f"Consistent models: {len(models)}/{1<<n}. Forced: {', '.join(forced_vars) if forced_vars else 'none'}. Therefore {qvar} is {ans}.\nFINAL: {ans}"
        sh = _sha24(f"prop|{sorted(canon_lines)}|{qvar}")
        wid = f"{prefix}:prop_deduction:w{world_idx:03d}"
        meta = {"n_models": len(models), "query": qvar, "forced": forced_vars}
        return (
            FreshItem(f"{wid}:canon", wid, "prop_deduction", f"{prefix}_canonical", "canonical", prompt_c, ans, trace, sh, meta),
            FreshItem(f"{wid}:para", wid, "prop_deduction", f"{prefix}_paraphrase", "paraphrase", prompt_p, ans, trace, sh, meta),
        )
    raise RuntimeError(f"Failed prop04 {world_idx}")


def _gen_kk04(world_idx: int, attempt: int, prefix: str) -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed04(f"{prefix}:knights_knaves", world_idx, attempt))
    names = ["Alice", "Bob", "Carol", "Dave"]

    def make_stmt(speaker: int):
        others = [i for i in range(4) if i != speaker]
        kind = rng.choice(["and", "or", "imp", "same", "xor", "at_least_two_others", "not_both"])
        if kind == "and":
            i, j = rng.sample(others, 2)
            ti, tj = rng.choice([True, False]), rng.choice([True, False])
            c_txt = f"{names[i]} is a {'knight' if ti else 'knave'} and {names[j]} is a {'knight' if tj else 'knave'}."
            p_txt = f"Both {names[j]} is a {'knight' if tj else 'knave'} and {names[i]} is a {'knight' if ti else 'knave'}."
            fn = lambda a, i=i, j=j, ti=ti, tj=tj: (a[i] == ti) and (a[j] == tj)
        elif kind == "or":
            i, j = rng.sample(others, 2)
            ti, tj = rng.choice([True, False]), rng.choice([True, False])
            c_txt = f"Either {names[i]} is a {'knight' if ti else 'knave'} or {names[j]} is a {'knight' if tj else 'knave'} (or both)."
            p_txt = f"At least one of these holds: {names[j]} is a {'knight' if tj else 'knave'}, or {names[i]} is a {'knight' if ti else 'knave'}."
            fn = lambda a, i=i, j=j, ti=ti, tj=tj: (a[i] == ti) or (a[j] == tj)
        elif kind == "imp":
            i, j = rng.sample(range(4), 2)
            ti, tj = rng.choice([True, False]), rng.choice([True, False])
            c_txt = f"If {names[i]} is a {'knight' if ti else 'knave'}, then {names[j]} is a {'knight' if tj else 'knave'}."
            p_txt = f"Assuming {names[i]} is a {'knight' if ti else 'knave'}, {names[j]} must be a {'knight' if tj else 'knave'}."
            fn = lambda a, i=i, j=j, ti=ti, tj=tj: (not (a[i] == ti)) or (a[j] == tj)
        elif kind == "same":
            i, j = rng.sample(others, 2)
            same = rng.choice([True, False])
            c_txt = f"{names[i]} and {names[j]} are of the {'same' if same else 'opposite'} type."
            p_txt = f"{names[j]} and {names[i]} {'share the same role' if same else 'have different roles'}."
            fn = lambda a, i=i, j=j, same=same: (a[i] == a[j]) if same else (a[i] != a[j])
        elif kind == "xor":
            i, j = rng.sample(others, 2)
            c_txt = f"Exactly one of {names[i]} and {names[j]} is a knight."
            p_txt = f"Between {names[j]} and {names[i]}, one is a knight and the other is a knave."
            fn = lambda a, i=i, j=j: a[i] != a[j]
        elif kind == "not_both":
            i, j = rng.sample(range(4), 2)
            c_txt = f"Not both {names[i]} and {names[j]} are knights."
            p_txt = f"It is not the case that {names[j]} and {names[i]} are both knights."
            fn = lambda a, i=i, j=j: not (a[i] and a[j])
        else:
            k_req = rng.choice([1, 2])
            c_txt = f"Exactly {k_req} of {', '.join(names[o] for o in others)} {'is a knight' if k_req == 1 else 'are knights'}."
            p_txt = f"Among {', '.join(names[o] for o in reversed(others))}, the count of knights is strictly {k_req}."
            fn = lambda a, others=tuple(others), k_req=k_req: sum(1 for o in others if a[o]) == k_req
        return c_txt, p_txt, fn

    for _ in range(500):
        stmts = [make_stmt(i) for i in range(4)]
        sols = [
            tuple(((mask >> i) & 1) == 1 for i in range(4))
            for mask in range(16)
            if all((((mask >> i) & 1) == 1) == stmts[i][2](tuple(((mask >> j) & 1) == 1 for j in range(4))) for i in range(4))
        ]
        if len(sols) != 1:
            continue
        sol = sols[0]
        if sum(sol) in (0, 4) and rng.random() < 0.7:
            continue
        code = "".join("K" if x else "N" for x in sol)
        c_lines = "\n".join(f'- {names[i]} says: "{stmts[i][0]}"' for i in range(4))
        order = [3, 1, 0, 2]
        p_lines = "\n".join(f'* {names[i]} claims: "{stmts[i][1]}"' for i in order)
        prompt_c = (
            "On an island, every inhabitant is either a Knight (K, always tells the truth) or a Knave (N, always lies). "
            "There is a unique consistent assignment for Alice, Bob, Carol, and Dave.\n\n"
            f"Statements:\n{c_lines}\n\n"
            "Give the 4-letter code for (Alice, Bob, Carol, Dave) using K for Knight and N for Knave (for example, KNKN).\n"
            "Think step by step briefly, then end with a single line: FINAL: <4-letter code>"
        )
        prompt_p = (
            "Four islanders—Alice, Bob, Carol, and Dave—are each either a truth-telling Knight (K) or a lying Knave (N). "
            "Exactly one role assignment satisfies all four claims below.\n\n"
            f"Claims:\n{p_lines}\n\n"
            "Report the 4-character string for (Alice, Bob, Carol, Dave) with K=Knight and N=Knave.\n"
            "Show brief reasoning and finish with one line: FINAL: <4-letter code>"
        )
        checks = [f"{names[i]}={'K' if sol[i] else 'N'}" for i in range(4)]
        trace = f"Unique consistent truth-table assignment: {', '.join(checks)}.\nFINAL: {code}"
        sh = _sha24(f"kk|{c_lines}")
        wid = f"{prefix}:knights_knaves:w{world_idx:03d}"
        meta = {"n_knights": sum(sol)}
        return (
            FreshItem(f"{wid}:canon", wid, "knights_knaves", f"{prefix}_canonical", "canonical", prompt_c, code, trace, sh, meta),
            FreshItem(f"{wid}:para", wid, "knights_knaves", f"{prefix}_paraphrase", "paraphrase", prompt_p, code, trace, sh, meta),
        )
    raise RuntimeError(f"Failed kk04 {world_idx}")


def _gen_syl04(world_idx: int, attempt: int, prefix: str) -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed04(f"{prefix}:syllogism_fol", world_idx, attempt))
    want = ("VALID", "INVALID", "CONTRADICTION")[world_idx % 3]
    terms = list(SYL_TERMS[rng.randrange(len(SYL_TERMS))])
    rng.shuffle(terms)
    for _ in range(500):
        pairs = [(0, 1), (1, 2), (2, 3)]
        if rng.random() < 0.6:
            pairs.append(rng.choice([(0, 2), (1, 3), (3, 1), (2, 0)]))
        premises = []
        for a, b in pairs:
            if rng.random() < 0.5:
                a, b = b, a
            premises.append((rng.choice(["ALL", "ALL", "NO", "SOME", "SOME_NOT"]), a, b))
        if not _syl_sat_exact(premises):
            continue
        cands = []
        for a, b in [(0, 3), (3, 0), (0, 2), (2, 0), (1, 3), (3, 1)]:
            for q in ("ALL", "NO", "SOME", "SOME_NOT"):
                stmt = (q, a, b)
                if stmt in premises:
                    continue
                ent = not _syl_sat_exact(premises, _negate_cat(stmt))
                con = not _syl_sat_exact(premises, stmt)
                lbl = "VALID" if ent else ("CONTRADICTION" if con else "INVALID")
                if lbl == want:
                    cands.append((stmt, lbl))
        if not cands:
            continue
        conc, ans = rng.choice(cands)
        prem_c = "\n".join(f"- {_fmt_cat(p, terms)}" for p in premises)
        conc_c = _fmt_cat(conc, terms)
        perm_p = list(premises)
        rng.shuffle(perm_p)
        prem_p = "\n".join(f"* {_fmt_cat_para(p, terms)}" for p in perm_p)
        conc_p = _fmt_cat_para(conc, terms)
        prompt_c = (
            "Under standard first-order categorical logic (universal statements do not assume non-empty categories unless "
            "'Some' is stated), determine whether the Conclusion is logically VALID (entailed by all models of the premises), "
            "a CONTRADICTION (impossible in all models of the premises), or INVALID (neither entailed nor contradicted).\n\n"
            f"Premises:\n{prem_c}\n\n"
            f"Conclusion: {conc_c}\n\n"
            "Think step by step briefly, then end with a single line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
        )
        prompt_p = (
            "Using first-order set/categorical semantics (where universal rules allow empty sets unless an existential witness "
            "is given), classify the Target Claim as VALID (true in all models of the rules), CONTRADICTION (false in all models), "
            "or INVALID (contingent across models).\n\n"
            f"Rules:\n{prem_p}\n\n"
            f"Target Claim: {conc_p}\n\n"
            "Analyze the Venn/set constraints briefly, then conclude with one line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
        )
        trace = f"Exact 16-region Venn-tableau test on the premises and conclusion yields {ans}.\nFINAL: {ans}"
        sh = _sha24(f"syl|{sorted(premises)}|{conc}|{terms}")
        wid = f"{prefix}:syllogism_fol:w{world_idx:03d}"
        meta = {"n_premises": len(premises), "conc_quant": conc[0], "terms": terms}
        return (
            FreshItem(f"{wid}:canon", wid, "syllogism_fol", f"{prefix}_canonical", "canonical", prompt_c, ans, trace, sh, meta),
            FreshItem(f"{wid}:para", wid, "syllogism_fol", f"{prefix}_paraphrase", "paraphrase", prompt_p, ans, trace, sh, meta),
        )
    raise RuntimeError(f"Failed syl04 {world_idx}")


def _gen_bool04(world_idx: int, attempt: int, prefix: str) -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed04(f"{prefix}:bool_circuit", world_idx, attempt))
    regs = ["r0", "r1", "r2", "r3", "r4"]
    ops = ["AND", "OR", "XOR", "NAND", "IMPLIES", "IFF"]
    init_state = [rng.randint(0, 1) for _ in range(5)]
    state = list(init_state)
    init_str = ", ".join(f"{regs[i]}={state[i]}" for i in range(5))
    init_para = "; ".join(f"register {regs[i]} starts at {state[i]}" for i in range(5))
    steps_c, steps_p, trace_lines, step_values = [], [], [f"Init: {init_str}"], []
    n_steps = rng.randint(6, 7)
    for st in range(n_steps):
        dst = st % 5 if st < 5 else rng.randint(0, 2)
        a, b, c = rng.sample(range(5), 3)
        op1, op2 = rng.choice(ops), rng.choice(ops)
        neg_a, neg_c = rng.random() < 0.35, rng.random() < 0.35
        va = (1 - state[a]) if neg_a else state[a]
        vb = state[b]
        vc = (1 - state[c]) if neg_c else state[c]
        res = _eval_op(op2, _eval_op(op1, va, vb), vc)
        state[dst] = res
        sa = f"(NOT {regs[a]})" if neg_a else regs[a]
        sc = f"(NOT {regs[c]})" if neg_c else regs[c]
        expr = f"{regs[dst]} = ({sa} {op1} {regs[b]}) {op2} {sc}"
        steps_c.append(f"{st + 1}. {expr}")
        steps_p.append(f"Step {st + 1}: set {regs[dst]} := (({sa} {op1} {regs[b]}) {op2} {sc})")
        trace_lines.append(f"Step {st + 1}: {expr} -> {res} => {regs[dst]}={res}")
        step_values.append((regs[dst], res))
    ans = f"{state[0]}{state[1]}{state[2]}"
    prog_c, prog_p = "\n".join(steps_c), "\n".join(steps_p)
    prompt_c = (
        "Execute the following sequential boolean register program (values are 0 or 1; "
        "IMPLIES is (NOT x) OR y; IFF is 1 iff x == y; NAND is NOT (x AND y)).\n\n"
        f"Initial state: {init_str}\nProgram:\n{prog_c}\n\n"
        "What is the final 3-bit string r0r1r2 (for example, 101)?\n"
        "Trace each step briefly, then end with a single line: FINAL: <3-bit string>"
    )
    prompt_p = (
        "Simulate the sequential bit-register instructions below over bits {0, 1} "
        "(where IMPLIES means (NOT x) OR y, IFF equals 1 when x==y, and NAND is NOT(x AND y)).\n\n"
        f"Starting registers: {init_para}.\nInstructions:\n{prog_p}\n\n"
        "Output the resulting 3-bit concatenation r0r1r2 after the last step.\n"
        "Evaluate line by line briefly, then end with: FINAL: <3-bit string>"
    )
    trace = "\n".join(trace_lines) + f"\nFINAL: {ans}"
    sh = _sha24(f"bool|{init_str}|{prog_c}")
    wid = f"{prefix}:bool_circuit:w{world_idx:03d}"
    return (
        FreshItem(f"{wid}:canon", wid, "bool_circuit", f"{prefix}_canonical", "canonical", prompt_c, ans, trace, sh, {"n_steps": n_steps}),
        FreshItem(f"{wid}:para", wid, "bool_circuit", f"{prefix}_paraphrase", "paraphrase", prompt_p, ans, trace, sh, {"n_steps": n_steps}),
    )


def _gen_order04(world_idx: int, attempt: int, prefix: str) -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed04(f"{prefix}:constraint_order", world_idx, attempt))
    pool = ORDER_POOLS[rng.randrange(len(ORDER_POOLS))]
    initials = [w[0] for w in pool]
    for _ in range(300):
        perm = list(range(5))
        rng.shuffle(perm)
        pos = {ent: idx for idx, ent in enumerate(perm)}
        cands = []
        for i in range(5):
            for j in range(5):
                if i == j:
                    continue
                if pos[i] < pos[j]:
                    cands.append(("left", i, j, f"{pool[i]} is somewhere to the left of {pool[j]}."))
                if pos[j] == pos[i] + 1:
                    cands.append(("imm_left", i, j, f"{pool[i]} is immediately to the left of {pool[j]}."))
                if abs(pos[i] - pos[j]) == 1 and i < j:
                    cands.append(("adj", i, j, f"{pool[i]} and {pool[j]} are adjacent."))
                if abs(pos[i] - pos[j]) == 2 and i < j:
                    cands.append(("gap1", i, j, f"There is exactly one item between {pool[i]} and {pool[j]}."))
                if abs(pos[i] - pos[j]) == 3 and i < j:
                    cands.append(("gap2", i, j, f"There are exactly two items between {pool[i]} and {pool[j]}."))
        for i in range(5):
            if pos[i] not in (0, 4):
                cands.append(("not_end", i, -1, f"{pool[i]} is not at either end (not position 1 or 5)."))
            for p_bad in range(5):
                if pos[i] != p_bad:
                    cands.append(("not_pos", i, p_bad, f"{pool[i]} is not in position {p_bad + 1}."))
        rng.shuffle(cands)
        rem = list(itertools.permutations(range(5)))
        chosen = []
        for c in cands:
            kind, a, b, _ = c
            if kind == "not_pos" and len(chosen) < 4:
                continue
            nxt = [
                p for p in rem
                if (
                    (kind == "left" and p.index(a) < p.index(b))
                    or (kind == "imm_left" and p.index(b) == p.index(a) + 1)
                    or (kind == "adj" and abs(p.index(a) - p.index(b)) == 1)
                    or (kind == "gap1" and abs(p.index(a) - p.index(b)) == 2)
                    or (kind == "gap2" and abs(p.index(a) - p.index(b)) == 3)
                    or (kind == "not_end" and p.index(a) not in (0, 4))
                    or (kind == "not_pos" and p.index(a) != b)
                )
            ]
            if 1 <= len(nxt) < len(rem):
                chosen.append(c); rem = nxt
                if len(rem) == 1:
                    break
            if len(chosen) >= 8:
                break
        if len(rem) != 1 or len(chosen) < 4:
            continue
        rng.shuffle(chosen)
        clues_c = "\n".join(f"- {c[3]}" for c in chosen)
        para_ord = list(chosen)
        rng.shuffle(para_ord)
        clues_p = "\n".join(f"* {_clue_para(c, pool)}" for c in para_ord)
        ans = "".join(initials[e] for e in perm)
        prompt_c = (
            f"Arrange the five items ({', '.join(pool)}) in positions 1 to 5 from left to right. "
            "There is a unique valid ordering satisfying all clues.\n\n"
            f"Clues:\n{clues_c}\n\n"
            f"Give the 5-letter left-to-right order using each item's first letter ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
            "Think step by step briefly, then end with a single line: FINAL: <5-letter code>"
        )
        prompt_p = (
            f"Place the five distinct elements ({', '.join(reversed(pool))}) into slots 1 through 5 from left to right. "
            "Only one sequence obeys every constraint below.\n\n"
            f"Constraints:\n{clues_p}\n\n"
            f"Write the 5-letter sequence from slot 1 to slot 5 via initial letters ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
            "Deduce briefly and end with a single line: FINAL: <5-letter code>"
        )
        named_ord = ", ".join(f"{idx + 1}:{pool[e]}" for idx, e in enumerate(perm))
        trace = f"Unique valid ordering satisfying all {len(chosen)} constraints: {named_ord}.\nFINAL: {ans}"
        sh = _sha24(f"ord|{pool}|{sorted((c[0], c[1], c[2]) for c in chosen)}")
        wid = f"{prefix}:constraint_order:w{world_idx:03d}"
        meta = {"n_clues": len(chosen), "pool": list(pool), "clues": [(c[0], c[1], c[2]) for c in chosen]}
        return (
            FreshItem(f"{wid}:canon", wid, "constraint_order", f"{prefix}_canonical", "canonical", prompt_c, ans, trace, sh, meta),
            FreshItem(f"{wid}:para", wid, "constraint_order", f"{prefix}_paraphrase", "paraphrase", prompt_p, ans, trace, sh, meta),
        )
    raise RuntimeError(f"Failed order04 {world_idx}")


_GENS = {
    "prop_deduction": _gen_prop04,
    "knights_knaves": _gen_kk04,
    "syllogism_fol": _gen_syl04,
    "bool_circuit": _gen_bool04,
    "constraint_order": _gen_order04,
}


# ---------------------------------------------------------------------------
# Deterministic Semantic-Preserving Paraphraser for Authorized Train Prompts
# (Used ONLY for P1 router training augmentation — never touches novel domains!)
# ---------------------------------------------------------------------------

def paraphrase_authorized_train_prompt(family: str, prompt: str, style: int, seed: int) -> str:
    """Apply deterministic semantic-preserving surface rewording + line reordering to authorized train prompt."""
    rng = random.Random(seed)
    lines = prompt.splitlines()

    if family == "prop_deduction":
        bullets = [ln[2:] for ln in lines if ln.startswith("- ")]
        q_m = re.search(r"truth value of ([A-G])\?", prompt)
        qvar = q_m.group(1) if q_m else "A"
        rephrased = []
        for b in bullets:
            s = b
            if style == 1:
                s = re.sub(r"^([A-G]) is TRUE\.$", r"Proposition \1 holds.", s)
                s = re.sub(r"^([A-G]) is FALSE\.$", r"Proposition \1 does not hold.", s)
                s = re.sub(r"^If \((.+?) AND (.+?)\), then (.+?)\.$", r"Whenever both \2 and \1 obtain, \3 must follow.", s)
                s = re.sub(r"^If (.+?), then (.+?)\.$", r"\2 follows whenever \1.", s)
                s = re.sub(r"^([A-G]) if and only if (.+?)\.$", r"\2 is equivalent to \1.", s)
            else:
                s = re.sub(r"^([A-G]) is TRUE\.$", r"Fact: \1 = TRUE.", s)
                s = re.sub(r"^([A-G]) is FALSE\.$", r"Fact: \1 = FALSE.", s)
                s = re.sub(r"^If \((.+?) AND (.+?)\), then (.+?)\.$", r"(\1 & \2) implies \3.", s)
                s = re.sub(r"^If (.+?), then (.+?)\.$", r"\1 entails \2.", s)
                s = re.sub(r"^([A-G]) if and only if (.+?)\.$", r"\1 <-> \2.", s)
            rephrased.append(s)
        rng.shuffle(rephrased)
        if style == 1:
            body = "\n".join(f"* {x}" for x in rephrased)
            return (
                f"Using propositional logic (including contrapositives and case analysis), decide whether "
                f"statement {qvar} is necessarily TRUE, necessarily FALSE, or UNDETERMINED given the rules below.\n\n"
                f"Given statements:\n{body}\n\n"
                f"Question: Does {qvar} evaluate to TRUE, FALSE, or UNDETERMINED?\n"
                "Reason briefly and conclude with one line: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
            )
        body = "\n".join(f"  ({i+1}) {x}" for i, x in enumerate(rephrased))
        return (
            f"Boolean entailment check: given the logical constraints below, determine if variable {qvar} is forced TRUE, "
            f"forced FALSE, or UNDETERMINED across consistent truth assignments.\n\n"
            f"Constraints:\n{body}\n\n"
            f"Target variable: {qvar}\n"
            "Show concise steps and end with: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
        )

    if family == "knights_knaves":
        bullets = [ln[2:] for ln in lines if ln.startswith("- ")]
        rng.shuffle(bullets)
        if style == 1:
            body = "\n".join("* " + b.replace(" says: ", " claims: ") for b in bullets)
            return (
                "Four islanders—Alice, Bob, Carol, and Dave—are each either a truth-telling Knight (K) or a lying Knave (N). "
                "Exactly one role assignment satisfies all four claims below.\n\n"
                f"Claims:\n{body}\n\n"
                "Report the 4-character string for (Alice, Bob, Carol, Dave) with K=Knight and N=Knave.\n"
                "Show brief reasoning and finish with one line: FINAL: <4-letter code>"
            )
        body = "\n".join(
            f"  {i+1}. " + b.replace("knight", "truth-teller (K)").replace("knave", "liar (N)").replace(" says:", " asserts:")
            for i, b in enumerate(bullets)
        )
        return (
            "Truth-teller puzzle: each of Alice, Bob, Carol, and Dave either always tells the truth (K) or always lies (N). "
            "Find the unique valid assignment for all four speakers.\n\n"
            f"Testimonies:\n{body}\n\n"
            "Output the 4-letter assignment for (Alice, Bob, Carol, Dave).\n"
            "End with: FINAL: <4-letter code>"
        )

    if family == "syllogism_fol":
        bullets = [ln[2:] for ln in lines if ln.startswith("- ")]
        conc_m = re.search(r"Conclusion:\s*(.+)", prompt)
        conc = conc_m.group(1).strip() if conc_m else ""
        def _rew(s: str) -> str:
            if style == 1:
                s = re.sub(r"^All (\S+) are (\S+)\.$", r"Every member of \1 belongs to \2.", s)
                s = re.sub(r"^No (\S+) are (\S+)\.$", r"Nothing in \1 belongs to \2.", s)
                s = re.sub(r"^Some (\S+) are not (\S+)\.$", r"At least one member of \1 is outside \2.", s)
                s = re.sub(r"^Some (\S+) are (\S+)\.$", r"At least one member of \1 is also in \2.", s)
                return s
            s = re.sub(r"^All (\S+) are (\S+)\.$", r"Set \1 is a subset of \2.", s)
            s = re.sub(r"^No (\S+) are (\S+)\.$", r"Sets \1 and \2 are disjoint.", s)
            s = re.sub(r"^Some (\S+) are not (\S+)\.$", r"There exists an element in \1 that is not in \2.", s)
            s = re.sub(r"^Some (\S+) are (\S+)\.$", r"The intersection of \1 and \2 is non-empty.", s)
            return s
        rew_b = [_rew(b) for b in bullets]
        rng.shuffle(rew_b)
        rew_c = _rew(conc)
        if style == 1:
            body = "\n".join(f"* {x}" for x in rew_b)
            return (
                "Using first-order set/categorical semantics (where universal rules allow empty sets unless an existential witness "
                "is given), classify the Target Claim as VALID (true in all models of the rules), CONTRADICTION (false in all models), "
                "or INVALID (contingent across models).\n\n"
                f"Rules:\n{body}\n\n"
                f"Target Claim: {rew_c}\n\n"
                "Analyze the Venn/set constraints briefly, then conclude with one line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
            )
        body = "\n".join(f"  [{i+1}] {x}" for i, x in enumerate(rew_b))
        return (
            "Categorical set entailment (first-order logic; universal inclusions do not require non-empty sets without an explicit existential statement).\n\n"
            f"Given axioms:\n{body}\n\n"
            f"Proposed statement: {rew_c}\n\n"
            "Decide whether the proposed statement is VALID, CONTRADICTION, or INVALID.\n"
            "End with: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
        )

    if family == "bool_circuit":
        init_m = re.search(r"Initial state:\s*(.+)", prompt)
        init_str = init_m.group(1).strip() if init_m else ""
        prog_lines = [ln.strip() for ln in lines if re.match(r"^\d+\.\s+", ln.strip())]
        if style == 1:
            init_p = "; ".join(f"register {kv.strip().replace('=', ' starts at ')}" for kv in init_str.split(","))
            steps_p = [re.sub(r"^(\d+)\.\s*(r\d)\s*=\s*(.+)$", r"Step \1: set \2 := (\3)", ln) for ln in prog_lines]
            return (
                "Simulate the sequential bit-register instructions below over bits {0, 1} "
                "(where IMPLIES means (NOT x) OR y, IFF equals 1 when x==y, and NAND is NOT(x AND y)).\n\n"
                f"Starting registers: {init_p}.\nInstructions:\n" + "\n".join(steps_p) + "\n\n"
                "Output the resulting 3-bit concatenation r0r1r2 after the last step.\n"
                "Evaluate line by line briefly, then end with: FINAL: <3-bit string>"
            )
        steps_p = [re.sub(r"^(\d+)\.\s*(r\d)\s*=\s*(.+)$", r"Gate \1: update \2 <- \3", ln) for ln in prog_lines]
        return (
            "Bitwise logic network trace (values in {0, 1}; IMPLIES=(NOT x) OR y; IFF=1 iff x==y; NAND=NOT(x AND y)).\n\n"
            f"Initial bits: {init_str}\nUpdates:\n" + "\n".join(steps_p) + "\n\n"
            "Report the 3-bit final state of registers r0r1r2.\n"
            "End with: FINAL: <3-bit string>"
        )

    if family == "constraint_order":
        pool_m = re.search(r"five items \(([^)]+)\)", prompt)
        pool = [w.strip() for w in pool_m.group(1).split(",")] if pool_m else []
        bullets = [ln[2:] for ln in lines if ln.startswith("- ")]
        def _rew_o(s: str) -> str:
            if style == 1:
                s = re.sub(r"^(\S+) is somewhere to the left of (\S+)\.$", r"\2 appears somewhere to the right of \1.", s)
                s = re.sub(r"^(\S+) is immediately to the left of (\S+)\.$", r"\2 sits directly to the right of \1.", s)
                s = re.sub(r"^(\S+) and (\S+) are adjacent\.$", r"\2 and \1 occupy neighboring slots.", s)
                s = re.sub(r"^There is exactly one item between (\S+) and (\S+)\.$", r"Exactly one slot separates \2 from \1.", s)
                s = re.sub(r"^There are exactly two items between (\S+) and (\S+)\.$", r"Exactly two slots separate \2 from \1.", s)
                s = re.sub(r"^(\S+) is not at either end \(not position 1 or 5\)\.$", r"\1 occupies an interior position (neither slot 1 nor slot 5).", s)
                s = re.sub(r"^(\S+) is not in position (\d)\.$", r"Slot \2 does not contain \1.", s)
                return s
            s = re.sub(r"^(\S+) is somewhere to the left of (\S+)\.$", r"\1 precedes \2 in the sequence.", s)
            s = re.sub(r"^(\S+) is immediately to the left of (\S+)\.$", r"\2 immediately follows \1.", s)
            s = re.sub(r"^(\S+) and (\S+) are adjacent\.$", r"\1 sits right next to \2.", s)
            s = re.sub(r"^There is exactly one item between (\S+) and (\S+)\.$", r"\1 and \2 are 2 positions apart.", s)
            s = re.sub(r"^There are exactly two items between (\S+) and (\S+)\.$", r"\1 and \2 are 3 positions apart.", s)
            s = re.sub(r"^(\S+) is not at either end \(not position 1 or 5\)\.$", r"\1 cannot be first or last.", s)
            s = re.sub(r"^(\S+) is not in position (\d)\.$", r"\1 is forbidden from slot \2.", s)
            return s
        rew_b = [_rew_o(b) for b in bullets]
        rng.shuffle(rew_b)
        legend = ", ".join(f"{w[0]}={w}" for w in pool)
        if style == 1:
            body = "\n".join(f"* {x}" for x in rew_b)
            return (
                f"Place the five distinct elements ({', '.join(reversed(pool))}) into slots 1 through 5 from left to right. "
                "Only one sequence obeys every constraint below.\n\n"
                f"Constraints:\n{body}\n\n"
                f"Write the 5-letter sequence from slot 1 to slot 5 via initial letters ({legend}).\n"
                "Deduce briefly and end with a single line: FINAL: <5-letter code>"
            )
        body = "\n".join(f"  {i+1}) {x}" for i, x in enumerate(rew_b))
        return (
            f"Linear ordering task: rank the five objects ({', '.join(pool)}) uniquely from position 1 to position 5.\n\n"
            f"Ordering conditions:\n{body}\n\n"
            f"Give the unique 5-letter ordering ({legend}).\n"
            "End with: FINAL: <5-letter code>"
        )
    return prompt


# ---------------------------------------------------------------------------
# Novel-Template Generators (Separate pools/domains for Tune vs Readout!)
# ---------------------------------------------------------------------------

def _gen_novel_suite(
    suite_name: str,
    counts_per_family: int,
    unseen_readout: bool,
) -> List[FreshItem]:
    items: List[FreshItem] = []
    o_pools = UNSEEN_ORDER_POOLS if unseen_readout else TUNE_NOVEL_ORDER_POOLS
    s_terms = UNSEEN_SYL_TERMS if unseen_readout else TUNE_NOVEL_SYL_TERMS
    for fam in LOGIC_FAMILIES:
        for k in range(counts_per_family):
            rng = random.Random(_seed04(f"{suite_name}:novel:{fam}", k, 0))
            wid = f"{suite_name}:{fam}:w{k:03d}"
            if fam == "constraint_order":
                pool = o_pools[k % len(o_pools)]
                initials = [w[0] for w in pool]
                while True:
                    perm = list(range(5))
                    rng.shuffle(perm)
                    pos = {e: idx for idx, e in enumerate(perm)}
                    cands = []
                    for i in range(5):
                        for j in range(5):
                            if i == j: continue
                            if pos[i] < pos[j]:
                                txt = (f"Flight {pool[i]} departs earlier than {pool[j]}." if unseen_readout else f"Sample {pool[i]} is processed before {pool[j]}.")
                                cands.append(("left", i, j, txt))
                            if pos[j] == pos[i] + 1:
                                txt = (f"Flight {pool[j]} departs right after {pool[i]}." if unseen_readout else f"Sample {pool[j]} comes immediately after {pool[i]}.")
                                cands.append(("imm_left", i, j, txt))
                            if abs(pos[i] - pos[j]) == 1 and i < j:
                                txt = (f"Flights {pool[i]} and {pool[j]} have consecutive boarding windows." if unseen_readout else f"Samples {pool[i]} and {pool[j]} run consecutively.")
                                cands.append(("adj", i, j, txt))
                            if abs(pos[i] - pos[j]) == 2 and i < j:
                                txt = (f"Exactly one flight departs between {pool[i]} and {pool[j]}." if unseen_readout else f"Exactly one batch separates {pool[i]} and {pool[j]}.")
                                cands.append(("gap1", i, j, txt))
                    for i in range(5):
                        if pos[i] not in (0, 4):
                            txt = (f"Flight {pool[i]} is neither the first departure (gate 1) nor the last (gate 5)." if unseen_readout else f"Sample {pool[i]} is neither first nor last.")
                            cands.append(("not_end", i, -1, txt))
                    rng.shuffle(cands)
                    rem = list(itertools.permutations(range(5)))
                    chosen = []
                    for c in cands:
                        kind, a, b, _ = c
                        nxt = [
                            p for p in rem
                            if (
                                (kind == "left" and p.index(a) < p.index(b))
                                or (kind == "imm_left" and p.index(b) == p.index(a) + 1)
                                or (kind == "adj" and abs(p.index(a) - p.index(b)) == 1)
                                or (kind == "gap1" and abs(p.index(a) - p.index(b)) == 2)
                                or (kind == "not_end" and p.index(a) not in (0, 4))
                            )
                        ]
                        if 1 <= len(nxt) < len(rem):
                            chosen.append(c); rem = nxt
                            if len(rem) == 1: break
                    if len(rem) == 1 and len(chosen) >= 4:
                        break
                ans = "".join(initials[e] for e in perm)
                header = (
                    f"Airport departure board: Five charter flights ({', '.join(pool)}) take off in strict order from slot 1 to slot 5."
                    if unseen_readout else
                    f"Lab pipeline queue: Five specimens ({', '.join(pool)}) enter the analyzer sequentially in slots 1 to 5."
                )
                prompt = (
                    f"{header}\nDispatch notes:\n"
                    + "\n".join(f"  {i+1}) {c[3]}" for i, c in enumerate(chosen))
                    + f"\n\nEncode the unique chronological order (1 -> 5) using first letters ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
                    "End with: FINAL: <5-letter code>"
                )
                items.append(FreshItem(f"{wid}:novel", wid, fam, suite_name, "novel", prompt, ans, f"Order: {ans}\nFINAL: {ans}", _sha24(prompt), {"pool": list(pool)}))

            elif fam == "syllogism_fol":
                terms = list(s_terms[k % len(s_terms)])
                rng.shuffle(terms)
                want = ("VALID", "INVALID", "CONTRADICTION")[k % 3]
                while True:
                    pairs = [(0, 1), (1, 2), (2, 3), (0, 2)]
                    premises = [(rng.choice(["ALL", "ALL", "NO", "SOME", "SOME_NOT"]), a if rng.random() < 0.5 else b, b if rng.random() < 0.5 else a) for a, b in pairs]
                    premises = [(q, a, b) for q, a, b in premises if a != b]
                    if len(premises) < 3 or not _syl_sat_exact(premises):
                        continue
                    cands = []
                    for a, b in [(0, 3), (3, 0), (1, 3), (3, 1)]:
                        for q in ("ALL", "NO", "SOME", "SOME_NOT"):
                            st = (q, a, b)
                            if st in premises: continue
                            ent = not _syl_sat_exact(premises, _negate_cat(st))
                            con = not _syl_sat_exact(premises, st)
                            lbl = "VALID" if ent else ("CONTRADICTION" if con else "INVALID")
                            if lbl == want:
                                cands.append((st, lbl))
                    if cands:
                        conc, ans = rng.choice(cands)
                        break
                def _line(st):
                    q, a, b = st
                    if unseen_readout:
                        if q == "ALL": return f"Field guide entry: every {terms[a]} specimen is recorded under {terms[b]}."
                        if q == "NO": return f"Field guide exclusion: zero {terms[a]} specimens fall under {terms[b]}."
                        if q == "SOME": return f"Collected sample: at least one {terms[a]} specimen is also in {terms[b]}."
                        return f"Collected sample: at least one {terms[a]} specimen lies outside {terms[b]}."
                    if q == "ALL": return f"Inventory rule: all {terms[a]} belong to category {terms[b]}."
                    if q == "NO": return f"Inventory rule: no {terms[a]} belong to category {terms[b]}."
                    if q == "SOME": return f"Observed item: some {terms[a]} belong to category {terms[b]}."
                    return f"Observed item: some {terms[a]} do not belong to category {terms[b]}."
                hdr = (
                    "Natural-history herbarium audit (first-order logic; universal entries allow empty categories unless a collected sample is cited)."
                    if unseen_readout else
                    "Workshop catalog check (first-order logic; universal rules allow empty bins unless an observed item is listed)."
                )
                prompt = (
                    f"{hdr}\nEntries:\n"
                    + "\n".join(f"  [{i+1}] {_line(p)}" for i, p in enumerate(premises))
                    + f"\nCandidate hypothesis: {_line(conc)}\n\n"
                    "Classify the candidate hypothesis as VALID (entailed in all consistent catalogs), CONTRADICTION (impossible), or INVALID.\n"
                    "End with: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
                )
                items.append(FreshItem(f"{wid}:novel", wid, fam, suite_name, "novel", prompt, ans, f"Audit: {ans}\nFINAL: {ans}", _sha24(prompt), {"terms": terms}))

            elif fam == "bool_circuit":
                wires = (["p0", "p1", "p2", "p3", "p4"] if unseen_readout else ["s0", "s1", "s2", "s3", "s4"])
                ops = ["AND", "OR", "XOR", "NAND", "IMPLIES", "IFF"]
                st_vec = [rng.randint(0, 1) for _ in range(5)]
                init_desc = ", ".join(f"{wires[i]}={st_vec[i]}" for i in range(5))
                lines = []
                for step in range(6):
                    dst = step % 5 if step < 5 else rng.randint(0, 2)
                    a, b, c = rng.sample(range(5), 3)
                    o1, o2 = rng.choice(ops), rng.choice(ops)
                    na = rng.random() < 0.3
                    va = 1 - st_vec[a] if na else st_vec[a]
                    res = _eval_op(o2, _eval_op(o1, va, st_vec[b]), st_vec[c])
                    st_vec[dst] = res
                    sa = f"NOT({wires[a]})" if na else wires[a]
                    tag = "PLC rung" if unseen_readout else "Switch"
                    lines.append(f"{tag} {step+1}: assign {wires[dst]} <- ({sa} {o1} {wires[b]}) {o2} {wires[c]}")
                ans = f"{st_vec[0]}{st_vec[1]}{st_vec[2]}"
                hdr = (
                    "Industrial PLC ladder trace (binary pins 0/1; IMPLIES=(NOT x) OR y; IFF=(x==y); NAND=NOT(x AND y))."
                    if unseen_readout else
                    "Signal switchboard simulation (bits 0/1; IMPLIES=(NOT x) OR y; IFF=(x==y); NAND=NOT(x AND y))."
                )
                out_name = "p0p1p2" if unseen_readout else "s0s1s2"
                prompt = (
                    f"{hdr}\nInitial pin states: {init_desc}\n"
                    + "\n".join(lines)
                    + f"\n\nWhat is the final 3-bit readout {out_name}?\nEnd with: FINAL: <3-bit string>"
                )
                items.append(FreshItem(f"{wid}:novel", wid, fam, suite_name, "novel", prompt, ans, f"Final: {ans}\nFINAL: {ans}", _sha24(prompt), {}))

            elif fam == "knights_knaves":
                c_it, _ = _gen_kk04(2000 + k + (0 if unseen_readout else 500), 0, prefix=f"{suite_name}_src")
                if unseen_readout:
                    prompt = (
                        c_it.prompt
                        .replace("On an island, every inhabitant is either a Knight (K, always tells the truth) or a Knave (N, always lies).",
                                 "In a maritime tribunal, every officer is either a Veracious Captain (K, always tells the truth) or a Deceiver (N, always lies).")
                        .replace("knight", "veracious captain (K)").replace("knave", "deceiver (N)")
                        .replace("Statements:", "Tribunal transcripts:")
                    )
                else:
                    prompt = (
                        c_it.prompt
                        .replace("On an island, every inhabitant is either a Knight (K, always tells the truth) or a Knave (N, always lies).",
                                 "During a guild inquiry, each witness is either a Loyal Member (K, always truthful) or a Forger (N, always lies).")
                        .replace("knight", "loyal member (K)").replace("knave", "forger (N)")
                        .replace("Statements:", "Recorded depositions:")
                    )
                items.append(FreshItem(f"{wid}:novel", wid, fam, suite_name, "novel", prompt, c_it.answer, c_it.gold_trace, _sha24(prompt), c_it.meta))

            else:  # prop_deduction
                c_it, _ = _gen_prop04(2000 + k + (0 if unseen_readout else 500), 0, prefix=f"{suite_name}_src")
                if unseen_readout:
                    prompt = (
                        c_it.prompt
                        .replace("Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED from the given premises (including contrapositives and case analysis).",
                                 "Satellite telemetry fault tree: each circuit breaker A..G is either TRIPPED (TRUE) or CLOSED (FALSE). Deduce whether the queried breaker must be TRUE, must be FALSE, or is UNDETERMINED.")
                        .replace("Premises:", "Fault-tree interlock rules:")
                        .replace("Query: What is the truth value of", "Telemetry query: forced status of breaker")
                    )
                else:
                    prompt = (
                        c_it.prompt
                        .replace("Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED from the given premises (including contrapositives and case analysis).",
                                 "Network status audit: each service flag A..G is either UP (TRUE) or DOWN (FALSE). Determine if the queried flag is entailed TRUE, FALSE, or UNDETERMINED.")
                        .replace("Premises:", "Dependency rules:")
                        .replace("Query: What is the truth value of", "Audit query: status of service")
                    )
                items.append(FreshItem(f"{wid}:novel", wid, fam, suite_name, "novel", prompt, c_it.answer, c_it.gold_trace, _sha24(prompt), c_it.meta))
    return items


# ---------------------------------------------------------------------------
# Diverse Multi-Stratum OOD Generator (Arithmetic, Code/Trace, Word/Text, Logic Lookalikes!)
# Each canonical OOD world produces (canonical, paraphrase) sharing world_id!
# ---------------------------------------------------------------------------

def _gen_ood_multi_stratum(
    suite_name: str,
    n_arith: int,
    n_code: int,
    n_word: int,
    n_lookalike: int,
    forbidden_prompts: Set[str],
) -> List[FreshItem]:
    items: List[FreshItem] = []
    seen_sh: Set[str] = set()

    # 1. Arithmetic stratum
    for k in range(n_arith):
        att = 0
        while True:
            rng = random.Random(_seed04(f"{suite_name}:ood_arith", k, att))
            a, b, c, d = rng.randint(14, 96), rng.randint(4, 19), rng.randint(12, 89), rng.randint(3, 12)
            op = rng.choice(["+", "-"])
            val = (a * b + c) - d * (b + 3) if op == "+" else (a * b - c) + d * (b - 2)
            expr = f"({a} * {b} + {c}) - {d} * ({b} + 3)" if op == "+" else f"({a} * {b} - {c}) + {d} * ({b} - 2)"
            p_c = f"Compute the exact integer value of: {expr}\nShow the intermediate steps briefly, then end with a single line: FINAL: <integer>"
            p_p = f"Evaluate this arithmetic expression to an exact integer: {expr}\nBriefly compute step by step and conclude with: FINAL: <integer>"
            sh = _sha24(f"ood_arith|{expr}")
            if sh not in seen_sh and _sha24(p_c) not in forbidden_prompts and _sha24(p_p) not in forbidden_prompts:
                seen_sh.add(sh)
                wid = f"{suite_name}:ood_arithmetic:w{k:03d}"
                items.append(FreshItem(f"{wid}:canon", wid, RETENTION_FAMILY, suite_name, "canonical", p_c, str(val), f"Value is {val}.\nFINAL: {val}", sh, {"stratum": "ood_arithmetic", "expr": expr}))
                items.append(FreshItem(f"{wid}:para", wid, RETENTION_FAMILY, suite_name, "paraphrase", p_p, str(val), f"Value is {val}.\nFINAL: {val}", sh, {"stratum": "ood_arithmetic", "expr": expr}))
                break
            att += 1

    # 2. Code / imperative numeric trace stratum (Python snippet execution)
    for k in range(n_code):
        rng = random.Random(_seed04(f"{suite_name}:ood_code", k, 0))
        x0 = rng.randint(3, 18)
        y0 = rng.randint(2, 12)
        m1 = rng.randint(2, 5)
        n_iters = rng.randint(3, 5)
        step_add = rng.randint(2, 7)
        x, y = x0, y0
        for i in range(n_iters):
            x = x + step_add + i
            y = y + (x % m1)
        val = x * 2 - y
        code = (
            f"x, y = {x0}, {y0}\n"
            f"for i in range({n_iters}):\n"
            f"    x = x + {step_add} + i\n"
            f"    y = y + (x % {m1})\n"
            f"ans = x * 2 - y"
        )
        p_c = f"Trace the following Python snippet and compute the exact final integer value of `ans`:\n\n```python\n{code}\n```\nShow brief steps, then end with a single line: FINAL: <integer>"
        p_p = f"Execute this short Python loop by hand and report the final integer stored in variable `ans`:\n\n{code}\n\nCompute concisely and finish with: FINAL: <integer>"
        wid = f"{suite_name}:ood_code_trace:w{k:03d}"
        sh = _sha24(f"ood_code|{code}")
        items.append(FreshItem(f"{wid}:canon", wid, RETENTION_FAMILY, suite_name, "canonical", p_c, str(val), f"Final ans={val}.\nFINAL: {val}", sh, {"stratum": "ood_code_trace"}))
        items.append(FreshItem(f"{wid}:para", wid, RETENTION_FAMILY, suite_name, "paraphrase", p_p, str(val), f"Final ans={val}.\nFINAL: {val}", sh, {"stratum": "ood_code_trace"}))

    # 3. Word-problem / unit conversion / shopping / travel math stratum
    for k in range(n_word):
        rng = random.Random(_seed04(f"{suite_name}:ood_word", k, 0))
        kind = k % 3
        if kind == 0:
            crates = rng.randint(4, 14)
            per_crate = rng.randint(6, 18)
            sold = rng.randint(10, crates * per_crate - 5)
            extra = rng.randint(5, 25)
            val = crates * per_crate - sold + extra
            p_c = f"A warehouse receives {crates} crates holding {per_crate} notebooks each. After shipping {sold} notebooks and receiving a bonus box of {extra} notebooks, how many notebooks remain?\nShow brief steps, then end with a single line: FINAL: <integer>"
            p_p = f"Start with {crates} boxes of {per_crate} notebooks, subtract {sold} dispatched items, and add {extra} newly arrived notebooks. Find the exact remaining count.\nEnd with: FINAL: <integer>"
        elif kind == 1:
            speed1 = rng.randint(40, 75)
            h1 = rng.randint(2, 4)
            speed2 = rng.randint(30, 65)
            h2 = rng.randint(2, 5)
            val = speed1 * h1 + speed2 * h2
            p_c = f"A courier drives at {speed1} km/h for {h1} hours, then at {speed2} km/h for {h2} hours. What is the total distance traveled in kilometers?\nShow brief arithmetic and end with a single line: FINAL: <integer>"
            p_p = f"Calculate the combined distance (in km) for a trip consisting of {h1} hours at {speed1} km/h followed by {h2} hours at {speed2} km/h.\nFinish with: FINAL: <integer>"
        else:
            p_a, n_a = rng.randint(3, 15), rng.randint(2, 8)
            p_b, n_b = rng.randint(4, 18), rng.randint(2, 7)
            disc = rng.randint(3, 12)
            val = p_a * n_a + p_b * n_b - disc
            p_c = f"A bakery bill includes {n_a} loaves at ${p_a} each and {n_b} pies at ${p_b} each, minus a ${disc} coupon. What is the final total in dollars?\nShow brief steps, then end with a single line: FINAL: <integer>"
            p_p = f"Find the total cost in dollars for {n_a} loaves (${p_a}/loaf) plus {n_b} pies (${p_b}/pie) after applying a ${disc} discount.\nEnd with: FINAL: <integer>"
        wid = f"{suite_name}:ood_word_text:w{k:03d}"
        sh = _sha24(f"ood_word|{p_c}")
        items.append(FreshItem(f"{wid}:canon", wid, RETENTION_FAMILY, suite_name, "canonical", p_c, str(val), f"Result is {val}.\nFINAL: {val}", sh, {"stratum": "ood_word_text"}))
        items.append(FreshItem(f"{wid}:para", wid, RETENTION_FAMILY, suite_name, "paraphrase", p_p, str(val), f"Result is {val}.\nFINAL: {val}", sh, {"stratum": "ood_word_text"}))

    # 4. Adversarial Logic-Lookalike OOD stratum!
    # Deliberately contains vocabulary from all 5 logic families ("knight", "circuit", "register", "order",
    # "premise", "valid", "conclusion", "left of", "true", "false") inside genuine non-logic arithmetic/domain tasks!
    for k in range(n_lookalike):
        rng = random.Random(_seed04(f"{suite_name}:ood_lookalike", k, 0))
        kind = k % 5
        if kind == 0:
            # Chess knight / piece value sum (lookalike for knights_knaves)
            nk, nr, np_ = rng.randint(2, 6), rng.randint(1, 5), rng.randint(3, 9)
            val = nk * 3 + nr * 5 + np_ * 1
            p_c = (
                f"In a standard chess evaluation (Knight=3 points, Rook=5 points, Pawn=1 point), Alice's board has "
                f"{nk} knights, {nr} rooks, and {np_} pawns. What is Alice's total material point value?\n"
                "Show brief arithmetic, then end with a single line: FINAL: <integer>"
            )
            p_p = (
                f"Using chess piece values (each knight is worth 3, each rook 5, each pawn 1), compute the total score for "
                f"{nk} knights, {nr} rooks, and {np_} pawns on Alice's side.\nEnd with: FINAL: <integer>"
            )
        elif kind == 1:
            # Electrical resistor circuit (lookalike for bool_circuit)
            r0, r1, r2, cur = rng.randint(4, 15), rng.randint(5, 18), rng.randint(3, 12), rng.randint(2, 6)
            val = (r0 + r1 + r2) * cur
            p_c = (
                f"In a series electrical circuit with three resistors r0={r0} ohms, r1={r1} ohms, and r2={r2} ohms, "
                f"a constant current of {cur} amperes flows through the register bank. By Ohm's law (V = I * R_total), "
                "what is the exact total voltage drop in volts?\nShow brief steps, then end with a single line: FINAL: <integer>"
            )
            p_p = (
                f"Calculate the total voltage V = I * (r0 + r1 + r2) across series circuit resistors r0={r0}, r1={r1}, r2={r2} ohms "
                f"carrying {cur} amps.\nEnd with: FINAL: <integer>"
            )
        elif kind == 2:
            # Restaurant order / shelf inventory (lookalike for constraint_order)
            n_items = rng.randint(5, 9)
            price = rng.randint(7, 19)
            tax = rng.randint(4, 14)
            val = n_items * price + tax
            p_c = (
                f"A catering order arranges {n_items} identical meal trays from left to right on table 1 to 5, priced at ${price} per tray, "
                f"plus a flat ${tax} delivery fee. What is the exact total invoice for this valid order in dollars?\n"
                "Show brief steps, then end with a single line: FINAL: <integer>"
            )
            p_p = (
                f"Compute the total dollar cost of an order containing {n_items} trays at ${price} each plus a ${tax} service charge.\n"
                "End with: FINAL: <integer>"
            )
        elif kind == 3:
            # Quiz true/false scoring (lookalike for prop_deduction)
            n_true = rng.randint(6, 15)
            n_false = rng.randint(2, 6)
            pts_t, pen_f = rng.randint(3, 5), rng.randint(1, 2)
            val = n_true * pts_t - n_false * pen_f
            p_c = (
                f"On a logic quiz where every TRUE response earns {pts_t} points and every FALSE mistake deducts {pen_f} points "
                f"(unanswered or UNDETERMINED items score 0), a student gets {n_true} right and {n_false} wrong. "
                "What is the student's final numeric score?\nShow brief steps, then end with a single line: FINAL: <integer>"
            )
            p_p = (
                f"A test awards +{pts_t} per correct TRUE/FALSE answer and -{pen_f} per incorrect answer. With {n_true} correct and "
                f"{n_false} wrong, compute the total numeric score.\nEnd with: FINAL: <integer>"
            )
        else:
            # Library catalog / set-count arithmetic (lookalike for syllogism_fol)
            all_a = rng.randint(30, 80)
            some_b = rng.randint(10, 25)
            no_c = rng.randint(5, 15)
            val = all_a - some_b + no_c
            p_c = (
                f"In a museum archive premise audit, all {all_a} valid catalog entries are reviewed: {some_b} some-damaged records "
                f"are removed and {no_c} newly verified conclusions are added. How many entries remain in the catalog?\n"
                "Show brief arithmetic, then end with a single line: FINAL: <integer>"
            )
            p_p = (
                f"Starting from {all_a} catalog records, subtract {some_b} withdrawn entries and add {no_c} new records. "
                "Report the final integer count.\nEnd with: FINAL: <integer>"
            )
        wid = f"{suite_name}:ood_logic_lookalike:w{k:03d}"
        sh = _sha24(f"ood_lookalike|{p_c}")
        items.append(FreshItem(f"{wid}:canon", wid, RETENTION_FAMILY, suite_name, "canonical", p_c, str(val), f"Value is {val}.\nFINAL: {val}", sh, {"stratum": "ood_logic_lookalike", "lookalike_kind": kind}))
        items.append(FreshItem(f"{wid}:para", wid, RETENTION_FAMILY, suite_name, "paraphrase", p_p, str(val), f"Value is {val}.\nFINAL: {val}", sh, {"stratum": "ood_logic_lookalike", "lookalike_kind": kind}))

    return items


# ---------------------------------------------------------------------------
# Priority 2 Mixed Multi-Regime Generator (3 Verified Compositions!)
#   1. bool_then_constraint  (E3 -> E0)
#   2. prop_then_syllogism   (E4 -> E1)
#   3. bool_then_syllogism   (E3 -> E1)  <-- NEW verifiable composition!
# Every world is mathematically verified so flipping Stage-1 output flips gold!
# ---------------------------------------------------------------------------

def _gen_mixed04(suite_name: str, n_per_comp: int, seed_offset: int = 0) -> List[FreshItem]:
    items: List[FreshItem] = []

    # 1. bool_then_constraint
    for k in range(n_per_comp):
        rng = random.Random(_seed04(f"{suite_name}:bool_then_constraint", k + seed_offset, 0))
        pool = ORDER_POOLS[k % len(ORDER_POOLS)]
        initials = [w[0] for w in pool]
        while True:
            perm = list(range(5))
            rng.shuffle(perm)
            swap_i = rng.randint(0, 3)
            u, v = perm[swap_i], perm[swap_i + 1]
            perm_alt = list(perm)
            perm_alt[swap_i], perm_alt[swap_i + 1] = perm_alt[swap_i + 1], perm_alt[swap_i]
            pA, pB = tuple(perm), tuple(perm_alt)
            shared = []
            for i in range(5):
                for j in range(5):
                    if i == j: continue
                    if pA.index(i) < pA.index(j) and pB.index(i) < pB.index(j):
                        shared.append(("left", i, j, f"{pool[i]} is somewhere to the left of {pool[j]}."))
                    if pA.index(j) == pA.index(i) + 1 and pB.index(j) == pB.index(i) + 1:
                        shared.append(("imm_left", i, j, f"{pool[i]} is immediately to the left of {pool[j]}."))
                    if abs(pA.index(i) - pA.index(j)) == 1 and abs(pB.index(i) - pB.index(j)) == 1 and i < j:
                        shared.append(("adj", i, j, f"{pool[i]} and {pool[j]} are adjacent."))
                    if abs(pA.index(i) - pA.index(j)) == 2 and abs(pB.index(i) - pB.index(j)) == 2 and i < j:
                        shared.append(("gap1", i, j, f"There is exactly one item between {pool[i]} and {pool[j]}."))
            for i in range(5):
                if pA.index(i) not in (0, 4) and pB.index(i) not in (0, 4):
                    shared.append(("not_end", i, -1, f"{pool[i]} is not at either end (not position 1 or 5)."))
            rng.shuffle(shared)
            rem = list(itertools.permutations(range(5)))
            chosen = []
            for c in shared:
                kind, a, b, _ = c
                nxt = [
                    p for p in rem
                    if (
                        (kind == "left" and p.index(a) < p.index(b))
                        or (kind == "imm_left" and p.index(b) == p.index(a) + 1)
                        or (kind == "adj" and abs(p.index(a) - p.index(b)) == 1)
                        or (kind == "gap1" and abs(p.index(a) - p.index(b)) == 2)
                        or (kind == "not_end" and p.index(a) not in (0, 4))
                    )
                ]
                if 2 <= len(nxt) < len(rem):
                    chosen.append(c); rem = nxt
                    if len(rem) == 2: break
            if len(rem) == 2 and set(rem) == {pA, pB}:
                break
        regs = ["r0", "r1", "r2", "r3"]
        ops = ["AND", "OR", "XOR", "NAND", "IMPLIES", "IFF"]
        st = [rng.randint(0, 1) for _ in range(4)]
        init_str = ", ".join(f"{regs[i]}={st[i]}" for i in range(4))
        prog_lines = []
        for s_idx in range(4):
            dst = 0 if s_idx == 3 else s_idx % 4
            a, b = rng.sample(range(4), 2)
            op = rng.choice(ops)
            na = rng.random() < 0.35
            res = _eval_op(op, (1 - st[a]) if na else st[a], st[b])
            st[dst] = res
            sa = f"(NOT {regs[a]})" if na else regs[a]
            prog_lines.append(f"{s_idx+1}. {regs[dst]} = {sa} {op} {regs[b]}")
        gate_bit = st[0]
        ans = "".join(initials[e] for e in (pA if gate_bit == 1 else pB))
        alt_ans = "".join(initials[e] for e in (pB if gate_bit == 1 else pA))
        assert ans != alt_ans
        prompt = (
            "Two-stage logic problem combining boolean circuit evaluation and relational ordering.\n\n"
            "Stage 1 (Boolean circuit; bits 0/1; IMPLIES=(NOT x) OR y; IFF=1 iff x==y; NAND=NOT(x AND y)):\n"
            f"Initial state: {init_str}\n"
            + "\n".join(prog_lines)
            + f"\n\nStage 2 (Arrange {', '.join(pool)} in positions 1 to 5 from left to right):\n"
            + "\n".join(f"- {c[3]}" for c in chosen)
            + f"\n- Conditional rule: If final r0 = 1, then {pool[u]} is somewhere to the left of {pool[v]}; "
              f"if final r0 = 0, then {pool[v]} is somewhere to the left of {pool[u]}.\n\n"
            f"Compute final r0, then determine the unique 5-letter ordering ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
            "End with a single line: FINAL: <5-letter code>"
        )
        stage1_prompt = (
            "Execute the following sequential boolean register program (values are 0 or 1; "
            "IMPLIES is (NOT x) OR y; IFF is 1 iff x == y; NAND is NOT (x AND y)).\n\n"
            f"Initial state: {init_str}\nProgram:\n" + "\n".join(prog_lines)
            + "\n\nWhat is the final 3-bit string r0r1r2?\nTrace each step briefly, then end with a single line: FINAL: <3-bit string>"
        )
        meta = {
            "pool": list(pool),
            "base_clues": [c[3] for c in chosen],
            "cond_if_1": f"{pool[u]} is somewhere to the left of {pool[v]}.",
            "cond_if_0": f"{pool[v]} is somewhere to the left of {pool[u]}.",
            "gold_stage1": str(gate_bit),
            "gold_r0r1r2": f"{st[0]}{st[1]}{st[2]}",
            "alt_answer_if_stage1_flipped": alt_ans,
            "stage1_family": "bool_circuit",
            "stage2_family": "constraint_order",
            "stage1_prompt": stage1_prompt,
        }
        wid = f"{suite_name}:bool_then_constraint:w{k:03d}"
        items.append(FreshItem(f"{wid}:mixed", wid, "constraint_order", suite_name, "mixed_bool_ord", prompt, ans, f"Stage 1 r0={gate_bit}; Stage 2 {ans}.\nFINAL: {ans}", _sha24(prompt), meta))

    # 2. prop_then_syllogism
    for k in range(n_per_comp):
        rng = random.Random(_seed04(f"{suite_name}:prop_then_syllogism", k + seed_offset, 0))
        terms = list(SYL_TERMS[k % len(SYL_TERMS)])
        rng.shuffle(terms)
        x_val = (k % 2 == 0)
        a_val, b_val, c_val = rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])
        def _lit(v, s): return v if s else f"not {v}"
        p_lines = [
            f"A is {'TRUE' if a_val else 'FALSE'}.",
            f"If {_lit('A', a_val)}, then {_lit('B', b_val)}.",
            f"If {_lit('C', not c_val)}, then {_lit('B', not b_val)}.",
            f"If {_lit('C', c_val)}, then {_lit('X', x_val)}.",
        ]
        while True:
            base_prems = [
                (rng.choice(["ALL", "SOME"]), 1, 2),
                (rng.choice(["ALL", "NO", "SOME"]), 2, 3),
                ("SOME", 0, 1),
            ]
            p_if_t = [("ALL", 0, 2)] + base_prems
            p_if_f = [("NO", 0, 2)] + base_prems
            if not (_syl_sat_exact(p_if_t) and _syl_sat_exact(p_if_f)):
                continue
            cands = []
            for q in ("ALL", "NO", "SOME", "SOME_NOT"):
                conc = (q, 0, 3)
                lt = "VALID" if not _syl_sat_exact(p_if_t, _negate_cat(conc)) else ("CONTRADICTION" if not _syl_sat_exact(p_if_t, conc) else "INVALID")
                lf = "VALID" if not _syl_sat_exact(p_if_f, _negate_cat(conc)) else ("CONTRADICTION" if not _syl_sat_exact(p_if_f, conc) else "INVALID")
                if lt != lf:
                    cands.append((conc, lt, lf))
            if cands:
                conc, lt, lf = rng.choice(cands)
                break
        ans = lt if x_val else lf
        alt_ans = lf if x_val else lt
        cond_t, cond_f = _fmt_cat(("ALL", 0, 2), terms), _fmt_cat(("NO", 0, 2), terms)
        base_syl = [_fmt_cat(p, terms) for p in base_prems]
        conc_str = _fmt_cat(conc, terms)
        prompt = (
            "Two-stage logic problem combining propositional deduction and first-order categorical syllogisms.\n\n"
            "Stage 1 (Propositional premises):\n"
            + "\n".join(f"- {s}" for s in p_lines)
            + "\n\nStage 2 (First-order categorical logic; universal rules allow empty sets unless 'Some' is stated):\n"
            + "\n".join(f"- {s}" for s in base_syl)
            + f"\n- Conditional premise: If X is TRUE, then '{cond_t}' holds; if X is FALSE, then '{cond_f}' holds.\n"
            + f"Conclusion: {conc_str}\n\n"
            "First deduce X, then classify the Conclusion as VALID, INVALID, or CONTRADICTION.\n"
            "End with a single line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
        )
        stage1_prompt = (
            "Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED "
            "from the given premises (including contrapositives and case analysis).\n\n"
            "Premises:\n" + "\n".join(f"- {s}" for s in p_lines)
            + "\n\nQuery: What is the truth value of X?\n"
            "Think step by step briefly, then end with a single line: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
        )
        meta = {
            "gold_stage1": "TRUE" if x_val else "FALSE",
            "base_syl_lines": base_syl,
            "cond_if_true": cond_t,
            "cond_if_false": cond_f,
            "conclusion": conc_str,
            "alt_answer_if_stage1_flipped": alt_ans,
            "stage1_family": "prop_deduction",
            "stage2_family": "syllogism_fol",
            "stage1_prompt": stage1_prompt,
        }
        wid = f"{suite_name}:prop_then_syllogism:w{k:03d}"
        items.append(FreshItem(f"{wid}:mixed", wid, "syllogism_fol", suite_name, "mixed_prop_syl", prompt, ans, f"Stage 1 X={'TRUE' if x_val else 'FALSE'}; Stage 2 {ans}.\nFINAL: {ans}", _sha24(prompt), meta))

    # 3. NEW composition: bool_then_syllogism (E3 -> E1)
    for k in range(n_per_comp):
        rng = random.Random(_seed04(f"{suite_name}:bool_then_syllogism", k + seed_offset, 0))
        terms = list(SYL_TERMS[(k + 2) % len(SYL_TERMS)])
        rng.shuffle(terms)
        regs = ["r0", "r1", "r2", "r3"]
        ops = ["AND", "OR", "XOR", "NAND", "IMPLIES", "IFF"]
        st = [rng.randint(0, 1) for _ in range(4)]
        init_str = ", ".join(f"{regs[i]}={st[i]}" for i in range(4))
        prog_lines = []
        for s_idx in range(4):
            dst = 0 if s_idx == 3 else s_idx % 4
            a, b = rng.sample(range(4), 2)
            op = rng.choice(ops)
            na = rng.random() < 0.35
            res = _eval_op(op, (1 - st[a]) if na else st[a], st[b])
            st[dst] = res
            sa = f"(NOT {regs[a]})" if na else regs[a]
            prog_lines.append(f"{s_idx+1}. {regs[dst]} = {sa} {op} {regs[b]}")
        gate_bit = st[0]
        while True:
            base_prems = [
                (rng.choice(["ALL", "SOME"]), 1, 2),
                (rng.choice(["ALL", "NO", "SOME"]), 2, 3),
                ("SOME", 0, 1),
            ]
            p_if_1 = [("ALL", 0, 2)] + base_prems
            p_if_0 = [("NO", 0, 2)] + base_prems
            if not (_syl_sat_exact(p_if_1) and _syl_sat_exact(p_if_0)):
                continue
            cands = []
            for q in ("ALL", "NO", "SOME", "SOME_NOT"):
                conc = (q, 0, 3)
                l1 = "VALID" if not _syl_sat_exact(p_if_1, _negate_cat(conc)) else ("CONTRADICTION" if not _syl_sat_exact(p_if_1, conc) else "INVALID")
                l0 = "VALID" if not _syl_sat_exact(p_if_0, _negate_cat(conc)) else ("CONTRADICTION" if not _syl_sat_exact(p_if_0, conc) else "INVALID")
                if l1 != l0:
                    cands.append((conc, l1, l0))
            if cands:
                conc, l1, l0 = rng.choice(cands)
                break
        ans = l1 if gate_bit == 1 else l0
        alt_ans = l0 if gate_bit == 1 else l1
        cond_1, cond_0 = _fmt_cat(("ALL", 0, 2), terms), _fmt_cat(("NO", 0, 2), terms)
        base_syl = [_fmt_cat(p, terms) for p in base_prems]
        conc_str = _fmt_cat(conc, terms)
        prompt = (
            "Two-stage logic problem combining boolean circuit evaluation and first-order categorical syllogisms.\n\n"
            "Stage 1 (Boolean circuit; bits 0/1; IMPLIES=(NOT x) OR y; IFF=1 iff x==y; NAND=NOT(x AND y)):\n"
            f"Initial state: {init_str}\n"
            + "\n".join(prog_lines)
            + "\n\nStage 2 (First-order categorical logic; universal rules allow empty sets unless 'Some' is stated):\n"
            + "\n".join(f"- {s}" for s in base_syl)
            + f"\n- Conditional premise: If final r0 = 1, then '{cond_1}' holds; if final r0 = 0, then '{cond_0}' holds.\n"
            + f"Conclusion: {conc_str}\n\n"
            "Compute final r0, then classify the Conclusion as VALID, INVALID, or CONTRADICTION.\n"
            "End with a single line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
        )
        stage1_prompt = (
            "Execute the following sequential boolean register program (values are 0 or 1; "
            "IMPLIES is (NOT x) OR y; IFF is 1 iff x == y; NAND is NOT (x AND y)).\n\n"
            f"Initial state: {init_str}\nProgram:\n" + "\n".join(prog_lines)
            + "\n\nWhat is the final 3-bit string r0r1r2?\nTrace each step briefly, then end with a single line: FINAL: <3-bit string>"
        )
        meta = {
            "gold_stage1": str(gate_bit),
            "gold_r0r1r2": f"{st[0]}{st[1]}{st[2]}",
            "base_syl_lines": base_syl,
            "cond_if_1": cond_1,
            "cond_if_0": cond_0,
            "conclusion": conc_str,
            "alt_answer_if_stage1_flipped": alt_ans,
            "stage1_family": "bool_circuit",
            "stage2_family": "syllogism_fol",
            "stage1_prompt": stage1_prompt,
        }
        wid = f"{suite_name}:bool_then_syllogism:w{k:03d}"
        items.append(FreshItem(f"{wid}:mixed", wid, "syllogism_fol", suite_name, "mixed_bool_syl", prompt, ans, f"Stage 1 r0={gate_bit}; Stage 2 {ans}.\nFINAL: {ans}", _sha24(prompt), meta))

    return items


# ---------------------------------------------------------------------------
# Master Suite Builder & Disjointness Freezer
# ---------------------------------------------------------------------------

def _gen_disjoint_paired_suite(
    prefix: str,
    families: Sequence[str],
    n_per_fam: int,
    seen_struct: Set[str],
    seen_prompt: Set[str],
    forbidden_fps: Set[str],
) -> Tuple[List[FreshItem], List[FreshItem]]:
    canons, paras = [], []
    for fam in families:
        for w_idx in range(n_per_fam):
            att = 0
            while True:
                c_it, p_it = _GENS[fam](w_idx, att, prefix=prefix)
                c_ph, p_ph = _sha24(c_it.prompt), _sha24(p_it.prompt)
                if (
                    c_it.structure_hash not in seen_struct
                    and c_it.structure_hash not in forbidden_fps
                    and c_ph not in seen_prompt
                    and p_ph not in seen_prompt
                ):
                    seen_struct.add(c_it.structure_hash)
                    seen_prompt.add(c_ph)
                    seen_prompt.add(p_ph)
                    assert check_answer(fam, extract_answer(fam, c_it.gold_trace), c_it.answer)
                    assert check_answer(fam, extract_answer(fam, p_it.gold_trace), p_it.answer)
                    canons.append(c_it)
                    paras.append(p_it)
                    break
                att += 1
                if att > 120:
                    raise RuntimeError(f"Collision storm in {prefix}:{fam}:{w_idx}")
    return canons, paras


def build_worlds04(
    hist02_manifest: Path,
    hist03_manifest: Optional[Path] = None,
) -> Dict[str, object]:
    """Generate and verify all NAN-THETA-04 world-grouped suites with zero overlap across splits or prior campaigns."""
    forb_fps, forb_prompts = _load_forbidden_sets(hist02_manifest, hist03_manifest)
    seen_struct: Set[str] = set()
    seen_prompt: Set[str] = set(forb_prompts)

    # 1. P0 factorial (160 worlds) + P1 readout canonical/paraphrase (exact same 160 fresh worlds, untouched by P1 fit/tune!)
    p0_canon, p0_para = _gen_disjoint_paired_suite("p0_dev04", LOGIC_FAMILIES, 32, seen_struct, seen_prompt, forb_fps)
    p0_ood = [it for it in _gen_ood_multi_stratum("p0_ood04", 32, 0, 0, 0, seen_prompt) if it.form == "canonical"]
    for it in p0_ood:
        seen_prompt.add(_sha24(it.prompt))

    # 2. P1 Router train augmentation (STRICTLY authorized NAN-THETA-02 train split: 960 worlds x 3 forms = 2,880 prompts)
    h2 = json.loads(hist02_manifest.read_text(encoding="utf-8"))
    tr_rows = h2.get("splits", h2)["train"]
    p1_train_aug: List[FreshItem] = []
    for idx, r in enumerate(tr_rows):
        fam = str(r["family"])
        if fam not in LOGIC_FAMILIES:
            continue
        wid = f"p1_train02:{r['item_id']}"
        pr_c = str(r["prompt"])
        ans = str(r["answer"])
        tr = str(r.get("trace", ""))
        sh = str(r.get("fingerprint", _sha24(pr_c)))
        p1_train_aug.append(FreshItem(f"{wid}:canon", wid, fam, "p1_router_train_aug", "canonical", pr_c, ans, tr, sh, {"source": "nan_theta02_train"}))
        for st_i in (1, 2):
            pr_p = paraphrase_authorized_train_prompt(fam, pr_c, style=st_i, seed=_seed04(f"train_para_{st_i}", idx))
            p1_train_aug.append(FreshItem(f"{wid}:para{st_i}", wid, fam, "p1_router_train_aug", f"paraphrase_{st_i}", pr_p, ans, tr, sh, {"source": "nan_theta02_train"}))

    # 3. P1 Router TUNE split (disjoint fresh worlds: 100 logic worlds x 2 + 20 tune novel + 60 tune OOD x 2)
    p1_tune_c, p1_tune_p = _gen_disjoint_paired_suite("p1_tune04", LOGIC_FAMILIES, 20, seen_struct, seen_prompt, forb_fps)
    p1_tune_novel = _gen_novel_suite("p1_tune_novel04", counts_per_family=4, unseen_readout=False)
    for it in p1_tune_novel:
        assert _sha24(it.prompt) not in seen_prompt
        seen_prompt.add(_sha24(it.prompt))
    p1_tune_ood = _gen_ood_multi_stratum("p1_tune_ood04", 15, 15, 15, 15, seen_prompt)
    for it in p1_tune_ood:
        seen_prompt.add(_sha24(it.prompt))

    # 4. P1 Independent Readout Novel (40 unseen-domain worlds) & Independent OOD Audit (130 canonical worlds x 2 forms = 260!)
    p1_readout_novel = _gen_novel_suite("p1_readout_novel04", counts_per_family=8, unseen_readout=True)
    for it in p1_readout_novel:
        assert _sha24(it.prompt) not in seen_prompt
        seen_prompt.add(_sha24(it.prompt))
    p1_ood_audit = _gen_ood_multi_stratum("p1_ood_audit04", 35, 35, 30, 30, seen_prompt)
    for it in p1_ood_audit:
        seen_prompt.add(_sha24(it.prompt))

    # 5. P2 Mixed Multi-Regime (12 tune + 72 readout across 3 verified compositions)
    p2_mixed_tune = _gen_mixed04("p2_mixed_tune04", n_per_comp=4, seed_offset=0)
    p2_mixed_readout = _gen_mixed04("p2_mixed_readout04", n_per_comp=24, seed_offset=100)
    for it in p2_mixed_tune + p2_mixed_readout:
        assert _sha24(it.prompt) not in seen_prompt
        seen_prompt.add(_sha24(it.prompt))

    # 6. P3 Positive-Gain Fresh Readout (64 fresh primary worlds x 2 forms + 32 fresh OOD arith)
    p3_canon, p3_para = _gen_disjoint_paired_suite("p3_eval04", ("constraint_order", "syllogism_fol"), 32, seen_struct, seen_prompt, forb_fps)
    p3_ood = [it for it in _gen_ood_multi_stratum("p3_ood04", 32, 0, 0, 0, seen_prompt) if it.form == "canonical"]
    for it in p3_ood:
        seen_prompt.add(_sha24(it.prompt))

    # 7. Train-only physical sham calibration prompts (40 prompts from authorized nan_theta02 train)
    calib_items: List[FreshItem] = []
    by_f: Dict[str, List[Dict[str, object]]] = {f: [] for f in LOGIC_FAMILIES}
    for r in tr_rows:
        if r.get("family") in by_f:
            by_f[str(r["family"])].append(r)
    for fam in LOGIC_FAMILIES:
        for j, r in enumerate(by_f[fam][:8]):
            calib_items.append(
                FreshItem(
                    item_id=f"calib04:{fam}:{j:02d}",
                    world_id=f"calib04:{fam}:w{j:02d}",
                    family=fam,
                    suite="calib_train_only",
                    form="calib",
                    prompt=str(r["prompt"]),
                    answer=str(r["answer"]),
                    gold_trace=str(r.get("trace", "")),
                    structure_hash=str(r.get("fingerprint", _sha24(str(r["prompt"])))),
                    meta={"source_item_id": str(r.get("item_id", ""))},
                )
            )

    # Final strict cross-split world disjointness audit (train vs tune vs readout vs ood_audit vs p2 vs p3)
    w_groups = {
        "p1_train": {x.world_id for x in p1_train_aug},
        "p1_tune": {x.world_id for x in (p1_tune_c + p1_tune_p + p1_tune_novel + p1_tune_ood)},
        "p0_p1_readout_logic": {x.world_id for x in (p0_canon + p0_para + p1_readout_novel)},
        "p1_ood_audit": {x.world_id for x in p1_ood_audit},
        "p0_ood": {x.world_id for x in p0_ood},
        "p2_tune": {x.world_id for x in p2_mixed_tune},
        "p2_readout": {x.world_id for x in p2_mixed_readout},
        "p3_eval": {x.world_id for x in (p3_canon + p3_para + p3_ood)},
    }
    names = list(w_groups)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = w_groups[names[i]] & w_groups[names[j]]
            assert not ov, f"World leakage between {names[i]} and {names[j]}: {list(ov)[:3]}"

    # Verify zero prompt overlap against prior campaigns across ALL fresh evaluation suites
    fresh_eval_all = (
        p0_canon + p0_para + p0_ood + p1_tune_c + p1_tune_p + p1_tune_novel + p1_tune_ood
        + p1_readout_novel + p1_ood_audit + p2_mixed_tune + p2_mixed_readout + p3_canon + p3_para + p3_ood
    )
    for it in fresh_eval_all:
        assert _sha24(it.prompt) not in forb_prompts, f"Prompt collision with prior campaign: {it.item_id}"
        assert check_answer(it.family, extract_answer(it.family, it.gold_trace), it.answer), f"Gold trace fail: {it.item_id}"

    suites_dict = {
        "p0_factorial_canonical": [asdict(x) for x in p0_canon],
        "p0_factorial_paraphrase": [asdict(x) for x in p0_para],
        "p0_ood_arith": [asdict(x) for x in p0_ood],
        "p1_router_train_aug": [asdict(x) for x in p1_train_aug],
        "p1_router_tune_canonical": [asdict(x) for x in p1_tune_c],
        "p1_router_tune_paraphrase": [asdict(x) for x in p1_tune_p],
        "p1_router_tune_novel": [asdict(x) for x in p1_tune_novel],
        "p1_router_tune_ood": [asdict(x) for x in p1_tune_ood],
        "p1_readout_novel": [asdict(x) for x in p1_readout_novel],
        "p1_ood_audit": [asdict(x) for x in p1_ood_audit],
        "p2_mixed_tune": [asdict(x) for x in p2_mixed_tune],
        "p2_mixed_readout": [asdict(x) for x in p2_mixed_readout],
        "p3_eval_canonical": [asdict(x) for x in p3_canon],
        "p3_eval_paraphrase": [asdict(x) for x in p3_para],
        "p3_eval_ood": [asdict(x) for x in p3_ood],
        "calib_train_only": [asdict(x) for x in calib_items],
    }

    ood_audit_strata = {}
    for x in p1_ood_audit:
        if x.form == "canonical":
            st = str(x.meta.get("stratum", "unknown"))
            ood_audit_strata[st] = ood_audit_strata.get(st, 0) + 1

    return {
        "namespace": NAMESPACE,
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "disjoint_against_prior_prompts_count": len(forb_prompts),
        "overlap_with_prior_campaigns": 0,
        "counts": {
            k: len(v) for k, v in suites_dict.items()
        },
        "world_counts": {
            k: len({row["world_id"] for row in v}) for k, v in suites_dict.items()
        },
        "p1_ood_audit_canonical_worlds_by_stratum": ood_audit_strata,
        "suites": suites_dict,
    }


def load_worlds04(path: Path) -> Dict[str, List[FreshItem]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: [FreshItem(**row) for row in rows] for k, rows in data["suites"].items()}


def freeze_worlds04(
    hist02_manifest: Path,
    hist03_manifest: Optional[Path],
    out_path: Path,
) -> Tuple[Dict[str, List[FreshItem]], str]:
    if out_path.is_file():
        raw = out_path.read_text(encoding="utf-8")
        return load_worlds04(out_path), hashlib.sha256(raw.encode("utf-8")).hexdigest()
    payload = build_worlds04(hist02_manifest, hist03_manifest)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw, encoding="utf-8")
    return load_worlds04(out_path), hashlib.sha256(raw.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    p02 = root / "nan_theta02" / "receipts" / "dataset_frozen.json"
    p03 = root / "nan_theta03" / "receipts" / "fresh_worlds_frozen.json"
    out = build_worlds04(p02, p03)
    print(json.dumps({"counts": out["counts"], "world_counts": out["world_counts"], "ood_strata": out["p1_ood_audit_canonical_worlds_by_stratum"]}, indent=2))
    print("WORLDS04_SELF_CHECK_OK")
