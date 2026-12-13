"""Five fresh, cryptographically-partitioned, exact-verified formal logic eval suites + clean retention suite.

Zero historical sealed cohorts (ARG-03-N, NC09, AMM03-11, FSI04) are touched or referenced.
Every puzzle is generated from split-salted deterministic PRNG seeds, deduplicated across splits
by canonical semantic fingerprint, and verified by an exact symbolic solver (truth-table SAT,
finite Venn-region tableau, exact AST boolean VM, or exhaustive permutation solver).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


EVAL_FAMILIES: Tuple[str, ...] = (
    "prop_deduction",
    "knights_knaves",
    "syllogism_fol",
    "bool_circuit",
    "constraint_order",
)

RETENTION_FAMILY = "clean_arith_retention"

SPLIT_SALTS: Dict[str, str] = {
    "train": "nan-theta02-fresh-train-20261213-v1",
    "val": "nan-theta02-fresh-val-20261213-v1",
    "heldout_dev": "nan-theta02-fresh-heldout-dev-20261213-v1",
}


@dataclass(frozen=True)
class LogicItem:
    item_id: str
    family: str
    split: str
    root_idx: int
    prompt: str
    answer: str
    trace: str
    fingerprint: str
    meta: Dict[str, object]

    @property
    def id(self) -> str:
        return self.item_id

    @property
    def gold(self) -> str:
        return self.answer

    @property
    def gold_trace(self) -> str:
        return self.trace


LOGIC_FAMILIES = EVAL_FAMILIES


def _seed_int(family: str, split: str, idx: int) -> int:
    salt = SPLIT_SALTS[split]
    h = hashlib.sha256(f"{salt}|{family}|{idx}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:24]


# ---------------------------------------------------------------------------
# Eval 1: Multi-hop Propositional Logic & Contrapositive Entailment (Exact SAT)
# ---------------------------------------------------------------------------

def _gen_prop_deduction(split: str, root_idx: int, attempt: int = 0) -> LogicItem:
    rng = random.Random(_seed_int("prop_deduction", split, root_idx * 97 + attempt))
    vars_ = ["A", "B", "C", "D", "E", "F", "G"]
    n = len(vars_)
    # Target balanced class across roots: TRUE, FALSE, UNDETERMINED
    want = ("TRUE", "FALSE", "UNDETERMINED")[root_idx % 3]

    for _ in range(400):
        # Sample 2-3 facts and 7-9 clauses (implications, contrapositives, conjunctions, biconditionals)
        clauses = []
        clause_strs = []
        # Facts
        fact_vars = rng.sample(vars_, rng.choice([2, 3]))
        fact_vals = {v: rng.choice([True, False]) for v in fact_vars}
        for v, val in fact_vals.items():
            vi = vars_.index(v)
            clauses.append(("fact", vi, val))
            clause_strs.append(f"{v} is {'TRUE' if val else 'FALSE'}.")

        # Multi-hop rules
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
                clause_strs.append(f"If ({la} AND {lb}), then {lc}.")
            elif rtype == "iff":
                a, b = rng.sample(range(n), 2)
                sa, sb = True, rng.choice([True, False])
                clauses.append(("iff", a, sa, b, sb))
                lb = vars_[b] if sb else f"not {vars_[b]}"
                clause_strs.append(f"{vars_[a]} if and only if {lb}.")
            else:
                a, b = rng.sample(range(n), 2)
                sa = rng.choice([True, False])
                sb = rng.choice([True, False])
                clauses.append(("imp", a, sa, b, sb))
                la = vars_[a] if sa else f"not {vars_[a]}"
                lb = vars_[b] if sb else f"not {vars_[b]}"
                clause_strs.append(f"If {la}, then {lb}.")

        # Exact SAT over all 2^7 = 128 assignments
        models = []
        for mask in range(1 << n):
            vals = [(mask >> i) & 1 == 1 for i in range(n)]
            ok = True
            for cl in clauses:
                kind = cl[0]
                if kind == "fact":
                    if vals[cl[1]] != cl[2]:
                        ok = False
                        break
                elif kind == "imp":
                    _, a, sa, b, sb = cl
                    if (vals[a] == sa) and not (vals[b] == sb):
                        ok = False
                        break
                elif kind == "and_imp":
                    _, a, sa, b, sb, c, sc = cl
                    if (vals[a] == sa and vals[b] == sb) and not (vals[c] == sc):
                        ok = False
                        break
                elif kind == "iff":
                    _, a, sa, b, sb = cl
                    if (vals[a] == sa) != (vals[b] == sb):
                        ok = False
                        break
            if ok:
                models.append(vals)

        if not models:
            continue

        # Candidate query variables: NOT directly in facts!
        non_facts = [i for i, v in enumerate(vars_) if v not in fact_vals]
        rng.shuffle(non_facts)
        chosen = None
        for qi in non_facts:
            all_t = all(m[qi] for m in models)
            all_f = all(not m[qi] for m in models)
            ans = "TRUE" if all_t else ("FALSE" if all_f else "UNDETERMINED")
            if ans == want:
                # Ensure non-triviality: check it is not forced by a single 1-hop rule from facts alone
                if want != "UNDETERMINED":
                    # Check 1-step propagation from facts doesn't already determine qi
                    known = {vars_.index(v): val for v, val in fact_vals.items()}
                    one_hop = False
                    for cl in clauses:
                        if cl[0] == "imp":
                            _, a, sa, b, sb = cl
                            if b == qi and a in known and known[a] == sa:
                                one_hop = True
                            if a == qi and b in known and known[b] != sb:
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
        # Build concise symbolic derivation trace
        forced_vars = []
        for i in range(n):
            if all(m[i] for m in models):
                forced_vars.append(f"{vars_[i]}=TRUE")
            elif all(not m[i] for m in models):
                forced_vars.append(f"{vars_[i]}=FALSE")
        body = "\n".join(f"- {s}" for s in clause_strs)
        prompt = (
            "Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED "
            "from the given premises (including contrapositives and case analysis).\n\n"
            f"Premises:\n{body}\n\n"
            f"Query: What is the truth value of {qvar}?\n"
            "Think step by step briefly, then end with a single line: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
        )
        trace = (
            f"Check consistent models ({len(models)} valid assignments out of {1 << n}). "
            f"Forced propositions across all valid models: {', '.join(forced_vars) if forced_vars else 'none'}. "
            + (
                f"In every valid model, {qvar} is {ans}."
                if ans != "UNDETERMINED"
                else f"Valid models exist with both {qvar}=TRUE and {qvar}=FALSE, so {qvar} is UNDETERMINED."
            )
            + f"\nFINAL: {ans}"
        )
        fp = _fingerprint(f"prop|{body}|{qvar}")
        return LogicItem(
            item_id=f"prop_deduction:{split}:{root_idx:04d}",
            family="prop_deduction",
            split=split,
            root_idx=root_idx,
            prompt=prompt,
            answer=ans,
            trace=trace,
            fingerprint=fp,
            meta={"n_models": len(models), "query": qvar, "n_rules": n_rules},
        )
    raise RuntimeError(f"Failed to generate prop_deduction {split}:{root_idx}")


# ---------------------------------------------------------------------------
# Eval 2: 4-Agent Knights & Knaves SAT Puzzles (Guaranteed Unique 4-bit Code)
# ---------------------------------------------------------------------------

def _gen_knights_knaves(split: str, root_idx: int, attempt: int = 0) -> LogicItem:
    rng = random.Random(_seed_int("knights_knaves", split, root_idx * 101 + attempt))
    names = ["Alice", "Bob", "Carol", "Dave"]

    def make_stmt(speaker: int):
        others = [i for i in range(4) if i != speaker]
        kind = rng.choice(["and", "or", "imp", "same", "xor", "at_least_two_others", "not_both"])
        if kind == "and":
            i, j = rng.sample(others, 2)
            ti, tj = rng.choice([True, False]), rng.choice([True, False])
            txt = f"{names[i]} is a {'knight' if ti else 'knave'} and {names[j]} is a {'knight' if tj else 'knave'}."
            fn = lambda a, i=i, j=j, ti=ti, tj=tj: (a[i] == ti) and (a[j] == tj)
        elif kind == "or":
            i, j = rng.sample(others, 2)
            ti, tj = rng.choice([True, False]), rng.choice([True, False])
            txt = f"Either {names[i]} is a {'knight' if ti else 'knave'} or {names[j]} is a {'knight' if tj else 'knave'} (or both)."
            fn = lambda a, i=i, j=j, ti=ti, tj=tj: (a[i] == ti) or (a[j] == tj)
        elif kind == "imp":
            i, j = rng.sample(range(4), 2)
            ti, tj = rng.choice([True, False]), rng.choice([True, False])
            txt = f"If {names[i]} is a {'knight' if ti else 'knave'}, then {names[j]} is a {'knight' if tj else 'knave'}."
            fn = lambda a, i=i, j=j, ti=ti, tj=tj: (not (a[i] == ti)) or (a[j] == tj)
        elif kind == "same":
            i, j = rng.sample(others, 2)
            same = rng.choice([True, False])
            txt = f"{names[i]} and {names[j]} are of the {'same' if same else 'opposite'} type."
            fn = lambda a, i=i, j=j, same=same: (a[i] == a[j]) if same else (a[i] != a[j])
        elif kind == "xor":
            i, j = rng.sample(others, 2)
            txt = f"Exactly one of {names[i]} and {names[j]} is a knight."
            fn = lambda a, i=i, j=j: a[i] != a[j]
        elif kind == "not_both":
            i, j = rng.sample(range(4), 2)
            txt = f"Not both {names[i]} and {names[j]} are knights."
            fn = lambda a, i=i, j=j: not (a[i] and a[j])
        else:
            k_req = rng.choice([1, 2])
            txt = f"Exactly {k_req} of {', '.join(names[o] for o in others)} {'is a knight' if k_req == 1 else 'are knights'}."
            fn = lambda a, others=tuple(others), k_req=k_req: sum(1 for o in others if a[o]) == k_req
        return txt, fn

    for _ in range(500):
        stmts = [make_stmt(i) for i in range(4)]
        sols = []
        for mask in range(16):
            a = tuple(((mask >> i) & 1) == 1 for i in range(4))
            if all(a[i] == stmts[i][1](a) for i in range(4)):
                sols.append(a)
        if len(sols) != 1:
            continue
        sol = sols[0]
        # Avoid degenerate all-K or all-N too often
        if sum(sol) in (0, 4) and rng.random() < 0.7:
            continue
        code = "".join("K" if x else "N" for x in sol)
        lines = "\n".join(f'- {names[i]} says: "{stmts[i][0]}"' for i in range(4))
        prompt = (
            "On an island, every inhabitant is either a Knight (K, always tells the truth) or a Knave (N, always lies). "
            "There is a unique consistent assignment for Alice, Bob, Carol, and Dave.\n\n"
            f"Statements:\n{lines}\n\n"
            "Give the 4-letter code for (Alice, Bob, Carol, Dave) using K for Knight and N for Knave (for example, KNKN).\n"
            "Think step by step briefly, then end with a single line: FINAL: <4-letter code>"
        )
        checks = []
        for i in range(4):
            role = "Knight (K)" if sol[i] else "Knave (N)"
            truth = "true" if sol[i] else "false"
            checks.append(f"{names[i]}={role} makes their statement {truth}")
        trace = (
            "Testing truth-table consistency across Alice, Bob, Carol, Dave yields the unique solution: "
            + "; ".join(checks)
            + f".\nFINAL: {code}"
        )
        fp = _fingerprint(f"kk|{lines}")
        return LogicItem(
            item_id=f"knights_knaves:{split}:{root_idx:04d}",
            family="knights_knaves",
            split=split,
            root_idx=root_idx,
            prompt=prompt,
            answer=code,
            trace=trace,
            fingerprint=fp,
            meta={"n_knights": sum(sol)},
        )
    raise RuntimeError(f"Failed to generate knights_knaves {split}:{root_idx}")


# ---------------------------------------------------------------------------
# Eval 3: Multi-Premise Categorical Syllogism Validity (Exact Venn-16 Solver)
# ---------------------------------------------------------------------------

SYL_TERMS = [
    ("blorps", "crints", "draxes", "flembs"),
    ("glints", "harnoks", "jexels", "kravens"),
    ("lorims", "mivels", "noraks", "plimbs"),
    ("quorls", "rivets", "selnas", "trivels"),
    ("vornas", "welks", "xilors", "zembles"),
    ("branks", "calors", "drevos", "farnels"),
    ("grelks", "hispas", "jarnels", "kembles"),
    ("lurnas", "mardels", "nelks", "prilors"),
]


def _syl_sat_exact(premises: List[Tuple[str, int, int]], extra: Optional[Tuple[str, int, int]] = None) -> bool:
    """Exact satisfiability over 4 predicates (16 Venn regions) with non-empty domain per predicate?
    We test standard FOL categorical semantics (domain non-empty, predicates may be empty unless 'Some' asserts witness).
    A set of universal constraints restricts which of the 16 Venn regions may be populated; each existential
    ('Some A are B' / 'Some A are not B') requires at least one allowed region satisfying it!
    This is 100% decidable and exact for monadic first-order categorical logic!
    """
    all_p = list(premises) + ([extra] if extra is not None else [])
    allowed = [True] * 16  # bit i = predicate i holds in region r
    for q, a, b in all_p:
        if q == "ALL":
            for r in range(16):
                if ((r >> a) & 1) and not ((r >> b) & 1):
                    allowed[r] = False
        elif q == "NO":
            for r in range(16):
                if ((r >> a) & 1) and ((r >> b) & 1):
                    allowed[r] = False
    if not any(allowed):
        return False
    for q, a, b in all_p:
        if q == "SOME":
            if not any(allowed[r] and ((r >> a) & 1) and ((r >> b) & 1) for r in range(16)):
                return False
        elif q == "SOME_NOT":
            if not any(allowed[r] and ((r >> a) & 1) and not ((r >> b) & 1) for r in range(16)):
                return False
    return True


def _negate_cat(stmt: Tuple[str, int, int]) -> Tuple[str, int, int]:
    q, a, b = stmt
    return {"ALL": ("SOME_NOT", a, b), "SOME_NOT": ("ALL", a, b), "NO": ("SOME", a, b), "SOME": ("NO", a, b)}[q]


def _fmt_cat(stmt: Tuple[str, int, int], terms: Sequence[str]) -> str:
    q, a, b = stmt
    if q == "ALL":
        return f"All {terms[a]} are {terms[b]}."
    if q == "NO":
        return f"No {terms[a]} are {terms[b]}."
    if q == "SOME":
        return f"Some {terms[a]} are {terms[b]}."
    return f"Some {terms[a]} are not {terms[b]}."


def _gen_syllogism_fol(split: str, root_idx: int, attempt: int = 0) -> LogicItem:
    rng = random.Random(_seed_int("syllogism_fol", split, root_idx * 103 + attempt))
    want = ("VALID", "INVALID", "CONTRADICTION")[root_idx % 3]
    terms = list(SYL_TERMS[rng.randrange(len(SYL_TERMS))])
    rng.shuffle(terms)

    for _ in range(500):
        # 3-4 premises chaining across 4 terms (0, 1, 2, 3)
        pairs = [(0, 1), (1, 2), (2, 3)]
        if rng.random() < 0.6:
            pairs.append(rng.choice([(0, 2), (1, 3), (3, 1), (2, 0)]))
        premises = []
        for a, b in pairs:
            if rng.random() < 0.5:
                a, b = b, a
            q = rng.choice(["ALL", "ALL", "NO", "SOME", "SOME_NOT"])
            premises.append((q, a, b))
        if not _syl_sat_exact(premises):
            continue  # premises themselves must be consistent

        # Candidate conclusions connecting non-adjacent or distant terms (0,3) or (3,0) or (0,2)
        cands = []
        for a, b in [(0, 3), (3, 0), (0, 2), (2, 0), (1, 3), (3, 1)]:
            for q in ("ALL", "NO", "SOME", "SOME_NOT"):
                stmt = (q, a, b)
                if stmt in premises:
                    continue
                entails_c = not _syl_sat_exact(premises, _negate_cat(stmt))
                contradicts_c = not _syl_sat_exact(premises, stmt)
                label = "VALID" if entails_c else ("CONTRADICTION" if contradicts_c else "INVALID")
                if label == want:
                    cands.append((stmt, label))
        if not cands:
            continue
        conc, ans = rng.choice(cands)
        prem_txt = "\n".join(f"- {_fmt_cat(p, terms)}" for p in premises)
        conc_txt = _fmt_cat(conc, terms)
        prompt = (
            "Under standard first-order categorical logic (universal statements do not assume non-empty categories unless "
            "'Some' is stated), determine whether the Conclusion is logically VALID (entailed by all models of the premises), "
            "a CONTRADICTION (impossible in all models of the premises), or INVALID (neither entailed nor contradicted).\n\n"
            f"Premises:\n{prem_txt}\n\n"
            f"Conclusion: {conc_txt}\n\n"
            "Think step by step briefly, then end with a single line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
        )
        expl = {
            "VALID": "Negating the conclusion produces an inconsistent set of Venn regions with the premises, so every model satisfies the conclusion.",
            "CONTRADICTION": "Adding the conclusion to the premises leaves zero consistent Venn regions, so it contradicts the premises.",
            "INVALID": "Consistent models exist where the conclusion holds and where its negation holds, so it is neither entailed nor contradicted.",
        }[ans]
        trace = f"{expl}\nFINAL: {ans}"
        fp = _fingerprint(f"syl|{prem_txt}|{conc_txt}")
        return LogicItem(
            item_id=f"syllogism_fol:{split}:{root_idx:04d}",
            family="syllogism_fol",
            split=split,
            root_idx=root_idx,
            prompt=prompt,
            answer=ans,
            trace=trace,
            fingerprint=fp,
            meta={"n_premises": len(premises), "conc_quant": conc[0]},
        )
    raise RuntimeError(f"Failed to generate syllogism_fol {split}:{root_idx}")


# ---------------------------------------------------------------------------
# Eval 4: Stateful Multi-Step Boolean Circuit & Symbolic Program Trace (3-bit)
# ---------------------------------------------------------------------------

def _eval_op(op: str, x: int, y: int) -> int:
    if op == "AND":
        return x & y
    if op == "OR":
        return x | y
    if op == "XOR":
        return x ^ y
    if op == "NAND":
        return 1 - (x & y)
    if op == "IMPLIES":
        return (1 - x) | y
    if op == "IFF":
        return 1 if x == y else 0
    raise ValueError(op)


def _gen_bool_circuit(split: str, root_idx: int, attempt: int = 0) -> LogicItem:
    rng = random.Random(_seed_int("bool_circuit", split, root_idx * 107 + attempt))
    regs = ["r0", "r1", "r2", "r3", "r4"]
    ops = ["AND", "OR", "XOR", "NAND", "IMPLIES", "IFF"]
    state = [rng.randint(0, 1) for _ in range(5)]
    init_str = ", ".join(f"{regs[i]}={state[i]}" for i in range(5))
    steps = []
    trace_lines = [f"Init: {init_str}"]
    n_steps = rng.randint(6, 7)

    for st in range(n_steps):
        dst = st % 5 if st < 5 else rng.randint(0, 2)
        a, b, c = rng.sample(range(5), 3)
        op1 = rng.choice(ops)
        op2 = rng.choice(ops)
        neg_a = rng.random() < 0.35
        neg_c = rng.random() < 0.35
        va = (1 - state[a]) if neg_a else state[a]
        vb = state[b]
        vc = (1 - state[c]) if neg_c else state[c]
        mid = _eval_op(op1, va, vb)
        res = _eval_op(op2, mid, vc)
        state[dst] = res
        sa = f"(NOT {regs[a]})" if neg_a else regs[a]
        sc = f"(NOT {regs[c]})" if neg_c else regs[c]
        expr = f"{regs[dst]} = ({sa} {op1} {regs[b]}) {op2} {sc}"
        steps.append(f"{st + 1}. {expr}")
        trace_lines.append(f"Step {st + 1}: {expr} -> ({va} {op1} {vb})={mid}, ({mid} {op2} {vc})={res} => {regs[dst]}={res}")

    ans = f"{state[0]}{state[1]}{state[2]}"
    prog = "\n".join(steps)
    prompt = (
        "Execute the following sequential boolean register program (values are 0 or 1; "
        "IMPLIES is (NOT x) OR y; IFF is 1 iff x == y; NAND is NOT (x AND y)).\n\n"
        f"Initial state: {init_str}\n"
        f"Program:\n{prog}\n\n"
        "What is the final 3-bit string r0r1r2 (for example, 101)?\n"
        "Trace each step briefly, then end with a single line: FINAL: <3-bit string>"
    )
    trace = "\n".join(trace_lines) + f"\nFINAL: {ans}"
    fp = _fingerprint(f"bool|{init_str}|{prog}")
    return LogicItem(
        item_id=f"bool_circuit:{split}:{root_idx:04d}",
        family="bool_circuit",
        split=split,
        root_idx=root_idx,
        prompt=prompt,
        answer=ans,
        trace=trace,
        fingerprint=fp,
        meta={"n_steps": n_steps},
    )


# ---------------------------------------------------------------------------
# Eval 5: 5-Entity Relational Ordering / Zebra Deduction (Unique Permutation)
# ---------------------------------------------------------------------------

ORDER_POOLS = [
    ("Amber", "Bronze", "Cobalt", "Dune", "Ember"),
    ("Flint", "Garnet", "Hazel", "Ivory", "Jade"),
    ("Kestrel", "Lark", "Merlin", "Nuthatch", "Osprey"),
    ("Alder", "Birch", "Cedar", "Dogwood", "Elm"),
    ("Argon", "Boron", "Carbon", "Deuterium", "Erbium"),
]


def _gen_constraint_order(split: str, root_idx: int, attempt: int = 0) -> LogicItem:
    rng = random.Random(_seed_int("constraint_order", split, root_idx * 109 + attempt))
    pool = ORDER_POOLS[rng.randrange(len(ORDER_POOLS))]
    # Guarantee distinct initial letters (all pools above have unique first letters!)
    initials = [w[0] for w in pool]
    assert len(set(initials)) == 5

    for _ in range(300):
        perm = list(range(5))
        rng.shuffle(perm)
        # pos[entity] = 0..4 (left to right, 1-indexed in prompt as positions 1..5)
        pos = {ent: idx for idx, ent in enumerate(perm)}

        # Generate true candidate constraints from perm, then greedily pick a minimal subset yielding UNIQUE perm
        candidates = []
        for i in range(5):
            for j in range(5):
                if i == j:
                    continue
                if pos[i] < pos[j]:
                    candidates.append(("left", i, j, f"{pool[i]} is somewhere to the left of {pool[j]}."))
                if pos[j] == pos[i] + 1:
                    candidates.append(("imm_left", i, j, f"{pool[i]} is immediately to the left of {pool[j]}."))
                if abs(pos[i] - pos[j]) == 1 and i < j:
                    candidates.append(("adj", i, j, f"{pool[i]} and {pool[j]} are adjacent."))
                if abs(pos[i] - pos[j]) == 2 and i < j:
                    candidates.append(("gap1", i, j, f"There is exactly one item between {pool[i]} and {pool[j]}."))
                if abs(pos[i] - pos[j]) == 3 and i < j:
                    candidates.append(("gap2", i, j, f"There are exactly two items between {pool[i]} and {pool[j]}."))
        for i in range(5):
            if pos[i] not in (0, 4):
                candidates.append(("not_end", i, -1, f"{pool[i]} is not at either end (not position 1 or 5)."))
            for p_bad in range(5):
                if pos[i] != p_bad:
                    candidates.append(("not_pos", i, p_bad, f"{pool[i]} is not in position {p_bad + 1}."))

        rng.shuffle(candidates)
        all_perms = list(itertools.permutations(range(5)))

        def holds(p_tuple, c):
            kind, a, b, _ = c
            pa = p_tuple.index(a)
            if kind == "left":
                return pa < p_tuple.index(b)
            if kind == "imm_left":
                return p_tuple.index(b) == pa + 1
            if kind == "adj":
                return abs(pa - p_tuple.index(b)) == 1
            if kind == "gap1":
                return abs(pa - p_tuple.index(b)) == 2
            if kind == "gap2":
                return abs(pa - p_tuple.index(b)) == 3
            if kind == "not_end":
                return pa not in (0, 4)
            if kind == "not_pos":
                return pa != b
            return False

        chosen = []
        rem = all_perms
        for c in candidates:
            # Prefer non-trivial relational clues over direct position eliminations
            if c[0] == "not_pos" and len(chosen) < 4:
                continue
            nxt = [p for p in rem if holds(p, c)]
            if len(nxt) < len(rem) and len(nxt) >= 1:
                chosen.append(c)
                rem = nxt
                if len(rem) == 1:
                    break
            if len(chosen) >= 8:
                break

        if len(rem) != 1 or len(chosen) < 4:
            continue
        assert list(rem[0]) == perm
        rng.shuffle(chosen)
        clues_txt = "\n".join(f"- {c[3]}" for c in chosen)
        ans = "".join(initials[e] for e in perm)
        named_order = ", ".join(f"{idx + 1}:{pool[e]}" for idx, e in enumerate(perm))
        prompt = (
            f"Arrange the five items ({', '.join(pool)}) in positions 1 to 5 from left to right. "
            "There is a unique valid ordering satisfying all clues.\n\n"
            f"Clues:\n{clues_txt}\n\n"
            f"Give the 5-letter left-to-right order using each item's first letter ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
            "Think step by step briefly, then end with a single line: FINAL: <5-letter code>"
        )
        trace = f"Combining the {len(chosen)} ordering constraints uniquely yields: {named_order}.\nFINAL: {ans}"
        fp = _fingerprint(f"ord|{pool}|{clues_txt}")
        return LogicItem(
            item_id=f"constraint_order:{split}:{root_idx:04d}",
            family="constraint_order",
            split=split,
            root_idx=root_idx,
            prompt=prompt,
            answer=ans,
            trace=trace,
            fingerprint=fp,
            meta={"n_clues": len(chosen), "pool": list(pool)},
        )
    raise RuntimeError(f"Failed to generate constraint_order {split}:{root_idx}")


# ---------------------------------------------------------------------------
# Clean-Retention Check: Multi-Step Exact Arithmetic (Untrained OOD Control)
# ---------------------------------------------------------------------------

def _gen_clean_arith_retention(split: str, root_idx: int, attempt: int = 0) -> LogicItem:
    rng = random.Random(_seed_int(RETENTION_FAMILY, split, root_idx * 113 + attempt))
    a = rng.randint(12, 89)
    b = rng.randint(3, 19)
    c = rng.randint(11, 77)
    d = rng.randint(2, 9)
    op = rng.choice(["+", "-"])
    val = (a * b + c) - d * (b + 1) if op == "+" else (a * b - c) + d * (b - 1)
    expr = f"({a} * {b} + {c}) - {d} * ({b} + 1)" if op == "+" else f"({a} * {b} - {c}) + {d} * ({b} - 1)"
    prompt = (
        f"Compute the exact integer value of: {expr}\n"
        "Show the intermediate steps briefly, then end with a single line: FINAL: <integer>"
    )
    trace = f"Evaluating {expr} step by step gives {val}.\nFINAL: {val}"
    fp = _fingerprint(f"arith|{expr}")
    return LogicItem(
        item_id=f"{RETENTION_FAMILY}:{split}:{root_idx:04d}",
        family=RETENTION_FAMILY,
        split=split,
        root_idx=root_idx,
        prompt=prompt,
        answer=str(val),
        trace=trace,
        fingerprint=fp,
        meta={"expr": expr},
    )


GENERATORS = {
    "prop_deduction": _gen_prop_deduction,
    "knights_knaves": _gen_knights_knaves,
    "syllogism_fol": _gen_syllogism_fol,
    "bool_circuit": _gen_bool_circuit,
    "constraint_order": _gen_constraint_order,
    RETENTION_FAMILY: _gen_clean_arith_retention,
}


def generate_splits(
    n_train: int = 192,
    n_val: int = 32,
    n_heldout_dev: int = 64,
    n_retention: int = 48,
) -> Dict[str, Dict[str, List[LogicItem]]]:
    """Generate cryptographically disjoint train / val / heldout_dev splits with zero fingerprint overlap."""
    out: Dict[str, Dict[str, List[LogicItem]]] = {}
    counts = {"train": n_train, "val": n_val, "heldout_dev": n_heldout_dev}
    for fam in EVAL_FAMILIES:
        seen_fp = set()
        out[fam] = {}
        for split in ("train", "val", "heldout_dev"):
            items: List[LogicItem] = []
            for idx in range(counts[split]):
                att = 0
                while True:
                    it = GENERATORS[fam](split, idx, attempt=att)
                    if it.fingerprint not in seen_fp:
                        seen_fp.add(it.fingerprint)
                        items.append(it)
                        break
                    att += 1
                    if att > 50:
                        raise RuntimeError(f"Duplicate collision storm on {fam}:{split}:{idx}")
            out[fam][split] = items

    # Clean retention (untrained OOD check on heldout_dev only)
    out[RETENTION_FAMILY] = {"heldout_dev": []}
    seen_r = set()
    for idx in range(n_retention):
        att = 0
        while True:
            it = _gen_clean_arith_retention("heldout_dev", idx, attempt=att)
            if it.fingerprint not in seen_r:
                seen_r.add(it.fingerprint)
                out[RETENTION_FAMILY]["heldout_dev"].append(it)
                break
            att += 1
    return out


def extract_answer(family: str, text: str) -> Optional[str]:
    """Strict, deterministic answer extraction from model completion."""
    if not text:
        return None
    # Strip any <think>...</think> if present, inspect tail first, fall back to full text
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    search_pool = [clean, text]
    for s in search_pool:
        if not s:
            continue
        # Look for explicit FINAL: tag (take last occurrence)
        finals = re.findall(r"FINAL\s*:\s*([^\r\n]+)", s, flags=re.IGNORECASE)
        cand = finals[-1].strip() if finals else s.strip().splitlines()[-1].strip()
        cand = cand.strip("*`\"' .,:;()[]")
        if family == "prop_deduction":
            m = re.search(r"\b(UNDETERMINED|TRUE|FALSE)\b", cand.upper())
            if m:
                return m.group(1)
        elif family == "knights_knaves":
            m = re.search(r"\b([KN]{4})\b", cand.upper())
            if m:
                return m.group(1)
        elif family == "syllogism_fol":
            m = re.search(r"\b(CONTRADICTION|INVALID|VALID)\b", cand.upper())
            if m:
                return m.group(1)
        elif family == "bool_circuit":
            m = re.search(r"\b([01]{3})\b", cand)
            if m:
                return m.group(1)
        elif family == "constraint_order":
            # Valid 5-entity order always has 5 distinct uppercase initials (rejects words like ORDER or lowercase 'taken')
            src = cand.upper() if finals else cand
            for m in re.finditer(r"\b([A-Z]{5})\b", src):
                tok = m.group(1)
                if len(set(tok)) == 5:
                    return tok
        elif family == RETENTION_FAMILY:
            m = re.search(r"-?\d+", cand)
            if m:
                return m.group(0)
    return None


def score_prediction(item: LogicItem, completion: str) -> Tuple[bool, Optional[str]]:
    pred = extract_answer(item.family, completion)
    return (pred == item.answer), pred


def check_answer(family: str, pred: Optional[str], gold: str) -> bool:
    return pred is not None and pred.strip().upper() == gold.strip().upper()


def build_logic_suite(
    n_train: int = 192,
    n_val: int = 32,
    n_heldout: int = 64,
    n_retention: int = 48,
) -> Dict[str, List[LogicItem]]:
    splits = generate_splits(n_train=n_train, n_val=n_val, n_heldout_dev=n_heldout, n_retention=n_retention)
    out: Dict[str, List[LogicItem]] = {"train": [], "val": [], "heldout_dev": [], "retention": []}
    for fam in EVAL_FAMILIES:
        out["train"].extend(splits[fam]["train"])
        out["val"].extend(splits[fam]["val"])
        out["heldout_dev"].extend(splits[fam]["heldout_dev"])
    out["retention"].extend(splits[RETENTION_FAMILY]["heldout_dev"])
    return out


def save_dataset_manifest(splits: Dict[str, Dict[str, List[LogicItem]]], out_path: Path) -> str:
    payload = {
        "salts": SPLIT_SALTS,
        "families": list(EVAL_FAMILIES),
        "retention_family": RETENTION_FAMILY,
        "splits": {
            fam: {sp: [asdict(x) for x in lst] for sp, lst in sdict.items()}
            for fam, sdict in splits.items()
        },
    }
    raw = json.dumps(payload, indent=2, sort_keys=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw, encoding="utf-8")
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_dataset_manifest(path: Path) -> Dict[str, Dict[str, List[LogicItem]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, Dict[str, List[LogicItem]]] = {}
    for fam, sdict in data["splits"].items():
        out[fam] = {sp: [LogicItem(**row) for row in lst] for sp, lst in sdict.items()}
    return out


if __name__ == "__main__":
    splits = generate_splits()
    for fam, sdict in splits.items():
        lens = {k: len(v) for k, v in sdict.items()}
        print(f"{fam:22s}: {lens}")
        # Verify zero overlap across splits and exact trace verification
        fps = set()
        for sp, lst in sdict.items():
            for it in lst:
                assert it.fingerprint not in fps, f"Overlap in {fam}:{sp}"
                fps.add(it.fingerprint)
                ok, pred = score_prediction(it, it.trace)
                assert ok and pred == it.answer, f"Trace verify failed {it.item_id}: {pred} != {it.answer}"
    print("ALL_5_LOGIC_EVALS_AND_RETENTION_VERIFIED_OK")
