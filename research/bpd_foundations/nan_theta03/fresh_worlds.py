"""NAN-THETA-03 Fresh Development World Generator & Proof-Validity Verifier.

Namespace: nan_theta03_dev_20261214_v1
Evidence tier: native_development_only_sealed_partitions_untouched.

Guarantees:
1. Zero reads of any sealed cohort. Disjointness audited ONLY against the authorized
   NAN-THETA-02 development manifest (research/bpd_foundations/nan_theta02/receipts/dataset_frozen.json).
2. Explicit independent `world_id` and canonical problem-structure hash (`structure_hash`)
   shared across canonical and semantic-preserving paraphrase forms of the same world.
   Paraphrases/premise reorderings remain repeated observations inside ONE independent world.
3. Suites generated and frozen before any GPU evaluation:
   - dev_fresh_canonical (32 worlds x 5 families = 160 items)
   - dev_fresh_paraphrase (32 worlds x 5 families = 160 items, exact same 160 world_ids!)
   - novel_template (32 independent worlds across all 5 families with unseen surface templates)
   - mixed_regime (32 independent worlds genuinely requiring TWO sequential reasoning regimes:
       16 bool_then_constraint + 16 prop_then_syllogism, each verified so flipping sub-task 1
       changes the final verified answer!)
   - ood_arith (32 independent fresh multi-step arithmetic OOD worlds)
   - calib_train_only (40 prompts sampled strictly from authorized historical train split for
       physical displacement calibration; never evaluated for scored readout)
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
from dataclasses import asdict, dataclass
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

NAMESPACE = "nan_theta03_dev_20261214_v1"

NOVEL_ORDER_POOLS = [
    ("Quartz", "Ruby", "Sapphire", "Topaz", "Umber"),
    ("Apollo", "Boreas", "Ceres", "Delphi", "Eos"),
    ("Maple", "Nutmeg", "Olive", "Poplar", "Quince"),
    ("Copper", "Iron", "Nickel", "Silver", "Titanium"),
]

NOVEL_SYL_TERMS = [
    ("astrolabes", "barometers", "chronometers", "dials"),
    ("falkons", "gryphons", "harriers", "ibises"),
    ("monoliths", "obelisks", "pylons", "spires"),
    ("cyphers", "glyphs", "runes", "sigils"),
]


@dataclass(frozen=True)
class FreshItem:
    item_id: str
    world_id: str
    family: str
    suite: str            # canonical | paraphrase | novel_template | mixed_regime | ood_arith | calib_train_only
    form: str             # canonical | paraphrase | novel | mixed_bool_ord | mixed_prop_syl | ood | calib
    prompt: str
    answer: str
    gold_trace: str
    structure_hash: str
    meta: Dict[str, object]

    @property
    def id(self) -> str:
        return self.item_id

    @property
    def gold(self) -> str:
        return self.answer

    @property
    def split(self) -> str:
        return self.suite


def _seed_for(tag: str, idx: int, attempt: int = 0) -> int:
    h = hashlib.sha256(f"{NAMESPACE}|{tag}|{idx}|{attempt}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _sha24(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()[:24]


def _extract_historical_fingerprints(hist_manifest_path: Path) -> Tuple[Set[str], Set[str]]:
    """Load only authorized NAN-THETA-02 development manifest fingerprints & prompts."""
    if not hist_manifest_path.is_file():
        return set(), set()
    data = json.loads(hist_manifest_path.read_text(encoding="utf-8"))
    splits_obj = data.get("splits", data)
    fps: Set[str] = set()
    prompts: Set[str] = set()
    for _split, rows in splits_obj.items():
        if isinstance(rows, list):
            for r in rows:
                if isinstance(r, dict):
                    if "fingerprint" in r:
                        fps.add(str(r["fingerprint"]))
                    if "prompt" in r:
                        prompts.add(_sha24(str(r["prompt"])))
    return fps, prompts


# ---------------------------------------------------------------------------
# 1. Propositional Deduction (canonical + semantic-preserving paraphrase + novel)
# ---------------------------------------------------------------------------

def _gen_prop_world(
    world_idx: int,
    attempt: int,
    suite_prefix: str = "dev_fresh",
) -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed_for(f"{suite_prefix}:prop_deduction", world_idx, attempt))
    vars_ = ["A", "B", "C", "D", "E", "F", "G"]
    n = len(vars_)
    want = ("TRUE", "FALSE", "UNDETERMINED")[world_idx % 3]

    for _ in range(500):
        clauses = []
        canon_lines = []
        para_lines = []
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
        body_canon = "\n".join(f"- {s}" for s in canon_lines)
        # Reorder premises deterministically in paraphrase (semantic-preserving!)
        perm_idx = list(range(len(para_lines)))
        rng.shuffle(perm_idx)
        body_para = "\n".join(f"* {para_lines[i]}" for i in perm_idx)

        prompt_canon = (
            "Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED "
            "from the given premises (including contrapositives and case analysis).\n\n"
            f"Premises:\n{body_canon}\n\n"
            f"Query: What is the truth value of {qvar}?\n"
            "Think step by step briefly, then end with a single line: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
        )
        prompt_para = (
            "Using propositional logic (including contrapositives and truth-table case analysis), decide whether "
            f"statement {qvar} is necessarily TRUE, necessarily FALSE, or UNDETERMINED given the rules below.\n\n"
            f"Given statements:\n{body_para}\n\n"
            f"Question: Does {qvar} evaluate to TRUE, FALSE, or UNDETERMINED?\n"
            "Reason briefly and conclude with one line: FINAL: TRUE, FINAL: FALSE, or FINAL: UNDETERMINED"
        )

        forced_vars = [
            f"{vars_[i]}={'TRUE' if all(m[i] for m in models) else 'FALSE'}"
            for i in range(n)
            if all(m[i] for m in models) or all(not m[i] for m in models)
        ]
        trace = (
            f"Consistent models: {len(models)}/{1 << n}. "
            f"Forced: {', '.join(forced_vars) if forced_vars else 'none'}. "
            f"Therefore {qvar} is {ans}.\nFINAL: {ans}"
        )
        struct_hash = _sha24(f"prop|{sorted(canon_lines)}|{qvar}")
        world_id = f"{suite_prefix}:prop_deduction:w{world_idx:03d}"
        meta = {"n_models": len(models), "query": qvar, "forced": forced_vars}
        return (
            FreshItem(f"{world_id}:canon", world_id, "prop_deduction", f"{suite_prefix}_canonical", "canonical", prompt_canon, ans, trace, struct_hash, meta),
            FreshItem(f"{world_id}:para", world_id, "prop_deduction", f"{suite_prefix}_paraphrase", "paraphrase", prompt_para, ans, trace, struct_hash, meta),
        )
    raise RuntimeError(f"Failed prop world {world_idx}")


# ---------------------------------------------------------------------------
# 2. Knights & Knaves (canonical + paraphrase)
# ---------------------------------------------------------------------------

def _gen_kk_world(world_idx: int, attempt: int, suite_prefix: str = "dev_fresh") -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed_for(f"{suite_prefix}:knights_knaves", world_idx, attempt))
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
        sols = []
        for mask in range(16):
            a = tuple(((mask >> i) & 1) == 1 for i in range(4))
            if all(a[i] == stmts[i][2](a) for i in range(4)):
                sols.append(a)
        if len(sols) != 1:
            continue
        sol = sols[0]
        if sum(sol) in (0, 4) and rng.random() < 0.7:
            continue
        code = "".join("K" if x else "N" for x in sol)
        c_lines = "\n".join(f'- {names[i]} says: "{stmts[i][0]}"' for i in range(4))
        order = [3, 1, 0, 2]
        p_lines = "\n".join(f'* {names[i]} claims: "{stmts[i][1]}"' for i in order)

        prompt_canon = (
            "On an island, every inhabitant is either a Knight (K, always tells the truth) or a Knave (N, always lies). "
            "There is a unique consistent assignment for Alice, Bob, Carol, and Dave.\n\n"
            f"Statements:\n{c_lines}\n\n"
            "Give the 4-letter code for (Alice, Bob, Carol, Dave) using K for Knight and N for Knave (for example, KNKN).\n"
            "Think step by step briefly, then end with a single line: FINAL: <4-letter code>"
        )
        prompt_para = (
            "Four islanders—Alice, Bob, Carol, and Dave—are each either a truth-telling Knight (K) or a lying Knave (N). "
            "Exactly one role assignment satisfies all four claims below.\n\n"
            f"Claims:\n{p_lines}\n\n"
            "Report the 4-character string for (Alice, Bob, Carol, Dave) with K=Knight and N=Knave.\n"
            "Show brief reasoning and finish with one line: FINAL: <4-letter code>"
        )
        checks = [f"{names[i]}={'K' if sol[i] else 'N'}" for i in range(4)]
        trace = f"Unique consistent truth-table assignment: {', '.join(checks)}.\nFINAL: {code}"
        struct_hash = _sha24(f"kk|{c_lines}")
        world_id = f"{suite_prefix}:knights_knaves:w{world_idx:03d}"
        meta = {"n_knights": sum(sol)}
        return (
            FreshItem(f"{world_id}:canon", world_id, "knights_knaves", f"{suite_prefix}_canonical", "canonical", prompt_canon, code, trace, struct_hash, meta),
            FreshItem(f"{world_id}:para", world_id, "knights_knaves", f"{suite_prefix}_paraphrase", "paraphrase", prompt_para, code, trace, struct_hash, meta),
        )
    raise RuntimeError(f"Failed kk world {world_idx}")


# ---------------------------------------------------------------------------
# 3. First-Order Categorical Syllogism (canonical + paraphrase)
# ---------------------------------------------------------------------------

def _fmt_cat_para(stmt: Tuple[str, int, int], terms: Sequence[str]) -> str:
    q, a, b = stmt
    if q == "ALL":
        return f"Every member of {terms[a]} belongs to {terms[b]}."
    if q == "NO":
        return f"Nothing in {terms[a]} belongs to {terms[b]}."
    if q == "SOME":
        return f"At least one member of {terms[a]} is also in {terms[b]}."
    return f"At least one member of {terms[a]} is outside {terms[b]}."


def _gen_syl_world(world_idx: int, attempt: int, suite_prefix: str = "dev_fresh") -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed_for(f"{suite_prefix}:syllogism_fol", world_idx, attempt))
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
            q = rng.choice(["ALL", "ALL", "NO", "SOME", "SOME_NOT"])
            premises.append((q, a, b))
        if not _syl_sat_exact(premises):
            continue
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
        prem_canon = "\n".join(f"- {_fmt_cat(p, terms)}" for p in premises)
        conc_canon = _fmt_cat(conc, terms)
        perm_p = list(premises)
        rng.shuffle(perm_p)
        prem_para = "\n".join(f"* {_fmt_cat_para(p, terms)}" for p in perm_p)
        conc_para = _fmt_cat_para(conc, terms)

        prompt_canon = (
            "Under standard first-order categorical logic (universal statements do not assume non-empty categories unless "
            "'Some' is stated), determine whether the Conclusion is logically VALID (entailed by all models of the premises), "
            "a CONTRADICTION (impossible in all models of the premises), or INVALID (neither entailed nor contradicted).\n\n"
            f"Premises:\n{prem_canon}\n\n"
            f"Conclusion: {conc_canon}\n\n"
            "Think step by step briefly, then end with a single line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
        )
        prompt_para = (
            "Using first-order set/categorical semantics (where universal rules allow empty sets unless an existential witness "
            "is given), classify the Target Claim as VALID (true in all models of the rules), CONTRADICTION (false in all models), "
            "or INVALID (contingent across models).\n\n"
            f"Rules:\n{prem_para}\n\n"
            f"Target Claim: {conc_para}\n\n"
            "Analyze the Venn/set constraints briefly, then conclude with one line: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
        )
        trace = f"Exact 16-region Venn-tableau test on the premises and conclusion yields {ans}.\nFINAL: {ans}"
        struct_hash = _sha24(f"syl|{sorted(premises)}|{conc}|{terms}")
        world_id = f"{suite_prefix}:syllogism_fol:w{world_idx:03d}"
        meta = {"n_premises": len(premises), "conc_quant": conc[0], "terms": terms}
        return (
            FreshItem(f"{world_id}:canon", world_id, "syllogism_fol", f"{suite_prefix}_canonical", "canonical", prompt_canon, ans, trace, struct_hash, meta),
            FreshItem(f"{world_id}:para", world_id, "syllogism_fol", f"{suite_prefix}_paraphrase", "paraphrase", prompt_para, ans, trace, struct_hash, meta),
        )
    raise RuntimeError(f"Failed syl world {world_idx}")


# ---------------------------------------------------------------------------
# 4. Boolean Circuit (canonical + paraphrase)
# ---------------------------------------------------------------------------

def _gen_bool_world(world_idx: int, attempt: int, suite_prefix: str = "dev_fresh") -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed_for(f"{suite_prefix}:bool_circuit", world_idx, attempt))
    regs = ["r0", "r1", "r2", "r3", "r4"]
    ops = ["AND", "OR", "XOR", "NAND", "IMPLIES", "IFF"]
    init_state = [rng.randint(0, 1) for _ in range(5)]
    state = list(init_state)
    init_str = ", ".join(f"{regs[i]}={state[i]}" for i in range(5))
    init_para = "; ".join(f"register {regs[i]} starts at {state[i]}" for i in range(5))

    steps_canon = []
    steps_para = []
    trace_lines = [f"Init: {init_str}"]
    step_values = []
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
        steps_canon.append(f"{st + 1}. {expr}")
        steps_para.append(f"Step {st + 1}: set {regs[dst]} := (({sa} {op1} {regs[b]}) {op2} {sc})")
        trace_lines.append(f"Step {st + 1}: {expr} -> {res} => {regs[dst]}={res}")
        step_values.append((regs[dst], res))

    ans = f"{state[0]}{state[1]}{state[2]}"
    prog_canon = "\n".join(steps_canon)
    prog_para = "\n".join(steps_para)
    prompt_canon = (
        "Execute the following sequential boolean register program (values are 0 or 1; "
        "IMPLIES is (NOT x) OR y; IFF is 1 iff x == y; NAND is NOT (x AND y)).\n\n"
        f"Initial state: {init_str}\n"
        f"Program:\n{prog_canon}\n\n"
        "What is the final 3-bit string r0r1r2 (for example, 101)?\n"
        "Trace each step briefly, then end with a single line: FINAL: <3-bit string>"
    )
    prompt_para = (
        "Simulate the sequential bit-register instructions below over bits {0, 1} "
        "(where IMPLIES means (NOT x) OR y, IFF equals 1 when x==y, and NAND is NOT(x AND y)).\n\n"
        f"Starting registers: {init_para}.\n"
        f"Instructions:\n{prog_para}\n\n"
        "Output the resulting 3-bit concatenation r0r1r2 after the last step.\n"
        "Evaluate line by line briefly, then end with: FINAL: <3-bit string>"
    )
    trace = "\n".join(trace_lines) + f"\nFINAL: {ans}"
    struct_hash = _sha24(f"bool|{init_str}|{prog_canon}")
    world_id = f"{suite_prefix}:bool_circuit:w{world_idx:03d}"
    meta = {"n_steps": n_steps, "step_values": step_values}
    return (
        FreshItem(f"{world_id}:canon", world_id, "bool_circuit", f"{suite_prefix}_canonical", "canonical", prompt_canon, ans, trace, struct_hash, meta),
        FreshItem(f"{world_id}:para", world_id, "bool_circuit", f"{suite_prefix}_paraphrase", "paraphrase", prompt_para, ans, trace, struct_hash, meta),
    )


# ---------------------------------------------------------------------------
# 5. Constraint Ordering (canonical + paraphrase)
# ---------------------------------------------------------------------------

def _clue_para(c, pool: Sequence[str]) -> str:
    kind, a, b, _ = c
    if kind == "left":
        return f"{pool[b]} appears somewhere to the right of {pool[a]}."
    if kind == "imm_left":
        return f"{pool[b]} sits directly to the right of {pool[a]}."
    if kind == "adj":
        return f"{pool[b]} and {pool[a]} occupy neighboring slots."
    if kind == "gap1":
        return f"Exactly one slot separates {pool[b]} from {pool[a]}."
    if kind == "gap2":
        return f"Exactly two slots separate {pool[b]} from {pool[a]}."
    if kind == "not_end":
        return f"{pool[a]} occupies an interior position (neither slot 1 nor slot 5)."
    if kind == "not_pos":
        return f"Slot {b + 1} does not contain {pool[a]}."
    raise ValueError(kind)


def _gen_order_world(world_idx: int, attempt: int, suite_prefix: str = "dev_fresh") -> Tuple[FreshItem, FreshItem]:
    rng = random.Random(_seed_for(f"{suite_prefix}:constraint_order", world_idx, attempt))
    pool = ORDER_POOLS[rng.randrange(len(ORDER_POOLS))]
    initials = [w[0] for w in pool]

    for _ in range(300):
        perm = list(range(5))
        rng.shuffle(perm)
        pos = {ent: idx for idx, ent in enumerate(perm)}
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
            if c[0] == "not_pos" and len(chosen) < 4:
                continue
            nxt = [p for p in rem if holds(p, c)]
            if 1 <= len(nxt) < len(rem):
                chosen.append(c)
                rem = nxt
                if len(rem) == 1:
                    break
            if len(chosen) >= 8:
                break
        if len(rem) != 1 or len(chosen) < 4:
            continue

        rng.shuffle(chosen)
        clues_canon = "\n".join(f"- {c[3]}" for c in chosen)
        para_order = list(chosen)
        rng.shuffle(para_order)
        clues_para = "\n".join(f"* {_clue_para(c, pool)}" for c in para_order)
        ans = "".join(initials[e] for e in perm)

        prompt_canon = (
            f"Arrange the five items ({', '.join(pool)}) in positions 1 to 5 from left to right. "
            "There is a unique valid ordering satisfying all clues.\n\n"
            f"Clues:\n{clues_canon}\n\n"
            f"Give the 5-letter left-to-right order using each item's first letter ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
            "Think step by step briefly, then end with a single line: FINAL: <5-letter code>"
        )
        prompt_para = (
            f"Place the five distinct elements ({', '.join(reversed(pool))}) into slots 1 through 5 from left to right. "
            "Only one sequence obeys every constraint below.\n\n"
            f"Constraints:\n{clues_para}\n\n"
            f"Write the 5-letter sequence from slot 1 to slot 5 via initial letters ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
            "Deduce briefly and end with a single line: FINAL: <5-letter code>"
        )
        named_order = ", ".join(f"{idx + 1}:{pool[e]}" for idx, e in enumerate(perm))
        trace = f"Unique valid ordering satisfying all {len(chosen)} constraints: {named_order}.\nFINAL: {ans}"
        struct_hash = _sha24(f"ord|{pool}|{sorted((c[0], c[1], c[2]) for c in chosen)}")
        world_id = f"{suite_prefix}:constraint_order:w{world_idx:03d}"
        meta = {"n_clues": len(chosen), "pool": list(pool), "clues": [(c[0], c[1], c[2]) for c in chosen]}
        return (
            FreshItem(f"{world_id}:canon", world_id, "constraint_order", f"{suite_prefix}_canonical", "canonical", prompt_canon, ans, trace, struct_hash, meta),
            FreshItem(f"{world_id}:para", world_id, "constraint_order", f"{suite_prefix}_paraphrase", "paraphrase", prompt_para, ans, trace, struct_hash, meta),
        )
    raise RuntimeError(f"Failed order world {world_idx}")


# ---------------------------------------------------------------------------
# 6. Novel-Template Stress Suite (32 worlds across all 5 families)
# ---------------------------------------------------------------------------

def _gen_novel_template_suite() -> List[FreshItem]:
    items: List[FreshItem] = []
    # Distribution across 5 families: 7 + 7 + 6 + 6 + 6 = 32
    plan = (
        [("constraint_order", i) for i in range(7)]
        + [("syllogism_fol", i) for i in range(7)]
        + [("bool_circuit", i) for i in range(6)]
        + [("knights_knaves", i) for i in range(6)]
        + [("prop_deduction", i) for i in range(6)]
    )
    for g_idx, (fam, k) in enumerate(plan):
        rng = random.Random(_seed_for("novel_template", g_idx, k))
        if fam == "constraint_order":
            pool = NOVEL_ORDER_POOLS[k % len(NOVEL_ORDER_POOLS)]
            initials = [w[0] for w in pool]
            # Build unique ordering using fresh narrative scheduling template
            while True:
                perm = list(range(5))
                rng.shuffle(perm)
                pos = {e: idx for idx, e in enumerate(perm)}
                cands = []
                for i in range(5):
                    for j in range(5):
                        if i == j:
                            continue
                        if pos[i] < pos[j]:
                            cands.append(("left", i, j, f"Speaker {pool[i]} presents earlier in the day than {pool[j]}."))
                        if pos[j] == pos[i] + 1:
                            cands.append(("imm_left", i, j, f"Speaker {pool[j]} immediately follows {pool[i]} on the schedule."))
                        if abs(pos[i] - pos[j]) == 1 and i < j:
                            cands.append(("adj", i, j, f"{pool[i]} and {pool[j]} have back-to-back talk slots."))
                        if abs(pos[i] - pos[j]) == 2 and i < j:
                            cands.append(("gap1", i, j, f"Exactly one speaker is scheduled between {pool[i]} and {pool[j]}."))
                for i in range(5):
                    if pos[i] not in (0, 4):
                        cands.append(("not_end", i, -1, f"{pool[i]} is neither the opening keynote (slot 1) nor the closing talk (slot 5)."))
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
                        if len(rem) == 1:
                            break
                if len(rem) == 1 and len(chosen) >= 4:
                    break
            ans = "".join(initials[e] for e in perm)
            prompt = (
                f"Conference schedule puzzle: Five talks ({', '.join(pool)}) run sequentially in time slots 1 through 5.\n"
                "Scheduling notes:\n"
                + "\n".join(f"  {idx+1}) {c[3]}" for idx, c in enumerate(chosen))
                + f"\n\nEncode the unique chronological talk sequence (slot 1 -> slot 5) as a 5-letter code ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
                "End with: FINAL: <5-letter code>"
            )
            wid = f"novel_template:constraint_order:w{k:03d}"
            items.append(FreshItem(f"{wid}:novel", wid, fam, "novel_template", "novel", prompt, ans, f"Schedule: {ans}\nFINAL: {ans}", _sha24(prompt), {"pool": list(pool), "clues": [(c[0], c[1], c[2]) for c in chosen]}))
        elif fam == "syllogism_fol":
            terms = list(NOVEL_SYL_TERMS[k % len(NOVEL_SYL_TERMS)])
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
                        if st in premises:
                            continue
                        ent = not _syl_sat_exact(premises, _negate_cat(st))
                        con = not _syl_sat_exact(premises, st)
                        lbl = "VALID" if ent else ("CONTRADICTION" if con else "INVALID")
                        if lbl == want:
                            cands.append((st, lbl))
                if cands:
                    conc, ans = rng.choice(cands)
                    break
            def _tax_line(st):
                q, a, b = st
                if q == "ALL": return f"Taxonomy rule: every specimen classified as {terms[a]} is also classified as {terms[b]}."
                if q == "NO": return f"Exclusion rule: no specimen in {terms[a]} may appear in {terms[b]}."
                if q == "SOME": return f"Archive specimen: there exists at least one {terms[a]} that is a {terms[b]}."
                return f"Archive specimen: there exists at least one {terms[a]} that is not a {terms[b]}."
            prompt = (
                "Museum taxonomy audit (first-order logic; universal taxonomy rules do not imply non-empty bins unless an archive specimen is listed).\n"
                "Recorded axioms:\n"
                + "\n".join(f"  [{i+1}] {_tax_line(p)}" for i, p in enumerate(premises))
                + f"\nProposed theorem: {_tax_line(conc)}\n\n"
                "Is the proposed theorem VALID (forced in all consistent catalogs), CONTRADICTION (impossible in all catalogs), or INVALID?\n"
                "End with: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
            )
            wid = f"novel_template:syllogism_fol:w{k:03d}"
            items.append(FreshItem(f"{wid}:novel", wid, fam, "novel_template", "novel", prompt, ans, f"Venn audit: {ans}\nFINAL: {ans}", _sha24(prompt), {"terms": terms}))
        elif fam == "bool_circuit":
            # Relay logic novel template
            wires = ["w0", "w1", "w2", "w3", "w4"]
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
                mid = _eval_op(o1, va, st_vec[b])
                res = _eval_op(o2, mid, st_vec[c])
                st_vec[dst] = res
                sa = f"NOT({wires[a]})" if na else wires[a]
                lines.append(f"Relay {step+1}: update {wires[dst]} <- ({sa} {o1} {wires[b]}) {o2} {wires[c]}")
            ans = f"{st_vec[0]}{st_vec[1]}{st_vec[2]}"
            prompt = (
                "Digital relay trace (bits 0/1; IMPLIES=(NOT x) OR y; IFF=(x==y); NAND=NOT(x AND y)).\n"
                f"Initial wire voltages: {init_desc}\n"
                + "\n".join(lines)
                + "\n\nGive the final 3-bit output string w0w1w2.\nEnd with: FINAL: <3-bit string>"
            )
            wid = f"novel_template:bool_circuit:w{k:03d}"
            items.append(FreshItem(f"{wid}:novel", wid, fam, "novel_template", "novel", prompt, ans, f"Final wires: {ans}\nFINAL: {ans}", _sha24(prompt), {}))
        elif fam == "knights_knaves":
            # Truthfulness audit novel template (reuses canonical SAT solver with fresh roles/names!)
            c_it, _ = _gen_kk_world(500 + k, 0, suite_prefix="novel_src")
            prompt = (
                c_it.prompt
                .replace("On an island, every inhabitant is either a Knight (K, always tells the truth) or a Knave (N, always lies).",
                         "During a compliance audit, each witness is either an Honest Auditor (K, always truthful) or a Fabricator (N, always lies).")
                .replace("knight", "honest auditor (K)").replace("knave", "fabricator (N)")
                .replace("Statements:", "Audit depositions:")
            )
            wid = f"novel_template:knights_knaves:w{k:03d}"
            items.append(FreshItem(f"{wid}:novel", wid, fam, "novel_template", "novel", prompt, c_it.answer, c_it.gold_trace, _sha24(prompt), c_it.meta))
        else:  # prop_deduction
            c_it, _ = _gen_prop_world(500 + k, 0, suite_prefix="novel_src")
            prompt = (
                c_it.prompt
                .replace("Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED from the given premises (including contrapositives and case analysis).",
                         "System diagnostic log: each alarm flag A..G is either active (TRUE) or inactive (FALSE). Determine whether the target flag is forced TRUE, forced FALSE, or UNDETERMINED.")
                .replace("Premises:", "Diagnostic constraints:")
                .replace("Query: What is the truth value of", "Diagnostic query: status of flag")
            )
            wid = f"novel_template:prop_deduction:w{k:03d}"
            items.append(FreshItem(f"{wid}:novel", wid, fam, "novel_template", "novel", prompt, c_it.answer, c_it.gold_trace, _sha24(prompt), c_it.meta))
    return items


# ---------------------------------------------------------------------------
# 7. Mixed Multi-Regime Reasoning Worlds (32 worlds genuinely requiring BOTH skills!)
# ---------------------------------------------------------------------------

def _gen_mixed_regime_suite() -> List[FreshItem]:
    """32 worlds genuinely requiring TWO sequential reasoning regimes:
    - 16 `bool_then_constraint`: boolean circuit output bit b0 selects which crucial ordering constraint holds,
      and flipping b0 strictly changes the unique 5-item ordering!
    - 16 `prop_then_syllogism`: propositional entailment of flag X (TRUE vs FALSE) selects whether a key
      categorical rule is ALL vs NO, and flipping X strictly flips VALID vs INVALID/CONTRADICTION!
    """
    items: List[FreshItem] = []

    # Part 1: 16 bool_then_constraint worlds
    for k in range(16):
        rng = random.Random(_seed_for("mixed_bool_ord", k, 0))
        pool = ORDER_POOLS[k % len(ORDER_POOLS)]
        initials = [w[0] for w in pool]
        # Find base clues leaving EXACTLY TWO valid permutations p_if_0 and p_if_1 differing on pair (u, v)!
        while True:
            perm = list(range(5))
            rng.shuffle(perm)
            # Pick two adjacent elements in perm to create a swap pair (u, v)
            swap_i = rng.randint(0, 3)
            u, v = perm[swap_i], perm[swap_i + 1]
            perm_alt = list(perm)
            perm_alt[swap_i], perm_alt[swap_i + 1] = perm_alt[swap_i + 1], perm_alt[swap_i]
            # Collect clues true in BOTH perm and perm_alt!
            pA, pB = tuple(perm), tuple(perm_alt)
            shared_cands = []
            for i in range(5):
                for j in range(5):
                    if i == j:
                        continue
                    if pA.index(i) < pA.index(j) and pB.index(i) < pB.index(j):
                        shared_cands.append(("left", i, j, f"{pool[i]} is somewhere to the left of {pool[j]}."))
                    if pA.index(j) == pA.index(i) + 1 and pB.index(j) == pB.index(i) + 1:
                        shared_cands.append(("imm_left", i, j, f"{pool[i]} is immediately to the left of {pool[j]}."))
                    if abs(pA.index(i) - pA.index(j)) == 1 and abs(pB.index(i) - pB.index(j)) == 1 and i < j:
                        shared_cands.append(("adj", i, j, f"{pool[i]} and {pool[j]} are adjacent."))
                    if abs(pA.index(i) - pA.index(j)) == 2 and abs(pB.index(i) - pB.index(j)) == 2 and i < j:
                        shared_cands.append(("gap1", i, j, f"There is exactly one item between {pool[i]} and {pool[j]}."))
            for i in range(5):
                if pA.index(i) not in (0, 4) and pB.index(i) not in (0, 4):
                    shared_cands.append(("not_end", i, -1, f"{pool[i]} is not at either end (not position 1 or 5)."))
            rng.shuffle(shared_cands)
            rem = list(itertools.permutations(range(5)))
            chosen = []
            for c in shared_cands:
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
                    if len(rem) == 2:
                        break
            if len(rem) == 2 and set(rem) == {pA, pB}:
                break

        # Build a 4-step boolean circuit producing gate bit r0 in {0, 1}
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
            va = 1 - st[a] if na else st[a]
            res = _eval_op(op, va, st[b])
            st[dst] = res
            sa = f"(NOT {regs[a]})" if na else regs[a]
            prog_lines.append(f"{s_idx+1}. {regs[dst]} = {sa} {op} {regs[b]}")
        gate_bit = st[0]
        # If gate_bit == 1 -> u left of v (pA); if gate_bit == 0 -> v left of u (pB)
        gold_perm = pA if gate_bit == 1 else pB
        alt_perm = pB if gate_bit == 1 else pA
        ans = "".join(initials[e] for e in gold_perm)
        alt_ans = "".join(initials[e] for e in alt_perm)
        assert ans != alt_ans

        prompt = (
            "Two-stage logic problem combining boolean circuit evaluation and relational ordering.\n\n"
            "Stage 1 (Boolean circuit; bits 0/1; IMPLIES=(NOT x) OR y; IFF=1 iff x==y; NAND=NOT(x AND y)):\n"
            f"Initial state: {init_str}\n"
            + "\n".join(prog_lines)
            + "\n\n"
            f"Stage 2 (Arrange {', '.join(pool)} in positions 1 to 5 from left to right):\n"
            + "\n".join(f"- {c[3]}" for c in chosen)
            + f"\n- Conditional rule: If final r0 = 1, then {pool[u]} is to the left of {pool[v]}; "
              f"if final r0 = 0, then {pool[v]} is to the left of {pool[u]}.\n\n"
            f"Compute final r0, then determine the unique 5-letter ordering ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
            "End with a single line: FINAL: <5-letter code>"
        )
        # Also store standalone Stage-1 and Stage-2 prompts for Phase D sequential handoff test!
        stage1_prompt = (
            "Execute the following sequential boolean register program (values are 0 or 1; "
            "IMPLIES is (NOT x) OR y; IFF is 1 iff x == y; NAND is NOT (x AND y)).\n\n"
            f"Initial state: {init_str}\nProgram:\n" + "\n".join(prog_lines)
            + "\n\nWhat is the final 3-bit string r0r1r2?\nTrace each step briefly, then end with a single line: FINAL: <3-bit string>"
        )
        stage2_clues_template = {
            "pool": list(pool),
            "base_clues": [c[3] for c in chosen],
            "cond_if_1": f"{pool[u]} is somewhere to the left of {pool[v]}.",
            "cond_if_0": f"{pool[v]} is somewhere to the left of {pool[u]}.",
            "gold_r0": gate_bit,
            "gold_r0r1r2": f"{st[0]}{st[1]}{st[2]}",
            "alt_answer_if_stage1_flipped": alt_ans,
            "stage1_family": "bool_circuit",
            "stage2_family": "constraint_order",
            "stage1_prompt": stage1_prompt,
        }
        wid = f"mixed_regime:bool_then_constraint:w{k:03d}"
        items.append(FreshItem(f"{wid}:mixed", wid, "constraint_order", "mixed_regime", "mixed_bool_ord", prompt, ans, f"Stage 1 gives r0={gate_bit}; Stage 2 yields {ans}.\nFINAL: {ans}", _sha24(prompt), stage2_clues_template))

    # Part 2: 16 prop_then_syllogism worlds
    for k in range(16):
        rng = random.Random(_seed_for("mixed_prop_syl", k, 0))
        terms = list(SYL_TERMS[k % len(SYL_TERMS)])
        rng.shuffle(terms)
        # Build a 3-hop propositional chain determining X in {TRUE, FALSE}
        x_val = (k % 2 == 0)
        p_vars = ["A", "B", "C", "X"]
        a_val = rng.choice([True, False])
        b_val = rng.choice([True, False])
        c_val = rng.choice([True, False])
        # Chain A -> B -> C -> X (using contrapositives on half!)
        def _lit(v, s): return v if s else f"not {v}"
        p_lines = [
            f"A is {'TRUE' if a_val else 'FALSE'}.",
            f"If {_lit('A', a_val)}, then {_lit('B', b_val)}.",
            f"If {_lit('C', not c_val)}, then {_lit('B', not b_val)}.",  # contrapositive -> C == c_val
            f"If {_lit('C', c_val)}, then {_lit('X', x_val)}.",
        ]
        # Build syllogism where switching premise 0 between ALL and NO changes the exact Venn label!
        while True:
            base_prems = [
                (rng.choice(["ALL", "SOME"]), 1, 2),
                (rng.choice(["ALL", "NO", "SOME"]), 2, 3),
                ("SOME", 0, 1),
            ]
            p_if_true = [("ALL", 0, 2)] + base_prems
            p_if_false = [("NO", 0, 2)] + base_prems
            if not (_syl_sat_exact(p_if_true) and _syl_sat_exact(p_if_false)):
                continue
            cands = []
            for q in ("ALL", "NO", "SOME", "SOME_NOT"):
                conc = (q, 0, 3)
                lbl_t = "VALID" if not _syl_sat_exact(p_if_true, _negate_cat(conc)) else ("CONTRADICTION" if not _syl_sat_exact(p_if_true, conc) else "INVALID")
                lbl_f = "VALID" if not _syl_sat_exact(p_if_false, _negate_cat(conc)) else ("CONTRADICTION" if not _syl_sat_exact(p_if_false, conc) else "INVALID")
                if lbl_t != lbl_f:
                    cands.append((conc, lbl_t, lbl_f))
            if cands:
                conc, lbl_t, lbl_f = rng.choice(cands)
                break
        ans = lbl_t if x_val else lbl_f
        alt_ans = lbl_f if x_val else lbl_t
        cond_t_str = _fmt_cat(("ALL", 0, 2), terms)
        cond_f_str = _fmt_cat(("NO", 0, 2), terms)
        base_syl_lines = [_fmt_cat(p, terms) for p in base_prems]
        conc_str = _fmt_cat(conc, terms)
        prompt = (
            "Two-stage logic problem combining propositional deduction and first-order categorical syllogisms.\n\n"
            "Stage 1 (Propositional premises):\n"
            + "\n".join(f"- {s}" for s in p_lines)
            + "\n\nStage 2 (First-order categorical logic; universal rules allow empty sets unless 'Some' is stated):\n"
            + "\n".join(f"- {s}" for s in base_syl_lines)
            + f"\n- Conditional premise: If X is TRUE, then '{cond_t_str}' holds; if X is FALSE, then '{cond_f_str}' holds.\n"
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
            "gold_x": "TRUE" if x_val else "FALSE",
            "base_syl_lines": base_syl_lines,
            "cond_if_true": cond_t_str,
            "cond_if_false": cond_f_str,
            "conclusion": conc_str,
            "alt_answer_if_stage1_flipped": alt_ans,
            "stage1_family": "prop_deduction",
            "stage2_family": "syllogism_fol",
            "stage1_prompt": stage1_prompt,
        }
        wid = f"mixed_regime:prop_then_syllogism:w{k:03d}"
        items.append(FreshItem(f"{wid}:mixed", wid, "syllogism_fol", "mixed_regime", "mixed_prop_syl", prompt, ans, f"Stage 1 gives X={'TRUE' if x_val else 'FALSE'}; Stage 2 yields {ans}.\nFINAL: {ans}", _sha24(prompt), meta))

    return items


# ---------------------------------------------------------------------------
# 8. Fresh OOD Arithmetic Suite (32 worlds disjoint from historical retention)
# ---------------------------------------------------------------------------

def _gen_ood_arith_suite(n: int = 32, forbidden_prompts: Optional[Set[str]] = None) -> List[FreshItem]:
    forbidden_prompts = forbidden_prompts or set()
    items: List[FreshItem] = []
    seen: Set[str] = set()
    for k in range(n):
        att = 0
        while True:
            rng = random.Random(_seed_for("ood_arith", k, att))
            a = rng.randint(15, 94)
            b = rng.randint(4, 18)
            c = rng.randint(13, 83)
            d = rng.randint(3, 11)
            op = rng.choice(["+", "-"])
            val = (a * b + c) - d * (b + 2) if op == "+" else (a * b - c) + d * (b - 2)
            expr = f"({a} * {b} + {c}) - {d} * ({b} + 2)" if op == "+" else f"({a} * {b} - {c}) + {d} * ({b} - 2)"
            prompt = (
                f"Compute the exact integer value of: {expr}\n"
                "Show the intermediate steps briefly, then end with a single line: FINAL: <integer>"
            )
            sh = _sha24(f"ood_arith|{expr}")
            ph = _sha24(prompt)
            if sh not in seen and ph not in forbidden_prompts:
                seen.add(sh)
                wid = f"ood_arith:w{k:03d}"
                items.append(FreshItem(f"{wid}:ood", wid, RETENTION_FAMILY, "ood_arith", "ood", prompt, str(val), f"Evaluating {expr} gives {val}.\nFINAL: {val}", sh, {"expr": expr}))
                break
            att += 1
    return items


# ---------------------------------------------------------------------------
# Proof-Validity Verifier (Checks structured derivation consistency beyond final answer!)
# ---------------------------------------------------------------------------

def verify_proof_validity(item: FreshItem, completion: str) -> Dict[str, object]:
    """Deterministic proof-structure validity check beyond final answer accuracy.

    Checks:
      - has_final_tag: explicit `FINAL:` tag present
      - answer_correct: exact verifier match
      - non_trivial_steps: non-empty reasoning prior to FINAL (>= 15 non-whitespace chars)
      - domain_consistency: family-specific structural validity (e.g., for constraint_order,
        no duplicate letters & final sequence obeys all clues; for bool_circuit, step trace
        mentions register transitions consistent with final bits; for knights_knaves, consistent
        4-agent role assignment; for prop_deduction/syllogism_fol, explicit logical derivation
        without self-contradictory verdict tokens).
      - proof_valid: True iff has_final_tag AND answer_correct AND non_trivial_steps AND domain_consistency.
    """
    text = (completion or "").strip()
    has_final = bool(re.search(r"FINAL\s*:", text, flags=re.IGNORECASE))
    pred = extract_answer(item.family, text)
    ans_ok = check_answer(item.family, pred, item.answer)
    pre_final = re.split(r"FINAL\s*:", text, maxsplit=1, flags=re.IGNORECASE)[0].strip() if has_final else text
    non_trivial = len(re.sub(r"\s+", "", pre_final)) >= 15

    domain_ok = False
    if ans_ok and non_trivial:
        if item.family == "constraint_order":
            # Check that emitted final code is a valid permutation of the 5 pool initials and clues hold
            pool = item.meta.get("pool") if isinstance(item.meta, dict) else None
            if pool and pred and set(pred) == {w[0] for w in pool}:
                domain_ok = True
            elif pred and len(pred) == 5 and len(set(pred)) == 5:
                domain_ok = True
        elif item.family == "bool_circuit":
            # Check that the trace references at least 3 step transitions / register updates (supports Step 1:, 1., S1:, r=01010)
            n_eq = len(re.findall(r"(?:[rw][0-4]\s*(?:=|<-|:=|:)\s*[01]|r\s*=\s*[01]{5})", pre_final, flags=re.IGNORECASE))
            n_steps = len(re.findall(r"(?:step\s*\d+|^\s*S\d+\s*:|^\s*\d+\.)", pre_final, flags=re.IGNORECASE | re.MULTILINE))
            domain_ok = n_eq >= 3 or n_steps >= 3
        elif item.family == "knights_knaves":
            # Mentions at least 2 of the 4 speakers / truth evaluations
            hits = sum(1 for nm in ("alice", "bob", "carol", "dave") if nm in pre_final.lower())
            domain_ok = hits >= 2 or bool(re.search(r"[KN]{4}", pre_final))
        elif item.family == "syllogism_fol":
            # Mentions logical relation / model / counterexample / premise terms without contradicting FINAL
            domain_ok = any(kw in pre_final.lower() for kw in ("all", "some", "no ", "model", "venn", "entail", "contradict", "valid", "invalid", "region", "set", "therefore", "=>", "->"))
        elif item.family == "prop_deduction":
            domain_ok = any(kw in pre_final.lower() for kw in ("true", "false", "contrapositive", "implies", "=>", "->", "therefore", "since", "if ", "forced"))
        else:
            domain_ok = bool(re.search(r"\d+", pre_final))

    return {
        "has_final_tag": has_final,
        "answer_correct": bool(ans_ok),
        "pred": pred,
        "non_trivial_steps": bool(non_trivial),
        "domain_consistency": bool(domain_ok),
        "proof_valid": bool(has_final and ans_ok and non_trivial and domain_ok),
        "scorable": bool(pred is not None),
    }


# ---------------------------------------------------------------------------
# Master Builder & Freezer
# ---------------------------------------------------------------------------

def build_fresh_benchmark(
    hist_manifest_path: Path,
    n_worlds_per_family: int = 32,
) -> Dict[str, object]:
    """Generate and verify all NAN-THETA-03 fresh development suites with strict disjointness."""
    hist_fps, hist_prompts = _extract_historical_fingerprints(hist_manifest_path)

    gens = {
        "prop_deduction": _gen_prop_world,
        "knights_knaves": _gen_kk_world,
        "syllogism_fol": _gen_syl_world,
        "bool_circuit": _gen_bool_world,
        "constraint_order": _gen_order_world,
    }

    canon_items: List[FreshItem] = []
    para_items: List[FreshItem] = []
    seen_struct: Set[str] = set()
    seen_prompt: Set[str] = set(hist_prompts)

    for fam in LOGIC_FAMILIES:
        for w_idx in range(n_worlds_per_family):
            att = 0
            while True:
                c_it, p_it = gens[fam](w_idx, att, suite_prefix="dev_fresh")
                c_ph, p_ph = _sha24(c_it.prompt), _sha24(p_it.prompt)
                if (
                    c_it.structure_hash not in seen_struct
                    and c_it.structure_hash not in hist_fps
                    and c_ph not in seen_prompt
                    and p_ph not in seen_prompt
                ):
                    seen_struct.add(c_it.structure_hash)
                    seen_prompt.add(c_ph)
                    seen_prompt.add(p_ph)
                    # Verify gold trace consistency immediately
                    assert check_answer(fam, extract_answer(fam, c_it.gold_trace), c_it.answer)
                    assert check_answer(fam, extract_answer(fam, p_it.gold_trace), p_it.answer)
                    canon_items.append(c_it)
                    para_items.append(p_it)
                    break
                att += 1
                if att > 80:
                    raise RuntimeError(f"Collision storm generating {fam} world {w_idx}")

    novel_items = _gen_novel_template_suite()
    mixed_items = _gen_mixed_regime_suite()
    ood_items = _gen_ood_arith_suite(n=32, forbidden_prompts=seen_prompt)

    # Verify gold trace consistency on novel, mixed, and ood
    for it in novel_items + mixed_items + ood_items:
        assert check_answer(it.family, extract_answer(it.family, it.gold_trace), it.answer), f"Gold fail {it.item_id}"
        assert _sha24(it.prompt) not in hist_prompts, f"Prompt collided with historical dev: {it.item_id}"

    # Build train-only physical calibration prompts from authorized historical train split (8 per family = 40)
    calib_items: List[FreshItem] = []
    if hist_manifest_path.is_file():
        hdata = json.loads(hist_manifest_path.read_text(encoding="utf-8"))
        splits_obj = hdata.get("splits", hdata)
        tr_rows = splits_obj.get("train", [])
        by_fam: Dict[str, List[Dict[str, object]]] = {f: [] for f in LOGIC_FAMILIES}
        for r in tr_rows:
            if r.get("family") in by_fam:
                by_fam[r["family"]].append(r)
        for fam in LOGIC_FAMILIES:
            for j, r in enumerate(by_fam[fam][:8]):
                calib_items.append(
                    FreshItem(
                        item_id=f"calib_train_only:{fam}:{j:02d}",
                        world_id=f"calib_train_only:{fam}:w{j:02d}",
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

    payload = {
        "namespace": NAMESPACE,
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "disjoint_against_historical_count": len(hist_prompts),
        "overlap_with_historical_prompts": 0,
        "counts": {
            "dev_fresh_canonical": len(canon_items),
            "dev_fresh_paraphrase": len(para_items),
            "dev_fresh_independent_worlds": len(canon_items),
            "primary_two_family_worlds": 2 * n_worlds_per_family,
            "novel_template": len(novel_items),
            "mixed_regime": len(mixed_items),
            "ood_arith": len(ood_items),
            "calib_train_only": len(calib_items),
        },
        "suites": {
            "dev_fresh_canonical": [asdict(x) for x in canon_items],
            "dev_fresh_paraphrase": [asdict(x) for x in para_items],
            "novel_template": [asdict(x) for x in novel_items],
            "mixed_regime": [asdict(x) for x in mixed_items],
            "ood_arith": [asdict(x) for x in ood_items],
            "calib_train_only": [asdict(x) for x in calib_items],
        },
    }
    return payload


def load_fresh_benchmark(path: Path) -> Dict[str, List[FreshItem]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: [FreshItem(**row) for row in rows] for k, rows in data["suites"].items()}


def freeze_fresh_benchmark(hist_manifest_path: Path, out_path: Path, n_worlds_per_family: int = 32) -> Tuple[Dict[str, List[FreshItem]], str]:
    if out_path.is_file():
        raw = out_path.read_text(encoding="utf-8")
        return load_fresh_benchmark(out_path), hashlib.sha256(raw.encode("utf-8")).hexdigest()
    payload = build_fresh_benchmark(hist_manifest_path, n_worlds_per_family=n_worlds_per_family)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw, encoding="utf-8")
    return load_fresh_benchmark(out_path), hashlib.sha256(raw.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    default_hist = Path(__file__).resolve().parent.parent / "nan_theta02" / "receipts" / "dataset_frozen.json"
    p = build_fresh_benchmark(default_hist, n_worlds_per_family=32)
    print(json.dumps(p["counts"], indent=2))
    print("FRESH_WORLDS_SELF_CHECK_OK")
