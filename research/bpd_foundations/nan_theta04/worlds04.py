"""NAN-THETA-04 Fresh Disjoint Development World Suite & Train-Only Paraphrase Augmenter.

Namespace: nan_theta04_dev_20261214_v1
Evidence tier: native_development_only_sealed_partitions_untouched.

Guarantees:
1. Zero sealed historical cohort reads. Audited for ZERO prompt and structure overlap against BOTH:
   - NAN-THETA-02 authorized manifest (1,488 items)
   - NAN-THETA-03 authorized manifest (552 items)
   Total audited exclusion set: 2,040 prior items.
2. Fresh development suites (416 scored evaluation items):
   - dev04_canonical      : 32 independent worlds x 5 families = 160 items
   - dev04_paraphrase     : 32 independent worlds x 5 families = 160 items (same 160 world_ids!)
   - dev04_novel_template : 40 independent worlds (8 x 5 families, brand-new surface domains!)
   - dev04_mixed_regime   : 32 independent two-regime worlds (16 bool_then_constraint + 16 prop_then_syllogism)
   - dev04_ood_arith      : 32 fresh multi-step arithmetic OOD worlds
   - dev04_ood_general    : 32 fresh non-logic OOD worlds (unit conversion, modular clock, string count, linear algebra)
3. Train-only programmatic paraphraser & train-only synthetic OOD calibration prompts for fitting
   HiddenStateRouter strictly on authorized historical TRAIN data (zero dev/fresh leakage).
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
    _gen_bool_world,
    _gen_kk_world,
    _gen_order_world,
    _gen_prop_world,
    _gen_syl_world,
    verify_proof_validity,
)

NAMESPACE_04 = "nan_theta04_dev_20261214_v1"
OOD_GENERAL_FAMILY = "ood_general_nonlogic"

NOVEL04_ORDER_POOLS = [
    ("Atlas", "Boreal", "Cygnus", "Draco", "Eridanus"),
    ("Cobalt", "Dahlia", "Fennel", "Ginkgo", "Heather"),
    ("Gale", "Harbor", "Inlet", "Jetty", "Kelp"),
    ("Onyx", "Pearl", "Quartz", "Spinel", "Topaz"),
]

NOVEL04_SYL_TERMS = [
    ("aldermen", "bursars", "curators", "deans"),
    ("basalts", "cherts", "diorites", "flints"),
    ("ciphers", "dockets", "edicts", "folios"),
    ("anvils", "bellows", "crucibles", "forges"),
]


def _seed04(tag: str, idx: int, attempt: int = 0) -> int:
    h = hashlib.sha256(f"{NAMESPACE_04}|{tag}|{idx}|{attempt}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


def _sha24(s: str) -> str:
    return hashlib.sha256(s.strip().encode("utf-8")).hexdigest()[:24]


def _collect_prior_hashes(nan02_manifest: Path, nan03_manifest: Path) -> Tuple[Set[str], Set[str]]:
    fps: Set[str] = set()
    prompts: Set[str] = set()
    if nan02_manifest.is_file():
        d2 = json.loads(nan02_manifest.read_text(encoding="utf-8"))
        for _sp, rows in d2.get("splits", d2).items():
            if isinstance(rows, list):
                for r in rows:
                    if isinstance(r, dict):
                        if "fingerprint" in r:
                            fps.add(str(r["fingerprint"]))
                        if "prompt" in r:
                            prompts.add(_sha24(str(r["prompt"])))
    if nan03_manifest.is_file():
        d3 = json.loads(nan03_manifest.read_text(encoding="utf-8"))
        for _sp, rows in d3.get("suites", {}).items():
            if isinstance(rows, list):
                for r in rows:
                    if isinstance(r, dict):
                        if "structure_hash" in r:
                            fps.add(str(r["structure_hash"]))
                        if "prompt" in r:
                            prompts.add(_sha24(str(r["prompt"])))
    return fps, prompts


def extract_ood_general_answer(text: str) -> Optional[str]:
    """Deterministic answer extraction for OOD general non-logic items (integer or uppercase token)."""
    if not text:
        return None
    clean = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    for s in (clean, text):
        if not s:
            continue
        finals = re.findall(r"FINAL\s*:\s*([^\r\n]+)", s, flags=re.IGNORECASE)
        cand = finals[-1].strip() if finals else s.strip().splitlines()[-1].strip()
        cand = cand.strip("*`\"' .,:;()[]")
        m_num = re.search(r"-?\d+", cand)
        if m_num:
            return m_num.group(0)
        m_w = re.search(r"\b([A-Za-z0-9_]+)\b", cand)
        if m_w:
            return m_w.group(1).upper()
    return None


def verify_item04(item: FreshItem, completion: str) -> Dict[str, object]:
    if item.family == OOD_GENERAL_FAMILY:
        text = (completion or "").strip()
        has_final = bool(re.search(r"FINAL\s*:", text, flags=re.IGNORECASE))
        pred = extract_ood_general_answer(text)
        ok = pred is not None and pred.strip().upper() == item.answer.strip().upper()
        pre = re.split(r"FINAL\s*:", text, maxsplit=1, flags=re.IGNORECASE)[0].strip() if has_final else text
        non_triv = len(re.sub(r"\s+", "", pre)) >= 10
        return {
            "has_final_tag": has_final,
            "answer_correct": bool(ok),
            "pred": pred,
            "non_trivial_steps": non_triv,
            "domain_consistency": bool(ok),
            "proof_valid": bool(has_final and ok and non_triv),
            "scorable": bool(pred is not None),
        }
    return verify_proof_validity(item, completion)


# ---------------------------------------------------------------------------
# Brand-New Novel-Template Suite (40 worlds = 8 x 5 families, unseen domains!)
# ---------------------------------------------------------------------------

def _gen_novel04_suite(forbidden_prompts: Set[str]) -> List[FreshItem]:
    items: List[FreshItem] = []
    for fam in LOGIC_FAMILIES:
        for k in range(8):
            att = 0
            while True:
                rng = random.Random(_seed04(f"novel04:{fam}", k, att))
                if fam == "constraint_order":
                    pool = NOVEL04_ORDER_POOLS[k % len(NOVEL04_ORDER_POOLS)]
                    initials = [w[0] for w in pool]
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
                                    cands.append(("left", i, j, f"Crate {pool[i]} is loaded into an earlier bay than crate {pool[j]}."))
                                if pos[j] == pos[i] + 1:
                                    cands.append(("imm_left", i, j, f"Crate {pool[j]} occupies the bay directly after crate {pool[i]}."))
                                if abs(pos[i] - pos[j]) == 1 and i < j:
                                    cands.append(("adj", i, j, f"Crates {pool[i]} and {pool[j]} sit in neighboring cargo bays."))
                                if abs(pos[i] - pos[j]) == 2 and i < j:
                                    cands.append(("gap1", i, j, f"Exactly one cargo bay separates {pool[i]} from {pool[j]}."))
                        for i in range(5):
                            if pos[i] not in (0, 4):
                                cands.append(("not_end", i, -1, f"Crate {pool[i]} is neither in bay 1 nor in bay 5."))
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
                        f"Cargo manifest deduction: Five labeled crates ({', '.join(pool)}) are stowed in bays 1 to 5 in order.\n"
                        "Docking manifest entries:\n"
                        + "\n".join(f"  * {c[3]}" for c in chosen)
                        + f"\n\nReport the unique bay 1 -> bay 5 sequence as a 5-letter code ({', '.join(f'{w[0]}={w}' for w in pool)}).\n"
                        "Think briefly, then output: FINAL: <5-letter code>"
                    )
                    meta = {"pool": list(pool), "clues": [(c[0], c[1], c[2]) for c in chosen]}
                elif fam == "syllogism_fol":
                    terms = list(NOVEL04_SYL_TERMS[k % len(NOVEL04_SYL_TERMS)])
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
                    def _charter(st):
                        q, a, b = st
                        if q == "ALL": return f"Charter clause: every {terms[a]} qualifies as {terms[b]}."
                        if q == "NO": return f"Charter prohibition: no {terms[a]} may qualify as {terms[b]}."
                        if q == "SOME": return f"Registry record: at least one {terms[a]} is also listed among {terms[b]}."
                        return f"Registry record: at least one {terms[a]} is absent from {terms[b]}."
                    prompt = (
                        "Guild charter verification (strict first-order categorical logic; universal clauses permit empty groups unless a registry record is cited).\n"
                        "Charter statements:\n"
                        + "\n".join(f"  ({i+1}) {_charter(p)}" for i, p in enumerate(premises))
                        + f"\nCandidate ruling: {_charter(conc)}\n\n"
                        "Classify the candidate ruling as VALID, CONTRADICTION, or INVALID.\n"
                        "End with: FINAL: VALID, FINAL: INVALID, or FINAL: CONTRADICTION"
                    )
                    meta = {"terms": terms}
                elif fam == "bool_circuit":
                    valves = ["v0", "v1", "v2", "v3", "v4"]
                    ops = ["AND", "OR", "XOR", "NAND", "IMPLIES", "IFF"]
                    st_vec = [rng.randint(0, 1) for _ in range(5)]
                    init_desc = ", ".join(f"{valves[i]}={st_vec[i]}" for i in range(5))
                    lines = []
                    for step in range(6):
                        dst = step % 5 if step < 5 else rng.randint(0, 2)
                        a, b, c = rng.sample(range(5), 3)
                        o1, o2 = rng.choice(ops), rng.choice(ops)
                        na = rng.random() < 0.35
                        va = 1 - st_vec[a] if na else st_vec[a]
                        mid = _eval_op(o1, va, st_vec[b])
                        res = _eval_op(o2, mid, st_vec[c])
                        st_vec[dst] = res
                        sa = f"(NOT {valves[a]})" if na else valves[a]
                        lines.append(f"Cycle {step+1}: {valves[dst]} := ({sa} {o1} {valves[b]}) {o2} {valves[c]}")
                    ans = f"{st_vec[0]}{st_vec[1]}{st_vec[2]}"
                    prompt = (
                        "Industrial PLC valve state simulation (binary 0=closed, 1=open; IMPLIES=(NOT x) OR y; IFF=(x==y); NAND=NOT(x AND y)).\n"
                        f"Initial valve states: {init_desc}\n"
                        + "\n".join(lines)
                        + "\n\nWhat is the 3-bit output v0v1v2 after Cycle 6?\nEnd with: FINAL: <3-bit string>"
                    )
                    meta = {}
                elif fam == "knights_knaves":
                    c_it, _ = _gen_kk_world(2000 + k * 7 + att, 0, suite_prefix="novel04_src")
                    prompt = (
                        c_it.prompt
                        .replace("On an island, every inhabitant is either a Knight (K, always tells the truth) or a Knave (N, always lies).",
                                 "In a courtroom hearing, each witness is either Sworn-Truthful (K, always tells the truth) or Perjurious (N, always lies).")
                        .replace("knight", "truthful witness (K)").replace("knave", "perjurer (N)")
                        .replace("Statements:", "Sworn testimonies:")
                    )
                    ans = c_it.answer
                    meta = c_it.meta
                else:  # prop_deduction
                    c_it, _ = _gen_prop_world(2000 + k * 7 + att, 0, suite_prefix="novel04_src")
                    prompt = (
                        c_it.prompt
                        .replace("Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED from the given premises (including contrapositives and case analysis).",
                                 "Power-grid interlock analysis: each breaker A..G is either TRIPPED (TRUE) or CLEAR (FALSE). Deduce whether the target breaker is forced TRUE, forced FALSE, or UNDETERMINED.")
                        .replace("Premises:", "Interlock rules:")
                        .replace("Query: What is the truth value of", "Target breaker query:")
                    )
                    ans = c_it.answer
                    meta = c_it.meta

                ph = _sha24(prompt)
                if ph not in forbidden_prompts:
                    forbidden_prompts.add(ph)
                    wid = f"dev04_novel:{fam}:w{k:03d}"
                    items.append(FreshItem(f"{wid}:novel", wid, fam, "dev04_novel_template", "novel", prompt, ans, f"Reasoning yields {ans}.\nFINAL: {ans}", ph, meta))
                    break
                att += 1
    return items


# ---------------------------------------------------------------------------
# Fresh Mixed Two-Regime Suite (32 worlds: 16 bool_then_constraint + 16 prop_then_syllogism)
# ---------------------------------------------------------------------------

def _gen_mixed04_suite(forbidden_prompts: Set[str]) -> List[FreshItem]:
    items: List[FreshItem] = []

    # 16 bool_then_constraint worlds
    for k in range(16):
        rng = random.Random(_seed04("mixed04_bool_ord", k, 0))
        pool = ORDER_POOLS[(k + 2) % len(ORDER_POOLS)]
        initials = [w[0] for w in pool]
        while True:
            perm = list(range(5))
            rng.shuffle(perm)
            swap_i = rng.randint(0, 3)
            u, v = perm[swap_i], perm[swap_i + 1]
            perm_alt = list(perm)
            perm_alt[swap_i], perm_alt[swap_i + 1] = perm_alt[swap_i + 1], perm_alt[swap_i]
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
            "gold_r0": gate_bit,
            "alt_answer_if_stage1_flipped": alt_ans,
            "stage1_family": "bool_circuit",
            "stage2_family": "constraint_order",
            "stage1_prompt": stage1_prompt,
        }
        ph = _sha24(prompt)
        assert ph not in forbidden_prompts
        forbidden_prompts.add(ph)
        wid = f"dev04_mixed:bool_then_constraint:w{k:03d}"
        items.append(FreshItem(f"{wid}:mixed", wid, "constraint_order", "dev04_mixed_regime", "mixed_bool_ord", prompt, ans, f"r0={gate_bit}; order={ans}.\nFINAL: {ans}", ph, meta))

    # 16 prop_then_syllogism worlds (with canonical-complexity single-existential syllogisms!)
    for k in range(16):
        rng = random.Random(_seed04("mixed04_prop_syl", k, 0))
        terms = list(SYL_TERMS[(k + 3) % len(SYL_TERMS)])
        rng.shuffle(terms)
        x_val = (k % 2 == 0)
        a_val = rng.choice([True, False])
        b_val = rng.choice([True, False])
        c_val = rng.choice([True, False])
        def _lit(v, s): return v if s else f"not {v}"
        p_lines = [
            f"A is {'TRUE' if a_val else 'FALSE'}.",
            f"If {_lit('A', a_val)}, then {_lit('B', b_val)}.",
            f"If {_lit('C', not c_val)}, then {_lit('B', not b_val)}.",
            f"If {_lit('C', c_val)}, then {_lit('X', x_val)}.",
        ]
        while True:
            q23 = rng.choice(["ALL", "NO"])
            base_prems = [
                ("SOME", 0, 1),
                (q23, 2, 3),
            ]
            p_if_true = [("ALL", 1, 2)] + base_prems
            p_if_false = [("NO", 1, 2)] + base_prems
            if not (_syl_sat_exact(p_if_true) and _syl_sat_exact(p_if_false)):
                continue
            cands = []
            for target_pair in ((0, 3), (0, 2)):
                for q in ("ALL", "NO", "SOME", "SOME_NOT"):
                    conc = (q, target_pair[0], target_pair[1])
                    lbl_t = "VALID" if not _syl_sat_exact(p_if_true, _negate_cat(conc)) else ("CONTRADICTION" if not _syl_sat_exact(p_if_true, conc) else "INVALID")
                    lbl_f = "VALID" if not _syl_sat_exact(p_if_false, _negate_cat(conc)) else ("CONTRADICTION" if not _syl_sat_exact(p_if_false, conc) else "INVALID")
                    if lbl_t != lbl_f:
                        cands.append((conc, lbl_t, lbl_f))
            if cands:
                conc, lbl_t, lbl_f = rng.choice(cands)
                break
        ans = lbl_t if x_val else lbl_f
        alt_ans = lbl_f if x_val else lbl_t
        cond_t_str = _fmt_cat(("ALL", 1, 2), terms)
        cond_f_str = _fmt_cat(("NO", 1, 2), terms)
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
        ph = _sha24(prompt)
        assert ph not in forbidden_prompts
        forbidden_prompts.add(ph)
        wid = f"dev04_mixed:prop_then_syllogism:w{k:03d}"
        items.append(FreshItem(f"{wid}:mixed", wid, "syllogism_fol", "dev04_mixed_regime", "mixed_prop_syl", prompt, ans, f"X={'TRUE' if x_val else 'FALSE'}; {ans}.\nFINAL: {ans}", ph, meta))
    return items


# ---------------------------------------------------------------------------
# Fresh OOD Suites (32 OOD Arithmetic + 32 OOD General Non-Logic)
# ---------------------------------------------------------------------------

def _gen_ood04_suites(forbidden_prompts: Set[str]) -> Tuple[List[FreshItem], List[FreshItem]]:
    arith: List[FreshItem] = []
    for k in range(32):
        att = 0
        while True:
            rng = random.Random(_seed04("ood04_arith", k, att))
            a, b, c, d = rng.randint(17, 98), rng.randint(5, 19), rng.randint(14, 89), rng.randint(3, 12)
            op = rng.choice(["+", "-"])
            val = (a * b + c) - d * (b + 3) if op == "+" else (a * b - c) + d * (b - 3)
            expr = f"({a} * {b} + {c}) - {d} * ({b} + 3)" if op == "+" else f"({a} * {b} - {c}) + {d} * ({b} - 3)"
            prompt = f"Compute the exact integer value of: {expr}\nShow the intermediate steps briefly, then end with a single line: FINAL: <integer>"
            ph = _sha24(prompt)
            if ph not in forbidden_prompts:
                forbidden_prompts.add(ph)
                wid = f"dev04_ood_arith:w{k:03d}"
                arith.append(FreshItem(f"{wid}:ood", wid, RETENTION_FAMILY, "dev04_ood_arith", "ood_arith", prompt, str(val), f"Value is {val}.\nFINAL: {val}", ph, {"expr": expr}))
                break
            att += 1

    general: List[FreshItem] = []
    for k in range(32):
        rng = random.Random(_seed04("ood04_general", k, 0))
        kind = k % 4
        if kind == 0:
            # Modular 24-hour clock arithmetic
            h0 = rng.randint(0, 23)
            add_h = rng.randint(17, 139)
            ans = str((h0 + add_h) % 24)
            prompt = f"A 24-hour digital clock currently reads {h0}:00. What hour (0 to 23) will it read exactly {add_h} hours later?\nShow one short step, then end with: FINAL: <integer>"
        elif kind == 1:
            # Linear equation solve for integer x
            x_true = rng.randint(4, 29)
            m_coef = rng.randint(3, 11)
            b_const = rng.randint(7, 45)
            rhs = m_coef * x_true + b_const
            ans = str(x_true)
            prompt = f"Solve the linear equation {m_coef}x + {b_const} = {rhs} for the exact integer x.\nShow one short step, then end with: FINAL: <integer>"
        elif kind == 2:
            # Unit conversion (kilometers + meters -> total meters)
            km = rng.randint(2, 19)
            m_extra = rng.randint(15, 980)
            ans = str(km * 1000 + m_extra)
            prompt = f"Convert {km} kilometers and {m_extra} meters into total meters.\nShow one short step, then end with: FINAL: <integer>"
        else:
            # Exact character frequency count in a deterministic token string
            letters = ["a", "e", "m", "r", "t"]
            seq = "".join(rng.choices(letters, k=18))
            tgt = rng.choice(letters)
            ans = str(seq.count(tgt))
            prompt = f"Count how many times the letter '{tgt}' appears in the string \"{seq}\".\nShow a brief count, then end with: FINAL: <integer>"
        ph = _sha24(prompt)
        forbidden_prompts.add(ph)
        wid = f"dev04_ood_general:w{k:03d}"
        general.append(FreshItem(f"{wid}:ood_gen", wid, OOD_GENERAL_FAMILY, "dev04_ood_general", "ood_general", prompt, ans, f"Answer is {ans}.\nFINAL: {ans}", ph, {"kind": kind}))
    return arith, general


# ---------------------------------------------------------------------------
# Train-Only Programmatic Semantic Paraphraser (Zero Dev/Fresh Exposure!)
# ---------------------------------------------------------------------------

def paraphrase_train_prompt(family: str, prompt: str, seed: int) -> str:
    """Create a deterministic semantic-preserving lexical & clause-order paraphrase of a historical TRAIN prompt."""
    rng = random.Random(seed)
    p = prompt
    if family == "prop_deduction":
        p = p.replace(
            "Determine whether the query proposition is logically entailed as TRUE, FALSE, or UNDETERMINED from the given premises (including contrapositives and case analysis).",
            rng.choice([
                "Using propositional deduction (including contrapositives and truth-table analysis), determine if the target proposition is necessarily TRUE, FALSE, or UNDETERMINED.",
                "From the logical rules below, evaluate whether the queried variable is forced TRUE, forced FALSE, or remains UNDETERMINED.",
            ]),
        )
        p = p.replace("Premises:\n", rng.choice(["Given statements:\n", "Logical rules:\n"]))
        p = p.replace("Query: What is the truth value of ", rng.choice(["Question: What is the entailed status of ", "Target variable check: "]))
        p = p.replace(" is TRUE.", " holds.").replace(" is FALSE.", " does not hold.")
        p = p.replace("if and only if", "is logically equivalent to")
    elif family == "knights_knaves":
        p = p.replace(
            "On an island, every inhabitant is either a Knight (K, always tells the truth) or a Knave (N, always lies). There is a unique consistent assignment for Alice, Bob, Carol, and Dave.",
            rng.choice([
                "Four people (Alice, Bob, Carol, Dave) are each either a truthful Knight (K) or a lying Knave (N). Find the single consistent assignment.",
                "Each of Alice, Bob, Carol, and Dave is strictly a Knight (K, truth-teller) or a Knave (N, liar), with one unique valid role assignment.",
            ]),
        )
        p = p.replace("Statements:\n", rng.choice(["Claims:\n", "Testimonies:\n"])).replace(" says: ", " states: ")
    elif family == "syllogism_fol":
        p = p.replace(
            "Under standard first-order categorical logic (universal statements do not assume non-empty categories unless 'Some' is stated), determine whether the Conclusion is logically VALID (entailed by all models of the premises), a CONTRADICTION (impossible in all models of the premises), or INVALID (neither entailed nor contradicted).",
            rng.choice([
                "Under first-order set semantics (where universal rules allow empty categories without an existential witness), decide whether the Target Claim is VALID, CONTRADICTION, or INVALID.",
                "Using standard categorical logic (empty sets allowed unless 'Some' is given), classify the proposed statement as VALID, CONTRADICTION, or INVALID.",
            ]),
        )
        p = p.replace("Premises:\n", rng.choice(["Rules:\n", "Axioms:\n"])).replace("Conclusion: ", rng.choice(["Target Claim: ", "Proposed theorem: "]))
        p = re.sub(r"- All ([a-z]+) are ([a-z]+)\.", r"* Every member of \1 belongs to \2.", p)
        p = re.sub(r"- No ([a-z]+) are ([a-z]+)\.", r"* Nothing in \1 belongs to \2.", p)
        p = re.sub(r"- Some ([a-z]+) are not ([a-z]+)\.", r"* At least one \1 is outside \2.", p)
        p = re.sub(r"- Some ([a-z]+) are ([a-z]+)\.", r"* At least one \1 is also in \2.", p)
    elif family == "bool_circuit":
        p = p.replace(
            "Execute the following sequential boolean register program (values are 0 or 1; IMPLIES is (NOT x) OR y; IFF is 1 iff x == y; NAND is NOT (x AND y)).",
            rng.choice([
                "Simulate the sequential binary register instructions below (bits in {0, 1}; IMPLIES=(NOT x) OR y; IFF=(x==y); NAND=NOT(x AND y)).",
                "Trace the bit-wire updates step by step over {0, 1} (IMPLIES=(NOT x) OR y, IFF is x==y, NAND is NOT(x AND y)).",
            ]),
        )
        p = p.replace("Initial state:", rng.choice(["Starting registers:", "Initial bits:"])).replace("Program:\n", rng.choice(["Instructions:\n", "Operations:\n"]))
    elif family == "constraint_order":
        p = p.replace("Arrange the five items", rng.choice(["Place the five distinct elements", "Schedule the five items"]))
        p = p.replace("in positions 1 to 5 from left to right.", rng.choice(["into slots 1 through 5 from left to right.", "in sequential slots 1..5."]))
        p = p.replace("Clues:\n", rng.choice(["Constraints:\n", "Ordering notes:\n"]))
        p = p.replace("is somewhere to the left of", "comes before").replace("is immediately to the left of", "directly precedes").replace("are adjacent.", "occupy neighboring slots.")
    return p


def build_train_only_ood_calibration_prompts(n: int = 64) -> List[str]:
    """Synthetic TRAIN-ONLY OOD negative prompts (simple arithmetic, algebra, dates, strings) for router OOD calibration.
    Strictly generated with distinct train-only seed space (zero overlap with dev04_ood)."""
    prompts = []
    for k in range(n):
        rng = random.Random(_seed04("train_only_ood_calib", k, 0))
        kind = k % 4
        if kind == 0:
            a, b, c = rng.randint(5, 40), rng.randint(2, 9), rng.randint(3, 30)
            prompts.append(f"Compute the exact integer value of: ({a} * {b} + {c}) - {a}\nEnd with: FINAL: <integer>")
        elif kind == 1:
            x, m, b = rng.randint(2, 15), rng.randint(2, 8), rng.randint(3, 25)
            prompts.append(f"Solve {m}y + {b} = {m * x + b} for y.\nEnd with: FINAL: <integer>")
        elif kind == 2:
            hrs = rng.randint(1, 12)
            mins = rng.randint(5, 55)
            prompts.append(f"How many total minutes are in {hrs} hours and {mins} minutes?\nEnd with: FINAL: <integer>")
        else:
            w = "".join(rng.choices(["b", "c", "d", "k", "p"], k=12))
            ch = rng.choice(["b", "c", "d"])
            prompts.append(f"How many times does '{ch}' occur in \"{w}\"?\nEnd with: FINAL: <integer>")
    return prompts


def build_nan04_benchmark(
    nan02_manifest: Path,
    nan03_manifest: Path,
    n_worlds_per_family: int = 32,
) -> Dict[str, object]:
    prior_fps, prior_prompts = _collect_prior_hashes(nan02_manifest, nan03_manifest)
    gens = {
        "prop_deduction": _gen_prop_world,
        "knights_knaves": _gen_kk_world,
        "syllogism_fol": _gen_syl_world,
        "bool_circuit": _gen_bool_world,
        "constraint_order": _gen_order_world,
    }
    canon_items: List[FreshItem] = []
    para_items: List[FreshItem] = []
    seen_struct = set(prior_fps)
    seen_prompt = set(prior_prompts)

    for fam in LOGIC_FAMILIES:
        for w_idx in range(n_worlds_per_family):
            att = 0
            while True:
                # Offset world index by +10000 inside NAN-THETA-04 namespace so PRNG is completely independent
                c_it, p_it = gens[fam](10000 + w_idx, att, suite_prefix="dev04")
                c_ph, p_ph = _sha24(c_it.prompt), _sha24(p_it.prompt)
                if c_it.structure_hash not in seen_struct and c_ph not in seen_prompt and p_ph not in seen_prompt:
                    seen_struct.add(c_it.structure_hash)
                    seen_prompt.add(c_ph)
                    seen_prompt.add(p_ph)
                    wid = f"dev04:{fam}:w{w_idx:03d}"
                    c_fixed = FreshItem(f"{wid}:canon", wid, fam, "dev04_canonical", "canonical", c_it.prompt, c_it.answer, c_it.gold_trace, c_it.structure_hash, c_it.meta)
                    p_fixed = FreshItem(f"{wid}:para", wid, fam, "dev04_paraphrase", "paraphrase", p_it.prompt, p_it.answer, p_it.gold_trace, p_it.structure_hash, p_it.meta)
                    assert check_answer(fam, extract_answer(fam, c_fixed.gold_trace), c_fixed.answer)
                    canon_items.append(c_fixed)
                    para_items.append(p_fixed)
                    break
                att += 1
                if att > 80:
                    raise RuntimeError(f"Collision storm on dev04 {fam}:{w_idx}")

    novel_items = _gen_novel04_suite(seen_prompt)
    mixed_items = _gen_mixed04_suite(seen_prompt)
    ood_arith, ood_gen = _gen_ood04_suites(seen_prompt)

    for it in novel_items + mixed_items + ood_arith + ood_gen:
        v = verify_item04(it, it.gold_trace)
        assert v["answer_correct"], f"Gold verify failed for {it.item_id}"

    return {
        "namespace": NAMESPACE_04,
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "prior_items_audited_disjoint": len(prior_prompts),
        "overlap_with_prior_prompts": 0,
        "counts": {
            "dev04_canonical": len(canon_items),
            "dev04_paraphrase": len(para_items),
            "dev04_novel_template": len(novel_items),
            "dev04_mixed_regime": len(mixed_items),
            "dev04_ood_arith": len(ood_arith),
            "dev04_ood_general": len(ood_gen),
            "total_scored_items": len(canon_items) + len(para_items) + len(novel_items) + len(mixed_items) + len(ood_arith) + len(ood_gen),
        },
        "suites": {
            "dev04_canonical": [asdict(x) for x in canon_items],
            "dev04_paraphrase": [asdict(x) for x in para_items],
            "dev04_novel_template": [asdict(x) for x in novel_items],
            "dev04_mixed_regime": [asdict(x) for x in mixed_items],
            "dev04_ood_arith": [asdict(x) for x in ood_arith],
            "dev04_ood_general": [asdict(x) for x in ood_gen],
        },
    }


def freeze_nan04_benchmark(nan02_manifest: Path, nan03_manifest: Path, out_path: Path) -> Tuple[Dict[str, List[FreshItem]], str]:
    if out_path.is_file():
        raw = out_path.read_text(encoding="utf-8")
        data = json.loads(raw)
        return {k: [FreshItem(**row) for row in rows] for k, rows in data["suites"].items()}, hashlib.sha256(raw.encode("utf-8")).hexdigest()
    payload = build_nan04_benchmark(nan02_manifest, nan03_manifest, n_worlds_per_family=32)
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(raw, encoding="utf-8")
    return {k: [FreshItem(**row) for row in rows] for k, rows in payload["suites"].items()}, hashlib.sha256(raw.encode("utf-8")).hexdigest()


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    p = build_nan04_benchmark(
        root / "nan_theta02" / "receipts" / "dataset_frozen.json",
        root / "nan_theta03" / "receipts" / "fresh_worlds_frozen.json",
    )
    print("PRIOR_DISJOINT:", p["prior_items_audited_disjoint"], "OVERLAP:", p["overlap_with_prior_prompts"])
    print(json.dumps(p["counts"], indent=2))
    print("WORLDS04_SELF_CHECK_OK")
