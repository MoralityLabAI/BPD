"""CAPSPIKE-03 Phase 2: Beyond supplied statistics — compositional DSL & hard world families.

Preserves `gym.py` (`capspike03-v1`) unmodified and introduces `capspike03-v2`:
- 7 new structural world families beyond the v1 supplied catalog:
  1. `unknown_lin_mod`: unknown modular coefficients (c0*C[a] + c1*C[b]) mod p == v (non-unit ratio).
  2. `higher_order_quad`: nonlinear quadratic relation (C[a]*C[b] + C[c]) mod p == v.
  3. `conditional_gate`: conditional nonlinear gating (C[g] in S => rule1 else rule2).
  4. `distractor_shift`: strong spurious support correlation that vanishes/flips on calibration & query,
     paired with a moderate true invariant mechanism.
  5. `sparse_multi_mech`: sparse composition of 3 distinct weak mechanisms (lin_mod + prod_mod + col_stat).
  6. `row_layout_shift`: independent row permutations across support, calibration, and query tasks
     (fixed-row features fail; only row-layout-invariant reductions survive).
  7. `null_v2`: pure uniform random columns (zero statistical signal; abstention optimal).
- Bounded compositional DSL (`capspike03-dsl-v2`): safe pure-JSON programs (`<= 12` terms,
  `<= 32` primitive ops, finite weights in `[-16, 16]`, strict validation, zero eval/IO).
- Fresh evaluator-generated opaque episode IDs + sealed confirmation guard (`confirmation_authorized=false`).
- Strongest equal-information analytical baseline (`discover_v2`) permitted the exact same DSL and packet.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import statistics
import time
from typing import Any

import numpy as np

import gym

ROWS = 12
MAX_TERMS = 12
MAX_AST_NODES = 36
BUDGET_NS = 100_000_000
PUBLIC_FIXTURE_SALT = "capspike03-v2-public-fixture-20261211"

V2_FAMILIES = (
    "unknown_lin_mod",
    "higher_order_quad",
    "conditional_gate",
    "distractor_shift",
    "sparse_multi_mech",
    "row_layout_shift",
    "null_v2",
)

V2_SPLITS = {
    "train": (56, 5, 24, 24),          # 8 per family
    "dev": (28, 5, 24, 24),            # 4 per family
    "transfer_mod": (28, 7, 24, 24),   # 4 per family, p=7
    "transfer_size": (28, 5, 24, 48),  # 4 per family, query n=48
    "transfer_joint": (28, 7, 24, 48), # 4 per family, p=7 & query n=48
}

ALLOWED_OPS_V2 = (
    "freq",
    "lin_mod",
    "prod_mod",
    "quad_lin_mod",
    "cond_lin_mod",
    "xor_mod",
    "col_stat",
    "pair_hist_inv",
)


def _rng(seed_str: str) -> random.Random:
    return random.Random(int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest(), 16))


def _opaque_id(salt: str, split: str, index: int) -> str:
    h = hashlib.sha256(f"{salt}|opaque|{split}|{index}".encode("utf-8")).hexdigest()
    return f"ep_{h[:16]}"


# ---------------------------------------------------------------------------
# Bounded Compositional Program Language (`capspike03-dsl-v2`)
# ---------------------------------------------------------------------------


def _term_node_cost(op: str, rows: list[int]) -> int:
    if op in ("freq", "col_stat", "pair_hist_inv"):
        return 1
    if op == "lin_mod":
        return max(1, len(rows))
    if op == "prod_mod":
        return 2
    if op in ("quad_lin_mod", "cond_lin_mod"):
        return 3
    if op == "xor_mod":
        return 4
    return 1


def parse_program_v2(obj: Any, p: int) -> list[tuple[tuple, float, int]]:
    """Strictly validate a `capspike03-dsl-v2` JSON program without repair."""
    if not isinstance(obj, dict) or set(obj) != {"terms"}:
        raise ValueError("program must be dict with exact key 'terms'")
    terms = obj["terms"]
    if not isinstance(terms, list) or len(terms) > MAX_TERMS:
        raise ValueError(f"terms must be list of len <= {MAX_TERMS}")

    seen = set()
    out = []
    total_nodes = 0
    for t in terms:
        if not isinstance(t, dict):
            raise ValueError("term must be dict")
        # Allow compact omission of coeffs=[] for ops that don't use coeffs, but disallow unknown keys
        extra = set(t) - {"op", "rows", "coeffs", "value", "weight"}
        if extra or not {"op", "rows", "value", "weight"}.issubset(t):
            raise ValueError(f"invalid term keys: {sorted(t)}")
        op = t["op"]
        rows = t["rows"]
        coeffs = t.get("coeffs", [])
        val = t["value"]
        weight = t["weight"]

        if not isinstance(op, str) or op not in ALLOWED_OPS_V2:
            raise ValueError(f"unknown op: {op!r}")
        if not isinstance(rows, list) or any(type(r) is not int or not 0 <= r < ROWS for r in rows):
            raise ValueError("invalid rows")
        if len(set(rows)) != len(rows):
            raise ValueError("duplicate row index in term")
        if not isinstance(coeffs, list) or any(type(c) is not int for c in coeffs):
            raise ValueError("coeffs must be list of ints")
        if type(val) is not int:
            raise ValueError("value must be int")
        if type(weight) not in (int, float) or not math.isfinite(weight) or not -16.0 <= float(weight) <= 16.0:
            raise ValueError("invalid weight")

        if op == "freq":
            if rows or coeffs or not 0 <= val < p:
                raise ValueError("freq requires rows=[], coeffs=[], 0<=value<p")
        elif op == "lin_mod":
            if not (1 <= len(rows) <= 4) or rows != sorted(rows):
                raise ValueError("lin_mod requires 1..4 strictly sorted rows")
            if len(coeffs) != len(rows) or any(not 1 <= c < p for c in coeffs):
                raise ValueError("lin_mod requires len(coeffs)==len(rows) with 1<=c<p")
            if not 0 <= val < p:
                raise ValueError("lin_mod requires 0<=value<p")
        elif op == "prod_mod":
            if len(rows) != 2 or rows[0] >= rows[1] or coeffs or not 0 <= val < p:
                raise ValueError("prod_mod requires 2 sorted rows, coeffs=[], 0<=value<p")
        elif op == "quad_lin_mod":
            if len(rows) != 3 or rows[0] >= rows[1] or coeffs or not 0 <= val < p:
                raise ValueError("quad_lin_mod requires 3 distinct rows with rows[0]<rows[1], coeffs=[], 0<=value<p")
        elif op == "cond_lin_mod":
            if len(rows) != 3 or len(coeffs) != 4:
                raise ValueError("cond_lin_mod requires rows=[g,a,b] and coeffs=[t_lo,t_hi,ca,cb]")
            t_lo, t_hi, ca, cb = coeffs
            if not (0 <= t_lo <= t_hi < p) or not (1 <= ca < p) or not (1 <= cb < p) or not (0 <= val < p):
                raise ValueError("invalid cond_lin_mod thresholds/coeffs/value")
        elif op == "xor_mod":
            if len(rows) != 4 or rows[0] >= rows[1] or rows[2] >= rows[3] or len(coeffs) != 2:
                raise ValueError("xor_mod requires rows=[a,b,c,d] (a<b,c<d) and coeffs=[v1,v2]")
            if any(not 0 <= c < p for c in coeffs) or val not in (0, 1):
                raise ValueError("invalid xor_mod coeffs or value")
        elif op == "col_stat":
            if rows or len(coeffs) != 1 or coeffs[0] not in (0, 1, 2, 3, 4, 5):
                raise ValueError("col_stat requires rows=[], coeffs=[stat_id in 0..5]")
            sid = coeffs[0]
            if sid in (0, 1) and not (1 <= val <= p):
                raise ValueError("col_stat unique_count requires 1<=value<=p")
            if sid == 2 and not (1 <= val <= ROWS):
                raise ValueError("col_stat mode_count requires 1<=value<=ROWS")
            if sid in (3, 4) and not (0 <= val < p):
                raise ValueError("col_stat sum/sum_sq mod p requires 0<=value<p")
            if sid == 5 and val != 0:
                raise ValueError("col_stat b_eq_frac requires value=0")
        elif op == "pair_hist_inv":
            if rows or coeffs or not (-1 <= val < p):
                raise ValueError("pair_hist_inv requires rows=[], coeffs=[], -1<=value<p")

        node_cost = _term_node_cost(op, rows)
        total_nodes += node_cost
        if total_nodes > MAX_AST_NODES:
            raise ValueError(f"total AST nodes {total_nodes} exceeds {MAX_AST_NODES}")

        key = (op, tuple(rows), tuple(coeffs), val)
        if key in seen:
            raise ValueError("duplicate feature term")
        seen.add(key)
        out.append((key, float(weight), node_cost))
    return out


def eval_feature_v2(C: np.ndarray, b: np.ndarray, p: int, key: tuple) -> np.ndarray:
    """Evaluate a single `capspike03-dsl-v2` feature over all columns of C (shape [ROWS, n])."""
    op, rows, coeffs, val = key
    if op == "freq":
        return (C == val).mean(axis=0)
    if op == "lin_mod":
        acc = np.zeros(C.shape[1], dtype=np.int64)
        for r, c in zip(rows, coeffs, strict=True):
            acc = (acc + c * C[r]) % p
        return (acc == val).astype(float)
    if op == "prod_mod":
        return (((C[rows[0]] * C[rows[1]]) % p) == val).astype(float)
    if op == "quad_lin_mod":
        return (((C[rows[0]] * C[rows[1]] + C[rows[2]]) % p) == val).astype(float)
    if op == "cond_lin_mod":
        g, a, b_row = rows
        t_lo, t_hi, ca, cb = coeffs
        gate = (C[g] >= t_lo) & (C[g] <= t_hi)
        rel = (((ca * C[a] + cb * C[b_row]) % p) == val)
        return (gate & rel).astype(float)
    if op == "xor_mod":
        a, b_r, c, d = rows
        v1, v2 = coeffs
        r1 = ((C[b_r] - C[a]) % p) == v1
        r2 = ((C[d] - C[c]) % p) == v2
        x = np.logical_xor(r1, r2)
        return (x if val == 1 else ~x).astype(float)
    if op == "col_stat":
        sid = coeffs[0]
        if sid in (0, 1):
            # Number of unique residues per column
            present = np.stack([(C == r).any(axis=0) for r in range(p)], axis=0).sum(axis=0)
            return (present == val).astype(float) if sid == 0 else (present <= val).astype(float)
        if sid == 2:
            counts = np.stack([(C == r).sum(axis=0) for r in range(p)], axis=0)
            return (counts.max(axis=0) >= val).astype(float)
        if sid == 3:
            return ((C.sum(axis=0) % p) == val).astype(float)
        if sid == 4:
            return (((C * C).sum(axis=0) % p) == val).astype(float)
        if sid == 5:
            return (C == b[:, None]).mean(axis=0)
    if op == "pair_hist_inv":
        # Row-permutation invariant pairwise histogram
        n_pairs = ROWS * (ROWS - 1) // 2
        if val == -1:
            # Fraction of unordered row pairs with equal values
            counts = np.stack([(C == r).sum(axis=0) for r in range(p)], axis=0)
            eq_pairs = (counts * (counts - 1) // 2).sum(axis=0)
            return eq_pairs / float(n_pairs)
        else:
            # Fraction of unordered row pairs summing to val mod p
            counts = np.stack([(C == r).sum(axis=0) for r in range(p)], axis=0)
            pair_hits = np.zeros(C.shape[1], dtype=np.float64)
            for r1 in range(p):
                r2 = (val - r1) % p
                if r1 < r2:
                    pair_hits += counts[r1] * counts[r2]
                elif r1 == r2:
                    pair_hits += counts[r1] * (counts[r1] - 1) / 2.0
            return pair_hits / float(n_pairs)
    raise ValueError(f"unsupported op {op!r}")


def scores_v2(task: dict[str, Any], program: dict[str, Any]) -> np.ndarray:
    C = np.asarray(task["C"], dtype=np.int64)
    b = np.asarray(task["b"], dtype=np.int64)
    p = int(task["p"])
    s = np.zeros(C.shape[1], dtype=np.float64)
    for key, weight, _ in parse_program_v2(program, p):
        s += weight * eval_feature_v2(C, b, p, key)
    return s


def build_program_v2(keys: list[tuple], weights: list[float] | np.ndarray) -> dict[str, Any]:
    w = np.asarray(weights, dtype=float)
    if len(w):
        scale = min(1.0, 16.0 / max(1.0, float(np.max(np.abs(w)))))
        w = w * scale
    terms = []
    for (op, rows, coeffs, val), wt in zip(keys, w, strict=True):
        term = {"op": op, "rows": list(rows), "coeffs": list(coeffs), "value": int(val), "weight": round(float(wt), 4)}
        terms.append(term)
    return {"terms": terms}


def v1_to_v2_program(v1_prog: dict[str, Any], p: int) -> dict[str, Any]:
    """Convert a `capspike03-v1` program to an exactly equivalent `capspike03-dsl-v2` program."""
    terms = []
    for key, wt in gym.parse_program(v1_prog, p):
        op, rows, val = key
        if op == "freq":
            terms.append({"op": "freq", "rows": [], "coeffs": [], "value": int(val), "weight": round(float(wt), 4)})
        elif op == "pair_diff":
            # (C[b] - C[a]) % p == val  <=>  ((p-1)*C[a] + 1*C[b]) % p == val
            terms.append({"op": "lin_mod", "rows": list(rows), "coeffs": [p - 1, 1], "value": int(val), "weight": round(float(wt), 4)})
        elif op == "triple_sum":
            # (C[c] - C[a] - C[b]) % p == val  (re-sort rows so rows are strictly sorted!)
            a, b_r, c = rows
            pairs = sorted([(a, p - 1), (b_r, p - 1), (c, 1)], key=lambda x: x[0])
            terms.append({
                "op": "lin_mod",
                "rows": [x[0] for x in pairs],
                "coeffs": [x[1] for x in pairs],
                "value": int(val),
                "weight": round(float(wt), 4),
            })
    return {"terms": terms}


# ---------------------------------------------------------------------------
# World generator (`capspike03-v2`) with fresh evaluator salt & confirmation seal
# ---------------------------------------------------------------------------


def make_world_v2(
    split: str,
    index: int,
    *,
    salt: str = PUBLIC_FIXTURE_SALT,
    confirmation_authorized: bool = False,
    query_start: int = 0,
) -> dict[str, Any]:
    if type(query_start) is not int or not 0 <= query_start <= 508:
        raise ValueError("query_start outside bounded development stream")
    if split == "confirmation" and query_start != 0:
        raise PermissionError("No confirmation stream extension")
    if split == "confirmation":
        if not confirmation_authorized:
            raise PermissionError("Confirmation worlds remain sealed (confirmation_authorized=false)")
        count, p, support_n, query_n = 28, 7, 24, 48
    else:
        count, p, support_n, query_n = V2_SPLITS[split]
    if type(index) is not int or not 0 <= index < count:
        raise ValueError(f"unregistered world index {index} for split {split}")

    root = f"capspike03-v2/{salt}/{split}/{index}"
    ep_id = _opaque_id(salt, split, index)
    rng = _rng(root)
    family = V2_FAMILIES[index % len(V2_FAMILIES)]
    perm = list(range(ROWS))
    rng.shuffle(perm)

    # Family-specific latent parameters
    lin_pairs = [sorted(perm[2 * i : 2 * i + 2]) for i in range(4)]
    # Non-difference coefficients: ensure c1 != (p - c0) % p so pair_diff cannot represent it!
    lin_coeffs = []
    lin_vals = []
    for _ in lin_pairs:
        c0 = 1
        bad = (p - c0) % p
        choices = [c for c in range(1, p) if c != bad]
        c1 = rng.choice(choices)
        lin_coeffs.append((c0, c1))
        lin_vals.append(rng.randrange(p))

    quad_triples = [(min(perm[3 * i], perm[3 * i + 1]), max(perm[3 * i], perm[3 * i + 1]), perm[3 * i + 2]) for i in range(4)]
    quad_vals = [rng.randrange(p) for _ in quad_triples]

    # Conditional gate: 2 disjoint 5-row blocks (gate, a, b, d, e)
    gate_blocks = [perm[:5], perm[5:10]]
    gate_split = (p - 1) // 2
    gate_rules = []
    for _ in gate_blocks:
        ca1, cb1 = rng.randrange(1, p), rng.randrange(1, p)
        ca2, cb2 = rng.randrange(1, p), rng.randrange(1, p)
        v1, v2 = rng.randrange(p), rng.randrange(p)
        gate_rules.append((ca1, cb1, v1, ca2, cb2, v2))

    # Distractor shift: 2 spurious pair_diff blocks + 3 true lin_mod blocks
    dist_spurious = [sorted(perm[0:2]), sorted(perm[2:4])]
    dist_spurious_vals = [rng.randrange(p) for _ in dist_spurious]
    dist_true = [sorted(perm[4:6]), sorted(perm[6:8]), sorted(perm[8:10])]
    dist_true_coeffs = [(1, rng.choice([c for c in range(1, p) if c != p - 1])) for _ in dist_true]
    dist_true_vals = [rng.randrange(p) for _ in dist_true]

    # Sparse multi-mechanism: 1 lin_mod + 1 prod_mod + 1 col_stat sum_mod + 1 quad_lin_mod
    mm_lin = sorted(perm[0:2])
    mm_lin_c = (1, rng.choice([c for c in range(1, p) if c != p - 1]))
    mm_lin_v = rng.randrange(p)
    mm_prod = sorted(perm[2:4])
    mm_prod_v = rng.randrange(1, p)  # nonzero product so non-trivial
    mm_quad = (min(perm[4], perm[5]), max(perm[4], perm[5]), perm[6])
    mm_quad_v = rng.randrange(p)
    mm_sum_v = rng.randrange(p)

    # Row-layout-shift: invariant column sum_mod + sum_sq_mod (survives arbitrary per-task row permutations!)
    rls_sum_v = rng.randrange(p)
    rls_sumsq_v = rng.randrange(p)
    # Build distinct row permutations for support, calibration, and query so fixed-row features visibly break on cal & query
    perm_sup = list(range(ROWS))
    rng.shuffle(perm_sup)
    perm_cal = list(range(ROWS))
    rng.shuffle(perm_cal)
    perm_qry = list(range(ROWS))
    rng.shuffle(perm_qry)

    def _sample_task(part: str, j: int, n: int) -> dict[str, Any]:
        s = _rng(f"{root}/{part}/{j}")
        k = n // 4
        chosen = sorted(s.sample(range(n), k))
        active = set(chosen)
        C = [[s.randrange(p) for _ in range(n)] for _ in range(ROWS)]

        for col in range(n):
            is_act = col in active
            if family == "unknown_lin_mod" and is_act:
                for (r0, r1), (c0, c1), val in zip(lin_pairs, lin_coeffs, lin_vals, strict=True):
                    if s.random() < 0.85:
                        inv_c1 = pow(c1, -1, p)
                        C[r1][col] = ((val - c0 * C[r0][col]) * inv_c1) % p

            elif family == "higher_order_quad" and is_act:
                for (a, b_r, c), val in zip(quad_triples, quad_vals, strict=True):
                    if s.random() < 0.85:
                        C[c][col] = (val - C[a][col] * C[b_r][col]) % p

            elif family == "conditional_gate" and is_act:
                for (g, a, b_r, d, e), (ca1, cb1, v1, ca2, cb2, v2) in zip(gate_blocks, gate_rules, strict=True):
                    if s.random() < 0.90:
                        if C[g][col] <= gate_split:
                            C[b_r][col] = ((v1 - ca1 * C[a][col]) * pow(cb1, -1, p)) % p
                        else:
                            C[e][col] = ((v2 - ca2 * C[d][col]) * pow(cb2, -1, p)) % p

            elif family == "distractor_shift":
                # Spurious distractor strongly active in support, absent/inverted in calibration & query!
                if part == "support" and is_act:
                    for (r0, r1), v_sp in zip(dist_spurious, dist_spurious_vals, strict=True):
                        if s.random() < 0.92:
                            C[r1][col] = (C[r0][col] + v_sp) % p
                elif part in ("calibration", "query") and (not is_act):
                    # Flip distractor onto inactive columns slightly so overfitting distractor actively hurts cal/query
                    for (r0, r1), v_sp in zip(dist_spurious, dist_spurious_vals, strict=True):
                        if s.random() < 0.35:
                            C[r1][col] = (C[r0][col] + v_sp) % p
                # Moderate true invariant across ALL parts (support, calibration, query)
                if is_act:
                    for (r0, r1), (c0, c1), val in zip(dist_true, dist_true_coeffs, dist_true_vals, strict=True):
                        if s.random() < 0.72:
                            C[r1][col] = ((val - c0 * C[r0][col]) * pow(c1, -1, p)) % p

            elif family == "sparse_multi_mech" and is_act:
                if s.random() < 0.65:
                    C[mm_lin[1]][col] = ((mm_lin_v - mm_lin_c[0] * C[mm_lin[0]][col]) * pow(mm_lin_c[1], -1, p)) % p
                if s.random() < 0.65:
                    a_val = s.randrange(1, p)
                    C[mm_prod[0]][col] = a_val
                    C[mm_prod[1]][col] = (mm_prod_v * pow(a_val, -1, p)) % p
                if s.random() < 0.65:
                    C[mm_quad[2]][col] = (mm_quad_v - C[mm_quad[0]][col] * C[mm_quad[1]][col]) % p
                if s.random() < 0.70:
                    # Adjust row perm[11] so column sum mod p == mm_sum_v
                    rem_row = perm[11]
                    cur_sum = sum(C[r][col] for r in range(ROWS) if r != rem_row) % p
                    C[rem_row][col] = (mm_sum_v - cur_sum) % p

            elif family == "row_layout_shift" and is_act:
                # Enforce BOTH a decoy fixed-row relation (broken by layout shift!) AND true row-permutation-invariant column statistics
                # True invariant: column sum mod p == rls_sum_v AND mode frequency >= 5 (or sum_sq mod p == rls_sumsq_v)
                if s.random() < 0.85:
                    # Set 5 random rows to a shared residue (shifts per col so fixed rows fail, mode_count >= 5 survives!)
                    dom = s.randrange(p)
                    pick = s.sample(range(ROWS), 5)
                    for r in pick:
                        C[r][col] = dom
                if s.random() < 0.85:
                    # Fix last untouched row so column sum mod p == rls_sum_v
                    adj_r = s.randrange(ROWS)
                    cur_s = sum(C[r][col] for r in range(ROWS) if r != adj_r) % p
                    C[adj_r][col] = (rls_sum_v - cur_s) % p
                # Add a part-specific fixed-row decoy ONLY in support so fixed-row learners overfit support
                if part == "support" and s.random() < 0.75:
                    C[perm_sup[1]][col] = (C[perm_sup[0]][col] + 1) % p

        # For row_layout_shift, apply part-specific row permutation to matrix C
        if family == "row_layout_shift":
            p_map = perm_sup if part == "support" else (perm_cal if part == "calibration" else perm_qry)
            C = [C[r] for r in p_map]

        b = [sum(row[j] for j in chosen) % p for row in C]
        task = {"C": C, "b": b, "p": p, "k": k}
        mask = "".join("1" if j in active else "0" for j in range(n))
        return {"task": task, "mask": mask}

    return {
        "root": root,
        "episode_id": ep_id,
        "family": family,
        "split": split,
        "support": [_sample_task("support", j, support_n) for j in range(6)],
        "calibration": [_sample_task("calibration", j, support_n) for j in range(2)],
        "query": [_sample_task("query", j, query_n) for j in range(query_start, query_start + 4)],
    }


def packet_v2(w: dict[str, Any]) -> dict[str, Any]:
    """Opaque packet-only view: omits root, family, split, seeds, and query tasks."""
    return {
        "schema": "capspike03-discovery-v2",
        "episode_id": w["episode_id"],
        "rows": ROWS,
        "support": w["support"],
        "calibration": w["calibration"],
        "limits": {
            "max_terms": MAX_TERMS,
            "max_ast_nodes": MAX_AST_NODES,
            "ops": list(ALLOWED_OPS_V2),
            "max_abs_weight": 16,
            "ranking": "descending; ties by column index",
        },
    }


# ---------------------------------------------------------------------------
# Evaluation (exact same 100ms deadline & ordered search as capspike03-v1)
# ---------------------------------------------------------------------------


def evaluate_v2(w: dict[str, Any], program: dict[str, Any]) -> dict[str, Any]:
    p = int(w["support"][0]["task"]["p"])
    terms = parse_program_v2(program, p)
    node_count = sum(t[2] for t in terms)
    rows = []
    for ex in w["query"]:
        t = ex["task"]
        start = time.perf_counter_ns()
        s = scores_v2(t, program)
        order = np.argsort(-s, kind="stable")
        top, solved = gym.ordered_search(t, order, start + BUDGET_NS)
        elapsed = time.perf_counter_ns() - start
        rows.append({
            "task_sha256": gym.digest(t),
            "top": int(top and elapsed <= BUDGET_NS),
            "solved": int(solved and elapsed <= BUDGET_NS),
            "late_valid": int(solved and elapsed > BUDGET_NS),
            "elapsed_ns": elapsed,
            "auc": gym.auc(s, gym.labels(ex["mask"])),
        })
    return {
        "program_sha256": gym.digest(program),
        "terms": len(terms),
        "ast_nodes": node_count,
        "program_bytes": len(gym.canonical(program).encode("utf-8")),
        "query": rows,
    }


# ---------------------------------------------------------------------------
# Strongest equal-information analytical baseline permitted the FULL v2 DSL
# ---------------------------------------------------------------------------


def catalog_v2_base(p: int) -> list[tuple]:
    """Base & pairwise/invariant candidate features for v2 analytical discovery."""
    keys: list[tuple] = []
    # 1. Row-layout-invariant statistics (always compact, <= 3*p + 15 features)
    for v in range(p):
        keys.append(("freq", (), (), v))
        keys.append(("col_stat", (), (3,), v))  # sum_mod
        keys.append(("col_stat", (), (4,), v))  # sum_sq_mod
        keys.append(("pair_hist_inv", (), (), v))
    keys.append(("pair_hist_inv", (), (), -1))
    keys.append(("col_stat", (), (5,), 0))  # b_eq_frac
    for v in range(1, p + 1):
        keys.append(("col_stat", (), (0,), v))
        keys.append(("col_stat", (), (1,), v))
    for v in range(3, 8):
        keys.append(("col_stat", (), (2,), v))  # mode_count >= v

    # 2. All 2-row lin_mod with arbitrary coefficients (c0=1, c1 in 1..p-1) & prod_mod
    for a, b_r in itertools.combinations(range(ROWS), 2):
        for c1 in range(1, p):
            for v in range(p):
                keys.append(("lin_mod", (a, b_r), (1, c1), v))
        for v in range(p):
            keys.append(("prod_mod", (a, b_r), (), v))
    return keys


def catalog_v2_higher_order(p: int) -> list[tuple]:
    """Higher-order nonlinear quadratic triples (`quad_lin_mod`) over all 12 rows."""
    keys: list[tuple] = []
    for i, j, k in itertools.combinations(range(ROWS), 3):
        for a, b_r, c in ((i, j, k), (i, k, j), (j, k, i)):
            for v in range(p):
                keys.append(("quad_lin_mod", (a, b_r, c), (), v))
    return keys


def _vectorized_scan_keys(
    sup_C: list[np.ndarray],
    sup_b: list[np.ndarray],
    y_sup: np.ndarray,
    cal_C: list[np.ndarray],
    cal_b: list[np.ndarray],
    cal_ys: list[np.ndarray],
    p: int,
    keys: list[tuple],
    *,
    use_cal_filter: bool = True,
) -> list[tuple[float, float, float, tuple]]:
    """Fast vectorized scanner returning `(score, sup_eff, cal_auc, key)` sorted descending."""
    y_pos = y_sup
    y_neg = ~y_sup
    scored = []
    for key in keys:
        vals_s = np.concatenate([eval_feature_v2(C, b, p, key) for C, b in zip(sup_C, sup_b, strict=True)])
        sd = float(vals_s.std()) + 1e-5
        eff = float((vals_s[y_pos].mean() - vals_s[y_neg].mean()) / sd)
        if abs(eff) < 0.12:
            continue
        if use_cal_filter:
            cal_aucs = []
            for C, b, yc in zip(cal_C, cal_b, cal_ys, strict=True):
                vc = eval_feature_v2(C, b, p, key)
                cal_aucs.append(gym.auc(vc if eff >= 0 else -vc, yc))
            c_auc = float(statistics.mean(cal_aucs))
            # Rank by calibration-consistent score so spurious support distractors are pruned!
            rank_score = (c_auc - 0.5) * 2.0 + 0.25 * min(1.5, abs(eff))
        else:
            c_auc = 0.5
            rank_score = abs(eff)
        scored.append((rank_score, eff, c_auc, key))
    scored.sort(key=lambda x: -x[0])
    return scored


def discover_v2(
    public: dict[str, Any],
    mode: str = "greedy_compositional",
    *,
    cal_abstain_thresh: float = 0.58,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Equal-information analytical baselines on `capspike03-v2`.

    Modes:
      - `v1_sparse`: original `gym.discover(public, 'sparse')` converted to v2 syntax (control)
      - `single_scan`: best single v2 feature (base + quad)
      - `greedy_compositional`: strongest equal-information v2 baseline (scans base + quad_lin_mod +
        targeted cond_lin_mod over top correlated triples, prunes distractors via calibration,
        fits regularized ridge over widths {0,1,2,4,6,8,12} within AST node budget <= 32, abstains on null)
      - `shuffled`: support-label permutation negative control
    """
    p = int(public["support"][0]["task"]["p"])
    if mode == "v1_sparse":
        v1_p = gym.discover(public, "sparse")
        return v1_to_v2_program(v1_p, p), {"candidates_evaluated": len(gym.catalog(p))}

    rng = _rng(gym.digest(public) + "|v2sham")
    sup_C = [np.asarray(ex["task"]["C"], dtype=np.int64) for ex in public["support"]]
    sup_b = [np.asarray(ex["task"]["b"], dtype=np.int64) for ex in public["support"]]
    sup_ys = []
    for ex in public["support"]:
        y = gym.labels(ex["mask"])
        if mode == "shuffled":
            perm = list(range(len(y)))
            rng.shuffle(perm)
            y = y[perm]
        sup_ys.append(y)
    y_sup = np.concatenate(sup_ys)

    cal_C = [np.asarray(ex["task"]["C"], dtype=np.int64) for ex in public["calibration"]]
    cal_b = [np.asarray(ex["task"]["b"], dtype=np.int64) for ex in public["calibration"]]
    cal_ys = [gym.labels(ex["mask"]) for ex in public["calibration"]]

    # Fast vectorized scan of base + higher-order quad_lin_mod
    base_keys = catalog_v2_base(p)
    quad_keys = catalog_v2_higher_order(p)
    cands_eval = len(base_keys) + len(quad_keys)

    # Batch-compute base & quad support effects quickly using NumPy matrices
    sup_C_cat = np.concatenate(sup_C, axis=1)  # [ROWS, N_sup]
    sup_b_list = sup_b
    cal_C_list = cal_C
    y_pos_mask = y_sup
    y_neg_mask = ~y_sup

    # Fast screen for quad_lin_mod without Python-loop concat overhead
    all_scored: list[tuple[float, float, float, tuple]] = []
    # 1. Base keys (small count ~ 1,500)
    all_scored.extend(_vectorized_scan_keys(sup_C, sup_b_list, y_sup, cal_C_list, cal_b, cal_ys, p, base_keys))

    # 2. Fast matrix screen for quad_lin_mod on concatenated support matrix
    n_pos = float(y_pos_mask.sum())
    n_neg = float(y_neg_mask.sum())
    quad_hits = []
    for a, b_r in itertools.combinations(range(ROWS), 2):
        ab = (sup_C_cat[a] * sup_C_cat[b_r]) % p
        for c in range(ROWS):
            if c == a or c == b_r:
                continue
            vals = (ab + sup_C_cat[c]) % p
            for v in range(p):
                ind = (vals == v)
                pm = float(ind[y_pos_mask].sum()) / n_pos
                nm = float(ind[y_neg_mask].sum()) / n_neg
                gap = pm - nm
                if abs(gap) >= 0.14:
                    quad_hits.append((abs(gap), gap, ("quad_lin_mod", (a, b_r, c), (), v)))
    quad_hits.sort(key=lambda x: -x[0])
    # Evaluate top 64 quad hits on calibration
    for _, gap, key in quad_hits[:64]:
        cal_aucs = []
        for C, b, yc in zip(cal_C_list, cal_b, cal_ys, strict=True):
            vc = eval_feature_v2(C, b, p, key)
            cal_aucs.append(gym.auc(vc if gap >= 0 else -vc, yc))
        c_auc = float(statistics.mean(cal_aucs))
        rank_score = (c_auc - 0.5) * 2.0 + 0.25 * min(1.5, abs(gap) * 2.5)
        all_scored.append((rank_score, gap * 2.5, c_auc, key))

    # 3. Conditional gated rules (`cond_lin_mod`): screen both lower half [0..mid] and upper half [mid+1..p-1]
    if mode in ("greedy_compositional", "shuffled"):
        mid = (p - 1) // 2
        gate_ranges = [(0, mid), (mid + 1, p - 1)]
        cond_hits = []
        # Screen across all gate rows g and pairs (a, b) with coeffs (1, cb)
        for g in range(ROWS):
            Cg = sup_C_cat[g]
            for t_lo, t_hi in gate_ranges:
                gmask = (Cg >= t_lo) & (Cg <= t_hi)
                g_pos = gmask & y_pos_mask
                g_neg = gmask & y_neg_mask
                if int(g_pos.sum()) < 4:
                    continue
                for a, b_r in itertools.combinations(range(ROWS), 2):
                    if a == g or b_r == g:
                        continue
                    Ca, Cb = sup_C_cat[a], sup_C_cat[b_r]
                    for cb in range(1, p):
                        lin = (Ca + cb * Cb) % p
                        cands_eval += p
                        for v in range(p):
                            hit = gmask & (lin == v)
                            pm = float(hit[y_pos_mask].sum()) / n_pos
                            nm = float(hit[y_neg_mask].sum()) / n_neg
                            gap = pm - nm
                            if abs(gap) >= 0.14:
                                cond_hits.append((abs(gap), gap, ("cond_lin_mod", (g, a, b_r), (t_lo, t_hi, 1, cb), v)))
        cond_hits.sort(key=lambda x: -x[0])
        for _, gap, key in cond_hits[:64]:
            cal_aucs = []
            for C, b, yc in zip(cal_C_list, cal_b, cal_ys, strict=True):
                vc = eval_feature_v2(C, b, p, key)
                cal_aucs.append(gym.auc(vc if gap >= 0 else -vc, yc))
            c_auc = float(statistics.mean(cal_aucs))
            rank_score = (c_auc - 0.5) * 2.0 + 0.25 * min(1.5, abs(gap) * 2.5)
            all_scored.append((rank_score, gap * 2.5, c_auc, key))

    all_scored.sort(key=lambda x: -x[0])
    # Deduplicate candidate keys preserving top rank
    dedup_keys = []
    seen_k = set()
    for _, _, _, k in all_scored:
        if k not in seen_k:
            seen_k.add(k)
            dedup_keys.append(k)
        if len(dedup_keys) >= 48:
            break

    if not dedup_keys:
        return {"terms": []}, {"candidates_evaluated": cands_eval, "cal_auc": 0.5}

    if mode == "single_scan":
        best_k = dedup_keys[0]
        # Compute sign from support
        vs = np.concatenate([eval_feature_v2(C, b, p, best_k) for C, b in zip(sup_C, sup_b_list, strict=True)])
        sign = 1.0 if float(vs[y_pos_mask].mean() - vs[y_neg_mask].mean()) >= 0 else -1.0
        prog = build_program_v2([best_k], [sign])
        cal = float(statistics.mean(gym.auc(scores_v2(ex["task"], prog), gym.labels(ex["mask"])) for ex in public["calibration"]))
        if cal < cal_abstain_thresh:
            return {"terms": []}, {"candidates_evaluated": cands_eval, "cal_auc": 0.5}
        return prog, {"candidates_evaluated": cands_eval, "cal_auc": round(cal, 4)}

    # Greedy forward-stagewise compositional selection respecting MAX_TERMS & MAX_AST_NODES
    X_sup = np.stack(
        [np.concatenate([eval_feature_v2(C, b, p, k) for C, b in zip(sup_C, sup_b_list, strict=True)]) for k in dedup_keys],
        axis=1,
    )
    mean = X_sup.mean(0)
    sd = X_sup.std(0) + 1e-5
    Z_sup = (X_sup - mean) / sd
    target = y_sup.astype(float) - y_sup.mean()

    selected: list[int] = []
    used_nodes = 0
    best_overall = (0.5, 0, {"terms": []})  # (cal_auc, -terms, program)

    for step in range(min(MAX_TERMS, len(dedup_keys))):
        best_step = None
        for idx, k in enumerate(dedup_keys):
            if idx in selected:
                continue
            ncost = _term_node_cost(k[0], list(k[1]))
            if used_nodes + ncost > MAX_AST_NODES:
                continue
            trial = selected + [idx]
            A = Z_sup[:, trial]
            wts = np.linalg.solve(A.T @ A + np.eye(len(trial)) * 4.0, A.T @ target) / sd[trial]
            prog = build_program_v2([dedup_keys[i] for i in trial], wts)
            cal = float(statistics.mean(gym.auc(scores_v2(ex["task"], prog), gym.labels(ex["mask"])) for ex in public["calibration"]))
            cand = (cal, -len(trial), idx, ncost, prog)
            if best_step is None or cand[:2] > best_step[:2]:
                best_step = cand
        if best_step is None:
            break
        cal, neg_len, idx, ncost, prog = best_step
        selected.append(idx)
        used_nodes += ncost
        if (cal, neg_len) > best_overall[:2]:
            best_overall = (cal, neg_len, prog)
        # Early stop if calibration AUROC saturated
        if cal >= 0.999:
            break

    best_cal, _, best_prog = best_overall
    if best_cal < cal_abstain_thresh:
        return {"terms": []}, {"candidates_evaluated": cands_eval, "cal_auc": round(best_cal, 4), "abstained": True}
    return best_prog, {"candidates_evaluated": cands_eval, "cal_auc": round(best_cal, 4), "abstained": False}


# ---------------------------------------------------------------------------
# Bounded read-only tool interface for v2 (`BoundedDiscoveryToolsV2`)
# ---------------------------------------------------------------------------


class BoundedDiscoveryToolsV2:
    """Equal-DSL read-only tool interface for `capspike03-v2` (strictly support + calibration)."""

    def __init__(self, public_packet: dict[str, Any], *, max_calls: int = 8):
        self.public = public_packet
        self.p = int(public_packet["support"][0]["task"]["p"])
        self.rows = int(public_packet["rows"])
        self.max_calls = int(max_calls)
        self.calls_used = 0
        self.candidates_evaluated = 0
        self.tool_time_ns = 0
        self.trace: list[dict[str, Any]] = []

        self._sup_C = [np.asarray(ex["task"]["C"], dtype=np.int64) for ex in public_packet["support"]]
        self._sup_b = [np.asarray(ex["task"]["b"], dtype=np.int64) for ex in public_packet["support"]]
        self._sup_y = [gym.labels(ex["mask"]) for ex in public_packet["support"]]
        self._cal_C = [np.asarray(ex["task"]["C"], dtype=np.int64) for ex in public_packet["calibration"]]
        self._cal_b = [np.asarray(ex["task"]["b"], dtype=np.int64) for ex in public_packet["calibration"]]
        self._cal_y = [gym.labels(ex["mask"]) for ex in public_packet["calibration"]]
        self._y_all = np.concatenate(self._sup_y)
        self._sup_C_cat = np.concatenate(self._sup_C, axis=1)

    def _score_key(self, key: tuple) -> dict[str, Any]:
        vs = np.concatenate([eval_feature_v2(C, b, self.p, key) for C, b in zip(self._sup_C, self._sup_b, strict=True)])
        pos = float(vs[self._y_all].mean())
        neg = float(vs[~self._y_all].mean())
        sd = float(vs.std()) + 1e-5
        eff = (pos - neg) / sd
        cal_aucs = [
            gym.auc(eval_feature_v2(C, b, self.p, key) * (1.0 if eff >= 0 else -1.0), yc)
            for C, b, yc in zip(self._cal_C, self._cal_b, self._cal_y, strict=True)
        ]
        cal_vals = np.concatenate([eval_feature_v2(C, b, self.p, key) for C, b in zip(self._cal_C, self._cal_b, strict=True)])
        yc_all = np.concatenate(self._cal_y)
        cal_gap = float(cal_vals[yc_all].mean() - cal_vals[~yc_all].mean())
        return {
            "op": key[0],
            "rows": list(key[1]),
            "coeffs": list(key[2]),
            "value": key[3],
            "sup_eff": round(eff, 3),
            "sup_gap": round(pos - neg, 3),
            "cal_gap": round(cal_gap, 3),
            "cal_auc": round(float(statistics.mean(cal_aucs)), 3),
        }

    def call(self, tool_name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        args = args or {}
        if self.calls_used >= self.max_calls:
            return {"error": f"tool_budget_exhausted (max_calls={self.max_calls})"}
        self.calls_used += 1
        t0 = time.perf_counter_ns()
        try:
            if tool_name == "scan_family":
                fam = str(args.get("family", ""))
                top_k = max(1, min(12, int(args.get("top_k", 8))))
                if fam == "invariants":
                    keys = [k for k in catalog_v2_base(self.p) if k[0] in ("freq", "col_stat", "pair_hist_inv")]
                    self.candidates_evaluated += len(keys)
                    scored = _vectorized_scan_keys(self._sup_C, self._sup_b, self._y_all, self._cal_C, self._cal_b, self._cal_y, self.p, keys)
                    top = [self._score_key(k) for _, _, _, k in scored[:top_k]]
                elif fam == "lin_mod":
                    keys = [k for k in catalog_v2_base(self.p) if k[0] == "lin_mod"]
                    self.candidates_evaluated += len(keys)
                    scored = _vectorized_scan_keys(self._sup_C, self._sup_b, self._y_all, self._cal_C, self._cal_b, self._cal_y, self.p, keys)
                    top = [self._score_key(k) for _, _, _, k in scored[:top_k]]
                elif fam == "prod_mod":
                    keys = [k for k in catalog_v2_base(self.p) if k[0] == "prod_mod"]
                    self.candidates_evaluated += len(keys)
                    scored = _vectorized_scan_keys(self._sup_C, self._sup_b, self._y_all, self._cal_C, self._cal_b, self._cal_y, self.p, keys)
                    top = [self._score_key(k) for _, _, _, k in scored[:top_k]]
                elif fam == "quad_lin_mod":
                    n_pos = float(self._y_all.sum())
                    n_neg = float((~self._y_all).sum())
                    hits = []
                    for a, b_r in itertools.combinations(range(self.rows), 2):
                        ab = (self._sup_C_cat[a] * self._sup_C_cat[b_r]) % self.p
                        for c in range(self.rows):
                            if c == a or c == b_r:
                                continue
                            vals = (ab + self._sup_C_cat[c]) % self.p
                            self.candidates_evaluated += self.p
                            for v in range(self.p):
                                ind = (vals == v)
                                gap = float(ind[self._y_all].sum()) / n_pos - float(ind[~self._y_all].sum()) / n_neg
                                if abs(gap) >= 0.14:
                                    hits.append((abs(gap), ("quad_lin_mod", (a, b_r, c), (), v)))
                    hits.sort(key=lambda x: -x[0])
                    cand_items = [self._score_key(k) for _, k in hits[:48]]
                    cand_items.sort(key=lambda d: -(d["cal_auc"] - 0.5) * 2.0 - 0.2 * abs(d["sup_eff"]))
                    top = cand_items[:top_k]
                elif fam == "cond_lin_mod":
                    n_pos = float(self._y_all.sum())
                    n_neg = float((~self._y_all).sum())
                    mid = (self.p - 1) // 2
                    hits = []
                    for g in range(self.rows):
                        Cg = self._sup_C_cat[g]
                        for t_lo, t_hi in ((0, mid), (mid + 1, self.p - 1)):
                            gmask = (Cg >= t_lo) & (Cg <= t_hi)
                            if int((gmask & self._y_all).sum()) < 4:
                                continue
                            for a, b_r in itertools.combinations(range(self.rows), 2):
                                if a == g or b_r == g:
                                    continue
                                Ca, Cb = self._sup_C_cat[a], self._sup_C_cat[b_r]
                                for cb in range(1, self.p):
                                    lin = (Ca + cb * Cb) % self.p
                                    self.candidates_evaluated += self.p
                                    for v in range(self.p):
                                        hit = gmask & (lin == v)
                                        gap = float(hit[self._y_all].sum()) / n_pos - float(hit[~self._y_all].sum()) / n_neg
                                        if abs(gap) >= 0.14:
                                            hits.append((abs(gap), ("cond_lin_mod", (g, a, b_r), (t_lo, t_hi, 1, cb), v)))
                    hits.sort(key=lambda x: -x[0])
                    cand_items = [self._score_key(k) for _, k in hits[:48]]
                    cand_items.sort(key=lambda d: -(d["cal_auc"] - 0.5) * 2.0 - 0.2 * abs(d["sup_eff"]))
                    top = cand_items[:top_k]
                else:
                    return {"error": f"unknown family {fam!r}; allowed: invariants, lin_mod, prod_mod, quad_lin_mod, cond_lin_mod"}
                res = {"family": fam, "top": top}
            elif tool_name == "eval_program":
                prog = args.get("program", args)
                parsed = parse_program_v2(prog, self.p)
                sup_a = [gym.auc(scores_v2(ex["task"], prog), gym.labels(ex["mask"])) for ex in self.public["support"]]
                cal_a = [gym.auc(scores_v2(ex["task"], prog), gym.labels(ex["mask"])) for ex in self.public["calibration"]]
                res = {
                    "valid": True,
                    "terms": len(parsed),
                    "ast_nodes": sum(x[2] for x in parsed),
                    "support_auc": round(float(statistics.mean(sup_a)), 4),
                    "calibration_auc": round(float(statistics.mean(cal_a)), 4),
                }
            else:
                res = {"error": f"unknown tool {tool_name!r}"}
        except Exception as exc:
            res = {"error": str(exc)}
        elapsed = time.perf_counter_ns() - t0
        self.tool_time_ns += elapsed
        self.trace.append({"tool": tool_name, "args": args, "elapsed_ns": elapsed, "ok": "error" not in res})
        return res


def benchmark_v2_analytical(salt: str = PUBLIC_FIXTURE_SALT, per_split: int = 14) -> dict[str, Any]:
    """Run all equal-information v2 analytical controls across dev + transfer splits."""
    from phase1_baseline import evaluate_direct_classical, summarize_arm

    splits = ("dev", "transfer_mod", "transfer_size", "transfer_joint")
    worlds = [make_world_v2(sp, i, salt=salt) for sp in splits for i in range(per_split)]
    arms_out = {}
    for mode in ("constant", "v1_sparse", "single_scan", "greedy_compositional", "shuffled", "direct_classical"):
        rows = []
        for w in worlds:
            pub = packet_v2(w)
            t0 = time.perf_counter_ns()
            if mode == "constant":
                prog, meta = {"terms": []}, {"candidates_evaluated": 0}
                ev = evaluate_v2(w, prog)
            elif mode == "direct_classical":
                prog, meta = {"terms": []}, {"candidates_evaluated": 0}
                ev = evaluate_direct_classical(w)
            else:
                prog, meta = discover_v2(pub, mode=mode)
                ev = evaluate_v2(w, prog)
            disc_ns = time.perf_counter_ns() - t0
            rows.append({
                "root": w["episode_id"],
                "family": w["family"],
                "split": w["split"],
                "discovery": {"program": prog, "valid": True, "category": f"v2_{mode}", "discovery_ns": disc_ns, "output_tokens": 0, **meta},
                "eval": ev,
            })
        arms_out[mode] = summarize_arm(rows)
        s = arms_out[mode]
        print(f"[v2 analytical] {mode:22s}: {s['solved']:3d}/{s['queries']} ({s['solve_rate']*100:5.1f}%) AUROC={s['mean_auroc']:.3f} disc={s['median_discovery_ms']:.1f}ms exec={s['median_exec_ms']:.2f}ms", flush=True)
    return {
        "schema": "capspike03-v2-analytical-bench/v1",
        "salt_sha256": hashlib.sha256(salt.encode("utf-8")).hexdigest(),
        "worlds_per_split": per_split,
        "total_worlds": len(worlds),
        "total_queries": len(worlds) * 4,
        "confirmation_authorized": False,
        "arms": arms_out,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-split", type=int, default=14, help="Worlds per split (14 = 2 per family x 4 splits = 56 worlds, 224 queries)")
    ap.add_argument("--salt", type=str, default=PUBLIC_FIXTURE_SALT)
    ap.add_argument("--out", type=str, default="receipts/phase2_v2_analytical_benchmark.json")
    args = ap.parse_args()
    res = benchmark_v2_analytical(salt=args.salt, per_split=args.per_split)
    from pathlib import Path
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[v2 analytical] Saved -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
