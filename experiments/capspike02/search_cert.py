"""CAPSPIKE-02B: Extended search-decision certificate language and independent verifier.

Extends witness.py (capspike02-v1) without modifying it. Independently verifies:
- explicit search decisions (`branch`)
- single-variable modular row propagation (`propagate_row`)
- linear-combination Gaussian elimination propagation (`eliminate_linear`)
- Hamming-budget candidate elimination (`eliminate_budget`, `eliminate_rem1`)
- branch conflict certificates (`conflict_row`, `conflict_linear`, `conflict_weight_zero`)
- sound conflict-driven backtracking (`backtrack`)
- final `sat` witness arrival (exact residue agreement) and `unsat` root refutation

Zero solver calls are made inside `verify_search_certificate`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import witness

SEARCH_CERT_VERSION = "capspike02-search-cert/v1"


def _is_int(x: Any) -> bool:
    return type(x) is int


def _is_int_list(xs: Any, expected_len: int | None = None) -> bool:
    if not isinstance(xs, list):
        return False
    if expected_len is not None and len(xs) != expected_len:
        return False
    return all(_is_int(x) for x in xs)


def _add_col_mod(cur: list[int], col: tuple[int, ...], p: int) -> list[int]:
    return [(a + c) % p for a, c in zip(cur, col, strict=True)]


@dataclass
class _Frame:
    assign: dict[int, int] = field(default_factory=dict)
    cur: list[int] = field(default_factory=list)
    weight: int = 0
    conflict: bool = False
    branch_var: int | None = None
    branch_val: int | None = None

    def clone_for_branch(self, var: int, val: int, col: tuple[int, ...], p: int) -> "_Frame":
        new_assign = dict(self.assign)
        new_assign[var] = val
        new_cur = _add_col_mod(self.cur, col, p) if val == 1 else list(self.cur)
        return _Frame(
            assign=new_assign,
            cur=new_cur,
            weight=self.weight + val,
            conflict=False,
            branch_var=var,
            branch_val=val,
        )


def _linear_combination(
    C: list[list[int]],
    b: list[int],
    cur: list[int],
    p: int,
    coeffs: Any,
    n: int,
    r: int,
) -> tuple[list[int], int] | None:
    """Validate and compute linear combination of (C, b - cur) modulo p."""
    if not isinstance(coeffs, list) or not coeffs:
        return None
    comb = [0] * n
    need = 0
    seen_rows: set[int] = set()
    for entry in coeffs:
        if not isinstance(entry, list) or len(entry) != 2:
            return None
        row_idx, mult = entry
        if not _is_int(row_idx) or not _is_int(mult):
            return None
        if not (0 <= row_idx < r) or row_idx in seen_rows:
            return None
        mult_mod = mult % p
        if mult_mod == 0:
            return None
        seen_rows.add(row_idx)
        row = C[row_idx]
        for j in range(n):
            comb[j] = (comb[j] + mult_mod * row[j]) % p
        need = (need + mult_mod * (b[row_idx] - cur[row_idx])) % p
    return comb, need


def verify_search_certificate_detailed(task: dict[str, Any], submitted: Any) -> tuple[bool, str, dict[str, Any]]:
    """Independently check every search decision, propagation, elimination, conflict, and outcome.

    Returns (ok, reason, stats). Makes zero solver calls.
    """
    if not isinstance(task, dict) or not {"C", "b", "p", "k"}.issubset(task):
        return False, "invalid_task", {}
    C, b, p, k = task["C"], task["b"], task["p"], task["k"]
    if not _is_int(p) or p < 2 or not _is_int(k) or k < 0:
        return False, "invalid_task_params", {}
    if not isinstance(C, list) or not C or not isinstance(b, list) or len(C) != len(b):
        return False, "invalid_task_shape", {}
    r = len(C)
    n = len(C[0])
    if n <= 0 or any(not isinstance(row, list) or len(row) != n for row in C):
        return False, "invalid_matrix_shape", {}
    cols = witness.columns(task)

    if not isinstance(submitted, dict) or set(submitted) != {"version", "steps", "outcome"}:
        return False, "invalid_top_level_schema", {}
    if submitted["version"] != SEARCH_CERT_VERSION:
        return False, "unsupported_version", {}
    steps = submitted["steps"]
    outcome = submitted["outcome"]
    if not isinstance(steps, list) or not isinstance(outcome, dict):
        return False, "invalid_steps_or_outcome_type", {}

    frames: list[_Frame] = [_Frame(assign={}, cur=[0] * r, weight=0, conflict=False)]
    op_counts: dict[str, int] = {}
    max_depth = 0

    for step_idx, step in enumerate(steps):
        if not isinstance(step, dict) or "op" not in step or not isinstance(step["op"], str):
            return False, f"step_{step_idx}:invalid_step_object", op_counts
        op = step["op"]
        op_counts[op] = op_counts.get(op, 0) + 1
        frame = frames[-1]

        if op == "branch":
            if set(step) != {"op", "var", "val", "residue"}:
                return False, f"step_{step_idx}:bad_branch_keys", op_counts
            if frame.conflict:
                return False, f"step_{step_idx}:branch_from_conflict", op_counts
            var, val, res = step["var"], step["val"], step["residue"]
            if not _is_int(var) or not (0 <= var < n) or var in frame.assign:
                return False, f"step_{step_idx}:invalid_branch_var", op_counts
            if not _is_int(val) or val not in (0, 1):
                return False, f"step_{step_idx}:invalid_branch_val", op_counts
            if frame.weight + val > k:
                return False, f"step_{step_idx}:branch_exceeds_budget", op_counts
            child = frame.clone_for_branch(var, val, cols[var], p)
            if not _is_int_list(res, r) or res != child.cur:
                return False, f"step_{step_idx}:branch_residue_mismatch", op_counts
            frames.append(child)
            if len(frames) - 1 > max_depth:
                max_depth = len(frames) - 1

        elif op == "propagate_row":
            if set(step) != {"op", "row", "var", "val", "residue"}:
                return False, f"step_{step_idx}:bad_propagate_row_keys", op_counts
            if frame.conflict:
                return False, f"step_{step_idx}:propagate_in_conflict", op_counts
            row_idx, var, val, res = step["row"], step["var"], step["val"], step["residue"]
            if not _is_int(row_idx) or not (0 <= row_idx < r):
                return False, f"step_{step_idx}:invalid_row", op_counts
            if not _is_int(var) or not (0 <= var < n) or var in frame.assign:
                return False, f"step_{step_idx}:invalid_propagate_var", op_counts
            if not _is_int(val) or val not in (0, 1):
                return False, f"step_{step_idx}:invalid_propagate_val", op_counts
            row = C[row_idx]
            for u in range(n):
                if u != var and u not in frame.assign and (row[u] % p) != 0:
                    return False, f"step_{step_idx}:row_not_unit", op_counts
            coeff = row[var] % p
            if coeff == 0 or math.gcd(coeff, p) != 1:
                return False, f"step_{step_idx}:non_invertible_coeff", op_counts
            need = (b[row_idx] - frame.cur[row_idx]) % p
            forced = (need * pow(coeff, -1, p)) % p
            if forced != val:
                return False, f"step_{step_idx}:wrong_forced_value", op_counts
            if frame.weight + val > k:
                return False, f"step_{step_idx}:propagate_exceeds_budget", op_counts
            frame.assign[var] = val
            if val == 1:
                frame.cur = _add_col_mod(frame.cur, cols[var], p)
                frame.weight += 1
            if not _is_int_list(res, r) or res != frame.cur:
                return False, f"step_{step_idx}:propagate_residue_mismatch", op_counts

        elif op == "eliminate_linear":
            if set(step) != {"op", "coeffs", "var", "val", "residue"}:
                return False, f"step_{step_idx}:bad_eliminate_linear_keys", op_counts
            if frame.conflict:
                return False, f"step_{step_idx}:eliminate_linear_in_conflict", op_counts
            var, val, res = step["var"], step["val"], step["residue"]
            if not _is_int(var) or not (0 <= var < n) or var in frame.assign:
                return False, f"step_{step_idx}:invalid_linear_var", op_counts
            if not _is_int(val) or val not in (0, 1):
                return False, f"step_{step_idx}:invalid_linear_val", op_counts
            lc = _linear_combination(C, b, frame.cur, p, step["coeffs"], n, r)
            if lc is None:
                return False, f"step_{step_idx}:invalid_linear_coeffs", op_counts
            comb, need = lc
            for u in range(n):
                if u != var and u not in frame.assign and comb[u] != 0:
                    return False, f"step_{step_idx}:linear_comb_not_unit", op_counts
            coeff = comb[var]
            if coeff == 0 or math.gcd(coeff, p) != 1:
                return False, f"step_{step_idx}:linear_non_invertible_coeff", op_counts
            forced = (need * pow(coeff, -1, p)) % p
            if forced != val:
                return False, f"step_{step_idx}:linear_wrong_forced_value", op_counts
            if frame.weight + val > k:
                return False, f"step_{step_idx}:linear_exceeds_budget", op_counts
            frame.assign[var] = val
            if val == 1:
                frame.cur = _add_col_mod(frame.cur, cols[var], p)
                frame.weight += 1
            if not _is_int_list(res, r) or res != frame.cur:
                return False, f"step_{step_idx}:linear_residue_mismatch", op_counts

        elif op == "eliminate_budget":
            if set(step) != {"op", "vars", "val", "residue"}:
                return False, f"step_{step_idx}:bad_eliminate_budget_keys", op_counts
            if frame.conflict:
                return False, f"step_{step_idx}:eliminate_budget_in_conflict", op_counts
            if frame.weight != k:
                return False, f"step_{step_idx}:budget_not_exhausted", op_counts
            vs, val, res = step["vars"], step["val"], step["residue"]
            if not _is_int(val) or val != 0:
                return False, f"step_{step_idx}:budget_elim_val_must_be_zero", op_counts
            if not _is_int_list(vs) or not vs or len(set(vs)) != len(vs):
                return False, f"step_{step_idx}:invalid_elim_vars", op_counts
            for j in vs:
                if not (0 <= j < n) or j in frame.assign:
                    return False, f"step_{step_idx}:elim_var_unavailable", op_counts
            for j in vs:
                frame.assign[j] = 0
            if not _is_int_list(res, r) or res != frame.cur:
                return False, f"step_{step_idx}:elim_budget_residue_mismatch", op_counts

        elif op == "eliminate_rem1":
            if set(step) != {"op", "row", "var", "val", "residue"}:
                return False, f"step_{step_idx}:bad_eliminate_rem1_keys", op_counts
            if frame.conflict:
                return False, f"step_{step_idx}:eliminate_rem1_in_conflict", op_counts
            if frame.weight != k - 1:
                return False, f"step_{step_idx}:rem_budget_not_one", op_counts
            row_idx, var, val, res = step["row"], step["var"], step["val"], step["residue"]
            if not _is_int(row_idx) or not (0 <= row_idx < r):
                return False, f"step_{step_idx}:invalid_rem1_row", op_counts
            if not _is_int(var) or not (0 <= var < n) or var in frame.assign:
                return False, f"step_{step_idx}:invalid_rem1_var", op_counts
            if not _is_int(val) or val != 0:
                return False, f"step_{step_idx}:rem1_val_must_be_zero", op_counts
            if (frame.cur[row_idx] + C[row_idx][var]) % p == b[row_idx]:
                return False, f"step_{step_idx}:rem1_candidate_still_feasible_in_row", op_counts
            frame.assign[var] = 0
            if not _is_int_list(res, r) or res != frame.cur:
                return False, f"step_{step_idx}:rem1_residue_mismatch", op_counts

        elif op == "conflict_row":
            if set(step) != {"op", "row", "reason"}:
                return False, f"step_{step_idx}:bad_conflict_row_keys", op_counts
            if frame.conflict:
                return False, f"step_{step_idx}:already_in_conflict", op_counts
            row_idx, reason = step["row"], step["reason"]
            if not _is_int(row_idx) or not (0 <= row_idx < r):
                return False, f"step_{step_idx}:invalid_conflict_row", op_counts
            row = C[row_idx]
            active = [u for u in range(n) if u not in frame.assign and (row[u] % p) != 0]
            need = (b[row_idx] - frame.cur[row_idx]) % p
            if reason == "zero_support":
                if active or need == 0:
                    return False, f"step_{step_idx}:false_zero_support_conflict", op_counts
            elif reason in ("nonbinary_forced", "budget_exceeded"):
                if len(active) != 1:
                    return False, f"step_{step_idx}:conflict_row_not_unit", op_counts
                coeff = row[active[0]] % p
                if math.gcd(coeff, p) != 1:
                    return False, f"step_{step_idx}:non_invertible_conflict_coeff", op_counts
                forced = (need * pow(coeff, -1, p)) % p
                if reason == "nonbinary_forced":
                    if forced in (0, 1):
                        return False, f"step_{step_idx}:forced_value_is_binary", op_counts
                else:
                    if forced != 1 or frame.weight + 1 <= k:
                        return False, f"step_{step_idx}:budget_not_actually_exceeded", op_counts
            else:
                return False, f"step_{step_idx}:unknown_conflict_reason", op_counts
            frame.conflict = True

        elif op == "conflict_linear":
            if set(step) != {"op", "coeffs", "reason"}:
                return False, f"step_{step_idx}:bad_conflict_linear_keys", op_counts
            if frame.conflict:
                return False, f"step_{step_idx}:already_in_conflict", op_counts
            lc = _linear_combination(C, b, frame.cur, p, step["coeffs"], n, r)
            if lc is None:
                return False, f"step_{step_idx}:invalid_conflict_linear_coeffs", op_counts
            comb, need = lc
            active = [u for u in range(n) if u not in frame.assign and comb[u] != 0]
            reason = step["reason"]
            if reason == "zero_support":
                if active or need == 0:
                    return False, f"step_{step_idx}:false_linear_zero_support", op_counts
            elif reason in ("nonbinary_forced", "budget_exceeded"):
                if len(active) != 1:
                    return False, f"step_{step_idx}:conflict_linear_not_unit", op_counts
                coeff = comb[active[0]]
                if math.gcd(coeff, p) != 1:
                    return False, f"step_{step_idx}:linear_non_invertible_conflict", op_counts
                forced = (need * pow(coeff, -1, p)) % p
                if reason == "nonbinary_forced":
                    if forced in (0, 1):
                        return False, f"step_{step_idx}:linear_forced_is_binary", op_counts
                else:
                    if forced != 1 or frame.weight + 1 <= k:
                        return False, f"step_{step_idx}:linear_budget_not_exceeded", op_counts
            else:
                return False, f"step_{step_idx}:unknown_linear_conflict_reason", op_counts
            frame.conflict = True

        elif op == "conflict_weight_zero":
            if set(step) != {"op", "row"}:
                return False, f"step_{step_idx}:bad_conflict_weight_zero_keys", op_counts
            if frame.conflict:
                return False, f"step_{step_idx}:already_in_conflict", op_counts
            row_idx = step["row"]
            if not _is_int(row_idx) or not (0 <= row_idx < r):
                return False, f"step_{step_idx}:invalid_weight_zero_row", op_counts
            if frame.weight != k or frame.cur[row_idx] == b[row_idx]:
                return False, f"step_{step_idx}:false_weight_zero_conflict", op_counts
            frame.conflict = True

        elif op == "backtrack":
            if set(step) != {"op", "var", "failed_val", "flip_to", "residue"}:
                return False, f"step_{step_idx}:bad_backtrack_keys", op_counts
            if len(frames) < 2:
                return False, f"step_{step_idx}:cannot_backtrack_root", op_counts
            if not frame.conflict:
                return False, f"step_{step_idx}:backtrack_without_conflict", op_counts
            var, failed_val, flip_to, res = step["var"], step["failed_val"], step["flip_to"], step["residue"]
            if not _is_int(var) or not _is_int(failed_val):
                return False, f"step_{step_idx}:invalid_backtrack_types", op_counts
            if var != frame.branch_var or failed_val != frame.branch_val:
                return False, f"step_{step_idx}:backtrack_branch_mismatch", op_counts
            frames.pop()
            parent = frames[-1]
            expected_flip = 1 - failed_val
            if expected_flip == 1 and parent.weight + 1 > k:
                if flip_to is not None:
                    return False, f"step_{step_idx}:flip_exceeds_budget_must_be_null", op_counts
                parent.conflict = True
                if not _is_int_list(res, r) or res != parent.cur:
                    return False, f"step_{step_idx}:backtrack_conflict_residue_mismatch", op_counts
            else:
                if not _is_int(flip_to) or flip_to != expected_flip:
                    return False, f"step_{step_idx}:backtrack_wrong_flip_to", op_counts
                parent.assign[var] = expected_flip
                if expected_flip == 1:
                    parent.cur = _add_col_mod(parent.cur, cols[var], p)
                    parent.weight += 1
                if not _is_int_list(res, r) or res != parent.cur:
                    return False, f"step_{step_idx}:backtrack_residue_mismatch", op_counts
        else:
            return False, f"step_{step_idx}:unknown_op:{op}", op_counts

    final_frame = frames[-1]
    stats = {
        "num_steps": len(steps),
        "max_depth": max_depth,
        "op_counts": op_counts,
        "final_stack_depth": len(frames) - 1,
    }

    status = outcome.get("status")
    if status == "sat":
        if set(outcome) != {"status", "mask"}:
            return False, "bad_sat_outcome_keys", stats
        if final_frame.conflict:
            return False, "sat_outcome_in_conflict", stats
        mask = outcome["mask"]
        if not witness.verify(task, mask):
            return False, "invalid_sat_mask", stats
        # Ensure every active assignment agrees with mask and all 1s were derived on the active branch.
        for j, ch in enumerate(mask):
            bit = 1 if ch == "1" else 0
            if j in final_frame.assign:
                if final_frame.assign[j] != bit:
                    return False, "sat_mask_contradicts_branch_assignment", stats
            elif bit == 1:
                return False, "sat_mask_contains_unassigned_one", stats
        if final_frame.cur != b:
            return False, "sat_branch_residue_not_target", stats
        return True, "ok_sat", stats

    if status == "unsat":
        if set(outcome) != {"status"}:
            return False, "bad_unsat_outcome_keys", stats
        if len(frames) != 1 or not frames[0].conflict:
            return False, "unsat_without_root_refutation", stats
        return True, "ok_unsat", stats

    return False, "invalid_outcome_status", stats


def verify_search_certificate(task: dict[str, Any], submitted: Any) -> bool:
    ok, _, _ = verify_search_certificate_detailed(task, submitted)
    return ok


def solve_with_search_certificate(
    task: dict[str, Any],
    *,
    var_priority: list[int] | None = None,
    prefer_val: int = 1,
    max_nodes: int = 200_000,
    deadline: float | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Reference DPLL + unit-row propagation + budget/rem1 elimination solver emitting a verifiable search cert.

    Returns (certificate_dict_or_None_on_budget_abort, metrics).
    """
    C, b, p, k = task["C"], task["b"], task["p"], task["k"]
    r = len(C)
    n = len(C[0])
    cols = witness.columns(task)
    order = list(range(n)) if var_priority is None else list(var_priority)
    if len(order) != n or set(order) != set(range(n)):
        raise ValueError("var_priority must be a permutation of 0..n-1")
    rank_pos = {j: idx for idx, j in enumerate(order)}

    steps: list[dict[str, Any]] = []
    frames: list[_Frame] = [_Frame(assign={}, cur=[0] * r, weight=0, conflict=False)]
    nodes = 0
    propagations = 0
    eliminations = 0
    conflicts = 0
    backtracks = 0

    def _propagate_frame(frame: _Frame) -> bool:
        """Apply sound deterministic propagations & eliminations until fixpoint or conflict.

        Returns True if a conflict was detected on `frame`, False otherwise.
        """
        nonlocal propagations, eliminations, conflicts
        while True:
            changed = False
            # 1) Weight exhausted: either conflict or eliminate all remaining vars to 0.
            if frame.weight == k:
                for i in range(r):
                    if frame.cur[i] != b[i]:
                        steps.append({"op": "conflict_weight_zero", "row": i})
                        frame.conflict = True
                        conflicts += 1
                        return True
                rem_vars = [j for j in range(n) if j not in frame.assign]
                if rem_vars:
                    for j in rem_vars:
                        frame.assign[j] = 0
                    steps.append({
                        "op": "eliminate_budget",
                        "vars": rem_vars,
                        "val": 0,
                        "residue": list(frame.cur),
                    })
                    eliminations += len(rem_vars)
                    changed = True
                return False

            # 2) Row unit propagation / zero-support / nonbinary / budget conflicts.
            for i in range(r):
                row = C[i]
                active: list[int] = []
                for u in range(n):
                    if u not in frame.assign and (row[u] % p) != 0:
                        active.append(u)
                        if len(active) > 1:
                            break
                need = (b[i] - frame.cur[i]) % p
                if not active:
                    if need != 0:
                        steps.append({"op": "conflict_row", "row": i, "reason": "zero_support"})
                        frame.conflict = True
                        conflicts += 1
                        return True
                elif len(active) == 1:
                    u = active[0]
                    coeff = row[u] % p
                    if math.gcd(coeff, p) == 1:
                        forced = (need * pow(coeff, -1, p)) % p
                        if forced not in (0, 1):
                            steps.append({"op": "conflict_row", "row": i, "reason": "nonbinary_forced"})
                            frame.conflict = True
                            conflicts += 1
                            return True
                        if forced == 1 and frame.weight + 1 > k:
                            steps.append({"op": "conflict_row", "row": i, "reason": "budget_exceeded"})
                            frame.conflict = True
                            conflicts += 1
                            return True
                        frame.assign[u] = forced
                        if forced == 1:
                            frame.cur = _add_col_mod(frame.cur, cols[u], p)
                            frame.weight += 1
                        steps.append({
                            "op": "propagate_row",
                            "row": i,
                            "var": u,
                            "val": forced,
                            "residue": list(frame.cur),
                        })
                        propagations += 1
                        changed = True
                        break

            if changed:
                continue

            # 3) Remaining budget == 1 candidate elimination: any undecided u whose +col[u] mismatches any row must be 0.
            if frame.weight == k - 1:
                for u in order:
                    if u in frame.assign:
                        continue
                    bad_row = None
                    for i in range(r):
                        if (frame.cur[i] + C[i][u]) % p != b[i]:
                            bad_row = i
                            break
                    if bad_row is not None:
                        frame.assign[u] = 0
                        steps.append({
                            "op": "eliminate_rem1",
                            "row": bad_row,
                            "var": u,
                            "val": 0,
                            "residue": list(frame.cur),
                        })
                        eliminations += 1
                        changed = True
                        break
            if not changed:
                return False

    while True:
        frame = frames[-1]
        if not frame.conflict:
            _propagate_frame(frame)

        if frame.conflict:
            if len(frames) == 1:
                cert = {"version": SEARCH_CERT_VERSION, "steps": steps, "outcome": {"status": "unsat"}}
                return cert, {
                    "status": "unsat",
                    "nodes": nodes,
                    "steps": len(steps),
                    "propagations": propagations,
                    "eliminations": eliminations,
                    "conflicts": conflicts,
                    "backtracks": backtracks,
                }
            popped = frames.pop()
            parent = frames[-1]
            flip = 1 - popped.branch_val
            backtracks += 1
            if flip == 1 and parent.weight + 1 > k:
                parent.conflict = True
                steps.append({
                    "op": "backtrack",
                    "var": popped.branch_var,
                    "failed_val": popped.branch_val,
                    "flip_to": None,
                    "residue": list(parent.cur),
                })
            else:
                parent.assign[popped.branch_var] = flip
                if flip == 1:
                    parent.cur = _add_col_mod(parent.cur, cols[popped.branch_var], p)
                    parent.weight += 1
                steps.append({
                    "op": "backtrack",
                    "var": popped.branch_var,
                    "failed_val": popped.branch_val,
                    "flip_to": flip,
                    "residue": list(parent.cur),
                })
            continue

        # Check if current residue already satisfies target b (all unassigned variables implicitly 0).
        if frame.cur == b:
            mask = "".join("1" if frame.assign.get(j, 0) == 1 else "0" for j in range(n))
            cert = {"version": SEARCH_CERT_VERSION, "steps": steps, "outcome": {"status": "sat", "mask": mask}}
            return cert, {
                "status": "sat",
                "mask": mask,
                "nodes": nodes,
                "steps": len(steps),
                "propagations": propagations,
                "eliminations": eliminations,
                "conflicts": conflicts,
                "backtracks": backtracks,
            }

        # Pick next undecided variable (minimum-remaining-row-support tie-broken by var_priority).
        undecided = [j for j in order if j not in frame.assign]
        if not undecided:
            # All assigned, residue != b => find mismatched row and emit zero_support conflict.
            bad_row = next(i for i in range(r) if frame.cur[i] != b[i])
            steps.append({"op": "conflict_row", "row": bad_row, "reason": "zero_support"})
            frame.conflict = True
            conflicts += 1
            continue

        nodes += 1
        if nodes > max_nodes or (deadline is not None and time.perf_counter() >= deadline):
            return None, {
                "status": "budget_exceeded",
                "nodes": nodes,
                "steps": len(steps),
                "propagations": propagations,
                "eliminations": eliminations,
                "conflicts": conflicts,
                "backtracks": backtracks,
            }

        # Choose variable participating in the tightest unsatisfied row, tie-broken by var_priority.
        best_var = undecided[0]
        if var_priority is None:
            best_key = (10**9, rank_pos[best_var])
            for i in range(r):
                if frame.cur[i] == b[i]:
                    continue
                active = [u for u in undecided if (C[i][u] % p) != 0]
                if active:
                    cand = min(active, key=lambda u: rank_pos[u])
                    key = (len(active), rank_pos[cand])
                    if key < best_key:
                        best_key = key
                        best_var = cand

        val = prefer_val if (prefer_val == 0 or frame.weight + 1 <= k) else 0
        child = frame.clone_for_branch(best_var, val, cols[best_var], p)
        steps.append({
            "op": "branch",
            "var": best_var,
            "val": val,
            "residue": list(child.cur),
        })
        frames.append(child)


def search_certificate_prompt(record: dict[str, Any]) -> str:
    return (
        "Find a binary vector m satisfying C m = b modulo p and sum(m) <= k, "
        "and return ONLY a JSON search certificate with exact keys version, steps, outcome. "
        f'Set version to "{SEARCH_CERT_VERSION}". '
        "Allowed step objects (exact keys, residue is length-r running sum mod p): "
        '{"op":"branch","var":j,"val":0|1,"residue":[...]}; '
        '{"op":"propagate_row","row":i,"var":j,"val":0|1,"residue":[...]}; '
        '{"op":"eliminate_linear","coeffs":[[row,mult],...],"var":j,"val":0|1,"residue":[...]}; '
        '{"op":"eliminate_budget","vars":[j1,...],"val":0,"residue":[...]}; '
        '{"op":"eliminate_rem1","row":i,"var":j,"val":0,"residue":[...]}; '
        '{"op":"conflict_row","row":i,"reason":"zero_support"|"nonbinary_forced"|"budget_exceeded"}; '
        '{"op":"conflict_linear","coeffs":[[row,mult],...],"reason":"zero_support"|"nonbinary_forced"|"budget_exceeded"}; '
        '{"op":"conflict_weight_zero","row":i}; '
        '{"op":"backtrack","var":j,"failed_val":0|1,"flip_to":0|1|null,"residue":[...]}. '
        'Set outcome to {"status":"sat","mask":"<binary>"} (every 1 in mask must be assigned on the final active branch '
        'so final residue equals b) or {"status":"unsat"}. No extra fields.\n'
        + witness.canonical(record["task"])
    )
