"""Unlabeled per-visit 24D I/O interface calibration & non-isomorphic controls for BPD-CYBORG-03.

Freezes the shared 4-state FSM transition rules (48 ints) and Visit-1 2D input centroids (8 ints)
from BPD-CYBORG-01 (#428) and calibrates ONLY 192 interface integers per root:
  - P_v2 (4x24 = 96 ints): Visit-2 output prototypes, reused as Visit-3 24D input centroids.
  - P_v3 (4x24 = 96 ints): Chained Visit-3 output prototypes.
Uses strictly disjoint, unlabeled TRANSPORT_FIT_OPS prefixes (zero DEV_OPS, zero oracle labels,
zero readout-head queries).
"""
from __future__ import annotations

import copy
import itertools
import math
from pathlib import Path
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
CYBORG01_DIR = REPO_ROOT / "research" / "bpd-cyborg-01"
CYBORG02_DIR = REPO_ROOT / "research" / "bpd-cyborg-02"
for p in (str(LVMI02_DIR), str(CYBORG01_DIR), str(CYBORG02_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import calibration as cyb2_cal  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402

SCALE = lvmi_task.SCALE
PERSISTENT_DIM = lvmi_transport.PERSISTENT_DIM

CAL_PREFIXES_8 = cyb2_cal.CAL_PREFIXES_8
CAL_PREFIXES_16 = cyb2_cal.CAL_PREFIXES_16
CAL_PREFIXES_32 = cyb2_cal.CAL_PREFIXES_32
STATE_DERANGEMENTS_4 = cyb2_cal.STATE_DERANGEMENTS_4
write_json_lf = cyb2_cal.write_json_lf
assert_disjoint_calibration_prefixes = cyb2_cal.assert_disjoint_calibration_prefixes
load_frozen_cyborg01_tied_bundle = cyb2_cal.load_frozen_cyborg01_tied_bundle
train_fresh_tied_roots_batched_gpu = cyb2_cal.train_fresh_tied_roots_batched_gpu


def _round_half_away(x: float) -> int:
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return -int(math.floor(-x + 0.5))


class Calibrated24DIOFSM:
    """Exact-integer 4-state FSM with frozen rules/V1-centroids and calibrated 24D I/O interface."""

    def __init__(
        self,
        *,
        centroids_v1_2d: list[list[int]],
        transition_table: list[list[int]],
        prototypes_v2_24d: list[list[int]],
        prototypes_v3_24d: list[list[int]],
        v3_input_centroids_24d: list[list[int]] | None = None,
    ) -> None:
        self.centroids_v1_2d = [row[:] for row in centroids_v1_2d]
        self.transition_table = [row[:] for row in transition_table]
        self.prototypes_v2_24d = [row[:] for row in prototypes_v2_24d]
        self.prototypes_v3_24d = [row[:] for row in prototypes_v3_24d]
        # Default: zero extra parameters — reuse P_v2 directly as the 24D Visit-3 input centroids!
        self.v3_input_centroids_24d = (
            [row[:] for row in prototypes_v2_24d]
            if v3_input_centroids_24d is None
            else [row[:] for row in v3_input_centroids_24d]
        )

    def encode_v1_2d(self, x2: list[int]) -> int:
        best_q = 0
        dx0 = x2[0] - self.centroids_v1_2d[0][0]
        dy0 = x2[1] - self.centroids_v1_2d[0][1]
        best_d = dx0 * dx0 + dy0 * dy0
        for q in range(1, 4):
            dx = x2[0] - self.centroids_v1_2d[q][0]
            dy = x2[1] - self.centroids_v1_2d[q][1]
            d = dx * dx + dy * dy
            if d < best_d:
                best_d = d
                best_q = q
        return best_q

    def encode_v3_24d(self, vec24: list[int]) -> int:
        best_q = 0
        c0 = self.v3_input_centroids_24d[0]
        best_d = sum((vec24[i] - c0[i]) * (vec24[i] - c0[i]) for i in range(PERSISTENT_DIM))
        for q in range(1, 4):
            cq = self.v3_input_centroids_24d[q]
            d = sum((vec24[i] - cq[i]) * (vec24[i] - cq[i]) for i in range(PERSISTENT_DIM))
            if d < best_d:
                best_d = d
                best_q = q
        return best_q

    def next_state_v2(self, x2: list[int], op_idx: int) -> int:
        return self.transition_table[self.encode_v1_2d(x2)][op_idx]

    def next_state_v3_24d(self, vec24: list[int], op_idx: int) -> int:
        return self.transition_table[self.encode_v3_24d(vec24)][op_idx]

    def predict_v2_24d(self, x2: list[int], op_idx: int) -> list[int]:
        return self.prototypes_v2_24d[self.next_state_v2(x2, op_idx)][:]

    def predict_v3_24d(self, vec24: list[int], op_idx: int) -> list[int]:
        return self.prototypes_v3_24d[self.next_state_v3_24d(vec24, op_idx)][:]


def is_output_relabel_isomorphic(t1: list[list[int]], t2: list[list[int]]) -> bool:
    """Check whether t2[q][op] == pi(t1[q][op]) for any bijection pi on {0,1,2,3}."""
    n_ops = len(t1[0])
    for perm in itertools.permutations(range(4)):
        if all(t2[q][op] == perm[t1[q][op]] for q in range(4) for op in range(n_ops)):
            return True
    return False


def is_joint_state_relabel_isomorphic(t1: list[list[int]], t2: list[list[int]]) -> bool:
    """Check whether t2[q][op] == pi_out(t1[pi_in(q)][op]) for any bijections (pi_in, pi_out)."""
    n_ops = len(t1[0])
    for pi_in in itertools.permutations(range(4)):
        for pi_out in itertools.permutations(range(4)):
            if all(t2[q][op] == pi_out[t1[pi_in[q]][op]] for q in range(4) for op in range(n_ops)):
                return True
    return False


def make_wrong_rules_swap_ops_fsm(frozen_fsm: programs.BoundedFSMProgram) -> programs.BoundedFSMProgram:
    """Non-isomorphic wrong-rule FSM: swaps ID<->ADD2, INC<->DEC, REF0<->REF1, REF2<->REF3 columns."""
    spec = copy.deepcopy(frozen_fsm.spec)
    table = [row[:] for row in frozen_fsm.transition_table]
    swaps = (
        (lvmi_task.OP_INDEX["ID"], lvmi_task.OP_INDEX["ADD2"]),
        (lvmi_task.OP_INDEX["INC"], lvmi_task.OP_INDEX["DEC"]),
        (lvmi_task.OP_INDEX["REF0"], lvmi_task.OP_INDEX["REF1"]),
        (lvmi_task.OP_INDEX["REF2"], lvmi_task.OP_INDEX["REF3"]),
    )
    for row in table:
        for a, b in swaps:
            row[a], row[b] = row[b], row[a]
    spec["transition_table"] = table
    return programs.BoundedFSMProgram(spec)


def make_wrong_rules_row_shift_fsm(frozen_fsm: programs.BoundedFSMProgram) -> programs.BoundedFSMProgram:
    """Non-isomorphic wrong-rule FSM: per-op row shift T_wrong[q][op] = T[(q + op) % 4][op]."""
    spec = copy.deepcopy(frozen_fsm.spec)
    n_ops = len(frozen_fsm.transition_table[0])
    table = [
        [frozen_fsm.transition_table[(q + op) % 4][op] for op in range(n_ops)]
        for q in range(4)
    ]
    spec["transition_table"] = table
    return programs.BoundedFSMProgram(spec)


def make_permuted_24d_io_fsms(cal_fsm: Calibrated24DIOFSM) -> list[Calibrated24DIOFSM]:
    """4 fixed state-derangement shams of calibrated output prototypes (same vectors, permuted state map)."""
    out: list[Calibrated24DIOFSM] = []
    for perm in STATE_DERANGEMENTS_4:
        p2_perm = [cal_fsm.prototypes_v2_24d[perm[q]][:] for q in range(4)]
        p3_perm = [cal_fsm.prototypes_v3_24d[perm[q]][:] for q in range(4)]
        out.append(
            Calibrated24DIOFSM(
                centroids_v1_2d=cal_fsm.centroids_v1_2d,
                transition_table=cal_fsm.transition_table,
                prototypes_v2_24d=p2_perm,
                prototypes_v3_24d=p3_perm,
                v3_input_centroids_24d=cal_fsm.v3_input_centroids_24d,
            )
        )
    return out


def calibrate_24d_io(
    mdl: dict[str, Any],
    base_fsm: programs.BoundedFSMProgram,
    prefixes: tuple[tuple[int, int, str, str], ...] = CAL_PREFIXES_16,
    op3: str = "REF0",
) -> tuple[Calibrated24DIOFSM, dict[str, Any]]:
    """Unlabeled chained per-visit 24D I/O interface calibration (192 ints total).

    Freezes base_fsm.centroids_2d (8 ints) and base_fsm.transition_table (48 ints).
    Uses ZERO DEV_OPS, ZERO oracle state labels, and ZERO native readout-head queries.
    """
    assert_disjoint_calibration_prefixes(prefixes)
    if op3 not in lvmi_task.TRANSPORT_FIT_OPS:
        raise AssertionError(f"op3 must be strictly in TRANSPORT_FIT_OPS, got {op3}")

    t0 = time.perf_counter_ns()
    op3_idx = lvmi_task.OP_INDEX[op3]
    b_v2: list[list[list[int]]] = [[] for _ in range(4)]
    b_v3: list[list[list[int]]] = [[] for _ in range(4)]

    for s0, nu, op1, op2 in prefixes:
        h1 = lvmi_model.visit1_state(mdl, (s0, nu, op1))
        h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
        h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
        op2_idx = lvmi_task.OP_INDEX[op2]
        q1 = base_fsm.encode([h1[3][0], h1[3][1]])
        q2 = base_fsm.transition_table[q1][op2_idx]
        q3 = base_fsm.transition_table[q2][op3_idx]
        b_v2[q2].append(lvmi_transport.flatten_persistent(h2))
        b_v3[q3].append(lvmi_transport.flatten_persistent(h3))

    p_v2: list[list[int]] = []
    p_v3: list[list[int]] = []
    empty_v2: list[int] = []
    empty_v3: list[int] = []
    for q in range(4):
        if b_v2[q]:
            nb = float(len(b_v2[q]))
            p_v2.append([_round_half_away(sum(vec[c] for vec in b_v2[q]) / nb) for c in range(PERSISTENT_DIM)])
        else:
            empty_v2.append(q)
            p_v2.append(base_fsm.prototypes_24d[q][:])
        if b_v3[q]:
            nb = float(len(b_v3[q]))
            p_v3.append([_round_half_away(sum(vec[c] for vec in b_v3[q]) / nb) for c in range(PERSISTENT_DIM)])
        else:
            empty_v3.append(q)
            p_v3.append(base_fsm.prototypes_24d[q][:])

    dt_us = (time.perf_counter_ns() - t0) / 1000.0
    cal_fsm = Calibrated24DIOFSM(
        centroids_v1_2d=base_fsm.centroids_2d,
        transition_table=base_fsm.transition_table,
        prototypes_v2_24d=p_v2,
        prototypes_v3_24d=p_v3,
    )
    meta = {
        "n_cal_prefixes": len(prefixes),
        "n_native_block_calls": 3 * len(prefixes),
        "op3_chained": op3,
        "bucket_counts_v2": [len(b) for b in b_v2],
        "bucket_counts_v3": [len(b) for b in b_v3],
        "empty_buckets_v2": empty_v2,
        "empty_buckets_v3": empty_v3,
        "empty_bucket_fallback": bool(empty_v2 or empty_v3),
        "calibration_us_cpu": round(dt_us, 3),
        "prototypes_v2_24d_int": p_v2,
        "prototypes_v3_24d_int": p_v3,
        "oracle_labels_used": False,
        "readout_head_queried": False,
    }
    return cal_fsm, meta
