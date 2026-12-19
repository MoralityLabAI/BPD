"""Deployable deterministic integer programs, hard controls, and exact-dose shams for BPD-CYBORG-01.

Pure Python standard library for exact deployment, evaluation, and replay (no PyTorch needed at inference).
Every candidate update program and fitted control uses the exact same shared input interface:
  - pre-update state slice: H_pre[3][0:2] (2 ints)
  - current op active coords: embed_op(op)[3:7] = [a_rot, a_ref, bx, by] (4 ints)
and writes either:
  - full_bundle_24d: all 24 coords of (Token 0, Token 1, Token 3), 100% bypassing the native block (0 complement dims)
  - narrow_2d_slice: Token 3 coords [0:2] only (companion complement-flow audit; 22D complement remains native)
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
if str(LVMI02_DIR) not in sys.path:
    sys.path.insert(0, str(LVMI02_DIR))

import model as lvmi_model  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402

SCALE = lvmi_task.SCALE
OP_NAMES = lvmi_task.OP_NAMES
OP_INDEX = lvmi_task.OP_INDEX
PERSISTENT_DIM = lvmi_transport.PERSISTENT_DIM  # 24
SHAM_SEEDS = lvmi_transport.SHAM_SEEDS  # (70001, 70002, 70003, 70004)
RANDOM_WRITE_SEED = lvmi_transport.RANDOM_WRITE_SEED  # 80001


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def extract_input_slice(state: list[list[int]], op_name: str, scale: int = SCALE) -> tuple[list[int], list[int]]:
    """Shared input interface: (H_pre[3][0:2], embed_op(op_name)[3:7])."""
    return [state[3][0], state[3][1]], lvmi_task.embed_op(op_name, scale)[3:7]


def op_active_to_index(op_active4: list[int], scale: int = SCALE) -> int:
    """Deterministic integer decoder from the 4 active Token-2 op coordinates to op index 0..11."""
    a_rot, a_ref, bx, by = op_active4
    a = 1 if a_rot > 0 else (-1 if a_ref > 0 else 0)
    if abs(bx) >= abs(by):
        b = 0 if bx >= 0 else 2
    else:
        b = 1 if by >= 0 else 3
    for idx, spec in enumerate(lvmi_task.OPS):
        if spec.a == a and spec.b == b:
            return idx
    raise ValueError(f"unrecognized op_active4: {op_active4!r}")


def unflatten_persistent(vec24: list[int]) -> list[list[int]]:
    """Construct full 4x8 state from 24D minimal causally upstream bundle (Token 2 zeroed)."""
    if len(vec24) != PERSISTENT_DIM:
        raise ValueError(f"expected 24 ints, got {len(vec24)}")
    return [vec24[0:8], vec24[8:16], [0] * 8, vec24[16:24]]


def write_full_bundle_24d(pre_state: list[list[int]], out_vec24: list[int]) -> tuple[list[list[int]], list[int]]:
    """100% native-block bypass write on (Token 0, Token 1, Token 3). Returns (new_state, delta24)."""
    pre_flat = lvmi_transport.flatten_persistent(pre_state)
    delta24 = [a - b for a, b in zip(out_vec24, pre_flat, strict=True)]
    return unflatten_persistent(out_vec24), delta24


def write_narrow_2d_slice(
    native_post_state: list[list[int]],
    pre_state: list[list[int]],
    out_vec2: list[int],
) -> tuple[list[list[int]], list[int]]:
    """Replace ONLY Token 3 [0:2] while leaving the 22D complement (T0, T1, T3[2:8]) from native_post_state.

    Returns (spliced_state, delta2_wrt_pre_padded_24).
    """
    out = [row[:] for row in native_post_state]
    out[3][0] = out_vec2[0]
    out[3][1] = out_vec2[1]
    d2 = [out_vec2[0] - pre_state[3][0], out_vec2[1] - pre_state[3][1]]
    return out, lvmi_transport.raw_shift_delta24(d2)


def nearest_centroid_int(x2: list[int], centroids_int: list[list[int]]) -> int:
    """Exact deterministic integer squared-Euclidean Voronoi quantizer (smallest index breaks ties)."""
    x0, x1 = x2[0], x2[1]
    best_q = 0
    c0, c1 = centroids_int[0]
    best_d = (x0 - c0) * (x0 - c0) + (x1 - c1) * (x1 - c1)
    for q in range(1, len(centroids_int)):
        cx, cy = centroids_int[q]
        d = (x0 - cx) * (x0 - cx) + (x1 - cy) * (x1 - cy)
        if d < best_d:
            best_d = d
            best_q = q
    return best_q


class BoundedFSMProgram:
    """Tiny 4-state deterministic integer finite-state machine (0 floats, 0 matmuls, 0 ReLUs).

    Size (24D write): 4*2 (centroids) + 4*12 (2-bit transition rules) + 4*24 (prototypes) = 152 ints.
    Size (2D write):  4*2 (centroids) + 4*12 (2-bit transition rules) + 4*2  (prototypes) = 64 ints.
    """

    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.centroids_2d: list[list[int]] = spec["centroids_2d_int"]
        self.transition_table: list[list[int]] = spec["transition_table"]  # [4][12]
        self.prototypes_24d: list[list[int]] = spec["prototypes_24d_int"]  # [4][24]
        self.prototypes_2d: list[list[int]] = spec["prototypes_2d_int"]  # [4][2]
        self.n_states = len(self.centroids_2d)
        if self.n_states != 4 or len(self.transition_table) != 4 or any(len(r) != 12 for r in self.transition_table):
            raise ValueError("BoundedFSMProgram requires 4 states x 12 ops")

    def encode(self, x2: list[int]) -> int:
        return nearest_centroid_int(x2, self.centroids_2d)

    def next_state(self, x2: list[int], op_active4: list[int]) -> int:
        q = self.encode(x2)
        op_idx = op_active_to_index(op_active4)
        return self.transition_table[q][op_idx]

    def predict_24d(self, x2: list[int], op_active4: list[int]) -> list[int]:
        return self.prototypes_24d[self.next_state(x2, op_active4)][:]

    def predict_2d(self, x2: list[int], op_active4: list[int]) -> list[int]:
        return self.prototypes_2d[self.next_state(x2, op_active4)][:]

    def emit_state_24d(self, q: int) -> list[int]:
        return self.prototypes_24d[q][:]

    def emit_state_2d(self, q: int) -> list[int]:
        return self.prototypes_2d[q][:]

    def size_report(self, write_mode: str = "full_bundle_24d") -> dict[str, int]:
        proto_ints = 96 if write_mode == "full_bundle_24d" else 8
        return {
            "n_discrete_states": 4,
            "n_transition_rules": 48,
            "encoder_ints": 8,
            "transition_table_ints": 48,
            "prototype_ints": proto_ints,
            "total_ints": 8 + 48 + proto_ints,
            "n_floats": 0,
            "n_matmuls": 0,
        }


class SimpleLookupProgram:
    """Flat (q, op) -> prototype lookup table with the exact same K=4 quantizer (no 4-state bottleneck).

    Size (24D write): 8 + 48*24 = 1,160 ints.
    Size (2D write):  8 + 48*2  = 104 ints.
    """

    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.centroids_2d: list[list[int]] = spec["centroids_2d_int"]
        self.table_24d: list[list[list[int]]] = spec["table_24d_int"]  # [4][12][24]
        self.table_2d: list[list[list[int]]] = spec["table_2d_int"]  # [4][12][2]

    def encode(self, x2: list[int]) -> int:
        return nearest_centroid_int(x2, self.centroids_2d)

    def predict_24d(self, x2: list[int], op_active4: list[int]) -> list[int]:
        q = self.encode(x2)
        op_idx = op_active_to_index(op_active4)
        return self.table_24d[q][op_idx][:]

    def predict_2d(self, x2: list[int], op_active4: list[int]) -> list[int]:
        q = self.encode(x2)
        op_idx = op_active_to_index(op_active4)
        return self.table_2d[q][op_idx][:]

    def size_report(self, write_mode: str = "full_bundle_24d") -> dict[str, int]:
        table_ints = 48 * 24 if write_mode == "full_bundle_24d" else 48 * 2
        return {
            "n_discrete_states": 4,
            "n_table_cells": 48,
            "encoder_ints": 8,
            "table_ints": table_ints,
            "total_ints": 8 + table_ints,
            "n_floats": 0,
            "n_matmuls": 0,
        }


class IntegerMLPProgram:
    """Exact integer-quantized (scale=64) 2-layer ReLU MLP control: 6 -> H -> out_dim."""

    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.scale: int = spec["scale"]
        self.hidden_dim: int = spec["hidden_dim"]
        self.out_dim: int = spec["out_dim"]
        self.w1_int: list[list[int]] = spec["w1_int"]
        self.b1_int: list[int] = spec["b1_int"]
        self.w2_int: list[list[int]] = spec["w2_int"]
        self.b2_int: list[int] = spec["b2_int"]
        self.w1_float: list[list[float]] = spec["w1_float"]
        self.b1_float: list[float] = spec["b1_float"]
        self.w2_float: list[list[float]] = spec["w2_float"]
        self.b2_float: list[float] = spec["b2_float"]

    def predict_int(self, x2: list[int], op_active4: list[int]) -> list[int]:
        x6 = [x2[0], x2[1], op_active4[0], op_active4[1], op_active4[2], op_active4[3]]
        s = self.scale
        h = [
            max(0, sum(w * v for w, v in zip(row, x6, strict=True)) // s + b)
            for row, b in zip(self.w1_int, self.b1_int, strict=True)
        ]
        return [
            sum(w * v for w, v in zip(row, h, strict=True)) // s + b
            for row, b in zip(self.w2_int, self.b2_int, strict=True)
        ]

    def predict_float_rounded(self, x2: list[int], op_active4: list[int]) -> list[int]:
        s = float(self.scale)
        x6 = [v / s for v in (x2[0], x2[1], op_active4[0], op_active4[1], op_active4[2], op_active4[3])]
        h = [
            max(0.0, sum(w * v for w, v in zip(row, x6, strict=True)) + b)
            for row, b in zip(self.w1_float, self.b1_float, strict=True)
        ]
        return [
            int(round((sum(w * v for w, v in zip(row, h, strict=True)) + b) * s))
            for row, b in zip(self.w2_float, self.b2_float, strict=True)
        ]

    def size_report(self) -> dict[str, int]:
        n_params = 6 * self.hidden_dim + self.hidden_dim + self.hidden_dim * self.out_dim + self.out_dim
        return {
            "hidden_dim": self.hidden_dim,
            "out_dim": self.out_dim,
            "total_ints": n_params,
            "n_floats_at_deploy": 0,
            "n_matmuls": 2,
        }


class LinearAlignmentMap:
    """Distinct cross-visit alignment arm: frozen integer linear map A_int: Z^24 -> Z^2 (50 ints).

    Fit strictly on unlabeled fit-root Visit-2 trajectories (H2_bundle24 -> c_pre2[q2_hat]).
    Zero oracle labels and zero Visit-3 data.
    """

    def __init__(self, spec: dict[str, Any]):
        self.spec = spec
        self.scale: int = spec["scale"]
        self.w_int: list[list[int]] = spec["w_int"]  # [2][24]
        self.b_int: list[int] = spec["b_int"]  # [2]

    def map_state_to_2d(self, state: list[list[int]]) -> list[int]:
        b24 = lvmi_transport.flatten_persistent(state)
        s = self.scale
        return [
            sum(w * v for w, v in zip(row, b24, strict=True)) // s + b
            for row, b in zip(self.w_int, self.b_int, strict=True)
        ]

    def size_report(self) -> dict[str, int]:
        return {"w_ints": 48, "b_ints": 2, "total_ints": 50}


class OracleDiagnosticTransition:
    """SEPARATELY LABELED DIAGNOSTIC ONLY: exact Z4 algebraic rule (a*s + b) mod 4.

    Never counted as a candidate arm; serves strictly as a structural upper-bound diagnostic
    when paired with the fit-root cluster-to-oracle correspondence and prototypes.
    """

    def __init__(self, fsm: BoundedFSMProgram, cluster_to_oracle: list[int]):
        self.evidence_class = "diagnostic_only_privileged_task_rule"
        self.fsm = fsm
        self.cluster_to_oracle = list(cluster_to_oracle)
        self.oracle_to_cluster = {s: q for q, s in enumerate(self.cluster_to_oracle)}

    def predict_24d(self, x2: list[int], op_active4: list[int]) -> list[int]:
        q = self.fsm.encode(x2)
        s = self.cluster_to_oracle[q]
        op_name = OP_NAMES[op_active_to_index(op_active4)]
        s_next = lvmi_task.apply_op(s, op_name)
        return self.fsm.prototypes_24d[self.oracle_to_cluster[s_next]][:]

    def predict_2d(self, x2: list[int], op_active4: list[int]) -> list[int]:
        q = self.fsm.encode(x2)
        s = self.cluster_to_oracle[q]
        op_name = OP_NAMES[op_active_to_index(op_active4)]
        s_next = lvmi_task.apply_op(s, op_name)
        return self.fsm.prototypes_2d[self.oracle_to_cluster[s_next]][:]


def generate_sham_permutations_24d() -> list[list[int]]:
    return lvmi_transport.generate_sham_permutations(PERSISTENT_DIM, SHAM_SEEDS)


def apply_derangement_sham_24d(
    pre_state: list[list[int]],
    delta24: list[int],
    perm: list[int],
) -> tuple[list[list[int]], list[int]]:
    """Permute coordinates of delta24 by derangement perm: preserves EXACT integer L2^2 displacement."""
    sham_delta = [delta24[perm[i]] for i in range(PERSISTENT_DIM)]
    if lvmi_transport.l2_sq(sham_delta) != lvmi_transport.l2_sq(delta24):
        raise AssertionError("derangement sham broke exact L2^2 displacement conservation")
    return lvmi_transport.add_persistent_delta(pre_state, sham_delta), sham_delta


def apply_random_matched_sham_24d(
    pre_state: list[list[int]],
    delta24: list[int],
    rng: random.Random,
) -> tuple[list[list[int]], list[int]]:
    """Exact integer L2^2-matched random vector write in Z^24."""
    target_sq = lvmi_transport.l2_sq(delta24)
    rand_delta = lvmi_transport.matched_random_write_delta24(target_sq, rng)
    return lvmi_transport.add_persistent_delta(pre_state, rand_delta), rand_delta


def apply_2d_sign_swap_shams(
    native_post_state: list[list[int]],
    pre_state: list[list[int]],
    out_vec2: list[int],
) -> list[tuple[list[list[int]], list[int]]]:
    """4 exact-L2^2-preserving orthogonal sign/swap shams of the 2D displacement on Token 3 [0:2]."""
    d0 = out_vec2[0] - pre_state[3][0]
    d1 = out_vec2[1] - pre_state[3][1]
    transforms = (
        (-d0, -d1),  # 180 deg rotation
        (-d1, d0),   # +90 deg rotation
        (d1, -d0),   # -90 deg rotation
        (d1, d0),    # reflection across x=y
    )
    target_sq = d0 * d0 + d1 * d1
    out = []
    for sd0, sd1 in transforms:
        assert sd0 * sd0 + sd1 * sd1 == target_sq
        spliced = [row[:] for row in native_post_state]
        spliced[3][0] = pre_state[3][0] + sd0
        spliced[3][1] = pre_state[3][1] + sd1
        out.append((spliced, lvmi_transport.raw_shift_delta24([sd0, sd1])))
    return out


def cosine_similarity(a: list[int] | list[float], b: list[int] | list[float]) -> float:
    dot = sum(float(x) * float(y) for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(float(x) * float(x) for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
