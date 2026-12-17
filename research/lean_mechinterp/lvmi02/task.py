"""LVMI02 finite Z4 affine transition task with withheld continuations.

Defines the exact finite oracle, strictly disjoint transport-fit versus
development continuation sets, integer encodings, and canonical prefix banks.
Pure Python standard library so replay and Lean certification stay self-contained.
"""
from __future__ import annotations

from typing import NamedTuple

SCALE = 64
D_MODEL = 8
D_FF = 24
N_TOKENS = 4
N_CLASSES = 4
STATES = (0, 1, 2, 3)
NUISANCES = (0, 1)


class OpSpec(NamedTuple):
    name: str
    a: int  # 1 (rotation), -1 (reflection), 0 (reset)
    b: int  # 0..3
    family: str  # "dev_reversible", "dev_reset", "transport_fit"


OPS: tuple[OpSpec, ...] = (
    OpSpec("ID", 1, 0, "dev_reversible"),
    OpSpec("INC", 1, 1, "dev_reversible"),
    OpSpec("ADD2", 1, 2, "dev_reversible"),
    OpSpec("DEC", 1, 3, "dev_reversible"),
    OpSpec("RST0", 0, 0, "dev_reset"),
    OpSpec("RST2", 0, 2, "dev_reset"),
    OpSpec("REF0", -1, 0, "transport_fit"),
    OpSpec("REF1", -1, 1, "transport_fit"),
    OpSpec("REF2", -1, 2, "transport_fit"),
    OpSpec("REF3", -1, 3, "transport_fit"),
    OpSpec("RST1", 0, 1, "transport_fit"),
    OpSpec("RST3", 0, 3, "transport_fit"),
)

OP_BY_NAME: dict[str, OpSpec] = {op.name: op for op in OPS}
OP_NAMES: tuple[str, ...] = tuple(op.name for op in OPS)
OP_INDEX: dict[str, int] = {op.name: idx for idx, op in enumerate(OPS)}

DEV_REVERSIBLE_OPS: tuple[str, ...] = ("ID", "INC", "DEC", "ADD2")
DEV_RESET_OPS: tuple[str, ...] = ("RST0", "RST2")
DEV_OPS: tuple[str, ...] = DEV_REVERSIBLE_OPS + DEV_RESET_OPS
LEAN_DEV_OPS: tuple[str, ...] = ("ID", "INC", "DEC", "ADD2", "RST0")

TRANSPORT_FIT_REVERSIBLE_OPS: tuple[str, ...] = ("REF0", "REF1", "REF2", "REF3")
TRANSPORT_FIT_RESET_OPS: tuple[str, ...] = ("RST1", "RST3")
TRANSPORT_FIT_OPS: tuple[str, ...] = TRANSPORT_FIT_REVERSIBLE_OPS + TRANSPORT_FIT_RESET_OPS

assert set(TRANSPORT_FIT_OPS).isdisjoint(set(DEV_OPS)), "continuation splits must be disjoint"


def apply_op(state: int, op_name: str) -> int:
    if type(state) is not int or state not in STATES:
        raise ValueError(f"invalid state: {state!r}")
    spec = OP_BY_NAME[op_name]
    return (spec.a * state + spec.b) % 4


def apply_seq(state: int, ops: tuple[str, ...] | list[str]) -> int:
    s = state
    for op_name in ops:
        s = apply_op(s, op_name)
    return s


def state_xy(state: int, scale: int = SCALE) -> tuple[int, int]:
    if state == 0:
        return (scale, 0)
    if state == 1:
        return (0, scale)
    if state == 2:
        return (-scale, 0)
    if state == 3:
        return (0, -scale)
    raise ValueError(f"invalid state: {state!r}")


def embed_init(s0: int, nuisance: int, scale: int = SCALE) -> list[list[int]]:
    """Initial 4-token x 8-dim integer state before Visit 1."""
    if type(s0) is not int or s0 not in STATES:
        raise ValueError(f"invalid initial state: {s0!r}")
    if type(nuisance) is not int or nuisance not in NUISANCES:
        raise ValueError(f"invalid nuisance: {nuisance!r}")
    sx, sy = state_xy(s0, scale)
    nu = scale * (2 * nuisance - 1)
    return [
        [sx, sy, 0, 0, 0, 0, 0, 0],  # Token 0: initial state + carry slot 0
        [0, 0, nu, 0, 0, 0, 0, 0],   # Token 1: nuisance + carry slot 1
        [0, 0, 0, 0, 0, 0, 0, 0],    # Token 2: op input slot (overwritten each visit)
        [0, 0, 0, 0, 0, 0, 0, scale],  # Token 3: query/readout token
    ]


def embed_op(op_name: str, scale: int = SCALE) -> list[int]:
    """8-dim integer encoding for Token 2 before a visit."""
    spec = OP_BY_NAME[op_name]
    bx, by = state_xy(spec.b, scale)
    a_rot = scale if spec.a == 1 else 0
    a_ref = scale if spec.a == -1 else 0
    return [0, 0, 0, a_rot, a_ref, bx, by, 0]


# Visit-1 prefix bank: 8 prefixes (2 distinct histories per oracle state s1 in 0..3)
# Tuple format: (s0, nuisance, op1)
V1_PREFIXES: tuple[tuple[int, int, str], ...] = (
    (0, 0, "ID"),   # s1 = 0
    (1, 1, "ID"),   # s1 = 1
    (2, 0, "ID"),   # s1 = 2
    (3, 1, "ID"),   # s1 = 3
    (3, 1, "INC"),  # s1 = 0 (alternate history & nuisance)
    (0, 0, "INC"),  # s1 = 1
    (1, 1, "INC"),  # s1 = 2
    (2, 0, "INC"),  # s1 = 3
)

# Canonical 4 Visit-1 prefixes (1 per state s1=0..3, spanning both nuisances)
V1_CANONICAL_4: tuple[tuple[int, int, str], ...] = V1_PREFIXES[:4]
# Alternate 4 Visit-1 prefixes (distinct history & opposite nuisance for same-state tests)
V1_ALT_4: tuple[tuple[int, int, str], ...] = V1_PREFIXES[4:]


def v1_state_of(prefix1: tuple[int, int, str]) -> int:
    s0, _, op1 = prefix1
    return apply_op(s0, op1)


# Visit-2 recipient prefix bank: 16 balanced prefixes
# Built from V1_CANONICAL_4 (s1=0..3) x DEV_REVERSIBLE_OPS (op2 in ID, INC, DEC, ADD2)
# Yields exactly 4 distinct histories ending at each state s2 in 0..3, spanning both nuisances.
# Tuple format: (s0, nuisance, op1, op2)
V2_RECIPIENTS: tuple[tuple[int, int, str, str], ...] = tuple(
    (s0, nu, op1, op2)
    for (s0, nu, op1) in V1_CANONICAL_4
    for op2 in DEV_REVERSIBLE_OPS
)


def v2_state_of(prefix2: tuple[int, int, str, str]) -> int:
    s0, _, op1, op2 = prefix2
    return apply_op(apply_op(s0, op1), op2)


# Canonical 4 Visit-2 recipients for Lean kernel certification:
# 1 per ending state s2=0,1,2,3; spans all 4 op2 in (ID, INC, DEC, ADD2) and both nuisances!
# (s1=0, ID)->0 [nu=0]; (s1=0, INC)->1 [nu=0]; (s1=3, DEC)->2 [nu=1]; (s1=1, ADD2)->3 [nu=1]
V2_CANONICAL_INDICES: tuple[int, ...] = (0, 1, 14, 7)
V2_CANONICAL_4: tuple[tuple[int, int, str, str], ...] = tuple(
    V2_RECIPIENTS[i] for i in V2_CANONICAL_INDICES
)

# Verify exact state coverage of V2_CANONICAL_4
assert tuple(v2_state_of(p) for p in V2_CANONICAL_4) == (0, 1, 2, 3)
assert {p[3] for p in V2_CANONICAL_4} == set(DEV_REVERSIBLE_OPS)
assert {p[1] for p in V2_CANONICAL_4} == {0, 1}

# Prespecified 2-step suffixes for Visit-1 same-visit positive control
V1_POS_CTRL_REVERSIBLE_2STEP: tuple[tuple[str, str], ...] = (
    ("ID", "ID"),      # identity
    ("INC", "ID"),     # reversible
    ("DEC", "ID"),     # inverse
    ("INC", "INC"),    # composition (+2)
    ("INC", "DEC"),    # composition inverse (identity via round-trip)
)
V1_POS_CTRL_RESET_2STEP: tuple[tuple[str, str], ...] = (
    ("ID", "RST0"),    # reset at step 3
    ("RST0", "ID"),    # reset at step 2
)
LEAN_V1_POS_CTRL_2STEP: tuple[tuple[str, str], ...] = (
    ("ID", "ID"),
    ("INC", "INC"),
)


def v2_donor_index_for_state(target_state: int, recipient_index: int) -> int:
    """Deterministically choose a Visit-2 donor prefix ending at target_state
    that differs from recipient_index (so same-state donors always have a distinct history)."""
    candidates = [i for i, p in enumerate(V2_RECIPIENTS) if v2_state_of(p) == target_state and i != recipient_index]
    if not candidates:
        raise ValueError(f"no distinct Visit-2 donor for state {target_state}")
    return candidates[recipient_index % len(candidates)]


def v2_canonical_donor_index_for_state(target_state: int, canonical_recip_idx: int) -> int:
    """For Lean canonical 4-recipient fixture: returns index in 0..3 matching target_state
    for opposite-state pairs, or an alternate Visit-2 prefix for same-state pairs."""
    if target_state != canonical_recip_idx:
        return target_state
    return canonical_recip_idx
