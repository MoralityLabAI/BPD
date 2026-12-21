"""Generalized exact-integer finite-group tasks, models, and non-isomorphism checks for BPD-CYBORG-SCALE-01.

Pure Python standard library for exact integer deployment, evaluation, parity audits, and replay.
Supports:
  - Regime A (Z_4, 4 states): tied recurrent transformers with depth in {3, 5}, d_model in {8, 16},
    d_ff = 3 * d_model, persistent bundle = 3 * d_model (24D or 48D).
  - Regime B (S_3, 6 states, minimal non-abelian group): tied recurrent transformer with depth = 3,
    d_model = 12, d_ff = 36, persistent bundle = 36D.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any, NamedTuple

SCALE = 64
N_TOKENS = 4
NUISANCES = (0, 1)
PERSISTENT_TOKENS = (0, 1, 3)

SCHEMA = "BPD-CYBORG-SCALE-01/integer-transformer/v1"


class OpSpec(NamedTuple):
    name: str
    kind: str  # Z4: "rot"/"ref"/"rst"; S3: "L"/"R"/"RST"
    param: int  # Z4: b in 0..3; S3: group element index in 0..5
    family: str  # "dev_reversible", "dev_reset", "transport_fit_reversible", "transport_fit_reset"


# ---------------------------------------------------------------------------
# Regime A: Z_4 exact algebra (identical op semantics to LVMI-02)
# ---------------------------------------------------------------------------
Z4_OPS: tuple[OpSpec, ...] = (
    OpSpec("ID", "rot", 0, "dev_reversible"),
    OpSpec("INC", "rot", 1, "dev_reversible"),
    OpSpec("ADD2", "rot", 2, "dev_reversible"),
    OpSpec("DEC", "rot", 3, "dev_reversible"),
    OpSpec("RST0", "rst", 0, "dev_reset"),
    OpSpec("RST2", "rst", 2, "dev_reset"),
    OpSpec("REF0", "ref", 0, "transport_fit_reversible"),
    OpSpec("REF1", "ref", 1, "transport_fit_reversible"),
    OpSpec("REF2", "ref", 2, "transport_fit_reversible"),
    OpSpec("REF3", "ref", 3, "transport_fit_reversible"),
    OpSpec("RST1", "rst", 1, "transport_fit_reset"),
    OpSpec("RST3", "rst", 3, "transport_fit_reset"),
)
Z4_OP_NAMES = tuple(o.name for o in Z4_OPS)
Z4_OP_INDEX = {o.name: i for i, o in enumerate(Z4_OPS)}
Z4_OP_BY_NAME = {o.name: o for o in Z4_OPS}
Z4_DEV_REV = ("ID", "INC", "DEC", "ADD2")
Z4_DEV_RST = ("RST0", "RST2")
Z4_DEV_OPS = Z4_DEV_REV + Z4_DEV_RST
Z4_FIT_REV = ("REF0", "REF1", "REF2", "REF3")
Z4_FIT_RST = ("RST1", "RST3")
Z4_FIT_OPS = Z4_FIT_REV + Z4_FIT_RST


def z4_apply(state: int, op_name: str) -> int:
    spec = Z4_OP_BY_NAME[op_name]
    if spec.kind == "rot":
        return (state + spec.param) % 4
    if spec.kind == "ref":
        return (-state + spec.param) % 4
    return spec.param


def z4_state_xy(state: int, scale: int = SCALE) -> tuple[int, int]:
    return ((scale, 0), (0, scale), (-scale, 0), (0, -scale))[state]


def z4_embed_init(s0: int, nu: int, d_model: int, scale: int = SCALE) -> list[list[int]]:
    sx, sy = z4_state_xy(s0, scale)
    nu_v = scale * (2 * nu - 1)
    t0 = [0] * d_model
    t1 = [0] * d_model
    t2 = [0] * d_model
    t3 = [0] * d_model
    t0[0], t0[1] = sx, sy
    t1[2] = nu_v
    t3[7] = scale  # preserves exact LVMI-02 slot for d_model=8 and d_model=16
    return [t0, t1, t2, t3]


def z4_embed_op(op_name: str, d_model: int, scale: int = SCALE) -> list[int]:
    spec = Z4_OP_BY_NAME[op_name]
    bx, by = z4_state_xy(spec.param, scale)
    vec = [0] * d_model
    vec[3] = scale if spec.kind == "rot" else 0
    vec[4] = scale if spec.kind == "ref" else 0
    vec[5] = bx
    vec[6] = by
    return vec


# ---------------------------------------------------------------------------
# Regime B: S_3 minimal non-abelian group (order 6)
# Elements: 0=e, 1=r, 2=r^2, 3=s, 4=sr, 5=sr^2
# Law: (s^p r^i)(s^q r^j) = s^(p+q mod 2) r^((-1)^q * i + j mod 3)
# ---------------------------------------------------------------------------
S3_ELEMENT_NAMES = ("e", "r", "r2", "s", "sr", "sr2")


def s3_mul(a: int, b: int) -> int:
    p, i = a // 3, a % 3
    q, j = b // 3, b % 3
    return ((p + q) % 2) * 3 + (((-1 if q else 1) * i + j) % 3)


S3_OPS: tuple[OpSpec, ...] = (
    # Strictly disjoint DEV_OPS (4 reversible left-mult ops + 2 resets)
    OpSpec("ID", "L", 0, "dev_reversible"),       # g |-> e*g = g
    OpSpec("R", "L", 1, "dev_reversible"),        # g |-> r*g   (order 3)
    OpSpec("R2", "L", 2, "dev_reversible"),       # g |-> r^2*g (order 3)
    OpSpec("S", "L", 3, "dev_reversible"),        # g |-> s*g   (involution; R*S != S*R)
    OpSpec("RST_E", "RST", 0, "dev_reset"),       # g |-> e
    OpSpec("RST_S", "RST", 3, "dev_reset"),       # g |-> s
    # Strictly disjoint TRANSPORT_FIT_OPS (6 reversible + 2 resets)
    OpSpec("L_SR", "L", 4, "transport_fit_reversible"),   # g |-> (sr)*g
    OpSpec("L_SR2", "L", 5, "transport_fit_reversible"),  # g |-> (sr^2)*g
    OpSpec("R_R", "R", 1, "transport_fit_reversible"),    # g |-> g*r
    OpSpec("R_R2", "R", 2, "transport_fit_reversible"),   # g |-> g*r^2
    OpSpec("R_S", "R", 3, "transport_fit_reversible"),    # g |-> g*s
    OpSpec("R_SR", "R", 4, "transport_fit_reversible"),   # g |-> g*(sr)
    OpSpec("RST_R", "RST", 1, "transport_fit_reset"),     # g |-> r
    OpSpec("RST_R2", "RST", 2, "transport_fit_reset"),    # g |-> r^2
)
S3_OP_NAMES = tuple(o.name for o in S3_OPS)
S3_OP_INDEX = {o.name: i for i, o in enumerate(S3_OPS)}
S3_OP_BY_NAME = {o.name: o for o in S3_OPS}
S3_DEV_REV = ("ID", "R", "R2", "S")
S3_DEV_RST = ("RST_E", "RST_S")
S3_DEV_OPS = S3_DEV_REV + S3_DEV_RST
S3_FIT_REV = ("L_SR", "L_SR2", "R_R", "R_R2", "R_S", "R_SR")
S3_FIT_RST = ("RST_R", "RST_R2")
S3_FIT_OPS = S3_FIT_REV + S3_FIT_RST

# Non-commuting pairs (a, b) with apply(apply(g, a), b) != apply(apply(g, b), a)
S3_NON_COMMUTING_PAIRS: tuple[tuple[str, str], ...] = (
    ("R", "S"),
    ("R2", "S"),
)


def s3_apply(state: int, op_name: str) -> int:
    spec = S3_OP_BY_NAME[op_name]
    if spec.kind == "L":
        return s3_mul(spec.param, state)
    if spec.kind == "R":
        return s3_mul(state, spec.param)
    return spec.param


def s3_state_xy(state: int, scale: int = SCALE) -> tuple[int, int]:
    # Regular hexagon integer lattice points (radius ~= 64, min neighbor dist^2 = 4049)
    half = scale // 2
    y = int(round(scale * 0.8660254037844386))  # 55 for scale=64
    return (
        (scale, 0),
        (half, y),
        (-half, y),
        (-scale, 0),
        (-half, -y),
        (half, -y),
    )[state]


def s3_embed_init(s0: int, nu: int, d_model: int, scale: int = SCALE) -> list[list[int]]:
    sx, sy = s3_state_xy(s0, scale)
    nu_v = scale * (2 * nu - 1)
    t0 = [0] * d_model
    t1 = [0] * d_model
    t2 = [0] * d_model
    t3 = [0] * d_model
    t0[0], t0[1] = sx, sy
    t1[2] = nu_v
    t3[12] = scale  # orthogonal to Token 0 [0:2], Token 1 [2], Token 2 [3:12]
    return [t0, t1, t2, t3]


def s3_embed_op(op_name: str, d_model: int, scale: int = SCALE) -> list[int]:
    spec = S3_OP_BY_NAME[op_name]
    vec = [0] * d_model
    # Orthogonal to Token 0 [0:2], Token 1 [2], Token 3 [12]
    if spec.kind == "L":
        vec[3] = scale
    elif spec.kind == "R":
        vec[4] = scale
    else:
        vec[5] = scale
    vec[6 + spec.param] = scale  # coords 6..11 one-hot element in S_3
    return vec


# ---------------------------------------------------------------------------
# Unified Regime Specification & Canonical Prefix Banks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RegimeSpec:
    regime_id: str
    group_name: str  # "Z4" or "S3"
    n_states: int
    d_model: int
    d_ff: int
    depth: int
    scale: int
    ops: tuple[OpSpec, ...]
    dev_rev_ops: tuple[str, ...]
    dev_rst_ops: tuple[str, ...]
    fit_rev_ops: tuple[str, ...]
    fit_rst_ops: tuple[str, ...]
    primary_n_cal: int
    cal_n_list: tuple[int, ...]
    fit_seeds: tuple[int, ...]
    dev_seeds: tuple[int, ...]
    smoke_seed: int
    op_chain_default: str  # "cycle" or "fixed"

    @property
    def persistent_dim(self) -> int:
        return len(PERSISTENT_TOKENS) * self.d_model

    @property
    def op_names(self) -> tuple[str, ...]:
        return tuple(o.name for o in self.ops)

    @property
    def op_index(self) -> dict[str, int]:
        return {o.name: i for i, o in enumerate(self.ops)}

    @property
    def dev_ops(self) -> tuple[str, ...]:
        return self.dev_rev_ops + self.dev_rst_ops

    @property
    def fit_ops(self) -> tuple[str, ...]:
        return self.fit_rev_ops + self.fit_rst_ops

    @property
    def v1_slice_indices(self) -> tuple[int, int]:
        # H[3][0:2] inside flatten_persistent (Tokens 0, 1, 3)
        base = 2 * self.d_model
        return (base, base + 1)

    def apply_op(self, state: int, op_name: str) -> int:
        return z4_apply(state, op_name) if self.group_name == "Z4" else s3_apply(state, op_name)

    def apply_seq(self, state: int, ops: tuple[str, ...] | list[str]) -> int:
        s = state
        for op in ops:
            s = self.apply_op(s, op)
        return s

    def state_xy(self, state: int) -> tuple[int, int]:
        return z4_state_xy(state, self.scale) if self.group_name == "Z4" else s3_state_xy(state, self.scale)

    def embed_init(self, s0: int, nu: int) -> list[list[int]]:
        return (
            z4_embed_init(s0, nu, self.d_model, self.scale)
            if self.group_name == "Z4"
            else s3_embed_init(s0, nu, self.d_model, self.scale)
        )

    def embed_op(self, op_name: str) -> list[int]:
        return (
            z4_embed_op(op_name, self.d_model, self.scale)
            if self.group_name == "Z4"
            else s3_embed_op(op_name, self.d_model, self.scale)
        )

    def canonical_transition_table(self) -> list[list[int]]:
        return [[self.apply_op(q, op.name) for op in self.ops] for q in range(self.n_states)]

    def wrong_rule_tables(self) -> dict[str, list[list[int]]]:
        t_true = self.canonical_transition_table()
        n_ops = len(self.ops)
        if self.group_name == "Z4":
            swaps = (
                (Z4_OP_INDEX["ID"], Z4_OP_INDEX["ADD2"]),
                (Z4_OP_INDEX["INC"], Z4_OP_INDEX["DEC"]),
                (Z4_OP_INDEX["REF0"], Z4_OP_INDEX["REF1"]),
                (Z4_OP_INDEX["REF2"], Z4_OP_INDEX["REF3"]),
            )
            t_swap = [row[:] for row in t_true]
            for row in t_swap:
                for a, b in swaps:
                    row[a], row[b] = row[b], row[a]
            t_shift = [[t_true[(q + op_i) % 4][op_i] for op_i in range(n_ops)] for q in range(4)]
            return {"swap_ops": t_swap, "row_shift": t_shift}
        # S_3: THREE distinct non-isomorphic wrong-rule tables!
        # 1. right_action: reverses left<->right multiplication order (same group S_3, same orders!)
        t_rflip = []
        for q in range(6):
            row = []
            for op in self.ops:
                if op.kind == "L":
                    row.append(s3_mul(q, op.param))
                elif op.kind == "R":
                    row.append(s3_mul(op.param, q))
                else:
                    row.append(op.param)
            t_rflip.append(row)
        # 2. abelian_z6: cyclic abelian group Z_6 of the exact same order 6!
        z6_shift = {
            "ID": 0, "R": 2, "R2": 4, "S": 3,
            "L_SR": 1, "L_SR2": 5, "R_R": 2, "R_R2": 4, "R_S": 3, "R_SR": 1,
        }
        t_z6 = [
            [op.param if op.kind == "RST" else (q + z6_shift[op.name]) % 6 for op in self.ops]
            for q in range(6)
        ]
        # 3. swap_ops: swaps R<->S, ID<->R2, and cal ops pairwise
        swap_map = {
            "ID": ("L", 2), "R2": ("L", 0), "R": ("L", 3), "S": ("L", 1),
            "L_SR": ("L", 5), "L_SR2": ("L", 4),
            "R_R": ("R", 3), "R_S": ("R", 1), "R_R2": ("R", 4), "R_SR": ("R", 2),
        }
        t_swap = []
        for q in range(6):
            row = []
            for op in self.ops:
                if op.name in swap_map:
                    nk, np_ = swap_map[op.name]
                    row.append(s3_mul(np_, q) if nk == "L" else s3_mul(q, np_))
                else:
                    row.append(op.param)
            t_swap.append(row)
        return {"right_action": t_rflip, "abelian_z6": t_z6, "swap_ops": t_swap}


def build_regimes(n_dev_a: int = 24, n_dev_s3: int = 24) -> dict[str, RegimeSpec]:
    return {
        "A1_depth5_d8": RegimeSpec(
            regime_id="A1_depth5_d8",
            group_name="Z4",
            n_states=4,
            d_model=8,
            d_ff=24,
            depth=5,
            scale=SCALE,
            ops=Z4_OPS,
            dev_rev_ops=Z4_DEV_REV,
            dev_rst_ops=Z4_DEV_RST,
            fit_rev_ops=Z4_FIT_REV,
            fit_rst_ops=Z4_FIT_RST,
            primary_n_cal=16,
            cal_n_list=(8, 16, 32),
            fit_seeds=tuple(range(1901, 1909)),
            dev_seeds=tuple(range(1001, 1001 + n_dev_a)),
            smoke_seed=991,
            op_chain_default="fixed",
        ),
        "A2_depth3_d16": RegimeSpec(
            regime_id="A2_depth3_d16",
            group_name="Z4",
            n_states=4,
            d_model=16,
            d_ff=48,
            depth=3,
            scale=SCALE,
            ops=Z4_OPS,
            dev_rev_ops=Z4_DEV_REV,
            dev_rst_ops=Z4_DEV_RST,
            fit_rev_ops=Z4_FIT_REV,
            fit_rst_ops=Z4_FIT_RST,
            primary_n_cal=16,
            cal_n_list=(8, 16, 32),
            fit_seeds=tuple(range(1911, 1919)),
            dev_seeds=tuple(range(1101, 1101 + n_dev_a)),
            smoke_seed=992,
            op_chain_default="fixed",
        ),
        "A3_depth5_d16": RegimeSpec(
            regime_id="A3_depth5_d16",
            group_name="Z4",
            n_states=4,
            d_model=16,
            d_ff=48,
            depth=5,
            scale=SCALE,
            ops=Z4_OPS,
            dev_rev_ops=Z4_DEV_REV,
            dev_rst_ops=Z4_DEV_RST,
            fit_rev_ops=Z4_FIT_REV,
            fit_rst_ops=Z4_FIT_RST,
            primary_n_cal=16,
            cal_n_list=(8, 16, 32),
            fit_seeds=tuple(range(1921, 1929)),
            dev_seeds=tuple(range(1201, 1201 + n_dev_a)),
            smoke_seed=993,
            op_chain_default="fixed",
        ),
        "B_S3_depth3_d16": RegimeSpec(
            regime_id="B_S3_depth3_d16",
            group_name="S3",
            n_states=6,
            d_model=16,
            d_ff=64,
            depth=3,
            scale=SCALE,
            ops=S3_OPS,
            dev_rev_ops=S3_DEV_REV,
            dev_rst_ops=S3_DEV_RST,
            fit_rev_ops=S3_FIT_REV,
            fit_rst_ops=S3_FIT_RST,
            primary_n_cal=24,
            cal_n_list=(12, 24, 36),
            fit_seeds=tuple(range(2901, 2909)),
            dev_seeds=tuple(range(2001, 2001 + n_dev_s3)),
            smoke_seed=995,
            op_chain_default="cycle",
        ),
    }


def make_fit_v1_prefixes(spec: RegimeSpec) -> tuple[tuple[int, int, str], ...]:
    """Unlabeled Visit-1 prefixes strictly from TRANSPORT_FIT_OPS for fitting shared c_v1."""
    op1 = "REF0" if spec.group_name == "Z4" else "R_S"
    return tuple((s0, nu, op1) for s0 in range(spec.n_states) for nu in NUISANCES)


def make_cal_prefixes(spec: RegimeSpec, n_cal: int) -> tuple[tuple[int, int, tuple[str, ...]], ...]:
    """Strictly disjoint unlabeled calibration prefixes of length == spec.depth (TRANSPORT_FIT_OPS ONLY).

    Every state in 0..K-1 is visited evenly (n_cal / K samples per state) at EVERY visit V1..VD.
    """
    K = spec.n_states
    if n_cal % K != 0:
        raise ValueError(f"n_cal={n_cal} must be divisible by n_states={K}")
    m = n_cal // K
    if spec.group_name == "Z4":
        op1 = "REF0"
        if m == 2:
            op2_bank = ("REF0", "REF1")
            nus = lambda s0, j: (s0 + j) % 2
        elif m == 4:
            op2_bank = ("REF0", "REF1", "REF2", "REF3")
            nus = lambda s0, j: (s0 + j) % 2
        elif m == 8:
            op2_bank = ("REF0", "REF1", "REF2", "REF3", "REF0", "REF1", "REF2", "REF3")
            nus = lambda s0, j: j // 4
        else:
            raise ValueError(f"unsupported Z4 n_cal={n_cal}")
        out = []
        for s0 in range(4):
            for j, op2 in enumerate(op2_bank):
                ops = [op1, op2]
                for v in range(2, spec.depth):
                    # Cycle through all 4 REF ops across depth so no single-op drift dominates
                    ops.append(Z4_FIT_REV[(j + v) % 4] if spec.op_chain_default == "cycle" else "REF0")
                out.append((s0, nus(s0, j), tuple(ops)))
        return tuple(out)
    else:
        op1 = "R_S"
        if m == 2:
            op2_bank = ("L_SR", "R_R")
        elif m == 4:
            op2_bank = ("L_SR", "L_SR2", "R_R", "R_R2")
        elif m == 6:
            op2_bank = ("L_SR", "L_SR2", "R_R", "R_R2", "R_S", "R_SR")
        else:
            raise ValueError(f"unsupported S3 n_cal={n_cal}")
        out = []
        for s0 in range(6):
            for j, op2 in enumerate(op2_bank):
                ops = [op1, op2]
                for v in range(2, spec.depth):
                    ops.append(S3_FIT_REV[(j + v) % len(S3_FIT_REV)])
                out.append((s0, (s0 + j) % 2, tuple(ops)))
        return tuple(out)


def assert_disjoint_cal_prefixes(spec: RegimeSpec, prefixes: tuple[tuple[int, int, tuple[str, ...]], ...]) -> None:
    dev_set = set(spec.dev_ops)
    fit_set = set(spec.fit_ops)
    eval_set = set(make_eval_prefixes(spec))
    for s0, nu, ops in prefixes:
        if len(ops) != spec.depth:
            raise AssertionError(f"cal prefix len {len(ops)} != depth {spec.depth}")
        if (s0, nu, ops[:-1]) in eval_set:
            raise AssertionError(f"cal prefix overlaps eval prefixes: {(s0, nu, ops)}")
        for op in ops:
            if op in dev_set:
                raise AssertionError(f"cal prefix leaks DEV_OP {op!r}")
            if op not in fit_set:
                raise AssertionError(f"cal prefix op {op!r} not in TRANSPORT_FIT_OPS")


def make_eval_prefixes(spec: RegimeSpec) -> tuple[tuple[int, int, tuple[str, ...]], ...]:
    """Balanced evaluation prefixes of length (depth - 1), strictly DEV_REVERSIBLE_OPS.

    Z4 depth=3: exact LVMI-02 PRIMARY_PREFIXES_32 (32 prefixes: 8 v1 x 4 dev_rev).
    Z4 depth=5: 32 balanced length-4 prefixes (8 histories per ending state s4, spanning both nu & all 4 ops at every visit).
    S3 depth=3: 48 balanced length-2 prefixes (6 s0 x 2 nu x 4 dev_rev).
    """
    if spec.group_name == "Z4" and spec.depth == 3:
        v1 = (
            (0, 0, "ID"), (1, 1, "ID"), (2, 0, "ID"), (3, 1, "ID"),
            (3, 1, "INC"), (0, 0, "INC"), (1, 1, "INC"), (2, 0, "INC"),
        )
        return tuple((s0, nu, (op1, op2)) for (s0, nu, op1) in v1 for op2 in Z4_DEV_REV)
    if spec.group_name == "Z4" and spec.depth == 5:
        v1 = (
            (0, 0, "ID"), (1, 1, "ID"), (2, 0, "ID"), (3, 1, "ID"),
            (3, 1, "INC"), (0, 0, "INC"), (1, 1, "INC"), (2, 0, "INC"),
        )
        by_shift = ("ID", "INC", "ADD2", "DEC")
        out = []
        for idx, (s0, nu, op1) in enumerate(v1):
            for j in range(4):
                op2 = by_shift[j]
                op3 = by_shift[(idx + j) % 4]
                op4 = by_shift[(2 * idx - j) % 4]
                out.append((s0, nu, (op1, op2, op3, op4)))
        return tuple(out)
    if spec.group_name == "S3" and spec.depth == 3:
        return tuple(
            (s0, nu, ("ID" if (s0 + nu) % 2 == 0 else "R", op2))
            for s0 in range(6)
            for nu in NUISANCES
            for op2 in S3_DEV_REV
        )
    raise ValueError(f"unsupported eval prefix spec: {spec.regime_id}")


def make_cf_recipients(spec: RegimeSpec) -> tuple[tuple[int, int, tuple[str, ...]], ...]:
    """Balanced Visit-2 recipient prefixes (s0, nu, (op1, op2)) for counterfactual override."""
    if spec.group_name == "Z4":
        v1 = ((0, 0, "ID"), (1, 1, "ID"), (2, 0, "ID"), (3, 1, "ID"))
        return tuple((s0, nu, (op1, op2)) for (s0, nu, op1) in v1 for op2 in Z4_DEV_REV)  # 16
    # S_3: 12 recipients (2 per state s2 in 0..5, spanning both nuisances)
    return tuple(
        (s0, nu, ("ID", "ID" if nu == 0 else "S"))
        for s0 in range(6)
        for nu in NUISANCES
    )


# ---------------------------------------------------------------------------
# Non-isomorphism mathematical proofs
# ---------------------------------------------------------------------------
def is_output_relabel_isomorphic(t1: list[list[int]], t2: list[list[int]], col_indices: list[int] | None = None) -> bool:
    """True iff there exists a bijection pi on 0..K-1 with t2[q][c] == pi(t1[q][c]) for all q, c."""
    K = len(t1)
    cols = list(range(len(t1[0]))) if col_indices is None else col_indices
    for perm in itertools.permutations(range(K)):
        if all(t2[q][c] == perm[t1[q][c]] for q in range(K) for c in cols):
            return True
    return False


def is_joint_state_relabel_isomorphic(t1: list[list[int]], t2: list[list[int]], col_indices: list[int] | None = None) -> bool:
    """True iff there exist bijections (pi_in, pi_out) with t2[q][c] == pi_out(t1[pi_in(q)][c]) for all q, c."""
    K = len(t1)
    cols = list(range(len(t1[0]))) if col_indices is None else col_indices
    # If column 0 is a bijection in both t1 and t2, pi_out is uniquely determined by pi_in!
    col0_bij = (
        sorted(t1[q][0] for q in range(K)) == list(range(K))
        and sorted(t2[q][0] for q in range(K)) == list(range(K))
    )
    if col0_bij:
        for pi_in in itertools.permutations(range(K)):
            pi_out = [0] * K
            for q in range(K):
                pi_out[t1[pi_in[q]][0]] = t2[q][0]
            if all(t2[q][c] == pi_out[t1[pi_in[q]][c]] for q in range(K) for c in cols):
                return True
        return False
    for pi_in in itertools.permutations(range(K)):
        for pi_out in itertools.permutations(range(K)):
            if all(t2[q][c] == pi_out[t1[pi_in[q]][c]] for q in range(K) for c in cols):
                return True
    return False


# ---------------------------------------------------------------------------
# Pure-Python Exact-Integer Tied Transformer Semantics
# ---------------------------------------------------------------------------
def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def flatten_persistent(state: list[list[int]]) -> list[int]:
    out: list[int] = []
    for t in PERSISTENT_TOKENS:
        out.extend(state[t])
    return out


def unflatten_persistent(vec: list[int], d_model: int) -> list[list[int]]:
    if len(vec) != 3 * d_model:
        raise ValueError(f"expected {3 * d_model} ints, got {len(vec)}")
    return [vec[0:d_model], vec[d_model:2 * d_model], [0] * d_model, vec[2 * d_model:3 * d_model]]


def _is_int(x: Any) -> bool:
    return type(x) is int


def validate_scale_model(model: dict[str, Any], spec: RegimeSpec) -> None:
    if model.get("schema") != SCHEMA:
        raise ValueError(f"bad schema: {model.get('schema')!r}")
    if model.get("architecture") != "tied":
        raise ValueError("only tied architecture supported in BPD-CYBORG-SCALE-01")
    for k, exp in (
        ("regime_id", spec.regime_id),
        ("d_model", spec.d_model),
        ("d_ff", spec.d_ff),
        ("depth", spec.depth),
        ("n_tokens", N_TOKENS),
        ("n_classes", spec.n_states),
        ("scale", spec.scale),
    ):
        if model.get(k) != exp or (isinstance(exp, int) and not _is_int(model.get(k))):
            raise ValueError(f"mismatch on {k}: {model.get(k)!r} != {exp!r}")
    blocks = model.get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 1:
        raise ValueError("expected exactly 1 tied block")
    b = blocks[0]
    for name, rows, cols in (
        ("attention_weight", spec.d_model, spec.d_model),
        ("mlp_in_weight", spec.d_ff, spec.d_model),
        ("mlp_out_weight", spec.d_model, spec.d_ff),
    ):
        m = b.get(name)
        if not isinstance(m, list) or len(m) != rows or any(len(r) != cols or any(not _is_int(v) for v in r) for r in m):
            raise ValueError(f"malformed matrix {name}")
    for name, ln in (("attention_bias", spec.d_model), ("mlp_in_bias", spec.d_ff), ("mlp_out_bias", spec.d_model)):
        v = b.get(name)
        if not isinstance(v, list) or len(v) != ln or any(not _is_int(x) for x in v):
            raise ValueError(f"malformed bias {name}")
    hw = model.get("head_weight")
    hb = model.get("head_bias")
    if not isinstance(hw, list) or len(hw) != spec.n_states or any(len(r) != spec.d_model or any(not _is_int(v) for v in r) for r in hw):
        raise ValueError("malformed head_weight")
    if not isinstance(hb, list) or len(hb) != spec.n_states or any(not _is_int(v) for v in hb):
        raise ValueError("malformed head_bias")


def affine(weight: list[list[int]], bias: list[int], x: list[int], scale: int) -> list[int]:
    return [
        sum(w * v for w, v in zip(row, x, strict=True)) // scale + b
        for row, b in zip(weight, bias, strict=True)
    ]


def inject_op(state: list[list[int]], op_name: str, spec: RegimeSpec) -> list[list[int]]:
    out = [row[:] for row in state]
    out[2] = spec.embed_op(op_name)
    return out


def block_forward(block: dict[str, Any], state: list[list[int]], d_model: int, scale: int) -> list[list[int]]:
    mean = [sum(tok[c] for tok in state) // N_TOKENS for c in range(d_model)]
    att = affine(block["attention_weight"], block["attention_bias"], mean, scale)
    result: list[list[int]] = []
    for tok in state:
        res = [tok[c] + att[c] for c in range(d_model)]
        hid = [max(0, z) for z in affine(block["mlp_in_weight"], block["mlp_in_bias"], res, scale)]
        upd = affine(block["mlp_out_weight"], block["mlp_out_bias"], hid, scale)
        result.append([res[c] + upd[c] for c in range(d_model)])
    return result


def step_visit(model: dict[str, Any], state: list[list[int]], op_name: str, spec: RegimeSpec) -> list[list[int]]:
    return block_forward(model["blocks"][0], inject_op(state, op_name, spec), spec.d_model, spec.scale)


def visit1_state(model: dict[str, Any], s0: int, nu: int, op1: str, spec: RegimeSpec) -> list[list[int]]:
    return step_visit(model, spec.embed_init(s0, nu), op1, spec)


def head_logits(model: dict[str, Any], state: list[list[int]], scale: int) -> list[int]:
    return affine(model["head_weight"], model["head_bias"], state[3], scale)


def argmax_k(logits: list[int]) -> int:
    best_i = 0
    best_v = logits[0]
    for i in range(1, len(logits)):
        if logits[i] > best_v:
            best_v = logits[i]
            best_i = i
    return best_i


def clean_rollout_states(model: dict[str, Any], s0: int, nu: int, ops: tuple[str, ...] | list[str], spec: RegimeSpec) -> list[list[list[int]]]:
    """Return [H_1, H_2, ..., H_{len(ops)}]."""
    h = spec.embed_init(s0, nu)
    out = []
    for op in ops:
        h = step_visit(model, h, op, spec)
        out.append(h)
    return out


def clean_rollout_logits(model: dict[str, Any], s0: int, nu: int, ops: tuple[str, ...] | list[str], spec: RegimeSpec) -> list[int]:
    h = clean_rollout_states(model, s0, nu, ops, spec)[-1]
    return head_logits(model, h, spec.scale)


def generate_sham_permutations(dim: int, forbidden_pair: tuple[int, int]) -> list[list[int]]:
    """4 deterministic exact-L2^2-preserving coordinate derangements moving forbidden_pair off itself."""
    import random
    seeds = (70001, 70002, 70003, 70004)
    block = set(forbidden_pair)
    perms: list[list[int]] = []
    for s in seeds:
        rng = random.Random(s)
        items = list(range(dim))
        for _ in range(20000):
            rng.shuffle(items)
            if all(items[i] != i for i in range(dim)) and all(items[i] not in block for i in block):
                perms.append(items[:])
                break
        else:
            raise RuntimeError(f"failed to generate derangement dim={dim} seed={s}")
    if len({tuple(p) for p in perms}) != len(perms):
        raise RuntimeError("duplicate sham permutations")
    return perms


def state_derangements(k: int) -> tuple[tuple[int, ...], ...]:
    if k == 4:
        return ((1, 2, 3, 0), (2, 3, 0, 1), (3, 0, 1, 2), (1, 0, 3, 2))
    if k == 6:
        return (
            (1, 2, 3, 4, 5, 0),
            (2, 3, 4, 5, 0, 1),
            (3, 4, 5, 0, 1, 2),
            (5, 4, 3, 2, 1, 0),
        )
    raise ValueError(f"unsupported k={k}")
