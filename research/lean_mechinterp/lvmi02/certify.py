"""Lean 4.19.0 kernel-checked certification of exported LVMI02 integer models.

Only exact exported integer models and integer transport operators (M_int, P_0 M_int)
are certified inside Lean's kernel. Float64 training and float transport rounding
discrepancies remain explicitly outside the Lean certificate scope.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any

from model import (
    argmax4,
    clean_2visit_logits,
    resume_from_v1_to_v2,
    resume_from_v2_to_logits,
    validate_model,
    visit1_state,
    visit2_state,
)
from task import (
    LEAN_DEV_OPS,
    LEAN_V1_POS_CTRL_2STEP,
    V1_CANONICAL_4,
    V2_CANONICAL_4,
    apply_op,
    apply_seq,
    v1_state_of,
    v2_state_of,
)
from transport import (
    PERSISTENT_DIM,
    add_persistent_delta,
    l2_sq,
    raw_shift_delta24,
    transport_int_delta24,
    visit1_narrow_delta,
)

HERE = Path(__file__).resolve().parent
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
REQUIRED_LEAN_VERSION = "4.19.0"

STRUCTURAL_THEOREMS = [
    "LVMI02.donor_capture_v1_independent_of_suffix",
    "LVMI02.donor_capture_v2_independent_of_suffix",
    "LVMI02.token2_not_causally_upstream",
    "LVMI02.upstream_bundle_matches_donor",
    "LVMI02.tied_three_visit_unroll",
    "LVMI02.perm_preserves_l2Sq",
]


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _is_int(x: Any) -> bool:
    return type(x) is int


def validate_transport_spec(spec: dict[str, Any]) -> None:
    if not isinstance(spec, dict):
        raise ValueError("transport spec must be a JSON object")
    for key in ("m_int", "sham0_m_int"):
        mat = spec.get(key)
        if not isinstance(mat, list) or len(mat) != PERSISTENT_DIM:
            raise ValueError(f"{key} must be a 24x2 integer matrix")
        for row in mat:
            if not isinstance(row, list) or len(row) != 2 or any(not _is_int(v) for v in row):
                raise ValueError(f"{key} rows must be pairs of ints")


def exact_canonical_tables(
    model: dict[str, Any],
    transport_spec: dict[str, Any],
    *,
    include_2visit: bool = False,
) -> dict[str, Any]:
    """Compute exact integer tables for the canonical 4-state Lean certificate fixture."""
    validate_model(model)
    validate_transport_spec(transport_spec)
    scale = model["scale"]
    m_int = transport_spec["m_int"]
    sham0_m_int = transport_spec["sham0_m_int"]

    v1_states = [visit1_state(model, p) for p in V1_CANONICAL_4]
    v2_states = [visit2_state(model, p) for p in V2_CANONICAL_4]

    # Clean 3-visit: 4 canonical recipients x 5 LEAN_DEV_OPS = 20 cases
    clean_logits: list[list[int]] = []
    clean_targets: list[int] = []
    for r_idx, p2 in enumerate(V2_CANONICAL_4):
        s2 = v2_state_of(p2)
        for op3 in LEAN_DEV_OPS:
            clean_logits.append(resume_from_v2_to_logits(model, v2_states[r_idx], op3))
            clean_targets.append(apply_op(s2, op3))
    clean_wrong = [i for i, (lg, y) in enumerate(zip(clean_logits, clean_targets)) if argmax4(lg) != y]

    # Visit-1 same-visit positive control: 12 opposite pairs x 2 two-step suffixes = 24 cases
    # Factor out Visit-2 intermediate states for (pair, op2)
    v1_opp_pairs = [(r, s_star) for r in range(4) for s_star in range(4) if s_star != r]
    v1_pos_mid_states: list[list[list[int]]] = []
    v1_pos_logits: list[list[int]] = []
    v1_pos_targets: list[int] = []
    for r_idx, s_star in v1_opp_pairs:
        d2 = visit1_narrow_delta(v1_states, r_idx, s_star)
        patched_v1 = add_persistent_delta(v1_states[r_idx], raw_shift_delta24(d2))
        for op2, op3 in LEAN_V1_POS_CTRL_2STEP:
            mid = resume_from_v1_to_v2(model, patched_v1, op2)
            v1_pos_mid_states.append(mid)
            v1_pos_logits.append(resume_from_v2_to_logits(model, mid, op3))
            v1_pos_targets.append(apply_seq(s_star, (op2, op3)))
    v1_pos_wrong = [i for i, (lg, y) in enumerate(zip(v1_pos_logits, v1_pos_targets)) if argmax4(lg) != y]

    # Visit-2 cross-visit arms on 12 opposite pairs x 5 LEAN_DEV_OPS = 60 cases each
    v2_opp_pairs = [(r, s_star) for r in range(4) for s_star in range(4) if s_star != v2_state_of(V2_CANONICAL_4[r])]
    raw_logits: list[list[int]] = []
    trans_logits: list[list[int]] = []
    sham_logits: list[list[int]] = []
    bundle_v2_logits: list[list[int]] = []
    arm_targets: list[int] = []
    sham_dose_sq_pairs: list[tuple[int, int]] = []

    for r_idx, s_star in v2_opp_pairs:
        s2 = v2_state_of(V2_CANONICAL_4[r_idx])
        d2 = visit1_narrow_delta(v1_states, s2, s_star)
        d_raw = raw_shift_delta24(d2)
        d_trans = transport_int_delta24(d2, m_int, scale)
        d_sham = transport_int_delta24(d2, sham0_m_int, scale)
        sham_dose_sq_pairs.append((l2_sq(d_trans), l2_sq(d_sham)))
        st_raw = add_persistent_delta(v2_states[r_idx], d_raw)
        st_trans = add_persistent_delta(v2_states[r_idx], d_trans)
        st_sham = add_persistent_delta(v2_states[r_idx], d_sham)
        for op_idx, op3 in enumerate(LEAN_DEV_OPS):
            raw_logits.append(resume_from_v2_to_logits(model, st_raw, op3))
            trans_logits.append(resume_from_v2_to_logits(model, st_trans, op3))
            sham_logits.append(resume_from_v2_to_logits(model, st_sham, op3))
            # By token2_not_causally_upstream, Visit-2 donor upstream bundle matches clean logits of donor s_star!
            bundle_v2_logits.append(clean_logits[s_star * len(LEAN_DEV_OPS) + op_idx])
            arm_targets.append(apply_op(s_star, op3))

    # Visit-1 donor upstream bundle (4 donors x 5 LEAN_DEV_OPS = 20 cases; recipient-invariant!)
    bundle_v1_logits: list[list[int]] = []
    bundle_v1_targets: list[int] = []
    for d_idx in range(4):
        for op3 in LEAN_DEV_OPS:
            bundle_v1_logits.append(resume_from_v2_to_logits(model, v1_states[d_idx], op3))
            bundle_v1_targets.append(apply_op(d_idx, op3))

    def wrong_of(lgs: list[list[int]], tgts: list[int]) -> list[int]:
        return [i for i, (lg, y) in enumerate(zip(lgs, tgts)) if argmax4(lg) != y]

    def rev_sim_count(lgs: list[list[int]], tgts: list[int], n_pairs: int) -> int:
        # First 4 ops of LEAN_DEV_OPS are ID, INC, DEC, ADD2
        ok_pairs = 0
        stride = len(LEAN_DEV_OPS)
        for p in range(n_pairs):
            if all(argmax4(lgs[p * stride + k]) == tgts[p * stride + k] for k in range(4)):
                ok_pairs += 1
        return ok_pairs

    out: dict[str, Any] = {
        "v1_states": v1_states,
        "v2_states": v2_states,
        "v1_pos_mid_states": v1_pos_mid_states,
        "clean_logits": clean_logits,
        "clean_targets": clean_targets,
        "clean_wrong_indices": clean_wrong,
        "v1_pos_logits": v1_pos_logits,
        "v1_pos_targets": v1_pos_targets,
        "v1_pos_wrong_indices": v1_pos_wrong,
        "raw_logits": raw_logits,
        "trans_logits": trans_logits,
        "sham_logits": sham_logits,
        "bundle_v2_logits": bundle_v2_logits,
        "arm_targets": arm_targets,
        "raw_wrong_indices": wrong_of(raw_logits, arm_targets),
        "trans_wrong_indices": wrong_of(trans_logits, arm_targets),
        "sham_wrong_indices": wrong_of(sham_logits, arm_targets),
        "bundle_v2_wrong_indices": wrong_of(bundle_v2_logits, arm_targets),
        "bundle_v1_logits": bundle_v1_logits,
        "bundle_v1_targets": bundle_v1_targets,
        "bundle_v1_wrong_indices": wrong_of(bundle_v1_logits, bundle_v1_targets),
        "raw_rev_sim_correct": rev_sim_count(raw_logits, arm_targets, 12),
        "trans_rev_sim_correct": rev_sim_count(trans_logits, arm_targets, 12),
        "sham_rev_sim_correct": rev_sim_count(sham_logits, arm_targets, 12),
        "bundle_v2_rev_sim_correct": rev_sim_count(bundle_v2_logits, arm_targets, 12),
        "sham_dose_sq_pairs": sham_dose_sq_pairs,
        "all_sham_doses_equal": all(a == b for a, b in sham_dose_sq_pairs),
        "include_2visit": include_2visit,
    }
    if include_2visit:
        clean_2v_logits: list[list[int]] = []
        clean_2v_targets: list[int] = []
        for idx, p1 in enumerate(V1_CANONICAL_4):
            s1 = v1_state_of(p1)
            for op2 in LEAN_DEV_OPS:
                clean_2v_logits.append(clean_2visit_logits(model, p1, op2))
                clean_2v_targets.append(apply_op(s1, op2))
        out["clean_2v_logits"] = clean_2v_logits
        out["clean_2v_targets"] = clean_2v_targets
        out["clean_2v_wrong_indices"] = wrong_of(clean_2v_logits, clean_2v_targets)
    return out


def lean_lit(val: Any) -> str:
    if isinstance(val, list):
        return "[" + ", ".join(lean_lit(v) for v in val) + "]"
    if type(val) is bool:
        return "true" if val else "false"
    if type(val) is int:
        return f"({val})" if val < 0 else str(val)
    raise TypeError(type(val))


def _block_lit(block: dict[str, Any]) -> str:
    fields = (
        ("attentionWeight", "attention_weight"),
        ("attentionBias", "attention_bias"),
        ("mlpInWeight", "mlp_in_weight"),
        ("mlpInBias", "mlp_in_bias"),
        ("mlpOutWeight", "mlp_out_weight"),
        ("mlpOutBias", "mlp_out_bias"),
    )
    return "{\n" + ",\n".join(f"  {ln} := {lean_lit(block[py])}" for ln, py in fields) + "\n}"


def render_certificate(
    model: dict[str, Any],
    transport_spec: dict[str, Any],
    tables: dict[str, Any],
    model_sha: str,
    transport_sha: str,
    *,
    semantics_text: str | None = None,
) -> tuple[str, list[str]]:
    semantics = (HERE / "formal" / "CrossVisit.lean").read_text(encoding="utf-8") if semantics_text is None else semantics_text
    lines = [
        semantics,
        "\nset_option maxRecDepth 60000",
        "set_option maxHeartbeats 80000000",
        "namespace LVMI02.Checked",
        f"-- Exact exported model SHA-256: {model_sha}",
        f"-- Exact exported transport spec SHA-256: {transport_sha}",
        "def block1 : Block := " + _block_lit(model["blocks"][0]),
    ]
    if model["architecture"] == "tied":
        lines.append("def block2 : Block := block1")
        lines.append("def block3 : Block := block1")
    else:
        lines.append("def block2 : Block := " + _block_lit(model["blocks"][1]))
        lines.append("def block3 : Block := " + _block_lit(model["blocks"][2]))
    lines.append(
        "def model : Model := {\n"
        f"  scale := {model['scale']}, depth := {model['depth']},\n"
        "  b1 := block1, b2 := block2, b3 := block3,\n"
        f"  headWeight := {lean_lit(model['head_weight'])},\n"
        f"  headBias := {lean_lit(model['head_bias'])},\n"
        f"  tied := {lean_lit(model['architecture'] == 'tied')}\n}}"
    )
    lines.append(f"def mInt : List Vec := {lean_lit(transport_spec['m_int'])}")
    lines.append(f"def sham0Int : List Vec := {lean_lit(transport_spec['sham0_m_int'])}")
    lines.append("theorem model_well_formed : wellFormed model = true := by decide")

    # 1. Visit-1 canonical 4 states
    for i, (s0, nu, op1) in enumerate(V1_CANONICAL_4):
        lines.append(f"theorem v1_{i} : visit1State model {s0} {lean_lit(bool(nu))} Op.{op1} = {lean_lit(tables['v1_states'][i])} := rfl")

    # 2. Visit-2 canonical 4 states (reusing v1_{k}!)
    for i, (s0, nu, op1, op2) in enumerate(V2_CANONICAL_4):
        v1_idx = V1_CANONICAL_4.index((s0, nu, op1))
        lines.append(
            f"theorem v2_{i} : visit2State model {s0} {lean_lit(bool(nu))} Op.{op1} Op.{op2} = {lean_lit(tables['v2_states'][i])} := by\n"
            f"  unfold visit2State\n  rw [v1_{v1_idx}]\n  rfl"
        )

    # 3. Clean 3-visit logits (20 theorems)
    c_idx = 0
    for r_idx, (s0, nu, op1, op2) in enumerate(V2_CANONICAL_4):
        for op3 in LEAN_DEV_OPS:
            lg = tables["clean_logits"][c_idx]
            lines.append(
                f"theorem clean_{c_idx} : resumeV2Logits model (visit2State model {s0} {lean_lit(bool(nu))} Op.{op1} Op.{op2}) Op.{op3} = {lean_lit(lg)} := by\n"
                f"  rw [v2_{r_idx}, resumeV2Logits_query_eq]\n  rfl"
            )
            c_idx += 1

    # 4. Visit-1 positive control (12 opposite pairs x 2 two-step suffixes = 24)
    v1_opp_pairs = [(r, s_star) for r in range(4) for s_star in range(4) if s_star != r]
    p_idx = 0
    for r_idx, s_star in v1_opp_pairs:
        s0r, nur, op1r = V1_CANONICAL_4[r_idx]
        s0d, nud, op1d = V1_CANONICAL_4[s_star]
        for op2, op3 in LEAN_V1_POS_CTRL_2STEP:
            mid = tables["v1_pos_mid_states"][p_idx]
            lg = tables["v1_pos_logits"][p_idx]
            lines.append(
                f"theorem v1p_mid_{p_idx} : stepVisit model.scale model.b2 "
                f"(addPersistentDelta (visit1State model {s0r} {lean_lit(bool(nur))} Op.{op1r}) "
                f"(let d := narrowDelta (visit1State model {s0r} {lean_lit(bool(nur))} Op.{op1r}) "
                f"(visit1State model {s0d} {lean_lit(bool(nud))} Op.{op1d}); rawShiftDelta d.1 d.2)) Op.{op2} = {lean_lit(mid)} := by\n"
                f"  rw [v1_{r_idx}, v1_{s_star}]\n  rfl"
            )
            lines.append(
                f"theorem v1p_{p_idx} : resumeV1ToV3Logits model "
                f"(addPersistentDelta (visit1State model {s0r} {lean_lit(bool(nur))} Op.{op1r}) "
                f"(let d := narrowDelta (visit1State model {s0r} {lean_lit(bool(nur))} Op.{op1r}) "
                f"(visit1State model {s0d} {lean_lit(bool(nud))} Op.{op1d}); rawShiftDelta d.1 d.2)) Op.{op2} Op.{op3} = {lean_lit(lg)} := by\n"
                f"  unfold resumeV1ToV3Logits\n  rw [v1p_mid_{p_idx}, resumeV2Logits_query_eq]\n  rfl"
            )
            p_idx += 1

    # 5. Visit-2 Raw, Transported (M_int), Shuffled Sham (P_0 M_int), Upstream Bundle V2-donor
    v2_opp_pairs = [(r, s_star) for r in range(4) for s_star in range(4) if s_star != r]
    a_idx = 0
    for pair_k, (r_idx, s_star) in enumerate(v2_opp_pairs):
        s0r, nur, op1r, op2r = V2_CANONICAL_4[r_idx]
        s0d2, nud2, op1d2, op2d2 = V2_CANONICAL_4[s_star]
        s0b1, nub1, op1b1 = V1_CANONICAL_4[r_idx]
        s0d1, nud1, op1d1 = V1_CANONICAL_4[s_star]
        d2 = visit1_narrow_delta(tables["v1_states"], r_idx, s_star)
        st_raw_val = add_persistent_delta(tables["v2_states"][r_idx], raw_shift_delta24(d2))
        st_trans_val = add_persistent_delta(tables["v2_states"][r_idx], transport_int_delta24(d2, transport_spec["m_int"], model["scale"]))
        st_sham_val = add_persistent_delta(tables["v2_states"][r_idx], transport_int_delta24(d2, transport_spec["sham0_m_int"], model["scale"]))
        lines.append(
            f"theorem sham_dose_{pair_k} : "
            f"let d := narrowDelta (visit1State model {s0b1} {lean_lit(bool(nub1))} Op.{op1b1}) (visit1State model {s0d1} {lean_lit(bool(nud1))} Op.{op1d1}); "
            f"l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2) := by\n"
            f"  rw [v1_{r_idx}, v1_{s_star}]\n  rfl"
        )
        lines.append(
            f"theorem raw_st_{pair_k} : addPersistentDelta (visit2State model {s0r} {lean_lit(bool(nur))} Op.{op1r} Op.{op2r}) "
            f"(let d := narrowDelta (visit1State model {s0b1} {lean_lit(bool(nub1))} Op.{op1b1}) (visit1State model {s0d1} {lean_lit(bool(nud1))} Op.{op1d1}); rawShiftDelta d.1 d.2) "
            f"= {lean_lit(st_raw_val)} := by\n  rw [v2_{r_idx}, v1_{r_idx}, v1_{s_star}]\n  rfl"
        )
        lines.append(
            f"theorem trans_st_{pair_k} : addPersistentDelta (visit2State model {s0r} {lean_lit(bool(nur))} Op.{op1r} Op.{op2r}) "
            f"(let d := narrowDelta (visit1State model {s0b1} {lean_lit(bool(nub1))} Op.{op1b1}) (visit1State model {s0d1} {lean_lit(bool(nud1))} Op.{op1d1}); transportDelta model.scale mInt d.1 d.2) "
            f"= {lean_lit(st_trans_val)} := by\n  rw [v2_{r_idx}, v1_{r_idx}, v1_{s_star}]\n  rfl"
        )
        lines.append(
            f"theorem sham_st_{pair_k} : addPersistentDelta (visit2State model {s0r} {lean_lit(bool(nur))} Op.{op1r} Op.{op2r}) "
            f"(let d := narrowDelta (visit1State model {s0b1} {lean_lit(bool(nub1))} Op.{op1b1}) (visit1State model {s0d1} {lean_lit(bool(nud1))} Op.{op1d1}); transportDelta model.scale sham0Int d.1 d.2) "
            f"= {lean_lit(st_sham_val)} := by\n  rw [v2_{r_idx}, v1_{r_idx}, v1_{s_star}]\n  rfl"
        )
        for op_k, op3 in enumerate(LEAN_DEV_OPS):
            lines.append(
                f"theorem raw_{a_idx} : resumeV2Logits model "
                f"(addPersistentDelta (visit2State model {s0r} {lean_lit(bool(nur))} Op.{op1r} Op.{op2r}) "
                f"(let d := narrowDelta (visit1State model {s0b1} {lean_lit(bool(nub1))} Op.{op1b1}) (visit1State model {s0d1} {lean_lit(bool(nud1))} Op.{op1d1}); rawShiftDelta d.1 d.2)) "
                f"Op.{op3} = {lean_lit(tables['raw_logits'][a_idx])} := by\n"
                f"  rw [raw_st_{pair_k}, resumeV2Logits_query_eq]\n  rfl"
            )
            lines.append(
                f"theorem trans_{a_idx} : resumeV2Logits model "
                f"(addPersistentDelta (visit2State model {s0r} {lean_lit(bool(nur))} Op.{op1r} Op.{op2r}) "
                f"(let d := narrowDelta (visit1State model {s0b1} {lean_lit(bool(nub1))} Op.{op1b1}) (visit1State model {s0d1} {lean_lit(bool(nud1))} Op.{op1d1}); transportDelta model.scale mInt d.1 d.2)) "
                f"Op.{op3} = {lean_lit(tables['trans_logits'][a_idx])} := by\n"
                f"  rw [trans_st_{pair_k}, resumeV2Logits_query_eq]\n  rfl"
            )
            lines.append(
                f"theorem sham_{a_idx} : resumeV2Logits model "
                f"(addPersistentDelta (visit2State model {s0r} {lean_lit(bool(nur))} Op.{op1r} Op.{op2r}) "
                f"(let d := narrowDelta (visit1State model {s0b1} {lean_lit(bool(nub1))} Op.{op1b1}) (visit1State model {s0d1} {lean_lit(bool(nud1))} Op.{op1d1}); transportDelta model.scale sham0Int d.1 d.2)) "
                f"Op.{op3} = {lean_lit(tables['sham_logits'][a_idx])} := by\n"
                f"  rw [sham_st_{pair_k}, resumeV2Logits_query_eq]\n  rfl"
            )
            # Zero-cost rewrite proof for Visit-2 donor upstream bundle via upstream_bundle_matches_donor!
            donor_clean_idx = s_star * len(LEAN_DEV_OPS) + op_k
            lines.append(
                f"theorem bundle_v2_{a_idx} : resumeV2Logits model "
                f"(upstreamBundle (visit2State model {s0r} {lean_lit(bool(nur))} Op.{op1r} Op.{op2r}) "
                f"(visit2State model {s0d2} {lean_lit(bool(nud2))} Op.{op1d2} Op.{op2d2})) "
                f"Op.{op3} = {lean_lit(tables['bundle_v2_logits'][a_idx])} := by\n"
                f"  have h := clean_{donor_clean_idx}\n"
                f"  rw [v2_{r_idx}, v2_{s_star}, upstream_bundle_matches_donor]\n"
                f"  rw [v2_{s_star}] at h\n  exact h"
            )
            a_idx += 1

    # 6. Cross-visit Visit-1 donor upstream bundle (20 cases)
    b1_idx = 0
    for d_idx, (s0d, nud, op1d) in enumerate(V1_CANONICAL_4):
        for op3 in LEAN_DEV_OPS:
            lines.append(
                f"theorem bundle_v1_{b1_idx} : resumeV2Logits model "
                f"(visit1State model {s0d} {lean_lit(bool(nud))} Op.{op1d}) Op.{op3} = {lean_lit(tables['bundle_v1_logits'][b1_idx])} := by\n"
                f"  rw [v1_{d_idx}, resumeV2Logits_query_eq]\n  rfl"
            )
            b1_idx += 1

    # 7. Optional 2-visit in-distribution clean logits (for tied_2visit extrapolation diagnostic)
    if tables["include_2visit"]:
        c2_idx = 0
        for r_idx, (s0, nu, op1) in enumerate(V1_CANONICAL_4):
            for op2 in LEAN_DEV_OPS:
                lines.append(
                    f"theorem clean_2v_{c2_idx} : resumeV1ToV2Logits model "
                    f"(visit1State model {s0} {lean_lit(bool(nu))} Op.{op1}) Op.{op2} = {lean_lit(tables['clean_2v_logits'][c2_idx])} := by\n"
                    f"  rw [v1_{r_idx}, resumeV1ToV2Logits_query_eq]\n  rfl"
                )
                c2_idx += 1

    # 8. Aggregate summary theorems tying every individual case into certified exact tables
    # Define compact helper defs once so expressions are not duplicated 3x in the file.
    clean_exprs = [
        f"resumeV2Logits model (visit2State model {s0} {lean_lit(bool(nu))} Op.{op1} Op.{op2}) Op.{op3}"
        for (s0, nu, op1, op2) in V2_CANONICAL_4 for op3 in LEAN_DEV_OPS
    ]
    v1p_exprs = [
        f"resumeV1ToV3Logits model (addPersistentDelta (visit1State model {V1_CANONICAL_4[r][0]} {lean_lit(bool(V1_CANONICAL_4[r][1]))} Op.{V1_CANONICAL_4[r][2]}) "
        f"(let d := narrowDelta (visit1State model {V1_CANONICAL_4[r][0]} {lean_lit(bool(V1_CANONICAL_4[r][1]))} Op.{V1_CANONICAL_4[r][2]}) "
        f"(visit1State model {V1_CANONICAL_4[s][0]} {lean_lit(bool(V1_CANONICAL_4[s][1]))} Op.{V1_CANONICAL_4[s][2]}); rawShiftDelta d.1 d.2)) Op.{op2} Op.{op3}"
        for (r, s) in v1_opp_pairs for (op2, op3) in LEAN_V1_POS_CTRL_2STEP
    ]
    raw_exprs = [
        f"resumeV2Logits model (addPersistentDelta (visit2State model {V2_CANONICAL_4[r][0]} {lean_lit(bool(V2_CANONICAL_4[r][1]))} Op.{V2_CANONICAL_4[r][2]} Op.{V2_CANONICAL_4[r][3]}) "
        f"(let d := narrowDelta (visit1State model {V1_CANONICAL_4[r][0]} {lean_lit(bool(V1_CANONICAL_4[r][1]))} Op.{V1_CANONICAL_4[r][2]}) "
        f"(visit1State model {V1_CANONICAL_4[s][0]} {lean_lit(bool(V1_CANONICAL_4[s][1]))} Op.{V1_CANONICAL_4[s][2]}); rawShiftDelta d.1 d.2)) Op.{op3}"
        for (r, s) in v2_opp_pairs for op3 in LEAN_DEV_OPS
    ]
    trans_exprs = [
        f"resumeV2Logits model (addPersistentDelta (visit2State model {V2_CANONICAL_4[r][0]} {lean_lit(bool(V2_CANONICAL_4[r][1]))} Op.{V2_CANONICAL_4[r][2]} Op.{V2_CANONICAL_4[r][3]}) "
        f"(let d := narrowDelta (visit1State model {V1_CANONICAL_4[r][0]} {lean_lit(bool(V1_CANONICAL_4[r][1]))} Op.{V1_CANONICAL_4[r][2]}) "
        f"(visit1State model {V1_CANONICAL_4[s][0]} {lean_lit(bool(V1_CANONICAL_4[s][1]))} Op.{V1_CANONICAL_4[s][2]}); transportDelta model.scale mInt d.1 d.2)) Op.{op3}"
        for (r, s) in v2_opp_pairs for op3 in LEAN_DEV_OPS
    ]
    sham_exprs = [
        f"resumeV2Logits model (addPersistentDelta (visit2State model {V2_CANONICAL_4[r][0]} {lean_lit(bool(V2_CANONICAL_4[r][1]))} Op.{V2_CANONICAL_4[r][2]} Op.{V2_CANONICAL_4[r][3]}) "
        f"(let d := narrowDelta (visit1State model {V1_CANONICAL_4[r][0]} {lean_lit(bool(V1_CANONICAL_4[r][1]))} Op.{V1_CANONICAL_4[r][2]}) "
        f"(visit1State model {V1_CANONICAL_4[s][0]} {lean_lit(bool(V1_CANONICAL_4[s][1]))} Op.{V1_CANONICAL_4[s][2]}); transportDelta model.scale sham0Int d.1 d.2)) Op.{op3}"
        for (r, s) in v2_opp_pairs for op3 in LEAN_DEV_OPS
    ]
    bv2_exprs = [
        f"resumeV2Logits model (upstreamBundle (visit2State model {V2_CANONICAL_4[r][0]} {lean_lit(bool(V2_CANONICAL_4[r][1]))} Op.{V2_CANONICAL_4[r][2]} Op.{V2_CANONICAL_4[r][3]}) "
        f"(visit2State model {V2_CANONICAL_4[s][0]} {lean_lit(bool(V2_CANONICAL_4[s][1]))} Op.{V2_CANONICAL_4[s][2]} Op.{V2_CANONICAL_4[s][3]})) Op.{op3}"
        for (r, s) in v2_opp_pairs for op3 in LEAN_DEV_OPS
    ]
    bv1_exprs = [
        f"resumeV2Logits model (visit1State model {s0} {lean_lit(bool(nu))} Op.{op1}) Op.{op3}"
        for (s0, nu, op1) in V1_CANONICAL_4 for op3 in LEAN_DEV_OPS
    ]

    lines.append(
        "def wrongIndices (lgs : List Vec) (tgts : List Nat) : List Nat :=\n"
        "  ((List.range lgs.length).zip (lgs.zip tgts)).filterMap fun (i, (lg, y)) =>\n"
        "    if argmax4 lg != y then some i else none"
    )
    def chain_cons(lemmas: list[str]) -> str:
        acc = "rfl"
        for lem in reversed(lemmas):
            acc = f"list_eq_cons {lem} ({acc})"
        return acc

    for def_name, tbl_name, wrong_name, exprs, lemmas, expected, tgts, wrong in (
        ("cleanLogitsTable", "clean_logit_table", "clean_wrong_exact", clean_exprs, [f"clean_{i}" for i in range(20)], tables["clean_logits"], tables["clean_targets"], tables["clean_wrong_indices"]),
        ("v1PosLogitsTable", "v1_pos_logit_table", "v1_pos_wrong_exact", v1p_exprs, [f"v1p_{i}" for i in range(24)], tables["v1_pos_logits"], tables["v1_pos_targets"], tables["v1_pos_wrong_indices"]),
        ("rawLogitsTable", "raw_logit_table", "raw_wrong_exact", raw_exprs, [f"raw_{i}" for i in range(60)], tables["raw_logits"], tables["arm_targets"], tables["raw_wrong_indices"]),
        ("transLogitsTable", "trans_logit_table", "trans_wrong_exact", trans_exprs, [f"trans_{i}" for i in range(60)], tables["trans_logits"], tables["arm_targets"], tables["trans_wrong_indices"]),
        ("shamLogitsTable", "sham_logit_table", "sham_wrong_exact", sham_exprs, [f"sham_{i}" for i in range(60)], tables["sham_logits"], tables["arm_targets"], tables["sham_wrong_indices"]),
        ("bundleV2LogitsTable", "bundle_v2_logit_table", "bundle_v2_wrong_exact", bv2_exprs, [f"bundle_v2_{i}" for i in range(60)], tables["bundle_v2_logits"], tables["arm_targets"], tables["bundle_v2_wrong_indices"]),
        ("bundleV1LogitsTable", "bundle_v1_logit_table", "bundle_v1_wrong_exact", bv1_exprs, [f"bundle_v1_{i}" for i in range(20)], tables["bundle_v1_logits"], tables["bundle_v1_targets"], tables["bundle_v1_wrong_indices"]),
    ):
        lhs = "[" + ", ".join(exprs) + "]"
        lines.append(f"def {def_name} : List Vec := {lhs}")
        lines.append(f"theorem {tbl_name} : {def_name} = {lean_lit(expected)} := {chain_cons(lemmas)}")
        lines.append(f"theorem {wrong_name} : wrongIndices {def_name} {lean_lit(tgts)} = {lean_lit(wrong)} := by\n  rw [{tbl_name}]\n  rfl")

    lines.append(
        "theorem all_sham_doses_exact : " +
        " ∧ ".join(
            f"(let d := narrowDelta (visit1State model {V1_CANONICAL_4[r][0]} {lean_lit(bool(V1_CANONICAL_4[r][1]))} Op.{V1_CANONICAL_4[r][2]}) "
            f"(visit1State model {V1_CANONICAL_4[s][0]} {lean_lit(bool(V1_CANONICAL_4[s][1]))} Op.{V1_CANONICAL_4[s][2]}); "
            f"l2Sq (transportDelta model.scale sham0Int d.1 d.2) = l2Sq (transportDelta model.scale mInt d.1 d.2))"
            for (r, s) in v2_opp_pairs
        ) + " := ⟨" + ", ".join(f"sham_dose_{k}" for k in range(12)) + "⟩"
    )

    required = [
        "model_well_formed",
        "clean_logit_table", "v1_pos_logit_table", "raw_logit_table",
        "trans_logit_table", "sham_logit_table", "bundle_v2_logit_table", "bundle_v1_logit_table",
        "clean_wrong_exact", "v1_pos_wrong_exact", "raw_wrong_exact",
        "trans_wrong_exact", "sham_wrong_exact", "bundle_v2_wrong_exact", "bundle_v1_wrong_exact",
        "all_sham_doses_exact",
    ]
    if tables["include_2visit"]:
        c2_exprs = [
            f"resumeV1ToV2Logits model (visit1State model {s0} {lean_lit(bool(nu))} Op.{op1}) Op.{op2}"
            for (s0, nu, op1) in V1_CANONICAL_4 for op2 in LEAN_DEV_OPS
        ]
        lhs2 = "[" + ", ".join(c2_exprs) + "]"
        lines.append(f"def clean2vLogitsTable : List Vec := {lhs2}")
        lines.append(f"theorem clean_2v_logit_table : clean2vLogitsTable = {lean_lit(tables['clean_2v_logits'])} := {chain_cons([f'clean_2v_{i}' for i in range(20)])}")
        lines.append(f"theorem clean_2v_wrong_exact : wrongIndices clean2vLogitsTable {lean_lit(tables['clean_2v_targets'])} = {lean_lit(tables['clean_2v_wrong_indices'])} := by\n  rw [clean_2v_logit_table]\n  rfl")
        required.extend(["clean_2v_logit_table", "clean_2v_wrong_exact"])

    for name in required:
        lines.append(f"#print axioms {name}")
    lines.append("end LVMI02.Checked\n")
    return "\n".join(lines), required


def audit_axioms(log: str, required: list[str]) -> tuple[bool, dict[str, list[str]], list[str]]:
    found: dict[str, list[str]] = {}
    for name, payload in re.findall(r"'([^']+)' depends on axioms: \[([^\]]*)\]", log):
        found[name] = [x.strip() for x in payload.split(",") if x.strip()]
    for name in re.findall(r"'([^']+)' does not depend on any axioms", log):
        found[name] = []
    errors = []
    all_required = STRUCTURAL_THEOREMS + ["LVMI02.Checked." + n for n in required]
    for full_name in all_required:
        if full_name not in found:
            errors.append(f"missing axiom report: {full_name}")
        elif set(found[full_name]) - ALLOWED_AXIOMS:
            errors.append(f"unapproved axioms: {full_name}: {found[full_name]}")
    if "sorryAx" in log or "ofReduceBool" in log:
        errors.append("forbidden proof axiom present")
    return not errors, found, errors


def certify_model(
    model_path: Path,
    transport_spec_path: Path,
    output_dir: Path,
    lean_executable: str,
    *,
    timeout: int = 600,
    include_2visit: bool = False,
    lean_threads: int | None = None,
) -> dict[str, Any]:
    model_path = Path(model_path).resolve()
    transport_spec_path = Path(transport_spec_path).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "certificate.json").exists():
        raise FileExistsError(f"certificate already exists: {output_dir}")

    model_bytes = model_path.read_bytes()
    transport_bytes = transport_spec_path.read_bytes()
    semantics_bytes = (HERE / "formal" / "CrossVisit.lean").read_bytes()
    semantics_text = semantics_bytes.decode("utf-8")

    (output_dir / "model.snapshot.json").write_bytes(model_bytes)
    (output_dir / "transport.snapshot.json").write_bytes(transport_bytes)

    receipt: dict[str, Any] = {
        "schema": "LVMI02/certificate/v1",
        "model_sha256": hashlib.sha256(model_bytes).hexdigest(),
        "transport_spec_sha256": hashlib.sha256(transport_bytes).hexdigest(),
        "semantics_sha256": hashlib.sha256(semantics_bytes).hexdigest(),
        "scope": "Canonical 4-state cross-visit finite fixture (20 clean + 24 v1_pos + 60 raw + 60 trans_int + 60 sham0 + 60 bundle_v2 + 20 bundle_v1 exact 4-class integer logit vectors)",
        "include_2visit": include_2visit,
        "float_backend_equivalence": "outside Lean certificate scope (audited separately in execution_parity.json and transport_bridge_audit)",
        "generalization_scope": "Theorem certifies exported integer program & integer transport operator on the finite fixture only; generalization to unseen roots/tasks is empirical.",
        "required_lean_version": REQUIRED_LEAN_VERSION,
        "lean_returncode": None,
        "lean_version": None,
        "executable_sha256": None,
        "olean_exists": False,
        "olean_sha256": None,
    }
    try:
        model = json.loads(model_bytes.decode("utf-8"))
        transport_spec = json.loads(transport_bytes.decode("utf-8"))
        tables = exact_canonical_tables(model, transport_spec, include_2visit=include_2visit)
        source, required = render_certificate(
            model, transport_spec, tables, receipt["model_sha256"], receipt["transport_spec_sha256"],
            semantics_text=semantics_text,
        )
    except (ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        receipt.update(status="INVALID_MODEL", error=str(exc), kernel_checked=False)
        (output_dir / "certificate.json").write_bytes((json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"))
        return receipt

    source_path = output_dir / "Certificate.lean"
    source_bytes = source.encode("utf-8")
    source_path.write_bytes(source_bytes)

    keep_keys = (
        "clean_wrong_indices", "v1_pos_wrong_indices", "raw_wrong_indices",
        "trans_wrong_indices", "sham_wrong_indices", "bundle_v2_wrong_indices", "bundle_v1_wrong_indices",
        "raw_rev_sim_correct", "trans_rev_sim_correct", "sham_rev_sim_correct", "bundle_v2_rev_sim_correct",
        "all_sham_doses_equal", "clean_logits", "raw_logits", "trans_logits", "sham_logits",
        "bundle_v2_logits", "bundle_v1_logits", "v1_pos_logits",
    )
    for k in keep_keys:
        receipt[k] = tables[k]
    if include_2visit:
        receipt["clean_2v_wrong_indices"] = tables["clean_2v_wrong_indices"]
        receipt["clean_2v_logits"] = tables["clean_2v_logits"]
    receipt.update(
        source_sha256=hashlib.sha256(source_bytes).hexdigest(),
        required_theorems=required,
        structural_theorems=STRUCTURAL_THEOREMS,
        total_logit_vectors_certified=20 + 24 + 60 + 60 + 60 + 60 + 20 + (20 if include_2visit else 0),
    )

    start = time.monotonic()
    env = os.environ.copy()
    env.pop("LEAN_PATH", None)
    env.pop("LEAN_SRC_PATH", None)
    executable_path = Path(shutil.which(str(lean_executable)) or str(lean_executable)).resolve()
    olean_path = output_dir / "Checked.olean"
    if olean_path.exists():
        olean_path.unlink()
    command = [str(executable_path)]
    if lean_threads is not None:
        command.extend(["-j", str(lean_threads)])
    command.extend(["-o", str(olean_path), str(source_path)])
    receipt["command"] = [Path(lean_executable).name] + (["-j", str(lean_threads)] if lean_threads is not None else []) + ["-o", "Checked.olean", "Certificate.lean"]
    try:
        receipt["executable_sha256"] = file_sha256(executable_path)
        ver = subprocess.run([str(executable_path), "--version"], cwd=output_dir, env=env,
                             capture_output=True, text=True, timeout=min(timeout, 20))
        receipt["lean_version"] = (ver.stdout + ver.stderr).strip()
        receipt["version_returncode"] = ver.returncode
        m_ver = re.search(r"\bversion\s+(\d+\.\d+\.\d+)\b", receipt["lean_version"])
        if ver.returncode != 0 or not m_ver or m_ver.group(1) != REQUIRED_LEAN_VERSION:
            log = receipt["lean_version"] + f"\nExpected Lean version {REQUIRED_LEAN_VERSION}\n"
            receipt.update(status="TOOLCHAIN_MISMATCH", kernel_checked=False)
        else:
            res = subprocess.run(command, cwd=output_dir, env=env, capture_output=True, text=True, timeout=timeout)
            log = res.stdout + res.stderr
            receipt["lean_returncode"] = res.returncode
            valid_axioms, axioms, errors = audit_axioms(log, required)
            receipt.update(axioms=axioms, axiom_audit_errors=errors)
            receipt["olean_exists"] = olean_path.is_file() and olean_path.stat().st_size > 0
            if receipt["olean_exists"]:
                receipt["olean_sha256"] = file_sha256(olean_path)
            provenance_ok = (
                file_sha256(source_path) == receipt["source_sha256"]
                and file_sha256(executable_path) == receipt["executable_sha256"]
                and file_sha256(output_dir / "model.snapshot.json") == receipt["model_sha256"]
                and file_sha256(output_dir / "transport.snapshot.json") == receipt["transport_spec_sha256"]
            )
            receipt["provenance_stable"] = provenance_ok
            checked = res.returncode == 0 and valid_axioms and receipt["olean_exists"] and provenance_ok
            if checked:
                all_exact = not tables["clean_wrong_indices"] and not tables["trans_wrong_indices"]
                receipt.update(
                    status="EXACT_FINITE_REPLAY_CERTIFIED",
                    all_clean_and_trans_zero_wrong=all_exact,
                    kernel_checked=True,
                )
            else:
                receipt.update(
                    status="LEAN_REJECTED" if provenance_ok else "PROVENANCE_MISMATCH",
                    kernel_checked=False,
                )
    except subprocess.TimeoutExpired as exc:
        def _dec(x: str | bytes | None) -> str:
            return x.decode(errors="replace") if isinstance(x, bytes) else (x or "")
        log = _dec(exc.stdout) + _dec(exc.stderr) + f"\nTIMEOUT after {timeout} seconds\n"
        receipt.update(status="LEAN_TIMEOUT", kernel_checked=False)
    except OSError as exc:
        log = str(exc) + "\n"
        receipt.update(status="LEAN_UNAVAILABLE", kernel_checked=False)

    receipt["elapsed_seconds"] = time.monotonic() - start
    (output_dir / "lean.log").write_bytes(log.replace("\r\n", "\n").encode("utf-8"))
    receipt["log_sha256"] = file_sha256(output_dir / "lean.log")
    (output_dir / "certificate.json").write_bytes((json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--include-2visit", action="store_true")
    args = parser.parse_args()
    r = certify_model(args.model, args.transport, args.out, args.lean,
                      timeout=args.timeout, include_2visit=args.include_2visit)
    print(json.dumps({k: r.get(k) for k in ("status", "kernel_checked", "model_sha256", "lean_returncode", "elapsed_seconds")}, indent=2))
    return 0 if r.get("kernel_checked") else 1


if __name__ == "__main__":
    raise SystemExit(main())
