"""Complete exact evaluation & CPU/RTX-3050 latency benchmark for BPD-CYBORG-01.

Evaluates frozen fit-root artifacts (fit strictly on seeds 10..17) on ALL exposed
LVMI-02 development roots (seeds 101..112: 12 tied + 12 untied v1_causal_iit, plus
12 tied + 12 untied task_only split-control diagnostics). Zero roots are dropped.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
for p in (str(HERE), str(LVMI02_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fit_programs  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402

DEV_SEEDS = tuple(range(101, 113))
DEV_REV_OPS = lvmi_task.DEV_REVERSIBLE_OPS  # (ID, INC, DEC, ADD2)
DEV_RST_OPS = lvmi_task.DEV_RESET_OPS       # (RST0, RST2)
DEV_OPS = lvmi_task.DEV_OPS                 # 6 ops

# Primary 32-prefix bank: all 8 V1_PREFIXES (4 canonical + 4 alternate-history/opposite-nuisance)
# crossed with all 4 DEV_REVERSIBLE_OPS for op2.
# Indices [0..15] are IDENTICAL to LVMI-02's 16 V2_RECIPIENTS!
PRIMARY_PREFIXES_32: tuple[tuple[int, int, str, str], ...] = tuple(
    (s0, nu, op1, op2)
    for (s0, nu, op1) in lvmi_task.V1_PREFIXES
    for op2 in DEV_REV_OPS
)
assert PRIMARY_PREFIXES_32[:16] == lvmi_task.V2_RECIPIENTS


def _score_replacement_bank(
    mdl: dict[str, Any],
    h1_bank: list[list[list[int]]],
    h2_native_bank: list[list[list[int]]],
    h3_native_by_op: list[dict[str, list[list[int]]]],
    clean_preds: dict[tuple[int, str], int],
    *,
    visit_idx: int,  # 1 = Visit 2, 2 = Visit 3
    replace_fn,      # (pref_idx, pre_state, native_post_state, op_name) -> (new_state, delta24, native_slice_for_mse, arm_slice_for_mse)
) -> dict[str, Any]:
    """Score one replacement arm across all 32 prefixes x 6 dev ops (plus 16-prefix LVMI-02 parity subset)."""
    n_pref = len(PRIMARY_PREFIXES_32)
    rev_sim_32 = 0
    rev_sim_16 = 0
    rst_sim_32 = 0
    rst_sim_16 = 0

    intact_rev_sim_32 = 0
    rev_preserved = 0
    rev_clean_to_wrong_sim = 0
    rev_wrong_to_right_sim = 0

    per_op_ok = {op: 0 for op in DEV_OPS}
    per_op_recovery = {op: 0 for op in DEV_OPS}
    per_op_loss = {op: 0 for op in DEV_OPS}

    rst_c2w = 0
    rst_c2w_denom = 0
    rev_c2w = 0
    rev_c2w_denom = 0

    # Same-state alternate-history invariance & clean-to-wrong corruption:
    # Prefix idx i in 0..15 (V1_CANONICAL_4) and idx i+16 (V1_ALT_4) share exact (s1, op2) -> exact same s2!
    same_state_pred_agree = 0
    same_state_pred_total = 0
    alt_history_c2w = 0
    alt_history_c2w_denom = 0

    pre_radii: list[float] = []
    disp_l2s: list[float] = []
    disp_l2_sqs: list[int] = []
    rel_doses: list[float] = []
    dev_native_l2s: list[float] = []
    latent_mses: list[float] = []
    latent_cosines: list[float] = []
    zero_dose_count = 0

    arm_preds: dict[tuple[int, str], int] = {}

    for p_idx, p2 in enumerate(PRIMARY_PREFIXES_32):
        s2 = lvmi_task.v2_state_of(p2)
        op2 = p2[3]
        h1 = h1_bank[p_idx]
        h2_nat = h2_native_bank[p_idx]

        r_ok = True
        rs_ok = True
        intact_r_ok = True

        # For Visit 2 replacement, the replaced state is shared across all 6 op3 continuations!
        if visit_idx == 1:
            h2_arm, delta24, nat_vec, arm_vec = replace_fn(p_idx, h1, h2_nat, op2)
            rad_sq = lvmi_model.persistent_state_radius_sq(h1)
            d_sq = lvmi_transport.l2_sq(delta24)
            pre_radii.append(math.sqrt(rad_sq))
            disp_l2s.append(math.sqrt(d_sq))
            disp_l2_sqs.append(d_sq)
            rel_doses.append(math.sqrt(d_sq) / math.sqrt(rad_sq) if rad_sq > 0 else 0.0)
            if d_sq == 0:
                zero_dose_count += 1
            diff_nat = [a - b for a, b in zip(arm_vec, nat_vec, strict=True)]
            dev_native_l2s.append(math.sqrt(sum(v * v for v in diff_nat)))
            latent_mses.append(sum(v * v for v in diff_nat) / len(diff_nat))
            latent_cosines.append(programs.cosine_similarity(arm_vec, nat_vec))

        for op3 in DEV_OPS:
            target = lvmi_task.apply_op(s2, op3)
            c_pred = clean_preds[(p_idx, op3)]
            if visit_idx == 1:
                lg = lvmi_model.resume_from_v2_to_logits(mdl, h2_arm, op3)
            else:
                h3_nat = h3_native_by_op[p_idx][op3]
                h3_arm, delta24, nat_vec, arm_vec = replace_fn(p_idx, h2_nat, h3_nat, op3)
                rad_sq = lvmi_model.persistent_state_radius_sq(h2_nat)
                d_sq = lvmi_transport.l2_sq(delta24)
                pre_radii.append(math.sqrt(rad_sq))
                disp_l2s.append(math.sqrt(d_sq))
                disp_l2_sqs.append(d_sq)
                rel_doses.append(math.sqrt(d_sq) / math.sqrt(rad_sq) if rad_sq > 0 else 0.0)
                if d_sq == 0:
                    zero_dose_count += 1
                diff_nat = [a - b for a, b in zip(arm_vec, nat_vec, strict=True)]
                dev_native_l2s.append(math.sqrt(sum(v * v for v in diff_nat)))
                latent_mses.append(sum(v * v for v in diff_nat) / len(diff_nat))
                latent_cosines.append(programs.cosine_similarity(arm_vec, nat_vec))
                lg = lvmi_model.head_logits(mdl, h3_arm)

            pred = lvmi_model.argmax4(lg)
            arm_preds[(p_idx, op3)] = pred
            ok = pred == target

            if ok:
                per_op_ok[op3] += 1
            if c_pred != target and ok:
                per_op_recovery[op3] += 1
            if c_pred == target and not ok:
                per_op_loss[op3] += 1

            if op3 in DEV_REV_OPS:
                if not ok:
                    r_ok = False
                if c_pred != target:
                    intact_r_ok = False
                if c_pred == target:
                    rev_c2w_denom += 1
                    if not ok:
                        rev_c2w += 1
                    if p_idx >= 16:
                        alt_history_c2w_denom += 1
                        if not ok:
                            alt_history_c2w += 1
            else:
                if not ok:
                    rs_ok = False
                if c_pred == target:
                    rst_c2w_denom += 1
                    if not ok:
                        rst_c2w += 1

        if r_ok:
            rev_sim_32 += 1
            if p_idx < 16:
                rev_sim_16 += 1
        if rs_ok:
            rst_sim_32 += 1
            if p_idx < 16:
                rst_sim_16 += 1
        if intact_r_ok:
            intact_rev_sim_32 += 1
            if r_ok:
                rev_preserved += 1
            else:
                rev_clean_to_wrong_sim += 1
        else:
            if r_ok:
                rev_wrong_to_right_sim += 1

    # Same-state canonical vs alternate-history agreement across all 16 pairs x 4 rev ops
    for i in range(16):
        assert lvmi_task.v2_state_of(PRIMARY_PREFIXES_32[i]) == lvmi_task.v2_state_of(PRIMARY_PREFIXES_32[i + 16])
        for op3 in DEV_REV_OPS:
            same_state_pred_total += 1
            if arm_preds[(i, op3)] == arm_preds[(i + 16, op3)]:
                same_state_pred_agree += 1

    n_meas = len(disp_l2_sqs)
    return {
        "n_prefixes": n_pref,
        "rev_sim_correct": rev_sim_32,
        "rev_sim_rate": rev_sim_32 / n_pref,
        "rev_sim_lvmi02_16_rate": rev_sim_16 / 16.0,
        "rst_sim_correct": rst_sim_32,
        "rst_sim_rate": rst_sim_32 / n_pref,
        "rst_sim_lvmi02_16_rate": rst_sim_16 / 16.0,
        "exact_recovery_sim_count": rev_wrong_to_right_sim,
        "exact_recovery_sim_rate": rev_wrong_to_right_sim / n_pref,
        "clean_to_wrong_sim_loss_count": rev_clean_to_wrong_sim,
        "clean_to_wrong_sim_loss_rate": (
            rev_clean_to_wrong_sim / intact_rev_sim_32 if intact_rev_sim_32 else 0.0
        ),
        "intact_preserved_rate": rev_preserved / intact_rev_sim_32 if intact_rev_sim_32 else 0.0,
        "rev_per_op_clean_to_wrong_rate": rev_c2w / rev_c2w_denom if rev_c2w_denom else 0.0,
        "reset_clean_to_wrong_rate": rst_c2w / rst_c2w_denom if rst_c2w_denom else 0.0,
        "same_state_alt_history_clean_to_wrong_rate": (
            alt_history_c2w / alt_history_c2w_denom if alt_history_c2w_denom else 0.0
        ),
        "same_state_alt_history_agreement_rate": same_state_pred_agree / same_state_pred_total,
        "per_op_accuracy": {op: per_op_ok[op] / n_pref for op in DEV_OPS},
        "per_op_recovery": {op: per_op_recovery[op] / n_pref for op in DEV_OPS},
        "per_op_loss": {op: per_op_loss[op] / n_pref for op in DEV_OPS},
        "zero_dose_count": zero_dose_count,
        "nonzero_delivery_rate": (n_meas - zero_dose_count) / n_meas if n_meas else 0.0,
        "mean_pre_state_radius": sum(pre_radii) / n_meas if n_meas else 0.0,
        "mean_delta_l2": sum(disp_l2s) / n_meas if n_meas else 0.0,
        "mean_delta_l2_sq": sum(disp_l2_sqs) / n_meas if n_meas else 0.0,
        "mean_relative_dose": sum(rel_doses) / n_meas if n_meas else 0.0,
        "mean_l2_deviation_from_native_post": sum(dev_native_l2s) / n_meas if n_meas else 0.0,
        "secondary_diagnostic_latent_mse": sum(latent_mses) / n_meas if n_meas else 0.0,
        "secondary_diagnostic_latent_cosine": sum(latent_cosines) / n_meas if n_meas else 0.0,
    }


def _eval_counterfactual_override(
    mdl: dict[str, Any],
    h2_native_16: list[list[list[int]]],
    clean_preds_16: dict[tuple[int, str], int],
    fsm: programs.BoundedFSMProgram,
    cluster_to_oracle: list[int],
    sham_perms: list[list[int]],
    *,
    visit_idx: int,
    seed_offset: int,
) -> dict[str, Any]:
    """Counterfactual state-override test on LVMI-02's 48 opposite-state + 16 same-state pairs.

    Tests whether forcing the FSM's emitted discrete state to q* != q_base (or q* == q_base for same-state)
    causally steers all 4 reversible continuations {ID, INC, DEC, ADD2} while preserving {RST0, RST2},
    compared against 4 exact-L2^2-matched derangement shams.
    """
    oracle_to_cluster = {s: q for q, s in enumerate(cluster_to_oracle)}
    opp_pairs = [(r_idx, s_star) for r_idx, p2 in enumerate(lvmi_task.V2_RECIPIENTS) for s_star in range(4) if s_star != lvmi_task.v2_state_of(p2)]
    same_pairs = [(r_idx, lvmi_task.v2_state_of(p2)) for r_idx, p2 in enumerate(lvmi_task.V2_RECIPIENTS)]

    def run_pairs(pairs: list[tuple[int, int]], *, sham_perm: list[int] | None, is_same: bool) -> dict[str, Any]:
        rev_ok_cnt = 0
        rst_ok_cnt = 0
        exact_rec_cnt = 0
        rst_c2w = 0
        rst_c2w_d = 0
        same_c2w = 0
        same_c2w_d = 0
        doses_sq: list[int] = []
        radii_sq: list[int] = []
        for r_idx, s_star in pairs:
            p2 = lvmi_task.V2_RECIPIENTS[r_idx]
            s2 = lvmi_task.v2_state_of(p2)
            base_v2 = h2_native_16[r_idx]
            h1 = lvmi_model.visit1_state(mdl, p2[:3])

            if visit_idx == 1:
                # Override post-Visit-2 state directly with FSM prototype for s_star
                proto24 = fsm.emit_state_24d(oracle_to_cluster[s_star])
                patched, delta24 = programs.write_full_bundle_24d(h1, proto24)
                if sham_perm is not None:
                    patched, delta24 = programs.apply_derangement_sham_24d(h1, delta24, sham_perm)
                doses_sq.append(lvmi_transport.l2_sq(delta24))
                radii_sq.append(lvmi_model.persistent_state_radius_sq(h1))
            r_ok = True
            rs_ok = True
            clean_already = True
            for op3 in DEV_OPS:
                target = lvmi_task.apply_op(s_star, op3)
                clean_target = lvmi_task.apply_op(s2, op3)
                c_pred = clean_preds_16[(r_idx, op3)]
                if visit_idx == 1:
                    lg = lvmi_model.resume_from_v2_to_logits(mdl, patched, op3)
                else:
                    # At Visit 3, run FSM transition from forced pre-state q_star + op3 -> prototype -> frozen head
                    op_idx = lvmi_task.OP_INDEX[op3]
                    q_next = fsm.transition_table[oracle_to_cluster[s_star]][op_idx]
                    proto24 = fsm.emit_state_24d(q_next)
                    patched3, delta24 = programs.write_full_bundle_24d(base_v2, proto24)
                    if sham_perm is not None:
                        patched3, delta24 = programs.apply_derangement_sham_24d(base_v2, delta24, sham_perm)
                    doses_sq.append(lvmi_transport.l2_sq(delta24))
                    radii_sq.append(lvmi_model.persistent_state_radius_sq(base_v2))
                    lg = lvmi_model.head_logits(mdl, patched3)
                pred = lvmi_model.argmax4(lg)
                ok = pred == target
                if op3 in DEV_REV_OPS:
                    if not ok:
                        r_ok = False
                    if c_pred != target:
                        clean_already = False
                    if is_same and c_pred == clean_target:
                        same_c2w_d += 1
                        if not ok:
                            same_c2w += 1
                else:
                    if not ok:
                        rs_ok = False
                    if c_pred == clean_target:
                        rst_c2w_d += 1
                        if not ok:
                            rst_c2w += 1
            if r_ok:
                rev_ok_cnt += 1
                if not clean_already:
                    exact_rec_cnt += 1
            if rs_ok:
                rst_ok_cnt += 1
        n = len(pairs)
        return {
            "n_pairs": n,
            "rev_sim_correct": rev_ok_cnt,
            "rev_sim_rate": rev_ok_cnt / n,
            "rst_sim_correct": rst_ok_cnt,
            "rst_sim_rate": rst_ok_cnt / n,
            "exact_recovery_sim_count": exact_rec_cnt,
            "exact_recovery_sim_rate": exact_rec_cnt / n,
            "reset_clean_to_wrong_rate": rst_c2w / rst_c2w_d if rst_c2w_d else 0.0,
            "same_state_rev_clean_to_wrong_rate": same_c2w / same_c2w_d if same_c2w_d else 0.0,
            "mean_delta_l2": sum(math.sqrt(x) for x in doses_sq) / len(doses_sq),
            "mean_base_radius": sum(math.sqrt(x) for x in radii_sq) / len(radii_sq),
            "mean_delta_l2_sq": sum(doses_sq) / len(doses_sq),
        }

    fsm_opp = run_pairs(opp_pairs, sham_perm=None, is_same=False)
    fsm_same = run_pairs(same_pairs, sham_perm=None, is_same=True)
    shams_opp = [run_pairs(opp_pairs, sham_perm=p, is_same=False) for p in sham_perms]
    exact_dose_match = all(abs(s["mean_delta_l2_sq"] - fsm_opp["mean_delta_l2_sq"]) == 0.0 for s in shams_opp)
    return {
        "fsm_opposite_state": fsm_opp,
        "fsm_same_state": fsm_same,
        "matched_shams_opposite_state": shams_opp,
        "all_sham_doses_exactly_matched": exact_dose_match,
    }


def _eval_complement_conflict_audit(
    mdl: dict[str, Any],
    h2_native_16: list[list[list[int]]],
    fsm: programs.BoundedFSMProgram,
    cluster_to_oracle: list[int],
) -> dict[str, Any]:
    """Asher-inspired complement-flow audit on narrow_2d_slice (Token 3 [0:2]).

    When we write a counterfactual target state s* != s2 into ONLY Token 3 [0:2] while leaving
    the native 22D complement (Token 0, Token 1, Token 3[2:8]) carrying the native state s2:
      - `complement_wins_rate`: fraction of all 4-rev-continuation cases where predictions STILL match native s2!
      - `splice_wins_rate`: fraction where predictions flip cleanly to target s* across all 4 rev continuations!
      - `neither_rate`: corrupted / mixed predictions.
    """
    oracle_to_cluster = {s: q for q, s in enumerate(cluster_to_oracle)}
    out: dict[str, Any] = {}
    for label, v_idx in (("visit2_narrow_2d", 1), ("visit3_narrow_2d", 2)):
        comp_wins = 0
        splice_wins = 0
        neither = 0
        total = 0
        for r_idx, p2 in enumerate(lvmi_task.V2_RECIPIENTS):
            s2 = lvmi_task.v2_state_of(p2)
            base_v2 = h2_native_16[r_idx]
            for s_star in range(4):
                if s_star == s2:
                    continue
                total += 1
                all_native = True
                all_target = True
                for op3 in DEV_REV_OPS:
                    if v_idx == 1:
                        spliced = [row[:] for row in base_v2]
                        p2d = fsm.emit_state_2d(oracle_to_cluster[s_star])
                        spliced[3][0], spliced[3][1] = p2d[0], p2d[1]
                        pred = lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, spliced, op3))
                    else:
                        h3_nat = lvmi_model.step_visit(mdl, base_v2, op3, 2)
                        q_next = fsm.transition_table[oracle_to_cluster[s_star]][lvmi_task.OP_INDEX[op3]]
                        p2d = fsm.emit_state_2d(q_next)
                        spliced3 = [row[:] for row in h3_nat]
                        spliced3[3][0], spliced3[3][1] = p2d[0], p2d[1]
                        pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, spliced3))
                    if pred != lvmi_task.apply_op(s2, op3):
                        all_native = False
                    if pred != lvmi_task.apply_op(s_star, op3):
                        all_target = False
                if all_native:
                    comp_wins += 1
                elif all_target:
                    splice_wins += 1
                else:
                    neither += 1
        out[label] = {
            "n_conflict_pairs": total,
            "complement_wins_rate": comp_wins / total,
            "narrow_splice_wins_rate": splice_wins / total,
            "corrupted_neither_rate": neither / total,
        }
    return out


def evaluate_one_root(
    mdl: dict[str, Any],
    art: dict[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    """Evaluate every registered arm, sham, alignment arm, counterfactual override, and complement audit on 1 root."""
    lvmi_model.validate_model(mdl)
    fsm = programs.BoundedFSMProgram(art["bounded_fsm"])
    lookup = programs.SimpleLookupProgram(art["simple_lookup"])
    align = programs.LinearAlignmentMap(art["alignment_map"])
    mlp_h8_24 = programs.IntegerMLPProgram(art["tiny_mlp_h8_24d"])
    mlp_h16_24 = programs.IntegerMLPProgram(art["tiny_mlp_h16_24d"])
    mlp_h8_2 = programs.IntegerMLPProgram(art["tiny_mlp_h8_2d"])
    mlp_h16_2 = programs.IntegerMLPProgram(art["tiny_mlp_h16_2d"])
    c2o = art["diagnostic_only_oracle_alignment"]["cluster_to_oracle_state"]
    oracle_diag = programs.OracleDiagnosticTransition(fsm, c2o)
    sham_perms = programs.generate_sham_permutations_24d()

    # Precompute unmodified trajectories on all 32 prefixes
    h1_bank = [lvmi_model.visit1_state(mdl, p[:3]) for p in PRIMARY_PREFIXES_32]
    h2_native_bank = [lvmi_model.step_visit(mdl, h1_bank[i], PRIMARY_PREFIXES_32[i][3], 1) for i in range(32)]
    h3_native_by_op = [
        {op3: lvmi_model.step_visit(mdl, h2_native_bank[i], op3, 2) for op3 in DEV_OPS}
        for i in range(32)
    ]
    clean_preds: dict[tuple[int, str], int] = {
        (i, op3): lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3_native_by_op[i][op3]))
        for i in range(32)
        for op3 in DEV_OPS
    }

    def make_full24_fn(kind: str, *, use_align: bool = False, sham_perm: list[int] | None = None, rng: random.Random | None = None):
        def fn(p_idx, pre_state, nat_post, op_name):
            nat_24 = lvmi_transport.flatten_persistent(nat_post)
            if kind == "intact":
                st, d24 = programs.write_full_bundle_24d(pre_state, nat_24)
                return nat_post, d24, nat_24, nat_24
            if kind == "zero":
                z = [0] * 24
                st, d24 = programs.write_full_bundle_24d(pre_state, z)
                return st, d24, nat_24, z
            if kind == "identity":
                pre_24 = lvmi_transport.flatten_persistent(pre_state)
                st, d24 = programs.write_full_bundle_24d(pre_state, pre_24)
                return st, d24, nat_24, pre_24

            x2, op4 = programs.extract_input_slice(pre_state, op_name)
            if use_align:
                x2 = align.map_state_to_2d(pre_state)

            if kind == "bounded_fsm":
                out24 = fsm.predict_24d(x2, op4)
            elif kind == "simple_lookup":
                out24 = lookup.predict_24d(x2, op4)
            elif kind == "tiny_mlp_h8":
                out24 = mlp_h8_24.predict_int(x2, op4)
            elif kind == "tiny_mlp_h16":
                out24 = mlp_h16_24.predict_int(x2, op4)
            elif kind == "tiny_mlp_h16_float_audit":
                out24 = mlp_h16_24.predict_float_rounded(x2, op4)
            elif kind == "exact_task_oracle_diag":
                out24 = oracle_diag.predict_24d(x2, op4)
            else:
                raise ValueError(kind)

            st, d24 = programs.write_full_bundle_24d(pre_state, out24)
            if sham_perm is not None:
                st, d24 = programs.apply_derangement_sham_24d(pre_state, d24, sham_perm)
                out24 = lvmi_transport.flatten_persistent(st)
            elif rng is not None:
                st, d24 = programs.apply_random_matched_sham_24d(pre_state, d24, rng)
                out24 = lvmi_transport.flatten_persistent(st)
            return st, d24, nat_24, out24

        return fn

    def eval_full24_suite(v_idx: int, *, use_align: bool = False) -> dict[str, Any]:
        suite: dict[str, Any] = {}
        arm_list = (
            ("intact", "zero", "identity", "bounded_fsm", "simple_lookup", "tiny_mlp_h8", "tiny_mlp_h16", "tiny_mlp_h16_float_audit", "exact_task_oracle_diag")
            if not use_align
            else ("bounded_fsm", "simple_lookup", "tiny_mlp_h8", "tiny_mlp_h16", "exact_task_oracle_diag")
        )
        for kind in arm_list:
            suite[kind] = _score_replacement_bank(
                mdl, h1_bank, h2_native_bank, h3_native_by_op, clean_preds,
                visit_idx=v_idx, replace_fn=make_full24_fn(kind, use_align=use_align),
            )
        # 4 exact-L2^2-matched derangement shams of bounded_fsm + 1 exact-L2^2 random write
        shams = [
            _score_replacement_bank(
                mdl, h1_bank, h2_native_bank, h3_native_by_op, clean_preds,
                visit_idx=v_idx, replace_fn=make_full24_fn("bounded_fsm", use_align=use_align, sham_perm=perm),
            )
            for perm in sham_perms
        ]
        rng = random.Random(programs.RANDOM_WRITE_SEED + seed * 17 + v_idx * 3 + (100 if use_align else 0))
        rand_w = _score_replacement_bank(
            mdl, h1_bank, h2_native_bank, h3_native_by_op, clean_preds,
            visit_idx=v_idx, replace_fn=make_full24_fn("bounded_fsm", use_align=use_align, rng=rng),
        )
        fsm_sq = suite["bounded_fsm"]["mean_delta_l2_sq"]
        suite["matched_dose_shams"] = shams
        suite["matched_random_write"] = rand_w
        suite["all_sham_doses_exactly_matched"] = (
            all(abs(s["mean_delta_l2_sq"] - fsm_sq) == 0.0 for s in shams)
            and abs(rand_w["mean_delta_l2_sq"] - fsm_sq) == 0.0
        )
        return suite

    # Companion complement-flow audit on narrow_2d_slice (Token 3 [0:2], 22D complement left native!)
    def make_narrow2d_fn(kind: str, *, sham_idx: int | None = None):
        def fn(p_idx, pre_state, nat_post, op_name):
            nat_2 = [nat_post[3][0], nat_post[3][1]]
            if kind == "zero":
                out2 = [0, 0]
            elif kind == "identity":
                out2 = [pre_state[3][0], pre_state[3][1]]
            else:
                x2, op4 = programs.extract_input_slice(pre_state, op_name)
                if kind == "bounded_fsm":
                    out2 = fsm.predict_2d(x2, op4)
                elif kind == "simple_lookup":
                    out2 = lookup.predict_2d(x2, op4)
                elif kind == "tiny_mlp_h8":
                    out2 = mlp_h8_2.predict_int(x2, op4)
                elif kind == "tiny_mlp_h16":
                    out2 = mlp_h16_2.predict_int(x2, op4)
                else:
                    raise ValueError(kind)
            if sham_idx is not None:
                st, d24 = programs.apply_2d_sign_swap_shams(nat_post, pre_state, out2)[sham_idx]
                return st, d24, nat_2, [st[3][0], st[3][1]]
            st, d24 = programs.write_narrow_2d_slice(nat_post, pre_state, out2)
            return st, d24, nat_2, out2

        return fn

    def eval_narrow2d_suite(v_idx: int) -> dict[str, Any]:
        suite: dict[str, Any] = {}
        for kind in ("zero", "identity", "bounded_fsm", "simple_lookup", "tiny_mlp_h8", "tiny_mlp_h16"):
            suite[kind] = _score_replacement_bank(
                mdl, h1_bank, h2_native_bank, h3_native_by_op, clean_preds,
                visit_idx=v_idx, replace_fn=make_narrow2d_fn(kind),
            )
        suite["matched_dose_shams"] = [
            _score_replacement_bank(
                mdl, h1_bank, h2_native_bank, h3_native_by_op, clean_preds,
                visit_idx=v_idx, replace_fn=make_narrow2d_fn("bounded_fsm", sham_idx=k),
            )
            for k in range(4)
        ]
        return suite

    clean_preds_16 = {(i, op): clean_preds[(i, op)] for i in range(16) for op in DEV_OPS}
    return {
        "seed": seed,
        "model_sha256": lvmi_model.sha256_json(mdl),
        "visit2_full_24d": eval_full24_suite(1, use_align=False),
        "visit3_direct_full_24d": eval_full24_suite(2, use_align=False),
        "visit3_aligned_full_24d": eval_full24_suite(2, use_align=True),
        "counterfactual_override_v2": _eval_counterfactual_override(
            mdl, h2_native_bank[:16], clean_preds_16, fsm, c2o, sham_perms, visit_idx=1, seed_offset=seed
        ),
        "counterfactual_override_v3": _eval_counterfactual_override(
            mdl, h2_native_bank[:16], clean_preds_16, fsm, c2o, sham_perms, visit_idx=2, seed_offset=seed + 500
        ),
        "complement_audit_narrow_2d": {
            "visit2": eval_narrow2d_suite(1),
            "visit3_direct": eval_narrow2d_suite(2),
            "conflict_override": _eval_complement_conflict_audit(mdl, h2_native_bank[:16], fsm, c2o),
        },
    }


def run_end_to_end_cpu_timing(
    mdl: dict[str, Any],
    art: dict[str, Any],
    *,
    warmup_passes: int = 3,
    timed_passes: int = 25,
) -> dict[str, Any]:
    """Single-threaded exact integer end-to-end latency benchmark (includes extraction + write + downstream)."""
    fsm = programs.BoundedFSMProgram(art["bounded_fsm"])
    lookup = programs.SimpleLookupProgram(art["simple_lookup"])
    align = programs.LinearAlignmentMap(art["alignment_map"])
    mlp_h8 = programs.IntegerMLPProgram(art["tiny_mlp_h8_24d"])
    mlp_h16 = programs.IntegerMLPProgram(art["tiny_mlp_h16_24d"])

    cases = [(s0, nu, op1, op2, op3) for (s0, nu, op1, op2) in PRIMARY_PREFIXES_32 for op3 in DEV_OPS]  # 192
    scale = mdl["scale"]

    def run_arm_once(arm: str) -> int:
        acc = 0
        for s0, nu, op1, op2, op3 in cases:
            h0 = lvmi_task.embed_init(s0, nu, scale)
            h1 = lvmi_model.step_visit(mdl, h0, op1, 0)
            if arm == "intact":
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v2_zero":
                h2 = [[0] * 8, [0] * 8, [0] * 8, [0] * 8]
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v2_identity":
                h2 = [h1[0][:], h1[1][:], [0] * 8, h1[3][:]]
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v2_bounded_fsm":
                x2, op4 = programs.extract_input_slice(h1, op2, scale)
                b24 = fsm.predict_24d(x2, op4)
                h2 = programs.unflatten_persistent(b24)
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v2_simple_lookup":
                x2, op4 = programs.extract_input_slice(h1, op2, scale)
                b24 = lookup.predict_24d(x2, op4)
                h2 = programs.unflatten_persistent(b24)
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v2_tiny_mlp_h8":
                x2, op4 = programs.extract_input_slice(h1, op2, scale)
                b24 = mlp_h8.predict_int(x2, op4)
                h2 = programs.unflatten_persistent(b24)
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v2_tiny_mlp_h16":
                x2, op4 = programs.extract_input_slice(h1, op2, scale)
                b24 = mlp_h16.predict_int(x2, op4)
                h2 = programs.unflatten_persistent(b24)
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v3_bounded_fsm_direct":
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                x2, op4 = programs.extract_input_slice(h2, op3, scale)
                b24 = fsm.predict_24d(x2, op4)
                h3 = programs.unflatten_persistent(b24)
            elif arm == "v3_bounded_fsm_aligned":
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                x2 = align.map_state_to_2d(h2)
                op4 = lvmi_task.embed_op(op3, scale)[3:7]
                b24 = fsm.predict_24d(x2, op4)
                h3 = programs.unflatten_persistent(b24)
            else:
                raise ValueError(arm)
            acc += lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3))
        return acc

    arms = (
        "intact",
        "v2_zero",
        "v2_identity",
        "v2_bounded_fsm",
        "v2_simple_lookup",
        "v2_tiny_mlp_h8",
        "v2_tiny_mlp_h16",
        "v3_bounded_fsm_direct",
        "v3_bounded_fsm_aligned",
    )
    results: dict[str, Any] = {}
    for arm in arms:
        for _ in range(warmup_passes):
            run_arm_once(arm)
        pass_us_per_traj: list[float] = []
        checksum = 0
        for _ in range(timed_passes):
            t0 = time.perf_counter_ns()
            checksum = run_arm_once(arm)
            dt_ns = time.perf_counter_ns() - t0
            pass_us_per_traj.append((dt_ns / 1000.0) / len(cases))
        pass_us_per_traj.sort()
        results[arm] = {
            "mean_us_per_trajectory": round(sum(pass_us_per_traj) / len(pass_us_per_traj), 3),
            "median_us_per_trajectory": round(pass_us_per_traj[len(pass_us_per_traj) // 2], 3),
            "p95_us_per_trajectory": round(pass_us_per_traj[int(0.95 * (len(pass_us_per_traj) - 1))], 3),
            "trajectories_per_pass": len(cases),
            "timed_passes": timed_passes,
            "checksum": checksum,
        }
    intact_mean = results["intact"]["mean_us_per_trajectory"]
    for arm, row in results.items():
        row["speedup_vs_intact"] = round(intact_mean / row["mean_us_per_trajectory"], 3)
    return {
        "schema": "BPD-CYBORG-01/cpu-end-to-end-latency/v1",
        "device": "cpu_single_thread_exact_integer",
        "includes_state_extraction_and_writes": True,
        "arms": results,
    }


def run_cuda_vs_cpu_batched_benchmark(
    mdl: dict[str, Any],
    art: dict[str, Any],
    *,
    batch_size: int = 4096,
    iters: int = 50,
    warmup: int = 10,
) -> dict[str, Any]:
    """Matched batched PyTorch latency/throughput benchmark on RTX 3050 CUDA vs CPU (single-step update)."""
    if not torch.cuda.is_available():
        return {"skipped": True, "reason": "CUDA unavailable"}

    gpu_before = fit_programs.query_gpu_telemetry()
    if "nvidia_smi" in gpu_before and (
        gpu_before["nvidia_smi"]["memory_used_mib"] > 512.0 or gpu_before["nvidia_smi"]["temperature_c"] >= 82.0
    ):
        return {"skipped": True, "reason": f"GPU busy/warm: {gpu_before['nvidia_smi']}"}

    blk = mdl["blocks"][0]
    fsm = art["bounded_fsm"]
    lookup = art["simple_lookup"]
    mlp16 = art["tiny_mlp_h16_24d"]

    # Deterministic input batch of size batch_size
    rng = np.random.default_rng(20261219)
    h1_samples = np.asarray([lvmi_model.visit1_state(mdl, p) for p in lvmi_task.V1_PREFIXES], dtype=np.float32)
    op_samples = np.asarray([lvmi_task.embed_op(op, 64) for op in lvmi_task.OP_NAMES], dtype=np.float32)
    idx_h = rng.integers(0, len(h1_samples), size=batch_size)
    idx_o = rng.integers(0, len(op_samples), size=batch_size)
    h_batch_np = h1_samples[idx_h].copy()
    op_batch_np = op_samples[idx_o].copy()
    op_idx_np = idx_o.astype(np.int64)

    bench_out: dict[str, Any] = {
        "schema": "BPD-CYBORG-01/cuda-vs-cpu-batched-benchmark/v1",
        "batch_size": batch_size,
        "iters": iters,
        "gpu_telemetry_before": gpu_before,
        "devices": {},
    }

    for dev_name in ("cpu", "cuda"):
        dev = torch.device(dev_name)
        if dev_name == "cuda":
            torch.cuda.reset_peak_memory_stats()
        h_in = torch.tensor(h_batch_np, dtype=torch.float32, device=dev)
        op_emb = torch.tensor(op_batch_np, dtype=torch.float32, device=dev)
        op_idx = torch.tensor(op_idx_np, dtype=torch.long, device=dev)

        # Native block weights
        aw = torch.tensor(blk["attention_weight"], dtype=torch.float32, device=dev)
        ab = torch.tensor(blk["attention_bias"], dtype=torch.float32, device=dev)
        iw = torch.tensor(blk["mlp_in_weight"], dtype=torch.float32, device=dev)
        ib = torch.tensor(blk["mlp_in_bias"], dtype=torch.float32, device=dev)
        ow = torch.tensor(blk["mlp_out_weight"], dtype=torch.float32, device=dev)
        ob = torch.tensor(blk["mlp_out_bias"], dtype=torch.float32, device=dev)

        # FSM tensors
        c_pre = torch.tensor(fsm["centroids_2d_int"], dtype=torch.float32, device=dev)       # (4, 2)
        t_tab = torch.tensor(fsm["transition_table"], dtype=torch.long, device=dev)          # (4, 12)
        p_24 = torch.tensor(fsm["prototypes_24d_int"], dtype=torch.float32, device=dev)      # (4, 24)
        l_24 = torch.tensor(lookup["table_24d_int"], dtype=torch.float32, device=dev)        # (4, 12, 24)

        # Tiny MLP H=16 tensors
        w1 = torch.tensor(mlp16["w1_int"], dtype=torch.float32, device=dev)
        b1 = torch.tensor(mlp16["b1_int"], dtype=torch.float32, device=dev)
        w2 = torch.tensor(mlp16["w2_int"], dtype=torch.float32, device=dev)
        b2 = torch.tensor(mlp16["b2_int"], dtype=torch.float32, device=dev)

        def step_native():
            st = torch.stack([h_in[:, 0], h_in[:, 1], op_emb, h_in[:, 3]], dim=1)
            mean = torch.floor(st.sum(dim=1) / 4.0)
            att = torch.floor(mean @ aw.T / 64.0) + ab
            res = st + att.unsqueeze(1)
            hid = torch.relu(torch.floor(res @ iw.T / 64.0) + ib)
            return res + torch.floor(hid @ ow.T / 64.0) + ob

        def step_fsm():
            x2 = h_in[:, 3, :2]
            d2 = ((x2[:, None, :] - c_pre[None, :, :]) ** 2).sum(dim=-1)
            q = d2.argmin(dim=-1)
            qn = t_tab[q, op_idx]
            b24 = p_24[qn]
            return torch.stack([b24[:, 0:8], b24[:, 8:16], torch.zeros_like(h_in[:, 2]), b24[:, 16:24]], dim=1)

        def step_lookup():
            x2 = h_in[:, 3, :2]
            d2 = ((x2[:, None, :] - c_pre[None, :, :]) ** 2).sum(dim=-1)
            q = d2.argmin(dim=-1)
            b24 = l_24[q, op_idx]
            return torch.stack([b24[:, 0:8], b24[:, 8:16], torch.zeros_like(h_in[:, 2]), b24[:, 16:24]], dim=1)

        def step_mlp16():
            x6 = torch.cat([h_in[:, 3, :2], op_emb[:, 3:7]], dim=-1)
            hid = torch.relu(torch.floor(x6 @ w1.T / 64.0) + b1)
            b24 = torch.floor(hid @ w2.T / 64.0) + b2
            return torch.stack([b24[:, 0:8], b24[:, 8:16], torch.zeros_like(h_in[:, 2]), b24[:, 16:24]], dim=1)

        dev_res: dict[str, Any] = {}
        with torch.no_grad():
            for name, fn in (
                ("native_block", step_native),
                ("bounded_fsm", step_fsm),
                ("simple_lookup", step_lookup),
                ("tiny_mlp_h16", step_mlp16),
            ):
                for _ in range(warmup):
                    _ = fn()
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                for _ in range(iters):
                    _ = fn()
                if dev_name == "cuda":
                    torch.cuda.synchronize()
                dt_ms = (time.perf_counter_ns() - t0) / 1e6 / iters
                dev_res[name] = {
                    "mean_ms_per_batch": round(dt_ms, 4),
                    "us_per_trajectory": round((dt_ms * 1000.0) / batch_size, 5),
                    "trajectories_per_sec": round(batch_size / (dt_ms / 1000.0), 1),
                }
        nat_ms = dev_res["native_block"]["mean_ms_per_batch"]
        for row in dev_res.values():
            row["speedup_vs_native_block"] = round(nat_ms / row["mean_ms_per_batch"], 3)
        bench_out["devices"][dev_name] = {
            "arms": dev_res,
            "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 3) if dev_name == "cuda" else 0.0,
            "peak_vram_reserved_mib": round(torch.cuda.max_memory_reserved() / (1024**2), 3) if dev_name == "cuda" else 0.0,
        }
    bench_out["gpu_telemetry_after"] = fit_programs.query_gpu_telemetry()
    return bench_out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts-dir", type=Path, default=HERE / "results" / "fitted_artifacts")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "development_evaluation.json")
    parser.add_argument("--skip-cuda-bench", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    t0 = time.perf_counter()
    dev_dir = LVMI02_DIR / "results" / "development"

    artifacts = {
        arch: json.loads((args.artifacts_dir / f"{arch}_artifacts.json").read_text(encoding="utf-8"))
        for arch in ("tied", "untied")
    }

    records: list[dict[str, Any]] = []
    for arch in ("tied", "untied"):
        art = artifacts[arch]
        for treatment in ("v1_causal_iit", "task_only"):
            for seed in DEV_SEEDS:
                mp = dev_dir / arch / treatment / f"seed_{seed}" / "final" / "model.json"
                mdl = json.loads(mp.read_text(encoding="utf-8"))
                ev = evaluate_one_root(mdl, art, seed=seed)
                records.append({
                    "architecture": arch,
                    "treatment": treatment,
                    "seed": seed,
                    "model_relpath": mp.relative_to(REPO_ROOT).as_posix(),
                    "evaluation": ev,
                })

    # End-to-end CPU exact-integer latency & RTX 3050 CUDA batched benchmark on tied/v1_causal_iit/seed_101
    seed101_mdl = json.loads(
        (dev_dir / "tied" / "v1_causal_iit" / "seed_101" / "final" / "model.json").read_text(encoding="utf-8")
    )
    cpu_timing = run_end_to_end_cpu_timing(seed101_mdl, artifacts["tied"])
    cuda_bench = (
        {"skipped": True, "reason": "--skip-cuda-bench"}
        if args.skip_cuda_bench
        else run_cuda_vs_cpu_batched_benchmark(seed101_mdl, artifacts["tied"])
    )

    # Program size & parameter table
    size_table = {
        "native_integer_block": {"total_ints": 488, "n_floats": 0, "n_matmuls": 3},
        "bounded_fsm_24d": programs.BoundedFSMProgram(artifacts["tied"]["bounded_fsm"]).size_report("full_bundle_24d"),
        "bounded_fsm_2d": programs.BoundedFSMProgram(artifacts["tied"]["bounded_fsm"]).size_report("narrow_2d_slice"),
        "simple_lookup_24d": programs.SimpleLookupProgram(artifacts["tied"]["simple_lookup"]).size_report("full_bundle_24d"),
        "simple_lookup_2d": programs.SimpleLookupProgram(artifacts["tied"]["simple_lookup"]).size_report("narrow_2d_slice"),
        "tiny_mlp_h8_24d": programs.IntegerMLPProgram(artifacts["tied"]["tiny_mlp_h8_24d"]).size_report(),
        "tiny_mlp_h16_24d": programs.IntegerMLPProgram(artifacts["tied"]["tiny_mlp_h16_24d"]).size_report(),
        "alignment_map_24to2": programs.LinearAlignmentMap(artifacts["tied"]["alignment_map"]).size_report(),
    }

    output = {
        "schema": "BPD-CYBORG-01/development-evaluation/v1",
        "registration_sha256": lvmi_model.sha256_file(HERE / "REGISTRATION.json"),
        "artifact_shas": {
            arch: {
                "bounded_fsm": artifacts[arch]["bounded_fsm"]["artifact_sha256"],
                "simple_lookup": artifacts[arch]["simple_lookup"]["artifact_sha256"],
                "alignment_map": artifacts[arch]["alignment_map"]["artifact_sha256"],
                "tiny_mlp_h8_24d": artifacts[arch]["tiny_mlp_h8_24d"]["artifact_sha256"],
                "tiny_mlp_h16_24d": artifacts[arch]["tiny_mlp_h16_24d"]["artifact_sha256"],
            }
            for arch in ("tied", "untied")
        },
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "program_size_table": size_table,
        "cpu_end_to_end_latency": cpu_timing,
        "cuda_vs_cpu_batched_benchmark": cuda_bench,
        "roots": records,
    }
    lvmi_model.write_json(args.out, output)
    print(f"Wrote {args.out} ({len(records)} evaluated roots) in {output['elapsed_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
