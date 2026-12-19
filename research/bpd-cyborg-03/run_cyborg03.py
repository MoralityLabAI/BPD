"""BPD-CYBORG-03 runner: unlabeled per-visit 24D I/O interface calibration on disjoint n=64 fresh tied roots."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
CYBORG01_DIR = REPO_ROOT / "research" / "bpd-cyborg-01"
CYBORG02_DIR = REPO_ROOT / "research" / "bpd-cyborg-02"
for p in (str(HERE), str(LVMI02_DIR), str(CYBORG01_DIR), str(CYBORG02_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze_and_preflight as cyb1_analyze  # noqa: E402
import calibration as cyb2_cal  # noqa: E402
import evaluate_cyborg as cyb1_eval  # noqa: E402
import interface_24d as io24  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402

PRIMARY_PREFIXES_32 = cyb1_eval.PRIMARY_PREFIXES_32
V2_RECIPIENTS_16 = lvmi_task.V2_RECIPIENTS
DEV_REVERSIBLE_OPS = lvmi_task.DEV_REVERSIBLE_OPS
DEV_RESET_OPS = lvmi_task.DEV_RESET_OPS
REV_OP_INDICES = tuple(lvmi_task.OP_INDEX[op] for op in DEV_REVERSIBLE_OPS)
RST_OP_INDICES = tuple(lvmi_task.OP_INDEX[op] for op in DEV_RESET_OPS)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _l2_sq_diff(a: list[int], b: list[int]) -> int:
    return sum((x - y) * (x - y) for x, y in zip(a, b, strict=True))


def _eval_replacement_site(
    mdl: dict[str, Any],
    *,
    site: str,
    prefix_records: list[dict[str, Any]],
    predict_fn,
    intact_flags: dict[tuple[int, int, str, str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a full-24D replacement arm (0% complement leakage) at Visit 2, Visit 3, or both V2+V3."""
    n_p = len(prefix_records)
    rev_sim_ok = 0
    rev_sim_16_ok = 0
    rst_sim_ok = 0
    c2w_sim_loss = 0
    c2w_sim_denom = 0
    rst_c2w = 0
    rst_c2w_denom = 0
    same_alt_c2w = 0
    same_alt_denom = 0
    delta_l2_sum = 0.0
    delta_l2_count = 0

    by_prefix_flags: dict[tuple[int, int, str, str], dict[str, Any]] = {}

    for rec in prefix_records:
        p = rec["prefix"]
        h1 = rec["h1"]
        h2_nat = rec["h2"]
        s2 = rec["s2"]
        v1_24 = rec["v1_24"]
        v2_24 = rec["v2_24"]
        op2 = p[3]
        op2_idx = lvmi_task.OP_INDEX[op2]

        rev_all = True
        rst_all = True
        rev_ok_ops: dict[str, bool] = {}
        rst_ok_ops: dict[str, bool] = {}

        if site == "visit2":
            h2_rep_vec = predict_fn(h1, op2_idx, v1_24, h2_nat, v2_24)
            delta_l2_sum += math.sqrt(_l2_sq_diff(h2_rep_vec, v1_24))
            delta_l2_count += 1
            h2_rep = programs.unflatten_persistent(h2_rep_vec)
            for op3 in DEV_REVERSIBLE_OPS:
                target = lvmi_task.apply_op(s2, op3)
                pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, h2_rep, op3, 2)))
                ok = pred == target
                rev_ok_ops[op3] = ok
                if not ok:
                    rev_all = False
            for op3 in DEV_RESET_OPS:
                target = lvmi_task.apply_op(s2, op3)
                pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, h2_rep, op3, 2)))
                ok = pred == target
                rst_ok_ops[op3] = ok
                if not ok:
                    rst_all = False
        elif site == "visit3":
            for op3 in DEV_REVERSIBLE_OPS:
                op3_idx = lvmi_task.OP_INDEX[op3]
                target = lvmi_task.apply_op(s2, op3)
                h3_rep_vec = predict_fn(h2_nat, op3_idx, v2_24, None, None)
                delta_l2_sum += math.sqrt(_l2_sq_diff(h3_rep_vec, v2_24))
                delta_l2_count += 1
                pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(h3_rep_vec)))
                ok = pred == target
                rev_ok_ops[op3] = ok
                if not ok:
                    rev_all = False
            for op3 in DEV_RESET_OPS:
                op3_idx = lvmi_task.OP_INDEX[op3]
                target = lvmi_task.apply_op(s2, op3)
                h3_rep_vec = predict_fn(h2_nat, op3_idx, v2_24, None, None)
                pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(h3_rep_vec)))
                ok = pred == target
                rst_ok_ops[op3] = ok
                if not ok:
                    rst_all = False
        elif site == "both_v2_v3":
            # Simultaneous full-24D replacement at BOTH Visit 2 and Visit 3 (only Visit 1 + frozen head run!)
            h2_rep_vec = predict_fn("v2", h1, op2_idx, v1_24)
            h2_rep = programs.unflatten_persistent(h2_rep_vec)
            for op3 in DEV_REVERSIBLE_OPS:
                op3_idx = lvmi_task.OP_INDEX[op3]
                target = lvmi_task.apply_op(s2, op3)
                h3_rep_vec = predict_fn("v3", h2_rep, op3_idx, h2_rep_vec)
                delta_l2_sum += math.sqrt(_l2_sq_diff(h3_rep_vec, h2_rep_vec))
                delta_l2_count += 1
                pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(h3_rep_vec)))
                ok = pred == target
                rev_ok_ops[op3] = ok
                if not ok:
                    rev_all = False
            for op3 in DEV_RESET_OPS:
                op3_idx = lvmi_task.OP_INDEX[op3]
                target = lvmi_task.apply_op(s2, op3)
                h3_rep_vec = predict_fn("v3", h2_rep, op3_idx, h2_rep_vec)
                pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(h3_rep_vec)))
                ok = pred == target
                rst_ok_ops[op3] = ok
                if not ok:
                    rst_all = False
        else:
            raise ValueError(site)

        if rev_all:
            rev_sim_ok += 1
            if rec["is_v2_recipient16"]:
                rev_sim_16_ok += 1
        if rst_all:
            rst_sim_ok += 1

        by_prefix_flags[p] = {"rev_all": rev_all, "rst_all": rst_all, "rev_ok_ops": rev_ok_ops, "rst_ok_ops": rst_ok_ops}

        if intact_flags is not None:
            ref = intact_flags[p]
            if ref["rev_all"]:
                c2w_sim_denom += 1
                if not rev_all:
                    c2w_sim_loss += 1
            for op3 in DEV_RESET_OPS:
                if ref["rst_ok_ops"][op3]:
                    rst_c2w_denom += 1
                    if not rst_ok_ops[op3]:
                        rst_c2w += 1
            for op3 in DEV_REVERSIBLE_OPS:
                if ref["rev_ok_ops"][op3]:
                    same_alt_denom += 1
                    if not rev_ok_ops[op3]:
                        same_alt_c2w += 1

    out = {
        "rev_sim_correct": rev_sim_ok,
        "rev_sim_rate": rev_sim_ok / n_p,
        "rev_sim_lvmi02_16_rate": rev_sim_16_ok / 16.0,
        "rst_sim_correct": rst_sim_ok,
        "rst_sim_rate": rst_sim_ok / n_p,
        "clean_to_wrong_sim_loss_rate": (c2w_sim_loss / c2w_sim_denom) if c2w_sim_denom else 0.0,
        "reset_clean_to_wrong_rate": (rst_c2w / rst_c2w_denom) if rst_c2w_denom else 0.0,
        "same_state_alt_history_clean_to_wrong_rate": (same_alt_c2w / same_alt_denom) if same_alt_denom else 0.0,
        "mean_delta_l2": delta_l2_sum / max(1, delta_l2_count),
    }
    return out, by_prefix_flags


def _eval_matched_shams(
    mdl: dict[str, Any],
    *,
    site: str,
    prefix_records: list[dict[str, Any]],
    cand_predict_fn,
    sham_perms: list[list[int]],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    """Exact integer L2^2-matched coordinate derangement shams and exact-L2^2 random write."""
    n_p = len(prefix_records)
    all_exact = True

    sham_rev_counts = [0 for _ in sham_perms]
    rand_rev_count = 0
    rng = np.random.default_rng(seed * 1009 + (2 if site == "visit2" else 3))

    for rec in prefix_records:
        h1 = rec["h1"]
        h2_nat = rec["h2"]
        s2 = rec["s2"]
        v1_24 = rec["v1_24"]
        v2_24 = rec["v2_24"]
        op2_idx = lvmi_task.OP_INDEX[rec["prefix"][3]]

        if site == "visit2":
            cand_vec = cand_predict_fn(h1, op2_idx, v1_24, h2_nat, v2_24)
            delta = [cand_vec[i] - v1_24[i] for i in range(io24.PERSISTENT_DIM)]
            cand_d2 = sum(d * d for d in delta)
            for idx_s, perm in enumerate(sham_perms):
                sham_vec = [v1_24[i] + delta[perm[i]] for i in range(io24.PERSISTENT_DIM)]
                if _l2_sq_diff(sham_vec, v1_24) != cand_d2:
                    all_exact = False
                h2_s = programs.unflatten_persistent(sham_vec)
                if all(
                    lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, h2_s, op3, 2)))
                    == lvmi_task.apply_op(s2, op3)
                    for op3 in DEV_REVERSIBLE_OPS
                ):
                    sham_rev_counts[idx_s] += 1
            # Exact-L2^2 random signed permutation of delta
            rp = rng.permutation(io24.PERSISTENT_DIM)
            rs = rng.choice([-1, 1], size=io24.PERSISTENT_DIM)
            rvec = [v1_24[i] + int(rs[i]) * delta[int(rp[i])] for i in range(io24.PERSISTENT_DIM)]
            if _l2_sq_diff(rvec, v1_24) != cand_d2:
                all_exact = False
            h2_r = programs.unflatten_persistent(rvec)
            if all(
                lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, h2_r, op3, 2)))
                == lvmi_task.apply_op(s2, op3)
                for op3 in DEV_REVERSIBLE_OPS
            ):
                rand_rev_count += 1
        else:
            sham_ok_all = [True for _ in sham_perms]
            rand_ok_all = True
            for op3 in DEV_REVERSIBLE_OPS:
                op3_idx = lvmi_task.OP_INDEX[op3]
                target = lvmi_task.apply_op(s2, op3)
                cand_vec = cand_predict_fn(h2_nat, op3_idx, v2_24, None, None)
                delta = [cand_vec[i] - v2_24[i] for i in range(io24.PERSISTENT_DIM)]
                cand_d2 = sum(d * d for d in delta)
                for idx_s, perm in enumerate(sham_perms):
                    sham_vec = [v2_24[i] + delta[perm[i]] for i in range(io24.PERSISTENT_DIM)]
                    if _l2_sq_diff(sham_vec, v2_24) != cand_d2:
                        all_exact = False
                    pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(sham_vec)))
                    if pred != target:
                        sham_ok_all[idx_s] = False
                rp = rng.permutation(io24.PERSISTENT_DIM)
                rs = rng.choice([-1, 1], size=io24.PERSISTENT_DIM)
                rvec = [v2_24[i] + int(rs[i]) * delta[int(rp[i])] for i in range(io24.PERSISTENT_DIM)]
                if _l2_sq_diff(rvec, v2_24) != cand_d2:
                    all_exact = False
                if lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(rvec))) != target:
                    rand_ok_all = False
            for idx_s, ok in enumerate(sham_ok_all):
                if ok:
                    sham_rev_counts[idx_s] += 1
            if rand_ok_all:
                rand_rev_count += 1

    sham_list = [{"sham_index": i, "rev_sim_correct": sham_rev_counts[i], "rev_sim_rate": sham_rev_counts[i] / n_p} for i in range(len(sham_perms))]
    rand_dict = {"rev_sim_correct": rand_rev_count, "rev_sim_rate": rand_rev_count / n_p}
    return sham_list, rand_dict, all_exact


def _eval_counterfactual_overrides(
    mdl: dict[str, Any],
    *,
    site: str,
    prototypes_24d: list[list[int]],
    oracle_to_cluster: dict[int, int],
    sham_perms: list[list[int]],
) -> dict[str, Any]:
    """Evaluate 48 opposite-state + 16 same-state counterfactual overrides (exact LVMI-02 pairs)."""
    opp_rev = 0
    opp_rst = 0
    opp_n = 0
    same_c2w = 0
    same_denom = 0
    sham_opp_counts = [0 for _ in sham_perms]
    all_exact = True

    for p2 in V2_RECIPIENTS_16:
        h1 = lvmi_model.visit1_state(mdl, p2[:3])
        h2_nat = lvmi_model.step_visit(mdl, h1, p2[3], 1)
        s_base = lvmi_task.apply_op(lvmi_task.apply_op(p2[0], p2[2]), p2[3])
        v1_24 = lvmi_transport.flatten_persistent(h1)
        v2_24 = lvmi_transport.flatten_persistent(h2_nat)

        # Clean baseline for same-state corruption denominator
        clean_ok_ops = {
            op3: (lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, h2_nat, op3, 2))) == lvmi_task.apply_op(s_base, op3))
            for op3 in DEV_REVERSIBLE_OPS
        }

        for s_target in range(4):
            q_tgt = oracle_to_cluster[s_target]
            if site == "visit2":
                rep_vec = prototypes_24d[q_tgt]
                h2_rep = programs.unflatten_persistent(rep_vec)
                rev_ok = all(
                    lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, h2_rep, op3, 2)))
                    == lvmi_task.apply_op(s_target, op3)
                    for op3 in DEV_REVERSIBLE_OPS
                )
                rst_ok = all(
                    lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, h2_rep, op3, 2)))
                    == lvmi_task.apply_op(s_target, op3)
                    for op3 in DEV_RESET_OPS
                )
                if s_target == s_base:
                    for op3 in DEV_REVERSIBLE_OPS:
                        if clean_ok_ops[op3]:
                            same_denom += 1
                            if lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, h2_rep, op3, 2))) != lvmi_task.apply_op(s_base, op3):
                                same_c2w += 1
                else:
                    opp_n += 1
                    if rev_ok:
                        opp_rev += 1
                    if rst_ok:
                        opp_rst += 1
                    delta = [rep_vec[i] - v1_24[i] for i in range(io24.PERSISTENT_DIM)]
                    d2 = sum(d * d for d in delta)
                    for idx_s, perm in enumerate(sham_perms):
                        sv = [v1_24[i] + delta[perm[i]] for i in range(io24.PERSISTENT_DIM)]
                        if _l2_sq_diff(sv, v1_24) != d2:
                            all_exact = False
                        hs = programs.unflatten_persistent(sv)
                        if all(
                            lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, hs, op3, 2)))
                            == lvmi_task.apply_op(s_target, op3)
                            for op3 in DEV_REVERSIBLE_OPS
                        ):
                            sham_opp_counts[idx_s] += 1
            else:
                # Visit 3 override: directly emit the prototype corresponding to apply_op(s_target, op3)
                rev_ok = True
                rst_ok = True
                for op3 in DEV_REVERSIBLE_OPS:
                    s3_t = lvmi_task.apply_op(s_target, op3)
                    rep_vec = prototypes_24d[oracle_to_cluster[s3_t]]
                    pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(rep_vec)))
                    if pred != s3_t:
                        rev_ok = False
                for op3 in DEV_RESET_OPS:
                    s3_t = lvmi_task.apply_op(s_target, op3)
                    rep_vec = prototypes_24d[oracle_to_cluster[s3_t]]
                    pred = lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(rep_vec)))
                    if pred != s3_t:
                        rst_ok = False
                if s_target == s_base:
                    for op3 in DEV_REVERSIBLE_OPS:
                        if clean_ok_ops[op3]:
                            same_denom += 1
                            s3_t = lvmi_task.apply_op(s_base, op3)
                            rep_vec = prototypes_24d[oracle_to_cluster[s3_t]]
                            if lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(rep_vec))) != s3_t:
                                same_c2w += 1
                else:
                    opp_n += 1
                    if rev_ok:
                        opp_rev += 1
                    if rst_ok:
                        opp_rst += 1
                    sham_ok_all = [True for _ in sham_perms]
                    for op3 in DEV_REVERSIBLE_OPS:
                        s3_t = lvmi_task.apply_op(s_target, op3)
                        rep_vec = prototypes_24d[oracle_to_cluster[s3_t]]
                        delta = [rep_vec[i] - v2_24[i] for i in range(io24.PERSISTENT_DIM)]
                        d2 = sum(d * d for d in delta)
                        for idx_s, perm in enumerate(sham_perms):
                            sv = [v2_24[i] + delta[perm[i]] for i in range(io24.PERSISTENT_DIM)]
                            if _l2_sq_diff(sv, v2_24) != d2:
                                all_exact = False
                            if lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(sv))) != s3_t:
                                sham_ok_all[idx_s] = False
                    for idx_s, ok in enumerate(sham_ok_all):
                        if ok:
                            sham_opp_counts[idx_s] += 1

    return {
        "opp_rev_sim_rate": opp_rev / max(1, opp_n),
        "opp_rst_sim_rate": opp_rst / max(1, opp_n),
        "same_state_c2w_rate": (same_c2w / same_denom) if same_denom else 0.0,
        "max_sham_rev_sim_rate": max(c / max(1, opp_n) for c in sham_opp_counts),
        "all_sham_doses_exactly_matched": all_exact,
    }


def evaluate_one_tied_root(
    mdl: dict[str, Any],
    frozen_fsm: programs.BoundedFSMProgram,
    wrong_swap_base: programs.BoundedFSMProgram,
    wrong_shift_base: programs.BoundedFSMProgram,
    cluster_to_oracle: list[int],
    sham_perms: list[list[int]],
    *,
    seed: int,
) -> dict[str, Any]:
    """Complete exact-integer evaluation for one tied 3-visit root."""
    oracle_to_cluster = {o: c for c, o in enumerate(cluster_to_oracle)}
    v2_rec16_set = set(V2_RECIPIENTS_16)

    # Precompute native H1 & H2 states once per prefix (identical bit-for-bit integer lists!)
    prefix_records = []
    for p in PRIMARY_PREFIXES_32:
        s0, nu, op1, op2 = p
        h1 = lvmi_model.visit1_state(mdl, (s0, nu, op1))
        h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
        s1 = lvmi_task.apply_op(s0, op1)
        s2 = lvmi_task.apply_op(s1, op2)
        prefix_records.append({
            "prefix": p,
            "s1": s1,
            "s2": s2,
            "h1": h1,
            "h2": h2,
            "v1_24": lvmi_transport.flatten_persistent(h1),
            "v2_24": lvmi_transport.flatten_persistent(h2),
            "is_v2_recipient16": p in v2_rec16_set,
        })

    # Calibrate 24D I/O models (N_cal = 8, 16, 32) + CYBORG-02 baseline + TWO non-isomorphic wrong-rule controls
    cal_io_n8, meta_n8 = io24.calibrate_24d_io(mdl, frozen_fsm, io24.CAL_PREFIXES_8)
    cal_io_n16, meta_n16 = io24.calibrate_24d_io(mdl, frozen_fsm, io24.CAL_PREFIXES_16)
    cal_io_n32, meta_n32 = io24.calibrate_24d_io(mdl, frozen_fsm, io24.CAL_PREFIXES_32)
    cyb02_v2_n16, _ = cyb2_cal.calibrate_output_prototypes_v2(mdl, frozen_fsm, io24.CAL_PREFIXES_16)
    wrong_swap_cal, _ = io24.calibrate_24d_io(mdl, wrong_swap_base, io24.CAL_PREFIXES_16)
    wrong_shift_cal, _ = io24.calibrate_24d_io(mdl, wrong_shift_base, io24.CAL_PREFIXES_16)
    perm_fsms = io24.make_permuted_24d_io_fsms(cal_io_n16)

    # Diagnostics
    v2_in_ok = sum(1 for r in prefix_records if frozen_fsm.encode([r["h1"][3][0], r["h1"][3][1]]) == oracle_to_cluster[r["s1"]])
    v3_in_2d_ok = sum(1 for r in prefix_records if frozen_fsm.encode([r["h2"][3][0], r["h2"][3][1]]) == oracle_to_cluster[r["s2"]])
    v3_in_24d_ok = sum(1 for r in prefix_records if cal_io_n16.encode_v3_24d(r["v2_24"]) == oracle_to_cluster[r["s2"]])

    def _proto_diag(p24_list: list[list[int]]) -> dict[str, Any]:
        h_ok = sum(
            1 for q in range(4)
            if lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(p24_list[q]))) == cluster_to_oracle[q]
        )
        v3_id_ok = sum(
            1 for q in range(4)
            if lvmi_model.argmax4(lvmi_model.head_logits(mdl, lvmi_model.step_visit(mdl, programs.unflatten_persistent(p24_list[q]), "ID", 2))) == cluster_to_oracle[q]
        )
        return {"head_exact_classes": h_ok, "v3_id_exact_classes": v3_id_ok}

    diagnostics = {
        "v2_input_encode_acc": v2_in_ok / len(prefix_records),
        "v3_input_encode_acc_2d_frozen": v3_in_2d_ok / len(prefix_records),
        "v3_input_encode_acc_24d_cal_n16": v3_in_24d_ok / len(prefix_records),
        "shared_proto": _proto_diag(frozen_fsm.prototypes_24d),
        "cal_p_v2_n16": _proto_diag(cal_io_n16.prototypes_v2_24d),
        "cal_p_v3_n16": _proto_diag(cal_io_n16.prototypes_v3_24d),
    }

    # --- VISIT 2 FULL 24D REPLACEMENT ---
    v2_intact, intact_flags = _eval_replacement_site(
        mdl, site="visit2", prefix_records=prefix_records,
        predict_fn=lambda h1, op2_i, v1_24, h2_nat, v2_24: v2_24,
        intact_flags=None,
    )
    v2_arms = {"intact": v2_intact}
    v2_arm_fns = {
        "fsm_shared_proto": lambda h1, op2_i, v1_24, h2, v2: frozen_fsm.prototypes_24d[frozen_fsm.transition_table[frozen_fsm.encode([h1[3][0], h1[3][1]])][op2_i]][:],
        "fsm_cyborg02_v2_cal_n16": lambda h1, op2_i, v1_24, h2, v2: cyb02_v2_n16.prototypes_24d[cyb02_v2_n16.transition_table[cyb02_v2_n16.encode([h1[3][0], h1[3][1]])][op2_i]][:],
        "fsm_cal_24d_io_n8": lambda h1, op2_i, v1_24, h2, v2: cal_io_n8.predict_v2_24d([h1[3][0], h1[3][1]], op2_i),
        "fsm_cal_24d_io_n16": lambda h1, op2_i, v1_24, h2, v2: cal_io_n16.predict_v2_24d([h1[3][0], h1[3][1]], op2_i),
        "fsm_cal_24d_io_n32": lambda h1, op2_i, v1_24, h2, v2: cal_io_n32.predict_v2_24d([h1[3][0], h1[3][1]], op2_i),
        "fsm_wrong_rules_swap_ops_cal_n16": lambda h1, op2_i, v1_24, h2, v2: wrong_swap_cal.predict_v2_24d([h1[3][0], h1[3][1]], op2_i),
        "fsm_wrong_rules_row_shift_cal_n16": lambda h1, op2_i, v1_24, h2, v2: wrong_shift_cal.predict_v2_24d([h1[3][0], h1[3][1]], op2_i),
        "identity": lambda h1, op2_i, v1_24, h2, v2: v1_24,
        "zero": lambda h1, op2_i, v1_24, h2, v2: [0] * io24.PERSISTENT_DIM,
    }
    for name, fn in v2_arm_fns.items():
        v2_arms[name], _ = _eval_replacement_site(mdl, site="visit2", prefix_records=prefix_records, predict_fn=fn, intact_flags=intact_flags)
    v2_arms["fsm_cal_permuted_proto"] = [
        _eval_replacement_site(
            mdl, site="visit2", prefix_records=prefix_records,
            predict_fn=lambda h1, op2_i, v1_24, h2, v2, pf=pf: pf.predict_v2_24d([h1[3][0], h1[3][1]], op2_i),
            intact_flags=intact_flags,
        )[0]
        for pf in perm_fsms
    ]
    v2_shams, v2_rand, v2_exact = _eval_matched_shams(
        mdl, site="visit2", prefix_records=prefix_records,
        cand_predict_fn=v2_arm_fns["fsm_cal_24d_io_n16"], sham_perms=sham_perms, seed=seed,
    )
    v2_arms["matched_dose_shams"] = v2_shams
    v2_arms["matched_random_write"] = v2_rand
    v2_arms["all_sham_doses_exactly_matched"] = v2_exact

    # --- VISIT 3 DIRECT FULL 24D REPLACEMENT ---
    v3_intact, v3_intact_flags = _eval_replacement_site(
        mdl, site="visit3", prefix_records=prefix_records,
        predict_fn=lambda h2, op3_i, v2_24, _a, _b: lvmi_transport.flatten_persistent(lvmi_model.step_visit(mdl, h2, lvmi_task.OP_NAMES[op3_i], 2)),
        intact_flags=None,
    )
    v3_arms = {"intact": v3_intact}
    v3_arm_fns = {
        "fsm_shared_proto": lambda h2, op3_i, v2_24, _a, _b: frozen_fsm.prototypes_24d[frozen_fsm.transition_table[frozen_fsm.encode([h2[3][0], h2[3][1]])][op3_i]][:],
        "fsm_cyborg02_v2_cal_n16": lambda h2, op3_i, v2_24, _a, _b: cyb02_v2_n16.prototypes_24d[cyb02_v2_n16.transition_table[cyb02_v2_n16.encode([h2[3][0], h2[3][1]])][op3_i]][:],
        "fsm_cal_24d_io_n8": lambda h2, op3_i, v2_24, _a, _b: cal_io_n8.predict_v3_24d(v2_24, op3_i),
        "fsm_cal_24d_io_n16": lambda h2, op3_i, v2_24, _a, _b: cal_io_n16.predict_v3_24d(v2_24, op3_i),
        "fsm_cal_24d_io_n32": lambda h2, op3_i, v2_24, _a, _b: cal_io_n32.predict_v3_24d(v2_24, op3_i),
        "fsm_wrong_rules_swap_ops_cal_n16": lambda h2, op3_i, v2_24, _a, _b: wrong_swap_cal.predict_v3_24d(v2_24, op3_i),
        "fsm_wrong_rules_row_shift_cal_n16": lambda h2, op3_i, v2_24, _a, _b: wrong_shift_cal.predict_v3_24d(v2_24, op3_i),
        "identity": lambda h2, op3_i, v2_24, _a, _b: v2_24,
        "zero": lambda h2, op3_i, v2_24, _a, _b: [0] * io24.PERSISTENT_DIM,
    }
    for name, fn in v3_arm_fns.items():
        v3_arms[name], _ = _eval_replacement_site(mdl, site="visit3", prefix_records=prefix_records, predict_fn=fn, intact_flags=v3_intact_flags)
    # Simultaneous V2+V3 replacement arm (secondary multi-visit chaining check!)
    v3_arms["fsm_both_v2_v3_n16"], _ = _eval_replacement_site(
        mdl, site="both_v2_v3", prefix_records=prefix_records,
        predict_fn=lambda stage, h, op_i, v24: (
            cal_io_n16.predict_v2_24d([h[3][0], h[3][1]], op_i) if stage == "v2" else cal_io_n16.predict_v3_24d(v24, op_i)
        ),
        intact_flags=v3_intact_flags,
    )
    v3_arms["fsm_cal_permuted_proto"] = [
        _eval_replacement_site(
            mdl, site="visit3", prefix_records=prefix_records,
            predict_fn=lambda h2, op3_i, v2_24, _a, _b, pf=pf: pf.predict_v3_24d(v2_24, op3_i),
            intact_flags=v3_intact_flags,
        )[0]
        for pf in perm_fsms
    ]
    v3_shams, v3_rand, v3_exact = _eval_matched_shams(
        mdl, site="visit3", prefix_records=prefix_records,
        cand_predict_fn=v3_arm_fns["fsm_cal_24d_io_n16"], sham_perms=sham_perms, seed=seed,
    )
    v3_arms["matched_dose_shams"] = v3_shams
    v3_arms["matched_random_write"] = v3_rand
    v3_arms["all_sham_doses_exactly_matched"] = v3_exact

    # Counterfactual state-override takeover at Visit 2 & Visit 3
    cf = {
        "v2_shared": _eval_counterfactual_overrides(mdl, site="visit2", prototypes_24d=frozen_fsm.prototypes_24d, oracle_to_cluster=oracle_to_cluster, sham_perms=sham_perms),
        "v2_cal_24d_io_n16": _eval_counterfactual_overrides(mdl, site="visit2", prototypes_24d=cal_io_n16.prototypes_v2_24d, oracle_to_cluster=oracle_to_cluster, sham_perms=sham_perms),
        "v3_shared": _eval_counterfactual_overrides(mdl, site="visit3", prototypes_24d=frozen_fsm.prototypes_24d, oracle_to_cluster=oracle_to_cluster, sham_perms=sham_perms),
        "v3_cyborg02_v2_cal_n16": _eval_counterfactual_overrides(mdl, site="visit3", prototypes_24d=cyb02_v2_n16.prototypes_24d, oracle_to_cluster=oracle_to_cluster, sham_perms=sham_perms),
        "v3_cal_24d_io_n16": _eval_counterfactual_overrides(mdl, site="visit3", prototypes_24d=cal_io_n16.prototypes_v3_24d, oracle_to_cluster=oracle_to_cluster, sham_perms=sham_perms),
    }

    return {
        "seed": seed,
        "model_sha256": lvmi_model.sha256_json(mdl),
        "calibration_meta": {
            "n8_empty_fallback": meta_n8["empty_bucket_fallback"],
            "n16_empty_fallback": meta_n16["empty_bucket_fallback"],
            "n32_empty_fallback": meta_n32["empty_bucket_fallback"],
            "n16_bucket_counts_v2": meta_n16["bucket_counts_v2"],
            "n16_bucket_counts_v3": meta_n16["bucket_counts_v3"],
            "n16_calibration_us_cpu": meta_n16["calibration_us_cpu"],
        },
        "diagnostics": diagnostics,
        "visit2_full_24d": v2_arms,
        "visit3_direct_full_24d": v3_arms,
        "counterfactual_override": cf,
    }


def run_e2e_cost_benchmark(
    fresh_models: list[dict[str, Any]],
    frozen_fsm: programs.BoundedFSMProgram,
    *,
    warmup_cpu: int = 3,
    timed_passes_cpu: int = 12,
    batch_size_gpu: int = 4096,
    iters_gpu: int = 50,
) -> dict[str, Any]:
    """Measure CPU exact-integer & RTX 5080 batched E2E cost INCLUDING 48-block calibration and 24D V3 encoder."""
    mdl = fresh_models[0]

    # 1. One-time CPU calibration latency (N_cal = 8, 16, 32 -> 24, 48, 96 native block calls, 0 head calls)
    cal_times_cpu: dict[str, Any] = {}
    cal_io_n16 = None
    for label, prefixes in (("n8", io24.CAL_PREFIXES_8), ("n16", io24.CAL_PREFIXES_16), ("n32", io24.CAL_PREFIXES_32)):
        for _ in range(3):
            cal_obj, _ = io24.calibrate_24d_io(mdl, frozen_fsm, prefixes)
            if label == "n16":
                cal_io_n16 = cal_obj
        us_runs = []
        for _ in range(15):
            _, meta = io24.calibrate_24d_io(mdl, frozen_fsm, prefixes)
            us_runs.append(meta["calibration_us_cpu"])
        us_runs.sort()
        cal_times_cpu[label] = {
            "n_cal_prefixes": len(prefixes),
            "n_native_block_calls": 3 * len(prefixes),
            "mean_us": round(sum(us_runs) / len(us_runs), 3),
            "median_us": round(us_runs[len(us_runs) // 2], 3),
            "p95_us": round(us_runs[int(0.95 * (len(us_runs) - 1))], 3),
        }
    assert cal_io_n16 is not None

    # 2. Steady-state exact-integer CPU deployment (full 3-visit trajectory = 192 cases per pass)
    cases = [(p[0], p[1], p[2], p[3], op3) for p in PRIMARY_PREFIXES_32 for op3 in lvmi_task.DEV_OPS]

    def run_once(arm: str) -> int:
        acc = 0
        for s0, nu, op1, op2, op3 in cases:
            h1 = lvmi_model.visit1_state(mdl, (s0, nu, op1))
            if arm == "intact":
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v2_fsm_cal_24d_io_n16":
                h2 = programs.unflatten_persistent(cal_io_n16.predict_v2_24d([h1[3][0], h1[3][1]], lvmi_task.OP_INDEX[op2]))
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v3_fsm_cal_24d_io_n16":
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                v24 = lvmi_transport.flatten_persistent(h2)
                h3 = programs.unflatten_persistent(cal_io_n16.predict_v3_24d(v24, lvmi_task.OP_INDEX[op3]))
            elif arm == "both_v2_v3_fsm_cal_24d_io_n16":
                v2_rep = cal_io_n16.predict_v2_24d([h1[3][0], h1[3][1]], lvmi_task.OP_INDEX[op2])
                h3 = programs.unflatten_persistent(cal_io_n16.predict_v3_24d(v2_rep, lvmi_task.OP_INDEX[op3]))
            else:
                raise ValueError(arm)
            acc += lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3))
        return acc

    cpu_deploy: dict[str, Any] = {}
    for arm in ("intact", "v2_fsm_cal_24d_io_n16", "v3_fsm_cal_24d_io_n16", "both_v2_v3_fsm_cal_24d_io_n16"):
        for _ in range(warmup_cpu):
            run_once(arm)
        us_list = []
        chk = 0
        for _ in range(timed_passes_cpu):
            t0 = time.perf_counter_ns()
            chk = run_once(arm)
            us_list.append(((time.perf_counter_ns() - t0) / 1000.0) / len(cases))
        us_list.sort()
        cpu_deploy[arm] = {
            "mean_us_per_traj": round(sum(us_list) / len(us_list), 3),
            "median_us_per_traj": round(us_list[len(us_list) // 2], 3),
            "p95_us_per_traj": round(us_list[int(0.95 * (len(us_list) - 1))], 3),
            "checksum": chk,
        }

    intact_us = cpu_deploy["intact"]["mean_us_per_traj"]
    for row in cpu_deploy.values():
        row["steady_state_speedup_vs_intact"] = round(intact_us / row["mean_us_per_traj"], 3)

    # Amortized E2E cost INCLUDING one-time 48-block calibration AND 24D Visit-3 encoder
    amortized_cpu: dict[str, Any] = {}
    cal_us = cal_times_cpu["n16"]["mean_us"]
    for arm in ("v2_fsm_cal_24d_io_n16", "v3_fsm_cal_24d_io_n16", "both_v2_v3_fsm_cal_24d_io_n16"):
        dep_us = cpu_deploy[arm]["mean_us_per_traj"]
        savings = intact_us - dep_us
        break_even = math.ceil(cal_us / savings) if savings > 0 else None
        horizons = {}
        for n_inf in (32, 100, 1000, 10000):
            tot_intact = n_inf * intact_us
            tot_arm = cal_us + n_inf * dep_us
            horizons[str(n_inf)] = {
                "intact_total_ms": round(tot_intact / 1000.0, 3),
                "fsm_cal_total_ms_incl_cal": round(tot_arm / 1000.0, 3),
                "amortized_us_per_traj": round(tot_arm / n_inf, 3),
                "amortized_speedup_vs_intact": round(tot_intact / tot_arm, 3),
            }
        amortized_cpu[arm] = {
            "calibration_overhead_us": cal_us,
            "deploy_us_per_traj": dep_us,
            "intact_us_per_traj": intact_us,
            "savings_us_per_traj": round(savings, 3),
            "break_even_trajectories": break_even,
            "horizons": horizons,
        }

    # 3. Matched GPU batched benchmark (RTX 5080, B = 4096) INCLUDING 48-block calibration AND 24D V3 encoder!
    gpu_bench: dict[str, Any] = {"skipped": True}
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        blk = mdl["blocks"][0]
        rng = np.random.default_rng(20261219)
        h2_samples = np.asarray(
            [lvmi_model.step_visit(mdl, lvmi_model.visit1_state(mdl, p[:3]), p[3], 1) for p in PRIMARY_PREFIXES_32],
            dtype=np.float32,
        )
        op_samples = np.asarray([lvmi_task.embed_op(op, 64) for op in lvmi_task.OP_NAMES], dtype=np.float32)
        idx_h = rng.integers(0, len(h2_samples), size=batch_size_gpu)
        idx_o = rng.integers(0, len(op_samples), size=batch_size_gpu)

        h_in = torch.tensor(h2_samples[idx_h], dtype=torch.float32, device=dev)
        op_emb = torch.tensor(op_samples[idx_o], dtype=torch.float32, device=dev)
        op_idx = torch.tensor(idx_o, dtype=torch.long, device=dev)

        aw = torch.tensor(blk["attention_weight"], dtype=torch.float32, device=dev)
        ab = torch.tensor(blk["attention_bias"], dtype=torch.float32, device=dev)
        iw = torch.tensor(blk["mlp_in_weight"], dtype=torch.float32, device=dev)
        ib = torch.tensor(blk["mlp_in_bias"], dtype=torch.float32, device=dev)
        ow = torch.tensor(blk["mlp_out_weight"], dtype=torch.float32, device=dev)
        ob = torch.tensor(blk["mlp_out_bias"], dtype=torch.float32, device=dev)

        c_v1_2d = torch.tensor(cal_io_n16.centroids_v1_2d, dtype=torch.float32, device=dev)
        c_v3_24d = torch.tensor(cal_io_n16.prototypes_v2_24d, dtype=torch.float32, device=dev)
        t_tab = torch.tensor(cal_io_n16.transition_table, dtype=torch.long, device=dev)
        p_v3_24d = torch.tensor(cal_io_n16.prototypes_v3_24d, dtype=torch.float32, device=dev)

        # Calibration tensors for N_cal = 16 (3 visits -> 48 block calls in 3 batched steps of 16)
        cal_h0 = torch.tensor([lvmi_task.embed_init(p[0], p[1], 64) for p in io24.CAL_PREFIXES_16], dtype=torch.float32, device=dev)
        cal_op1 = torch.tensor([lvmi_task.embed_op(p[2], 64) for p in io24.CAL_PREFIXES_16], dtype=torch.float32, device=dev)
        cal_op2 = torch.tensor([lvmi_task.embed_op(p[3], 64) for p in io24.CAL_PREFIXES_16], dtype=torch.float32, device=dev)
        cal_op2_i = torch.tensor([lvmi_task.OP_INDEX[p[3]] for p in io24.CAL_PREFIXES_16], dtype=torch.long, device=dev)
        cal_op3 = torch.tensor([lvmi_task.embed_op("REF0", 64) for _ in io24.CAL_PREFIXES_16], dtype=torch.float32, device=dev)
        op3_ref0_i = lvmi_task.OP_INDEX["REF0"]

        def _blk_gpu(st: torch.Tensor, oe: torch.Tensor) -> torch.Tensor:
            nxt = torch.stack([st[:, 0], st[:, 1], oe, st[:, 3]], dim=1)
            mean = torch.floor(nxt.sum(dim=1) / 4.0)
            att = torch.floor((mean @ aw.T) / 64.0) + ab
            res = nxt + att.unsqueeze(1)
            hid = torch.relu(torch.floor((res @ iw.T) / 64.0) + ib)
            upd = torch.floor((hid @ ow.T) / 64.0) + ob
            return res + upd

        def _cal16_24d_io_gpu():
            h1_c = _blk_gpu(cal_h0, cal_op1)
            h2_c = _blk_gpu(h1_c, cal_op2)
            h3_c = _blk_gpu(h2_c, cal_op3)
            q1 = ((h1_c[:, 3, :2][:, None, :] - c_v1_2d[None, :, :]) ** 2).sum(dim=-1).argmin(dim=-1)
            q2 = t_tab[q1, cal_op2_i]
            q3 = t_tab[q2, op3_ref0_i]
            v2 = torch.cat([h2_c[:, 0], h2_c[:, 1], h2_c[:, 3]], dim=-1)
            v3 = torch.cat([h3_c[:, 0], h3_c[:, 1], h3_c[:, 3]], dim=-1)
            m2 = torch.nn.functional.one_hot(q2, num_classes=4).float()
            m3 = torch.nn.functional.one_hot(q3, num_classes=4).float()
            p2 = torch.round((m2.T @ v2) / m2.sum(dim=0).clamp_min(1.0).unsqueeze(-1))
            p3 = torch.round((m3.T @ v3) / m3.sum(dim=0).clamp_min(1.0).unsqueeze(-1))
            return p2, p3

        def _step_nat():
            return _blk_gpu(h_in, op_emb)

        def _step_fsm_24d_io():
            v24 = torch.cat([h_in[:, 0], h_in[:, 1], h_in[:, 3]], dim=-1)
            q = ((v24[:, None, :] - c_v3_24d[None, :, :]) ** 2).sum(dim=-1).argmin(dim=-1)
            b24 = p_v3_24d[t_tab[q, op_idx]]
            return torch.stack([b24[:, 0:8], b24[:, 8:16], torch.zeros_like(h_in[:, 2]), b24[:, 16:24]], dim=1)

        with torch.no_grad():
            for fn in (_cal16_24d_io_gpu, _step_nat, _step_fsm_24d_io):
                for _ in range(10):
                    fn()
            torch.cuda.synchronize()

            t0 = time.perf_counter_ns()
            for _ in range(iters_gpu):
                _cal16_24d_io_gpu()
            torch.cuda.synchronize()
            cal_gpu_ms = (time.perf_counter_ns() - t0) / 1e6 / iters_gpu

            t0 = time.perf_counter_ns()
            for _ in range(iters_gpu):
                _step_nat()
            torch.cuda.synchronize()
            nat_ms = (time.perf_counter_ns() - t0) / 1e6 / iters_gpu

            t0 = time.perf_counter_ns()
            for _ in range(iters_gpu):
                _step_fsm_24d_io()
            torch.cuda.synchronize()
            fsm_ms = (time.perf_counter_ns() - t0) / 1e6 / iters_gpu

        gpu_bench = {
            "skipped": False,
            "device": torch.cuda.get_device_name(0),
            "batch_size": batch_size_gpu,
            "iters": iters_gpu,
            "one_time_cal_24d_io_n16_ms": round(cal_gpu_ms, 4),
            "native_block_ms_per_batch": round(nat_ms, 4),
            "fsm_24d_io_ms_per_batch": round(fsm_ms, 4),
            "single_step_speedup_vs_native": round(nat_ms / fsm_ms, 3),
            "break_even_batches_of_4096": math.ceil(cal_gpu_ms / max(1e-9, nat_ms - fsm_ms)) if nat_ms > fsm_ms else None,
        }

    return {
        "schema": "BPD-CYBORG-03/e2e-cost-benchmark/v1",
        "cpu_one_time_calibration": cal_times_cpu,
        "cpu_deploy_exact_integer": cpu_deploy,
        "cpu_amortized_e2e_including_calibration": amortized_cpu,
        "gpu_batched_benchmark": gpu_bench,
    }


def summarize_cohort(records: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Summarize root-level metrics, failure-rescue counts, paired contrasts, and Holm p-values."""
    records = sorted(records, key=lambda r: r["seed"])
    n = len(records)

    def _contrast(a: list[float], b: list[float]) -> dict[str, Any]:
        diffs = [x - y for x, y in zip(a, b, strict=True)]
        return {
            "bootstrap": cyb1_analyze.bootstrap_ci(diffs),
            "sign_test": cyb1_analyze.exact_sign_test(diffs),
            "mean_a": sum(a) / len(a),
            "mean_b": sum(b) / len(b),
        }

    def _sum_visit(v_key: str) -> dict[str, Any]:
        sample = records[0][v_key]
        arm_names = [
            k for k in sample.keys()
            if k not in ("fsm_cal_permuted_proto", "matched_dose_shams", "matched_random_write", "all_sham_doses_exactly_matched")
        ]
        arms = {}
        for an in arm_names:
            rev32 = [r[v_key][an]["rev_sim_rate"] for r in records]
            rev16 = [r[v_key][an]["rev_sim_lvmi02_16_rate"] for r in records]
            rst32 = [r[v_key][an]["rst_sim_rate"] for r in records]
            rst_c2w = [r[v_key][an]["reset_clean_to_wrong_rate"] for r in records]
            sim_loss = [r[v_key][an]["clean_to_wrong_sim_loss_rate"] for r in records]
            same_c2w = [r[v_key][an]["same_state_alt_history_clean_to_wrong_rate"] for r in records]
            dl2 = [r[v_key][an]["mean_delta_l2"] for r in records]
            arms[an] = {
                "rev_sim": cyb1_analyze.bootstrap_ci(rev32),
                "rev_sim_16p_mean": sum(rev16) / n,
                "rst_sim": cyb1_analyze.bootstrap_ci(rst32),
                "reset_clean_to_wrong_mean": sum(rst_c2w) / n,
                "clean_to_wrong_sim_loss_mean": sum(sim_loss) / n,
                "same_state_alt_c2w_mean": sum(same_c2w) / n,
                "mean_delta_l2": sum(dl2) / n,
                "n_roots_exact_100pct": sum(1 for x in rev32 if x >= 1.0 - 1e-12),
                "n_roots_ge_90pct": sum(1 for x in rev32 if x >= 0.90 - 1e-12),
                "n_roots_exact_0pct": sum(1 for x in rev32 if x <= 1e-12),
            }

        max_perm = [max(p["rev_sim_rate"] for p in r[v_key]["fsm_cal_permuted_proto"]) for r in records]
        max_sham = [max(s["rev_sim_rate"] for s in r[v_key]["matched_dose_shams"]) for r in records]
        rand_w = [r[v_key]["matched_random_write"]["rev_sim_rate"] for r in records]
        max_wrong = [
            max(
                r[v_key]["fsm_wrong_rules_swap_ops_cal_n16"]["rev_sim_rate"],
                r[v_key]["fsm_wrong_rules_row_shift_cal_n16"]["rev_sim_rate"],
            )
            for r in records
        ]
        all_exact = all(r[v_key]["all_sham_doses_exactly_matched"] for r in records)

        cal16 = [r[v_key]["fsm_cal_24d_io_n16"]["rev_sim_rate"] for r in records]
        cal8 = [r[v_key]["fsm_cal_24d_io_n8"]["rev_sim_rate"] for r in records]
        cal32 = [r[v_key]["fsm_cal_24d_io_n32"]["rev_sim_rate"] for r in records]
        shared = [r[v_key]["fsm_shared_proto"]["rev_sim_rate"] for r in records]
        cyb02 = [r[v_key]["fsm_cyborg02_v2_cal_n16"]["rev_sim_rate"] for r in records]
        intact = [r[v_key]["intact"]["rev_sim_rate"] for r in records]

        below90_seeds = [r["seed"] for r, s in zip(records, shared) if s < 0.90 - 1e-12]
        rescued_90 = [r["seed"] for r, s, c in zip(records, shared, cal16) if s < 0.90 - 1e-12 and c >= 0.90 - 1e-12]
        rescued_100 = [r["seed"] for r, s, c in zip(records, shared, cal16) if s < 0.90 - 1e-12 and c >= 1.0 - 1e-12]
        zero_seeds = [r["seed"] for r, s in zip(records, shared) if s <= 1e-12]
        zero_rescued_90 = [r["seed"] for r, s, c in zip(records, shared, cal16) if s <= 1e-12 and c >= 0.90 - 1e-12]
        zero_rescued_100 = [r["seed"] for r, s, c in zip(records, shared, cal16) if s <= 1e-12 and c >= 1.0 - 1e-12]
        degraded = [r["seed"] for r, s, c in zip(records, shared, cal16) if c < s - 1e-12]

        contrasts = {
            "cal_24d_io_n16_minus_shared": _contrast(cal16, shared),
            "cal_24d_io_n16_minus_cyborg02": _contrast(cal16, cyb02),
            "cal_24d_io_n16_minus_intact": _contrast(cal16, intact),
            "cal_24d_io_n16_minus_max_wrong_rules": _contrast(cal16, max_wrong),
            "cal_24d_io_n16_minus_max_permuted_proto": _contrast(cal16, max_perm),
            "cal_24d_io_n16_minus_max_matched_sham": _contrast(cal16, max_sham),
            "cal_24d_io_n8_minus_shared": _contrast(cal8, shared),
            "cal_24d_io_n32_minus_shared": _contrast(cal32, shared),
        }

        return {
            "arms": arms,
            "controls": {
                "all_sham_doses_exactly_matched": all_exact,
                "max_wrong_rules_cal_rev_sim": cyb1_analyze.bootstrap_ci(max_wrong),
                "max_permuted_proto_rev_sim": cyb1_analyze.bootstrap_ci(max_perm),
                "max_matched_sham_rev_sim": cyb1_analyze.bootstrap_ci(max_sham),
                "matched_random_write_rev_sim": cyb1_analyze.bootstrap_ci(rand_w),
            },
            "failure_rescue": {
                "n_shared_below_90pct": len(below90_seeds),
                "n_rescued_to_ge_90pct": len(rescued_90),
                "n_rescued_to_100pct": len(rescued_100),
                "rescue_rate_ge_90pct": (len(rescued_90) / len(below90_seeds)) if below90_seeds else 1.0,
                "n_shared_exact_zero": len(zero_seeds),
                "n_zero_rescued_to_ge_90pct": len(zero_rescued_90),
                "n_zero_rescued_to_100pct": len(zero_rescued_100),
                "n_degraded_cal_lt_shared": len(degraded),
                "shared_exact_zero_seeds": zero_seeds,
                "degraded_seeds": degraded,
            },
            "paired_contrasts": contrasts,
        }

    v2 = _sum_visit("visit2_full_24d")
    v3 = _sum_visit("visit3_direct_full_24d")

    cf_sum = {}
    for k in records[0]["counterfactual_override"].keys():
        cf_sum[k] = {
            "opp_rev_sim": cyb1_analyze.bootstrap_ci([r["counterfactual_override"][k]["opp_rev_sim_rate"] for r in records]),
            "opp_rst_sim": cyb1_analyze.bootstrap_ci([r["counterfactual_override"][k]["opp_rst_sim_rate"] for r in records]),
            "same_state_c2w_mean": sum(r["counterfactual_override"][k]["same_state_c2w_rate"] for r in records) / n,
            "max_sham_rev_sim": cyb1_analyze.bootstrap_ci([r["counterfactual_override"][k]["max_sham_rev_sim_rate"] for r in records]),
            "all_sham_doses_exactly_matched": all(r["counterfactual_override"][k]["all_sham_doses_exactly_matched"] for r in records),
        }

    diag_sum = {
        "mean_v2_input_encode_acc": sum(r["diagnostics"]["v2_input_encode_acc"] for r in records) / n,
        "mean_v3_input_encode_acc_2d_frozen": sum(r["diagnostics"]["v3_input_encode_acc_2d_frozen"] for r in records) / n,
        "mean_v3_input_encode_acc_24d_cal_n16": sum(r["diagnostics"]["v3_input_encode_acc_24d_cal_n16"] for r in records) / n,
        "n_roots_v3_24d_input_100pct": sum(1 for r in records if r["diagnostics"]["v3_input_encode_acc_24d_cal_n16"] >= 1.0 - 1e-12),
        "n_roots_head_4_of_4_shared": sum(1 for r in records if r["diagnostics"]["shared_proto"]["head_exact_classes"] == 4),
        "n_roots_head_4_of_4_cal_p_v2": sum(1 for r in records if r["diagnostics"]["cal_p_v2_n16"]["head_exact_classes"] == 4),
        "n_roots_head_4_of_4_cal_p_v3": sum(1 for r in records if r["diagnostics"]["cal_p_v3_n16"]["head_exact_classes"] == 4),
        "n_roots_v3_id_4_of_4_shared": sum(1 for r in records if r["diagnostics"]["shared_proto"]["v3_id_exact_classes"] == 4),
        "n_roots_v3_id_4_of_4_cal_p_v2": sum(1 for r in records if r["diagnostics"]["cal_p_v2_n16"]["v3_id_exact_classes"] == 4),
    }

    primary_p_raw = {
        "P1_v2_cal_24d_io_gt_shared": v2["paired_contrasts"]["cal_24d_io_n16_minus_shared"]["sign_test"]["p_one_sided"],
        "P2_v3_cal_24d_io_gt_shared": v3["paired_contrasts"]["cal_24d_io_n16_minus_shared"]["sign_test"]["p_one_sided"],
        "P3_v3_cal_24d_io_gt_cyborg02": v3["paired_contrasts"]["cal_24d_io_n16_minus_cyborg02"]["sign_test"]["p_one_sided"],
        "P4_v2_cal_24d_io_gt_max_wrong_rules": v2["paired_contrasts"]["cal_24d_io_n16_minus_max_wrong_rules"]["sign_test"]["p_one_sided"],
        "P5_v3_cal_24d_io_gt_max_wrong_rules": v3["paired_contrasts"]["cal_24d_io_n16_minus_max_wrong_rules"]["sign_test"]["p_one_sided"],
        "P6_v3_cal_24d_io_gt_max_matched_sham": v3["paired_contrasts"]["cal_24d_io_n16_minus_max_matched_sham"]["sign_test"]["p_one_sided"],
    }
    primary_p_holm = cyb1_analyze.holm_adjust(primary_p_raw)

    return {
        "cohort_label": label,
        "n_roots": n,
        "empty_bucket_fallbacks_n16": sum(1 for r in records if r["calibration_meta"]["n16_empty_fallback"]),
        "diagnostics": diag_sum,
        "visit2_full_24d": v2,
        "visit3_direct_full_24d": v3,
        "counterfactual_override": cf_sum,
        "primary_family_p_one_sided_raw": primary_p_raw,
        "primary_family_p_one_sided_holm": primary_p_holm,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--reuse-fresh-models", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
    cyb1_bundle = io24.load_frozen_cyborg01_tied_bundle()
    frozen_fsm = programs.BoundedFSMProgram(cyb1_bundle["bounded_fsm"])
    wrong_swap_base = io24.make_wrong_rules_swap_ops_fsm(frozen_fsm)
    wrong_shift_base = io24.make_wrong_rules_row_shift_fsm(frozen_fsm)
    cluster_to_oracle = list(cyb1_bundle["diagnostic_only_oracle_alignment"]["cluster_to_oracle_state"])
    sham_perms = programs.generate_sham_permutations_24d()

    # [0/4] Separate exposed BPD-CYBORG-01 (#428) sanity verification [101..112]
    print("[0/4] Verifying BPD-CYBORG-01 (#428) exposed baseline [101..112] & testing 24D I/O (diagnostic only)...", flush=True)
    cyb1_dev_ref = json.loads((CYBORG01_DIR / "results" / "ANALYSIS.json").read_text(encoding="utf-8"))
    exposed_records = []
    for s in reg["controls"]["exposed_cyborg01_sanity_seeds"]:
        mp = LVMI02_DIR / "results" / "development" / "tied" / "v1_causal_iit" / f"seed_{s}" / "final" / "model.json"
        mdl = json.loads(mp.read_text(encoding="utf-8"))
        exposed_records.append(evaluate_one_tied_root(mdl, frozen_fsm, wrong_swap_base, wrong_shift_base, cluster_to_oracle, sham_perms, seed=s))
    exposed_sum = summarize_cohort(exposed_records, "exposed_cyborg01_seeds_101_112_diagnostic_only")
    assert abs(exposed_sum["visit2_full_24d"]["arms"]["fsm_shared_proto"]["rev_sim"]["mean"] - cyb1_dev_ref["main_v1_causal_iit"]["tied"]["visit2_full_24d"]["arms"]["bounded_fsm"]["rev_sim"]["mean"]) < 1e-12
    assert abs(exposed_sum["visit3_direct_full_24d"]["arms"]["fsm_shared_proto"]["rev_sim"]["mean"] - cyb1_dev_ref["main_v1_causal_iit"]["tied"]["visit3_direct_full_24d"]["arms"]["bounded_fsm"]["rev_sim"]["mean"]) < 1e-12
    io24.write_json_lf(out_dir / "exposed_cyborg01_diagnostic.json", {"summary": exposed_sum, "roots": exposed_records})
    print(
        f"      EXACT #428 REPRO PASSED: V2 shared={exposed_sum['visit2_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> 24d_io={exposed_sum['visit2_full_24d']['arms']['fsm_cal_24d_io_n16']['rev_sim']['mean']:.4f} | "
        f"V3 shared={exposed_sum['visit3_direct_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> 24d_io={exposed_sum['visit3_direct_full_24d']['arms']['fsm_cal_24d_io_n16']['rev_sim']['mean']:.4f} "
        f"(0%-zeros={exposed_sum['visit3_direct_full_24d']['arms']['fsm_cal_24d_io_n16']['n_roots_exact_0pct']}/12, both_v2_v3={exposed_sum['visit3_direct_full_24d']['arms']['fsm_both_v2_v3_n16']['rev_sim']['mean']:.4f})",
        flush=True,
    )

    # [1/4] Train (or reload) DISJOINT n=64 fresh independent tied 3-visit roots [401..464] on RTX 5080
    fresh_seeds: list[int] = list(reg["fresh_tied_roots"]["seeds"])
    models_dir = HERE / "results" / "fresh_tied_models"
    if args.reuse_fresh_models:
        fresh_models = [json.loads((models_dir / f"seed_{s}" / "model.json").read_text(encoding="utf-8")) for s in fresh_seeds]
        train_elapsed = 0.0
        print(f"[1/4] Reloaded {len(fresh_models)} saved fresh tied models ({fresh_seeds[0]}..{fresh_seeds[-1]}).", flush=True)
    else:
        t_tr = time.perf_counter()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for training 64 fresh tied roots")
        print(f"[1/4] Training {len(fresh_seeds)} DISJOINT fresh tied 3-visit roots {fresh_seeds[0]}..{fresh_seeds[-1]} on {torch.cuda.get_device_name(0)}...", flush=True)
        hp = reg["fresh_tied_roots"]["training_hparams"]
        fresh_models = io24.train_fresh_tied_roots_batched_gpu(
            fresh_seeds,
            steps=hp["steps"],
            learning_rate=hp["learning_rate"],
            scale=hp["scale"],
            aux_weight=hp["aux_weight"],
            iit_weight=hp["iit_weight"],
            clean_batch_size=hp["clean_batch_size"],
            v1_iit_batch_size=hp["v1_iit_batch_size"],
            gradient_clip_norm=hp["gradient_clip_norm"],
            reversible_sample_prob=hp["reversible_sample_prob"],
            device="cuda",
        )
        train_elapsed = round(time.perf_counter() - t_tr, 3)
        for s, m in zip(fresh_seeds, fresh_models):
            io24.write_json_lf(models_dir / f"seed_{s}" / "model.json", m)
        print(f"      Trained & verified 0-mismatch exact parity on all {len(fresh_models)} fresh tied roots in {train_elapsed:.2f}s.", flush=True)

    # [2/4] Evaluate all 64 disjoint fresh tied roots
    t_ev = time.perf_counter()
    print(f"[2/4] Evaluating all {len(fresh_models)} fresh tied roots (V2 + V3 + both V2+V3 + non-isomorphic controls + counterfactuals)...", flush=True)
    fresh_records = [
        evaluate_one_tied_root(mdl, frozen_fsm, wrong_swap_base, wrong_shift_base, cluster_to_oracle, sham_perms, seed=s)
        for s, mdl in zip(fresh_seeds, fresh_models)
    ]
    eval_elapsed = round(time.perf_counter() - t_ev, 3)
    fresh_sum = summarize_cohort(fresh_records, "fresh_tied_roots_401_464")
    print(
        f"      Evaluated {len(fresh_records)} fresh tied roots in {eval_elapsed:.2f}s | "
        f"intact={fresh_sum['visit2_full_24d']['arms']['intact']['rev_sim']['mean']:.4f} | "
        f"V2 shared={fresh_sum['visit2_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> 24d_io={fresh_sum['visit2_full_24d']['arms']['fsm_cal_24d_io_n16']['rev_sim']['mean']:.4f} | "
        f"V3 shared={fresh_sum['visit3_direct_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f}, cyb02={fresh_sum['visit3_direct_full_24d']['arms']['fsm_cyborg02_v2_cal_n16']['rev_sim']['mean']:.4f} -> 24d_io={fresh_sum['visit3_direct_full_24d']['arms']['fsm_cal_24d_io_n16']['rev_sim']['mean']:.4f} "
        f"(both_v2_v3={fresh_sum['visit3_direct_full_24d']['arms']['fsm_both_v2_v3_n16']['rev_sim']['mean']:.4f}, max_wrong_v2={fresh_sum['visit2_full_24d']['controls']['max_wrong_rules_cal_rev_sim']['mean']:.4f}, max_wrong_v3={fresh_sum['visit3_direct_full_24d']['controls']['max_wrong_rules_cal_rev_sim']['mean']:.4f})",
        flush=True,
    )

    # [3/4] E2E Cost Benchmark INCLUDING 48-block calibration AND 24D Visit-3 input encoder
    if args.skip_benchmark:
        e2e_cost = {"skipped": True}
    else:
        print("[3/4] Running E2E CPU exact-integer & RTX 5080 batched cost benchmark INCLUDING calibration and 24D encoder...", flush=True)
        e2e_cost = run_e2e_cost_benchmark(fresh_models, frozen_fsm)

    # [4/4] Evaluate frozen qualification gates R1-R5
    qg = reg["qualification_gates"]
    v2s = fresh_sum["visit2_full_24d"]
    v3s = fresh_sum["visit3_direct_full_24d"]
    cfs = fresh_sum["counterfactual_override"]
    holm = fresh_sum["primary_family_p_one_sided_holm"]

    r1_pass = (
        v2s["paired_contrasts"]["cal_24d_io_n16_minus_shared"]["bootstrap"]["mean"] >= qg["R1_min_v2_gain_over_shared"]
        and holm["P1_v2_cal_24d_io_gt_shared"] < qg["holm_alpha"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_shared"]["bootstrap"]["mean"] >= qg["R1_min_v3_gain_over_shared"]
        and holm["P2_v3_cal_24d_io_gt_shared"] < qg["holm_alpha"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_cyborg02"]["bootstrap"]["mean"] >= qg["R1_min_v3_gain_over_cyborg02"]
        and holm["P3_v3_cal_24d_io_gt_cyborg02"] < qg["holm_alpha"]
    )
    r2_pass = (
        v2s["arms"]["fsm_cal_24d_io_n16"]["rev_sim"]["mean"] >= qg["R2_min_rev_sim_v2_and_v3"]
        and v3s["arms"]["fsm_cal_24d_io_n16"]["rev_sim"]["mean"] >= qg["R2_min_rev_sim_v2_and_v3"]
        and v2s["arms"]["fsm_cal_24d_io_n16"]["rst_sim"]["mean"] >= qg["R2_min_rst_sim_v2_and_v3"]
        and v3s["arms"]["fsm_cal_24d_io_n16"]["rst_sim"]["mean"] >= qg["R2_min_rst_sim_v2_and_v3"]
        and v2s["arms"]["fsm_cal_24d_io_n16"]["reset_clean_to_wrong_mean"] <= qg["R2_max_rst_c2w_v2_and_v3"]
        and v3s["arms"]["fsm_cal_24d_io_n16"]["reset_clean_to_wrong_mean"] <= qg["R2_max_rst_c2w_v2_and_v3"]
        and cfs["v2_cal_24d_io_n16"]["opp_rev_sim"]["mean"] >= qg["R2_min_cf_opp_rev_sim_v2_and_v3"]
        and cfs["v3_cal_24d_io_n16"]["opp_rev_sim"]["mean"] >= qg["R2_min_cf_opp_rev_sim_v2_and_v3"]
        and cfs["v2_cal_24d_io_n16"]["same_state_c2w_mean"] <= qg["R2_max_cf_same_c2w_v2_and_v3"]
        and cfs["v3_cal_24d_io_n16"]["same_state_c2w_mean"] <= qg["R2_max_cf_same_c2w_v2_and_v3"]
    )
    r3_pass = (
        v3s["failure_rescue"]["rescue_rate_ge_90pct"] >= qg["R3_min_v3_failure_rescue_fraction"]
        and v3s["arms"]["fsm_cal_24d_io_n16"]["n_roots_exact_0pct"] <= qg["R3_max_v3_exact_zero_roots"]
    )
    r4_pass = (
        v2s["paired_contrasts"]["cal_24d_io_n16_minus_max_wrong_rules"]["bootstrap"]["mean"] >= qg["R4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_max_wrong_rules"]["bootstrap"]["mean"] >= qg["R4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v2s["paired_contrasts"]["cal_24d_io_n16_minus_max_permuted_proto"]["bootstrap"]["mean"] >= qg["R4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_max_permuted_proto"]["bootstrap"]["mean"] >= qg["R4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v2s["paired_contrasts"]["cal_24d_io_n16_minus_max_matched_sham"]["bootstrap"]["mean"] >= qg["R4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_max_matched_sham"]["bootstrap"]["mean"] >= qg["R4_min_margin_over_noniso_wrong_rules_and_shams"]
        and holm["P4_v2_cal_24d_io_gt_max_wrong_rules"] < qg["holm_alpha_controls"]
        and holm["P5_v3_cal_24d_io_gt_max_wrong_rules"] < qg["holm_alpha_controls"]
    )
    r5_pass = (
        not e2e_cost.get("skipped", False)
        and e2e_cost["cpu_amortized_e2e_including_calibration"]["v2_fsm_cal_24d_io_n16"]["horizons"]["1000"]["amortized_speedup_vs_intact"] >= qg["R5_min_amortized_speedup_at_1000_traj"]
        and e2e_cost["cpu_amortized_e2e_including_calibration"]["v3_fsm_cal_24d_io_n16"]["horizons"]["1000"]["amortized_speedup_vs_intact"] >= qg["R5_min_amortized_speedup_at_1000_traj"]
    )
    all_r = bool(r1_pass and r2_pass and r3_pass and r4_pass and r5_pass)

    gates = {
        "R1_beats_shared_and_cyborg02_both_visits": {"passed": bool(r1_pass)},
        "R2_full_preservation_reset_and_counterfactual": {"passed": bool(r2_pass)},
        "R3_rescues_v3_failures_and_eliminates_zeros": {
            "passed": bool(r3_pass),
            "rescue_rate_ge_90pct": v3s["failure_rescue"]["rescue_rate_ge_90pct"],
            "n_rescued_ge_90": v3s["failure_rescue"]["n_rescued_to_ge_90pct"],
            "n_shared_below_90": v3s["failure_rescue"]["n_shared_below_90pct"],
            "n_v3_exact_zero_cal_24d_io": v3s["arms"]["fsm_cal_24d_io_n16"]["n_roots_exact_0pct"],
            "n_shared_exact_zero": v3s["failure_rescue"]["n_shared_exact_zero"],
            "n_zero_rescued_to_ge_90": v3s["failure_rescue"]["n_zero_rescued_to_ge_90pct"],
        },
        "R4_nonisomorphic_algorithmic_necessity_and_shams": {"passed": bool(r4_pass)},
        "R5_amortized_e2e_speedup_incl_cal_and_24d_encoder": {"passed": bool(r5_pass)},
        "ALL_R1_TO_R5_CLEARED": all_r,
        "decision": "QUALIFIED_REUSABLE_ALGORITHM_WITH_MODEL_SPECIFIC_24D_IO_INTERFACE" if all_r else "NOT_QUALIFIED_SEE_FAILED_GATES",
    }

    fresh_eval_payload = {
        "schema": "BPD-CYBORG-03/fresh-evaluation/v1",
        "registration_sha256": _sha256_file(HERE / "REGISTRATION.json"),
        "frozen_cyborg01_fsm_sha256": cyb1_bundle["bounded_fsm"]["artifact_sha256"],
        "evidence_status": "fresh_development_evidence_only",
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "train_elapsed_seconds": train_elapsed,
        "eval_elapsed_seconds": eval_elapsed,
        "roots": fresh_records,
    }
    io24.write_json_lf(out_dir / "fresh_evaluation.json", fresh_eval_payload)

    analysis = {
        "schema": "BPD-CYBORG-03/analysis/v1",
        "registration_sha256": fresh_eval_payload["registration_sha256"],
        "frozen_cyborg01_fsm_sha256": cyb1_bundle["bounded_fsm"]["artifact_sha256"],
        "fresh_evaluation_sha256": _sha256_file(out_dir / "fresh_evaluation.json"),
        "exposed_diagnostic_sha256": _sha256_file(out_dir / "exposed_cyborg01_diagnostic.json"),
        "evidence_status": "fresh_development_evidence_only",
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "fresh_tied_cohort": fresh_sum,
        "exposed_cyborg01_diagnostic_summary": exposed_sum,
        "e2e_cost_benchmark": e2e_cost,
        "gates": gates,
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 3),
    }
    io24.write_json_lf(out_dir / "ANALYSIS.json", analysis)
    print(f"[4/4] Done in {analysis['total_elapsed_seconds']:.2f}s. Gates:\n{json.dumps(gates, indent=2, sort_keys=True)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
