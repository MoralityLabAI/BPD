"""Exact-integer CPU runner for RAM-CYBORG-BLC-01.

Evaluates the frozen pre-readout protocol (PROTOCOL.md / REGISTRATION.json) across ALL 36
saved LVMI-02 development roots (seeds [101..112] x {tied/v1_causal_iit, untied/v1_causal_iit,
tied/task_only}; full ITT, 0 dropped, 0 new training, 0 sealed cohorts touched) under the
7-level off-prototype noise grid sigma in {0, 8, 16, 24, 32, 48, 64}, with 0% complement flow,
4x exact integer L2^2-matched derangement shams, non-isomorphic wrong-rule controls, gold-free
BLC-15 conditional invocation gate (tau_v2, tau_v3 frozen strictly on transport_fit [10..17]),
and an uncached exact-integer CPU cold-vs-amortized break-even benchmark.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
CYBORG01_DIR = REPO_ROOT / "research" / "bpd-cyborg-01"
CYBORG02_DIR = REPO_ROOT / "research" / "bpd-cyborg-02"
CYBORG03_DIR = REPO_ROOT / "research" / "bpd-cyborg-03"
for p in (str(HERE), str(LVMI02_DIR), str(CYBORG01_DIR), str(CYBORG02_DIR), str(CYBORG03_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import fit_gate_thresholds as fit_gate  # noqa: E402
import interface_24d as io24  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402

SCALE = lvmi_task.SCALE
PERSISTENT_DIM = lvmi_transport.PERSISTENT_DIM
DEV_SEEDS: tuple[int, ...] = tuple(range(101, 113))
DEV_REV_OPS = lvmi_task.DEV_REVERSIBLE_OPS
DEV_RST_OPS = lvmi_task.DEV_RESET_OPS
DEV_OPS = lvmi_task.DEV_OPS
PRIMARY_PREFIXES_32 = fit_gate.PRIMARY_PREFIXES_32
NOISE_SIGMAS: tuple[int, ...] = (0, 8, 16, 24, 32, 48, 64)

COHORTS: tuple[tuple[str, str, str], ...] = (
    ("tied_v1_causal_iit", "tied", "v1_causal_iit"),
    ("untied_v1_causal_iit", "untied", "v1_causal_iit"),
    ("tied_task_only", "tied", "task_only"),
)


def make_noise_vec24(seed: int, visit_idx: int, sigma: int, prefix_idx: int) -> list[int]:
    """Deterministic paired integer noise vector in Z^24 (identical across all arms)."""
    if sigma == 0:
        return [0] * PERSISTENT_DIM
    rng = random.Random(20261230 + seed * 10000 + visit_idx * 1000 + sigma * 10 + prefix_idx)
    return [fit_gate.round_half_away(rng.gauss(0.0, float(sigma))) for _ in range(PERSISTENT_DIM)]


def add_vec24_to_state(state: list[list[int]], noise24: list[int]) -> list[list[int]]:
    flat = lvmi_transport.flatten_persistent(state)
    return programs.unflatten_persistent([a + b for a, b in zip(flat, noise24, strict=True)])


def _load_frozen_artifacts_for_arch(arch: str) -> dict[str, Any]:
    art_path = CYBORG01_DIR / "results" / "fitted_artifacts" / f"{arch}_artifacts.json"
    raw = json.loads(art_path.read_text(encoding="utf-8"))
    return {
        "raw": raw,
        "artifact_file_sha256": hashlib.sha256(art_path.read_bytes()).hexdigest(),
        "bounded_fsm": programs.BoundedFSMProgram(raw["bounded_fsm"]),
        "tiny_mlp_h16": programs.IntegerMLPProgram(raw["tiny_mlp_h16_24d"]),
    }


def _score_arm_predictions(
    arm_preds: list[dict[str, int]],
    intact_preds: list[dict[str, int]],
    intact_rev_ok: list[bool],
    intact_rst_ok: list[bool],
    pre_radii: list[float],
    disp_l2s: list[float],
    disp_l2_sqs: list[int],
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n_pref = len(PRIMARY_PREFIXES_32)
    rev_ok_cnt = 0
    rst_ok_cnt = 0
    per_op_rev_hits = 0
    w2r = 0
    c2w = 0
    both_r = 0
    both_w = 0
    rst_c2w = 0
    rst_c2w_denom = 0

    for idx, p2 in enumerate(PRIMARY_PREFIXES_32):
        s2 = lvmi_task.v2_state_of(p2)
        r_ok = True
        rs_ok = True
        for op3 in DEV_REV_OPS:
            tgt = lvmi_task.apply_op(s2, op3)
            ok = arm_preds[idx][op3] == tgt
            if ok:
                per_op_rev_hits += 1
            else:
                r_ok = False
        for op3 in DEV_RST_OPS:
            tgt = lvmi_task.apply_op(s2, op3)
            ok = arm_preds[idx][op3] == tgt
            if not ok:
                rs_ok = False
            if intact_preds[idx][op3] == tgt:
                rst_c2w_denom += 1
                if not ok:
                    rst_c2w += 1
        if r_ok:
            rev_ok_cnt += 1
        if rs_ok:
            rst_ok_cnt += 1
        if intact_rev_ok[idx]:
            if r_ok:
                both_r += 1
            else:
                c2w += 1
        else:
            if r_ok:
                w2r += 1
            else:
                both_w += 1

    # BLC-15 Theorem 1 exact accounting invariant: arm - intact == (w2r - c2w) / n_pref
    intact_cnt = sum(int(x) for x in intact_rev_ok)
    if (rev_ok_cnt - intact_cnt) != (w2r - c2w):
        raise AssertionError("BLC-15 exact accounting identity violated")

    n_meas = len(disp_l2_sqs)
    out: dict[str, Any] = {
        "n_prefixes": n_pref,
        "rev_sim_correct": rev_ok_cnt,
        "rev_sim_rate": rev_ok_cnt / n_pref,
        "per_op_rev_accuracy": per_op_rev_hits / (n_pref * len(DEV_REV_OPS)),
        "rst_sim_correct": rst_ok_cnt,
        "rst_sim_rate": rst_ok_cnt / n_pref,
        "wrong_to_right_sim_count": w2r,
        "wrong_to_right_sim_rate": w2r / n_pref,
        "clean_to_wrong_sim_count": c2w,
        "clean_to_wrong_sim_rate": c2w / n_pref,
        "clean_to_wrong_given_intact_ok": (c2w / intact_cnt) if intact_cnt else 0.0,
        "both_right_sim_count": both_r,
        "both_wrong_sim_count": both_w,
        "reset_clean_to_wrong_rate": (rst_c2w / rst_c2w_denom) if rst_c2w_denom else 0.0,
        "mean_pre_state_radius": (sum(pre_radii) / n_meas) if n_meas else 0.0,
        "mean_delta_l2": (sum(disp_l2s) / n_meas) if n_meas else 0.0,
        "mean_delta_l2_sq": (sum(disp_l2_sqs) / n_meas) if n_meas else 0.0,
    }
    if extra:
        out.update(extra)
    return out


def _eval_v2_proto_table(mdl: dict[str, Any], protos_v2: list[list[int]]) -> list[dict[str, int]]:
    """Exact bit-identical pure-function table for the 4 discrete V2 output prototypes."""
    table: list[dict[str, int]] = []
    for q in range(4):
        h2 = programs.unflatten_persistent(protos_v2[q])
        table.append({op3: lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, h2, op3)) for op3 in DEV_OPS})
    return table


def _eval_v3_proto_table(mdl: dict[str, Any], protos_v3: list[list[int]]) -> list[int]:
    """Exact bit-identical pure-function table for the 4 discrete V3 output prototypes."""
    return [lvmi_model.argmax4(lvmi_model.head_logits(mdl, programs.unflatten_persistent(protos_v3[q]))) for q in range(4)]


def evaluate_one_root(task_args: tuple[str, str, str, int, float, float]) -> dict[str, Any]:
    cohort_id, arch, treatment, seed, tau_v2, tau_v3 = task_args
    mp = LVMI02_DIR / "results" / "development" / arch / treatment / f"seed_{seed}" / "final" / "model.json"
    raw_bytes = mp.read_bytes()
    mdl = json.loads(raw_bytes.decode("utf-8"))
    lvmi_model.validate_model(mdl)

    art = _load_frozen_artifacts_for_arch(arch)
    frozen_fsm: programs.BoundedFSMProgram = art["bounded_fsm"]
    mlp16: programs.IntegerMLPProgram = art["tiny_mlp_h16"]
    sham_perms = programs.generate_sham_permutations_24d()

    # Unlabeled per-root 24D I/O + gold-free manifold calibration (16 TRANSPORT_FIT_OPS prefixes only)
    cal_fsm, manifold = fit_gate.calibrate_unlabeled_manifold_and_io(mdl, frozen_fsm, io24.CAL_PREFIXES_16)
    p_v1 = manifold["prototypes_v1_24d_int"]
    p_v2 = cal_fsm.prototypes_v2_24d
    p_v3 = cal_fsm.prototypes_v3_24d

    # Non-isomorphic wrong-rule controls calibrated with IDENTICAL unlabeled N_cal=16 budget
    wrong_swap_base = io24.make_wrong_rules_swap_ops_fsm(frozen_fsm)
    wrong_shift_base = io24.make_wrong_rules_row_shift_fsm(frozen_fsm)
    wrong_swap_cal, _ = fit_gate.calibrate_unlabeled_manifold_and_io(mdl, wrong_swap_base, io24.CAL_PREFIXES_16)
    wrong_shift_cal, _ = fit_gate.calibrate_unlabeled_manifold_and_io(mdl, wrong_shift_base, io24.CAL_PREFIXES_16)

    # Precompute clean native Visit-1 and Visit-2 states for the 32 prefixes
    h1_clean = [lvmi_model.visit1_state(mdl, p2[:3]) for p2 in PRIMARY_PREFIXES_32]
    h2_clean = [lvmi_model.step_visit(mdl, h1_clean[i], PRIMARY_PREFIXES_32[i][3], 1) for i in range(32)]

    # Clean discrete Voronoi state indices for input-misclassification / false-consistency audit
    q1_clean_24d = [fit_gate.compute_v_exc(lvmi_transport.flatten_persistent(h), p_v1, manifold["cal_max_d1_v1"], manifold["sep_v1"])[2] for h in h1_clean]
    q2_clean_24d = [fit_gate.compute_v_exc(lvmi_transport.flatten_persistent(h), p_v2, manifold["cal_max_d1_v2"], manifold["sep_v2"])[2] for h in h2_clean]

    # Bit-exact pure-function prototype tables (0 approximation; mathematically identical to per-prefix eval)
    v2_pred_shared = _eval_v2_proto_table(mdl, frozen_fsm.prototypes_24d)
    v2_pred_cal = _eval_v2_proto_table(mdl, p_v2)
    v2_pred_swap = _eval_v2_proto_table(mdl, wrong_swap_cal.prototypes_v2_24d)
    v2_pred_shift = _eval_v2_proto_table(mdl, wrong_shift_cal.prototypes_v2_24d)

    v3_pred_shared = _eval_v3_proto_table(mdl, frozen_fsm.prototypes_24d)
    v3_pred_cal = _eval_v3_proto_table(mdl, p_v3)
    v3_pred_swap = _eval_v3_proto_table(mdl, wrong_swap_cal.prototypes_v3_24d)
    v3_pred_shift = _eval_v3_proto_table(mdl, wrong_shift_cal.prototypes_v3_24d)

    v2_by_sigma: dict[str, Any] = {}
    v3_by_sigma: dict[str, Any] = {}

    for sigma in NOISE_SIGMAS:
        # ======================== VISIT 2 (pre-state = H1 + noise) ========================
        intact_v2_preds: list[dict[str, int]] = []
        intact_v2_rev_ok: list[bool] = []
        intact_v2_rst_ok: list[bool] = []
        v2_pre_rads: list[float] = []
        v2_intact_dl2: list[float] = []
        v2_intact_dl2_sq: list[int] = []

        shared_v2_preds: list[dict[str, int]] = []
        shared_v2_dl2: list[float] = []
        shared_v2_dl2_sq: list[int] = []

        cal2d_v2_preds: list[dict[str, int]] = []
        cal2d_v2_dl2: list[float] = []
        cal2d_v2_dl2_sq: list[int] = []

        cal24_v2_preds: list[dict[str, int]] = []
        cal24_v2_dl2: list[float] = []
        cal24_v2_dl2_sq: list[int] = []
        v2_enc_agree = 0

        gated_v2_preds: list[dict[str, int]] = []
        gated_v2_dl2: list[float] = []
        gated_v2_dl2_sq: list[int] = []
        v2_v_exc_list: list[float] = []
        v2_v_raw_list: list[float] = []
        v2_invoked_flags: list[bool] = []

        mlp_v2_preds: list[dict[str, int]] = []
        mlp_v2_dl2: list[float] = []
        mlp_v2_dl2_sq: list[int] = []

        swap_v2_preds: list[dict[str, int]] = []
        swap_v2_dl2: list[float] = []
        swap_v2_dl2_sq: list[int] = []

        shift_v2_preds: list[dict[str, int]] = []
        shift_v2_dl2: list[float] = []
        shift_v2_dl2_sq: list[int] = []

        sham_v2_preds: list[list[dict[str, int]]] = [[] for _ in range(4)]
        sham_v2_dl2: list[list[float]] = [[] for _ in range(4)]
        sham_v2_dl2_sq: list[list[int]] = [[] for _ in range(4)]
        v2_exact_sham_match = True

        for idx, p2 in enumerate(PRIMARY_PREFIXES_32):
            s2 = lvmi_task.v2_state_of(p2)
            op2 = p2[3]
            op2_idx = lvmi_task.OP_INDEX[op2]
            op2_a4 = lvmi_task.embed_op(op2, SCALE)[3:7]

            noise24 = make_noise_vec24(seed, 1, sigma, idx)
            h1_n = add_vec24_to_state(h1_clean[idx], noise24)
            f1_n = lvmi_transport.flatten_persistent(h1_n)
            rad = math.sqrt(lvmi_model.persistent_state_radius_sq(h1_n))
            v2_pre_rads.append(rad)

            # Intact noisy
            h2_int = lvmi_model.step_visit(mdl, h1_n, op2, 1)
            d_int = [a - b for a, b in zip(lvmi_transport.flatten_persistent(h2_int), f1_n, strict=True)]
            d_int_sq = lvmi_transport.l2_sq(d_int)
            v2_intact_dl2_sq.append(d_int_sq)
            v2_intact_dl2.append(math.sqrt(d_int_sq))
            p_int = {op3: lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, h2_int, op3)) for op3 in DEV_OPS}
            intact_v2_preds.append(p_int)
            intact_v2_rev_ok.append(all(p_int[op3] == lvmi_task.apply_op(s2, op3) for op3 in DEV_REV_OPS))
            intact_v2_rst_ok.append(all(p_int[op3] == lvmi_task.apply_op(s2, op3) for op3 in DEV_RST_OPS))

            # Shared FSM (#428)
            x2_n = [h1_n[3][0], h1_n[3][1]]
            q2_sh = frozen_fsm.next_state(x2_n, op2_a4)
            _, d_sh = programs.write_full_bundle_24d(h1_n, frozen_fsm.prototypes_24d[q2_sh])
            d_sh_sq = lvmi_transport.l2_sq(d_sh)
            shared_v2_dl2_sq.append(d_sh_sq)
            shared_v2_dl2.append(math.sqrt(d_sh_sq))
            shared_v2_preds.append(v2_pred_shared[q2_sh])

            # Calibrated 24D I/O with 2D V1 encoder (#431 exact)
            q2_c2d = cal_fsm.next_state_v2(x2_n, op2_idx)
            _, d_c2d = programs.write_full_bundle_24d(h1_n, p_v2[q2_c2d])
            d_c2d_sq = lvmi_transport.l2_sq(d_c2d)
            cal2d_v2_dl2_sq.append(d_c2d_sq)
            cal2d_v2_dl2.append(math.sqrt(d_c2d_sq))
            cal2d_v2_preds.append(v2_pred_cal[q2_c2d])

            # Calibrated 24D I/O with 24D V1 Voronoi encoder + gold-free V_exc
            ve2, vr2, q1_24 = fit_gate.compute_v_exc(f1_n, p_v1, manifold["cal_max_d1_v1"], manifold["sep_v1"])
            v2_v_exc_list.append(ve2)
            v2_v_raw_list.append(vr2)
            if q1_24 == q1_clean_24d[idx]:
                v2_enc_agree += 1
            q2_c24 = cal_fsm.transition_table[q1_24][op2_idx]
            _, d_c24 = programs.write_full_bundle_24d(h1_n, p_v2[q2_c24])
            d_c24_sq = lvmi_transport.l2_sq(d_c24)
            cal24_v2_dl2_sq.append(d_c24_sq)
            cal24_v2_dl2.append(math.sqrt(d_c24_sq))
            cal24_v2_preds.append(v2_pred_cal[q2_c24])

            # Gold-free BLC-15 conditional gate (v_exc >= tau_v2)
            inv = ve2 >= tau_v2
            v2_invoked_flags.append(inv)
            if inv:
                gated_v2_preds.append(v2_pred_cal[q2_c24])
                gated_v2_dl2.append(math.sqrt(d_c24_sq))
                gated_v2_dl2_sq.append(d_c24_sq)
            else:
                gated_v2_preds.append(p_int)
                gated_v2_dl2.append(math.sqrt(d_int_sq))
                gated_v2_dl2_sq.append(d_int_sq)

            # Continuous learned tiny_mlp_h16 (#428)
            mlp_out = mlp16.predict_int(x2_n, op2_a4)
            h2_mlp, d_mlp = programs.write_full_bundle_24d(h1_n, mlp_out)
            d_mlp_sq = lvmi_transport.l2_sq(d_mlp)
            mlp_v2_dl2_sq.append(d_mlp_sq)
            mlp_v2_dl2.append(math.sqrt(d_mlp_sq))
            mlp_v2_preds.append({op3: lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, h2_mlp, op3)) for op3 in DEV_OPS})

            # Non-isomorphic wrong rules with identical 24D Voronoi calibration
            q2_sw = wrong_swap_cal.transition_table[q1_24][op2_idx]
            _, d_sw = programs.write_full_bundle_24d(h1_n, wrong_swap_cal.prototypes_v2_24d[q2_sw])
            d_sw_sq = lvmi_transport.l2_sq(d_sw)
            swap_v2_dl2_sq.append(d_sw_sq)
            swap_v2_dl2.append(math.sqrt(d_sw_sq))
            swap_v2_preds.append(v2_pred_swap[q2_sw])

            q2_shf = wrong_shift_cal.transition_table[q1_24][op2_idx]
            _, d_shf = programs.write_full_bundle_24d(h1_n, wrong_shift_cal.prototypes_v2_24d[q2_shf])
            d_shf_sq = lvmi_transport.l2_sq(d_shf)
            shift_v2_dl2_sq.append(d_shf_sq)
            shift_v2_dl2.append(math.sqrt(d_shf_sq))
            shift_v2_preds.append(v2_pred_shift[q2_shf])

            # 4x exact integer L2^2-matched coordinate derangement shams of cal24 displacement d_c24
            for s_idx, perm in enumerate(sham_perms):
                h2_sham, d_sham = programs.apply_derangement_sham_24d(h1_n, d_c24, perm)
                d_sham_sq = lvmi_transport.l2_sq(d_sham)
                if d_sham_sq != d_c24_sq:
                    v2_exact_sham_match = False
                sham_v2_dl2_sq[s_idx].append(d_sham_sq)
                sham_v2_dl2[s_idx].append(math.sqrt(d_sham_sq))
                sham_v2_preds[s_idx].append({op3: lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, h2_sham, op3)) for op3 in DEV_OPS})

        cal24_v2_score = _score_arm_predictions(
            cal24_v2_preds, intact_v2_preds, intact_v2_rev_ok, intact_v2_rst_ok,
            v2_pre_rads, cal24_v2_dl2, cal24_v2_dl2_sq,
            extra={
                "encoder_clean_state_agreement_rate": v2_enc_agree / 32.0,
            },
        )
        cal24_v2_score["geometric_false_consistency_rate"] = 1.0 - cal24_v2_score["rev_sim_rate"]

        tp_rep_v2 = sum(
            1 for i in range(32)
            if v2_invoked_flags[i] and (not intact_v2_rev_ok[i]) and all(
                cal24_v2_preds[i][op3] == lvmi_task.apply_op(lvmi_task.v2_state_of(PRIMARY_PREFIXES_32[i]), op3)
                for op3 in DEV_REV_OPS
            )
        )
        fa_clean_v2 = sum(1 for i in range(32) if v2_invoked_flags[i] and intact_v2_rev_ok[i])

        v2_by_sigma[str(sigma)] = {
            "sigma": sigma,
            "all_sham_doses_exactly_matched": v2_exact_sham_match,
            "intact_noisy": _score_arm_predictions(
                intact_v2_preds, intact_v2_preds, intact_v2_rev_ok, intact_v2_rst_ok,
                v2_pre_rads, v2_intact_dl2, v2_intact_dl2_sq,
            ),
            "cyborg_shared_fsm": _score_arm_predictions(
                shared_v2_preds, intact_v2_preds, intact_v2_rev_ok, intact_v2_rst_ok,
                v2_pre_rads, shared_v2_dl2, shared_v2_dl2_sq,
            ),
            "cyborg_cal_24d_io_2d_enc": _score_arm_predictions(
                cal2d_v2_preds, intact_v2_preds, intact_v2_rev_ok, intact_v2_rst_ok,
                v2_pre_rads, cal2d_v2_dl2, cal2d_v2_dl2_sq,
            ),
            "cyborg_cal_24d_io": cal24_v2_score,
            "vc_gated_cyborg": _score_arm_predictions(
                gated_v2_preds, intact_v2_preds, intact_v2_rev_ok, intact_v2_rst_ok,
                v2_pre_rads, gated_v2_dl2, gated_v2_dl2_sq,
                extra={
                    "invocation_count": sum(int(x) for x in v2_invoked_flags),
                    "invocation_rate": sum(int(x) for x in v2_invoked_flags) / 32.0,
                    "v_exc_mean": sum(v2_v_exc_list) / 32.0,
                    "v_exc_max": max(v2_v_exc_list),
                    "v_raw_mean": sum(v2_v_raw_list) / 32.0,
                    "true_positive_repair_invocations": tp_rep_v2,
                    "false_alarm_clean_invocations": fa_clean_v2,
                },
            ),
            "tiny_mlp_h16": _score_arm_predictions(
                mlp_v2_preds, intact_v2_preds, intact_v2_rev_ok, intact_v2_rst_ok,
                v2_pre_rads, mlp_v2_dl2, mlp_v2_dl2_sq,
            ),
            "wrong_rules_swap_ops_cal": _score_arm_predictions(
                swap_v2_preds, intact_v2_preds, intact_v2_rev_ok, intact_v2_rst_ok,
                v2_pre_rads, swap_v2_dl2, swap_v2_dl2_sq,
            ),
            "wrong_rules_row_shift_cal": _score_arm_predictions(
                shift_v2_preds, intact_v2_preds, intact_v2_rev_ok, intact_v2_rst_ok,
                v2_pre_rads, shift_v2_dl2, shift_v2_dl2_sq,
            ),
            "matched_dose_shams": [
                _score_arm_predictions(
                    sham_v2_preds[s_idx], intact_v2_preds, intact_v2_rev_ok, intact_v2_rst_ok,
                    v2_pre_rads, sham_v2_dl2[s_idx], sham_v2_dl2_sq[s_idx],
                )
                for s_idx in range(4)
            ],
        }

        # ======================== VISIT 3 (pre-state = H2 + noise) ========================
        intact_v3_preds: list[dict[str, int]] = []
        intact_v3_rev_ok: list[bool] = []
        intact_v3_rst_ok: list[bool] = []
        v3_pre_rads: list[float] = []
        v3_intact_dl2: list[float] = []
        v3_intact_dl2_sq: list[int] = []

        shared_v3_preds: list[dict[str, int]] = []
        shared_v3_dl2: list[float] = []
        shared_v3_dl2_sq: list[int] = []

        cal24_v3_preds: list[dict[str, int]] = []
        cal24_v3_dl2: list[float] = []
        cal24_v3_dl2_sq: list[int] = []
        v3_enc_agree = 0

        gated_v3_preds: list[dict[str, int]] = []
        gated_v3_dl2: list[float] = []
        gated_v3_dl2_sq: list[int] = []
        v3_v_exc_list: list[float] = []
        v3_v_raw_list: list[float] = []
        v3_invoked_flags: list[bool] = []

        mlp_v3_preds: list[dict[str, int]] = []
        mlp_v3_dl2: list[float] = []
        mlp_v3_dl2_sq: list[int] = []

        swap_v3_preds: list[dict[str, int]] = []
        swap_v3_dl2: list[float] = []
        swap_v3_dl2_sq: list[int] = []

        shift_v3_preds: list[dict[str, int]] = []
        shift_v3_dl2: list[float] = []
        shift_v3_dl2_sq: list[int] = []

        sham_v3_preds: list[list[dict[str, int]]] = [[] for _ in range(4)]
        sham_v3_dl2: list[list[float]] = [[] for _ in range(4)]
        sham_v3_dl2_sq: list[list[int]] = [[] for _ in range(4)]
        v3_exact_sham_match = True

        for idx, p2 in enumerate(PRIMARY_PREFIXES_32):
            s2 = lvmi_task.v2_state_of(p2)
            noise24 = make_noise_vec24(seed, 2, sigma, idx)
            h2_n = add_vec24_to_state(h2_clean[idx], noise24)
            f2_n = lvmi_transport.flatten_persistent(h2_n)
            x2_n = [h2_n[3][0], h2_n[3][1]]
            rad = math.sqrt(lvmi_model.persistent_state_radius_sq(h2_n))

            ve3, vr3, q2_24 = fit_gate.compute_v_exc(f2_n, p_v2, manifold["cal_max_d1_v2"], manifold["sep_v2"])
            v3_v_exc_list.append(ve3)
            v3_v_raw_list.append(vr3)
            if q2_24 == q2_clean_24d[idx]:
                v3_enc_agree += 1
            inv = ve3 >= tau_v3
            v3_invoked_flags.append(inv)

            p_int: dict[str, int] = {}
            p_sh: dict[str, int] = {}
            p_c24: dict[str, int] = {}
            p_gt: dict[str, int] = {}
            p_ml: dict[str, int] = {}
            p_sw: dict[str, int] = {}
            p_sf: dict[str, int] = {}
            p_shm: list[dict[str, int]] = [{} for _ in range(4)]

            for op3 in DEV_OPS:
                op3_idx = lvmi_task.OP_INDEX[op3]
                op3_a4 = lvmi_task.embed_op(op3, SCALE)[3:7]
                v3_pre_rads.append(rad)

                # Intact noisy Visit 3
                h3_int = lvmi_model.step_visit(mdl, h2_n, op3, 2)
                d_int = [a - b for a, b in zip(lvmi_transport.flatten_persistent(h3_int), f2_n, strict=True)]
                d_int_sq = lvmi_transport.l2_sq(d_int)
                v3_intact_dl2_sq.append(d_int_sq)
                v3_intact_dl2.append(math.sqrt(d_int_sq))
                p_int[op3] = lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3_int))

                # Shared FSM (#428)
                q3_sh = frozen_fsm.next_state(x2_n, op3_a4)
                _, d_sh = programs.write_full_bundle_24d(h2_n, frozen_fsm.prototypes_24d[q3_sh])
                d_sh_sq = lvmi_transport.l2_sq(d_sh)
                shared_v3_dl2_sq.append(d_sh_sq)
                shared_v3_dl2.append(math.sqrt(d_sh_sq))
                p_sh[op3] = v3_pred_shared[q3_sh]

                # Calibrated 24D I/O FSM (#431 exact)
                q3_c24 = cal_fsm.transition_table[q2_24][op3_idx]
                _, d_c24 = programs.write_full_bundle_24d(h2_n, p_v3[q3_c24])
                d_c24_sq = lvmi_transport.l2_sq(d_c24)
                cal24_v3_dl2_sq.append(d_c24_sq)
                cal24_v3_dl2.append(math.sqrt(d_c24_sq))
                p_c24[op3] = v3_pred_cal[q3_c24]

                # Gold-free BLC-15 gated FSM
                if inv:
                    p_gt[op3] = p_c24[op3]
                    gated_v3_dl2_sq.append(d_c24_sq)
                    gated_v3_dl2.append(math.sqrt(d_c24_sq))
                else:
                    p_gt[op3] = p_int[op3]
                    gated_v3_dl2_sq.append(d_int_sq)
                    gated_v3_dl2.append(math.sqrt(d_int_sq))

                # Continuous tiny_mlp_h16
                h3_mlp, d_mlp = programs.write_full_bundle_24d(h2_n, mlp16.predict_int(x2_n, op3_a4))
                d_mlp_sq = lvmi_transport.l2_sq(d_mlp)
                mlp_v3_dl2_sq.append(d_mlp_sq)
                mlp_v3_dl2.append(math.sqrt(d_mlp_sq))
                p_ml[op3] = lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3_mlp))

                # Non-isomorphic wrong rules with identical 24D calibration
                q3_sw = wrong_swap_cal.transition_table[q2_24][op3_idx]
                _, d_sw = programs.write_full_bundle_24d(h2_n, wrong_swap_cal.prototypes_v3_24d[q3_sw])
                d_sw_sq = lvmi_transport.l2_sq(d_sw)
                swap_v3_dl2_sq.append(d_sw_sq)
                swap_v3_dl2.append(math.sqrt(d_sw_sq))
                p_sw[op3] = v3_pred_swap[q3_sw]

                q3_sf = wrong_shift_cal.transition_table[q2_24][op3_idx]
                _, d_sf = programs.write_full_bundle_24d(h2_n, wrong_shift_cal.prototypes_v3_24d[q3_sf])
                d_sf_sq = lvmi_transport.l2_sq(d_sf)
                shift_v3_dl2_sq.append(d_sf_sq)
                shift_v3_dl2.append(math.sqrt(d_sf_sq))
                p_sf[op3] = v3_pred_shift[q3_sf]

                # 4x exact integer L2^2-matched coordinate derangement shams of cal24 displacement
                for s_idx, perm in enumerate(sham_perms):
                    h3_sham, d_sham = programs.apply_derangement_sham_24d(h2_n, d_c24, perm)
                    d_sham_sq = lvmi_transport.l2_sq(d_sham)
                    if d_sham_sq != d_c24_sq:
                        v3_exact_sham_match = False
                    sham_v3_dl2_sq[s_idx].append(d_sham_sq)
                    sham_v3_dl2[s_idx].append(math.sqrt(d_sham_sq))
                    p_shm[s_idx][op3] = lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3_sham))

            intact_v3_preds.append(p_int)
            intact_v3_rev_ok.append(all(p_int[op3] == lvmi_task.apply_op(s2, op3) for op3 in DEV_REV_OPS))
            intact_v3_rst_ok.append(all(p_int[op3] == lvmi_task.apply_op(s2, op3) for op3 in DEV_RST_OPS))
            shared_v3_preds.append(p_sh)
            cal24_v3_preds.append(p_c24)
            gated_v3_preds.append(p_gt)
            mlp_v3_preds.append(p_ml)
            swap_v3_preds.append(p_sw)
            shift_v3_preds.append(p_sf)
            for s_idx in range(4):
                sham_v3_preds[s_idx].append(p_shm[s_idx])

        cal24_v3_score = _score_arm_predictions(
            cal24_v3_preds, intact_v3_preds, intact_v3_rev_ok, intact_v3_rst_ok,
            v3_pre_rads, cal24_v3_dl2, cal24_v3_dl2_sq,
            extra={
                "encoder_clean_state_agreement_rate": v3_enc_agree / 32.0,
            },
        )
        cal24_v3_score["geometric_false_consistency_rate"] = 1.0 - cal24_v3_score["rev_sim_rate"]

        tp_rep_v3 = sum(
            1 for i in range(32)
            if v3_invoked_flags[i] and (not intact_v3_rev_ok[i]) and all(
                cal24_v3_preds[i][op3] == lvmi_task.apply_op(lvmi_task.v2_state_of(PRIMARY_PREFIXES_32[i]), op3)
                for op3 in DEV_REV_OPS
            )
        )
        fa_clean_v3 = sum(1 for i in range(32) if v3_invoked_flags[i] and intact_v3_rev_ok[i])

        v3_by_sigma[str(sigma)] = {
            "sigma": sigma,
            "all_sham_doses_exactly_matched": v3_exact_sham_match,
            "intact_noisy": _score_arm_predictions(
                intact_v3_preds, intact_v3_preds, intact_v3_rev_ok, intact_v3_rst_ok,
                v3_pre_rads, v3_intact_dl2, v3_intact_dl2_sq,
            ),
            "cyborg_shared_fsm": _score_arm_predictions(
                shared_v3_preds, intact_v3_preds, intact_v3_rev_ok, intact_v3_rst_ok,
                v3_pre_rads, shared_v3_dl2, shared_v3_dl2_sq,
            ),
            "cyborg_cal_24d_io": cal24_v3_score,
            "vc_gated_cyborg": _score_arm_predictions(
                gated_v3_preds, intact_v3_preds, intact_v3_rev_ok, intact_v3_rst_ok,
                v3_pre_rads, gated_v3_dl2, gated_v3_dl2_sq,
                extra={
                    "invocation_count": sum(int(x) for x in v3_invoked_flags),
                    "invocation_rate": sum(int(x) for x in v3_invoked_flags) / 32.0,
                    "v_exc_mean": sum(v3_v_exc_list) / 32.0,
                    "v_exc_max": max(v3_v_exc_list),
                    "v_raw_mean": sum(v3_v_raw_list) / 32.0,
                    "true_positive_repair_invocations": tp_rep_v3,
                    "false_alarm_clean_invocations": fa_clean_v3,
                },
            ),
            "tiny_mlp_h16": _score_arm_predictions(
                mlp_v3_preds, intact_v3_preds, intact_v3_rev_ok, intact_v3_rst_ok,
                v3_pre_rads, mlp_v3_dl2, mlp_v3_dl2_sq,
            ),
            "wrong_rules_swap_ops_cal": _score_arm_predictions(
                swap_v3_preds, intact_v3_preds, intact_v3_rev_ok, intact_v3_rst_ok,
                v3_pre_rads, swap_v3_dl2, swap_v3_dl2_sq,
            ),
            "wrong_rules_row_shift_cal": _score_arm_predictions(
                shift_v3_preds, intact_v3_preds, intact_v3_rev_ok, intact_v3_rst_ok,
                v3_pre_rads, shift_v3_dl2, shift_v3_dl2_sq,
            ),
            "matched_dose_shams": [
                _score_arm_predictions(
                    sham_v3_preds[s_idx], intact_v3_preds, intact_v3_rev_ok, intact_v3_rst_ok,
                    v3_pre_rads, sham_v3_dl2[s_idx], sham_v3_dl2_sq[s_idx],
                )
                for s_idx in range(4)
            ],
        }

    return {
        "cohort": cohort_id,
        "architecture": arch,
        "treatment": treatment,
        "seed": seed,
        "model_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "frozen_artifact_file_sha256": art["artifact_file_sha256"],
        "calibration_summary": {
            "sep_v1": round(manifold["sep_v1"], 6),
            "sep_v2": round(manifold["sep_v2"], 6),
            "cal_max_d1_v1": round(manifold["cal_max_d1_v1"], 6),
            "cal_max_d1_v2": round(manifold["cal_max_d1_v2"], 6),
            "empty_buckets_v1": manifold["empty_buckets_v1"],
            "empty_buckets_v2": manifold["cal_meta"]["empty_buckets_v2"],
            "empty_buckets_v3": manifold["cal_meta"]["empty_buckets_v3"],
            "oracle_labels_used": False,
            "readout_head_queried": False,
        },
        "visit2_full_24d": v2_by_sigma,
        "visit3_full_24d": v3_by_sigma,
    }


def run_cpu_breakeven_benchmark(tau_v2: float, tau_v3: float, n_repeats: int = 80) -> dict[str, Any]:
    """Uncached exact-integer CPU E2E benchmark for BLC-15 Theorem 4 cold vs amortized accounting."""
    mp = LVMI02_DIR / "results" / "development" / "tied" / "v1_causal_iit" / "seed_101" / "final" / "model.json"
    mdl = json.loads(mp.read_text(encoding="utf-8"))
    art = _load_frozen_artifacts_for_arch("tied")
    frozen_fsm: programs.BoundedFSMProgram = art["bounded_fsm"]
    mlp16: programs.IntegerMLPProgram = art["tiny_mlp_h16"]

    # Measure one-time unlabeled calibration cost (48 native blocks = 16 prefixes x 3 visits + prototype/manifold stats)
    cal_reps = 10
    t0 = time.perf_counter_ns()
    cal_fsm = None
    manifold = None
    for _ in range(cal_reps):
        cal_fsm, manifold = fit_gate.calibrate_unlabeled_manifold_and_io(mdl, frozen_fsm, io24.CAL_PREFIXES_16)
    cal_us = (time.perf_counter_ns() - t0) / 1000.0 / cal_reps
    assert cal_fsm is not None and manifold is not None
    p_v1 = manifold["prototypes_v1_24d_int"]
    p_v2 = cal_fsm.prototypes_v2_24d
    p_v3 = cal_fsm.prototypes_v3_24d

    # Prepare uncached test cases (32 prefixes, op3 = "INC") at sigma=0 and sigma=32
    cases_v2_s0 = []
    cases_v2_s32 = []
    cases_v3_s0 = []
    cases_v3_s32 = []
    op3_bench = "INC"
    op3_idx = lvmi_task.OP_INDEX[op3_bench]
    op3_a4 = lvmi_task.embed_op(op3_bench, SCALE)[3:7]
    for idx, p2 in enumerate(PRIMARY_PREFIXES_32):
        h1 = lvmi_model.visit1_state(mdl, p2[:3])
        h2 = lvmi_model.step_visit(mdl, h1, p2[3], 1)
        op2 = p2[3]
        op2_idx = lvmi_task.OP_INDEX[op2]
        op2_a4 = lvmi_task.embed_op(op2, SCALE)[3:7]
        cases_v2_s0.append((h1, op2, op2_idx, op2_a4))
        cases_v2_s32.append((add_vec24_to_state(h1, make_noise_vec24(101, 1, 32, idx)), op2, op2_idx, op2_a4))
        cases_v3_s0.append((h2, op3_bench, op3_idx, op3_a4))
        cases_v3_s32.append((add_vec24_to_state(h2, make_noise_vec24(101, 2, 32, idx)), op3_bench, op3_idx, op3_a4))

    n_traj = n_repeats * 32

    def bench_v2_native() -> float:
        acc = 0
        t = time.perf_counter_ns()
        for _ in range(n_repeats):
            for h1, op2, _, _ in cases_v2_s32:
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                acc += lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, h2, op3_bench))
        return (time.perf_counter_ns() - t) / 1000.0 / n_traj + (0.0 * acc)

    def bench_v2_cal24() -> float:
        acc = 0
        t = time.perf_counter_ns()
        for _ in range(n_repeats):
            for h1, _, op2_idx, _ in cases_v2_s32:
                f1 = lvmi_transport.flatten_persistent(h1)
                best_q = 0
                best_d = fit_gate.dist24_sq(f1, p_v1[0])
                for q in range(1, 4):
                    d = fit_gate.dist24_sq(f1, p_v1[q])
                    if d < best_d:
                        best_d = d
                        best_q = q
                q2 = cal_fsm.transition_table[best_q][op2_idx]
                h2 = programs.unflatten_persistent(p_v2[q2])
                acc += lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, h2, op3_bench))
        return (time.perf_counter_ns() - t) / 1000.0 / n_traj + (0.0 * acc)

    def bench_v2_gated(cases) -> float:
        acc = 0
        t = time.perf_counter_ns()
        for _ in range(n_repeats):
            for h1, op2, op2_idx, _ in cases:
                f1 = lvmi_transport.flatten_persistent(h1)
                ve, _, q1 = fit_gate.compute_v_exc(f1, p_v1, manifold["cal_max_d1_v1"], manifold["sep_v1"])
                if ve >= tau_v2:
                    h2 = programs.unflatten_persistent(p_v2[cal_fsm.transition_table[q1][op2_idx]])
                else:
                    h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                acc += lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, h2, op3_bench))
        return (time.perf_counter_ns() - t) / 1000.0 / n_traj + (0.0 * acc)

    def bench_v2_mlp() -> float:
        acc = 0
        t = time.perf_counter_ns()
        for _ in range(n_repeats):
            for h1, _, _, op2_a4 in cases_v2_s32:
                h2 = programs.unflatten_persistent(mlp16.predict_int([h1[3][0], h1[3][1]], op2_a4))
                acc += lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, h2, op3_bench))
        return (time.perf_counter_ns() - t) / 1000.0 / n_traj + (0.0 * acc)

    def bench_v3_native() -> float:
        acc = 0
        t = time.perf_counter_ns()
        for _ in range(n_repeats):
            for h2, op3, _, _ in cases_v3_s32:
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
                acc += lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3))
        return (time.perf_counter_ns() - t) / 1000.0 / n_traj + (0.0 * acc)

    def bench_v3_cal24() -> float:
        acc = 0
        t = time.perf_counter_ns()
        for _ in range(n_repeats):
            for h2, _, o_idx, _ in cases_v3_s32:
                f2 = lvmi_transport.flatten_persistent(h2)
                h3 = programs.unflatten_persistent(cal_fsm.predict_v3_24d(f2, o_idx))
                acc += lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3))
        return (time.perf_counter_ns() - t) / 1000.0 / n_traj + (0.0 * acc)

    def bench_v3_gated(cases) -> float:
        acc = 0
        t = time.perf_counter_ns()
        for _ in range(n_repeats):
            for h2, op3, o_idx, _ in cases:
                f2 = lvmi_transport.flatten_persistent(h2)
                ve, _, q2 = fit_gate.compute_v_exc(f2, p_v2, manifold["cal_max_d1_v2"], manifold["sep_v2"])
                if ve >= tau_v3:
                    h3 = programs.unflatten_persistent(p_v3[cal_fsm.transition_table[q2][o_idx]])
                else:
                    h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
                acc += lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3))
        return (time.perf_counter_ns() - t) / 1000.0 / n_traj + (0.0 * acc)

    def bench_v3_mlp() -> float:
        acc = 0
        t = time.perf_counter_ns()
        for _ in range(n_repeats):
            for h2, _, _, o_a4 in cases_v3_s32:
                h3 = programs.unflatten_persistent(mlp16.predict_int([h2[3][0], h2[3][1]], o_a4))
                acc += lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3))
        return (time.perf_counter_ns() - t) / 1000.0 / n_traj + (0.0 * acc)

    # Warmup
    bench_v2_native()
    bench_v3_native()

    v2_nat = bench_v2_native()
    v2_cal = bench_v2_cal24()
    v2_g0 = bench_v2_gated(cases_v2_s0)
    v2_g32 = bench_v2_gated(cases_v2_s32)
    v2_mlp = bench_v2_mlp()

    v3_nat = bench_v3_native()
    v3_cal = bench_v3_cal24()
    v3_g0 = bench_v3_gated(cases_v3_s0)
    v3_g32 = bench_v3_gated(cases_v3_s32)
    v3_mlp = bench_v3_mlp()

    def horizon_table(t_nat: float, t_arm: float, one_time_us: float) -> dict[str, Any]:
        saving = t_nat - t_arm
        q_star = int(math.ceil(one_time_us / saving)) if saving > 0 else None
        horizons = {}
        for q in (1, 16, 32, 100, 1000, 10000):
            tot_nat = q * t_nat
            tot_arm = one_time_us + q * t_arm
            horizons[f"Q_{q}"] = {
                "native_us": round(tot_nat, 2),
                "arm_e2e_us": round(tot_arm, 2),
                "speedup": round(tot_nat / tot_arm, 4),
            }
        return {
            "per_traj_native_us": round(t_nat, 3),
            "per_traj_arm_us": round(t_arm, 3),
            "one_time_cal_us": round(one_time_us, 2),
            "steady_state_speedup": round(t_nat / t_arm, 4),
            "breakeven_Q_star": q_star,
            "horizons": horizons,
        }

    return {
        "schema": "RAM-CYBORG-BLC-01/cpu-breakeven-benchmark/v1",
        "bench_seed": 101,
        "n_trajectories_timed_per_arm": n_traj,
        "calibration_48_blocks_us": round(cal_us, 2),
        "visit2_e2e_with_v3_and_head": {
            "cyborg_cal_24d_io": horizon_table(v2_nat, v2_cal, cal_us),
            "vc_gated_sigma0_abstain": horizon_table(v2_nat, v2_g0, cal_us),
            "vc_gated_sigma32_invoke": horizon_table(v2_nat, v2_g32, cal_us),
            "tiny_mlp_h16_no_cal": horizon_table(v2_nat, v2_mlp, 0.0),
        },
        "visit3_e2e_with_head": {
            "cyborg_cal_24d_io": horizon_table(v3_nat, v3_cal, cal_us),
            "vc_gated_sigma0_abstain": horizon_table(v3_nat, v3_g0, cal_us),
            "vc_gated_sigma32_invoke": horizon_table(v3_nat, v3_g32, cal_us),
            "tiny_mlp_h16_no_cal": horizon_table(v3_nat, v3_mlp, 0.0),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "development_evaluation.json")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
    tau_v2 = float(reg["gold_free_gate_calibration"]["tau_v2"])
    tau_v3 = float(reg["gold_free_gate_calibration"]["tau_v3"])

    tasks = [
        (cohort_id, arch, treatment, seed, tau_v2, tau_v3)
        for cohort_id, arch, treatment in COHORTS
        for seed in DEV_SEEDS
    ]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            roots = list(ex.map(evaluate_one_root, tasks))
    else:
        roots = [evaluate_one_root(t) for t in tasks]

    roots.sort(key=lambda r: (r["cohort"], r["seed"]))
    bench = None if args.skip_benchmark else run_cpu_breakeven_benchmark(tau_v2, tau_v3)
    elapsed = round(time.perf_counter() - t0, 3)

    payload = {
        "schema": "RAM-CYBORG-BLC-01/development-evaluation/v1",
        "evidence_status": reg["evidence_status"],
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "registration_sha256": hashlib.sha256((HERE / "REGISTRATION.json").read_bytes()).hexdigest(),
        "tau_v2": tau_v2,
        "tau_v3": tau_v3,
        "noise_sigmas": list(NOISE_SIGMAS),
        "n_total_roots": len(roots),
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "device": "cpu_exact_integer",
            "gpu_vram_mib": 0,
            "workers": args.workers,
        },
        "elapsed_seconds": elapsed,
        "cpu_breakeven_benchmark": bench,
        "roots": roots,
    }
    io24.write_json_lf(args.out, payload)
    print(json.dumps({
        "out": args.out.name,
        "n_total_roots": len(roots),
        "elapsed_seconds": elapsed,
        "has_benchmark": bench is not None,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
