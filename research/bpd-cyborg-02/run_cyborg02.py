"""Run BPD-CYBORG-02: shared vs unlabeled per-root output-encoding calibration on 64 fresh tied roots.

Evaluates:
  0. Exposed BPD-CYBORG-01 (#428) sanity reproduction + failure-rescue diagnostic on seeds [101..112] (kept separate).
  1. GPU-batched training of n=64 fresh independent tied 3-visit roots [301..364] (with 0-mismatch exact parity).
  2. Full 24D replacement (0% complement leakage) at Visit 2 AND Visit 3 + counterfactual state overrides + hard controls.
  3. End-to-end latency & amortized break-even benchmark INCLUDING one-time calibration (CPU exact-int + CUDA batched).
  4. Root-level paired bootstrap CIs, exact sign tests, Holm-Bonferroni adjustment, and frozen gates Q1-Q5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
CYBORG01_DIR = REPO_ROOT / "research" / "bpd-cyborg-01"
for p in (str(HERE), str(LVMI02_DIR), str(CYBORG01_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import analyze_and_preflight as cyb1_analyze  # noqa: E402
import calibration  # noqa: E402
import evaluate_cyborg as cyb1_eval  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402

PRIMARY_PREFIXES_32 = cyb1_eval.PRIMARY_PREFIXES_32
DEV_OPS = lvmi_task.DEV_OPS
DEV_REV_OPS = lvmi_task.DEV_REVERSIBLE_OPS
DEV_RST_OPS = lvmi_task.DEV_RESET_OPS


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _diagnostic_encoding_audit(
    mdl: dict[str, Any],
    fsm: programs.BoundedFSMProgram,
    cluster_to_oracle: list[int],
    h1_bank: list[list[list[int]]],
    h2_bank: list[list[list[int]]],
) -> dict[str, Any]:
    """Diagnose head readability of the 4 prototypes, V3_ID readability, and input Voronoi accuracy."""
    head_ok = 0
    head_missed = []
    v3_id_ok = 0
    for q in range(4):
        s_true = cluster_to_oracle[q]
        st = programs.unflatten_persistent(fsm.prototypes_24d[q])
        p_head = lvmi_model.argmax4(lvmi_model.head_logits(mdl, st))
        if p_head == s_true:
            head_ok += 1
        else:
            head_missed.append({"q": q, "true_s": s_true, "head_pred": p_head})
        p_v3 = lvmi_model.argmax4(lvmi_model.resume_from_v2_to_logits(mdl, st, "ID"))
        if p_v3 == s_true:
            v3_id_ok += 1

    # Input Voronoi encoding accuracy at Visit 2 (h1[3][0:2]) and Visit 3 (h2[3][0:2])
    oracle_to_cluster = {s: q for q, s in enumerate(cluster_to_oracle)}
    v2_in_ok = 0
    v3_in_ok = 0
    for p_idx, p2 in enumerate(PRIMARY_PREFIXES_32):
        s1 = lvmi_task.apply_op(p2[0], p2[2])
        s2 = lvmi_task.v2_state_of(p2)
        if fsm.encode([h1_bank[p_idx][3][0], h1_bank[p_idx][3][1]]) == oracle_to_cluster[s1]:
            v2_in_ok += 1
        if fsm.encode([h2_bank[p_idx][3][0], h2_bank[p_idx][3][1]]) == oracle_to_cluster[s2]:
            v3_in_ok += 1

    return {
        "head_exact_classes": head_ok,
        "head_missed": head_missed,
        "v3_id_exact_classes": v3_id_ok,
        "v2_input_encode_acc": v2_in_ok / len(PRIMARY_PREFIXES_32),
        "v3_input_encode_acc": v3_in_ok / len(PRIMARY_PREFIXES_32),
    }


def evaluate_one_tied_root(
    mdl: dict[str, Any],
    frozen_fsm: programs.BoundedFSMProgram,
    wrong_rules_base: programs.BoundedFSMProgram,
    cluster_to_oracle: list[int],
    sham_perms: list[list[int]],
    *,
    seed: int,
) -> dict[str, Any]:
    """Evaluate all shared vs unlabeled-calibrated output-encoding arms on one tied root (full 24D replacement)."""
    scale = int(mdl["scale"])
    h1_bank = [lvmi_model.visit1_state(mdl, p2[:3]) for p2 in PRIMARY_PREFIXES_32]
    h2_nat_bank = [lvmi_model.step_visit(mdl, h1_bank[i], PRIMARY_PREFIXES_32[i][3], 1) for i in range(len(PRIMARY_PREFIXES_32))]
    h3_nat_by_op = [
        {op3: lvmi_model.step_visit(mdl, h2_nat_bank[i], op3, 2) for op3 in DEV_OPS}
        for i in range(len(PRIMARY_PREFIXES_32))
    ]
    clean_preds = {
        (i, op3): lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3_nat_by_op[i][op3]))
        for i in range(len(PRIMARY_PREFIXES_32))
        for op3 in DEV_OPS
    }

    # Unlabeled per-root output-encoding calibrations (ZERO labels, ZERO DEV_OPS, ZERO native head queries!)
    cal_v2_n8, meta_n8 = calibration.calibrate_output_prototypes_v2(mdl, frozen_fsm, calibration.CAL_PREFIXES_8)
    cal_v2_n16, meta_n16 = calibration.calibrate_output_prototypes_v2(mdl, frozen_fsm, calibration.CAL_PREFIXES_16)
    cal_v2_n32, meta_n32 = calibration.calibrate_output_prototypes_v2(mdl, frozen_fsm, calibration.CAL_PREFIXES_32)
    cal_v3_sep_n16, meta_v3_sep = calibration.calibrate_output_prototypes_v3_sep(mdl, frozen_fsm, calibration.CAL_PREFIXES_16, op3="REF0")

    # Hard algorithmic-necessity control: wrong rules + IDENTICAL unlabeled N_cal=16 calibration
    wrong_rules_cal_n16, meta_wrong_cal = calibration.calibrate_output_prototypes_v2(mdl, wrong_rules_base, calibration.CAL_PREFIXES_16)

    # Hard state-permutation controls: 4 derangements of calibrated prototypes
    permuted_fsms = calibration.make_permuted_proto_fsms(cal_v2_n16)

    def _run_visit_suite(visit_idx: int) -> dict[str, Any]:
        # Build replace_fn closures (100% full_bundle_24d bypass, 0 complement dims leaked!)
        def make_fsm_fn(fsm_obj: programs.BoundedFSMProgram):
            def fn(p_idx, pre, nat_post, op_name):
                x2, op4 = programs.extract_input_slice(pre, op_name, scale)
                out24 = fsm_obj.predict_24d(x2, op4)
                st, d24 = programs.write_full_bundle_24d(pre, out24)
                return st, d24, lvmi_transport.flatten_persistent(nat_post), out24
            return fn

        def intact_fn(p_idx, pre, nat_post, op_name):
            nat_f = lvmi_transport.flatten_persistent(nat_post)
            pre_f = lvmi_transport.flatten_persistent(pre)
            return nat_post, [a - b for a, b in zip(nat_f, pre_f)], nat_f, nat_f

        def zero_fn(p_idx, pre, nat_post, op_name):
            out24 = [0] * 24
            st, d24 = programs.write_full_bundle_24d(pre, out24)
            return st, d24, lvmi_transport.flatten_persistent(nat_post), out24

        def id_fn(p_idx, pre, nat_post, op_name):
            out24 = lvmi_transport.flatten_persistent(pre)
            st, d24 = programs.write_full_bundle_24d(pre, out24)
            return st, d24, lvmi_transport.flatten_persistent(nat_post), out24

        arm_fns = {
            "intact": intact_fn,
            "zero": zero_fn,
            "identity": id_fn,
            "fsm_shared_proto": make_fsm_fn(frozen_fsm),
            "fsm_cal_proto_v2_n8": make_fsm_fn(cal_v2_n8),
            "fsm_cal_proto_v2_n16": make_fsm_fn(cal_v2_n16),
            "fsm_cal_proto_v2_n32": make_fsm_fn(cal_v2_n32),
            "fsm_wrong_rules_cal_n16": make_fsm_fn(wrong_rules_cal_n16),
        }
        if visit_idx == 2:
            arm_fns["fsm_cal_proto_v3_sep_n16"] = make_fsm_fn(cal_v3_sep_n16)

        suite: dict[str, Any] = {}
        for an, fn in arm_fns.items():
            suite[an] = cyb1_eval._score_replacement_bank(
                mdl, h1_bank, h2_nat_bank, h3_nat_by_op, clean_preds, visit_idx=visit_idx, replace_fn=fn
            )

        # 4 state-permutation controls of calibrated output prototypes
        perm_res = []
        for k, p_fsm in enumerate(permuted_fsms):
            r = cyb1_eval._score_replacement_bank(
                mdl, h1_bank, h2_nat_bank, h3_nat_by_op, clean_preds, visit_idx=visit_idx, replace_fn=make_fsm_fn(p_fsm)
            )
            r["perm_index"] = k
            perm_res.append(r)
        suite["fsm_cal_permuted_proto"] = perm_res

        # 4 exact-L2^2-matched coordinate-derangement shams + exact-L2^2 random write of fsm_cal_proto_v2_n16
        sham_res = []
        all_exact = True
        for k, perm in enumerate(sham_perms):
            def make_sham_fn(pm):
                def fn(p_idx, pre, nat_post, op_name):
                    x2, op4 = programs.extract_input_slice(pre, op_name, scale)
                    out24 = cal_v2_n16.predict_24d(x2, op4)
                    _, d24 = programs.write_full_bundle_24d(pre, out24)
                    sh_st, sh_d24 = programs.apply_derangement_sham_24d(pre, d24, pm)
                    return sh_st, sh_d24, lvmi_transport.flatten_persistent(nat_post), lvmi_transport.flatten_persistent(sh_st)
                return fn
            sr = cyb1_eval._score_replacement_bank(
                mdl, h1_bank, h2_nat_bank, h3_nat_by_op, clean_preds, visit_idx=visit_idx, replace_fn=make_sham_fn(perm)
            )
            sr["sham_index"] = k
            if abs(sr["mean_delta_l2_sq"] - suite["fsm_cal_proto_v2_n16"]["mean_delta_l2_sq"]) > 1e-9:
                all_exact = False
            sham_res.append(sr)
        suite["matched_dose_shams"] = sham_res
        suite["all_sham_doses_exactly_matched"] = all_exact

        rng_r = random.Random(programs.RANDOM_WRITE_SEED + seed * 100 + visit_idx)
        def rand_fn(p_idx, pre, nat_post, op_name):
            x2, op4 = programs.extract_input_slice(pre, op_name, scale)
            out24 = cal_v2_n16.predict_24d(x2, op4)
            _, d24 = programs.write_full_bundle_24d(pre, out24)
            r_st, r_d24 = programs.apply_random_matched_sham_24d(pre, d24, rng_r)
            return r_st, r_d24, lvmi_transport.flatten_persistent(nat_post), lvmi_transport.flatten_persistent(r_st)
        suite["matched_random_write"] = cyb1_eval._score_replacement_bank(
            mdl, h1_bank, h2_nat_bank, h3_nat_by_op, clean_preds, visit_idx=visit_idx, replace_fn=rand_fn
        )
        return suite

    v2_suite = _run_visit_suite(1)
    v3_suite = _run_visit_suite(2)

    # Counterfactual state-override takeover on LVMI-02's 48 opposite + 16 same-state pairs
    h2_16 = h2_nat_bank[:16]
    clean_16 = {(i, op): clean_preds[(i, op)] for i in range(16) for op in DEV_OPS}
    cf_v2_shared = cyb1_eval._eval_counterfactual_override(mdl, h2_16, clean_16, frozen_fsm, cluster_to_oracle, sham_perms, visit_idx=1, seed_offset=seed)
    cf_v2_cal = cyb1_eval._eval_counterfactual_override(mdl, h2_16, clean_16, cal_v2_n16, cluster_to_oracle, sham_perms, visit_idx=1, seed_offset=seed + 1000)
    cf_v3_shared = cyb1_eval._eval_counterfactual_override(mdl, h2_16, clean_16, frozen_fsm, cluster_to_oracle, sham_perms, visit_idx=2, seed_offset=seed + 2000)
    cf_v3_cal = cyb1_eval._eval_counterfactual_override(mdl, h2_16, clean_16, cal_v2_n16, cluster_to_oracle, sham_perms, visit_idx=2, seed_offset=seed + 3000)

    return {
        "seed": seed,
        "model_sha256": lvmi_model.sha256_json(mdl),
        "calibration_receipts": {
            "v2_n8": {k: v for k, v in meta_n8.items() if k != "prototypes_24d_int"},
            "v2_n16": {k: v for k, v in meta_n16.items() if k != "prototypes_24d_int"},
            "v2_n32": {k: v for k, v in meta_n32.items() if k != "prototypes_24d_int"},
            "v3_sep_n16": {k: v for k, v in meta_v3_sep.items() if k != "prototypes_24d_int"},
            "wrong_rules_v2_n16": {k: v for k, v in meta_wrong_cal.items() if k != "prototypes_24d_int"},
        },
        "diagnostics": {
            "shared_proto": _diagnostic_encoding_audit(mdl, frozen_fsm, cluster_to_oracle, h1_bank, h2_nat_bank),
            "cal_v2_n16_proto": _diagnostic_encoding_audit(mdl, cal_v2_n16, cluster_to_oracle, h1_bank, h2_nat_bank),
            "cal_v3_sep_n16_proto": _diagnostic_encoding_audit(mdl, cal_v3_sep_n16, cluster_to_oracle, h1_bank, h2_nat_bank),
        },
        "visit2_full_24d": v2_suite,
        "visit3_direct_full_24d": v3_suite,
        "counterfactual_override": {
            "v2_shared": cf_v2_shared,
            "v2_cal_n16": cf_v2_cal,
            "v3_shared": cf_v3_shared,
            "v3_cal_n16": cf_v3_cal,
        },
    }


def run_e2e_cost_benchmark(
    sample_models: list[dict[str, Any]],
    frozen_fsm: programs.BoundedFSMProgram,
    *,
    timed_passes_cpu: int = 25,
    warmup_cpu: int = 5,
    batch_size_gpu: int = 4096,
    iters_gpu: int = 50,
) -> dict[str, Any]:
    """Measure end-to-end CPU exact-integer & RTX 5080 CUDA cost INCLUDING one-time calibration."""
    mdl = sample_models[0]
    scale = int(mdl["scale"])
    cal_times_cpu: dict[str, dict[str, Any]] = {}
    for label, prefixes in (("n8", calibration.CAL_PREFIXES_8), ("n16", calibration.CAL_PREFIXES_16), ("n32", calibration.CAL_PREFIXES_32)):
        # Warmup + measure across first 8 fresh roots x 5 repeats = 40 timings
        for _ in range(3):
            calibration.calibrate_output_prototypes_v2(mdl, frozen_fsm, prefixes)
        times_us = []
        for m in sample_models[:8]:
            for _ in range(5):
                _, meta = calibration.calibrate_output_prototypes_v2(m, frozen_fsm, prefixes)
                times_us.append(meta["calibration_us_cpu"])
        times_us.sort()
        cal_times_cpu[label] = {
            "n_cal_prefixes": len(prefixes),
            "n_native_block_calls": 2 * len(prefixes),
            "mean_us": round(sum(times_us) / len(times_us), 3),
            "median_us": round(times_us[len(times_us) // 2], 3),
            "p95_us": round(times_us[int(0.95 * (len(times_us) - 1))], 3),
        }

    cal_fsm_n16, _ = calibration.calibrate_output_prototypes_v2(mdl, frozen_fsm, calibration.CAL_PREFIXES_16)
    cases = [(p[0], p[1], p[2], p[3], op3) for p in PRIMARY_PREFIXES_32 for op3 in DEV_OPS]  # 192 trajectories

    def run_once(arm: str) -> int:
        acc = 0
        for s0, nu, op1, op2, op3 in cases:
            h0 = lvmi_task.embed_init(s0, nu, scale)
            h1 = lvmi_model.step_visit(mdl, h0, op1, 0)
            if arm == "intact":
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v2_fsm_shared":
                x2, op4 = programs.extract_input_slice(h1, op2, scale)
                h2 = programs.unflatten_persistent(frozen_fsm.predict_24d(x2, op4))
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v2_fsm_cal_n16":
                x2, op4 = programs.extract_input_slice(h1, op2, scale)
                h2 = programs.unflatten_persistent(cal_fsm_n16.predict_24d(x2, op4))
                h3 = lvmi_model.step_visit(mdl, h2, op3, 2)
            elif arm == "v3_fsm_shared":
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                x2, op4 = programs.extract_input_slice(h2, op3, scale)
                h3 = programs.unflatten_persistent(frozen_fsm.predict_24d(x2, op4))
            elif arm == "v3_fsm_cal_n16":
                h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
                x2, op4 = programs.extract_input_slice(h2, op3, scale)
                h3 = programs.unflatten_persistent(cal_fsm_n16.predict_24d(x2, op4))
            else:
                raise ValueError(arm)
            acc += lvmi_model.argmax4(lvmi_model.head_logits(mdl, h3))
        return acc

    cpu_deploy: dict[str, Any] = {}
    for arm in ("intact", "v2_fsm_shared", "v2_fsm_cal_n16", "v3_fsm_shared", "v3_fsm_cal_n16"):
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

    # Amortized E2E cost INCLUDING one-time calibration for N_cal=16 (and 8, 32)
    amortized_cpu: dict[str, Any] = {}
    for arm in ("v2_fsm_cal_n16", "v3_fsm_cal_n16"):
        dep_us = cpu_deploy[arm]["mean_us_per_traj"]
        cal_us = cal_times_cpu["n16"]["mean_us"]
        savings = intact_us - dep_us
        break_even = math.ceil(cal_us / savings) if savings > 0 else None
        horizons = {}
        for n_inf in (32, 100, 1000, 10000):
            tot_intact = n_inf * intact_us
            tot_cal_arm = cal_us + n_inf * dep_us
            horizons[str(n_inf)] = {
                "intact_total_ms": round(tot_intact / 1000.0, 3),
                "fsm_cal_total_ms_incl_cal": round(tot_cal_arm / 1000.0, 3),
                "amortized_us_per_traj": round(tot_cal_arm / n_inf, 3),
                "amortized_speedup_vs_intact": round(tot_intact / tot_cal_arm, 3),
            }
        amortized_cpu[arm] = {
            "calibration_overhead_us": cal_us,
            "deploy_us_per_traj": dep_us,
            "intact_us_per_traj": intact_us,
            "savings_us_per_traj": round(savings, 3),
            "break_even_trajectories": break_even,
            "horizons": horizons,
        }

    # Matched GPU batched benchmark on RTX 5080 CUDA (single-step + one-time GPU calibration overhead)
    gpu_bench: dict[str, Any] = {"skipped": True}
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        blk = mdl["blocks"][0]
        rng = np.random.default_rng(20261219)
        h1_samples = np.asarray([lvmi_model.visit1_state(mdl, p) for p in lvmi_task.V1_PREFIXES], dtype=np.float32)
        op_samples = np.asarray([lvmi_task.embed_op(op, 64) for op in lvmi_task.OP_NAMES], dtype=np.float32)
        idx_h = rng.integers(0, len(h1_samples), size=batch_size_gpu)
        idx_o = rng.integers(0, len(op_samples), size=batch_size_gpu)

        h_in = torch.tensor(h1_samples[idx_h], dtype=torch.float32, device=dev)
        op_emb = torch.tensor(op_samples[idx_o], dtype=torch.float32, device=dev)
        op_idx = torch.tensor(idx_o, dtype=torch.long, device=dev)
        aw = torch.tensor(blk["attention_weight"], dtype=torch.float32, device=dev)
        ab = torch.tensor(blk["attention_bias"], dtype=torch.float32, device=dev)
        iw = torch.tensor(blk["mlp_in_weight"], dtype=torch.float32, device=dev)
        ib = torch.tensor(blk["mlp_in_bias"], dtype=torch.float32, device=dev)
        ow = torch.tensor(blk["mlp_out_weight"], dtype=torch.float32, device=dev)
        ob = torch.tensor(blk["mlp_out_bias"], dtype=torch.float32, device=dev)
        c_pre = torch.tensor(cal_fsm_n16.centroids_2d, dtype=torch.float32, device=dev)
        t_tab = torch.tensor(cal_fsm_n16.transition_table, dtype=torch.long, device=dev)
        p_24 = torch.tensor(cal_fsm_n16.prototypes_24d, dtype=torch.float32, device=dev)

        # Measure GPU batched N_cal=16 calibration pass (16 Visit-1 + 16 Visit-2 + bucket mean)
        cal_h0 = torch.tensor([lvmi_task.embed_init(p[0], p[1], scale) for p in calibration.CAL_PREFIXES_16], dtype=torch.float32, device=dev)
        cal_op1 = torch.tensor([lvmi_task.embed_op(p[2], scale) for p in calibration.CAL_PREFIXES_16], dtype=torch.float32, device=dev)
        cal_op2 = torch.tensor([lvmi_task.embed_op(p[3], scale) for p in calibration.CAL_PREFIXES_16], dtype=torch.float32, device=dev)
        cal_op2_idx = torch.tensor([lvmi_task.OP_INDEX[p[3]] for p in calibration.CAL_PREFIXES_16], dtype=torch.long, device=dev)

        def _blk_gpu(x, oe):
            st = torch.stack([x[:, 0], x[:, 1], oe, x[:, 3]], dim=1)
            mean = torch.floor(st.sum(dim=1) / 4.0)
            att = torch.floor(mean @ aw.T / 64.0) + ab
            res = st + att.unsqueeze(1)
            hid = torch.relu(torch.floor(res @ iw.T / 64.0) + ib)
            return res + torch.floor(hid @ ow.T / 64.0) + ob

        def _cal16_gpu():
            h1c = _blk_gpu(cal_h0, cal_op1)
            h2c = _blk_gpu(h1c, cal_op2)
            x2 = h1c[:, 3, :2]
            q = ((x2[:, None, :] - c_pre[None, :, :]) ** 2).sum(dim=-1).argmin(dim=-1)
            qn = t_tab[q, cal_op2_idx]
            flat = torch.cat([h2c[:, 0], h2c[:, 1], h2c[:, 3]], dim=-1)
            protos = torch.zeros((4, 24), dtype=torch.float32, device=dev)
            for s_i in range(4):
                m = qn == s_i
                if m.any():
                    protos[s_i] = torch.round(flat[m].mean(dim=0))
            return protos

        def _step_nat():
            return _blk_gpu(h_in, op_emb)

        def _step_fsm():
            x2 = h_in[:, 3, :2]
            q = ((x2[:, None, :] - c_pre[None, :, :]) ** 2).sum(dim=-1).argmin(dim=-1)
            b24 = p_24[t_tab[q, op_idx]]
            return torch.stack([b24[:, 0:8], b24[:, 8:16], torch.zeros_like(h_in[:, 2]), b24[:, 16:24]], dim=1)

        with torch.no_grad():
            for fn in (_cal16_gpu, _step_nat, _step_fsm):
                for _ in range(10):
                    fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(iters_gpu):
                _cal16_gpu()
            torch.cuda.synchronize()
            cal16_gpu_ms = (time.perf_counter_ns() - t0) / 1e6 / iters_gpu

            t0 = time.perf_counter_ns()
            for _ in range(iters_gpu):
                _step_nat()
            torch.cuda.synchronize()
            nat_ms = (time.perf_counter_ns() - t0) / 1e6 / iters_gpu

            t0 = time.perf_counter_ns()
            for _ in range(iters_gpu):
                _step_fsm()
            torch.cuda.synchronize()
            fsm_ms = (time.perf_counter_ns() - t0) / 1e6 / iters_gpu

        gpu_bench = {
            "skipped": False,
            "device": torch.cuda.get_device_name(0),
            "batch_size": batch_size_gpu,
            "iters": iters_gpu,
            "one_time_cal_n16_ms": round(cal16_gpu_ms, 4),
            "native_block_ms_per_batch": round(nat_ms, 4),
            "fsm_cal_ms_per_batch": round(fsm_ms, 4),
            "single_step_speedup_vs_native": round(nat_ms / fsm_ms, 3),
            "break_even_batches_of_4096": math.ceil(cal16_gpu_ms / max(1e-9, nat_ms - fsm_ms)) if nat_ms > fsm_ms else None,
        }

    return {
        "schema": "BPD-CYBORG-02/e2e-cost-benchmark/v1",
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
        arm_names = [k for k in sample.keys() if k not in ("fsm_cal_permuted_proto", "matched_dose_shams", "matched_random_write", "all_sham_doses_exactly_matched")]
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
        all_exact = all(r[v_key]["all_sham_doses_exactly_matched"] for r in records)

        cal16 = [r[v_key]["fsm_cal_proto_v2_n16"]["rev_sim_rate"] for r in records]
        shared = [r[v_key]["fsm_shared_proto"]["rev_sim_rate"] for r in records]
        intact = [r[v_key]["intact"]["rev_sim_rate"] for r in records]
        wrong_c = [r[v_key]["fsm_wrong_rules_cal_n16"]["rev_sim_rate"] for r in records]

        # Failure-rescue accounting: among roots where shared < 0.90 (or == 0.0)
        shared_fail_idx = [i for i, x in enumerate(shared) if x < 0.90 - 1e-12]
        shared_zero_idx = [i for i, x in enumerate(shared) if x <= 1e-12]
        rescued_fail_ge90 = [records[i]["seed"] for i in shared_fail_idx if cal16[i] >= 0.90 - 1e-12]
        rescued_fail_100 = [records[i]["seed"] for i in shared_fail_idx if cal16[i] >= 1.0 - 1e-12]
        rescued_zero_ge90 = [records[i]["seed"] for i in shared_zero_idx if cal16[i] >= 0.90 - 1e-12]
        rescued_zero_100 = [records[i]["seed"] for i in shared_zero_idx if cal16[i] >= 1.0 - 1e-12]
        degraded_roots = [records[i]["seed"] for i in range(n) if cal16[i] < shared[i] - 1e-12]

        contrasts = {
            "cal_n16_minus_shared": _contrast(cal16, shared),
            "cal_n16_minus_intact": _contrast(cal16, intact),
            "cal_n16_minus_wrong_rules_cal": _contrast(cal16, wrong_c),
            "cal_n16_minus_max_permuted_proto": _contrast(cal16, max_perm),
            "cal_n16_minus_max_matched_sham": _contrast(cal16, max_sham),
            "cal_n8_minus_shared": _contrast([r[v_key]["fsm_cal_proto_v2_n8"]["rev_sim_rate"] for r in records], shared),
            "cal_n32_minus_shared": _contrast([r[v_key]["fsm_cal_proto_v2_n32"]["rev_sim_rate"] for r in records], shared),
        }
        if "fsm_cal_proto_v3_sep_n16" in sample:
            v3sep = [r[v_key]["fsm_cal_proto_v3_sep_n16"]["rev_sim_rate"] for r in records]
            contrasts["v3_sep_n16_minus_cal_v2_n16"] = _contrast(v3sep, cal16)
            contrasts["v3_sep_n16_minus_shared"] = _contrast(v3sep, shared)

        return {
            "arms": arms,
            "controls": {
                "max_permuted_proto_rev_sim": cyb1_analyze.bootstrap_ci(max_perm),
                "max_matched_sham_rev_sim": cyb1_analyze.bootstrap_ci(max_sham),
                "matched_random_write_rev_sim": cyb1_analyze.bootstrap_ci(rand_w),
                "all_sham_doses_exactly_matched": all_exact,
            },
            "failure_rescue": {
                "n_shared_below_90pct": len(shared_fail_idx),
                "shared_below_90pct_seeds": [records[i]["seed"] for i in shared_fail_idx],
                "n_rescued_to_ge_90pct": len(rescued_fail_ge90),
                "n_rescued_to_100pct": len(rescued_fail_100),
                "rescue_rate_ge_90pct": len(rescued_fail_ge90) / len(shared_fail_idx) if shared_fail_idx else 1.0,
                "n_shared_exact_zero": len(shared_zero_idx),
                "shared_exact_zero_seeds": [records[i]["seed"] for i in shared_zero_idx],
                "n_zero_rescued_to_ge_90pct": len(rescued_zero_ge90),
                "n_zero_rescued_to_100pct": len(rescued_zero_100),
                "n_degraded_cal_lt_shared": len(degraded_roots),
                "degraded_seeds": degraded_roots,
            },
            "paired_contrasts": contrasts,
        }

    v2 = _sum_visit("visit2_full_24d")
    v3 = _sum_visit("visit3_direct_full_24d")

    # Counterfactual summary
    cf_sum = {}
    for k in ("v2_shared", "v2_cal_n16", "v3_shared", "v3_cal_n16"):
        opp = [r["counterfactual_override"][k]["fsm_opposite_state"]["rev_sim_rate"] for r in records]
        rst = [r["counterfactual_override"][k]["fsm_opposite_state"]["rst_sim_rate"] for r in records]
        same_c = [r["counterfactual_override"][k]["fsm_same_state"]["same_state_rev_clean_to_wrong_rate"] for r in records]
        msh = [max(s["rev_sim_rate"] for s in r["counterfactual_override"][k]["matched_shams_opposite_state"]) for r in records]
        cf_sum[k] = {
            "opp_rev_sim": cyb1_analyze.bootstrap_ci(opp),
            "opp_rst_sim": cyb1_analyze.bootstrap_ci(rst),
            "same_state_c2w_mean": sum(same_c) / n,
            "max_sham_rev_sim": cyb1_analyze.bootstrap_ci(msh),
        }

    # Diagnostic encoding summary
    diag_sum = {}
    for dk in ("shared_proto", "cal_v2_n16_proto", "cal_v3_sep_n16_proto"):
        diag_sum[dk] = {
            "n_roots_head_4_of_4": sum(1 for r in records if r["diagnostics"][dk]["head_exact_classes"] == 4),
            "n_roots_v3_id_4_of_4": sum(1 for r in records if r["diagnostics"][dk]["v3_id_exact_classes"] == 4),
            "mean_v2_input_encode_acc": sum(r["diagnostics"][dk]["v2_input_encode_acc"] for r in records) / n,
            "mean_v3_input_encode_acc": sum(r["diagnostics"][dk]["v3_input_encode_acc"] for r in records) / n,
        }

    empty_fallbacks_n16 = sum(1 for r in records if r["calibration_receipts"]["v2_n16"]["empty_bucket_fallback"])

    primary_p_raw = {
        "P1_v2_cal_n16_gt_shared": v2["paired_contrasts"]["cal_n16_minus_shared"]["sign_test"]["p_one_sided"],
        "P2_v3_cal_n16_gt_shared": v3["paired_contrasts"]["cal_n16_minus_shared"]["sign_test"]["p_one_sided"],
        "P3_v2_cal_n16_gt_wrong_rules_cal": v2["paired_contrasts"]["cal_n16_minus_wrong_rules_cal"]["sign_test"]["p_one_sided"],
        "P4_v3_cal_n16_gt_wrong_rules_cal": v3["paired_contrasts"]["cal_n16_minus_wrong_rules_cal"]["sign_test"]["p_one_sided"],
    }
    primary_p_holm = cyb1_analyze.holm_adjust(primary_p_raw)

    return {
        "cohort_label": label,
        "n_roots": n,
        "empty_bucket_fallbacks_v2_n16": empty_fallbacks_n16,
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
    cyb1_bundle = calibration.load_frozen_cyborg01_tied_bundle()
    frozen_fsm = programs.BoundedFSMProgram(cyb1_bundle["bounded_fsm"])
    wrong_rules_base = calibration.make_wrong_rules_fsm(frozen_fsm)
    cluster_to_oracle = list(cyb1_bundle["diagnostic_only_oracle_alignment"]["cluster_to_oracle_state"])
    sham_perms = programs.generate_sham_permutations_24d()

    # 0. Separate exposed BPD-CYBORG-01 (#428) sanity verification & failure-rescue diagnostic [101..112]
    print("[0/4] Verifying BPD-CYBORG-01 (#428) exposed baseline [101..112] & testing output calibration (diagnostic only)...", flush=True)
    cyb1_dev_ref = json.loads((CYBORG01_DIR / "results" / "ANALYSIS.json").read_text(encoding="utf-8"))
    exposed_records = []
    for s in reg["controls"]["exposed_cyborg01_sanity_seeds"]:
        mp = LVMI02_DIR / "results" / "development" / "tied" / "v1_causal_iit" / f"seed_{s}" / "final" / "model.json"
        mdl = json.loads(mp.read_text(encoding="utf-8"))
        exposed_records.append(evaluate_one_tied_root(mdl, frozen_fsm, wrong_rules_base, cluster_to_oracle, sham_perms, seed=s))
    exposed_sum = summarize_cohort(exposed_records, "exposed_cyborg01_seeds_101_112_diagnostic_only")
    # Assert exact bit-level reproduction of #428's headline V2 (0.708333...) and V3 (0.7109375)
    assert abs(exposed_sum["visit2_full_24d"]["arms"]["fsm_shared_proto"]["rev_sim"]["mean"] - cyb1_dev_ref["main_v1_causal_iit"]["tied"]["visit2_full_24d"]["arms"]["bounded_fsm"]["rev_sim"]["mean"]) < 1e-12
    assert abs(exposed_sum["visit3_direct_full_24d"]["arms"]["fsm_shared_proto"]["rev_sim"]["mean"] - cyb1_dev_ref["main_v1_causal_iit"]["tied"]["visit3_direct_full_24d"]["arms"]["bounded_fsm"]["rev_sim"]["mean"]) < 1e-12
    calibration.write_json_lf(out_dir / "exposed_cyborg01_diagnostic.json", {"summary": exposed_sum, "roots": exposed_records})
    print(
        f"      EXACT #428 REPRO PASSED: V2 shared={exposed_sum['visit2_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> cal_n16={exposed_sum['visit2_full_24d']['arms']['fsm_cal_proto_v2_n16']['rev_sim']['mean']:.4f} | "
        f"V3 shared={exposed_sum['visit3_direct_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> cal_n16={exposed_sum['visit3_direct_full_24d']['arms']['fsm_cal_proto_v2_n16']['rev_sim']['mean']:.4f} "
        f"(rescued 0% zeros: {exposed_sum['visit3_direct_full_24d']['failure_rescue']['n_zero_rescued_to_100pct']}/{exposed_sum['visit3_direct_full_24d']['failure_rescue']['n_shared_exact_zero']})",
        flush=True,
    )

    # 1. Train (or reload) n=64 fresh independent tied 3-visit roots [301..364] on RTX 5080 GPU
    fresh_seeds: list[int] = list(reg["fresh_tied_roots"]["seeds"])
    models_dir = HERE / "results" / "fresh_tied_models"
    if args.reuse_fresh_models:
        fresh_models = [json.loads((models_dir / f"seed_{s}" / "model.json").read_text(encoding="utf-8")) for s in fresh_seeds]
        train_elapsed = 0.0
        print(f"[1/4] Reloaded {len(fresh_models)} saved fresh tied models.", flush=True)
    else:
        t_tr = time.perf_counter()
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for training 64 fresh tied roots")
        print(f"[1/4] Training {len(fresh_seeds)} fresh independent tied 3-visit roots {fresh_seeds[0]}..{fresh_seeds[-1]} on {torch.cuda.get_device_name(0)}...", flush=True)
        hp = reg["fresh_tied_roots"]["training_hparams"]
        fresh_models = calibration.train_fresh_tied_roots_batched_gpu(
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
            calibration.write_json_lf(models_dir / f"seed_{s}" / "model.json", m)
        print(f"      Trained & verified 0-mismatch exact parity on all {len(fresh_models)} fresh tied roots in {train_elapsed:.2f}s.", flush=True)

    # 2. Evaluate all 64 fresh tied roots
    t_ev = time.perf_counter()
    print(f"[2/4] Evaluating all {len(fresh_models)} fresh tied roots (Visit 2 + Visit 3 + counterfactuals + controls)...", flush=True)
    fresh_records = [
        evaluate_one_tied_root(mdl, frozen_fsm, wrong_rules_base, cluster_to_oracle, sham_perms, seed=s)
        for s, mdl in zip(fresh_seeds, fresh_models)
    ]
    eval_elapsed = round(time.perf_counter() - t_ev, 3)
    fresh_sum = summarize_cohort(fresh_records, "fresh_tied_roots_301_364")
    print(
        f"      Evaluated {len(fresh_records)} fresh tied roots in {eval_elapsed:.2f}s | "
        f"intact={fresh_sum['visit2_full_24d']['arms']['intact']['rev_sim']['mean']:.4f} | "
        f"V2 shared={fresh_sum['visit2_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> cal_n16={fresh_sum['visit2_full_24d']['arms']['fsm_cal_proto_v2_n16']['rev_sim']['mean']:.4f} | "
        f"V3 shared={fresh_sum['visit3_direct_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> cal_n16={fresh_sum['visit3_direct_full_24d']['arms']['fsm_cal_proto_v2_n16']['rev_sim']['mean']:.4f} "
        f"(V3 sep={fresh_sum['visit3_direct_full_24d']['arms']['fsm_cal_proto_v3_sep_n16']['rev_sim']['mean']:.4f})",
        flush=True,
    )

    # 3. End-to-end cost benchmark INCLUDING one-time calibration
    if args.skip_benchmark:
        e2e_cost = {"skipped": True}
    else:
        print("[3/4] Running end-to-end CPU exact-integer & GPU batched cost benchmark INCLUDING calibration...", flush=True)
        e2e_cost = run_e2e_cost_benchmark(fresh_models, frozen_fsm)

    # 4. Evaluate frozen qualification gates Q1-Q5
    qg = reg["qualification_gates"]
    v2s = fresh_sum["visit2_full_24d"]
    v3s = fresh_sum["visit3_direct_full_24d"]
    holm = fresh_sum["primary_family_p_one_sided_holm"]

    q1_pass = (
        v2s["paired_contrasts"]["cal_n16_minus_shared"]["bootstrap"]["mean"] >= qg["Q1_min_gain_over_shared_v2_and_v3"]
        and holm["P1_v2_cal_n16_gt_shared"] < qg["holm_alpha"]
        and v3s["paired_contrasts"]["cal_n16_minus_shared"]["bootstrap"]["mean"] >= qg["Q1_min_gain_over_shared_v2_and_v3"]
        and holm["P2_v3_cal_n16_gt_shared"] < qg["holm_alpha"]
    )
    q2_pass = (
        v2s["arms"]["fsm_cal_proto_v2_n16"]["rev_sim"]["mean"] >= qg["Q2_min_rev_sim_v2_and_v3"]
        and v3s["arms"]["fsm_cal_proto_v2_n16"]["rev_sim"]["mean"] >= qg["Q2_min_rev_sim_v2_and_v3"]
        and v2s["arms"]["fsm_cal_proto_v2_n16"]["rst_sim"]["mean"] >= qg["Q2_min_rst_sim_v2_and_v3"]
        and v3s["arms"]["fsm_cal_proto_v2_n16"]["rst_sim"]["mean"] >= qg["Q2_min_rst_sim_v2_and_v3"]
        and v2s["arms"]["fsm_cal_proto_v2_n16"]["reset_clean_to_wrong_mean"] <= qg["Q2_max_rst_c2w_v2_and_v3"]
        and v3s["arms"]["fsm_cal_proto_v2_n16"]["reset_clean_to_wrong_mean"] <= qg["Q2_max_rst_c2w_v2_and_v3"]
    )
    q3_pass = v3s["failure_rescue"]["rescue_rate_ge_90pct"] >= qg["Q3_min_v3_failure_rescue_fraction"]
    q4_pass = (
        v2s["paired_contrasts"]["cal_n16_minus_wrong_rules_cal"]["bootstrap"]["mean"] >= qg["Q4_min_margin_over_wrong_rules_and_shams"]
        and v3s["paired_contrasts"]["cal_n16_minus_wrong_rules_cal"]["bootstrap"]["mean"] >= qg["Q4_min_margin_over_wrong_rules_and_shams"]
        and v2s["paired_contrasts"]["cal_n16_minus_max_permuted_proto"]["bootstrap"]["mean"] >= qg["Q4_min_margin_over_wrong_rules_and_shams"]
        and v3s["paired_contrasts"]["cal_n16_minus_max_permuted_proto"]["bootstrap"]["mean"] >= qg["Q4_min_margin_over_wrong_rules_and_shams"]
        and v2s["paired_contrasts"]["cal_n16_minus_max_matched_sham"]["bootstrap"]["mean"] >= qg["Q4_min_margin_over_wrong_rules_and_shams"]
        and v3s["paired_contrasts"]["cal_n16_minus_max_matched_sham"]["bootstrap"]["mean"] >= qg["Q4_min_margin_over_wrong_rules_and_shams"]
        and holm["P3_v2_cal_n16_gt_wrong_rules_cal"] < 0.001
        and holm["P4_v3_cal_n16_gt_wrong_rules_cal"] < 0.001
    )
    q5_pass = (
        not e2e_cost.get("skipped", False)
        and e2e_cost["cpu_amortized_e2e_including_calibration"]["v2_fsm_cal_n16"]["horizons"]["1000"]["amortized_speedup_vs_intact"] >= qg["Q5_min_amortized_speedup_at_1000_traj"]
        and e2e_cost["cpu_amortized_e2e_including_calibration"]["v3_fsm_cal_n16"]["horizons"]["1000"]["amortized_speedup_vs_intact"] >= qg["Q5_min_amortized_speedup_at_1000_traj"]
    )
    all_q = bool(q1_pass and q2_pass and q3_pass and q4_pass and q5_pass)

    gates = {
        "Q1_cal_beats_shared_both_visits": {"passed": bool(q1_pass)},
        "Q2_full_preservation_and_reset_safety": {"passed": bool(q2_pass)},
        "Q3_rescues_v3_failures": {
            "passed": bool(q3_pass),
            "rescue_rate_ge_90pct": v3s["failure_rescue"]["rescue_rate_ge_90pct"],
            "n_rescued_ge_90": v3s["failure_rescue"]["n_rescued_to_ge_90pct"],
            "n_shared_below_90": v3s["failure_rescue"]["n_shared_below_90pct"],
            "n_zero_rescued_to_100": v3s["failure_rescue"]["n_zero_rescued_to_100pct"],
            "n_shared_zero": v3s["failure_rescue"]["n_shared_exact_zero"],
        },
        "Q4_algorithmic_necessity_and_shams": {"passed": bool(q4_pass)},
        "Q5_amortized_e2e_speedup_incl_calibration": {"passed": bool(q5_pass)},
        "ALL_Q1_TO_Q5_CLEARED": all_q,
        "decision": "QUALIFIED_REUSABLE_ALGORITHM_WITH_MODEL_SPECIFIC_OUTPUT_ENCODING" if all_q else "NOT_QUALIFIED_SEE_FAILED_GATES",
    }

    fresh_eval_payload = {
        "schema": "BPD-CYBORG-02/fresh-evaluation/v1",
        "registration_sha256": _sha256_file(HERE / "REGISTRATION.json"),
        "frozen_cyborg01_fsm_sha256": cyb1_bundle["bounded_fsm"]["artifact_sha256"],
        "evidence_status": "fresh_development_evidence_only",
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "train_elapsed_seconds": train_elapsed,
        "eval_elapsed_seconds": eval_elapsed,
        "roots": fresh_records,
    }
    calibration.write_json_lf(out_dir / "fresh_evaluation.json", fresh_eval_payload)

    analysis = {
        "schema": "BPD-CYBORG-02/analysis/v1",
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
    calibration.write_json_lf(out_dir / "ANALYSIS.json", analysis)
    print(f"[4/4] Done in {analysis['total_elapsed_seconds']:.2f}s. Gates:\n{json.dumps(gates, indent=2, sort_keys=True)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
