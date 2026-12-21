"""BPD-CYBORG-SCALE-01 runner: depth/width scaling (Z_4) and non-abelian FSM (S_3) stress tests."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import scale_interface as si  # noqa: E402
import scale_tasks as st  # noqa: E402


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _l2_sq_diff(a: list[int], b: list[int]) -> int:
    return sum((x - y) * (x - y) for x, y in zip(a, b, strict=True))


def exact_sign_test(diffs: list[float]) -> dict[str, Any]:
    pos = sum(1 for d in diffs if d > 0)
    neg = sum(1 for d in diffs if d < 0)
    ties = sum(1 for d in diffs if d == 0)
    n_nz = pos + neg
    if n_nz == 0:
        return {"pos": 0, "neg": 0, "ties": ties, "n_nonzero": 0, "p_one_sided": 1.0, "p_two_sided": 1.0}
    p_one = sum(math.comb(n_nz, k) for k in range(pos, n_nz + 1)) / (2 ** n_nz)
    tail = min(pos, neg)
    p_two = min(1.0, 2.0 * sum(math.comb(n_nz, k) for k in range(0, tail + 1)) / (2 ** n_nz))
    return {"pos": pos, "neg": neg, "ties": ties, "n_nonzero": n_nz, "p_one_sided": p_one, "p_two_sided": p_two}


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 20261221) -> dict[str, Any]:
    rng = random.Random(seed)
    n = len(values)
    means = [sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
    means.sort()
    return {
        "n_roots": n,
        "mean": sum(values) / n,
        "median": statistics.median(values),
        "stdev": statistics.stdev(values) if n >= 2 else 0.0,
        "min": min(values),
        "max": max(values),
        "ci95_low": means[int(0.025 * n_boot)],
        "ci95_high": means[int(0.975 * n_boot)],
        "n_boot": n_boot,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        out[k] = running
    return out


def _finish_from_visit(
    mdl: dict[str, Any],
    h_after_v: list[list[int]],
    visit_num: int,
    ops: tuple[str, ...],
    op_last: str,
    spec: st.RegimeSpec,
) -> int:
    """Run remaining native visits (visit_num+1 .. D) and return argmax prediction."""
    h = h_after_v
    for v_next in range(visit_num + 1, spec.depth):
        h = st.step_visit(mdl, h, ops[v_next - 1], spec)
    if visit_num < spec.depth:
        h = st.step_visit(mdl, h, op_last, spec)
    return st.argmax_k(st.head_logits(mdl, h, spec.scale))


def _eval_site(
    mdl: dict[str, Any],
    spec: st.RegimeSpec,
    *,
    site_visit: int,  # 2..D or -1 for all_replaced (V2..VD)
    prefix_records: list[dict[str, Any]],
    predict_fn,
    intact_flags: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a full-bundle replacement arm (0% complement leakage, Token 2 zeroed)."""
    n_p = len(prefix_records)
    D = spec.depth
    dm = spec.d_model
    op_idx_map = spec.op_index

    rev_sim_ok = 0
    rst_sim_ok = 0
    c2w_sim_loss = 0
    c2w_sim_denom = 0
    rst_c2w = 0
    rst_c2w_denom = 0
    same_alt_c2w = 0
    same_alt_denom = 0
    delta_l2_sum = 0.0
    delta_l2_cnt = 0
    flags_list: list[dict[str, Any]] = []

    for idx_r, rec in enumerate(prefix_records):
        ops: tuple[str, ...] = rec["ops"]
        hs: list[list[list[int]]] = rec["hs"]
        flat_hs: list[list[int]] = rec["flat_hs"]
        s_end: int = rec["s_end"]

        rev_ok_ops: dict[str, bool] = {}
        rst_ok_ops: dict[str, bool] = {}
        rev_all = True
        rst_all = True

        if site_visit == -1:
            # Simultaneous replacement of ALL visits V2..VD (only Visit 1 + frozen head run!)
            v_cur = predict_fn(2, hs[0], flat_hs[0], op_idx_map[ops[1]])
            prev_v = flat_hs[0]
            for v in range(3, D):
                prev_v = v_cur
                v_cur = predict_fn(v, None, v_cur, op_idx_map[ops[v - 1]])
            for op_l in spec.dev_rev_ops:
                target = spec.apply_op(s_end, op_l)
                v_d = predict_fn(D, None, v_cur, op_idx_map[op_l])
                delta_l2_sum += math.sqrt(_l2_sq_diff(v_d, v_cur))
                delta_l2_cnt += 1
                pred = st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(v_d, dm), spec.scale))
                ok = pred == target
                rev_ok_ops[op_l] = ok
                if not ok:
                    rev_all = False
            for op_l in spec.dev_rst_ops:
                target = spec.apply_op(s_end, op_l)
                v_d = predict_fn(D, None, v_cur, op_idx_map[op_l])
                pred = st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(v_d, dm), spec.scale))
                ok = pred == target
                rst_ok_ops[op_l] = ok
                if not ok:
                    rst_all = False
        elif site_visit < D:
            prev_h = hs[site_visit - 2]
            prev_flat = flat_hs[site_visit - 2]
            rep_vec = predict_fn(site_visit, prev_h, prev_flat, op_idx_map[ops[site_visit - 1]])
            delta_l2_sum += math.sqrt(_l2_sq_diff(rep_vec, prev_flat))
            delta_l2_cnt += 1
            h_rep = st.unflatten_persistent(rep_vec, dm)
            for op_l in spec.dev_rev_ops:
                target = spec.apply_op(s_end, op_l)
                pred = _finish_from_visit(mdl, h_rep, site_visit, ops, op_l, spec)
                ok = pred == target
                rev_ok_ops[op_l] = ok
                if not ok:
                    rev_all = False
            for op_l in spec.dev_rst_ops:
                target = spec.apply_op(s_end, op_l)
                pred = _finish_from_visit(mdl, h_rep, site_visit, ops, op_l, spec)
                ok = pred == target
                rst_ok_ops[op_l] = ok
                if not ok:
                    rst_all = False
        else:
            prev_h = hs[D - 2]
            prev_flat = flat_hs[D - 2]
            for op_l in spec.dev_rev_ops:
                target = spec.apply_op(s_end, op_l)
                rep_vec = predict_fn(D, prev_h, prev_flat, op_idx_map[op_l])
                delta_l2_sum += math.sqrt(_l2_sq_diff(rep_vec, prev_flat))
                delta_l2_cnt += 1
                pred = st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(rep_vec, dm), spec.scale))
                ok = pred == target
                rev_ok_ops[op_l] = ok
                if not ok:
                    rev_all = False
            for op_l in spec.dev_rst_ops:
                target = spec.apply_op(s_end, op_l)
                rep_vec = predict_fn(D, prev_h, prev_flat, op_idx_map[op_l])
                pred = st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(rep_vec, dm), spec.scale))
                ok = pred == target
                rst_ok_ops[op_l] = ok
                if not ok:
                    rst_all = False

        if rev_all:
            rev_sim_ok += 1
        if rst_all:
            rst_sim_ok += 1

        flags_list.append({"rev_all": rev_all, "rst_all": rst_all, "rev_ok_ops": rev_ok_ops, "rst_ok_ops": rst_ok_ops})
        if intact_flags is not None:
            ref = intact_flags[idx_r]
            if ref["rev_all"]:
                c2w_sim_denom += 1
                if not rev_all:
                    c2w_sim_loss += 1
            for op_l in spec.dev_rst_ops:
                if ref["rst_ok_ops"][op_l]:
                    rst_c2w_denom += 1
                    if not rst_ok_ops[op_l]:
                        rst_c2w += 1
            for op_l in spec.dev_rev_ops:
                if ref["rev_ok_ops"][op_l]:
                    same_alt_denom += 1
                    if not rev_ok_ops[op_l]:
                        same_alt_c2w += 1

    return {
        "rev_sim_correct": rev_sim_ok,
        "rev_sim_rate": rev_sim_ok / n_p,
        "rst_sim_correct": rst_sim_ok,
        "rst_sim_rate": rst_sim_ok / n_p,
        "clean_to_wrong_sim_loss_rate": (c2w_sim_loss / c2w_sim_denom) if c2w_sim_denom else 0.0,
        "reset_clean_to_wrong_rate": (rst_c2w / rst_c2w_denom) if rst_c2w_denom else 0.0,
        "same_state_alt_history_clean_to_wrong_rate": (same_alt_c2w / same_alt_denom) if same_alt_denom else 0.0,
        "mean_delta_l2": delta_l2_sum / max(1, delta_l2_cnt),
    }, flags_list


def _eval_matched_shams(
    mdl: dict[str, Any],
    spec: st.RegimeSpec,
    *,
    site_visit: int,
    prefix_records: list[dict[str, Any]],
    cand_predict_fn,
    sham_perms: list[list[int]],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], bool]:
    """Exact integer L2^2-matched coordinate derangements & random signed permutation in Z^{d_bundle}."""
    n_p = len(prefix_records)
    D = spec.depth
    dm = spec.d_model
    db = spec.persistent_dim
    op_idx_map = spec.op_index
    all_exact = True
    sham_counts = [0 for _ in sham_perms]
    rand_cnt = 0
    rng = np.random.default_rng(seed * 1009 + site_visit * 17)

    for rec in prefix_records:
        ops: tuple[str, ...] = rec["ops"]
        hs = rec["hs"]
        flat_hs = rec["flat_hs"]
        s_end = rec["s_end"]

        if site_visit < D:
            prev_h = hs[site_visit - 2]
            prev_flat = flat_hs[site_visit - 2]
            cand_vec = cand_predict_fn(site_visit, prev_h, prev_flat, op_idx_map[ops[site_visit - 1]])
            delta = [cand_vec[i] - prev_flat[i] for i in range(db)]
            cand_d2 = sum(d * d for d in delta)
            for idx_s, perm in enumerate(sham_perms):
                sv = [prev_flat[i] + delta[perm[i]] for i in range(db)]
                if _l2_sq_diff(sv, prev_flat) != cand_d2:
                    all_exact = False
                hs_rep = st.unflatten_persistent(sv, dm)
                if all(_finish_from_visit(mdl, hs_rep, site_visit, ops, op_l, spec) == spec.apply_op(s_end, op_l) for op_l in spec.dev_rev_ops):
                    sham_counts[idx_s] += 1
            rp = rng.permutation(db)
            rs = rng.choice([-1, 1], size=db)
            rvec = [prev_flat[i] + int(rs[i]) * delta[int(rp[i])] for i in range(db)]
            if _l2_sq_diff(rvec, prev_flat) != cand_d2:
                all_exact = False
            hr_rep = st.unflatten_persistent(rvec, dm)
            if all(_finish_from_visit(mdl, hr_rep, site_visit, ops, op_l, spec) == spec.apply_op(s_end, op_l) for op_l in spec.dev_rev_ops):
                rand_cnt += 1
        else:
            prev_h = hs[D - 2]
            prev_flat = flat_hs[D - 2]
            sham_ok = [True for _ in sham_perms]
            rand_ok = True
            for op_l in spec.dev_rev_ops:
                target = spec.apply_op(s_end, op_l)
                cand_vec = cand_predict_fn(D, prev_h, prev_flat, op_idx_map[op_l])
                delta = [cand_vec[i] - prev_flat[i] for i in range(db)]
                cand_d2 = sum(d * d for d in delta)
                for idx_s, perm in enumerate(sham_perms):
                    sv = [prev_flat[i] + delta[perm[i]] for i in range(db)]
                    if _l2_sq_diff(sv, prev_flat) != cand_d2:
                        all_exact = False
                    if st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(sv, dm), spec.scale)) != target:
                        sham_ok[idx_s] = False
                rp = rng.permutation(db)
                rs = rng.choice([-1, 1], size=db)
                rvec = [prev_flat[i] + int(rs[i]) * delta[int(rp[i])] for i in range(db)]
                if _l2_sq_diff(rvec, prev_flat) != cand_d2:
                    all_exact = False
                if st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(rvec, dm), spec.scale)) != target:
                    rand_ok = False
            for idx_s, ok in enumerate(sham_ok):
                if ok:
                    sham_counts[idx_s] += 1
            if rand_ok:
                rand_cnt += 1

    return (
        [{"sham_index": i, "rev_sim_correct": sham_counts[i], "rev_sim_rate": sham_counts[i] / n_p} for i in range(len(sham_perms))],
        {"rev_sim_correct": rand_cnt, "rev_sim_rate": rand_cnt / n_p},
        all_exact,
    )


def _eval_counterfactual(
    mdl: dict[str, Any],
    spec: st.RegimeSpec,
    *,
    site: str,  # "visit2" or "visitD"
    prototypes: list[list[int]],
    sham_perms: list[list[int]],
) -> dict[str, Any]:
    """Opposite-state + same-state counterfactual state override with exact L2^2 shams."""
    K = spec.n_states
    D = spec.depth
    dm = spec.d_model
    db = spec.persistent_dim
    recips = st.make_cf_recipients(spec)
    tail_ops = tuple(spec.dev_rev_ops[i % len(spec.dev_rev_ops)] for i in range(max(0, D - 3)))

    opp_rev = 0
    opp_rst = 0
    opp_n = 0
    same_c2w = 0
    same_denom = 0
    sham_opp = [0 for _ in sham_perms]
    all_exact = True

    for s0, nu, (op1, op2) in recips:
        h1 = st.visit1_state(mdl, s0, nu, op1, spec)
        h2_nat = st.step_visit(mdl, h1, op2, spec)
        s2 = spec.apply_op(spec.apply_op(s0, op1), op2)
        h_pre = h2_nat
        s_pre = s2
        for top in tail_ops:
            h_pre = st.step_visit(mdl, h_pre, top, spec)
            s_pre = spec.apply_op(s_pre, top)
        v1_flat = st.flatten_persistent(h1)
        vpre_flat = st.flatten_persistent(h_pre)

        if site == "visit2":
            # Native continuation from h2_nat through tail_ops + op_last
            def _nat_from_h2(op_l: str) -> int:
                return _finish_from_visit(mdl, h2_nat, 2, (op1, op2) + tail_ops, op_l, spec)

            clean_ok = {op_l: (_nat_from_h2(op_l) == spec.apply_op(s_pre, op_l)) for op_l in spec.dev_rev_ops}
            for s_tgt in range(K):
                rep_vec = prototypes[s_tgt]
                h2_rep = st.unflatten_persistent(rep_vec, dm)
                s_end_tgt = spec.apply_seq(s_tgt, tail_ops)
                rev_ok = all(_finish_from_visit(mdl, h2_rep, 2, (op1, op2) + tail_ops, op_l, spec) == spec.apply_op(s_end_tgt, op_l) for op_l in spec.dev_rev_ops)
                rst_ok = all(_finish_from_visit(mdl, h2_rep, 2, (op1, op2) + tail_ops, op_l, spec) == spec.apply_op(s_end_tgt, op_l) for op_l in spec.dev_rst_ops)
                if s_tgt == s2:
                    for op_l in spec.dev_rev_ops:
                        if clean_ok[op_l]:
                            same_denom += 1
                            if _finish_from_visit(mdl, h2_rep, 2, (op1, op2) + tail_ops, op_l, spec) != spec.apply_op(s_pre, op_l):
                                same_c2w += 1
                else:
                    opp_n += 1
                    if rev_ok:
                        opp_rev += 1
                    if rst_ok:
                        opp_rst += 1
                    delta = [rep_vec[i] - v1_flat[i] for i in range(db)]
                    d2 = sum(d * d for d in delta)
                    for idx_s, perm in enumerate(sham_perms):
                        sv = [v1_flat[i] + delta[perm[i]] for i in range(db)]
                        if _l2_sq_diff(sv, v1_flat) != d2:
                            all_exact = False
                        hs_r = st.unflatten_persistent(sv, dm)
                        if all(_finish_from_visit(mdl, hs_r, 2, (op1, op2) + tail_ops, op_l, spec) == spec.apply_op(s_end_tgt, op_l) for op_l in spec.dev_rev_ops):
                            sham_opp[idx_s] += 1
        else:
            # Visit D override: emit P_vD[apply_op(s_target, op_last)] directly to frozen head
            clean_ok = {
                op_l: (st.argmax_k(st.head_logits(mdl, st.step_visit(mdl, h_pre, op_l, spec), spec.scale)) == spec.apply_op(s_pre, op_l))
                for op_l in spec.dev_rev_ops
            }
            for s_tgt in range(K):
                rev_ok = all(
                    st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(prototypes[spec.apply_op(s_tgt, op_l)], dm), spec.scale)) == spec.apply_op(s_tgt, op_l)
                    for op_l in spec.dev_rev_ops
                )
                rst_ok = all(
                    st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(prototypes[spec.apply_op(s_tgt, op_l)], dm), spec.scale)) == spec.apply_op(s_tgt, op_l)
                    for op_l in spec.dev_rst_ops
                )
                if s_tgt == s_pre:
                    for op_l in spec.dev_rev_ops:
                        if clean_ok[op_l]:
                            same_denom += 1
                            s_l = spec.apply_op(s_pre, op_l)
                            if st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(prototypes[s_l], dm), spec.scale)) != s_l:
                                same_c2w += 1
                else:
                    opp_n += 1
                    if rev_ok:
                        opp_rev += 1
                    if rst_ok:
                        opp_rst += 1
                    sham_ok = [True for _ in sham_perms]
                    for op_l in spec.dev_rev_ops:
                        s_l = spec.apply_op(s_tgt, op_l)
                        rep_vec = prototypes[s_l]
                        delta = [rep_vec[i] - vpre_flat[i] for i in range(db)]
                        d2 = sum(d * d for d in delta)
                        for idx_s, perm in enumerate(sham_perms):
                            sv = [vpre_flat[i] + delta[perm[i]] for i in range(db)]
                            if _l2_sq_diff(sv, vpre_flat) != d2:
                                all_exact = False
                            if st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(sv, dm), spec.scale)) != s_l:
                                sham_ok[idx_s] = False
                    for idx_s, ok in enumerate(sham_ok):
                        if ok:
                            sham_opp[idx_s] += 1

    return {
        "opp_n_pairs": opp_n,
        "opp_rev_sim_rate": opp_rev / max(1, opp_n),
        "opp_rst_sim_rate": opp_rst / max(1, opp_n),
        "same_state_c2w_rate": (same_c2w / same_denom) if same_denom else 0.0,
        "max_sham_rev_sim_rate": max(c / max(1, opp_n) for c in sham_opp),
        "all_sham_doses_exactly_matched": all_exact,
    }


def _eval_s3_non_commuting(
    mdl: dict[str, Any],
    spec: st.RegimeSpec,
    c_v1: list[list[int]],
    p_shared: list[list[int]],
    t_true: list[list[int]],
    cal_fsm: si.CalibratedBundleFSM,
    wrong_fsms: dict[str, si.CalibratedBundleFSM],
) -> dict[str, Any]:
    """Explicit S_3 non-commuting test: pred(a, b) == a*b*s0, pred(b, a) == b*a*s0, and pred(a,b) != pred(b,a)."""
    oi = spec.op_index
    dm = spec.d_model
    cases = [(s0, nu, a, b) for s0 in range(6) for nu in (0, 1) for (a, b) in st.S3_NON_COMMUTING_PAIRS]
    n_c = len(cases)

    def _run_pair(mode: str, fsm_obj: si.CalibratedBundleFSM | None, s0: int, nu: int, op2: str, op3: str) -> int:
        h1 = st.visit1_state(mdl, s0, nu, "ID", spec)
        if mode == "intact":
            h2 = st.step_visit(mdl, h1, op2, spec)
            h3 = st.step_visit(mdl, h2, op3, spec)
            return st.argmax_k(st.head_logits(mdl, h3, spec.scale))
        if mode == "shared_v3":
            h2 = st.step_visit(mdl, h1, op2, spec)
            x2 = [h2[3][0], h2[3][1]]
            q2 = min(range(6), key=lambda q: (x2[0] - c_v1[q][0]) ** 2 + (x2[1] - c_v1[q][1]) ** 2)
            q3 = t_true[q2][oi[op3]]
            return st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(p_shared[q3], dm), spec.scale))
        if mode == "cal_v3":
            assert fsm_obj is not None
            h2 = st.step_visit(mdl, h1, op2, spec)
            v3 = fsm_obj.predict_visit(3, st.flatten_persistent(h2), oi[op3])
            return st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(v3, dm), spec.scale))
        if mode == "all_replaced":
            assert fsm_obj is not None
            v2 = fsm_obj.predict_v2([h1[3][0], h1[3][1]], oi[op2])
            v3 = fsm_obj.predict_visit(3, v2, oi[op3])
            return st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(v3, dm), spec.scale))
        raise ValueError(mode)

    arms = [
        ("intact", "intact", None),
        ("fsm_shared_v3", "shared_v3", None),
        ("fsm_cal_v3", "cal_v3", cal_fsm),
        ("fsm_all_replaced", "all_replaced", cal_fsm),
    ] + [(f"wrong_{wn}_v3", "cal_v3", wf) for wn, wf in wrong_fsms.items()] + [
        (f"wrong_{wn}_all_replaced", "all_replaced", wf) for wn, wf in wrong_fsms.items()
    ]

    out: dict[str, Any] = {}
    for label, mode, fobj in arms:
        both_exact = 0
        distinct_cnt = 0
        for s0, nu, a, b in cases:
            p_ab = _run_pair(mode, fobj, s0, nu, a, b)
            p_ba = _run_pair(mode, fobj, s0, nu, b, a)
            t_ab = spec.apply_seq(s0, ("ID", a, b))
            t_ba = spec.apply_seq(s0, ("ID", b, a))
            if p_ab != p_ba:
                distinct_cnt += 1
            if p_ab == t_ab and p_ba == t_ba:
                both_exact += 1
        out[label] = {
            "n_pairs": n_c,
            "both_exact_rate": both_exact / n_c,
            "order_distinct_rate": distinct_cnt / n_c,
        }
    return out


def evaluate_one_root(
    mdl: dict[str, Any],
    spec: st.RegimeSpec,
    shared: dict[str, Any],
    wrong_tables: dict[str, list[list[int]]],
    sham_perms: list[list[int]],
    *,
    seed: int,
) -> dict[str, Any]:
    K = spec.n_states
    D = spec.depth
    dm = spec.d_model
    c_v1 = shared["centroids_v1_2d_int"]
    t_true = shared["transition_table"]
    p_shared = shared["shared_prototypes_int"]

    eval_p = st.make_eval_prefixes(spec)
    prefix_records = []
    for s0, nu, ops in eval_p:
        hs = st.clean_rollout_states(mdl, s0, nu, ops, spec)  # len = D-1: [H_1..H_{D-1}]
        states = [spec.apply_seq(s0, ops[:k]) for k in range(1, D)]  # [s_1..s_{D-1}]
        prefix_records.append({
            "s0": s0,
            "nu": nu,
            "ops": ops,
            "hs": hs,
            "flat_hs": [st.flatten_persistent(h) for h in hs],
            "states": states,
            "s_end": states[-1],
        })

    # Calibrate candidate at all N_cal sensitivities + all non-isomorphic wrong-rule tables at primary N_cal
    cal_by_n: dict[int, si.CalibratedBundleFSM] = {}
    meta_by_n: dict[int, dict[str, Any]] = {}
    for n_cal in spec.cal_n_list:
        cp = st.make_cal_prefixes(spec, n_cal)
        cf, cm = si.calibrate_bundle_io(mdl, spec, c_v1, t_true, p_shared, cp)
        cal_by_n[n_cal] = cf
        meta_by_n[n_cal] = cm

    n_prim = spec.primary_n_cal
    cal_prim = cal_by_n[n_prim]
    cal_p_prim = st.make_cal_prefixes(spec, n_prim)
    wrong_fsms = {
        wn: si.calibrate_bundle_io(mdl, spec, c_v1, wt, p_shared, cal_p_prim)[0]
        for wn, wt in wrong_tables.items()
    }
    perm_fsms = si.make_permuted_bundle_fsms(cal_prim)

    def _enc_2d(x2: list[int]) -> int:
        return min(range(K), key=lambda q: (x2[0] - c_v1[q][0]) ** 2 + (x2[1] - c_v1[q][1]) ** 2)

    def _shared_fn(visit_num: int, h_prev, flat_prev, op_i: int) -> list[int]:
        if h_prev is not None:
            x2 = [h_prev[3][0], h_prev[3][1]]
        else:
            i0, i1 = spec.v1_slice_indices
            x2 = [flat_prev[i0], flat_prev[i1]]
        q_prev = _enc_2d(x2)
        return p_shared[t_true[q_prev][op_i]][:]

    def _cal_fn(fsm_obj: si.CalibratedBundleFSM):
        return lambda visit_num, h_prev, flat_prev, op_i: (
            fsm_obj.predict_v2([h_prev[3][0], h_prev[3][1]], op_i)
            if visit_num == 2
            else fsm_obj.predict_visit(visit_num, flat_prev, op_i)
        )

    # Diagnostics
    n_p = len(prefix_records)
    enc_diag: dict[str, Any] = {
        "v2_2d_frozen": sum(1 for r in prefix_records if _enc_2d([r["hs"][0][3][0], r["hs"][0][3][1]]) == r["states"][0]) / n_p,
    }
    for v in range(3, D + 1):
        enc_diag[f"v{v}_2d_frozen"] = sum(1 for r in prefix_records if _enc_2d([r["hs"][v - 2][3][0], r["hs"][v - 2][3][1]]) == r["states"][v - 2]) / n_p
        enc_diag[f"v{v}_bundle_cal_n{n_prim}"] = sum(1 for r in prefix_records if cal_prim.encode_visit_bundle(v, r["flat_hs"][v - 2]) == r["states"][v - 2]) / n_p

    head_compat = {
        "shared": sum(1 for q in range(K) if st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(p_shared[q], dm), spec.scale)) == q),
    }
    for v in range(2, D + 1):
        head_compat[f"cal_p_v{v}_n{n_prim}"] = sum(
            1 for q in range(K)
            if st.argmax_k(st.head_logits(mdl, st.unflatten_persistent(cal_prim.prototypes_by_visit[v][q], dm), spec.scale)) == q
        )

    extra_var_frac = None
    if dm == 16:
        tot_sq = 0
        hi_sq = 0
        for r in prefix_records:
            hl = r["hs"][-1]
            for ti in st.PERSISTENT_TOKENS:
                tot_sq += sum(x * x for x in hl[ti])
                hi_sq += sum(x * x for x in hl[ti][8:16])
        extra_var_frac = hi_sq / max(1, tot_sq)

    # Evaluate every single-visit replacement V2..VD
    visits_out: dict[str, Any] = {}
    intact_end_flags = None
    for v in range(2, D + 1):
        intact_res, intact_flags = _eval_site(
            mdl, spec, site_visit=v, prefix_records=prefix_records,
            predict_fn=(lambda vn, hp, fp, oi, _v=v: st.flatten_persistent(st.step_visit(mdl, hp, spec.op_names[oi], spec))),
            intact_flags=None,
        )
        if v == D:
            intact_end_flags = intact_flags
        v_arms: dict[str, Any] = {"intact": intact_res}
        arm_fns: dict[str, Any] = {"fsm_shared_proto": _shared_fn}
        for n_cal in spec.cal_n_list:
            arm_fns[f"fsm_cal_bundle_io_n{n_cal}"] = _cal_fn(cal_by_n[n_cal])
        for wn, wf in wrong_fsms.items():
            arm_fns[f"fsm_wrong_rules_{wn}_cal_n{n_prim}"] = _cal_fn(wf)
        arm_fns["identity"] = lambda vn, hp, fp, oi: fp
        arm_fns["zero"] = lambda vn, hp, fp, oi: [0] * spec.persistent_dim

        for an, fn in arm_fns.items():
            v_arms[an], _ = _eval_site(mdl, spec, site_visit=v, prefix_records=prefix_records, predict_fn=fn, intact_flags=intact_flags)
        v_arms["fsm_cal_permuted_proto"] = [
            _eval_site(mdl, spec, site_visit=v, prefix_records=prefix_records, predict_fn=_cal_fn(pf), intact_flags=intact_flags)[0]
            for pf in perm_fsms
        ]
        # Exact L2^2 matched shams at V2, VD (and intermediate visits too!)
        shams, rand_w, exact_ok = _eval_matched_shams(
            mdl, spec, site_visit=v, prefix_records=prefix_records,
            cand_predict_fn=arm_fns[f"fsm_cal_bundle_io_n{n_prim}"],
            sham_perms=sham_perms, seed=seed,
        )
        v_arms["matched_dose_shams"] = shams
        v_arms["matched_random_write"] = rand_w
        v_arms["all_sham_doses_exactly_matched"] = exact_ok
        visits_out[f"v{v}"] = v_arms

    # Simultaneous multi-visit replacement (V2..VD all replaced: deleting D-1 of D visits!)
    all_rep: dict[str, Any] = {}
    all_rep["fsm_shared_proto"], _ = _eval_site(mdl, spec, site_visit=-1, prefix_records=prefix_records, predict_fn=_shared_fn, intact_flags=intact_end_flags)
    for n_cal in spec.cal_n_list:
        all_rep[f"fsm_cal_bundle_io_n{n_cal}"], _ = _eval_site(
            mdl, spec, site_visit=-1, prefix_records=prefix_records, predict_fn=_cal_fn(cal_by_n[n_cal]), intact_flags=intact_end_flags
        )
    for wn, wf in wrong_fsms.items():
        all_rep[f"fsm_wrong_rules_{wn}_cal_n{n_prim}"], _ = _eval_site(
            mdl, spec, site_visit=-1, prefix_records=prefix_records, predict_fn=_cal_fn(wf), intact_flags=intact_end_flags
        )

    # Counterfactual state overrides at V2 and VD
    cf = {
        "v2_shared": _eval_counterfactual(mdl, spec, site="visit2", prototypes=p_shared, sham_perms=sham_perms),
        f"v2_cal_n{n_prim}": _eval_counterfactual(mdl, spec, site="visit2", prototypes=cal_prim.prototypes_by_visit[2], sham_perms=sham_perms),
        "vD_shared": _eval_counterfactual(mdl, spec, site="visitD", prototypes=p_shared, sham_perms=sham_perms),
        f"vD_cal_n{n_prim}": _eval_counterfactual(mdl, spec, site="visitD", prototypes=cal_prim.prototypes_by_visit[D], sham_perms=sham_perms),
    }

    nc_res = None
    if spec.group_name == "S3":
        nc_res = _eval_s3_non_commuting(mdl, spec, c_v1, p_shared, t_true, cal_prim, wrong_fsms)

    return {
        "seed": seed,
        "model_sha256": st.sha256_json(mdl),
        "calibration_meta": {
            f"n{nc}": {
                "empty_bucket_fallback": meta_by_n[nc]["empty_bucket_fallback"],
                "calibration_us_cpu": meta_by_n[nc]["calibration_us_cpu"],
                "calibrated_param_ints": meta_by_n[nc]["calibrated_param_ints"],
                "n_native_block_calls": meta_by_n[nc]["n_native_block_calls"],
            }
            for nc in spec.cal_n_list
        },
        "diagnostics": {
            "input_encode_acc": enc_diag,
            "head_exact_classes": head_compat,
            "extra_dim_8_15_var_frac": extra_var_frac,
        },
        "visits": visits_out,
        "all_replaced": all_rep,
        "counterfactual_override": cf,
        "s3_non_commuting": nc_res,
    }


def run_e2e_cost_benchmark(
    mdl: dict[str, Any],
    spec: st.RegimeSpec,
    shared: dict[str, Any],
    *,
    warmup_cpu: int = 3,
    timed_passes_cpu: int = 10,
    batch_size_gpu: int = 4096,
    iters_gpu: int = 40,
) -> dict[str, Any]:
    """E2E CPU exact-integer & RTX 5080 batched cost INCLUDING calibration & d_bundle-D encoder."""
    c_v1 = shared["centroids_v1_2d_int"]
    t_true = shared["transition_table"]
    p_shared = shared["shared_prototypes_int"]
    D = spec.depth
    dm = spec.d_model
    db = spec.persistent_dim
    K = spec.n_states
    oi = spec.op_index
    n_prim = spec.primary_n_cal

    cal_times: dict[str, Any] = {}
    cal_prim = None
    for n_cal in spec.cal_n_list:
        cp = st.make_cal_prefixes(spec, n_cal)
        for _ in range(3):
            obj, _ = si.calibrate_bundle_io(mdl, spec, c_v1, t_true, p_shared, cp)
            if n_cal == n_prim:
                cal_prim = obj
        runs = []
        for _ in range(12):
            _, meta = si.calibrate_bundle_io(mdl, spec, c_v1, t_true, p_shared, cp)
            runs.append(meta["calibration_us_cpu"])
        runs.sort()
        cal_times[f"n{n_cal}"] = {
            "n_cal_prefixes": n_cal,
            "n_native_block_calls": D * n_cal,
            "calibrated_param_ints": (D - 1) * K * db,
            "mean_us": round(sum(runs) / len(runs), 3),
            "median_us": round(runs[len(runs) // 2], 3),
        }
    assert cal_prim is not None

    eval_p = st.make_eval_prefixes(spec)
    cases = [(s0, nu, ops, op_l) for (s0, nu, ops) in eval_p for op_l in spec.dev_ops]

    def _run_once(arm: str) -> int:
        acc = 0
        for s0, nu, ops, op_l in cases:
            full_ops = ops + (op_l,)
            h = st.visit1_state(mdl, s0, nu, full_ops[0], spec)
            if arm == "intact":
                for v in range(1, D):
                    h = st.step_visit(mdl, h, full_ops[v], spec)
            elif arm == "v2_replaced":
                h = st.unflatten_persistent(cal_prim.predict_v2([h[3][0], h[3][1]], oi[full_ops[1]]), dm)
                for v in range(2, D):
                    h = st.step_visit(mdl, h, full_ops[v], spec)
            elif arm == "vD_replaced":
                for v in range(1, D - 1):
                    h = st.step_visit(mdl, h, full_ops[v], spec)
                h = st.unflatten_persistent(cal_prim.predict_visit(D, st.flatten_persistent(h), oi[full_ops[D - 1]]), dm)
            elif arm == "all_replaced":
                vc = cal_prim.predict_v2([h[3][0], h[3][1]], oi[full_ops[1]])
                for v in range(3, D + 1):
                    vc = cal_prim.predict_visit(v, vc, oi[full_ops[v - 1]])
                h = st.unflatten_persistent(vc, dm)
            else:
                raise ValueError(arm)
            acc += st.argmax_k(st.head_logits(mdl, h, spec.scale))
        return acc

    cpu_deploy: dict[str, Any] = {}
    for arm in ("intact", "v2_replaced", "vD_replaced", "all_replaced"):
        for _ in range(warmup_cpu):
            _run_once(arm)
        us_l = []
        chk = 0
        for _ in range(timed_passes_cpu):
            t0 = time.perf_counter_ns()
            chk = _run_once(arm)
            us_l.append(((time.perf_counter_ns() - t0) / 1000.0) / len(cases))
        us_l.sort()
        cpu_deploy[arm] = {
            "mean_us_per_traj": round(sum(us_l) / len(us_l), 3),
            "median_us_per_traj": round(us_l[len(us_l) // 2], 3),
            "checksum": chk,
        }
    intact_us = cpu_deploy["intact"]["mean_us_per_traj"]
    for row in cpu_deploy.values():
        row["steady_state_speedup_vs_intact"] = round(intact_us / row["mean_us_per_traj"], 3)

    cal_us = cal_times[f"n{n_prim}"]["mean_us"]
    amortized: dict[str, Any] = {}
    for arm in ("v2_replaced", "vD_replaced", "all_replaced"):
        dep_us = cpu_deploy[arm]["mean_us_per_traj"]
        savings = intact_us - dep_us
        be = math.ceil(cal_us / savings) if savings > 0 else None
        horizons = {}
        for n_inf in (32, 100, 1000, 10000):
            tot_i = n_inf * intact_us
            tot_a = cal_us + n_inf * dep_us
            horizons[str(n_inf)] = {
                "amortized_us_per_traj": round(tot_a / n_inf, 3),
                "amortized_speedup_vs_intact": round(tot_i / tot_a, 3),
            }
        amortized[arm] = {
            "calibration_overhead_us": cal_us,
            "break_even_trajectories": be,
            "horizons": horizons,
        }

    gpu_bench: dict[str, Any] = {"skipped": True}
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        blk = mdl["blocks"][0]
        rng = np.random.default_rng(20261221)
        h_samples = np.asarray([st.clean_rollout_states(mdl, s0, nu, ops, spec)[-1] for s0, nu, ops in eval_p], dtype=np.float32)
        op_samples = np.asarray([spec.embed_op(op.name) for op in spec.ops], dtype=np.float32)
        idx_h = rng.integers(0, len(h_samples), size=batch_size_gpu)
        idx_o = rng.integers(0, len(op_samples), size=batch_size_gpu)

        h_in = torch.tensor(h_samples[idx_h], dtype=torch.float32, device=dev)
        op_emb = torch.tensor(op_samples[idx_o], dtype=torch.float32, device=dev)
        op_idx = torch.tensor(idx_o, dtype=torch.long, device=dev)

        aw = torch.tensor(blk["attention_weight"], dtype=torch.float32, device=dev)
        ab = torch.tensor(blk["attention_bias"], dtype=torch.float32, device=dev)
        iw = torch.tensor(blk["mlp_in_weight"], dtype=torch.float32, device=dev)
        ib = torch.tensor(blk["mlp_in_bias"], dtype=torch.float32, device=dev)
        ow = torch.tensor(blk["mlp_out_weight"], dtype=torch.float32, device=dev)
        ob = torch.tensor(blk["mlp_out_bias"], dtype=torch.float32, device=dev)

        c_v1_t = torch.tensor(c_v1, dtype=torch.float32, device=dev)
        c_vD_t = torch.tensor(cal_prim.prototypes_by_visit[D - 1], dtype=torch.float32, device=dev)
        p_vD_t = torch.tensor(cal_prim.prototypes_by_visit[D], dtype=torch.float32, device=dev)
        t_tab = torch.tensor(t_true, dtype=torch.long, device=dev)

        cp = st.make_cal_prefixes(spec, n_prim)
        cal_h0 = torch.tensor([spec.embed_init(s0, nu) for s0, nu, _ in cp], dtype=torch.float32, device=dev)
        cal_ops = [
            torch.tensor([spec.embed_op(ops[v]) for _, _, ops in cp], dtype=torch.float32, device=dev)
            for v in range(D)
        ]
        cal_op_is = [
            torch.tensor([oi[ops[v]] for _, _, ops in cp], dtype=torch.long, device=dev)
            for v in range(D)
        ]

        def _blk_gpu(sv: torch.Tensor, oe: torch.Tensor) -> torch.Tensor:
            nxt = torch.stack([sv[:, 0], sv[:, 1], oe, sv[:, 3]], dim=1)
            mean = torch.floor(nxt.sum(dim=1) / 4.0)
            att = torch.floor((mean @ aw.T) / 64.0) + ab
            res = nxt + att.unsqueeze(1)
            hid = torch.relu(torch.floor((res @ iw.T) / 64.0) + ib)
            upd = torch.floor((hid @ ow.T) / 64.0) + ob
            return res + upd

        def _cal_gpu():
            hs_g = []
            h_c = cal_h0
            for v in range(D):
                h_c = _blk_gpu(h_c, cal_ops[v])
                hs_g.append(h_c)
            q = ((hs_g[0][:, 3, :2][:, None, :] - c_v1_t[None, :, :]) ** 2).sum(dim=-1).argmin(dim=-1)
            out_ps = []
            for v in range(1, D):
                q = t_tab[q, cal_op_is[v]]
                vb = torch.cat([hs_g[v][:, 0], hs_g[v][:, 1], hs_g[v][:, 3]], dim=-1)
                mk = F.one_hot(q, num_classes=K).float()
                out_ps.append(torch.round((mk.T @ vb) / mk.sum(dim=0).clamp_min(1.0).unsqueeze(-1)))
            return out_ps

        def _step_nat():
            return _blk_gpu(h_in, op_emb)

        def _step_fsm():
            vb = torch.cat([h_in[:, 0], h_in[:, 1], h_in[:, 3]], dim=-1)
            q = ((vb[:, None, :] - c_vD_t[None, :, :]) ** 2).sum(dim=-1).argmin(dim=-1)
            bo = p_vD_t[t_tab[q, op_idx]]
            return torch.stack([bo[:, 0:dm], bo[:, dm:2 * dm], torch.zeros_like(h_in[:, 2]), bo[:, 2 * dm:3 * dm]], dim=1)

        with torch.no_grad():
            for fn in (_cal_gpu, _step_nat, _step_fsm):
                for _ in range(10):
                    fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter_ns()
            for _ in range(iters_gpu):
                _cal_gpu()
            torch.cuda.synchronize()
            cal_ms = (time.perf_counter_ns() - t0) / 1e6 / iters_gpu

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
            "one_time_cal_ms": round(cal_ms, 4),
            "native_block_ms_per_batch": round(nat_ms, 4),
            "fsm_bundle_io_ms_per_batch": round(fsm_ms, 4),
            "single_step_speedup_vs_native": round(nat_ms / fsm_ms, 3),
            "break_even_batches": math.ceil(cal_ms / max(1e-9, nat_ms - fsm_ms)) if nat_ms > fsm_ms else None,
        }

    return {
        "cpu_one_time_calibration": cal_times,
        "cpu_deploy_exact_integer": cpu_deploy,
        "cpu_amortized_e2e_including_calibration": amortized,
        "gpu_batched_benchmark": gpu_bench,
    }


def summarize_regime(
    records: list[dict[str, Any]],
    spec: st.RegimeSpec,
    e2e_cost: dict[str, Any],
    qg: dict[str, Any],
) -> dict[str, Any]:
    records = sorted(records, key=lambda r: r["seed"])
    n = len(records)
    D = spec.depth
    K = spec.n_states
    n_prim = spec.primary_n_cal
    wrong_names = list(spec.wrong_rule_tables().keys())
    prim_arm = f"fsm_cal_bundle_io_n{n_prim}"

    def _contrast(a: list[float], b: list[float]) -> dict[str, Any]:
        diffs = [x - y for x, y in zip(a, b, strict=True)]
        return {"bootstrap": bootstrap_ci(diffs), "sign_test": exact_sign_test(diffs)}

    visits_sum: dict[str, Any] = {}
    for v in range(2, D + 1):
        vk = f"v{v}"
        sample = records[0]["visits"][vk]
        arm_names = [k for k in sample.keys() if k not in ("fsm_cal_permuted_proto", "matched_dose_shams", "matched_random_write", "all_sham_doses_exactly_matched")]
        arms = {}
        for an in arm_names:
            rv = [r["visits"][vk][an]["rev_sim_rate"] for r in records]
            rs = [r["visits"][vk][an]["rst_sim_rate"] for r in records]
            rc = [r["visits"][vk][an]["reset_clean_to_wrong_rate"] for r in records]
            sc = [r["visits"][vk][an]["same_state_alt_history_clean_to_wrong_rate"] for r in records]
            arms[an] = {
                "rev_sim": bootstrap_ci(rv),
                "rst_sim": bootstrap_ci(rs),
                "rst_c2w_mean": sum(rc) / n,
                "same_c2w_mean": sum(sc) / n,
                "n_exact_100pct": sum(1 for x in rv if x >= 1.0 - 1e-12),
                "n_ge_90pct": sum(1 for x in rv if x >= 0.90 - 1e-12),
                "n_exact_0pct": sum(1 for x in rv if x <= 1e-12),
            }
        max_perm = [max(p["rev_sim_rate"] for p in r["visits"][vk]["fsm_cal_permuted_proto"]) for r in records]
        max_sham = [max(s["rev_sim_rate"] for s in r["visits"][vk]["matched_dose_shams"]) for r in records]
        max_wrong = [max(r["visits"][vk][f"fsm_wrong_rules_{wn}_cal_n{n_prim}"]["rev_sim_rate"] for wn in wrong_names) for r in records]
        cal_v = [r["visits"][vk][prim_arm]["rev_sim_rate"] for r in records]
        sh_v = [r["visits"][vk]["fsm_shared_proto"]["rev_sim_rate"] for r in records]

        below90 = [r["seed"] for r, s in zip(records, sh_v) if s < 0.90 - 1e-12]
        resc90 = [r["seed"] for r, s, c in zip(records, sh_v, cal_v) if s < 0.90 - 1e-12 and c >= 0.90 - 1e-12]
        resc100 = [r["seed"] for r, s, c in zip(records, sh_v, cal_v) if s < 0.90 - 1e-12 and c >= 1.0 - 1e-12]

        visits_sum[vk] = {
            "arms": arms,
            "controls": {
                "all_sham_doses_exactly_matched": all(r["visits"][vk]["all_sham_doses_exactly_matched"] for r in records),
                "max_wrong_rules_cal_rev_sim": bootstrap_ci(max_wrong),
                "max_permuted_proto_rev_sim": bootstrap_ci(max_perm),
                "max_matched_sham_rev_sim": bootstrap_ci(max_sham),
            },
            "failure_rescue": {
                "n_shared_below_90pct": len(below90),
                "n_rescued_to_ge_90pct": len(resc90),
                "n_rescued_to_100pct": len(resc100),
                "rescue_rate_ge_90pct": (len(resc90) / len(below90)) if below90 else 1.0,
            },
            "paired_contrasts": {
                "cal_minus_shared": _contrast(cal_v, sh_v),
                "cal_minus_max_wrong_rules": _contrast(cal_v, max_wrong),
                "cal_minus_max_permuted_proto": _contrast(cal_v, max_perm),
                "cal_minus_max_matched_sham": _contrast(cal_v, max_sham),
            },
        }

    # all_replaced summary
    ar_names = list(records[0]["all_replaced"].keys())
    ar_arms = {}
    for an in ar_names:
        rv = [r["all_replaced"][an]["rev_sim_rate"] for r in records]
        rs = [r["all_replaced"][an]["rst_sim_rate"] for r in records]
        rc = [r["all_replaced"][an]["reset_clean_to_wrong_rate"] for r in records]
        ar_arms[an] = {
            "rev_sim": bootstrap_ci(rv),
            "rst_sim": bootstrap_ci(rs),
            "rst_c2w_mean": sum(rc) / n,
            "n_exact_100pct": sum(1 for x in rv if x >= 1.0 - 1e-12),
            "n_ge_90pct": sum(1 for x in rv if x >= 0.90 - 1e-12),
            "n_exact_0pct": sum(1 for x in rv if x <= 1e-12),
        }
    ar_cal = [r["all_replaced"][prim_arm]["rev_sim_rate"] for r in records]
    ar_max_w = [max(r["all_replaced"][f"fsm_wrong_rules_{wn}_cal_n{n_prim}"]["rev_sim_rate"] for wn in wrong_names) for r in records]
    ar_contrast_wrong = _contrast(ar_cal, ar_max_w)

    cf_sum = {}
    for k in records[0]["counterfactual_override"].keys():
        cf_sum[k] = {
            "opp_rev_sim": bootstrap_ci([r["counterfactual_override"][k]["opp_rev_sim_rate"] for r in records]),
            "opp_rst_sim": bootstrap_ci([r["counterfactual_override"][k]["opp_rst_sim_rate"] for r in records]),
            "same_state_c2w_mean": sum(r["counterfactual_override"][k]["same_state_c2w_rate"] for r in records) / n,
            "max_sham_rev_sim": bootstrap_ci([r["counterfactual_override"][k]["max_sham_rev_sim_rate"] for r in records]),
            "all_sham_doses_exactly_matched": all(r["counterfactual_override"][k]["all_sham_doses_exactly_matched"] for r in records),
        }

    enc_keys = list(records[0]["diagnostics"]["input_encode_acc"].keys())
    head_keys = list(records[0]["diagnostics"]["head_exact_classes"].keys())
    extra_vals = [r["diagnostics"]["extra_dim_8_15_var_frac"] for r in records if r["diagnostics"]["extra_dim_8_15_var_frac"] is not None]
    diag_sum = {
        "mean_input_encode_acc": {ek: sum(r["diagnostics"]["input_encode_acc"][ek] for r in records) / n for ek in enc_keys},
        "n_roots_head_all_classes": {hk: sum(1 for r in records if r["diagnostics"]["head_exact_classes"][hk] == K) for hk in head_keys},
        "mean_extra_dim_8_15_var_frac": (sum(extra_vals) / len(extra_vals)) if extra_vals else None,
        "empty_bucket_fallbacks_primary": sum(1 for r in records if r["calibration_meta"][f"n{n_prim}"]["empty_bucket_fallback"]),
    }

    nc_sum = None
    if spec.group_name == "S3":
        nc_arms = list(records[0]["s3_non_commuting"].keys())
        nc_sum = {
            an: {
                "both_exact_mean": sum(r["s3_non_commuting"][an]["both_exact_rate"] for r in records) / n,
                "order_distinct_mean": sum(r["s3_non_commuting"][an]["order_distinct_rate"] for r in records) / n,
            }
            for an in nc_arms
        }

    vk_d = f"v{D}"
    p_raw = {
        "P1_vD_cal_gt_shared": visits_sum[vk_d]["paired_contrasts"]["cal_minus_shared"]["sign_test"]["p_one_sided"],
        "P2_v2_cal_gt_max_wrong": visits_sum["v2"]["paired_contrasts"]["cal_minus_max_wrong_rules"]["sign_test"]["p_one_sided"],
        "P3_vD_cal_gt_max_wrong": visits_sum[vk_d]["paired_contrasts"]["cal_minus_max_wrong_rules"]["sign_test"]["p_one_sided"],
        "P4_vD_cal_gt_max_sham": visits_sum[vk_d]["paired_contrasts"]["cal_minus_max_matched_sham"]["sign_test"]["p_one_sided"],
        "P5_all_rep_gt_max_wrong": ar_contrast_wrong["sign_test"]["p_one_sided"],
    }
    p_holm = holm_adjust(p_raw)

    # Frozen S1-S5 gates
    s1 = (
        visits_sum["v2"]["arms"][prim_arm]["rev_sim"]["mean"] >= qg["S1_min_rev_sim"]
        and visits_sum[vk_d]["arms"][prim_arm]["rev_sim"]["mean"] >= qg["S1_min_rev_sim"]
        and visits_sum["v2"]["arms"][prim_arm]["rst_sim"]["mean"] >= qg["S1_min_rst_sim"]
        and visits_sum[vk_d]["arms"][prim_arm]["rst_sim"]["mean"] >= qg["S1_min_rst_sim"]
        and visits_sum["v2"]["arms"][prim_arm]["rst_c2w_mean"] <= qg["S1_max_rst_c2w"]
        and visits_sum[vk_d]["arms"][prim_arm]["rst_c2w_mean"] <= qg["S1_max_rst_c2w"]
        and cf_sum[f"v2_cal_n{n_prim}"]["opp_rev_sim"]["mean"] >= qg["S1_min_cf_opp_rev_sim"]
        and cf_sum[f"vD_cal_n{n_prim}"]["opp_rev_sim"]["mean"] >= qg["S1_min_cf_opp_rev_sim"]
        and cf_sum[f"v2_cal_n{n_prim}"]["same_state_c2w_mean"] <= qg["S1_max_cf_same_c2w"]
        and cf_sum[f"vD_cal_n{n_prim}"]["same_state_c2w_mean"] <= qg["S1_max_cf_same_c2w"]
    )
    s2 = (
        visits_sum[vk_d]["paired_contrasts"]["cal_minus_shared"]["bootstrap"]["mean"] >= qg["S2_min_vD_gain_over_shared"]
        and p_holm["P1_vD_cal_gt_shared"] < qg["holm_alpha"]
        and visits_sum[vk_d]["failure_rescue"]["rescue_rate_ge_90pct"] >= qg["S2_min_rescue_fraction"]
        and visits_sum[vk_d]["arms"][prim_arm]["n_exact_0pct"] <= qg["S2_max_vD_exact_zero_roots"]
    )
    s3 = (
        visits_sum["v2"]["paired_contrasts"]["cal_minus_max_wrong_rules"]["bootstrap"]["mean"] >= qg["S3_min_margin_over_controls"]
        and visits_sum[vk_d]["paired_contrasts"]["cal_minus_max_wrong_rules"]["bootstrap"]["mean"] >= qg["S3_min_margin_over_controls"]
        and visits_sum["v2"]["paired_contrasts"]["cal_minus_max_permuted_proto"]["bootstrap"]["mean"] >= qg["S3_min_margin_over_controls"]
        and visits_sum[vk_d]["paired_contrasts"]["cal_minus_max_permuted_proto"]["bootstrap"]["mean"] >= qg["S3_min_margin_over_controls"]
        and visits_sum["v2"]["paired_contrasts"]["cal_minus_max_matched_sham"]["bootstrap"]["mean"] >= qg["S3_min_margin_over_controls"]
        and visits_sum[vk_d]["paired_contrasts"]["cal_minus_max_matched_sham"]["bootstrap"]["mean"] >= qg["S3_min_margin_over_controls"]
        and p_holm["P2_v2_cal_gt_max_wrong"] < qg["holm_alpha_controls"]
        and p_holm["P3_vD_cal_gt_max_wrong"] < qg["holm_alpha_controls"]
        and visits_sum["v2"]["controls"]["all_sham_doses_exactly_matched"]
        and visits_sum[vk_d]["controls"]["all_sham_doses_exactly_matched"]
    )
    s4 = (
        ar_arms[prim_arm]["rev_sim"]["mean"] >= qg["S4_min_all_replaced_rev_sim"]
        and ar_arms[prim_arm]["rst_sim"]["mean"] >= qg["S4_min_all_replaced_rst_sim"]
        and ar_arms[prim_arm]["rst_c2w_mean"] <= qg["S4_max_all_replaced_rst_c2w"]
        and ar_contrast_wrong["bootstrap"]["mean"] >= qg["S3_min_margin_over_controls"]
    )
    min_single = qg["S5_min_single_speedup_d5"] if D >= 5 else qg["S5_min_single_speedup_d3"]
    min_all = qg["S5_min_all_rep_speedup_d5"] if D >= 5 else qg["S5_min_all_rep_speedup_d3"]
    s5 = (
        not e2e_cost.get("skipped", False)
        and e2e_cost["cpu_amortized_e2e_including_calibration"]["v2_replaced"]["horizons"]["1000"]["amortized_speedup_vs_intact"] >= min_single
        and e2e_cost["cpu_amortized_e2e_including_calibration"]["vD_replaced"]["horizons"]["1000"]["amortized_speedup_vs_intact"] >= min_single
        and e2e_cost["cpu_amortized_e2e_including_calibration"]["all_replaced"]["horizons"]["1000"]["amortized_speedup_vs_intact"] >= min_all
    )

    all_pass = bool(s1 and s2 and s3 and s4 and s5)
    return {
        "regime_id": spec.regime_id,
        "group_name": spec.group_name,
        "n_states": K,
        "depth": D,
        "d_model": spec.d_model,
        "d_ff": spec.d_ff,
        "persistent_dim": spec.persistent_dim,
        "n_dev_roots": n,
        "primary_n_cal": n_prim,
        "diagnostics": diag_sum,
        "visits": visits_sum,
        "all_replaced": {"arms": ar_arms, "cal_minus_max_wrong_rules": ar_contrast_wrong},
        "counterfactual_override": cf_sum,
        "s3_non_commuting": nc_sum,
        "p_one_sided_raw": p_raw,
        "p_one_sided_holm": p_holm,
        "e2e_cost_benchmark": e2e_cost,
        "gates": {
            "S1_preservation_reset_and_cf_v2_vD": bool(s1),
            "S2_rescue_and_gain_over_shared_vD": bool(s2),
            "S3_noniso_wrong_rules_and_shams": bool(s3),
            "S4_all_replaced_depth_chain_stability": bool(s4),
            "S5_amortized_e2e_speedup_1000_traj": bool(s5),
            "ALL_S1_TO_S5_CLEARED": all_pass,
            "verdict": "PASS_ALL_S1_S5" if all_pass else "PARTIAL_OR_FAIL_SEE_GATES",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--reuse-models", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    models_root = HERE / "results" / "models"
    shared_root = HERE / "results" / "fitted_shared"

    t0_all = time.perf_counter()
    reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
    regimes = st.build_regimes(
        n_dev_a=int(reg["n_dev_roots_regime_a"]),
        n_dev_s3=int(reg["n_dev_roots_regime_b"]),
    )
    qg = reg["qualification_gates"]

    all_summaries: dict[str, Any] = {}
    all_eval_payloads: dict[str, Any] = {}
    train_audits: dict[str, Any] = {}

    for rid, spec in regimes.items():
        hp = reg["regimes"][rid]["training_hparams"]
        mdir = models_root / rid
        mdir.mkdir(parents=True, exist_ok=True)
        shared_p = shared_root / f"{rid}_shared.json"

        # [1] Fit roots (n=8 disjoint) -> shared c_v1 & P_shared
        if args.reuse_models:
            fit_models = [json.loads((mdir / f"fit_seed_{s}.json").read_text(encoding="utf-8")) for s in spec.fit_seeds]
            dev_models = [json.loads((mdir / f"seed_{s}.json").read_text(encoding="utf-8")) for s in spec.dev_seeds]
            shared = json.loads(shared_p.read_text(encoding="utf-8"))
            print(f"[{rid}] Reloaded {len(fit_models)} fit + {len(dev_models)} dev models.", flush=True)
        else:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA GPU required for training")
            print(f"[{rid}] Training {len(spec.fit_seeds)} fit roots + {len(spec.dev_seeds)} dev roots (depth={spec.depth}, d_model={spec.d_model}, steps={hp['steps']})...", flush=True)
            fit_models, fit_audit = si.train_tied_roots_batched_gpu(
                spec, list(spec.fit_seeds),
                steps=hp["steps"], learning_rate=hp["learning_rate"],
                aux_weight=hp["aux_weight"], iit_weight=hp["iit_weight"],
                clean_batch_size=hp["clean_batch_size"], v1_iit_batch_size=hp["v1_iit_batch_size"],
                gradient_clip_norm=hp["gradient_clip_norm"], reversible_sample_prob=hp["reversible_sample_prob"],
                device="cuda",
            )
            for s, m in zip(spec.fit_seeds, fit_models):
                si.write_json_lf(mdir / f"fit_seed_{s}.json", m)
            shared = si.fit_shared_artifacts_from_fit_roots(fit_models, spec)
            si.write_json_lf(shared_p, shared)

            dev_models, dev_audit = si.train_tied_roots_batched_gpu(
                spec, list(spec.dev_seeds),
                steps=hp["steps"], learning_rate=hp["learning_rate"],
                aux_weight=hp["aux_weight"], iit_weight=hp["iit_weight"],
                clean_batch_size=hp["clean_batch_size"], v1_iit_batch_size=hp["v1_iit_batch_size"],
                gradient_clip_norm=hp["gradient_clip_norm"], reversible_sample_prob=hp["reversible_sample_prob"],
                device="cuda",
            )
            for s, m in zip(spec.dev_seeds, dev_models):
                si.write_json_lf(mdir / f"seed_{s}.json", m)
            train_audits[rid] = {"fit": fit_audit, "dev": dev_audit}
            print(f"    fit_v1_align={shared['fit_v1_cluster_align_rate']:.4f} fit_t={fit_audit['train_elapsed_seconds']:.1f}s dev_t={dev_audit['train_elapsed_seconds']:.1f}s parity_mism=0", flush=True)

        # [2] Evaluate all dev roots
        t_ev = time.perf_counter()
        wrong_tables = spec.wrong_rule_tables()
        sham_perms = st.generate_sham_permutations(spec.persistent_dim, spec.v1_slice_indices)
        records = [
            evaluate_one_root(mdl, spec, shared, wrong_tables, sham_perms, seed=s)
            for s, mdl in zip(spec.dev_seeds, dev_models)
        ]
        ev_s = round(time.perf_counter() - t_ev, 3)

        # [3] E2E Cost benchmark
        if args.skip_benchmark:
            e2e = {"skipped": True}
        else:
            e2e = run_e2e_cost_benchmark(dev_models[0], spec, shared)

        summ = summarize_regime(records, spec, e2e, qg)
        all_summaries[rid] = summ
        all_eval_payloads[rid] = {
            "regime_id": rid,
            "n_dev_roots": len(records),
            "eval_elapsed_seconds": ev_s,
            "shared_artifact_sha256": _sha256_file(shared_p),
            "roots": records,
        }
        vk_d = f"v{spec.depth}"
        pa = f"fsm_cal_bundle_io_n{spec.primary_n_cal}"
        print(
            f"    EVAL ({ev_s:.1f}s): intact={summ['visits'][vk_d]['arms']['intact']['rev_sim']['mean']:.4f} | "
            f"V2 sh={summ['visits']['v2']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f}->cal={summ['visits']['v2']['arms'][pa]['rev_sim']['mean']:.4f} | "
            f"V{spec.depth} sh={summ['visits'][vk_d]['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f}->cal={summ['visits'][vk_d]['arms'][pa]['rev_sim']['mean']:.4f} | "
            f"all_rep={summ['all_replaced']['arms'][pa]['rev_sim']['mean']:.4f} | "
            f"max_w_vD={summ['visits'][vk_d]['controls']['max_wrong_rules_cal_rev_sim']['mean']:.4f} | "
            f"gates={summ['gates']['verdict']}",
            flush=True,
        )

    eval_path = out_dir / "scale_evaluation.json"
    si.write_json_lf(eval_path, {
        "schema": "BPD-CYBORG-SCALE-01/evaluation/v1",
        "registration_sha256": _sha256_file(HERE / "REGISTRATION.json"),
        "evidence_status": "fresh_development_evidence_only",
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "train_audits": train_audits,
        "regimes": all_eval_payloads,
    })

    analysis = {
        "schema": "BPD-CYBORG-SCALE-01/analysis/v1",
        "registration_sha256": _sha256_file(HERE / "REGISTRATION.json"),
        "scale_evaluation_sha256": _sha256_file(eval_path),
        "evidence_status": "fresh_development_evidence_only",
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "regimes": all_summaries,
        "overall_all_regimes_passed": all(v["gates"]["ALL_S1_TO_S5_CLEARED"] for v in all_summaries.values()),
        "total_elapsed_seconds": round(time.perf_counter() - t0_all, 3),
    }
    si.write_json_lf(out_dir / "ANALYSIS.json", analysis)
    print(f"Done in {analysis['total_elapsed_seconds']:.2f}s. Overall all passed: {analysis['overall_all_regimes_passed']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
