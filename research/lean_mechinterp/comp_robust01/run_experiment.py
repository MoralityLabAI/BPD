"""Run BPD-COMP-ROBUST-01: dose-matched width vs complement-perturbation robustness & fake-target suite.

CPU-only exact integer evaluation over saved public synthetic LVMI-02 development roots [101..112].
Zero training, zero downloads, zero GPU, zero sealed data, zero modifications to lvmi02/.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

COMP_DIR = Path(__file__).resolve().parent
LVMI_DIR = COMP_DIR.parent / "lvmi02"
if str(COMP_DIR) not in sys.path:
    sys.path.insert(0, str(COMP_DIR))
if str(LVMI_DIR) not in sys.path:
    sys.path.insert(0, str(LVMI_DIR))

import core  # noqa: E402
from model import persistent_state_radius_sq, visit1_state, visit2_state  # noqa: E402
from task import (  # noqa: E402
    DEV_OPS,
    DEV_RESET_OPS,
    DEV_REVERSIBLE_OPS,
    V1_ALT_4,
    V1_CANONICAL_4,
    V2_RECIPIENTS,
    apply_op,
    v1_state_of,
    v2_donor_index_for_state,
    v2_state_of,
)
from transport import (  # noqa: E402
    PERSISTENT_DIM,
    apply_upstream_bundle,
    flatten_persistent,
    l2_sq,
    raw_shift_delta24,
    transport_int_delta24,
    visit1_narrow_delta,
)

DEV_SEEDS = list(range(101, 113))
ARCHITECTURES = ("tied", "untied")


def _load_model(arch: str, seed: int) -> dict[str, Any]:
    path = LVMI_DIR / "results" / "development" / arch / "v1_causal_iit" / f"seed_{seed}" / "final" / "model.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_transport(arch: str) -> dict[str, Any]:
    path = LVMI_DIR / "results" / "transport_fit" / f"{arch}_transport_map.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _model_sha256(mdl: dict[str, Any]) -> str:
    canonical = json.dumps(mdl, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _build_pair_context(mdl: dict[str, Any], fmdl: core.FastIntModel) -> dict[str, Any]:
    v1_canon = [visit1_state(mdl, p) for p in V1_CANONICAL_4]
    v1_alt_4 = [visit1_state(mdl, p) for p in V1_ALT_4]
    v1_for_r = [visit1_state(mdl, (p[0], p[1], p[2])) for p in V2_RECIPIENTS]
    v2_all = [visit2_state(mdl, p) for p in V2_RECIPIENTS]

    v1_arr_r = np.asarray(v1_for_r, dtype=np.int64)
    v2_arr_r = np.asarray(v2_all, dtype=np.int64)
    v1_rad_r = np.asarray([math.sqrt(persistent_state_radius_sq(s)) for s in v1_for_r], dtype=np.float64)
    v2_rad_r = np.asarray([math.sqrt(persistent_state_radius_sq(s)) for s in v2_all], dtype=np.float64)

    # Clean baseline on 16 recipients
    clean_dev_lg = fmdl.v2_to_dev_logits(v2_arr_r)  # (16, 6, 4)
    clean_dev_preds = np.argmax(clean_dev_lg, axis=-1)  # (16, 6)
    clean_targets = np.asarray([[apply_op(v2_state_of(p), op) for op in DEV_OPS] for p in V2_RECIPIENTS], dtype=np.int64)
    clean_ok_mat = clean_dev_preds == clean_targets  # (16, 6)
    clean_rev_ok_r = np.all(clean_ok_mat[:, :4], axis=-1)  # (16,)
    clean_rst_ok_r = np.all(clean_ok_mat[:, 4:], axis=-1)  # (16,)

    opp_pairs = [
        (r_idx, s_star)
        for r_idx, p2 in enumerate(V2_RECIPIENTS)
        for s_star in range(4)
        if s_star != v2_state_of(p2)
    ]
    same_pairs = [(r_idx, v2_state_of(p2)) for r_idx, p2 in enumerate(V2_RECIPIENTS)]

    def _pack_pairs(pairs: list[tuple[int, int]]) -> dict[str, Any]:
        r_indices = [r for r, _ in pairs]
        s_stars = [s for _, s in pairs]
        v1_base = np.asarray([v1_for_r[r] for r in r_indices], dtype=np.int64)
        v1_alt = np.asarray([
            v1_canon[(v1_state_of((V2_RECIPIENTS[r][0], V2_RECIPIENTS[r][1], V2_RECIPIENTS[r][2])) + 2) % 4]
            for r in r_indices
        ], dtype=np.int64)
        v2_base = np.asarray([v2_all[r] for r in r_indices], dtype=np.int64)
        v2_alt = np.asarray([
            v2_all[v2_donor_index_for_state((v2_state_of(V2_RECIPIENTS[r]) + 2) % 4, r)]
            for r in r_indices
        ], dtype=np.int64)
        op2_embs = np.stack([fmdl.op_embs[V2_RECIPIENTS[r][3]] for r in r_indices], axis=0)
        rev_targets = core.build_target_tuples("real_target", s_stars)
        rst_targets = np.asarray([[apply_op(s, op) for op in DEV_RESET_OPS] for s in s_stars], dtype=np.int64)
        v1_rads = np.asarray([v1_rad_r[r] for r in r_indices], dtype=np.float64)
        v2_rads = np.asarray([v2_rad_r[r] for r in r_indices], dtype=np.float64)
        clean_rst_ok_pair = clean_ok_mat[r_indices, 4:]  # (N, 2)
        clean_rev_ok_pair = clean_rev_ok_r[r_indices]    # (N,)
        return {
            "pairs": pairs,
            "r_indices": r_indices,
            "s_stars": s_stars,
            "v1_base": v1_base,
            "v1_alt": v1_alt,
            "v2_base": v2_base,
            "v2_alt": v2_alt,
            "op2_embs": op2_embs,
            "rev_targets": rev_targets,
            "rst_targets": rst_targets,
            "v1_rads": v1_rads,
            "v2_rads": v2_rads,
            "clean_rst_ok_pair": clean_rst_ok_pair,
            "clean_rev_ok_pair": clean_rev_ok_pair,
        }

    return {
        "v1_canon": v1_canon,
        "v1_alt_4": v1_alt_4,
        "v1_for_r": v1_for_r,
        "v2_all": v2_all,
        "v1_rad_r": v1_rad_r,
        "v2_rad_r": v2_rad_r,
        "clean_ok_mat": clean_ok_mat,
        "clean_rev_ok_r": clean_rev_ok_r,
        "clean_rst_ok_r": clean_rst_ok_r,
        "opp": _pack_pairs(opp_pairs),
        "same": _pack_pairs(same_pairs),
    }


def _score_fixed_v2_arm(
    fmdl: core.FastIntModel,
    pack: dict[str, Any],
    deltas24: list[list[int]],
    dose_metas: list[dict[str, Any]] | None = None,
    *,
    is_same_state: bool = False,
) -> dict[str, Any]:
    d_arr = np.asarray(deltas24, dtype=np.int64)
    h2_ed = core.persistent_to_state_batch(pack["v2_base"], d_arr)
    dev_lg = fmdl.v2_to_dev_logits(h2_ed)  # (N, 6, 4)
    dev_preds = np.argmax(dev_lg, axis=-1)
    rev_ok_mat = dev_preds[:, :4] == pack["rev_targets"]
    rst_ok_mat = dev_preds[:, 4:] == pack["rst_targets"]
    rev_sim = np.all(rev_ok_mat, axis=-1)
    rst_sim = np.all(rst_ok_mat, axis=-1)

    n = len(deltas24)
    l2_sq_arr = np.sum(d_arr * d_arr, axis=-1)
    l2_arr = np.sqrt(l2_sq_arr.astype(np.float64))
    rel_dose = l2_arr / np.maximum(1.0, pack["v2_rads"])

    # Clean-to-wrong reset corruption
    clean_rst = pack["clean_rst_ok_pair"]
    rst_denom = int(np.sum(clean_rst))
    rst_corrupt = int(np.sum(clean_rst & (~rst_ok_mat)))

    # Clean-to-wrong rev_sim corruption (meaningful on same-state / clean controls)
    clean_rev = pack["clean_rev_ok_pair"]
    rev_denom = int(np.sum(clean_rev))
    rev_corrupt = int(np.sum(clean_rev & (~rev_sim)))

    res: dict[str, Any] = {
        "n_pairs": n,
        "rev_sim_correct": int(np.sum(rev_sim)),
        "rev_sim_rate": float(np.mean(rev_sim)),
        "rst_sim_correct": int(np.sum(rst_sim)),
        "rst_sim_rate": float(np.mean(rst_sim)),
        "clean_to_wrong_rst_corruption": float(rst_corrupt / rst_denom) if rst_denom > 0 else 0.0,
        "v1_delta_l2_mean": 0.0,
        "v2_delta_l2_mean": float(np.mean(l2_arr)),
        "total_delta_l2_mean": float(np.mean(l2_arr)),
        "clean_v1_radius_mean": float(np.mean(pack["v1_rads"])),
        "clean_v2_radius_mean": float(np.mean(pack["v2_rads"])),
        "rel_dose_v2_mean": float(np.mean(rel_dose)),
        "nonzero_delivery_rate": float(np.mean(l2_sq_arr > 0)),
    }
    if is_same_state:
        res["same_state_clean_to_wrong_rev_corruption"] = float(rev_corrupt / rev_denom) if rev_denom > 0 else 0.0
    if dose_metas is not None:
        res["dose_matching"] = {
            "n_feasible": sum(1 for m in dose_metas if m["feasible"]),
            "n_infeasible": sum(1 for m in dose_metas if not m["feasible"]),
            "n_exact_l2_sq": sum(1 for m in dose_metas if m["exact_l2_sq_match"]),
            "n_within_tolerance": sum(1 for m in dose_metas if m["within_tolerance"]),
            "n_tolerance_failures": sum(1 for m in dose_metas if not m["within_tolerance"]),
            "mean_abs_l2_err": float(np.mean([m["abs_l2_err"] for m in dose_metas])),
            "max_abs_l2_err": float(np.max([m["abs_l2_err"] for m in dose_metas])),
            "mean_rel_l2_err": float(np.mean([m["rel_l2_err"] for m in dose_metas])),
            "max_rel_l2_err": float(np.max([m["rel_l2_err"] for m in dose_metas])),
        }
    return res


def run_baseline_reproduction() -> dict[str, Any]:
    """Verify bit-exact reproduction of all 24 saved LVMI-02 development checkpoints before new readouts."""
    dev_sum = json.loads((LVMI_DIR / "results" / "development_summary.json").read_text(encoding="utf-8"))
    by_key = {(r["architecture"], r["treatment"], r["seed"]): r for r in dev_sum["roots"]}

    receipt: dict[str, Any] = {
        "schema": "BPD-COMP-ROBUST-01/baseline-repro/v1",
        "source_commit": "2aeb7e100130a404a17641c2dfd9247430383314",
        "all_exact_match": True,
        "architectures": {},
    }
    for arch in ARCHITECTURES:
        tmap = _load_transport(arch)
        m_int = tmap["m_int"]
        raw_rates, trans_rates, bun_rates, clean_rates = [], [], [], []
        root_checks = []
        for seed in DEV_SEEDS:
            mdl = _load_model(arch, seed)
            fmdl = core.FastIntModel(mdl)
            ctx = _build_pair_context(mdl, fmdl)
            ref_ev = by_key[(arch, "v1_causal_iit", seed)]["evaluation"]
            assert _model_sha256(mdl) == ref_ev["model_sha256"], f"model sha mismatch {arch} {seed}"

            # Compute exact baseline raw, transport, bundle_v2
            v1_c = ctx["v1_canon"]
            v2_all = ctx["v2_all"]
            raw_d, trans_d, bun_d = [], [], []
            for r_idx, s_star in ctx["opp"]["pairs"]:
                s2 = v2_state_of(V2_RECIPIENTS[r_idx])
                d2 = visit1_narrow_delta(v1_c, s2, s_star)
                raw_d.append(raw_shift_delta24(d2))
                trans_d.append(transport_int_delta24(d2, m_int, mdl["scale"]))
                d_idx = v2_donor_index_for_state(s_star, r_idx)
                _, db = apply_upstream_bundle(v2_all[r_idx], v2_all[d_idx])
                bun_d.append(db)

            r_raw = _score_fixed_v2_arm(fmdl, ctx["opp"], raw_d)
            r_tr = _score_fixed_v2_arm(fmdl, ctx["opp"], trans_d)
            r_bun = _score_fixed_v2_arm(fmdl, ctx["opp"], bun_d)

            clean_acc = float(np.mean(ctx["clean_ok_mat"]))
            assert abs(clean_acc - ref_ev["clean_baseline"]["overall_acc"]) < 1e-12
            assert r_raw["rev_sim_correct"] == ref_ev["arms"]["raw_shift"]["rev_sim_correct"]
            assert r_tr["rev_sim_correct"] == ref_ev["arms"]["transported_shift_int"]["rev_sim_correct"]
            assert r_bun["rev_sim_correct"] == ref_ev["arms"]["upstream_bundle_v2_donor"]["rev_sim_correct"]
            assert abs(r_raw["v2_delta_l2_mean"] - ref_ev["arms"]["raw_shift"]["mean_delta_l2"]) < 1e-9
            assert abs(r_tr["v2_delta_l2_mean"] - ref_ev["arms"]["transported_shift_int"]["mean_delta_l2"]) < 1e-9
            assert abs(r_bun["v2_delta_l2_mean"] - ref_ev["arms"]["upstream_bundle_v2_donor"]["mean_delta_l2"]) < 1e-9

            clean_rates.append(clean_acc)
            raw_rates.append(r_raw["rev_sim_rate"])
            trans_rates.append(r_tr["rev_sim_rate"])
            bun_rates.append(r_bun["rev_sim_rate"])
            root_checks.append({
                "seed": seed,
                "model_sha256": ref_ev["model_sha256"],
                "clean_acc": clean_acc,
                "raw_rev_sim": r_raw["rev_sim_rate"],
                "trans_rev_sim": r_tr["rev_sim_rate"],
                "bundle_v2_rev_sim": r_bun["rev_sim_rate"],
                "exact_match": True,
            })

        receipt["architectures"][arch] = {
            "n_roots": len(DEV_SEEDS),
            "mean_clean_acc": float(np.mean(clean_rates)),
            "mean_raw_rev_sim": float(np.mean(raw_rates)),
            "mean_trans_rev_sim": float(np.mean(trans_rates)),
            "mean_bundle_v2_rev_sim": float(np.mean(bun_rates)),
            "roots": root_checks,
        }
    return receipt


def _construct_all_arm_deltas(
    mdl: dict[str, Any],
    tmap: dict[str, Any],
    ctx: dict[str, Any],
    arch: str,
    seed: int,
) -> tuple[dict[str, list[list[int]]], dict[str, list[dict[str, Any]] | None], dict[str, list[list[int]]]]:
    """Build exact integer delta24 lists for every preregistered arm in Modules A & B."""
    v1_c = ctx["v1_canon"]
    v1_a = ctx["v1_alt_4"]
    v2_all = ctx["v2_all"]
    m_int = tmap["m_int"]
    scale = mdl["scale"]

    opp_deltas: dict[str, list[list[int]]] = {
        k: [] for k in (
            "v2_narrow_2d",
            "v2_qtok_8d_at_narrow_dose",
            "v2_mid_16d_at_narrow_dose",
            "v2_broad_24d_at_narrow_dose",
            "v2_narrow_2d_at_broad_dose",
            "v2_qtok_8d_at_broad_dose",
            "v2_mid_16d_at_broad_dose",
            "v2_broad_24d_full_diagnostic",
            "v2_random_at_narrow_dose",
            "v2_random_at_broad_dose",
            "cv_raw_2d",
            "cv_transported_24d",
            "cv_transported_24d_at_raw_dose",
            "cv_raw_2d_at_trans_dose",
            "cv_bundle_v1_at_raw_dose",
            "cv_bundle_v1_full_diagnostic",
        )
    }
    # 4 exact-dose matched random writes at narrow dose for EvalMath sham calibration
    for k in range(4):
        opp_deltas[f"v2_narrow_sham_{k}"] = []

    dose_metas: dict[str, list[dict[str, Any]] | None] = {k: None for k in opp_deltas}
    for k in (
        "v2_qtok_8d_at_narrow_dose",
        "v2_mid_16d_at_narrow_dose",
        "v2_broad_24d_at_narrow_dose",
        "v2_narrow_2d_at_broad_dose",
        "v2_qtok_8d_at_broad_dose",
        "v2_mid_16d_at_broad_dose",
        "cv_transported_24d_at_raw_dose",
        "cv_raw_2d_at_trans_dose",
        "cv_bundle_v1_at_raw_dose",
    ):
        dose_metas[k] = []

    arch_tag = 1 if arch == "tied" else 2
    rng_nar = random.Random(20261000 + arch_tag * 1000 + seed)
    rng_brd = random.Random(20262000 + arch_tag * 1000 + seed)
    rng_shams = [random.Random(20263000 + k * 10000 + arch_tag * 1000 + seed) for k in range(4)]

    for r_idx, s_star in ctx["opp"]["pairs"]:
        s2 = v2_state_of(V2_RECIPIENTS[r_idx])
        d_idx = v2_donor_index_for_state(s_star, r_idx)
        base = v2_all[r_idx]
        donor_v2 = v2_all[d_idx]

        _, d_narrow = apply_upstream_bundle(base, donor_v2, ("query_subspace",))
        _, d_qtok = apply_upstream_bundle(base, donor_v2, ("query_subspace", "query_complement"))
        _, d_mid = apply_upstream_bundle(base, donor_v2, ("query_subspace", "query_complement", "token_0"))
        _, d_broad = apply_upstream_bundle(base, donor_v2, ("query_subspace", "query_complement", "token_0", "token_1"))

        t_narrow = l2_sq(d_narrow)
        t_broad = l2_sq(d_broad)

        opp_deltas["v2_narrow_2d"].append(d_narrow)
        d_qt_n, m_qt_n = core.match_integer_dose(d_qtok, core.SUPPORTS_V2["qtok_8d"], t_narrow)
        d_m_n, m_m_n = core.match_integer_dose(d_mid, core.SUPPORTS_V2["mid_16d"], t_narrow)
        d_b_n, m_b_n = core.match_integer_dose(d_broad, core.SUPPORTS_V2["broad_24d"], t_narrow)
        opp_deltas["v2_qtok_8d_at_narrow_dose"].append(d_qt_n)
        dose_metas["v2_qtok_8d_at_narrow_dose"].append(m_qt_n)
        opp_deltas["v2_mid_16d_at_narrow_dose"].append(d_m_n)
        dose_metas["v2_mid_16d_at_narrow_dose"].append(m_m_n)
        opp_deltas["v2_broad_24d_at_narrow_dose"].append(d_b_n)
        dose_metas["v2_broad_24d_at_narrow_dose"].append(m_b_n)

        d_n_b, m_n_b = core.match_integer_dose(d_narrow, core.SUPPORTS_V2["narrow_2d"], t_broad)
        d_qt_b, m_qt_b = core.match_integer_dose(d_qtok, core.SUPPORTS_V2["qtok_8d"], t_broad)
        d_m_b, m_m_b = core.match_integer_dose(d_mid, core.SUPPORTS_V2["mid_16d"], t_broad)
        opp_deltas["v2_narrow_2d_at_broad_dose"].append(d_n_b)
        dose_metas["v2_narrow_2d_at_broad_dose"].append(m_n_b)
        opp_deltas["v2_qtok_8d_at_broad_dose"].append(d_qt_b)
        dose_metas["v2_qtok_8d_at_broad_dose"].append(m_qt_b)
        opp_deltas["v2_mid_16d_at_broad_dose"].append(d_m_b)
        dose_metas["v2_mid_16d_at_broad_dose"].append(m_m_b)
        opp_deltas["v2_broad_24d_full_diagnostic"].append(d_broad)

        opp_deltas["v2_random_at_narrow_dose"].append(core.matched_random_on_support(PERSISTENT_DIM, t_narrow, rng_nar))
        opp_deltas["v2_random_at_broad_dose"].append(core.matched_random_on_support(PERSISTENT_DIM, t_broad, rng_brd))
        for k in range(4):
            opp_deltas[f"v2_narrow_sham_{k}"].append(core.matched_random_on_support(PERSISTENT_DIM, t_narrow, rng_shams[k]))

        # Cross-visit (V1 -> V2) arms strictly separate
        d2_v1 = visit1_narrow_delta(v1_c, s2, s_star)
        d_raw = raw_shift_delta24(d2_v1)
        d_tr = transport_int_delta24(d2_v1, m_int, scale)
        _, d_bv1 = apply_upstream_bundle(base, v1_c[s_star])
        t_raw = l2_sq(d_raw)
        t_tr = l2_sq(d_tr)

        opp_deltas["cv_raw_2d"].append(d_raw)
        opp_deltas["cv_transported_24d"].append(d_tr)
        d_tr_r, m_tr_r = core.match_integer_dose(d_tr, core.SUPPORTS_V2["broad_24d"], t_raw)
        d_r_tr, m_r_tr = core.match_integer_dose(d_raw, core.SUPPORTS_V2["narrow_2d"], t_tr)
        d_bv1_r, m_bv1_r = core.match_integer_dose(d_bv1, core.SUPPORTS_V2["broad_24d"], t_raw)
        opp_deltas["cv_transported_24d_at_raw_dose"].append(d_tr_r)
        dose_metas["cv_transported_24d_at_raw_dose"].append(m_tr_r)
        opp_deltas["cv_raw_2d_at_trans_dose"].append(d_r_tr)
        dose_metas["cv_raw_2d_at_trans_dose"].append(m_r_tr)
        opp_deltas["cv_bundle_v1_at_raw_dose"].append(d_bv1_r)
        dose_metas["cv_bundle_v1_at_raw_dose"].append(m_bv1_r)
        opp_deltas["cv_bundle_v1_full_diagnostic"].append(d_bv1)

    # Same-state controls
    same_deltas: dict[str, list[list[int]]] = {
        "v2_narrow_2d_same_state": [],
        "v2_broad_24d_at_narrow_same_state": [],
        "v2_broad_24d_full_same_state": [],
        "clean_untouched": [[0] * PERSISTENT_DIM for _ in ctx["same"]["pairs"]],
    }
    for r_idx, s2 in ctx["same"]["pairs"]:
        d_idx = v2_donor_index_for_state(s2, r_idx)
        base = v2_all[r_idx]
        donor = v2_all[d_idx]
        _, dn = apply_upstream_bundle(base, donor, ("query_subspace",))
        _, db = apply_upstream_bundle(base, donor, ("query_subspace", "query_complement", "token_0", "token_1"))
        db_n, _ = core.match_integer_dose(db, core.SUPPORTS_V2["broad_24d"], l2_sq(dn))
        same_deltas["v2_narrow_2d_same_state"].append(dn)
        same_deltas["v2_broad_24d_at_narrow_same_state"].append(db_n)
        same_deltas["v2_broad_24d_full_same_state"].append(db)

    return opp_deltas, dose_metas, same_deltas


def _eval_comp_random_and_shuffled(
    fmdl: core.FastIntModel,
    pack: dict[str, Any],
    v1_for_r: list[list[list[int]]],
    v2_all: list[list[list[int]]],
    edit_d24_arr: np.ndarray,
    edit_support_v2: tuple[int, ...],
    b_comp_sq_arr: np.ndarray,
    scope: str,
    *,
    base_seed_rand: int,
    base_seed_shuf: int,
    n_draws: int = 4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate exact L2^2 matched random and shuffled complement controls over active unedited coords."""
    n = len(pack["pairs"])
    v1_coords, v2_coords = core.active_complement_coords(edit_support_v2, scope)
    d1, d2 = len(v1_coords), len(v2_coords)
    d_act = d1 + d2

    if d_act == 0 or int(np.max(b_comp_sq_arr)) == 0:
        h2_ed = core.persistent_to_state_batch(pack["v2_base"], edit_d24_arr)
        rev_ok = np.all(np.argmax(fmdl.v2_to_rev_logits(h2_ed), axis=-1) == pack["rev_targets"], axis=-1)
        rst_ok = np.all(np.argmax(fmdl.v2_to_rst_logits(h2_ed), axis=-1) == pack["rst_targets"], axis=-1)
        clean_rst = pack["clean_rst_ok_pair"]
        rst_ok_mat = np.argmax(fmdl.v2_to_rst_logits(h2_ed), axis=-1) == pack["rst_targets"]
        rst_corrupt = float(np.sum(clean_rst & (~rst_ok_mat)) / max(1, int(np.sum(clean_rst))))
        clean_rev = pack["clean_rev_ok_pair"]
        rev_corrupt = float(np.sum(clean_rev & (~rev_ok)) / max(1, int(np.sum(clean_rev))))
        stub = {
            "n_draws": n_draws,
            "mean_rev_sim_rate": float(np.mean(rev_ok)),
            "worst_of_draws_rev_sim_rate": float(np.mean(rev_ok)),
            "mean_rst_sim_rate": float(np.mean(rst_ok)),
            "clean_to_wrong_rst_corruption": rst_corrupt,
            "clean_to_wrong_rev_corruption": rev_corrupt,
            "mean_c1_l2": 0.0,
            "mean_c2_l2": 0.0,
            "mean_total_comp_l2": 0.0,
            "exact_l2_sq_match_rate": 1.0,
        }
        return stub, dict(stub)

    v1_r_flat = [flatten_persistent(s) for s in v1_for_r]
    v2_r_flat = [flatten_persistent(s) for s in v2_all]

    def _run_draws(kind: str, seed0: int) -> dict[str, Any]:
        rng = random.Random(seed0)
        draw_rev_masks = []
        draw_rst_masks = []
        draw_rst_corrupts = []
        draw_rev_corrupts = []
        c1_l2s, c2_l2s, tot_l2s = [], [], []
        exact_matches = 0
        total_checked = 0

        for draw_idx in range(n_draws):
            c1 = np.zeros((n, PERSISTENT_DIM), dtype=np.int64)
            c2 = np.zeros((n, PERSISTENT_DIM), dtype=np.int64)
            for pi in range(n):
                t_sq = int(b_comp_sq_arr[pi])
                if kind == "random":
                    vec = core.matched_random_on_support(d_act, t_sq, rng)
                    if d1 > 0:
                        c1[pi, v1_coords] = vec[:d1]
                    if d2 > 0:
                        c2[pi, v2_coords] = vec[d1:]
                    exact_matches += 1
                    total_checked += 1
                else:
                    # Shuffled complement from a deranged other recipient prefix
                    r_idx = pack["r_indices"][pi]
                    other_r = (r_idx + 1 + ((draw_idx * 3 + pi) % (len(V2_RECIPIENTS) - 1))) % len(V2_RECIPIENTS)
                    raw_vec = []
                    for ci in v1_coords:
                        raw_vec.append(v1_r_flat[other_r][ci] - v1_r_flat[r_idx][ci])
                    for ci in v2_coords:
                        raw_vec.append(v2_r_flat[other_r][ci] - v2_r_flat[r_idx][ci])
                    # If zero diff (rare), advance other_r deterministically
                    tries = 0
                    while sum(v * v for v in raw_vec) == 0 and tries < len(V2_RECIPIENTS) - 1:
                        other_r = (other_r + 1) % len(V2_RECIPIENTS)
                        if other_r == r_idx:
                            other_r = (other_r + 1) % len(V2_RECIPIENTS)
                        raw_vec = [v1_r_flat[other_r][ci] - v1_r_flat[r_idx][ci] for ci in v1_coords] + [
                            v2_r_flat[other_r][ci] - v2_r_flat[r_idx][ci] for ci in v2_coords
                        ]
                        tries += 1
                    # Match target L2^2 using exact greedy sphere projection over d_act coords
                    # (reuse match_integer_dose logic generalized to d_act)
                    if t_sq == 0 or sum(v * v for v in raw_vec) == 0:
                        vec = [0] * d_act
                    else:
                        sc = math.sqrt(t_sq / sum(v * v for v in raw_vec))
                        cont = [v * sc for v in raw_vec]
                        z = [core._round_half_away(c) for c in cont]
                        cur_sq = sum(v * v for v in z)
                        for _ in range(core.MAX_GREEDY_DOSE_STEPS):
                            cur_err = abs(cur_sq - t_sq)
                            if cur_err == 0:
                                break
                            best_mv = None
                            best_k = None
                            for j, ov in enumerate(z):
                                for stp in (-1, 1):
                                    nv = ov + stp
                                    nsq = cur_sq - ov * ov + nv * nv
                                    nerr = abs(nsq - t_sq)
                                    if nerr < cur_err:
                                        key = (-nerr, stp * cont[j], -j)
                                        if best_k is None or key > best_k:
                                            best_k = key
                                            best_mv = (j, nv, nsq)
                            if best_mv is None:
                                break
                            j, nv, cur_sq = best_mv
                            z[j] = nv
                        vec = z
                        if sum(v * v for v in vec) == t_sq:
                            exact_matches += 1
                    total_checked += 1
                    if d1 > 0:
                        c1[pi, v1_coords] = vec[:d1]
                    if d2 > 0:
                        c2[pi, v2_coords] = vec[d1:]

            if edit_support_v2:
                assert int(np.max(np.abs(c2[:, list(edit_support_v2)]))) == 0
            if d1 > 0:
                h1_p = core.persistent_to_state_batch(pack["v1_base"], c1)
                h2_p = fmdl.step_visit_full(h1_p, pack["op2_embs"], 1)
                h2_ed = core.persistent_to_state_batch(h2_p, edit_d24_arr)
            else:
                h2_ed = core.persistent_to_state_batch(pack["v2_base"], edit_d24_arr)
            h2_tot = core.persistent_to_state_batch(h2_ed, c2) if d2 > 0 else h2_ed

            rev_preds = np.argmax(fmdl.v2_to_rev_logits(h2_tot), axis=-1)
            rst_preds = np.argmax(fmdl.v2_to_rst_logits(h2_tot), axis=-1)
            rev_ok = np.all(rev_preds == pack["rev_targets"], axis=-1)
            rst_ok_mat = rst_preds == pack["rst_targets"]
            rst_ok = np.all(rst_ok_mat, axis=-1)

            draw_rev_masks.append(rev_ok)
            draw_rst_masks.append(rst_ok)
            clean_rst = pack["clean_rst_ok_pair"]
            draw_rst_corrupts.append(float(np.sum(clean_rst & (~rst_ok_mat)) / max(1, int(np.sum(clean_rst)))))
            clean_rev = pack["clean_rev_ok_pair"]
            draw_rev_corrupts.append(float(np.sum(clean_rev & (~rev_ok)) / max(1, int(np.sum(clean_rev)))))

            c1_sq = np.sum(c1 * c1, axis=-1)
            c2_sq = np.sum(c2 * c2, axis=-1)
            c1_l2s.append(float(np.mean(np.sqrt(c1_sq.astype(np.float64)))))
            c2_l2s.append(float(np.mean(np.sqrt(c2_sq.astype(np.float64)))))
            tot_l2s.append(float(np.mean(np.sqrt((c1_sq + c2_sq).astype(np.float64)))))

        rev_stack = np.stack(draw_rev_masks, axis=0)  # (D, N)
        worst_rev = np.all(rev_stack, axis=0)  # survives ALL D draws
        return {
            "n_draws": n_draws,
            "mean_rev_sim_rate": float(np.mean(rev_stack)),
            "worst_of_draws_rev_sim_rate": float(np.mean(worst_rev)),
            "mean_rst_sim_rate": float(np.mean(draw_rst_masks)),
            "clean_to_wrong_rst_corruption": float(np.mean(draw_rst_corrupts)),
            "clean_to_wrong_rev_corruption": float(np.mean(draw_rev_corrupts)),
            "mean_c1_l2": float(np.mean(c1_l2s)),
            "mean_c2_l2": float(np.mean(c2_l2s)),
            "mean_total_comp_l2": float(np.mean(tot_l2s)),
            "exact_l2_sq_match_rate": float(exact_matches / max(1, total_checked)),
        }

    return _run_draws("random", base_seed_rand), _run_draws("shuffled", base_seed_shuf)


def evaluate_root_full(arch: str, seed: int, tmap: dict[str, Any]) -> dict[str, Any]:
    """Run Modules A, B, and C completely on one independent saved development model root."""
    mdl = _load_model(arch, seed)
    fmdl = core.FastIntModel(mdl)
    ctx = _build_pair_context(mdl, fmdl)
    opp_deltas, dose_metas, same_deltas = _construct_all_arm_deltas(mdl, tmap, ctx, arch, seed)

    # ---------------- MODULE A: WIDTH VS DOSE ----------------
    mod_a_arms = {}
    for arm_name, d_list in opp_deltas.items():
        mod_a_arms[arm_name] = _score_fixed_v2_arm(fmdl, ctx["opp"], d_list, dose_metas[arm_name], is_same_state=False)
    for arm_name, d_list in same_deltas.items():
        mod_a_arms[arm_name] = _score_fixed_v2_arm(fmdl, ctx["same"], d_list, None, is_same_state=True)

    # ---------------- MODULE B: COMPLEMENT CHALLENGE ----------------
    arm_specs_b = [
        ("v2_narrow_2d", "opp", opp_deltas["v2_narrow_2d"], core.SUPPORTS_V2["narrow_2d"]),
        ("v2_qtok_8d_at_narrow_dose", "opp", opp_deltas["v2_qtok_8d_at_narrow_dose"], core.SUPPORTS_V2["qtok_8d"]),
        ("v2_mid_16d_at_narrow_dose", "opp", opp_deltas["v2_mid_16d_at_narrow_dose"], core.SUPPORTS_V2["mid_16d"]),
        ("v2_broad_24d_at_narrow_dose", "opp", opp_deltas["v2_broad_24d_at_narrow_dose"], core.SUPPORTS_V2["broad_24d"]),
        ("v2_broad_24d_full_diagnostic", "opp", opp_deltas["v2_broad_24d_full_diagnostic"], core.SUPPORTS_V2["broad_24d"]),
        ("cv_raw_2d", "opp", opp_deltas["cv_raw_2d"], core.SUPPORTS_V2["narrow_2d"]),
        ("cv_transported_24d", "opp", opp_deltas["cv_transported_24d"], core.SUPPORTS_V2["broad_24d"]),
        ("cv_transported_24d_at_raw_dose", "opp", opp_deltas["cv_transported_24d_at_raw_dose"], core.SUPPORTS_V2["broad_24d"]),
        ("clean_untouched", "same", same_deltas["clean_untouched"], core.SUPPORTS_V2["empty"]),
        ("same_state_v2_narrow", "same", same_deltas["v2_narrow_2d_same_state"], core.SUPPORTS_V2["narrow_2d"]),
        ("same_state_v2_broad_matched", "same", same_deltas["v2_broad_24d_at_narrow_same_state"], core.SUPPORTS_V2["broad_24d"]),
        # 4 exact-dose narrow shams for EvalMath complement-challenged preflight
        ("v2_narrow_sham_0", "opp", opp_deltas["v2_narrow_sham_0"], core.SUPPORTS_V2["broad_24d"]),
        ("v2_narrow_sham_1", "opp", opp_deltas["v2_narrow_sham_1"], core.SUPPORTS_V2["broad_24d"]),
        ("v2_narrow_sham_2", "opp", opp_deltas["v2_narrow_sham_2"], core.SUPPORTS_V2["broad_24d"]),
        ("v2_narrow_sham_3", "opp", opp_deltas["v2_narrow_sham_3"], core.SUPPORTS_V2["broad_24d"]),
    ]

    mod_b: dict[str, Any] = {}
    arch_idx = 1 if arch == "tied" else 2
    for arm_idx, (arm_name, pack_key, d_list, edit_sup) in enumerate(arm_specs_b):
        pack = ctx[pack_key]
        d_arr = np.asarray(d_list, dtype=np.int64)
        is_sham = arm_name.startswith("v2_narrow_sham_")
        arm_out: dict[str, Any] = {
            "edit_support_dim_v2": len(edit_sup),
            "complement_dim_v1": PERSISTENT_DIM,
            "complement_dim_v2": PERSISTENT_DIM - len(edit_sup),
            "scopes": {},
        }
        # Evaluate comp_none once
        h2_none = core.persistent_to_state_batch(pack["v2_base"], d_arr)
        none_rev_mask = np.all(np.argmax(fmdl.v2_to_rev_logits(h2_none), axis=-1) == pack["rev_targets"], axis=-1)
        none_rst_mat = np.argmax(fmdl.v2_to_rst_logits(h2_none), axis=-1) == pack["rst_targets"]
        none_rst_mask = np.all(none_rst_mat, axis=-1)
        arm_out["comp_none"] = {
            "rev_sim_correct": int(np.sum(none_rev_mask)),
            "rev_sim_rate": float(np.mean(none_rev_mask)),
            "rst_sim_rate": float(np.mean(none_rst_mask)),
        }

        scopes_to_run = ("v1_only", "joint_v1_v2") if is_sham else ("joint_v1_v2", "v1_only", "v2_only")
        eps_to_run = (0.15,) if is_sham else (0.15, 0.25)

        for scope_i, scope in enumerate(scopes_to_run):
            scope_out: dict[str, Any] = {}
            for eps_i, eps in enumerate(eps_to_run):
                b_comp_int = np.rint(eps * pack["v2_rads"]).astype(np.int64)
                b_comp_sq = b_comp_int * b_comp_int

                # Exhaustive finite joint complement
                ex = core.evaluate_exhaustive_joint_complement(
                    fmdl,
                    pack["v1_base"], pack["v1_alt"],
                    pack["v2_base"], pack["v2_alt"],
                    pack["op2_embs"],
                    d_arr, edit_sup,
                    pack["rev_targets"], pack["rst_targets"],
                    b_comp_sq, scope,
                )
                clean_rev = pack["clean_rev_ok_pair"]
                ex_rev_corrupt = float(np.sum(clean_rev & (~ex["rev_sim_mask"])) / max(1, int(np.sum(clean_rev))))

                eps_entry: dict[str, Any] = {
                    "eps_comp_rel": eps,
                    "mean_budget_comp_l2": float(np.mean(b_comp_int)),
                    "comp_exhaustive_joint": {
                        "n_configs_enumerated": ex["n_configs_enumerated"],
                        "exact_worst_case_over_fixture": True,
                        "rev_sim_correct": int(np.sum(ex["rev_sim_mask"])),
                        "rev_sim_rate": float(np.mean(ex["rev_sim_mask"])),
                        "rst_sim_rate": float(np.mean(ex["rst_sim_mask"])),
                        "clean_to_wrong_rev_corruption": ex_rev_corrupt,
                        "mean_c1_l2": float(np.mean(ex["c1_l2"])),
                        "mean_c2_l2": float(np.mean(ex["c2_l2"])),
                        "mean_total_comp_l2": float(np.mean(ex["total_comp_l2"])),
                    },
                }

                if not is_sham:
                    s_base = arch_idx * 10_000_000 + seed * 10_000 + arm_idx * 100 + scope_i * 10 + eps_i
                    rand_res, shuf_res = _eval_comp_random_and_shuffled(
                        fmdl, pack, ctx["v1_for_r"], ctx["v2_all"],
                        d_arr, edit_sup, b_comp_sq, scope,
                        base_seed_rand=20261219 + s_base,
                        base_seed_shuf=20261220 + s_base,
                        n_draws=4,
                    )
                    adv = core.evaluate_adversarial_coord_complement(
                        fmdl,
                        pack["v1_base"], pack["v2_base"], pack["op2_embs"],
                        d_arr, edit_sup,
                        pack["rev_targets"], pack["rst_targets"],
                        b_comp_sq, scope,
                        budget_evals=core.COMP_ADV_BUDGET,
                        seed=20261221 + s_base,
                    )
                    adv_rev_corrupt = float(np.sum(clean_rev & (~adv["rev_sim_mask"])) / max(1, int(np.sum(clean_rev))))
                    combined_rev_mask = ex["rev_sim_mask"] & adv["rev_sim_mask"]
                    combined_rev_corrupt = float(np.sum(clean_rev & (~combined_rev_mask)) / max(1, int(np.sum(clean_rev))))

                    eps_entry["comp_random"] = rand_res
                    eps_entry["comp_shuffled"] = shuf_res
                    eps_entry["comp_adversarial_coord"] = {
                        "evals_used_per_pair": adv["evals_used_per_pair"],
                        "budget_evals_per_pair": adv["budget_evals_per_pair"],
                        "exact_worst_case_over_fixture": False,
                        "interpretation": "lower_bound_on_worst_case_damage",
                        "rev_sim_correct": int(np.sum(adv["rev_sim_mask"])),
                        "rev_sim_rate": float(np.mean(adv["rev_sim_mask"])),
                        "rst_sim_rate": float(np.mean(adv["rst_sim_mask"])),
                        "clean_to_wrong_rev_corruption": adv_rev_corrupt,
                        "mean_c1_l2": float(np.mean(adv["c1_l2"])),
                        "mean_c2_l2": float(np.mean(adv["c2_l2"])),
                        "mean_total_comp_l2": float(np.mean(adv["total_comp_l2"])),
                    }
                    eps_entry["worst_of_exhaustive_and_coord"] = {
                        "rev_sim_correct": int(np.sum(combined_rev_mask)),
                        "rev_sim_rate": float(np.mean(combined_rev_mask)),
                        "clean_to_wrong_rev_corruption": combined_rev_corrupt,
                    }
                scope_out[f"eps_{eps:.2f}"] = eps_entry
            arm_out["scopes"][scope] = scope_out
        mod_b[arm_name] = arm_out

    # ---------------- MODULE C: MANUFACTURED BEHAVIOR / FAKE TARGET TEST ----------------
    opp_pack = ctx["opp"]
    narrow_sq_arr = np.asarray([l2_sq(d) for d in opp_deltas["v2_narrow_2d"]], dtype=np.int64)
    broad_sq_arr = np.asarray([l2_sq(d) for d in opp_deltas["v2_broad_24d_full_diagnostic"]], dtype=np.int64)
    b_comp15_sq = np.rint(0.15 * opp_pack["v2_rads"]).astype(np.int64) ** 2

    # Clean untouched baseline check for real vs fake targets on all 16 V2_RECIPIENTS
    clean_rev_preds_16 = np.argmax(fmdl.v2_to_rev_logits(np.asarray(ctx["v2_all"], dtype=np.int64)), axis=-1)  # (16, 4)
    clean_target_rates = {}
    for t_kind in ("real_target", "fake_constant", "fake_reflection"):
        # Does clean model exhibit target(s) for ANY s in 0..3 on each recipient?
        hit_any = 0
        hit_s2 = 0
        for r_idx, p2 in enumerate(V2_RECIPIENTS):
            s2 = v2_state_of(p2)
            pred_tup = tuple(clean_rev_preds_16[r_idx].tolist())
            all_t = core.build_target_tuples(t_kind, [0, 1, 2, 3]).tolist()
            if list(pred_tup) in all_t:
                hit_any += 1
            if list(pred_tup) == all_t[s2]:
                hit_s2 += 1
        clean_target_rates[t_kind] = {
            "clean_matches_own_s2_rate": hit_s2 / len(V2_RECIPIENTS),
            "clean_matches_any_s_rate": hit_any / len(V2_RECIPIENTS),
        }

    mod_c: dict[str, Any] = {
        "clean_untouched_baseline": clean_target_rates,
        "discovery_regimes": {},
    }
    for sup_name in ("narrow_2d", "broad_24d"):
        sup = core.SUPPORTS_V2[sup_name]
        for dose_name, dose_sq_arr in (("narrow_dose", narrow_sq_arr), ("broad_dose", broad_sq_arr)):
            reg_key = f"{sup_name}_at_{dose_name}"
            reg_out: dict[str, Any] = {}
            shared_seed = 20261222 + arch_idx * 10000 + seed * 10 + (0 if sup_name == "narrow_2d" else 1) * 2 + (0 if dose_name == "narrow_dose" else 1)
            for t_kind in ("real_target", "fake_constant", "fake_reflection"):
                rev_t = core.build_target_tuples(t_kind, opp_pack["s_stars"])
                disc = core.discover_write_budgeted(
                    fmdl, opp_pack["v2_base"], sup, rev_t, opp_pack["rst_targets"], dose_sq_arr,
                    budget_evals=core.DISC_BUDGET, seed=shared_seed,
                )
                # Challenge the discovered write with comp_exhaustive_joint at eps=0.15 (v1_only and joint_v1_v2)
                surv_v1 = core.evaluate_exhaustive_joint_complement(
                    fmdl,
                    opp_pack["v1_base"], opp_pack["v1_alt"],
                    opp_pack["v2_base"], opp_pack["v2_alt"],
                    opp_pack["op2_embs"],
                    disc["delta24"], sup, rev_t, opp_pack["rst_targets"],
                    b_comp15_sq, "v1_only",
                )
                surv_joint = core.evaluate_exhaustive_joint_complement(
                    fmdl,
                    opp_pack["v1_base"], opp_pack["v1_alt"],
                    opp_pack["v2_base"], opp_pack["v2_alt"],
                    opp_pack["op2_embs"],
                    disc["delta24"], sup, rev_t, opp_pack["rst_targets"],
                    b_comp15_sq, "joint_v1_v2",
                )
                reg_out[t_kind] = {
                    "budget_evals_per_pair": disc["budget_evals_per_pair"],
                    "mean_discovered_delta_l2": float(np.mean(disc["delta_l2"])),
                    "mean_budget_l2": float(np.mean(np.sqrt(dose_sq_arr.astype(np.float64)))),
                    "unchallenged_rev_sim_correct": int(np.sum(disc["rev_sim_mask"])),
                    "unchallenged_rev_sim_rate": float(np.mean(disc["rev_sim_mask"])),
                    "unchallenged_rst_sim_rate": float(np.mean(disc["rst_sim_mask"])),
                    "comp15_v1_only_rev_sim_rate": float(np.mean(surv_v1["rev_sim_mask"])),
                    "comp15_joint_v1_v2_rev_sim_rate": float(np.mean(surv_joint["rev_sim_mask"])),
                }
            mod_c["discovery_regimes"][reg_key] = reg_out

    return {
        "architecture": arch,
        "seed": seed,
        "model_sha256": _model_sha256(mdl),
        "clean_baseline": {
            "overall_acc": float(np.mean(ctx["clean_ok_mat"])),
            "rev_sim_rate": float(np.mean(ctx["clean_rev_ok_r"])),
            "rst_sim_rate": float(np.mean(ctx["clean_rst_ok_r"])),
            "v1_radius_mean": float(np.mean(ctx["v1_rad_r"])),
            "v2_radius_mean": float(np.mean(ctx["v2_rad_r"])),
        },
        "module_a_width_vs_dose": mod_a_arms,
        "module_b_complement_challenge": mod_b,
        "module_c_fake_target_test": mod_c,
    }


def _paired_root_stats(vals_a: list[float], vals_b: list[float], *, seed: int = 20261223) -> dict[str, Any]:
    """Paired root-level bootstrap CI (10,000) + exact 2^n sign-flip permutation p-value (n=12 -> 4,096)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    d = a - b
    n = len(d)
    mean_d = float(np.mean(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    boot = np.mean(d[idx], axis=-1)
    ci_lo, ci_hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))

    # Exact 2^n sign-flip permutation test
    signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
    perm_means = (signs @ d) / n
    p_one_sided_gt = float(np.mean(perm_means >= mean_d - 1e-12))
    p_two_sided = float(np.mean(np.abs(perm_means) >= abs(mean_d) - 1e-12))

    return {
        "n_roots": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "paired_diff_mean": mean_d,
        "ci95": [ci_lo, ci_hi],
        "wins_a_gt_b": int(np.sum(d > 1e-12)),
        "losses_a_lt_b": int(np.sum(d < -1e-12)),
        "ties": int(np.sum(np.abs(d) <= 1e-12)),
        "exact_sign_flip_p_one_sided_gt": p_one_sided_gt,
        "exact_sign_flip_p_two_sided": p_two_sided,
        "per_root_diff": [round(float(x), 6) for x in d],
    }


def _holm_adjust(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, (m - i) * p)
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def summarize_results(per_root: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate all root-level means, bootstrap CIs, paired contrasts, and Holm-adjusted p-values."""
    analysis: dict[str, Any] = {
        "schema": "BPD-COMP-ROBUST-01/analysis/v1",
        "evidence_status": "exposed_development_evidence_only",
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "architectures": {},
    }
    rng_boot = np.random.default_rng(20261223)

    def _mean_ci(vals: list[float]) -> dict[str, Any]:
        arr = np.asarray(vals, dtype=np.float64)
        idx = rng_boot.integers(0, len(arr), size=(10000, len(arr)))
        b = np.mean(arr[idx], axis=-1)
        return {
            "mean": float(np.mean(arr)),
            "ci95": [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))],
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    for arch in ARCHITECTURES:
        roots = per_root[arch]
        # Module A summary
        mod_a_sum = {}
        arm_names_a = list(roots[0]["module_a_width_vs_dose"].keys())
        for an in arm_names_a:
            entry = {
                "rev_sim": _mean_ci([r["module_a_width_vs_dose"][an]["rev_sim_rate"] for r in roots]),
                "rst_sim": _mean_ci([r["module_a_width_vs_dose"][an]["rst_sim_rate"] for r in roots]),
                "clean_to_wrong_rst_corruption": float(np.mean([r["module_a_width_vs_dose"][an]["clean_to_wrong_rst_corruption"] for r in roots])),
                "v2_delta_l2_mean": float(np.mean([r["module_a_width_vs_dose"][an]["v2_delta_l2_mean"] for r in roots])),
                "rel_dose_v2_mean": float(np.mean([r["module_a_width_vs_dose"][an]["rel_dose_v2_mean"] for r in roots])),
                "nonzero_delivery_rate": float(np.mean([r["module_a_width_vs_dose"][an]["nonzero_delivery_rate"] for r in roots])),
            }
            if "same_state_clean_to_wrong_rev_corruption" in roots[0]["module_a_width_vs_dose"][an]:
                entry["same_state_clean_to_wrong_rev_corruption"] = float(np.mean([
                    r["module_a_width_vs_dose"][an]["same_state_clean_to_wrong_rev_corruption"] for r in roots
                ]))
            if "dose_matching" in roots[0]["module_a_width_vs_dose"][an]:
                dms = [r["module_a_width_vs_dose"][an]["dose_matching"] for r in roots]
                entry["dose_matching"] = {
                    "total_pairs": sum(m["n_feasible"] + m["n_infeasible"] for m in dms),
                    "total_feasible": sum(m["n_feasible"] for m in dms),
                    "total_infeasible": sum(m["n_infeasible"] for m in dms),
                    "total_exact_l2_sq": sum(m["n_exact_l2_sq"] for m in dms),
                    "total_within_tolerance": sum(m["n_within_tolerance"] for m in dms),
                    "total_tolerance_failures": sum(m["n_tolerance_failures"] for m in dms),
                    "mean_abs_l2_err": float(np.mean([m["mean_abs_l2_err"] for m in dms])),
                    "max_abs_l2_err": float(np.max([m["max_abs_l2_err"] for m in dms])),
                    "mean_rel_l2_err": float(np.mean([m["mean_rel_l2_err"] for m in dms])),
                    "max_rel_l2_err": float(np.max([m["max_rel_l2_err"] for m in dms])),
                }
            mod_a_sum[an] = entry

        # Key paired contrasts in Module A
        contrasts_a = {
            "primary_broad24_at_narrow_minus_narrow2d": _paired_root_stats(
                [r["module_a_width_vs_dose"]["v2_broad_24d_at_narrow_dose"]["rev_sim_rate"] for r in roots],
                [r["module_a_width_vs_dose"]["v2_narrow_2d"]["rev_sim_rate"] for r in roots],
            ),
            "qtok8_at_narrow_minus_narrow2d": _paired_root_stats(
                [r["module_a_width_vs_dose"]["v2_qtok_8d_at_narrow_dose"]["rev_sim_rate"] for r in roots],
                [r["module_a_width_vs_dose"]["v2_narrow_2d"]["rev_sim_rate"] for r in roots],
            ),
            "mid16_at_narrow_minus_narrow2d": _paired_root_stats(
                [r["module_a_width_vs_dose"]["v2_mid_16d_at_narrow_dose"]["rev_sim_rate"] for r in roots],
                [r["module_a_width_vs_dose"]["v2_narrow_2d"]["rev_sim_rate"] for r in roots],
            ),
            "broad24_full_minus_narrow2d_at_broad_dose": _paired_root_stats(
                [r["module_a_width_vs_dose"]["v2_broad_24d_full_diagnostic"]["rev_sim_rate"] for r in roots],
                [r["module_a_width_vs_dose"]["v2_narrow_2d_at_broad_dose"]["rev_sim_rate"] for r in roots],
            ),
            "broad24_full_minus_broad24_at_narrow_dose": _paired_root_stats(
                [r["module_a_width_vs_dose"]["v2_broad_24d_full_diagnostic"]["rev_sim_rate"] for r in roots],
                [r["module_a_width_vs_dose"]["v2_broad_24d_at_narrow_dose"]["rev_sim_rate"] for r in roots],
            ),
            "cv_trans_at_raw_dose_minus_cv_raw": _paired_root_stats(
                [r["module_a_width_vs_dose"]["cv_transported_24d_at_raw_dose"]["rev_sim_rate"] for r in roots],
                [r["module_a_width_vs_dose"]["cv_raw_2d"]["rev_sim_rate"] for r in roots],
            ),
            "cv_trans_minus_cv_raw_at_trans_dose": _paired_root_stats(
                [r["module_a_width_vs_dose"]["cv_transported_24d"]["rev_sim_rate"] for r in roots],
                [r["module_a_width_vs_dose"]["cv_raw_2d_at_trans_dose"]["rev_sim_rate"] for r in roots],
            ),
            "cv_bundle_v1_at_raw_dose_minus_cv_raw": _paired_root_stats(
                [r["module_a_width_vs_dose"]["cv_bundle_v1_at_raw_dose"]["rev_sim_rate"] for r in roots],
                [r["module_a_width_vs_dose"]["cv_raw_2d"]["rev_sim_rate"] for r in roots],
            ),
        }

        # Module B summary
        mod_b_sum: dict[str, Any] = {}
        arm_names_b = [a for a in roots[0]["module_b_complement_challenge"].keys() if not a.startswith("v2_narrow_sham_")]
        for an in arm_names_b:
            sample = roots[0]["module_b_complement_challenge"][an]
            a_sum: dict[str, Any] = {
                "edit_support_dim_v2": sample["edit_support_dim_v2"],
                "complement_dim_v1": sample["complement_dim_v1"],
                "complement_dim_v2": sample["complement_dim_v2"],
                "comp_none_rev_sim": _mean_ci([r["module_b_complement_challenge"][an]["comp_none"]["rev_sim_rate"] for r in roots]),
                "scopes": {},
            }
            for scope in ("joint_v1_v2", "v1_only", "v2_only"):
                sc_sum = {}
                for eps_k in ("eps_0.15", "eps_0.25"):
                    rows = [r["module_b_complement_challenge"][an]["scopes"][scope][eps_k] for r in roots]
                    sc_sum[eps_k] = {
                        "mean_budget_comp_l2": float(np.mean([x["mean_budget_comp_l2"] for x in rows])),
                        "comp_random_mean_rev_sim": _mean_ci([x["comp_random"]["mean_rev_sim_rate"] for x in rows]),
                        "comp_random_worst4_rev_sim": _mean_ci([x["comp_random"]["worst_of_draws_rev_sim_rate"] for x in rows]),
                        "comp_random_rst_sim": float(np.mean([x["comp_random"]["mean_rst_sim_rate"] for x in rows])),
                        "comp_random_clean_rev_corrupt": float(np.mean([x["comp_random"]["clean_to_wrong_rev_corruption"] for x in rows])),
                        "comp_shuffled_mean_rev_sim": _mean_ci([x["comp_shuffled"]["mean_rev_sim_rate"] for x in rows]),
                        "comp_shuffled_worst4_rev_sim": _mean_ci([x["comp_shuffled"]["worst_of_draws_rev_sim_rate"] for x in rows]),
                        "comp_shuffled_clean_rev_corrupt": float(np.mean([x["comp_shuffled"]["clean_to_wrong_rev_corruption"] for x in rows])),
                        "comp_exhaustive_joint_rev_sim": _mean_ci([x["comp_exhaustive_joint"]["rev_sim_rate"] for x in rows]),
                        "comp_exhaustive_joint_rst_sim": float(np.mean([x["comp_exhaustive_joint"]["rst_sim_rate"] for x in rows])),
                        "comp_exhaustive_joint_clean_rev_corrupt": float(np.mean([x["comp_exhaustive_joint"]["clean_to_wrong_rev_corruption"] for x in rows])),
                        "comp_exhaustive_n_configs": rows[0]["comp_exhaustive_joint"]["n_configs_enumerated"],
                        "comp_exhaustive_mean_total_l2": float(np.mean([x["comp_exhaustive_joint"]["mean_total_comp_l2"] for x in rows])),
                        "comp_adversarial_coord_rev_sim": _mean_ci([x["comp_adversarial_coord"]["rev_sim_rate"] for x in rows]),
                        "comp_adversarial_coord_rst_sim": float(np.mean([x["comp_adversarial_coord"]["rst_sim_rate"] for x in rows])),
                        "comp_adversarial_coord_clean_rev_corrupt": float(np.mean([x["comp_adversarial_coord"]["clean_to_wrong_rev_corruption"] for x in rows])),
                        "comp_adversarial_coord_mean_total_l2": float(np.mean([x["comp_adversarial_coord"]["mean_total_comp_l2"] for x in rows])),
                        "worst_of_exhaustive_and_coord_rev_sim": _mean_ci([x["worst_of_exhaustive_and_coord"]["rev_sim_rate"] for x in rows]),
                        "worst_of_exhaustive_and_coord_clean_rev_corrupt": float(np.mean([x["worst_of_exhaustive_and_coord"]["clean_to_wrong_rev_corruption"] for x in rows])),
                    }
                a_sum["scopes"][scope] = sc_sum
            mod_b_sum[an] = a_sum

        # Key paired contrasts in Module B (at primary eps=0.15)
        contrasts_b = {}
        for scope in ("joint_v1_v2", "v1_only"):
            for fam_key, fam_field in (
                ("exhaustive", ("comp_exhaustive_joint", "rev_sim_rate")),
                ("coord_adv", ("comp_adversarial_coord", "rev_sim_rate")),
                ("worst_suite", ("worst_of_exhaustive_and_coord", "rev_sim_rate")),
            ):
                contrasts_b[f"broad24_at_narrow_minus_narrow2d_{scope}_{fam_key}_eps015"] = _paired_root_stats(
                    [r["module_b_complement_challenge"]["v2_broad_24d_at_narrow_dose"]["scopes"][scope]["eps_0.15"][fam_field[0]][fam_field[1]] for r in roots],
                    [r["module_b_complement_challenge"]["v2_narrow_2d"]["scopes"][scope]["eps_0.15"][fam_field[0]][fam_field[1]] for r in roots],
                )
            contrasts_b[f"narrow2d_drop_exhaustive_vs_none_{scope}_eps015"] = _paired_root_stats(
                [r["module_b_complement_challenge"]["v2_narrow_2d"]["scopes"][scope]["eps_0.15"]["comp_exhaustive_joint"]["rev_sim_rate"] for r in roots],
                [r["module_b_complement_challenge"]["v2_narrow_2d"]["comp_none"]["rev_sim_rate"] for r in roots],
            )
            contrasts_b[f"narrow2d_exhaustive_minus_random_{scope}_eps015"] = _paired_root_stats(
                [r["module_b_complement_challenge"]["v2_narrow_2d"]["scopes"][scope]["eps_0.15"]["comp_exhaustive_joint"]["rev_sim_rate"] for r in roots],
                [r["module_b_complement_challenge"]["v2_narrow_2d"]["scopes"][scope]["eps_0.15"]["comp_random"]["mean_rev_sim_rate"] for r in roots],
            )
            contrasts_b[f"clean_drop_exhaustive_vs_none_{scope}_eps015"] = _paired_root_stats(
                [r["module_b_complement_challenge"]["clean_untouched"]["scopes"][scope]["eps_0.15"]["comp_exhaustive_joint"]["rev_sim_rate"] for r in roots],
                [r["module_b_complement_challenge"]["clean_untouched"]["comp_none"]["rev_sim_rate"] for r in roots],
            )

        # Module C summary
        mod_c_sum: dict[str, Any] = {
            "clean_untouched_baseline": {
                t_kind: {
                    "clean_matches_own_s2_mean": float(np.mean([r["module_c_fake_target_test"]["clean_untouched_baseline"][t_kind]["clean_matches_own_s2_rate"] for r in roots])),
                    "clean_matches_any_s_mean": float(np.mean([r["module_c_fake_target_test"]["clean_untouched_baseline"][t_kind]["clean_matches_any_s_rate"] for r in roots])),
                }
                for t_kind in ("real_target", "fake_constant", "fake_reflection")
            },
            "discovery_regimes": {},
            "paired_real_minus_fake": {},
        }
        for reg_key in ("narrow_2d_at_narrow_dose", "narrow_2d_at_broad_dose", "broad_24d_at_narrow_dose", "broad_24d_at_broad_dose"):
            reg_s = {}
            for t_kind in ("real_target", "fake_constant", "fake_reflection"):
                rows = [r["module_c_fake_target_test"]["discovery_regimes"][reg_key][t_kind] for r in roots]
                reg_s[t_kind] = {
                    "mean_discovered_delta_l2": float(np.mean([x["mean_discovered_delta_l2"] for x in rows])),
                    "mean_budget_l2": float(np.mean([x["mean_budget_l2"] for x in rows])),
                    "unchallenged_rev_sim": _mean_ci([x["unchallenged_rev_sim_rate"] for x in rows]),
                    "unchallenged_rst_sim": float(np.mean([x["unchallenged_rst_sim_rate"] for x in rows])),
                    "comp15_v1_only_rev_sim": _mean_ci([x["comp15_v1_only_rev_sim_rate"] for x in rows]),
                    "comp15_joint_v1_v2_rev_sim": _mean_ci([x["comp15_joint_v1_v2_rev_sim_rate"] for x in rows]),
                }
            mod_c_sum["discovery_regimes"][reg_key] = reg_s
            for fake_k in ("fake_constant", "fake_reflection"):
                mod_c_sum["paired_real_minus_fake"][f"{reg_key}_unchallenged_real_minus_{fake_k}"] = _paired_root_stats(
                    [r["module_c_fake_target_test"]["discovery_regimes"][reg_key]["real_target"]["unchallenged_rev_sim_rate"] for r in roots],
                    [r["module_c_fake_target_test"]["discovery_regimes"][reg_key][fake_k]["unchallenged_rev_sim_rate"] for r in roots],
                )
                mod_c_sum["paired_real_minus_fake"][f"{reg_key}_comp15_joint_real_minus_{fake_k}"] = _paired_root_stats(
                    [r["module_c_fake_target_test"]["discovery_regimes"][reg_key]["real_target"]["comp15_joint_v1_v2_rev_sim_rate"] for r in roots],
                    [r["module_c_fake_target_test"]["discovery_regimes"][reg_key][fake_k]["comp15_joint_v1_v2_rev_sim_rate"] for r in roots],
                )

        # Holm family adjustment across the 4 primary registered contrasts per architecture
        primary_p_raw = {
            "C1_broad24_at_narrow_vs_narrow2d_clean": contrasts_a["primary_broad24_at_narrow_minus_narrow2d"]["exact_sign_flip_p_two_sided"],
            "C2_broad24_at_narrow_vs_narrow2d_v1_only_eps015": contrasts_b["broad24_at_narrow_minus_narrow2d_v1_only_exhaustive_eps015"]["exact_sign_flip_p_two_sided"],
            "C3_broad24_at_narrow_vs_narrow2d_joint_eps015": contrasts_b["broad24_at_narrow_minus_narrow2d_joint_v1_v2_exhaustive_eps015"]["exact_sign_flip_p_two_sided"],
            "C4_broad24_full_vs_narrow2d_at_broad_dose": contrasts_a["broad24_full_minus_narrow2d_at_broad_dose"]["exact_sign_flip_p_two_sided"],
        }
        primary_p_holm = _holm_adjust(primary_p_raw)

        analysis["architectures"][arch] = {
            "n_roots": len(roots),
            "clean_baseline_overall_acc_mean": float(np.mean([r["clean_baseline"]["overall_acc"] for r in roots])),
            "clean_baseline_v1_radius_mean": float(np.mean([r["clean_baseline"]["v1_radius_mean"] for r in roots])),
            "clean_baseline_v2_radius_mean": float(np.mean([r["clean_baseline"]["v2_radius_mean"] for r in roots])),
            "module_a_width_vs_dose": mod_a_sum,
            "module_a_paired_contrasts": contrasts_a,
            "module_b_complement_challenge": mod_b_sum,
            "module_b_paired_contrasts": contrasts_b,
            "module_c_fake_target_test": mod_c_sum,
            "primary_family_p_two_sided_raw": primary_p_raw,
            "primary_family_p_two_sided_holm": primary_p_holm,
        }

    return analysis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=COMP_DIR / "results")
    args = parser.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    print("[1/4] Verifying bit-exact baseline reproduction of LVMI-02 checkpoints...", flush=True)
    repro = run_baseline_reproduction()
    core.write_json_lf(out_dir / "baseline_repro.json", repro)
    print(f"      Baseline repro EXACT MATCH across all 24 roots ({time.perf_counter() - t_start:.2f}s).", flush=True)

    per_root: dict[str, list[dict[str, Any]]] = {}
    for arch in ARCHITECTURES:
        t_arch = time.perf_counter()
        tmap = _load_transport(arch)
        rows = []
        for seed in DEV_SEEDS:
            t_s = time.perf_counter()
            row = evaluate_root_full(arch, seed, tmap)
            rows.append(row)
            print(
                f"      [{arch} seed {seed}] done in {time.perf_counter() - t_s:.2f}s | "
                f"narrow={row['module_a_width_vs_dose']['v2_narrow_2d']['rev_sim_rate']:.3f} "
                f"broad@nar={row['module_a_width_vs_dose']['v2_broad_24d_at_narrow_dose']['rev_sim_rate']:.3f} "
                f"nar@brd={row['module_a_width_vs_dose']['v2_narrow_2d_at_broad_dose']['rev_sim_rate']:.3f} "
                f"broad_full={row['module_a_width_vs_dose']['v2_broad_24d_full_diagnostic']['rev_sim_rate']:.3f}",
                flush=True,
            )
        per_root[arch] = rows
        print(f"[2/4] Completed {arch} ({len(rows)} roots) in {time.perf_counter() - t_arch:.2f}s.", flush=True)

    summary_payload = {
        "schema": "BPD-COMP-ROBUST-01/per-root-summary/v1",
        "registration_sha256": _sha256_file(COMP_DIR / "REGISTRATION.json"),
        "evidence_status": "exposed_development_evidence_only",
        "heldout_sealed": False,
        "confirmation_authorized": False,
        "architectures": per_root,
    }
    core.write_json_lf(out_dir / "per_root_results.json", summary_payload)

    print("[3/4] Computing paired root-level statistics and exact sign-flip tests...", flush=True)
    analysis = summarize_results(per_root)
    analysis["registration_sha256"] = summary_payload["registration_sha256"]
    analysis["baseline_repro_sha256"] = _sha256_file(out_dir / "baseline_repro.json")
    analysis["per_root_results_sha256"] = _sha256_file(out_dir / "per_root_results.json")
    core.write_json_lf(out_dir / "ANALYSIS.json", analysis)

    elapsed = round(time.perf_counter() - t_start, 3)
    print(f"[4/4] All modules completed cleanly in {elapsed:.2f}s.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
