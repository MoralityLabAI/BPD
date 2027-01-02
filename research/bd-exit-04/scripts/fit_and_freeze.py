#!/usr/bin/env python3
"""BD-EXIT-04 Phase 2: Fit Combined Stopping+Reuse Heads on `train` (ST) & `mt_train` (MT), Calibrate on `cal` / `mt_cal`, Freeze BEFORE Test (0 MiB GPU!).

Strictly uses:
  - Single-token heads: `st_train` (96r/192p) + `#492` offline `train` JVP teacher -> 1-param `tau` calibrated on `st_cal` (72r/144p).
  - Multi-token heads (`M4_1`-protected ladder): `mt_train` (48r/96p, matched unforced `\\n\\n` prefill position!) + `#492` offline `train` JVP teacher -> 1-param `tau` calibrated on `mt_cal` (36r/72p).
NEVER touches `fresh04_st_test` or `fresh04_mt_test`!
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_04.caterpillar_runner import get_mt_reuse_ladder, get_reuse_ladder  # noqa: E402
from bd_exit_04.cohorts import build_fresh04_test_cohorts  # noqa: E402
from bd_exit_04.stopping_heads import (  # noqa: E402
    build_cheap_traj_features,
    build_margin_features_sequence,
    build_step_state_matrix,
    eval_linear_standardized,
    fit_standardized_logistic_cv,
    fit_tuned_lens_heads_per_step,
    json_sha256,
    make_root_folds,
)

CONTROLLER_ORDER: tuple[str, ...] = (
    "resid_norm_reuse",
    "tuned_margin_reuse",
    "stop_head_skip",
    "stop_head_reuse",
    "stop_head_jvp_reuse",
    "stop_head_reuse_bpd",
)

MT_CONTROLLER_ORDER: tuple[str, ...] = (
    "resid_norm_reuse",
    "stop_head_skip",
    "stop_head_reuse",
    "stop_head_jvp_reuse",
    "stop_head_reuse_bpd",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sim_cal(
    meta: list[dict[str, Any]],
    correct_full: np.ndarray,
    correct_tail: np.ndarray,
    ladder: list[dict[str, Any]],
    scores: np.ndarray,
    tau: float,
) -> dict[str, Any]:
    K = len(ladder) - 1
    accs, visits = [], []
    early = 0
    for i in range(len(meta)):
        k_ex = K
        for s in range(K):
            if float(scores[i, s]) >= tau:
                k_ex = s
                break
        if k_ex < K:
            early += 1
            accs.append(int(correct_tail[i, k_ex]))
        else:
            accs.append(int(correct_full[i]))
        visits.append(int(ladder[k_ex]["exact_visits"]))

    full_acc = float(correct_full.mean())
    fams = sorted({m["family"] for m in meta})
    wf = 0.0
    for f in fams:
        idx = [i for i, m in enumerate(meta) if m["family"] == f]
        wf = min(wf, float(np.mean([accs[i] for i in idx]) - float(correct_full[idx].mean())))
    by_r: dict[str, list[int]] = {}
    for i, m in enumerate(meta):
        by_r.setdefault(m["root_id"], []).append(accs[i])
    bcf = float(np.mean([int(all(v == 1 for v in vs)) for vs in by_r.values()]))
    mv = float(np.mean(visits))
    return {
        "acc": float(np.mean(accs)),
        "full_acc": full_acc,
        "delta_acc": float(np.mean(accs) - full_acc),
        "worst_fam_delta": wf,
        "both_cf_rate": bcf,
        "mean_exact_visits": mv,
        "visit_savings_frac": (44.0 - mv) / 44.0,
        "early_exit_rate": early / max(1, len(meta)),
    }


def _calibrate_st(
    meta: list[dict[str, Any]],
    correct_full: np.ndarray,
    correct_tail: np.ndarray,
    ladder: list[dict[str, Any]],
    scores: np.ndarray,
) -> dict[str, Any]:
    grid = sorted(set(np.quantile(scores.ravel(), np.linspace(0.0, 1.0, 101)).tolist() + [-0.01, 1.01]))
    evals = [(float(t), _sim_cal(meta, correct_full, correct_tail, ladder, scores, float(t))) for t in grid]

    t25, r25 = min(evals, key=lambda pr: (abs(pr[1]["mean_exact_visits"] - 33.0), -pr[1]["acc"]))
    feas = [
        pr for pr in evals
        if pr[1]["delta_acc"] >= -0.015 and pr[1]["worst_fam_delta"] >= -0.042 and pr[1]["early_exit_rate"] >= 0.05
    ]
    if not feas:
        feas = [
            pr for pr in evals
            if pr[1]["delta_acc"] >= -0.02 and pr[1]["worst_fam_delta"] >= -0.05 and pr[1]["early_exit_rate"] >= 0.05
        ]
    tni, rni = max(feas, key=lambda pr: (pr[1]["visit_savings_frac"], pr[1]["acc"])) if feas else max(evals, key=lambda pr: (pr[1]["delta_acc"], pr[1]["visit_savings_frac"]))
    return {
        "matched_25pct": {"tau": round(t25, 6), "cal_metrics": {k: round(v, 5) for k, v in r25.items()}},
        "gate_ni_2pp": {"tau": round(tni, 6), "cal_metrics": {k: round(v, 5) for k, v in rni.items()}},
    }


def _calibrate_mt(
    meta: list[dict[str, Any]],
    exact_full: np.ndarray,
    exact_tail: np.ndarray,
    ladder: list[dict[str, Any]],
    scores: np.ndarray,
) -> dict[str, Any]:
    grid = sorted(set(np.quantile(scores.ravel(), np.linspace(0.0, 1.0, 101)).tolist() + [-0.01, 1.01]))
    evals = [(float(t), _sim_cal(meta, exact_full, exact_tail, ladder, scores, float(t))) for t in grid]

    t15, r15 = min(evals, key=lambda pr: (abs(pr[1]["mean_exact_visits"] - 37.4), -pr[1]["acc"]))
    feas = [
        pr for pr in evals
        if pr[1]["delta_acc"] >= -0.015 and pr[1]["worst_fam_delta"] >= -0.042 and pr[1]["early_exit_rate"] >= 0.05
    ]
    if not feas:
        feas = [
            pr for pr in evals
            if pr[1]["delta_acc"] >= -0.02 and pr[1]["worst_fam_delta"] >= -0.05 and pr[1]["early_exit_rate"] >= 0.05
        ]
    t_mt, r_mt = max(feas, key=lambda pr: (pr[1]["visit_savings_frac"], pr[1]["acc"])) if feas else max(evals, key=lambda pr: (pr[1]["delta_acc"], pr[1]["visit_savings_frac"]))
    return {
        "mt_gate_ni_2pp": {"tau": round(t_mt, 6), "mt_cal_metrics": {k: round(v, 5) for k, v in r_mt.items()}},
        "mt_matched_15pct": {"tau": round(t15, 6), "mt_cal_metrics": {k: round(v, 5) for k, v in r15.items()}},
    }


def _load_offline_jvp_teacher_train(jvp_cache_dir: Path, arm: str, decision_visits: list[int], tr_play_ids: list[str]) -> np.ndarray:
    """Load strictly `train`-split offline `jvp6` features aligned to `decision_visits` (`v = 7 + 4*sk`)."""
    jmeta = json.loads((jvp_cache_dir / f"{arm}_train_meta.json").read_text(encoding="utf-8"))["plays"]
    pid_to_idx = {m["play_id"]: i for i, m in enumerate(jmeta)}
    jnp = np.load(jvp_cache_dir / f"{arm}_native_prefix_train.npz")
    jvp8 = jnp["jvp6"].astype(np.float64)
    out = np.zeros((len(tr_play_ids), len(decision_visits), 6), dtype=np.float64)
    for pi, pid in enumerate(tr_play_ids):
        # Map mt_kv_recall_mt_train_R000__orig -> gimme_kv_recall_train_R000__orig
        mapped = pid.replace("mt_kv_recall_mt_train_", "gimme_kv_recall_train_").replace("mt_kv_early_prior_mt_train_", "gimme_kv_early_prior_train_").replace("mt_logic_dep_mt_train_", "gimme_logic_dep_train_")
        ji = pid_to_idx[mapped]
        for s, dv in enumerate(decision_visits):
            sk = (dv - 7) // 4
            out[pi, s, :] = jvp8[ji, sk, :]
    return out


def _fit_and_freeze_arm(cache_dir: Path, jvp_cache_dir: Path, arm: str, out_dir: Path) -> dict[str, Any]:
    st_ladder = get_reuse_ladder(arm)
    mt_ladder = get_mt_reuse_ladder(arm)
    K_st = len(st_ladder) - 1
    K_mt = len(mt_ladder) - 1

    tr = dict(np.load(cache_dir / f"{arm}_st_train.npz"))
    ca = dict(np.load(cache_dir / f"{arm}_st_cal.npz"))
    mt_tr = dict(np.load(cache_dir / f"{arm}_mt_train.npz"))
    mt_ca = dict(np.load(cache_dir / f"{arm}_mt_cal.npz"))
    tr_meta = json.loads((cache_dir / f"{arm}_st_train_meta.json").read_text(encoding="utf-8"))["plays"]
    ca_meta = json.loads((cache_dir / f"{arm}_st_cal_meta.json").read_text(encoding="utf-8"))["plays"]
    mt_tr_meta = json.loads((cache_dir / f"{arm}_mt_train_meta.json").read_text(encoding="utf-8"))["plays"]
    mt_ca_meta = json.loads((cache_dir / f"{arm}_mt_cal_meta.json").read_text(encoding="utf-8"))["plays"]
    layer_alphas = {int(k): float(v) for k, v in json.loads((cache_dir / f"{arm}_train_layer_alphas.json").read_text(encoding="utf-8")).items()}

    assert {m["root_id"] for m in tr_meta}.isdisjoint({m["root_id"] for m in ca_meta})
    assert {m["root_id"] for m in mt_tr_meta}.isdisjoint({m["root_id"] for m in mt_ca_meta})

    # Select primary reuse mode (`reuse_1` vs `reuse_a`) separately for ST & MT strictly on cal!
    st_r1 = float((ca["pred_reuse1"] == ca["pred_full"][:, None]).mean())
    st_ra = float((ca["pred_reusea"] == ca["pred_full"][:, None]).mean())
    st_reuse_mode = "reuse_a" if st_ra >= st_r1 else "reuse_1"

    mt_r1 = float(mt_ca["exact_reuse1"].mean())
    mt_ra = float(mt_ca["exact_reusea"].mean())
    mt_reuse_mode = "reuse_a" if mt_ra >= mt_r1 else "reuse_1"
    print(f"[{arm}] Reuse select: ST {st_reuse_mode} (r1={st_r1:.4f}, ra={st_ra:.4f}) | MT {mt_reuse_mode} (r1={mt_r1:.4f}, ra={mt_ra:.4f})", flush=True)

    # ===== 1. SINGLE-TOKEN HEADS (st_train -> st_cal) =====
    tr_pred_r = tr["pred_reusea"] if st_reuse_mode == "reuse_a" else tr["pred_reuse1"]
    ca_corr_r = ca["correct_reusea"] if st_reuse_mode == "reuse_a" else ca["correct_reuse1"]
    folds_st = make_root_folds([m["root_id"] for m in tr_meta], n_folds=4)

    y_skip_st = (tr["pred_skip"] == tr["pred_full"][:, None]).astype(np.float64)
    y_reuse_st = (tr_pred_r == tr["pred_full"][:, None]).astype(np.float64)

    st_jvp6 = _load_offline_jvp_teacher_train(jvp_cache_dir, arm, [int(d["decision_visit"]) for d in st_ladder[:K_st]], [m["play_id"] for m in tr_meta])
    j_teach_st = fit_standardized_logistic_cv(st_jvp6.reshape(-1, 6), y_reuse_st.ravel(), np.repeat(folds_st, K_st), reg_grid=(0.5, 2.0, 8.0, 32.0))
    st_p_jvp = eval_linear_standardized(j_teach_st, st_jvp6.reshape(-1, 6)).reshape(len(tr_meta), K_st)

    tl_heads = fit_tuned_lens_heads_per_step(tr["h_last_dec"], tr["gt_idx"], tr["n_cands"], reg_multiclass=100.0)
    tr_m = np.stack([build_margin_features_sequence(tl_heads, tr["h_last_dec"][i], int(tr["n_cands"][i])) for i in range(len(tr_meta))])
    ca_m = np.stack([build_margin_features_sequence(tl_heads, ca["h_last_dec"][i], int(ca["n_cands"][i])) for i in range(len(ca_meta))])
    tr_t = build_cheap_traj_features(tr["h_last_dec"].astype(np.float64))
    ca_t = build_cheap_traj_features(ca["h_last_dec"].astype(np.float64))

    weights_npz: dict[str, np.ndarray] = {}
    tl_meta: list[dict[str, Any]] = []
    for s in range(K_st):
        sm: dict[str, Any] = {}
        for nc_s, hd in tl_heads[s].items():
            if hd["kind"] == "binary":
                weights_npz[f"tl_s{s}_nc{nc_s}_w"] = hd["w"]
                sm[nc_s] = {"kind": "binary", "b": float(hd["b"])}
            else:
                weights_npz[f"tl_s{s}_nc{nc_s}_W"] = hd["W"]
                weights_npz[f"tl_s{s}_nc{nc_s}_b"] = hd["b"]
                sm[nc_s] = {"kind": "multiclass", "n_classes": int(hd["n_classes"])}
        tl_meta.append(sm)

    ca_scores: dict[str, np.ndarray] = {c: np.zeros((len(ca_meta), K_st), dtype=np.float64) for c in CONTROLLER_ORDER}
    st_step_meta: dict[str, list[dict[str, Any]]] = {c: [] for c in CONTROLLER_ORDER}
    for s in range(K_st):
        m_rn = fit_standardized_logistic_cv(tr_t[:, s, 2:3], y_reuse_st[:, s], folds_st, reg_grid=(0.5, 2.0, 8.0))
        ca_scores["resid_norm_reuse"][:, s] = eval_linear_standardized(m_rn, ca_t[:, s, 2:3])

        m_tm = fit_standardized_logistic_cv(tr_m[:, s], y_reuse_st[:, s], folds_st, reg_grid=(0.5, 2.0, 8.0, 32.0))
        ca_scores["tuned_margin_reuse"][:, s] = eval_linear_standardized(m_tm, ca_m[:, s])

        Xtr = build_step_state_matrix(tr["h_last_dec"], tr_t, s)
        Xca = build_step_state_matrix(ca["h_last_dec"], ca_t, s)
        Xtr_b = build_step_state_matrix(tr["h_last_dec"], tr_t, s, tr["bpd_scalars"])
        Xca_b = build_step_state_matrix(ca["h_last_dec"], ca_t, s, ca["bpd_scalars"])

        m_sk = fit_standardized_logistic_cv(Xtr, y_skip_st[:, s], folds_st)
        ca_scores["stop_head_skip"][:, s] = eval_linear_standardized(m_sk, Xca)

        m_re = fit_standardized_logistic_cv(Xtr, y_reuse_st[:, s], folds_st)
        ca_scores["stop_head_reuse"][:, s] = eval_linear_standardized(m_re, Xca)

        m_jr = fit_standardized_logistic_cv(Xtr, 0.5 * y_reuse_st[:, s] + 0.5 * st_p_jvp[:, s], folds_st)
        ca_scores["stop_head_jvp_reuse"][:, s] = eval_linear_standardized(m_jr, Xca)

        m_rb = fit_standardized_logistic_cv(Xtr_b, y_reuse_st[:, s], folds_st)
        ca_scores["stop_head_reuse_bpd"][:, s] = eval_linear_standardized(m_rb, Xca_b)

        for cname, mod in (
            ("resid_norm_reuse", m_rn),
            ("tuned_margin_reuse", m_tm),
            ("stop_head_skip", m_sk),
            ("stop_head_reuse", m_re),
            ("stop_head_jvp_reuse", m_jr),
            ("stop_head_reuse_bpd", m_rb),
        ):
            weights_npz[f"st_{cname}_s{s}_mu"] = mod["mean"]
            weights_npz[f"st_{cname}_s{s}_sd"] = mod["std"]
            weights_npz[f"st_{cname}_s{s}_w"] = mod["weights"]
            st_step_meta[cname].append({"step": s, "bias": mod["bias"], "reg": mod["reg"], "cv_nll": mod["cv_nll"]})

    st_ops = {
        cname: _calibrate_st(ca_meta, ca["correct_full"], ca["correct_skip"] if cname == "stop_head_skip" else ca_corr_r, st_ladder, ca_scores[cname])
        for cname in CONTROLLER_ORDER
    }

    # ===== 2. MULTI-TOKEN HEADS (`mt_train` -> `mt_cal`, `M4_1`-protected ladder!) =====
    mt_agr_tr_r = mt_tr["agr_reusea"] if mt_reuse_mode == "reuse_a" else mt_tr["agr_reuse1"]
    mt_ex_ca_r = mt_ca["exact_reusea"] if mt_reuse_mode == "reuse_a" else mt_ca["exact_reuse1"]
    folds_mt = make_root_folds([m["root_id"] for m in mt_tr_meta], n_folds=4)

    y_skip_mt = mt_tr["agr_skip"].astype(np.float64)
    y_reuse_mt = mt_agr_tr_r.astype(np.float64)

    mt_jvp6 = _load_offline_jvp_teacher_train(jvp_cache_dir, arm, [int(d["decision_visit"]) for d in mt_ladder[:K_mt]], [m["play_id"] for m in mt_tr_meta])
    j_teach_mt = fit_standardized_logistic_cv(mt_jvp6.reshape(-1, 6), y_reuse_mt.ravel(), np.repeat(folds_mt, K_mt), reg_grid=(0.5, 2.0, 8.0, 32.0))
    mt_p_jvp = eval_linear_standardized(j_teach_mt, mt_jvp6.reshape(-1, 6)).reshape(len(mt_tr_meta), K_mt)

    mt_tr_t = build_cheap_traj_features(mt_tr["h_last_dec"].astype(np.float64))
    mt_ca_t = build_cheap_traj_features(mt_ca["h_last_dec"].astype(np.float64))

    mt_scores: dict[str, np.ndarray] = {c: np.zeros((len(mt_ca_meta), K_mt), dtype=np.float64) for c in MT_CONTROLLER_ORDER}
    mt_step_meta: dict[str, list[dict[str, Any]]] = {c: [] for c in MT_CONTROLLER_ORDER}
    for s in range(K_mt):
        m_rn = fit_standardized_logistic_cv(mt_tr_t[:, s, 2:3], y_reuse_mt[:, s], folds_mt, reg_grid=(0.5, 2.0, 8.0))
        mt_scores["resid_norm_reuse"][:, s] = eval_linear_standardized(m_rn, mt_ca_t[:, s, 2:3])

        Xtr = build_step_state_matrix(mt_tr["h_last_dec"], mt_tr_t, s)
        Xca = build_step_state_matrix(mt_ca["h_last_dec"], mt_ca_t, s)
        Xtr_b = build_step_state_matrix(mt_tr["h_last_dec"], mt_tr_t, s, mt_tr["bpd_scalars"])
        Xca_b = build_step_state_matrix(mt_ca["h_last_dec"], mt_ca_t, s, mt_ca["bpd_scalars"])

        m_sk = fit_standardized_logistic_cv(Xtr, y_skip_mt[:, s], folds_mt)
        mt_scores["stop_head_skip"][:, s] = eval_linear_standardized(m_sk, Xca)

        m_re = fit_standardized_logistic_cv(Xtr, y_reuse_mt[:, s], folds_mt)
        mt_scores["stop_head_reuse"][:, s] = eval_linear_standardized(m_re, Xca)

        m_jr = fit_standardized_logistic_cv(Xtr, 0.5 * y_reuse_mt[:, s] + 0.5 * mt_p_jvp[:, s], folds_mt)
        mt_scores["stop_head_jvp_reuse"][:, s] = eval_linear_standardized(m_jr, Xca)

        m_rb = fit_standardized_logistic_cv(Xtr_b, y_reuse_mt[:, s], folds_mt)
        mt_scores["stop_head_reuse_bpd"][:, s] = eval_linear_standardized(m_rb, Xca_b)

        for cname, mod in (
            ("resid_norm_reuse", m_rn),
            ("stop_head_skip", m_sk),
            ("stop_head_reuse", m_re),
            ("stop_head_jvp_reuse", m_jr),
            ("stop_head_reuse_bpd", m_rb),
        ):
            weights_npz[f"mt_{cname}_s{s}_mu"] = mod["mean"]
            weights_npz[f"mt_{cname}_s{s}_sd"] = mod["std"]
            weights_npz[f"mt_{cname}_s{s}_w"] = mod["weights"]
            mt_step_meta[cname].append({"step": s, "bias": mod["bias"], "reg": mod["reg"], "cv_nll": mod["cv_nll"]})

    mt_ops = {
        cname: _calibrate_mt(mt_ca_meta, mt_ca["exact_full"], mt_ca["exact_skip"] if cname == "stop_head_skip" else mt_ex_ca_r, mt_ladder, mt_scores[cname])
        for cname in MT_CONTROLLER_ORDER
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    npz_p = out_dir / f"weights_{arm}.npz"
    np.savez_compressed(npz_p, **weights_npz)
    npz_sha = _sha256_file(npz_p)

    bundle = {
        "schema": "bd-exit-04-frozen-stop-reuse-v2",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arm_name": arm,
        "st_reuse_mode": st_reuse_mode,
        "mt_reuse_mode": mt_reuse_mode,
        "cal_reuse_mode_check": {"st_agr_r1": round(st_r1, 5), "st_agr_ra": round(st_ra, 5), "mt_ex_r1": round(mt_r1, 5), "mt_ex_ra": round(mt_ra, 5)},
        "train_layer_alphas": {str(k): v for k, v in sorted(layer_alphas.items())},
        "weights_npz_file": npz_p.name,
        "weights_npz_sha256": npz_sha,
        "weights_npz_bytes": int(npz_p.stat().st_size),
        "n_st_train_plays": len(tr_meta),
        "n_st_cal_plays": len(ca_meta),
        "n_mt_train_plays": len(mt_tr_meta),
        "n_mt_cal_plays": len(mt_ca_meta),
        "st_cal_full_acc": round(float(ca["correct_full"].mean()), 5),
        "mt_cal_full_exact": round(float(mt_ca["exact_full"].mean()), 5),
        "tuned_lens_meta": tl_meta,
        "offline_jvp_teacher_meta": {"st_reg": j_teach_st["reg"], "mt_reg": j_teach_mt["reg"], "note": "OFFLINE_TEACHER_ONLY_NEVER_RUN_ONLINE"},
        "st_step_models_meta": st_step_meta,
        "mt_step_models_meta": mt_step_meta,
        "st_operating_points": st_ops,
        "mt_operating_points": mt_ops,
    }
    bundle["bundle_sha256"] = json_sha256(bundle)
    out_p = out_dir / f"frozen_{arm}.json"
    out_p.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print(f"[Freeze] {out_p.name} sha={bundle['bundle_sha256'][:16]} st={st_reuse_mode} mt={mt_reuse_mode} npz={npz_p.stat().st_size/1e6:.2f}MB", flush=True)
    for cname in CONTROLLER_ORDER:
        g = st_ops[cname]["gate_ni_2pp"]["cal_metrics"]
        m25 = st_ops[cname]["matched_25pct"]["cal_metrics"]
        mt_str = ""
        if cname in mt_ops:
            mtm = mt_ops[cname]["mt_gate_ni_2pp"]["mt_cal_metrics"]
            mt_str = f" | MT gate: v={mtm['mean_exact_visits']:5.2f}({mtm['visit_savings_frac']*100:4.1f}%) ex={mtm['acc']*100:5.1f}%({mtm['delta_acc']*100:+4.1f},wf={mtm['worst_fam_delta']*100:+4.1f})"
        print(
            f"  {cname:20s} | ST gate: v={g['mean_exact_visits']:5.2f}({g['visit_savings_frac']*100:4.1f}%) acc={g['acc']*100:5.1f}%({g['delta_acc']*100:+4.1f},wf={g['worst_fam_delta']*100:+4.1f}) | "
            f"ST@25%: {m25['acc']*100:5.1f}%({m25['mean_exact_visits']:.1f}v){mt_str}",
            flush=True,
        )
    return bundle


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--jvp-cache-dir", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "frozen_heads")
    ap.add_argument("--receipts-dir", type=Path, default=ROOT / "receipts")
    ap.add_argument("--st-roots-per-family", type=int, default=20)
    ap.add_argument("--mt-roots-per-family", type=int, default=30)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    fresh = build_fresh04_test_cohorts(
        tok,
        st_roots_per_family=args.st_roots_per_family,
        mt_roots_per_family=args.mt_roots_per_family,
    )
    args.receipts_dir.mkdir(parents=True, exist_ok=True)
    (args.receipts_dir / "fresh04_cohort_manifest.json").write_text(
        json.dumps(fresh["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        f"[Fresh04] ST={fresh['manifest']['fresh04_st_test']['n_roots']}r/{fresh['manifest']['fresh04_st_test']['n_plays']}p "
        f"MT={fresh['manifest']['fresh04_mt_test']['n_roots']}r/{fresh['manifest']['fresh04_mt_test']['n_plays']}p "
        f"sealed_reads={fresh['manifest']['firewall']['sealed_reads']}",
        flush=True,
    )
    for arm in ("30m_q1_ord", "30m_q2_ord"):
        _fit_and_freeze_arm(args.cache_dir, args.jvp_cache_dir, arm, args.out_dir)


if __name__ == "__main__":
    main()
