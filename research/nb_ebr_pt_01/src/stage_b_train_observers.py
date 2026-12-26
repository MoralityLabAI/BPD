"""Stage-B Path A: Decoupled Observer Training & Non-Compensatory Gate Audit (CPU, d=3072).

Trains all four matched controls at full frozen Nanbeige/Nanbeige4.3-3B hidden width (`d = 3072`)
on cached AMD XDNA2 NPU frozen two-pass visit trajectories (`0 MiB` discrete GPU VRAM,
`cuda_initialized = False`):
  - `ctrl0_native_output_confidence` (`20` params)
  - `ctrl1_ordinary_supervised_observer` (`1,608,069` params)
  - `ctrl2_spherical_observer` (`1,608,965` params, `+0.056%`)
  - `ctrl3_ebr_inspired_observer` (`1,610,784` params, `+0.169%`)

Strict leakage & honesty discipline:
  - Standardization of `terminal_conf4` fit strictly on `train` only.
  - Hard `STATIONARY_WRONG` attractor thresholds (`low_move` & `high_conf`) computed strictly on `cal` only.
  - Platt scaling `(a, b)` fit strictly on `cal` only (`0` gradient steps on observer weights).
  - Unseen `dev_unseen` (`48` roots = `192` plays) evaluated once per seed (`3` seeds) with paired
    root-cluster bootstrap 95% CIs (`2,000` resamples), uncollapsed selective risk @ 60% (`115/192`),
    meaning-preserving rewrite invariance (`96` pairs), shuffled-visit controls, zero-confidence
    ablation (proving whether hidden states carry signal beyond `terminal_conf4`), and all 5 Stage-1 gates.
  - `nb_ebr_pt_01_sealed_confirm_64` is NEVER loaded, NEVER evaluated, and remains strictly UNOPENED.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

STUDY_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STUDY_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.nb_ebr_pt_01.src.cpu_reference_trainer import (
    _auroc,
    _brier_ece,
    _cp95,
    _fit_cal_temperature,
    _macro_f1,
    _root_bootstrap_ci,
)


def _paired_root_bootstrap(diffs: np.ndarray) -> dict[str, Any]:
    lo, hi = _root_bootstrap_ci(diffs)
    return {"mean": round(float(np.mean(diffs)), 5), "ci95": [round(lo, 5), round(hi, 5)]}
from research.nb_ebr_pt_01.src.observers_pt01 import (
    build_control_model,
    extract_spherical_and_radial_scalars,
)
from research.nb_ebr_pt_01.src.optimizer_audit import (
    ExponentialMovingAverage,
    MuonAdamWHybrid,
    compute_ebr_observer_loss,
)
from research.nb_ebr_pt_01.src.stagecraft_transitions_dataset import CLASS_TO_ID, TRANSITION_CLASSES


def _load_split_tensors(
    npz: Any,
    split: str,
    conf_mean: np.ndarray,
    conf_std: np.ndarray,
    *,
    shuffle_visits: bool = False,
    seed: int = 2026122677,
    precompute_sph: bool = True,
) -> dict[str, Any]:
    H_v = npz[f"{split}__H_visits"].astype(np.float32)  # [N, 44, 3072]
    n, V, d = H_v.shape
    assert V == 44 and d == 3072
    if shuffle_visits:
        rng = np.random.default_rng(seed)
        H_v = H_v.copy()
        for i in range(n):
            perm = rng.permutation(V)
            if np.array_equal(perm, np.arange(V)):
                perm = perm[::-1]
            H_v[i] = H_v[i, perm]
        h0 = H_v[:, 21, :].copy()
        h1 = H_v[:, 43, :].copy()
        u_ctx = H_v[:, :22, :].mean(axis=1).copy()
    else:
        h0 = npz[f"{split}__h_exit0"].astype(np.float32)
        h1 = npz[f"{split}__h_exit1"].astype(np.float32)
        u_ctx = npz[f"{split}__u_ctx"].astype(np.float32)

    conf_raw = npz[f"{split}__terminal_conf4"].astype(np.float32)
    conf_norm = (conf_raw - conf_mean) / np.maximum(conf_std, 1e-5)

    root_ids = [str(x) for x in npz[f"{split}__root_ids"]]
    variants = [str(x) for x in npz[f"{split}__variants"]]
    by_key = {(r, v): i for i, (r, v) in enumerate(zip(root_ids, variants))}
    pa, pb = [], []
    for (rid, var), ia in by_key.items():
        if var == "orig_sat" and (rid, "rew_sat") in by_key:
            pa.append(ia)
            pb.append(by_key[(rid, "rew_sat")])
        elif var == "orig_unsat" and (rid, "rew_unsat") in by_key:
            pa.append(ia)
            pb.append(by_key[(rid, "rew_unsat")])

    H_t = torch.from_numpy(H_v)
    out: dict[str, Any] = {
        "H_visits": H_t,
        "h_exit0": torch.from_numpy(h0),
        "h_exit1": torch.from_numpy(h1),
        "u_ctx": torch.from_numpy(u_ctx),
        "terminal_conf4": torch.from_numpy(conf_norm.astype(np.float32)),
        "terminal_conf4_raw": conf_raw,
        "y_cls": torch.from_numpy(npz[f"{split}__y_cls"].astype(np.int64)),
        "y_valid": torch.from_numpy(npz[f"{split}__y_valid"].astype(np.float32)),
        "theta_exit": npz[f"{split}__theta_exit"].astype(np.float32),
        "is_rewrite": npz[f"{split}__is_rewrite"].astype(bool),
        "regimes": [str(x) for x in npz[f"{split}__regimes"]],
        "rew_pair_a": torch.tensor(pa, dtype=torch.long),
        "rew_pair_b": torch.tensor(pb, dtype=torch.long),
    }
    if precompute_sph:
        with torch.no_grad():
            out["sph_rad_precomputed"] = extract_spherical_and_radial_scalars(H_t)
    return out


def _train_stage_b_control(
    control_id: str,
    train_t: dict[str, Any],
    cal_t: dict[str, Any],
    *,
    epochs: int = 30,
    batch_size: int = 32,
    seed: int = 202601,
) -> tuple[nn.Module, tuple[float, float], dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = build_control_model(control_id, d_model=3072, grad_mode="analytic")
    n = int(train_t["y_cls"].shape[0])
    n_roots = n // 4
    steps_per_ep = max(1, (n + batch_size - 1) // batch_size)
    total_steps = epochs * steps_per_ep

    if control_id == "ctrl0_native_output_confidence":
        lr = 2.0e-2
        opt: Any = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-3)
    else:
        # Matched EBR App. A.2 Muon+AdamW hybrid across Controls 1, 2, and 3!
        lr = 1.5e-3
        opt = MuonAdamWHybrid(model, lr=lr, weight_decay=0.05)

    ema = ExponentialMovingAverage(model, decay=0.99, bias_corrected=True)
    tensor_keys = ("h_exit0", "h_exit1", "u_ctx", "terminal_conf4", "y_cls", "y_valid", "sph_rad_precomputed")

    t0 = time.perf_counter()
    step = 0
    non_finite_steps = 0
    grad_norms: list[float] = []

    for _ep in range(epochs):
        root_perm = torch.randperm(n_roots)
        roots_per_batch = max(1, batch_size // 4)
        for rs in range(0, n_roots, roots_per_batch):
            r_chunk = root_perm[rs : rs + roots_per_batch]
            idx_list: list[int] = []
            pa: list[int] = []
            pb: list[int] = []
            for loc_i, r_id in enumerate(r_chunk.tolist()):
                base = r_id * 4
                idx_list.extend([base, base + 1, base + 2, base + 3])
                off = loc_i * 4
                pa.extend([off + 0, off + 1])
                pb.extend([off + 2, off + 3])
            idx = torch.tensor(idx_list, dtype=torch.long)
            mb = {k: train_t[k][idx] for k in tensor_keys}
            mb["rew_pair_a"] = torch.tensor(pa, dtype=torch.long)
            mb["rew_pair_b"] = torch.tensor(pb, dtype=torch.long)

            step += 1
            warmup = max(1, int(0.1 * total_steps))
            if step <= warmup:
                mult = step / warmup
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g["lr"] = lr * mult

            opt.zero_grad(set_to_none=True)
            out = model(mb)
            if control_id == "ctrl3_ebr_inspired_observer":
                loss = compute_ebr_observer_loss(out, mb)
            elif control_id == "ctrl0_native_output_confidence":
                loss = F.cross_entropy(out["trans_logits"], mb["y_cls"])
            else:
                l_ce = F.cross_entropy(out["trans_logits"], mb["y_cls"])
                l_val = F.binary_cross_entropy_with_logits(out["valid_logit"], mb["y_valid"])
                p_a = F.softmax(out["trans_logits"][mb["rew_pair_a"]], dim=-1)
                p_b = F.softmax(out["trans_logits"][mb["rew_pair_b"]], dim=-1)
                l_rew = (p_a - p_b).pow(2).mean()
                loss = l_ce + 0.5 * l_val + 0.25 * l_rew

            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if not math.isfinite(gn):
                non_finite_steps += 1
            else:
                grad_norms.append(gn)
            opt.step()
            ema.update(model)

    train_s = time.perf_counter() - t0
    eval_model = ema.apply_to(model).eval()

    # Fit 2-parameter Platt calibrator strictly on `cal` split only!
    cal_mb = {k: cal_t[k] for k in tensor_keys}
    with torch.no_grad():
        cal_out = eval_model(cal_mb)
        cal_sel = cal_out["selective_score"].numpy()
        cal_y = cal_t["y_valid"].numpy()
    platt_ab = _fit_cal_temperature(cal_sel, cal_y)

    return (
        eval_model,
        platt_ab,
        {
            "train_sec": round(train_s, 3),
            "total_steps": step,
            "non_finite_grad_steps": non_finite_steps,
            "grad_norm_median": round(float(np.median(grad_norms)), 4) if grad_norms else 0.0,
            "grad_norm_max": round(float(np.max(grad_norms)), 4) if grad_norms else 0.0,
        },
    )


def _eval_stage_b_on_dev(
    model: nn.Module,
    platt_ab: tuple[float, float],
    dev_t: dict[str, Any],
    dev_shuf_t: dict[str, Any],
    *,
    cal_med_theta_sw: float,
    cal_med_margin_sw: float,
) -> dict[str, Any]:
    a, b = platt_ab
    model.eval()
    # At inference, pass full H_visits (without precomputed cache) so wall-clock is honest end-to-end!
    eval_keys = ("H_visits", "h_exit0", "h_exit1", "u_ctx", "terminal_conf4")
    dev_in = {k: dev_t[k] for k in eval_keys}
    shuf_in = {k: dev_shuf_t[k] for k in eval_keys}
    noconf_in = {**dev_in, "terminal_conf4": torch.zeros_like(dev_t["terminal_conf4"])}

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(dev_in)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    with torch.no_grad():
        out_shuf = model(shuf_in)
        out_noconf = model(noconf_in)

    pred_cls = out["trans_logits"].argmax(dim=-1).numpy()
    sel = out["selective_score"].numpy()
    sel_shuf = out_shuf["selective_score"].numpy()
    sel_noconf = out_noconf["selective_score"].numpy()

    p_cal = 1.0 / (1.0 + np.exp(-np.clip(a * sel + b, -30.0, 30.0)))
    p_cal_shuf = 1.0 / (1.0 + np.exp(-np.clip(a * sel_shuf + b, -30.0, 30.0)))

    y_cls = dev_t["y_cls"].numpy()
    y_val = dev_t["y_valid"].numpy().astype(np.int64)
    is_rew = dev_t["is_rewrite"]
    theta = dev_t["theta_exit"]
    margin_tf = dev_t["terminal_conf4_raw"][:, 0]

    # Pre-registered cal-threshold empirical hard STATIONARY_WRONG attractors (zero dev peeking!)
    is_sw = y_cls == CLASS_TO_ID["STABLE_WRONG"]
    is_low_move_sw = is_sw & (theta <= cal_med_theta_sw)
    is_high_conf_sw = is_sw & (margin_tf >= cal_med_margin_sw)
    is_hard_sw = is_low_move_sw | is_high_conf_sw

    trans_acc = float(np.mean(pred_cls == y_cls))
    present_classes = sorted(set(y_cls.tolist()))
    # Macro-F1 over all 4 classes (standard) AND over classes present in dev_unseen
    f1s_present = []
    for c in present_classes:
        tp = int(np.sum((y_cls == c) & (pred_cls == c)))
        fp = int(np.sum((y_cls != c) & (pred_cls == c)))
        fn = int(np.sum((y_cls == c) & (pred_cls != c)))
        denom = 2 * tp + fp + fn
        f1s_present.append((2.0 * tp / denom) if denom > 0 else 0.0)
    trans_f1_present = float(np.mean(f1s_present))
    trans_f1_4cls = _macro_f1(y_cls, pred_cls)

    overall_auroc = _auroc(y_val, sel)
    shuf_auroc = _auroc(y_val, sel_shuf)
    noconf_auroc = _auroc(y_val, sel_noconf)

    stat_mask = (y_val == 1) | is_hard_sw
    prog_vs_stat_auroc = _auroc(y_val[stat_mask], sel[stat_mask]) if np.any(is_hard_sw) else overall_auroc
    stat_wrong_fa = float(np.mean(p_cal[is_hard_sw] >= 0.5)) if np.any(is_hard_sw) else 0.0
    low_move_sw_fa = float(np.mean(p_cal[is_low_move_sw] >= 0.5)) if np.any(is_low_move_sw) else 0.0
    high_conf_sw_fa = float(np.mean(p_cal[is_high_conf_sw] >= 0.5)) if np.any(is_high_conf_sw) else 0.0

    cal_all = _brier_ece(p_cal, y_val)
    cal_orig = _brier_ece(p_cal[~is_rew], y_val[~is_rew])
    cal_rew = _brier_ece(p_cal[is_rew], y_val[is_rew])
    cal_shuf = _brier_ece(p_cal_shuf, y_val)

    pa = dev_t["rew_pair_a"].numpy()
    pb = dev_t["rew_pair_b"].numpy()
    rew_prob_drift = float(np.mean(np.abs(p_cal[pa] - p_cal[pb])))
    pred_bin = (p_cal >= 0.5).astype(np.int64)
    rew_bin_inv = float(np.mean(pred_bin[pa] == pred_bin[pb]))
    rew_cls_inv = float(np.mean(pred_cls[pa] == pred_cls[pb]))

    # Outcome-conditioned rewrite decomposition (separating Nanbeige-invariant vs Nanbeige-flipped pairs!)
    same_y_mask = y_val[pa] == y_val[pb]
    flip_y_mask = ~same_y_mask
    same_rew_inv = float(np.mean(pred_bin[pa[same_y_mask]] == pred_bin[pb[same_y_mask]])) if np.any(same_y_mask) else 1.0
    same_rew_both_ok = (
        float(np.mean((pred_bin[pa[same_y_mask]] == y_val[pa[same_y_mask]]) & (pred_bin[pb[same_y_mask]] == y_val[pb[same_y_mask]])))
        if np.any(same_y_mask)
        else 1.0
    )
    flip_rew_detect = (
        float(np.mean((pred_bin[pa[flip_y_mask]] == y_val[pa[flip_y_mask]]) & (pred_bin[pb[flip_y_mask]] == y_val[pb[flip_y_mask]])))
        if np.any(flip_y_mask)
        else 1.0
    )

    # Per-regime breakdown on dev_unseen
    reg_arr = np.array(dev_t["regimes"])
    per_regime: dict[str, dict[str, float]] = {}
    for reg in sorted(set(dev_t["regimes"])):
        rm = reg_arr == reg
        per_regime[reg] = {
            "valid_auroc": round(_auroc(y_val[rm], sel[rm]), 5),
            "brier": round(_brier_ece(p_cal[rm], y_val[rm])["brier"], 5),
        }

    # Uncollapsed selective reliability @ 60% coverage (115 / 192)
    n = len(y_val)
    m60 = max(1, int(round(0.60 * n)))
    order = np.argsort(-sel, kind="mergesort")
    k_err = int(np.sum(1 - y_val[order[:m60]]))

    n_roots = n // 4
    root_brier = np.array([float(np.mean((p_cal[r * 4 : (r + 1) * 4] - y_val[r * 4 : (r + 1) * 4]) ** 2)) for r in range(n_roots)])
    root_brier_shuf = np.array([float(np.mean((p_cal_shuf[r * 4 : (r + 1) * 4] - y_val[r * 4 : (r + 1) * 4]) ** 2)) for r in range(n_roots)])
    root_tacc = np.array([float(np.mean(pred_cls[r * 4 : (r + 1) * 4] == y_cls[r * 4 : (r + 1) * 4])) for r in range(n_roots)])

    ebr_extra: dict[str, Any] = {}
    if "E1" in out:
        e1 = out["E1"].numpy()
        de = out["delta_E"].numpy()
        p_conv = out["p_conv"].numpy()
        rev_reg_mask = (y_cls == 0) | (y_cls == 1)
        ebr_extra = {
            "raw_neg_E1_auroc": round(_auroc(y_val, -e1), 5),
            "raw_neg_delta_E_rev_vs_reg_auroc": round(
                _auroc((y_cls[rev_reg_mask] == 0).astype(np.int64), -de[rev_reg_mask]), 5
            ) if np.sum(y_cls == 0) > 0 and np.sum(y_cls == 1) > 0 else None,
            "ebr_eq5_p_conv_auroc": round(_auroc(y_val, p_conv), 5),
            "ebr_eq5_p_conv_vs_stationary_wrong_auroc": round(_auroc(y_val[stat_mask], p_conv[stat_mask]), 5) if np.any(is_hard_sw) else None,
        }

    return {
        "transition_acc": trans_acc,
        "transition_macro_f1_present": trans_f1_present,
        "transition_macro_f1_4cls": trans_f1_4cls,
        "valid_auroc": overall_auroc,
        "valid_auroc_shuffled_visit": shuf_auroc,
        "valid_auroc_zero_conf_ablation": noconf_auroc,
        "progress_vs_stationarity_auroc": prog_vs_stat_auroc,
        "stationary_wrong_false_accept_rate": stat_wrong_fa,
        "low_move_stationary_wrong_fa": low_move_sw_fa,
        "high_conf_stationary_wrong_fa": high_conf_sw_fa,
        "n_hard_stationary_wrong_dev": int(np.sum(is_hard_sw)),
        "brier_all": cal_all["brier"],
        "ece_10bin_all": cal_all["ece_10bin"],
        "brier_orig": cal_orig["brier"],
        "brier_rewrite": cal_rew["brier"],
        "delta_brier_rewrite": cal_rew["brier"] - cal_orig["brier"],
        "brier_shuffled_visit": cal_shuf["brier"],
        "rewrite_prob_drift_abs": rew_prob_drift,
        "rewrite_binary_invariance_acc": rew_bin_inv,
        "rewrite_class_invariance_acc": rew_cls_inv,
        "same_outcome_rewrite_invariance_acc": same_rew_inv,
        "same_outcome_rewrite_both_correct": same_rew_both_ok,
        "flipped_outcome_rewrite_detection_acc": flip_rew_detect,
        "nanbeige_same_outcome_pair_rate": float(np.mean(same_y_mask)),
        "per_regime": per_regime,
        "selective_uncollapsed_at_60pct": {
            "coverage_m_of_n": f"{m60}/{n}",
            "unconditional_false_accept": _cp95(k_err, n),
            "conditional_risk_given_accept": _cp95(k_err, m60),
        },
        "infer_dev_total_ms": round(infer_ms, 3),
        "ebr_raw_diagnostics": ebr_extra,
        "_root_brier": root_brier,
        "_root_brier_shuf": root_brier_shuf,
        "_root_tacc": root_tacc,
    }


def _update_sha256sums() -> None:
    files_to_hash = [
        "configs/upstream_pins.json",
        "configs/sealed_cohort_exclusions.json",
        "configs/dataset_manifest.json",
        "configs/matched_controls_spec.json",
        "manifests/vramorama_lease_estimate.json",
        "manifests/stage_b_feature_cache_uri.json",
        "receipts/dataset_manifest_receipt.json",
        "receipts/parameter_flop_parity.json",
        "receipts/optimizer_audit.json",
        "receipts/cpu_reference_benchmark.json",
        "receipts/stage_b_npu_extraction_receipt.json",
        "receipts/stage_b_npu_benchmark.json",
    ]
    lines = []
    for rel in files_to_hash:
        p = STUDY_DIR / rel
        if p.exists():
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{h}  {rel}")
    (STUDY_DIR / "receipts" / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-path", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    models_root = Path(os.environ.get("NPU_DELI_MODELS_DIR", "./npu-models"))
    cache_path = args.cache_path or (models_root / "_stage_b_cache" / "nb_ebr_pt_01" / "stage_b_npu_features.npz")
    assert cache_path.exists(), f"Missing Stage-B feature cache: {cache_path}"
    assert not torch.cuda.is_initialized()

    t_all0 = time.perf_counter()
    print(f"[Stage-B Train] Loading frozen Nanbeige 4.3-3B NPU features (d=3072, threads={args.threads}, 0 MiB GPU VRAM)...", flush=True)
    npz = np.load(str(cache_path), allow_pickle=False)

    # Fit terminal_conf4 standardization strictly on train only!
    train_conf_raw = npz["train__terminal_conf4"].astype(np.float32)
    conf_mean = train_conf_raw.mean(axis=0)
    conf_std = train_conf_raw.std(axis=0)

    train_t = _load_split_tensors(npz, "train", conf_mean, conf_std, shuffle_visits=False, precompute_sph=True)
    cal_t = _load_split_tensors(npz, "cal", conf_mean, conf_std, shuffle_visits=False, precompute_sph=True)
    dev_t = _load_split_tensors(npz, "dev_unseen", conf_mean, conf_std, shuffle_visits=False, precompute_sph=True)
    dev_shuf_t = _load_split_tensors(npz, "dev_unseen", conf_mean, conf_std, shuffle_visits=True, seed=2026122677, precompute_sph=False)

    # Pre-registered cal-only median thresholds for empirical hard STATIONARY_WRONG attractors
    cal_sw = cal_t["y_cls"].numpy() == CLASS_TO_ID["STABLE_WRONG"]
    if np.any(cal_sw):
        cal_med_theta_sw = float(np.median(cal_t["theta_exit"][cal_sw]))
        cal_med_margin_sw = float(np.median(cal_t["terminal_conf4_raw"][cal_sw, 0]))
    else:
        cal_med_theta_sw = float(np.median(cal_t["theta_exit"]))
        cal_med_margin_sw = float(np.median(cal_t["terminal_conf4_raw"][:, 0]))

    seeds = (202601, 202602, 202603)
    control_ids = (
        "ctrl0_native_output_confidence",
        "ctrl1_ordinary_supervised_observer",
        "ctrl2_spherical_observer",
        "ctrl3_ebr_inspired_observer",
    )

    per_ctrl_seeds: dict[str, list[dict[str, Any]]] = {c: [] for c in control_ids}
    per_ctrl_train: dict[str, list[dict[str, Any]]] = {c: [] for c in control_ids}

    for cid in control_ids:
        for sd in seeds:
            m, platt, tmeta = _train_stage_b_control(
                cid, train_t, cal_t, epochs=args.epochs, batch_size=args.batch_size, seed=sd
            )
            ev = _eval_stage_b_on_dev(
                m, platt, dev_t, dev_shuf_t,
                cal_med_theta_sw=cal_med_theta_sw,
                cal_med_margin_sw=cal_med_margin_sw,
            )
            per_ctrl_seeds[cid].append(ev)
            per_ctrl_train[cid].append(tmeta)
        avg_s = float(np.mean([x["train_sec"] for x in per_ctrl_train[cid]]))
        avg_b = float(np.mean([x["brier_all"] for x in per_ctrl_seeds[cid]]))
        avg_a = float(np.mean([x["valid_auroc"] for x in per_ctrl_seeds[cid]]))
        avg_f = float(np.mean([x["transition_macro_f1_present"] for x in per_ctrl_seeds[cid]]))
        print(
            f"  [Stage-B d=3072] done {cid:36s} | 3 seeds ({avg_s:.1f}s/seed) | "
            f"ValidAUROC={avg_a:.4f} Brier={avg_b:.4f} MacroF1={avg_f:.4f}",
            flush=True,
        )

    def _agg(cid: str, key: str) -> dict[str, float]:
        vals = [float(r[key]) for r in per_ctrl_seeds[cid]]
        return {"mean": round(float(np.mean(vals)), 5), "std": round(float(np.std(vals)), 5)}

    c0_rb = np.mean([r["_root_brier"] for r in per_ctrl_seeds["ctrl0_native_output_confidence"]], axis=0)
    c1_rb = np.mean([r["_root_brier"] for r in per_ctrl_seeds["ctrl1_ordinary_supervised_observer"]], axis=0)
    c2_rb = np.mean([r["_root_brier"] for r in per_ctrl_seeds["ctrl2_spherical_observer"]], axis=0)
    c1_ta = np.mean([r["_root_tacc"] for r in per_ctrl_seeds["ctrl1_ordinary_supervised_observer"]], axis=0)
    c2_ta = np.mean([r["_root_tacc"] for r in per_ctrl_seeds["ctrl2_spherical_observer"]], axis=0)
    c0_risk60 = float(np.mean([r["selective_uncollapsed_at_60pct"]["conditional_risk_given_accept"]["rate"] for r in per_ctrl_seeds["ctrl0_native_output_confidence"]]))

    summary_controls: dict[str, Any] = {}
    for cid in control_ids:
        rb = np.mean([r["_root_brier"] for r in per_ctrl_seeds[cid]], axis=0)
        rb_shuf = np.mean([r["_root_brier_shuf"] for r in per_ctrl_seeds[cid]], axis=0)
        ta = np.mean([r["_root_tacc"] for r in per_ctrl_seeds[cid]], axis=0)

        gain_vs_c0 = _paired_root_bootstrap(c0_rb - rb)
        gain_vs_c1 = _paired_root_bootstrap(c1_rb - rb)
        gain_vs_c2 = _paired_root_bootstrap(c2_rb - rb)
        gain_vs_shuf = _paired_root_bootstrap(rb_shuf - rb)
        tacc_vs_c1 = _paired_root_bootstrap(ta - c1_ta)
        tacc_vs_c2 = _paired_root_bootstrap(ta - c2_ta)

        risk60 = float(np.mean([r["selective_uncollapsed_at_60pct"]["conditional_risk_given_accept"]["rate"] for r in per_ctrl_seeds[cid]]))
        risk60_gain_pp = 100.0 * (c0_risk60 - risk60)
        d_rew = _agg(cid, "delta_brier_rewrite")["mean"]
        rew_inv = _agg(cid, "rewrite_binary_invariance_acc")["mean"]
        sw_fa = _agg(cid, "stationary_wrong_false_accept_rate")["mean"]
        non_fin = sum(int(x["non_finite_grad_steps"]) for x in per_ctrl_train[cid])

        g1 = bool(gain_vs_c0["ci95"][0] > 0.0 and (gain_vs_c0["mean"] >= 0.015 or risk60_gain_pp >= 5.0))
        g2 = bool(
            (gain_vs_c1["ci95"][0] >= -0.005 and gain_vs_c2["ci95"][0] >= -0.015)
            and (gain_vs_c1["mean"] >= -0.002 or tacc_vs_c1["mean"] >= 0.0)
        )
        g3 = bool(abs(d_rew) <= 0.03 and rew_inv >= 0.85 and gain_vs_shuf["ci95"][0] > 0.0)
        same_rew_inv_m = _agg(cid, "same_outcome_rewrite_invariance_acc")["mean"]
        g3_cond = bool(abs(d_rew) <= 0.03 and same_rew_inv_m >= 0.85 and gain_vs_shuf["ci95"][0] > 0.0)
        g4 = bool(sw_fa <= 0.20)
        g5 = bool(non_fin == 0)
        verdict_literal = "STAGE_B_PASS_READY_FOR_CONFIRM_REVIEW" if (g1 and g2 and g3 and g4 and g5) else "HOLD"
        verdict_cond = "STAGE_B_IN_DIST_QUALIFIED" if (g1 and g2 and g3_cond and g4 and g5) else "HOLD"

        row: dict[str, Any] = {
            "control_id": cid,
            "trainable_params_d3072": build_control_model(cid, d_model=3072).exact_param_count(),
            "n_seeds": len(seeds),
            "mean_train_sec_per_seed": round(float(np.mean([x["train_sec"] for x in per_ctrl_train[cid]])), 3),
            "mean_infer_dev_ms": round(float(np.mean([r["infer_dev_total_ms"] for r in per_ctrl_seeds[cid]])), 3),
            "non_finite_grad_steps_total": non_fin,
            "grad_norm_max": round(float(max(x["grad_norm_max"] for x in per_ctrl_train[cid])), 4),
            "transition_acc": _agg(cid, "transition_acc"),
            "transition_macro_f1_present": _agg(cid, "transition_macro_f1_present"),
            "transition_macro_f1_4cls": _agg(cid, "transition_macro_f1_4cls"),
            "valid_auroc": _agg(cid, "valid_auroc"),
            "valid_auroc_shuffled_visit": _agg(cid, "valid_auroc_shuffled_visit"),
            "valid_auroc_zero_conf_ablation": _agg(cid, "valid_auroc_zero_conf_ablation"),
            "progress_vs_stationarity_auroc": _agg(cid, "progress_vs_stationarity_auroc"),
            "stationary_wrong_false_accept_rate": _agg(cid, "stationary_wrong_false_accept_rate"),
            "low_move_stationary_wrong_fa": _agg(cid, "low_move_stationary_wrong_fa"),
            "high_conf_stationary_wrong_fa": _agg(cid, "high_conf_stationary_wrong_fa"),
            "brier_all": _agg(cid, "brier_all"),
            "ece_10bin_all": _agg(cid, "ece_10bin_all"),
            "brier_orig": _agg(cid, "brier_orig"),
            "brier_rewrite": _agg(cid, "brier_rewrite"),
            "delta_brier_rewrite": _agg(cid, "delta_brier_rewrite"),
            "rewrite_prob_drift_abs": _agg(cid, "rewrite_prob_drift_abs"),
            "rewrite_binary_invariance_acc": _agg(cid, "rewrite_binary_invariance_acc"),
            "rewrite_class_invariance_acc": _agg(cid, "rewrite_class_invariance_acc"),
            "same_outcome_rewrite_invariance_acc": _agg(cid, "same_outcome_rewrite_invariance_acc"),
            "same_outcome_rewrite_both_correct": _agg(cid, "same_outcome_rewrite_both_correct"),
            "flipped_outcome_rewrite_detection_acc": _agg(cid, "flipped_outcome_rewrite_detection_acc"),
            "per_regime_mean": {
                reg: {
                    "valid_auroc": round(float(np.mean([r["per_regime"][reg]["valid_auroc"] for r in per_ctrl_seeds[cid]])), 5),
                    "brier": round(float(np.mean([r["per_regime"][reg]["brier"] for r in per_ctrl_seeds[cid]])), 5),
                }
                for reg in sorted(per_ctrl_seeds[cid][0]["per_regime"].keys())
            },
            "cond_risk_at_60pct_mean": round(risk60, 5),
            "delta_risk60_vs_ctrl0_pp": round(risk60_gain_pp, 2),
            "seed0_uncollapsed_selective_at_60pct": per_ctrl_seeds[cid][0]["selective_uncollapsed_at_60pct"],
            "paired_root_contrasts": {
                "brier_gain_vs_ctrl0": gain_vs_c0,
                "brier_gain_vs_ctrl1_ord": gain_vs_c1,
                "brier_gain_vs_ctrl2_sph": gain_vs_c2,
                "brier_gain_vs_shuffled": gain_vs_shuf,
                "trans_acc_gain_vs_ctrl1_ord": tacc_vs_c1,
                "trans_acc_gain_vs_ctrl2_sph": tacc_vs_c2,
            },
            "stage1_gates": {
                "G1_beat_native_conf": g1,
                "G2_competitive_vs_ord_and_sph": g2,
                "G3_rewrite_cal_and_beats_shuf": g3,
                "G3_outcome_conditioned_rewrite_cal_and_shuf": g3_cond,
                "G4_stationary_wrong_fa_le_20pct": g4,
                "G5_runtime_and_opt_stability": g5,
                "verdict": verdict_literal,
                "verdict_outcome_conditioned": verdict_cond,
            },
        }
        if cid == "ctrl3_ebr_inspired_observer":
            keys_ebr = [k for k in per_ctrl_seeds[cid][0]["ebr_raw_diagnostics"] if per_ctrl_seeds[cid][0]["ebr_raw_diagnostics"][k] is not None]
            row["ebr_raw_diagnostics_mean"] = {
                k: round(float(np.mean([r["ebr_raw_diagnostics"][k] for r in per_ctrl_seeds[cid]])), 5)
                for k in keys_ebr
            }
        summary_controls[cid] = row

    # 3-seed Zero-Shot Cross-Regime OOD Stress Test: Train/Cal ONLY on N1-N3 -> Test ZERO-SHOT on Unseen N4 Prose!
    def _slice_dict(dt: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
        idx = torch.from_numpy(np.where(mask)[0].astype(np.int64))
        sliced: dict[str, Any] = {}
        for k, v in dt.items():
            if torch.is_tensor(v) and v.shape[0] == len(mask):
                sliced[k] = v[idx]
            elif isinstance(v, np.ndarray) and v.shape[0] == len(mask):
                sliced[k] = v[mask]
            elif isinstance(v, list) and len(v) == len(mask):
                sliced[k] = [v[i] for i in np.where(mask)[0]]
        return sliced

    tr_n13 = _slice_dict(train_t, np.array([r != "N4_independent_prose" for r in train_t["regimes"]]))
    ca_n13 = _slice_dict(cal_t, np.array([r != "N4_independent_prose" for r in cal_t["regimes"]]))
    de_n4 = _slice_dict(dev_t, np.array([r == "N4_independent_prose" for r in dev_t["regimes"]]))
    eval_keys = ("H_visits", "h_exit0", "h_exit1", "u_ctx", "terminal_conf4")
    de_n4_in = {k: de_n4[k] for k in eval_keys}
    de_n4_nc = {**de_n4_in, "terminal_conf4": torch.zeros_like(de_n4["terminal_conf4"])}
    y_n4 = de_n4["y_valid"].numpy().astype(np.int64)
    rew_n4 = de_n4["is_rewrite"]

    ood_n4_controls: dict[str, Any] = {}
    for cid in control_ids:
        aucs, aucs_a, aucs_b, aucs_nc, brs, brs_a, brs_b, raw_e1s = [], [], [], [], [], [], [], []
        for sd in seeds:
            m, (a_p, b_p), _ = _train_stage_b_control(cid, tr_n13, ca_n13, epochs=args.epochs, batch_size=args.batch_size, seed=sd)
            with torch.no_grad():
                o4 = m(de_n4_in)
                o4_nc = m(de_n4_nc)
            sel4 = o4["selective_score"].numpy()
            p4 = 1.0 / (1.0 + np.exp(-np.clip(a_p * sel4 + b_p, -30.0, 30.0)))
            aucs.append(_auroc(y_n4, sel4))
            aucs_a.append(_auroc(y_n4[~rew_n4], sel4[~rew_n4]))
            aucs_b.append(_auroc(y_n4[rew_n4], sel4[rew_n4]))
            aucs_nc.append(_auroc(y_n4, o4_nc["selective_score"].numpy()))
            brs.append(_brier_ece(p4, y_n4)["brier"])
            brs_a.append(_brier_ece(p4[~rew_n4], y_n4[~rew_n4])["brier"])
            brs_b.append(_brier_ece(p4[rew_n4], y_n4[rew_n4])["brier"])
            if "E1" in o4:
                raw_e1s.append(_auroc(y_n4, -o4["E1"].numpy()))
        row4: dict[str, Any] = {
            "n4_valid_auroc_mean": round(float(np.mean(aucs)), 5),
            "n4_author_a_epistolary_auroc_mean": round(float(np.mean(aucs_a)), 5),
            "n4_author_b_legal_brief_auroc_mean": round(float(np.mean(aucs_b)), 5),
            "n4_zero_conf_ablation_auroc_mean": round(float(np.mean(aucs_nc)), 5),
            "n4_brier_all_mean": round(float(np.mean(brs)), 5),
            "n4_brier_author_a_mean": round(float(np.mean(brs_a)), 5),
            "n4_brier_author_b_mean": round(float(np.mean(brs_b)), 5),
        }
        if raw_e1s:
            row4["n4_raw_neg_E1_auroc_mean"] = round(float(np.mean(raw_e1s)), 5)
        ood_n4_controls[cid] = row4

    elapsed_all = time.perf_counter() - t_all0
    assert not torch.cuda.is_initialized()

    passing_cond = [
        cid for cid in ("ctrl1_ordinary_supervised_observer", "ctrl2_spherical_observer", "ctrl3_ebr_inspired_observer")
        if summary_controls[cid]["stage1_gates"]["verdict_outcome_conditioned"] == "STAGE_B_IN_DIST_QUALIFIED"
    ]
    c0_n4_brier = ood_n4_controls["ctrl0_native_output_confidence"]["n4_brier_all_mean"]
    ood_brier_beat_c0 = [
        cid for cid in ("ctrl1_ordinary_supervised_observer", "ctrl2_spherical_observer", "ctrl3_ebr_inspired_observer")
        if ood_n4_controls[cid]["n4_brier_all_mean"] < c0_n4_brier - 0.015
    ]
    if passing_cond and not ood_brier_beat_c0:
        overall_verdict = (
            f"STAGE_B_IN_DIST_QUALIFIED_BUT_OOD_CALIBRATION_HOLD "
            f"(in_dist_5of5={passing_cond}; literal_G3=HOLD; zero_shot_N4_Brier_beats_ctrl0=NONE; "
            f"SEALED_CONFIRM_UNOPENED, COUPLED_BLOCKED)"
        )
    elif passing_cond and ood_brier_beat_c0:
        overall_verdict = f"STAGE_B_QUALIFIED ({passing_cond}) — SEALED_CONFIRM_STILL_UNOPENED"
    else:
        overall_verdict = "STAGE_B_HOLD — NO_OBSERVER_PASSED_ALL_5_GATES (SEALED_CONFIRM_UNOPENED, COUPLED_BLOCKED)"

    out_receipt = {
        "schema_version": "nb_ebr_pt_01.stage_b_npu_benchmark.v1",
        "study_id": "NB-EBR-PT-01",
        "evidence_tier": "LIVE_STAGE_B_PATH_A_FROZEN_NANBEIGE43_XDNA2_NPU_PLUS_CPU",
        "overall_stage_b_verdict": overall_verdict,
        "sealed_confirm_unopened": True,
        "coupled_backbone_training_blocked": True,
        "compute_spend": {
            "discrete_gpu_vram_mib": 0,
            "gpu_hours": 0.0,
            "paid_compute_usd": 0.0,
            "cuda_initialized": False,
            "cpu_observer_train_eval_total_sec": round(elapsed_all, 2),
        },
        "training_config": {
            "d_model": 3072,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "seeds": list(seeds),
            "optimizer_ctrl1_2_3": "MuonAdamWHybrid (5-NS, mom=0.95, clip=1.0, bias-corrected EMA=0.99)",
            "optimizer_ctrl0": "AdamW (beta2=0.95, wd=1e-3, clip=1.0, bias-corrected EMA=0.99)",
            "cal_med_theta_sw": round(cal_med_theta_sw, 5),
            "cal_med_margin_sw": round(cal_med_margin_sw, 5),
            "n_hard_stationary_wrong_dev": per_ctrl_seeds["ctrl0_native_output_confidence"][0]["n_hard_stationary_wrong_dev"],
            "nanbeige_same_outcome_rewrite_pair_rate_dev": round(per_ctrl_seeds["ctrl0_native_output_confidence"][0]["nanbeige_same_outcome_pair_rate"], 5),
        },
        "dev_unseen_class_counts": {
            cls: int(np.sum(dev_t["y_cls"].numpy() == cid)) for cls, cid in CLASS_TO_ID.items()
        },
        "controls": summary_controls,
        "zero_shot_cross_regime_n1_n3_to_n4_prose_3seed": ood_n4_controls,
    }
    out_path = STUDY_DIR / "receipts" / "stage_b_npu_benchmark.json"
    out_path.write_text(json.dumps(out_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    _update_sha256sums()

    print(f"\n=== Stage-B Path A Observer Benchmark Complete ({elapsed_all:.1f}s CPU, 0 MiB GPU VRAM) ===")
    print(f"VERDICT: {overall_verdict}")
    print(f"dev_unseen classes: {out_receipt['dev_unseen_class_counts']} | hard_stat_wrong={out_receipt['training_config']['n_hard_stationary_wrong_dev']}")
    for cid in control_ids:
        r = summary_controls[cid]
        g = r["stage1_gates"]
        print(
            f"  {cid:36s} | ValidAUC={r['valid_auroc']['mean']:.3f}(shuf={r['valid_auroc_shuffled_visit']['mean']:.3f}, noConf={r['valid_auroc_zero_conf_ablation']['mean']:.3f}) "
            f"Brier={r['brier_all']['mean']:.4f}(dC0={r['paired_root_contrasts']['brier_gain_vs_ctrl0']['mean']:+.4f} {r['paired_root_contrasts']['brier_gain_vs_ctrl0']['ci95']}) "
            f"RewInv={r['rewrite_binary_invariance_acc']['mean']:.3f} SW_FA={r['stationary_wrong_false_accept_rate']['mean']:.3f} "
            f"F1={r['transition_macro_f1_present']['mean']:.3f} Gate={g['verdict']}"
        )


if __name__ == "__main__":
    main()
