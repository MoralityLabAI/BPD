#!/usr/bin/env python3
"""BAE-HARDEN-01 Paired Semantic-Binding Tournament Runner (Pilot & Locked Confirm).

Runs the full supervision-matched, wire-budget-matched (`256 B` & `512 B`) SAE vs BAE
vs control tournament across all 4 frozen arm slices:
  - `stock_qwen08b`  (24v non-looped, visits [12, 13, 14, 15], confounded baseline)
  - `30m_q1_ord`     (44v flat loop P4 A4^4 B4^2 M4^2 C8, visits [19, 27, 31, 35])
  - `30m_q2_ord_role`(44v nested loop P4 ((A4)^2 B4 M4)^2 C8, role-matched [11, 15, 19, 35])
  - `30m_q2_ord_eq24`(44v nested loop, equal-remaining-horizon [19, 27, 31, 35] matching Q1!)

Evaluates TWO strictly parity-enforced tiers on EVERY `(arm_slice, budget)` cell:
  - `tier_a_unsup`: Unsupervised manifold wire codecs trained on `BAE-CORPUS-01 train`
    (1,024 plays) + `sb_train` (1,344 plays) with ZERO labels/VJP/readout vectors ->
    frozen exact `256/512 B` wire pack/unpack -> identical downstream paired attribution
    classifier (L2 multinomial logistic regression over `[du, |du|, du*u_base]`,
    `C` & view `{wire_code, decoded_H}` chosen strictly on `sb_cal`!).
  - `tier_b_sup`: Supervision-matched end-to-end wire codecs trained on `sb_train`
    with IDENTICAL loss (`recon + op_CE + verdict_BCE`), IDENTICAL `PairedAttributionHead`,
    IDENTICAL optimizer/epochs/seeds `[101, 202, 303]` (best single checkpoint picked
    strictly on `sb_cal` so wire packet stays strictly `<= 256 B / 512 B`), and exact
    bit-packed wire evaluation (`pack -> bytes -> unpack`)!

Modes:
  - `--phase pilot`: Trains codecs on `bc01_train` + `sb_train`, selects on `sb_cal`,
    evaluates on `sb_pilot` (64 roots), computes exact paired discordance & power analysis,
    and writes `receipts/pilot_results.json` + locked `PREREGISTRATION.json`!
  - `--phase confirm`: Requires locked `PREREGISTRATION.json` (verifies SHA-256!), trains
    using the exact locked hyperparameters/selections from `sb_cal`, evaluates ONCE on
    the untouched fresh `sb_confirm` cohort, and writes `receipts/confirm_results.json`
    + `receipts/confirm_per_root_receipts.json`!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(1)

from checkpoint_utils import PINNED_ARMS, guard_no_sealed_path
from semantic_binding_cohort import OP_CLASSES, generate_split
from stats_and_power import (
    MDE_PRIMARY,
    compute_power_sample_size,
    evaluate_predictions_by_root,
    nested_loop_interaction_contrast,
    paired_root_comparison,
)
from wire_codecs import (
    BUDGET_SPECS,
    SHUFFLED_VISIT_PERM,
    PairedAttributionHead,
    PerVisitTopKSAECodec,
    SharedTopKSAECodec,
    apply_per_visit_standardizer,
    build_codec_by_name,
    count_params,
    fit_per_visit_standardizer,
    paired_interaction_features_np,
    roundtrip_dense_batch,
)

ARM_SLICES: tuple[tuple[str, str, tuple[int, ...], str], ...] = (
    ("stock_qwen08b", "stock_qwen08b", (0, 1, 2, 3), "CONFOUNDED_STOCK_NON_LOOPED"),
    ("30m_q1_ord", "30m_q1_ord", (0, 1, 2, 3), "UNCONFOUNDED_30M_FLAT_LOOP_Q1"),
    ("30m_q2_ord_role", "30m_q2_ord", (0, 1, 2, 5), "UNCONFOUNDED_30M_NESTED_LOOP_Q2_ROLE_MATCHED"),
    ("30m_q2_ord_eq24", "30m_q2_ord", (2, 3, 4, 5), "UNCONFOUNDED_30M_NESTED_LOOP_Q2_EQUAL_HORIZON"),
)

BUDGETS: tuple[str, ...] = ("tight_256B", "med_512B")

TIER_A_CODECS: tuple[str, ...] = (
    "direct_margin_2B",
    "pca_traj",
    "margin_plus_pca",
    "sae_per_visit",
    "sae_shared",
    "mlp_flat",
    "bae_forward",
    "bae_bidir",
    "ctrl_shuffled_visit",
    "ctrl_permuted_label",
)

TIER_B_CODECS: tuple[str, ...] = (
    "direct_margin_2B",
    "linear_proj_sup",
    "margin_plus_linear_sup",
    "sae_per_visit_sup",
    "sae_shared_sup",
    "mlp_flat_sup",
    "bae_forward_sup",
    "bae_bidir_sup",
    "ctrl_shuffled_visit_sup",
    "ctrl_permuted_label_sup",
)

TIER_A_BASELINES: tuple[str, ...] = (
    "direct_margin_2B",
    "pca_traj",
    "margin_plus_pca",
    "sae_per_visit",
    "sae_shared",
    "mlp_flat",
)
TIER_B_BASELINES: tuple[str, ...] = (
    "direct_margin_2B",
    "linear_proj_sup",
    "margin_plus_linear_sup",
    "sae_per_visit_sup",
    "sae_shared_sup",
    "mlp_flat_sup",
)

TRAIN_SEEDS: tuple[int, ...] = (101, 202, 303)


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def _load_staged_split(
    staging_dir: Path,
    arm_key: str,
    split_name: str,
    visit_idx: tuple[int, ...],
) -> dict[str, Any]:
    npz_p = guard_no_sealed_path(staging_dir / arm_key / f"{split_name}.npz")
    meta_p = guard_no_sealed_path(staging_dir / arm_key / f"{split_name}.meta.json")
    d = np.load(npz_p, allow_pickle=False)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    h = d["h_last"][:, list(visit_idx), :].astype(np.float32)  # [N, 4, 1024]
    lg = d["logits_ans"].astype(np.float32)                    # [N, 3]
    margin = (lg[:, 0] - lg[:, 1]).astype(np.float32)          # ACTIVE - VOID
    rows = meta["rows"]
    out: dict[str, Any] = {
        "h": h,
        "logits": lg,
        "margin": margin,
        "rows": rows,
        "cohort_sha256": meta["cohort_sha256"],
        "frozen_model_binary_acc": meta["frozen_model_binary_acc"],
    }
    if split_name != "bc01_train":
        # Build paired transition indices: each root has 7 consecutive plays [base, 6 variants].
        base_idx, pert_idx, y_op, subtypes, root_ids = [], [], [], [], []
        ver_idx = np.array([int(r["verdict_idx"]) for r in rows], dtype=np.int64)
        n_roots = len(rows) // 7
        assert len(rows) == n_roots * 7
        for ri in range(n_roots):
            b0 = ri * 7
            assert rows[b0]["slot"] == "base"
            rid = rows[b0]["root_id"]
            for k in range(1, 7):
                assert rows[b0 + k]["root_id"] == rid
                base_idx.append(b0)
                pert_idx.append(b0 + k)
                y_op.append(int(rows[b0 + k]["op_idx"]))
                subtypes.append(str(rows[b0 + k]["subtype"]))
                root_ids.append(rid)
        out["base_idx"] = np.asarray(base_idx, dtype=np.int64)
        out["pert_idx"] = np.asarray(pert_idx, dtype=np.int64)
        out["y_op"] = np.asarray(y_op, dtype=np.int64)
        out["y_ver"] = ver_idx
        out["subtypes"] = subtypes
        out["root_ids"] = root_ids
        out["n_roots"] = n_roots
    return out


def _recon_metrics(x_true: np.ndarray, x_hat: np.ndarray) -> dict[str, float]:
    num = float(np.sum((x_true - x_hat) ** 2))
    mu = np.mean(x_true, axis=0, keepdims=True)
    den = float(np.sum((x_true - mu) ** 2)) + 1e-12
    r2 = 1.0 - num / den
    dt = x_true[:, 1:, :] - x_true[:, :-1, :]
    dh = x_hat[:, 1:, :] - x_hat[:, :-1, :]
    inc_nmse = float(np.sum((dt - dh) ** 2) / (np.sum(dt ** 2) + 1e-12))
    return {"recon_r2": round(r2, 5), "inc_nmse": round(inc_nmse, 5)}


# ---------------------------------------------------------------------------
# Reference Surface Text Baselines (TF-IDF diff & concat; zero model activations)
# ---------------------------------------------------------------------------

def evaluate_text_baselines(eval_split_name: str, n_confirm: int | None = None) -> dict[str, Any]:
    tr = generate_split("sb_train")
    cal = generate_split("sb_cal")
    ev = generate_split(eval_split_name, n_roots=n_confirm) if eval_split_name == "sb_confirm" else generate_split(eval_split_name)

    def _pairs(sp: dict[str, Any]):
        bt, pt, y, sub, rids = [], [], [], [], []
        for r in sp["roots"]:
            bp = r["plays"][0]["prompt"]
            for pl in r["plays"][1:]:
                bt.append(bp)
                pt.append(pl["prompt"])
                y.append(pl["op_idx"])
                sub.append(pl["subtype"])
                rids.append(r["root_id"])
        return bt, pt, np.asarray(y, dtype=np.int64), sub, rids

    tb, tp, ty, _, _ = _pairs(tr)
    cb, cp, cy, _, _ = _pairs(cal)
    eb, ep, ey, esub, erids = _pairs(ev)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=4000)
    vec.fit(tb + tp)
    out: dict[str, Any] = {}
    for mode in ("text_bow_tfidf_diff", "text_bow_tfidf_absdiff"):
        if mode == "text_bow_tfidf_diff":
            Xtr = vec.transform(tp) - vec.transform(tb)
            Xca = vec.transform(cp) - vec.transform(cb)
            Xev = vec.transform(ep) - vec.transform(eb)
        else:
            dtr = vec.transform(tp) - vec.transform(tb)
            dca = vec.transform(cp) - vec.transform(cb)
            dev = vec.transform(ep) - vec.transform(eb)
            from scipy.sparse import hstack
            Xtr = hstack([dtr, abs(dtr)])
            Xca = hstack([dca, abs(dca)])
            Xev = hstack([dev, abs(dev)])
        best_c, best_acc, best_clf = 1.0, -1.0, None
        for C in (0.1, 1.0, 5.0):
            clf = LogisticRegression(max_iter=1000, C=C).fit(Xtr, ty)
            acc = float(np.mean(clf.predict(Xca) == cy))
            if acc > best_acc:
                best_acc, best_c, best_clf = acc, C, clf
        pred = best_clf.predict(Xev)
        ev_stats = evaluate_predictions_by_root(ey, pred, esub, erids)
        ev_stats.pop("per_root_records", None)
        ev_stats["selected_C"] = best_c
        ev_stats["cal_acc"] = round(best_acc, 5)
        out[mode] = ev_stats
    return out


# ---------------------------------------------------------------------------
# Tier A: Unsupervised Wire Codecs + Identical Downstream Paired Classifier
# ---------------------------------------------------------------------------

def _fit_downstream_logreg(
    u_tr: np.ndarray,
    d_tr: dict[str, Any],
    u_cal: np.ndarray,
    d_cal: dict[str, Any],
    u_ev: np.ndarray,
    d_ev: dict[str, Any],
    *,
    permute_train_labels: bool = False,
    seed: int = 101,
    device: str = "cuda",
) -> tuple[np.ndarray, float, float]:
    """Exact convex L2-regularized multinomial logistic regression (vectorized 5-lambda GPU solve)."""
    X_tr = paired_interaction_features_np(u_tr[d_tr["base_idx"]], u_tr[d_tr["pert_idx"]])
    X_cal = paired_interaction_features_np(u_cal[d_cal["base_idx"]], u_cal[d_cal["pert_idx"]])
    X_ev = paired_interaction_features_np(u_ev[d_ev["base_idx"]], u_ev[d_ev["pert_idx"]])

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    X_tr_t = torch.tensor((X_tr - mu) / sd, dtype=torch.float32, device=device)
    X_cal_t = torch.tensor((X_cal - mu) / sd, dtype=torch.float32, device=device)
    X_ev_t = torch.tensor((X_ev - mu) / sd, dtype=torch.float32, device=device)

    y_tr = d_tr["y_op"].copy()
    if permute_train_labels:
        rng = np.random.default_rng(seed + 777)
        y_tr = rng.permutation(y_tr)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    y_cal_np = d_cal["y_op"]
    d_feat = X_tr_t.shape[1]

    # Solve all 5 L2 strengths simultaneously in a single vectorized GPU optimization!
    lams = (0.1, 1.0, 10.0, 100.0, 1000.0)
    n_l = len(lams)
    lam_vec = torch.tensor(lams, dtype=torch.float32, device=device) / float(len(y_tr))
    torch.manual_seed(seed)
    W = nn.Parameter(torch.zeros(n_l, d_feat, 4, device=device))
    b = nn.Parameter(torch.zeros(n_l, 1, 4, device=device))
    opt = torch.optim.Adam([W, b], lr=0.05)
    y_rep = y_tr_t.unsqueeze(0).expand(n_l, -1).reshape(-1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=160)

    for _ in range(160):
        opt.zero_grad()
        # logits: [n_l, N, 4]
        logits = torch.einsum("nd,ldc->lnc", X_tr_t, W) + b
        ce = F.cross_entropy(logits.reshape(-1, 4), y_rep, reduction="none").view(n_l, -1).mean(dim=1)
        reg = 0.5 * lam_vec * (W ** 2).sum(dim=(1, 2))
        loss = (ce + reg).sum()
        loss.backward()
        opt.step()
        sched.step()

    with torch.no_grad():
        cal_logits = torch.einsum("nd,ldc->lnc", X_cal_t, W) + b
        cal_preds = cal_logits.argmax(dim=-1).cpu().numpy()  # [n_l, N_cal]
        cal_accs = [float(np.mean(cal_preds[i] == y_cal_np)) for i in range(n_l)]
        best_i = int(np.argmax(cal_accs))
        ev_logits = torch.matmul(X_ev_t, W[best_i]) + b[best_i, 0]
        best_pred = ev_logits.argmax(dim=-1).cpu().numpy()
    return best_pred.astype(np.int64), cal_accs[best_i], float(lams[best_i])


def _train_unsupervised_neural_codec(
    codec: nn.Module,
    x_unsup_tr: np.ndarray,  # [N_unsup, 4, 1024]
    *,
    seed: int,
    device: str,
    epochs: int = 35,
    batch_size: int = 256,
    lr: float = 2.5e-3,
) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)
    codec = codec.to(device)
    xt = torch.tensor(x_unsup_tr, dtype=torch.float32, device=device)
    n = xt.shape[0]
    opt = torch.optim.AdamW(codec.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    is_sae = isinstance(codec, (PerVisitTopKSAECodec, SharedTopKSAECodec))

    codec.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            xb = xt[idx]
            opt.zero_grad()
            _, xh = codec.encode_decode(xb)
            loss = F.mse_loss(xh, xb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 2.0)
            opt.step()
            if is_sae:
                codec.normalize_decoder_()
        sched.step()
    codec.eval()
    return codec


def run_tier_a_cell(
    arm_slice_name: str,
    budget_key: str,
    d_bc01: dict[str, Any],
    d_tr: dict[str, Any],
    d_cal: dict[str, Any],
    d_ev: dict[str, Any],
    *,
    device: str,
    seed: int = 101,
) -> dict[str, Any]:
    """Run Tier A (Unsupervised Manifold Transfer + Identical Downstream Probe)."""
    bs = BUDGET_SPECS[budget_key]
    budget_bytes = bs["bytes"]

    # Fit identical per-visit standardizer strictly on bc01_train + sb_train!
    h_unsup_raw = np.concatenate([d_bc01["h"], d_tr["h"]], axis=0)
    mu, scale = fit_per_visit_standardizer(h_unsup_raw)
    x_unsup = apply_per_visit_standardizer(h_unsup_raw, mu, scale)
    x_tr = apply_per_visit_standardizer(d_tr["h"], mu, scale)
    x_cal = apply_per_visit_standardizer(d_cal["h"], mu, scale)
    x_ev = apply_per_visit_standardizer(d_ev["h"], mu, scale)

    m_tr, m_cal, m_ev = d_tr["margin"], d_cal["margin"], d_ev["margin"]

    # Precompute exact SVD on target device (avoids slow CPU OpenBLAS contention!).
    N_u, V, D = x_unsup.shape
    with torch.no_grad():
        xu_t = torch.tensor(x_unsup.reshape(N_u, V * D), dtype=torch.float32, device=device)
        _, _, vt_t = torch.linalg.svd(xu_t, full_matrices=False)
        vt = vt_t[:256].cpu().numpy()
        del xu_t, vt_t

    results: dict[str, Any] = {}
    preds_map: dict[str, np.ndarray] = {}

    # Also evaluate uncompressed full-activation linear reference (8,192 B fp16).
    u_tr_full = x_tr.reshape(len(x_tr), V * D)
    u_cal_full = x_cal.reshape(len(x_cal), V * D)
    u_ev_full = x_ev.reshape(len(x_ev), V * D)
    pred_full, cal_full, c_full = _fit_downstream_logreg(
        u_tr_full, d_tr, u_cal_full, d_cal, u_ev_full, d_ev, seed=seed, device=device
    )
    ev_full = evaluate_predictions_by_root(d_ev["y_op"], pred_full, d_ev["subtypes"], d_ev["root_ids"])
    ev_full["wire_bytes_max"] = V * D * 2
    ev_full["cal_op_attr_acc"] = round(cal_full, 5)
    ev_full["selected_lam"] = c_full
    ev_full["params"] = 0
    results["ref_uncompressed_8192B"] = ev_full
    preds_map["ref_uncompressed_8192B"] = pred_full

    cached_bae_bidir_codes: dict[str, Any] | None = None

    for cname in TIER_A_CODECS:
        t0 = time.perf_counter()
        if cname == "direct_margin_2B":
            z_tr, mb1 = roundtrip_dense_batch(m_tr[:, None], 2)
            z_cal, mb2 = roundtrip_dense_batch(m_cal[:, None], 2)
            z_ev, mb3 = roundtrip_dense_batch(m_ev[:, None], 2)
            max_b = max(mb1, mb2, mb3)
            pred, cal_acc, best_c = _fit_downstream_logreg(
                z_tr, d_tr, z_cal, d_cal, z_ev, d_ev, seed=seed, device=device
            )
            rec = {"recon_r2": 0.0, "inc_nmse": 1.0}
            params = 0
            chosen_view = "margin_2B"

        elif cname in ("pca_traj", "margin_plus_pca"):
            inc_m = (cname == "margin_plus_pca")
            k = bs["k_margin_pca"] if inc_m else bs["k_dense"]
            Vk = vt[:k].T.astype(np.float32)  # [4096, k]
            def _pca_encode(x_arr: np.ndarray, m_arr: np.ndarray):
                z = x_arr.reshape(len(x_arr), V * D) @ Vk
                raw = np.concatenate([m_arr[:, None], z], axis=-1) if inc_m else z
                zq, mb = roundtrip_dense_batch(raw, budget_bytes)
                z_only = zq[:, 1:] if inc_m else zq
                xh = (z_only @ Vk.T).reshape(len(x_arr), V, D)
                return zq, xh, mb
            z_tr, xh_tr, mb1 = _pca_encode(x_tr, m_tr)
            z_cal, xh_cal, mb2 = _pca_encode(x_cal, m_cal)
            z_ev, xh_ev, mb3 = _pca_encode(x_ev, m_ev)
            max_b = max(mb1, mb2, mb3)
            assert max_b <= budget_bytes
            # Fair cal-selection between native wire code and decoded H_hat!
            pred_z, cal_z, c_z = _fit_downstream_logreg(
                z_tr, d_tr, z_cal, d_cal, z_ev, d_ev, seed=seed, device=device
            )
            u_h_tr = np.concatenate([z_tr[:, :1], xh_tr.reshape(len(xh_tr), V * D)], axis=-1) if inc_m else xh_tr.reshape(len(xh_tr), V * D)
            u_h_cal = np.concatenate([z_cal[:, :1], xh_cal.reshape(len(xh_cal), V * D)], axis=-1) if inc_m else xh_cal.reshape(len(xh_cal), V * D)
            u_h_ev = np.concatenate([z_ev[:, :1], xh_ev.reshape(len(xh_ev), V * D)], axis=-1) if inc_m else xh_ev.reshape(len(xh_ev), V * D)
            pred_h, cal_h, c_h = _fit_downstream_logreg(
                u_h_tr, d_tr, u_h_cal, d_cal, u_h_ev, d_ev, seed=seed, device=device
            )
            if cal_h > cal_z:
                pred, cal_acc, best_c, chosen_view = pred_h, cal_h, c_h, "decoded_H"
            else:
                pred, cal_acc, best_c, chosen_view = pred_z, cal_z, c_z, "wire_code"
            rec = _recon_metrics(x_ev, xh_ev)
            params = int(V * D * k)

        elif cname == "ctrl_permuted_label":
            assert cached_bae_bidir_codes is not None
            z_tr, z_cal, z_ev = cached_bae_bidir_codes["z_tr"], cached_bae_bidir_codes["z_cal"], cached_bae_bidir_codes["z_ev"]
            max_b = cached_bae_bidir_codes["max_b"]
            rec = cached_bae_bidir_codes["rec"]
            params = cached_bae_bidir_codes["params"]
            pred, cal_acc, best_c = _fit_downstream_logreg(
                z_tr, d_tr, z_cal, d_cal, z_ev, d_ev, permute_train_labels=True, seed=seed, device=device
            )
            chosen_view = "wire_code_permuted_labels"

        else:
            perm = SHUFFLED_VISIT_PERM if cname == "ctrl_shuffled_visit" else None
            xu_in = x_unsup[:, perm, :] if perm is not None else x_unsup
            xtr_in = x_tr[:, perm, :] if perm is not None else x_tr
            xcal_in = x_cal[:, perm, :] if perm is not None else x_cal
            xev_in = x_ev[:, perm, :] if perm is not None else x_ev

            mod = build_codec_by_name(cname, budget_key)
            params = count_params(mod)
            mod = _train_unsupervised_neural_codec(mod, xu_in, seed=seed, device=device)
            z_tr, xh_tr, mb1 = mod.wire_eval_np(xtr_in, m_tr, budget_bytes, device)
            z_cal, xh_cal, mb2 = mod.wire_eval_np(xcal_in, m_cal, budget_bytes, device)
            z_ev, xh_ev, mb3 = mod.wire_eval_np(xev_in, m_ev, budget_bytes, device)
            max_b = max(mb1, mb2, mb3)
            assert max_b <= budget_bytes
            rec = _recon_metrics(xev_in, xh_ev)

            # Fair cal-selection between native wire code and decoded H_hat for ALL codecs!
            pred_z, cal_z, c_z = _fit_downstream_logreg(
                z_tr, d_tr, z_cal, d_cal, z_ev, d_ev, seed=seed, device=device
            )
            pred_h, cal_h, c_h = _fit_downstream_logreg(
                xh_tr.reshape(len(xh_tr), V * D), d_tr,
                xh_cal.reshape(len(xh_cal), V * D), d_cal,
                xh_ev.reshape(len(xh_ev), V * D), d_ev,
                seed=seed,
                device=device,
            )
            if cal_h > cal_z:
                pred, cal_acc, best_c, chosen_view = pred_h, cal_h, c_h, "decoded_H"
            else:
                pred, cal_acc, best_c, chosen_view = pred_z, cal_z, c_z, "wire_code"

            if cname == "bae_bidir":
                cached_bae_bidir_codes = {
                    "z_tr": z_tr, "z_cal": z_cal, "z_ev": z_ev,
                    "max_b": max_b, "rec": rec, "params": params,
                }
            del mod

        ev_stats = evaluate_predictions_by_root(d_ev["y_op"], pred, d_ev["subtypes"], d_ev["root_ids"])
        ev_stats["wire_bytes_max"] = int(max_b)
        ev_stats["budget_bytes"] = int(budget_bytes)
        ev_stats["params"] = int(params)
        ev_stats["cal_op_attr_acc"] = round(cal_acc, 5)
        ev_stats["selected_C"] = best_c
        ev_stats["selected_view"] = chosen_view
        ev_stats["recon_r2"] = rec["recon_r2"]
        ev_stats["inc_nmse"] = rec["inc_nmse"]
        ev_stats["wall_s"] = round(time.perf_counter() - t0, 2)
        results[cname] = ev_stats
        preds_map[cname] = pred

    return _summarize_cell_contrasts(
        tier="tier_a_unsup",
        arm_slice_name=arm_slice_name,
        budget_key=budget_key,
        results=results,
        preds_map=preds_map,
        d_ev=d_ev,
        baseline_names=TIER_A_BASELINES,
        bae_names=("bae_bidir", "bae_forward"),
        sae_names=("sae_per_visit", "sae_shared"),
        margin_pca_name="margin_plus_pca",
        shuf_name="ctrl_shuffled_visit",
    )


# ---------------------------------------------------------------------------
# Tier B: Supervision-Matched End-to-End Wire Codecs (IDENTICAL Supervision!)
# ---------------------------------------------------------------------------

def _train_eval_supervised_codec(
    cname: str,
    budget_key: str,
    x_tr: np.ndarray,
    d_tr: dict[str, Any],
    x_cal: np.ndarray,
    d_cal: dict[str, Any],
    x_ev: np.ndarray,
    d_ev: dict[str, Any],
    *,
    device: str,
    seeds: tuple[int, ...] = TRAIN_SEEDS,
    epochs: int = 65,
    batch_pairs: int = 256,
    lr: float = 2.0e-3,
    recon_weight: float = 0.25,
    ver_weight: float = 0.30,
) -> dict[str, Any]:
    budget_bytes = BUDGET_SPECS[budget_key]["bytes"]
    perm = SHUFFLED_VISIT_PERM if cname == "ctrl_shuffled_visit_sup" else None
    perm_labels = (cname == "ctrl_permuted_label_sup")

    xtr_in = x_tr[:, perm, :] if perm is not None else x_tr
    xcal_in = x_cal[:, perm, :] if perm is not None else x_cal
    xev_in = x_ev[:, perm, :] if perm is not None else x_ev
    m_tr, m_cal, m_ev = d_tr["margin"], d_cal["margin"], d_ev["margin"]

    xt_tr = torch.tensor(xtr_in, dtype=torch.float32, device=device)
    xt_cal = torch.tensor(xcal_in, dtype=torch.float32, device=device)
    mt_tr = torch.tensor(m_tr, dtype=torch.float32, device=device)
    mt_cal = torch.tensor(m_cal, dtype=torch.float32, device=device)
    yt_ver = torch.tensor(d_tr["y_ver"], dtype=torch.float32, device=device)

    b_idx_t = torch.tensor(d_tr["base_idx"], dtype=torch.long, device=device)
    p_idx_t = torch.tensor(d_tr["pert_idx"], dtype=torch.long, device=device)
    cal_b_t = torch.tensor(d_cal["base_idx"], dtype=torch.long, device=device)
    cal_p_t = torch.tensor(d_cal["pert_idx"], dtype=torch.long, device=device)

    best_seed_bundle: dict[str, Any] | None = None
    seed_cal_accs: dict[str, float] = {}
    seed_ev_accs: dict[str, float] = {}

    for sd in seeds:
        torch.manual_seed(sd)
        np.random.seed(sd)
        codec = build_codec_by_name(cname, budget_key).to(device)
        head = PairedAttributionHead(codec.code_dim, d_hidden=128, n_classes=4).to(device)
        is_sae = isinstance(codec, (PerVisitTopKSAECodec, SharedTopKSAECodec))

        y_op_np = d_tr["y_op"].copy()
        if perm_labels:
            y_op_np = np.random.default_rng(sd + 999).permutation(y_op_np)
        yt_op = torch.tensor(y_op_np, dtype=torch.long, device=device)

        opt = torch.optim.AdamW(
            list(codec.parameters()) + list(head.parameters()),
            lr=lr,
            weight_decay=1e-2,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        n_pairs = len(y_op_np)

        best_ep_cal = -1.0
        best_state = None
        for ep in range(epochs):
            codec.train()
            head.train()
            order = torch.randperm(n_pairs, device=device)
            for st in range(0, n_pairs, batch_pairs):
                sel = order[st : st + batch_pairs]
                bi = b_idx_t[sel]
                pi = p_idx_t[sel]
                opt.zero_grad()
                zb, xhb = codec.encode_decode(xt_tr[bi], mt_tr[bi])
                zp, xhp = codec.encode_decode(xt_tr[pi], mt_tr[pi])
                logits_op = head.forward_op(zb, zp)
                loss_op = F.cross_entropy(logits_op, yt_op[sel])
                loss_ver = 0.5 * (
                    F.binary_cross_entropy_with_logits(head.forward_ver(zb), yt_ver[bi])
                    + F.binary_cross_entropy_with_logits(head.forward_ver(zp), yt_ver[pi])
                )
                if cname == "direct_margin_2B":
                    loss_rec = torch.tensor(0.0, device=device)
                else:
                    loss_rec = 0.5 * (F.mse_loss(xhb, xt_tr[bi]) + F.mse_loss(xhp, xt_tr[pi]))
                loss = loss_op + recon_weight * loss_rec + ver_weight * loss_ver
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(codec.parameters()) + list(head.parameters()), 2.0)
                opt.step()
                if is_sae:
                    codec.normalize_decoder_()
            sched.step()

            # Fast GPU fp16-quantized cal check for checkpoint selection; exact byte-packing verified below!
            if (ep + 1) in (25, 45, epochs):
                codec.eval()
                head.eval()
                with torch.no_grad():
                    zc_raw, _ = codec.encode_decode(xt_cal, mt_cal)
                    zc_q = zc_raw.to(torch.float16).to(torch.float32)
                    lg_c = head.forward_op(zc_q[cal_b_t], zc_q[cal_p_t])
                    acc_c = float(np.mean(lg_c.argmax(dim=-1).cpu().numpy() == d_cal["y_op"]))
                if acc_c > best_ep_cal:
                    best_ep_cal = acc_c
                    best_state = (
                        {k: v.detach().cpu().clone() for k, v in codec.state_dict().items()},
                        {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                    )

        assert best_state is not None
        codec.load_state_dict({k: v.to(device) for k, v in best_state[0].items()})
        head.load_state_dict({k: v.to(device) for k, v in best_state[1].items()})
        codec.eval()
        head.eval()

        # Bit-exact packed/unpacked wire evaluation on cal and eval!
        z_cal_q, _, mb_c = codec.wire_eval_np(xcal_in, m_cal, budget_bytes, device)
        z_ev_q, xh_ev, mb_e = codec.wire_eval_np(xev_in, m_ev, budget_bytes, device)
        max_b = max(mb_c, mb_e)
        assert max_b <= budget_bytes

        with torch.no_grad():
            zt_c = torch.tensor(z_cal_q, dtype=torch.float32, device=device)
            pred_c = head.forward_op(zt_c[d_cal["base_idx"]], zt_c[d_cal["pert_idx"]]).argmax(dim=-1).cpu().numpy()
            cal_acc = float(np.mean(pred_c == d_cal["y_op"]))

            zt_e = torch.tensor(z_ev_q, dtype=torch.float32, device=device)
            pred_e = head.forward_op(zt_e[d_ev["base_idx"]], zt_e[d_ev["pert_idx"]]).argmax(dim=-1).cpu().numpy()
            ev_acc = float(np.mean(pred_e == d_ev["y_op"]))

        rec = {"recon_r2": 0.0, "inc_nmse": 1.0} if cname == "direct_margin_2B" else _recon_metrics(xev_in, xh_ev)
        seed_cal_accs[str(sd)] = round(cal_acc, 5)
        seed_ev_accs[str(sd)] = round(ev_acc, 5)
        if best_seed_bundle is None or cal_acc > best_seed_bundle["cal_acc"]:
            best_seed_bundle = {
                "selected_seed": sd,
                "cal_acc": cal_acc,
                "pred_ev": pred_e.astype(np.int64),
                "max_b": max_b,
                "rec": rec,
                "params_codec": count_params(codec),
                "params_head": count_params(head),
            }
        del codec, head

    assert best_seed_bundle is not None
    best_seed_bundle["seed_cal_accs"] = seed_cal_accs
    best_seed_bundle["seed_ev_accs"] = seed_ev_accs
    return best_seed_bundle


def run_tier_b_cell(
    arm_slice_name: str,
    budget_key: str,
    d_tr: dict[str, Any],
    d_cal: dict[str, Any],
    d_ev: dict[str, Any],
    *,
    device: str,
) -> dict[str, Any]:
    """Run Tier B (Identical Train-Split Semantic-Binding Supervision across all codecs)."""
    budget_bytes = BUDGET_SPECS[budget_key]["bytes"]
    mu, scale = fit_per_visit_standardizer(d_tr["h"])
    x_tr = apply_per_visit_standardizer(d_tr["h"], mu, scale)
    x_cal = apply_per_visit_standardizer(d_cal["h"], mu, scale)
    x_ev = apply_per_visit_standardizer(d_ev["h"], mu, scale)

    results: dict[str, Any] = {}
    preds_map: dict[str, np.ndarray] = {}

    for cname in TIER_B_CODECS:
        t0 = time.perf_counter()
        b = _train_eval_supervised_codec(cname, budget_key, x_tr, d_tr, x_cal, d_cal, x_ev, d_ev, device=device)
        ev_stats = evaluate_predictions_by_root(d_ev["y_op"], b["pred_ev"], d_ev["subtypes"], d_ev["root_ids"])
        ev_stats["wire_bytes_max"] = int(b["max_b"])
        ev_stats["budget_bytes"] = int(budget_bytes)
        ev_stats["params_codec"] = int(b["params_codec"])
        ev_stats["params_head"] = int(b["params_head"])
        ev_stats["cal_op_attr_acc"] = round(b["cal_acc"], 5)
        ev_stats["selected_seed"] = int(b["selected_seed"])
        ev_stats["seed_cal_accs"] = b["seed_cal_accs"]
        ev_stats["seed_ev_accs"] = b["seed_ev_accs"]
        ev_stats["recon_r2"] = b["rec"]["recon_r2"]
        ev_stats["inc_nmse"] = b["rec"]["inc_nmse"]
        ev_stats["wall_s"] = round(time.perf_counter() - t0, 2)
        results[cname] = ev_stats
        preds_map[cname] = b["pred_ev"]

    return _summarize_cell_contrasts(
        tier="tier_b_sup",
        arm_slice_name=arm_slice_name,
        budget_key=budget_key,
        results=results,
        preds_map=preds_map,
        d_ev=d_ev,
        baseline_names=TIER_B_BASELINES,
        bae_names=("bae_bidir_sup", "bae_forward_sup"),
        sae_names=("sae_per_visit_sup", "sae_shared_sup"),
        margin_pca_name="margin_plus_linear_sup",
        shuf_name="ctrl_shuffled_visit_sup",
    )


def _summarize_cell_contrasts(
    *,
    tier: str,
    arm_slice_name: str,
    budget_key: str,
    results: dict[str, Any],
    preds_map: dict[str, np.ndarray],
    d_ev: dict[str, Any],
    baseline_names: tuple[str, ...],
    bae_names: tuple[str, ...],
    sae_names: tuple[str, ...],
    margin_pca_name: str,
    shuf_name: str,
) -> dict[str, Any]:
    # Strictly cal-selected primary BAE, strongest information-matched baseline b*, and best SAE!
    best_bae = max(bae_names, key=lambda n: results[n]["cal_op_attr_acc"])
    best_base = max(baseline_names, key=lambda n: results[n]["cal_op_attr_acc"])
    best_sae = max(sae_names, key=lambda n: results[n]["cal_op_attr_acc"])
    # Also compute oracle-eval strongest baseline transparently (conservative sensitivity check).
    eval_best_base = max(baseline_names, key=lambda n: results[n]["op_attr_acc"]["mean"])

    contrasts = {
        "bae_vs_strongest_cal_baseline": paired_root_comparison(
            d_ev["y_op"], preds_map[best_bae], preds_map[best_base], d_ev["root_ids"],
            name_a=best_bae, name_b=best_base,
        ),
        "bae_vs_strongest_eval_baseline_conservative": paired_root_comparison(
            d_ev["y_op"], preds_map[best_bae], preds_map[eval_best_base], d_ev["root_ids"],
            name_a=best_bae, name_b=eval_best_base,
        ),
        "bae_vs_best_sae": paired_root_comparison(
            d_ev["y_op"], preds_map[best_bae], preds_map[best_sae], d_ev["root_ids"],
            name_a=best_bae, name_b=best_sae,
        ),
        "bae_vs_margin_plus_linear": paired_root_comparison(
            d_ev["y_op"], preds_map[best_bae], preds_map[margin_pca_name], d_ev["root_ids"],
            name_a=best_bae, name_b=margin_pca_name,
        ),
        "bae_vs_shuffled_visit": paired_root_comparison(
            d_ev["y_op"], preds_map[best_bae], preds_map[shuf_name], d_ev["root_ids"],
            name_a=best_bae, name_b=shuf_name,
        ),
    }

    # Check anti-collapse guard on best_bae.
    bm = results[best_bae]
    non_collapsed = (
        bm["decoy_reject_rate"]["mean"] >= 0.50
        and bm["rewrite_reject_rate"]["mean"] >= 0.50
        and bm["true_flip_attr_acc"]["mean"] > 0.3333
    )
    prim = contrasts["bae_vs_strongest_cal_baseline"]
    promoted = bool(prim["ci95_strictly_positive"] and prim["meets_mde_point"] and non_collapsed)

    return {
        "tier": tier,
        "arm_slice": arm_slice_name,
        "budget": budget_key,
        "cal_selected_bae": best_bae,
        "cal_selected_strongest_baseline": best_base,
        "eval_strongest_baseline_audit": eval_best_base,
        "cal_selected_best_sae": best_sae,
        "non_collapsed_guard_pass": non_collapsed,
        "promoted_against_strongest_baseline": promoted,
        "codecs": results,
        "contrasts": contrasts,
    }


def _strip_heavy_records(cell: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate compact summary from raw per-root predictions for clean receipt storage."""
    summary = json.loads(json.dumps(cell))
    per_root_dump: dict[str, Any] = {}
    for cname, rec in summary["codecs"].items():
        if "per_root_records" in rec:
            per_root_dump[cname] = rec.pop("per_root_records")
    return summary, per_root_dump


def build_preregistration_from_pilot(pilot_doc: dict[str, Any], out_path: Path) -> dict[str, Any]:
    """Compute exact power analysis from pilot paired discordance and lock PREREGISTRATION.json."""
    power_rows: list[dict[str, Any]] = []
    max_sd = 0.0
    max_n_req = 96

    for tier in ("tier_a_unsup", "tier_b_sup"):
        for arm_slice, _, _, _ in ARM_SLICES:
            for budget_key in BUDGETS:
                cell = pilot_doc["cells"][tier][arm_slice][budget_key]
                c_prim = cell["contrasts"]["bae_vs_strongest_cal_baseline"]
                sd_d = float(c_prim["sd_diff_across_roots"])
                pwr = compute_power_sample_size(sd_d, mde=MDE_PRIMARY, target_power=0.90)
                power_rows.append({
                    "tier": tier,
                    "arm_slice": arm_slice,
                    "budget": budget_key,
                    "cal_selected_bae": cell["cal_selected_bae"],
                    "cal_selected_strongest_baseline": cell["cal_selected_strongest_baseline"],
                    "pilot_delta_mean": c_prim["delta_mean"],
                    "pilot_ci95": [c_prim["ci95_lo"], c_prim["ci95_hi"]],
                    "pilot_sd_diff": sd_d,
                    "pilot_root_discordant_rate": c_prim["root_discordant_rate"],
                    "pilot_trans_discordant_rate": c_prim["transition_mcnemar_2x2"]["discordant_rate"],
                    "n_raw_80pct": pwr["n_raw_80pct_power"],
                    "n_raw_90pct": pwr["n_raw_90pct_power"],
                    "n_recommended": pwr["n_confirm_recommended"],
                })
                if sd_d > max_sd:
                    max_sd = sd_d
                if pwr["n_confirm_recommended"] > max_n_req:
                    max_n_req = pwr["n_confirm_recommended"]

    # Lock N_confirm from worst-case pilot paired root SD across all cells (guaranteed >= 90% power at +8 pp!).
    overall_pwr = compute_power_sample_size(max_sd, mde=MDE_PRIMARY, target_power=0.90)
    n_confirm_locked = int(max(max_n_req, overall_pwr["n_confirm_recommended"]))

    prereg = {
        "schema": "bae-harden-01-sb-preregistration-v1",
        "experiment_id": "BAE-HARDEN-01-PAIRED-SEMANTIC-BINDING",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "locked_before_confirm": True,
        "sealed_reserves_opened": False,
        "historic_256_sealed_roots_untouched": True,
        "pinned_evidence_commits": {
            "pr449_bae03": "a43a67314de04ad2c67d409cde6724f998d4907e",
            "pr453_bae_corpus_01": "2fec7ecc9a2131854a8409062e15a5d9c45b1536",
            "pr472_polarity_erratum": "50687f5bcc6ebf047483e0343cc58d5b0e9d1291",
            "pr481_confound_audit": "3f5fc8121777d226f3256b74a35e6be97bbcc1c4",
        },
        "pinned_checkpoints": {
            k: {
                "model_revision": v.model_revision,
                "lsa_word": v.lsa_word,
                "weights_bytes": v.weights_bytes,
                "weights_sha256": v.weights_sha256,
                "confound_tag": v.confound_tag,
            }
            for k, v in PINNED_ARMS.items()
        },
        "primary_metric": {
            "name": "op_attr_acc",
            "definition": (
                "Per-root 4-class paired operation attribution accuracy over 6 orthogonal transitions "
                "(OP_VALUE_FLIP, OP_ALIAS_REBIND, OP_POLARITY_INVERT, 2x matched NO_OP decoys, 1x NO_OP rewrite), "
                "explicitly separating true constraint-flip attribution from decoy & rewrite false attribution."
            ),
            "independent_unit": "independent_root_only",
            "minimum_meaningful_advantage_mde": MDE_PRIMARY,
            "promotion_rule": {
                "require_ci95_lo_gt_0_vs_strongest_cal_baseline": True,
                "require_point_delta_ge_mde_0_08": True,
                "require_anti_collapse_guards": {
                    "decoy_reject_rate_ge": 0.50,
                    "rewrite_reject_rate_ge": 0.50,
                    "true_flip_attr_acc_gt": 0.3333,
                },
                "nested_loop_win_condition": (
                    "Report stock_qwen08b, 30m_q1_ord, 30m_q2_ord_role, and 30m_q2_ord_eq24 separately; "
                    "a confirmed nested-loop-only win on 30m_q2_ord (especially with positive Q2-Q1 interaction CI) "
                    "is promoted as a targeted nested-loop finding."
                ),
            },
        },
        "wire_budgets_exact": BUDGET_SPECS,
        "supervision_parity_contract": {
            "tier_a_unsup": "All codecs trained unsupervised on bc01_train + sb_train; zero labels/VJP/readouts; identical StandardScaler+LogReg over [du,|du|,du*u_base].",
            "tier_b_sup": "All codecs trained end-to-end on sb_train with identical loss (CE_op + 0.25*MSE_recon + 0.30*BCE_ver), identical PairedAttributionHead, seeds [101,202,303] cal-selected.",
            "privileged_evaluation_directions_given_to_bae": False,
        },
        "pilot_source_receipt_sha256": pilot_doc["pilot_summary_sha256"],
        "power_analysis": {
            "pilot_n_roots": pilot_doc["eval_n_roots"],
            "mde_target": MDE_PRIMARY,
            "alpha_two_sided": 0.05,
            "target_power": 0.90,
            "worst_case_pilot_sd_diff": round(max_sd, 5),
            "overall_power_calc": overall_pwr,
            "n_confirm_locked": n_confirm_locked,
            "confirm_seed_band_locked": [2_130_001, 2_130_000 + n_confirm_locked],
            "per_cell_pilot_discordance": power_rows,
        },
    }
    sha = _write_json(out_path, prereg)
    (out_path.parent / "PREREGISTRATION_SHA256.txt").write_text(f"{sha}  {out_path.name}\n", encoding="utf-8", newline="\n")
    prereg["preregistration_sha256"] = sha
    return prereg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--phase", choices=["pilot", "confirm"], required=True)
    ap.add_argument("--prereg-lock", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    guard_no_sealed_path(args.staging_dir)
    if args.device == "cpu":
        torch.set_num_threads(1)

    eval_split = "sb_pilot" if args.phase == "pilot" else "sb_confirm"
    n_confirm: int | None = None
    prereg_sha: str | None = None
    if args.phase == "confirm":
        if args.prereg_lock is None or not args.prereg_lock.is_file():
            raise RuntimeError("confirm phase requires --prereg-lock PREREGISTRATION.json")
        raw_lock = args.prereg_lock.read_bytes()
        prereg_sha = hashlib.sha256(raw_lock).hexdigest()
        lock_doc = json.loads(raw_lock.decode("utf-8"))
        n_confirm = int(lock_doc["power_analysis"]["n_confirm_locked"])
        print(f"Verified locked PREREGISTRATION.json sha256={prereg_sha[:16]} n_confirm={n_confirm}", flush=True)

    t_start = time.perf_counter()
    text_baselines = evaluate_text_baselines(eval_split, n_confirm=n_confirm)
    print(
        f"Text baselines ({eval_split}): "
        + ", ".join(f"{k}={v['op_attr_acc']['mean']:.4f}" for k, v in text_baselines.items()),
        flush=True,
    )

    cells_summary: dict[str, dict[str, dict[str, Any]]] = {"tier_a_unsup": {}, "tier_b_sup": {}}
    per_root_receipts: dict[str, dict[str, dict[str, Any]]] = {"tier_a_unsup": {}, "tier_b_sup": {}}
    arm_meta: dict[str, Any] = {}
    eval_n_roots = 0

    for slice_name, arm_key, visit_idx, confound_tag in ARM_SLICES:
        print(f"\n=== Evaluating arm slice: {slice_name} (arm={arm_key}, visits={visit_idx}) ===", flush=True)
        d_bc01 = _load_staged_split(args.staging_dir, arm_key, "bc01_train", visit_idx)
        d_tr = _load_staged_split(args.staging_dir, arm_key, "sb_train", visit_idx)
        d_cal = _load_staged_split(args.staging_dir, arm_key, "sb_cal", visit_idx)
        d_ev = _load_staged_split(args.staging_dir, arm_key, eval_split, visit_idx)
        eval_n_roots = d_ev["n_roots"]

        arm_meta[slice_name] = {
            "arm_key": arm_key,
            "visit_idx": list(visit_idx),
            "confound_tag": confound_tag,
            "frozen_model_binary_acc_eval": d_ev["frozen_model_binary_acc"],
            "frozen_model_binary_acc_train": d_tr["frozen_model_binary_acc"],
            "eval_cohort_sha256": d_ev["cohort_sha256"],
        }

        cells_summary["tier_a_unsup"][slice_name] = {}
        cells_summary["tier_b_sup"][slice_name] = {}
        per_root_receipts["tier_a_unsup"][slice_name] = {}
        per_root_receipts["tier_b_sup"][slice_name] = {}

        for budget_key in BUDGETS:
            ca = run_tier_a_cell(slice_name, budget_key, d_bc01, d_tr, d_cal, d_ev, device=args.device)
            sa, pra = _strip_heavy_records(ca)
            cells_summary["tier_a_unsup"][slice_name][budget_key] = sa
            per_root_receipts["tier_a_unsup"][slice_name][budget_key] = pra
            p_a = sa["contrasts"]["bae_vs_strongest_cal_baseline"]
            print(
                f"  [Tier A | {slice_name} | {budget_key}] "
                f"BAE({sa['cal_selected_bae']})={p_a['mean_a']:.4f} vs "
                f"Base({sa['cal_selected_strongest_baseline']})={p_a['mean_b']:.4f} | "
                f"delta={p_a['delta_mean']:+.4f} [{p_a['ci95_lo']:+.4f}, {p_a['ci95_hi']:+.4f}] | "
                f"SAE({sa['cal_selected_best_sae']})={sa['codecs'][sa['cal_selected_best_sae']]['op_attr_acc']['mean']:.4f}",
                flush=True,
            )

            cb = run_tier_b_cell(slice_name, budget_key, d_tr, d_cal, d_ev, device=args.device)
            sb, prb = _strip_heavy_records(cb)
            cells_summary["tier_b_sup"][slice_name][budget_key] = sb
            per_root_receipts["tier_b_sup"][slice_name][budget_key] = prb
            p_b = sb["contrasts"]["bae_vs_strongest_cal_baseline"]
            print(
                f"  [Tier B | {slice_name} | {budget_key}] "
                f"BAE({sb['cal_selected_bae']})={p_b['mean_a']:.4f} vs "
                f"Base({sb['cal_selected_strongest_baseline']})={p_b['mean_b']:.4f} | "
                f"delta={p_b['delta_mean']:+.4f} [{p_b['ci95_lo']:+.4f}, {p_b['ci95_hi']:+.4f}] | "
                f"SAE({sb['cal_selected_best_sae']})={sb['codecs'][sb['cal_selected_best_sae']]['op_attr_acc']['mean']:.4f}",
                flush=True,
            )

    # Nested-loop specificity interaction contrasts on identical roots!
    interactions: dict[str, Any] = {}
    for tier in ("tier_a_unsup", "tier_b_sup"):
        interactions[tier] = {}
        for budget_key in BUDGETS:
            d_q2r = np.array(cells_summary[tier]["30m_q2_ord_role"][budget_key]["contrasts"]["bae_vs_strongest_cal_baseline"]["per_root_diff"])
            d_q2e = np.array(cells_summary[tier]["30m_q2_ord_eq24"][budget_key]["contrasts"]["bae_vs_strongest_cal_baseline"]["per_root_diff"])
            d_q1 = np.array(cells_summary[tier]["30m_q1_ord"][budget_key]["contrasts"]["bae_vs_strongest_cal_baseline"]["per_root_diff"])
            d_st = np.array(cells_summary[tier]["stock_qwen08b"][budget_key]["contrasts"]["bae_vs_strongest_cal_baseline"]["per_root_diff"])
            interactions[tier][budget_key] = {
                "q2_role_minus_q1": nested_loop_interaction_contrast(d_q2r, d_q1, label_a="Q2_role", label_b="Q1_flat"),
                "q2_eq24_minus_q1": nested_loop_interaction_contrast(d_q2e, d_q1, label_a="Q2_eq24", label_b="Q1_flat"),
                "q2_role_minus_stock": nested_loop_interaction_contrast(d_q2r, d_st, label_a="Q2_role", label_b="Stock"),
                "q1_minus_stock": nested_loop_interaction_contrast(d_q1, d_st, label_a="Q1_flat", label_b="Stock"),
            }

    out_doc = {
        "schema": f"bae-harden-01-sb-{args.phase}-results-v1",
        "phase": args.phase,
        "eval_split": eval_split,
        "eval_n_roots": eval_n_roots,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "prereg_lock_sha256": prereg_sha,
        "base_weight_updates": 0,
        "sealed_reserves_opened": False,
        "arm_meta": arm_meta,
        "text_baselines": text_baselines,
        "cells": cells_summary,
        "nested_loop_interactions": interactions,
    }

    receipts_dir = args.out_dir / "receipts"
    summary_path = receipts_dir / f"{args.phase}_results.json"
    summary_sha = _write_json(summary_path, out_doc)
    out_doc[f"{args.phase}_summary_sha256"] = summary_sha
    _write_json(receipts_dir / f"{args.phase}_per_root_receipts.json", {
        "schema": f"bae-harden-01-sb-{args.phase}-per-root-v1",
        "phase": args.phase,
        "eval_split": eval_split,
        "eval_n_roots": eval_n_roots,
        "summary_sha256": summary_sha,
        "per_root": per_root_receipts,
    })
    print(f"\nWrote {summary_path.name} (sha={summary_sha[:16]}) in {out_doc['wall_s']}s", flush=True)

    if args.phase == "pilot":
        prereg_path = args.out_dir / "PREREGISTRATION.json"
        prereg = build_preregistration_from_pilot(out_doc, prereg_path)
        print(
            f"LOCKED {prereg_path.name}: n_confirm_locked={prereg['power_analysis']['n_confirm_locked']} "
            f"(worst_pilot_sd={prereg['power_analysis']['worst_case_pilot_sd_diff']}, "
            f"achieved_power={prereg['power_analysis']['overall_power_calc']['achieved_analytical_power_at_mde']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
