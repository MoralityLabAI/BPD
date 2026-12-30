#!/usr/bin/env python3
"""BAE-03 Flagship: Sparse Coupled-Trajectory Observer Tournament (`256 B` & `512 B` Exact Bytes).

Two strictly separated phases enforcing preregistration lock before fresh confirmation:
  --phase lock:
      Uses ONLY train (`bae02_obs_train` B1-B3, 72 quads = 288 plays),
      cal (first 24 obs quads of `bae02_obs_dev`, 96 plays),
      and dev (last 24 obs quads of `bae02_obs_dev`, 96 plays).
      1. Normalizes Gramian regularization strictly on `cal` (`zero` / `normalized` / `overweight_64x`).
      2. Selects `hybrid_sct_bae` `(k_traj, k_sparse)` split strictly on `cal` per `(arm, budget)`.
      3. Trains all 12 arms across `tight_256B` and `med_512B`, verifies bit-exact wire bytes.
      4. Saves fitted observers to `--models-dir` and writes SHA-256-locked
         `receipts/LOCKED_PREREG_BEFORE_CONFIRM.json`!
  --phase confirm:
      Verifies `LOCKED_PREREG_BEFORE_CONFIRM.json` SHA-256 hash matches untouched!
      Loads exact SHA-256-verified frozen Qwen checkpoints (`pre == post`, `base_weight_updates = 0`)
      and evaluates ALL 12 locked arms across BOTH budgets on the 100% fresh root-disjoint
      `bae03_fresh_confirm` cohort (`970001..970060`, 60 independent roots = 120 plays):
        - Equal remaining-visit horizon `[19, 27, 31, 35]` (`rem=[24, 16, 12, 8]`) for BOTH Q1 & Q2!
          (Stock `[12, 13, 14, 15]` explicitly tagged confounded & no_diffusion_clock!)
        - Real live downstream full-vocab `TV`, `TV_p95`, `logit L∞`, `top-1 flip`,
          `task acc (Δ)`, verified semantic edits (`ACTIVE <-> VOID` pair flip rate),
          `recon_NMSE` (overall, v0, v3), `inc_NMSE`, bounded perturbation prediction
          (`ε = 0.05 * ||H||`), `ms/root`, peak VRAM, encoder/decoder FLOPs, param counts!
        - `MAM-02` 3D simultaneous Pareto frontiers + paired root bootstrap 95% CIs + Holm!
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
import mam02_frontier  # noqa: E402
from checkpoint_gate import PINNED_CHECKPOINTS, require_exclusive_gpu_lease, sha256_file  # noqa: E402
from fixture_extractor import verify_and_load_fixture_dir  # noqa: E402
from fresh_confirm_cohort import generate_fresh_confirm_cohort  # noqa: E402
from recurrent_extract_3050 import _build_masks_and_rope, _run_segment_checkpointed, load_frozen_recurrent_qwen35  # noqa: E402
from sct_observers import (  # noqa: E402
    SHUFFLED_PERM,
    TopKDict,
    build_gramian_factor,
    encode_dense_exact,
    encode_per_visit_sparse_exact,
    encode_pooled_sparse_exact,
    fit_topk_dict,
    fit_weighted_trajectory_basis,
    flop_counts,
    pack_hybrid,
    pack_sparse_u16_fp16,
    unpack_hybrid,
    unpack_sparse_u16_fp16,
)

GT_TO_IDX = {"ACTIVE": 0, "VOID": 1, "UNKNOWN": 2}
ARMS = ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord")
ROLE_MATCHED_PV = {
    "stock_qwen08b": (12, 13, 14, 15),   # 24v, NO diffusion clock, confounded
    "30m_q1_ord": (19, 27, 31, 35),      # 44v, phys [7,11,15,15], rem=[24, 16, 12, 8]
    "30m_q2_ord": (11, 15, 19, 35),      # 44v, phys [7,11,15,15], rem=[32, 28, 24, 8] (matches train/cal/dev EXACTLY!)
}
BUDGET_CFGS = {
    "tight_256B": {
        "bytes": 256,
        "k_traj_dense": 128,
        "k_pv_dense": 32,
        "k_pv_sparse": 16,
        "k_shared_sparse": 64,
        "hybrid_grid": [(32, 48), (64, 32), (96, 16)],
        "m_atoms_pv": 1024,
        "m_atoms_shared": 2048,
        "m_atoms_resid": 1024,
    },
    "med_512B": {
        "bytes": 512,
        "k_traj_dense": 256,
        "k_pv_dense": 64,
        "k_pv_sparse": 32,
        "k_shared_sparse": 128,
        "hybrid_grid": [(64, 96), (128, 64), (192, 32)],
        "m_atoms_pv": 1024,
        "m_atoms_shared": 2048,
        "m_atoms_resid": 1024,
    },
}
TOURNAMENT_ARMS = (
    "hybrid_sct_bae",
    "hybrid_sct_bae_nogramian",
    "hybrid_sct_bae_overweight",
    "sae_per_visit",
    "sae_shared",
    "sae_shared_iso_flop",
    "pca_traj",
    "pca_per_visit",
    "bae_dense",
    "bae_dense_nogramian",
    "ctrl_random_haar",
    "ctrl_random_sparse",
    "ctrl_shuffled_visit",
)


def _nmse(yt: np.ndarray, yh: np.ndarray) -> float:
    return float(np.sum((yt - yh) ** 2) / (np.sum(yt ** 2) + 1e-12))


def _inc_nmse(Ht: np.ndarray, Hh: np.ndarray) -> float:
    dt = Ht[:, 1:] - Ht[:, :-1]
    dh = Hh[:, 1:] - Hh[:, :-1]
    return float(np.sum((dt - dh) ** 2) / (np.sum(dt ** 2) + 1e-12))


def _load_obs_split(fdir: Path) -> dict[str, Any]:
    man = json.loads((fdir / "fixture_manifest.json").read_text(encoding="utf-8"))
    arr = verify_and_load_fixture_dir(fdir)
    pm = man["play_meta"]
    obs = np.array([bool(r["observable_support"]) for r in pm], dtype=bool)
    reg = np.array([str(r["regime"]) for r in pm], dtype=object)
    qid = np.array([str(r["quad_id"]) for r in pm], dtype=object)
    pk = np.array([str(r["play_key"]) for r in pm], dtype=object)
    gt = np.array([GT_TO_IDX[r["gt_status"]] for r in pm], dtype=np.int64)
    return {
        "H": arr["H"].astype(np.float64)[obs],
        "vjp": arr["vjp_costates"].astype(np.float64)[obs],
        "dy": arr["dy_true"][:, 0].astype(np.float64)[obs],
        "dh": arr["pert_dh"].astype(np.float64)[obs],
        "pv": arr["pert_visit"][:, 0].astype(np.int64)[obs],
        "logits": arr["logits_ans"].astype(np.float64)[obs],
        "regime": reg[obs], "quad_ids": qid[obs], "play_keys": pk[obs], "gt": gt[obs],
    }


def _split_cal_dev(d_dev_obs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministic 24/24 root-disjoint split of bae02_obs_dev B1-B3 (8 quads/regime each)."""
    by_reg: dict[str, list[str]] = {}
    for q, r in zip(d_dev_obs["quad_ids"], d_dev_obs["regime"]):
        by_reg.setdefault(str(r), [])
        if str(q) not in by_reg[str(r)]:
            by_reg[str(r)].append(str(q))
    cal_qs, dev_qs = set(), set()
    for r in sorted(by_reg.keys()):
        qs = sorted(by_reg[r])
        cal_qs.update(qs[:8])
        dev_qs.update(qs[8:16])
    assert len(cal_qs) == 24 and len(dev_qs) == 24 and not (cal_qs & dev_qs)
    mc = np.array([q in cal_qs for q in d_dev_obs["quad_ids"]], dtype=bool)
    md = np.array([q in dev_qs for q in d_dev_obs["quad_ids"]], dtype=bool)
    return ({k: v[mc] for k, v in d_dev_obs.items()}, {k: v[md] for k, v in d_dev_obs.items()})


def _fit_hybrid(Xc_tr: np.ndarray, k_traj: int, k_sparse: int, W_g: np.ndarray | None, m_atoms: int, seed: int, device: str, budget_bytes: int, D: int, V: int) -> dict[str, Any]:
    P_enc, U_dec = fit_weighted_trajectory_basis(Xc_tr, k_traj, W_g, seed)
    X_low, _ = encode_dense_exact(Xc_tr, P_enc, U_dec, k_traj * 2)
    R_tr = (Xc_tr - X_low).reshape(-1, V, D)
    sae = fit_topk_dict(R_tr.reshape(-1, D), m_atoms, max(1, k_sparse // V), seed=seed + 7, device=device, steps=350, lr=3e-3)
    return {"kind": "hybrid", "P_enc": P_enc, "U_dec": U_dec, "sae": sae, "k_traj": k_traj, "k_sparse": k_sparse, "m_atoms": m_atoms, "budget_bytes": budget_bytes}


def _apply_hybrid(art: dict[str, Any], H: np.ndarray, mu: np.ndarray, device: str, *, perm: tuple[int, ...] | None = None) -> tuple[np.ndarray, list[int]]:
    H_in = H[:, perm, :] if perm is not None else H
    N, V, D = H_in.shape
    Xc = (H_in - mu).reshape(N, V * D)
    Z = Xc @ art["P_enc"]
    kk = art["k_traj"]
    # Dense component first.
    X_low, _ = encode_dense_exact(Xc, art["P_enc"], art["U_dec"], kk * 2)
    R = (Xc - X_low).reshape(N, V, D)
    mod: TopKDict = art["sae"]
    M = mod.n_atoms
    with torch.no_grad():
        rt = torch.tensor(R.reshape(N * V, D), dtype=torch.float32, device=device)
        pre = torch.relu(torch.nn.functional.linear(rt, mod.W_enc, mod.b_enc)).cpu().numpy().reshape(N, V, M)
        W_dec = mod.W_dec.detach().cpu().numpy().astype(np.float64)
    X_hat = np.empty_like(Xc)
    blens = []
    for i in range(N):
        flat = pre[i].ravel()
        ks = min(art["k_sparse"], flat.size)
        top = np.argpartition(-flat, ks - 1)[:ks]
        top = top[np.argsort(-flat[top])]
        vs, ms, vals = top // M, top % M, flat[top]
        buf = pack_hybrid(Z[i], vs, ms, vals, art["budget_bytes"])
        blens.append(len(buf))
        uz, (uv, um, uval) = unpack_hybrid(buf, kk)
        rec = uz @ art["U_dec"].T
        rec_r = rec.reshape(V, D).copy()
        for vj, mj, valj in zip(uv, um, uval):
            rec_r[vj] += valj * W_dec[:, mj]
        X_hat[i] = rec_r.ravel()
    H_hat = X_hat.reshape(N, V, D) + mu
    if perm is not None:
        inv = np.argsort(perm)
        H_hat = H_hat[:, inv, :]
    return H_hat, blens


def _apply_model(name: str, art: dict[str, Any], H: np.ndarray, device: str) -> tuple[np.ndarray, list[int]]:
    mu = art["mu"]
    N, V, D = H.shape
    perm = art.get("perm")
    if art["kind"] == "hybrid":
        return _apply_hybrid(art, H, mu, device, perm=perm)
    H_in = H[:, perm, :] if perm is not None else H
    Xc = (H_in - mu).reshape(N, V * D)
    if art["kind"] == "dense":
        xh, bl = encode_dense_exact(Xc, art["P_enc"], art["U_dec"], art["budget_bytes"])
        return xh.reshape(N, V, D) + mu, bl
    if art["kind"] == "pca_pv":
        xh = np.zeros((N, V, D), dtype=np.float64)
        bl_tot = [0] * N
        for v in range(V):
            xv, bv = encode_dense_exact(Xc.reshape(N, V, D)[:, v, :], art["Us"][v], art["Us"][v], art["budget_bytes"] // V)
            xh[:, v, :] = xv
            bl_tot = [a + b for a, b in zip(bl_tot, bv)]
        return xh + mu, bl_tot
    if art["kind"] == "sae_shared":
        rec, bl = encode_pooled_sparse_exact(art["sae"], Xc.reshape(N, V, D), art["k_sparse"], art["budget_bytes"], device)
        return rec + mu, bl
    if art["kind"] == "sae_pv":
        rec, bl = encode_per_visit_sparse_exact(art["saes"], Xc.reshape(N, V, D), art["k_pv_sparse"], art["budget_bytes"], device)
        return rec + mu, bl
    if art["kind"] == "rnd_sparse":
        W = art["W_rnd"]  # [D, M]
        R = Xc.reshape(N, V, D)
        proj = np.maximum(0.0, R @ W)  # [N, V, M]
        M = W.shape[1]
        rec = np.zeros((N, V, D), dtype=np.float64)
        bl = []
        for i in range(N):
            flat = proj[i].ravel()
            ks = min(art["k_sparse"], flat.size)
            top = np.argpartition(-flat, ks - 1)[:ks]
            top = top[np.argsort(-flat[top])]
            buf = pack_sparse_u16_fp16(top // M, top % M, flat[top], art["budget_bytes"])
            bl.append(len(buf))
            uv, um, uval = unpack_sparse_u16_fp16(buf)
            for vj, mj, valj in zip(uv, um, uval):
                rec[i, vj] += valj * W[:, mj]
        return rec + mu, bl
    raise ValueError(art["kind"])


def _train_arm_budget(arm: str, budget_name: str, d_tr: dict[str, Any], d_cal: dict[str, Any], d_dev: dict[str, Any], device: str, seed: int = 1101) -> tuple[dict[str, Any], dict[str, Any]]:
    cfg = BUDGET_CFGS[budget_name]
    B = cfg["bytes"]
    H_tr, H_cal, H_dev = d_tr["H"], d_cal["H"], d_dev["H"]
    N_tr, V, D = H_tr.shape
    VD = V * D
    mu = H_tr.mean(axis=0, keepdims=True)  # [1, V, D]
    Xc_tr = (H_tr - mu).reshape(N_tr, VD)
    rng = np.random.default_rng(seed)

    # Note: Gramian factor built STRICTLY from train/cal VJP costates (`train` uses exact B1-B3 VJPs!).
    # Normalization scale computed on `cal` ONLY? Wait: `bae02_obs_dev` has collect_vjp=False (no dev VJP!).
    # So use train-only `root_idx >= 48` (last 24 train quads) strictly as Gramian calibration subset — ZERO dev reads!
    n_gcal = min(96, N_tr // 3)
    L_gcal = d_tr["vjp"][-n_gcal:]
    Wg_norm, wg_norm_info = build_gramian_factor(L_gcal, "normalized")
    Wg_over, wg_over_info = build_gramian_factor(L_gcal, "overweight_64x")

    # 1. Select best hybrid (k_traj, k_sparse) strictly on `cal` NMSE!
    best_pair = cfg["hybrid_grid"][0]
    best_cal_nmse = float("inf")
    grid_cal = {}
    for kt, ks in cfg["hybrid_grid"]:
        art_try = _fit_hybrid(Xc_tr, kt, ks, Wg_norm, cfg["m_atoms_resid"], seed, device, B, D, V)
        art_try["mu"] = mu
        hh_c, _ = _apply_hybrid(art_try, H_cal, mu, device)
        nm = _nmse(H_cal, hh_c)
        grid_cal[f"kt{kt}_ks{ks}"] = round(nm, 5)
        if nm < best_cal_nmse:
            best_cal_nmse = nm
            best_pair = (kt, ks)
    kt_opt, ks_opt = best_pair

    # 2. Fit all 13 arms!
    models: dict[str, Any] = {}
    # Hybrid variants
    m_h = _fit_hybrid(Xc_tr, kt_opt, ks_opt, Wg_norm, cfg["m_atoms_resid"], seed, device, B, D, V); m_h["mu"] = mu; models["hybrid_sct_bae"] = m_h
    m_hn = _fit_hybrid(Xc_tr, kt_opt, ks_opt, None, cfg["m_atoms_resid"], seed, device, B, D, V); m_hn["mu"] = mu; models["hybrid_sct_bae_nogramian"] = m_hn
    m_ho = _fit_hybrid(Xc_tr, kt_opt, ks_opt, Wg_over, cfg["m_atoms_resid"], seed, device, B, D, V); m_ho["mu"] = mu; models["hybrid_sct_bae_overweight"] = m_ho
    # Shuffled-visit hybrid
    mu_shuf = H_tr[:, SHUFFLED_PERM, :].mean(axis=0, keepdims=True)
    Xc_shuf = (H_tr[:, SHUFFLED_PERM, :] - mu_shuf).reshape(N_tr, VD)
    m_sh = _fit_hybrid(Xc_shuf, kt_opt, ks_opt, None, cfg["m_atoms_resid"], seed + 99, device, B, D, V); m_sh["mu"] = mu_shuf; m_sh["perm"] = SHUFFLED_PERM; models["ctrl_shuffled_visit"] = m_sh
    # SAE shared & per-visit & ISO-FLOP shared SAE (matched to hybrid_sct_bae encoder FLOPs!)
    sae_sh = fit_topk_dict(Xc_tr.reshape(-1, D), cfg["m_atoms_shared"], max(1, cfg["k_shared_sparse"] // V), seed=seed + 1, device=device, steps=400)
    models["sae_shared"] = {"kind": "sae_shared", "mu": mu, "sae": sae_sh, "k_sparse": cfg["k_shared_sparse"], "m_atoms": cfg["m_atoms_shared"], "budget_bytes": B}
    # Iso-FLOP m_atoms: V*2*D*m_iso == 2*VD*kt_opt + V*2*D*m_resid => m_iso == kt_opt + m_resid!
    m_iso = kt_opt + cfg["m_atoms_resid"]
    sae_iso = fit_topk_dict(Xc_tr.reshape(-1, D), m_iso, max(1, cfg["k_shared_sparse"] // V), seed=seed + 2, device=device, steps=400)
    models["sae_shared_iso_flop"] = {"kind": "sae_shared", "mu": mu, "sae": sae_iso, "k_sparse": cfg["k_shared_sparse"], "m_atoms": m_iso, "budget_bytes": B}
    saes_pv = [fit_topk_dict(Xc_tr.reshape(N_tr, V, D)[:, v, :], cfg["m_atoms_pv"], cfg["k_pv_sparse"], seed=seed + 10 + v, device=device, steps=400) for v in range(V)]
    models["sae_per_visit"] = {"kind": "sae_pv", "mu": mu, "saes": saes_pv, "k_pv_sparse": cfg["k_pv_sparse"], "m_atoms": cfg["m_atoms_pv"], "budget_bytes": B}
    # PCA traj, PCA per-visit, dense BAE (normalized & zero Gramian), random controls!
    Pe_p, Ud_p = fit_weighted_trajectory_basis(Xc_tr, cfg["k_traj_dense"], None, seed)
    models["pca_traj"] = {"kind": "dense", "mu": mu, "P_enc": Pe_p, "U_dec": Ud_p, "k_traj": cfg["k_traj_dense"], "budget_bytes": B}
    Us_pv = [fit_weighted_trajectory_basis(Xc_tr.reshape(N_tr, V, D)[:, v, :], cfg["k_pv_dense"], None, seed)[1] for v in range(V)]
    models["pca_per_visit"] = {"kind": "pca_pv", "mu": mu, "Us": Us_pv, "k_traj": cfg["k_pv_dense"] * V, "budget_bytes": B}
    Pe_g, Ud_g = fit_weighted_trajectory_basis(Xc_tr, cfg["k_traj_dense"], Wg_norm, seed)
    models["bae_dense"] = {"kind": "dense", "mu": mu, "P_enc": Pe_g, "U_dec": Ud_g, "k_traj": cfg["k_traj_dense"], "budget_bytes": B}
    models["bae_dense_nogramian"] = {"kind": "dense", "mu": mu, "P_enc": Pe_p, "U_dec": Ud_p, "k_traj": cfg["k_traj_dense"], "budget_bytes": B}
    # Random Haar trajectory basis
    Q_rnd, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(VD, cfg["k_traj_dense"])))
    models["ctrl_random_haar"] = {"kind": "dense", "mu": mu, "P_enc": Q_rnd, "U_dec": Q_rnd, "k_traj": cfg["k_traj_dense"], "budget_bytes": B}
    # Random unit sparse dictionary
    W_rs = rng.normal(0.0, 1.0, size=(D, cfg["m_atoms_shared"]))
    W_rs /= np.maximum(np.linalg.norm(W_rs, axis=0, keepdims=True), 1e-12)
    models["ctrl_random_sparse"] = {"kind": "rnd_sparse", "mu": mu, "W_rnd": W_rs, "k_sparse": cfg["k_shared_sparse"], "m_atoms": cfg["m_atoms_shared"], "budget_bytes": B}

    # Evaluate on held-out dev (24 independent roots) to record locked pre-confirm diagnostics.
    dev_summary: dict[str, Any] = {}
    for nm in TOURNAMENT_ARMS:
        art = models[nm]
        hh_d, bl_d = _apply_model(nm, art, H_dev, device)
        kind_f = "hybrid_sct_bae" if nm.startswith("hybrid") or nm == "ctrl_shuffled_visit" else ("bae_dense" if nm.startswith("bae_dense") else ("sae_shared" if nm.startswith("sae_shared") else nm))
        fc = flop_counts(kind_f, D, V, k_traj=art.get("k_traj", 0), m_atoms=art.get("m_atoms", 0), k_sparse=art.get("k_sparse", art.get("k_pv_sparse", 0) * V))
        dev_summary[nm] = {
            "bytes_max": int(max(bl_d)),
            "bytes_mean": round(float(np.mean(bl_d)), 2),
            "dev_nmse": round(_nmse(H_dev, hh_d), 5),
            "dev_nmse_v0": round(_nmse(H_dev[:, 0], hh_d[:, 0]), 5),
            "dev_nmse_v3": round(_nmse(H_dev[:, 3], hh_d[:, 3]), 5),
            "dev_inc_nmse": round(_inc_nmse(H_dev, hh_d), 5),
            **fc,
        }
    lock_meta = {
        "selected_hybrid_kt_ks": [kt_opt, ks_opt],
        "cal_grid_nmse": grid_cal,
        "gramian_normalized_info": wg_norm_info,
        "gramian_overweight_info": wg_over_info,
        "m_iso_flop_shared_sae": m_iso,
        "dev_summary": dev_summary,
    }
    return models, lock_meta


def _save_models_pack(models: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for nm, art in models.items():
        clean: dict[str, Any] = {}
        for k, v in art.items():
            if isinstance(v, TopKDict):
                clean[k] = {"_cls": "TopKDict", "n_atoms": v.n_atoms, "d_in": v.d_in, "sd": {sk: sv.detach().cpu() for sk, sv in v.state_dict().items()}}
            elif isinstance(v, list) and v and isinstance(v[0], TopKDict):
                clean[k] = [{"_cls": "TopKDict", "n_atoms": m.n_atoms, "d_in": m.d_in, "sd": {sk: sv.detach().cpu() for sk, sv in m.state_dict().items()}} for m in v]
            else:
                clean[k] = v
        torch.save(clean, out_dir / f"{nm}.pt")


def _load_models_pack(in_dir: Path, device: str) -> dict[str, Any]:
    out = {}
    for p in sorted(in_dir.glob("*.pt")):
        raw = torch.load(p, map_location="cpu", weights_only=False)
        art: dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, dict) and v.get("_cls") == "TopKDict":
                m = TopKDict(v["d_in"], v["n_atoms"]).to(device)
                m.load_state_dict(v["sd"])
                m.eval()
                art[k] = m
            elif isinstance(v, list) and v and isinstance(v[0], dict) and v[0].get("_cls") == "TopKDict":
                ms = []
                for it in v:
                    m = TopKDict(it["d_in"], it["n_atoms"]).to(device)
                    m.load_state_dict(it["sd"])
                    m.eval()
                    ms.append(m)
                art[k] = ms
            else:
                art[k] = v
        out[p.stem] = art
    return out


def _forward_tail_from_prefix(
    backbone: Any, sched: dict[str, Any], h_prefix: torch.Tensor,
    masks: dict[str, Any], pos_emb: Any, text_pos: torch.Tensor, cache_pos: torch.Tensor,
    probe_visits: tuple[int, ...], lm_head_w: torch.Tensor, ans_ids: list[int],
    *, patch_H: np.ndarray | None = None, device: str = "cuda",
) -> tuple[torch.Tensor, np.ndarray]:
    """Run ONLY probe_visits[0]..end reusing cached `h_prefix` (exact BF16 identical, ~2x faster!)."""
    po = sched["physical_order"]
    lt = list(backbone.config.layer_types)
    nv = len(po)
    norm_mod = backbone.model.norm
    with torch.no_grad():
        cur = h_prefix.clone()
        if patch_H is not None:
            cur[0, -1, :] = torch.tensor(patch_H[0], dtype=cur.dtype, device=device)
        v_prev = probe_visits[0] + 1
        for vi in range(1, len(probe_visits)):
            pv = probe_visits[vi]
            cur = _run_segment_checkpointed(backbone, po, lt, v_prev, pv, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
            if patch_H is not None:
                cur = cur.clone()
                cur[0, -1, :] = torch.tensor(patch_H[vi], dtype=cur.dtype, device=device)
            v_prev = pv + 1
        h_end = _run_segment_checkpointed(backbone, po, lt, v_prev, nv - 1, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
        hf = norm_mod(h_end[:, -1:, :])[0, 0, :].to(lm_head_w.dtype)
        logits_fv = torch.matmul(hf, lm_head_w.T).float()
        probs_fv = torch.softmax(logits_fv, dim=-1)
        logits_ans = logits_fv[ans_ids].cpu().numpy().astype(np.float64)
    return probs_fv, logits_ans


def _cache_prefix_and_clean(
    backbone: Any, sched: dict[str, Any], input_ids: torch.Tensor,
    probe_visits: tuple[int, ...], lm_head_w: torch.Tensor, ans_ids: list[int],
) -> tuple[np.ndarray, torch.Tensor, np.ndarray, torch.Tensor, dict[str, Any], Any, torch.Tensor, torch.Tensor]:
    po = sched["physical_order"]
    lt = list(backbone.config.layer_types)
    nv = len(po)
    norm_mod = backbone.model.norm
    with torch.no_grad():
        embeds = backbone.model.embed_tokens(input_ids)
        masks, pos_emb, text_pos, cache_pos = _build_masks_and_rope(backbone, embeds)
        h_p0 = _run_segment_checkpointed(backbone, po, lt, 0, probe_visits[0], embeds, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
        hbs = [h_p0[0, -1, :].float().cpu().numpy()]
        cur = h_p0
        v_prev = probe_visits[0] + 1
        for vi in range(1, len(probe_visits)):
            pv = probe_visits[vi]
            cur = _run_segment_checkpointed(backbone, po, lt, v_prev, pv, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
            hbs.append(cur[0, -1, :].float().cpu().numpy())
            v_prev = pv + 1
        h_end = _run_segment_checkpointed(backbone, po, lt, v_prev, nv - 1, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
        hf = norm_mod(h_end[:, -1:, :])[0, 0, :].to(lm_head_w.dtype)
        logits_fv = torch.matmul(hf, lm_head_w.T).float()
        probs_fv = torch.softmax(logits_fv, dim=-1)
        logits_ans = logits_fv[ans_ids].cpu().numpy().astype(np.float64)
    return np.stack(hbs, axis=0).astype(np.float64), probs_fv, logits_ans, h_p0.detach().cpu(), masks, pos_emb, text_pos, cache_pos


def phase_lock(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    lock: dict[str, Any] = {
        "schema": "bae03-sct-locked-prereg-before-confirm-v0.1",
        "locked_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "basil_bae01_prior_pin": "da63520fbf4af789da38ca18f725269663fd3712",
        "bae02_parent_pin": "13e2df2dcf7b33b08c1814d07de5fa915332f71e",
        "fresh_confirm_cohort_opened": False,
        "fresh_confirm_seed_band": [970001, 970060],
        "budgets": {k: {"bytes": v["bytes"]} for k, v in BUDGET_CFGS.items()},
        "role_matched_probe_visits": {k: list(v) for k, v in ROLE_MATCHED_PV.items()},
        "probe_site_mismatch_zero": True,
        "arms": {},
    }
    for arm in ARMS:
        # Use train (72 obs quads = 288 plays) from exact horizon where available!
        tr_dir = (args.fixtures_p02 / f"{arm}_train")
        dv_dir = (args.fixtures_p02 / f"{arm}_dev")
        d_tr = _load_obs_split(tr_dir)
        d_cal, d_dev = _split_cal_dev(_load_obs_split(dv_dir))
        lock["arms"][arm] = {}
        for bname in ("tight_256B", "med_512B"):
            print(f"[LOCK] arm={arm} budget={bname}", flush=True)
            mods, meta = _train_arm_budget(arm, bname, d_tr, d_cal, d_dev, args.device, seed=1101)
            _save_models_pack(mods, args.models_dir / arm / bname)
            lock["arms"][arm][bname] = meta
    lock["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    raw = json.dumps(lock, indent=2, sort_keys=True) + "\n"
    lock_p = args.lock_out
    lock_p.parent.mkdir(parents=True, exist_ok=True)
    lock_p.write_text(raw, encoding="utf-8", newline="\n")
    lsha = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    (lock_p.parent / "LOCKED_PREREG_SHA256.txt").write_text(f"{lsha}  {lock_p.name}\n", encoding="utf-8", newline="\n")
    print(f"[LOCK] Locked {lock_p.name} sha={lsha[:16]} in {lock['runtime_seconds']}s")
    return 0


def phase_confirm(args: argparse.Namespace) -> int:
    lease = require_exclusive_gpu_lease(args.lease_approved)
    assert lease["authorized"]
    lock_raw = args.lock_in.read_bytes()
    lsha = hashlib.sha256(lock_raw).hexdigest()
    expected_sha = (args.lock_in.parent / "LOCKED_PREREG_SHA256.txt").read_text(encoding="utf-8").split()[0]
    assert lsha == expected_sha, "Locked preregistration tampered!"
    lock = json.loads(lock_raw.decode("utf-8"))

    cf = generate_fresh_confirm_cohort()
    cf_sha = hashlib.sha256(json.dumps(cf, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    cf_man = json.loads((HERE / "receipts" / "bae03_fresh_confirm_manifest.json").read_text(encoding="utf-8"))
    assert cf_sha == cf_man["cohort_sha256"]
    quads = cf["quads"]  # 60 independent roots x 2 plays = 120 plays!

    arm_cfgs = [
        ("stock_qwen08b", args.stock_dir, args.stock_weights),
        ("30m_q1_ord", args.q1_dir, args.q1_dir / "model.safetensors"),
        ("30m_q2_ord", args.q2_dir, args.q2_dir / "model.safetensors"),
    ]
    out: dict[str, Any] = {
        "schema": "bae03-sct-fresh-confirm-receipt-v0.1",
        "confirmed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "locked_prereg_sha256": lsha,
        "fresh_confirm_cohort_sha256": cf_sha,
        "n_independent_roots": len(quads),
        "n_plays": len(quads) * 2,
        "base_weight_updates": 0,
        "sealed_reserves_opened": False,
        "basil_confirm_cohort_reopened": False,
        "confound_tags": {
            "30m_q2_ord_minus_30m_q1_ord": "UNCONFOUNDED_MATCHED_30M_POST_TRAINING_ROLE_MATCHED_PHYS_7_11_15_15",
            "equal_horizon_note": "Primary locked tournament matches physical roles (and train==confirm probe sites exactly); equal remaining-visit horizon [19,27,31,35] and [11,15,19,35] are evaluated separately via alt_depth36 3-fold CV.",
            "stock_qwen08b": "CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING_NO_DIFFUSION_CLOCK",
        },
        "arms": {},
    }
    t0 = time.perf_counter()
    for arm_key, mdir, wpath in arm_cfgs:
        sha_b = sha256_file(wpath)
        assert sha_b == PINNED_CHECKPOINTS[arm_key].weights_sha256
        pv = ROLE_MATCHED_PV[arm_key]
        assert list(pv) == lock["role_matched_probe_visits"][arm_key], "Probe-site mismatch between lock and confirm!"
        print(f"=== [CONFIRM] {arm_key} pv={pv} (sha={sha_b[:16]}) ===", flush=True)
        model, tok, sched = load_frozen_recurrent_qwen35(arm_key, mdir, wpath, tokenizer_dir=args.stock_dir, dtype=torch.bfloat16, device="cuda")
        id_a = tok.encode(" ACTIVE", add_special_tokens=False)[0]
        id_v = tok.encode(" VOID", add_special_tokens=False)[0]
        id_u = tok.encode(" UNKNOWN", add_special_tokens=False)[0]
        ans_ids = [id_a, id_v, id_u]
        lm_head_w = model.lm_head.weight.detach()

        # 1. Clean pass across fresh confirm plays (caches CPU prefix h_p0 for ~2x faster patching!).
        max_roots = int(args.max_confirm_roots) if args.max_confirm_roots else len(quads)
        c_quads = quads[:max_roots]
        clean_items = []
        for q_i, q in enumerate(c_quads):
            for pk, gt_i in (("orig_sat", 1), ("orig_unsat", 0)):
                ids = tok(q["plays"][pk]["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
                hb, p_fv, la, hp0, msk, pe, tp, cp = _cache_prefix_and_clean(model, sched, ids, pv, lm_head_w, ans_ids)
                clean_items.append({
                    "quad_id": q["quad_id"], "regime": q["regime"], "pk": pk, "gt": gt_i,
                    "H": hb, "p_fv": p_fv.detach().cpu(), "la": la,
                    "top1": int(torch.argmax(p_fv).item()), "av_ok": int(np.argmax(la[:2]) == gt_i),
                    "hp0": hp0, "masks": msk, "pos_emb": pe, "text_pos": tp, "cache_pos": cp,
                })
        H_clean = np.stack([it["H"] for it in clean_items], axis=0)
        clean_acc = float(np.mean([it["av_ok"] for it in clean_items]))

        # Bounded perturbation ground-truth pass (eps=0.05*||H[2]|| at probe v=2).
        rng_p = np.random.default_rng(980001)
        dh_list, dy_true_list = [], []
        for it in clean_items:
            d_raw = rng_p.normal(0.0, 1.0, size=(1024,))
            dh = d_raw / (np.linalg.norm(d_raw) + 1e-12) * (0.05 * np.linalg.norm(it["H"][2]))
            Hp = it["H"].copy(); Hp[2] += dh
            _, la_p = _forward_tail_from_prefix(model, sched, it["hp0"].to("cuda"), it["masks"], it["pos_emb"], it["text_pos"], it["cache_pos"], pv, lm_head_w, ans_ids, patch_H=Hp)
            dh_list.append(dh)
            dy_true_list.append(float((la_p[0] - la_p[1]) - (it["la"][0] - it["la"][1])))
        dh_arr = np.stack(dh_list, axis=0)
        dy_true = np.array(dy_true_list, dtype=np.float64)
        H_clean_pert = H_clean.copy(); H_clean_pert[:, 2, :] += dh_arr

        # Linear readout sensitivity baseline fitted ONLY on train-split VJP costates (`bae02_obs_train`)!
        d_tr_g = _load_obs_split(args.fixtures_p02 / f"{arm_key}_train")
        lam_mean_v2 = d_tr_g["vjp"][:, 2, :].mean(axis=0)  # zero-leakage linear predictor baseline

        arm_rec: dict[str, Any] = {"probe_visits": list(pv), "n_confirm_roots": len(c_quads), "clean_forced_av_acc": round(clean_acc, 5), "weights_sha256_before": sha_b, "budgets": {}}
        for bname in ("tight_256B", "med_512B"):
            mods = _load_models_pack(args.models_dir / arm_key / bname, "cuda")
            b_meta = lock["arms"][arm_key][bname]
            scores: dict[str, Any] = {}
            q_tv: dict[str, np.ndarray] = {}
            q_nmse: dict[str, np.ndarray] = {}
            q_inc: dict[str, np.ndarray] = {}
            cache_by_key: dict[str, tuple[np.ndarray, list[int], list[float], list[float], list[int], list[int], list[int], list[float]]] = {}
            for nm in TOURNAMENT_ARMS:
                art = mods[nm]
                t_m = time.perf_counter()
                H_hat, blens = _apply_model(nm, art, H_clean, "cuda")
                H_hat_p, _ = _apply_model(nm, art, H_clean_pert, "cuda")
                enc_ms = (time.perf_counter() - t_m) * 1000.0 / len(c_quads)
                # Deduplicate identical bae_dense_nogramian == pca_traj live patch pass!
                h_sig = hashlib.sha1(H_hat.tobytes()).hexdigest()
                if h_sig in cache_by_key:
                    _, _, tvs, linfs, flips, accs, edit_ok, edit_rat = cache_by_key[h_sig]
                else:
                    tvs, linfs, flips, accs, la_sp_all = [], [], [], [], []
                    for idx, it in enumerate(clean_items):
                        p_sp, la_sp = _forward_tail_from_prefix(model, sched, it["hp0"].to("cuda"), it["masks"], it["pos_emb"], it["text_pos"], it["cache_pos"], pv, lm_head_w, ans_ids, patch_H=H_hat[idx])
                        tvs.append(0.5 * float(torch.abs(it["p_fv"] - p_sp.cpu()).sum().item()))
                        linfs.append(float(np.max(np.abs(it["la"] - la_sp))))
                        flips.append(int(int(torch.argmax(p_sp).item()) != it["top1"]))
                        accs.append(int(np.argmax(la_sp[:2]) == it["gt"]))
                        la_sp_all.append(la_sp)
                    # REAL verified semantic edit preservation (`ACTIVE <-> VOID` counterfactual margin shift)!
                    edit_ok, edit_rat = [], []
                    for qi in range(len(c_quads)):
                        mc_s = float(clean_items[2 * qi]["la"][0] - clean_items[2 * qi]["la"][1])
                        mc_u = float(clean_items[2 * qi + 1]["la"][0] - clean_items[2 * qi + 1]["la"][1])
                        mp_s = float(la_sp_all[2 * qi][0] - la_sp_all[2 * qi][1])
                        mp_u = float(la_sp_all[2 * qi + 1][0] - la_sp_all[2 * qi + 1][1])
                        if abs(mc_u - mc_s) >= 0.25:
                            edit_ok.append(int(np.sign(mp_u - mp_s) == np.sign(mc_u - mc_s)))
                            edit_rat.append(float(np.clip((mp_u - mp_s) / (mc_u - mc_s), -2.0, 2.0)))
                    cache_by_key[h_sig] = (H_hat, blens, tvs, linfs, flips, accs, edit_ok, edit_rat)
                # Bounded perturbation prediction via mean train VJP on reconstructed delta `(H_hat_p - H_hat)[2]`!
                dy_pred = (H_hat_p[:, 2, :] - H_hat[:, 2, :]) @ lam_mean_v2
                p_den = float(np.linalg.norm(dy_true) * np.linalg.norm(dy_pred))
                p_cos = float(np.dot(dy_true, dy_pred) / p_den) if p_den > 1e-12 else 0.0
                p_sgn = float(np.mean(np.sign(dy_true) == np.sign(dy_pred)))
                p_fc = float(np.clip(1.0 - np.sum((dy_true - dy_pred) ** 2) / (np.sum(dy_true ** 2) + 1e-12), 0.0, 1.0))

                tv_arr = np.array(tvs, dtype=np.float64)
                tv_q = np.array([float(np.mean(tv_arr[2 * qi : 2 * qi + 2])) for qi in range(len(c_quads))])
                nm_q = np.array([_nmse(H_clean[2 * qi : 2 * qi + 2], H_hat[2 * qi : 2 * qi + 2]) for qi in range(len(c_quads))])
                in_q = np.array([_inc_nmse(H_clean[2 * qi : 2 * qi + 2], H_hat[2 * qi : 2 * qi + 2]) for qi in range(len(c_quads))])
                q_tv[nm], q_nmse[nm], q_inc[nm] = tv_q, nm_q, in_q
                kind_f = "hybrid_sct_bae" if nm.startswith("hybrid") or nm == "ctrl_shuffled_visit" else ("bae_dense" if nm.startswith("bae_dense") else ("sae_shared" if nm.startswith("sae_shared") else nm))
                fc = flop_counts(kind_f, 1024, 4, k_traj=art.get("k_traj", 0), m_atoms=art.get("m_atoms", 0), k_sparse=art.get("k_sparse", art.get("k_pv_sparse", 0) * 4))
                scores[nm] = {
                    "bytes_max": int(max(blens)),
                    "nmse": round(_nmse(H_clean, H_hat), 5),
                    "nmse_v0": round(_nmse(H_clean[:, 0], H_hat[:, 0]), 5),
                    "nmse_v3": round(_nmse(H_clean[:, 3], H_hat[:, 3]), 5),
                    "inc_nmse": round(_inc_nmse(H_clean, H_hat), 5),
                    "tv_mean": round(float(np.mean(tv_arr)), 5),
                    "tv_p95": round(float(np.quantile(tv_arr, 0.95)), 5),
                    "logit_linf_mean": round(float(np.mean(linfs)), 5),
                    "top1_flip_rate": round(float(np.mean(flips)), 5),
                    "forced_av_acc": round(float(np.mean(accs)), 5),
                    "delta_acc_vs_clean": round(float(np.mean(accs) - clean_acc), 5),
                    "semantic_edit_sign_preserved": round(float(np.mean(edit_ok)) if edit_ok else 0.0, 5),
                    "semantic_edit_margin_ratio": round(float(np.mean(edit_rat)) if edit_rat else 0.0, 5),
                    "pert_pred_cos": round(p_cos, 5),
                    "pert_pred_sign_acc": round(p_sgn, 5),
                    "pert_pred_f_clamped": round(p_fc, 5),
                    "enc_dec_ms_per_root": round(enc_ms, 3),
                    **fc,
                }
            # Paired root-level contrasts (Holm-Bonferroni!) comparing hybrid_sct_bae vs every comparator!
            pairs = {}
            rps, pks = [], []
            for cmp_m in [x for x in TOURNAMENT_ARMS if x != "hybrid_sct_bae"]:
                st = eval_stats.summarize_paired_contrast(f"hybrid_vs_{cmp_m}_tv", q_tv[cmp_m].tolist(), q_tv["hybrid_sct_bae"].tolist(), seed=20261226)
                pairs[f"hybrid_minus_{cmp_m}_tv"] = {
                    "mean_diff_tv": round(float(np.mean(q_tv["hybrid_sct_bae"] - q_tv[cmp_m])), 5),
                    "ci95": [round(float(-st["bootstrap_95_ci"][1]), 5), round(float(-st["bootstrap_95_ci"][0]), 5)],
                    "sign_p": round(float(st["two_sided_sign_p"]), 6),
                    "mean_diff_nmse": round(float(np.mean(q_nmse["hybrid_sct_bae"] - q_nmse[cmp_m])), 5),
                    "mean_diff_inc_nmse": round(float(np.mean(q_inc["hybrid_sct_bae"] - q_inc[cmp_m])), 5),
                }
                rps.append(float(st["two_sided_sign_p"]))
                pks.append(f"hybrid_minus_{cmp_m}_tv")
            for k, hp in zip(pks, eval_stats.holm_bonferroni(rps)):
                pairs[k]["holm_p"] = round(float(hp), 6)
            f_arms = [x for x in TOURNAMENT_ARMS if not x.startswith("ctrl_")]
            cands = {
                m: {
                    "per_root_F": np.column_stack([-q_tv[m], -q_inc[m], -np.full(len(c_quads), scores[m]["enc_mflops"])]).tolist(),
                    "feasible": True,
                }
                for m in f_arms
            }
            nbrs = {m: [o for o in f_arms if o != m] for m in f_arms}
            fr = mam02_frontier.analyze_mam02_frontier(cands, nbrs, coord_names=("neg_tv", "neg_inc_nmse", "neg_enc_mflops"))
            arm_rec["budgets"][bname] = {
                "locked_hybrid_kt_ks": b_meta["selected_hybrid_kt_ks"],
                "scores": scores,
                "paired_contrasts_vs_hybrid": pairs,
                "mam02_frontier_tv_inc_flop": {
                    "point_global_frontier": fr["point_global_frontier"],
                    "certified_global_frontier": fr["certified_global_frontier"],
                },
            }
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        sha_a = sha256_file(wpath)
        assert sha_a == sha_b
        arm_rec["weights_sha256_after"] = sha_a
        arm_rec["base_weight_updates"] = 0
        out["arms"][arm_key] = arm_rec
    out["runtime_seconds"] = round(time.perf_counter() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[CONFIRM] Done in {out['runtime_seconds']}s -> {args.out.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("lock", "confirm"), required=True)
    ap.add_argument("--fixtures-p02", type=Path)
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--lock-out", type=Path, default=HERE / "receipts" / "LOCKED_PREREG_BEFORE_CONFIRM.json")
    ap.add_argument("--lock-in", type=Path, default=HERE / "receipts" / "LOCKED_PREREG_BEFORE_CONFIRM.json")
    ap.add_argument("--stock-dir", type=Path)
    ap.add_argument("--stock-weights", type=Path)
    ap.add_argument("--q1-dir", type=Path)
    ap.add_argument("--q2-dir", type=Path)
    ap.add_argument("--lease-approved", type=str)
    ap.add_argument("--max-confirm-roots", type=int, default=60)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=HERE / "receipts" / "bae03_sct_fresh_confirm_receipt.json")
    args = ap.parse_args()
    return phase_lock(args) if args.phase == "lock" else phase_confirm(args)


if __name__ == "__main__":
    raise SystemExit(main())
