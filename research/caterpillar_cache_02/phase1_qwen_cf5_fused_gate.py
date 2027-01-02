#!/usr/bin/env python3
"""Track 1: Cheap Fused GPU Static Boundary-State Gate on Fresh Disjoint `CF5-Fresh-02` (`100M_Q2_ord` & `30M_Q2_ord`).

Strictly respects seal ordering:
  1. Extracts `train (100 roots)`, `cal (60)`, `dev (40)` (`sealed_reads = 0`).
  2. Fits & freezes:
       - PRIMARY SYSTEMS ARM: `FUSED_STATIC_LINEAR` (1026->1, 1 GPU GEMV) & `FUSED_STATIC_MLP` (1026->64->1, 2 GPU GEMVs)
         with ZERO host syncs, ZERO SVD-32, ZERO temporal transitions.
       - SEPARATE SCIENTIFIC AUDIT ARM (kept isolated in `receipts/bpd_vs_bae_separate_qwen_cf5.json`):
         `BPD_20D`, `BAE_TEMPORAL`, `CTRL_SHUFFLED_BAE` (exact matched exposure).
     Writes `receipts/track1_fused_gates_frozen.json` BEFORE touching sealed `confirm`!
  3. Extracts & evaluates sealed `confirm` (`120` fresh disjoint roots / `240` plays) ONCE.
  4. Benchmarks GENUINE LIVE ZERO-SYNC CUDA WALL-CLOCK LATENCY (`torch.cuda.Event` strictly around
     end-to-end forward ONLY, `N = 120` plays, `bs = 1`) on `100M_Q2_ord` across `GateA`, `8v`, AND `12v`
     — directly testing recovery from PR #491's `0.982x` unfused multi-boundary Python-sync regression!
"""
from __future__ import annotations

import os
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import datetime
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
torch.set_num_threads(1)
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from caterpillar_cache_02.bpd_bae_separate import (
    BoundaryBAE,
    apply_sequential_threshold_policy,
    binary_entropy_from_margin,
    calibrate_conformal_threshold,
    calibrate_threshold_for_budget,
    fit_reliability_clf,
    holm_bonferroni,
    make_fixed_sketch,
    paired_root_contrast,
    train_boundary_bae,
)
from caterpillar_cache_02.cohorts import (
    FAMILIES,
    FALSE_CONVERGENCE_FAMILIES,
    generate_cf5_fresh_02,
    render_qwen_chat_prompt,
)
from caterpillar_cache_02.fused_static_gate import FusedStaticLinearGate, FusedStaticMLPGate
from caterpillar_cache_02.qwen_fused_runner import (
    BOUNDARY_GROSS_SAVED,
    BOUNDARY_VISITS,
    CODA_VISITS,
    EXPECTED_QWEN_SHAS,
    Q2_PHYSICAL_ORDER,
    STAGE_START_BEFORE_K,
    TAIL_VISITS_BY_K,
    QwenFusedCaterpillarRunner,
)

CKPT_ROOT = Path(r"D:\deli_overlay_02_ckpts")
QWEN_TOK = Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b"
CACHE_DIR = Path.home() / ".gemini/antigravity/scratch/caterpillar_cache_02_banks"
RECEIPTS_DIR = SCRIPT_DIR / "receipts"

CF5_SYS = "You are a precise rule-following auditor. Answer with exactly one word: ACTIVE or VOID."
PREV_SAME_STAGE_VISIT_FOR_K = (19, 11, 23, 15)


def _left_pad(id_lists: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(id_lists)
    mlen = max(len(x) for x in id_lists)
    ids = torch.full((bsz, mlen), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, mlen), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        n = len(seq)
        ids[i, mlen - n :] = torch.tensor(seq, dtype=torch.long)
        mask[i, mlen - n :] = 1
    return ids, mask


def _flatten_cf5_split(roots: list[dict[str, Any]], tok: Any) -> list[dict[str, Any]]:
    rows = []
    for r in roots:
        for pk in ("orig", "cf"):
            pl = r["plays"][pk]
            chat = render_qwen_chat_prompt(CF5_SYS, pl["prompt"])
            rows.append({
                "root_id": r["root_id"],
                "split": r["split"],
                "family": r["family"],
                "is_fc": bool(r["is_false_convergence_family"]),
                "play_kind": pk,
                "gt_label": int(pl["gt_label"]),
                "ids": tok.encode(chat, add_special_tokens=False),
            })
    return rows


@torch.no_grad()
def _run_qwen_coda_margin(
    runner: QwenFusedCaterpillarRunner,
    h: torch.Tensor,
    masks: dict[str, torch.Tensor | None],
    pos_emb: tuple[torch.Tensor, torch.Tensor],
    text_pos: torch.Tensor,
    w_diff: torch.Tensor,
) -> np.ndarray:
    tm = runner.backbone.model
    for v in CODA_VISITS:
        h = runner._run_visit(v, Q2_PHYSICAL_ORDER[v], h, masks, pos_emb, text_pos, cache=None)
    hf = tm.norm(h)[:, -1, :].float()
    return (hf @ w_diff).cpu().numpy().astype(np.float32)


@torch.no_grad()
def extract_cf5_splits(
    runner: QwenFusedCaterpillarRunner,
    ckpt_name: str,
    splits_dict: dict[str, list[dict[str, Any]]],
    tok: Any,
    split_names: tuple[str, ...],
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    act_id = tok.encode("ACTIVE", add_special_tokens=False)[0]
    void_id = tok.encode("VOID", add_special_tokens=False)[0]
    w_diff = (runner.lm_head_w[act_id].float() - runner.lm_head_w[void_id].float()).to(runner.device)
    H = runner.hidden_size
    K = len(BOUNDARY_VISITS)
    sketch_R = torch.from_numpy(make_fixed_sketch(H, 64, seed=2028011)).to(runner.device)

    for sp in split_names:
        npz_p = CACHE_DIR / f"cf5_{ckpt_name}_{sp}.npz"
        meta_p = CACHE_DIR / f"cf5_meta_{ckpt_name}_{sp}.json"
        if npz_p.is_file() and meta_p.is_file():
            print(f"  [Track 1 Extract] {ckpt_name}/{sp:7s}: CACHED on disk (skipping re-extract)", flush=True)
            continue
        items = _flatten_cf5_split(splits_dict[sp], tok)
        N = len(items)
        full_m = np.zeros(N, dtype=np.float32)
        skip_m = np.zeros((N, K), dtype=np.float32)
        reuse1_m = np.zeros((N, K), dtype=np.float32)
        lens_m = np.zeros((N, K), dtype=np.float32)
        h_last = np.zeros((N, K, H), dtype=np.float16)
        scalars_2d = np.zeros((N, K, 2), dtype=np.float32)  # [rel_norm, |lens_margin|]
        bpd_13d = np.zeros((N, K, 13), dtype=np.float32)     # online-causal BPD observables (for separate audit)
        bae_sk = np.zeros((N, K, 128), dtype=np.float32)

        tm = runner.backbone.model
        t0 = time.perf_counter()
        for s0 in range(0, N, 8):
            idxs = list(range(s0, min(N, s0 + 8)))
            ch = [items[i] for i in idxs]
            bi, bm = _left_pad([x["ids"] for x in ch], pad_id)
            inp, msk = bi.to(runner.device), bm.to(runner.device)
            h = tm.embed_tokens(inp)
            masks, pos_emb, text_pos = runner._build_masks_and_rope(h, msk, None, None)

            cached_d: dict[int, torch.Tensor] = {}
            saved_h: dict[int, torch.Tensor] = {}
            cum_path = torch.zeros(len(idxs), device=runner.device, dtype=torch.float32)
            h_p4 = None
            layer_cos: dict[int, torch.Tensor] = {}

            for v in range(36):
                phys = Q2_PHYSICAL_ORDER[v]
                h_in = h
                h = runner._run_visit(v, phys, h_in, masks, pos_emb, text_pos, cache=None)
                d = h - h_in
                if v == 3:
                    h_p4 = h[:, -1, :].float().clone()
                if v >= 4:
                    cum_path = cum_path + d[:, -1, :].float().norm(dim=-1)
                if 4 <= phys <= 15:
                    if phys in cached_d:
                        dl, pl = d[:, -1, :].float(), cached_d[phys][:, -1, :].float()
                        layer_cos[v] = (dl * pl).sum(dim=-1) / (dl.norm(dim=-1).clamp_min(1e-8) * pl.norm(dim=-1).clamp_min(1e-8))
                    cached_d[phys] = d
                if v in (11, 15, 19, 23, 27, 31):
                    saved_h[v] = h[:, -1, :].float().clone()

                if v in BOUNDARY_VISITS:
                    k = BOUNDARY_VISITS.index(v)
                    hk = h[:, -1, :].float()
                    d_st = hk - saved_h[STAGE_START_BEFORE_K[k]]
                    hkn = hk.norm(dim=-1).clamp_min(1e-8)
                    dsn = d_st.norm(dim=-1).clamp_min(1e-8)
                    rn = (dsn / hkn).cpu().numpy()
                    hpo = saved_h[PREV_SAME_STAGE_VISIT_FOR_K[k]]
                    lm_t = (tm.norm(h[:, -1, :]).float() @ w_diff)
                    lm = lm_t.cpu().numpy().astype(np.float32)
                    lens_m[idxs, k] = lm
                    h_last[idxs, k, :] = hk.cpu().numpy().astype(np.float16)
                    scalars_2d[idxs, k, 0] = rn
                    scalars_2d[idxs, k, 1] = np.abs(lm)
                    bae_sk[idxs, k, :64] = (hk @ sketch_R).cpu().numpy()
                    bae_sk[idxs, k, 64:] = (d_st @ sketch_R).cpu().numpy()

                    # Mean cross-occurrence cosine of the 4 layers in the just-finished stage (if repeated)
                    stage_vs = range(v - 3, v + 1)
                    c_vals = [layer_cos[vv] for vv in stage_vs if vv in layer_cos]
                    prev_cos = torch.stack(c_vals, dim=0).mean(dim=0).cpu().numpy() if c_vals else np.zeros(len(idxs), dtype=np.float32)

                    bpd_13d[idxs, k, :] = np.stack([
                        rn,
                        torch.log1p(dsn).cpu().numpy(),
                        (hkn / h_p4.norm(dim=-1).clamp_min(1e-8)).cpu().numpy(),
                        ((hk * d_st).sum(dim=-1) / (hkn * dsn)).cpu().numpy(),
                        (cum_path / (hk - h_p4).norm(dim=-1).clamp_min(1e-8)).cpu().numpy(),
                        ((hk - hpo).norm(dim=-1) / hkn).cpu().numpy(),
                        ((hk * hpo).sum(dim=-1) / (hkn * hpo.norm(dim=-1).clamp_min(1e-8))).cpu().numpy(),
                        prev_cos,
                        np.abs(lm),
                        binary_entropy_from_margin(lm),
                        (lm - lens_m[idxs, k - 1]) if k > 0 else np.zeros(len(idxs), dtype=np.float32),
                        ((lm >= 0) != (lens_m[idxs, k - 1] >= 0)).astype(np.float32) if k > 0 else np.zeros(len(idxs), dtype=np.float32),
                        np.sign(lm),
                    ], axis=-1).astype(np.float32)

                    # Exact counterfactual tails -> C8 coda
                    skip_m[idxs, k] = _run_qwen_coda_margin(runner, h, masks, pos_emb, text_pos, w_diff)
                    h_r1 = h.clone()
                    for tv in TAIL_VISITS_BY_K[k]:
                        h_r1 = h_r1 + cached_d[Q2_PHYSICAL_ORDER[tv]]
                    reuse1_m[idxs, k] = _run_qwen_coda_margin(runner, h_r1, masks, pos_emb, text_pos, w_diff)

            full_m[idxs] = _run_qwen_coda_margin(runner, h, masks, pos_emb, text_pos, w_diff)

        np.savez_compressed(
            CACHE_DIR / f"cf5_{ckpt_name}_{sp}.npz",
            full_margin=full_m, skip_margin=skip_m, reuse1_margin=reuse1_m,
            lens_margin=lens_m, h_last=h_last, scalars_2d=scalars_2d,
            bpd_13d=bpd_13d, bae_sketch=bae_sk,
        )
        meta_out = [{k: v for k, v in it.items() if k != "ids"} for it in items]
        (CACHE_DIR / f"cf5_meta_{ckpt_name}_{sp}.json").write_text(
            json.dumps(meta_out, indent=2) + "\n", encoding="utf-8", newline="\n",
        )
        acc = float(np.mean((full_m >= 0).astype(int) == np.array([it["gt_label"] for it in items])))
        print(f"  [Track 1 Extract] {ckpt_name}/{sp:7s} (N={N:3d}): full_44v_acc={acc:.4f} in {time.perf_counter()-t0:.1f}s", flush=True)


def _load_cf5(ckpt: str, sp: str) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    z = np.load(CACHE_DIR / f"cf5_{ckpt}_{sp}.npz")
    return {k: z[k] for k in z.files}, json.loads((CACHE_DIR / f"cf5_meta_{ckpt}_{sp}.json").read_text(encoding="utf-8"))


def _eval_cf5_policy(res: dict[str, Any], gt: np.ndarray, full_p: np.ndarray, meta: list[dict[str, Any]]) -> dict[str, Any]:
    preds = res["out_ok"]  # here out_ok holds predicted binary label (0/1)
    N = len(gt)
    fams = [m["family"] for m in meta]
    is_fc = np.array([m["is_fc"] for m in meta], dtype=bool)
    full_acc = float(np.mean(full_p == gt))
    gt_acc = float(np.mean(preds == gt))
    agr = float(np.mean(preds == full_p))
    fc_full = float(np.mean(full_p[is_fc] == gt[is_fc]))
    fc_acc = float(np.mean(preds[is_fc] == gt[is_fc]))
    wf_reg = min(
        float(np.mean([int(preds[i] == gt[i]) for i in range(N) if fams[i] == f]))
        - float(np.mean([int(full_p[i] == gt[i]) for i in range(N) if fams[i] == f]))
        for f in FAMILIES
    )
    roots = sorted({m["root_id"] for m in meta})
    r2i = {r: [i for i, m in enumerate(meta) if m["root_id"] == r] for r in roots}
    root_agr = [float(np.mean(preds[r2i[r]] == full_p[r2i[r]])) for r in roots]
    root_dis = float(np.mean([any(preds[idx] != full_p[idx] for idx in r2i[r]) for r in roots]))
    mean_sav = float(np.mean(res["saved"]))
    passes_a = (
        (gt_acc - full_acc) * 100.0 >= -1.5
        and agr >= 0.96
        and wf_reg * 100.0 >= -4.2
        and (fc_acc - fc_full) * 100.0 >= -2.5
    )
    return {
        "passes_gate_A": bool(passes_a),
        "mean_saved_visits": round(mean_sav, 3),
        "mean_visits_executed": round(44.0 - mean_sav, 3),
        "nominal_speedup": round(44.0 / (44.0 - mean_sav), 4),
        "gt_acc": round(gt_acc, 4),
        "gt_drop_pp": round((gt_acc - full_acc) * 100.0, 2),
        "exact_agreement": round(agr, 4),
        "root_disagreement_rate": round(root_dis, 4),
        "worst_fam_reg_pp": round(wf_reg * 100.0, 2),
        "fc_trap_acc": round(fc_acc, 4),
        "fc_trap_drop_pp": round((fc_acc - fc_full) * 100.0, 2),
        "_root_agr": root_agr,
    }


def _cal_gate_a_tau(scores_cal: np.ndarray, tail_p_cal: np.ndarray, full_p_cal: np.ndarray, gt_cal: np.ndarray, meta_cal: list[dict[str, Any]]) -> float:
    flat = np.unique(scores_cal.ravel())
    if len(flat) > 400:
        flat = np.unique(np.quantile(flat, np.linspace(0.0, 1.0, 300)))
    cands = np.concatenate([flat, [1e9]])
    K = scores_cal.shape[1]
    best_tau, best_sav = 1e9, -1.0
    for tau in cands:
        r = apply_sequential_threshold_policy(scores_cal, [float(tau)] * K, tail_p_cal, full_p_cal, BOUNDARY_GROSS_SAVED)
        st = _eval_cf5_policy(r, gt_cal, full_p_cal, meta_cal)
        if st["passes_gate_A"] and st["mean_saved_visits"] > best_sav:
            best_sav, best_tau = st["mean_saved_visits"], float(tau)
    return best_tau


def _matched_root_baselines(meta: list[dict[str, Any]], full_p: np.ndarray, tail_p: np.ndarray, target_saved: float, seed: int) -> tuple[list[float], list[float]]:
    roots = sorted({m["root_id"] for m in meta})
    r2i = {r: [i for i, m in enumerate(meta) if m["root_id"] == r] for r in roots}
    N = len(full_p)
    dp = {0: full_p}
    for k, sv in enumerate(BOUNDARY_GROSS_SAVED):
        dp[int(sv)] = tail_p[:, k]
    t = float(np.clip(target_saved, 0.0, 16.0))
    lo = int(4 * (int(t) // 4))
    hi = min(16, lo + 4)
    wh = (t - lo) / 4.0 if hi > lo else 0.0
    wl = 1.0 - wh
    fix_r = [wl * float(np.mean(dp[lo][r2i[r]] == full_p[r2i[r]])) + wh * float(np.mean(dp[hi][r2i[r]] == full_p[r2i[r]])) for r in roots]
    rng = np.random.default_rng(seed)
    rnd = np.zeros(len(roots), dtype=np.float64)
    for _ in range(200):
        pr = np.where(rng.random(N) < wh, dp[hi], dp[lo])
        for ri, r in enumerate(roots):
            rnd[ri] += float(np.mean(pr[r2i[r]] == full_p[r2i[r]]))
    rnd /= 200.0
    return fix_r, rnd.tolist()


def fit_and_freeze_all(ckpts: tuple[str, ...]) -> dict[str, Any]:
    frozen_manifest: dict[str, Any] = {
        "schema": "caterpillar_cache_02.track1_frozen_gates.v1",
        "frozen_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sealed_reads": 0,
        "checkpoints": {},
    }
    K = len(BOUNDARY_VISITS)

    for ckpt in ckpts:
        b_tr, m_tr = _load_cf5(ckpt, "train")
        b_ca, m_ca = _load_cf5(ckpt, "cal")
        gt_tr = np.array([m["gt_label"] for m in m_tr], dtype=int)
        gt_ca = np.array([m["gt_label"] for m in m_ca], dtype=int)
        fp_tr = (b_tr["full_margin"] >= 0).astype(int)
        fp_ca = (b_ca["full_margin"] >= 0).astype(int)
        r1_tr = (b_tr["reuse1_margin"] >= 0).astype(int)
        r1_ca = (b_ca["reuse1_margin"] >= 0).astype(int)
        sk_ca = (b_ca["skip_margin"] >= 0).astype(int)
        rids_tr = [m["root_id"] for m in m_tr]
        rids_ca = [m["root_id"] for m in m_ca]
        y_safe_tr = (r1_tr == fp_tr[:, None]).astype(int)

        # 1. PRIMARY SYSTEMS ARM: FusedStaticLinearGate & FusedStaticMLPGate (pure GPU, zero host sync!)
        lin_gate, lin_meta = FusedStaticLinearGate.fit_from_arrays(b_tr["h_last"], y_safe_tr, rids_tr, scalars_train_nks=b_tr["scalars_2d"])
        mlp_gate, mlp_meta = FusedStaticMLPGate.fit_from_arrays(b_tr["h_last"], y_safe_tr, scalars_train_nks=b_tr["scalars_2d"], hidden_dim=64, epochs=120, seed=42)

        sc_ca_sys = {
            "RESID_NORM_SKIP": -b_ca["scalars_2d"][:, :, 0],
            "RESID_NORM_REUSE": -b_ca["scalars_2d"][:, :, 0],
            "FUSED_STATIC_LINEAR": lin_gate.predict_probs_np(b_ca["h_last"], b_ca["scalars_2d"]),
            "FUSED_STATIC_MLP": mlp_gate.predict_probs_np(b_ca["h_last"], b_ca["scalars_2d"]),
        }

        # 2. SEPARATE SCIENTIFIC AUDIT ARM: BPD_13D+linear_probe (BPD_18D), BAE_TEMPORAL, CTRL_SHUFFLED_BAE
        # Fit train-only tuned lens probe for BPD_18D
        bpd_clfs = []
        sc_bpd_ca = np.zeros((len(m_ca), K), dtype=np.float32)
        for k in range(K):
            sc_k, clf_k, _ = fit_reliability_clf(b_tr["bpd_13d"][:, k, :], y_safe_tr[:, k], rids_tr)
            sc_bpd_ca[:, k] = clf_k.predict_proba(sc_k.transform(b_ca["bpd_13d"][:, k, :]))[:, 1]
            bpd_clfs.append({"k": k, "mean": sc_k.mean_, "scale": sc_k.scale_, "coef": clf_k.coef_[0], "intercept": float(clf_k.intercept_[0])})

        bae_m, bae_meta = train_boundary_bae(b_tr["bae_sketch"], shuffle_visits=False, epochs=80, batch_size=32, seed=42)
        shuf_m, shuf_meta = train_boundary_bae(b_tr["bae_sketch"], shuffle_visits=True, epochs=80, batch_size=32, seed=42)
        assert bae_meta["trainable_params"] == shuf_meta["trainable_params"]
        assert bae_meta["tokens_exposed"] == shuf_meta["tokens_exposed"]

        def _ebae(mod, bm, sk):
            mu = np.asarray(bm["norm_mean"], dtype=np.float32)[None, None, :]
            sd = np.asarray(bm["norm_std"], dtype=np.float32)[None, None, :]
            return mod.extract_boundary_features(torch.from_numpy(((sk - mu) / sd).astype(np.float32)))

        bae_tr, bae_ca = _ebae(bae_m, bae_meta, b_tr["bae_sketch"]), _ebae(bae_m, bae_meta, b_ca["bae_sketch"])
        sh_tr, sh_ca = _ebae(shuf_m, shuf_meta, b_tr["bae_sketch"]), _ebae(shuf_m, shuf_meta, b_ca["bae_sketch"])

        sep_clfs: dict[str, list[dict[str, Any]]] = {"BPD_BOUNDARY": bpd_clfs}
        sc_ca_sep: dict[str, np.ndarray] = {"BPD_BOUNDARY": sc_bpd_ca}
        for name, Xtr, Xca in [("BAE_TEMPORAL", bae_tr, bae_ca), ("CTRL_SHUFFLED_BAE", sh_tr, sh_ca)]:
            sc_c = np.zeros((len(m_ca), K), dtype=np.float32)
            clist = []
            for k in range(K):
                sc_k, clf_k, _ = fit_reliability_clf(Xtr[:, k, :], y_safe_tr[:, k], rids_tr)
                sc_c[:, k] = clf_k.predict_proba(sc_k.transform(Xca[:, k, :]))[:, 1]
                clist.append({"k": k, "mean": sc_k.mean_, "scale": sc_k.scale_, "coef": clf_k.coef_[0], "intercept": float(clf_k.intercept_[0])})
            sep_clfs[name] = clist
            sc_ca_sep[name] = sc_c

        # Calibrate ALL thresholds strictly on `cal`!
        all_sc_ca = {**sc_ca_sys, **sc_ca_sep}
        taus: dict[str, dict[str, float]] = {}
        for pname, sc_c in all_sc_ca.items():
            tp_ca = sk_ca if pname == "RESID_NORM_SKIP" else r1_ca
            ag_ca = (tp_ca == fp_ca[:, None]).astype(int)
            taus[pname] = {
                "gate_A_tau": _cal_gate_a_tau(sc_c, tp_ca, fp_ca, gt_ca, m_ca),
                "conformal_a02_tau": calibrate_conformal_threshold(sc_c, ag_ca, rids_ca, BOUNDARY_GROSS_SAVED, alpha=0.02, mode="empirical_play"),
                "conformal_cp05_tau": calibrate_conformal_threshold(sc_c, ag_ca, rids_ca, BOUNDARY_GROSS_SAVED, alpha=0.05, mode="clopper_pearson_root", delta=0.10),
                "budget_8v_tau": calibrate_threshold_for_budget(sc_c, BOUNDARY_GROSS_SAVED, 8.0),
                "budget_12v_tau": calibrate_threshold_for_budget(sc_c, BOUNDARY_GROSS_SAVED, 12.0),
            }

        torch.save({
            "lin_state_dict": lin_gate.state_dict(), "lin_meta": lin_meta,
            "mlp_state_dict": mlp_gate.state_dict(), "mlp_meta": mlp_meta,
            "bae_state_dict": bae_m.state_dict(), "bae_meta": bae_meta,
            "shuf_state_dict": shuf_m.state_dict(), "shuf_meta": shuf_meta,
            "sep_clfs": sep_clfs, "taus": taus,
        }, CACHE_DIR / f"track1_frozen_{ckpt}.pt")

        frozen_manifest["checkpoints"][ckpt] = {
            "systems_gates_meta": {"FUSED_STATIC_LINEAR": lin_meta, "FUSED_STATIC_MLP": mlp_meta},
            "separate_bae_exposure_audit": {
                "BAE_TEMPORAL": {k: v for k, v in bae_meta.items() if k not in ("norm_mean", "norm_std")},
                "CTRL_SHUFFLED_BAE": {k: v for k, v in shuf_meta.items() if k not in ("norm_mean", "norm_std")},
            },
            "taus": taus,
        }
        print(f"  [Track 1 Freeze] {ckpt} frozen cleanly (sealed_reads=0): lin_params={lin_meta['total_params']}, mlp_params={mlp_meta['total_params']}", flush=True)

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    (RECEIPTS_DIR / "track1_fused_gates_frozen.json").write_text(
        json.dumps(frozen_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
    )
    return frozen_manifest


def evaluate_sealed_confirm_and_live_cuda(
    ckpts: tuple[str, ...],
    cf5_confirm_roots: list[dict[str, Any]],
    tok: Any,
) -> None:
    K = len(BOUNDARY_VISITS)
    sys_receipt: dict[str, Any] = {
        "schema": "caterpillar_cache_02.track1_qwen_cf5_confirm.v1",
        "evaluated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checkpoints": {},
        "live_cuda_zero_sync_100m_n120": {},
    }
    sep_receipt: dict[str, Any] = {
        "schema": "caterpillar_cache_02.bpd_vs_bae_separate_qwen_cf5.v1",
        "evaluated_utc": sys_receipt["evaluated_utc"],
        "checkpoints": {},
    }

    for ckpt in ckpts:
        b_cf, m_cf = _load_cf5(ckpt, "confirm")
        fr = torch.load(CACHE_DIR / f"track1_frozen_{ckpt}.pt", weights_only=False)
        gt = np.array([m["gt_label"] for m in m_cf], dtype=int)
        fp = (b_cf["full_margin"] >= 0).astype(int)
        r1 = (b_cf["reuse1_margin"] >= 0).astype(int)
        sk = (b_cf["skip_margin"] >= 0).astype(int)

        lin_g = FusedStaticLinearGate(K, fr["lin_meta"]["in_dim"])
        lin_g.load_state_dict(fr["lin_state_dict"])
        mlp_g = FusedStaticMLPGate(K, fr["mlp_meta"]["in_dim"], hidden_dim=fr["mlp_meta"]["hidden_dim"])
        mlp_g.load_state_dict(fr["mlp_state_dict"])

        sc_sys = {
            "RESID_NORM_SKIP": -b_cf["scalars_2d"][:, :, 0],
            "RESID_NORM_REUSE": -b_cf["scalars_2d"][:, :, 0],
            "FUSED_STATIC_LINEAR": lin_g.predict_probs_np(b_cf["h_last"], b_cf["scalars_2d"]),
            "FUSED_STATIC_MLP": mlp_g.predict_probs_np(b_cf["h_last"], b_cf["scalars_2d"]),
        }

        # Separate BPD/BAE scoring
        def _score_clfs(X, clfs):
            out = np.zeros((X.shape[0], K), dtype=np.float32)
            for c in clfs:
                k = int(c["k"])
                xs = (X[:, k, :] - c["mean"]) / c["scale"]
                out[:, k] = 1.0 / (1.0 + np.exp(-np.clip(xs @ c["coef"] + c["intercept"], -30.0, 30.0)))
            return out

        def _ebae(sd_d, bm):
            m = BoundaryBAE(128, 64, 16)
            m.load_state_dict(sd_d)
            mu = np.asarray(bm["norm_mean"], dtype=np.float32)[None, None, :]
            sd = np.asarray(bm["norm_std"], dtype=np.float32)[None, None, :]
            return m.extract_boundary_features(torch.from_numpy(((b_cf["bae_sketch"] - mu) / sd).astype(np.float32)))

        sc_sep = {
            "BPD_BOUNDARY": _score_clfs(b_cf["bpd_13d"], fr["sep_clfs"]["BPD_BOUNDARY"]),
            "BAE_TEMPORAL": _score_clfs(_ebae(fr["bae_state_dict"], fr["bae_meta"]), fr["sep_clfs"]["BAE_TEMPORAL"]),
            "CTRL_SHUFFLED_BAE": _score_clfs(_ebae(fr["shuf_state_dict"], fr["shuf_meta"]), fr["sep_clfs"]["CTRL_SHUFFLED_BAE"]),
        }

        taus = fr["taus"]
        sys_pol_out: dict[str, dict[str, Any]] = {}
        sep_pol_out: dict[str, dict[str, Any]] = {}
        root_agrs: dict[str, dict[str, list[float]]] = {}

        for reg, tkey in [
            ("gate_A", "gate_A_tau"),
            ("conformal_a02", "conformal_a02_tau"),
            ("conformal_cp05", "conformal_cp05_tau"),
            ("budget_8v", "budget_8v_tau"),
            ("budget_12v", "budget_12v_tau"),
        ]:
            root_agrs[reg] = {}
            for group_out, sc_map in [(sys_pol_out, sc_sys), (sep_pol_out, sc_sep)]:
                for pn, sc_arr in sc_map.items():
                    tp = sk if pn == "RESID_NORM_SKIP" else r1
                    res = apply_sequential_threshold_policy(sc_arr, [float(taus[pn][tkey])] * K, tp, fp, BOUNDARY_GROSS_SAVED)
                    st = _eval_cf5_policy(res, gt, fp, m_cf)
                    root_agrs[reg][pn] = st.pop("_root_agr")
                    group_out.setdefault(pn, {})[reg] = st

        # Paired root contrasts (systems arm + separate BPD/BAE arm!)
        sys_contrasts: dict[str, Any] = {}
        sep_contrasts: dict[str, Any] = {}
        for reg in ("budget_8v", "budget_12v"):
            sav_lin = sys_pol_out["FUSED_STATIC_LINEAR"][reg]["mean_saved_visits"]
            fix_sk_r, _ = _matched_root_baselines(m_cf, fp, sk, sav_lin, seed=2028101)
            fix_r1_r, rnd_r1_r = _matched_root_baselines(m_cf, fp, r1, sav_lin, seed=2028102)

            sc_pairs = [
                ("FUSED_LINEAR__minus__FIXED_SKIP", root_agrs[reg]["FUSED_STATIC_LINEAR"], fix_sk_r),
                ("FUSED_LINEAR__minus__RESID_NORM_SKIP", root_agrs[reg]["FUSED_STATIC_LINEAR"], root_agrs[reg]["RESID_NORM_SKIP"]),
                ("FUSED_LINEAR__minus__RESID_NORM_REUSE", root_agrs[reg]["FUSED_STATIC_LINEAR"], root_agrs[reg]["RESID_NORM_REUSE"]),
                ("FUSED_LINEAR__minus__RANDOM_REUSE", root_agrs[reg]["FUSED_STATIC_LINEAR"], rnd_r1_r),
                ("FUSED_MLP__minus__FIXED_SKIP", root_agrs[reg]["FUSED_STATIC_MLP"], fix_sk_r),
                ("FUSED_MLP__minus__RESID_NORM_REUSE", root_agrs[reg]["FUSED_STATIC_MLP"], root_agrs[reg]["RESID_NORM_REUSE"]),
                ("FUSED_MLP__minus__FUSED_LINEAR", root_agrs[reg]["FUSED_STATIC_MLP"], root_agrs[reg]["FUSED_STATIC_LINEAR"]),
            ]
            res_map = {nm: paired_root_contrast(a, b) for nm, a, b in sc_pairs}
            p_adj = holm_bonferroni([res_map[nm]["wilcoxon_p"] for nm, _, _ in sc_pairs])
            for (nm, _, _), hp in zip(sc_pairs, p_adj):
                res_map[nm]["holm_p"] = hp
            sys_contrasts[reg] = res_map

            sep_pairs = [
                ("BAE_TEMPORAL__minus__CTRL_SHUFFLED_BAE", root_agrs[reg]["BAE_TEMPORAL"], root_agrs[reg]["CTRL_SHUFFLED_BAE"]),
                ("FUSED_LINEAR__minus__BPD_BOUNDARY", root_agrs[reg]["FUSED_STATIC_LINEAR"], root_agrs[reg]["BPD_BOUNDARY"]),
                ("FUSED_LINEAR__minus__BAE_TEMPORAL", root_agrs[reg]["FUSED_STATIC_LINEAR"], root_agrs[reg]["BAE_TEMPORAL"]),
                ("FUSED_MLP__minus__BAE_TEMPORAL", root_agrs[reg]["FUSED_STATIC_MLP"], root_agrs[reg]["BAE_TEMPORAL"]),
                ("BPD_BOUNDARY__minus__BAE_TEMPORAL", root_agrs[reg]["BPD_BOUNDARY"], root_agrs[reg]["BAE_TEMPORAL"]),
            ]
            s_map = {nm: paired_root_contrast(a, b) for nm, a, b in sep_pairs}
            sp_adj = holm_bonferroni([s_map[nm]["wilcoxon_p"] for nm, _, _ in sep_pairs])
            for (nm, _, _), hp in zip(sep_pairs, sp_adj):
                s_map[nm]["holm_p"] = hp
            sep_contrasts[reg] = s_map

        full_acc = round(float(np.mean(fp == gt)), 4)
        sys_receipt["checkpoints"][ckpt] = {
            "n_roots": 120, "n_plays": 240, "full_44v_gt_acc": full_acc,
            "systems_policies": sys_pol_out,
            "paired_root_contrasts": sys_contrasts,
        }
        sep_receipt["checkpoints"][ckpt] = {
            "n_roots": 120, "n_plays": 240, "full_44v_gt_acc": full_acc,
            "separate_bpd_bae_policies": sep_pol_out,
            "reference_fused_static_policies": {
                "FUSED_STATIC_LINEAR": sys_pol_out["FUSED_STATIC_LINEAR"],
                "FUSED_STATIC_MLP": sys_pol_out["FUSED_STATIC_MLP"],
            },
            "separate_paired_root_contrasts": sep_contrasts,
        }
        print(f"\n  === [Track 1 Sealed Confirm] {ckpt} (FULL={full_acc*100:.2f}%) ===", flush=True)
        for pn in ("RESID_NORM_SKIP", "RESID_NORM_REUSE", "FUSED_STATIC_LINEAR", "FUSED_STATIC_MLP"):
            ga, b8, b12 = sys_pol_out[pn]["gate_A"], sys_pol_out[pn]["budget_8v"], sys_pol_out[pn]["budget_12v"]
            print(
                f"    {pn:20s} | GateA(pass={str(ga['passes_gate_A']):5s}, {ga['mean_saved_visits']:5.2f}v, agr={ga['exact_agreement']*100:5.1f}%) "
                f"| 8v({b8['mean_saved_visits']:4.1f}v, agr={b8['exact_agreement']*100:5.1f}%) "
                f"| 12v({b12['mean_saved_visits']:4.1f}v, agr={b12['exact_agreement']*100:5.1f}%)",
                flush=True,
            )

    # GENUINE LIVE ZERO-SYNC CUDA WALL-CLOCK BENCHMARK ON `100M_Q2_ord` (`N=120` plays, `bs=1`)!
    print("\n=== [Track 1 Live Zero-Sync CUDA Benchmark] `100M_Q2_ord` (N=120 confirm plays, bs=1) ===", flush=True)
    runner = QwenFusedCaterpillarRunner(CKPT_ROOT / "100M_Q2_ord", device="cuda", expected_sha256=EXPECTED_QWEN_SHAS["100M_Q2_ord"])
    fr100 = torch.load(CACHE_DIR / "track1_frozen_100M_Q2_ord.pt", weights_only=False)
    taus100 = fr100["taus"]
    act_id = tok.encode("ACTIVE", add_special_tokens=False)[0]
    void_id = tok.encode("VOID", add_special_tokens=False)[0]
    cands_t = torch.tensor([act_id, void_id], dtype=torch.long)

    # Stratified 120 confirm plays (12 roots per family = 24 plays/family)
    all_cf_items = _flatten_cf5_split(cf5_confirm_roots, tok)
    bench_items = []
    for fam in FAMILIES:
        bench_items.extend([x for x in all_cf_items if x["family"] == fam][:24])

    lin_gpu = FusedStaticLinearGate(K, fr100["lin_meta"]["in_dim"]).to("cuda").eval()
    lin_gpu.load_state_dict(fr100["lin_state_dict"])
    mlp_gpu = FusedStaticMLPGate(K, fr100["mlp_meta"]["in_dim"], hidden_dim=fr100["mlp_meta"]["hidden_dim"]).to("cuda").eval()
    mlp_gpu.load_state_dict(fr100["mlp_state_dict"])

    live_arms = [
        ("FULL_EXACT_44v", "FULL", None, 0, None, None),
        ("FIXED_SKIP_12v", "FIXED_SKIP", None, 1, None, None),
        ("FIXED_REUSE_12v", "FIXED_REUSE", None, 1, None, None),
        ("RESID_NORM_REUSE_12v", "RESID_NORM_REUSE", None, 1, float(taus100["RESID_NORM_REUSE"]["budget_12v_tau"]), None),
        ("FUSED_LINEAR_GateA", "FUSED_STATIC_REUSE", lin_gpu, 0, None, float(taus100["FUSED_STATIC_LINEAR"]["gate_A_tau"])),
        ("FUSED_LINEAR_8v", "FUSED_STATIC_REUSE", lin_gpu, 0, None, float(taus100["FUSED_STATIC_LINEAR"]["budget_8v_tau"])),
        ("FUSED_LINEAR_12v", "FUSED_STATIC_REUSE", lin_gpu, 0, None, float(taus100["FUSED_STATIC_LINEAR"]["budget_12v_tau"])),
        ("FUSED_MLP_GateA", "FUSED_STATIC_REUSE", mlp_gpu, 0, None, float(taus100["FUSED_STATIC_MLP"]["gate_A_tau"])),
        ("FUSED_MLP_8v", "FUSED_STATIC_REUSE", mlp_gpu, 0, None, float(taus100["FUSED_STATIC_MLP"]["budget_8v_tau"])),
        ("FUSED_MLP_12v", "FUSED_STATIC_REUSE", mlp_gpu, 0, None, float(taus100["FUSED_STATIC_MLP"]["budget_12v_tau"])),
    ]

    full_ms = None
    full_preds_live: list[int] = []
    live_out: dict[str, Any] = {}
    for tag, mode, gate_m, fk, rn_tau, prob_tau in live_arms:
        if gate_m is not None and prob_tau is not None:
            gate_m.set_prob_thresholds([prob_tau] * K)
        # Warmup 3 plays
        for w in bench_items[:3]:
            _ = runner.forward_live_fused_static(
                torch.tensor([w["ids"]], dtype=torch.long), mode=mode, gate=gate_m, cand_ids=cands_t, fixed_k=fk, resid_norm_tau=rn_tau,
            )
        torch.cuda.synchronize()

        ms_list, vis_list, preds = [], [], []
        for it in bench_items:
            inp_t = torch.tensor([it["ids"]], dtype=torch.long)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            r = runner.forward_live_fused_static(
                inp_t, mode=mode, gate=gate_m, cand_ids=cands_t, fixed_k=fk, resid_norm_tau=rn_tau,
            )
            e1.record()
            torch.cuda.synchronize()
            ms_list.append(float(e0.elapsed_time(e1)))
            vis_list.append(int(r["visits_executed"]))
            preds.append(1 if r["margin"] >= 0.0 else 0)

        if tag == "FULL_EXACT_44v":
            full_ms = float(np.mean(ms_list))
            full_preds_live = preds
        m_ms = float(np.mean(ms_list))
        m_vis = float(np.mean(vis_list))
        gt_arr = np.array([x["gt_label"] for x in bench_items], dtype=int)
        p_arr = np.array(preds, dtype=int)
        fp_arr = np.array(full_preds_live, dtype=int)
        rec = {
            "n_plays": len(bench_items),
            "mean_visits_executed": round(m_vis, 2),
            "mean_visits_saved": round(44.0 - m_vis, 2),
            "nominal_speedup": round(44.0 / m_vis, 4),
            "mean_cuda_ms": round(m_ms, 2),
            "real_cuda_wallclock_speedup": round(full_ms / m_ms, 4),
            "latency_reduction_pct": round((1.0 - m_ms / full_ms) * 100.0, 2),
            "gt_acc": round(float(np.mean(p_arr == gt_arr)), 4),
            "exact_agreement": round(float(np.mean(p_arr == fp_arr)), 4),
        }
        live_out[tag] = rec
        print(
            f"  LIVE CUDA {tag:22s} | vis={m_vis:5.2f}/44 ({rec['nominal_speedup']:.3f}x nom) | "
            f"{m_ms:6.2f}ms -> {rec['real_cuda_wallclock_speedup']:.3f}x REAL (-{rec['latency_reduction_pct']:4.1f}%) | "
            f"gt={rec['gt_acc']*100:5.1f}% agr={rec['exact_agreement']*100:5.1f}%",
            flush=True,
        )

    runner.close()
    del runner
    gc.collect()
    torch.cuda.empty_cache()

    sys_receipt["live_cuda_zero_sync_100m_n120"] = live_out
    (RECEIPTS_DIR / "track1_qwen_cf5_confirm.json").write_text(
        json.dumps(sys_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
    )
    (RECEIPTS_DIR / "bpd_vs_bae_separate_qwen_cf5.json").write_text(
        json.dumps(sep_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n",
    )


def main() -> None:
    t0 = time.perf_counter()
    cf5 = generate_cf5_fresh_02()
    tok = AutoTokenizer.from_pretrained(str(QWEN_TOK), local_files_only=True)
    ckpts = ("100M_Q2_ord", "30M_Q2_ord")

    # 1. Extract train/cal/dev ONLY (zero confirm touch!)
    for ckpt in ckpts:
        if all((CACHE_DIR / f"cf5_{ckpt}_{sp}.npz").is_file() and (CACHE_DIR / f"cf5_meta_{ckpt}_{sp}.json").is_file() for sp in ("train", "cal", "dev")):
            print(f"  [Track 1] {ckpt} train/cal/dev already cached on disk -> skipping model load", flush=True)
            continue
        runner = QwenFusedCaterpillarRunner(CKPT_ROOT / ckpt, device="cuda", expected_sha256=EXPECTED_QWEN_SHAS[ckpt])
        extract_cf5_splits(runner, ckpt, cf5["splits"], tok, ("train", "cal", "dev"))
        runner.close()
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    # 2. Fit & Freeze strictly on train + cal (`sealed_reads = 0`)
    fit_and_freeze_all(ckpts)

    # 3. Extract sealed `confirm` AFTER freeze!
    for ckpt in ckpts:
        if (CACHE_DIR / f"cf5_{ckpt}_confirm.npz").is_file() and (CACHE_DIR / f"cf5_meta_{ckpt}_confirm.json").is_file():
            print(f"  [Track 1] {ckpt} confirm already cached on disk -> skipping model load", flush=True)
            continue
        runner = QwenFusedCaterpillarRunner(CKPT_ROOT / ckpt, device="cuda", expected_sha256=EXPECTED_QWEN_SHAS[ckpt])
        extract_cf5_splits(runner, ckpt, cf5["splits"], tok, ("confirm",))
        runner.close()
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Evaluate sealed `confirm` ONCE + genuine live zero-sync CUDA wall-clock!
    evaluate_sealed_confirm_and_live_cuda(ckpts, cf5["splits"]["confirm"], tok)
    print(f"\n=== Track 1 CF5-Fresh-02 Fused Static Gate DONE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
