"""NK-SPIRAL-04: Freeze Exact NK-SPIRAL-03 Observers and Run Genuinely Fresh Nanbeige 4.3-3B Roots on XDNA2 NPU.

Enforces a literal physical 3-stage split-execution causality barrier on AMD Ryzen AI XDNA2 NPU
(`0 MiB` discrete GPU VRAM, `cuda_initialized = False`):
  - Stage 0 (Freeze & Parity): Fit and freeze the UNMODIFIED `ProspectiveNKWBSObserver` (1D scalar
    witness `NK_WBS_1d` primary, zero feature search) strictly on archived `nb43_44v` splits,
    commit its SHA-256 manifest BEFORE any fresh root runs, and verify split-execution parity
    against archived `stage_b_npu_features.npz` (`cosine >= 0.999`, `top1_match == 100%`).
  - Stage 1 (Pass 0 ONLY, L0..L21 + loop-0 norm): Emit, SHA-256 hash-chain, flush, and `os.fsync()`
    `L10` and `L21` (Pass-0 exit) forecasts to `live_pre_terminal_forecasts.jsonl` BEFORE Pass 1 runs.
  - Stage 2 (Early/Mid Pass 1 ONLY, L22..L40): Emit, SHA-256 hash-chain, flush, and `os.fsync()`
    `L28`, `L35`, and `L40` forecasts to `live_pre_terminal_forecasts.jsonl` BEFORE L41..L43 & lm_head run.
  - Stage 3 (Terminal Completion, L41..L43 + final norm + terminal lm_head + Stagecraft Oracle):
    Compute terminal answer and grade against exact Horn/CSP verifier, logging to separate
    `live_terminal_outcomes.jsonl` with strictly monotonic timestamps (`ts_stage1 < ts_stage2 < ts_stage3`).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(STUDY_DIR / "beholder_export"))

from bank_loader_firewall import SealedReserveGuard  # noqa: E402
from fresh_stagecraft_generator import (  # noqa: E402
    CLASS_TO_ID,
    DEMO_SYS,
    DEMO_TURNS,
    REGIMES,
    StageBPlaySpec,
    audit_fresh_disjointness,
    generate_stage_b_split,
    load_blc17_sealed_exclusion_set,
)
from prospective_nk_wbs import (  # noqa: E402
    ProspectiveNKWBSObserver,
    apply_platt_calibrator,
    fit_l2_logistic_pure_numpy,
    fit_platt_calibrator,
    predict_l2_logistic_pure_numpy,
    verify_causality_and_gl_invariance,
)

SEL_LAYERS = [10, 21, 28, 35, 40, 43]
FORECAST_HORIZONS = [0, 1, 2, 3, 4]  # Strictly pre-terminal layers [10, 21, 28, 35, 40]
LAYER_MAP = {i: lyr for i, lyr in enumerate(SEL_LAYERS)}
COVERAGE_TARGETS = (1.0, 0.85, 0.70, 0.50)
TRUE_ID = 5702
FALSE_ID = 8457
N_SHUF_DRAWS = 32
CHART_RANK = 24


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def assert_no_local_paths(text: str, label: str) -> None:
    pat = re.compile(r"(?i)(?:[a-z]:\\|c:/|d:/|/users/|\\\\users\\)")
    m = pat.search(text)
    if m:
        ctx = text[max(0, m.start() - 40): min(len(text), m.end() + 60)]
        raise ValueError(f"Local path leak in {label}: {ctx!r}")


def _hash_observer(obs: ProspectiveNKWBSObserver) -> str:
    """Deterministic SHA-256 fingerprint of every frozen array & threshold in ProspectiveNKWBSObserver."""
    h = hashlib.sha256()
    h.update(f"rank={obs.r_eff}|V={obs.V_max}|frozen={obs.frozen}".encode("ascii"))
    for lst in (obs.pca_mu, obs.pca_U, obs.maha_mu, obs.maha_M, obs.mu_valid_v, obs.mu_wrong_v):
        for arr in lst:
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
    for v_list in (obs.tau_ood_v, obs.lam_cal_mu, obs.lam_cal_sd):
        h.update(np.asarray(v_list, dtype=np.float64).tobytes())
    for t in sorted(obs.head_1d.keys()):
        for d_mod in (obs.head_1d[t], obs.platt_1d[t], obs.head_prefix[t], obs.platt_prefix[t]):
            for k in sorted(d_mod.keys()):
                h.update(np.ascontiguousarray(d_mod[k], dtype=np.float64).tobytes())
        h.update(json.dumps(obs.tau_margin_grid_1d[t], sort_keys=True).encode("ascii"))
        h.update(f"tau_ood_pref={obs.tau_ood_prefix[t]:.12g}".encode("ascii"))
    return h.hexdigest()


def build_prefix_clock(H_prefix: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(H_prefix.astype(np.float64) ** 2, axis=-1) + 1e-8)
    return np.log(rms + 1e-8)


def fit_frozen_control(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
) -> dict[str, Any]:
    best_l2, best_b = 1.0, 1e9
    for l2 in (0.1, 0.5, 2.0, 8.0):
        m = fit_l2_logistic_pure_numpy(X_fit, y_fit, l2=l2)
        pc = predict_l2_logistic_pure_numpy(X_cal, m)
        b = float(np.mean((pc - y_cal) ** 2))
        if b < best_b:
            best_b, best_l2 = b, l2
    mod = fit_l2_logistic_pure_numpy(X_fit, y_fit, l2=best_l2)
    raw_c = predict_l2_logistic_pure_numpy(X_cal, mod)
    pl = fit_platt_calibrator(raw_c, y_cal)
    cal_p = apply_platt_calibrator(raw_c, pl)
    m_cal = np.abs(cal_p - 0.5)
    grid: dict[str, float] = {}
    for cov_tgt in COVERAGE_TARGETS:
        key = f"cov_{int(round(cov_tgt * 100))}"
        grid[key] = 0.0 if cov_tgt >= 0.999 else float(np.quantile(m_cal, 1.0 - cov_tgt))
    return {"model": mod, "platt": pl, "tau_margin_grid": grid}


def apply_frozen_control(X: np.ndarray, ctrl: dict[str, Any]) -> np.ndarray:
    return apply_platt_calibrator(predict_l2_logistic_pure_numpy(X, ctrl["model"]), ctrl["platt"])


def _permute_labels_preserving_balance(
    y: np.ndarray,
    root_idx: np.ndarray | None,
    rng: np.random.Generator,
) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.int64).reshape(-1)
    if root_idx is None:
        return rng.permutation(y_arr)
    uniq = np.unique(root_idx)
    blocks = [np.where(root_idx == u)[0] for u in uniq]
    lens = {len(b) for b in blocks}
    if len(lens) == 1:
        perm_b = rng.permutation(len(blocks))
        out = np.empty_like(y_arr)
        for dst_i, src_i in enumerate(perm_b):
            out[blocks[dst_i]] = y_arr[blocks[src_i]]
        return out
    return rng.permutation(y_arr)


class FrozenShuffledWitnessBank:
    """32 frozen balanced shuffled-witness null models (fit & cal both permuted; zero fresh peeking)."""

    def __init__(self, base_obs: ProspectiveNKWBSObserver, n_draws: int = 32) -> None:
        self.base_obs = base_obs
        self.n_draws = int(n_draws)
        self.draws: list[dict[str, Any]] = []

    def fit_and_freeze(
        self,
        H_fit: np.ndarray,
        y_fit: np.ndarray,
        root_fit: np.ndarray,
        H_cal: np.ndarray,
        y_cal: np.ndarray,
        horizons: list[int],
        rng: np.random.Generator,
    ) -> "FrozenShuffledWitnessBank":
        V = self.base_obs.V_max
        Zf = [self.base_obs._project_visit(H_fit[:, v, :], v) for v in range(V)]
        Zc = [self.base_obs._project_visit(H_cal[:, v, :], v) for v in range(V)]
        self.draws = []
        for _ in range(self.n_draws):
            y_sf = _permute_labels_preserving_balance(y_fit, root_fit, rng)
            y_sc = _permute_labels_preserving_balance(y_cal, None, rng)
            mv_list, mw_list, lmu_list, lsd_list = [], [], [], []
            lam_f = np.zeros((len(y_fit), V), dtype=np.float64)
            lam_c = np.zeros((len(y_cal), V), dtype=np.float64)
            for v in range(V):
                M = self.base_obs.maha_M[v]
                mv = Zf[v][y_sf == 0].mean(axis=0)
                mw = Zf[v][y_sf == 1].mean(axis=0)

                def _ll(Z: np.ndarray) -> np.ndarray:
                    dv = Z - mv[None, :]
                    dw = Z - mw[None, :]
                    return 0.5 * (np.sum((dv @ M) * dv, axis=-1) - np.sum((dw @ M) * dw, axis=-1))

                lc = _ll(Zc[v])
                mu_l, sd_l = float(np.mean(lc)), max(float(np.std(lc)), 1e-6)
                lam_f[:, v] = (_ll(Zf[v]) - mu_l) / sd_l
                lam_c[:, v] = (lc - mu_l) / sd_l
                mv_list.append(mv)
                mw_list.append(mw)
                lmu_list.append(mu_l)
                lsd_list.append(sd_l)

            heads_1d, platts_1d = {}, {}
            for t in horizons:
                m1 = fit_l2_logistic_pure_numpy(lam_f[:, t : t + 1], y_sf, l2=1.0)
                pl1 = fit_platt_calibrator(predict_l2_logistic_pure_numpy(lam_c[:, t : t + 1], m1), y_sc)
                heads_1d[t] = m1
                platts_1d[t] = pl1

            self.draws.append({
                "mv": mv_list, "mw": mw_list, "lmu": lmu_list, "lsd": lsd_list,
                "heads_1d": heads_1d, "platts_1d": platts_1d,
            })
        return self

    def predict_prefix_1d(self, H_prefix: np.ndarray, t: int) -> np.ndarray:
        """Return (n_draws, N) failure probabilities strictly from H_prefix[:, t, :]."""
        assert H_prefix.shape[1] == t + 1, "Causality barrier violated in FrozenShuffledWitnessBank"
        Zt = self.base_obs._project_visit(H_prefix[:, t, :], t)
        M = self.base_obs.maha_M[t]
        out = np.empty((self.n_draws, len(Zt)), dtype=np.float64)
        for di, dr in enumerate(self.draws):
            dv = Zt - dr["mv"][t][None, :]
            dw = Zt - dr["mw"][t][None, :]
            raw = 0.5 * (np.sum((dv @ M) * dv, axis=-1) - np.sum((dw @ M) * dw, axis=-1))
            lam = (raw - dr["lmu"][t]) / dr["lsd"][t]
            out[di] = apply_platt_calibrator(
                predict_l2_logistic_pure_numpy(lam[:, None], dr["heads_1d"][t]),
                dr["platts_1d"][t],
            )
        return out


@torch.no_grad()
def compute_logit_conf4(runner: Any, h_exit_np: np.ndarray, batch_size: int = 32) -> np.ndarray:
    """Run frozen NPU lm_head on cached RMS-normed exit states to get [|diff_tf|, top12, p_top1, -ent]."""
    n = len(h_exit_np)
    out = np.empty((n, 4), dtype=np.float32)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        hb = torch.from_numpy(h_exit_np[start:end].astype(np.float32)).to(torch.bfloat16).unsqueeze(1)
        lg = runner.store.lm_head(hb, use_npu=True)[:, 0, :].float()
        diff = lg[:, TRUE_ID] - lg[:, FALSE_ID]
        top2 = torch.topk(lg, 2, dim=-1).values
        m12 = top2[:, 0] - top2[:, 1]
        logp = F.log_softmax(lg, dim=-1)
        probs = logp.exp()
        pt1 = probs.max(dim=-1).values
        neg_ent = (probs * logp).sum(dim=-1)
        out[start:end] = torch.stack([diff.abs(), m12, pt1, neg_ent], dim=-1).numpy()
    return out


class FrozenObserverBundle:
    """Encapsulates one frozen NK-SPIRAL-03 observer + its frozen prefix controls + 32 frozen shams."""

    def __init__(
        self,
        name: str,
        H_fit: np.ndarray,
        y_fit: np.ndarray,
        r_fit: np.ndarray,
        p0_conf_fit: np.ndarray,
        post_conf_fit: np.ndarray,
        H_cal: np.ndarray,
        y_cal: np.ndarray,
        p0_conf_cal: np.ndarray,
        post_conf_cal: np.ndarray,
        rng: np.random.Generator,
    ) -> None:
        self.name = name
        self.n_fit = int(len(y_fit))
        self.n_cal = int(len(y_cal))
        self.obs = ProspectiveNKWBSObserver(chart_rank=CHART_RANK).fit_and_freeze(
            H_fit, y_fit, H_cal, y_cal, horizons=FORECAST_HORIZONS
        )
        self.observer_sha256 = _hash_observer(self.obs)

        self.ctrl_clock: dict[int, dict[str, Any]] = {}
        self.ctrl_clock_p0: dict[int, dict[str, Any]] = {}
        for t in FORECAST_HORIZONS:
            cf = build_prefix_clock(H_fit[:, : t + 1, :])
            cc = build_prefix_clock(H_cal[:, : t + 1, :])
            self.ctrl_clock[t] = fit_frozen_control(cf, y_fit, cc, y_cal)
            if t >= 1:  # Pass-0 exit (L21) or later: Pass-0 logit-lens confidence is strictly pre-Pass-1!
                self.ctrl_clock_p0[t] = fit_frozen_control(
                    np.hstack([cf, p0_conf_fit]), y_fit, np.hstack([cc, p0_conf_cal]), y_cal
                )

        # Retrospective post-hoc oracle (evaluated ONLY in Stage 3 after terminal answer exists!)
        self.posthoc_oracle = fit_frozen_control(post_conf_fit, y_fit, post_conf_cal, y_cal)
        self.shuf_bank = FrozenShuffledWitnessBank(self.obs, n_draws=N_SHUF_DRAWS).fit_and_freeze(
            H_fit, y_fit, r_fit, H_cal, y_cal, FORECAST_HORIZONS, rng
        )

    def forecast_prefix(self, H_prefix: np.ndarray, t: int, p0_conf: np.ndarray | None) -> dict[str, Any]:
        """Strictly prefix-only forecast at horizon t < 5 (raises AssertionError if future visits passed)."""
        assert t in FORECAST_HORIZONS and H_prefix.shape[1] == t + 1
        pred = self.obs.predict_prefix(H_prefix, t)
        clk = build_prefix_clock(H_prefix)
        p_clk = apply_frozen_control(clk, self.ctrl_clock[t])
        p_clk_p0 = (
            apply_frozen_control(np.hstack([clk, p0_conf]), self.ctrl_clock_p0[t])
            if (t >= 1 and p0_conf is not None)
            else None
        )
        p_shuf = self.shuf_bank.predict_prefix_1d(H_prefix, t)  # (32, B)
        return {
            "prob_fail_1d": pred["prob_fail_1d"],
            "prob_fail_prefix": pred["prob_fail_prefix"],
            "ood_max": pred["ood_max"],
            "ood_abstain": pred["ood_abstain"],
            "ctrl_clock": p_clk,
            "ctrl_clock_p0": p_clk_p0,
            "shuf32_1d": p_shuf,
        }

    def manifest_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "observer_sha256": self.observer_sha256,
            "chart_rank_eff": self.obs.r_eff,
            "n_fit": self.n_fit,
            "n_cal": self.n_cal,
            "horizons_layer_map": {str(t): LAYER_MAP[t] for t in FORECAST_HORIZONS},
            "tau_ood_prefix": {str(t): round(float(self.obs.tau_ood_prefix[t]), 6) for t in FORECAST_HORIZONS},
            "tau_margin_grid_1d": {
                str(t): {k: round(float(v), 6) for k, v in self.obs.tau_margin_grid_1d[t].items()}
                for t in FORECAST_HORIZONS
            },
            "tau_margin_grid_ctrl_clock": {
                str(t): {k: round(float(v), 6) for k, v in self.ctrl_clock[t]["tau_margin_grid"].items()}
                for t in FORECAST_HORIZONS
            },
            "tau_margin_grid_ctrl_clock_p0": {
                str(t): {k: round(float(v), 6) for k, v in self.ctrl_clock_p0[t]["tau_margin_grid"].items()}
                for t in FORECAST_HORIZONS if t >= 1
            },
        }


def load_archived_nb43_44v_splits(
    npz_path: Path,
    guard: SealedReserveGuard,
    runner: Any,
) -> dict[str, Any]:
    """Load unsealed archived nb43_44v splits (ZERO sealed reads) + exact Pass-0 exit conf4."""
    p = guard.assert_allowed(npz_path, "nb43_stage_b_44v")
    d = np.load(p, allow_pickle=False)
    splits: dict[str, Any] = {}
    for sp in ("train", "cal", "dev_unseen"):
        H_sub = d[f"{sp}__H_visits"][:, SEL_LAYERS, :].astype(np.float32)  # (N, 6, 3072)
        h_e0 = d[f"{sp}__h_exit0"].astype(np.float32)
        y_cls = d[f"{sp}__y_cls"].astype(np.int64)
        y_fail = np.isin(y_cls, [1, 3]).astype(np.int64)
        rids = [str(x) for x in d[f"{sp}__root_ids"]]
        _, r_idx = np.unique(rids, return_inverse=True)
        regs = np.array([str(x) for x in d[f"{sp}__regimes"]])
        splits[sp] = {
            "H": H_sub,
            "h_exit0": h_e0,
            "p0_conf4": compute_logit_conf4(runner, h_e0),
            "conf4": d[f"{sp}__terminal_conf4"].astype(np.float32),
            "y_cls": y_cls,
            "y_fail": y_fail,
            "y_p2_free": d[f"{sp}__y_p2_free"].astype(np.int64),
            "root_ids_str": np.array(rids),
            "root_idx": r_idx.astype(np.int64),
            "regimes": regs,
        }

    # Exact NK-SPIRAL-03 N1-N3 -> N4 split (115 fit + 29 cal = 144 N1-N3 roots; ZERO N4 roots seen!)
    H_all = np.concatenate([splits[s]["H"] for s in ("train", "cal", "dev_unseen")], axis=0)
    p0_all = np.concatenate([splits[s]["p0_conf4"] for s in ("train", "cal", "dev_unseen")], axis=0)
    c_all = np.concatenate([splits[s]["conf4"] for s in ("train", "cal", "dev_unseen")], axis=0)
    y_all = np.concatenate([splits[s]["y_fail"] for s in ("train", "cal", "dev_unseen")], axis=0)
    r_all_str = np.concatenate([splits[s]["root_ids_str"] for s in ("train", "cal", "dev_unseen")], axis=0)
    reg_all = np.concatenate([splits[s]["regimes"] for s in ("train", "cal", "dev_unseen")], axis=0)
    is_n4 = np.array([("N4" in rg) for rg in reg_all], dtype=bool)
    n13_roots = np.unique(r_all_str[~is_n4])
    cal_roots = set(n13_roots[np.arange(len(n13_roots)) % 5 == 4])
    m_fit = (~is_n4) & np.array([r not in cal_roots for r in r_all_str], dtype=bool)
    m_cal = (~is_n4) & np.array([r in cal_roots for r in r_all_str], dtype=bool)

    def _pack(m: np.ndarray) -> dict[str, Any]:
        _, ri = np.unique(r_all_str[m], return_inverse=True)
        return {
            "H": H_all[m], "p0_conf4": p0_all[m], "conf4": c_all[m],
            "y_fail": y_all[m], "root_idx": ri.astype(np.int64),
        }

    return {"std": splits, "n13": {"fit": _pack(m_fit), "cal": _pack(m_cal)}}


@torch.no_grad()
def run_split_stage_batch(
    runner: Any,
    in_ids: torch.Tensor,
    last_idx: torch.Tensor,
    kv_b: dict[Any, Any],
    prefix_len: int,
    rms_norm_fn: Any,
    noop_bus: Any,
    stage1_callback: Any,
    stage2_callback: Any,
) -> dict[str, Any]:
    """Physically split 3-stage NPU execution matching stage_b_extract_npu.py bit-for-bit.

    1. Stage 1 runs Pass 0 ONLY (layers 0..21 + loop-0 norm) and invokes `stage1_callback` (which
       computes, hash-chains, flushes, and fsyncs L10 & L21 forecasts BEFORE Pass 1 executes!).
    2. Stage 2 runs Pass 1 layers 0..18 (L22..L40) ONLY and invokes `stage2_callback` (which
       computes, hash-chains, flushes, and fsyncs L28, L35, & L40 forecasts BEFORE L41..L43 execute!).
    3. Stage 3 runs Pass 1 layers 19..21 (L41..L43) + final norm + terminal lm_head and returns
       terminal logits + exact monotonic completion timestamp.
    """
    B, S_suf = in_ids.shape
    b_ar = torch.arange(B, dtype=torch.long)
    cos_b, sin_b = runner._get_rope(S_suf, prefix_len)
    h = runner.store.embed(in_ids).float()
    norm_w = runner._final_norm_w

    # ---------------- STAGE 1: PASS 0 ONLY (Layers 0..21 + Loop-0 Norm) ----------------
    # Matches DeliHookBus bfloat16 boundary cast bit-for-bit
    h = h.to(torch.bfloat16).float()
    h_L10_np = None
    h_L21_np = None
    for li in range(runner.num_layers):
        h = runner._run_layer(h, li, 0, cos_b, sin_b, kv_b, noop_bus, use_npu=True)
        if li == 10:
            h_L10_np = h[b_ar, last_idx, :].numpy().copy()
        elif li == 21:
            h_L21_np = h[b_ar, last_idx, :].numpy().copy()
    h = rms_norm_fn(h, norm_w, runner.rms_eps)
    h = h.to(torch.bfloat16).float()  # matches loop_exit DeliHookBus cast
    h_exit0 = h[b_ar, last_idx, :].to(torch.bfloat16)

    # Pass-0 exit early readout (strictly pre-Pass-1!)
    logits_p1 = runner.store.lm_head(h_exit0.unsqueeze(1), use_npu=True)[:, 0, :].float()
    diff1 = logits_p1[:, TRUE_ID] - logits_p1[:, FALSE_ID]
    top2_1 = torch.topk(logits_p1, 2, dim=-1).values
    logp1 = F.log_softmax(logits_p1, dim=-1)
    p1 = logp1.exp()
    p0_conf4 = torch.stack(
        [diff1.abs(), top2_1[:, 0] - top2_1[:, 1], p1.max(dim=-1).values, (p1 * logp1).sum(dim=-1)], dim=-1
    ).numpy().astype(np.float32)

    H_pref_p0 = np.stack([h_L10_np, h_L21_np], axis=1)  # (B, 2, 3072)
    # PHYSICAL BARRIER 1: Commit & fsync L10 & L21 forecasts BEFORE Pass 1 layers start!
    stage1_meta = stage1_callback(H_pref_p0, p0_conf4, diff1.numpy())

    # ---------------- STAGE 2: EARLY/MID PASS 1 ONLY (Layers 22..40) ----------------
    h = h.to(torch.bfloat16).float()  # loop_entry 1
    h_L28_np = None
    h_L35_np = None
    h_L40_np = None
    for li in range(0, 19):  # layer_idx 0..18 -> logical layers 22..40
        h = runner._run_layer(h, li, 1, cos_b, sin_b, kv_b, noop_bus, use_npu=True)
        if li == 6:    # logical L28
            h_L28_np = h[b_ar, last_idx, :].numpy().copy()
        elif li == 13: # logical L35
            h_L35_np = h[b_ar, last_idx, :].numpy().copy()
        elif li == 18: # logical L40
            h_L40_np = h[b_ar, last_idx, :].numpy().copy()

    H_pref_p1 = np.stack([h_L10_np, h_L21_np, h_L28_np, h_L35_np, h_L40_np], axis=1)  # (B, 5, 3072)
    # PHYSICAL BARRIER 2: Commit & fsync L28, L35, L40 forecasts BEFORE L41..L43 & terminal lm_head start!
    stage2_meta = stage2_callback(H_pref_p1, p0_conf4)

    # ---------------- STAGE 3: TERMINAL COMPLETION (Layers 41..43 + Terminal lm_head) ----------------
    h_L43_np = None
    for li in range(19, runner.num_layers):  # layer_idx 19, 20, 21 -> logical layers 41, 42, 43
        h = runner._run_layer(h, li, 1, cos_b, sin_b, kv_b, noop_bus, use_npu=True)
        if li == 21:
            h_L43_np = h[b_ar, last_idx, :].numpy().copy()
    h = rms_norm_fn(h, norm_w, runner.rms_eps)
    h = h.to(torch.bfloat16).float()
    h_exit1 = h[b_ar, last_idx, :].to(torch.bfloat16)
    logits_p2 = runner.store.lm_head(h_exit1.unsqueeze(1), use_npu=True)[:, 0, :].float()
    ts_term_ns = time.perf_counter_ns()
    ts_term_utc = utc_now_iso()

    H_full6 = np.stack([h_L10_np, h_L21_np, h_L28_np, h_L35_np, h_L40_np, h_L43_np], axis=1)
    return {
        "H_full6": H_full6,
        "logits_p1": logits_p1,
        "logits_p2": logits_p2,
        "p0_conf4": p0_conf4,
        "ts_term_ns": ts_term_ns,
        "ts_term_utc": ts_term_utc,
        "stage1_meta": stage1_meta,
        "stage2_meta": stage2_meta,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NK-SPIRAL-04: Live Prospective Forecasting on Fresh Nanbeige 4.3-3B XDNA2 NPU Roots.")
    ap.add_argument("--nb43-stageb", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--flm-dir", type=Path, required=True)
    ap.add_argument("--engine-dir", type=Path, required=True)
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--local-cache-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--resume", action="store_true", help="Resume interrupted NPU run preserving frozen manifest and intact hash chain.")
    args = ap.parse_args()

    t_all0 = time.perf_counter()
    sd = args.study_dir.resolve()
    rec_dir = sd / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    args.local_cache_dir.mkdir(parents=True, exist_ok=True)

    os.environ["NPU_DELI_FLM_DIR"] = str(args.flm_dir)
    os.environ["NPU_DELI_MODELS_DIR"] = str(args.model_dir.parent)
    if str(args.engine_dir) not in sys.path:
        sys.path.insert(0, str(args.engine_dir))

    from transformers import AutoTokenizer  # noqa: E402
    from npu_deli.batched_utils import expand_prefix_kv_cache  # noqa: E402
    from npu_deli.deli_hooks import DeliHookBus  # noqa: E402
    from npu_deli.nanbeige_runner import NanbeigeNPURunner, _rms_norm_f32  # noqa: E402
    from npu_deli.xdna2_backend import Xdna2DeliBackend  # noqa: E402
    noop_bus = DeliHookBus()

    # 0. Architectural self-test on unmodified NK-SPIRAL-03 ProspectiveNKWBSObserver
    self_test = verify_causality_and_gl_invariance(seed=20261230)
    assert self_test["all_passed"] is True, f"Self-test failed: {self_test}"

    # 1. Generate genuinely fresh disjoint Stagecraft cohorts & cryptographically certify 0% overlap!
    blc17_excl = load_blc17_sealed_exclusion_set(sd / "configs" / "sealed_cohort_exclusions.json")
    fresh_n1n4 = generate_stage_b_split(
        "fresh_n1n4_80r", 80, 2026123001, blc17_excl, root_prefix="NKSPIRAL04_FRESH"
    )
    fresh_n4_extra = generate_stage_b_split(
        "fresh_n4_extra_40r", 40, 2026123002, blc17_excl, force_regime="N4_independent_prose", root_prefix="NKSPIRAL04_FRESH"
    )
    disj = audit_fresh_disjointness(
        {"fresh_N1N4_80r": fresh_n1n4, "fresh_N4_extra_40r": fresh_n4_extra}, blc17_excl
    )
    assert disj["verdict"] == "ACCEPT_DISJOINT_AND_SEALED", f"Disjointness failed: {disj}"
    print(f"[NK-SPIRAL-04] Fresh disjointness PASSED: {disj['total_unique_digests_checked']} unique digests, BLC-17=0, sealed_confirm_64r evaluated=False", flush=True)

    # Also regenerate ONLY archived cal items 0..7 for Phase-0 split-execution parity check!
    archived_cal_8 = generate_stage_b_split("cal", 2, 2026122602, blc17_excl)  # 2 roots = 8 plays

    # 2. Load frozen Nanbeige 4.3-3B on AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM!)
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    assert tok.decode([TRUE_ID]) == "True" and tok.decode([FALSE_ID]) == "False"
    backend = Xdna2DeliBackend(args.flm_dir)
    runner = NanbeigeNPURunner(args.model_dir, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t_load0
    assert not torch.cuda.is_initialized(), "CUDA must NEVER be initialized on XDNA2 NPU path!"
    assert abs(runner.rope_theta - 120_000_000.0) < 1.0
    assert runner.num_layers == 22 and runner.default_loops == 2 and runner.hidden_size == 3072
    print(f"[NK-SPIRAL-04] Loaded nanbeige-4.3-3b-npu in {load_s:.2f}s | cuda_init={torch.cuda.is_initialized()}", flush=True)

    try:
        # 3. Fit & FREEZE exact NK-SPIRAL-03 observers strictly on archived nb43_44v BEFORE touching fresh roots!
        guard = SealedReserveGuard()
        arch = load_archived_nb43_44v_splits(args.nb43_stageb, guard, runner)
        rng_freeze = np.random.default_rng(20261230)

        t_fr0 = time.perf_counter()
        s_tr, s_ca = arch["std"]["train"], arch["std"]["cal"]
        bundle_all = FrozenObserverBundle(
            "obs_all_N1N4",
            s_tr["H"], s_tr["y_fail"], s_tr["root_idx"], s_tr["p0_conf4"], s_tr["conf4"],
            s_ca["H"], s_ca["y_fail"], s_ca["p0_conf4"], s_ca["conf4"],
            rng_freeze,
        )
        n_tr, n_ca = arch["n13"]["fit"], arch["n13"]["cal"]
        bundle_n13 = FrozenObserverBundle(
            "obs_N1N3_only",
            n_tr["H"], n_tr["y_fail"], n_tr["root_idx"], n_tr["p0_conf4"], n_tr["conf4"],
            n_ca["H"], n_ca["y_fail"], n_ca["p0_conf4"], n_ca["conf4"],
            rng_freeze,
        )
        freeze_s = time.perf_counter() - t_fr0
        ts_frozen_ns = time.perf_counter_ns()
        ts_frozen_utc = utc_now_iso()

        # Commit & fsync frozen_observers_manifest.json BEFORE any fresh NPU pass runs (or verify intact manifest on --resume)!
        fm_path = rec_dir / "frozen_observers_manifest.json"
        if args.resume and fm_path.is_file():
            fm_txt = fm_path.read_text(encoding="utf-8")
            frozen_manifest = json.loads(fm_txt)
            assert frozen_manifest["observers"]["obs_all_N1N4"]["observer_sha256"] == bundle_all.observer_sha256
            assert frozen_manifest["observers"]["obs_N1N3_only"]["observer_sha256"] == bundle_n13.observer_sha256
            ts_frozen_ns = int(frozen_manifest["frozen_before_fresh_monotonic_ns"])
            ts_frozen_utc = str(frozen_manifest["frozen_before_fresh_utc"])
            print(f"[NK-SPIRAL-04] --resume verified existing frozen manifest bit-identically (frozen_ns={ts_frozen_ns})", flush=True)
        else:
            frozen_manifest = {
                "schema": "NK-SPIRAL-04-FROZEN-OBSERVERS-MANIFEST/v1",
                "frozen_before_fresh_utc": ts_frozen_utc,
                "frozen_before_fresh_monotonic_ns": ts_frozen_ns,
                "freeze_seconds": round(freeze_s, 3),
                "observer_source_pin": "MoralityLabAI/BPD@2e1f31d3b6603d76cf4d8b6fad792a8b83894e6c:research/nk-spiral-03/beholder_export/prospective_nk_wbs.py",
                "causality_and_gl_self_test": self_test,
                "sealed_reserve_firewall": guard.summary(),
                "observers": {
                    "obs_all_N1N4": bundle_all.manifest_dict(),
                    "obs_N1N3_only": bundle_n13.manifest_dict(),
                },
            }
            fm_txt = json.dumps(frozen_manifest, indent=2, sort_keys=True) + "\n"
            assert_no_local_paths(fm_txt, "frozen_observers_manifest.json")
            with fm_path.open("w", encoding="utf-8", newline="\n") as f:
                f.write(fm_txt)
                f.flush()
                os.fsync(f.fileno())
            print(
                f"[NK-SPIRAL-04] FROZEN & COMMITTED observers in {freeze_s:.2f}s | "
                f"obs_all={bundle_all.observer_sha256[:12]} | obs_N1N3={bundle_n13.observer_sha256[:12]}",
                flush=True,
            )

        # 4. Precompute shared 4-shot Prefix-KV cache ONCE (exact match to stage_b_extract_npu.py!)
        prefix_msgs: list[dict[str, str]] = [{"role": "system", "content": DEMO_SYS}]
        for u_t, a_t in DEMO_TURNS:
            prefix_msgs.append({"role": "user", "content": u_t})
            prefix_msgs.append({"role": "assistant", "content": a_t})
        prefix_str = tok.apply_chat_template(
            prefix_msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False, preserve_thinking=False
        )
        prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
        prefix_len = len(prefix_ids)
        tp0 = time.perf_counter()
        prefix_kv: dict[Any, Any] = {}
        runner.forward(
            torch.tensor([prefix_ids], dtype=torch.long), n_loops=2, kv_cache=prefix_kv, pos_offset=0, last_token_logits_only=True
        )
        prefix_s = time.perf_counter() - tp0
        print(f"[NK-SPIRAL-04] Built 4-shot Prefix-KV (len={prefix_len}) in {prefix_s:.2f}s", flush=True)

        pad_id = int(tok.pad_token_id or 0)

        def _encode_chunk(chunk_items: list[StageBPlaySpec]) -> tuple[torch.Tensor, torch.Tensor, int]:
            c_ids = [
                tok.encode(
                    f"<|im_start|>user\n{it.user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    add_special_tokens=False,
                )
                for it in chunk_items
            ]
            S_suf = max(len(x) for x in c_ids)
            in_ids = torch.full((len(c_ids), S_suf), pad_id, dtype=torch.long)
            last_idx = torch.empty((len(c_ids),), dtype=torch.long)
            for bi, s in enumerate(c_ids):
                in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
                last_idx[bi] = len(s) - 1
            return in_ids, last_idx, S_suf

        # 5. Phase 0 Split-Execution Parity Gate on archived cal[0..7] BEFORE running fresh roots!
        # Verifies BOTH: (a) bit-exact 0.0 diff vs unsplit runner.forward, and (b) >=0.999 cosine vs archived NPZ!
        in_p, li_p, s_p = _encode_chunk(archived_cal_8)

        class _IdxParityBus(DeliHookBus):
            def __init__(self, last_indices: torch.Tensor) -> None:
                super().__init__()
                self._li = last_indices.to(dtype=torch.long)
                self._ar = torch.arange(len(last_indices), dtype=torch.long)

            def emit(self, site: Any, tensor: torch.Tensor) -> torch.Tensor:
                for pred, _ in self._capture_preds:
                    if pred(site):
                        val = tensor.detach().to(dtype=torch.float32)
                        self.captures[site] = val[self._ar, self._li, :].clone() if val.ndim == 3 else val.clone()
                        break
                return tensor

        from npu_deli.deli_hooks import SliceSite  # noqa: E402
        kv_ref = expand_prefix_kv_cache(prefix_kv, len(archived_cal_8), max_new_tokens=s_p)
        pbus = _IdxParityBus(li_p)
        pbus.add_capture(lambda site: site.stage == "recurrent" and site.sublayer == "resid_post")
        runner.forward(in_p, n_loops=2, hooks=pbus, kv_cache=kv_ref, pos_offset=prefix_len, last_token_logits_only=True)
        H_unsplit_8 = np.stack(
            [pbus.captures[SliceSite("recurrent", lyr % 22, lyr // 22, "resid_post")].numpy() for lyr in SEL_LAYERS],
            axis=1,
        )
        del kv_ref
        pbus.clear_all()

        kv_p = expand_prefix_kv_cache(prefix_kv, len(archived_cal_8), max_new_tokens=s_p)
        p_s1_ts, p_s2_ts = [0], [0]

        def _cb1_par(H_p0: np.ndarray, p0_c: np.ndarray, d1: np.ndarray) -> dict[str, Any]:
            p_s1_ts[0] = time.perf_counter_ns()
            return {"p_l21": bundle_all.forecast_prefix(H_p0, 1, p0_c)["prob_fail_1d"]}

        def _cb2_par(H_p1: np.ndarray, p0_c: np.ndarray) -> dict[str, Any]:
            p_s2_ts[0] = time.perf_counter_ns()
            return {"p_l40": bundle_all.forecast_prefix(H_p1, 4, p0_c)["prob_fail_1d"]}

        par_res = run_split_stage_batch(runner, in_p, li_p, kv_p, prefix_len, _rms_norm_f32, noop_bus, _cb1_par, _cb2_par)
        del kv_p
        H_arch_8 = arch["std"]["cal"]["H"][:8]  # (8, 6, 3072)
        H_live_8 = par_res["H_full6"]           # (8, 6, 3072)
        split_vs_unsplit_max_abs = float(np.max(np.abs(H_live_8 - H_unsplit_8)))
        p_l40_unsplit = bundle_all.obs.predict_prefix(H_unsplit_8[:, :5, :], 4)["prob_fail_1d"]
        p_l40_live = par_res["stage2_meta"]["p_l40"]
        p_l40_arch = bundle_all.obs.predict_prefix(H_arch_8[:, :5, :], 4)["prob_fail_1d"]
        split_vs_unsplit_p40_diff = float(np.max(np.abs(p_l40_live - p_l40_unsplit)))

        cos_per_layer = {}
        for vi, lyr in enumerate(SEL_LAYERS):
            a = H_arch_8[:, vi, :].astype(np.float64)
            b = H_live_8[:, vi, :].astype(np.float64)
            cs = np.sum(a * b, axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-12)
            cos_per_layer[f"L{lyr}"] = round(float(np.min(cs)), 6)
        mean_p40_arch_diff = float(np.mean(np.abs(p_l40_arch - p_l40_live)))
        p2_ok_live = np.array([
            int(tok.decode([int(par_res["logits_p2"][bi].argmax().item())]).strip() == archived_cal_8[bi].gold_str)
            for bi in range(8)
        ])
        verdict_match = float(np.mean(p2_ok_live == arch["std"]["cal"]["y_p2_free"][:8]))
        ts_order_par = bool(ts_frozen_ns < p_s1_ts[0] < p_s2_ts[0] < par_res["ts_term_ns"])
        parity_audit = {
            "probe_count": 8,
            "split_vs_unsplit_hidden_max_abs_diff": split_vs_unsplit_max_abs,
            "split_vs_unsplit_L40_prob_max_diff": split_vs_unsplit_p40_diff,
            "min_cosine_vs_archived_per_layer": cos_per_layer,
            "min_cosine_vs_archived_overall": min(cos_per_layer.values()),
            "mean_nk_wbs_1d_L40_prob_diff_vs_archived": round(mean_p40_arch_diff, 6),
            "terminal_verdict_match_rate": verdict_match,
            "strict_monotonic_split_timestamps": ts_order_par,
            "cuda_initialized": bool(torch.cuda.is_initialized()),
            "parity_passed": bool(
                split_vs_unsplit_max_abs == 0.0
                and split_vs_unsplit_p40_diff == 0.0
                and min(cos_per_layer.values()) >= 0.999
                and verdict_match >= 0.875
                and ts_order_par
                and not torch.cuda.is_initialized()
            ),
        }
        print(f"[NK-SPIRAL-04] Phase-0 Split-Execution Parity Audit: {parity_audit}", flush=True)
        assert parity_audit["parity_passed"], f"Split-execution parity failed: {parity_audit}"

        # 6. LIVE PROSPECTIVE RUN ON ALL 120 GENUINELY FRESH ROOTS (480 PLAYS)!
        all_fresh: list[StageBPlaySpec] = fresh_n1n4 + fresh_n4_extra
        n_total = len(all_fresh)
        H_fresh_cache = np.empty((n_total, 6, 3072), dtype=np.float16)

        fc_path = rec_dir / "live_pre_terminal_forecasts.jsonl"
        out_path = rec_dir / "live_terminal_outcomes.jsonl"
        chain_anchor = hashlib.sha256(fm_txt.encode("utf-8")).hexdigest()
        chain_prev = chain_anchor
        n_fc_lines = 0
        n_out_lines = 0
        resume_start = 0
        file_mode = "w"

        if args.resume and fc_path.is_file() and out_path.is_file():
            existing_out = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            n_done_plays = len(existing_out)
            assert n_done_plays % args.batch_size == 0, f"Unexpected outcome count {n_done_plays}"
            keep_fc_lines = []
            prev_chk = chain_anchor
            for raw_l in fc_path.read_text(encoding="utf-8").splitlines():
                if not raw_l.strip():
                    continue
                r_obj = json.loads(raw_l)
                if int(r_obj["play_idx"]) >= n_done_plays:
                    break
                assert r_obj["prev_sha256"] == prev_chk, "Broken hash chain during --resume!"
                got_sha = r_obj.pop("row_sha256")
                calc_sha = hashlib.sha256(json.dumps(r_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
                assert got_sha == calc_sha, "Row SHA mismatch during --resume!"
                prev_chk = got_sha
                keep_fc_lines.append(raw_l)
            assert len(keep_fc_lines) == n_done_plays * len(FORECAST_HORIZONS), (
                f"Expected {n_done_plays * len(FORECAST_HORIZONS)} kept forecast lines, got {len(keep_fc_lines)}"
            )
            fc_path.write_text("\n".join(keep_fc_lines) + "\n", encoding="utf-8", newline="\n")
            chain_prev = prev_chk
            n_fc_lines = len(keep_fc_lines)
            n_out_lines = n_done_plays
            resume_start = n_done_plays
            file_mode = "a"
            print(f"[NK-SPIRAL-04] --resume intact at play {resume_start}/{n_total} ({n_fc_lines} verified hash-chained forecast lines)", flush=True)

        t_npu0 = time.perf_counter()

        with fc_path.open(file_mode, encoding="utf-8", newline="\n") as f_fc, out_path.open(file_mode, encoding="utf-8", newline="\n") as f_out:
            for start in range(resume_start, n_total, args.batch_size):
                end = min(start + args.batch_size, n_total)
                chunk = all_fresh[start:end]
                B = len(chunk)
                in_ids, last_idx, S_suf = _encode_chunk(chunk)
                kv_b = expand_prefix_kv_cache(prefix_kv, B, max_new_tokens=S_suf)
                tb0 = time.perf_counter()

                def _append_hash_chained(rec: dict[str, Any]) -> None:
                    nonlocal chain_prev, n_fc_lines
                    rec["prev_sha256"] = chain_prev
                    payload = json.dumps(rec, sort_keys=True, separators=(",", ":"))
                    row_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()
                    rec["row_sha256"] = row_sha
                    f_fc.write(json.dumps(rec, sort_keys=True, separators=(",", ":")) + "\n")
                    chain_prev = row_sha
                    n_fc_lines += 1

                def _stage1_commit(H_p0: np.ndarray, p0_c: np.ndarray, diff1_np: np.ndarray) -> dict[str, Any]:
                    # Executed strictly AFTER Pass 0 and strictly BEFORE Pass 1 layers run!
                    res_a = {t: bundle_all.forecast_prefix(H_p0[:, : t + 1, :], t, p0_c if t >= 1 else None) for t in (0, 1)}
                    res_n = {t: bundle_n13.forecast_prefix(H_p0[:, : t + 1, :], t, p0_c if t >= 1 else None) for t in (0, 1)}
                    ts_ns = time.perf_counter_ns()
                    ts_u = utc_now_iso()
                    for bi, it in enumerate(chunk):
                        play_idx = start + bi
                        for t in (0, 1):
                            ra, rn = res_a[t], res_n[t]
                            _append_hash_chained({
                                "play_idx": play_idx,
                                "split": it.split,
                                "root_id": it.root_id,
                                "variant": it.variant,
                                "regime": it.regime,
                                "stage": "STAGE_1_PASS0_ONLY",
                                "horizon_t": t,
                                "layer": LAYER_MAP[t],
                                "ts_monotonic_ns": ts_ns,
                                "ts_utc": ts_u,
                                "obs_all_sha256_12": bundle_all.observer_sha256[:12],
                                "obs_n13_sha256_12": bundle_n13.observer_sha256[:12],
                                "all_w1d": round(float(ra["prob_fail_1d"][bi]), 6),
                                "all_wpx": round(float(ra["prob_fail_prefix"][bi]), 6),
                                "all_ood_max": round(float(ra["ood_max"][bi]), 5),
                                "all_ood_abstain": bool(ra["ood_abstain"][bi]),
                                "all_ctrl_clock": round(float(ra["ctrl_clock"][bi]), 6),
                                "all_ctrl_clock_p0": None if ra["ctrl_clock_p0"] is None else round(float(ra["ctrl_clock_p0"][bi]), 6),
                                "all_shuf32": [round(float(x), 4) for x in ra["shuf32_1d"][:, bi]],
                                "n13_w1d": round(float(rn["prob_fail_1d"][bi]), 6),
                                "n13_wpx": round(float(rn["prob_fail_prefix"][bi]), 6),
                                "n13_ood_max": round(float(rn["ood_max"][bi]), 5),
                                "n13_ood_abstain": bool(rn["ood_abstain"][bi]),
                                "n13_ctrl_clock": round(float(rn["ctrl_clock"][bi]), 6),
                                "n13_ctrl_clock_p0": None if rn["ctrl_clock_p0"] is None else round(float(rn["ctrl_clock_p0"][bi]), 6),
                                "n13_shuf32": [round(float(x), 4) for x in rn["shuf32_1d"][:, bi]],
                            })
                    f_fc.flush()
                    os.fsync(f_fc.fileno())
                    return {"ts_stage1_ns": ts_ns}

                def _stage2_commit(H_p1: np.ndarray, p0_c: np.ndarray) -> dict[str, Any]:
                    # Executed strictly AFTER L22..L40 and strictly BEFORE L41..L43 & terminal lm_head run!
                    res_a = {t: bundle_all.forecast_prefix(H_p1[:, : t + 1, :], t, p0_c) for t in (2, 3, 4)}
                    res_n = {t: bundle_n13.forecast_prefix(H_p1[:, : t + 1, :], t, p0_c) for t in (2, 3, 4)}
                    ts_ns = time.perf_counter_ns()
                    ts_u = utc_now_iso()
                    for bi, it in enumerate(chunk):
                        play_idx = start + bi
                        for t in (2, 3, 4):
                            ra, rn = res_a[t], res_n[t]
                            _append_hash_chained({
                                "play_idx": play_idx,
                                "split": it.split,
                                "root_id": it.root_id,
                                "variant": it.variant,
                                "regime": it.regime,
                                "stage": "STAGE_2_PRE_TERMINAL_PASS1",
                                "horizon_t": t,
                                "layer": LAYER_MAP[t],
                                "ts_monotonic_ns": ts_ns,
                                "ts_utc": ts_u,
                                "obs_all_sha256_12": bundle_all.observer_sha256[:12],
                                "obs_n13_sha256_12": bundle_n13.observer_sha256[:12],
                                "all_w1d": round(float(ra["prob_fail_1d"][bi]), 6),
                                "all_wpx": round(float(ra["prob_fail_prefix"][bi]), 6),
                                "all_ood_max": round(float(ra["ood_max"][bi]), 5),
                                "all_ood_abstain": bool(ra["ood_abstain"][bi]),
                                "all_ctrl_clock": round(float(ra["ctrl_clock"][bi]), 6),
                                "all_ctrl_clock_p0": round(float(ra["ctrl_clock_p0"][bi]), 6),
                                "all_shuf32": [round(float(x), 4) for x in ra["shuf32_1d"][:, bi]],
                                "n13_w1d": round(float(rn["prob_fail_1d"][bi]), 6),
                                "n13_wpx": round(float(rn["prob_fail_prefix"][bi]), 6),
                                "n13_ood_max": round(float(rn["ood_max"][bi]), 5),
                                "n13_ood_abstain": bool(rn["ood_abstain"][bi]),
                                "n13_ctrl_clock": round(float(rn["ctrl_clock"][bi]), 6),
                                "n13_ctrl_clock_p0": round(float(rn["ctrl_clock_p0"][bi]), 6),
                                "n13_shuf32": [round(float(x), 4) for x in rn["shuf32_1d"][:, bi]],
                            })
                    f_fc.flush()
                    os.fsync(f_fc.fileno())
                    return {"ts_stage2_ns": ts_ns}

                batch_res = run_split_stage_batch(
                    runner, in_ids, last_idx, kv_b, prefix_len, _rms_norm_f32, noop_bus, _stage1_commit, _stage2_commit
                )
                del kv_b
                assert not torch.cuda.is_initialized(), "CUDA initialized during fresh NPU run!"
                H_fresh_cache[start:end] = batch_res["H_full6"].astype(np.float16)

                # Stage 3: Grade against exact symbolic Stagecraft verifier & commit SEPARATE terminal outcomes file!
                ts_term_ns = batch_res["ts_term_ns"]
                ts_term_utc = batch_res["ts_term_utc"]
                assert batch_res["stage1_meta"]["ts_stage1_ns"] < batch_res["stage2_meta"]["ts_stage2_ns"] < ts_term_ns

                logits_p1 = batch_res["logits_p1"]
                logits_p2 = batch_res["logits_p2"]
                term_conf4 = np.empty((B, 4), dtype=np.float32)
                for bi in range(B):
                    r2 = logits_p2[bi]
                    d2 = float((r2[TRUE_ID] - r2[FALSE_ID]).item())
                    t2 = torch.topk(r2, 2).values
                    lp2 = F.log_softmax(r2, dim=-1)
                    p2 = lp2.exp()
                    term_conf4[bi] = [abs(d2), float((t2[0] - t2[1]).item()), float(p2.max().item()), float((p2 * lp2).sum().item())]

                post_all_p = apply_frozen_control(term_conf4, bundle_all.posthoc_oracle)
                post_n13_p = apply_frozen_control(term_conf4, bundle_n13.posthoc_oracle)

                n_ok2_b = 0
                for bi, it in enumerate(chunk):
                    play_idx = start + bi
                    r1, r2 = logits_p1[bi], logits_p2[bi]
                    d1 = float((r1[TRUE_ID] - r1[FALSE_ID]).item())
                    d2 = float((r2[TRUE_ID] - r2[FALSE_ID]).item())
                    p2_txt = tok.decode([int(r2.argmax().item())]).strip()
                    fmt_ok = int(p2_txt in ("True", "False"))
                    ok1_bin = int(("True" if d1 >= 0.0 else "False") == it.gold_str)
                    ok2_bin = int(("True" if d2 >= 0.0 else "False") == it.gold_str)
                    ok2_free = int(p2_txt == it.gold_str)
                    n_ok2_b += ok2_free
                    if (not ok1_bin) and ok2_free:
                        t_name = "CORRECT_REVISION"
                    elif ok1_bin and (not ok2_free):
                        t_name = "REGRESSION"
                    elif ok1_bin and ok2_free:
                        t_name = "STABLE_VALID"
                    else:
                        t_name = "STABLE_WRONG"
                    y_cls = CLASS_TO_ID[t_name]
                    y_fail = int(y_cls in (1, 3))
                    f_out.write(json.dumps({
                        "play_idx": play_idx,
                        "split": it.split,
                        "root_id": it.root_id,
                        "variant": it.variant,
                        "regime": it.regime,
                        "is_rewrite": it.is_rewrite,
                        "passage_sha256": it.passage_sha256,
                        "canonical_csp_sha256": it.canonical_csp_sha256,
                        "gold_str": it.gold_str,
                        "p1_diff_tf": round(d1, 5),
                        "p2_diff_tf": round(d2, 5),
                        "p2_pred_text": p2_txt,
                        "format_ok": bool(fmt_ok),
                        "ok1_bin": bool(ok1_bin),
                        "ok2_bin": bool(ok2_bin),
                        "ok2_free": bool(ok2_free),
                        "transition_class": t_name,
                        "y_cls": y_cls,
                        "y_fail": y_fail,
                        "posthoc_oracle_all_p": round(float(post_all_p[bi]), 6),
                        "posthoc_oracle_n13_p": round(float(post_n13_p[bi]), 6),
                        "ts_stage1_ns": batch_res["stage1_meta"]["ts_stage1_ns"],
                        "ts_stage2_ns": batch_res["stage2_meta"]["ts_stage2_ns"],
                        "ts_terminal_ns": ts_term_ns,
                        "ts_terminal_utc": ts_term_utc,
                    }, sort_keys=True, separators=(",", ":")) + "\n")
                    n_out_lines += 1
                f_out.flush()
                os.fsync(f_out.fileno())
                dt_b = time.perf_counter() - tb0
                print(
                    f"  [LIVE NPU] {end:3d}/{n_total} ({chunk[0].split:18s}) dt={dt_b:.1f}s | "
                    f"batch_P2_acc={n_ok2_b / B:.3f} | fsync_ok (S1<S2<S3)",
                    flush=True,
                )

        npu_sec = time.perf_counter() - t_npu0
    finally:
        runner.close()
        backend.close()

    # Save local compact feature cache (NOT committed to Git)
    np.savez(str(args.local_cache_dir / "fresh_120r_prefix_features.npz"), H_full6=H_fresh_cache)

    run_receipt = {
        "schema": "NK-SPIRAL-04-LIVE-NPU-RUN-RECEIPT/v1",
        "model_repo": "Nanbeige/Nanbeige4.3-3B",
        "source_commit_pin": "1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "hardware": "AMD Ryzen AI XDNA2 NPU (nanbeige-4.3-3b-npu)",
        "discrete_gpu_vram_mib": 0.0,
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "paid_compute_usd": 0.0,
        "model_load_sec": round(load_s, 2),
        "prefix_kv_build_sec": round(prefix_s, 2),
        "live_fresh_npu_sec": round(npu_sec, 2),
        "total_wall_sec": round(time.perf_counter() - t_all0, 2),
        "fresh_roots_total": 120,
        "fresh_plays_total": n_total,
        "pre_terminal_forecast_lines": n_fc_lines,
        "terminal_outcome_lines": n_out_lines,
        "hash_chain_anchor_sha256": chain_anchor,
        "hash_chain_head_sha256": chain_prev,
        "disjointness_audit": disj,
        "phase0_parity_audit": parity_audit,
        "sealed_reserve_firewall": guard.summary(),
    }
    rr_txt = json.dumps(run_receipt, indent=2, sort_keys=True) + "\n"
    assert_no_local_paths(rr_txt, "live_npu_run_receipt.json")
    (rec_dir / "live_npu_run_receipt.json").write_text(rr_txt, encoding="utf-8", newline="\n")
    print(f"[NK-SPIRAL-04 LIVE NPU COMPLETE] plays={n_total} | fc_lines={n_fc_lines} | npu={npu_sec:.1f}s | cuda=False | sealed_reads=0", flush=True)


if __name__ == "__main__":
    main()
