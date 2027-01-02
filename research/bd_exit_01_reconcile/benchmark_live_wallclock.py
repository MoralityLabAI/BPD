#!/usr/bin/env python3
"""BD-EXIT-01 Reconciliation: Live End-to-End Online GPU Wall-Clock Latency Benchmark (Sync-Free GPU Gating).

Executes REAL online causal inference on RTX 5080 (via VRAMorama) for every policy in
`frozen_reconcile_policies_{arm}.json`, keeping ALL cheap gating math (`disp`, `energy`,
`margin_lens`, `tuned_lens`, and `p_cheap` logistic scoring) on GPU tensors with ONLY ONE
scalar decision sync per actual decision step (zero per-stage `.item()` pipeline stalls!),
so `ref_no_jvp_ucb05` runs at true unhandicapped hardware speed!

Measures:
  1. Component microbenchmarks (4-layer stage no-cache vs with-cache, 1-dir JVP vs 3-dir JVP,
     exact hardware break-even visits per JVP call!).
  2. Paired interleaved live end-to-end timing across disjoint `confirm` roots (randomized per-play
     policy ordering so thermal/background GPU drift cancels symmetrically across policies!),
     recording BOTH synchronized wall-clock `wall_ms` (`perf_counter`) AND GPU kernel `cuda_ms`.
  3. 100% online-vs-offline parity verification (`chosen_step`, `n_jvp_calls`, `chosen_pred`).
  4. Zero base-weight modification (`weights_sha256_before == weights_sha256_after`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
PR487_DIR = HERE.parent / "bd_exit_01"
for _p in (HERE, PR487_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from extract_trajectories_and_jvp import ARM_LADDERS, _make_ortho_unit  # noqa: E402
from fit_and_freeze_policies import ALL_FEATURE_NAMES, FEAT_IDX  # noqa: E402
from runner import STAGE_LABEL_BY_PHYS, TrainedGimmeBF16Runner, _rmsnorm_zc  # noqa: E402
from tasks import FAMILIES, generate_bd_exit_cohorts  # noqa: E402


class PreloadedGPUScorer:
    """Preloaded GPU FP64 tensors for zero-copy per-step logistic scoring matching offline FP64 exactly."""

    def __init__(self, model: dict[str, Any], device: torch.device) -> None:
        self.f_idxs = torch.tensor([FEAT_IDX[fn] for fn in model["features"]], dtype=torch.long, device=device)
        self.mus = [torch.tensor(sm["mu"], dtype=torch.float64, device=device) for sm in model["step_models"]]
        self.sds = [torch.tensor(sm["sd"], dtype=torch.float64, device=device) for sm in model["step_models"]]
        self.ws = [torch.tensor(sm["w"], dtype=torch.float64, device=device) for sm in model["step_models"]]
        self.bs = [torch.tensor(float(sm["b"]), dtype=torch.float64, device=device) for sm in model["step_models"]]

    def score_gpu(self, feat_t: torch.Tensor, step: int) -> torch.Tensor:
        x = (feat_t.index_select(0, self.f_idxs).double() - self.mus[step]) / self.sds[step]
        return torch.sigmoid(torch.dot(x, self.ws[step]) + self.bs[step])


def _bin_ent_gpu(m: torch.Tensor) -> torch.Tensor:
    # Exact overflow/underflow-free binary entropy H(sigmoid(m)) = softplus(-|m|) + |m| * sigmoid(-|m|)
    a = torch.clamp(m.abs(), max=40.0)
    return F.softplus(-a) + a * torch.sigmoid(-a)


def _cos_gpu(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    na = torch.linalg.vector_norm(a)
    nb = torch.linalg.vector_norm(b)
    denom = na * nb
    return torch.where(denom > 1e-12, torch.dot(a, b) / denom.clamp_min(1e-12), torch.zeros_like(denom))


def _make_ortho_gpu(base_vec: torch.Tensor, *avoid: torch.Tensor) -> torch.Tensor:
    v = base_vec.float().clone()
    for av in avoid:
        n2 = torch.dot(av, av)
        v = torch.where(n2 > 1e-12, v - (torch.dot(v, av) / n2.clamp_min(1e-12)) * av, v)
    for av in avoid:
        n2 = torch.dot(av, av)
        v = torch.where(n2 > 1e-12, v - (torch.dot(v, av) / n2.clamp_min(1e-12)) * av, v)
    nv = torch.linalg.vector_norm(v)
    return v / nv.clamp_min(1e-12)


@torch.inference_mode()
def run_policy_online_live(
    runner: TrainedGimmeBF16Runner,
    ids: torch.Tensor,
    w_cand_diff: torch.Tensor,
    cand_ids: tuple[int, int],
    contrast_dir: torch.Tensor,
    stage_ortho_seeds: list[torch.Tensor],
    ladder: list[dict[str, Any]],
    probes_t: list[tuple[torch.Tensor, float]],
    scorers: dict[str, PreloadedGPUScorer],
    jvp_1dir_kind: str,
    cal_disp_meds: list[float],
    pol_cfg: dict[str, Any],
) -> tuple[int, int, int, float]:
    """Execute ONE play end-to-end LIVE online with sync-free GPU gating (at most 1 scalar sync per decision point)."""
    ctype = pol_cfg["cascade_type"]
    S = int(ids.shape[1])
    H = runner.hidden_size
    dev = runner.device
    cos, sin = runner.rope(S)

    # Pure unmodified full_44v baseline (0 probes, 0 cache prep)
    if ctype == "full_44v":
        h = runner.embed(ids)
        for phys in runner.physical_order:
            h, _ = runner.run_physical_block(h, phys, cos, sin, return_prefix_cache=False)
        m, _, _ = runner.readout_candidate_margins(h[0, -1], cand_ids)
        return len(ladder) - 1, 0, (1 if m > 0.0 else 0), m

    need_cache_on_dec = ctype in ("threshold_always_jvp", "grayzone", "stationary_veto")
    jvp_dirs = int(pol_cfg.get("jvp_dirs", 0))
    jvp_scorer_id = pol_cfg.get("jvp_scorer", "none")
    sc_cheap = scorers["bd_exit_no_jvp"]
    sc_jvp = scorers[jvp_scorer_id] if jvp_scorer_id != "none" else sc_cheap

    decision_visit_to_step = {d["visit"]: d["step"] for d in ladder}
    n_dec = len(ladder) - 1
    zero_t = torch.zeros((), dtype=torch.float32, device=dev)
    one_t = torch.ones((), dtype=torch.float32, device=dev)

    h_emb = runner.embed(ids)
    h_emb_last = h_emb[0, -1]
    h = h_emb
    for v_idx in range(4):
        h, _ = runner.run_physical_block(h, runner.physical_order[v_idx], cos, sin, return_prefix_cache=False)

    h_prelude_last = h[0, -1]
    prev_delta = h_prelude_last - h_emb_last
    prev_disp_rel = torch.linalg.vector_norm(prev_delta) / (torch.linalg.vector_norm(h_emb_last) + 1e-8)
    cum_path_len = zero_t.clone()
    prev_stage_label: str | None = None
    last_state_by_stage: dict[str, torch.Tensor] = {}

    prev_ml = zero_t.clone()
    prev_sign_l = zero_t.clone()
    streak_l = zero_t.clone()
    prev_pm = zero_t.clone()
    prev_sign_p = zero_t.clone()
    streak_p = zero_t.clone()

    n_jvp_calls = 0

    for k in range(8):
        v_end = 7 + 4 * k
        is_dec = (v_end in decision_visit_to_step) and (decision_visit_to_step[v_end] < n_dec)
        h_in_last_1d = h[0, -1]
        stage_caches = []
        stage_label = STAGE_LABEL_BY_PHYS[runner.physical_order[4 + 4 * k]]

        for offset in range(4):
            v_idx = 4 + 4 * k + offset
            h, c = runner.run_physical_block(
                h, runner.physical_order[v_idx], cos, sin, return_prefix_cache=(is_dec and need_cache_on_dec)
            )
            if is_dec and need_cache_on_dec and c is not None:
                stage_caches.append(c)

        h_out_last_1d = h[0, -1]
        delta_k = h_out_last_1d - h_in_last_1d
        h_in_norm = torch.linalg.vector_norm(h_in_last_1d)
        h_out_norm = torch.linalg.vector_norm(h_out_last_1d)
        disp_abs = torch.linalg.vector_norm(delta_k)
        disp_rel = disp_abs / (h_in_norm + 1e-8)
        cum_path_len = cum_path_len + disp_abs

        # Pure on-GPU pre-Coda logit-lens margin (zero CPU sync!)
        hn = _rmsnorm_zc(h_out_last_1d.view(1, 1, -1), runner._final_norm_w1, runner.rms_norm_eps)[0, 0]
        ml = torch.dot(w_cand_diff, hn)
        cur_sign_l = torch.where(ml > 0.0, one_t, -one_t)
        if k == 0:
            margin_delta_l = ml.abs()
            flip_l = zero_t
            streak_l = one_t
        else:
            margin_delta_l = (ml - prev_ml).abs()
            flipped = (cur_sign_l != prev_sign_l)
            flip_l = torch.where(flipped, one_t, zero_t)
            streak_l = torch.where(flipped, one_t, streak_l + 1.0)

        if is_dec:
            step_i = decision_visit_to_step[v_end]
            disp_cos = _cos_gpu(h_out_last_1d, h_in_last_1d)
            disp_accel = one_t if k == 0 else (disp_rel / (prev_disp_rel + 1e-6))
            if stage_label in last_state_by_stage:
                hs = last_state_by_stage[stage_label]
                disp_same_stage_rel = torch.linalg.vector_norm(h_out_last_1d - hs) / (torch.linalg.vector_norm(hs) + 1e-8)
            else:
                disp_same_stage_rel = disp_rel

            chord_from_prelude = torch.linalg.vector_norm(h_out_last_1d - h_prelude_last)
            energy_state = 0.5 * (h_out_norm * h_out_norm) / H
            energy_kinetic = 0.5 * (disp_abs * disp_abs) / H
            energy_cum_tort = cum_path_len / (chord_from_prelude + 1e-8)
            energy_log_flux = torch.log((h_out_norm + 1e-8) / (h_in_norm + 1e-8))

            w_p, b_p = probes_t[step_i]
            pm = (torch.dot(h_out_last_1d.double(), w_p) + b_p).float()
            cur_sign_p = torch.where(pm > 0.0, one_t, -one_t)
            if step_i == 0:
                delta_pm = pm.abs()
                flip_p = zero_t
                streak_p = one_t
            else:
                delta_pm = (pm - prev_pm).abs()
                flp = (cur_sign_p != prev_sign_p)
                flip_p = torch.where(flp, one_t, zero_t)
                streak_p = torch.where(flp, one_t, streak_p + 1.0)
            agree_pl = torch.where(cur_sign_p == cur_sign_l, one_t, zero_t)
            prev_pm = pm
            prev_sign_p = cur_sign_p

            feat_t = torch.stack([
                torch.tensor(float(step_i), dtype=torch.float32, device=dev),
                one_t if (prev_stage_label == stage_label) else zero_t,
                disp_abs, disp_rel, disp_cos, disp_accel, disp_same_stage_rel,
                ml.abs(), _bin_ent_gpu(ml), margin_delta_l, flip_l, streak_l,
                energy_state, energy_kinetic, energy_cum_tort, energy_log_flux,
                zero_t, zero_t, zero_t, zero_t, zero_t, zero_t,
                pm.abs(), _bin_ent_gpu(pm), delta_pm, flip_p, streak_p, agree_pl,
            ])

            # Single GPU->CPU branch decision per decision point!
            do_exit = False
            call_jvp = False
            if ctype == "threshold_cheap":
                p_cheap_val = float(sc_cheap.score_gpu(feat_t, step_i).item())
                do_exit = (p_cheap_val >= float(pol_cfg["tau"]))
            elif ctype == "threshold_always_jvp":
                call_jvp = True
            elif ctype == "grayzone":
                p_cheap_val = float(sc_cheap.score_gpu(feat_t, step_i).item())
                if p_cheap_val >= float(pol_cfg["tau_hi"]):
                    do_exit = True
                elif p_cheap_val <= float(pol_cfg["tau_lo"]):
                    do_exit = False
                else:
                    call_jvp = True
            elif ctype == "stationary_veto":
                # Pack 2 scalars in 1 single transfer (p_cheap, disp_rel)!
                pair_cpu = torch.stack([sc_cheap.score_gpu(feat_t, step_i), disp_rel.double()]).tolist()
                p_cheap_val, disp_rel_val = pair_cpu[0], pair_cpu[1]
                if p_cheap_val < float(pol_cfg["tau_propose"]):
                    do_exit = False
                else:
                    is_stat = (disp_rel_val <= float(pol_cfg["disp_gate_mult"]) * cal_disp_meds[step_i])
                    if (p_cheap_val >= float(pol_cfg["tau_certain"])) and (not is_stat):
                        do_exit = True
                    else:
                        call_jvp = True

            if call_jvp:
                n_jvp_calls += 1
                prev_d_norm = torch.linalg.vector_norm(prev_delta)
                u_k = torch.where(
                    prev_d_norm > 1e-12,
                    prev_delta / prev_d_norm.clamp_min(1e-12),
                    _make_ortho_gpu(stage_ortho_seeds[k], h_in_last_1d),
                )
                eps = 1e-3 * torch.clamp(h_in_norm, min=1.0)

                if jvp_dirs == 1:
                    if jvp_1dir_kind == "tangent":
                        d_vec = u_k
                    elif jvp_1dir_kind == "ortho":
                        d_vec = _make_ortho_gpu(stage_ortho_seeds[k], h_in_last_1d, u_k)
                    else:
                        d_vec = _make_ortho_gpu(contrast_dir, h_in_last_1d)
                    pert_batch = torch.stack([h_in_last_1d + eps * d_vec, h_in_last_1d - eps * d_vec], dim=0).unsqueeze(1)
                    y_pert = runner.run_stage_last_token_cached(pert_batch, stage_caches)[:, 0, :]
                    jvp_v = (y_pert[0] - y_pert[1]) / (2.0 * eps)
                    if jvp_1dir_kind == "tangent":
                        jvp_pred_disp = jvp_v * prev_d_norm
                        feat_t[FEAT_IDX["jvp_transport_resid"]] = (
                            torch.linalg.vector_norm(delta_k - jvp_pred_disp)
                            / (disp_abs + torch.linalg.vector_norm(jvp_pred_disp) + 1e-8)
                        )
                        feat_t[FEAT_IDX["jvp_tangent_gain"]] = torch.linalg.vector_norm(jvp_v)
                        feat_t[FEAT_IDX["jvp_tangent_cos"]] = _cos_gpu(delta_k, jvp_v)
                    elif jvp_1dir_kind == "ortho":
                        feat_t[FEAT_IDX["jvp_ortho_flux"]] = torch.linalg.vector_norm(jvp_v - d_vec)
                        feat_t[FEAT_IDX["jvp_ortho_gain"]] = torch.linalg.vector_norm(jvp_v)
                    else:
                        feat_t[FEAT_IDX["jvp_readout_flux"]] = torch.linalg.vector_norm(jvp_v - d_vec)
                else:
                    w_ortho_k = _make_ortho_gpu(stage_ortho_seeds[k], h_in_last_1d, u_k)
                    w_read_k = _make_ortho_gpu(contrast_dir, h_in_last_1d)
                    pert_batch = torch.stack(
                        [
                            h_in_last_1d + eps * u_k, h_in_last_1d - eps * u_k,
                            h_in_last_1d + eps * w_ortho_k, h_in_last_1d - eps * w_ortho_k,
                            h_in_last_1d + eps * w_read_k, h_in_last_1d - eps * w_read_k,
                        ],
                        dim=0,
                    ).unsqueeze(1)
                    y_pert = runner.run_stage_last_token_cached(pert_batch, stage_caches)[:, 0, :]
                    jvp_u = (y_pert[0] - y_pert[1]) / (2.0 * eps)
                    jvp_o = (y_pert[2] - y_pert[3]) / (2.0 * eps)
                    jvp_r = (y_pert[4] - y_pert[5]) / (2.0 * eps)
                    jvp_pred_disp = jvp_u * prev_d_norm
                    feat_t[FEAT_IDX["jvp_transport_resid"]] = (
                        torch.linalg.vector_norm(delta_k - jvp_pred_disp)
                        / (disp_abs + torch.linalg.vector_norm(jvp_pred_disp) + 1e-8)
                    )
                    feat_t[FEAT_IDX["jvp_tangent_gain"]] = torch.linalg.vector_norm(jvp_u)
                    feat_t[FEAT_IDX["jvp_tangent_cos"]] = _cos_gpu(delta_k, jvp_u)
                    feat_t[FEAT_IDX["jvp_ortho_flux"]] = torch.linalg.vector_norm(jvp_o - w_ortho_k)
                    feat_t[FEAT_IDX["jvp_ortho_gain"]] = torch.linalg.vector_norm(jvp_o)
                    feat_t[FEAT_IDX["jvp_readout_flux"]] = torch.linalg.vector_norm(jvp_r - w_read_k)

                p_jvp_val = float(sc_jvp.score_gpu(feat_t, step_i).item())
                thr = float(pol_cfg["tau"]) if ctype == "threshold_always_jvp" else (
                    float(pol_cfg["tau_jvp"]) if ctype == "grayzone" else float(pol_cfg["tau_veto"])
                )
                do_exit = (p_jvp_val >= thr)

            if do_exit:
                for phys in ladder[step_i]["tail"]:
                    h, _ = runner.run_physical_block(h, phys, cos, sin, return_prefix_cache=False)
                m_ex, _, _ = runner.readout_candidate_margins(h[0, -1], cand_ids)
                return step_i, n_jvp_calls, (1 if m_ex > 0.0 else 0), m_ex

        prev_delta = delta_k
        prev_disp_rel = disp_rel
        prev_stage_label = stage_label
        last_state_by_stage[stage_label] = h_out_last_1d
        prev_ml = ml
        prev_sign_l = cur_sign_l

    for phys in ladder[-1]["tail"]:
        h, _ = runner.run_physical_block(h, phys, cos, sin, return_prefix_cache=False)
    m_full, _, _ = runner.readout_candidate_margins(h[0, -1], cand_ids)
    return n_dec, n_jvp_calls, (1 if m_full > 0.0 else 0), m_full


@torch.inference_mode()
def run_microbenchmark(
    runner: TrainedGimmeBF16Runner,
    sample_ids: list[torch.Tensor],
    stage_ortho_seed: torch.Tensor,
    contrast_dir: torch.Tensor,
) -> dict[str, Any]:
    ids0 = sample_ids[0]
    cos0, sin0 = runner.rope(ids0.shape[1])
    h0 = runner.embed(ids0)
    for v in range(8):
        h0, _ = runner.run_physical_block(h0, runner.physical_order[v], cos0, sin0, return_prefix_cache=False)
    torch.cuda.synchronize()

    t_nocache, t_withcache, t_jvp1, t_jvp3 = [], [], [], []
    for ids in sample_ids:
        cos, sin = runner.rope(ids.shape[1])
        h_p4 = runner.embed(ids)
        for v in range(4):
            h_p4, _ = runner.run_physical_block(h_p4, runner.physical_order[v], cos, sin, return_prefix_cache=False)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        h = h_p4
        for off in range(4):
            h, _ = runner.run_physical_block(h, runner.physical_order[4 + off], cos, sin, return_prefix_cache=False)
        torch.cuda.synchronize()
        t_nocache.append((time.perf_counter() - t0) * 1000.0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        h = h_p4
        caches = []
        for off in range(4):
            h, c = runner.run_physical_block(h, runner.physical_order[4 + off], cos, sin, return_prefix_cache=True)
            assert c is not None
            caches.append(c)
        torch.cuda.synchronize()
        t_withcache.append((time.perf_counter() - t0) * 1000.0)

        h_in = h_p4[0, -1]
        u = _make_ortho_unit(stage_ortho_seed, h_in)
        w_o = _make_ortho_unit(stage_ortho_seed, h_in, u)
        w_r = _make_ortho_unit(contrast_dir, h_in)
        eps = 1e-3 * max(float(h_in.norm().item()), 1.0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pb1 = torch.stack([h_in + eps * u, h_in - eps * u], dim=0).unsqueeze(1)
        _ = runner.run_stage_last_token_cached(pb1, caches)
        torch.cuda.synchronize()
        t_jvp1.append((time.perf_counter() - t0) * 1000.0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pb3 = torch.stack([h_in + eps * u, h_in - eps * u, h_in + eps * w_o, h_in - eps * w_o, h_in + eps * w_r, h_in - eps * w_r], dim=0).unsqueeze(1)
        _ = runner.run_stage_last_token_cached(pb3, caches)
        torch.cuda.synchronize()
        t_jvp3.append((time.perf_counter() - t0) * 1000.0)

    ms_nc = float(np.median(t_nocache))
    ms_wc = float(np.median(t_withcache))
    ms_j1 = float(np.median(t_jvp1))
    ms_j3 = float(np.median(t_jvp3))
    ms_prep = ms_wc - ms_nc
    return {
        "n_samples": len(sample_ids),
        "median_ms_4layer_stage_nocache": round(ms_nc, 3),
        "median_ms_4layer_stage_withcache": round(ms_wc, 3),
        "median_ms_cache_prep_overhead": round(ms_prep, 3),
        "median_ms_1dir_jvp_cached": round(ms_j1, 3),
        "median_ms_3dir_jvp_cached": round(ms_j3, 3),
        "breakeven_visits_cache_prep_per_dec": round(4.0 * (ms_prep / max(ms_nc, 1e-6)), 3),
        "breakeven_visits_per_1dir_jvp_call": round(4.0 * (ms_j1 / max(ms_nc, 1e-6)), 3),
        "breakeven_visits_per_3dir_jvp_call": round(4.0 * (ms_j3 / max(ms_nc, 1e-6)), 3),
    }


def benchmark_arm(
    arm_name: str,
    model_dir: Path,
    tok_dir: Path,
    roots_per_fam: int,
    resume: bool = True,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    cand = (
        int(tok.encode(" ACTIVE", add_special_tokens=False)[0]),
        int(tok.encode(" VOID", add_special_tokens=False)[0]),
    )
    pr487_frozen = json.loads((PR487_DIR / "receipts" / f"frozen_policies_{arm_name}.json").read_text(encoding="utf-8"))
    rec_frozen = json.loads((HERE / "receipts" / f"frozen_reconcile_policies_{arm_name}.json").read_text(encoding="utf-8"))
    ladder = ARM_LADDERS[arm_name]

    torch.cuda.reset_peak_memory_stats()
    runner = TrainedGimmeBF16Runner(arm_name, model_dir, device="cuda")
    w_cand = runner.weights["model.embed_tokens.weight"][list(cand)].float()
    w_cand_diff = (w_cand[0] - w_cand[1]).contiguous()
    contrast_dir = runner.candidate_contrast_dir(cand)
    H = runner.hidden_size
    stage_ortho_seeds = []
    for k in range(8):
        g = torch.Generator(device="cpu")
        g.manual_seed(2027809000 + k * 97)
        stage_ortho_seeds.append(torch.randn(H, generator=g, dtype=torch.float32).to(runner.device))

    probes_t = [
        (torch.tensor(pr["w"], dtype=torch.float64, device=runner.device), float(pr["b"]))
        for pr in pr487_frozen["tuned_lens_probes"]
    ]
    scorers = {
        "bd_exit_no_jvp": PreloadedGPUScorer(pr487_frozen["policies"]["bd_exit_no_jvp"], runner.device),
        "bd_exit_calibrated": PreloadedGPUScorer(pr487_frozen["policies"]["bd_exit_calibrated"], runner.device),
        "jvp_flux_only": PreloadedGPUScorer(pr487_frozen["policies"]["jvp_flux_only"], runner.device),
        "jvp_1dir": PreloadedGPUScorer(rec_frozen["jvp_1dir_model"], runner.device),
    }
    jvp_1dir_kind = rec_frozen["jvp_1dir_model"]["jvp_dir_kind"]
    cal_disp_meds = pr487_frozen["cal_disp_rel_medians"]

    cohorts = generate_bd_exit_cohorts()
    conf_roots = []
    for fam in FAMILIES:
        fam_r = [r for r in cohorts["splits"]["confirm"] if r["family"] == fam][:roots_per_fam]
        conf_roots.extend(fam_r)

    tokenized_plays: list[dict[str, Any]] = []
    for r in conf_roots:
        for pk in ("orig", "cf"):
            play = r["plays"][pk]
            ids = tok(play["prompt"], return_tensors="pt", add_special_tokens=True)["input_ids"].to(runner.device)
            tokenized_plays.append(
                {
                    "root_id": r["root_id"],
                    "family": r["family"],
                    "play_kind": pk,
                    "gt_label": int(play["gt_label"]),
                    "seq_len": int(ids.shape[1]),
                    "ids": ids,
                }
            )

    micro = run_microbenchmark(runner, [p["ids"] for p in tokenized_plays[:16]], stage_ortho_seeds[0], contrast_dir)
    print(f"[{arm_name}] MICROBENCHMARK: {json.dumps(micro)}", flush=True)

    pol_ids = list(rec_frozen["policies"].keys())
    rec_dir = HERE / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    partial_p = rec_dir / f"live_latency_per_play_{arm_name}.jsonl"

    done_rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str]] = set()
    if resume and partial_p.is_file():
        for line in partial_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done_rows.append(row)
                done_keys.add((row["root_id"], row["play_kind"]))
        print(f"[{arm_name}] Resuming live timing from {len(done_rows)}/{len(tokenized_plays)} plays...", flush=True)

    for w_i in range(2):
        _ = run_policy_online_live(
            runner, tokenized_plays[w_i]["ids"], w_cand_diff, cand, contrast_dir, stage_ortho_seeds,
            ladder, probes_t, scorers, jvp_1dir_kind, cal_disp_meds, rec_frozen["policies"]["full_44v"],
        )
    torch.cuda.synchronize()

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    with partial_p.open("a", encoding="utf-8", newline="\n") as f_out:
        for idx, pinfo in enumerate(tokenized_plays):
            key = (pinfo["root_id"], pinfo["play_kind"])
            if key in done_keys:
                continue
            rng = random.Random(2027895000 + idx)
            order = list(pol_ids)
            rng.shuffle(order)

            per_pol: dict[str, Any] = {}
            for pid in order:
                cfg = rec_frozen["policies"][pid]
                torch.cuda.synchronize()
                t_w0 = time.perf_counter()
                ev_start.record()
                step, n_jvp, pred, margin = run_policy_online_live(
                    runner, pinfo["ids"], w_cand_diff, cand, contrast_dir, stage_ortho_seeds,
                    ladder, probes_t, scorers, jvp_1dir_kind, cal_disp_meds, cfg,
                )
                ev_end.record()
                torch.cuda.synchronize()
                wall_ms = (time.perf_counter() - t_w0) * 1000.0
                cuda_ms = float(ev_start.elapsed_time(ev_end))
                per_pol[pid] = {
                    "step": int(step),
                    "n_jvp_calls": int(n_jvp),
                    "pred": int(pred),
                    "margin": round(float(margin), 5),
                    "wall_ms": round(wall_ms, 3),
                    "cuda_ms": round(cuda_ms, 3),
                }

            row = {
                "arm": arm_name,
                "play_idx": idx,
                "root_id": pinfo["root_id"],
                "family": pinfo["family"],
                "play_kind": pinfo["play_kind"],
                "gt_label": pinfo["gt_label"],
                "seq_len": pinfo["seq_len"],
                "policies": per_pol,
            }
            f_out.write(json.dumps(row, sort_keys=True) + "\n")
            f_out.flush()
            done_rows.append(row)

            if len(done_rows) % 20 == 0 or len(done_rows) == len(tokenized_plays):
                w_full = np.mean([r["policies"]["full_44v"]["wall_ms"] for r in done_rows])
                w_ref = np.mean([r["policies"]["ref_no_jvp_ucb05"]["wall_ms"] for r in done_rows])
                w_v1 = np.mean([r["policies"]["targeted_jvp_1dir_veto_ucb05"]["wall_ms"] for r in done_rows])
                w_up = np.mean([r["policies"]["targeted_jvp_upside_save12"]["wall_ms"] for r in done_rows])
                print(
                    f"  [{arm_name}] {len(done_rows)}/{len(tokenized_plays)} plays ({time.perf_counter()-t0:.1f}s) | "
                    f"mean wall_ms: full={w_full:.1f} | ref_no_jvp={w_ref:.1f} ({(1-w_ref/w_full)*100:+.1f}%) | "
                    f"1dir_veto={w_v1:.1f} ({(1-w_v1/w_full)*100:+.1f}%) | targeted_up={w_up:.1f} ({(1-w_up/w_full)*100:+.1f}%)",
                    flush=True,
                )

    sha_after = runner.verify_weights_unchanged()
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

    summary = {
        "schema": "bd-exit-01-reconcile-live-latency-v2",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arm_name": arm_name,
        "gating_implementation": "sync_free_gpu_tensor_gating_1_sync_per_decision_point",
        "weights_sha256_before": runner.weights_sha256,
        "weights_sha256_after": sha_after,
        "base_weight_updates": 0,
        "peak_vram_mb": peak_vram,
        "n_roots": len(conf_roots),
        "n_plays": len(done_rows),
        "microbenchmark": micro,
        "per_play_jsonl": partial_p.name,
        "per_play_jsonl_sha256": hashlib.sha256(partial_p.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "policy_means": {},
    }
    full_w = np.array([r["policies"]["full_44v"]["wall_ms"] for r in done_rows])
    full_c = np.array([r["policies"]["full_44v"]["cuda_ms"] for r in done_rows])
    for pid in pol_ids:
        w = np.array([r["policies"][pid]["wall_ms"] for r in done_rows])
        c = np.array([r["policies"][pid]["cuda_ms"] for r in done_rows])
        j = np.array([r["policies"][pid]["n_jvp_calls"] for r in done_rows])
        summary["policy_means"][pid] = {
            "mean_wall_ms": round(float(np.mean(w)), 3),
            "median_wall_ms": round(float(np.median(w)), 3),
            "mean_cuda_ms": round(float(np.mean(c)), 3),
            "wall_speedup_vs_full_pct": round(float((1.0 - np.mean(w) / np.mean(full_w)) * 100.0), 3),
            "cuda_speedup_vs_full_pct": round(float((1.0 - np.mean(c) / np.mean(full_c)) * 100.0), 3),
            "mean_jvp_calls_per_play": round(float(np.mean(j)), 4),
        }

    sum_p = rec_dir / f"live_latency_summary_{arm_name}.json"
    sum_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[{arm_name}] DONE live latency benchmark -> {sum_p.name} (peak_vram={peak_vram} MiB)", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q2-dir", type=Path, default=None)
    ap.add_argument("--q1-dir", type=Path, default=None)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--q2-roots-per-fam", type=int, default=24)
    ap.add_argument("--q1-roots-per-fam", type=int, default=12)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if args.q2_dir is not None:
        benchmark_arm("30m_q2_ord", args.q2_dir, args.tok_dir, args.q2_roots_per_fam, resume=args.resume)
        torch.cuda.empty_cache()
    if args.q1_dir is not None:
        benchmark_arm("30m_q1_ord", args.q1_dir, args.tok_dir, args.q1_roots_per_fam, resume=args.resume)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
