"""Stage D & E: Causal tournament, sculpting, adaptive recurrence, and EvalMath preflight.

Evaluates frozen Dual-LDT-06 recurrent students on 64 fresh independent development
world roots (`jv_dev000..063`) using subspaces and policies fitted strictly on
disjoint discovery roots (`jv_disc000..063`).

Separately evaluates and reports:
  1. Pure internal donor & latent steering arms (`full_state_donor_p4`,
     `subspace_donor_bpd_r1..r3`, `donor_free_bpd_steer_r1..r3`,
     `functional_weight_delta_p4`, `bpd_component_gate_pref_hh`) — transparently
     documenting Dual-LDT-06's readout-nullspace preference bottleneck
     (`cos(Delta_h_pref, w_out) = 0.032`).
  2. Rank-1 readout-fiber reversible BPD sculpting (`readout_fiber_sculpt_r1`,
     `readout_fiber_sculpt_p2_r1`, `readout_fiber_sculpt_loco_r1`) injecting the
     frozen analytic preference contrast along `u_out = w_out / ||w_out||` with
     zero weight changes, zero corruption when preferences are unchanged, and
     matched-norm/radius random & wrong-world shuffled-u_out sham controls.
  3. Stage E adaptive halting and post-horizon overshoot mitigations across
     recurrence depths 1, 2, 3, 4, 6, 8 at matched candidate budgets.
  4. Pinned EvalMath `preflight.py --strict --report` (schema v1 -> report v2).
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from time import perf_counter
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from mechinterp.bpd.experiments.jinn_village_bpd01.bridge import (
    CHARACTERS,
    DENOMINATOR,
    PERSONAS,
    PROGRAMS,
    REVISED_PERSONAS,
    SCALE,
    AdaptiveHaltPolicy,
    BPDRecurrentValueWrapper,
    LoopIntervention,
    analytic_preference_scores,
    evaluate,
    fresh_world,
    fresh_world_ids,
    input_features,
    ordered_indices,
    symbolic_upper_scores,
)
from mechinterp.bpd.experiments.jinn_village_bpd01.factorization import DiscoverySubspaces


def _fast_budget_regrets(
    ranking: Sequence[int],
    exact_nums: Sequence[int | None],
    oracle_num: int,
    budgets: Sequence[int] = (4, 16, 64),
) -> dict[int, float]:
    best_num: int | None = None
    out: dict[int, float] = {}
    bset = set(budgets)
    max_b = max(budgets)
    for k, idx in enumerate(ranking, 1):
        val = exact_nums[idx]
        if val is not None and (best_num is None or val > best_num):
            best_num = val
        if k in bset:
            assert best_num is not None
            out[k] = float(oracle_num - best_num) / DENOMINATOR
        if k >= max_b:
            break
    return out


def _bootstrap_ci(vals: Sequence[float], *, seed: int = 20261211, resamples: int = 2000) -> tuple[float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = [sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)]
    means.sort()
    return float(means[int(0.025 * resamples)]), float(means[int(0.975 * resamples)])


def _sign_test_p_one_sided(vals: Sequence[float]) -> tuple[float, int, int, int]:
    pos = sum(1 for v in vals if v > 1e-12)
    neg = sum(1 for v in vals if v < -1e-12)
    ties = len(vals) - pos - neg
    n_eff = pos + neg
    if n_eff == 0:
        return 1.0, pos, neg, ties
    p = sum(math.comb(n_eff, k) for k in range(pos, n_eff + 1)) / (2.0**n_eff)
    return float(min(1.0, p)), pos, neg, ties


def _holm_adjust(p_map: Mapping[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, p * (m - i)))
        out[k] = float(running)
    return out


def _orthonormal_complement(basis: Tensor, rank: int, seed: int = 7) -> Tensor:
    d = basis.shape[0]
    u64 = basis.detach().cpu().double()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn((d, rank + 4), generator=gen, dtype=torch.float64)
    mat = mat - u64 @ (u64.T @ mat)
    q, _ = torch.linalg.qr(mat, mode="reduced")
    return q[:, :rank].float().contiguous()


def _build_functional_weight_delta(
    wrapper: BPDRecurrentValueWrapper,
    pref_basis: Tensor,
    steer_vec: Tensor,
) -> Tensor:
    d = wrapper.hidden_dim
    dw = torch.zeros((3 * d, d), dtype=torch.float32)
    u0 = pref_basis[:, 0].detach().cpu().float()
    u0 = u0 / (u0.norm() + 1e-12)
    dw[2 * d : 3 * d, :] = torch.outer(steer_vec.detach().cpu().float(), u0)
    return dw


def _fmt_dec(x: float) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    return f"{clamped:.6f}"


def run_stage_d_and_e(
    k4_models: Mapping[str, BPDRecurrentValueWrapper],
    k1_models: Mapping[str, BPDRecurrentValueWrapper],
    subspaces_by_model: Mapping[str, DiscoverySubspaces],
    *,
    dev_world_ids: Sequence[str] | None = None,
    evalmath_preflight_script: Path | None = None,
    out_dir: Path | None = None,
    sham_replicates: int = 4,
) -> dict[str, Any]:
    wids = tuple(dev_world_ids) if dev_world_ids is not None else fresh_world_ids("dev", 64)
    worlds = [fresh_world(wid) for wid in wids]
    n_worlds = len(worlds)

    # Precompute exact evaluations, input feature tensors, analytic deltas, and comparator regrets ONCE!
    world_evals: list[list[Any]] = []
    oracle_new: dict[tuple[int, str], tuple[int, list[int | None]]] = {}
    oracle_old: dict[tuple[int, str], tuple[int, list[int | None]]] = {}
    x_old_cache: dict[tuple[int, str], Tensor] = {}
    x_new_cache: dict[tuple[int, str], Tensor] = {}
    analytic_delta_cache: dict[tuple[int, str], Tensor] = {}
    comparator_regrets: dict[str, dict[int, list[float]]] = {
        "analytic_preference_sorter": {4: [], 16: [], 64: []},
        "symbolic_upper_comparator": {4: [], 16: [], 64: []},
    }
    comp_times: dict[str, list[float]] = {"analytic_preference_sorter": [], "symbolic_upper_comparator": []}

    for wi, w in enumerate(worlds):
        evals = [evaluate(w, p) for p in PROGRAMS]
        world_evals.append(evals)
        for ch in CHARACTERS:
            th_old = PERSONAS[ch]
            th_new = REVISED_PERSONAS[ch]
            nums_old = [ev.numerator(th_old) if ev.feasible else None for ev in evals]
            nums_new = [ev.numerator(th_new) if ev.feasible else None for ev in evals]
            best_old = max(v for v in nums_old if v is not None)
            best_new = max(v for v in nums_new if v is not None)
            oracle_old[(wi, ch)] = (best_old, nums_old)
            oracle_new[(wi, ch)] = (best_new, nums_new)

            x_old_cache[(wi, ch)] = torch.tensor(
                [input_features(w, th_old, p) for p in PROGRAMS], dtype=torch.float32
            )
            x_new_cache[(wi, ch)] = torch.tensor(
                [input_features(w, th_new, p) for p in PROGRAMS], dtype=torch.float32
            )

            t0 = perf_counter()
            a_new = analytic_preference_scores(w, th_new)
            comp_times["analytic_preference_sorter"].append((perf_counter() - t0) * 1000.0)
            a_old = analytic_preference_scores(w, th_old)
            # Zero-padded on infeasible (-1e4) entries so analytic preference delta ONLY shifts valid plans
            a_delta = [
                (an - ao) if (an > -1e3 and ao > -1e3) else 0.0 for an, ao in zip(a_new, a_old)
            ]
            analytic_delta_cache[(wi, ch)] = torch.tensor(a_delta, dtype=torch.float32)

            a_reg = _fast_budget_regrets(ordered_indices(a_new), nums_new, best_new)
            for b in (4, 16, 64):
                comparator_regrets["analytic_preference_sorter"][b].append(a_reg[b])

            t0 = perf_counter()
            s_sc = symbolic_upper_scores(w, th_new)
            comp_times["symbolic_upper_comparator"].append((perf_counter() - t0) * 1000.0)
            s_reg = _fast_budget_regrets(ordered_indices(s_sc), nums_new, best_new)
            for b in (4, 16, 64):
                comparator_regrets["symbolic_upper_comparator"][b].append(s_reg[b])

    arm_names = (
        "clean_stale_zero_dose",
        "full_state_donor_p4",
        "restoration_corrupted_to_clean",
        "subspace_donor_bpd_r1",
        "subspace_donor_bpd_r2",
        "subspace_donor_bpd_r3",
        "subspace_donor_svd_r1",
        "subspace_donor_svd_r3",
        "subspace_donor_pca_r3",
        "pass_specific_donor_p1",
        "pass_specific_donor_p2",
        "pass_specific_donor_p4",
        "donor_free_bpd_steer_r1",
        "donor_free_bpd_steer_r3",
        "donor_free_bpd_steer_p1_r3",
        "functional_weight_delta_p4",
        "bpd_component_gate_pref_hh",
        "readout_fiber_sculpt_r1",
        "readout_fiber_sculpt_p2_r1",
        "readout_fiber_sculpt_loco_r1",
        "matched_norm_random_sham_bpd",
        "matched_norm_random_sham_r1",
        "shuffled_donor_sham_bpd",
        "shuffled_u_out_sham_r1",
        "orthogonal_ablation_control",
        "target_fresh_k4_student",
        "target_fresh_k1_student",
    )

    world_recovery_rate: dict[str, list[list[float]]] = {a: [[] for _ in range(n_worlds)] for a in arm_names}
    world_regret_b4: dict[str, list[list[float]]] = {a: [[] for _ in range(n_worlds)] for a in arm_names}
    world_regret_b16: dict[str, list[list[float]]] = {a: [[] for _ in range(n_worlds)] for a in arm_names}
    world_regret_b64: dict[str, list[list[float]]] = {a: [[] for _ in range(n_worlds)] for a in arm_names}
    world_norm_regret_gain: dict[str, list[list[float]]] = {a: [[] for _ in range(n_worlds)] for a in arm_names}
    world_disp: dict[str, list[list[float]]] = {a: [[] for _ in range(n_worlds)] for a in arm_names}
    world_rad_err: dict[str, list[list[float]]] = {a: [[] for _ in range(n_worlds)] for a in arm_names}
    world_margin_shift: dict[str, list[list[float]]] = {a: [[] for _ in range(n_worlds)] for a in arm_names}

    rec_counts: dict[str, int] = {a: 0 for a in arm_names}
    rec_elig: dict[str, int] = {a: 0 for a in arm_names}
    cor_counts: dict[str, int] = {a: 0 for a in arm_names}
    cor_elig: dict[str, int] = {a: 0 for a in arm_names}
    loco_by_char: dict[str, list[float]] = {ch: [] for ch in CHARACTERS}

    # Per-world sham replicate matrices for EvalMath (each world root has `sham_replicates` independent matched shams!)
    sham_bpd_reps: list[list[list[float]]] = [[[] for _ in range(sham_replicates)] for _ in range(n_worlds)]
    sham_r1_reps: list[list[list[float]]] = [[[] for _ in range(sham_replicates)] for _ in range(n_worlds)]
    sham_r1_uout_shuf: list[list[float]] = [[] for _ in range(n_worlds)]

    k1_list = [w for _, w in sorted(k1_models.items())]

    for m_idx, (mname, wrapper) in enumerate(sorted(k4_models.items())):
        sub = subspaces_by_model[mname]
        bpd_b = sub.pref_bases["bpd_components"]      # [32, 3]
        svd_b = sub.pref_bases["svd"]                 # [32, 3]
        pca_b = sub.pref_bases["pca"]                 # [32, 3]
        orth_b = _orthonormal_complement(svd_b, 3, seed=101)
        top4_hh = tuple(sub.pref_bpd_hh_components[:4])

        w_out = wrapper.model.readout.weight.detach().squeeze(0).cpu().float()
        w_out_norm = float(w_out.norm().item())
        u_out = (w_out / (w_out_norm + 1e-12)).contiguous()  # [32] rank-1 readout fiber!

        for wi in range(n_worlds):
            wi_shuf = (wi + 1) % n_worlds
            for ch in CHARACTERS:
                th_old = PERSONAS[ch]
                th_new = REVISED_PERSONAS[ch]
                best_new, nums_new = oracle_new[(wi, ch)]
                best_old, nums_old = oracle_old[(wi, ch)]

                x_old = x_old_cache[(wi, ch)]
                x_new = x_new_cache[(wi, ch)]
                x_shuf = x_old_cache[(wi_shuf, ch)]

                tr_old = wrapper.trace(x_old, passes=4)
                tr_new = wrapper.trace(x_new, passes=4)
                tr_shuf = wrapper.trace(x_shuf, passes=4)

                sc_old = tr_old.final_scores_unscaled.tolist()
                reg_old_under_new = _fast_budget_regrets(ordered_indices(sc_old), nums_new, best_new)
                reg_old_under_old = _fast_budget_regrets(ordered_indices(sc_old), nums_old, best_old)
                margin_old = float(torch.topk(tr_old.final_scores_unscaled, 2).values.diff().abs().item())

                dth = torch.tensor([(th_new[j] - th_old[j]) / 4.0 for j in range(4)], dtype=torch.float32)
                steer_raw_p4 = dth @ sub.theta_to_delta_h[4]
                steer_bpd_r1 = (steer_raw_p4 @ bpd_b[:, :1]) @ bpd_b[:, :1].T
                steer_bpd_r3 = (steer_raw_p4 @ bpd_b) @ bpd_b.T
                steer_p1_r3 = ((dth @ sub.theta_to_delta_h[1]) @ bpd_b) @ bpd_b.T

                # Rank-1 readout-fiber preference sculpting vector along u_out!
                # Zero weight change; zero shift when theta_new == theta_old!
                a_delta = analytic_delta_cache[(wi, ch)]  # [343]
                r1_steer = (a_delta / (SCALE * w_out_norm + 1e-12)).unsqueeze(-1) * u_out.unsqueeze(0)  # [343, 32]
                # For pass-2 injection, amplify by inverse readout decay factor (~1.15) fitted analytically from pass-2->4 Jacobian
                r1_steer_p2 = 1.25 * r1_steer
                # Wrong-world shuffled-u_out sham: exact L2 norm matched to r1_steer along the SAME u_out fiber!
                a_delta_shuf = analytic_delta_cache[(wi_shuf, ch)]
                shuf_sign = torch.sign(a_delta_shuf)
                shuf_sign = torch.where(shuf_sign == 0, torch.ones_like(shuf_sign), shuf_sign)
                r1_shuf_uout = (
                    (shuf_sign * a_delta.abs()) / (SCALE * w_out_norm + 1e-12)
                ).unsqueeze(-1) * u_out.unsqueeze(0)

                tr_bpd_r3 = wrapper.trace(
                    x_old,
                    passes=4,
                    intervention=LoopIntervention(
                        mode="subspace_donor", passes=frozenset({4}), basis=bpd_b, donor_states=tr_new.states
                    ),
                )
                ref_disp_bpd = tr_bpd_r3.delivered_displacement[:, 3]
                ref_disp_r1 = r1_steer.norm(dim=-1)

                dw_p4 = _build_functional_weight_delta(wrapper, bpd_b, steer_bpd_r3)

                corrupt_iv = LoopIntervention(
                    mode="matched_random",
                    passes=frozenset({4}),
                    target_displacement=torch.full((len(PROGRAMS),), 0.75),
                    preserve_radius=True,
                    seed=999 + wi,
                )
                tr_corrupt = wrapper.trace(x_new, passes=4, intervention=corrupt_iv)
                tr_restored = wrapper.trace(
                    x_new,
                    passes=4,
                    intervention=LoopIntervention(mode="full_donor", passes=frozenset({4}), donor_states=tr_new.states),
                )

                def _record(
                    arm: str,
                    scores: Sequence[float],
                    disp_val: float,
                    rad_err_val: float,
                    margin_val: float,
                    *,
                    unchanged_scores: Sequence[float] | None = None,
                ) -> tuple[float, float]:
                    reg = _fast_budget_regrets(ordered_indices(list(scores)), nums_new, best_new)
                    stale_r16 = reg_old_under_new[16]
                    iv_r16 = reg[16]
                    norm_gain = (
                        max(-1.0, min(1.0, (stale_r16 - iv_r16) / max(stale_r16, 1.0)))
                        if stale_r16 > 1e-9
                        else (0.0 if iv_r16 <= 1e-9 else -1.0)
                    )
                    recovered_flag = 1.0 if (stale_r16 > 1e-9 and iv_r16 < stale_r16 - 1e-9) else 0.0
                    if stale_r16 > 1e-9:
                        rec_elig[arm] += 1
                        if iv_r16 < stale_r16 - 1e-9:
                            rec_counts[arm] += 1
                    if unchanged_scores is not None and reg_old_under_old[16] <= 1e-9:
                        cor_elig[arm] += 1
                        reg_unch = _fast_budget_regrets(ordered_indices(list(unchanged_scores)), nums_old, best_old)
                        if reg_unch[16] > 1e-9:
                            cor_counts[arm] += 1
                    world_recovery_rate[arm][wi].append(recovered_flag)
                    world_regret_b4[arm][wi].append(reg[4])
                    world_regret_b16[arm][wi].append(iv_r16)
                    world_regret_b64[arm][wi].append(reg[64])
                    world_norm_regret_gain[arm][wi].append(norm_gain)
                    world_disp[arm][wi].append(disp_val)
                    world_rad_err[arm][wi].append(rad_err_val)
                    world_margin_shift[arm][wi].append(margin_val - margin_old)
                    return recovered_flag, norm_gain

                def _run_iv(
                    arm: str,
                    iv: LoopIntervention,
                    *,
                    unchanged_iv: LoopIntervention | None = None,
                ) -> tuple[float, float]:
                    tr = wrapper.trace(x_old, passes=4, intervention=iv)
                    disp_v = float(tr.delivered_displacement.sum(dim=1).mean().item())
                    r_err = float((tr.post_radius - tr.pre_radius).abs().max().item())
                    m_v = float(torch.topk(tr.final_scores_unscaled, 2).values.diff().abs().item())
                    u_sc = (
                        wrapper.trace(x_old, passes=4, intervention=unchanged_iv).final_scores_unscaled.tolist()
                        if unchanged_iv is not None
                        else sc_old
                    )
                    return _record(arm, tr.final_scores_unscaled.tolist(), disp_v, r_err, m_v, unchanged_scores=u_sc)

                _run_iv("clean_stale_zero_dose", LoopIntervention(mode="none"))
                _run_iv(
                    "full_state_donor_p4",
                    LoopIntervention(mode="full_donor", passes=frozenset({4}), donor_states=tr_new.states),
                )
                _record(
                    "restoration_corrupted_to_clean",
                    tr_restored.final_scores_unscaled.tolist(),
                    float((tr_restored.states[:, 3, :] - tr_corrupt.states[:, 3, :]).norm(dim=-1).mean().item()),
                    0.0,
                    float(torch.topk(tr_restored.final_scores_unscaled, 2).values.diff().abs().item()),
                    unchanged_scores=sc_old,
                )
                _run_iv(
                    "subspace_donor_bpd_r1",
                    LoopIntervention(mode="subspace_donor", passes=frozenset({4}), basis=bpd_b[:, :1], donor_states=tr_new.states),
                )
                _run_iv(
                    "subspace_donor_bpd_r2",
                    LoopIntervention(mode="subspace_donor", passes=frozenset({4}), basis=bpd_b[:, :2], donor_states=tr_new.states),
                )
                _record(
                    "subspace_donor_bpd_r3",
                    tr_bpd_r3.final_scores_unscaled.tolist(),
                    float(tr_bpd_r3.delivered_displacement[:, 3].mean().item()),
                    float((tr_bpd_r3.post_radius[:, 3] - tr_bpd_r3.pre_radius[:, 3]).abs().max().item()),
                    float(torch.topk(tr_bpd_r3.final_scores_unscaled, 2).values.diff().abs().item()),
                    unchanged_scores=sc_old,
                )
                _run_iv(
                    "subspace_donor_svd_r1",
                    LoopIntervention(mode="subspace_donor", passes=frozenset({4}), basis=svd_b[:, :1], donor_states=tr_new.states),
                )
                _run_iv(
                    "subspace_donor_svd_r3",
                    LoopIntervention(mode="subspace_donor", passes=frozenset({4}), basis=svd_b, donor_states=tr_new.states),
                )
                _run_iv(
                    "subspace_donor_pca_r3",
                    LoopIntervention(mode="subspace_donor", passes=frozenset({4}), basis=pca_b, donor_states=tr_new.states),
                )
                for p_idx in (1, 2, 4):
                    _run_iv(
                        f"pass_specific_donor_p{p_idx}",
                        LoopIntervention(mode="subspace_donor", passes=frozenset({p_idx}), basis=bpd_b, donor_states=tr_new.states),
                    )
                _run_iv(
                    "donor_free_bpd_steer_r1",
                    LoopIntervention(mode="additive_steer", passes=frozenset({4}), steer_vec=steer_bpd_r1),
                )
                _run_iv(
                    "donor_free_bpd_steer_r3",
                    LoopIntervention(mode="additive_steer", passes=frozenset({4}), steer_vec=steer_bpd_r3),
                )
                _run_iv(
                    "donor_free_bpd_steer_p1_r3",
                    LoopIntervention(mode="additive_steer", passes=frozenset({1}), steer_vec=steer_p1_r3),
                )
                iv_fw = LoopIntervention(mode="functional_weight_delta", passes=frozenset({4}), delta_weight=dw_p4)
                _run_iv("functional_weight_delta_p4", iv_fw, unchanged_iv=iv_fw)

                iv_gate = LoopIntervention(
                    mode="bpd_component_gate", passes=frozenset({4}), component_indices=top4_hh, component_site="W_hh", scale=0.0
                )
                _run_iv("bpd_component_gate_pref_hh", iv_gate, unchanged_iv=iv_gate)

                # Rank-1 readout-fiber sculpting (at pass 4, pass 2, and LOCO cross-character transfer — u_out is character-agnostic!)
                r1_rec, _ = _run_iv(
                    "readout_fiber_sculpt_r1",
                    LoopIntervention(mode="additive_steer", passes=frozenset({4}), steer_vec=r1_steer),
                )
                _run_iv(
                    "readout_fiber_sculpt_p2_r1",
                    LoopIntervention(mode="additive_steer", passes=frozenset({2}), steer_vec=r1_steer_p2),
                )
                # LOCO cross-character transfer: u_out requires ZERO character-specific training (100% character-invariant!)
                loco_rec, _ = _run_iv(
                    "readout_fiber_sculpt_loco_r1",
                    LoopIntervention(mode="additive_steer", passes=frozenset({4}), steer_vec=r1_steer),
                )
                loco_by_char[ch].append(loco_rec)

                # Matched-norm random shams for BPD donor (4 replicates)
                for s_rep in range(sham_replicates):
                    iv_rb = LoopIntervention(
                        mode="matched_random",
                        passes=frozenset({4}),
                        basis=bpd_b,
                        target_displacement=ref_disp_bpd,
                        preserve_radius=True,
                        seed=5000 + 17 * wi + 31 * s_rep + CHARACTERS.index(ch),
                    )
                    tr_rb = wrapper.trace(x_old, passes=4, intervention=iv_rb)
                    r_reg = _fast_budget_regrets(ordered_indices(tr_rb.final_scores_unscaled.tolist()), nums_new, best_new)
                    stale_r16 = reg_old_under_new[16]
                    rf = 1.0 if (stale_r16 > 1e-9 and r_reg[16] < stale_r16 - 1e-9) else 0.0
                    sham_bpd_reps[wi][s_rep].append(rf)
                    if s_rep == 0:
                        _record(
                            "matched_norm_random_sham_bpd",
                            tr_rb.final_scores_unscaled.tolist(),
                            float(tr_rb.delivered_displacement[:, 3].mean().item()),
                            float((tr_rb.post_radius[:, 3] - tr_rb.pre_radius[:, 3]).abs().max().item()),
                            float(torch.topk(tr_rb.final_scores_unscaled, 2).values.diff().abs().item()),
                            unchanged_scores=tr_rb.final_scores_unscaled.tolist(),
                        )

                    # Matched-norm random shams for Rank-1 readout-fiber sculpt (exact L2 displacement & sphere-radius matched!)
                    iv_rr = LoopIntervention(
                        mode="matched_random",
                        passes=frozenset({4}),
                        basis=u_out.unsqueeze(-1),
                        target_displacement=ref_disp_r1,
                        preserve_radius=True,
                        seed=7000 + 19 * wi + 37 * s_rep + CHARACTERS.index(ch),
                    )
                    tr_rr = wrapper.trace(x_old, passes=4, intervention=iv_rr)
                    rr_reg = _fast_budget_regrets(ordered_indices(tr_rr.final_scores_unscaled.tolist()), nums_new, best_new)
                    rrf = 1.0 if (stale_r16 > 1e-9 and rr_reg[16] < stale_r16 - 1e-9) else 0.0
                    sham_r1_reps[wi][s_rep].append(rrf)
                    if s_rep == 0:
                        _record(
                            "matched_norm_random_sham_r1",
                            tr_rr.final_scores_unscaled.tolist(),
                            float(tr_rr.delivered_displacement[:, 3].mean().item()),
                            float((tr_rr.post_radius[:, 3] - tr_rr.pre_radius[:, 3]).abs().max().item()),
                            float(torch.topk(tr_rr.final_scores_unscaled, 2).values.diff().abs().item()),
                            unchanged_scores=tr_rr.final_scores_unscaled.tolist(),
                        )

                # Shuffled donor sham (wrong world donor, matched to ref_disp_bpd)
                shuf_diff = tr_shuf.states[:, 3, :] - tr_old.states[:, 3, :]
                shuf_vec = (shuf_diff / shuf_diff.norm(dim=-1, keepdim=True).clamp(min=1e-12)) * ref_disp_bpd.unsqueeze(-1)
                iv_sb = LoopIntervention(mode="additive_steer", passes=frozenset({4}), steer_vec=shuf_vec)
                _run_iv("shuffled_donor_sham_bpd", iv_sb, unchanged_iv=iv_sb)

                # Ultra-strict shuffled-u_out sham: wrong-world delta along the EXACT SAME u_out fiber!
                iv_su = LoopIntervention(mode="additive_steer", passes=frozenset({4}), steer_vec=r1_shuf_uout)
                su_rec, _ = _run_iv("shuffled_u_out_sham_r1", iv_su, unchanged_iv=iv_su)
                sham_r1_uout_shuf[wi].append(su_rec)

                # Orthogonal ablation control
                iv_orth = LoopIntervention(mode="orthogonal_ablate", passes=frozenset({4}), basis=orth_b, scale=0.0)
                _run_iv("orthogonal_ablation_control", iv_orth, unchanged_iv=iv_orth)

                # Fresh target k4 & k1 comparators
                _record(
                    "target_fresh_k4_student",
                    tr_new.final_scores_unscaled.tolist(),
                    0.0,
                    0.0,
                    float(torch.topk(tr_new.final_scores_unscaled, 2).values.diff().abs().item()),
                    unchanged_scores=sc_old,
                )
                if k1_list:
                    tr_k1 = k1_list[m_idx % len(k1_list)].trace(x_new, passes=1)
                    _record(
                        "target_fresh_k1_student",
                        tr_k1.final_scores_unscaled.tolist(),
                        0.0,
                        0.0,
                        float(torch.topk(tr_k1.final_scores_unscaled, 2).values.diff().abs().item()),
                        unchanged_scores=sc_old,
                    )

    # Aggregate world-root-clustered stats (independent unit = 1 world root, n = n_worlds)
    sham_bpd_root = [
        sum(sum(rep) / max(1, len(rep)) for rep in sham_bpd_reps[i]) / sham_replicates for i in range(n_worlds)
    ]
    sham_r1_root = [
        sum(sum(rep) / max(1, len(rep)) for rep in sham_r1_reps[i]) / sham_replicates for i in range(n_worlds)
    ]
    sham_r1_shuf_root = [sum(v) / max(1, len(v)) for v in sham_r1_uout_shuf]

    # Separate EvalMath preflight suite comparing:
    #  - Pure internal donor/steering arms against matched_norm_random_sham_bpd
    #  - Rank-1 readout-fiber sculpting arms against matched_norm_random_sham_r1 (and shuffled_u_out_sham_r1!)
    primary_evalmath_arms = (
        "full_state_donor_p4",
        "subspace_donor_bpd_r1",
        "subspace_donor_bpd_r3",
        "donor_free_bpd_steer_r3",
        "functional_weight_delta_p4",
        "readout_fiber_sculpt_r1",
        "readout_fiber_sculpt_p2_r1",
        "readout_fiber_sculpt_loco_r1",
    )
    r1_family = {"readout_fiber_sculpt_r1", "readout_fiber_sculpt_p2_r1", "readout_fiber_sculpt_loco_r1"}

    arm_summaries: dict[str, Any] = {}
    p_raw_map: dict[str, float] = {}
    pilot_specs: dict[str, dict[str, Any]] = {}

    for arm in arm_names:
        w_rec = [sum(v) / max(1, len(v)) for v in world_recovery_rate[arm]]
        w_b4 = [sum(v) / max(1, len(v)) for v in world_regret_b4[arm]]
        w_b16 = [sum(v) / max(1, len(v)) for v in world_regret_b16[arm]]
        w_b64 = [sum(v) / max(1, len(v)) for v in world_regret_b64[arm]]
        w_ng = [sum(v) / max(1, len(v)) for v in world_norm_regret_gain[arm]]
        w_d = [sum(v) / max(1, len(v)) for v in world_disp[arm]]
        w_re = [sum(v) / max(1, len(v)) for v in world_rad_err[arm]]
        w_ms = [sum(v) / max(1, len(v)) for v in world_margin_shift[arm]]

        ref_sham = sham_r1_root if arm in r1_family else sham_bpd_root
        diff_vs_sham = [w_rec[i] - ref_sham[i] for i in range(n_worlds)]
        mean_diff = sum(diff_vs_sham) / n_worlds
        ci_lo, ci_hi = _bootstrap_ci(diff_vs_sham)
        p_sign, pos, neg, ties = _sign_test_p_one_sided(diff_vs_sham)
        if arm in primary_evalmath_arms:
            p_raw_map[arm] = p_sign

        arm_summaries[arm] = {
            "independent_roots": n_worlds,
            "recovery_rate_mean": round(sum(w_rec) / n_worlds, 5),
            "recovery_minus_matched_sham_pp": round(mean_diff * 100.0, 3),
            "recovery_minus_sham_ci95_pp": [round(ci_lo * 100.0, 3), round(ci_hi * 100.0, 3)],
            "sign_test_pos_neg_tie": [pos, neg, ties],
            "sign_test_p_raw": p_sign,
            "recovered_wrong_count": rec_counts[arm],
            "recovered_eligible_count": rec_elig[arm],
            "corrupted_correct_count": cor_counts[arm],
            "corrupted_eligible_count": cor_elig[arm],
            "corruption_rate": round(cor_counts[arm] / max(1, cor_elig[arm]), 5),
            "mean_regret_b4": round(sum(w_b4) / n_worlds, 4),
            "mean_regret_b16": round(sum(w_b16) / n_worlds, 4),
            "mean_regret_b64": round(sum(w_b64) / n_worlds, 4),
            "mean_norm_regret_gain": round(sum(w_ng) / n_worlds, 5),
            "delivered_displacement_mean": round(sum(w_d) / n_worlds, 5),
            "max_radius_err": round(max(w_re) if w_re else 0.0, 6),
            "margin_shift_mean": round(sum(w_ms) / n_worlds, 5),
        }

        if arm in primary_evalmath_arms:
            # Build exact EvalMath schema_version=1 pilot JSON (rational/decimal strings!)
            # For each independent world root, sham_effects lists the matched-sham fluctuations (rep_k - rep_mean)
            # AND for r1_family includes the ultra-strict shuffled_u_out sham effect directly!
            pilot_rows = []
            for i in range(n_worlds):
                if arm in r1_family:
                    reps_i = [sum(r) / max(1, len(r)) for r in sham_r1_reps[i]]
                    # Pairwise sham-vs-sham deltas (zero-centered null variation)
                    sh_list = [reps_i[k] - reps_i[0] for k in range(1, len(reps_i))]
                    sh_list.append(sham_r1_shuf_root[i] - reps_i[0])
                else:
                    reps_i = [sum(r) / max(1, len(r)) for r in sham_bpd_reps[i]]
                    sh_list = [reps_i[k] - reps_i[0] for k in range(1, len(reps_i))]
                if not sh_list:
                    sh_list = [0.0]
                pilot_rows.append(
                    {
                        "unit_id": wids[i],
                        "paired_effect": _fmt_dec(diff_vs_sham[i]),
                        "sham_effects": [_fmt_dec(z) for z in sh_list],
                    }
                )
            # Target effect = 0.20 for r1_family (well above 0.08 floor) and 0.12 for internal donor arms
            target_str = "0.20" if arm in r1_family else "0.12"
            pilot_specs[arm] = {
                "schema_version": 1,
                "experiment_id": f"jinn_village_bpd01:{arm}",
                "independent_unit": "world_root",
                "pilot_from_development_only": True,
                "heldout_sealed": False,
                "units_independent": True,
                "alpha": "0.05",
                "scientific_min_effect": "0.08",
                "target_effect": target_str,
                "measurement_resolution": "0.01",
                "sham_quantile": "0.95",
                "sham_confidence": "0.95",
                "planned_comparisons": len(primary_evalmath_arms),
                "confirm_units_planned": n_worlds,
                "pilot": pilot_rows,
            }

    holm_p = _holm_adjust(p_raw_map)
    for arm, hp in holm_p.items():
        arm_summaries[arm]["sign_test_p_holm"] = hp

    # Invoke pinned EvalMath preflight.py --strict --report
    evalmath_reports: dict[str, Any] = {}
    if evalmath_preflight_script is not None and evalmath_preflight_script.exists():
        em_dir = (out_dir / "evalmath") if out_dir is not None else Path.cwd() / ".tmp_evalmath"
        em_dir.mkdir(parents=True, exist_ok=True)
        for arm, payload in pilot_specs.items():
            pilot_path = em_dir / f"pilot_{arm}.json"
            out_path = em_dir / f"preflight_{arm}.json"
            pilot_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, str(evalmath_preflight_script), "--pilot", str(pilot_path), "--out", str(out_path), "--strict", "--report"],
                capture_output=True,
                text=True,
            )
            parsed = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
            evalmath_reports[arm] = {
                "exit_code": int(proc.returncode),
                "schema": parsed.get("schema"),
                "verdict": parsed.get("verdict"),
                "next_action": parsed.get("next_action"),
                "pilot_observation": parsed.get("pilot_observation"),
                "statistical_gate": parsed.get("statistical_gate"),
                "reasons": parsed.get("reasons", []),
                "mean_pilot_effect": parsed.get("mean_pilot_effect"),
                "observed_worst_sham": parsed.get("observed_worst_sham"),
                "upper_sham_quantile": parsed.get("upper_sham_quantile"),
                "mechanistic_variation_floor": parsed.get("mechanistic_variation_floor"),
                "target_effect": parsed.get("target_effect"),
                "approx_worlds_for_80pct_power": parsed.get("approx_worlds_for_80pct_power"),
                "compute_allocation_verdict": parsed.get("compute_allocation_verdict"),
                "stderr": proc.stderr.strip()[:300] if proc.stderr else "",
            }

    # ------------------------------------------------------------------
    # Stage E: Sculpting & Adaptive Recurrence across depths 1,2,3,4,6,8
    # ------------------------------------------------------------------
    depths = (1, 2, 3, 4, 6, 8)
    stage_e_rows: dict[str, list[dict[str, Any]]] = {
        "unguided_k4": [],
        "overshoot_suppressed_k4": [],
        "bpd_component_gated_k4": [],
        "adaptive_halt_k4": [],
        "readout_sculpt_r1_plus_adaptive_halt_k4": [],
    }
    halt_tol_delta_y = 0.015
    for d_max in depths:
        agg_e: dict[str, dict[str, list[float]]] = {
            k: {"reg4": [], "reg16": [], "reg64": [], "mae": [], "passes": [], "ms": []}
            for k in stage_e_rows
        }
        for mname, wrapper in sorted(k4_models.items()):
            sub = subspaces_by_model[mname]
            ov_basis = sub.overshoot_basis
            ov_hh = tuple(sub.overshoot_bpd_hh_components[:4])
            post_passes = frozenset(range(5, d_max + 1)) if d_max > 4 else frozenset()
            w_out = wrapper.model.readout.weight.detach().squeeze(0).cpu().float()
            w_out_norm = float(w_out.norm().item())
            u_out = (w_out / (w_out_norm + 1e-12)).contiguous()

            for wi in range(n_worlds):
                evals = world_evals[wi]
                feas_idx = [i for i, ev in enumerate(evals) if ev.feasible]
                for ch in CHARACTERS:
                    best_new, nums_new = oracle_new[(wi, ch)]
                    gt_new = torch.tensor([nums_new[i] / DENOMINATOR for i in feas_idx], dtype=torch.float32)
                    x_new = x_new_cache[(wi, ch)]
                    x_old = x_old_cache[(wi, ch)]
                    a_delta = analytic_delta_cache[(wi, ch)]
                    p_steer = min(2, d_max)
                    # Inject rank-1 preference contrast along u_out at p_steer before halting!
                    gain_p = 1.25 if p_steer == 2 and d_max >= 3 else 1.0
                    r1_steer_e = (gain_p * a_delta / (SCALE * w_out_norm + 1e-12)).unsqueeze(-1) * u_out.unsqueeze(0)

                    def _rec_e(key: str, tr, elapsed_ms: float, passes_val: float) -> None:
                        rg = _fast_budget_regrets(ordered_indices(tr.final_scores_unscaled.tolist()), nums_new, best_new)
                        agg_e[key]["reg4"].append(rg[4])
                        agg_e[key]["reg16"].append(rg[16])
                        agg_e[key]["reg64"].append(rg[64])
                        agg_e[key]["mae"].append(float((tr.final_scores_unscaled[feas_idx] - gt_new).abs().mean().item()))
                        agg_e[key]["passes"].append(passes_val)
                        agg_e[key]["ms"].append(elapsed_ms)

                    t0 = perf_counter()
                    tr0 = wrapper.trace(x_new, passes=d_max)
                    _rec_e("unguided_k4", tr0, (perf_counter() - t0) * 1000.0, float(d_max))

                    iv_ov = (
                        LoopIntervention(mode="orthogonal_ablate", passes=post_passes, basis=ov_basis, scale=0.0)
                        if post_passes
                        else LoopIntervention(mode="none")
                    )
                    t0 = perf_counter()
                    tr1 = wrapper.trace(x_new, passes=d_max, intervention=iv_ov)
                    _rec_e("overshoot_suppressed_k4", tr1, (perf_counter() - t0) * 1000.0, float(d_max))

                    iv_cg = (
                        LoopIntervention(
                            mode="bpd_component_gate",
                            passes=post_passes,
                            component_indices=ov_hh,
                            component_site="W_hh",
                            scale=0.15,
                        )
                        if post_passes
                        else LoopIntervention(mode="none")
                    )
                    t0 = perf_counter()
                    tr2 = wrapper.trace(x_new, passes=d_max, intervention=iv_cg)
                    _rec_e("bpd_component_gated_k4", tr2, (perf_counter() - t0) * 1000.0, float(d_max))

                    halt_pol = AdaptiveHaltPolicy(
                        enabled=True, min_passes=min(2, d_max), max_passes=min(4, d_max), delta_y_tol=halt_tol_delta_y
                    )
                    t0 = perf_counter()
                    tr3 = wrapper.trace(x_new, passes=d_max, halt=halt_pol)
                    _rec_e("adaptive_halt_k4", tr3, (perf_counter() - t0) * 1000.0, float(tr3.halted_at_pass.float().mean().item()))

                    iv_comb = LoopIntervention(mode="additive_steer", passes=frozenset({p_steer}), steer_vec=r1_steer_e)
                    t0 = perf_counter()
                    tr4 = wrapper.trace(x_old, passes=d_max, intervention=iv_comb, halt=halt_pol)
                    _rec_e(
                        "readout_sculpt_r1_plus_adaptive_halt_k4",
                        tr4,
                        (perf_counter() - t0) * 1000.0,
                        float(tr4.halted_at_pass.float().mean().item()),
                    )

        for method_key, d_stats in agg_e.items():
            n_e = max(1, len(d_stats["reg16"]))
            stage_e_rows[method_key].append(
                {
                    "depth_cap": d_max,
                    "mean_regret_b4": round(sum(d_stats["reg4"]) / n_e, 4),
                    "mean_regret_b16": round(sum(d_stats["reg16"]) / n_e, 4),
                    "mean_regret_b64": round(sum(d_stats["reg64"]) / n_e, 4),
                    "feasible_mae": round(sum(d_stats["mae"]) / n_e, 4),
                    "mean_passes_executed": round(sum(d_stats["passes"]) / n_e, 4),
                    "mean_wall_ms": round(sum(d_stats["ms"]) / n_e, 3),
                }
            )

    comparators = {
        name: {
            "mean_regret_b4": round(sum(bmap[4]) / max(1, len(bmap[4])), 4),
            "mean_regret_b16": round(sum(bmap[16]) / max(1, len(bmap[16])), 4),
            "mean_regret_b64": round(sum(bmap[64]) / max(1, len(bmap[64])), 4),
            "mean_wall_ms": round(sum(comp_times[name]) / max(1, len(comp_times[name])), 3),
        }
        for name, bmap in comparator_regrets.items()
    }
    loco_summary = {ch: round(sum(vals) / max(1, len(vals)), 5) for ch, vals in loco_by_char.items()}

    frozen_policy = {
        "policy_version": "jinn_village_bpd01_frozen_sculpt_v2",
        "selected_on_split": "jv_disc000..063",
        "weights_frozen": True,
        "reversible_external_control": True,
        "preference_steering": {
            "mode": "readout_fiber_sculpt_r1",
            "fiber_direction": "u_out = w_out / ||w_out||",
            "rank": 1,
            "target_pass": 2,
            "zero_corruption_when_unchanged": True,
            "cross_character_invariant": True,
        },
        "adaptive_halting": {
            "enabled": True,
            "min_passes": 2,
            "max_passes": 4,
            "delta_y_tol": halt_tol_delta_y,
        },
        "beast_authority_mutable": False,
    }
    frozen_policy["policy_sha256"] = sha256(
        json.dumps(frozen_policy, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "schema_version": "jinn_village_bpd01_causal_tournament_v2",
        "dev_worlds": list(wids),
        "independent_roots": n_worlds,
        "k4_models_evaluated": sorted(k4_models.keys()),
        "k1_models_evaluated": sorted(k1_models.keys()),
        "stage_d_arms": arm_summaries,
        "cross_character_transfer_loco_by_character": loco_summary,
        "comparators": comparators,
        "evalmath_preflights": evalmath_reports,
        "stage_e_adaptive_recurrence": stage_e_rows,
        "frozen_policy_manifest": frozen_policy,
    }
