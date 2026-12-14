"""Priority 0: Complete 2x2 Loop-Adapter Factorial Interaction & Repaired Same-Background Shams.

Fixes BOTH methodological gaps identified in NAN-THETA-04 AUDIT.json / OVERNIGHT.md:
1. Completes the missing 4th factorial cell `both_adapters_off_bg_on` (p00: Loop-0 OFF, Loop-1 OFF,
   saved bridge + Loop-1 gates ON, identical frozen router) on 160 fresh canonical worlds
   (`nan_theta04_dev_20261214_v1`, 32 x 5 families), measuring exact paired per-world interaction
   d_w = y11_w - y10_w - y01_w + y00_w with stratified bootstrap 95% CI, exact sign test, and
   Holm-Bonferroni multiplicity adjustment.
2. Repairs random-sham calibration so EVERY sham matches its target intervention's exact background
   (saved bridge + gates preserved ON!) AND pass-specific physical RMS displacement (Loop-0 and/or
   Loop-1 matched independently on 40 train-only calibration prompts across multiple random seeds),
   with layerwise displacement telemetry, weight Frobenius norms, state radius, full-head future-logit
   KL/L2/top1-flip, and out-of-sample <=10% relative RMS mismatch audit.
3. Runs an explicit batch-size parity audit (batch_size 1 vs 8 vs 16 on 32 fresh OOD worlds) to
   characterize BF16 reduction sensitivity before combining receipts.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..nan_theta02.logic_evals import LOGIC_FAMILIES, RETENTION_FAMILY
from ..nan_theta02.nanbeige_deep_mod import format_logic_prompt, load_nanbeige43_bf16
from ..nan_theta02.stats_evalmath import exact_mcnemar_two_sided, holm_bonferroni
from ..nan_theta03.fresh_worlds import FreshItem, verify_proof_validity
from ..nan_theta03.geometry import paired_score
from ..nan_theta03.harness import (
    DissectableNanbeigeWrapper,
    adapter_dose_report,
    load_router_from_json,
    sha256_file,
    summarize_telemetry_vs_base,
)
from ..nan_theta03.phase_a_dissect import V2_CLUSTER_FAMILY, V2_EXPERT_LAYERS
from .worlds04 import load_worlds04

PROBE_LAYERS: Tuple[int, ...] = (1, 9, 14, 16, 21)


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@torch.inference_mode()
def capture_states_with_layerwise(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    prompts: Sequence[str],
    batch_size: int = 8,
    probe_layers: Sequence[int] = PROBE_LAYERS,
    disable_thinking: bool = True,
) -> Dict[str, object]:
    """Capture Loop-0/Loop-1 boundary states, next-token logits, and per-layer last-token hidden states."""
    was_train = wrapper.training
    wrapper.eval()
    device = next(wrapper.base_model.parameters()).device
    formatted = [format_logic_prompt(tokenizer, p, disable_thinking=disable_thinking) for p in prompts]
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    h0_list, h1_list, log_list = [], [], []
    probe_set = set(int(li) for li in probe_layers)
    layer_bufs: Dict[str, List[torch.Tensor]] = {f"L{lp}_P{li}": [] for lp in (0, 1) for li in probe_layers}
    cur_batch_cap: Dict[str, torch.Tensor] = {}

    orig_run_layer = wrapper._run_decoder_layer

    def _wrapped_run_layer(layer, hidden_states, cos, sin, attn_mask, kv_cache, logical_idx, loop_idx, phys_idx):
        out = orig_run_layer(layer, hidden_states, cos, sin, attn_mask, kv_cache, logical_idx, loop_idx, phys_idx)
        if phys_idx in probe_set and loop_idx in (0, 1):
            cur_batch_cap[f"L{loop_idx}_P{phys_idx}"] = out[:, -1, :].detach().float().cpu()
        return out

    wrapper._run_decoder_layer = _wrapped_run_layer
    try:
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            cur_batch_cap.clear()
            logits, loops = wrapper.forward(
                ids, attention_mask=mask, kv_cache=None, return_loop_states=True, last_token_only=True
            )
            h0_list.append(loops[0][:, -1, :].float().cpu())
            h1_list.append(loops[1][:, -1, :].float().cpu())
            log_list.append(logits[:, -1, :].float().cpu())
            for k in layer_bufs:
                if k in cur_batch_cap:
                    layer_bufs[k].append(cur_batch_cap[k])
            del ids, mask, logits, loops
    finally:
        wrapper._run_decoder_layer = orig_run_layer
        tokenizer.padding_side = orig_side
        if was_train:
            wrapper.train()

    return {
        "h0": torch.cat(h0_list, dim=0),
        "h1": torch.cat(h1_list, dim=0),
        "logits": torch.cat(log_list, dim=0),
        "layers": {k: torch.cat(v, dim=0) for k, v in layer_bufs.items() if v},
    }


def summarize_layerwise_disp(mod_layers: Dict[str, torch.Tensor], ref_layers: Dict[str, torch.Tensor]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in sorted(mod_layers.keys()):
        if k in ref_layers:
            d = (mod_layers[k] - ref_layers[k]).pow(2).mean(dim=-1).sqrt()
            out[k] = round(float(d.mean().item()), 5)
    return out


def _rms_disp(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).pow(2).mean(dim=-1).sqrt().mean().item())


def build_repaired_same_background_sham_sd(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    target_sd: Dict[str, torch.Tensor],
    selected_layers: Sequence[int],
    calib_prompts: Sequence[str],
    pass_mode: str,  # "both" | "loop1" | "loop0"
    seed: int,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
    """Train-only physical dose calibration preserving EXACT saved bridge + Loop-1 gates background!

    Matches each active loop's RMS displacement relative to the EXACT same background
    (`both_adapters_off_bg_on` = saved bridge + Loop-1 gates active, both adapters OFF):
      - pass_mode == "both":  matches full_v2's h0 disp vs cell_00 (via s0), then h1 disp vs cell_00 (via s1)
      - pass_mode == "loop1": keeps Loop-0 OFF, matches no_loop0_adapters's h1 disp vs cell_00 (via s1)
      - pass_mode == "loop0": keeps Loop-1 OFF, matches no_loop1_adapters's h0 disp vs cell_00 (via s0)
    """
    assert pass_mode in ("both", "loop1", "loop0")
    wrapper.uninstall_modifications()
    wrapper.install_flex_modifications(
        selected_layers=selected_layers,
        default_ranks=(16, 16),
        alpha=32.0,
        adapter_mode="loop_decoupled",
        enable_bridge=True,
        bridge_dim=128,
        enable_loop1_gates=True,
        seed=1,
    )
    wrapper.load_adapter_state_dict(target_sd)

    # 1. Measure background (cell_00: both adapters OFF, saved bridge + gates ON) on calib_prompts
    wrapper.set_component_toggles(loop0_adapters=False, loop1_adapters=False, bridge_gamma=True, bridge_mlp=True, loop1_gates=True)
    bg_states = capture_states_with_layerwise(wrapper, tokenizer, calib_prompts, batch_size=8)

    # 2. Measure exact target condition on the SAME background!
    t_l0 = pass_mode in ("both", "loop0")
    t_l1 = pass_mode in ("both", "loop1")
    wrapper.set_component_toggles(loop0_adapters=t_l0, loop1_adapters=t_l1, bridge_gamma=True, bridge_mlp=True, loop1_gates=True)
    tgt_states = capture_states_with_layerwise(wrapper, tokenizer, calib_prompts, batch_size=8)
    tgt_d0 = _rms_disp(tgt_states["h0"], bg_states["h0"])
    tgt_d1 = _rms_disp(tgt_states["h1"], bg_states["h1"])
    tgt_dose = adapter_dose_report(wrapper)

    # 3. Build deterministic random orthonormal adapter directions preserving per-matrix Frobenius ratio
    #    AND preserving exact saved bridge + loop1_gates tensors!
    rng_gen = torch.Generator(device="cpu").manual_seed(int(seed))
    unit_sham_sd: Dict[str, torch.Tensor] = {}
    for k, v in target_sd.items():
        if k.startswith("adapter.") and ".A." in k:
            pref, lp_str = k.rsplit(".A.", 1)
            lp = int(lp_str)
            b_key = f"{pref}.B.{lp}"
            a_orig = v.float()
            b_orig = target_sd[b_key].float()
            r, in_f = a_orig.shape
            out_f = b_orig.shape[0]
            orig_frob = float((b_orig @ a_orig).norm().item())
            active_this = (lp == 0 and t_l0) or (lp == 1 and t_l1)
            if (not active_this) or orig_frob < 1e-9:
                unit_sham_sd[k] = torch.zeros_like(v)
                unit_sham_sd[b_key] = torch.zeros_like(target_sd[b_key])
            else:
                qa, _ = torch.linalg.qr(torch.randn((in_f, r), generator=rng_gen), mode="reduced")
                qb, _ = torch.linalg.qr(torch.randn((out_f, r), generator=rng_gen), mode="reduced")
                unit_sham_sd[k] = qa.T.to(v.dtype)
                unit_sham_sd[b_key] = (qb * (orig_frob / math.sqrt(r))).to(target_sd[b_key].dtype)
        elif k.startswith("bridge.") or k.startswith("loop1_"):
            # CRITICAL FIX: preserve exact saved bridge + Loop-1 gates background!
            unit_sham_sd[k] = v.clone()

    def _apply_scales(s0: float, s1: float) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in unit_sham_sd.items():
            if k.endswith(".B.0"):
                out[k] = (v.float() * s0).to(v.dtype)
            elif k.endswith(".B.1"):
                out[k] = (v.float() * s1).to(v.dtype)
            else:
                out[k] = v
        return out

    def _bisect_scale(which_loop: int, target_disp: float, fixed_s0: float) -> Tuple[float, float, Dict[str, object]]:
        if target_disp < 1e-7:
            return 0.0, 0.0, {}

        def _measure(s: float) -> Tuple[float, Dict[str, object]]:
            s0_cur = s if which_loop == 0 else fixed_s0
            s1_cur = s if which_loop == 1 else 0.0
            wrapper.load_adapter_state_dict(_apply_scales(s0_cur, s1_cur))
            wrapper.set_component_toggles(
                loop0_adapters=(which_loop == 0 or (which_loop == 1 and t_l0)),
                loop1_adapters=(which_loop == 1),
                bridge_gamma=True,
                bridge_mlp=True,
                loop1_gates=True,
            )
            st = capture_states_with_layerwise(wrapper, tokenizer, calib_prompts, batch_size=8)
            d = _rms_disp(st["h0"], bg_states["h0"]) if which_loop == 0 else _rms_disp(st["h1"], bg_states["h1"])
            return d, st

        lo, hi = 0.0, 2.0
        d_hi, st_hi = _measure(hi)
        while d_hi < target_disp and hi < 1024.0:
            lo = hi
            hi *= 2.0
            d_hi, st_hi = _measure(hi)

        best_s, best_d, best_st, best_err = hi, d_hi, st_hi, abs(d_hi - target_disp) / max(target_disp, 1e-8)
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            d_mid, st_mid = _measure(mid)
            err = abs(d_mid - target_disp) / max(target_disp, 1e-8)
            if err < best_err:
                best_err, best_s, best_d, best_st = err, mid, d_mid, st_mid
            if err < 0.004:
                break
            if d_mid < target_disp:
                lo = mid
            else:
                hi = mid
        return best_s, best_d, best_st

    s0_cal, s1_cal = 0.0, 0.0
    if t_l0:
        s0_cal, _, _ = _bisect_scale(0, tgt_d0, fixed_s0=0.0)
    if t_l1:
        s1_cal, _, _ = _bisect_scale(1, tgt_d1, fixed_s0=s0_cal)

    final_sd = _apply_scales(s0_cal, s1_cal)
    wrapper.load_adapter_state_dict(final_sd)
    wrapper.set_component_toggles(loop0_adapters=t_l0, loop1_adapters=t_l1, bridge_gamma=True, bridge_mlp=True, loop1_gates=True)
    final_st = capture_states_with_layerwise(wrapper, tokenizer, calib_prompts, batch_size=8)
    sham_d0 = _rms_disp(final_st["h0"], bg_states["h0"])
    sham_d1 = _rms_disp(final_st["h1"], bg_states["h1"])
    sham_dose = adapter_dose_report(wrapper)
    wrapper.uninstall_modifications()

    err0 = abs(sham_d0 - tgt_d0) / max(tgt_d0, 1e-8) if t_l0 else 0.0
    err1 = abs(sham_d1 - tgt_d1) / max(tgt_d1, 1e-8) if t_l1 else 0.0
    primary_err = max(err0, err1) if pass_mode == "both" else (err1 if pass_mode == "loop1" else err0)

    info = {
        "pass_mode": pass_mode,
        "seed": int(seed),
        "background_preserved": "saved_bridge_and_loop1_gates_ON",
        "calib_n_prompts": len(calib_prompts),
        "calibrated_scale_loop0": round(s0_cal, 5),
        "calibrated_scale_loop1": round(s1_cal, 5),
        "target_calib_h0_disp_vs_bg": round(tgt_d0, 5),
        "sham_calib_h0_disp_vs_bg": round(sham_d0, 5),
        "rel_h0_mismatch_pct": round(err0 * 100.0, 3),
        "target_calib_h1_disp_vs_bg": round(tgt_d1, 5),
        "sham_calib_h1_disp_vs_bg": round(sham_d1, 5),
        "rel_h1_mismatch_pct": round(err1 * 100.0, 3),
        "max_active_rel_mismatch_pct": round(primary_err * 100.0, 3),
        "within_10pct_contract": bool(primary_err <= 0.10),
        "target_weight_frob_l0": tgt_dose["total_frob_loop0"],
        "target_weight_frob_l1": tgt_dose["total_frob_loop1"],
        "sham_weight_frob_l0": sham_dose["total_frob_loop0"],
        "sham_weight_frob_l1": sham_dose["total_frob_loop1"],
        "target_layerwise_disp_vs_bg": summarize_layerwise_disp(tgt_states["layers"], bg_states["layers"]),
        "sham_layerwise_disp_vs_bg": summarize_layerwise_disp(final_st["layers"], bg_states["layers"]),
    }
    return final_sd, info


def compute_paired_factorial_interaction(
    rows_11: Sequence[Dict[str, object]],
    rows_10: Sequence[Dict[str, object]],
    rows_01: Sequence[Dict[str, object]],
    rows_00: Sequence[Dict[str, object]],
    rows_base: Sequence[Dict[str, object]],
    n_boot: int = 10000,
    seed: int = 20261214,
) -> Dict[str, object]:
    """Exact paired per-world 2x2 factorial interaction d_w = y11 - y10 - y01 + y00."""
    def _idx(rows):
        m = {}
        for r in rows:
            assert r["id"] not in m, f"Duplicate id {r['id']}"
            m[r["id"]] = r
        return m

    m11, m10, m01, m00, mb = _idx(rows_11), _idx(rows_10), _idx(rows_01), _idx(rows_00), _idx(rows_base)
    keys = sorted(m11.keys())
    assert keys == sorted(m10) == sorted(m01) == sorted(m00) == sorted(mb), "Factorial pairing key mismatch"

    by_fam_d: Dict[str, List[float]] = defaultdict(list)
    by_fam_cells: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    world_d: Dict[str, float] = {}
    world_d_base_sub: Dict[str, float] = {}

    for k in keys:
        r11, r10, r01, r00, rb = m11[k], m10[k], m01[k], m00[k], mb[k]
        assert r11["world"] == r10["world"] == r01["world"] == r00["world"] == rb["world"]
        assert r11["family"] == r10["family"] == r01["family"] == r00["family"] == rb["family"]
        y11, y10, y01, y00, yb = int(r11["correct"]), int(r10["correct"]), int(r01["correct"]), int(r00["correct"]), int(rb["correct"])
        d = float(y11 - y10 - y01 + y00)
        d_sub = float(y11 - y10 - y01 + yb)
        fam = str(r11["family"])
        world_d[str(r11["world"])] = d
        world_d_base_sub[str(r11["world"])] = d_sub
        by_fam_d[fam].append(d)
        by_fam_cells[fam]["p11"].append(y11)
        by_fam_cells[fam]["p10"].append(y10)
        by_fam_cells[fam]["p01"].append(y01)
        by_fam_cells[fam]["p00"].append(y00)
        by_fam_cells[fam]["pbase"].append(yb)

    vals = np.asarray([world_d[w] for w in sorted(world_d)], dtype=np.float64)
    n_pos = int(np.sum(vals > 1e-12))
    n_neg = int(np.sum(vals < -1e-12))
    n_tie = int(len(vals) - n_pos - n_neg)
    sign_p = exact_mcnemar_two_sided(n_pos, n_neg)

    # Stratified-by-family bootstrap (exact design-matched resampling within each 32-world family stratum!)
    rng = np.random.default_rng(seed)
    fams = sorted(by_fam_d.keys())
    fam_arrs = [np.asarray(by_fam_d[f], dtype=np.float64) for f in fams]
    strat_means = np.zeros(n_boot, dtype=np.float64)
    total_n = sum(len(a) for a in fam_arrs)
    for a in fam_arrs:
        idx = rng.integers(0, len(a), size=(n_boot, len(a)))
        strat_means += a[idx].sum(axis=1)
    strat_means /= float(total_n)
    slo, shi = np.percentile(strat_means, [2.5, 97.5])

    # Unstratified world bootstrap as sensitivity
    u_idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    u_means = vals[u_idx].mean(axis=1)
    ulo, uhi = np.percentile(u_means, [2.5, 97.5])

    p11 = float(np.mean([int(m11[k]["correct"]) for k in keys]))
    p10 = float(np.mean([int(m10[k]["correct"]) for k in keys]))
    p01 = float(np.mean([int(m01[k]["correct"]) for k in keys]))
    p00 = float(np.mean([int(m00[k]["correct"]) for k in keys]))
    pbase = float(np.mean([int(mb[k]["correct"]) for k in keys]))

    per_fam = {}
    for f in fams:
        arr = np.asarray(by_fam_d[f], dtype=np.float64)
        fp = int(np.sum(arr > 1e-12))
        fn = int(np.sum(arr < -1e-12))
        per_fam[f] = {
            "n_worlds": len(arr),
            "p11": round(float(np.mean(by_fam_cells[f]["p11"])), 5),
            "p10": round(float(np.mean(by_fam_cells[f]["p10"])), 5),
            "p01": round(float(np.mean(by_fam_cells[f]["p01"])), 5),
            "p00": round(float(np.mean(by_fam_cells[f]["p00"])), 5),
            "pbase": round(float(np.mean(by_fam_cells[f]["pbase"])), 5),
            "interaction_pp": round(float(arr.mean()) * 100.0, 3),
            "n_pos": fp,
            "n_neg": fn,
            "sign_p": exact_mcnemar_two_sided(fp, fn),
        }

    return {
        "n_worlds": len(vals),
        "cell_accuracies": {
            "p11_full_v2": round(p11, 5),
            "p10_loop0_only_bg_on": round(p10, 5),
            "p01_loop1_only_bg_on": round(p01, 5),
            "p00_both_off_bg_on": round(p00, 5),
            "pbase_unmodified": round(pbase, 5),
        },
        "exact_interaction_pp": round(float(vals.mean()) * 100.0, 3),
        "base_substitution_interaction_pp": round((p11 - p10 - p01 + pbase) * 100.0, 3),
        "bg_only_minus_base_pp": round((p00 - pbase) * 100.0, 3),
        "loop0_marginal_over_p00_pp": round((p10 - p00) * 100.0, 3),
        "loop1_marginal_over_p00_pp": round((p01 - p00) * 100.0, 3),
        "joint_over_p00_pp": round((p11 - p00) * 100.0, 3),
        "joint_over_base_pp": round((p11 - pbase) * 100.0, 3),
        "stratified_bootstrap_95ci_pp": [round(float(slo) * 100.0, 3), round(float(shi) * 100.0, 3)],
        "unstratified_bootstrap_95ci_pp": [round(float(ulo) * 100.0, 3), round(float(uhi) * 100.0, 3)],
        "world_sd_pp": round(float(vals.std(ddof=1)) * 100.0, 3),
        "world_sign_test": {"n_pos": n_pos, "n_neg": n_neg, "n_tie": n_tie, "sign_p_two_sided": sign_p},
        "clears_floor_8pp_point": bool(float(vals.mean()) * 100.0 >= 8.0),
        "clears_target_15pp_point": bool(float(vals.mean()) * 100.0 >= 15.0),
        "per_family": per_fam,
        "world_interactions": {w: float(v) for w, v in sorted(world_d.items())},
    }


def _eval_p0_condition(
    cond_name: str,
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    items: Sequence[FreshItem],
    routes: Sequence[Optional[int]],
    max_sims: Sequence[float],
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    toggles: Dict[str, bool],
    base_states: Dict[str, object],
    bg_states: Optional[Dict[str, object]],
    force_base: bool = False,
    max_new_tokens: int = 320,
    batch_size: int = 8,
) -> Tuple[List[Dict[str, object]], Dict[str, object], Dict[str, object]]:
    t0 = time.time()
    n = len(items)
    eff_routes = [None if (force_base or r is None) else int(r) for r in routes]

    buckets: Dict[Optional[int], List[int]] = defaultdict(list)
    for idx, cid in enumerate(eff_routes):
        buckets[cid].append(idx)

    preds_by_idx: Dict[int, str] = {}
    h0_all = torch.empty((n, wrapper.hidden_size), dtype=torch.float32)
    h1_all = torch.empty((n, wrapper.hidden_size), dtype=torch.float32)
    vocab_sz = int(wrapper.base_model.lm_head.out_features)
    logits_all = torch.empty((n, vocab_sz), dtype=torch.float32)
    layers_all: Dict[str, torch.Tensor] = {
        f"L{lp}_P{li}": torch.empty((n, wrapper.hidden_size), dtype=torch.float32)
        for lp in (0, 1)
        for li in PROBE_LAYERS
    }
    dose_by_expert: Dict[str, object] = {}

    for cid, idxs in sorted(buckets.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])):
        wrapper.uninstall_modifications()
        if cid is not None and cid in expert_sds:
            wrapper.install_flex_modifications(
                selected_layers=V2_EXPERT_LAYERS[cid],
                default_ranks=(16, 16),
                alpha=32.0,
                adapter_mode="loop_decoupled",
                enable_bridge=True,
                bridge_dim=128,
                enable_loop1_gates=True,
                seed=1,
            )
            wrapper.load_adapter_state_dict(expert_sds[cid])
            wrapper.set_component_toggles(
                loop0_adapters=toggles.get("loop0_adapters", True),
                loop1_adapters=toggles.get("loop1_adapters", True),
                bridge_gamma=toggles.get("bridge_gamma", True),
                bridge_mlp=toggles.get("bridge_mlp", True),
                loop1_gates=toggles.get("loop1_gates", True),
            )
            dose_by_expert[f"E{cid}"] = adapter_dose_report(wrapper)

        prompts_b = [items[i].prompt for i in idxs]
        st_b = capture_states_with_layerwise(wrapper, tokenizer, prompts_b, batch_size=batch_size, disable_thinking=True)
        for loc_i, orig_i in enumerate(idxs):
            h0_all[orig_i] = st_b["h0"][loc_i]
            h1_all[orig_i] = st_b["h1"][loc_i]
            logits_all[orig_i] = st_b["logits"][loc_i]
            for lk, lv in st_b["layers"].items():
                layers_all[lk][orig_i] = lv[loc_i]
        del st_b

        outs = wrapper.generate_batched(
            tokenizer,
            prompts_b,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            use_chat_template=True,
            disable_thinking=True,
            temperature=0.0,
        )
        for orig_i, txt in zip(idxs, outs):
            preds_by_idx[orig_i] = txt
    wrapper.uninstall_modifications()
    elapsed = time.time() - t0

    cur_states = {"h0": h0_all, "h1": h1_all, "logits": logits_all, "layers": layers_all}
    rows: List[Dict[str, object]] = []
    by_fam_acc: Dict[str, List[int]] = defaultdict(list)
    by_fam_pv: Dict[str, List[int]] = defaultdict(list)
    decode_toks: List[int] = []

    for i, it in enumerate(items):
        out = preds_by_idx[i]
        pv = verify_proof_validity(it, out)
        n_tok = len(tokenizer.encode(out, add_special_tokens=False)) if out else 0
        decode_toks.append(n_tok)
        r_tag = "OOD_BASE" if eff_routes[i] is None else f"E{eff_routes[i]}"
        by_fam_acc[it.family].append(int(pv["answer_correct"]))
        by_fam_pv[it.family].append(int(pv["proof_valid"]))
        rows.append(
            {
                "id": it.item_id,
                "world": it.world_id,
                "family": it.family,
                "suite": it.suite,
                "gold": it.answer,
                "pred": pv["pred"],
                "correct": bool(pv["answer_correct"]),
                "proof_valid": bool(pv["proof_valid"]),
                "scorable": bool(pv["scorable"]),
                "routed_expert": r_tag,
                "router_sim": round(float(max_sims[i]), 5),
                "decode_tokens": int(n_tok),
                "output": out,
            }
        )

    logic_idx = [i for i, it in enumerate(items) if it.family in LOGIC_FAMILIES]
    tel_vs_base = summarize_telemetry_vs_base(
        {"h0": h0_all[logic_idx], "h1": h1_all[logic_idx], "logits": logits_all[logic_idx]},
        {"h0": base_states["h0"][logic_idx], "h1": base_states["h1"][logic_idx], "logits": base_states["logits"][logic_idx]},
    )
    layer_vs_base = summarize_layerwise_disp(
        {k: v[logic_idx] for k, v in layers_all.items()},
        {k: v[logic_idx] for k, v in base_states["layers"].items()},
    )
    tel_vs_bg = None
    layer_vs_bg = None
    if bg_states is not None:
        tel_vs_bg = summarize_telemetry_vs_base(
            {"h0": h0_all[logic_idx], "h1": h1_all[logic_idx], "logits": logits_all[logic_idx]},
            {"h0": bg_states["h0"][logic_idx], "h1": bg_states["h1"][logic_idx], "logits": bg_states["logits"][logic_idx]},
        )
        layer_vs_bg = summarize_layerwise_disp(
            {k: v[logic_idx] for k, v in layers_all.items()},
            {k: v[logic_idx] for k, v in bg_states["layers"].items()},
        )

    logic_acc = float(np.mean([r["correct"] for r in rows if r["family"] in LOGIC_FAMILIES]))
    logic_pv = float(np.mean([r["proof_valid"] for r in rows if r["family"] in LOGIC_FAMILIES]))
    ood_rows = [r for r in rows if r["family"] == RETENTION_FAMILY]
    ood_acc = float(np.mean([r["correct"] for r in ood_rows])) if ood_rows else None

    summary = {
        "condition": cond_name,
        "toggles": dict(toggles),
        "force_base": bool(force_base),
        "n_logic": len(logic_idx),
        "n_ood": len(ood_rows),
        "logic_acc": round(logic_acc, 5),
        "logic_proof_valid": round(logic_pv, 5),
        "ood_arith_acc": round(ood_acc, 5) if ood_acc is not None else None,
        "per_family_acc": {f: round(float(np.mean(v)), 5) for f, v in sorted(by_fam_acc.items())},
        "per_family_proof_valid": {f: round(float(np.mean(v)), 5) for f, v in sorted(by_fam_pv.items())},
        "telemetry_logic_vs_base": tel_vs_base,
        "layerwise_disp_vs_base": layer_vs_base,
        "telemetry_logic_vs_bg_cell00": tel_vs_bg,
        "layerwise_disp_vs_bg_cell00": layer_vs_bg,
        "expert_dose": dose_by_expert,
        "elapsed_s": round(elapsed, 2),
        "sec_per_item": round(elapsed / max(n, 1), 3),
        "mean_decode_tokens": round(float(np.mean(decode_toks)), 2),
        "total_decode_tokens": int(sum(decode_toks)),
    }
    return rows, summary, cur_states


def run_p0(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    worlds_path: Path,
    max_new_tokens: int = 320,
    batch_size: int = 8,
) -> Dict[str, object]:
    print("=== PRIORITY 0: COMPLETE 2x2 RECURRENT SYNERGY FACTORIAL & REPAIRED SHAMS ===", flush=True)
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    suites = load_worlds04(worlds_path)
    eval_items: List[FreshItem] = list(suites["p0_factorial_canonical"]) + list(suites["p0_ood_arith"])
    calib_items: List[FreshItem] = list(suites["calib_train_only"])

    expert_sds: Dict[int, Dict[str, torch.Tensor]] = {}
    ckpt_hashes: Dict[str, str] = {}
    for cid in range(5):
        p = run02_dir / f"ckpt_bpd_theta27b_mole_v2_nanbeige_E{cid}.pt"
        ckpt_hashes[f"E{cid}"] = sha256_file(p)
        expert_sds[cid] = torch.load(p, map_location="cpu", weights_only=True)
    router_path = run02_dir / "router_bpd_theta27b_mole_v2_nanbeige.json"
    ckpt_hashes["router"] = sha256_file(router_path)
    router = load_router_from_json(router_path)

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # 1. Batching parity audit on 32 OOD arithmetic worlds (batch_size 1 vs 8 vs 16)
    parity_path = out_dir / "p0_batch_parity_audit.json"
    if parity_path.is_file():
        batch_parity = json.loads(parity_path.read_text(encoding="utf-8"))
        print("[p0] Loaded cached batch parity audit.", flush=True)
    else:
        print("[p0] Running BF16 batch-size parity audit (bs=1 vs bs=8 vs bs=16 on 32 fresh OOD worlds)...", flush=True)
        ood32 = list(suites["p0_ood_arith"])
        wrapper.uninstall_modifications()
        outs_by_bs = {}
        for bs in (1, 8, 16):
            outs_by_bs[bs] = wrapper.generate_batched(
                tok, [it.prompt for it in ood32], max_new_tokens=max_new_tokens, batch_size=bs, disable_thinking=True, temperature=0.0
            )
        accs = {
            f"bs{bs}": round(float(np.mean([verify_proof_validity(it, o)["answer_correct"] for it, o in zip(ood32, outs_by_bs[bs])])), 5)
            for bs in (1, 8, 16)
        }
        corr_1_8 = sum(1 for it, a, b in zip(ood32, outs_by_bs[1], outs_by_bs[8]) if verify_proof_validity(it, a)["answer_correct"] == verify_proof_validity(it, b)["answer_correct"])
        corr_8_16 = sum(1 for it, a, b in zip(ood32, outs_by_bs[8], outs_by_bs[16]) if verify_proof_validity(it, a)["answer_correct"] == verify_proof_validity(it, b)["answer_correct"])
        txt_1_8 = sum(1 for a, b in zip(outs_by_bs[1], outs_by_bs[8]) if a.strip() == b.strip())
        txt_8_16 = sum(1 for a, b in zip(outs_by_bs[8], outs_by_bs[16]) if a.strip() == b.strip())
        batch_parity = {
            "n_items": len(ood32),
            "accuracies": accs,
            "itemwise_correct_match_bs1_vs_bs8": f"{corr_1_8}/{len(ood32)}",
            "itemwise_correct_match_bs8_vs_bs16": f"{corr_8_16}/{len(ood32)}",
            "exact_text_match_bs1_vs_bs8": f"{txt_1_8}/{len(ood32)}",
            "exact_text_match_bs8_vs_bs16": f"{txt_8_16}/{len(ood32)}",
            "standardized_eval_batch_size": batch_size,
        }
        _save_json(parity_path, batch_parity)
        print(f"  [batch_parity] {json.dumps(batch_parity)}", flush=True)

    routes, max_sims = router.route(wrapper, tok, [it.prompt for it in eval_items])

    # 2. Train-only repaired same-background sham calibration (multiple seeds!)
    calib_path = out_dir / "p0_repaired_sham_calibration.json"
    shams_pt = out_dir / "p0_repaired_shams.pt"
    sham_specs = [
        ("sham_both_bg_on_s1", "both", 9401),
        ("sham_both_bg_on_s2", "both", 9451),
        ("sham_loop1_bg_on_s1", "loop1", 9501),
        ("sham_loop1_bg_on_s2", "loop1", 9551),
        ("sham_loop0_bg_on_s1", "loop0", 9601),
    ]
    if calib_path.is_file() and shams_pt.is_file():
        calib_receipt = json.loads(calib_path.read_text(encoding="utf-8"))
        sham_banks = torch.load(shams_pt, map_location="cpu", weights_only=True)
        print("[p0] Loaded cached repaired same-background shams.", flush=True)
    else:
        print("[p0] Calibrating repaired same-background shams strictly on 40 train-only prompts...", flush=True)
        calib_by_fam: Dict[str, List[str]] = defaultdict(list)
        for it in calib_items:
            calib_by_fam[it.family].append(it.prompt)
        sham_banks: Dict[str, Dict[int, Dict[str, torch.Tensor]]] = {sn: {} for sn, _, _ in sham_specs}
        calib_receipt: Dict[str, Dict[str, object]] = {sn: {} for sn, _, _ in sham_specs}
        for sname, pmode, base_seed in sham_specs:
            for cid in range(5):
                fam = V2_CLUSTER_FAMILY[cid]
                sd_s, info_s = build_repaired_same_background_sham_sd(
                    wrapper, tok, expert_sds[cid], V2_EXPERT_LAYERS[cid], calib_by_fam[fam], pass_mode=pmode, seed=base_seed + cid * 37
                )
                sham_banks[sname][cid] = sd_s
                calib_receipt[sname][f"E{cid}_{fam}"] = info_s
            max_err = max(v["max_active_rel_mismatch_pct"] for v in calib_receipt[sname].values())
            print(f"  [calib {sname:22s}] max train-only rel RMS mismatch = {max_err:.3f}%", flush=True)
        _save_json(calib_path, calib_receipt)
        torch.save(sham_banks, shams_pt)

    # 3. Capture Base states and cell_00 background states on eval_items for exact telemetry
    wrapper.uninstall_modifications()
    base_states = capture_states_with_layerwise(wrapper, tok, [it.prompt for it in eval_items], batch_size=batch_size, disable_thinking=True)

    # Evaluate cell_00 first (or load cache) AND capture its exact states as same-background reference!
    conditions = [
        ("base_unmodified", expert_sds, {}, True),
        ("both_adapters_off_bg_on", expert_sds, {"loop0_adapters": False, "loop1_adapters": False, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False),
        ("full_v2_routed", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False),
        ("no_loop1_adapters", expert_sds, {"loop0_adapters": True, "loop1_adapters": False, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False),
        ("no_loop0_adapters", expert_sds, {"loop0_adapters": False, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False),
        ("no_bridge_all", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": False, "bridge_mlp": False, "loop1_gates": True}, False),
        ("no_bridge_mlp_only", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": False, "loop1_gates": True}, False),
        ("no_loop1_gates", expert_sds, {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": False}, False),
        ("both_adapters_off_bridge_mlp_only", expert_sds, {"loop0_adapters": False, "loop1_adapters": False, "bridge_gamma": False, "bridge_mlp": True, "loop1_gates": False}, False),
        ("sham_both_bg_on_s1", sham_banks["sham_both_bg_on_s1"], {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False),
        ("sham_both_bg_on_s2", sham_banks["sham_both_bg_on_s2"], {"loop0_adapters": True, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False),
        ("sham_loop1_bg_on_s1", sham_banks["sham_loop1_bg_on_s1"], {"loop0_adapters": False, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False),
        ("sham_loop1_bg_on_s2", sham_banks["sham_loop1_bg_on_s2"], {"loop0_adapters": False, "loop1_adapters": True, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False),
        ("sham_loop0_bg_on_s1", sham_banks["sham_loop0_bg_on_s1"], {"loop0_adapters": True, "loop1_adapters": False, "bridge_gamma": True, "bridge_mlp": True, "loop1_gates": True}, False),
    ]

    # Always compute cell_00 background states quickly (~4s) so resumed conditions have exact vs-bg telemetry!
    bg_h0 = torch.empty_like(base_states["h0"])
    bg_h1 = torch.empty_like(base_states["h1"])
    bg_logits = torch.empty_like(base_states["logits"])
    bg_layers = {k: torch.empty_like(v) for k, v in base_states["layers"].items()}
    bk_map: Dict[Optional[int], List[int]] = defaultdict(list)
    for idx, cid in enumerate(routes):
        bk_map[cid].append(idx)
    for cid, idxs in sorted(bk_map.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])):
        wrapper.uninstall_modifications()
        if cid is not None:
            wrapper.install_flex_modifications(
                selected_layers=V2_EXPERT_LAYERS[cid], default_ranks=(16, 16), alpha=32.0,
                adapter_mode="loop_decoupled", enable_bridge=True, bridge_dim=128, enable_loop1_gates=True, seed=1,
            )
            wrapper.load_adapter_state_dict(expert_sds[cid])
            wrapper.set_component_toggles(loop0_adapters=False, loop1_adapters=False, bridge_gamma=True, bridge_mlp=True, loop1_gates=True)
        st = capture_states_with_layerwise(wrapper, tok, [eval_items[i].prompt for i in idxs], batch_size=batch_size, disable_thinking=True)
        for li, oi in enumerate(idxs):
            bg_h0[oi] = st["h0"][li]
            bg_h1[oi] = st["h1"][li]
            bg_logits[oi] = st["logits"][li]
            for lk, lv in st["layers"].items():
                bg_layers[lk][oi] = lv[li]
    wrapper.uninstall_modifications()
    bg_states = {"h0": bg_h0, "h1": bg_h1, "logits": bg_logits, "layers": bg_layers}

    all_summaries: Dict[str, Dict[str, object]] = {}
    all_rows: Dict[str, List[Dict[str, object]]] = {}

    for cname, sds, toggles, force_base in conditions:
        cfile = out_dir / f"p0_cond_{cname}.json"
        if cfile.is_file():
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            all_summaries[cname] = cached["summary"]
            all_rows[cname] = cached["rows"]
            print(f"[p0] Cached {cname:34s} | logic_acc={cached['summary']['logic_acc']:.4f} | pv={cached['summary']['logic_proof_valid']:.4f}", flush=True)
            continue
        rows, summary, _st = _eval_p0_condition(
            cname, wrapper, tok, eval_items, routes, max_sims, sds, toggles,
            base_states=base_states, bg_states=bg_states, force_base=force_base,
            max_new_tokens=max_new_tokens, batch_size=batch_size,
        )
        _save_json(cfile, {"summary": summary, "rows": rows})
        all_summaries[cname] = summary
        all_rows[cname] = rows
        d1_bg = summary["telemetry_logic_vs_bg_cell00"]["loop1_rms_disp_mean"]
        d0_bg = summary["telemetry_logic_vs_bg_cell00"]["loop0_rms_disp_mean"]
        print(
            f"[p0] {cname:34s} | acc={summary['logic_acc']:.4f} | pv={summary['logic_proof_valid']:.4f} "
            f"| ood={summary['ood_arith_acc']} | d0_bg={d0_bg:.4f} d1_bg={d1_bg:.4f} | {summary['elapsed_s']}s",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()

    # 4. Complete Factorial Interaction & Out-of-Sample Physical Sham Dose Audit
    logic_rows = {k: [r for r in rows if r["family"] in LOGIC_FAMILIES] for k, rows in all_rows.items()}
    factorial = compute_paired_factorial_interaction(
        logic_rows["full_v2_routed"],
        logic_rows["no_loop1_adapters"],
        logic_rows["no_loop0_adapters"],
        logic_rows["both_adapters_off_bg_on"],
        logic_rows["base_unmodified"],
    )

    def _pair_rep(ref_name: str, cand_name: str) -> Dict[str, object]:
        ps = paired_score(logic_rows[ref_name], logic_rows[cand_name])
        p_val = exact_mcnemar_two_sided(ps["recoveries"], ps["regressions"])
        vals = np.asarray(list(ps["world_effects"].values()), dtype=np.float64)
        rng = np.random.default_rng(20261214)
        bm = vals[rng.integers(0, len(vals), size=(10000, len(vals)))].mean(axis=1)
        lo, hi = np.percentile(bm, [2.5, 97.5])
        return {
            "ref": ref_name,
            "cand": cand_name,
            "n_worlds": ps["n_worlds"],
            "ref_acc": all_summaries[ref_name]["logic_acc"],
            "cand_acc": all_summaries[cand_name]["logic_acc"],
            "delta_pp": round(ps["item_delta"] * 100.0, 3),
            "ci95_pp": [round(float(lo) * 100.0, 3), round(float(hi) * 100.0, 3)],
            "recoveries": ps["recoveries"],
            "regressions": ps["regressions"],
            "exact_sign_p": p_val,
        }

    registered_contrasts = {
        "factorial_interaction_d": {
            "delta_pp": factorial["exact_interaction_pp"],
            "ci95_pp": factorial["stratified_bootstrap_95ci_pp"],
            "exact_sign_p": factorial["world_sign_test"]["sign_p_two_sided"],
        },
        "full_v2_vs_cell00_bg": _pair_rep("both_adapters_off_bg_on", "full_v2_routed"),
        "full_v2_vs_base": _pair_rep("base_unmodified", "full_v2_routed"),
        "cell00_bg_vs_base": _pair_rep("base_unmodified", "both_adapters_off_bg_on"),
        "remove_loop0_from_full": _pair_rep("full_v2_routed", "no_loop0_adapters"),
        "remove_loop1_from_full": _pair_rep("full_v2_routed", "no_loop1_adapters"),
        "full_v2_vs_sham_both_s1": _pair_rep("sham_both_bg_on_s1", "full_v2_routed"),
        "full_v2_vs_sham_both_s2": _pair_rep("sham_both_bg_on_s2", "full_v2_routed"),
        "loop1_only_vs_sham_loop1_s1": _pair_rep("sham_loop1_bg_on_s1", "no_loop0_adapters"),
        "loop1_only_vs_sham_loop1_s2": _pair_rep("sham_loop1_bg_on_s2", "no_loop0_adapters"),
        "loop0_only_vs_sham_loop0_s1": _pair_rep("sham_loop0_bg_on_s1", "no_loop1_adapters"),
        "remove_bridge_all": _pair_rep("full_v2_routed", "no_bridge_all"),
        "remove_bridge_mlp_only": _pair_rep("full_v2_routed", "no_bridge_mlp_only"),
        "remove_loop1_gates": _pair_rep("full_v2_routed", "no_loop1_gates"),
        "bridge_mlp_only_vs_base": _pair_rep("base_unmodified", "both_adapters_off_bridge_mlp_only"),
    }
    holm_p = holm_bonferroni({k: v["exact_sign_p"] for k, v in registered_contrasts.items()})
    for k, hp in holm_p.items():
        registered_contrasts[k]["holm_p_15"] = hp

    # Out-of-sample (160 fresh worlds) physical dose mismatch audit for every repaired sham!
    oos_sham_audit = {}
    sham_target_map = [
        ("sham_both_bg_on_s1", "full_v2_routed", "both"),
        ("sham_both_bg_on_s2", "full_v2_routed", "both"),
        ("sham_loop1_bg_on_s1", "no_loop0_adapters", "loop1"),
        ("sham_loop1_bg_on_s2", "no_loop0_adapters", "loop1"),
        ("sham_loop0_bg_on_s1", "no_loop1_adapters", "loop0"),
    ]
    for sname, tname, pmode in sham_target_map:
        st_tel = all_summaries[sname]["telemetry_logic_vs_bg_cell00"]
        tg_tel = all_summaries[tname]["telemetry_logic_vs_bg_cell00"]
        e0 = abs(st_tel["loop0_rms_disp_mean"] - tg_tel["loop0_rms_disp_mean"]) / max(tg_tel["loop0_rms_disp_mean"], 1e-8) if pmode in ("both", "loop0") else 0.0
        e1 = abs(st_tel["loop1_rms_disp_mean"] - tg_tel["loop1_rms_disp_mean"]) / max(tg_tel["loop1_rms_disp_mean"], 1e-8) if pmode in ("both", "loop1") else 0.0
        oos_sham_audit[sname] = {
            "matched_target": tname,
            "pass_mode": pmode,
            "target_oos_h0_disp_vs_bg": tg_tel["loop0_rms_disp_mean"],
            "sham_oos_h0_disp_vs_bg": st_tel["loop0_rms_disp_mean"],
            "oos_rel_h0_mismatch_pct": round(e0 * 100.0, 3),
            "target_oos_h1_disp_vs_bg": tg_tel["loop1_rms_disp_mean"],
            "sham_oos_h1_disp_vs_bg": st_tel["loop1_rms_disp_mean"],
            "oos_rel_h1_mismatch_pct": round(e1 * 100.0, 3),
            "within_10pct_oos": bool(max(e0, e1) <= 0.10),
        }

    report = {
        "phase": "P0_Complete_Recurrent_Synergy_Factorial_and_Repaired_Shams",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "n_model_roots": 1,
        "worlds04_sha256": sha256_file(worlds_path),
        "published_v2_checkpoint_sha256": ckpt_hashes,
        "batch_parity_audit": batch_parity,
        "repaired_sham_calibration_train_only": calib_receipt,
        "repaired_sham_oos_dose_audit": oos_sham_audit,
        "complete_2x2_factorial": {k: v for k, v in factorial.items() if k != "world_interactions"},
        "registered_contrasts_holm15": registered_contrasts,
        "conditions": all_summaries,
        "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
        "total_elapsed_s": round(time.time() - t_start, 2),
    }
    _save_json(out_dir / "p0_factorial_summary.json", report)
    _save_json(out_dir / "p0_factorial_world_interactions.json", factorial["world_interactions"])
    print("\n=== P0 COMPLETE 2x2 FACTORIAL RESULT ===", flush=True)
    print(json.dumps({k: v for k, v in factorial.items() if k != "world_interactions"}, indent=2), flush=True)

    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, required=True)
    ap.add_argument("--run02-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--worlds-path", type=Path, required=True)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    args = ap.parse_args()
    run_p0(args.nanbeige_dir, args.run02_dir, args.out_dir, args.worlds_path, args.max_new_tokens, args.eval_batch_size)
    print("P0_SYNERGY_COMPLETE", flush=True)
