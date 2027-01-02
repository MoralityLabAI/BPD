#!/usr/bin/env python3
"""BD-EXIT-04 Phase 3: True Online Held-Out Evaluation on Fresh Disjoint Single-Token & Multi-Token Decode Cohorts.

Executes strictly AFTER `PREREGISTRATION.md` and `frozen_heads/frozen_{arm}.json` are committed & pushed:
  - Part A (`fresh04_st_test`): 120 brand-new disjoint roots = 240 plays across 6 balanced families (single-token).
  - Part B (`fresh04_mt_test`): 90 brand-new disjoint roots = 180 unforced full multi-token JSON greedy generations
    with `VisitIndexedHybridCache` (prefill-gated per-prompt stopping + Caterpillar per-layer residual reuse across
    prefill AND every decode token, keeping difficult cases at full 44v exact depth!).

Zero online JVP, zero hindsight, rotating per-play policy order paired with `full_44v`, live `torch.cuda.synchronize()`
end-to-end wall-clock latency, and identical promotion gate (`>=20%` wall sav, `<=2 pp` loss, 95% CI `>= -2.0 pp`,
worst-family `>= -5.0 pp`, early-exit rate in `[5%, 95%]`).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_04.caterpillar_runner import (  # noqa: E402
    QwenLoopedCaterpillarRunner,
    VisitIndexedHybridCache,
    sha256_file,
)
from bd_exit_04.cohorts import (  # noqa: E402
    ALL_MT_FAMILIES,
    ALL_ST_FAMILIES,
    build_fresh04_test_cohorts,
    score_multitoken_json,
)
from bd_exit_04.stopping_heads import (  # noqa: E402
    json_sha256,
    paired_root_bootstrap_ni,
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


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _load_gpu_bundle(bundle: dict[str, Any], npz_path: Path, K_st: int, K_mt: int, dev: torch.device) -> dict[str, Any]:
    got_sha = sha256_file(npz_path)
    assert got_sha == bundle["weights_npz_sha256"], f"Weights npz SHA mismatch: {got_sha} != {bundle['weights_npz_sha256']}"
    arrs = np.load(npz_path)

    def t(name: str) -> torch.Tensor:
        return torch.tensor(arrs[name], dtype=torch.float32, device=dev)

    tl_gpu: list[dict[str, Any]] = []
    for s, sm in enumerate(bundle["tuned_lens_meta"]):
        sd: dict[str, Any] = {}
        for nc_s, meta in sm.items():
            if meta["kind"] == "binary":
                sd[nc_s] = {"kind": "binary", "w": t(f"tl_s{s}_nc{nc_s}_w"), "b": float(meta["b"])}
            else:
                sd[nc_s] = {
                    "kind": "multiclass",
                    "n_classes": int(meta["n_classes"]),
                    "W": t(f"tl_s{s}_nc{nc_s}_W"),
                    "b": t(f"tl_s{s}_nc{nc_s}_b"),
                }
        tl_gpu.append(sd)

    st_step_gpu: dict[str, list[dict[str, Any]]] = {c: [] for c in CONTROLLER_ORDER}
    for s in range(K_st):
        for cname in CONTROLLER_ORDER:
            meta = bundle["st_step_models_meta"][cname][s]
            st_step_gpu[cname].append({
                "mu": t(f"st_{cname}_s{s}_mu"),
                "sd": t(f"st_{cname}_s{s}_sd"),
                "w": t(f"st_{cname}_s{s}_w"),
                "b": float(meta["bias"]),
            })

    mt_step_gpu: dict[str, list[dict[str, Any]]] = {c: [] for c in MT_CONTROLLER_ORDER}
    for s in range(K_mt):
        for cname in MT_CONTROLLER_ORDER:
            meta = bundle["mt_step_models_meta"][cname][s]
            mt_step_gpu[cname].append({
                "mu": t(f"mt_{cname}_s{s}_mu"),
                "sd": t(f"mt_{cname}_s{s}_sd"),
                "w": t(f"mt_{cname}_s{s}_w"),
                "b": float(meta["bias"]),
            })
    return {"tl": tl_gpu, "step": st_step_gpu, "mt_step": mt_step_gpu}


def _margin_probe_gpu(head: dict[str, Any], h_last: torch.Tensor) -> tuple[float, float, int]:
    hv = h_last.float()
    if head["kind"] == "binary":
        z = float((torch.dot(hv, head["w"]) + head["b"]).item())
        p1 = 1.0 / (1.0 + math.exp(-max(min(z, 35.0), -35.0)))
        p1 = min(max(p1, 1e-12), 1.0 - 1e-12)
        ent = -(p1 * math.log(p1) + (1.0 - p1) * math.log(1.0 - p1)) / math.log(2.0)
        return abs(z), ent, (1 if z > 0.0 else 0)
    lg = torch.matmul(hv, head["W"]) + head["b"]
    t2 = torch.topk(lg, k=2)
    margin = float((t2.values[0] - t2.values[1]).item())
    pred = int(t2.indices[0].item())
    P = torch.softmax(lg, dim=-1).clamp(min=1e-12)
    ent = float((-(P * torch.log(P)).sum() / math.log(float(head["n_classes"]))).item())
    return margin, ent, pred


def _score_linear_gpu(m: dict[str, Any], x: torch.Tensor) -> float:
    xs = torch.clamp((x - m["mu"]) / m["sd"], -8.0, 8.0)
    z = torch.dot(xs, m["w"]) + m["b"]
    return float(torch.sigmoid(torch.clamp(z, -35.0, 35.0)).item())


def _build_state_vec_gpu(h_cur: torch.Tensor, h_prev_dec: torch.Tensor | None, extra: list[float] | None = None) -> tuple[torch.Tensor, float]:
    norm_cur = torch.linalg.vector_norm(h_cur) + 1e-8
    if h_prev_dec is None:
        dh = torch.zeros_like(h_cur)
        disp = norm_cur
        rel_disp = torch.ones_like(norm_cur)
        cos = torch.zeros_like(norm_cur)
    else:
        dh = h_cur - h_prev_dec
        norm_prev = torch.linalg.vector_norm(h_prev_dec) + 1e-8
        disp = torch.linalg.vector_norm(dh)
        rel_disp = disp / norm_prev
        cos = torch.dot(h_cur, h_prev_dec) / (norm_cur * norm_prev)
    traj = torch.stack([torch.log1p(norm_cur), torch.log1p(disp), rel_disp, cos])
    if extra is not None:
        ex_t = torch.tensor(extra, dtype=torch.float32, device=h_cur.device)
        return torch.cat([h_cur, dh, traj, ex_t], dim=0), float(rel_disp.item())
    return torch.cat([h_cur, dh, traj], dim=0), float(rel_disp.item())


@torch.inference_mode()
def _run_st_online(
    runner: QwenLoopedCaterpillarRunner,
    ids_t: torch.Tensor,
    cands: list[int],
    gt_idx: int,
    pol: dict[str, Any],
    gpu_bundle: dict[str, Any],
    layer_alphas: dict[int, float],
    primary_reuse_mode: str,
    dev: torch.device,
) -> dict[str, Any]:
    """True online single-token execution: static (`full_44v` / `static_reuse` / `static_skip`) or adaptive stop+reuse."""
    ladder = runner.ladder
    K = len(ladder) - 1
    dec_by_visit = {int(d["decision_visit"]): d for d in ladder[:K]}
    kind = pol["kind"]
    nc = len(cands)

    _sync(dev)
    t0 = time.perf_counter()

    h = runner.backbone.model.embed_tokens(ids_t)
    masks, pos_emb, text_pos = runner.build_masks_and_rope(h, None, None, None)

    if kind in ("baseline", "static"):
        bypass_set: set[int] = set(pol["bypass_visits"])
        tail_mode = pol.get("tail_mode", "skip")
        cd: dict[int, torch.Tensor] = {}
        exact_v = 0
        for v_idx, phys in enumerate(runner.order):
            if v_idx in bypass_set:
                if tail_mode == "reuse_1":
                    h = h + cd[phys]
                elif tail_mode == "reuse_a":
                    h = h + (layer_alphas.get(v_idx, 1.0) * cd[phys]).to(h.dtype)
                elif tail_mode == "skip":
                    pass
            else:
                h_in = h
                h = runner.run_layer(phys, h_in, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
                exact_v += 1
                if 4 <= phys <= 15:
                    cd[phys] = h - h_in
        lg = runner.readout_cands(h[0, -1], cands)
        pred = int(torch.argmax(lg).item())
        _sync(dev)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "pred": pred,
            "correct": int(pred == gt_idx),
            "total_ms": total_ms,
            "exact_visits": exact_v,
            "early_exit": int(exact_v < 44),
            "exit_step": pol.get("static_step", -1),
        }

    # Adaptive online execution
    ctrl = pol["ctrl"]
    tau = float(pol["tau"])
    tail_mode = "skip" if ctrl == "stop_head_skip" else primary_reuse_mode
    need_bpd = (ctrl == "stop_head_reuse_bpd")
    need_delta = (tail_mode != "skip") or need_bpd

    cd = {}
    ch_in_last: dict[int, torch.Tensor] = {}
    cos_acc: list[float] = []
    dr_acc: list[float] = []
    h_prev_dec: torch.Tensor | None = None
    prev_m, prev_c, streak = 0.0, -1, 0
    chosen_bypass: set[int] = set()
    k_exit = K
    exact_v = 0
    stopped = False

    for v_idx, phys in enumerate(runner.order):
        if stopped and v_idx in chosen_bypass:
            if tail_mode == "reuse_1":
                h = h + cd[phys]
            elif tail_mode == "reuse_a":
                h = h + (layer_alphas.get(v_idx, 1.0) * cd[phys]).to(h.dtype)
            elif tail_mode == "skip":
                pass
            continue

        h_in = h
        h = runner.run_layer(phys, h_in, masks, pos_emb, text_pos, cache=None, v_idx=v_idx)
        exact_v += 1
        if need_delta and 4 <= phys <= 15:
            delta = h - h_in
            if need_bpd and phys in cd:
                dl = delta[0, -1].float()
                pl = cd[phys][0, -1].float()
                cos_acc.append(float((torch.dot(dl, pl) / (dl.norm().clamp_min(1e-8) * pl.norm().clamp_min(1e-8))).item()))
                hi_l = h_in[0, -1].float()
                hp_l = ch_in_last[phys]
                dr_acc.append(float(((hi_l - hp_l).norm() / hi_l.norm().clamp_min(1e-8)).item()))
            cd[phys] = delta
            if need_bpd:
                ch_in_last[phys] = h_in[0, -1].float()

        if not stopped and v_idx in dec_by_visit:
            dec = dec_by_visit[v_idx]
            s_idx = int(dec["step"])
            h_cur = h[0, -1].float()
            if ctrl == "tuned_margin_reuse":
                m_val, ent_val, pred_val = _margin_probe_gpu(gpu_bundle["tl"][s_idx][str(nc)], h_cur)
                dm = m_val if s_idx == 0 else abs(m_val - prev_m)
                flip = 0.0 if s_idx == 0 else (1.0 if pred_val != prev_c else 0.0)
                streak = 1 if (s_idx == 0 or pred_val != prev_c) else (streak + 1)
                prev_m, prev_c = m_val, pred_val
                fv = torch.tensor([m_val, ent_val, dm, flip, float(streak)], dtype=torch.float32, device=dev)
                score = _score_linear_gpu(gpu_bundle["step"][ctrl][s_idx], fv)
            elif ctrl == "resid_norm_reuse":
                _, rel_d = _build_state_vec_gpu(h_cur, h_prev_dec)
                h_prev_dec = h_cur.clone()
                fv = torch.tensor([rel_d], dtype=torch.float32, device=dev)
                score = _score_linear_gpu(gpu_bundle["step"][ctrl][s_idx], fv)
            else:
                extra = None
                if need_bpd:
                    extra = [float(np.mean(cos_acc)) if cos_acc else 0.0, float(np.mean(dr_acc)) if dr_acc else 1.0]
                    cos_acc.clear()
                    dr_acc.clear()
                xv, _ = _build_state_vec_gpu(h_cur, h_prev_dec, extra=extra)
                h_prev_dec = h_cur.clone()
                score = _score_linear_gpu(gpu_bundle["step"][ctrl][s_idx], xv)

            if score >= tau:
                k_exit = s_idx
                chosen_bypass = set(dec["bypass_visits"])
                stopped = True

    lg = runner.readout_cands(h[0, -1], cands)
    pred = int(torch.argmax(lg).item())
    _sync(dev)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "pred": pred,
        "correct": int(pred == gt_idx),
        "total_ms": total_ms,
        "exact_visits": exact_v,
        "early_exit": int(k_exit < K),
        "exit_step": k_exit,
    }


@torch.inference_mode()
def _run_mt_online_decode(
    runner: QwenLoopedCaterpillarRunner,
    prompt_ids: list[int],
    play: dict[str, Any],
    tok: Any,
    eos_ids: set[int],
    pol: dict[str, Any],
    gpu_bundle: dict[str, Any],
    layer_alphas: dict[int, float],
    primary_reuse_mode: str,
    dev: torch.device,
) -> dict[str, Any]:
    """True online `bs=1` autoregressive greedy JSON generation with `VisitIndexedHybridCache` (`M4_1`-protected ladder).

    During prefill (`step == 0`), the cheap multi-token stopping head runs online at each `mt_ladder` boundary
    and selects the prompt's exact-vs-reuse plan (keeping difficult prompts at full 44v exact!). That exact plan
    then executes cache-consistently through prefill AND every autoregressive decode token `t = 1..T`.
    """
    ladder = runner.mt_ladder
    K = len(ladder) - 1
    dec_by_visit = {int(d["decision_visit"]): d for d in ladder[:K]}
    kind = pol["kind"]
    max_new = int(play["max_new_tokens"])

    _sync(dev)
    t0 = time.perf_counter()

    cache = VisitIndexedHybridCache(runner.order, runner.layer_types)
    cur_ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    cur_pos = torch.arange(len(prompt_ids), dtype=torch.long, device=dev).unsqueeze(0)

    if kind in ("baseline", "static"):
        chosen_bypass: set[int] = set(pol["bypass_visits"])
        tail_mode = pol.get("tail_mode", "skip")
        stopped = True
        k_exit = pol.get("static_step", K)
    else:
        ctrl = pol["ctrl"]
        tau = float(pol["tau"])
        tail_mode = "skip" if ctrl == "stop_head_skip" else primary_reuse_mode
        chosen_bypass = set()
        stopped = False
        k_exit = K

    need_bpd = (kind == "adaptive" and pol["ctrl"] == "stop_head_reuse_bpd")
    gen_toks: list[int] = []
    tot_exact_visits = 0
    steps = 0

    for step in range(max_new):
        steps += 1
        h = runner.backbone.model.embed_tokens(cur_ids)
        masks, pos_emb, text_pos = runner.build_masks_and_rope(h, None, cur_pos, cache)
        cd: dict[int, torch.Tensor] = {}
        ch_in_last: dict[int, torch.Tensor] = {}
        cos_acc: list[float] = []
        dr_acc: list[float] = []
        h_prev_dec: torch.Tensor | None = None
        prev_m, prev_c, streak = 0.0, -1, 0

        for v_idx, phys in enumerate(runner.order):
            if stopped and v_idx in chosen_bypass:
                if tail_mode == "reuse_1":
                    h = h + cd[phys]
                elif tail_mode == "reuse_a":
                    h = h + (layer_alphas.get(v_idx, 1.0) * cd[phys]).to(h.dtype)
                elif tail_mode == "skip":
                    pass
                continue

            h_in = h
            h = runner.run_layer(phys, h_in, masks, pos_emb, text_pos, cache=cache, v_idx=v_idx)
            tot_exact_visits += 1
            if 4 <= phys <= 15:
                delta = h - h_in
                if step == 0 and need_bpd and not stopped and phys in cd:
                    dl = delta[0, -1].float()
                    pl = cd[phys][0, -1].float()
                    cos_acc.append(float((torch.dot(dl, pl) / (dl.norm().clamp_min(1e-8) * pl.norm().clamp_min(1e-8))).item()))
                    hi_l = h_in[0, -1].float()
                    hp_l = ch_in_last[phys]
                    dr_acc.append(float(((hi_l - hp_l).norm() / hi_l.norm().clamp_min(1e-8)).item()))
                cd[phys] = delta
                if step == 0 and need_bpd and not stopped:
                    ch_in_last[phys] = h_in[0, -1].float()

            if step == 0 and not stopped and v_idx in dec_by_visit:
                dec = dec_by_visit[v_idx]
                s_idx = int(dec["step"])
                h_cur = h[0, -1].float()
                ctrl = pol["ctrl"]
                if ctrl == "resid_norm_reuse":
                    _, rel_d = _build_state_vec_gpu(h_cur, h_prev_dec)
                    h_prev_dec = h_cur.clone()
                    fv = torch.tensor([rel_d], dtype=torch.float32, device=dev)
                    score = _score_linear_gpu(gpu_bundle["mt_step"][ctrl][s_idx], fv)
                else:
                    extra = None
                    if need_bpd:
                        extra = [float(np.mean(cos_acc)) if cos_acc else 0.0, float(np.mean(dr_acc)) if dr_acc else 1.0]
                        cos_acc.clear()
                        dr_acc.clear()
                    xv, _ = _build_state_vec_gpu(h_cur, h_prev_dec, extra=extra)
                    h_prev_dec = h_cur.clone()
                    score = _score_linear_gpu(gpu_bundle["mt_step"][ctrl][s_idx], xv)

                if score >= float(pol["tau"]):
                    k_exit = s_idx
                    chosen_bypass = set(dec["bypass_visits"])
                    stopped = True

        # After step 0 finishes, lock stopped=True (difficult prompts stay at chosen_bypass=set() -> full 44v!)
        if step == 0:
            stopped = True

        lg = runner.backbone.lm_head(runner.backbone.model.norm(h)[:, -1, :]).float()
        nxt = int(torch.argmax(lg, dim=-1).item())
        if nxt in eos_ids:
            break
        gen_toks.append(nxt)
        cur_ids = torch.tensor([[nxt]], dtype=torch.long, device=dev)
        cur_pos = cur_pos[:, -1:] + 1

    _sync(dev)
    total_ms = (time.perf_counter() - t0) * 1000.0
    txt = tok.decode(gen_toks, skip_special_tokens=True)
    sc = score_multitoken_json(txt, play)
    v_per_step = tot_exact_visits / max(1, steps)
    return {
        "correct": int(sc["exact_match"]),
        "json_valid": int(sc["json_valid"]),
        "value_or_count_ok": int(sc["value_or_count_ok"]),
        "key_or_mod_ok": int(sc["key_or_mod_ok"]),
        "total_ms": total_ms,
        "gen_tokens": len(gen_toks),
        "decode_steps": steps,
        "exact_visits_per_step": round(v_per_step, 3),
        "early_exit": int(len(chosen_bypass) > 0),
        "exit_step": k_exit,
    }


def _summarize(
    pol_name: str,
    kind: str,
    op_point: str,
    rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    plays: list[dict[str, Any]],
    families: tuple[str, ...],
    *,
    is_mt: bool = False,
) -> dict[str, Any]:
    acc = [r["correct"] for r in rows]
    bacc = [r["correct"] for r in base_rows]
    rids = [p["root_id"] for p in plays]
    paired = paired_root_bootstrap_ni(acc, bacc, rids)

    by_r: dict[str, list[int]] = {}
    for p, r in zip(plays, rows):
        by_r.setdefault(p["root_id"], []).append(r["correct"])
    both_cf = float(np.mean([int(all(v == 1 for v in vs)) for vs in by_r.values()]))

    v_key = "exact_visits_per_step" if is_mt else "exact_visits"
    per_fam: dict[str, Any] = {}
    worst_fam = ("", 0.0)
    for fam in families:
        idx = [i for i, p in enumerate(plays) if p["family"] == fam]
        fa = float(np.mean([acc[i] for i in idx]))
        fb = float(np.mean([bacc[i] for i in idx]))
        fv = float(np.mean([rows[i][v_key] for i in idx]))
        fd = fa - fb
        per_fam[fam] = {"n_plays": len(idx), "acc": round(fa, 5), "delta_vs_44v": round(fd, 5), "mean_v": round(fv, 3)}
        if fd < worst_fam[1] or worst_fam[0] == "":
            worst_fam = (fam, fd)

    mean_wall = float(np.mean([r["total_ms"] for r in rows]))
    base_wall = float(np.mean([r["total_ms"] for r in base_rows]))
    wall_sav = (base_wall - mean_wall) / max(base_wall, 1e-9)
    pair_ratios = [(b["total_ms"] - r["total_ms"]) / max(b["total_ms"], 1e-9) for r, b in zip(rows, base_rows)]
    med_pair_sav = float(np.median(pair_ratios))
    mean_v = float(np.mean([r[v_key] for r in rows]))
    early_rate = float(np.mean([r["early_exit"] for r in rows]))
    full_rate = 1.0 - early_rate

    nontrivial = (0.05 <= early_rate <= 0.95) if kind == "adaptive" else True
    gate_pass = (
        pol_name != "full_44v"
        and wall_sav >= 0.20
        and paired["delta"] >= -0.02
        and paired["ni_pass_2pp"]
        and worst_fam[1] >= -0.05
        and nontrivial
    )
    out: dict[str, Any] = {
        "policy": pol_name,
        "kind": kind,
        "op_point": op_point,
        "n_plays": len(rows),
        "n_roots": len(by_r),
        "acc": round(float(np.mean(acc)), 5),
        "full_44v_acc": round(float(np.mean(bacc)), 5),
        "delta_acc_vs_44v": paired["delta"],
        "ci_95_vs_44v": paired["ci_95"],
        "ni_pass_2pp": paired["ni_pass_2pp"],
        "mcnemar_p_vs_44v": paired["mcnemar_p"],
        "both_cf_rate": round(both_cf, 5),
        "worst_fam": worst_fam[0],
        "worst_fam_delta": round(worst_fam[1], 5),
        "mean_exact_visits": round(mean_v, 3),
        "visit_savings_pct": round(((44.0 - mean_v) / 44.0) * 100.0, 2),
        "early_exit_rate": round(early_rate, 4),
        "full_depth_retained_rate": round(full_rate, 4),
        "mean_wall_ms": round(mean_wall, 3),
        "base_wall_ms": round(base_wall, 3),
        "wall_savings_pct": round(wall_sav * 100.0, 2),
        "median_paired_wall_savings_pct": round(med_pair_sav * 100.0, 2),
        "nontrivial_early_exit": nontrivial,
        "promotion_gate_pass": bool(gate_pass),
        "verdict": "BASELINE" if pol_name == "full_44v" else ("PROMOTE" if gate_pass else "KEEP_FULL_44V"),
        "per_family": per_fam,
    }
    if is_mt:
        out["json_valid_rate"] = round(float(np.mean([r["json_valid"] for r in rows])), 5)
        out["value_or_count_rate"] = round(float(np.mean([r["value_or_count_ok"] for r in rows])), 5)
        out["key_or_mod_rate"] = round(float(np.mean([r["key_or_mod_ok"] for r in rows])), 5)
        out["mean_gen_tokens"] = round(float(np.mean([r["gen_tokens"] for r in rows])), 2)
        tot_toks = sum(r["gen_tokens"] for r in rows)
        tot_s = sum(r["total_ms"] for r in rows) / 1000.0
        out["toks_per_sec"] = round(tot_toks / max(tot_s, 1e-9), 2)
    return out


def _h2h(name_a: str, rows_a: list[dict[str, Any]], name_b: str, rows_b: list[dict[str, Any]], plays: list[dict[str, Any]], is_mt: bool = False) -> dict[str, Any]:
    rids = [p["root_id"] for p in plays]
    aa = [r["correct"] for r in rows_a]
    ab = [r["correct"] for r in rows_b]
    p = paired_root_bootstrap_ni(aa, ab, rids)
    wa = float(np.mean([r["total_ms"] for r in rows_a]))
    wb = float(np.mean([r["total_ms"] for r in rows_b]))
    v_key = "exact_visits_per_step" if is_mt else "exact_visits"
    return {
        "a": name_a,
        "b": name_b,
        "acc_a": round(float(np.mean(aa)), 5),
        "acc_b": round(float(np.mean(ab)), 5),
        "delta_acc_pp": round(p["delta"] * 100.0, 2),
        "ci_95_pp": [round(p["ci_95"][0] * 100.0, 2), round(p["ci_95"][1] * 100.0, 2)],
        "wins": p["wins"],
        "losses": p["losses"],
        "mcnemar_p": p["mcnemar_p"],
        "wall_a_ms": round(wa, 2),
        "wall_b_ms": round(wb, 2),
        "wall_diff_pct": round(((wa - wb) / max(wb, 1e-9)) * 100.0, 2),
        "v_a": round(float(np.mean([r[v_key] for r in rows_a])), 2),
        "v_b": round(float(np.mean([r[v_key] for r in rows_b])), 2),
    }


def _run_arm(
    arm: str,
    model_dir: Path,
    tok: Any,
    st_plays: list[dict[str, Any]],
    mt_plays: list[dict[str, Any]],
    cohort_manifest: dict[str, Any],
    frozen_dir: Path,
    out_dir: Path,
) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bp = frozen_dir / f"frozen_{arm}.json"
    bundle = json.loads(bp.read_text(encoding="utf-8"))
    b_copy = dict(bundle)
    b_sha = b_copy.pop("bundle_sha256")
    assert json_sha256(b_copy) == b_sha

    runner = QwenLoopedCaterpillarRunner(arm, model_dir, device=str(dev))
    w_before = runner.weights_sha256
    ladder = runner.ladder
    mt_ladder = runner.mt_ladder
    K_st = len(ladder) - 1
    K_mt = len(mt_ladder) - 1
    st_mode = bundle["st_reuse_mode"]
    mt_mode = bundle["mt_reuse_mode"]
    layer_alphas = {int(k): float(v) for k, v in bundle["train_layer_alphas"].items()}
    gpu_bundle = _load_gpu_bundle(bundle, frozen_dir / bundle["weights_npz_file"], K_st, K_mt, dev)

    eos_ids = {int(tok.eos_token_id)} if tok.eos_token_id is not None else set()
    for special in ("<|im_end|>", "<|endoftext|>"):
        tid = tok.convert_tokens_to_ids(special)
        if tid is not None and tid >= 0:
            eos_ids.add(int(tid))

    # Build static reference steps (12v saved & 8v saved on respective ladders)
    step_12v = next(d for d in ladder if d["gross_saved"] == 12)
    step_8v = next(d for d in ladder if d["gross_saved"] == 8)
    mt_step_12v = next(d for d in mt_ladder if d["gross_saved"] == 12)
    mt_step_8v = next(d for d in mt_ladder if d["gross_saved"] == 8)

    # ===== PART A: Fresh Single-Token 6-Family Cohort (n=240) =====
    st_pols: list[dict[str, Any]] = [
        {"name": "full_44v", "kind": "baseline", "op_point": "full", "bypass_visits": ()},
        {"name": "static_skip_12v", "kind": "static", "op_point": "static", "bypass_visits": step_12v["bypass_visits"], "tail_mode": "skip", "static_step": step_12v["step"]},
        {"name": "static_reuse_12v", "kind": "static", "op_point": "static", "bypass_visits": step_12v["bypass_visits"], "tail_mode": st_mode, "static_step": step_12v["step"]},
        {"name": "static_reuse_8v", "kind": "static", "op_point": "static", "bypass_visits": step_8v["bypass_visits"], "tail_mode": st_mode, "static_step": step_8v["step"]},
    ]
    for op in ("gate_ni_2pp", "matched_25pct"):
        for cname in CONTROLLER_ORDER:
            st_pols.append({
                "name": f"{cname}@{op}",
                "kind": "adaptive",
                "op_point": op,
                "ctrl": cname,
                "tau": float(bundle["st_operating_points"][cname][op]["tau"]),
            })

    st_tok = []
    for p in st_plays:
        ids = tok.encode(p["prompt"], add_special_tokens=bool(p["add_special_tokens"]))
        cands = [int(tok.encode(cs, add_special_tokens=False)[0]) for cs in p["cand_strs"]]
        st_tok.append((torch.tensor([ids], dtype=torch.long, device=dev), cands, int(p["gold_cand_idx"])))

    # Warmup
    for wi in range(2):
        _run_st_online(runner, st_tok[wi][0], st_tok[wi][1], st_tok[wi][2], st_pols[0], gpu_bundle, layer_alphas, st_mode, dev)

    t_st0 = time.perf_counter()
    st_res: dict[str, list[dict[str, Any]]] = {p["name"]: [] for p in st_pols}
    n_sp = len(st_pols)
    for pi, (ids_t, cands, gt) in enumerate(st_tok):
        rot = pi % n_sp
        for j in range(n_sp):
            pol = st_pols[(rot + j) % n_sp]
            st_res[pol["name"]].append(_run_st_online(runner, ids_t, cands, gt, pol, gpu_bundle, layer_alphas, st_mode, dev))
        if (pi + 1) % 60 == 0 or (pi + 1) == len(st_tok):
            print(f"  [{arm} ST] {pi+1}/{len(st_tok)} plays ({time.perf_counter()-t_st0:.1f}s)", flush=True)

    st_summaries = [
        _summarize(pol["name"], pol["kind"], pol["op_point"], st_res[pol["name"]], st_res["full_44v"], st_plays, ALL_ST_FAMILIES, is_mt=False)
        for pol in st_pols
    ]
    st_h2h = []
    for op in ("gate_ni_2pp", "matched_25pct"):
        for a, b in (
            (f"stop_head_reuse@{op}", f"stop_head_skip@{op}"),
            (f"stop_head_jvp_reuse@{op}", f"stop_head_reuse@{op}"),
            (f"stop_head_jvp_reuse@{op}", f"stop_head_skip@{op}"),
            (f"stop_head_reuse@{op}", f"tuned_margin_reuse@{op}"),
            (f"stop_head_jvp_reuse@{op}", f"tuned_margin_reuse@{op}"),
            (f"stop_head_reuse@{op}", f"resid_norm_reuse@{op}"),
            (f"stop_head_reuse_bpd@{op}", f"stop_head_reuse@{op}"),
        ):
            st_h2h.append(_h2h(a, st_res[a], b, st_res[b], st_plays, is_mt=False))

    # ===== PART B: Fresh Multi-Token Autoregressive JSON Decode (n=180, M4_1-protected!) =====
    mt_pols: list[dict[str, Any]] = [
        {"name": "full_44v", "kind": "baseline", "op_point": "full", "bypass_visits": ()},
        {"name": "static_skip_12v", "kind": "static", "op_point": "static", "bypass_visits": mt_step_12v["bypass_visits"], "tail_mode": "skip", "static_step": mt_step_12v["step"]},
        {"name": "static_reuse_12v", "kind": "static", "op_point": "static", "bypass_visits": mt_step_12v["bypass_visits"], "tail_mode": mt_mode, "static_step": mt_step_12v["step"]},
        {"name": "static_reuse_8v", "kind": "static", "op_point": "static", "bypass_visits": mt_step_8v["bypass_visits"], "tail_mode": mt_mode, "static_step": mt_step_8v["step"]},
    ]
    for cname in MT_CONTROLLER_ORDER:
        mt_pols.append({
            "name": f"{cname}@mt_gate",
            "kind": "adaptive",
            "op_point": "mt_gate_ni_2pp",
            "ctrl": cname,
            "tau": float(bundle["mt_operating_points"][cname]["mt_gate_ni_2pp"]["tau"]),
        })
    for cname in ("stop_head_skip", "stop_head_reuse", "stop_head_jvp_reuse"):
        mt_pols.append({
            "name": f"{cname}@mt_15pct",
            "kind": "adaptive",
            "op_point": "mt_matched_15pct",
            "ctrl": cname,
            "tau": float(bundle["mt_operating_points"][cname]["mt_matched_15pct"]["tau"]),
        })

    mt_pids = [tok.encode(p["prompt"], add_special_tokens=False) for p in mt_plays]
    _run_mt_online_decode(runner, mt_pids[0], mt_plays[0], tok, eos_ids, mt_pols[0], gpu_bundle, layer_alphas, mt_mode, dev)

    t_mt0 = time.perf_counter()
    mt_res: dict[str, list[dict[str, Any]]] = {p["name"]: [] for p in mt_pols}
    n_mp = len(mt_pols)
    for pi, (pids, pl) in enumerate(zip(mt_pids, mt_plays)):
        rot = pi % n_mp
        for j in range(n_mp):
            pol = mt_pols[(rot + j) % n_mp]
            mt_res[pol["name"]].append(_run_mt_online_decode(runner, pids, pl, tok, eos_ids, pol, gpu_bundle, layer_alphas, mt_mode, dev))
        if (pi + 1) % 30 == 0 or (pi + 1) == len(mt_plays):
            print(f"  [{arm} MT] {pi+1}/{len(mt_plays)} full JSON decodes ({time.perf_counter()-t_mt0:.1f}s)", flush=True)

    mt_summaries = [
        _summarize(pol["name"], pol["kind"], pol["op_point"], mt_res[pol["name"]], mt_res["full_44v"], mt_plays, ALL_MT_FAMILIES, is_mt=True)
        for pol in mt_pols
    ]
    mt_h2h = []
    for a, b in (
        ("stop_head_reuse@mt_gate", "stop_head_skip@mt_gate"),
        ("stop_head_jvp_reuse@mt_gate", "stop_head_reuse@mt_gate"),
        ("stop_head_reuse@mt_15pct", "stop_head_skip@mt_15pct"),
        ("stop_head_jvp_reuse@mt_15pct", "stop_head_reuse@mt_15pct"),
        ("stop_head_reuse@mt_gate", "resid_norm_reuse@mt_gate"),
        ("stop_head_reuse_bpd@mt_gate", "stop_head_reuse@mt_gate"),
        ("static_reuse_12v", "static_skip_12v"),
    ):
        mt_h2h.append(_h2h(a, mt_res[a], b, mt_res[b], mt_plays, is_mt=True))

    w_after = runner.verify_weights_unchanged()
    assert w_before == w_after
    runner.close()

    st_prom = [s["policy"] for s in st_summaries if s["promotion_gate_pass"]]
    mt_prom = [s["policy"] for s in mt_summaries if s["promotion_gate_pass"]]
    both_prom = [p.split("@")[0] for p in st_prom if f"{p.split('@')[0]}@mt_gate" in mt_prom]

    receipt = {
        "schema": "bd-exit-04-online-test-v2",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_head": _git_head(),
        "arm": arm,
        "st_reuse_mode": st_mode,
        "mt_reuse_mode": mt_mode,
        "primary_reuse_mode": f"st={st_mode},mt={mt_mode}",
        "online_jvp_ops": 0,
        "base_weights_sha256_before": w_before,
        "base_weights_sha256_after": w_after,
        "frozen_bundle_sha256": b_sha,
        "weights_npz_sha256": bundle["weights_npz_sha256"],
        "cohort_manifest": cohort_manifest,
        "st_elapsed_s": round(time.perf_counter() - t_st0, 2),
        "mt_elapsed_s": round(time.perf_counter() - t_mt0, 2),
        "st_promoted": st_prom,
        "mt_promoted": mt_prom,
        "joint_promoted": both_prom,
        "arm_verdict": "PROMOTE" if both_prom else ("PROMOTE_ST_ONLY" if st_prom else ("PROMOTE_MT_ONLY" if mt_prom else "KEEP_FULL_44V")),
        "st_summaries": st_summaries,
        "st_head_to_head": st_h2h,
        "mt_summaries": mt_summaries,
        "mt_head_to_head": mt_h2h,
        "st_per_play": {
            pol["name"]: [
                {"play_id": st_plays[i]["play_id"], "root_id": st_plays[i]["root_id"], "family": st_plays[i]["family"], **st_res[pol["name"]][i]}
                for i in range(len(st_plays))
            ]
            for pol in st_pols
        },
        "mt_per_play": {
            pol["name"]: [
                {"play_id": mt_plays[i]["play_id"], "root_id": mt_plays[i]["root_id"], "family": mt_plays[i]["family"], **mt_res[pol["name"]][i]}
                for i in range(len(mt_plays))
            ]
            for pol in mt_pols
        },
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"online_test_{arm}.json"
    out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[Done] {out_p.name} | verdict={receipt['arm_verdict']} st_prom={st_prom} mt_prom={mt_prom}", flush=True)
    print("  --- SINGLE-TOKEN (n=240) ---")
    for s in st_summaries:
        print(f"    {s['policy']:30s} | v={s['mean_exact_visits']:5.2f} wall={s['mean_wall_ms']:5.1f}ms({s['wall_savings_pct']:+5.1f}%) | acc={s['acc']*100:5.1f}%({s['delta_acc_vs_44v']*100:+5.1f} CI[{s['ci_95_vs_44v'][0]*100:+.1f},{s['ci_95_vs_44v'][1]*100:+.1f}]) wf={s['worst_fam_delta']*100:+5.1f} bCF={s['both_cf_rate']*100:4.1f}% -> {s['verdict']}", flush=True)
    print("  --- MULTI-TOKEN AUTOREGRESSIVE JSON (n=180) ---")
    for s in mt_summaries:
        print(f"    {s['policy']:30s} | v={s['mean_exact_visits']:5.2f} wall={s['mean_wall_ms']:6.1f}ms({s['wall_savings_pct']:+5.1f}%) {s['toks_per_sec']:5.1f}t/s | ex={s['acc']*100:5.1f}%({s['delta_acc_vs_44v']*100:+5.1f} CI[{s['ci_95_vs_44v'][0]*100:+.1f},{s['ci_95_vs_44v'][1]*100:+.1f}]) wf={s['worst_fam_delta']*100:+5.1f} val={s['json_valid_rate']*100:4.1f}% -> {s['verdict']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--frozen-dir", type=Path, default=ROOT / "frozen_heads")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "receipts")
    ap.add_argument("--st-roots-per-family", type=int, default=20)
    ap.add_argument("--mt-roots-per-family", type=int, default=30)
    ap.add_argument("--arms", nargs="+", default=["30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    fresh = build_fresh04_test_cohorts(
        tok,
        st_roots_per_family=args.st_roots_per_family,
        mt_roots_per_family=args.mt_roots_per_family,
    )
    prereg_m = json.loads((args.out_dir / "fresh04_cohort_manifest.json").read_text(encoding="utf-8"))
    assert fresh["manifest"]["fresh04_st_test"]["sha256"] == prereg_m["fresh04_st_test"]["sha256"]
    assert fresh["manifest"]["fresh04_mt_test"]["sha256"] == prereg_m["fresh04_mt_test"]["sha256"]
    assert fresh["manifest"]["firewall"]["sealed_reads"] == 0

    for arm in args.arms:
        out_p = args.out_dir / f"online_test_{arm}.json"
        if args.skip_existing and out_p.exists():
            print(f"[Skip] {out_p.name} already exists", flush=True)
            continue
        _run_arm(arm, args.models_root / arm, tok, fresh["st_plays"], fresh["mt_plays"], fresh["manifest"], args.frozen_dir, args.out_dir)


if __name__ == "__main__":
    main()
