#!/usr/bin/env python3
"""BD-EXIT-02 Phase C: True Online Held-Out Execution Harness (ZERO hindsight, ZERO full-depth peeking).

Crosses:
  - Runners: `r487` (#487 verbatim, batched [6,1,H] FD6 JVP) x `r488` (#488 verbatim, 3-dir forward_ad JVP)
  - Schedules: `typed` (#487 A->B->M->C preserving) x `native_prefix` (#488 direct -> C8)
  - Arms: `30m_q2_ord` x `30m_q1_ord`

Instruments EVERY executed op live with `torch.cuda.synchronize()`:
  - `trunk_ms`, `tail_coda_ms`, `probe_margin_ms`, `cache_or_recompute_ms`, `jvp_ms`, `host_transfer_ms`
  - Exact analytic MACs/FLOPs charging every block, tail, recomputed stage, cache capture, JVP, margin probe,
    candidate `lm_head`, and any discarded branch (`0` for trunk-aligned ladders).
  - Interleaved rotating policy execution order per play so transient GPU contention cancels in paired wall ratios.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_02.cohorts import ALL_FAMILIES, build_reconciliation_cohorts  # noqa: E402
from bd_exit_02.controllers import (  # noqa: E402
    build_margin_features_sequence,
    eval_logistic_score,
    json_sha256,
    paired_root_bootstrap_ni,
    tuned_lens_step_summary,
)
from bd_exit_02.flops import (  # noqa: E402
    block_macs_to_flops,
    macs_cand_lm_head,
    macs_full_order,
    macs_tuned_lens_probe,
    stage_macs_cache_capture_overhead,
    stage_macs_full_seq,
    stage_macs_jvp_fd6,
    stage_macs_jvp_fwad_3dir,
)
from bd_exit_02.schedules import (  # noqa: E402
    get_fixed_reference_schedules,
    get_ladder,
    get_physical_order,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _load_r487_cls():
    pkg = types.ModuleType("deli_overlay")
    res = types.ModuleType("deli_overlay.resources")
    res.sha256_file = _sha256_file
    pkg.resources = res
    sys.modules.setdefault("deli_overlay", pkg)
    sys.modules.setdefault("deli_overlay.resources", res)
    spec = importlib.util.spec_from_file_location("runner_487_orig", ROOT / "bd_exit_02" / "runner_487_orig.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["runner_487_orig"] = mod
    spec.loader.exec_module(mod)
    return mod.TrainedGimmeBF16Runner


def _load_r488_cls():
    spec = importlib.util.spec_from_file_location("runner_488_orig", ROOT / "bd_exit_02" / "runner_488_orig.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["runner_488_orig"] = mod
    spec.loader.exec_module(mod)
    return mod.TrainedGimmeRunner


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm().item()), float(b.norm().item())
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(a, b).item() / (na * nb))


def _make_ortho_unit(base: torch.Tensor, *avoid: torch.Tensor) -> torch.Tensor:
    v = base.float().clone()
    for _ in range(2):
        for av in avoid:
            n2 = float(torch.dot(av, av).item())
            if n2 > 1e-12:
                v = v - (torch.dot(v, av) / n2) * av
    nv = float(v.norm().item())
    if nv < 1e-12:
        v = torch.zeros_like(base, dtype=torch.float32)
        v[0] = 1.0
        return v
    return v / nv


def _readout_cands(runner: Any, h_last: torch.Tensor, cand_ids: list[int]) -> torch.Tensor:
    xf = h_last.float()
    hn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + runner.rms_norm_eps) * runner._final_norm_w1
    wc = runner.weights["model.embed_tokens.weight"][cand_ids].float()
    return torch.matmul(wc, hn)


def _gpu_tuned_lens_heads(heads_json: list[dict[str, Any]], device: torch.device) -> list[dict[str, Any]]:
    gpu_heads: list[dict[str, Any]] = []
    for step_d in heads_json:
        sd: dict[str, Any] = {}
        for k, h in step_d.items():
            if h["kind"] == "binary":
                sd[k] = {
                    "kind": "binary",
                    "w": torch.tensor(h["w"], dtype=torch.float32, device=device),
                    "b": float(h["b"]),
                }
            else:
                sd[k] = {
                    "kind": "multiclass",
                    "n_classes": int(h["n_classes"]),
                    "W": torch.tensor(h["W"], dtype=torch.float32, device=device),
                    "b": torch.tensor(h["b"], dtype=torch.float32, device=device),
                }
        gpu_heads.append(sd)
    return gpu_heads


def _margin_probe_gpu(head: dict[str, Any], h_last: torch.Tensor) -> tuple[float, float, int]:
    """Compute `(abs_margin, entropy_norm, pred_class)` on GPU and sync scalar summary to host."""
    hv = h_last.float()
    if head["kind"] == "binary":
        z_t = torch.dot(hv, head["w"]) + head["b"]
        z = float(z_t.item())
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


def _eval_logistic_scalar(model: dict[str, Any], x_list: list[float]) -> float:
    return float(eval_logistic_score(model, np.asarray([x_list], dtype=np.float64))[0])


def _compute_jvp6_online(
    runner: Any,
    runner_tag: str,
    h_in_last: torch.Tensor,
    h_out_last: torch.Tensor,
    prev_delta: torch.Tensor,
    stage_seed: torch.Tensor,
    stage_caches: list[Any],
    cands: list[int],
    embed_w: torch.Tensor,
) -> tuple[list[float], int]:
    """Compute exact #487 6-feature JVP-flux vector using the runner's native JVP backend."""
    delta_k = h_out_last - h_in_last
    disp_abs = float(delta_k.norm().item())
    h_in_norm = float(h_in_last.norm().item())

    # Unsupervised top1-top2 contrast direction from candidate logit lens (zero gold labels!)
    lg_lens = _readout_cands(runner, h_out_last, cands)
    _, top2_i = torch.topk(lg_lens, k=2)
    wc = embed_w[cands].float()
    contrast_dir = wc[int(top2_i[0])] - wc[int(top2_i[1])]
    contrast_dir = contrast_dir / (contrast_dir.norm() + 1e-8)

    prev_d_norm = float(prev_delta.norm().item())
    u_k = (prev_delta / prev_d_norm) if prev_d_norm > 1e-12 else _make_ortho_unit(stage_seed, h_in_last)
    w_o = _make_ortho_unit(stage_seed, h_in_last, u_k)
    w_r = _make_ortho_unit(contrast_dir, h_in_last)

    if runner_tag == "r487":
        eps = 1e-3 * max(h_in_norm, 1.0)
        pert = torch.stack([
            h_in_last + eps * u_k, h_in_last - eps * u_k,
            h_in_last + eps * w_o, h_in_last - eps * w_o,
            h_in_last + eps * w_r, h_in_last - eps * w_r,
        ], dim=0).unsqueeze(1)
        yp = runner.run_stage_last_token_cached(pert, stage_caches)[:, 0, :]
        ju = (yp[0] - yp[1]) / (2.0 * eps)
        jo = (yp[2] - yp[3]) / (2.0 * eps)
        jr = (yp[4] - yp[5]) / (2.0 * eps)
    else:
        # Exact #488 verbatim forward_ad (3 single-dir calls because runner_488_orig does not expand batch)
        h_in_3d = h_in_last.view(1, 1, -1)
        u3 = torch.stack([u_k, w_o, w_r], dim=0).unsqueeze(1)
        js = []
        for j in range(3):
            _, jo_t = runner.exact_jvp_stage_last_token(h_in_3d, u3[j : j + 1], stage_caches)
            js.append(jo_t[0, 0])
        ju, jo, jr = js[0], js[1], js[2]

    jp = ju * prev_d_norm
    feats = [
        float((delta_k - jp).norm().item() / (disp_abs + float(jp.norm().item()) + 1e-8)),
        float(ju.norm().item()),
        _cos_sim(delta_k, ju),
        float((jo - w_o).norm().item()),
        float(jo.norm().item()),
        float((jr - w_r).norm().item()),
    ]
    return feats, macs_cand_lm_head(len(cands))


def _run_fixed_online(
    runner: Any,
    ids: torch.Tensor,
    cands: list[int],
    seq_order: tuple[int, ...],
    gt_idx: int,
    dev: torch.device,
) -> dict[str, Any]:
    S = int(ids.shape[1])
    _sync(dev)
    t0 = time.perf_counter()
    with torch.inference_mode():
        cos, sin = runner.rope(S)
        h = runner.embed(ids)
        for ph in seq_order:
            h, _ = runner.run_physical_block(h, ph, cos, sin, return_prefix_cache=False)
        lg = _readout_cands(runner, h[0, -1], cands)
        t_x0 = time.perf_counter()
        pred = int(torch.argmax(lg).item())
        _sync(dev)
        host_ms = (time.perf_counter() - t_x0) * 1000.0
    total_ms = (time.perf_counter() - t0) * 1000.0
    macs = macs_full_order(seq_order, S, len(cands))
    return {
        "pred": pred,
        "correct": int(pred == gt_idx),
        "total_ms": total_ms,
        "trunk_ms": total_ms - host_ms,
        "tail_coda_ms": 0.0,
        "probe_margin_ms": 0.0,
        "cache_or_recompute_ms": 0.0,
        "jvp_ms": 0.0,
        "host_transfer_ms": host_ms,
        "macs": macs,
        "flops": block_macs_to_flops(macs),
        "nominal_visits": len(seq_order),
        "eff_visits": float(len(seq_order)),
        "jvp_fires": 0,
        "checks": 0,
        "recompute_stages": 0,
        "discarded_branches": 0,
        "cand_coda_evals": 1,
        "early_exit": int(len(seq_order) < 44),
        "exit_step": -1,
        "trace": list(seq_order),
        "jvp_steps": [],
        "recomp_steps": [],
    }


def _run_adaptive_online(
    runner: Any,
    runner_tag: str,
    ids: torch.Tensor,
    cands: list[int],
    order: tuple[int, ...],
    ladder: list[dict[str, Any]],
    mode: str,
    params: dict[str, float],
    gpu_heads: list[dict[str, Any]],
    m_model: dict[str, Any],
    j_model: dict[str, Any],
    stage_seeds: list[torch.Tensor],
    gt_idx: int,
    dev: torch.device,
) -> dict[str, Any]:
    """True online controller execution: ZERO hindsight, charges EVERY cache/recompute/JVP/probe/transfer!"""
    S = int(ids.shape[1])
    nc = len(cands)
    n_dec = len(ladder) - 1
    by_stage_k = {int(d["stage_k"]): d for d in ladder[:n_dec]}
    embed_w = runner.weights["model.embed_tokens.weight"]

    trunk_ms = 0.0
    tail_ms = 0.0
    probe_ms = 0.0
    cache_rec_ms = 0.0
    jvp_ms = 0.0
    host_ms = 0.0

    extra_macs = 0
    extra_v = 0.0
    jvp_fires = 0
    checks = 0
    recomp_stages = 0
    exec_trace: list[int] = []
    jvp_steps: list[int] = []
    recomp_steps: list[int] = []

    prev_m = 0.0
    prev_c = -1
    streak = 0
    k_exit = n_dec

    ctx = torch.inference_mode() if runner_tag == "r487" else torch.no_grad()
    _sync(dev)
    t_total0 = time.perf_counter()
    with ctx:
        t0 = time.perf_counter()
        cos, sin = runner.rope(S)
        h = runner.embed(ids)
        h_prev_last = h[0, -1].clone()
        for v in range(4):
            ph = order[v]
            h, _ = runner.run_physical_block(h, ph, cos, sin, return_prefix_cache=False)
            exec_trace.append(ph)
        prev_delta = h[0, -1] - h_prev_last
        _sync(dev)
        trunk_ms += (time.perf_counter() - t0) * 1000.0

        for k in range(8):
            st_phys = order[4 + 4 * k : 8 + 4 * k]
            dec = by_stage_k.get(k)
            is_dec = dec is not None
            h_in_last = h[0, -1].clone()
            h_stage_in = h if (is_dec and mode == "margin_sel_jvp") else None

            capture_now = bool(is_dec and mode == "jvp_flux_6")
            t0 = time.perf_counter()
            stage_caches = []
            for ph in st_phys:
                h, c = runner.run_physical_block(h, ph, cos, sin, return_prefix_cache=capture_now)
                exec_trace.append(ph)
                if capture_now and c is not None:
                    stage_caches.append(c)
            _sync(dev)
            elapsed_st = (time.perf_counter() - t0) * 1000.0
            if capture_now:
                # Honest: full stage ran with cache capture overhead included
                cache_rec_ms += elapsed_st
            else:
                trunk_ms += elapsed_st

            h_out_last = h[0, -1].clone()
            delta_k = h_out_last - h_in_last

            if is_dec:
                checks += 1
                s_idx = int(dec["step"])
                if mode == "tuned_margin":
                    t_p0 = time.perf_counter()
                    m_val, ent_val, pred_val = _margin_probe_gpu(gpu_heads[s_idx][str(nc)], h_out_last)
                    dm = m_val if s_idx == 0 else abs(m_val - prev_m)
                    flip = 0.0 if s_idx == 0 else (1.0 if pred_val != prev_c else 0.0)
                    streak = 1 if (s_idx == 0 or pred_val != prev_c) else (streak + 1)
                    prev_m, prev_c = m_val, pred_val
                    ms = _eval_logistic_scalar(m_model, [m_val, ent_val, dm, flip, float(streak)])
                    probe_ms += (time.perf_counter() - t_p0) * 1000.0
                    extra_macs += macs_tuned_lens_probe(nc)
                    if ms >= params["tau_m"]:
                        k_exit = s_idx
                        break
                elif mode == "jvp_flux_6":
                    extra_macs += stage_macs_cache_capture_overhead(st_phys, S)
                    t_j0 = time.perf_counter()
                    jf, lm_macs = _compute_jvp6_online(
                        runner, runner_tag, h_in_last, h_out_last, prev_delta, stage_seeds[k], stage_caches, cands, embed_w
                    )
                    js = _eval_logistic_scalar(j_model, jf)
                    _sync(dev)
                    jvp_ms += (time.perf_counter() - t_j0) * 1000.0
                    extra_macs += (stage_macs_jvp_fd6(st_phys, S) if runner_tag == "r487" else stage_macs_jvp_fwad_3dir(st_phys, S)) + lm_macs
                    extra_v += 6.0 * (4.0 / max(1, S))
                    jvp_fires += 1
                    jvp_steps.append(s_idx)
                    if js >= params["tau_j"]:
                        k_exit = s_idx
                        break
                elif mode == "margin_sel_jvp":
                    t_p0 = time.perf_counter()
                    m_val, ent_val, pred_val = _margin_probe_gpu(gpu_heads[s_idx][str(nc)], h_out_last)
                    dm = m_val if s_idx == 0 else abs(m_val - prev_m)
                    flip = 0.0 if s_idx == 0 else (1.0 if pred_val != prev_c else 0.0)
                    streak = 1 if (s_idx == 0 or pred_val != prev_c) else (streak + 1)
                    prev_m, prev_c = m_val, pred_val
                    ms = _eval_logistic_scalar(m_model, [m_val, ent_val, dm, flip, float(streak)])
                    probe_ms += (time.perf_counter() - t_p0) * 1000.0
                    extra_macs += macs_tuned_lens_probe(nc)
                    if ms >= params["tau_hi"]:
                        k_exit = s_idx
                        break
                    if ms > params["tau_lo"]:
                        # Uncertain band: recompute the 4-block stage WITH cache capture + run 3-dir JVP!
                        t_r0 = time.perf_counter()
                        h_rec = h_stage_in
                        rec_caches = []
                        for ph in st_phys:
                            h_rec, c = runner.run_physical_block(h_rec, ph, cos, sin, return_prefix_cache=True)
                            exec_trace.append(ph)
                            if c is not None:
                                rec_caches.append(c)
                        _sync(dev)
                        cache_rec_ms += (time.perf_counter() - t_r0) * 1000.0
                        extra_macs += stage_macs_full_seq(st_phys, S) + stage_macs_cache_capture_overhead(st_phys, S)
                        recomp_stages += 1
                        recomp_steps.append(s_idx)

                        t_j0 = time.perf_counter()
                        jf, lm_macs = _compute_jvp6_online(
                            runner, runner_tag, h_in_last, h_out_last, prev_delta, stage_seeds[k], rec_caches, cands, embed_w
                        )
                        js = _eval_logistic_scalar(j_model, jf)
                        _sync(dev)
                        jvp_ms += (time.perf_counter() - t_j0) * 1000.0
                        extra_macs += (stage_macs_jvp_fd6(st_phys, S) if runner_tag == "r487" else stage_macs_jvp_fwad_3dir(st_phys, S)) + lm_macs
                        extra_v += 4.0 + 6.0 * (4.0 / max(1, S))
                        jvp_fires += 1
                        jvp_steps.append(s_idx)
                        if js >= params["tau_j"]:
                            k_exit = s_idx
                            break
                else:
                    raise ValueError(mode)

            h_stage_in = None
            prev_delta = delta_k

        # Execute final tail (typed tail or C8) + candidate readout
        d_ex = ladder[k_exit]
        t_tl0 = time.perf_counter()
        for ph in d_ex["tail"]:
            h, _ = runner.run_physical_block(h, ph, cos, sin, return_prefix_cache=False)
            exec_trace.append(ph)
        lg = _readout_cands(runner, h[0, -1], cands)
        _sync(dev)
        tail_ms += (time.perf_counter() - t_tl0) * 1000.0

        t_h0 = time.perf_counter()
        pred = int(torch.argmax(lg).item())
        _sync(dev)
        host_ms += (time.perf_counter() - t_h0) * 1000.0

    total_ms = (time.perf_counter() - t_total0) * 1000.0
    run_order = order[: d_ex["visit"] + 1] + tuple(d_ex["tail"])
    tot_macs = macs_full_order(run_order, S, nc) + extra_macs
    return {
        "pred": pred,
        "correct": int(pred == gt_idx),
        "total_ms": total_ms,
        "trunk_ms": trunk_ms,
        "tail_coda_ms": tail_ms,
        "probe_margin_ms": probe_ms,
        "cache_or_recompute_ms": cache_rec_ms,
        "jvp_ms": jvp_ms,
        "host_transfer_ms": host_ms,
        "macs": tot_macs,
        "flops": block_macs_to_flops(tot_macs),
        "nominal_visits": len(run_order),
        "eff_visits": float(len(run_order)) + extra_v,
        "jvp_fires": jvp_fires,
        "checks": checks,
        "recompute_stages": recomp_stages,
        "discarded_branches": 0,
        "cand_coda_evals": 1,
        "early_exit": int(k_exit < n_dec),
        "exit_step": k_exit,
        "trace": exec_trace,
        "jvp_steps": jvp_steps,
        "recomp_steps": recomp_steps,
    }


def _select_stratified_plays(plays: list[dict[str, Any]], max_roots_per_fam: int) -> list[dict[str, Any]]:
    if max_roots_per_fam <= 0:
        return plays
    by_fam_roots: dict[str, list[str]] = {}
    for p in plays:
        rs = by_fam_roots.setdefault(p["family"], [])
        if p["root_id"] not in rs:
            rs.append(p["root_id"])
    keep = set()
    for fam, rs in by_fam_roots.items():
        keep.update(rs[:max_roots_per_fam])
    return [p for p in plays if p["root_id"] in keep]


def _summarize_policy(
    policy_name: str,
    kind: str,
    op_point: str,
    rows: list[dict[str, Any]],
    full_rows: list[dict[str, Any]],
    plays: list[dict[str, Any]],
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    n = len(rows)
    acc_p = [r["correct"] for r in rows]
    acc_f = [r["correct"] for r in full_rows]
    roots = [p["root_id"] for p in plays]
    ni = paired_root_bootstrap_ni(acc_p, acc_f, roots)

    fams = sorted({p["family"] for p in plays})
    fam_acc = {}
    worst_fam = ""
    worst_d = 1.0
    for f in fams:
        idx = [i for i, p in enumerate(plays) if p["family"] == f]
        ap = float(np.mean([acc_p[i] for i in idx]))
        af = float(np.mean([acc_f[i] for i in idx]))
        fam_acc[f] = {"acc": round(ap, 4), "full_acc": round(af, 4), "delta": round(ap - af, 4)}
        if (ap - af) < worst_d:
            worst_d = ap - af
            worst_fam = f

    # Both-counterfactual root exact rate
    by_r_p: dict[str, list[int]] = {}
    by_r_f: dict[str, list[int]] = {}
    for p, rp, rf in zip(plays, acc_p, acc_f):
        by_r_p.setdefault(p["root_id"], []).append(rp)
        by_r_f.setdefault(p["root_id"], []).append(rf)
    both_cf = float(np.mean([int(all(v == 1 for v in vs)) for vs in by_r_p.values()]))
    both_cf_full = float(np.mean([int(all(v == 1 for v in vs)) for vs in by_r_f.values()]))

    ms_p = np.array([r["total_ms"] for r in rows], dtype=np.float64)
    ms_f = np.array([r["total_ms"] for r in full_rows], dtype=np.float64)
    mean_ms_p, mean_ms_f = float(ms_p.mean()), float(ms_f.mean())
    med_ms_p, med_ms_f = float(np.median(ms_p)), float(np.median(ms_f))
    wall_sav_mean_pct = 100.0 * (1.0 - mean_ms_p / mean_ms_f) if mean_ms_f > 0 else 0.0
    paired_ratios = 1.0 - (ms_p / np.maximum(ms_f, 1e-6))
    wall_sav_med_paired_pct = 100.0 * float(np.median(paired_ratios))

    fl_p = float(np.mean([r["flops"] for r in rows]))
    fl_f = float(np.mean([r["flops"] for r in full_rows]))
    flop_sav_pct = 100.0 * (1.0 - fl_p / fl_f) if fl_f > 0 else 0.0

    early_rate = float(np.mean([r["early_exit"] for r in rows]))
    tot_checks = sum(r["checks"] for r in rows)
    tot_jvp = sum(r["jvp_fires"] for r in rows)
    jvp_trig = tot_jvp / max(1, tot_checks) if tot_checks > 0 else 0.0

    is_nontrivial = (0.05 <= early_rate <= 0.95) if kind == "adaptive" else (policy_name != "full_44v")
    passes_gate = (
        policy_name != "full_44v"
        and wall_sav_mean_pct >= 20.0
        and ni["delta"] >= -0.02
        and ni["ni_pass_2pp"]
        and worst_d >= -0.05
        and is_nontrivial
    )
    verdict = (
        "BASELINE"
        if policy_name == "full_44v"
        else ("PROMOTE" if passes_gate else "KEEP_FULL_44V")
    )

    return {
        "policy": policy_name,
        "kind": kind,
        "op_point": op_point,
        "params": params or {},
        "n_plays": n,
        "n_roots": len(by_r_p),
        "acc": round(float(np.mean(acc_p)), 5),
        "full_acc": round(float(np.mean(acc_f)), 5),
        "delta_acc": ni["delta"],
        "ci_95": ni["ci_95"],
        "ni_pass_2pp": ni["ni_pass_2pp"],
        "mcnemar_p": ni["mcnemar_p"],
        "wins": ni["wins"],
        "losses": ni["losses"],
        "ties": ni["ties"],
        "both_cf": round(both_cf, 5),
        "both_cf_full": round(both_cf_full, 5),
        "worst_fam": worst_fam,
        "worst_fam_delta": round(worst_d, 5),
        "per_family": fam_acc,
        "mean_nom_visits": round(float(np.mean([r["nominal_visits"] for r in rows])), 3),
        "mean_eff_visits": round(float(np.mean([r["eff_visits"] for r in rows])), 3),
        "early_exit_rate": round(early_rate, 4),
        "jvp_trigger_rate": round(jvp_trig, 4),
        "mean_recompute_stages": round(float(np.mean([r["recompute_stages"] for r in rows])), 4),
        "total_discarded_branches": int(sum(r["discarded_branches"] for r in rows)),
        "mean_cand_coda_evals": round(float(np.mean([r["cand_coda_evals"] for r in rows])), 3),
        "mean_total_ms": round(mean_ms_p, 2),
        "mean_full_ms": round(mean_ms_f, 2),
        "med_total_ms": round(med_ms_p, 2),
        "med_full_ms": round(med_ms_f, 2),
        "wall_savings_pct": round(wall_sav_mean_pct, 2),
        "wall_savings_med_paired_pct": round(wall_sav_med_paired_pct, 2),
        "mean_gflops": round(fl_p / 1e9, 2),
        "mean_full_gflops": round(fl_f / 1e9, 2),
        "flop_savings_pct": round(flop_sav_pct, 2),
        "ms_breakdown": {
            "trunk_ms": round(float(np.mean([r["trunk_ms"] for r in rows])), 2),
            "tail_coda_ms": round(float(np.mean([r["tail_coda_ms"] for r in rows])), 2),
            "probe_margin_ms": round(float(np.mean([r["probe_margin_ms"] for r in rows])), 2),
            "cache_or_recompute_ms": round(float(np.mean([r["cache_or_recompute_ms"] for r in rows])), 2),
            "jvp_ms": round(float(np.mean([r["jvp_ms"] for r in rows])), 2),
            "host_transfer_ms": round(float(np.mean([r["host_transfer_ms"] for r in rows])), 2),
        },
        "gate_pass_wall_20pct": bool(wall_sav_mean_pct >= 20.0),
        "gate_pass_flop_20pct": bool(flop_sav_pct >= 20.0),
        "gate_pass_acc_2pp": bool(ni["delta"] >= -0.02),
        "gate_pass_ni_2pp": bool(ni["ni_pass_2pp"]),
        "gate_pass_worst_fam_5pp": bool(worst_d >= -0.05),
        "gate_pass_nontrivial": bool(is_nontrivial),
        "verdict": verdict,
        "trace_samples": [
            {
                "play_id": plays[i]["play_id"],
                "seq_len": int(plays[i].get("seq_len", 0)),
                "nominal_visits": rows[i]["nominal_visits"],
                "recompute_stages": rows[i]["recompute_stages"],
                "jvp_steps": rows[i]["jvp_steps"],
                "recomp_steps": rows[i]["recomp_steps"],
                "correct": rows[i]["correct"],
                "full_correct": full_rows[i]["correct"],
                "trace_len": len(rows[i]["trace"]),
                "trace_head": rows[i]["trace"][:12],
                "trace_tail": rows[i]["trace"][-8:],
            }
            for i in range(min(2, n))
        ],
    }


def _verify_frozen_bundle(path: Path) -> dict[str, Any]:
    bundle = json.loads(path.read_text(encoding="utf-8"))
    saved_sha = bundle.pop("bundle_sha256")
    calc = json_sha256(bundle)
    if calc != saved_sha:
        raise RuntimeError(f"Frozen policy SHA mismatch for {path.name}: {calc} != {saved_sha}")
    bundle["bundle_sha256"] = saved_sha
    return bundle


def run_cell(
    runner: Any,
    runner_tag: str,
    arm: str,
    st: str,
    frozen: dict[str, Any],
    tok: Any,
    test_plays: list[dict[str, Any]],
    r488_jvp_roots: int,
    op_points_filter: list[str],
    dev: torch.device,
    out_dir: Path,
) -> dict[str, Any]:
    t_cell0 = time.perf_counter()
    order = get_physical_order(arm)
    ladder = get_ladder(arm, st)
    refs = get_fixed_reference_schedules(arm)
    gpu_heads = _gpu_tuned_lens_heads(frozen["tuned_lens_heads"], dev)
    m_model = frozen["margin_model"]
    j_model = frozen["jvp6_model"]

    # Deterministic stage-seeded transverse probe dirs matching extract_train_cal.py verbatim!
    stage_seeds = []
    for k in range(8):
        g = torch.Generator(device="cpu").manual_seed(2027909000 + k * 97)
        stage_seeds.append(torch.randn(runner.hidden_size, generator=g, dtype=torch.float32).to(dev))

    # Build exact policy spec list for this cell
    specs: list[dict[str, Any]] = [{"name": "full_44v", "kind": "baseline", "op": "44v", "seq": order, "mode": "fixed", "params": {}}]
    if st == "typed":
        fixed_keys = [k for k in refs.keys() if k.startswith("fixed_typed_")]
    else:
        fixed_keys = [k for k in refs.keys() if k.startswith("fixed_prefix_")]
    for fk in sorted(fixed_keys):
        specs.append({"name": fk, "kind": "fixed", "op": fk.split("_")[-1], "seq": refs[fk], "mode": "fixed", "params": {}})

    for mode in ("tuned_margin", "jvp_flux_6", "margin_sel_jvp"):
        for op in op_points_filter:
            if op in frozen["operating_points"][mode]:
                pr = frozen["operating_points"][mode][op]["params"]
                specs.append({"name": f"{mode}@{op}", "kind": "adaptive", "op": op, "seq": None, "mode": mode, "params": pr})

    # Pre-encode all test plays once (identical input_ids across every runner & schedule!)
    enc = []
    for p in test_plays:
        ids = tok(p["prompt"], return_tensors="pt", add_special_tokens=p["add_special_tokens"])["input_ids"].to(dev)
        cands = [int(tok.encode(cs, add_special_tokens=False)[0]) for cs in p["cand_strs"]]
        p_copy = dict(p)
        p_copy["seq_len"] = int(ids.shape[1])
        enc.append((p_copy, ids, cands))

    # Warmup (3 plays) so CUDA kernels & allocators are hot before timing!
    for w_i in range(min(3, len(enc))):
        pw, idsw, cw = enc[w_i]
        _run_fixed_online(runner, idsw, cw, order, int(pw["gold_cand_idx"]), dev)

    # Deduplicate adaptive specs with bit-identical params to avoid wasting GPU on duplicate runs
    jvp_subset_ids = {p["play_id"] for p in _select_stratified_plays(test_plays, r488_jvp_roots)} if (runner_tag == "r488" and r488_jvp_roots > 0) else None
    results_by_name: dict[str, list[dict[str, Any]]] = {s["name"]: [] for s in specs}
    plays_by_name: dict[str, list[dict[str, Any]]] = {s["name"]: [] for s in specs}
    full_for_name: dict[str, list[dict[str, Any]]] = {s["name"]: [] for s in specs}

    # Execute per-play with rotating policy order so transient contention averages cleanly!
    n_p = len(enc)
    for i, (p, ids, cands) in enumerate(enc):
        gt = int(p["gold_cand_idx"])
        shift = i % len(specs)
        rot_specs = specs[shift:] + specs[:shift]
        play_out: dict[str, dict[str, Any]] = {}
        param_cache: dict[tuple[str, str], dict[str, Any]] = {}

        for sp in rot_specs:
            is_r488_jvp = (runner_tag == "r488") and (sp["mode"] in ("jvp_flux_6", "margin_sel_jvp"))
            if is_r488_jvp and jvp_subset_ids is not None and p["play_id"] not in jvp_subset_ids:
                continue
            if sp["mode"] == "fixed":
                rec = _run_fixed_online(runner, ids, cands, sp["seq"], gt, dev)
            else:
                pkey = (sp["mode"], json.dumps(sp["params"], sort_keys=True))
                if pkey in param_cache:
                    rec = param_cache[pkey]
                else:
                    rec = _run_adaptive_online(
                        runner, runner_tag, ids, cands, order, ladder,
                        sp["mode"], sp["params"], gpu_heads, m_model, j_model,
                        stage_seeds, gt, dev,
                    )
                    param_cache[pkey] = rec
            play_out[sp["name"]] = rec

        full_rec = play_out["full_44v"]
        for sp in specs:
            nm = sp["name"]
            if nm in play_out:
                results_by_name[nm].append(play_out[nm])
                plays_by_name[nm].append(p)
                full_for_name[nm].append(full_rec)

        if (i + 1) % 40 == 0 or (i + 1) == n_p:
            print(f"  [{arm}/{runner_tag}/{st}] {i+1}/{n_p} plays ({time.perf_counter()-t_cell0:.1f}s)", flush=True)

    summaries = [
        _summarize_policy(
            sp["name"], sp["kind"], sp["op"],
            results_by_name[sp["name"]],
            full_for_name[sp["name"]],
            plays_by_name[sp["name"]],
            sp["params"],
        )
        for sp in specs
        if results_by_name[sp["name"]]
    ]

    cell = {
        "schema": "bd-exit-02-online-test-cell-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_head": _git_head(),
        "arm_name": arm,
        "runner": runner_tag,
        "schedule_type": st,
        "frozen_bundle_sha256": frozen["bundle_sha256"],
        "weights_sha256": getattr(runner, "weights_sha256", None) or runner.weights_sha256_before,
        "n_test_plays": len(test_plays),
        "r488_jvp_roots_per_fam": r488_jvp_roots if runner_tag == "r488" else -1,
        "elapsed_s": round(time.perf_counter() - t_cell0, 2),
        "policies": summaries,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"online_test_{arm}_{runner_tag}_{st}.json"
    out_p.write_text(json.dumps(cell, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[OnlineTest] Saved {out_p.name} ({cell['elapsed_s']}s)", flush=True)
    for s in summaries:
        print(
            f"    {s['policy']:<24s} n={s['n_plays']:3d} v={s['mean_eff_visits']:5.2f} "
            f"wall={s['wall_savings_pct']:+6.1f}% flop={s['flop_savings_pct']:+6.1f}% "
            f"acc={s['acc']*100:5.1f}% d={s['delta_acc']*100:+5.2f}pp CI=[{s['ci_95'][0]*100:+.1f},{s['ci_95'][1]*100:+.1f}] "
            f"jvp={s['jvp_trigger_rate']*100:4.0f}% -> {s['verdict']}",
            flush=True,
        )
    return cell


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--arms", type=str, default="30m_q2_ord,30m_q1_ord")
    ap.add_argument("--runners", type=str, default="r487,r488")
    ap.add_argument("--schedules", type=str, default="typed,native_prefix")
    ap.add_argument("--op-points", type=str, default="save_12v,save_11v,ni_2pp")
    ap.add_argument("--train-roots", type=int, default=16)
    ap.add_argument("--cal-roots", type=int, default=12)
    ap.add_argument("--test-roots", type=int, default=20)
    ap.add_argument("--r488-jvp-roots", type=int, default=4, help="Stratified roots/family for slow r488 fwAD3 JVP (0 = full test)")
    ap.add_argument("--frozen-dir", type=Path, default=ROOT / "frozen_policies")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "receipts")
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--skip-existing", action="store_true", help="Skip cells whose online_test_*.json already exists")
    args = ap.parse_args()

    arms = [x.strip() for x in args.arms.split(",") if x.strip()]
    runners = [x.strip() for x in args.runners.split(",") if x.strip()]
    schedules = [x.strip() for x in args.schedules.split(",") if x.strip()]
    ops = [x.strip() for x in args.op_points.split(",") if x.strip()]

    # Verify ALL frozen policy digests BEFORE loading test cohort!
    frozens: dict[tuple[str, str], dict[str, Any]] = {}
    for arm in arms:
        for st in schedules:
            fp = args.frozen_dir / f"frozen_{arm}_{st}.json"
            frozens[(arm, st)] = _verify_frozen_bundle(fp)
            print(f"[OnlineTest] Verified frozen {fp.name} sha={frozens[(arm, st)]['bundle_sha256'][:16]}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)
    cohorts = build_reconciliation_cohorts(
        tok,
        roots_per_family_split={"train": args.train_roots, "cal": args.cal_roots, "test": args.test_roots},
    )
    test_plays = cohorts["splits"]["test"]
    print(f"[OnlineTest] Loaded UNTOUCHED held-out test: {len(test_plays)} plays ({len({p['root_id'] for p in test_plays})} roots) sha={cohorts['manifest']['splits']['test']['sha256'][:16]}", flush=True)

    model_dirs = {"30m_q2_ord": args.q2_dir, "30m_q1_ord": args.q1_dir}
    R487 = _load_r487_cls() if "r487" in runners else None
    R488 = _load_r488_cls() if "r488" in runners else None

    for arm in arms:
        mdir = model_dirs[arm]
        for rtag in runners:
            pending_sts = [
                st for st in schedules
                if not (args.skip_existing and (args.out_dir / f"online_test_{arm}_{rtag}_{st}.json").exists())
            ]
            if not pending_sts:
                print(f"[OnlineTest] Skipping {arm}/{rtag} (all receipts exist)", flush=True)
                continue
            if rtag == "r487":
                runner = R487(arm, mdir, device=args.device)
                sha_before = runner.weights_sha256
            else:
                runner = R488(arm, mdir, device=args.device, weight_dtype="bf16")
                sha_before = runner.weights_sha256_before
            try:
                for st in pending_sts:
                    run_cell(
                        runner, rtag, arm, st, frozens[(arm, st)], tok, test_plays,
                        args.r488_jvp_roots, ops, runner.device, args.out_dir,
                    )
            finally:
                if rtag == "r487":
                    sha_after = runner.verify_weights_unchanged()
                    del runner
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                else:
                    sha_after = _sha256_file(mdir / "model.safetensors")
                    runner.close()
                assert sha_before == sha_after, f"Weight SHA changed for {arm}/{rtag}!"
            print(f"[OnlineTest] Verified weights unchanged for {arm}/{rtag} ({sha_after[:16]})", flush=True)


if __name__ == "__main__":
    main()
