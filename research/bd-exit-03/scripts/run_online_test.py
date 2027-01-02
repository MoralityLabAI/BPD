#!/usr/bin/env python3
"""BD-EXIT-03 Phase B: True Online Held-Out Test on Fresh Disjoint Roots (ZERO online JVP, ZERO hindsight).

Runs verbatim `#487` BF16 runner (`runner_487_orig.py`) on `typed` schedules across `30m_q1_ord` and `30m_q2_ord`
on 120 BRAND-NEW fresh disjoint roots (`240` plays, seed band `2028010001..2028060020`, `sealed_reads = 0`).

Every adaptive controller runs purely on GPU in `torch.inference_mode()` with pre-loaded weights,
ZERO online JVP, ZERO prefix-cache capture, ZERO stage recomputation, and rotating per-play order
paired with `full_44v` so transient GPU load cancels symmetrically.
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
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_03.cohorts import ALL_FAMILIES, build_fresh_test_cohort  # noqa: E402
from bd_exit_03.flops import (  # noqa: E402
    block_macs_to_flops,
    macs_full_order,
    macs_tuned_lens_probe,
)
from bd_exit_03.schedules import (  # noqa: E402
    get_fixed_reference_schedules,
    get_ladder,
    get_physical_order,
)
from bd_exit_03.stopping_heads import (  # noqa: E402
    json_sha256,
    macs_stopping_head,
    paired_root_bootstrap_ni,
)

CONTROLLER_ORDER: tuple[str, ...] = (
    "tuned_margin",
    "tuned_margin_ps",
    "h0_prompt_ctrl",
    "jvp_surr_only",
    "lin_jvp_distill",
    "lin_direct_match",
    "mlp_jvp_mt",
    "mlp_direct_match",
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
    spec = importlib.util.spec_from_file_location("runner_487_orig", ROOT / "bd_exit_03" / "runner_487_orig.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["runner_487_orig"] = mod
    spec.loader.exec_module(mod)
    return mod.TrainedGimmeBF16Runner


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def _readout_cands(runner: Any, h_last: torch.Tensor, cand_ids: list[int]) -> torch.Tensor:
    xf = h_last.float()
    hn = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + runner.rms_norm_eps) * runner._final_norm_w1
    wc = runner.weights["model.embed_tokens.weight"][cand_ids].float()
    return torch.matmul(wc, hn)


def _load_gpu_bundle(bundle: dict[str, Any], npz_path: Path, n_dec: int, dev: torch.device) -> dict[str, Any]:
    """Verify SHA-256 and load all frozen stopping heads & tuned-lens heads onto GPU."""
    got_sha = _sha256_file(npz_path)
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

    m_shared = {
        "mu": t("m_shared_mu"),
        "sd": t("m_shared_sd"),
        "w": t("m_shared_w"),
        "b": float(bundle["margin_shared_meta"]["bias"]),
    }

    step_gpu: dict[str, list[dict[str, Any]]] = {k: [] for k in CONTROLLER_ORDER[1:]}
    for s in range(n_dec):
        for cname in ("tuned_margin_ps", "h0_prompt_ctrl", "lin_jvp_distill", "lin_direct_match"):
            meta = bundle["step_models_meta"][cname][s]
            step_gpu[cname].append({
                "mu": t(f"{cname}_s{s}_mu"),
                "sd": t(f"{cname}_s{s}_sd"),
                "w": t(f"{cname}_s{s}_w"),
                "b": float(meta["bias"]),
            })
        meta_s = bundle["step_models_meta"]["jvp_surr_only"][s]
        step_gpu["jvp_surr_only"].append({
            "mu": t(f"jvp_surr_only_s{s}_mu"),
            "sd": t(f"jvp_surr_only_s{s}_sd"),
            "W_jvp": t(f"jvp_surr_only_s{s}_W_jvp"),
            "b_jvp": t(f"jvp_surr_only_s{s}_b_jvp"),
            "tw": t(f"jvp_surr_only_s{s}_tw"),
            "tb": float(meta_s["teacher_b"]),
        })
        for cname in ("mlp_jvp_mt", "mlp_direct_match"):
            meta_m = bundle["step_models_meta"][cname][s]
            step_gpu[cname].append({
                "mu": t(f"{cname}_s{s}_mu"),
                "sd": t(f"{cname}_s{s}_sd"),
                "W1": t(f"{cname}_s{s}_W1"),
                "b1": t(f"{cname}_s{s}_b1"),
                "w2": t(f"{cname}_s{s}_w2"),
                "b2": float(meta_m["b2"]),
            })

    return {"tl": tl_gpu, "m_shared": m_shared, "step": step_gpu}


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


def _build_state_vec_gpu(h_cur: torch.Tensor, h_prev_dec: torch.Tensor | None) -> torch.Tensor:
    """Build exact 2052-dim causal vector `[h_s, dh_s, log1p(norm), log1p(disp), rel_disp, cos]` on GPU."""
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
    return torch.cat([h_cur, dh, traj], dim=0)


def _score_linear_gpu(m: dict[str, Any], x: torch.Tensor) -> float:
    xs = torch.clamp((x - m["mu"]) / m["sd"], -8.0, 8.0)
    z = torch.dot(xs, m["w"]) + m["b"]
    return float(torch.sigmoid(torch.clamp(z, -35.0, 35.0)).item())


def _score_surr_gpu(m: dict[str, Any], x: torch.Tensor) -> float:
    xs = torch.clamp((x - m["mu"]) / m["sd"], -8.0, 8.0)
    jh = torch.clamp(torch.matmul(xs, m["W_jvp"]) + m["b_jvp"], -8.0, 8.0)
    z = torch.dot(jh, m["tw"]) + m["tb"]
    return float(torch.sigmoid(torch.clamp(z, -35.0, 35.0)).item())


def _score_mlp_gpu(m: dict[str, Any], x: torch.Tensor) -> float:
    xs = torch.clamp((x - m["mu"]) / m["sd"], -8.0, 8.0)
    h1 = F.silu(torch.matmul(m["W1"], xs) + m["b1"])
    z = torch.dot(h1, m["w2"]) + m["b2"]
    return float(torch.sigmoid(torch.clamp(z, -35.0, 35.0)).item())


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
        pred = int(torch.argmax(lg).item())
    _sync(dev)
    total_ms = (time.perf_counter() - t0) * 1000.0
    macs = macs_full_order(seq_order, S, len(cands))
    return {
        "pred": pred,
        "correct": int(pred == gt_idx),
        "total_ms": total_ms,
        "probe_ms": 0.0,
        "macs": macs,
        "flops": block_macs_to_flops(macs),
        "eff_visits": float(len(seq_order)),
        "checks": 0,
        "early_exit": int(len(seq_order) < 44),
        "exit_step": -1,
    }


def _run_adaptive_online(
    runner: Any,
    ids: torch.Tensor,
    cands: list[int],
    order: tuple[int, ...],
    ladder: list[dict[str, Any]],
    ctrl_name: str,
    tau: float,
    gpu_bundle: dict[str, Any],
    gt_idx: int,
    dev: torch.device,
) -> dict[str, Any]:
    """True online execution: ZERO online JVP, ZERO redundant non-decision syncs, exact GPU head scoring."""
    S = int(ids.shape[1])
    nc = len(cands)
    n_dec = len(ladder) - 1
    by_stage_k = {int(d["stage_k"]): d for d in ladder[:n_dec]}

    extra_macs = 0
    checks = 0
    probe_ms = 0.0
    k_exit = n_dec

    prev_m = 0.0
    prev_c = -1
    streak = 0
    h_prev_dec: torch.Tensor | None = None
    h0_vec: torch.Tensor | None = None

    _sync(dev)
    t_total0 = time.perf_counter()
    with torch.inference_mode():
        cos, sin = runner.rope(S)
        h = runner.embed(ids)
        for v in range(4):
            h, _ = runner.run_physical_block(h, order[v], cos, sin, return_prefix_cache=False)

        for k in range(8):
            st_phys = order[4 + 4 * k : 8 + 4 * k]
            for ph in st_phys:
                h, _ = runner.run_physical_block(h, ph, cos, sin, return_prefix_cache=False)

            dec = by_stage_k.get(k)
            if dec is None:
                continue

            checks += 1
            s_idx = int(dec["step"])
            t_p0 = time.perf_counter()
            h_cur = h[0, -1].float()

            if ctrl_name in ("tuned_margin", "tuned_margin_ps"):
                m_val, ent_val, pred_val = _margin_probe_gpu(gpu_bundle["tl"][s_idx][str(nc)], h_cur)
                dm = m_val if s_idx == 0 else abs(m_val - prev_m)
                flip = 0.0 if s_idx == 0 else (1.0 if pred_val != prev_c else 0.0)
                streak = 1 if (s_idx == 0 or pred_val != prev_c) else (streak + 1)
                prev_m, prev_c = m_val, pred_val
                fv = torch.tensor([m_val, ent_val, dm, flip, float(streak)], dtype=torch.float32, device=dev)
                mod = gpu_bundle["m_shared"] if ctrl_name == "tuned_margin" else gpu_bundle["step"]["tuned_margin_ps"][s_idx]
                score = _score_linear_gpu(mod, fv)
                extra_macs += macs_tuned_lens_probe(nc)
            elif ctrl_name == "h0_prompt_ctrl":
                if s_idx == 0:
                    h0_vec = h_cur.clone()
                assert h0_vec is not None
                score = _score_linear_gpu(gpu_bundle["step"]["h0_prompt_ctrl"][s_idx], h0_vec)
                extra_macs += macs_stopping_head("linear_standardized", in_dim=1024)
            else:
                x_vec = _build_state_vec_gpu(h_cur, h_prev_dec)
                h_prev_dec = h_cur.clone()
                if ctrl_name == "jvp_surr_only":
                    score = _score_surr_gpu(gpu_bundle["step"]["jvp_surr_only"][s_idx], x_vec)
                    extra_macs += macs_stopping_head("jvp_surrogate_composed", in_dim=2052)
                elif ctrl_name in ("lin_jvp_distill", "lin_direct_match"):
                    score = _score_linear_gpu(gpu_bundle["step"][ctrl_name][s_idx], x_vec)
                    extra_macs += macs_stopping_head("linear_standardized", in_dim=2052)
                else:
                    score = _score_mlp_gpu(gpu_bundle["step"][ctrl_name][s_idx], x_vec)
                    extra_macs += macs_stopping_head("mlp_stop_head", in_dim=2052, d_hid=32)

            probe_ms += (time.perf_counter() - t_p0) * 1000.0
            if score >= tau:
                k_exit = s_idx
                break

        d_ex = ladder[k_exit]
        for ph in d_ex["tail"]:
            h, _ = runner.run_physical_block(h, ph, cos, sin, return_prefix_cache=False)
        lg = _readout_cands(runner, h[0, -1], cands)
        pred = int(torch.argmax(lg).item())
    _sync(dev)
    total_ms = (time.perf_counter() - t_total0) * 1000.0

    run_order = order[: d_ex["visit"] + 1] + tuple(d_ex["tail"])
    tot_macs = macs_full_order(run_order, S, nc) + extra_macs
    return {
        "pred": pred,
        "correct": int(pred == gt_idx),
        "total_ms": total_ms,
        "probe_ms": probe_ms,
        "macs": tot_macs,
        "flops": block_macs_to_flops(tot_macs),
        "eff_visits": float(len(run_order)),
        "checks": checks,
        "early_exit": int(k_exit < n_dec),
        "exit_step": k_exit,
    }


def _summarize_policy(
    policy_name: str,
    kind: str,
    op_point: str,
    rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]],
    plays: list[dict[str, Any]],
) -> dict[str, Any]:
    n = len(rows)
    acc = [r["correct"] for r in rows]
    bacc = [r["correct"] for r in base_rows]
    rids = [p["root_id"] for p in plays]
    paired = paired_root_bootstrap_ni(acc, bacc, rids)

    by_r: dict[str, list[int]] = {}
    for p, r in zip(plays, rows):
        by_r.setdefault(p["root_id"], []).append(r["correct"])
    both_cf = float(np.mean([int(all(v == 1 for v in vs)) for vs in by_r.values()]))

    per_fam: dict[str, Any] = {}
    worst_fam = ("", 0.0)
    for fam in ALL_FAMILIES:
        idx = [i for i, p in enumerate(plays) if p["family"] == fam]
        fa = float(np.mean([acc[i] for i in idx]))
        fb = float(np.mean([bacc[i] for i in idx]))
        fv = float(np.mean([rows[i]["eff_visits"] for i in idx]))
        fd = fa - fb
        per_fam[fam] = {"n_plays": len(idx), "acc": round(fa, 5), "delta_vs_44v": round(fd, 5), "mean_v": round(fv, 3)}
        if fd < worst_fam[1] or worst_fam[0] == "":
            worst_fam = (fam, fd)

    mean_wall = float(np.mean([r["total_ms"] for r in rows]))
    base_wall = float(np.mean([r["total_ms"] for r in base_rows]))
    wall_sav = (base_wall - mean_wall) / max(base_wall, 1e-9)
    pair_ratios = [(b["total_ms"] - r["total_ms"]) / max(b["total_ms"], 1e-9) for r, b in zip(rows, base_rows)]
    med_pair_sav = float(np.median(pair_ratios))

    mean_flops = float(np.mean([r["flops"] for r in rows]))
    base_flops = float(np.mean([r["flops"] for r in base_rows]))
    flop_sav = (base_flops - mean_flops) / max(base_flops, 1e-9)
    mean_v = float(np.mean([r["eff_visits"] for r in rows]))
    early_rate = float(np.mean([r["early_exit"] for r in rows]))

    is_adaptive = kind == "adaptive"
    nontrivial = (0.05 <= early_rate <= 0.95) if is_adaptive else True
    gate_pass = (
        policy_name != "full_44v"
        and wall_sav >= 0.20
        and paired["delta"] >= -0.02
        and paired["ni_pass_2pp"]
        and worst_fam[1] >= -0.05
        and nontrivial
    )
    return {
        "policy": policy_name,
        "kind": kind,
        "op_point": op_point,
        "n_plays": n,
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
        "mean_eff_visits": round(mean_v, 3),
        "early_exit_rate": round(early_rate, 4),
        "mean_wall_ms": round(mean_wall, 3),
        "base_wall_ms": round(base_wall, 3),
        "wall_savings_pct": round(wall_sav * 100.0, 2),
        "median_paired_wall_savings_pct": round(med_pair_sav * 100.0, 2),
        "flop_savings_pct": round(flop_sav * 100.0, 2),
        "mean_probe_ms": round(float(np.mean([r["probe_ms"] for r in rows])), 3),
        "nontrivial_early_exit": nontrivial,
        "promotion_gate_pass": bool(gate_pass),
        "verdict": "BASELINE" if policy_name == "full_44v" else ("PROMOTE" if gate_pass else "KEEP_FULL_44V"),
        "per_family": per_fam,
    }


def _paired_h2h(
    name_a: str,
    rows_a: list[dict[str, Any]],
    name_b: str,
    rows_b: list[dict[str, Any]],
    plays: list[dict[str, Any]],
) -> dict[str, Any]:
    rids = [p["root_id"] for p in plays]
    acc_a = [r["correct"] for r in rows_a]
    acc_b = [r["correct"] for r in rows_b]
    p_ni = paired_root_bootstrap_ni(acc_a, acc_b, rids)
    wa = float(np.mean([r["total_ms"] for r in rows_a]))
    wb = float(np.mean([r["total_ms"] for r in rows_b]))
    va = float(np.mean([r["eff_visits"] for r in rows_a]))
    vb = float(np.mean([r["eff_visits"] for r in rows_b]))
    return {
        "a": name_a,
        "b": name_b,
        "acc_a": round(float(np.mean(acc_a)), 5),
        "acc_b": round(float(np.mean(acc_b)), 5),
        "delta_acc_pp": round(p_ni["delta"] * 100.0, 2),
        "ci_95_pp": [round(p_ni["ci_95"][0] * 100.0, 2), round(p_ni["ci_95"][1] * 100.0, 2)],
        "superior_0pp": p_ni["superior_0pp"],
        "wins": p_ni["wins"],
        "losses": p_ni["losses"],
        "mcnemar_p": p_ni["mcnemar_p"],
        "wall_a_ms": round(wa, 2),
        "wall_b_ms": round(wb, 2),
        "wall_diff_ms": round(wa - wb, 2),
        "wall_diff_pct": round(((wa - wb) / max(wb, 1e-9)) * 100.0, 2),
        "eff_v_a": round(va, 2),
        "eff_v_b": round(vb, 2),
    }


def _run_arm(
    arm: str,
    model_dir: Path,
    tok: Any,
    plays: list[dict[str, Any]],
    cohort_manifest: dict[str, Any],
    frozen_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle_p = frozen_dir / f"frozen_{arm}_typed.json"
    bundle = json.loads(bundle_p.read_text(encoding="utf-8"))
    b_copy = dict(bundle)
    b_sha = b_copy.pop("bundle_sha256")
    assert json_sha256(b_copy) == b_sha, f"Frozen bundle SHA mismatch on {bundle_p}"

    order = get_physical_order(arm)
    ladder = get_ladder(arm, "typed")
    n_dec = len(ladder) - 1
    fixed_refs = get_fixed_reference_schedules(arm)
    npz_p = frozen_dir / bundle["weights_npz_file"]
    gpu_bundle = _load_gpu_bundle(bundle, npz_p, n_dec, dev)

    cls_487 = _load_r487_cls()
    runner = cls_487(str(model_dir), device=str(dev))
    w_sha_before = runner.weights_sha256

    # Build deterministic policy list
    policies: list[dict[str, Any]] = [{"name": "full_44v", "kind": "baseline", "op_point": "full", "order": order}]
    for fn in sorted(fixed_refs.keys()):
        if fn.startswith("fixed_typed_"):
            policies.append({"name": fn, "kind": "fixed_typed", "op_point": "fixed", "order": fixed_refs[fn]})
    for op in ("matched_25pct", "ni_2pp"):
        for cname in CONTROLLER_ORDER:
            tau = float(bundle["operating_points"][cname][op]["tau"])
            policies.append({"name": f"{cname}@{op}", "kind": "adaptive", "op_point": op, "ctrl": cname, "tau": tau})

    # Pre-tokenize fresh test plays
    tok_plays = []
    for p in plays:
        ids = tok.encode(p["prompt"], add_special_tokens=bool(p["add_special_tokens"]))
        cands = []
        for cs in p["cand_strs"]:
            c_ids = tok.encode(cs, add_special_tokens=False)
            assert len(c_ids) == 1
            cands.append(int(c_ids[0]))
        tok_plays.append((torch.tensor([ids], dtype=torch.long, device=dev), cands, int(p["gold_cand_idx"])))

    # Warmup 2 plays
    for wi in range(min(2, len(tok_plays))):
        _run_fixed_online(runner, tok_plays[wi][0], tok_plays[wi][1], order, tok_plays[wi][2], dev)

    t0 = time.perf_counter()
    results_by_pol: dict[str, list[dict[str, Any]]] = {pol["name"]: [] for pol in policies}
    n_pol = len(policies)

    for pi, (ids_t, cands, gt_idx) in enumerate(tok_plays):
        rot = pi % n_pol
        for j in range(n_pol):
            pol = policies[(rot + j) % n_pol]
            if pol["kind"] in ("baseline", "fixed_typed"):
                res = _run_fixed_online(runner, ids_t, cands, pol["order"], gt_idx, dev)
            else:
                res = _run_adaptive_online(
                    runner, ids_t, cands, order, ladder, pol["ctrl"], pol["tau"], gpu_bundle, gt_idx, dev
                )
            results_by_pol[pol["name"]].append(res)
        if (pi + 1) % 30 == 0 or (pi + 1) == len(tok_plays):
            el = time.perf_counter() - t0
            print(f"  [{arm}] {pi+1}/{len(tok_plays)} fresh plays ({el:.1f}s)", flush=True)

    # Verify base model weights completely unchanged
    w_sha_after = _sha256_file(model_dir / "model.safetensors")
    assert w_sha_before == w_sha_after

    base_rows = results_by_pol["full_44v"]
    summaries = [
        _summarize_policy(pol["name"], pol["kind"], pol["op_point"], results_by_pol[pol["name"]], base_rows, plays)
        for pol in policies
    ]

    # Direct head-to-head comparisons at matched_25pct and ni_2pp
    h2h: dict[str, list[dict[str, Any]]] = {"vs_tuned_margin": [], "vs_tuned_margin_ps": [], "jvp_distill_ablations": [], "vs_h0_prompt_ctrl": []}
    for op in ("matched_25pct", "ni_2pp"):
        for cname in CONTROLLER_ORDER:
            if cname != "tuned_margin":
                h2h["vs_tuned_margin"].append(_paired_h2h(f"{cname}@{op}", results_by_pol[f"{cname}@{op}"], f"tuned_margin@{op}", results_by_pol[f"tuned_margin@{op}"], plays))
            if cname != "tuned_margin_ps":
                h2h["vs_tuned_margin_ps"].append(_paired_h2h(f"{cname}@{op}", results_by_pol[f"{cname}@{op}"], f"tuned_margin_ps@{op}", results_by_pol[f"tuned_margin_ps@{op}"], plays))
        h2h["jvp_distill_ablations"].append(_paired_h2h(f"lin_jvp_distill@{op}", results_by_pol[f"lin_jvp_distill@{op}"], f"lin_direct_match@{op}", results_by_pol[f"lin_direct_match@{op}"], plays))
        h2h["jvp_distill_ablations"].append(_paired_h2h(f"mlp_jvp_mt@{op}", results_by_pol[f"mlp_jvp_mt@{op}"], f"mlp_direct_match@{op}", results_by_pol[f"mlp_direct_match@{op}"], plays))
        for cname in ("jvp_surr_only", "lin_jvp_distill", "mlp_jvp_mt"):
            h2h["vs_h0_prompt_ctrl"].append(_paired_h2h(f"{cname}@{op}", results_by_pol[f"{cname}@{op}"], f"h0_prompt_ctrl@{op}", results_by_pol[f"h0_prompt_ctrl@{op}"], plays))

    promoted = [s["policy"] for s in summaries if s["promotion_gate_pass"]]
    receipt = {
        "schema": "bd-exit-03-online-test-v1",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_head": _git_head(),
        "arm": arm,
        "schedule_type": "typed",
        "runner_tag": "r487",
        "runner_sha256": _sha256_file(ROOT / "bd_exit_03" / "runner_487_orig.py"),
        "online_jvp_ops": 0,
        "base_weights_sha256_before": w_sha_before,
        "base_weights_sha256_after": w_sha_after,
        "frozen_bundle_sha256": b_sha,
        "weights_npz_sha256": bundle["weights_npz_sha256"],
        "cohort_manifest": cohort_manifest,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "promoted_policies": promoted,
        "arm_verdict": "PROMOTE" if promoted else "KEEP_FULL_44V",
        "summaries": summaries,
        "head_to_head": h2h,
        "per_play_outcomes": {
            pol["name"]: [
                {
                    "play_id": plays[i]["play_id"],
                    "root_id": plays[i]["root_id"],
                    "family": plays[i]["family"],
                    "correct": r["correct"],
                    "pred": r["pred"],
                    "eff_visits": r["eff_visits"],
                    "exit_step": r["exit_step"],
                    "total_ms": round(r["total_ms"], 3),
                    "probe_ms": round(r["probe_ms"], 3),
                }
                for i, r in enumerate(results_by_pol[pol["name"]])
            ]
            for pol in policies
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"online_test_{arm}_typed.json"
    out_p.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[Done] {out_p.name} | verdict={receipt['arm_verdict']} promoted={promoted} elapsed={receipt['elapsed_sec']}s", flush=True)
    for s in summaries:
        print(
            f"  {s['policy']:30s} | v={s['mean_eff_visits']:5.2f} wall={s['mean_wall_ms']:5.1f}ms({s['wall_savings_pct']:+5.1f}%) "
            f"probe={s['mean_probe_ms']:4.2f}ms | acc={s['acc']*100:5.1f}%({s['delta_acc_vs_44v']*100:+5.1f} CI[{s['ci_95_vs_44v'][0]*100:+.1f},{s['ci_95_vs_44v'][1]*100:+.1f}]) "
            f"wf={s['worst_fam_delta']*100:+5.1f} bCF={s['both_cf_rate']*100:4.1f}% -> {s['verdict']}",
            flush=True,
        )
    del runner
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-root", type=Path, required=True)
    ap.add_argument("--tokenizer-dir", type=Path, required=True)
    ap.add_argument("--frozen-dir", type=Path, default=ROOT / "frozen_heads")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "receipts")
    ap.add_argument("--fresh-roots-per-family", type=int, default=20)
    ap.add_argument("--arms", nargs="+", default=["30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), trust_remote_code=False)
    fresh = build_fresh_test_cohort(tok, roots_per_family=args.fresh_roots_per_family)
    # Verify exact match with preregistered fresh cohort manifest
    prereg_m = json.loads((args.out_dir / "fresh_cohort_manifest.json").read_text(encoding="utf-8"))
    assert fresh["manifest"]["sha256"] == prereg_m["sha256"], "Fresh cohort SHA mismatch vs preregistration!"
    assert fresh["manifest"]["firewall"]["sealed_reads"] == 0

    for arm in args.arms:
        out_p = args.out_dir / f"online_test_{arm}_typed.json"
        if args.skip_existing and out_p.exists():
            print(f"[Skip] {out_p.name} already exists", flush=True)
            continue
        _run_arm(arm, args.models_root / arm, tok, fresh["plays"], fresh["manifest"], args.frozen_dir, args.out_dir)


if __name__ == "__main__":
    main()
