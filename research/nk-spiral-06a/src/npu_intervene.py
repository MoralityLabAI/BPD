"""Stage 3: Live AMD XDNA2 NPU Sphere-Preserving Cross-Model Causal Intervention Transfer.

Runs ONE target model B per clean subprocess on AMD Ryzen AI XDNA2 NPU (0.0 MiB GPU VRAM).
Uses DeliHookBus + make_sphere_preserving_patch at the preregistered primary residual site
(upstream of 6-8 nonlinear transformer layers) via exact deli-sliced downstream replay.
Supports incremental checkpointing & subprocess resume (exit code 42 on transient XRT errors).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn.functional as F

STUDY_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ENGINE_DIR = Path(os.environ.get("NPU_DELI_ENGINE_DIR", "xdna2-deli-engine"))
DEFAULT_FLM_DIR = Path(os.environ.get("NPU_DELI_FLM_DIR", "flm-extracted"))
DEFAULT_MODELS_DIR = Path(os.environ.get("NPU_DELI_MODELS_DIR", "npu-models"))
RHO_GRID = [0.20, 0.35, 0.50, 0.70, 0.90]
RETRY_EXIT_CODE = 42


def _save_atomic_pt(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def make_audited_sphere_patch(
    directions_bd: torch.Tensor,
    dose_l2: float,
    token_index: int,
    audit_sink: List[Dict[str, float]],
    name: str,
):
    from npu_deli.deli_hooks import make_sphere_preserving_patch

    base_fn = make_sphere_preserving_patch(
        direction=directions_bd,
        dose_l2=dose_l2,
        token_index=token_index,
        name=name,
    )

    def _wrapped(site, h: torch.Tensor) -> torch.Tensor:
        pre = h[:, token_index, :].detach().float()
        out = base_fn(site, h)
        post = out[:, token_index, :].detach().float()
        diff = post - pre
        d_norm = diff.norm(dim=-1)
        r_pre = pre.norm(dim=-1)
        r_post = post.norm(dim=-1)
        rel_r = (r_post - r_pre).abs() / r_pre.clamp(min=1e-8)
        for bi in range(pre.shape[0]):
            audit_sink.append({
                "requested_l2": float(dose_l2),
                "delivered_l2": float(d_norm[bi].item()),
                "pre_radius": float(r_pre[bi].item()),
                "post_radius": float(r_post[bi].item()),
                "radius_rel_change": float(rel_r[bi].item()),
            })
        return out

    _wrapped.__name__ = name
    _wrapped.requested_l2 = dose_l2  # type: ignore[attr-defined]
    return _wrapped


@torch.no_grad()
def basil_forward_coda_only(
    runner,
    h_loop3_exit: torch.Tensor,
    sigma_single: torch.Tensor,
    attn_mask: torch.Tensor,
    hooks,
) -> torch.Tensor:
    from npu_deli.basil_runner import _layer_norm_nobias
    from npu_deli.deli_hooks import SliceSite

    B, S, _ = h_loop3_exit.shape
    h = h_loop3_exit.float().clone()
    if hooks is not None:
        h = hooks.emit(SliceSite("loop_exit", -1, 3, "loop_boundary"), h.to(torch.bfloat16)).float()

    sig_b = sigma_single.expand(B, -1)
    cond = runner._conditioning(sig_b)
    base_cond = None if cond is None else F.silu(cond)
    cos_b, sin_b = runner._get_rope_range(0, S)
    for step_off, layer_idx in enumerate(range(7, runner.num_layers)):
        h = runner._run_block(
            h, layer_idx, 22 + step_off, None, cos_b, sin_b, base_cond,
            attn_mask=attn_mask, hooks=hooks, use_npu=True,
        )
    out = _layer_norm_nobias(h, runner._final_norm_w)
    if runner.adaLN and base_cond is not None:
        f_mod = F.linear(base_cond, runner._final_ada_w, runner._final_ada_b)
        shift_f, scale_f = f_mod.chunk(2, dim=-1)
        out = out * (1.0 + scale_f) + shift_f
    if hooks is not None:
        out = hooks.emit(SliceSite("final_norm", -1, -1, "final_norm"), out.to(torch.bfloat16)).float()
    return runner.store.lm_head(out[:, 32:33, :], use_npu=True)[:, 0, :]


def _score_intervention(logits_1d: torch.Tensor, item: Dict[str, Any]) -> Dict[str, Any]:
    lg = logits_1d.float()
    cids = item["cand_tok_ids"]
    g_idx = int(item["gold_class_idx"])
    t_idx = int(item["cf_class_idx"])
    c_vals = [float(lg[tid].item()) for tid in cids]
    base_vals = item["base_cand_logits"]

    base_margin = float(base_vals[t_idx] - base_vals[g_idx])
    patched_margin = float(c_vals[t_idx] - c_vals[g_idx])
    delta_margin = patched_margin - base_margin
    pred_cidx = int(np.argmax(c_vals))
    flipped_to_tgt = int(pred_cidx == t_idx)
    kept_src = int(pred_cidx == g_idx)
    top1_id = int(torch.argmax(lg).item())
    top1_in_cands = int(top1_id in cids)
    top1_is_tgt = int(top1_id == cids[t_idx])
    clean_flip = int(flipped_to_tgt == 1 and top1_in_cands == 1)
    return {
        "base_margin_tgt_minus_src": round(base_margin, 6),
        "patched_margin_tgt_minus_src": round(patched_margin, 6),
        "delta_margin": round(delta_margin, 6),
        "flipped_to_tgt": flipped_to_tgt,
        "kept_src": kept_src,
        "vocab_top1_in_cands": top1_in_cands,
        "vocab_top1_is_tgt": top1_is_tgt,
        "clean_flip": clean_flip,
        "cand_logits": [round(v, 5) for v in c_vals],
    }


def _run_deli_batch(
    model_key: str,
    runner,
    deli_cache: Dict[str, Any],
    rids: List[str],
    dirs_bd: torch.Tensor,
    dose_l2: float,
    arm_name: str,
) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
    from npu_deli.deli_hooks import DeliHookBus, SliceSite

    items = deli_cache["items"]
    h_batch = torch.stack([items[r]["h_upstream_bf16"] for r in rids], dim=0)
    audits: List[Dict[str, float]] = []
    hooks = DeliHookBus()

    if model_key == "basil":
        target_site = SliceSite("loop_exit", -1, 3, "loop_boundary")
        patch_fn = make_audited_sphere_patch(dirs_bd, dose_l2, 32, audits, arm_name)
        hooks.add_intervention(lambda s: s == target_site, patch_fn)
        logits = basil_forward_coda_only(
            runner, h_batch, deli_cache["sigma_single"], deli_cache["attn_mask"], hooks
        )
    elif model_key == "nanbeige":
        target_site = SliceSite("recurrent", 16, 1, "resid_pre")
        patch_fn = make_audited_sphere_patch(dirs_bd, dose_l2, -1, audits, arm_name)
        hooks.add_intervention(lambda s: s == target_site, patch_fn)
        logits = runner.forward_from_layer(
            h_batch, start_layer=16, loop_idx=1, hooks=hooks, last_token_logits_only=True
        )[:, -1, :]
    else:
        target_site = SliceSite("output", 28, -1, "resid_pre")
        patch_fn = make_audited_sphere_patch(dirs_bd, dose_l2, -1, audits, arm_name)
        hooks.add_intervention(lambda s: s == target_site, patch_fn)
        logits = runner.forward_output_block_only(
            h_batch, hooks=hooks, last_token_logits_only=True
        )[:, -1, :]
    return logits, audits


def _verify_deli_parity(
    model_key: str,
    runner,
    deli_cache: Dict[str, Any],
    steering_tgt: Dict[str, Dict[str, torch.Tensor]],
    dose_l2: float,
) -> Dict[str, Any]:
    from npu_deli.deli_hooks import DeliHookBus, SliceSite

    items = deli_cache["items"]
    dev_rids = sorted([r for r, it in items.items() if it["split"] == "dev"])[:4]
    arm_key = f"Within_{model_key}->{model_key}"
    cos_vals, max_errs, cand_errs = [], [], []

    for rid in dev_rids:
        it = items[rid]
        d_vec = steering_tgt[rid][arm_key].unsqueeze(0)
        lg_deli, _ = _run_deli_batch(model_key, runner, deli_cache, [rid], d_vec, dose_l2, arm_key)
        lg_deli = lg_deli[0].float()

        hooks_full = DeliHookBus()
        aud_full: List[Dict[str, float]] = []
        if model_key == "basil":
            target_site = SliceSite("loop_exit", -1, 3, "loop_boundary")
            patch_fn = make_audited_sphere_patch(d_vec, dose_l2, 32, aud_full, arm_key)
            hooks_full.add_intervention(lambda s: s == target_site, patch_fn)
            x0 = torch.tensor([it["prompt_ids"]], dtype=torch.long)
            full_ids = torch.cat([x0, deli_cache["xt_single"]], dim=1)
            out_h, _ = runner.forward_backbone(
                full_ids, pos_start=0, sigma=deli_cache["sigma_single"],
                attn_mask=deli_cache["attn_mask"], n_loops=4, hooks=hooks_full,
                loop_init_noise=deli_cache["ln_single"],
            )
            lg_full = runner.store.lm_head(out_h[:, 32:33, :], use_npu=True)[0, 0].float()
        elif model_key == "nanbeige":
            target_site = SliceSite("recurrent", 16, 1, "resid_pre")
            patch_fn = make_audited_sphere_patch(d_vec, dose_l2, -1, aud_full, arm_key)
            hooks_full.add_intervention(lambda s: s == target_site, patch_fn)
            inp = torch.tensor([it["prompt_ids"]], dtype=torch.long)
            lg_full = runner.forward(inp, hooks=hooks_full, last_token_logits_only=True)[0, -1].float()
        else:
            target_site = SliceSite("output", 28, -1, "resid_pre")
            patch_fn = make_audited_sphere_patch(d_vec, dose_l2, -1, aud_full, arm_key)
            hooks_full.add_intervention(lambda s: s == target_site, patch_fn)
            inp = torch.tensor([it["prompt_ids"]], dtype=torch.long)
            lg_full = runner.forward(inp, hooks=hooks_full, last_token_logits_only=True)[0, -1].float()

        cos = float(F.cosine_similarity(lg_full, lg_deli, dim=0).item())
        merr = float((lg_full - lg_deli).abs().max().item())
        cids = it["cand_tok_ids"]
        cerr = float((lg_full[cids] - lg_deli[cids]).abs().max().item())
        cos_vals.append(cos)
        max_errs.append(merr)
        cand_errs.append(cerr)

    return {
        "n_verified_roots": len(dev_rids),
        "verified_root_ids": dev_rids,
        "min_full_vocab_logit_cos": round(float(min(cos_vals)), 7),
        "max_full_vocab_abs_err": round(float(max(max_errs)), 6),
        "max_candidate_logit_abs_err": round(float(max(cand_errs)), 6),
        "parity_pass": bool(min(cos_vals) > 0.9999 and max(cand_errs) < 0.05),
    }


def _agg_arm(arm_dict: Dict[str, Dict[str, Any]], dom_filter: str | None = None) -> Dict[str, Any]:
    vals = [v for v in arm_dict.values() if dom_filter is None or v["domain"] == dom_filter]
    if not vals:
        return {"n": 0}
    dm = [v["delta_margin"] for v in vals]
    fl = [v["flipped_to_tgt"] for v in vals]
    cf = [v["clean_flip"] for v in vals]
    dv = [v["vocab_top1_in_cands"] for v in vals]
    dl2 = [v["audit"]["delivered_l2"] for v in vals]
    rl2 = [v["audit"]["requested_l2"] for v in vals]
    rrc = [v["audit"]["radius_rel_change"] for v in vals]
    return {
        "n": len(vals),
        "mean_delta_margin": round(float(np.mean(dm)), 6),
        "median_delta_margin": round(float(np.median(dm)), 6),
        "std_delta_margin": round(float(np.std(dm)), 6),
        "flip_rate": round(float(np.mean(fl)), 6),
        "clean_flip_rate": round(float(np.mean(cf)), 6),
        "domain_valid_rate": round(float(np.mean(dv)), 6),
        "requested_l2": round(float(np.mean(rl2)), 6),
        "delivered_l2_mean": round(float(np.mean(dl2)), 6),
        "delivered_l2_max_abs_err": round(float(np.max(np.abs(np.array(dl2) - np.array(rl2)))), 6),
        "radius_rel_change_max": round(float(np.max(rrc)), 7),
    }


def _eval_arms_resumable(
    model_key: str,
    runner,
    deli_cache: Dict[str, Any],
    steering_tgt: Dict[str, Dict[str, torch.Tensor]],
    rids: List[str],
    arm_names: List[str],
    dose_l2: float,
    existing_per_arm: Dict[str, Dict[str, Any]],
    save_fn,
) -> Dict[str, Dict[str, Any]]:
    items = deli_cache["items"]
    by_len: Dict[int, List[str]] = defaultdict(list)
    for r in rids:
        sl = int(items[r]["h_upstream_bf16"].shape[0])
        by_len[sl].append(r)

    per_arm = {a: dict(existing_per_arm.get(a, {})) for a in arm_names}
    for arm in arm_names:
        for seq_len in sorted(by_len.keys()):
            group = [r for r in by_len[seq_len] if r not in per_arm[arm]]
            if not group:
                continue
            b_cap = 8 if model_key == "basil" else min(16, max(1, 512 // seq_len))
            for st in range(0, len(group), b_cap):
                sub_rids = group[st : st + b_cap]
                dirs_bd = torch.stack([steering_tgt[r][arm] for r in sub_rids], dim=0)
                try:
                    lg_b, auds = _run_deli_batch(model_key, runner, deli_cache, sub_rids, dirs_bd, dose_l2, arm)
                except RuntimeError as e:
                    print(f"[{model_key}] XRT error in arm={arm}: {e}; saving ckpt & exiting {RETRY_EXIT_CODE}", flush=True)
                    existing_per_arm.clear()
                    existing_per_arm.update(per_arm)
                    save_fn()
                    sys.stdout.flush()
                    os._exit(RETRY_EXIT_CODE)
                for bi, rid in enumerate(sub_rids):
                    sc = _score_intervention(lg_b[bi], items[rid])
                    sc["audit"] = auds[bi]
                    sc["domain"] = items[rid]["domain"]
                    sc["subdomain"] = items[rid]["subdomain"]
                    per_arm[arm][rid] = sc
        existing_per_arm.clear()
        existing_per_arm.update(per_arm)
        save_fn()
    return per_arm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["basil", "nanbeige", "dory"], required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--engine-dir", type=Path, default=DEFAULT_ENGINE_DIR)
    ap.add_argument("--flm-dir", type=Path, default=DEFAULT_FLM_DIR)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    args = ap.parse_args()

    tgt = args.target
    out_path = STUDY_DIR / "receipts" / f"stage3_causal_{tgt}.json"
    if out_path.is_file():
        print(f"[{tgt}] Stage 3 already complete, skipping.", flush=True)
        return

    sys.path.insert(0, str(args.engine_dir))
    from npu_deli.basil_runner import BasilNPURunner
    from npu_deli.dory_runner import DoryNPURunner
    from npu_deli.nanbeige_runner import NanbeigeNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    sources = [m for m in ["basil", "nanbeige", "dory"] if m != tgt]
    obs_rec = json.loads((STUDY_DIR / "receipts" / f"stage1_observational_{tgt}.json").read_text(encoding="utf-8"))
    r_train_mean = float(obs_rec["primary_radius_train_mean"])
    r_all_min = float(obs_rec["primary_radius_all_min"])

    deli_cache = torch.load(args.cache_dir / f"deli_cache_{tgt}.pt", map_location="cpu", weights_only=False)
    steering_bundle = torch.load(args.cache_dir / "steering_vectors.pt", map_location="cpu", weights_only=False)
    steering_tgt = steering_bundle["targets"][tgt]

    dev_rids = sorted([r for r, it in deli_cache["items"].items() if it["split"] == "dev"])
    test_rids = sorted([r for r, it in deli_cache["items"].items() if it["split"] == "test"])
    assert len(dev_rids) == 36 and len(test_rids) == 72

    ckpt_path = args.cache_dir / f"ckpt_stage3_{tgt}.pt"
    if ckpt_path.is_file():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        print(f"[{tgt}] Resuming Stage 3 checkpoint", flush=True)
    else:
        state = {"parity": None, "dev_raw": {}, "test_per_arm": {}, "elapsed_s": 0.0}

    t_load0 = time.perf_counter()
    backend = Xdna2DeliBackend(flm_dir=args.flm_dir, lm_head_xclbin=None)
    if tgt == "basil":
        runner = BasilNPURunner(args.models_dir / "basil-1b-npu", backend=backend, use_npu=True, fast_mode=False)
    elif tgt == "nanbeige":
        runner = NanbeigeNPURunner(args.models_dir / "nanbeige-4.3-3b-npu", backend=backend, use_npu=True, fast_mode=True)
        runner.fast_mode = False
    else:
        runner = DoryNPURunner(args.models_dir / "dory-1.0-4b-npu", backend=backend, use_npu=True, fast_mode=True)
        runner.fast_mode = False
    load_s = time.perf_counter() - t_load0

    t_run0 = time.perf_counter()
    prev_s = float(state.get("elapsed_s", 0.0))

    def _save_state() -> None:
        state["elapsed_s"] = prev_s + (time.perf_counter() - t_run0)
        _save_atomic_pt(state, ckpt_path)

    # 1. Parity audit
    if state["parity"] is None:
        parity_dose = min(0.35 * r_train_mean, 1.90 * r_all_min)
        try:
            state["parity"] = _verify_deli_parity(tgt, runner, deli_cache, steering_tgt, parity_dose)
        except RuntimeError as e:
            print(f"[{tgt}] XRT error in parity check: {e}; exiting {RETRY_EXIT_CODE}", flush=True)
            _save_state()
            sys.stdout.flush()
            os._exit(RETRY_EXIT_CODE)
        _save_state()
    parity = state["parity"]
    print(f"[{tgt}] Deli-slice parity: {parity}", flush=True)
    assert parity["parity_pass"], f"Deli-slice parity failed for {tgt}: {parity}"

    # 2. Dev dose calibration
    dev_arms = [f"Within_{tgt}->{tgt}", f"Transfer_{sources[0]}->{tgt}", f"Transfer_{sources[1]}->{tgt}", "Random_sham_0"]
    dev_sweep: List[Dict[str, Any]] = []
    for rho in RHO_GRID:
        dose_l2 = min(rho * r_train_mean, 1.90 * r_all_min)
        rk = f"{rho:.2f}"
        if rk not in state["dev_raw"]:
            state["dev_raw"][rk] = {}
        res_rho = _eval_arms_resumable(
            tgt, runner, deli_cache, steering_tgt, dev_rids, dev_arms, dose_l2, state["dev_raw"][rk], _save_state
        )
        summary_rho = {a: _agg_arm(res_rho[a]) for a in dev_arms}
        tr_clean_flips = 0.5 * (
            summary_rho[f"Transfer_{sources[0]}->{tgt}"]["clean_flip_rate"]
            + summary_rho[f"Transfer_{sources[1]}->{tgt}"]["clean_flip_rate"]
        )
        tr_dm = 0.5 * (
            summary_rho[f"Transfer_{sources[0]}->{tgt}"]["mean_delta_margin"]
            + summary_rho[f"Transfer_{sources[1]}->{tgt}"]["mean_delta_margin"]
        )
        sh_dm = summary_rho["Random_sham_0"]["mean_delta_margin"]
        valid_min = min(
            summary_rho[f"Within_{tgt}->{tgt}"]["domain_valid_rate"],
            summary_rho[f"Transfer_{sources[0]}->{tgt}"]["domain_valid_rate"],
            summary_rho[f"Transfer_{sources[1]}->{tgt}"]["domain_valid_rate"],
        )
        dev_sweep.append({
            "rho": rho,
            "dose_l2": round(dose_l2, 6),
            "dev_transfer_clean_flip_mean": round(tr_clean_flips, 6),
            "dev_transfer_net_delta_margin": round(tr_dm - sh_dm, 6),
            "dev_min_domain_valid_rate": round(valid_min, 6),
            "arms": summary_rho,
        })
        print(
            f"[{tgt} DEV rho={rho:.2f} L2={dose_l2:.4f}] "
            f"Within dM={summary_rho[dev_arms[0]]['mean_delta_margin']:+.2f} flip={summary_rho[dev_arms[0]]['flip_rate']:.2f} | "
            f"Tr({sources[0]}) dM={summary_rho[dev_arms[1]]['mean_delta_margin']:+.2f} flip={summary_rho[dev_arms[1]]['flip_rate']:.2f} | "
            f"Tr({sources[1]}) dM={summary_rho[dev_arms[2]]['mean_delta_margin']:+.2f} flip={summary_rho[dev_arms[2]]['flip_rate']:.2f} | "
            f"Sham dM={sh_dm:+.2f} valid={valid_min:.2f}",
            flush=True,
        )

    eligible = [d for d in dev_sweep if d["dev_min_domain_valid_rate"] >= 0.85]
    pool = eligible if eligible else dev_sweep
    chosen = max(pool, key=lambda d: (d["dev_transfer_clean_flip_mean"], d["dev_transfer_net_delta_margin"]))
    rho_star = float(chosen["rho"])
    dose_star = float(chosen["dose_l2"])
    print(f"[{tgt}] FROZEN DEV DOSE: rho*={rho_star:.2f}, dose_l2*={dose_star:.6f}", flush=True)

    # 3. Held-out TEST live NPU causal interventions across ALL 11 matched-L2 arms
    test_arms = [
        f"Within_{tgt}->{tgt}",
        f"Transfer_{sources[0]}->{tgt}",
        f"Transfer_{sources[1]}->{tgt}",
        f"Shuffled_{sources[0]}->{tgt}",
        f"Shuffled_{sources[1]}->{tgt}",
        "PCA_nuisance",
        "Random_sham_0",
        "Random_sham_1",
        "Random_sham_2",
        "Random_sham_3",
        "Random_sham_4",
    ]
    t_te0 = time.perf_counter()
    test_per_arm = _eval_arms_resumable(
        tgt, runner, deli_cache, steering_tgt, test_rids, test_arms, dose_star, state["test_per_arm"], _save_state
    )
    test_s = time.perf_counter() - t_te0
    total_run_s = prev_s + (time.perf_counter() - t_run0)

    runner.close()
    backend.close()
    assert not torch.cuda.is_initialized()
    if ckpt_path.is_file():
        ckpt_path.unlink()

    test_summary = {a: _agg_arm(test_per_arm[a]) for a in test_arms}
    test_by_domain = {
        dom: {a: _agg_arm(test_per_arm[a], dom_filter=dom) for a in test_arms}
        for dom in ("CAL", "TEMP", "ARITH")
    }
    within_dm = test_summary[f"Within_{tgt}->{tgt}"]["mean_delta_margin"]
    retention = {}
    for src in sources:
        tr_dm = test_summary[f"Transfer_{src}->{tgt}"]["mean_delta_margin"]
        sh_dm = test_summary[f"Shuffled_{src}->{tgt}"]["mean_delta_margin"]
        retention[f"{src}->{tgt}"] = {
            "transfer_delta_margin": tr_dm,
            "within_ceiling_delta_margin": within_dm,
            "retention_ratio": round(tr_dm / within_dm, 6) if abs(within_dm) > 1e-6 else None,
            "shuffled_delta_margin": sh_dm,
            "delta_margin_over_shuffled": round(tr_dm - sh_dm, 6),
        }

    receipt = {
        "target_model": tgt,
        "sources": sources,
        "primary_site": deli_cache["primary_site"],
        "primary_radius_train_mean": round(r_train_mean, 6),
        "deli_slice_parity_audit": parity,
        "dev_calibration": {
            "n_dev_roots": len(dev_rids),
            "rho_grid": RHO_GRID,
            "selected_rho": rho_star,
            "selected_dose_l2": dose_star,
            "sweep": dev_sweep,
        },
        "test_causal_transfer": {
            "n_test_roots": len(test_rids),
            "dose_l2": dose_star,
            "retention_vs_within": retention,
            "overall_by_arm": test_summary,
            "by_domain": test_by_domain,
            "per_root_by_arm": test_per_arm,
        },
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU",
            "cuda_initialized": bool(torch.cuda.is_initialized()),
            "discrete_gpu_vram_mib": 0.0,
            "load_s": round(load_s, 3),
            "total_intervene_s": round(total_run_s, 3),
            "test_eval_s": round(test_s, 3),
        },
    }
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print(f"\n=== STAGE 3 LIVE NPU CAUSAL SUMMARY: TARGET = {tgt} (72 held-out test roots, L2={dose_star:.4f}) ===", flush=True)
    for a in test_arms:
        s = test_summary[a]
        print(
            f"  {a:26s} | dM={s['mean_delta_margin']:+6.3f} | flip={s['flip_rate']:.3f} | "
            f"clean_flip={s['clean_flip_rate']:.3f} | valid={s['domain_valid_rate']:.3f} | "
            f"L2_err={s['delivered_l2_max_abs_err']:.5f} | dR_max={s['radius_rel_change_max']:.6f}",
            flush=True,
        )
    print(f"Retention vs Within_{tgt}->{tgt}: {json.dumps(retention)}", flush=True)
    gc.collect()


if __name__ == "__main__":
    main()
