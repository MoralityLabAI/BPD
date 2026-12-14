"""NAN-THETA-04 Phase B: Matched Two-Round SFT + SimPO Positive-Gain Tournament (Pruned Bridge-MLP-Only).

Directly tests whether Loop-Decoupling (V_dec vs V_tied), Gradient-SVD initialization (V_dec vs Th_dec vs R_dec),
and Curvature-Damped Boundary LR (V_curv vs V_dec) deliver genuine gains inside the positive-gain regime (> Base)
on BOTH constraint_order (compact gold_trace) and syllogism_fol (atomic proof trace).

Strict matched-comparison contract per (family, seed) block:
  1. Exact parameter budget across ALL 5 arms: 22,577,152 trainable params (Pruned Bridge-MLP-Only:
     21,790,720 LoRA + 786,432 Bridge MLP w_down/w_up; causally inert bridge.gamma & loop1_gates removed!).
  2. Exact identical training traces, frozen Base greedy wrong negatives, minibatch order, supervised tokens,
     optimizer schedule (AdamW betas=(0.9, 0.95), wd=0.01, zero asymmetric Theta reg), and fixed-final evaluation
     (zero validation rollback peeking).
  3. Zero-spill exact sequential SimPO backward (identical math to joint SimPO, 0 MiB extra peak VRAM).
  4. Balanced 2-seed factorial design:
       Block 1 (seed=40491): V_dec, V_tied, Th_dec, R_dec, V_curv x {constraint_order, syllogism_fol} (10 runs)
       Block 2 (seed=40591): V_dec, V_tied, Th_dec, R_dec, V_curv x {constraint_order, syllogism_fol} (10 runs)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..nan_theta02.logic_evals import LogicItem
from ..nan_theta02.nanbeige_deep_mod import format_logic_prompt, load_nanbeige43_bf16
from ..nan_theta03.fresh_worlds import FreshItem
from ..nan_theta03.geometry import paired_score
from ..nan_theta03.harness import (
    DEFAULT_NANBEIGE_DIR,
    DEFAULT_RUN02_DIR,
    DissectableNanbeigeWrapper,
    adapter_dose_report,
    capture_last_token_states,
    summarize_telemetry_vs_base,
)
from ..nan_theta03.phase_a_dissect import V2_CLUSTER_FAMILY, V2_EXPERT_LAYERS
from .semantic_router import HiddenStateRouter
from .vgrad_and_negs import get_clean_v2_train_traces
from .worlds04 import freeze_nan04_benchmark, verify_item04

PRIORITY_FAMILIES: Tuple[str, ...] = ("constraint_order", "syllogism_fol")
FAM_TO_CLUSTER: Dict[str, int] = {v: k for k, v in V2_CLUSTER_FAMILY.items()}
ALL_ARMS: Tuple[str, ...] = ("V_dec", "V_tied", "Th_dec", "R_dec", "V_curv")

FAMILY_SCHEDULES: Dict[str, Dict[str, float]] = {
    "constraint_order": {
        "r1_steps": 120,
        "r1_lr": 1.6e-4,
        "r2_steps": 60,
        "r2_lr": 6.5e-5,
    },
    "syllogism_fol": {
        "r1_steps": 85,
        "r1_lr": 1.1e-4,
        "r2_steps": 50,
        "r2_lr": 4.5e-5,
    },
}


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _tokenize_pair(tokenizer, prompt: str, trace: str, max_target_tokens: int = 260) -> Tuple[torch.Tensor, int, int]:
    fmt = format_logic_prompt(tokenizer, prompt, disable_thinking=True)
    p_ids = tokenizer.encode(fmt, add_special_tokens=False)
    t_ids = tokenizer.encode(trace.strip(), add_special_tokens=False)[:max_target_tokens]
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 1
    if not t_ids or t_ids[-1] != eos_id:
        t_ids = t_ids + [eos_id]
    ids = torch.tensor([p_ids + t_ids], dtype=torch.long)
    return ids, len(p_ids), len(t_ids)


def install_pruned_bridge_mlp_expert(
    wrapper: DissectableNanbeigeWrapper,
    selected_layers: Sequence[int],
    adapter_mode: str,
    default_ranks: Tuple[int, int],
    init_bases: Optional[Dict[str, Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]]],
    init_mode: str,
    seed: int,
    l21_lr_mult: float = 1.0,
) -> Tuple[List[nn.Parameter], List[Dict[str, object]]]:
    """Install Pruned Bridge-MLP-Only expert (bridge.gamma frozen/disabled, loop1_gates removed).

    Returns (all_trainable_params, param_groups_with_lr_mult).
    Exact trainable parameter count: 22,577,152 across ALL 10-layer rank-32-total arms.
    """
    wrapper.install_flex_modifications(
        selected_layers=selected_layers,
        ranks_by_key=None,
        default_ranks=default_ranks,
        alpha=32.0,
        adapter_mode=adapter_mode,
        enable_bridge=True,
        bridge_dim=128,
        enable_loop1_gates=False,
        init_bases=init_bases,
        init_mode=init_mode,
        seed=seed,
    )
    # Explicitly prune causally inert bridge.gamma (0-initialized, frozen, disabled in forward!)
    assert wrapper.bridge is not None
    with torch.no_grad():
        wrapper.bridge.gamma.zero_()
    wrapper.bridge.gamma.requires_grad_(False)
    wrapper.set_component_toggles(
        loop0_adapters=True,
        loop1_adapters=True,
        bridge_gamma=False,
        bridge_mlp=True,
        loop1_gates=False,
    )

    l21_params: List[nn.Parameter] = []
    other_params: List[nn.Parameter] = []
    for key, mod in wrapper.adapters.items():
        is_l21 = ".layers.21." in key
        for p in list(mod.lora_A.parameters()) + list(mod.lora_B.parameters()):
            if p.numel() > 0 and p.requires_grad:
                (l21_params if is_l21 else other_params).append(p)
    for p in (wrapper.bridge.w_down.weight, wrapper.bridge.w_up.weight):
        if p.requires_grad:
            other_params.append(p)

    all_params = other_params + l21_params
    groups = [
        {"params": other_params, "lr_mult": 1.0},
        {"params": l21_params, "lr_mult": float(l21_lr_mult)},
    ]
    return all_params, groups


def _build_arm_spec(
    arm_id: str,
    family: str,
    vgrad_priors: Dict[str, object],
    theta_priors: Dict[int, Dict[str, torch.Tensor]],
    seed: int,
) -> Dict[str, object]:
    cid = FAM_TO_CLUSTER[family]
    layers = list(V2_EXPERT_LAYERS[cid])
    vg = vgrad_priors[family]

    if arm_id == "V_dec":
        bases = {k: (v0.float(), v1.float()) for k, (v0, v1) in vg["bases_by_key"].items()}
        return {
            "selected_layers": layers,
            "adapter_mode": "loop_decoupled",
            "default_ranks": (16, 16),
            "init_bases": bases,
            "init_mode": "orthonormal",
            "l21_lr_mult": 1.0,
            "seed": seed,
            "desc": "Train-only V_grad loop-decoupled (16/16), Pruned Bridge-MLP-Only, uniform LR",
        }
    if arm_id == "V_tied":
        bases = {k: (vt.float(), vt.float()) for k, vt in vg["tied_bases_by_key"].items()}
        return {
            "selected_layers": layers,
            "adapter_mode": "tied",
            "default_ranks": (32, 32),
            "init_bases": bases,
            "init_mode": "orthonormal",
            "l21_lr_mult": 1.0,
            "seed": seed,
            "desc": "Train-only V_grad tied rank-32 (from g0+g1), Pruned Bridge-MLP-Only, uniform LR",
        }
    if arm_id == "Th_dec":
        th_dict = theta_priors[cid]
        bases = {k: (v.float(), v.float()) for k, v in th_dict.items()}
        return {
            "selected_layers": layers,
            "adapter_mode": "loop_decoupled",
            "default_ranks": (16, 16),
            "init_bases": bases,
            "init_mode": "orthonormal",
            "l21_lr_mult": 1.0,
            "seed": seed,
            "desc": "Theta-1B (Harrier-27B) loop-decoupled (16/16), Pruned Bridge-MLP-Only, uniform LR",
        }
    if arm_id == "R_dec":
        return {
            "selected_layers": layers,
            "adapter_mode": "loop_decoupled",
            "default_ranks": (16, 16),
            "init_bases": None,
            "init_mode": "orthonormal",
            "l21_lr_mult": 1.0,
            "seed": seed + 777,
            "desc": "Random orthonormal loop-decoupled (16/16), Pruned Bridge-MLP-Only, uniform LR",
        }
    if arm_id == "V_curv":
        bases = {k: (v0.float(), v1.float()) for k, (v0, v1) in vg["bases_by_key"].items()}
        return {
            "selected_layers": layers,
            "adapter_mode": "loop_decoupled",
            "default_ranks": (16, 16),
            "init_bases": bases,
            "init_mode": "orthonormal",
            "l21_lr_mult": 0.25,
            "seed": seed,
            "desc": "Train-only V_grad loop-decoupled (16/16), Pruned Bridge-MLP-Only, 0.25x LR on L21 boundary",
        }
    raise ValueError(f"Unknown Phase B arm_id: {arm_id}")


def train_two_round_sft_simpo(
    wrapper: DissectableNanbeigeWrapper,
    params: List[nn.Parameter],
    param_groups: List[Dict[str, object]],
    tokenized_pos: Sequence[Tuple[torch.Tensor, int, int]],
    tokenized_neg: Dict[int, Tuple[torch.Tensor, int, int]],
    stream_r1: Sequence[int],
    stream_r2: Sequence[int],
    r1_steps: int,
    r1_lr: float,
    r2_steps: int,
    r2_lr: float,
    grad_accum: int = 4,
    simpo_beta: float = 2.0,
    simpo_coeff: float = 0.22,
    simpo_margin: float = 0.4,
) -> Dict[str, object]:
    """Matched Round-1 SFT + Round-2 Zero-Spill Exact SimPO training loop."""
    device = next(wrapper.base_model.parameters()).device
    wrapper.train()
    wrapper.gradient_checkpointing = True

    def _forward_nll(ids_cpu: torch.Tensor, p_len: int) -> torch.Tensor:
        ids = ids_cpu.to(device)
        h_all = wrapper.forward(ids, attention_mask=None, kv_cache=None, return_hidden_only=True)
        h_sup = h_all[:, p_len - 1 : -1, :]
        t_sup = ids[:, p_len:]
        lg_sup = wrapper.base_model.lm_head(h_sup)
        loss = F.cross_entropy(lg_sup.reshape(-1, lg_sup.shape[-1]).float(), t_sup.reshape(-1))
        del ids, h_all, h_sup, lg_sup
        return loss

    # Round 1: Pure SFT
    opt1 = torch.optim.AdamW(
        [{"params": g["params"], "lr": r1_lr * g["lr_mult"]} for g in param_groups],
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    warmup = 10
    r1_losses: List[float] = []
    tot_ctx = 0
    tot_sup = 0
    ptr = 0
    t_tr0 = time.time()

    for step in range(r1_steps):
        if step < warmup:
            scale = float(step + 1) / float(warmup)
        else:
            prog = float(step - warmup) / max(float(r1_steps - warmup), 1.0)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, gspec in zip(opt1.param_groups, param_groups):
            pg["lr"] = r1_lr * gspec["lr_mult"] * scale

        opt1.zero_grad(set_to_none=True)
        s_loss = 0.0
        for _ in range(grad_accum):
            idx = stream_r1[ptr]
            ptr += 1
            ids_cpu, p_len, t_len = tokenized_pos[idx]
            tot_ctx += int(ids_cpu.shape[1])
            tot_sup += int(t_len)
            loss = _forward_nll(ids_cpu, p_len) / float(grad_accum)
            loss.backward()
            s_loss += float(loss.item())
            del loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt1.step()
        r1_losses.append(s_loss)
    del opt1

    # Round 2: SFT + Exact Zero-Spill Sequential SimPO on frozen Base greedy negatives
    opt2 = torch.optim.AdamW(
        [{"params": g["params"], "lr": r2_lr * g["lr_mult"]} for g in param_groups],
        weight_decay=0.01,
        betas=(0.9, 0.95),
    )
    r2_losses: List[float] = []
    r2_simpo_losses: List[float] = []
    n_simpo_active = 0
    n_simpo_seen = 0
    ptr2 = 0

    for step in range(r2_steps):
        prog = float(step) / max(float(r2_steps), 1.0)
        scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg, gspec in zip(opt2.param_groups, param_groups):
            pg["lr"] = r2_lr * gspec["lr_mult"] * scale

        opt2.zero_grad(set_to_none=True)
        s_loss = 0.0
        c_loss = 0.0
        for _ in range(grad_accum):
            idx = stream_r2[ptr2]
            ptr2 += 1
            ids_cpu, p_len, t_len = tokenized_pos[idx]
            tot_ctx += int(ids_cpu.shape[1])
            tot_sup += int(t_len)

            has_neg = idx in tokenized_neg
            nlp_val = None
            if has_neg:
                n_simpo_seen += 1
                neg_ids, neg_plen, _ = tokenized_neg[idx]
                with torch.no_grad():
                    nlp_val = -float(_forward_nll(neg_ids, neg_plen).item())

            nll_pos = _forward_nll(ids_cpu, p_len)
            nll_pos_val = float(nll_pos.detach().item())
            plp_val = -nll_pos_val
            s_loss += nll_pos_val / float(grad_accum)

            w_grad = 0.0
            run_neg_bwd = False
            if has_neg and nlp_val is not None:
                z = simpo_beta * (nlp_val - plp_val) + simpo_margin
                zc = min(max(z, -20.0), 20.0)
                c_loss += (simpo_coeff * math.log1p(math.exp(zc))) / float(grad_accum)
                sig = 1.0 / (1.0 + math.exp(-zc))
                w_grad = simpo_coeff * simpo_beta * sig
                run_neg_bwd = sig > 0.05

            # Exact combined chosen backward: d/dtheta [nll_pos + coeff*softplus(...)] wrt chosen = (1 + w_grad) * d(nll_pos)
            (((1.0 + w_grad) * nll_pos) / float(grad_accum)).backward()
            del nll_pos

            # Exact sequential rejected backward (0 extra activation VRAM!): +w_grad * d(avg_logp_neg) = -w_grad * d(nll_neg)
            if run_neg_bwd:
                n_simpo_active += 1
                neg_ids, neg_plen, neg_tlen = tokenized_neg[idx]
                tot_ctx += int(neg_ids.shape[1])
                tot_sup += int(neg_tlen)
                nll_neg = _forward_nll(neg_ids, neg_plen)
                (((-w_grad) * nll_neg) / float(grad_accum)).backward()
                del nll_neg

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt2.step()
        r2_losses.append(s_loss)
        r2_simpo_losses.append(c_loss)
        if (step + 1) % 15 == 0 and torch.cuda.memory_reserved() > 12_500_000_000:
            torch.cuda.empty_cache()

    torch.cuda.synchronize()
    del opt2
    wrapper.gradient_checkpointing = False
    wrapper.eval()
    torch.cuda.empty_cache()
    return {
        "r1_steps": r1_steps,
        "r2_steps": r2_steps,
        "total_updates": r1_steps + r2_steps,
        "total_context_tokens": int(tot_ctx),
        "total_supervised_tokens": int(tot_sup),
        "r1_loss_start": round(float(np.mean(r1_losses[:10])), 4),
        "r1_loss_end": round(float(np.mean(r1_losses[-10:])), 4),
        "r2_loss_start": round(float(np.mean(r2_losses[:10])), 4),
        "r2_loss_end": round(float(np.mean(r2_losses[-10:])), 4),
        "r2_simpo_loss_mean": round(float(np.mean(r2_simpo_losses)), 4),
        "simpo_neg_seen": int(n_simpo_seen),
        "simpo_neg_active_bwd": int(n_simpo_active),
        "train_elapsed_s": round(time.time() - t_tr0, 2),
    }


def _make_matched_streams(
    n_items: int,
    has_neg_flags: Sequence[bool],
    r1_steps: int,
    r2_steps: int,
    grad_accum: int,
    seed: int,
) -> Tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    stream_r1 = rng.integers(0, n_items, size=r1_steps * grad_accum).tolist()
    # In Round 2, modestly emphasize Base-failed items (1.6x) identically across ALL 5 arms!
    w2 = np.array([1.6 if fl else 1.0 for fl in has_neg_flags], dtype=np.float64)
    w2 /= w2.sum()
    stream_r2 = rng.choice(n_items, size=r2_steps * grad_accum, replace=True, p=w2).tolist()
    return stream_r1, stream_r2


def _eval_fixed_final(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    eval_items: Sequence[FreshItem],
    eval_routed_to_expert: Sequence[bool],
    base_eval_preds: Dict[str, str],
    max_new_tokens: int = 320,
    eval_batch_size: int = 8,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    direct_outs = wrapper.generate_batched(
        tokenizer,
        [it.prompt for it in eval_items],
        max_new_tokens=max_new_tokens,
        batch_size=eval_batch_size,
        use_chat_template=True,
        disable_thinking=True,
        temperature=0.0,
    )
    rows_direct: List[Dict[str, object]] = []
    rows_routed: List[Dict[str, object]] = []
    for it, d_out, r_ok in zip(eval_items, direct_outs, eval_routed_to_expert):
        pv_d = verify_item04(it, d_out)
        rows_direct.append(
            {
                "id": it.item_id,
                "world": it.world_id,
                "family": it.family,
                "form": it.form,
                "gold": it.answer,
                "pred": pv_d["pred"],
                "correct": bool(pv_d["answer_correct"]),
                "proof_valid": bool(pv_d["proof_valid"]),
                "scorable": bool(pv_d["scorable"]),
                "output": d_out,
            }
        )
        r_out = d_out if r_ok else base_eval_preds[it.item_id]
        pv_r = verify_item04(it, r_out)
        rows_routed.append(
            {
                "id": it.item_id,
                "world": it.world_id,
                "family": it.family,
                "form": it.form,
                "gold": it.answer,
                "pred": pv_r["pred"],
                "correct": bool(pv_r["answer_correct"]),
                "proof_valid": bool(pv_r["proof_valid"]),
                "routed_to_expert": bool(r_ok),
            }
        )
    return rows_direct, rows_routed


def _summarize_direct_rows(rows: List[Dict[str, object]]) -> Dict[str, object]:
    canon = [r for r in rows if r["form"] == "canonical"]
    para = [r for r in rows if r["form"] == "paraphrase"]
    return {
        "n_total": len(rows),
        "combined_acc": round(float(np.mean([r["correct"] for r in rows])), 5),
        "canonical_acc": round(float(np.mean([r["correct"] for r in canon])), 5),
        "paraphrase_acc": round(float(np.mean([r["correct"] for r in para])), 5),
        "proof_valid_rate": round(float(np.mean([r["proof_valid"] for r in rows])), 5),
    }


def run_phase_b(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    nan02_manifest: Path,
    nan03_manifest: Path,
    worlds04_path: Path,
    seeds: Sequence[int] = (40491, 40591),
    arms: Sequence[str] = ALL_ARMS,
    families: Sequence[str] = PRIORITY_FAMILIES,
    max_new_tokens: int = 320,
    eval_batch_size: int = 8,
) -> Dict[str, object]:
    print("=== NAN-THETA-04 PHASE B: MATCHED SFT+SIMPO POSITIVE-GAIN TOURNAMENT ===", flush=True)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    suites04, sha04 = freeze_nan04_benchmark(nan02_manifest, nan03_manifest, worlds04_path)
    d02 = json.loads(nan02_manifest.read_text(encoding="utf-8"))
    train_items_all = [LogicItem(**r) for r in d02["splits"]["train"]]
    traces_all, _ = get_clean_v2_train_traces(train_items_all, run02_dir)

    vgrad_priors = torch.load(out_dir / "phase_b_vgrad_all5.pt", map_location="cpu", weights_only=False)
    negs_data = json.loads((out_dir / "base_train_greedy_negs_all5.json").read_text(encoding="utf-8"))
    neg_map: Dict[str, str] = negs_data["neg_map"]
    theta_priors = torch.load(run02_dir / "mole_theta1b_priors_harrier27b.pt", map_location="cpu", weights_only=True)

    # Load frozen HiddenStateRouter from Phase A for routed accuracy audit
    r_ckpt = torch.load(out_dir / "hidden_router_v3.pt", map_location="cpu", weights_only=False)
    h_router = HiddenStateRouter.from_state_dict(r_ckpt["routers"][r_ckpt["primary_name"]])

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # Cache untouched Base predictions on all dev04_canonical + dev04_paraphrase items of priority families
    base_cache_path = out_dir / "phase_b04_base_preds.json"
    eval_by_fam: Dict[str, List[FreshItem]] = {}
    for fam in families:
        eval_by_fam[fam] = [it for it in suites04["dev04_canonical"] if it.family == fam] + [
            it for it in suites04["dev04_paraphrase"] if it.family == fam
        ]

    if base_cache_path.is_file():
        base_eval_cache = json.loads(base_cache_path.read_text(encoding="utf-8"))
        print("[phase_b] Loaded cached Base dev04 predictions.", flush=True)
    else:
        base_eval_cache = {}
        wrapper.uninstall_modifications()
        for fam in families:
            e_its = eval_by_fam[fam]
            outs = wrapper.generate_batched(
                tok, [it.prompt for it in e_its], max_new_tokens=max_new_tokens, batch_size=eval_batch_size, disable_thinking=True, temperature=0.0
            )
            rows = []
            for it, txt in zip(e_its, outs):
                pv = verify_item04(it, txt)
                rows.append(
                    {
                        "id": it.item_id,
                        "world": it.world_id,
                        "family": it.family,
                        "form": it.form,
                        "gold": it.answer,
                        "pred": pv["pred"],
                        "correct": bool(pv["answer_correct"]),
                        "proof_valid": bool(pv["proof_valid"]),
                        "scorable": bool(pv["scorable"]),
                        "output": txt,
                    }
                )
            base_eval_cache[fam] = {"summary": _summarize_direct_rows(rows), "rows": rows}
            print(f"[phase_b] Base dev04 {fam}: {base_eval_cache[fam]['summary']}", flush=True)
        _save_json(base_cache_path, base_eval_cache)

    # Precompute train-only calibration prompts & HiddenStateRouter route flags per family
    base_calib_by_fam: Dict[str, Dict[str, torch.Tensor]] = {}
    calib_prompts_by_fam: Dict[str, List[str]] = {}
    route_ok_by_fam: Dict[str, List[bool]] = {}
    tok_pos_by_fam: Dict[str, List[Tuple[torch.Tensor, int, int]]] = {}
    tok_neg_by_fam: Dict[str, Dict[int, Tuple[torch.Tensor, int, int]]] = {}
    has_neg_by_fam: Dict[str, List[bool]] = {}

    for fam in families:
        cid = FAM_TO_CLUSTER[fam]
        fam_tr = [it for it in train_items_all if it.family == fam]
        calib_prompts_by_fam[fam] = [it.prompt for it in fam_tr[:16]]
        wrapper.uninstall_modifications()
        base_calib_by_fam[fam] = capture_last_token_states(wrapper, tok, calib_prompts_by_fam[fam], batch_size=8, disable_thinking=True)
        cids, _, _ = h_router.route_prompts(wrapper, tok, [it.prompt for it in eval_by_fam[fam]], batch_size=eval_batch_size)
        route_ok_by_fam[fam] = [c == cid for c in cids]

        t_pos = [_tokenize_pair(tok, it.prompt, traces_all[it.id], max_target_tokens=260) for it in fam_tr]
        t_neg: Dict[int, Tuple[torch.Tensor, int, int]] = {}
        h_fl: List[bool] = []
        for idx, it in enumerate(fam_tr):
            if it.id in neg_map:
                t_neg[idx] = _tokenize_pair(tok, it.prompt, neg_map[it.id], max_target_tokens=160)
                h_fl.append(True)
            else:
                h_fl.append(False)
        tok_pos_by_fam[fam] = t_pos
        tok_neg_by_fam[fam] = t_neg
        has_neg_by_fam[fam] = h_fl
        print(f"[phase_b] Prepared {fam}: n_train={len(t_pos)}, n_base_negs={len(t_neg)}, hidden_route_recall={np.mean(route_ok_by_fam[fam])*100:.1f}%", flush=True)

    # Execute all matched (seed, family, arm) runs block-by-block!
    all_runs: Dict[str, Dict[str, object]] = {}
    for seed in seeds:
        print(f"\n================ BLOCK SEED {seed} ================", flush=True)
        for fam in families:
            sched = FAMILY_SCHEDULES[fam]
            r1_steps, r1_lr = int(sched["r1_steps"]), float(sched["r1_lr"])
            r2_steps, r2_lr = int(sched["r2_steps"]), float(sched["r2_lr"])
            stream_r1, stream_r2 = _make_matched_streams(
                len(tok_pos_by_fam[fam]), has_neg_by_fam[fam], r1_steps, r2_steps, grad_accum=4, seed=seed + FAM_TO_CLUSTER[fam] * 13
            )
            base_rows = base_eval_cache[fam]["rows"]
            base_pred_map = {r["id"]: r["output"] for r in base_rows}

            for arm_id in arms:
                run_key = f"{arm_id}__{fam}__s{seed}"
                run_json = out_dir / f"phase_b04_{run_key}.json"
                ckpt_path = out_dir / f"ckpt_b04_{run_key}.pt"

                if run_json.is_file() and ckpt_path.is_file():
                    rec = json.loads(run_json.read_text(encoding="utf-8"))
                    all_runs[run_key] = rec
                    print(
                        f"  [cached] {run_key:32s} | comb={rec['direct_summary']['combined_acc']*100:5.2f}% "
                        f"(canon={rec['direct_summary']['canonical_acc']*100:5.2f}%, para={rec['direct_summary']['paraphrase_acc']*100:5.2f}%)",
                        flush=True,
                    )
                    continue

                t_run = time.time()
                torch.manual_seed(seed)
                np.random.seed(seed)
                random.seed(seed)
                torch.cuda.reset_peak_memory_stats()

                spec = _build_arm_spec(arm_id, fam, vgrad_priors, theta_priors, seed=seed)
                params, param_groups = install_pruned_bridge_mlp_expert(
                    wrapper=wrapper,
                    selected_layers=spec["selected_layers"],
                    adapter_mode=spec["adapter_mode"],
                    default_ranks=spec["default_ranks"],
                    init_bases=spec["init_bases"],
                    init_mode=spec["init_mode"],
                    seed=spec["seed"],
                    l21_lr_mult=spec["l21_lr_mult"],
                )
                n_trainable = sum(p.numel() for p in params)
                assert n_trainable == 22_577_152, f"Expected 22,577,152 pruned params, got {n_trainable}"

                tr_stats = train_two_round_sft_simpo(
                    wrapper=wrapper,
                    params=params,
                    param_groups=param_groups,
                    tokenized_pos=tok_pos_by_fam[fam],
                    tokenized_neg=tok_neg_by_fam[fam],
                    stream_r1=stream_r1,
                    stream_r2=stream_r2,
                    r1_steps=r1_steps,
                    r1_lr=r1_lr,
                    r2_steps=r2_steps,
                    r2_lr=r2_lr,
                    grad_accum=4,
                )
                train_peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

                dose = adapter_dose_report(wrapper)
                calib_st = capture_last_token_states(wrapper, tok, calib_prompts_by_fam[fam], batch_size=8, disable_thinking=True)
                calib_tel = summarize_telemetry_vs_base(calib_st, base_calib_by_fam[fam])
                del calib_st

                torch.save(wrapper.save_adapter_state_dict(), ckpt_path)

                t_ev = time.time()
                rows_direct, rows_routed = _eval_fixed_final(
                    wrapper, tok, eval_by_fam[fam], route_ok_by_fam[fam], base_pred_map, max_new_tokens=max_new_tokens, eval_batch_size=eval_batch_size
                )
                eval_elapsed = round(time.time() - t_ev, 2)
                wrapper.uninstall_modifications()
                gc.collect()
                torch.cuda.empty_cache()

                dir_sum = _summarize_direct_rows(rows_direct)
                routed_acc = round(float(np.mean([r["correct"] for r in rows_routed])), 5)
                paired_vs_base = {k: v for k, v in paired_score(base_rows, rows_direct).items() if k != "world_effects"}

                rec = {
                    "run_key": run_key,
                    "arm_id": arm_id,
                    "family": fam,
                    "seed": int(seed),
                    "desc": spec["desc"],
                    "trainable_params": int(n_trainable),
                    "l21_lr_mult": float(spec["l21_lr_mult"]),
                    "train_stats": tr_stats,
                    "train_peak_vram_gb": train_peak_gb,
                    "eval_elapsed_s": eval_elapsed,
                    "total_elapsed_s": round(time.time() - t_run, 2),
                    "dose": dose,
                    "calib_telemetry": calib_tel,
                    "direct_summary": dir_sum,
                    "routed_combined_acc": routed_acc,
                    "paired_vs_base": paired_vs_base,
                    "rows_direct": rows_direct,
                }
                _save_json(run_json, rec)
                all_runs[run_key] = rec
                delta_pp = (dir_sum["combined_acc"] - base_eval_cache[fam]["summary"]["combined_acc"]) * 100.0
                print(
                    f"  [done]   {run_key:32s} | comb={dir_sum['combined_acc']*100:5.2f}% ({delta_pp:+5.2f}pp vs Base) | "
                    f"canon={dir_sum['canonical_acc']*100:5.2f}%, para={dir_sum['paraphrase_acc']*100:5.2f}% | "
                    f"pv={dir_sum['proof_valid_rate']*100:5.1f}% | peak={train_peak_gb:.2f}GiB | {rec['total_elapsed_s']:.0f}s",
                    flush=True,
                )

    # Aggregate tournament comparison table (seed-averaged + per-seed paired contrasts!)
    summary_table: Dict[str, object] = {}
    for arm_id in arms:
        per_seed = {}
        comb_vals, canon_vals, para_vals = [], [], []
        by_fam_vals = defaultdict(list)
        for seed in seeds:
            s_rows = []
            for fam in families:
                rk = f"{arm_id}__{fam}__s{seed}"
                if rk in all_runs:
                    s_rows.extend(all_runs[rk]["rows_direct"])
                    by_fam_vals[fam].append(all_runs[rk]["direct_summary"]["combined_acc"])
            if s_rows:
                sm = _summarize_direct_rows(s_rows)
                per_seed[str(seed)] = sm
                comb_vals.append(sm["combined_acc"])
                canon_vals.append(sm["canonical_acc"])
                para_vals.append(sm["paraphrase_acc"])
        summary_table[arm_id] = {
            "mean_combined_acc": round(float(np.mean(comb_vals)), 5) if comb_vals else None,
            "mean_canonical_acc": round(float(np.mean(canon_vals)), 5) if canon_vals else None,
            "mean_paraphrase_acc": round(float(np.mean(para_vals)), 5) if para_vals else None,
            "per_family_mean_combined": {f: round(float(np.mean(v)), 5) for f, v in by_fam_vals.items()},
            "per_seed": per_seed,
        }

    # Exact paired head-to-head contrasts across pooled (constraint_order + syllogism_fol = 64 worlds!) per seed
    contrasts: Dict[str, object] = {}
    for a_lhs, a_rhs in (("V_dec", "V_tied"), ("V_dec", "Th_dec"), ("V_dec", "R_dec"), ("V_curv", "V_dec"), ("V_curv", "V_tied"), ("V_curv", "Th_dec")):
        c_by_seed = {}
        for seed in seeds:
            rows_l, rows_r = [], []
            for fam in families:
                kl, kr = f"{a_lhs}__{fam}__s{seed}", f"{a_rhs}__{fam}__s{seed}"
                if kl in all_runs and kr in all_runs:
                    rows_l.extend(all_runs[kl]["rows_direct"])
                    rows_r.extend(all_runs[kr]["rows_direct"])
            if rows_l and rows_r:
                c_by_seed[str(seed)] = {k: v for k, v in paired_score(rows_r, rows_l).items() if k != "world_effects"}
        contrasts[f"{a_lhs}_minus_{a_rhs}"] = c_by_seed

    base_pooled = []
    for fam in families:
        base_pooled.extend(base_eval_cache[fam]["rows"])

    out_summary = {
        "phase": "NAN-THETA-04_Phase_B_Matched_SimPO_Tournament",
        "worlds04_sha256": sha04,
        "trainable_params_all_arms": 22_577_152,
        "pruned_components": ["bridge.gamma (3,072)", "loop1_attn_gate (22)", "loop1_mlp_gate (22)"],
        "seeds": list(seeds),
        "arms": list(arms),
        "families": list(families),
        "elapsed_s": round(time.time() - t0, 2),
        "base_summary_pooled": _summarize_direct_rows(base_pooled),
        "base_by_family": {f: base_eval_cache[f]["summary"] for f in families},
        "arm_summary": summary_table,
        "paired_contrasts": contrasts,
        "runs_compact": {
            rk: {k: v for k, v in rv.items() if k != "rows_direct"}
            for rk, rv in all_runs.items()
        },
    }
    _save_json(out_dir / "phase_b04_summary.json", out_summary)
    print("\n=== PHASE B TOURNAMENT SUMMARY ===", flush=True)
    print(f"  Base pooled: {out_summary['base_summary_pooled']}", flush=True)
    for arm_id in arms:
        st = summary_table[arm_id]
        print(
            f"  {arm_id:8s}: mean_comb={st['mean_combined_acc']*100:5.2f}% "
            f"(canon={st['mean_canonical_acc']*100:5.2f}%, para={st['mean_paraphrase_acc']*100:5.2f}%) | "
            f"by_fam={st['per_family_mean_combined']}",
            flush=True,
        )

    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return out_summary


def main() -> None:
    p = argparse.ArgumentParser(description="NAN-THETA-04 Phase B: Matched SFT+SimPO Positive-Gain Tournament")
    p.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    p.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("./runs/nan_theta04_v1"))
    p.add_argument("--nan02-manifest", type=Path, default=Path(__file__).resolve().parent.parent / "nan_theta02" / "receipts" / "dataset_frozen.json")
    p.add_argument("--nan03-manifest", type=Path, default=Path(__file__).resolve().parent.parent / "nan_theta03" / "receipts" / "fresh_worlds_frozen.json")
    p.add_argument("--worlds04-path", type=Path, default=Path("./runs/nan_theta04_v1/worlds04_frozen.json"))
    p.add_argument("--seeds", type=int, nargs="+", default=[40491, 40591])
    p.add_argument("--arms", type=str, nargs="+", default=list(ALL_ARMS))
    p.add_argument("--eval-batch-size", type=int, default=8)
    args = p.parse_args()
    run_phase_b(
        nanbeige_dir=args.nanbeige_dir,
        run02_dir=args.run02_dir,
        out_dir=args.out_dir,
        nan02_manifest=args.nan02_manifest,
        nan03_manifest=args.nan03_manifest,
        worlds04_path=args.worlds04_path,
        seeds=args.seeds,
        arms=args.arms,
        eval_batch_size=args.eval_batch_size,
    )


if __name__ == "__main__":
    main()
