"""Phase B: Strictly Matched Training Tournament for NAN-THETA-03.

Priority families: constraint_order, then syllogism_fol.
Matched contract per (family, seed) block:
  - Identical frozen train-only verified traces (zero arm-specific STaR traces).
  - Identical minibatch order (80 optimizer updates x grad_accum 4 x batch_size 1 = 320 examples),
    identical nonpadding supervised tokens, identical AdamW + cosine LR schedule, identical fixed-final evaluation.
  - Identical frozen router and identical fresh development worlds (32 canonical + 32 paraphrase = 64 items/family
    grouped into 32 independent worlds, plus 32 OOD arithmetic items).

Execution blocks (strictly ordered so matched pairs complete before expanding):
  Block 1 (Core Mandatory, seed 30391): A (Theta 16/16) vs E (Tied 32) vs B (RandOrthonorm 16/16)
  Block 2 (Paired Sensitivity Seed 30491): A vs E vs B
  Block 3 (Matched Extensions, seed 30391):
    C (Weight-SVD 16/16), D (Random 10 layers), F (Loop-0 only 32/0), G (Loop-1 only 0/32),
    H (Bridge-free Theta 16/16), I_grad_fixed (Train-only Grad-SVD 16/16), I_geom (Train-only Geometric r0+r1=32)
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
import torch.nn.functional as F

from ..nan_theta02.logic_evals import RETENTION_FAMILY
from ..nan_theta02.nanbeige_deep_mod import TARGET_PROJS, format_logic_prompt, load_nanbeige43_bf16
from .fresh_worlds import FreshItem, load_fresh_benchmark, verify_proof_validity
from .geometry import paired_score
from .harness import (
    DEFAULT_NANBEIGE_DIR,
    DEFAULT_OUT_DIR,
    DEFAULT_RUN02_DIR,
    DissectableNanbeigeWrapper,
    adapter_dose_report,
    capture_last_token_states,
    compute_weight_svd_right_basis,
    load_router_from_json,
    summarize_telemetry_vs_base,
)
from .phase_a_dissect import V2_EXPERT_LAYERS

PRIORITY_FAMILIES: Tuple[str, ...] = ("constraint_order", "syllogism_fol")
FAM_TO_CLUSTER: Dict[str, int] = {"constraint_order": 0, "syllogism_fol": 1}
RANDOM_10_LAYERS: List[int] = [0, 3, 4, 6, 7, 8, 17, 18, 19, 20]  # Deterministic 10-layer random/non-BPD selection


def _save_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _tokenize_train_pair(tokenizer, prompt: str, trace: str, max_target_tokens: int = 240) -> Tuple[torch.Tensor, int, int]:
    fmt = format_logic_prompt(tokenizer, prompt, disable_thinking=True)
    p_ids = tokenizer.encode(fmt, add_special_tokens=False)
    t_ids = tokenizer.encode(trace.strip(), add_special_tokens=False)[:max_target_tokens]
    eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 1
    if not t_ids or t_ids[-1] != eos_id:
        t_ids = t_ids + [eos_id]
    ids = torch.tensor([p_ids + t_ids], dtype=torch.long)
    return ids, len(p_ids), len(t_ids)


def _build_arm_install_spec(
    arm_id: str,
    family: str,
    wrapper: DissectableNanbeigeWrapper,
    theta_priors: Dict[int, Dict[str, torch.Tensor]],
    geom_priors: Optional[Dict[str, object]],
    wsvd_cache: Dict[str, torch.Tensor],
    seed: int,
) -> Dict[str, object]:
    cid = FAM_TO_CLUSTER[family]
    bpd_layers = list(V2_EXPERT_LAYERS[cid])
    th_dict = theta_priors[cid]

    if arm_id == "A":
        return {
            "selected_layers": bpd_layers,
            "ranks_by_key": None,
            "default_ranks": (16, 16),
            "alpha": 32.0,
            "adapter_mode": "loop_decoupled",
            "enable_bridge": True,
            "enable_loop1_gates": True,
            "init_bases": {k: (v, v) for k, v in th_dict.items()},
            "init_mode": "orthonormal",
            "seed": seed,
            "desc": "Theta-1B (Harrier-27B) loop-decoupled rank-16/16, BPD top-10 layers, bridge+gates",
        }
    if arm_id == "E":
        return {
            "selected_layers": bpd_layers,
            "ranks_by_key": None,
            "default_ranks": (32, 32),
            "alpha": 32.0,
            "adapter_mode": "tied",
            "enable_bridge": True,
            "enable_loop1_gates": True,
            "init_bases": None,
            "init_mode": "orthonormal",
            "seed": seed,
            "desc": "Tied rank-32 orthonormal expert adapters, BPD top-10 layers, bridge+gates (matched params)",
        }
    if arm_id == "B":
        return {
            "selected_layers": bpd_layers,
            "ranks_by_key": None,
            "default_ranks": (16, 16),
            "alpha": 32.0,
            "adapter_mode": "loop_decoupled",
            "enable_bridge": True,
            "enable_loop1_gates": True,
            "init_bases": None,
            "init_mode": "orthonormal",
            "seed": seed + 777,
            "desc": "Random orthonormal loop-decoupled rank-16/16, BPD top-10 layers, bridge+gates",
        }
    if arm_id == "C":
        bases_c = {}
        for li in bpd_layers:
            for pname in TARGET_PROJS:
                sub = "self_attn" if pname in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
                k = f"model.layers.{li}.{sub}.{pname}.weight"
                if k not in wsvd_cache:
                    wsvd_cache[k] = compute_weight_svd_right_basis(wrapper.get_linear_module(k).weight.detach(), rank=16, seed=77).cpu()
                bases_c[k] = (wsvd_cache[k], wsvd_cache[k])
        return {
            "selected_layers": bpd_layers,
            "ranks_by_key": None,
            "default_ranks": (16, 16),
            "alpha": 32.0,
            "adapter_mode": "loop_decoupled",
            "enable_bridge": True,
            "enable_loop1_gates": True,
            "init_bases": bases_c,
            "init_mode": "orthonormal",
            "seed": seed,
            "desc": "Ordinary base-weight SVD right basis loop-decoupled rank-16/16, BPD top-10 layers, bridge+gates",
        }
    if arm_id == "D":
        return {
            "selected_layers": list(RANDOM_10_LAYERS),
            "ranks_by_key": None,
            "default_ranks": (16, 16),
            "alpha": 32.0,
            "adapter_mode": "loop_decoupled",
            "enable_bridge": True,
            "enable_loop1_gates": True,
            "init_bases": None,
            "init_mode": "orthonormal",
            "seed": seed + 555,
            "desc": "Random/non-BPD 10 layers, loop-decoupled rank-16/16 random orthonormal, bridge+gates",
        }
    if arm_id == "F":
        return {
            "selected_layers": bpd_layers,
            "ranks_by_key": None,
            "default_ranks": (32, 0),
            "alpha": 32.0,
            "adapter_mode": "loop_decoupled",
            "enable_bridge": True,
            "enable_loop1_gates": True,
            "init_bases": None,
            "init_mode": "orthonormal",
            "seed": seed + 611,
            "desc": "Loop-0 only rank-32 (32, 0) random orthonormal, BPD top-10 layers, bridge+gates (matched params)",
        }
    if arm_id == "G":
        return {
            "selected_layers": bpd_layers,
            "ranks_by_key": None,
            "default_ranks": (0, 32),
            "alpha": 32.0,
            "adapter_mode": "loop_decoupled",
            "enable_bridge": True,
            "enable_loop1_gates": True,
            "init_bases": None,
            "init_mode": "orthonormal",
            "seed": seed + 622,
            "desc": "Loop-1 only rank-32 (0, 32) random orthonormal, BPD top-10 layers, bridge+gates (matched params)",
        }
    if arm_id == "H":
        return {
            "selected_layers": bpd_layers,
            "ranks_by_key": None,
            "default_ranks": (16, 16),
            "alpha": 32.0,
            "adapter_mode": "loop_decoupled",
            "enable_bridge": False,
            "enable_loop1_gates": True,
            "init_bases": {k: (v, v) for k, v in th_dict.items()},
            "init_mode": "orthonormal",
            "seed": seed,
            "desc": "Bridge-free Theta-1B loop-decoupled rank-16/16 (reduced params reported explicitly)",
        }
    if arm_id == "I_grad_fixed":
        assert geom_priors is not None and family in geom_priors, "Run Phase C before Arm I!"
        gp = geom_priors[family]
        bases_g = {k: (v0.float(), v1.float()) for k, (v0, v1) in gp["bases_by_key"].items()}
        return {
            "selected_layers": list(gp["layers"]),
            "ranks_by_key": None,
            "default_ranks": (16, 16),
            "alpha": 32.0,
            "adapter_mode": "loop_decoupled",
            "enable_bridge": True,
            "enable_loop1_gates": True,
            "init_bases": bases_g,
            "init_mode": "orthonormal",
            "seed": seed,
            "desc": "Fixed-rank (16, 16) control initialized with train-only gradient SVD right basis V_grad",
        }
    if arm_id == "I_geom":
        assert geom_priors is not None and family in geom_priors, "Run Phase C before Arm I!"
        gp = geom_priors[family]
        bases_g = {k: (v0.float(), v1.float()) for k, (v0, v1) in gp["bases_by_key"].items()}
        ranks_g = {k: (int(r[0]), int(r[1])) for k, r in gp["ranks_by_key"].items()}
        return {
            "selected_layers": list(gp["layers"]),
            "ranks_by_key": ranks_g,
            "default_ranks": (16, 16),
            "alpha": 32.0,
            "adapter_mode": "loop_decoupled",
            "enable_bridge": True,
            "enable_loop1_gates": True,
            "init_bases": bases_g,
            "init_mode": "orthonormal",
            "seed": seed,
            "desc": "Train-only geometric rank allocation (r0+r1=32 via split_rank_budget) with V_grad basis (matched params)",
        }
    raise ValueError(f"Unknown arm_id: {arm_id}")


def _train_and_eval_one(
    arm_id: str,
    family: str,
    seed: int,
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    tokenized_train_pool: Sequence[Tuple[torch.Tensor, int, int]],
    stream_indices: Sequence[int],
    eval_items: Sequence[FreshItem],
    ood_items: Sequence[FreshItem],
    eval_routed_to_expert: Sequence[bool],
    ood_routed_to_expert: Sequence[bool],
    calib_prompts: Sequence[str],
    base_calib_states: Dict[str, torch.Tensor],
    base_eval_preds: Dict[str, str],
    base_ood_preds: Dict[str, str],
    install_spec: Dict[str, object],
    n_updates: int = 80,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    max_new_tokens: int = 320,
    eval_batch_size: int = 16,
    save_ckpt_path: Optional[Path] = None,
) -> Dict[str, object]:
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.reset_peak_memory_stats()

    wrapper.gradient_checkpointing = True
    params = wrapper.install_flex_modifications(
        selected_layers=install_spec["selected_layers"],
        ranks_by_key=install_spec["ranks_by_key"],
        default_ranks=install_spec["default_ranks"],
        alpha=install_spec["alpha"],
        adapter_mode=install_spec["adapter_mode"],
        enable_bridge=install_spec["enable_bridge"],
        bridge_dim=128,
        enable_loop1_gates=install_spec["enable_loop1_gates"],
        init_bases=install_spec["init_bases"],
        init_mode=install_spec["init_mode"],
        seed=install_spec["seed"],
    )
    n_trainable = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)

    warmup = 10
    def _lr_at(step: int) -> float:
        if step < warmup:
            return lr * float(step + 1) / float(warmup)
        prog = float(step - warmup) / max(float(n_updates - warmup), 1.0)
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    wrapper.train()
    device = next(wrapper.base_model.parameters()).device
    losses: List[float] = []
    total_ctx_tokens = 0
    total_sup_tokens = 0
    ptr = 0

    t_tr0 = time.time()
    for step in range(n_updates):
        cur_lr = _lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ga in range(grad_accum):
            idx = stream_indices[ptr]
            ptr += 1
            ids_cpu, p_len, t_len = tokenized_train_pool[idx]
            ids = ids_cpu.to(device)
            total_ctx_tokens += int(ids.shape[1])
            total_sup_tokens += int(t_len)

            h_all = wrapper.forward(ids, attention_mask=None, kv_cache=None, return_hidden_only=True)
            h_sup = h_all[:, p_len - 1 : -1, :]
            t_sup = ids[:, p_len:]
            lg_sup = wrapper.base_model.lm_head(h_sup)
            loss = F.cross_entropy(lg_sup.reshape(-1, lg_sup.shape[-1]).float(), t_sup.reshape(-1)) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())
            del ids, h_all, h_sup, lg_sup, loss
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        losses.append(step_loss)
    torch.cuda.synchronize()
    train_elapsed = time.time() - t_tr0
    train_peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)

    # Measure exact delivered dose & train-only physical calibration telemetry
    wrapper.eval()
    dose = adapter_dose_report(wrapper)
    calib_st = capture_last_token_states(wrapper, tokenizer, calib_prompts, batch_size=8, disable_thinking=True)
    calib_tel = summarize_telemetry_vs_base(calib_st, base_calib_states)
    del calib_st

    if save_ckpt_path is not None:
        torch.save(wrapper.save_adapter_state_dict(), save_ckpt_path)

    # Evaluate fixed-final checkpoint on all 64 fresh family items (32 canonical + 32 paraphrase)
    t_ev0 = time.time()
    direct_outs = wrapper.generate_batched(
        tokenizer,
        [it.prompt for it in eval_items],
        max_new_tokens=max_new_tokens,
        batch_size=eval_batch_size,
        use_chat_template=True,
        disable_thinking=True,
        temperature=0.0,
    )
    # Also evaluate OOD items only if routed to this expert (else exact Base fallback!)
    ood_outs_routed: List[str] = []
    routed_ood_idxs = [i for i, flag in enumerate(ood_routed_to_expert) if flag]
    if routed_ood_idxs:
        gen_ood = wrapper.generate_batched(
            tokenizer,
            [ood_items[i].prompt for i in routed_ood_idxs],
            max_new_tokens=max_new_tokens,
            batch_size=eval_batch_size,
            use_chat_template=True,
            disable_thinking=True,
            temperature=0.0,
        )
        gen_ood_map = dict(zip(routed_ood_idxs, gen_ood))
    else:
        gen_ood_map = {}
    for i, it in enumerate(ood_items):
        ood_outs_routed.append(gen_ood_map[i] if i in gen_ood_map else base_ood_preds[it.item_id])
    eval_elapsed = time.time() - t_ev0

    # Clean up optimizer & adapters immediately
    del opt, params
    wrapper.uninstall_modifications()
    gc.collect()
    torch.cuda.empty_cache()

    # Build paired direct & conditional-on-routing ITT prediction rows
    direct_rows = []
    routed_itt_rows = []
    canon_ok, para_ok, canon_pv, para_pv = [], [], [], []
    canon_itt_ok, para_itt_ok = [], []

    for i, it in enumerate(eval_items):
        out_dir = direct_outs[i]
        pv_d = verify_proof_validity(it, out_dir)
        # Under frozen router, if routed to this expert use out_dir, else fallback to unmodified base prediction
        is_routed = bool(eval_routed_to_expert[i])
        out_itt = out_dir if is_routed else base_eval_preds[it.item_id]
        pv_itt = pv_d if is_routed else verify_proof_validity(it, out_itt)

        row_d = {
            "id": it.item_id,
            "world": it.world_id,
            "family": it.family,
            "form": it.form,
            "gold": it.answer,
            "pred": pv_d["pred"],
            "correct": bool(pv_d["answer_correct"]),
            "proof_valid": bool(pv_d["proof_valid"]),
            "routed_to_expert": is_routed,
            "output": out_dir,
        }
        row_itt = dict(row_d)
        row_itt["pred"] = pv_itt["pred"]
        row_itt["correct"] = bool(pv_itt["answer_correct"])
        row_itt["proof_valid"] = bool(pv_itt["proof_valid"])
        row_itt["output"] = out_itt

        direct_rows.append(row_d)
        routed_itt_rows.append(row_itt)
        if it.form == "canonical":
            canon_ok.append(int(pv_d["answer_correct"]))
            canon_pv.append(int(pv_d["proof_valid"]))
            canon_itt_ok.append(int(pv_itt["answer_correct"]))
        else:
            para_ok.append(int(pv_d["answer_correct"]))
            para_pv.append(int(pv_d["proof_valid"]))
            para_itt_ok.append(int(pv_itt["answer_correct"]))

    ood_ok = [int(verify_proof_validity(it, out)["answer_correct"]) for it, out in zip(ood_items, ood_outs_routed)]

    # Estimated forward+backward FLOPs for 4.17B active looped model (~6 * N_active * tokens; 2 loops -> ~8.0B effective params per token -> ~48 GFLOPs/tok)
    est_tflops = round((48e9 * total_ctx_tokens) / 1e12, 3)

    return {
        "arm": arm_id,
        "family": family,
        "seed": seed,
        "desc": install_spec["desc"],
        "selected_layers": install_spec["selected_layers"],
        "compute": {
            "n_updates": n_updates,
            "grad_accum": grad_accum,
            "batch_size": 1,
            "n_examples": n_updates * grad_accum,
            "total_context_tokens": total_ctx_tokens,
            "nonpadding_supervised_tokens": total_sup_tokens,
            "trainable_params": n_trainable,
            "estimated_fwd_bwd_tflops": est_tflops,
            "train_elapsed_s": round(train_elapsed, 2),
            "sec_per_update": round(train_elapsed / max(n_updates, 1), 3),
            "eval_elapsed_s": round(eval_elapsed, 2),
            "total_elapsed_s": round(time.time() - t0, 2),
            "peak_vram_gib": round(train_peak_gib, 3),
        },
        "train_loss": {
            "start_10": round(float(np.mean(losses[:10])), 5),
            "end_10": round(float(np.mean(losses[-10:])), 5),
        },
        "delivered_dose": dose,
        "calib_telemetry_vs_base": calib_tel,
        "metrics": {
            "direct_canonical_acc": round(float(np.mean(canon_ok)), 5),
            "direct_paraphrase_acc": round(float(np.mean(para_ok)), 5),
            "direct_combined_acc": round(float(np.mean(canon_ok + para_ok)), 5),
            "direct_canonical_pv": round(float(np.mean(canon_pv)), 5),
            "direct_paraphrase_pv": round(float(np.mean(para_pv)), 5),
            "routed_itt_canonical_acc": round(float(np.mean(canon_itt_ok)), 5),
            "routed_itt_paraphrase_acc": round(float(np.mean(para_itt_ok)), 5),
            "routed_itt_combined_acc": round(float(np.mean(canon_itt_ok + para_itt_ok)), 5),
            "router_coverage_canonical": round(float(np.mean([r["routed_to_expert"] for r in direct_rows if r["form"] == "canonical"])), 5),
            "router_coverage_paraphrase": round(float(np.mean([r["routed_to_expert"] for r in direct_rows if r["form"] == "paraphrase"])), 5),
            "ood_arith_routed_acc": round(float(np.mean(ood_ok)), 5),
        },
        "direct_rows": direct_rows,
        "routed_itt_rows": routed_itt_rows,
    }


def run_phase_b(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    fresh_path: Path,
    blocks: Sequence[int] = (1, 2, 3),
    n_updates: int = 80,
    grad_accum: int = 4,
    max_new_tokens: int = 320,
    eval_batch_size: int = 16,
    deadline_epoch: Optional[float] = None,
) -> Dict[str, object]:
    print(f"=== PHASE B: MATCHED TRAINING TOURNAMENT (blocks={list(blocks)}, updates={n_updates}) ===", flush=True)
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)

    suites = load_fresh_benchmark(fresh_path)
    hist_ds = json.loads((run02_dir / "dataset_frozen.json").read_text(encoding="utf-8"))
    v2_traces = json.loads((run02_dir / "unified_train_traces_v2.json").read_text(encoding="utf-8"))
    theta_priors = torch.load(run02_dir / "mole_theta1b_priors_harrier27b.pt", map_location="cpu", weights_only=True)
    geom_path = out_dir / "phase_c_geom_priors.pt"
    geom_priors = torch.load(geom_path, map_location="cpu", weights_only=True) if geom_path.is_file() else None
    router = load_router_from_json(run02_dir / "router_bpd_theta27b_mole_v2_nanbeige.json")

    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()

    # Pre-tokenize frozen train-only pools & capture exact Base predictions + calibration states for both priority families
    ood_items = list(suites["ood_arith"])
    ood_routes, _ = router.route(wrapper, tok, [it.prompt for it in ood_items])

    base_cache_path = out_dir / "phase_b_base_reference.json"
    if base_cache_path.is_file():
        base_ref = json.loads(base_cache_path.read_text(encoding="utf-8"))
        print("[phase_b] Loaded cached Base reference predictions for primary 2 families + OOD.", flush=True)
    else:
        print("[phase_b] Computing Base unmodified reference on 128 primary items (64 worlds x 2 forms) + 32 OOD...", flush=True)
        base_ref = {"eval_preds": {}, "ood_preds": {}, "eval_rows": {}}
        wrapper.uninstall_modifications()
        ood_outs = wrapper.generate_batched(tok, [it.prompt for it in ood_items], max_new_tokens=max_new_tokens, batch_size=eval_batch_size, disable_thinking=True, temperature=0.0)
        for it, txt in zip(ood_items, ood_outs):
            base_ref["ood_preds"][it.item_id] = txt
        for fam in PRIORITY_FAMILIES:
            f_items = [it for it in suites["dev_fresh_canonical"] + suites["dev_fresh_paraphrase"] if it.family == fam]
            f_outs = wrapper.generate_batched(tok, [it.prompt for it in f_items], max_new_tokens=max_new_tokens, batch_size=eval_batch_size, disable_thinking=True, temperature=0.0)
            rows = []
            for it, txt in zip(f_items, f_outs):
                base_ref["eval_preds"][it.item_id] = txt
                pv = verify_proof_validity(it, txt)
                rows.append({"id": it.item_id, "world": it.world_id, "family": it.family, "form": it.form, "gold": it.answer, "pred": pv["pred"], "correct": bool(pv["answer_correct"]), "proof_valid": bool(pv["proof_valid"]), "output": txt})
            base_ref["eval_rows"][fam] = rows
            c_acc = float(np.mean([r["correct"] for r in rows if r["form"] == "canonical"]))
            p_acc = float(np.mean([r["correct"] for r in rows if r["form"] == "paraphrase"]))
            print(f"  [Base {fam:18s}] canon={c_acc:.4f}, para={p_acc:.4f}", flush=True)
        _save_json(base_cache_path, base_ref)

    # Prepare per-family frozen train pool, router flags, and train-only calib states
    fam_assets: Dict[str, Dict[str, object]] = {}
    for fam in PRIORITY_FAMILIES:
        tr_rows = [r for r in hist_ds["splits"]["train"] if r["family"] == fam]
        tok_pool = [_tokenize_train_pair(tok, r["prompt"], v2_traces.get(r["item_id"], r.get("trace", ""))) for r in tr_rows]
        f_items = [it for it in suites["dev_fresh_canonical"] + suites["dev_fresh_paraphrase"] if it.family == fam]
        f_routes, _ = router.route(wrapper, tok, [it.prompt for it in f_items])
        cid = FAM_TO_CLUSTER[fam]
        calib_prompts = [it.prompt for it in suites["calib_train_only"] if it.family == fam]
        wrapper.uninstall_modifications()
        base_c_st = capture_last_token_states(wrapper, tok, calib_prompts, batch_size=8, disable_thinking=True)
        fam_assets[fam] = {
            "tok_pool": tok_pool,
            "eval_items": f_items,
            "eval_routed": [r == cid for r in f_routes],
            "ood_routed": [r == cid for r in ood_routes],
            "calib_prompts": calib_prompts,
            "base_calib_states": base_c_st,
        }

    # Build ordered execution schedule respecting matched family/seed block priority!
    schedule: List[Tuple[int, str, str, int]] = []  # (block_id, arm_id, family, seed)
    if 1 in blocks:
        for fam in PRIORITY_FAMILIES:
            for arm_id in ("A", "E", "B"):
                schedule.append((1, arm_id, fam, 30391))
    if 2 in blocks:
        for fam in PRIORITY_FAMILIES:
            for arm_id in ("A", "E", "B"):
                schedule.append((2, arm_id, fam, 30491))
    if 3 in blocks:
        ext_arms = ["C", "D", "F", "G", "H"]
        if geom_priors is not None:
            ext_arms.extend(["I_grad_fixed", "I_geom"])
        for arm_id in ext_arms:
            for fam in PRIORITY_FAMILIES:
                schedule.append((3, arm_id, fam, 30391))
    if 4 in blocks:
        # Paired second-seed (30491) replication of top basis/geometry arms (C, I_grad_fixed, I_geom)
        rep_arms = ["C"]
        if geom_priors is not None:
            rep_arms.extend(["I_grad_fixed", "I_geom"])
        for arm_id in rep_arms:
            for fam in PRIORITY_FAMILIES:
                schedule.append((4, arm_id, fam, 30491))

    # Pre-generate exact deterministic minibatch streams per (family, seed) so ALL arms share IDENTICAL streams!
    streams: Dict[Tuple[str, int], List[int]] = {}
    for fam in PRIORITY_FAMILIES:
        n_pool = len(fam_assets[fam]["tok_pool"])
        for sd in (30391, 30491):
            rng = random.Random(sd + (0 if fam == "constraint_order" else 10000))
            need = n_updates * grad_accum
            idx_list: List[int] = []
            while len(idx_list) < need:
                epoch_ord = list(range(n_pool))
                rng.shuffle(epoch_ord)
                idx_list.extend(epoch_ord)
            streams[(fam, sd)] = idx_list[:need]

    wsvd_cache: Dict[str, torch.Tensor] = {}
    completed_runs: Dict[str, Dict[str, object]] = {}
    skipped_due_to_deadline: List[str] = []

    for blk, arm_id, fam, sd in schedule:
        run_key = f"{arm_id}__{fam}__s{sd}"
        run_file = out_dir / f"phase_b_run_{run_key}.json"
        if run_file.is_file():
            cached = json.loads(run_file.read_text(encoding="utf-8"))
            completed_runs[run_key] = cached
            m = cached["metrics"]
            print(f"[phase_b] Cached {run_key:34s} | canon={m['direct_canonical_acc']:.4f} para={m['direct_paraphrase_acc']:.4f} comb={m['direct_combined_acc']:.4f}", flush=True)
            continue

        if deadline_epoch is not None and time.time() > deadline_epoch:
            skipped_due_to_deadline.append(run_key)
            print(f"[phase_b] DEADLINE REACHED — skipping {run_key} cleanly.", flush=True)
            continue

        print(f"\n--- [phase_b B{blk}] Training {run_key} (updates={n_updates}, ga={grad_accum}) ---", flush=True)
        spec = _build_arm_install_spec(arm_id, fam, wrapper, theta_priors, geom_priors, wsvd_cache, seed=sd)
        fa = fam_assets[fam]
        ckpt_p = out_dir / f"ckpt_phase_b_{run_key}.pt" if arm_id in ("A", "E", "B", "I_geom", "I_grad_fixed") and sd == 30391 else None
        res = _train_and_eval_one(
            arm_id=arm_id,
            family=fam,
            seed=sd,
            wrapper=wrapper,
            tokenizer=tok,
            tokenized_train_pool=fa["tok_pool"],
            stream_indices=streams[(fam, sd)],
            eval_items=fa["eval_items"],
            ood_items=ood_items,
            eval_routed_to_expert=fa["eval_routed"],
            ood_routed_to_expert=fa["ood_routed"],
            calib_prompts=fa["calib_prompts"],
            base_calib_states=fa["base_calib_states"],
            base_eval_preds=base_ref["eval_preds"],
            base_ood_preds=base_ref["ood_preds"],
            install_spec=spec,
            n_updates=n_updates,
            grad_accum=grad_accum,
            lr=1.5e-4,
            max_new_tokens=max_new_tokens,
            eval_batch_size=eval_batch_size,
            save_ckpt_path=ckpt_p,
        )
        _save_json(run_file, res)
        completed_runs[run_key] = res
        m = res["metrics"]
        c = res["compute"]
        print(
            f"  [DONE {run_key:30s}] canon={m['direct_canonical_acc']:.4f} para={m['direct_paraphrase_acc']:.4f} "
            f"comb={m['direct_combined_acc']:.4f} | pv_c={m['direct_canonical_pv']:.4f} | ood={m['ood_arith_routed_acc']:.4f} "
            f"| params={c['trainable_params']} tok={c['nonpadding_supervised_tokens']} {c['train_elapsed_s']}s",
            flush=True,
        )

    # Summarize all completed matched (arm, seed) blocks cleanly
    summary = {
        "phase": "Phase_B_Matched_Training_Tournament",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "recipe_label": f"matched_short_run_{n_updates}_updates_ga{grad_accum}_fixed_final",
        "priority_families": list(PRIORITY_FAMILIES),
        "n_updates": n_updates,
        "grad_accum": grad_accum,
        "skipped_due_to_deadline": skipped_due_to_deadline,
        "runs": {
            rk: {
                "arm": r["arm"],
                "family": r["family"],
                "seed": r["seed"],
                "desc": r["desc"],
                "compute": r["compute"],
                "train_loss": r["train_loss"],
                "delivered_dose": r["delivered_dose"],
                "calib_telemetry_vs_base": r["calib_telemetry_vs_base"],
                "metrics": r["metrics"],
            }
            for rk, r in sorted(completed_runs.items())
        },
        "total_elapsed_s": round(time.time() - t_all, 2),
    }
    _save_json(out_dir / "phase_b_summary.json", summary)
    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    ap.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--fresh-path", type=Path, default=DEFAULT_OUT_DIR / "fresh_worlds_frozen.json")
    ap.add_argument("--blocks", type=str, default="1,2,3")
    ap.add_argument("--n-updates", type=int, default=80)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--deadline-hours", type=float, default=6.5)
    args = ap.parse_args()
    blks = [int(x.strip()) for x in args.blocks.split(",") if x.strip()]
    dl = time.time() + args.deadline_hours * 3600.0
    run_phase_b(args.nanbeige_dir, args.run02_dir, args.out_dir, args.fresh_path, blks, args.n_updates, args.grad_accum, args.max_new_tokens, args.eval_batch_size, dl)
    print("PHASE_B_COMPLETE", flush=True)
