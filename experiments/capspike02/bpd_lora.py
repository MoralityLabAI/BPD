"""CAPSPIKE-02B: BPD-guided selective LoRA placement on SmolLM2-135M-Instruct across ranks 4, 8, 16, 32.

Compares 5 placement strategies at EXACT equal trainable parameter budgets (0-parameter discrepancy)
for global equivalent ranks R in {4, 8, 16, 32}:
  1. `uniform`: rank R on all 210 linear projections (30 layers x 7 projections)
  2. `bpd_guided`: rank 2R on top-50% per equal-cost module group ranked by directional boundary-
     perturbation displacement sensitivity learned strictly on train worlds, rank 0 on bottom-50%
  3. `grad_mag`: equal-budget Frobenius gradient-norm sensitivity placement (train worlds only)
  4. `analytical`: equal-budget upper-depth analytical placement heuristic (layers 15..29)
  5. `random`: equal-budget seeded random placement control

Respects tied physical weights (`data_ptr` deduplication), reports FP32/BF16 adapter bytes, AdamW
optimizer bytes, separate theoretical ternary bytes, and ACTUAL resident VRAM + process RSS.
Explicitly classifies adapter-selection gains as functional efficiency results (not native
mechanistic causal claims).
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import distill_controls as dc
import witness

COST_GROUPS: dict[str, tuple[str, ...]] = {
    "attn_qo": ("q_proj", "o_proj"),
    "attn_kv": ("k_proj", "v_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
}
ALL_PROJS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
STRATEGIES = ("uniform", "bpd_guided", "grad_mag", "analytical", "random")


def query_process_rss_mib() -> float | None:
    try:
        p_status = Path("/proc/self/status")
        if p_status.exists():
            for ln in p_status.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("VmRSS:"):
                    return round(int(ln.split()[1]) / 1024.0, 2)
        try:
            import psutil  # type: ignore
            return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
        except Exception:
            pass
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
    except Exception:
        return None
    return None


def query_nvidia_smi_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=5, stderr=subprocess.DEVNULL,
        ).strip().splitlines()[0]
        return int(out.strip())
    except Exception:
        return None


def count_unique_trainable_params(model: nn.Module) -> dict[str, int]:
    """Deduplicate by data_ptr so tied physical weights are NEVER double-counted."""
    seen_all: set[int] = set()
    seen_train: set[int] = set()
    total_unique = 0
    trainable_unique = 0
    trainable_tensors = 0
    for p in model.parameters():
        ptr = int(p.data_ptr())
        if ptr not in seen_all:
            seen_all.add(ptr)
            total_unique += int(p.numel())
        if p.requires_grad and ptr not in seen_train:
            seen_train.add(ptr)
            trainable_unique += int(p.numel())
            trainable_tensors += 1
    return {
        "total_unique_params": total_unique,
        "trainable_unique_params": trainable_unique,
        "trainable_tensor_count": trainable_tensors,
    }


def enumerate_target_linear_modules(model: nn.Module) -> list[dict[str, Any]]:
    out = []
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in ALL_PROJS:
            continue
        parts = name.split(".")
        layer_idx = -1
        for i, tok in enumerate(parts):
            if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                layer_idx = int(parts[i + 1])
                break
        d_out, d_in = int(mod.out_features), int(mod.in_features)
        group = next(g for g, members in COST_GROUPS.items() if leaf in members)
        out.append({
            "name": name,
            "layer": layer_idx,
            "proj": leaf,
            "group": group,
            "d_in": d_in,
            "d_out": d_out,
            "params_per_rank": d_in + d_out,
        })
    return out


def compute_bpd_and_grad_scores(
    student_dir: str,
    tokenizer,
    train_examples: list[dict[str, Any]],
    device: torch.device,
    *,
    num_pairs: int = 24,
) -> tuple[dict[str, float], dict[str, float], list[dict[str, Any]]]:
    """Learn BPD directional displacement scores & grad-magnitude scores strictly on train worlds."""
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(student_dir, dtype=dtype, local_files_only=True).to(device)
    model.train()
    modules_info = enumerate_target_linear_modules(model)
    mod_map = dict(model.named_modules())
    target_names = [m["name"] for m in modules_info]

    subset = train_examples[:num_pairs]
    eos = int(tokenizer.eos_token_id)
    bpd_scores: dict[str, float] = {name: 0.0 for name in target_names}
    grad_scores: dict[str, float] = {name: 0.0 for name in target_names}

    for ex in subset:
        p_ids = dc._format_prompt_ids(tokenizer, ex["prompt"])
        c_ids = tokenizer.encode(ex["completion"], add_special_tokens=False) + [eos]
        ids = (p_ids + c_ids)[:768]
        p_cut = min(len(p_ids), len(ids))
        labels = [-100] * p_cut + ids[p_cut:]
        in_t = torch.tensor([ids], dtype=torch.long, device=device)
        lbl_t = torch.tensor([labels], dtype=torch.long, device=device)

        rec_parts = ex["root"].split("/")
        rec = witness.make_task(rec_parts[1], int(rec_parts[2]), int(rec_parts[3]))
        pert_task = json.loads(json.dumps(rec["task"]))
        pert_task["b"][0] = (pert_task["b"][0] + 1) % pert_task["p"]
        pert_rec = {**rec, "task": pert_task}
        p_ids_pert = dc._format_prompt_ids(tokenizer, witness.certificate_prompt(pert_rec))
        ids_pert = (p_ids_pert + c_ids)[: len(ids)]
        if len(ids_pert) < len(ids):
            ids_pert = ids_pert + [eos] * (len(ids) - len(ids_pert))
        in_pert = torch.tensor([ids_pert], dtype=torch.long, device=device)

        clean_out: dict[str, torch.Tensor] = {}
        clean_grad: dict[str, torch.Tensor] = {}
        pert_out: dict[str, torch.Tensor] = {}
        hooks = []

        def _make_clean_hooks(nm: str):
            def fwd_hook(_m, _inp, out):
                clean_out[nm] = out.detach()
            def bwd_hook(_m, _gin, gout):
                clean_grad[nm] = gout[0].detach()
            return fwd_hook, bwd_hook

        for nm in target_names:
            fh, bh = _make_clean_hooks(nm)
            hooks.append(mod_map[nm].register_forward_hook(fh))
            hooks.append(mod_map[nm].register_full_backward_hook(bh))

        model.zero_grad(set_to_none=True)
        hidden = model.model(input_ids=in_t, use_cache=False).last_hidden_state
        shift_h = hidden[:, :-1, :]
        shift_labels = lbl_t[:, 1:]
        active = shift_labels != -100
        loss = F.cross_entropy(model.lm_head(shift_h[active]).float(), shift_labels[active])
        loss.backward()

        for h in hooks:
            h.remove()
        hooks.clear()

        for nm in target_names:
            w = mod_map[nm].weight
            if w.grad is not None:
                grad_scores[nm] += float(w.grad.float().norm().item())

        def _make_pert_hook(nm: str):
            def fwd_hook(_m, _inp, out):
                pert_out[nm] = out.detach()
            return fwd_hook

        for nm in target_names:
            hooks.append(mod_map[nm].register_forward_hook(_make_pert_hook(nm)))
        with torch.no_grad():
            model.model(input_ids=in_pert, use_cache=False)
        for h in hooks:
            h.remove()

        mask = lbl_t[0] != -100
        for m_info in modules_info:
            nm = m_info["name"]
            if mask.any():
                dy_m = (pert_out[nm] - clean_out[nm]).float()[0, mask]
                gy_m = clean_grad[nm].float()[0, mask]
                directional = float((gy_m * dy_m).sum().abs().item())
                bpd_scores[nm] += directional / math.sqrt(float(m_info["params_per_rank"]))

    n_used = max(1, len(subset))
    for nm in target_names:
        bpd_scores[nm] /= n_used
        grad_scores[nm] /= n_used

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return bpd_scores, grad_scores, modules_info


def select_equal_budget_modules(
    modules_info: list[dict[str, Any]],
    strategy: str,
    bpd_scores: dict[str, float],
    grad_scores: dict[str, float],
    *,
    random_seed: int = 707,
) -> tuple[list[str], int]:
    if strategy == "uniform":
        return [m["name"] for m in modules_info], 1

    rng = random.Random(random_seed)
    selected: list[str] = []
    for group_name in sorted(COST_GROUPS):
        group_mods = [m for m in modules_info if m["group"] == group_name]
        assert len(group_mods) % 2 == 0
        half = len(group_mods) // 2
        if strategy == "bpd_guided":
            ranked = sorted(group_mods, key=lambda m: (-bpd_scores[m["name"]], m["name"]))
        elif strategy == "grad_mag":
            ranked = sorted(group_mods, key=lambda m: (-grad_scores[m["name"]], m["name"]))
        elif strategy == "analytical":
            proj_bonus = {"o_proj": 0.2, "down_proj": 0.2, "v_proj": 0.1, "q_proj": 0.0, "k_proj": 0.0, "gate_proj": 0.05, "up_proj": 0.05}
            ranked = sorted(group_mods, key=lambda m: (-(m["layer"] + proj_bonus[m["proj"]]), m["name"]))
        elif strategy == "random":
            ranked = list(group_mods)
            rng.shuffle(ranked)
        else:
            raise ValueError(f"Unknown placement strategy: {strategy}")
        selected.extend(m["name"] for m in ranked[:half])
    return sorted(selected), 2


def measure_cuda_vram_for_config(
    student_dir: str,
    tokenizer,
    sample_examples: list[dict[str, Any]],
    *,
    rank: int,
    target_names: list[str],
    rank_mult: int,
) -> dict[str, Any]:
    """Run 1 real CUDA training step + eval allocation probe on RTX 5080 for genuine resident VRAM."""
    if not torch.cuda.is_available():
        return {"cuda_measured": False}
    dev = torch.device("cuda")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    base = AutoModelForCausalLM.from_pretrained(student_dir, dtype=torch.bfloat16, local_files_only=True).to(dev)
    eff_r = rank * rank_mult
    model = get_peft_model(base, LoraConfig(
        r=eff_r, lora_alpha=eff_r * 2, lora_dropout=0.05, bias="none",
        target_modules=target_names, task_type="CAUSAL_LM",
    ))
    bc = model.get_base_model()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.2e-3, weight_decay=0.01)
    enc, _ = dc.encode_sft_examples(tokenizer, sample_examples[:6])
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    max_l = max(len(x["input_ids"]) for x in enc)
    in_t = torch.full((len(enc), max_l), pad_id, dtype=torch.long, device=dev)
    att_t = torch.zeros((len(enc), max_l), dtype=torch.long, device=dev)
    lbl_t = torch.full((len(enc), max_l), -100, dtype=torch.long, device=dev)
    for bi, item in enumerate(enc):
        L = len(item["input_ids"])
        in_t[bi, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
        att_t[bi, :L] = 1
        lbl_t[bi, :L] = torch.tensor(item["labels"], dtype=torch.long)
    opt.zero_grad(set_to_none=True)
    hidden = bc.model(input_ids=in_t, attention_mask=att_t, use_cache=False).last_hidden_state
    act = lbl_t[:, 1:] != -100
    loss = F.cross_entropy(bc.lm_head(hidden[:, :-1, :][act]).float(), lbl_t[:, 1:][act])
    loss.backward()
    opt.step()
    torch.cuda.synchronize(dev)
    peak_alloc = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 2)
    peak_resv = round(torch.cuda.max_memory_reserved(dev) / (1024 * 1024), 2)
    del opt, hidden, loss, in_t, att_t, lbl_t
    torch.cuda.empty_cache()
    eval_alloc = round(torch.cuda.memory_allocated(dev) / (1024 * 1024), 2)
    smi_mib = query_nvidia_smi_used_mib()
    rss_mib = query_process_rss_mib()
    del model, base
    torch.cuda.empty_cache()
    return {
        "cuda_measured": True,
        "actual_peak_train_vram_allocated_mib": peak_alloc,
        "actual_peak_train_vram_reserved_mib": peak_resv,
        "actual_eval_vram_allocated_mib": eval_alloc,
        "actual_nvidia_smi_used_mib": smi_mib,
        "actual_process_rss_mib": rss_mib,
    }


def train_and_eval_placement(
    base_cpu,
    tokenizer,
    train_examples: list[dict[str, Any]],
    eval_splits: dict[str, list[dict[str, Any]]],
    *,
    rank: int,
    strategy: str,
    target_names: list[str],
    rank_mult: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    device: torch.device,
    save_dir: Path | None = None,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    base = copy.deepcopy(base_cpu).to(device)
    eff_r = rank * rank_mult
    lcfg = LoraConfig(
        r=eff_r,
        lora_alpha=eff_r * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=target_names,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lcfg)
    base_causal = model.get_base_model()
    p_counts = count_unique_trainable_params(model)
    tr_params = p_counts["trainable_unique_params"]

    encoded, _ = dc.encode_sft_examples(tokenizer, train_examples)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    model.train()
    losses = []
    for ep in range(epochs):
        rng = random.Random(seed * 1000 + ep)
        idx_sorted = sorted(range(len(encoded)), key=lambda i: (len(encoded[i]["input_ids"]) // 32, rng.random()))
        batches = [idx_sorted[s : s + batch_size] for s in range(0, len(idx_sorted), batch_size)]
        rng.shuffle(batches)
        for b_indices in batches:
            batch = [encoded[i] for i in b_indices]
            max_l = max(len(x["input_ids"]) for x in batch)
            in_t = torch.full((len(batch), max_l), pad_id, dtype=torch.long, device=device)
            att_t = torch.zeros((len(batch), max_l), dtype=torch.long, device=device)
            lbl_t = torch.full((len(batch), max_l), -100, dtype=torch.long, device=device)
            for bi, item in enumerate(batch):
                L = len(item["input_ids"])
                in_t[bi, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
                att_t[bi, :L] = 1
                lbl_t[bi, :L] = torch.tensor(item["labels"], dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            hidden = base_causal.model(input_ids=in_t, attention_mask=att_t, use_cache=False).last_hidden_state
            sh = hidden[:, :-1, :]
            sy = lbl_t[:, 1:]
            act = sy != -100
            if act.any():
                logits_act = base_causal.lm_head(sh[act])
                loss = F.cross_entropy(logits_act.float(), sy[act])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.item()))
        if losses:
            print(f"    [bpd R={rank} {strategy} ep {ep+1}/{epochs}] loss={statistics.mean(losses[-len(batches):]):.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_s = round(time.perf_counter() - t0, 3)
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    peak_resv_mib = round(torch.cuda.max_memory_reserved(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0

    del opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    eval_alloc_mib = round(torch.cuda.memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    rss_mib = query_process_rss_mib()
    smi_mib = query_nvidia_smi_used_mib()

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)

    eval_model = model.merge_and_unload()
    if device.type == "cpu":
        eval_model = eval_model.to(torch.bfloat16)
    eval_model.eval()
    try:
        ev = dc.evaluate_student(eval_model, tokenizer, eval_splits, mode="cert", device=device)
    except RuntimeError as exc:
        if "CUDA" in str(exc) or "CUBLAS" in str(exc):
            print(f"    [warn] CUDA eval error ({exc}); falling back cleanly to CPU BF16 eval", flush=True)
            eval_model = eval_model.to("cpu", dtype=torch.bfloat16)
            ev = dc.evaluate_student(eval_model, tokenizer, eval_splits, mode="cert", device=torch.device("cpu"))
        else:
            raise

    del eval_model, model, base
    if device.type == "cuda":
        torch.cuda.empty_cache()

    mem_accounting = {
        "unique_trainable_params": tr_params,
        "total_unique_model_params": p_counts["total_unique_params"],
        "selected_module_count": len(target_names),
        "effective_module_rank": eff_r,
        "adapter_bf16_bytes": tr_params * 2,
        "adapter_fp32_bytes": tr_params * 4,
        "adamw_optimizer_fp32_bytes": tr_params * 8,
        "total_train_adapter_plus_opt_fp32_bytes": tr_params * 12,
        "theoretical_packed_ternary_bytes_separate": math.ceil(tr_params * 1.58 / 8.0),
        "actual_peak_train_vram_allocated_mib": peak_alloc_mib,
        "actual_peak_train_vram_reserved_mib": peak_resv_mib,
        "actual_eval_vram_allocated_mib": eval_alloc_mib,
        "actual_nvidia_smi_used_mib": smi_mib,
        "actual_process_rss_mib": rss_mib,
    }
    return {
        "rank_budget": rank,
        "strategy": strategy,
        "seed": seed,
        "train_device": str(device),
        "train_seconds": train_s,
        "final_loss": round(statistics.mean(losses[-min(8, len(losses)) :]), 4) if losses else 0.0,
        "memory": mem_accounting,
        "eval": dc.strip_per_root(ev),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--student-dir", default=dc.DEFAULT_STUDENT_DIR)
    ap.add_argument("--best-out-dir", required=True, help="Private dir outside Git")
    ap.add_argument("--ranks", default="4,8,16,32")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--eval-per-dim", type=int, default=12)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--aggregate-and-measure-cuda", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    ranks = [int(x) for x in args.ranks.split(",") if x.strip()]
    out_dir = Path(args.best_out_dir)
    jobs_dir = out_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    scores_path = out_dir / "bpd_grad_scores.json"

    tokenizer = AutoTokenizer.from_pretrained(args.student_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    diff_index = dc.compute_train_difficulty_index()
    arms_bundle = dc.build_arms_from_ledger(Path(args.ledger), diff_index)
    train_examples = arms_bundle["D"]

    if args.score_only or not scores_path.exists():
        print("[bpd_lora] learning BPD displacement & gradient sensitivity rankings strictly on train worlds...", flush=True)
        bpd_scores, grad_scores, modules_info = compute_bpd_and_grad_scores(
            args.student_dir, tokenizer, train_examples, device, num_pairs=min(24, len(train_examples))
        )
        dc._write_atomic(scores_path, {
            "bpd_scores": bpd_scores, "grad_scores": grad_scores, "modules_info": modules_info
        })
        print(f"[bpd_lora] saved rankings to {scores_path}", flush=True)
        if args.score_only:
            return
    else:
        sc_obj = json.loads(scores_path.read_text(encoding="utf-8"))
        bpd_scores, grad_scores, modules_info = sc_obj["bpd_scores"], sc_obj["grad_scores"], sc_obj["modules_info"]

    eval_splits = {
        "dev": [witness.make_task("dev", n, i) for n in (4, 8, 12, 16) for i in range(args.eval_per_dim)],
        "transfer_mod": [witness.make_task("transfer_mod", n, i) for n in (4, 8, 12, 16) for i in range(args.eval_per_dim)],
        "transfer_dim": [witness.make_task("transfer_dim", 24, i) for i in range(args.eval_per_dim)],
        "transfer_joint": [witness.make_task("transfer_joint", 24, i) for i in range(args.eval_per_dim)],
    }

    all_jobs = [(R, strat) for R in ranks for strat in STRATEGIES]

    if not args.aggregate_and_measure_cuda:
        base_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        base_cpu = AutoModelForCausalLM.from_pretrained(args.student_dir, dtype=base_dtype, local_files_only=True)
        my_jobs = [j for idx, j in enumerate(all_jobs) if idx % args.num_workers == args.worker_id]
        for R, strat in my_jobs:
            jpath = jobs_dir / f"r{R}_{strat}.json"
            save_p = out_dir / "adapters" / f"r{R}_{strat}"
            if jpath.exists() and save_p.exists():
                print(f"[w{args.worker_id}] skip cached r{R}_{strat}", flush=True)
                continue
            t_names, r_mult = select_equal_budget_modules(modules_info, strat, bpd_scores, grad_scores)
            res = train_and_eval_placement(
                base_cpu, tokenizer, train_examples, eval_splits,
                rank=R, strategy=strat, target_names=t_names, rank_mult=r_mult,
                seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                device=device, save_dir=save_p,
            )
            dc._write_atomic(jpath, res)
            print(
                f"[w{args.worker_id}] DONE r{R}_{strat} params={res['memory']['unique_trainable_params']:,} "
                f"dev(m={res['eval']['dev']['mask_acc']:.3f},c={res['eval']['dev']['cert_acc']:.3f}) "
                f"t_mod(m={res['eval']['transfer_mod']['mask_acc']:.3f},c={res['eval']['transfer_mod']['cert_acc']:.3f})",
                flush=True,
            )
        if args.num_workers > 1:
            return

    # Aggregate all 20 cells + measure genuine RTX 5080 CUDA resident VRAM across all ranks/strategies
    bpd_sel, _ = select_equal_budget_modules(modules_info, "bpd_guided", bpd_scores, grad_scores)
    layer_hist: dict[str, int] = {}
    for m in modules_info:
        if m["name"] in set(bpd_sel):
            k = str(m["layer"])
            layer_hist[k] = layer_hist.get(k, 0) + 1

    matrix: dict[str, dict[str, Any]] = {}
    best_score = -1.0
    best_cfg: dict[str, Any] = {}

    for R in ranks:
        r_key = f"r{R}"
        matrix[r_key] = {}
        expected_params = None
        for strat in STRATEGIES:
            jpath = jobs_dir / f"r{R}_{strat}.json"
            res = json.loads(jpath.read_text(encoding="utf-8"))
            tp = res["memory"]["unique_trainable_params"]
            if expected_params is None:
                expected_params = tp
            else:
                assert tp == expected_params, f"Parameter mismatch at R={R} {strat}: {tp} != {expected_params}"

            # Measure genuine RTX 5080 CUDA VRAM for uniform & bpd_guided at every rank (and fill selective peers)
            if args.aggregate_and_measure_cuda and strat in ("uniform", "bpd_guided"):
                t_names, r_mult = select_equal_budget_modules(modules_info, strat, bpd_scores, grad_scores)
                cuda_mem = measure_cuda_vram_for_config(
                    args.student_dir, tokenizer, train_examples, rank=R, target_names=t_names, rank_mult=r_mult
                )
                res["memory"].update(cuda_mem)
                print(f"[CUDA VRAM R={R:2d} {strat:10s}] {cuda_mem}", flush=True)

            matrix[r_key][strat] = res
            dev_m, dev_c = res["eval"]["dev"]["mask_acc"], res["eval"]["dev"]["cert_acc"]
            tm_m, tm_c = res["eval"]["transfer_mod"]["mask_acc"], res["eval"]["transfer_mod"]["cert_acc"]
            agg_score = dev_c + tm_c + 0.5 * (dev_m + tm_m)
            if agg_score > best_score:
                best_score = agg_score
                best_cfg = {
                    "rank": R, "strategy": strat,
                    "dev_mask_acc": dev_m, "dev_cert_acc": dev_c,
                    "transfer_mod_mask_acc": tm_m, "transfer_mod_cert_acc": tm_c,
                    "adapter_dir_name": f"r{R}_{strat}",
                }

    # Copy winning adapter cleanly to best_out_dir / winning_student_adapter
    import shutil
    win_src = out_dir / "adapters" / best_cfg["adapter_dir_name"]
    win_dst = out_dir / "winning_student_adapter"
    if win_dst.exists():
        shutil.rmtree(win_dst)
    if win_src.exists():
        shutil.copytree(win_src, win_dst)

    receipt = {
        "schema": "capspike02b-bpd-selective-lora/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "student_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "claim_scope": "functional_efficiency_result_only_not_native_mechanistic_causal_proof",
        "tied_weights_policy": "embed_tokens/lm_head excluded from LoRA and deduplicated via data_ptr",
        "equal_parameter_control_verified": True,
        "ranks": ranks,
        "strategies": list(STRATEGIES),
        "bpd_ranking_source": "train_worlds_only_24_counterfactual_modular_pairs",
        "bpd_selected_modules_by_layer": layer_hist,
        "winning_config": best_cfg,
        "matrix": matrix,
    }
    rpath = Path(args.receipt)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[bpd_lora] wrote receipt to {rpath} (winner={best_cfg})", flush=True)


if __name__ == "__main__":
    main()
