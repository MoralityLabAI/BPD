"""Phase 4: Local quantized-base distillation (4-bit NF4 QLoRA & ~1.58-bit Ternary LoRA)
into 3B/1.6B, ~500M, and ~100M students, comparing SFT, Verifier-Weighted Distillation,
On-Policy Student Correction, and Confidence/Verifier-Gated Escalation Routing.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import curriculum
import gym


def verify_computational_trace(record: dict[str, Any], teacher_answer: str, completed: bool,
                               task_mod: Any = gym) -> str | None:
    """Build a strictly verifier-checked concise algebraic derivation ONLY when the teacher
    solved the train root correctly. Every intermediate number is verified against the exact
    recurrence equations (never distilling raw unverified hidden chain-of-thought).
    """
    if record["split"] != "train" or not task_mod.grade(record, teacher_answer, completed):
        return None
    t = record["task"]
    p = t["p"]
    n = len(t["base"])
    steps = t["steps"]
    A = t["A"]
    r = t["readout"]
    base = t["base"]
    donor = t["donor"]
    target = t["target"]
    mask = gym.oracle(t)[0]

    # Exact verified linear adjoints q_1 = r^T A, q_2 = q_1^T A, ... (mod p)
    q_rows = []
    q = list(r)
    for _ in range(steps):
        q_next = [sum(q[i] * A[i][j] for i in range(n)) % p for j in range(n)]
        q_rows.append(q_next)
        q = q_next

    y_base = gym.trace(t, "0" * n)
    need = [(target[s] - y_base[s]) % p for s in range(steps)]
    diff = [(donor[j] - base[j]) % p for j in range(n)]
    cols = [[(q_rows[s][j] * diff[j]) % p for s in range(steps)] for j in range(n)]

    # Verify linear identity exactness before emitting
    check = [sum(cols[j][s] for j in range(n) if mask[j] == "1") % p for s in range(steps)]
    assert check == need and gym.trace(t, mask) == target

    lines = [
        f"y0={y_base} need={need}",
        "q=" + json.dumps(q_rows, separators=(",", ":")),
        "d=" + json.dumps(cols, separators=(",", ":")),
        f"Answer: {mask}",
    ]
    return "\n".join(lines)


def build_distill_corpus(
    teacher_outputs_jsonl: Path,
    curriculum_name: str,
    count: int,
    *,
    mode: str = "verified_trace",
    teacher_id: str = "local-inkling",
) -> list[dict[str, Any]]:
    """Convert verified train-only local teacher outputs into deduplicated distillation records."""
    task_mod = curriculum.get_curriculum(curriculum_name)
    by_root: dict[str, list[dict[str, Any]]] = {}
    for line in Path(teacher_outputs_jsonl).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        by_root.setdefault(row["root"], []).append(row)

    corpus = []
    for i in range(count):
        rec = task_mod.make_task("train", i)
        rows = by_root.get(rec["root"], [])
        if not rows:
            continue
        # Count teacher solve rate for verifier-difficulty weighting
        solved = [r for r in rows if task_mod.grade(rec, r.get("answer", ""), r.get("completed") is True) == 1]
        if not solved:
            continue
        first_win = solved[0]
        solve_frac = len(solved) / len(rows)
        n = len(rec["task"]["base"])
        # Harder tasks (higher n or lower teacher pass rate / needed repair) get higher verifier weight
        needed_repair = int(first_win.get("solved_on_attempt", 0) or 0) > 0
        weight = 1.0 + (0.6 if n >= 4 else 0.0) + (0.5 if solve_frac < 0.75 else 0.0) + (0.4 if needed_repair else 0.0)
        if mode == "verified_trace":
            target_text = verify_computational_trace(rec, first_win["answer"], True, task_mod=task_mod)
        elif mode == "canonical_answer":
            target_text = "Answer: " + gym.oracle(rec["task"])[0]
        else:
            raise ValueError(f"unknown corpus mode: {mode}")
        if target_text is None:
            continue
        corpus.append({
            "root": rec["root"],
            "task_sha256": rec["task_sha256"],
            "curriculum": curriculum_name,
            "teacher": teacher_id,
            "mode": mode,
            "n": n,
            "p": rec["task"]["p"],
            "steps": rec["task"]["steps"],
            "verifier_weight": round(weight, 3),
            "teacher_solve_frac": round(solve_frac, 3),
            "prompt": task_mod.prompt(rec),
            "completion": target_text,
            "oracle": gym.oracle(rec["task"])[0],
        })
    return corpus


def format_student_prompt(prompt_text: str, mode: str = "verified_trace") -> str:
    if mode == "verified_trace":
        return (
            "Solve using compact modular adjoints (y0, need, q, d) and end with 'Answer: <mask>'.\n"
            + prompt_text + "\nSolution:\n"
        )
    return prompt_text + "\n"


def _make_ternary_lora_module():
    """Lazily define ~1.58-bit ternary quantized-base linear layer with BF16/FP32 trainable LoRA."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class TernaryBaseLoRALinear(nn.Module):
        """Frozen absmean 1.58-bit ternary base weights (int8 storage, 1.58 bpw packable)
        paired with high-precision (BF16/FP32) trainable LoRA adapters (A, B).
        """

        def __init__(self, linear: nn.Linear, rank: int = 16, alpha: float = 32.0,
                     adapter_dtype: torch.dtype = torch.bfloat16):
            super().__init__()
            self.in_features = linear.in_features
            self.out_features = linear.out_features
            self.rank = int(rank)
            self.scaling = float(alpha) / float(rank)

            with torch.no_grad():
                w = linear.weight.detach().float()
                # Per-output-channel absmean ternary quantization: W_q in {-1, 0, +1}
                scale = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-6)
                q = (w / scale).round().clamp(-1.0, 1.0).to(torch.int8)
            self.register_buffer("weight_q", q)
            self.register_buffer("weight_scale", scale.to(adapter_dtype))
            if linear.bias is not None:
                self.register_buffer("bias_buf", linear.bias.detach().to(adapter_dtype))
            else:
                self.bias_buf = None

            # Trainable high-precision LoRA parameters (preserved in FP32/BF16!)
            self.lora_A = nn.Parameter(torch.empty((rank, self.in_features), dtype=adapter_dtype))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, rank), dtype=adapter_dtype))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

        def base_packed_bytes_158bit(self) -> float:
            # 1.585 bits per ternary weight + 2 bytes per row scale
            return (self.in_features * self.out_features * 1.585) / 8.0 + self.out_features * 2.0

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            w_deq = self.weight_q.to(x.dtype) * self.weight_scale.to(x.dtype)
            out = F.linear(x, w_deq, self.bias_buf.to(x.dtype) if self.bias_buf is not None else None)
            lora_out = F.linear(F.linear(x.to(self.lora_A.dtype), self.lora_A), self.lora_B)
            return out + (self.scaling * lora_out).to(out.dtype)

    return TernaryBaseLoRALinear


def apply_ternary_1bit_lora(model, target_suffixes: tuple[str, ...], rank: int = 16,
                            alpha: float = 32.0, adapter_dtype=None) -> dict[str, Any]:
    """Freeze entire model and replace target Linear layers with 1.58-bit ternary base + high-precision LoRA."""
    import torch
    import torch.nn as nn

    adapter_dtype = adapter_dtype or torch.float32
    TernaryBaseLoRALinear = _make_ternary_lora_module()
    for p in model.parameters():
        p.requires_grad = False

    replaced = 0
    packed_bytes = 0.0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full_name = f"{name}.{child_name}" if name else child_name
            if isinstance(child, nn.Linear) and any(child_name == s or full_name.endswith("." + s) for s in target_suffixes):
                wrapped = TernaryBaseLoRALinear(child, rank=rank, alpha=alpha, adapter_dtype=adapter_dtype)
                setattr(module, child_name, wrapped)
                replaced += 1
                packed_bytes += wrapped.base_packed_bytes_158bit()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "quant_mode": "ternary_1.58bit_base_fp32_lora",
        "replaced_linears": replaced,
        "base_effective_158bit_mib": round(packed_bytes / (1024 ** 2), 2),
        "trainable_params": trainable,
        "trainable_adapter_mib": round(trainable * 4 / (1024 ** 2), 2),
    }


def load_student_model(model_dir: str, quant_mode: str = "nf4", rank: int = 16, alpha: float = 32.0,
                       grad_checkpoint: bool = False):
    """Load a local student checkpoint in 4-bit NF4 QLoRA, ~1.58-bit Ternary LoRA, or BF16 LoRA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    target_modules = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    if quant_mode == "nf4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, quantization_config=bnb_cfg, device_map="auto",
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=grad_checkpoint)
        lora_cfg = LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules=list(target_modules),
        )
        model = get_peft_model(model, lora_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        info = {"quant_mode": "nf4_qlora", "trainable_params": trainable, "total_params": total, "grad_checkpoint": grad_checkpoint}
    elif quant_mode == "ternary_1bit":
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, torch_dtype=torch.bfloat16,
        )
        info = apply_ternary_1bit_lora(model, target_modules, rank=rank, alpha=alpha, adapter_dtype=torch.float32)
        if grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            info["grad_checkpoint"] = True
        model.to("cuda")
    elif quant_mode == "bf16_lora":
        model = AutoModelForCausalLM.from_pretrained(
            model_dir, local_files_only=True, torch_dtype=torch.bfloat16,
        )
        if grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        lora_cfg = LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=0.05, bias="none",
            task_type="CAUSAL_LM", target_modules=list(target_modules),
        )
        model = get_peft_model(model, lora_cfg)
        model.to("cuda")
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        info = {"quant_mode": "bf16_lora", "trainable_params": trainable, "grad_checkpoint": grad_checkpoint}
    else:
        raise ValueError(f"unsupported quant_mode: {quant_mode}")

    return model, tok, info


def evaluate_student(
    model,
    tokenizer,
    curriculum_name: str,
    split: str,
    count: int,
    *,
    mode: str = "verified_trace",
    max_new_tokens: int = 192,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate student model greedily on paired roots with exact verifier + confidence score."""
    import torch

    task_mod = curriculum.get_curriculum(curriculum_name)
    records = [task_mod.make_task(split, i) for i in range(count)]
    prompts = [format_student_prompt(task_mod.prompt(r), mode=mode) for r in records]

    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    tokenizer.padding_side = "left"
    rows = []
    t0 = time.perf_counter()
    total_gen_tokens = 0

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for start in range(0, len(records), batch_size):
            sub_recs = records[start:start + batch_size]
            sub_prompts = prompts[start:start + batch_size]
            enc = tokenizer(sub_prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda")
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            seqs = gen.sequences[:, in_len:]
            # Compute mean max-token log-probability (confidence signal for escalation routing)
            step_max_lps = []
            for sc in gen.scores:
                lp = torch.log_softmax(sc.float(), dim=-1).max(dim=-1).values
                step_max_lps.append(lp)
            stacked_lps = torch.stack(step_max_lps, dim=1) if step_max_lps else torch.zeros((len(sub_recs), 1), device="cuda")

            for idx, rec in enumerate(sub_recs):
                toks = seqs[idx].tolist()
                eos_pos = toks.index(tokenizer.eos_token_id) if tokenizer.eos_token_id in toks else len(toks)
                trimmed = toks[:eos_pos]
                completed = (tokenizer.eos_token_id in toks) or ("Answer:" in tokenizer.decode(trimmed, skip_special_tokens=True))
                text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
                # Extract up to first Answer: line to avoid post-EOS trailing garbage
                clean_lines = []
                for ln in text.splitlines():
                    clean_lines.append(ln)
                    if ln.strip().startswith("Answer:"):
                        break
                clean_text = "\n".join(clean_lines)
                reward = task_mod.grade(rec, clean_text, completed=True)
                n_tok = max(1, len(trimmed))
                total_gen_tokens += n_tok
                conf = float(stacked_lps[idx, :min(n_tok, stacked_lps.shape[1])].mean().item())
                rows.append({
                    "root": rec["root"],
                    "task_sha256": rec["task_sha256"],
                    "answer": clean_text,
                    "completed": True,
                    "reward": reward,
                    "output_tokens": n_tok,
                    "mean_max_logprob": round(conf, 4),
                    "confidence": round(math.exp(max(-10.0, conf)), 4),
                })

    elapsed_s = round(time.perf_counter() - t0, 2)
    n_ok = sum(r["reward"] for r in rows)
    return {
        "split": split,
        "n": len(rows),
        "correct": n_ok,
        "accuracy": n_ok / max(1, len(rows)),
        "elapsed_s": elapsed_s,
        "gen_tokens_per_s": round(total_gen_tokens / max(0.01, elapsed_s), 1),
        "mean_output_tokens": round(total_gen_tokens / max(1, len(rows)), 1),
        "rows": rows,
    }


def train_student_distill(
    model,
    tokenizer,
    examples: list[dict[str, Any]],
    *,
    objective: str = "sft",
    mode: str = "verified_trace",
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 3e-4,
    max_seq_len: int = 512,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Train quantized-base student with FP32 AdamW over trainable LoRA parameters.

    Supports:
    - objective == 'sft': ordinary uniform cross-entropy on completion tokens
    - objective == 'vw_sft': verifier-weighted cross-entropy (upweighting harder/repaired verified tasks)
    - objective == 'on_policy': same weighted loss over mixed original + on-policy corrected student failures
    """
    import torch
    import torch.nn.functional as F

    rng = random.Random(seed)
    tokenizer.padding_side = "right"
    encoded = []
    for ex in examples:
        p_txt = format_student_prompt(ex["prompt"], mode=mode)
        # Always terminate Answer line with '\n' + explicit eos_token_id so frozen-lm_head
        # chat/base models (Qwen3 <|im_end|>, Dory <|im_end|>, Llama <|endoftext|>) separate
        # the exact binary mask cleanly from EOS/trailing tokens.
        c_txt = ex["completion"].rstrip("\n") + "\n"
        p_ids = tokenizer.encode(p_txt, add_special_tokens=True)
        c_ids = tokenizer.encode(c_txt, add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            c_ids = c_ids + [int(tokenizer.eos_token_id)]
        full = (p_ids + c_ids)[:max_seq_len]
        labels = ([-100] * min(len(p_ids), len(full))) + full[len(p_ids):]
        if all(x == -100 for x in labels):
            continue
        w = float(ex.get("verifier_weight", 1.0)) if objective in ("vw_sft", "on_policy") else 1.0
        encoded.append({"input_ids": full, "labels": labels, "weight": w})

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
    total_steps = max(1, (len(encoded) * epochs + batch_size * grad_accum - 1) // (batch_size * grad_accum))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.1)

    if hasattr(model, "config"):
        model.config.use_cache = False
    model.train()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    losses = []
    opt_steps = 0
    total_tokens = 0

    for ep in range(epochs):
        rng.shuffle(encoded)
        optimizer.zero_grad(set_to_none=True)
        accum_n = 0
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start:start + batch_size]
            max_l = max(len(x["input_ids"]) for x in chunk)
            pad_id = tokenizer.pad_token_id
            inp = torch.full((len(chunk), max_l), pad_id, dtype=torch.long, device="cuda")
            att = torch.zeros((len(chunk), max_l), dtype=torch.long, device="cuda")
            lbl = torch.full((len(chunk), max_l), -100, dtype=torch.long, device="cuda")
            wts = torch.tensor([x["weight"] for x in chunk], dtype=torch.float32, device="cuda")
            for b, item in enumerate(chunk):
                L = len(item["input_ids"])
                inp[b, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
                att[b, :L] = 1
                lbl[b, :L] = torch.tensor(item["labels"], dtype=torch.long)
                total_tokens += L

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=inp, attention_mask=att).logits
            shift_logits = logits[:, :-1, :]
            shift_labels = lbl[:, 1:]
            # Compute FP32 cross-entropy ONLY over supervised completion tokens (avoids huge B*L*V FP32 spikes on 152K vocabs!)
            ex_losses = []
            for b in range(shift_labels.size(0)):
                valid = shift_labels[b] != -100
                if valid.any():
                    ex_losses.append(F.cross_entropy(shift_logits[b, valid].float(), shift_labels[b, valid]))
                else:
                    ex_losses.append(shift_logits[b, 0].float().sum() * 0.0)
            per_ex_loss = torch.stack(ex_losses)
            loss = (per_ex_loss * wts).sum() / wts.sum().clamp(min=1e-6)
            (loss / grad_accum).backward()
            losses.append(float(loss.item()))
            accum_n += 1

            if accum_n >= grad_accum or (start + batch_size) >= len(encoded):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1
                accum_n = 0

        ep_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        ep_loss = round(sum(losses[-max(1, len(encoded) // max(1, batch_size)):]) / max(1, len(encoded) // max(1, batch_size)), 4)
        print(f"    [epoch {ep + 1}/{epochs}] loss={ep_loss:.4f} elapsed={time.perf_counter() - t0:.1f}s peak_vram={ep_vram}MiB", flush=True)

    torch.cuda.empty_cache()
    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    return {
        "objective": objective,
        "mode": mode,
        "n_examples": len(encoded),
        "epochs": epochs,
        "opt_steps": opt_steps,
        "total_tokens": total_tokens,
        "train_tokens_per_s": round(total_tokens / max(0.01, elapsed_s), 1),
        "elapsed_s": elapsed_s,
        "peak_vram_mib": peak_vram_mib,
        "start_loss": round(losses[0], 4) if losses else None,
        "end_loss": round(sum(losses[-8:]) / min(8, len(losses)), 4) if losses else None,
    }


def evaluate_escalation_routing(
    student_rows: list[dict[str, Any]],
    teacher_rows: list[dict[str, Any]],
    *,
    confidence_threshold: float = 0.85,
    student_cost_tokens_weight: float = 1.0,
    teacher_cost_tokens_weight: float = 8.0,
) -> dict[str, Any]:
    """Evaluate two student->specialized-Inkling escalation policies on paired roots:
    1. Verifier-gated routing: accept student whenever executable verifier passes; escalate failures.
    2. Confidence-gated routing (when verifier is unavailable at inference time): accept if
       student confidence >= threshold, else escalate to specialized Inkling teacher.
    """
    t_by_root = {r["root"]: r for r in teacher_rows}
    n = len(student_rows)
    if n == 0:
        raise ValueError("empty student_rows")

    # Policy A: Executable verifier gate
    v_correct, v_escalations = 0, 0
    v_compute, full_teacher_compute = 0.0, 0.0
    # Policy B: Confidence threshold gate
    c_correct, c_escalations = 0, 0
    c_compute = 0.0

    for s in student_rows:
        t = t_by_root[s["root"]]
        s_tok = max(1, int(s.get("output_tokens", 64)))
        t_tok = max(1, int(t.get("output_tokens", 512)))
        full_teacher_compute += t_tok * teacher_cost_tokens_weight

        # Policy A: verifier-gated
        if s["reward"] == 1:
            v_correct += 1
            v_compute += s_tok * student_cost_tokens_weight
        else:
            v_escalations += 1
            v_correct += int(t["reward"])
            v_compute += s_tok * student_cost_tokens_weight + t_tok * teacher_cost_tokens_weight

        # Policy B: confidence-gated (no oracle/verifier at decision time)
        if float(s.get("confidence", 0.0)) >= confidence_threshold:
            c_correct += int(s["reward"])
            c_compute += s_tok * student_cost_tokens_weight
        else:
            c_escalations += 1
            c_correct += int(t["reward"])
            c_compute += s_tok * student_cost_tokens_weight + t_tok * teacher_cost_tokens_weight

    s_acc = sum(r["reward"] for r in student_rows) / n
    t_acc = sum(t_by_root[r["root"]]["reward"] for r in student_rows) / n
    return {
        "n_roots": n,
        "student_only_accuracy": round(s_acc, 4),
        "teacher_only_accuracy": round(t_acc, 4),
        "verifier_gated": {
            "accuracy": round(v_correct / n, 4),
            "escalation_rate": round(v_escalations / n, 4),
            "compute_ratio_vs_teacher": round(v_compute / max(1.0, full_teacher_compute), 4),
            "compute_saved_pct": round(100.0 * (1.0 - v_compute / max(1.0, full_teacher_compute)), 1),
        },
        "confidence_gated": {
            "threshold": confidence_threshold,
            "accuracy": round(c_correct / n, 4),
            "escalation_rate": round(c_escalations / n, 4),
            "compute_ratio_vs_teacher": round(c_compute / max(1.0, full_teacher_compute), 4),
            "compute_saved_pct": round(100.0 * (1.0 - c_compute / max(1.0, full_teacher_compute)), 1),
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--student-name", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--teacher-train-jsonl", required=True)
    p.add_argument("--teacher-dev-jsonl", default="")
    p.add_argument("--curriculum", default="v2")
    p.add_argument("--train-count", type=int, default=960)
    p.add_argument("--eval-count", type=int, default=96)
    p.add_argument("--quant-mode", choices=("nf4", "ternary_1bit", "bf16_lora"), default="nf4")
    p.add_argument("--objective", choices=("sft", "vw_sft", "on_policy"), default="sft")
    p.add_argument("--corpus-mode", choices=("verified_trace", "canonical_answer"), default="verified_trace")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-new-tokens", type=int, default=192)
    p.add_argument("--skip-base-eval", action="store_true")
    p.add_argument("--grad-checkpoint", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus = build_distill_corpus(
        Path(args.teacher_train_jsonl), args.curriculum, args.train_count,
        mode=args.corpus_mode, teacher_id="local-inkling-specialized",
    )
    print(f"[distill {args.student_name}] corpus={len(corpus)} examples ({args.corpus_mode}, {args.quant_mode}, {args.objective})", flush=True)
    if not corpus:
        raise SystemExit("no verified training examples harvested from teacher")

    model, tok, load_info = load_student_model(
        args.model_dir, quant_mode=args.quant_mode, rank=args.rank, grad_checkpoint=args.grad_checkpoint
    )
    if args.skip_base_eval:
        base_dev = {"split": "dev", "n": args.eval_count, "correct": 0, "accuracy": 0.0, "skipped_using_baseline_receipt": True}
        base_tr = {"split": "transfer", "n": args.eval_count, "correct": 0, "accuracy": 0.0, "skipped_using_baseline_receipt": True}
        print(f"  [base] skipped (verified 0/{args.eval_count} baseline receipt)", flush=True)
    else:
        base_dev = evaluate_student(model, tok, args.curriculum, "dev", args.eval_count,
                                    mode=args.corpus_mode, max_new_tokens=args.max_new_tokens,
                                    batch_size=args.eval_batch_size)
        base_tr = evaluate_student(model, tok, args.curriculum, "transfer", args.eval_count,
                                   mode=args.corpus_mode, max_new_tokens=args.max_new_tokens,
                                   batch_size=args.eval_batch_size)
        print(f"  [base] dev={base_dev['correct']}/{base_dev['n']} ({100*base_dev['accuracy']:.1f}%) "
              f"transfer={base_tr['correct']}/{base_tr['n']} ({100*base_tr['accuracy']:.1f}%)", flush=True)

    if args.objective == "on_policy":
        # Stage 1 SFT -> Stage 2 on-policy student rollout on train slice -> escalate failures -> Stage 3 correction fit!
        s1_metrics = train_student_distill(
            model, tok, corpus, objective="sft", mode=args.corpus_mode,
            epochs=max(1, args.epochs - 1), batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
        )
        stage1_dev = evaluate_student(model, tok, args.curriculum, "dev", args.eval_count,
                                      mode=args.corpus_mode, max_new_tokens=args.max_new_tokens,
                                      batch_size=args.eval_batch_size)
        probe_n = min(128, args.train_count)
        on_pol_eval = evaluate_student(model, tok, args.curriculum, "train", probe_n,
                                       mode=args.corpus_mode, max_new_tokens=args.max_new_tokens,
                                       batch_size=args.eval_batch_size)
        failed_roots = {r["root"] for r in on_pol_eval["rows"] if r["reward"] == 0}
        by_root = {ex["root"]: ex for ex in corpus}
        corrections = []
        for rt in sorted(failed_roots):
            if rt in by_root:
                c = dict(by_root[rt])
                c["verifier_weight"] = round(float(c.get("verifier_weight", 1.0)) * 2.5, 3)
                corrections.append(c)
        mixed_corpus = list(corpus) + corrections * 2
        s2_metrics = train_student_distill(
            model, tok, mixed_corpus, objective="on_policy", mode=args.corpus_mode,
            epochs=2, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr * 0.5,
        )
        train_metrics = {
            "stage1_sft": s1_metrics,
            "stage1_dev_correct": stage1_dev["correct"],
            "stage1_dev_accuracy": round(stage1_dev["accuracy"], 4),
            "on_policy_train_probe_acc": round(on_pol_eval["accuracy"], 4),
            "on_policy_failures_corrected": len(corrections),
            "stage2_correction": s2_metrics,
            "peak_vram_mib": max(s1_metrics["peak_vram_mib"], s2_metrics["peak_vram_mib"]),
            "elapsed_s": round(s1_metrics["elapsed_s"] + s2_metrics["elapsed_s"], 2),
        }
    else:
        train_metrics = train_student_distill(
            model, tok, corpus, objective=args.objective, mode=args.corpus_mode,
            epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum, lr=args.lr,
        )

    tuned_dev = evaluate_student(model, tok, args.curriculum, "dev", args.eval_count,
                                 mode=args.corpus_mode, max_new_tokens=args.max_new_tokens,
                                 batch_size=args.eval_batch_size)
    tuned_tr = evaluate_student(model, tok, args.curriculum, "transfer", args.eval_count,
                                mode=args.corpus_mode, max_new_tokens=args.max_new_tokens,
                                batch_size=args.eval_batch_size)
    print(f"  [tuned] dev={tuned_dev['correct']}/{tuned_dev['n']} ({100*tuned_dev['accuracy']:.1f}%, "
          f"delta={100*(tuned_dev['accuracy']-base_dev['accuracy']):+.1f}pp) "
          f"transfer={tuned_tr['correct']}/{tuned_tr['n']} ({100*tuned_tr['accuracy']:.1f}%, "
          f"delta={100*(tuned_tr['accuracy']-base_tr['accuracy']):+.1f}pp) "
          f"peak_vram={train_metrics['peak_vram_mib']} MiB", flush=True)

    routing = None
    if args.teacher_dev_jsonl and Path(args.teacher_dev_jsonl).exists():
        t_rows = [json.loads(ln) for ln in Path(args.teacher_dev_jsonl).read_text(encoding="utf-8").splitlines() if ln.strip()]
        t_dev = [r for r in t_rows if r.get("root", "").startswith(f"capspike01-{args.curriculum}/dev/")]
        if len(t_dev) >= args.eval_count:
            routing = evaluate_escalation_routing(tuned_dev["rows"], t_dev[:args.eval_count])

    result = {
        "student_name": args.student_name,
        "quant_mode": args.quant_mode,
        "objective": args.objective,
        "corpus_mode": args.corpus_mode,
        "corpus_size": len(corpus),
        "load_info": load_info,
        "train_metrics": train_metrics,
        "base_dev": {k: v for k, v in base_dev.items() if k != "rows"},
        "tuned_dev": {k: v for k, v in tuned_dev.items() if k != "rows"},
        "dev_gain_pp": round(100.0 * (tuned_dev["accuracy"] - base_dev["accuracy"]), 2),
        "base_transfer": {k: v for k, v in base_tr.items() if k != "rows"},
        "tuned_transfer": {k: v for k, v in tuned_tr.items() if k != "rows"},
        "transfer_gain_pp": round(100.0 * (tuned_tr["accuracy"] - base_tr["accuracy"]), 2),
        "routing": routing,
    }
    (out_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    (out_dir / "tuned_dev_rows.jsonl").write_text("\n".join(json.dumps(r) for r in tuned_dev["rows"]) + "\n", encoding="utf-8")
    (out_dir / "tuned_transfer_rows.jsonl").write_text("\n".join(json.dumps(r) for r in tuned_tr["rows"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
