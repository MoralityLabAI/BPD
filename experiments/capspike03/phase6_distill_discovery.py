"""CAPSPIKE-03 Phase 6: Controlled distillation of autonomous discovery intelligence.

Distills verified `capspike03-v2` discovery episodes into:
- `SmolLM2-135M-Instruct` (BF16 LoRA, 3 paired fit seeds `{101, 202, 303}` across controlled arms)
- `Qwen3-0.6B` (4-bit NF4 QLoRA, paired teacher vs analytical matched comparison)
- `Dory-3.98B` (4-bit NF4 QLoRA recurrent looped comparison)

Preserves CAPSPIKE-02B isolation controls:
- `T_teacher`: verified Inkling-discovered programs on admitted training worlds
- `T_analytical_matched`: analytically discovered (`v2_greedy_compositional`) programs on the
  IDENTICAL admitted worlds and matched completion token count
- `T_analytical_full`: analytically discovered programs across the full stratified training pool
  (isolating teacher root-selection confound `T_analytical_matched - T_analytical_full`)
- Canonical collapse audit: measures exact AST/program overlap between teacher and analytical programs
- Evaluates valid JSON rate, op-class/grammar selection accuracy, verified query solve rate,
  null-world abstention F1, and actual resident storage (adapter bytes, optimizer state, VRAM, RSS).
"""
from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch

import gym
import gym_v2
from phase1_baseline import evaluate_direct_classical, parse_strict_program, summarize_arm
from phase3_rl_discovery import DEV_RL_SALT, build_v2_rl_prompt


def _get_rss_mib() -> float:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 2)
    except Exception:
        pass
    if os.name == "nt":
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
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 ** 2), 2)
    return 0.0


def _program_op_signature(prog: dict[str, Any]) -> tuple[str, ...]:
    terms = prog.get("terms", [])
    if not terms:
        return ("abstain",)
    return tuple(sorted({t["op"] for t in terms}))


def _primary_op(prog: dict[str, Any]) -> str:
    terms = prog.get("terms", [])
    if not terms:
        return "abstain"
    counts: dict[str, int] = {}
    for t in terms:
        counts[t["op"]] = counts.get(t["op"], 0) + 1
    return max(counts, key=counts.get)


def build_distillation_datasets(
    teacher_corpus_jsonl: Path,
    *,
    salt: str = DEV_RL_SALT,
) -> dict[str, Any]:
    """Build strictly paired teacher vs analytical-matched vs analytical-full train corpora."""
    # Reconstruct full 112-world train pool (same 2 batches used in Phase 3)
    pool_worlds = (
        [gym_v2.make_world_v2("train", i, salt=salt) for i in range(56)]
        + [gym_v2.make_world_v2("train", i, salt=salt + "|ext1") for i in range(56)]
    )
    by_ep = {w["episode_id"]: w for w in pool_worlds}

    # Deduplicate teacher corpus by episode_id keeping highest-reward verified submission
    best_teacher: dict[str, dict[str, Any]] = {}
    if teacher_corpus_jsonl.is_file():
        for ln in teacher_corpus_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            ep = row["episode_id"]
            if ep not in by_ep:
                continue
            if ep not in best_teacher or row["teacher_reward"] > best_teacher[ep]["teacher_reward"]:
                best_teacher[ep] = row

    teacher_examples = []
    analytical_matched = []
    analytical_full = []
    exact_json_matches = 0
    exact_op_sig_matches = 0

    from concurrent.futures import ThreadPoolExecutor

    def _build_one(w: dict[str, Any]) -> tuple[str, str, str, dict[str, Any], str]:
        ep = w["episode_id"]
        pub = gym_v2.packet_v2(w)
        prompt, _ = build_v2_rl_prompt(pub, top_k_per_family=4)
        ana_prog, _ = gym_v2.discover_v2(pub, mode="greedy_compositional")
        ana_json = gym.canonical(ana_prog)
        return ep, w["family"], prompt, ana_prog, ana_json

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex_pool:
        built = list(ex_pool.map(_build_one, pool_worlds))

    for ep, fam, prompt, ana_prog, ana_json in built:
        analytical_full.append({
            "episode_id": ep,
            "family": fam,
            "prompt": prompt,
            "completion": ana_json,
            "program": ana_prog,
        })
        if ep in best_teacher:
            t_prog = best_teacher[ep]["teacher_program"]
            t_json = gym.canonical(t_prog)
            if t_json == ana_json:
                exact_json_matches += 1
            if _program_op_signature(t_prog) == _program_op_signature(ana_prog):
                exact_op_sig_matches += 1
            teacher_examples.append({
                "episode_id": ep,
                "family": fam,
                "prompt": prompt,
                "completion": t_json,
                "program": t_prog,
            })
            analytical_matched.append({
                "episode_id": ep,
                "family": fam,
                "prompt": prompt,
                "completion": ana_json,
                "program": ana_prog,
            })

    n_adm = len(teacher_examples)
    return {
        "T_teacher": teacher_examples,
        "T_analytical_matched": analytical_matched,
        "T_analytical_full": analytical_full,
        "canonical_collapse_audit": {
            "admitted_worlds": n_adm,
            "full_pool_worlds": len(analytical_full),
            "exact_canonical_json_matches": exact_json_matches,
            "exact_canonical_json_rate": round(exact_json_matches / max(1, n_adm), 4),
            "op_signature_matches": exact_op_sig_matches,
            "op_signature_match_rate": round(exact_op_sig_matches / max(1, n_adm), 4),
        },
    }


def train_and_eval_student_arm(
    *,
    model_name: str,
    model_dir: str,
    train_examples: list[dict[str, Any]],
    eval_worlds: list[dict[str, Any]],
    eval_prompts: list[str],
    eval_ref_ops: list[str],
    seed: int,
    quant_4bit: bool = False,
    rank: int = 16,
    epochs: int = 4,
    lr: float = 2e-4,
    max_completion_tokens: int | None = None,
    max_new_tokens: int = 160,
    train_bsz: int = 4,
    save_adapter_dir: Path | None = None,
) -> dict[str, Any]:
    """Train one LoRA student arm with exact completion-only loss & resident memory accounting."""
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    kwargs: dict[str, Any] = {"trust_remote_code": True}
    if quant_4bit:
        kwargs["device_map"] = {"": 0}
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base_model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
        base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    else:
        kwargs["dtype"] = torch.bfloat16
        base_model = AutoModelForCausalLM.from_pretrained(model_dir, **kwargs)
        if torch.cuda.is_available():
            base_model = base_model.to("cuda")
        if hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()

    target_mods = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    lcfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        bias="none",
        target_modules=target_mods,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lcfg)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    # Keep trainable LoRA weights in FP32 for numerical stability under low-bit bases
    for p_param in model.parameters():
        if p_param.requires_grad:
            p_param.data = p_param.data.float()

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    adapter_fp32_bytes = trainable_params * 4
    optimizer_fp32_bytes = trainable_params * 8  # AdamW m + v
    dev = next(model.parameters()).device

    # Tokenize training examples (prompt + completion + eos), optionally capping total completion tokens
    def _fmt(prompt: str) -> str:
        return prompt + "\n"

    max_seq_len = 1600
    encoded_train = []
    tot_comp_toks = 0
    order_idx = list(range(len(train_examples)))
    random.Random(seed).shuffle(order_idx)
    for idx in order_idx:
        ex = train_examples[idx]
        p_ids = tok.encode(_fmt(ex["prompt"]), add_special_tokens=True)
        c_ids = tok.encode(ex["completion"], add_special_tokens=False) + [tok.eos_token_id]
        # Keep full candidate table + completion cleanly inside 1600 ctx (matching eval!)
        if len(p_ids) + len(c_ids) > max_seq_len:
            p_ids = p_ids[: max_seq_len - len(c_ids)]
        if max_completion_tokens is not None and tot_comp_toks + len(c_ids) > max_completion_tokens and encoded_train:
            continue
        encoded_train.append((p_ids, c_ids))
        tot_comp_toks += len(c_ids)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.train()
    t_train = time.perf_counter()
    losses = []
    eff_bsz = 8
    grad_accum = max(1, eff_bsz // max(1, train_bsz))
    pad_id = int(tok.pad_token_id)
    opt.zero_grad(set_to_none=True)
    step_cnt = 0
    use_cuda = torch.cuda.is_available()
    for ep in range(epochs):
        random.Random(seed + ep * 17).shuffle(encoded_train)
        n_batches = (len(encoded_train) + train_bsz - 1) // train_bsz
        for mb_idx, s0 in enumerate(range(0, len(encoded_train), train_bsz)):
            chunk = encoded_train[s0 : s0 + train_bsz]
            fulls = [p_ids + c_ids for p_ids, c_ids in chunk]
            max_l = max(len(f) for f in fulls)
            bsz_cur = len(chunk)
            inp = torch.full((bsz_cur, max_l - 1), pad_id, dtype=torch.long, device=dev)
            tgt = torch.full((bsz_cur, max_l - 1), -100, dtype=torch.long, device=dev)
            attn = torch.zeros((bsz_cur, max_l - 1), dtype=torch.long, device=dev)
            mask = torch.zeros((bsz_cur, max_l - 1), dtype=torch.bool, device=dev)
            for bi, ((p_ids, c_ids), full) in enumerate(zip(chunk, fulls, strict=True)):
                L = len(full) - 1
                inp[bi, :L] = torch.tensor(full[:-1], dtype=torch.long, device=dev)
                tgt[bi, :L] = torch.tensor(full[1:], dtype=torch.long, device=dev)
                attn[bi, :L] = 1
                mask[bi, len(p_ids) - 1 : L] = True

            # Completion-only cross-entropy loss under BF16 autocast (avoids FP32 LoRA/BF16 mismatch & 131K vocab full-seq logits!)
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if use_cuda else torch.amp.autocast("cpu", enabled=False)
            with amp_ctx:
                try:
                    out_m = model.base_model.model.model(input_ids=inp, attention_mask=attn, use_cache=False)
                    h = out_m.last_hidden_state[mask]
                    logits = model.base_model.model.lm_head(h).float()
                    loss = torch.nn.functional.cross_entropy(logits, tgt[mask])
                except Exception as exc:
                    if ep == 0 and mb_idx == 0:
                        print(f"    [fallback full-seq loss] {type(exc).__name__}: {exc}", flush=True)
                    labels = tgt.clone()
                    labels[~mask] = -100
                    out_full = model(input_ids=inp, attention_mask=attn, labels=labels, use_cache=False)
                    loss = out_full.loss

            (loss / grad_accum).backward()
            losses.append(float(loss.item()))
            if (mb_idx + 1) % grad_accum == 0 or (mb_idx + 1) == n_batches:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                step_cnt += 1
            if (mb_idx + 1) % 10 == 0 or (mb_idx + 1) == n_batches:
                print(
                    f"    [{model_name} ep{ep+1}/{epochs} mb {mb_idx+1}/{n_batches}] loss={losses[-1]:.3f} elapsed={time.perf_counter()-t_train:.1f}s",
                    flush=True,
                )

    train_s = round(time.perf_counter() - t_train, 2)
    train_peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0

    adapter_disk_bytes = 0
    if save_adapter_dir is not None:
        save_adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(save_adapter_dir))
        adapter_disk_bytes = sum(f.stat().st_size for f in save_adapter_dir.rglob("*") if f.is_file())

    # Merge for fast BF16 inference if non-quantized; else eval directly
    if not quant_4bit:
        eval_model = model.merge_and_unload().to(dtype=torch.bfloat16)
    else:
        eval_model = model
    if hasattr(eval_model, "gradient_checkpointing_disable"):
        eval_model.gradient_checkpointing_disable()
    if hasattr(eval_model, "config"):
        eval_model.config.use_cache = True
    if hasattr(eval_model, "base_model") and hasattr(eval_model.base_model, "config"):
        eval_model.base_model.config.use_cache = True
    eval_model.eval()

    # Evaluate on held-out `capspike03-v2` dev/transfer worlds (left-padded batched with KV-cache!)
    tok.padding_side = "left"
    rows = []
    op_hits = 0
    null_tp, null_fp, null_fn = 0, 0, 0
    t_eval = time.perf_counter()
    eval_bsz = 7 if quant_4bit else 14
    for s0 in range(0, len(eval_worlds), eval_bsz):
        sub_w = eval_worlds[s0 : s0 + eval_bsz]
        sub_p = [_fmt(pr) for pr in eval_prompts[s0 : s0 + eval_bsz]]
        sub_ref = eval_ref_ops[s0 : s0 + eval_bsz]
        enc = tok(sub_p, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len - max_new_tokens).to(dev)
        in_len = int(enc["input_ids"].shape[1])
        t0 = time.perf_counter_ns()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
            gen = eval_model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
        dt_ns = int((time.perf_counter_ns() - t0) // max(1, len(sub_w)))
        for bi, (w, ref_op) in enumerate(zip(sub_w, sub_ref, strict=True)):
            p = int(w["support"][0]["task"]["p"])
            gen_ids = gen[bi, in_len:]
            non_pad = [int(t) for t in gen_ids.tolist() if int(t) != tok.pad_token_id]
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            comp = len(non_pad) < max_new_tokens
            parsed = parse_strict_program(txt, p, completed=comp, validator=gym_v2.parse_program_v2)
            prog = parsed["program"]
            abstained = parsed["valid"] and len(prog["terms"]) == 0
            pred_op = _primary_op(prog) if parsed["valid"] else "invalid"
            if pred_op == ref_op:
                op_hits += 1
            is_null = (w["family"] == "null_v2")
            if is_null and abstained:
                null_tp += 1
            elif (not is_null) and abstained:
                null_fp += 1
            elif is_null and (not abstained):
                null_fn += 1
            ev = evaluate_direct_classical(w) if abstained else gym_v2.evaluate_v2(w, prog)
            rows.append({
                "root": w["episode_id"],
                "family": w["family"],
                "discovery": {
                    "program": prog,
                    "valid": parsed["valid"],
                    "category": parsed["category"],
                    "discovery_ns": dt_ns,
                    "output_tokens": len(non_pad),
                    "abstained": abstained,
                    "pred_op": pred_op,
                },
                "eval": ev,
            })

    eval_s = round(time.perf_counter() - t_eval, 2)
    rss_mib = _get_rss_mib()
    peak_vram_total = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    arm_sum = summarize_arm(rows)
    null_prec = null_tp / max(1, null_tp + null_fp)
    null_rec = null_tp / max(1, null_tp + null_fn)
    null_f1 = 2 * null_prec * null_rec / max(1e-9, null_prec + null_rec) if (null_tp > 0) else 0.0

    del eval_model, model, base_model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "model_name": model_name,
        "seed": seed,
        "quant_4bit": quant_4bit,
        "lora_rank": rank,
        "train_worlds": len(encoded_train),
        "train_completion_tokens_per_epoch": tot_comp_toks,
        "epochs": epochs,
        "opt_steps": step_cnt,
        "start_loss": round(losses[0], 4) if losses else 0.0,
        "end_loss": round(statistics.mean(losses[-min(8, len(losses)) :]), 4) if losses else 0.0,
        "train_s": train_s,
        "eval_s": eval_s,
        "grammar_op_accuracy": round(op_hits / max(1, len(eval_worlds)), 4),
        "null_abstention_f1": round(null_f1, 4),
        "null_tp_fp_fn": [null_tp, null_fp, null_fn],
        "memory_storage": {
            "trainable_params": trainable_params,
            "total_params": total_params,
            "adapter_fp32_bytes": adapter_fp32_bytes,
            "optimizer_fp32_bytes": optimizer_fp32_bytes,
            "adapter_disk_bytes": adapter_disk_bytes,
            "train_peak_vram_mib": train_peak_vram_mib,
            "overall_peak_vram_mib": peak_vram_total,
            "process_rss_mib": rss_mib,
        },
        "eval_summary": arm_sum,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-corpus", type=Path, default=Path(os.getenv("CAPSPIKE03_TEACHER_CORPUS", "private_out/phase3/phase3_teacher_corpus.jsonl")))
    ap.add_argument("--smollm2-dir", type=str, default=os.getenv("CAPSPIKE03_SMOLLM2_DIR", ""))
    ap.add_argument("--qwen06-dir", type=str, default=os.getenv("CAPSPIKE03_QWEN06_DIR", ""))
    ap.add_argument("--dory-dir", type=str, default=os.getenv("CAPSPIKE03_DORY_DIR", ""))
    ap.add_argument("--eval-per-split", type=int, default=7)
    ap.add_argument("--out-dir", type=Path, default=Path(os.getenv("CAPSPIKE03_P6_OUT", "private_out/phase6")))
    ap.add_argument("--receipt", type=Path, default=Path("receipts/phase6_controlled_distillation.json"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)

    cache_path = args.out_dir / "distill_cache.json"
    eval_splits = ("dev", "transfer_mod", "transfer_size", "transfer_joint")
    eval_worlds = [gym_v2.make_world_v2(sp, i, salt=DEV_RL_SALT) for sp in eval_splits for i in range(args.eval_per_split)]
    if cache_path.is_file():
        print(f"[Phase 6] Loading cached distillation datasets from {cache_path}...", flush=True)
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        ds = cached["ds"]
        eval_prompts = cached["eval_prompts"]
        eval_ref_ops = cached["eval_ref_ops"]
    else:
        print("[Phase 6] Building root-matched & token-matched distillation datasets (parallel CPU)...", flush=True)
        ds = build_distillation_datasets(args.teacher_corpus, salt=DEV_RL_SALT)
        from concurrent.futures import ThreadPoolExecutor

        def _prep_eval(w: dict[str, Any]) -> tuple[str, str]:
            pub = gym_v2.packet_v2(w)
            pr, _ = build_v2_rl_prompt(pub, top_k_per_family=4)
            ana_p, _ = gym_v2.discover_v2(pub, mode="greedy_compositional")
            return pr, _primary_op(ana_p)

        with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex_pool:
            ev_built = list(ex_pool.map(_prep_eval, eval_worlds))
        eval_prompts = [x[0] for x in ev_built]
        eval_ref_ops = [x[1] for x in ev_built]
        cache_path.write_text(
            json.dumps({"ds": ds, "eval_prompts": eval_prompts, "eval_ref_ops": eval_ref_ops}),
            encoding="utf-8",
        )
    audit = ds["canonical_collapse_audit"]
    print(f"  [audit] admitted={audit['admitted_worlds']}/{audit['full_pool_worlds']} exact_json={audit['exact_canonical_json_rate']*100:.1f}% op_sig_match={audit['op_signature_match_rate']*100:.1f}%", flush=True)

    arms_cache_path = args.out_dir / "completed_arms.json"
    arms_cache: dict[str, Any] = json.loads(arms_cache_path.read_text(encoding="utf-8")) if arms_cache_path.is_file() else {}
    results: dict[str, Any] = {}

    # 1. SmolLM2-135M-Instruct across 3 paired fit seeds {101, 202, 303} x 3 controlled arms
    if args.smollm2_dir and Path(args.smollm2_dir).is_dir():
        seeds = (101, 202, 303)
        smol_runs: dict[str, list[dict[str, Any]]] = {}
        from transformers import AutoTokenizer
        st = AutoTokenizer.from_pretrained(args.smollm2_dir)
        t_toks = sum(len(st.encode(x["completion"], add_special_tokens=False)) + 1 for x in ds["T_teacher"])
        a_toks = sum(len(st.encode(x["completion"], add_special_tokens=False)) + 1 for x in ds["T_analytical_matched"])
        tok_cap = min(t_toks, a_toks) if (t_toks > 0 and a_toks > 0) else None
        print(f"  [SmolLM2 token budget] teacher={t_toks}, analytical_matched={a_toks}, matched_cap={tok_cap}", flush=True)

        arm_defs = [
            ("T_teacher", ds["T_teacher"], tok_cap),
            ("T_analytical_matched", ds["T_analytical_matched"], tok_cap),
            ("T_analytical_full", ds["T_analytical_full"], None),
        ]
        for arm_name, ex_list, cap in arm_defs:
            if not ex_list:
                continue
            smol_runs[arm_name] = []
            for sd in seeds:
                ckey = f"smollm2|{arm_name}|s{sd}"
                if ckey in arms_cache:
                    r = arms_cache[ckey]
                else:
                    print(f"[Phase 6] Training SmolLM2-135M {arm_name} seed={sd}...", flush=True)
                    r = train_and_eval_student_arm(
                        model_name="SmolLM2-135M-Instruct",
                        model_dir=args.smollm2_dir,
                        train_examples=ex_list,
                        eval_worlds=eval_worlds,
                        eval_prompts=eval_prompts,
                        eval_ref_ops=eval_ref_ops,
                        seed=sd,
                        quant_4bit=False,
                        rank=16,
                        epochs=3,
                        lr=4e-4,
                        max_completion_tokens=cap,
                        train_bsz=4,
                        save_adapter_dir=(args.out_dir / f"smollm2_{arm_name}_s{sd}" if sd == 101 else None),
                    )
                    arms_cache[ckey] = r
                    arms_cache_path.write_text(json.dumps(arms_cache, indent=2), encoding="utf-8")
                smol_runs[arm_name].append(r)
                es = r["eval_summary"]
                print(f"    -> solve={es['solved']}/{es['queries']} ({es['solve_rate']*100:.1f}%) valid={es['valid_program_rate']*100:.1f}% op_acc={r['grammar_op_accuracy']*100:.1f}% null_F1={r['null_abstention_f1']:.2f} loss={r['start_loss']:.2f}->{r['end_loss']:.2f} ({r['train_s']}s+{r['eval_s']}s)", flush=True)

        # Aggregate 3-seed mean & std
        smol_agg = {}
        for arm_name, rlist in smol_runs.items():
            sr = [x["eval_summary"]["solve_rate"] for x in rlist]
            vr = [x["eval_summary"]["valid_program_rate"] for x in rlist]
            oa = [x["grammar_op_accuracy"] for x in rlist]
            nf = [x["null_abstention_f1"] for x in rlist]
            smol_agg[arm_name] = {
                "seeds": list(seeds),
                "solve_rate_mean": round(float(statistics.mean(sr)), 4),
                "solve_rate_std": round(float(statistics.stdev(sr)), 4) if len(sr) >= 2 else 0.0,
                "valid_rate_mean": round(float(statistics.mean(vr)), 4),
                "grammar_op_acc_mean": round(float(statistics.mean(oa)), 4),
                "null_abstention_f1_mean": round(float(statistics.mean(nf)), 4),
                "memory_storage": rlist[0]["memory_storage"],
                "per_seed": rlist,
            }
        results["SmolLM2-135M-Instruct"] = smol_agg
        (args.out_dir / "phase6_partial.json").write_text(json.dumps({"students": results, "audit": audit}, indent=2), encoding="utf-8")

    # 2. Qwen3-0.6B (4-bit NF4 QLoRA, seed=101 paired token-matched T_teacher vs T_analytical_matched)
    if args.qwen06_dir and Path(args.qwen06_dir).is_dir():
        from transformers import AutoTokenizer
        qt = AutoTokenizer.from_pretrained(args.qwen06_dir, trust_remote_code=True)
        qt_t = sum(len(qt.encode(x["completion"], add_special_tokens=False)) + 1 for x in ds["T_teacher"])
        qt_a = sum(len(qt.encode(x["completion"], add_special_tokens=False)) + 1 for x in ds["T_analytical_matched"])
        q_cap = min(qt_t, qt_a) if (qt_t > 0 and qt_a > 0) else None
        q_res = {}
        for arm_name in ("T_teacher", "T_analytical_matched"):
            if not ds[arm_name]:
                continue
            ckey = f"qwen06|{arm_name}|s101"
            if ckey in arms_cache:
                r = arms_cache[ckey]
            else:
                print(f"[Phase 6] Training Qwen3-0.6B NF4 QLoRA {arm_name} seed=101 (tok_cap={q_cap})...", flush=True)
                r = train_and_eval_student_arm(
                    model_name="Qwen3-0.6B-NF4",
                    model_dir=args.qwen06_dir,
                    train_examples=ds[arm_name],
                    eval_worlds=eval_worlds,
                    eval_prompts=eval_prompts,
                    eval_ref_ops=eval_ref_ops,
                    seed=101,
                    quant_4bit=True,
                    rank=16,
                    epochs=2,
                    lr=3e-4,
                    max_completion_tokens=q_cap,
                    train_bsz=2,
                    save_adapter_dir=args.out_dir / f"qwen06_{arm_name}_s101",
                )
                arms_cache[ckey] = r
                arms_cache_path.write_text(json.dumps(arms_cache, indent=2), encoding="utf-8")
            q_res[arm_name] = r
            es = r["eval_summary"]
            print(f"    -> solve={es['solved']}/{es['queries']} ({es['solve_rate']*100:.1f}%) valid={es['valid_program_rate']*100:.1f}% op_acc={r['grammar_op_accuracy']*100:.1f}% null_F1={r['null_abstention_f1']:.2f} VRAM={r['memory_storage']['train_peak_vram_mib']:.0f}MiB ({r['train_s']}s+{r['eval_s']}s)", flush=True)
        results["Qwen3-0.6B-NF4"] = q_res
        (args.out_dir / "phase6_partial.json").write_text(json.dumps({"students": results, "audit": audit}, indent=2), encoding="utf-8")

    # 3. Dory-3.98B Recurrent Looped (4-bit NF4 QLoRA, seed=101 paired token-matched T_teacher vs T_analytical_matched)
    if args.dory_dir and Path(args.dory_dir).is_dir():
        from transformers import AutoTokenizer
        dt = AutoTokenizer.from_pretrained(args.dory_dir, trust_remote_code=True)
        dt_t = sum(len(dt.encode(x["completion"], add_special_tokens=False)) + 1 for x in ds["T_teacher"])
        dt_a = sum(len(dt.encode(x["completion"], add_special_tokens=False)) + 1 for x in ds["T_analytical_matched"])
        d_cap = min(dt_t, dt_a) if (dt_t > 0 and dt_a > 0) else None
        d_res = {}
        for arm_name in ("T_teacher", "T_analytical_matched"):
            if not ds[arm_name]:
                continue
            ckey = f"dory398|{arm_name}|s101"
            if ckey in arms_cache:
                r = arms_cache[ckey]
            else:
                print(f"[Phase 6] Training Dory-3.98B Recurrent NF4 QLoRA {arm_name} seed=101 (tok_cap={d_cap})...", flush=True)
                r = train_and_eval_student_arm(
                    model_name="Dory-3.98B-Recurrent-NF4",
                    model_dir=args.dory_dir,
                    train_examples=ds[arm_name],
                    eval_worlds=eval_worlds,
                    eval_prompts=eval_prompts,
                    eval_ref_ops=eval_ref_ops,
                    seed=101,
                    quant_4bit=True,
                    rank=8,
                    epochs=1,
                    lr=3e-4,
                    max_completion_tokens=d_cap,
                    train_bsz=2,
                    save_adapter_dir=args.out_dir / f"dory398_{arm_name}_s101",
                )
                arms_cache[ckey] = r
                arms_cache_path.write_text(json.dumps(arms_cache, indent=2), encoding="utf-8")
            d_res[arm_name] = r
            es = r["eval_summary"]
            print(f"    -> solve={es['solved']}/{es['queries']} ({es['solve_rate']*100:.1f}%) valid={es['valid_program_rate']*100:.1f}% op_acc={r['grammar_op_accuracy']*100:.1f}% null_F1={r['null_abstention_f1']:.2f} VRAM={r['memory_storage']['train_peak_vram_mib']:.0f}MiB ({r['train_s']}s+{r['eval_s']}s)", flush=True)
        results["Dory-3.98B-Recurrent-NF4"] = d_res

    receipt = {
        "schema": "capspike03-phase6-controlled-distillation/v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "eval_worlds": len(eval_worlds),
        "eval_queries": len(eval_worlds) * 4,
        "confirmation_authorized": False,
        "canonical_collapse_audit": audit,
        "unavailable_students": {
            "Basil": "no_local_checkpoint_present_on_host",
            "Aleph-1B-DataGoblin-HF-PEFT": "native_safetensors_only_evaluated_in_phase1_not_hf_peft_wrapped",
        },
        "students": results,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Phase 6] Wrote scrubbed receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
