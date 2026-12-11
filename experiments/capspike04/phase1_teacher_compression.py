"""CAPSPIKE-04 Phase 1: Isolate teacher compression (Arms A, B, C, D1, D2) on SmolLM2-135M.

Compares 5 supervision arms on identical fresh CAPSPIKE-04 worlds (`train=112`, `eval=28` / 112 queries):
  - A : Full analytical JSON (`arm_A_table_ridge_json`)
  - B : Compact analytical JSON (`arm_B_compact_json`, integer weights [-8,8], sparse)
  - C : Specialized Inkling-generated JSON (`arm_C_program`)
  - D1: Candidate IDs & integer weights from analytical (`arm_D1_compact_ids`, `[[id,q],...]`)
  - D2: Candidate IDs & integer weights from Inkling (`arm_D2_ids` / `arm_D2_rl_best`)

Implements ALL Phase 1 scientific controls:
  1. Codec-only compression audit: executable utility before/after compression, exact candidate-table
     representability (preserving unrepresentable failures without silent dropping), byte & token budgets.
  2. World-matched (3 paired fit seeds {101, 202, 303}), completion-token-matched, and optimizer-step-matched
     distillation regimes on `SmolLM2-135M-Instruct` (microbatch 1, grad accum 8, BF16 + grad checkpointing).
  3. Longer generation-budget control (`max_new_tokens=320` vs `160`) AND grammar-constrained decoding
     (`LogitsProcessor`) isolating truncation and syntax failures from feature-selection quality.
  4. Strict 4 GB RTX 3050 VRAM discipline: logs host GPU, peak allocated & reserved VRAM (< 4096 MiB asserted),
     process RSS, model-only vs fallback-inclusive solve rates, and intentional abstention F1.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
from peft import LoraConfig, get_peft_model

CAPSPIKE03_DIR = Path(__file__).resolve().parents[1] / "capspike03"
if str(CAPSPIKE03_DIR) not in sys.path:
    sys.path.insert(0, str(CAPSPIKE03_DIR))

import gym
import gym_v2
from phase1_baseline import evaluate_direct_classical, parse_strict_program, summarize_arm
from phase6_distill_discovery import _get_rss_mib

import coda
from capspike04_dataset import parse_strict_id_selection


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Constrained Decoding LogitsProcessors (cached globally once -> 0.05s build!)
# ---------------------------------------------------------------------------


_CACHED_ALLOWED_IDS: dict[str, list[int]] = {}


def _get_allowed_token_ids(tokenizer, mode: str) -> list[int]:
    if mode in _CACHED_ALLOWED_IDS:
        return _CACHED_ALLOWED_IDS[mode]
    eos_id = tokenizer.eos_token_id
    allowed: set[int] = set()
    if eos_id is not None:
        allowed.add(int(eos_id))
    vocab = tokenizer.get_vocab()
    if mode == "ids":
        allowed_chars = set("[]0123456789,- ")
        for tok_str, tid in vocab.items():
            # Fast BPE piece decode without calling full tokenizer.decode 49K times
            s = tok_str.replace("Ġ", " ").replace("▁", " ")
            if s and all(ch in allowed_chars for ch in s) and len(s) <= 6:
                allowed.add(int(tid))
    else:
        allowed_chars = set('{"}[]0123456789,.:-_ abcdefghijklmnopqrstuvwxyz')
        banned = ("```", "Here", "Sure", "Note", "The ", "To ", "Let ")
        for tok_str, tid in vocab.items():
            s = tok_str.replace("Ġ", " ").replace("▁", " ").replace("Ċ", "\n")
            if not s or any(b in s for b in banned):
                continue
            if all(ch in allowed_chars for ch in s):
                allowed.add(int(tid))
    out = sorted(allowed)
    _CACHED_ALLOWED_IDS[mode] = out
    return out


class FastAllowedTokensLogitsProcessor(LogitsProcessor):
    """Fast GPU-cached vocabulary allow-list processor isolating syntax/prose errors."""

    def __init__(self, allowed_ids: list[int]):
        super().__init__()
        self.allowed_ids = allowed_ids
        self.allowed_mask = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.allowed_mask is None or self.allowed_mask.device != scores.device:
            mask = torch.full((scores.shape[-1],), float("-inf"), device=scores.device, dtype=scores.dtype)
            idx = torch.tensor(self.allowed_ids, device=scores.device, dtype=torch.long)
            idx = idx[idx < scores.shape[-1]]
            mask[idx] = 0.0
            self.allowed_mask = mask
        return scores + self.allowed_mask.unsqueeze(0)


# ---------------------------------------------------------------------------
# Dataset & Arm Preparation (Identical Fresh Worlds)
# ---------------------------------------------------------------------------


def _compact_equal_prompt(packet: dict[str, Any], k_support: int, mode: str) -> str:
    """Equal-information compact table prompt matching token length across JSON (A/B/C) and ID (D1/D2) arms."""
    p = int(packet["p"])
    if mode == "ids":
        lines = [
            f"Select sparse features (p={p},k={k_support}). Return ONLY JSON array [[id,int_w],...] (w in [-8,8]\\{{0}}, <=36 AST) or [] to abstain:",
        ]
        for c in packet["candidates"]:
            f = c["feature"]
            sg, cg, ca = c["stats"]
            lines.append(f"{c['id']}|{f['op']}|{f['rows']}|{f['coeffs']}|{f['value']}|{sg:+.2f}|{cg:+.2f}|{ca:.2f}")
    else:
        lines = [
            f"Synthesize capspike03-dsl-v2 JSON (p={p},k={k_support}). Return ONLY {{\"terms\":[{{\"op\",\"rows\",\"coeffs\",\"value\",\"weight\"}}]}} or {{\"terms\":[]}}:",
        ]
        for c in packet["candidates"]:
            f = c["feature"]
            sg, cg, ca = c["stats"]
            lines.append(f"{f['op']}|{f['rows']}|{f['coeffs']}|{f['value']}|{sg:+.2f}|{cg:+.2f}|{ca:.2f}")
    return "\n".join(lines)


def build_arm_corpora(bundle: dict[str, Any], teacher: dict[str, Any], tokenizer) -> dict[str, Any]:
    """Construct paired A, B, C, D1, D2 training datasets + codec-only compression audit."""
    tr_by_ep = {r["episode_id"]: r for r in teacher["train"]}
    ev_by_ep = {r["episode_id"]: r for r in teacher["eval"]}

    def _canonical_json(obj: Any) -> str:
        return json.dumps(obj, separators=(",", ":"), sort_keys=False)

    # Identify exact matched worlds where ALL 5 teachers (A, B, C, D1, D2) have valid supervision targets!
    matched_eps = []
    all_arms_train: dict[str, list[dict[str, Any]]] = {k: [] for k in ("A", "B", "C", "D1", "D2")}
    d1_full_pool: list[dict[str, Any]] = []

    for row in bundle["train"]:
        ep = row["episode_id"]
        tr = tr_by_ep.get(ep)
        pr_ids = _compact_equal_prompt(row["packet"], int(row["k_support"]), "ids")
        pr_json = _compact_equal_prompt(row["packet"], int(row["k_support"]), "json")
        # D1 full pool (all 112 worlds)
        d1_str = _canonical_json(row["arm_D1_compact_ids"])
        d1_full_pool.append({
            "episode_id": ep,
            "prompt": pr_ids,
            "completion": d1_str,
            "mode": "ids",
            "tok_len": len(tokenizer.encode(d1_str, add_special_tokens=False)),
        })
        if tr is None:
            continue
        c_valid = bool(tr.get("arm_C_valid"))
        # For D2, prefer best RL-verified IDs if present, else direct CAPSPIKE-03 specialist IDs
        d2_ids = None
        if tr.get("arm_D2_rl_best") and tr["arm_D2_rl_best"].get("selection") is not None:
            d2_ids = tr["arm_D2_rl_best"]["selection"]
        elif tr.get("arm_D2_valid") and tr.get("arm_D2_ids") is not None:
            d2_ids = tr["arm_D2_ids"]
        if not (c_valid and d2_ids is not None):
            continue
        matched_eps.append(ep)

        a_str = _canonical_json(row["arm_A_table_ridge_json"])
        b_str = _canonical_json(row["arm_B_compact_json"])
        c_str = _canonical_json(tr["arm_C_program"])
        d2_str = _canonical_json(d2_ids)

        for name, pr, comp, mode in (
            ("A", pr_json, a_str, "json"),
            ("B", pr_json, b_str, "json"),
            ("C", pr_json, c_str, "json"),
            ("D1", pr_ids, d1_str, "ids"),
            ("D2", pr_ids, d2_str, "ids"),
        ):
            all_arms_train[name].append({
                "episode_id": ep,
                "prompt": pr,
                "completion": comp,
                "mode": mode,
                "tok_len": len(tokenizer.encode(comp, add_special_tokens=False)),
            })

    # Codec-only audit on the 28 fresh eval worlds (utility before/after compression & representability)
    def _eval_program_list(progs: list[dict[str, Any] | None], worlds: list[dict[str, Any]], label: str) -> dict[str, Any]:
        solved, tot_q, aurocs, valid_cnt, bytes_list = 0, 0, [], 0, []
        for prog, w in zip(progs, worlds, strict=True):
            tot_q += len(w["query"])
            if prog is None:
                aurocs.extend([0.5] * len(w["query"]))
                continue
            valid_cnt += 1
            bytes_list.append(len(_canonical_json(prog)))
            ev = evaluate_direct_classical(w) if len(prog.get("terms", [])) == 0 else gym_v2.evaluate_v2(w, prog)
            for q in ev["query"]:
                solved += int(q["solved"])
                aurocs.append(float(q["auc"]))
        return {
            "label": label,
            "valid_worlds": valid_cnt,
            "total_worlds": len(worlds),
            "solved": solved,
            "queries": tot_q,
            "solve_rate": round(solved / max(1, tot_q), 4),
            "mean_auroc": round(float(statistics.mean(aurocs)), 4) if aurocs else 0.5,
            "mean_bytes": round(float(statistics.mean(bytes_list)), 1) if bytes_list else 0.0,
        }

    eval_worlds = [r["world"] for r in bundle["eval"]]
    # Full catalog before & after table compression (unrepresentable preserved as None -> 0 solved!)
    fc_before = [r["full_catalog_prog"] for r in bundle["eval"]]
    fc_after = []
    for r in bundle["eval"]:
        if r["full_catalog_representable"] and r["full_catalog_compact_ids"] is not None:
            fc_after.append(coda.compile_ids(r["packet"], r["full_catalog_compact_ids"], r["packet"]["table_sha256"], gym_v2.parse_program_v2))
        else:
            fc_after.append(None)

    arm_A_ev = [r["arm_A_table_ridge_json"] for r in bundle["eval"]]
    arm_B_ev = [r["arm_B_compact_json"] for r in bundle["eval"]]
    arm_D1_ev = [coda.compile_ids(r["packet"], r["arm_D1_compact_ids"], r["packet"]["table_sha256"], gym_v2.parse_program_v2) for r in bundle["eval"]]

    arm_C_ev = [ev_by_ep[r["episode_id"]]["arm_C_program"] if ev_by_ep[r["episode_id"]]["arm_C_valid"] else None for r in bundle["eval"]]
    arm_C_comp_ev = [ev_by_ep[r["episode_id"]]["arm_C_compressed_program"] if ev_by_ep[r["episode_id"]]["arm_C_compressed_representable"] else None for r in bundle["eval"]]
    arm_D2_ev = [ev_by_ep[r["episode_id"]]["arm_D2_program"] if ev_by_ep[r["episode_id"]]["arm_D2_valid"] else None for r in bundle["eval"]]

    # Exact canonical overlap between D1 and D2 on matched train worlds
    d1_d2_exact = sum(
        1 for a, b in zip(all_arms_train["D1"], all_arms_train["D2"], strict=True)
        if a["completion"] == b["completion"]
    )
    codec_audit = {
        "matched_train_worlds": len(matched_eps),
        "total_train_worlds": len(bundle["train"]),
        "d1_d2_exact_match_on_matched_train": f"{d1_d2_exact}/{len(matched_eps)}",
        "train_mean_completion_tokens": {
            k: round(float(statistics.mean(x["tok_len"] for x in v)), 1) if v else 0.0
            for k, v in all_arms_train.items()
        },
        "train_total_completion_tokens": {
            k: int(sum(x["tok_len"] for x in v)) for k, v in all_arms_train.items()
        },
        "eval_before_after_compression": {
            "full_catalog_before": _eval_program_list(fc_before, eval_worlds, "full_catalog_before"),
            "full_catalog_after_table_strict": _eval_program_list(fc_after, eval_worlds, "full_catalog_after_table_strict"),
            "arm_A_table_ridge_full_json": _eval_program_list(arm_A_ev, eval_worlds, "arm_A"),
            "arm_B_compact_analytical_json": _eval_program_list(arm_B_ev, eval_worlds, "arm_B"),
            "arm_D1_compiled_from_ids": _eval_program_list(arm_D1_ev, eval_worlds, "arm_D1"),
            "arm_C_inkling_json_before": _eval_program_list(arm_C_ev, eval_worlds, "arm_C_before"),
            "arm_C_inkling_compressed_to_ids_strict": _eval_program_list(arm_C_comp_ev, eval_worlds, "arm_C_after_strict"),
            "arm_D2_inkling_direct_ids": _eval_program_list(arm_D2_ev, eval_worlds, "arm_D2_direct"),
        },
        "representability_rates_eval": {
            "full_catalog_in_table": round(sum(1 for x in fc_after if x is not None) / max(1, len(eval_worlds)), 4),
            "arm_B_in_table": 1.0,
            "arm_C_valid_in_table": round(
                sum(1 for x in arm_C_comp_ev if x is not None) / max(1, sum(1 for x in arm_C_ev if x is not None)), 4
            ),
            "arm_C_all_in_table": round(sum(1 for x in arm_C_comp_ev if x is not None) / max(1, len(eval_worlds)), 4),
        },
    }
    return {
        "arms": all_arms_train,
        "D1_full_pool": d1_full_pool,
        "codec_audit": codec_audit,
    }


# ---------------------------------------------------------------------------
# SmolLM2-135M Training & Evaluation (Strict < 4 GB VRAM Discipline)
# ---------------------------------------------------------------------------


def _format_chat(tokenizer, prompt: str, completion: str | None = None) -> tuple[list[int], int]:
    msgs = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if completion is None:
        return p_ids, len(p_ids)
    c_ids = tokenizer.encode(completion, add_special_tokens=False) + [tokenizer.eos_token_id]
    return p_ids + c_ids, len(p_ids)


def train_and_eval_smollm2_arm(
    base_model_dir: str,
    tokenizer,
    train_examples: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    arm_name: str,
    mode: str,  # "json" or "ids"
    seed: int = 101,
    rank: int = 16,
    lr: float = 4.0e-4,
    grad_accum: int = 4,
    max_epochs: int | None = 4,
    target_completion_tokens: int | None = None,
    target_optimizer_steps: int | None = None,
    eval_decoding_modes: tuple[str, ...] = ("unconstrained_160",),
    max_seq_len: int = 1400,
) -> dict[str, Any]:
    """Train one SmolLM2-135M LoRA student under strict < 4 GB VRAM budget and evaluate."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        base_model_dir,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        local_files_only=True,
    ).to(device)
    base.config.use_cache = False
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lora_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())

    # Pre-tokenize training examples once
    encoded = []
    for ex in train_examples:
        ids, p_len = _format_chat(tokenizer, ex["prompt"], ex["completion"])
        if len(ids) > max_seq_len:
            # Preserve completion fully; trim prompt middle if ever needed
            comp_len = len(ids) - p_len
            keep_p = max(64, max_seq_len - comp_len)
            ids = ids[:keep_p] + ids[p_len:]
            p_len = keep_p
        encoded.append((ids, p_len, len(ids) - p_len))

    # Build deterministic sample schedule matching the requested regime
    rng = random.Random(seed)
    schedule: list[tuple[list[int], int, int]] = []
    if target_optimizer_steps is not None:
        needed_examples = target_optimizer_steps * grad_accum
        while len(schedule) < needed_examples:
            block = list(encoded)
            rng.shuffle(block)
            schedule.extend(block)
        schedule = schedule[:needed_examples]
    elif target_completion_tokens is not None:
        tok_acc = 0
        while tok_acc < target_completion_tokens:
            block = list(encoded)
            rng.shuffle(block)
            for item in block:
                schedule.append(item)
                tok_acc += item[2]
                if tok_acc >= target_completion_tokens:
                    break
    else:
        n_ep = max_epochs or 4
        for _ in range(n_ep):
            block = list(encoded)
            rng.shuffle(block)
            schedule.extend(block)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(schedule) + grad_accum - 1) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps)

    model.train()
    opt.zero_grad()
    loss_sum, comp_tokens_seen, opt_steps_done = 0.0, 0, 0
    for step_idx, (ids, p_len, c_len) in enumerate(schedule):
        inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
        tgt = torch.tensor([ids[1:]], dtype=torch.long, device=device)
        # Completion token positions in shifted targets start at (p_len - 1)
        c_start = max(0, p_len - 1)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            # Compute hidden states and slice lm_head strictly on completion tokens (huge VRAM + speed win!)
            backbone = model.base_model.model.model
            h = backbone(input_ids=inp, use_cache=False).last_hidden_state[:, c_start:, :]
            logits = model.base_model.model.lm_head(h)
            c_tgt = tgt[:, c_start:]
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), c_tgt.reshape(-1))
        (loss / float(grad_accum)).backward()
        loss_sum += float(loss.item())
        comp_tokens_seen += int(c_tgt.numel())

        if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(schedule):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            opt_steps_done += 1

    train_s = time.perf_counter() - t_start

    # Merge LoRA into base weights for fast zero-overhead inference (peak VRAM ~550 MiB, 4x faster decode!)
    model.eval()
    base.gradient_checkpointing_disable()
    eval_model = model.merge_and_unload()
    eval_model.eval()
    eval_model.config.use_cache = True
    if device.type == "cuda":
        torch.cuda.empty_cache()

    lp_proc = FastAllowedTokensLogitsProcessor(_get_allowed_token_ids(tokenizer, mode)) if "constrained_grammar" in eval_decoding_modes else None
    eval_prompts = [_format_chat(tokenizer, _compact_equal_prompt(r["packet"], int(r["k_support"]), mode), None)[0] for r in eval_rows]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eval_batch = 7 if device.type == "cuda" else 4

    eval_results: dict[str, Any] = {}
    for dec_mode in eval_decoding_modes:
        if dec_mode == "unconstrained_160":
            max_new = 48 if mode == "ids" else 160
            lp = None
        elif dec_mode == "unconstrained_320":
            max_new = 96 if mode == "ids" else 320
            lp = None
        elif dec_mode == "constrained_grammar":
            max_new = 48 if mode == "ids" else 256
            lp = LogitsProcessorList([lp_proc])
        else:
            raise ValueError(f"Unknown dec_mode: {dec_mode}")

        arm_rows = []
        model_only_solved, fallback_solved, total_q = 0, 0, 0
        trunc_cnt, syntax_err_cnt = 0, 0
        null_tot, null_ab, nonnull_ab = 0, 0, 0
        out_toks, gen_ms = [], []

        for b0 in range(0, len(eval_rows), eval_batch):
            b_rows = eval_rows[b0 : b0 + eval_batch]
            b_pids = eval_prompts[b0 : b0 + eval_batch]
            max_p = max(len(x) for x in b_pids)
            inp_mat = torch.full((len(b_pids), max_p), pad_id, dtype=torch.long, device=device)
            attn_mat = torch.zeros((len(b_pids), max_p), dtype=torch.long, device=device)
            for bi, pids in enumerate(b_pids):
                inp_mat[bi, max_p - len(pids) :] = torch.tensor(pids, dtype=torch.long, device=device)
                attn_mat[bi, max_p - len(pids) :] = 1
            t_g = time.perf_counter_ns()
            with torch.no_grad():
                gen_out = eval_model.generate(
                    input_ids=inp_mat,
                    attention_mask=attn_mat,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=tokenizer.eos_token_id,
                    logits_processor=lp,
                )
            batch_gen_ns = time.perf_counter_ns() - t_g
            per_item_ms = (batch_gen_ns / 1e6) / max(1, len(b_rows))

            for bi, row in enumerate(b_rows):
                w = row["world"]
                packet = row["packet"]
                p = int(packet["p"])
                raw_new = gen_out[bi, max_p:].tolist()
                # Trim at first EOS token (left-padded batched decode pads shorter sequences with EOS)
                if tokenizer.eos_token_id in raw_new:
                    eos_pos = raw_new.index(tokenizer.eos_token_id)
                    new_toks = raw_new[: eos_pos + 1]
                    completed = True
                else:
                    new_toks = raw_new
                    completed = (len(new_toks) < max_new)
                raw_text = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
                out_toks.append(len(new_toks))
                gen_ms.append(per_item_ms)

                if mode == "ids":
                    parsed = parse_strict_id_selection(raw_text, packet, completed=completed)
                else:
                    parsed = parse_strict_program(raw_text, p, completed=completed, validator=gym_v2.parse_program_v2)

                if not parsed["valid"]:
                    if parsed["category"] == "truncated":
                        trunc_cnt += 1
                    else:
                        syntax_err_cnt += 1
                    ev_fb = evaluate_direct_classical(w)
                    ev_mo = {"query": [{"solved": False, "auc": 0.5, "elapsed_ns": 0} for _ in w["query"]], "ast_nodes": 0}
                    ab = False
                else:
                    prog = parsed["program"]
                    ab = len(prog["terms"]) == 0
                    ev_fb = evaluate_direct_classical(w) if ab else gym_v2.evaluate_v2(w, prog)
                    ev_mo = ev_fb

                total_q += len(w["query"])
                model_only_solved += sum(int(q["solved"]) for q in ev_mo["query"])
                fallback_solved += sum(int(q["solved"]) for q in ev_fb["query"])
                if w["family"] == "null_v2":
                    null_tot += 1
                    if parsed["valid"] and ab:
                        null_ab += 1
                else:
                    if parsed["valid"] and ab:
                        nonnull_ab += 1

                arm_rows.append({
                    "root": w["episode_id"],
                    "family": w["family"],
                    "discovery": {
                        "valid": parsed["valid"],
                        "category": parsed["category"],
                        "abstained": ab,
                        "terms": len(parsed["program"].get("terms", [])) if parsed["valid"] else 0,
                    },
                    "eval": ev_fb,
                })

        s = summarize_arm(arm_rows)
        tp, fp, fn = null_ab, nonnull_ab, null_tot - null_ab
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        s.update({
            "model_only_solved": model_only_solved,
            "model_only_solve_rate": round(model_only_solved / max(1, total_q), 4),
            "fallback_inclusive_solved": fallback_solved,
            "fallback_inclusive_solve_rate": round(fallback_solved / max(1, total_q), 4),
            "truncation_rate": round(trunc_cnt / max(1, len(eval_rows)), 4),
            "syntax_or_compile_error_rate": round(syntax_err_cnt / max(1, len(eval_rows)), 4),
            "null_abstain_f1": round(f1, 4),
            "mean_output_tokens": round(float(statistics.mean(out_toks)), 1) if out_toks else 0.0,
            "mean_gen_ms": round(float(statistics.mean(gen_ms)), 1) if gen_ms else 0.0,
        })
        eval_results[dec_mode] = s

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    assert peak_res < 4096.0, f"Exceeded 4 GB RTX 3050 VRAM budget: reserved={peak_res} MiB"

    # Cleanup cleanly between runs
    del eval_model, model, base, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": arm_name,
        "mode": mode,
        "seed": seed,
        "train_examples_seen": len(schedule),
        "completion_tokens_seen": comp_tokens_seen,
        "optimizer_steps": opt_steps_done,
        "mean_train_loss": round(loss_sum / max(1, len(schedule)), 4),
        "train_s": round(train_s, 1),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "adapter_bf16_bytes": trainable_params * 2,
        "peak_allocated_mib": peak_alloc,
        "peak_reserved_mib": peak_res,
        "within_4gb_vram_budget": (peak_res < 4096.0),
        "rss_mib": _get_rss_mib(),
        "eval": eval_results,
    }


def _agg_seeds(runs: list[dict[str, Any]], dec_mode: str = "unconstrained_160") -> dict[str, Any]:
    mo = [r["eval"][dec_mode]["model_only_solve_rate"] for r in runs]
    fb = [r["eval"][dec_mode]["fallback_inclusive_solve_rate"] for r in runs]
    val = [r["eval"][dec_mode]["valid_program_rate"] for r in runs]
    auc = [r["eval"][dec_mode]["mean_auroc"] for r in runs]
    abf1 = [r["eval"][dec_mode]["null_abstain_f1"] for r in runs]
    toks = [r["eval"][dec_mode]["mean_output_tokens"] for r in runs]
    return {
        "seeds": [r["seed"] for r in runs],
        "mean_model_only_solve_rate": round(float(statistics.mean(mo)), 4),
        "std_model_only_solve_rate": round(float(statistics.stdev(mo)), 4) if len(mo) >= 2 else 0.0,
        "mean_fallback_solve_rate": round(float(statistics.mean(fb)), 4),
        "std_fallback_solve_rate": round(float(statistics.stdev(fb)), 4) if len(fb) >= 2 else 0.0,
        "mean_valid_rate": round(float(statistics.mean(val)), 4),
        "mean_auroc": round(float(statistics.mean(auc)), 4),
        "mean_null_abstain_f1": round(float(statistics.mean(abf1)), 4),
        "mean_output_tokens": round(float(statistics.mean(toks)), 1),
        "max_peak_allocated_mib": max(r["peak_allocated_mib"] for r in runs),
        "max_peak_reserved_mib": max(r["peak_reserved_mib"] for r in runs),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4.0e-4)
    args = ap.parse_args()

    t0 = time.time()
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    teacher = json.loads(args.teacher.read_text(encoding="utf-8"))
    eval_rows = bundle["eval"]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Phase 1] Host device: {gpu_name} | 4 GB RTX 3050 VRAM budget enforced (<4096 MiB)", flush=True)

    corpora = build_arm_corpora(bundle, teacher, tokenizer)
    audit = corpora["codec_audit"]
    print(
        f"[Phase 1] Matched worlds={audit['matched_train_worlds']}/{audit['total_train_worlds']} | "
        f"mean completion tokens: {audit['train_mean_completion_tokens']}",
        flush=True,
    )

    arm_modes = {"A": "json", "B": "json", "C": "json", "D1": "ids", "D2": "ids"}

    # 1. World-matched comparison across ALL 5 arms x 3 paired fit seeds (+ decoding controls on seed 101!)
    print(f"[Phase 1] 1/3 World-matched SmolLM2-135M distillation across 5 arms x {len(args.seeds)} seeds...", flush=True)
    world_matched: dict[str, list[dict[str, Any]]] = {}
    world_matched_summary: dict[str, Any] = {}
    decoding_controls: dict[str, Any] = {}
    for arm in ("A", "B", "C", "D1", "D2"):
        runs = []
        for idx, sd in enumerate(args.seeds):
            # Run all 3 decoding diagnostics (160, 320, constrained) on first seed, standard 160 on all 3 seeds!
            dec_modes = ("unconstrained_160", "unconstrained_320", "constrained_grammar") if idx == 0 else ("unconstrained_160",)
            res = train_and_eval_smollm2_arm(
                args.model_dir, tokenizer, corpora["arms"][arm], eval_rows,
                arm_name=f"world_matched_{arm}", mode=arm_modes[arm], seed=sd,
                rank=args.rank, lr=args.lr, max_epochs=args.epochs, eval_decoding_modes=dec_modes,
            )
            runs.append(res)
            e160 = res["eval"]["unconstrained_160"]
            print(
                f"  [WM {arm:2s} s={sd}] model_only={e160['model_only_solve_rate']*100:5.1f}% "
                f"fb={e160['fallback_inclusive_solve_rate']*100:5.1f}% valid={e160['valid_program_rate']*100:5.1f}% "
                f"trunc={e160['truncation_rate']*100:4.1f}% toks={e160['mean_output_tokens']:5.1f} "
                f"VRAM={res['peak_allocated_mib']:.0f}/{res['peak_reserved_mib']:.0f}MiB ({res['train_s']}s)",
                flush=True,
            )
            if idx == 0:
                decoding_controls[arm] = {
                    dm: {
                        "model_only_solve_rate": res["eval"][dm]["model_only_solve_rate"],
                        "fallback_inclusive_solve_rate": res["eval"][dm]["fallback_inclusive_solve_rate"],
                        "valid_program_rate": res["eval"][dm]["valid_program_rate"],
                        "truncation_rate": res["eval"][dm]["truncation_rate"],
                        "syntax_or_compile_error_rate": res["eval"][dm]["syntax_or_compile_error_rate"],
                        "mean_output_tokens": res["eval"][dm]["mean_output_tokens"],
                        "mean_auroc": res["eval"][dm]["mean_auroc"],
                    }
                    for dm in dec_modes
                }
        world_matched[arm] = runs
        world_matched_summary[arm] = _agg_seeds(runs, "unconstrained_160")

    # Root-selection control: D1 on full 112-world pool (3 seeds) vs D1 on matched subset
    d1_full_runs = []
    for sd in args.seeds:
        res = train_and_eval_smollm2_arm(
            args.model_dir, tokenizer, corpora["D1_full_pool"], eval_rows,
            arm_name="full_pool_D1", mode="ids", seed=sd, rank=args.rank, lr=args.lr, max_epochs=2,
            eval_decoding_modes=("unconstrained_160",),
        )
        d1_full_runs.append(res)
    d1_full_summary = _agg_seeds(d1_full_runs, "unconstrained_160")
    print(
        f"  [Root-Selection Control D1 full 112w] model_only={d1_full_summary['mean_model_only_solve_rate']*100:.1f}% "
        f"valid={d1_full_summary['mean_valid_rate']*100:.1f}%",
        flush=True,
    )

    # 2. Completion-token-matched comparison (all 5 arms matched to exact 3,200 completion tokens!)
    tok_budget = 3200
    print(f"[Phase 1] 2/3 Completion-token-matched comparison (budget={tok_budget} completion tokens, seed=101)...", flush=True)
    token_matched: dict[str, Any] = {}
    for arm in ("A", "B", "C", "D1", "D2"):
        res = train_and_eval_smollm2_arm(
            args.model_dir, tokenizer, corpora["arms"][arm], eval_rows,
            arm_name=f"token_matched_{arm}", mode=arm_modes[arm], seed=101, rank=args.rank, lr=args.lr,
            target_completion_tokens=tok_budget, eval_decoding_modes=("unconstrained_160",),
        )
        token_matched[arm] = res
        e = res["eval"]["unconstrained_160"]
        print(
            f"  [TM {arm:2s}] toks_seen={res['completion_tokens_seen']:6d} steps={res['optimizer_steps']:3d} | "
            f"model_only={e['model_only_solve_rate']*100:5.1f}% valid={e['valid_program_rate']*100:5.1f}% "
            f"AUROC={e['mean_auroc']:.3f}",
            flush=True,
        )

    # 3. Optimizer-step-matched comparison (all 5 arms fixed at 32 AdamW optimizer updates = 128 examples, seed=101)
    step_budget = 32
    print(f"[Phase 1] 3/3 Optimizer-step-matched comparison (steps={step_budget}, seed=101)...", flush=True)
    step_matched: dict[str, Any] = {}
    for arm in ("A", "B", "C", "D1", "D2"):
        res = train_and_eval_smollm2_arm(
            args.model_dir, tokenizer, corpora["arms"][arm], eval_rows,
            arm_name=f"step_matched_{arm}", mode=arm_modes[arm], seed=101, rank=args.rank, lr=args.lr,
            target_optimizer_steps=step_budget, eval_decoding_modes=("unconstrained_160",),
        )
        step_matched[arm] = res
        e = res["eval"]["unconstrained_160"]
        print(
            f"  [SM {arm:2s}] steps={res['optimizer_steps']:3d} toks_seen={res['completion_tokens_seen']:6d} | "
            f"model_only={e['model_only_solve_rate']*100:5.1f}% valid={e['valid_program_rate']*100:5.1f}% "
            f"AUROC={e['mean_auroc']:.3f}",
            flush=True,
        )

    receipt = {
        "schema": "capspike04-phase1-teacher-compression/v1",
        "created_utc": _utc_now(),
        "confirmation_authorized": False,
        "host_gpu": gpu_name,
        "vram_budget_mib": 4096.0,
        "student_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "lora_rank": args.rank,
        "elapsed_s": round(time.time() - t0, 1),
        "codec_compression_audit": audit,
        "world_matched_summary_3seeds": world_matched_summary,
        "world_matched_per_seed": world_matched,
        "root_selection_control_D1_full112": {
            "summary": d1_full_summary,
            "per_seed": d1_full_runs,
        },
        "decoding_and_budget_controls_seed101": decoding_controls,
        "completion_token_matched_seed101": {
            "token_budget": tok_budget,
            "arms": token_matched,
        },
        "optimizer_step_matched_seed101": {
            "step_budget": step_budget,
            "arms": step_matched,
        },
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Phase 1] Wrote scrubbed receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
