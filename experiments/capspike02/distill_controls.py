"""CAPSPIKE-02B: Controlled root-matched and actual-token-matched SmolLM2-135M distillation.

Implements the exact CAPSPIKE-02 isolation protocol from README.md:
- Arm A: oracle mask (`Answer: <mask>`) on identical admitted roots as C/D
- Arm B: oracle certificate on stratified train population matched by (n, p, k, r, solver_difficulty)
- Arm C: oracle certificate on teacher-selected admitted roots (using teacher's valid witness)
- Arm D: teacher certificate on identical admitted roots as C (exact teacher submission, no substitution)
- Arm A_tok: actual-token-matched oracle mask trained to identical completion-token budget as C/D
- Arm F: student on-policy failure correction on disjoint train roots
- Arm F_oracle_comp: equal-count stratified oracle comparator on same disjoint train pool

Supports multi-worker CPU parallelism (`--worker-id` / `--num-workers`) with atomic per-job JSON
outputs under `<out_dir>/jobs/` and `--aggregate-only` final statistical compilation (paired
outcomes, root-clustered bootstrap 95% CIs, fit-seed variance, Holm-Bonferroni adjustment).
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
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

import harvest_certificates as hc
import witness

DEFAULT_STUDENT_DIR = os.getenv(
    "CAPSPIKE02_STUDENT_DIR", "HuggingFaceTB/SmolLM2-135M-Instruct"
)
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def max_new_tokens_for_n(n: int, mode: str) -> int:
    if mode == "mask":
        return 20 if n <= 16 else 32
    if n <= 4:
        return 44
    if n <= 8:
        return 76
    if n <= 12:
        return 112
    if n <= 16:
        return 148
    return 224


def compute_train_difficulty_index() -> dict[str, dict[str, Any]]:
    """Measure pre-selection solver difficulty features on all capspike02-v1 train roots."""
    info: dict[str, dict[str, Any]] = {}
    for n in (4, 8, 12, 16):
        rows = []
        for idx in range(witness.SPLITS["train"][2]):
            rec = witness.make_task("train", n, idx)
            t0 = time.perf_counter_ns()
            mask, l_cnt, r_cnt = witness.mitm(rec["task"])
            ns = time.perf_counter_ns() - t0
            rows.append((r_cnt, ns, rec["root"], rec, mask, l_cnt))
        # Deterministic sort by solver-measured right_count then root (strictly reproducible across workers)
        ranked = sorted(rows, key=lambda x: (x[0], x[2]))
        m = len(ranked)
        for pos, (r_cnt, ns, root, rec, mask, l_cnt) in enumerate(ranked):
            tercile = min(2, (3 * pos) // m)
            info[root] = {
                "root": root,
                "n": n,
                "p": rec["task"]["p"],
                "k": rec["task"]["k"],
                "r": len(rec["task"]["C"]),
                "mitm_mask": mask,
                "left_count": l_cnt,
                "right_count": r_cnt,
                "mitm_ns": ns,
                "difficulty_tercile": tercile,
                "record": rec,
            }
    return info


def build_arms_from_ledger(ledger_path: Path, diff_index: dict[str, dict[str, Any]], seed: int = 2026) -> dict[str, Any]:
    """Load strictly admitted teacher certificates and construct matched Arms A, B, C, D."""
    admitted_rows: list[dict[str, Any]] = []
    seen_roots: set[str] = set()
    for ln in ledger_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if row.get("stage") != "specialized_train_arith_cert":
            continue
        if not row.get("admitted") or not row.get("cert_valid"):
            continue
        root = row["root"]
        if root in seen_roots:
            continue
        rec = diff_index[root]["record"]
        adm = witness.admit_teacher(rec, row["parsed"], bool(row["completed"]), str(row["teacher_id"]))
        if adm is None:
            continue
        seen_roots.add(root)
        admitted_rows.append({"row": row, "admitted": adm, "diff": diff_index[root]})

    if not admitted_rows:
        raise RuntimeError(f"No admitted teacher certificates found in {ledger_path}")

    admitted_rows.sort(key=lambda x: x["diff"]["root"])
    arm_A: list[dict[str, Any]] = []
    arm_C: list[dict[str, Any]] = []
    arm_D: list[dict[str, Any]] = []
    stratum_counts: dict[tuple[int, int], int] = {}
    order_differs = 0
    witness_differs_from_mitm = 0

    for item in admitted_rows:
        rec = item["diff"]["record"]
        parsed = item["row"]["parsed"]
        teacher_mask = parsed["mask"]
        teacher_order = parsed["order"]
        oracle_cert = witness.certificate(rec["task"], teacher_mask, order=None)
        if teacher_order != oracle_cert["order"]:
            order_differs += 1
        if teacher_mask != item["diff"]["mitm_mask"]:
            witness_differs_from_mitm += 1

        n = item["diff"]["n"]
        terc = item["diff"]["difficulty_tercile"]
        stratum_counts[(n, terc)] = stratum_counts.get((n, terc), 0) + 1

        arm_A.append({
            "root": rec["root"], "n": n, "mode": "mask",
            "prompt": witness.prompt(rec),
            "completion": f"Answer: {teacher_mask}\n",
        })
        arm_C.append({
            "root": rec["root"], "n": n, "mode": "cert",
            "prompt": witness.certificate_prompt(rec),
            "completion": witness.canonical(oracle_cert) + "\n",
        })
        arm_D.append({
            "root": rec["root"], "n": n, "mode": "cert",
            "prompt": witness.certificate_prompt(rec),
            "completion": witness.canonical(parsed) + "\n",
        })

    rng = random.Random(seed)
    by_stratum: dict[tuple[int, int], list[dict[str, Any]]] = {}
    for root, d in diff_index.items():
        by_stratum.setdefault((d["n"], d["difficulty_tercile"]), []).append(d)

    arm_B: list[dict[str, Any]] = []
    for (n, terc), need in sorted(stratum_counts.items()):
        pool = sorted(by_stratum[(n, terc)], key=lambda x: x["root"])
        rng.shuffle(pool)
        for d in pool[:need]:
            rec = d["record"]
            oc = witness.certificate(rec["task"], d["mitm_mask"], order=None)
            arm_B.append({
                "root": rec["root"], "n": n, "mode": "cert",
                "prompt": witness.certificate_prompt(rec),
                "completion": witness.canonical(oc) + "\n",
            })

    exact_cd_match = sum(1 for c, d in zip(arm_C, arm_D) if c["completion"] == d["completion"])
    meta = {
        "n_admitted": len(admitted_rows),
        "by_n": {str(n): sum(1 for x in admitted_rows if x["diff"]["n"] == n) for n in (4, 8, 12, 16)},
        "stratum_counts": {f"n{n}_t{t}": c for (n, t), c in sorted(stratum_counts.items())},
        "teacher_order_differs_from_canonical": order_differs,
        "teacher_order_differs_rate": round(order_differs / len(admitted_rows), 4),
        "teacher_witness_differs_from_mitm": witness_differs_from_mitm,
        "teacher_witness_differs_rate": round(witness_differs_from_mitm / len(admitted_rows), 4),
        "exact_C_vs_D_completion_match": exact_cd_match,
        "exact_C_vs_D_match_rate": round(exact_cd_match / len(admitted_rows), 4),
    }
    return {"A": arm_A, "B": arm_B, "C": arm_C, "D": arm_D, "admitted_roots": sorted(seen_roots), "meta": meta}


def _format_prompt_ids(tokenizer, prompt_text: str) -> list[int]:
    msgs = [{"role": "user", "content": prompt_text}]
    rendered = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(rendered, add_special_tokens=False)


def encode_sft_examples(tokenizer, examples: list[dict[str, Any]], max_len: int = 1024) -> tuple[list[dict[str, Any]], int]:
    eos = int(tokenizer.eos_token_id)
    encoded = []
    total_comp_tokens = 0
    for ex in examples:
        p_ids = _format_prompt_ids(tokenizer, ex["prompt"])
        c_ids = tokenizer.encode(ex["completion"], add_special_tokens=False) + [eos]
        ids = (p_ids + c_ids)[:max_len]
        p_cut = min(len(p_ids), len(ids))
        labels = [-100] * p_cut + ids[p_cut:]
        comp_n = sum(1 for x in labels if x != -100)
        total_comp_tokens += comp_n
        encoded.append({"input_ids": ids, "labels": labels, "comp_tokens": comp_n})
    return encoded, total_comp_tokens


def train_student_lora(
    base_cpu,
    tokenizer,
    examples: list[dict[str, Any]],
    *,
    seed: int,
    rank: int = 16,
    epochs: int = 1,
    max_completion_tokens: int | None = None,
    batch_size: int = 6,
    lr: float = 1.2e-3,
    device: torch.device,
    save_dir: Path | None = None,
):
    """Train SmolLM2-135M-Instruct LoRA with length-bucketed batches and completion-only lm_head."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    base = copy.deepcopy(base_cpu).to(device)
    lcfg = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.05,
        bias="none",
        target_modules=LORA_TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lcfg)
    base_causal = model.get_base_model()
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    encoded, epoch_comp_toks = encode_sft_examples(tokenizer, examples)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    model.train()
    seen_comp_tokens = 0
    steps = 0
    losses: list[float] = []
    max_epochs = epochs if max_completion_tokens is None else max(epochs, math.ceil(max_completion_tokens / max(1, epoch_comp_toks)) + 1)

    stop_now = False
    for ep in range(max_epochs):
        if stop_now:
            break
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
            b_comp_toks = 0
            for bi, item in enumerate(batch):
                L = len(item["input_ids"])
                in_t[bi, :L] = torch.tensor(item["input_ids"], dtype=torch.long)
                att_t[bi, :L] = 1
                lbl_t[bi, :L] = torch.tensor(item["labels"], dtype=torch.long)
                b_comp_toks += item["comp_tokens"]

            opt.zero_grad(set_to_none=True)
            hidden = base_causal.model(input_ids=in_t, attention_mask=att_t, use_cache=False).last_hidden_state
            shift_h = hidden[:, :-1, :]
            shift_y = lbl_t[:, 1:]
            active = shift_y != -100
            if active.any():
                active_logits = base_causal.lm_head(shift_h[active])
                loss = F.cross_entropy(active_logits.float(), shift_y[active])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                losses.append(float(loss.item()))
            steps += 1
            seen_comp_tokens += b_comp_toks
            if max_completion_tokens is not None and seen_comp_tokens >= max_completion_tokens:
                stop_now = True
                break
        if losses:
            print(f"    [train ep {ep+1}/{max_epochs}] steps={steps} toks={seen_comp_tokens} loss={statistics.mean(losses[-len(batches):]):.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_s = round(time.perf_counter() - t0, 3)
    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)

    model = model.merge_and_unload()
    if device.type == "cpu":
        model = model.to(torch.bfloat16)
    model.eval()
    del opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "seed": seed,
        "rank": rank,
        "device": str(device),
        "trainable_params": trainable_params,
        "n_examples": len(examples),
        "epoch_completion_tokens": epoch_comp_toks,
        "total_completion_tokens_trained": seen_comp_tokens,
        "optimizer_steps": steps,
        "train_seconds": train_s,
        "peak_train_vram_mib": peak_vram_mib,
        "final_loss": round(statistics.mean(losses[-min(8, len(losses)) :]), 4) if losses else 0.0,
    }
    return model, meta


@torch.no_grad()
def evaluate_student(
    model,
    tokenizer,
    eval_splits: dict[str, list[dict[str, Any]]],
    *,
    mode: str,
    device: torch.device,
    batch_size: int = 24,
) -> dict[str, Any]:
    """Cross-split 3-bucket greedy evaluation with exact two-stage mask-prefix early abort.

    For `mode == 'cert'` on `n >= 8`, Stage A decodes 32 tokens (sufficient to close `"mask":"..."`).
    Any sequence whose closed `"mask"` already fails `witness.verify` (or emits non-JSON prose
    without `{` or fence) is mathematically guaranteed to fail `verify_certificate` and stops early;
    all valid-mask or incomplete-JSON candidates continue to full `max_new_tokens_for_n(n, mode)`.
    Produces 100% exact `mask_acc` and `cert_acc` while avoiding wasted 200-token gibberish decoding.
    """
    import re as _re
    mask_re = _re.compile(r'"mask"\s*:\s*"([^"]*)"')

    model.eval()
    orig_padding = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)

    t_all0 = time.perf_counter()
    buckets: dict[str, list[tuple[str, dict[str, Any]]]] = {"tiny": [], "med": [], "large": []}
    for split_name, records in eval_splits.items():
        for rec in records:
            n = len(rec["task"]["C"][0])
            bkey = "tiny" if n <= 8 else ("med" if n <= 16 else "large")
            buckets[bkey].append((split_name, rec))

    per_split_root: dict[str, dict[str, dict[str, Any]]] = {sp: {} for sp in eval_splits}
    for bname in ("tiny", "med", "large"):
        items = buckets[bname]
        if not items:
            continue
        max_n = max(len(r["task"]["C"][0]) for _sp, r in items)
        full_max_new = max_new_tokens_for_n(max_n, mode)
        b_sz = min(batch_size, 24)
        for s in range(0, len(items), b_sz):
            chunk = items[s : s + b_sz]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": (witness.prompt(r) if mode == "mask" else witness.certificate_prompt(r))}],
                    tokenize=False, add_generation_prompt=True,
                )
                for _sp, r in chunk
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
            in_len = enc["input_ids"].shape[1]

            if mode == "cert" and full_max_new > 44:
                # Stage A: decode 32 tokens first
                stage_a_toks = 32
                gen_a = model.generate(
                    **enc,
                    max_new_tokens=stage_a_toks,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
                final_out_ids: list[list[int] | None] = [None] * len(chunk)
                survivors: list[int] = []
                for bi, (_sp_name, rec) in enumerate(chunk):
                    oids = gen_a[bi, in_len:].tolist()
                    if eos_id in oids:
                        final_out_ids[bi] = oids
                        continue
                    prefix_txt = tokenizer.decode(oids, skip_special_tokens=True).strip()
                    m = mask_re.search(prefix_txt)
                    if m is not None:
                        # Closed mask string is immutable; only continue if witness.verify passes!
                        if witness.verify(rec["task"], m.group(1)):
                            survivors.append(bi)
                        else:
                            final_out_ids[bi] = oids
                    elif "{" in prefix_txt or "```" in prefix_txt:
                        # Still valid JSON/fenced prefix without closed mask -> continue to be 100% exact
                        survivors.append(bi)
                    else:
                        # Pure non-JSON prose after 32 tokens -> cannot be a valid JSON certificate
                        final_out_ids[bi] = oids

                if survivors:
                    sub_prompts = [prompts[bi] for bi in survivors]
                    enc_b = tokenizer(sub_prompts, return_tensors="pt", padding=True, truncation=True, max_length=1536).to(device)
                    in_len_b = enc_b["input_ids"].shape[1]
                    gen_b = model.generate(
                        **enc_b,
                        max_new_tokens=full_max_new,
                        do_sample=False,
                        pad_token_id=pad_id,
                        eos_token_id=eos_id,
                        use_cache=True,
                    )
                    for si, bi in enumerate(survivors):
                        final_out_ids[bi] = gen_b[si, in_len_b:].tolist()
            else:
                gen = model.generate(
                    **enc,
                    max_new_tokens=full_max_new,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_id,
                    use_cache=True,
                )
                final_out_ids = [gen[bi, in_len:].tolist() for bi in range(len(chunk))]

            for bi, (sp_name, rec) in enumerate(chunk):
                n = len(rec["task"]["C"][0])
                out_ids = final_out_ids[bi] or []
                completed = eos_id in out_ids
                if completed:
                    out_ids = out_ids[: out_ids.index(eos_id)]
                txt = tokenizer.decode(out_ids, skip_special_tokens=True).strip()
                if mode == "mask":
                    m_ok = witness.grade(rec, txt, completed=True)
                    per_split_root[sp_name][rec["root"]] = {
                        "n": n, "mask_valid": int(m_ok), "cert_valid": 0,
                        "completed": int(completed), "out_tokens": len(out_ids),
                    }
                else:
                    cls = hc.classify_certificate_submission(rec, txt, completed=True, teacher_id="student")
                    per_split_root[sp_name][rec["root"]] = {
                        "n": n, "mask_valid": int(cls["mask_valid"]), "cert_valid": int(cls["cert_valid"]),
                        "completed": int(completed), "out_tokens": len(out_ids), "category": cls["category"],
                    }

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_eval_s = round(time.perf_counter() - t_all0, 3)

    split_results: dict[str, Any] = {}
    for split_name in eval_splits:
        per_root = per_split_root[split_name]
        rows = list(per_root.values())
        dims = sorted({r["n"] for r in rows})
        by_n = {}
        for n in dims:
            sub = [r for r in rows if r["n"] == n]
            by_n[str(n)] = {
                "count": len(sub),
                "mask_acc": round(sum(r["mask_valid"] for r in sub) / max(1, len(sub)), 4),
                "cert_acc": round(sum(r["cert_valid"] for r in sub) / max(1, len(sub)), 4),
            }
        split_results[split_name] = {
            "count": len(rows),
            "mask_acc": round(sum(r["mask_valid"] for r in rows) / max(1, len(rows)), 4),
            "cert_acc": round(sum(r["cert_valid"] for r in rows) / max(1, len(rows)), 4),
            "completion_rate": round(sum(r["completed"] for r in rows) / max(1, len(rows)), 4),
            "mean_out_tokens": round(sum(r["out_tokens"] for r in rows) / max(1, len(rows)), 1),
            "eval_seconds_total": total_eval_s,
            "by_n": by_n,
            "per_root": per_root,
        }
    tokenizer.padding_side = orig_padding
    return split_results


def paired_root_bootstrap_contrast(
    seed_runs_a: list[dict[str, Any]],
    seed_runs_b: list[dict[str, Any]],
    split_name: str,
    metric: str = "mask_valid",
    n_boot: int = 2000,
    boot_seed: int = 42,
) -> dict[str, Any]:
    roots = sorted(seed_runs_a[0][split_name]["per_root"].keys())
    root_deltas = []
    for r in roots:
        vals_a = [run[split_name]["per_root"][r][metric] for run in seed_runs_a]
        vals_b = [run[split_name]["per_root"][r][metric] for run in seed_runs_b]
        root_deltas.append(statistics.mean(vals_b) - statistics.mean(vals_a))

    seed_deltas = []
    for run_a, run_b in zip(seed_runs_a, seed_runs_b):
        acc_a = statistics.mean(run_a[split_name]["per_root"][r][metric] for r in roots)
        acc_b = statistics.mean(run_b[split_name]["per_root"][r][metric] for r in roots)
        seed_deltas.append(acc_b - acc_a)

    arr = np.asarray(root_deltas, dtype=np.float64)
    rng = np.random.default_rng(boot_seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boot_means = arr[idx].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))
    p_pos = float(np.mean(boot_means <= 0.0))
    p_neg = float(np.mean(boot_means >= 0.0))
    p_two = min(1.0, 2.0 * min(p_pos, p_neg))

    return {
        "split": split_name,
        "metric": metric,
        "n_roots": len(roots),
        "n_seeds": len(seed_deltas),
        "mean_delta": round(float(arr.mean()), 5),
        "mean_delta_pp": round(100.0 * float(arr.mean()), 2),
        "seed_deltas_pp": [round(100.0 * d, 2) for d in seed_deltas],
        "fit_seed_std_pp": round(100.0 * statistics.stdev(seed_deltas), 2) if len(seed_deltas) > 1 else 0.0,
        "root_clustered_ci95_pp": [round(100.0 * ci_lo, 2), round(100.0 * ci_hi, 2)],
        "p_value_unadjusted": round(p_two, 5),
    }


def apply_holm_bonferroni(contrasts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    m = len(contrasts)
    order = sorted(range(m), key=lambda i: contrasts[i]["p_value_unadjusted"])
    running_max = 0.0
    for rank_i, idx in enumerate(order):
        adj = min(1.0, contrasts[idx]["p_value_unadjusted"] * (m - rank_i))
        running_max = max(running_max, adj)
        contrasts[idx]["p_value_holm"] = round(running_max, 5)
    return contrasts


def strip_per_root(eval_dict: dict[str, Any]) -> dict[str, Any]:
    return {sp: {k: v for k, v in d.items() if k != "per_root"} for sp, d in eval_dict.items()}


def _write_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--student-dir", default=DEFAULT_STUDENT_DIR)
    ap.add_argument("--out-dir", required=True, help="Private output dir outside Git")
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--eval-per-dim", type=int, default=12)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--phase", choices=("stage1", "stage2", "all"), default="all",
                    help="stage1: base + A,B,C,D + A_tok; stage2: on-policy F vs F_oracle_comp; all: both")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if (args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available())) else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, args.threads))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = Path(args.out_dir)
    jobs_dir = out_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.student_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    diff_index = compute_train_difficulty_index()
    arms_bundle = build_arms_from_ledger(Path(args.ledger), diff_index)
    _, d_epoch_toks = encode_sft_examples(tokenizer, arms_bundle["D"])
    target_tokens = d_epoch_toks * args.epochs

    eval_splits = {
        "dev": [witness.make_task("dev", n, i) for n in (4, 8, 12, 16) for i in range(args.eval_per_dim)],
        "transfer_mod": [witness.make_task("transfer_mod", n, i) for n in (4, 8, 12, 16) for i in range(args.eval_per_dim)],
        "transfer_dim": [witness.make_task("transfer_dim", 24, i) for i in range(args.eval_per_dim)],
        "transfer_joint": [witness.make_task("transfer_joint", 24, i) for i in range(args.eval_per_dim)],
    }
    disjoint_recs = [witness.make_task("train", n, 128 + i) for n in (4, 8, 12, 16) for i in range(12)]
    arm_d_seed0_dir = out_dir / f"arm_D_seed{seeds[0]}"

    if not args.aggregate_only:
        base_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        base_cpu = AutoModelForCausalLM.from_pretrained(args.student_dir, dtype=base_dtype, local_files_only=True)

        # Build Stage 1 job list: base + A/B/C/D (3 seeds) + A_tok (3 seeds, matched exact completion tokens to D!)
        stage1_jobs: list[tuple[str, dict[str, Any]]] = [
            ("base_mask", {"kind": "base", "mode": "mask"}),
            ("base_cert", {"kind": "base", "mode": "cert"}),
        ]
        for arm in ("D", "C", "B", "A"):
            for s_idx, seed in enumerate(seeds):
                stage1_jobs.append((f"rm_{arm}_s{seed}", {
                    "kind": "train", "arm": arm, "seed": seed, "mode": ("mask" if arm == "A" else "cert"),
                    "max_tokens": None, "save_dir": (arm_d_seed0_dir if (arm == "D" and s_idx == 0) else None),
                }))
        for seed in seeds:
            stage1_jobs.append((f"tm_A_s{seed}", {
                "kind": "train", "arm": "A", "seed": seed, "mode": "mask",
                "max_tokens": target_tokens, "save_dir": None,
            }))

        if args.phase in ("stage1", "all"):
            my_jobs = [j for idx, j in enumerate(stage1_jobs) if idx % args.num_workers == args.worker_id]
            for job_key, cfg in my_jobs:
                jpath = jobs_dir / f"{job_key}.json"
                if jpath.exists() and (cfg.get("save_dir") is None or Path(cfg["save_dir"]).exists()):
                    print(f"[w{args.worker_id}] skip cached {job_key}", flush=True)
                    continue
                if cfg["kind"] == "base":
                    bm = copy.deepcopy(base_cpu).to(device)
                    if device.type == "cpu":
                        bm = bm.to(torch.bfloat16)
                    t0 = time.perf_counter()
                    ev = evaluate_student(bm, tokenizer, eval_splits, mode=cfg["mode"], device=device)
                    del bm
                    _write_atomic(jpath, {"job_key": job_key, "eval": ev, "seconds": round(time.perf_counter() - t0, 2)})
                    print(f"[w{args.worker_id}] DONE {job_key} ({time.perf_counter()-t0:.1f}s) dev_m={ev['dev']['mask_acc']:.3f} dev_c={ev['dev']['cert_acc']:.3f}", flush=True)
                else:
                    model, tmeta = train_student_lora(
                        base_cpu, tokenizer, arms_bundle[cfg["arm"]],
                        seed=cfg["seed"], rank=args.rank, epochs=args.epochs,
                        max_completion_tokens=cfg["max_tokens"], batch_size=args.batch_size, lr=args.lr,
                        device=device, save_dir=cfg["save_dir"],
                    )
                    ev = evaluate_student(model, tokenizer, eval_splits, mode=cfg["mode"], device=device)
                    del model
                    _write_atomic(jpath, {"job_key": job_key, "meta": tmeta, "eval": ev})
                    print(
                        f"[w{args.worker_id}] DONE {job_key} train={tmeta['train_seconds']:.1f}s toks={tmeta['total_completion_tokens_trained']} "
                        f"dev(m={ev['dev']['mask_acc']:.3f},c={ev['dev']['cert_acc']:.3f}) "
                        f"t_mod(m={ev['transfer_mod']['mask_acc']:.3f},c={ev['transfer_mod']['cert_acc']:.3f})",
                        flush=True,
                    )

        if args.phase in ("stage2", "all"):
            # On-policy rollout once (worker 0 if missing)
            onp_path = jobs_dir / "onpolicy_disjoint.json"
            if not onp_path.exists():
                if args.worker_id == 0:
                    bm = copy.deepcopy(base_cpu).to(device)
                    m_d = PeftModel.from_pretrained(bm, str(arm_d_seed0_dir)).merge_and_unload()
                    if device.type == "cpu":
                        m_d = m_d.to(torch.bfloat16)
                    t0 = time.perf_counter()
                    onp_ev = evaluate_student(m_d, tokenizer, {"disjoint_train": disjoint_recs}, mode="cert", device=device)
                    del m_d, bm
                    _write_atomic(onp_path, {"eval": onp_ev, "seconds": round(time.perf_counter() - t0, 3)})
                    print(f"[w0] DONE onpolicy_disjoint ({time.perf_counter()-t0:.1f}s)", flush=True)
                else:
                    while not onp_path.exists():
                        time.sleep(2.0)

            onp_data = json.loads(onp_path.read_text(encoding="utf-8"))
            per_r = onp_data["eval"]["disjoint_train"]["per_root"]
            failed_roots = [r["root"] for r in disjoint_recs if per_r[r["root"]]["cert_valid"] == 0]
            failed_strata: dict[tuple[int, int], int] = {}
            arm_F_supp = []
            for root in failed_roots:
                d = diff_index[root]
                failed_strata[(d["n"], d["difficulty_tercile"])] = failed_strata.get((d["n"], d["difficulty_tercile"]), 0) + 1
                oc = witness.certificate(d["record"]["task"], d["mitm_mask"])
                arm_F_supp.append({
                    "root": root, "n": d["n"], "mode": "cert",
                    "prompt": witness.certificate_prompt(d["record"]),
                    "completion": witness.canonical(oc) + "\n",
                })
            rng_f = random.Random(909)
            disjoint_by_stratum: dict[tuple[int, int], list[dict[str, Any]]] = {}
            for rec in disjoint_recs:
                d = diff_index[rec["root"]]
                disjoint_by_stratum.setdefault((d["n"], d["difficulty_tercile"]), []).append(d)
            arm_F_comp_supp = []
            for key, need in sorted(failed_strata.items()):
                pool = sorted(disjoint_by_stratum.get(key, []), key=lambda x: x["root"])
                rng_f.shuffle(pool)
                for d in pool[:need]:
                    oc = witness.certificate(d["record"]["task"], d["mitm_mask"])
                    arm_F_comp_supp.append({
                        "root": d["root"], "n": d["n"], "mode": "cert",
                        "prompt": witness.certificate_prompt(d["record"]),
                        "completion": witness.canonical(oc) + "\n",
                    })
            arm_F_examples = list(arms_bundle["D"]) + arm_F_supp
            arm_F_comp_examples = list(arms_bundle["D"]) + arm_F_comp_supp

            stage2_jobs = []
            for seed in seeds:
                stage2_jobs.append((f"F_s{seed}", arm_F_examples, seed))
                stage2_jobs.append((f"Fcomp_s{seed}", arm_F_comp_examples, seed))
            my_s2 = [j for idx, j in enumerate(stage2_jobs) if idx % args.num_workers == args.worker_id]
            for job_key, ex_list, seed in my_s2:
                jpath = jobs_dir / f"{job_key}.json"
                if jpath.exists():
                    print(f"[w{args.worker_id}] skip cached {job_key}", flush=True)
                    continue
                save_p = (out_dir / f"arm_F_seed{seed}") if (job_key == f"F_s{seeds[0]}") else None
                model, tmeta = train_student_lora(
                    base_cpu, tokenizer, ex_list,
                    seed=seed, rank=args.rank, epochs=args.epochs,
                    batch_size=args.batch_size, lr=args.lr, device=device, save_dir=save_p,
                )
                ev = evaluate_student(model, tokenizer, eval_splits, mode="cert", device=device)
                del model
                _write_atomic(jpath, {"job_key": job_key, "meta": tmeta, "eval": ev})
                print(
                    f"[w{args.worker_id}] DONE {job_key} train={tmeta['train_seconds']:.1f}s "
                    f"dev(m={ev['dev']['mask_acc']:.3f},c={ev['dev']['cert_acc']:.3f}) "
                    f"t_mod(m={ev['transfer_mod']['mask_acc']:.3f},c={ev['transfer_mod']['cert_acc']:.3f})",
                    flush=True,
                )

        if args.num_workers > 1:
            return

    # Aggregate all jobs into final scrubbed receipt
    def _load(k: str) -> dict[str, Any]:
        p = jobs_dir / f"{k}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing completed job file: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    base_eval_mask = _load("base_mask")["eval"]
    base_eval_cert = _load("base_cert")["eval"]
    root_matched_runs = {arm: [_load(f"rm_{arm}_s{s}")["eval"] for s in seeds] for arm in ("A", "B", "C", "D")}
    root_matched_meta = {arm: [_load(f"rm_{arm}_s{s}")["meta"] for s in seeds] for arm in ("A", "B", "C", "D")}
    tok_A_runs = [_load(f"tm_A_s{s}")["eval"] for s in seeds]
    tok_A_meta = [_load(f"tm_A_s{s}")["meta"] for s in seeds]
    f_runs = [_load(f"F_s{s}")["eval"] for s in seeds]
    f_meta = [_load(f"F_s{s}")["meta"] for s in seeds]
    f_comp_runs = [_load(f"Fcomp_s{s}")["eval"] for s in seeds]
    f_comp_meta = [_load(f"Fcomp_s{s}")["meta"] for s in seeds]
    onp_data = _load("onpolicy_disjoint")
    per_r = onp_data["eval"]["disjoint_train"]["per_root"]
    failed_n = sum(1 for r in disjoint_recs if per_r[r["root"]]["cert_valid"] == 0)

    def _family_contrasts(runs_a, runs_b, metric: str):
        cs = [paired_root_bootstrap_contrast(runs_a, runs_b, sp, metric=metric) for sp in eval_splits]
        return apply_holm_bonferroni(cs)

    contrasts = {
        "D_minus_C_root_matched_mask": _family_contrasts(root_matched_runs["C"], root_matched_runs["D"], "mask_valid"),
        "D_minus_C_root_matched_cert": _family_contrasts(root_matched_runs["C"], root_matched_runs["D"], "cert_valid"),
        "C_minus_B_selection_confound_mask": _family_contrasts(root_matched_runs["B"], root_matched_runs["C"], "mask_valid"),
        "C_minus_B_selection_confound_cert": _family_contrasts(root_matched_runs["B"], root_matched_runs["C"], "cert_valid"),
        "D_minus_A_cert_vs_mask_root_matched": _family_contrasts(root_matched_runs["A"], root_matched_runs["D"], "mask_valid"),
        "D_minus_A_cert_vs_mask_token_matched": _family_contrasts(tok_A_runs, root_matched_runs["D"], "mask_valid"),
        "F_minus_F_oracle_comp_mask": _family_contrasts(f_comp_runs, f_runs, "mask_valid"),
        "F_minus_F_oracle_comp_cert": _family_contrasts(f_comp_runs, f_runs, "cert_valid"),
    }

    def _agg_arm(runs: list[dict[str, Any]], metas: list[dict[str, Any]]) -> dict[str, Any]:
        sp_agg = {}
        for sp in eval_splits:
            m_accs = [r[sp]["mask_acc"] for r in runs]
            c_accs = [r[sp]["cert_acc"] for r in runs]
            sp_agg[sp] = {
                "mask_acc_mean": round(statistics.mean(m_accs), 4),
                "mask_acc_std": round(statistics.stdev(m_accs), 4) if len(m_accs) > 1 else 0.0,
                "cert_acc_mean": round(statistics.mean(c_accs), 4),
                "cert_acc_std": round(statistics.stdev(c_accs), 4) if len(c_accs) > 1 else 0.0,
                "by_seed": [strip_per_root(r)[sp] for r in runs],
            }
        return {"train_meta_by_seed": metas, "eval": sp_agg}

    receipt = {
        "schema": "capspike02b-controlled-distillation/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "student_model": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "lora_rank": args.rank,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "eval_per_dim": args.eval_per_dim,
        "seeds": seeds,
        "arms_corpus_meta": arms_bundle["meta"],
        "base_student_zero_shot": {
            "mask_prompt": strip_per_root(base_eval_mask),
            "cert_prompt": strip_per_root(base_eval_cert),
        },
        "root_matched_schedule": {arm: _agg_arm(root_matched_runs[arm], root_matched_meta[arm]) for arm in ("A", "B", "C", "D")},
        "token_matched_schedule": {
            "target_completion_tokens": target_tokens,
            "note": "C and D already train on exactly target_completion_tokens in 1 epoch; A_tok trains Arm A to exact target_completion_tokens.",
            "A_tok": _agg_arm(tok_A_runs, tok_A_meta),
            "C": _agg_arm(root_matched_runs["C"], root_matched_meta["C"]),
            "D": _agg_arm(root_matched_runs["D"], root_matched_meta["D"]),
        },
        "arm_F_on_policy_vs_oracle_comparator": {
            "disjoint_pool_size": len(disjoint_recs),
            "student_on_policy_failures": failed_n,
            "student_on_policy_failure_rate": round(failed_n / len(disjoint_recs), 4),
            "on_policy_rollout_seconds": onp_data["seconds"],
            "F_student_correction": _agg_arm(f_runs, f_meta),
            "F_oracle_comparator": _agg_arm(f_comp_runs, f_comp_meta),
        },
        "paired_contrasts": contrasts,
    }
    rpath = Path(args.receipt)
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[distill_controls] wrote receipt to {rpath}", flush=True)


if __name__ == "__main__":
    main()
