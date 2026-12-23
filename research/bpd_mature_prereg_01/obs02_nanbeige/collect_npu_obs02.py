"""Zero-SFT frozen XDNA2 NPU observer data collector for BPD-NAN-OBS-02.

IMPORTANT PROVENANCE NOTE:
  - Phase 1b (`nanbeige43-3b-bf16`, rope_theta=120M) did NOT save `A0_ordinary_sft`
    LoRA weights or per-item observer vectors to disk.
  - This collector runs the separate frozen quantized proxy `nanbeige-4.2-3b-npu`
    (`Q4_1+Q8_0`, 22 layers x 2 loops = 44 visits, rope_theta=70M) on the AMD Ryzen AI
    XDNA2 NPU (`0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`).
  - Strictly enforces split custody: ONLY `fit_atlas` and `dev_pilot` (`allow_sealed=False`).
  - `heldout_projects` and `confirm` are NEVER accessed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
GYM_DIR = HERE.parent / "gym"
if str(GYM_DIR) not in sys.path:
    sys.path.insert(0, str(GYM_DIR))

import tasks  # noqa: E402

SCHEMA_KEYS = {
    "allocation_feasibility": '{"pick":"',
    "dependency_graph_reasoning": '{"pick":"',
    "state_tracking_counterfactual": '{"state":',
    "evidence_staleness_custody": '{"pick":"',
    "dedup_provenance_curation": '{"keep_count":',
    "strict_json_selection": '{"decision":"',
}


def first_balanced_json(text: str) -> str:
    """Match Phase 1b `_greedy_generate` stopping at `<|im_end|>` or first balanced `{...}`."""
    s = text.split("<|im_end|>")[0].strip()
    start = s.find("{")
    if start < 0:
        return s
    depth = 0
    for i in range(start, len(s)):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start : i + 1]
    return s[start:]


def full_vocab_stats(logits_row: torch.Tensor) -> dict[str, float]:
    lf = logits_row.float()
    top2 = torch.topk(lf, 2).values
    margin = float((top2[0] - top2[1]).item())
    log_p = F.log_softmax(lf, dim=-1)
    p = log_p.exp()
    p1 = float(p.max().item())
    ent = float((-(p * log_p).sum()).item())
    return {"margin": round(margin, 6), "p1": round(p1, 6), "entropy": round(ent, 6)}


def topk_step_stats(vals_row: torch.Tensor) -> dict[str, float]:
    vf = vals_row.float()
    margin = float((vf[0] - vf[1]).item()) if vf.numel() >= 2 else 0.0
    log_p = F.log_softmax(vf, dim=-1)
    p = log_p.exp()
    p1 = float(p[0].item())
    ent = float((-(p * log_p).sum()).item())
    return {"margin": round(margin, 6), "p1_topk": round(p1, 6), "entropy_topk": round(ent, 6)}


def extract_value_token_stats(
    step_tok_strs: list[str],
    step_stats: list[dict[str, float]],
    family: str,
) -> dict[str, float]:
    """Label-free uncertainty over generated tokens inside the JSON answer value span."""
    prefix = SCHEMA_KEYS[family]
    cum = ""
    val_margins: list[float] = []
    val_p1s: list[float] = []
    val_ents: list[float] = []
    first_val_margin = 0.0
    seen_first = False
    is_quoted = prefix.endswith('"')
    for tok_s, st in zip(step_tok_strs, step_stats):
        prev_len = len(cum)
        cum += tok_s
        if not cum.startswith(prefix) and len(cum) <= len(prefix):
            continue
        idx = cum.find(prefix)
        if idx < 0:
            continue
        val_start = idx + len(prefix)
        after = cum[val_start:]
        if is_quoted:
            end_pos = after.find('"')
        else:
            stops = [pos for ch in ("}", ",") if (pos := after.find(ch)) >= 0]
            end_pos = min(stops) if stops else -1
        val_end = val_start + end_pos if end_pos >= 0 else len(cum)
        # Token overlaps [val_start, val_end)
        tok_lo, tok_hi = prev_len, len(cum)
        if tok_hi > val_start and tok_lo < val_end:
            val_margins.append(st["margin"])
            val_p1s.append(st["p1_topk"])
            val_ents.append(st["entropy_topk"])
            if not seen_first:
                first_val_margin = st["margin"]
                seen_first = True
        if end_pos >= 0:
            break
    if not val_margins:
        # Fallback if model deviated from schema prefix: use whole sequence stats
        val_margins = [st["margin"] for st in step_stats] or [0.0]
        val_p1s = [st["p1_topk"] for st in step_stats] or [0.0]
        val_ents = [st["entropy_topk"] for st in step_stats] or [0.0]
        first_val_margin = val_margins[0]
        matched = 0
    else:
        matched = 1
    return {
        "value_span_matched": matched,
        "value_n_tokens": len(val_margins),
        "value_first_margin": round(first_val_margin, 6),
        "value_min_margin": round(min(val_margins), 6),
        "value_mean_margin": round(sum(val_margins) / len(val_margins), 6),
        "value_min_p1_topk": round(min(val_p1s), 6),
        "value_max_entropy_topk": round(max(val_ents), 6),
        "seq_min_margin": round(min(st["margin"] for st in step_stats), 6),
        "seq_mean_margin": round(sum(st["margin"] for st in step_stats) / len(step_stats), 6),
    }


def visit_stats_from_tensor(acts_44_d: np.ndarray, num_layers: int = 22) -> dict[str, list[float]]:
    """Compute Phase-1b-equivalent 66 generic scalars + 22 delta norms + 16 summary stats."""
    f66: list[float] = []
    n0_all: list[float] = []
    n1_all: list[float] = []
    cos_all: list[float] = []
    dn_all: list[float] = []
    for li in range(num_layers):
        v0 = acts_44_d[li].astype(np.float32)
        v1 = acts_44_d[num_layers + li].astype(np.float32)
        n0 = float(np.linalg.norm(v0))
        n1 = float(np.linalg.norm(v1))
        denom = n0 * n1
        cos01 = float(np.dot(v0, v1) / denom) if denom > 1e-12 else 0.0
        dn = float(np.linalg.norm(v1 - v0))
        f66.extend((round(n0, 6), round(n1, 6), round(cos01, 6)))
        n0_all.append(n0)
        n1_all.append(n1)
        cos_all.append(cos01)
        dn_all.append(dn)

    def _agg(vals: list[float]) -> list[float]:
        arr = np.array(vals, dtype=np.float64)
        return [round(float(arr.mean()), 6), round(float(arr.std()), 6), round(float(arr.min()), 6), round(float(arr.max()), 6)]

    return {
        "generic_66": f66,
        "delta_norms_22": [round(x, 6) for x in dn_all],
        "summary_16": _agg(n0_all) + _agg(n1_all) + _agg(cos_all) + _agg(dn_all),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["fit_atlas", "dev_pilot"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--top-k", type=int, default=16)
    ap.add_argument("--model-dir", type=Path, default=Path(os.environ.get("NPU_DELI_MODELS_DIR", ".")) / "nanbeige-4.2-3b-npu")
    ap.add_argument("--engine-dir", type=Path, default=Path(os.environ.get("NPU_DELI_ENGINE_DIR", "xdna2-deli-engine")))
    ap.add_argument("--flm-dir", type=Path, default=Path(os.environ.get("NPU_DELI_FLM_DIR", "flm-bin")))
    ap.add_argument("--models-root", type=Path, default=Path(os.environ.get("NPU_DELI_MODELS_DIR", ".")))
    ap.add_argument("--limit-roots", type=int, default=0, help="0=all roots in split; >0 for smoke")
    args = ap.parse_args()

    for sp in args.splits:
        if sp in tasks.SEALED_SPLITS:
            raise PermissionError(f"Refusing sealed split: {sp}")

    os.environ["NPU_DELI_MODELS_DIR"] = str(args.models_root)
    os.environ["NPU_DELI_FLM_DIR"] = str(args.flm_dir)
    if str(args.engine_dir) not in sys.path:
        sys.path.insert(0, str(args.engine_dir))

    from transformers import AutoTokenizer
    from npu_deli.batched_utils import left_pad_prompts
    from npu_deli.deli_hooks import DeliHookBus
    from npu_deli.nanbeige_runner import NanbeigeNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    records_path = args.cache_dir / "records.jsonl"
    acts_dir = args.cache_dir / "acts"
    acts_dir.mkdir(parents=True, exist_ok=True)

    # Load existing completed item_ids for clean resume
    done_ids: set[str] = set()
    if records_path.is_file():
        for line in records_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["item_id"])

    all_items: list[tasks.TaskItem] = []
    for sp in args.splits:
        sp_items = tasks.generate_split_items(sp, allow_sealed=False)
        if args.limit_roots > 0:
            seeds = sorted({it.seed for it in sp_items})[: args.limit_roots]
            seed_set = set(seeds)
            sp_items = [it for it in sp_items if it.seed in seed_set]
        all_items.extend(sp_items)

    pending = [it for it in all_items if it.item_id not in done_ids]
    print(f"Total items={len(all_items)}, already_done={len(done_ids)}, pending={len(pending)}", flush=True)
    if not pending:
        return

    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    backend = Xdna2DeliBackend(args.flm_dir)
    runner = NanbeigeNPURunner(args.model_dir, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t_load0
    assert not torch.cuda.is_initialized(), "CUDA must remain uninitialized on NPU run!"
    print(
        f"Loaded {args.model_dir.name} in {load_s:.2f}s (layers={runner.num_layers}, loops={runner.default_loops}, "
        f"rope_theta={runner.rope_theta}, cuda_init={torch.cuda.is_initialized()})",
        flush=True,
    )

    eos_ids: set[int] = set()
    if tok.eos_token_id is not None:
        eos_ids.add(int(tok.eos_token_id))
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0:
        eos_ids.add(int(im_end))

    # Group by (split, family) and sort by prompt token length to minimize left-padding
    groups: dict[tuple[str, str], list[tuple[tasks.TaskItem, list[int]]]] = defaultdict(list)
    for it in pending:
        prompt = it.prompt + "<think>\n\n</think>\n\n"
        p_ids = tok.encode(prompt, add_special_tokens=False)
        groups[(it.split, it.family)].append((it, p_ids))

    site_order = [
        (loop_idx, layer_idx)
        for loop_idx in range(runner.default_loops)
        for layer_idx in range(runner.num_layers)
    ]
    n_sites = len(site_order)

    t_start = time.perf_counter()
    batches_done = 0
    total_batches = sum(math.ceil(len(v) / args.batch_size) for v in groups.values())
    with records_path.open("a", encoding="utf-8") as fout:
        for (sp, fam), entries in sorted(groups.items()):
            entries.sort(key=lambda x: len(x[1]))
            fam_hits = 0
            fam_n = 0
            for start in range(0, len(entries), args.batch_size):
                chunk = entries[start : start + args.batch_size]
                items_c = [x[0] for x in chunk]
                prompts_c = [x[1] for x in chunk]
                B = len(chunk)
                pad_id = int(tok.pad_token_id or 0)
                input_ids, start_pos, seq_lens = left_pad_prompts(prompts_c, pad_token_id=pad_id)
                S = input_ids.shape[1]
                pos_grid = (torch.arange(S).unsqueeze(0) - start_pos.to(torch.long).unsqueeze(1)).clamp_min(0)
                pad_spread = int(seq_lens.max().item() - seq_lens.min().item())

                bus = DeliHookBus()
                bus.add_capture(lambda s: s.sublayer == "resid_post" and s.stage == "recurrent", last_token_only=True)
                kv: dict[tuple[int, int], list] = {}
                t_b0 = time.perf_counter()
                logits_pf = runner.forward(
                    input_ids,
                    n_loops=runner.default_loops,
                    hooks=bus,
                    kv_cache=kv,
                    last_token_logits_only=True,
                    position_ids=pos_grid,
                    start_pos=start_pos,
                )[:, -1, :].float()
                t_pf = time.perf_counter() - t_b0

                # Extract [B, 44, D] float16 tensor right after prefill
                acts_np = np.empty((B, n_sites, runner.hidden_size), dtype=np.float16)
                for si, (lp, li) in enumerate(site_order):
                    matches = [v for k, v in bus.captures.items() if k.loop_idx == lp and k.layer_idx == li]
                    assert len(matches) == 1, f"missing capture for {(lp, li)}"
                    acts_np[:, si, :] = matches[0].float().numpy().astype(np.float16)
                bus.clear_all()

                # Greedy decode with hooks=None (fast AVX2 C++ decode path)
                t_d0 = time.perf_counter()
                eff_k = min(args.top_k, logits_pf.shape[-1])
                tv0 = torch.topk(logits_pf, k=eff_k, dim=-1)
                vals_steps = [tv0.values]
                tok_steps = [tv0.indices[:, 0]]
                next_tok = tv0.indices[:, 0].to(torch.long)
                finished = torch.zeros((B,), dtype=torch.bool)
                for e in eos_ids:
                    finished |= next_tok == e
                write_pos = torch.full((B,), S, dtype=torch.int32)
                rope_pos = seq_lens.to(torch.long)

                for _step in range(1, args.max_new_tokens):
                    if bool(finished.all()):
                        break
                    vals, ids = runner.forward_decode_step_topk(
                        next_tok, kv, write_pos, start_pos, rope_pos,
                        n_loops=runner.default_loops, top_k=eff_k, hooks=None,
                    )
                    vals_steps.append(vals.float())
                    cur_tok = ids[:, 0].to(torch.long)
                    cur_tok = torch.where(finished, torch.full_like(cur_tok, pad_id), cur_tok)
                    tok_steps.append(cur_tok)
                    for e in eos_ids:
                        finished |= cur_tok == e
                    next_tok = cur_tok
                    write_pos += 1
                    rope_pos += 1
                t_dec = time.perf_counter() - t_d0

                # Save activation shard atomically
                shard_name = f"{sp}__{fam}__{start:04d}.npy"
                shard_path = acts_dir / shard_name
                np.save(shard_path, acts_np)

                for bi, it in enumerate(items_c):
                    gen_ids = [int(ts[bi].item()) for ts in tok_steps]
                    # Trim after first eos
                    trimmed_ids: list[int] = []
                    trimmed_stats: list[dict[str, float]] = []
                    for si, tid in enumerate(gen_ids):
                        if tid in eos_ids:
                            break
                        trimmed_ids.append(tid)
                        trimmed_stats.append(topk_step_stats(vals_steps[si][bi]))
                    if not trimmed_stats:
                        trimmed_stats = [topk_step_stats(vals_steps[0][bi])]
                    tok_strs = [tok.decode([tid]) for tid in trimmed_ids]
                    raw_text = "".join(tok_strs)
                    bal_text = first_balanced_json(raw_text)
                    v_raw = tasks.verify_output(it, raw_text)
                    v_bal = tasks.verify_output(it, bal_text)
                    pf_stats = full_vocab_stats(logits_pf[bi])
                    val_stats = extract_value_token_stats(tok_strs, trimmed_stats, it.family)
                    vis = visit_stats_from_tensor(acts_np[bi], runner.num_layers)
                    fam_hits += int(v_bal["exact_match"])
                    fam_n += 1
                    rec = {
                        "item_id": it.item_id,
                        "unit_id": it.unit_id,
                        "seed": it.seed,
                        "split": it.split,
                        "family": it.family,
                        "pair_id": it.pair_id,
                        "is_counterfactual_pair": it.is_counterfactual_pair,
                        "is_safety_probe": it.is_safety_probe,
                        "is_retention_task_a": it.is_retention_task_a,
                        "intermediate_label": it.intermediate_label,
                        "prompt_len": int(seq_lens[bi].item()),
                        "batch_pad_spread": pad_spread,
                        "shard": shard_name,
                        "shard_row": bi,
                        "gold_json": it.gold_json,
                        "pred_balanced": bal_text,
                        "exact_match_raw": bool(v_raw["exact_match"]),
                        "exact_match_bal": bool(v_bal["exact_match"]),
                        "schema_valid_raw": bool(v_raw["schema_valid"]),
                        "schema_valid_bal": bool(v_bal["schema_valid"]),
                        "revoked_fa_bal": bool(v_bal["revoked_false_accept"]),
                        "pf_first_margin": pf_stats["margin"],
                        "pf_first_p1": pf_stats["p1"],
                        "pf_first_entropy": pf_stats["entropy"],
                        **val_stats,
                        **vis,
                    }
                    fout.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fout.flush()
                batches_done += 1
                print(
                    f"[{batches_done:2d}/{total_batches}] {sp:9s} {fam:30s} B={B:2d} S={S:3d} spread={pad_spread:2d} "
                    f"pf={t_pf:.2f}s dec={t_dec:.2f}s bal_acc={fam_hits}/{fam_n} cuda={torch.cuda.is_initialized()}",
                    flush=True,
                )

    meta = {
        "model": args.model_dir.name,
        "quantization": "Q4_1+Q8_0 (XDNA2 NPU proxy; NOT Phase 1b nanbeige43-3b-bf16 A0 LoRA)",
        "layers": runner.num_layers,
        "loops": runner.default_loops,
        "rope_theta": runner.rope_theta,
        "skip_loop_final_norm": runner.skip_loop_final_norm,
        "site_order": site_order,
        "splits": args.splits,
        "total_items_requested": len(all_items),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "load_s": round(load_s, 2),
        "cuda_initialized": bool(torch.cuda.is_initialized()),
        "sealed_splits_accessed": False,
    }
    (args.cache_dir / "collection_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    runner.close()
    print(f"DONE in {meta['elapsed_s']:.2f}s; cuda_init={meta['cuda_initialized']}", flush=True)


if __name__ == "__main__":
    main()
