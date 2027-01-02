"""Stage 1: Live AMD XDNA2 NPU observational multi-depth activation & logit extraction.

Runs ONE isolated model per invocation (Basil-1B, Nanbeige 4.3-3B, or Dory 1.0-4B)
strictly on AMD Ryzen AI XDNA2 NPU (0.0 MiB discrete GPU VRAM, cuda_initialized=False).

Supports automatic incremental checkpointing & subprocess resume (exit code 42 on
transient XRT preemption errors under shared NPU usage) so zero progress is ever lost.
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
from typing import Any, Dict, List

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import torch

STUDY_DIR = Path(__file__).resolve().parents[1]
SUITE_PATH = STUDY_DIR / "receipts" / "elicitation_suite.json"
DEFAULT_ENGINE_DIR = Path(os.environ.get("NPU_DELI_ENGINE_DIR", "xdna2-deli-engine"))
DEFAULT_FLM_DIR = Path(os.environ.get("NPU_DELI_FLM_DIR", "flm-extracted"))
DEFAULT_MODELS_DIR = Path(os.environ.get("NPU_DELI_MODELS_DIR", "npu-models"))
RETRY_EXIT_CODE = 42


def _flatten_prompts(roots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for r_idx, r in enumerate(roots):
        for role in ("src", "tgt"):
            other = "tgt" if role == "src" else "src"
            rows.append({
                "row_idx": len(rows),
                "root_idx": r_idx,
                "root_id": r["root_id"],
                "split": r["split"],
                "domain": r["domain"],
                "subdomain": r["subdomain"],
                "role": role,
                "prompt": r[f"prompt_{role}"],
                "gold_ans": r[f"answer_{role}"],
                "cf_ans": r[f"answer_{other}"],
                "gold_label": r[f"label_{role}"],
                "cf_label": r[f"label_{other}"],
                "gold_class_idx": int(r[f"class_idx_{role}"]),
                "cf_class_idx": int(r[f"class_idx_{other}"]),
                "candidates": list(r["candidates"]),
                "candidate_labels": list(r["candidate_labels"]),
            })
    return rows


def _summarize_behavior(rows: List[Dict[str, Any]], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"overall": {}, "by_split": {}, "by_domain": {}, "by_subdomain": {}, "by_split_domain": {}}

    def _agg(indices: List[int]) -> Dict[str, Any]:
        if not indices:
            return {"n": 0}
        acc = float(np.mean([records[i]["cand_correct"] for i in indices]))
        top1_acc = float(np.mean([records[i]["vocab_top1_correct"] for i in indices]))
        dom_valid = float(np.mean([records[i]["vocab_top1_in_cands"] for i in indices]))
        margin_vs_best_other = float(np.mean([records[i]["margin_gold_vs_best_other"] for i in indices]))
        margin_gold_vs_cf = float(np.mean([records[i]["margin_gold_vs_cf"] for i in indices]))
        return {
            "n": len(indices),
            "cand_accuracy": round(acc, 6),
            "vocab_top1_accuracy": round(top1_acc, 6),
            "vocab_top1_in_domain_rate": round(dom_valid, 6),
            "mean_margin_gold_vs_best_other": round(margin_vs_best_other, 6),
            "mean_margin_gold_vs_cf": round(margin_gold_vs_cf, 6),
        }

    all_idx = list(range(len(rows)))
    summary["overall"] = _agg(all_idx)
    for sp in ("train", "dev", "test"):
        summary["by_split"][sp] = _agg([i for i in all_idx if rows[i]["split"] == sp])
    for dom in ("CAL", "TEMP", "ARITH"):
        summary["by_domain"][dom] = _agg([i for i in all_idx if rows[i]["domain"] == dom])
    for sub in ("CAL_day", "CAL_month", "TEMP_order", "ARITH_int"):
        summary["by_subdomain"][sub] = _agg([i for i in all_idx if rows[i]["subdomain"] == sub])
    for sp in ("train", "dev", "test"):
        for dom in ("CAL", "TEMP", "ARITH"):
            summary["by_split_domain"][f"{sp}__{dom}"] = _agg(
                [i for i in all_idx if rows[i]["split"] == sp and rows[i]["domain"] == dom]
            )
    return summary


def _score_row_logits(
    logits_1d: torch.Tensor,
    cand_tok_ids: List[int],
    gold_cidx: int,
    cf_cidx: int,
) -> Dict[str, Any]:
    lg = logits_1d.float()
    c_vals = [float(lg[tid].item()) for tid in cand_tok_ids]
    pred_cidx = int(np.argmax(c_vals))
    gold_val = c_vals[gold_cidx]
    cf_val = c_vals[cf_cidx]
    best_other = max(v for j, v in enumerate(c_vals) if j != gold_cidx)
    top1_id = int(torch.argmax(lg).item())
    top1_val = float(lg[top1_id].item())
    return {
        "cand_logits": c_vals,
        "pred_cidx": pred_cidx,
        "cand_correct": int(pred_cidx == gold_cidx),
        "vocab_top1_id": top1_id,
        "vocab_top1_logit": top1_val,
        "vocab_top1_correct": int(top1_id == cand_tok_ids[gold_cidx]),
        "vocab_top1_in_cands": int(top1_id in cand_tok_ids),
        "margin_gold_vs_best_other": float(gold_val - best_other),
        "margin_gold_vs_cf": float(gold_val - cf_val),
    }


def _save_atomic_pt(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def extract_basil(
    rows: List[Dict[str, Any]],
    cache_dir: Path,
    models_dir: Path,
    flm_dir: Path,
) -> Dict[str, Any]:
    from npu_deli.basil_runner import BasilChatTokenizer, BasilNPURunner
    from npu_deli.deli_hooks import DeliHookBus, SliceSite
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    model_dir = models_dir / "basil-1b-npu"
    tok = BasilChatTokenizer(model_dir)
    enc_prompts: List[List[int]] = []
    cand_ids_list: List[List[int]] = []
    for row in rows:
        p_ids = tok.encode_text(row["prompt"])
        assert len(p_ids) <= 32
        enc_prompts.append([tok.pad_id] * (32 - len(p_ids)) + p_ids)
        cids = []
        for c in row["candidates"]:
            f_ids = tok.encode_text(row["prompt"] + c)
            assert len(f_ids) == len(p_ids) + 1 and f_ids[:len(p_ids)] == p_ids
            cids.append(int(f_ids[-1]))
        cand_ids_list.append(cids)

    t_load0 = time.perf_counter()
    backend = Xdna2DeliBackend(flm_dir=flm_dir, lm_head_xclbin=None)
    runner = BasilNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=False)
    load_s = time.perf_counter() - t_load0
    H = runner.hidden_size

    site_map = {
        "prelude_L1_post": SliceSite("prelude", 1, -1, "resid_post"),
        "loop_exit_0": SliceSite("loop_exit", -1, 0, "loop_boundary"),
        "loop_exit_1": SliceSite("loop_exit", -1, 1, "loop_boundary"),
        "loop_exit_2": SliceSite("loop_exit", -1, 2, "loop_boundary"),
        "loop_exit_3": SliceSite("loop_exit", -1, 3, "loop_boundary"),
        "coda_L10_post": SliceSite("coda", 10, -1, "resid_post"),
        "final_norm": SliceSite("final_norm", -1, -1, "final_norm"),
    }
    target_sites = set(site_map.values())
    hooks = DeliHookBus()
    hooks.add_capture(lambda s: s in target_sites, last_token_only=False)

    xt_single = torch.randint(0, runner.vocab_size, (1, 32), dtype=torch.long, generator=torch.Generator().manual_seed(12345))
    alpha_1 = runner.alpha_t(torch.tensor([1.0])).reshape(1, 1)
    sigma_1 = -torch.log(alpha_1.clamp(min=1e-12))
    sig_single = torch.cat([torch.zeros((1, 32), dtype=torch.float32), sigma_1.expand(1, 32)], dim=1)
    r64 = torch.arange(64)
    mask64 = ((r64[:, None] // 32) >= (r64[None, :] // 32))[None, None]
    ln_single = torch.randn((1, 64, H), generator=torch.Generator().manual_seed(42)) * (H ** -0.5)

    N = len(rows)
    ckpt_path = cache_dir / "ckpt_stage1_basil.pt"
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        acts = ck["acts"]
        records = ck["records"]
        done_mask = ck["done_mask"]
        deli_items = ck["deli_items"]
        prev_s = float(ck.get("elapsed_s", 0.0))
        print(f"[basil] Resuming from checkpoint: {int(done_mask.sum())}/{N} prompts done", flush=True)
    else:
        acts = {k: np.zeros((N, H), dtype=np.float32) for k in site_map}
        records = [None] * N
        done_mask = np.zeros(N, dtype=bool)
        deli_items: Dict[str, Any] = {}
        prev_s = 0.0

    B_max = 8  # 8 * 64 = 512 exact AIE2P tile peak (~2x faster than B=4)
    pending = [i for i in range(N) if not done_mask[i]]
    t_run0 = time.perf_counter()
    n_batches = 0

    for st in range(0, len(pending), B_max):
        batch_idxs = pending[st : st + B_max]
        bsz = len(batch_idxs)
        x0_b = torch.tensor([enc_prompts[i] for i in batch_idxs], dtype=torch.long)
        full_b = torch.cat([x0_b, xt_single.expand(bsz, -1)], dim=1)
        sig_b = sig_single.expand(bsz, -1)
        ln_b = ln_single.expand(bsz, -1, -1)
        try:
            hooks.clear_captures()
            out_h, _ = runner.forward_backbone(
                full_b, pos_start=0, sigma=sig_b, attn_mask=mask64,
                n_loops=4, hooks=hooks, loop_init_noise=ln_b,
            )
            logits_b = runner.store.lm_head(out_h[:, 32:33, :], use_npu=True)[:, 0, :]
        except RuntimeError as e:
            print(f"[basil] XRT error at done={int(done_mask.sum())}/{N}: {e}; saving ckpt & exiting {RETRY_EXIT_CODE}", flush=True)
            _save_atomic_pt(
                {"acts": acts, "records": records, "done_mask": done_mask, "deli_items": deli_items, "elapsed_s": prev_s + (time.perf_counter() - t_run0)},
                ckpt_path,
            )
            sys.stdout.flush()
            os._exit(RETRY_EXIT_CODE)

        for k_name, s_obj in site_map.items():
            cap = hooks.captures[s_obj]
            for bi, idx in enumerate(batch_idxs):
                acts[k_name][idx] = cap[bi, 32, :].numpy()

        h_l3 = hooks.captures[site_map["loop_exit_3"]]
        for bi, idx in enumerate(batch_idxs):
            row = rows[idx]
            rec = _score_row_logits(logits_b[bi], cand_ids_list[idx], row["gold_class_idx"], row["cf_class_idx"])
            rec["cand_tok_ids"] = cand_ids_list[idx]
            records[idx] = rec
            done_mask[idx] = True
            if row["role"] == "src" and row["split"] in ("dev", "test"):
                deli_items[row["root_id"]] = {
                    "row_idx": idx,
                    "split": row["split"],
                    "domain": row["domain"],
                    "subdomain": row["subdomain"],
                    "prompt_ids": enc_prompts[idx],
                    "h_upstream_bf16": h_l3[bi].to(torch.bfloat16).clone(),
                    "cand_tok_ids": cand_ids_list[idx],
                    "gold_class_idx": row["gold_class_idx"],
                    "cf_class_idx": row["cf_class_idx"],
                    "base_cand_logits": rec["cand_logits"],
                    "base_top1_id": rec["vocab_top1_id"],
                }
        n_batches += 1
        done_cnt = int(done_mask.sum())
        if (n_batches % 6 == 0) or done_cnt == N:
            _save_atomic_pt(
                {"acts": acts, "records": records, "done_mask": done_mask, "deli_items": deli_items, "elapsed_s": prev_s + (time.perf_counter() - t_run0)},
                ckpt_path,
            )
            print(f"[basil] {done_cnt}/{N} prompts (saved ckpt, total {prev_s + time.perf_counter()-t_run0:.1f}s)", flush=True)

    run_s = prev_s + (time.perf_counter() - t_run0)
    assert bool(done_mask.all())
    runner.close()
    backend.close()
    assert not torch.cuda.is_initialized()

    deli_cache = {
        "model": "basil",
        "primary_site": "loop_exit_3",
        "token_index": 32,
        "sigma_single": sig_single.clone(),
        "attn_mask": mask64.clone(),
        "xt_single": xt_single.clone(),
        "ln_single": ln_single.clone(),
        "items": deli_items,
    }
    radii_primary = np.linalg.norm(acts["loop_exit_3"], axis=-1)
    train_mask = np.array([r["split"] == "train" for r in rows], dtype=bool)
    np.savez_compressed(cache_dir / "obs_basil.npz", **acts)
    torch.save(deli_cache, cache_dir / "deli_cache_basil.pt")
    if ckpt_path.is_file():
        ckpt_path.unlink()

    return {
        "model": "basil",
        "hf_id": "Rhine-AI/basil-1b",
        "hidden_size": H,
        "default_loops": 4,
        "primary_site": "loop_exit_3",
        "primary_radius_train_mean": round(float(radii_primary[train_mask].mean()), 6),
        "primary_radius_all_min": round(float(radii_primary.min()), 6),
        "primary_radius_all_max": round(float(radii_primary.max()), 6),
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU",
            "cuda_initialized": bool(torch.cuda.is_initialized()),
            "discrete_gpu_vram_mib": 0.0,
            "load_s": round(load_s, 3),
            "extract_s": round(run_s, 3),
            "batch_size_max": B_max,
        },
        "behavior": _summarize_behavior(rows, records),
        "per_prompt_records": records,
    }


def extract_autoregressive(
    model_key: str,
    rows: List[Dict[str, Any]],
    cache_dir: Path,
    models_dir: Path,
    flm_dir: Path,
) -> Dict[str, Any]:
    from tokenizers import Tokenizer
    from npu_deli.deli_hooks import DeliHookBus, SliceSite
    from npu_deli.dory_runner import DoryNPURunner
    from npu_deli.nanbeige_runner import NanbeigeNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend

    if model_key == "nanbeige":
        model_dir = models_dir / "nanbeige-4.3-3b-npu"
        hf_id = "Nanbeige/Nanbeige4.3-3B"
    else:
        model_dir = models_dir / "dory-1.0-4b-npu"
        hf_id = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"

    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    enc_prompts: List[List[int]] = []
    cand_ids_list: List[List[int]] = []
    by_len: Dict[int, List[int]] = defaultdict(list)

    for idx, row in enumerate(rows):
        p_ids = tok.encode(row["prompt"], add_special_tokens=False).ids
        enc_prompts.append(p_ids)
        by_len[len(p_ids)].append(idx)
        cids = []
        for c in row["candidates"]:
            f_ids = tok.encode(row["prompt"] + c, add_special_tokens=False).ids
            assert len(f_ids) == len(p_ids) + 1 and f_ids[:len(p_ids)] == p_ids
            cids.append(int(f_ids[-1]))
        cand_ids_list.append(cids)

    t_load0 = time.perf_counter()
    backend = Xdna2DeliBackend(flm_dir=flm_dir, lm_head_xclbin=None)
    if model_key == "nanbeige":
        runner = NanbeigeNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=True)
        runner.fast_mode = False
        site_map = {
            "loop_exit_0": SliceSite("loop_exit", -1, 0, "loop_boundary"),
            "loop1_L10_pre": SliceSite("recurrent", 10, 1, "resid_pre"),
            "loop1_L16_pre": SliceSite("recurrent", 16, 1, "resid_pre"),
            "loop_exit_1": SliceSite("loop_exit", -1, 1, "loop_boundary"),
            "final_norm": SliceSite("final_norm", -1, -1, "final_norm"),
        }
        primary_site = "loop1_L16_pre"
        upstream_cache_site = site_map["loop1_L16_pre"]
    else:
        runner = DoryNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=True)
        runner.fast_mode = False
        site_map = {
            "input_L7_post": SliceSite("input", 7, -1, "resid_post"),
            "loop_exit_0": SliceSite("loop_exit", -1, 0, "loop_boundary"),
            "loop_exit_1": SliceSite("loop_exit", -1, 1, "loop_boundary"),
            "output_L28_pre": SliceSite("output", 28, -1, "resid_pre"),
            "output_L31_post": SliceSite("output", 31, -1, "resid_post"),
            "final_norm": SliceSite("final_norm", -1, -1, "final_norm"),
        }
        primary_site = "output_L28_pre"
        upstream_cache_site = site_map["loop_exit_1"]

    load_s = time.perf_counter() - t_load0
    H = runner.hidden_size
    target_sites = set(site_map.values())
    hooks = DeliHookBus()
    hooks.add_capture(lambda s: s == upstream_cache_site, last_token_only=False)
    hooks.add_capture(lambda s: (s in target_sites) and (s != upstream_cache_site), last_token_only=True)

    N = len(rows)
    ckpt_path = cache_dir / f"ckpt_stage1_{model_key}.pt"
    if ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        acts = ck["acts"]
        records = ck["records"]
        done_mask = ck["done_mask"]
        deli_items = ck["deli_items"]
        prev_s = float(ck.get("elapsed_s", 0.0))
        print(f"[{model_key}] Resuming from checkpoint: {int(done_mask.sum())}/{N} prompts done", flush=True)
    else:
        acts = {k: np.zeros((N, H), dtype=np.float32) for k in site_map}
        records = [None] * N
        done_mask = np.zeros(N, dtype=bool)
        deli_items: Dict[str, Any] = {}
        prev_s = 0.0

    t_run0 = time.perf_counter()
    n_batches = 0
    for seq_len in sorted(by_len.keys()):
        idxs = [i for i in by_len[seq_len] if not done_mask[i]]
        if not idxs:
            continue
        b_cap = min(16, max(1, 512 // seq_len))
        for st in range(0, len(idxs), b_cap):
            batch_idxs = idxs[st : st + b_cap]
            inp = torch.tensor([enc_prompts[i] for i in batch_idxs], dtype=torch.long)
            try:
                hooks.clear_captures()
                logits_b = runner.forward(inp, hooks=hooks, last_token_logits_only=True)[:, -1, :]
            except RuntimeError as e:
                print(f"[{model_key}] XRT error at done={int(done_mask.sum())}/{N}: {e}; saving ckpt & exiting {RETRY_EXIT_CODE}", flush=True)
                _save_atomic_pt(
                    {"acts": acts, "records": records, "done_mask": done_mask, "deli_items": deli_items, "elapsed_s": prev_s + (time.perf_counter() - t_run0)},
                    ckpt_path,
                )
                sys.stdout.flush()
                os._exit(RETRY_EXIT_CODE)

            for k_name, s_obj in site_map.items():
                cap = hooks.captures[s_obj]
                vec = cap[:, -1, :] if cap.ndim == 3 else cap
                for bi, row_i in enumerate(batch_idxs):
                    acts[k_name][row_i] = vec[bi].numpy()

            h_up = hooks.captures[upstream_cache_site]
            for bi, row_i in enumerate(batch_idxs):
                row = rows[row_i]
                rec = _score_row_logits(logits_b[bi], cand_ids_list[row_i], row["gold_class_idx"], row["cf_class_idx"])
                rec["cand_tok_ids"] = cand_ids_list[row_i]
                records[row_i] = rec
                done_mask[row_i] = True
                if row["role"] == "src" and row["split"] in ("dev", "test"):
                    deli_items[row["root_id"]] = {
                        "row_idx": row_i,
                        "split": row["split"],
                        "domain": row["domain"],
                        "subdomain": row["subdomain"],
                        "seq_len": seq_len,
                        "prompt_ids": enc_prompts[row_i],
                        "h_upstream_bf16": h_up[bi].to(torch.bfloat16).clone(),
                        "cand_tok_ids": cand_ids_list[row_i],
                        "gold_class_idx": row["gold_class_idx"],
                        "cf_class_idx": row["cf_class_idx"],
                        "base_cand_logits": rec["cand_logits"],
                        "base_top1_id": rec["vocab_top1_id"],
                    }
            n_batches += 1
            done_cnt = int(done_mask.sum())
            if (n_batches % 5 == 0) or done_cnt == N:
                _save_atomic_pt(
                    {"acts": acts, "records": records, "done_mask": done_mask, "deli_items": deli_items, "elapsed_s": prev_s + (time.perf_counter() - t_run0)},
                    ckpt_path,
                )
                print(f"[{model_key}] {done_cnt}/{N} prompts (saved ckpt, total {prev_s + time.perf_counter()-t_run0:.1f}s)", flush=True)

    run_s = prev_s + (time.perf_counter() - t_run0)
    assert bool(done_mask.all())
    runner.close()
    backend.close()
    assert not torch.cuda.is_initialized()

    deli_cache = {
        "model": model_key,
        "primary_site": primary_site,
        "token_index": -1,
        "items": deli_items,
    }
    radii_primary = np.linalg.norm(acts[primary_site], axis=-1)
    train_mask = np.array([r["split"] == "train" for r in rows], dtype=bool)
    np.savez_compressed(cache_dir / f"obs_{model_key}.npz", **acts)
    torch.save(deli_cache, cache_dir / f"deli_cache_{model_key}.pt")
    if ckpt_path.is_file():
        ckpt_path.unlink()

    return {
        "model": model_key,
        "hf_id": hf_id,
        "hidden_size": H,
        "default_loops": int(runner.default_loops),
        "primary_site": primary_site,
        "primary_radius_train_mean": round(float(radii_primary[train_mask].mean()), 6),
        "primary_radius_all_min": round(float(radii_primary.min()), 6),
        "primary_radius_all_max": round(float(radii_primary.max()), 6),
        "hardware": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU",
            "cuda_initialized": bool(torch.cuda.is_initialized()),
            "discrete_gpu_vram_mib": 0.0,
            "load_s": round(load_s, 3),
            "extract_s": round(run_s, 3),
            "zero_padding_exact_length_buckets": len(by_len),
        },
        "behavior": _summarize_behavior(rows, records),
        "per_prompt_records": records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["basil", "nanbeige", "dory"], required=True)
    ap.add_argument("--cache-dir", type=Path, required=True)
    ap.add_argument("--engine-dir", type=Path, default=DEFAULT_ENGINE_DIR)
    ap.add_argument("--flm-dir", type=Path, default=DEFAULT_FLM_DIR)
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    args = ap.parse_args()

    out_path = STUDY_DIR / "receipts" / f"stage1_observational_{args.model}.json"
    if out_path.is_file() and (args.cache_dir / f"obs_{args.model}.npz").is_file() and (args.cache_dir / f"deli_cache_{args.model}.pt").is_file():
        print(f"[{args.model}] Stage 1 already complete, skipping.", flush=True)
        return

    sys.path.insert(0, str(args.engine_dir))
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    roots = json.loads(SUITE_PATH.read_text(encoding="utf-8"))
    rows = _flatten_prompts(roots)

    if args.model == "basil":
        receipt = extract_basil(rows, args.cache_dir, args.models_dir, args.flm_dir)
    else:
        receipt = extract_autoregressive(args.model, rows, args.cache_dir, args.models_dir, args.flm_dir)

    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"=== STAGE 1 COMPLETE: {args.model} ===")
    print(json.dumps({
        "model": args.model,
        "primary_site": receipt["primary_site"],
        "R_train_mean": receipt["primary_radius_train_mean"],
        "extract_s": receipt["hardware"]["extract_s"],
        "overall": receipt["behavior"]["overall"],
        "by_domain": receipt["behavior"]["by_domain"],
        "cuda_initialized": receipt["hardware"]["cuda_initialized"],
    }, indent=2), flush=True)
    gc.collect()


if __name__ == "__main__":
    main()
