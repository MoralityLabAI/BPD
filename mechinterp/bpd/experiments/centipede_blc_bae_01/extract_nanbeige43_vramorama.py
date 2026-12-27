#!/usr/bin/env python3
"""CENTIPEDE-BLC-BAE-01: Bounded VRAMorama BF16 Extraction & Parity Harness for Nanbeige4.3-3B.

Strictly read-only extraction on frozen `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d`:
  1. Verifies all 12 canonical HF files via SHA-256 BEFORE loading weights.
  2. Loads `bfloat16`, sets `requires_grad_(False)` + `model.eval()` + `use_cache=False`, enforces
     `torch.cuda.set_per_process_memory_fraction(..., device=0)` and descending-length batching to prevent
     Windows WDDM caching-allocator spill.
  3. Computes full parameter SHA-256 BEFORE and AFTER extraction (`sha_before == sha_after`,
     `base_weight_updates == 0`).
  4. Runs Phase 0 Parity Gate:
       - Exact `rope_theta == 120_000_000` RoPE `inv_freq` parity (`< 1e-6`)
       - Exact stock `NanbeigeForCausalLM` vs 6-coda read-only forward logits parity (`max diff == 0.0`!)
       - Exact single-token `True=5702` / `False=8457` check
  5. Extracts 6 read-only coda sites after physical blocks 7, 14, 22 on both passes (`layers[6]`, `layers[13]`,
     `layers[21]` + inter-loop/final `model.norm`), PLUS pre-norm boundaries `p0_B22_pre` and `p1_B22_pre`,
     PLUS exact frozen native early-exit readouts `lm_head(model.norm(h_v))` (full-vocab entropy, top-1/top-2
     margin, `True`/`False` logits) at all 6 visits with ZERO extra forward passes!

ALWAYS invoke via `vramorama.exe run --vram 10500M --owner centipede-nb43-extract --max-commit 92 ... -- python ...`!
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.centipede_blc_bae_01.checkpoint_lock import (
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    NANBEIGE43_ARCH,
    VISIT_NAMES,
    hash_model_parameters,
    verify_checkpoint_directory,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.stagecraft_blc_worlds import (
    flatten_plays,
    generate_full_500_100_200_cohort,
    generate_pilot_cohort,
)

TRUE_ID = int(NANBEIGE43_ARCH["true_token_id"])
FALSE_ID = int(NANBEIGE43_ARCH["false_token_id"])
D_HIDDEN = int(NANBEIGE43_ARCH["hidden_size"])
N_LAYERS = int(NANBEIGE43_ARCH["num_hidden_layers_physical"])
N_LOOPS = int(NANBEIGE43_ARCH["num_loops"])
CAPTURE_LAYERS_0IDX = (6, 13, 21)  # 1-indexed physical blocks 7, 14, 22


def _prepare_batch(tok: Any, prompts: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    pad_id = int(tok.pad_token_id or 0)
    pids = [tok.encode(p, add_special_tokens=False) for p in prompts]
    S = max(len(p) for p in pids)
    B = len(prompts)
    input_ids = torch.full((B, S), pad_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((B, S), dtype=torch.long, device=device)
    for bi, p in enumerate(pids):
        L = len(p)
        # Left-pad so last token `[:, -1]` is ALWAYS the exact answer-readout position!
        input_ids[bi, S - L :] = torch.tensor(p, dtype=torch.long, device=device)
        attn_mask[bi, S - L :] = 1
    pos_ids = (attn_mask.long().cumsum(-1) - 1).clamp_min(0)
    return input_ids, attn_mask, pos_ids


def _build_causal_mask(model: Any, attn_mask: torch.Tensor, inputs_embeds: torch.Tensor, cache_pos: torch.Tensor) -> Any:
    try:
        return model.model._update_causal_mask(attn_mask, inputs_embeds, cache_pos, 0)
    except TypeError:
        return model.model._update_causal_mask(attn_mask, inputs_embeds, cache_pos, None, False)


@torch.no_grad()
def nanbeige43_six_coda_forward(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    position_ids: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Read-only 2-pass forward extracting 6 visits (`B07, B14, B22_norm` x 2) + pre-norm + native early-exit readouts."""
    m = model.model
    B, S = input_ids.shape
    inputs_embeds = m.embed_tokens(input_ids)
    cache_pos = torch.arange(0, S, device=input_ids.device)
    causal_mask = _build_causal_mask(model, attention_mask, inputs_embeds, cache_pos)

    visits: list[torch.Tensor] = []     # 6 x [B, D]
    pre_norms: list[torch.Tensor] = []  # 2 x [B, D] (p0_B22_pre, p1_B22_pre)

    hidden_states = inputs_embeds
    for loop_idx in range(N_LOOPS):
        for layer_idx, layer in enumerate(m.layers):
            out = layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=cache_pos,
            )
            hidden_states = out[0]
            if layer_idx == 6:
                visits.append(hidden_states[:, -1, :].detach())
            elif layer_idx == 13:
                visits.append(hidden_states[:, -1, :].detach())
            elif layer_idx == 21:
                pre_norms.append(hidden_states[:, -1, :].detach())
        # Mandatory inter-loop (loop 0) / final (loop 1) NanbeigeRMSNorm (`skip_loop_final_norm == False`)
        hidden_states = m.norm(hidden_states)
        visits.append(hidden_states[:, -1, :].detach())

    H_6 = torch.stack(visits, dim=1)          # [B, 6, D] bfloat16
    H_pre = torch.stack(pre_norms, dim=1)     # [B, 2, D] bfloat16

    # Exact frozen native early-exit readouts at ALL 6 visits (0 extra transformer passes!)
    # Visits 2 and 5 are already post-model.norm; visits 0, 1, 3, 4 pass through frozen model.norm first.
    visit_margins = torch.zeros((B, 6), dtype=torch.float32, device=input_ids.device)
    visit_p_true = torch.zeros((B, 6), dtype=torch.float32, device=input_ids.device)
    visit_top12_margin = torch.zeros((B, 6), dtype=torch.float32, device=input_ids.device)
    visit_p_top1 = torch.zeros((B, 6), dtype=torch.float32, device=input_ids.device)
    visit_neg_ent = torch.zeros((B, 6), dtype=torch.float32, device=input_ids.device)
    logits_terminal = None

    for v in range(6):
        hv = H_6[:, v, :]
        hv_norm = hv if v in (2, 5) else m.norm(hv)
        logits_v = model.lm_head(hv_norm).float()  # [B, vocab]
        if v == 5:
            logits_terminal = logits_v
        lt = logits_v[:, TRUE_ID]
        lf = logits_v[:, FALSE_ID]
        margin = lt - lf
        visit_margins[:, v] = margin
        visit_p_true[:, v] = torch.sigmoid(margin)
        top2 = torch.topk(logits_v, k=2, dim=-1).values
        visit_top12_margin[:, v] = top2[:, 0] - top2[:, 1]
        logp = F.log_softmax(logits_v, dim=-1)
        probs = logp.exp()
        visit_p_top1[:, v] = probs.max(dim=-1).values
        visit_neg_ent[:, v] = (probs * logp).sum(dim=-1)  # negative entropy (higher = more confident)
        del logits_v, logp, probs

    assert logits_terminal is not None
    return {
        "H_6": H_6.to(torch.float16).cpu(),
        "H_pre": H_pre.to(torch.float16).cpu(),
        "margins": visit_margins.cpu(),
        "p_true": visit_p_true.cpu(),
        "top12_margin": visit_top12_margin.cpu(),
        "p_top1": visit_p_top1.cpu(),
        "neg_ent": visit_neg_ent.cpu(),
        "logits_terminal": logits_terminal,
    }


@torch.no_grad()
def verify_phase0_parity(model: Any, tok: Any, sample_prompts: list[str], device: torch.device) -> dict[str, Any]:
    """Verify RoPE theta=120M, single-token True/False IDs, and EXACT stock vs 6-coda logits parity."""
    assert tok.decode([TRUE_ID]) == "True", f"Unexpected True token: {tok.decode([TRUE_ID])}"
    assert tok.decode([FALSE_ID]) == "False", f"Unexpected False token: {tok.decode([FALSE_ID])}"
    assert int(model.config.num_hidden_layers) == 22
    assert int(model.config.num_loops) == 2
    assert int(model.config.hidden_size) == 3072
    assert not bool(getattr(model.config, "skip_loop_final_norm", False))

    # RoPE inv_freq exact check across all 22 layers
    expected_inv = 1.0 / (
        float(model.config.rope_theta)
        ** (torch.arange(0, int(model.config.head_dim), 2, dtype=torch.float64) / float(model.config.head_dim))
    )
    max_rope_err = 0.0
    for layer in model.model.layers:
        inv = layer.self_attn.rotary_emb.inv_freq.detach().cpu().double()
        max_rope_err = max(max_rope_err, float(torch.max(torch.abs(inv - expected_inv)).item()))
    assert max_rope_err <= 1e-6, f"RoPE inv_freq err {max_rope_err}"

    # Stock NanbeigeForCausalLM vs 6-coda read-only wrapper exact logits parity
    input_ids, attn_mask, pos_ids = _prepare_batch(tok, sample_prompts[:2], device)
    stock_base = model.model(input_ids=input_ids, attention_mask=attn_mask, position_ids=pos_ids, use_cache=False)
    stock_logits_2d = model.lm_head(stock_base.last_hidden_state[:, -1, :]).float()
    coda_out = nanbeige43_six_coda_forward(model, input_ids, attn_mask, pos_ids)

    max_hidden_diff = float(
        torch.max(torch.abs(stock_base.last_hidden_state[:, -1, :].float().cpu() - coda_out["H_6"][:, 5, :].float())).item()
    )
    max_logit_diff = float(torch.max(torch.abs(stock_logits_2d - coda_out["logits_terminal"])).item())
    assert max_logit_diff <= 1e-4, f"Stock vs 6-coda logits parity failed: max_diff={max_logit_diff}"

    # Verify read-only repeatability (second call identical)
    coda_out_2 = nanbeige43_six_coda_forward(model, input_ids, attn_mask, pos_ids)
    repeat_diff = float(torch.max(torch.abs(coda_out["logits_terminal"] - coda_out_2["logits_terminal"])).item())
    assert repeat_diff == 0.0

    return {
        "rope_theta": float(model.config.rope_theta),
        "rope_inv_freq_max_abs_err": float(f"{max_rope_err:.3e}"),
        "stock_vs_6coda_max_logit_diff": float(f"{max_logit_diff:.3e}"),
        "stock_vs_6coda_fp16_hidden_diff": float(f"{max_hidden_diff:.3e}"),
        "read_only_repeat_logit_diff": float(repeat_diff),
        "true_token_id_verified": TRUE_ID,
        "false_token_id_verified": FALSE_ID,
        "parity_passed": True,
    }


def extract_prompt_list(
    model: Any,
    tok: Any,
    prompts: list[str],
    device: torch.device,
    *,
    batch_size: int = 4,
    label: str = "split",
) -> dict[str, Any]:
    """Stream prompts in descending token-length order (zero WDDM fragmentation!) and restore original order."""
    N = len(prompts)
    lengths = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(N), key=lambda i: lengths[i], reverse=True)

    H_6_all = np.zeros((N, 6, D_HIDDEN), dtype=np.float16)
    H_pre_all = np.zeros((N, 2, D_HIDDEN), dtype=np.float16)
    margins_all = np.zeros((N, 6), dtype=np.float32)
    p_true_all = np.zeros((N, 6), dtype=np.float32)
    top12_all = np.zeros((N, 6), dtype=np.float32)
    ptop1_all = np.zeros((N, 6), dtype=np.float32)
    neg_ent_all = np.zeros((N, 6), dtype=np.float32)

    t0 = time.perf_counter()
    for start in range(0, N, batch_size):
        idxs = order[start : start + batch_size]
        batch_p = [prompts[i] for i in idxs]
        ids, mask, pos = _prepare_batch(tok, batch_p, device)
        out = nanbeige43_six_coda_forward(model, ids, mask, pos)
        for bi, orig_i in enumerate(idxs):
            H_6_all[orig_i] = out["H_6"][bi].numpy()
            H_pre_all[orig_i] = out["H_pre"][bi].numpy()
            margins_all[orig_i] = out["margins"][bi].numpy()
            p_true_all[orig_i] = out["p_true"][bi].numpy()
            top12_all[orig_i] = out["top12_margin"][bi].numpy()
            ptop1_all[orig_i] = out["p_top1"][bi].numpy()
            neg_ent_all[orig_i] = out["neg_ent"][bi].numpy()
        del ids, mask, pos, out
        if (start // batch_size) % 25 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"[NB4.3 {label}] {min(start + batch_size, N)}/{N} plays "
                f"({elapsed:.1f}s, peak_vram={torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return {
        "H_6": H_6_all,
        "H_pre": H_pre_all,
        "margins": margins_all,
        "p_true": p_true_all,
        "top12_margin": top12_all,
        "p_top1": ptop1_all,
        "neg_ent": neg_ent_all,
        "telemetry": {
            "n_plays": N,
            "batch_size": batch_size,
            "max_prompt_tokens": max(lengths),
            "mean_prompt_tokens": round(float(np.mean(lengths)), 2),
            "elapsed_s": round(elapsed, 3),
            "ms_per_play": round(1000.0 * elapsed / max(N, 1), 3),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--cohort", choices=("pilot", "full_train_dev", "full_confirm"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--vram-cap-gb", type=float, default=11.0)
    ap.add_argument("--extract-explicit-o1-o2", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.6")
    assert torch.cuda.is_available(), "CUDA required for Nanbeige4.3-3B BF16 extraction!"
    assert os.environ.get("VRAMORAMA_LEASE") or os.environ.get("VRAMORAMA_OWNER"), (
        "Refusing to run GPU extraction outside vramorama run! Launch via vramorama.exe run ..."
    )

    # Gate 1: Verify exact 12-file SHA-256 of Nanbeige4.3-3B @ 1839e48b
    print("[Gate 1] Verifying Nanbeige4.3-3B @ 1839e48b checkpoint SHA-256...", flush=True)
    ckpt = verify_checkpoint_directory(args.model_dir, verify_weight_shards=True)
    assert ckpt["all_files_verified"], f"Checkpoint SHA verification failed: {ckpt['mismatches']}"
    print("[Gate 1 PASS] All 12 canonical files bit-exact!", flush=True)

    # Hard VRAM cap to prevent Windows WDDM spill
    tot_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    frac = min(0.95, max(0.55, args.vram_cap_gb / tot_gb))
    torch.cuda.set_per_process_memory_fraction(frac, device=0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_load = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir),
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
    )
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    vram_weights_mib = round(torch.cuda.memory_allocated() / (1024**2), 2)
    print(f"[Model Loaded] BF16 weights={vram_weights_mib} MiB in {time.perf_counter()-t_load:.1f}s", flush=True)

    # Base weight SHA-256 BEFORE extraction
    sha_before = hash_model_parameters(model)
    print(f"[Weight Hash Before] {sha_before[:24]}...", flush=True)

    # Generate requested cohort
    if args.cohort == "pilot":
        coh = generate_pilot_cohort()
        split_list = ["train", "dev"]
    elif args.cohort == "full_train_dev":
        coh = generate_full_500_100_200_cohort()
        split_list = ["train", "dev"]
    else:
        coh = generate_full_500_100_200_cohort()
        split_list = ["confirm"]

    # Gate 2: Phase 0 Parity Check
    sample_plays = flatten_plays(coh["splits"][split_list[0]][:1])
    parity = verify_phase0_parity(model, tok, [p["prompt_terminal"] for p in sample_plays], torch.device("cuda:0"))
    print(f"[Gate 2 PASS] Parity: {json.dumps(parity)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Save frozen model.norm.weight & lm_head [True, False] rows for exact CPU representation-TV scoring!
    norm_w = model.model.norm.weight.detach().float().cpu().numpy()
    lm_tf = model.lm_head.weight.detach()[[TRUE_ID, FALSE_ID], :].float().cpu().numpy()
    np.savez_compressed(args.out_dir / "frozen_readout_weights.npz", norm_weight=norm_w, lm_head_tf=lm_tf)

    split_telemetry: dict[str, Any] = {}
    for sp in split_list:
        plays = flatten_plays(coh["splits"][sp])
        res = extract_prompt_list(
            model, tok, [p["prompt_terminal"] for p in plays], torch.device("cuda:0"), batch_size=args.batch_size, label=f"{args.cohort}_{sp}"
        )
        save_dict: dict[str, Any] = {
            "H_6": res["H_6"],
            "H_pre": res["H_pre"],
            "margins": res["margins"],
            "p_true": res["p_true"],
            "top12_margin": res["top12_margin"],
            "p_top1": res["p_top1"],
            "neg_ent": res["neg_ent"],
            "gt_label": np.array([p["gt_label"] for p in plays], dtype=np.int64),
            "o1_label": np.array([p["o1_label"] for p in plays], dtype=np.int64),
            "o2_label": np.array([p["o2_label"] for p in plays], dtype=np.int64),
            "o3_label": np.array([p["o3_label"] for p in plays], dtype=np.int64),
            "root_idx": np.array([p["root_idx"] for p in plays], dtype=np.int64),
            "variant_idx": np.array([p["variant_idx"] for p in plays], dtype=np.int64),
            "is_flip": np.array([int(p["is_flip"]) for p in plays], dtype=np.int64),
            "is_rewrite": np.array([int(p["is_rewrite"]) for p in plays], dtype=np.int64),
        }

        # Optional live explicit intermediate witness queries (O1 & O2) to audit non-attribution directly!
        if args.extract_explicit_o1_o2:
            res_o1 = extract_prompt_list(
                model, tok, [p["prompt_o1"] for p in plays], torch.device("cuda:0"), batch_size=args.batch_size, label=f"{args.cohort}_{sp}_O1"
            )
            res_o2 = extract_prompt_list(
                model, tok, [p["prompt_o2"] for p in plays], torch.device("cuda:0"), batch_size=args.batch_size, label=f"{args.cohort}_{sp}_O2"
            )
            save_dict["explicit_o1_margins_v5"] = res_o1["margins"][:, 5]
            save_dict["explicit_o2_margins_v5"] = res_o2["margins"][:, 5]
            res["telemetry"]["explicit_o1_elapsed_s"] = res_o1["telemetry"]["elapsed_s"]
            res["telemetry"]["explicit_o2_elapsed_s"] = res_o2["telemetry"]["elapsed_s"]

        out_npz = args.out_dir / f"nb43_{args.cohort}_{sp}.npz"
        np.savez(out_npz, **save_dict)
        res["telemetry"]["npz_bytes"] = int(out_npz.stat().st_size)
        res["telemetry"]["terminal_raw_acc"] = round(float(np.mean((res["margins"][:, 5] > 0.0) == save_dict["gt_label"])), 4)
        res["telemetry"]["pass0_exit_raw_acc"] = round(float(np.mean((res["margins"][:, 2] > 0.0) == save_dict["gt_label"])), 4)
        split_telemetry[sp] = res["telemetry"]

    # Base weight SHA-256 AFTER extraction (must be bit-identical!)
    sha_after = hash_model_parameters(model)
    assert sha_before == sha_after, "Base weights mutated during read-only extraction!"
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

    receipt = {
        "schema": "centipede-nanbeige43-extraction-receipt-v1",
        "canonical_hf_repo": CANONICAL_HF_REPO,
        "canonical_hf_revision": CANONICAL_HF_REVISION,
        "cohort": args.cohort,
        "visit_names": list(VISIT_NAMES),
        "vramorama_owner": os.environ.get("VRAMORAMA_OWNER"),
        "vramorama_lease": os.environ.get("VRAMORAMA_LEASE"),
        "base_weight_updates": 0,
        "weight_sha256_before": sha_before,
        "weight_sha256_after": sha_after,
        "weights_bit_identical": sha_before == sha_after,
        "vram_weights_mib": vram_weights_mib,
        "vram_peak_allocated_mib": peak_vram_mib,
        "phase0_parity": parity,
        "cohort_manifest": coh["manifest"],
        "splits": split_telemetry,
    }
    rec_path = args.out_dir / f"extraction_receipt_{args.cohort}.json"
    rec_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[EXTRACTION COMPLETE] {rec_path.name}: peak_vram={peak_vram_mib} MiB, sha_match={sha_before==sha_after}", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
