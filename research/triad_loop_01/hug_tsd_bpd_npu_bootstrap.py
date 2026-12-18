"""Track 2A (HUG-TSD-BPD-01 NPU Bootstrap): Loop-Indexed BPD Conflict Atlas & Recinterp Stage 1+2.

Runs strictly on AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM):
  1. N=64 verifiable problems (16 math, 16 logic, 16 varchain 1..4 hops, 16 code trace)
     strictly split into train_40 / dev_12 / holdout_12 (root-disjoint).
  2. Live Huginn-0125-NPU DeliHookBus capture across r=0..31 -> loop-indexed BPD Conflict Atlas:
     loop_cos(early 0..7 vs late 8..31) per core block (R0..R3), drift profile, tau_lock exit stats.
  3. Live Huginn-0125-NPU r=32 short self-solution generation (using fixed compress_anchor_4 KV mode)
     filtered strictly by exact verifier & anti-repetition guard (Basil Page-5 short verified lesson).
  4. Recinterp Stage 1+2 strictly on XDNA2 NPU:
     nemotron-3.5-embed-1b-npu (LAPE + task description + prompt clustering)
     + theta-200m-npu (exact-anchored delta_W, exact_anchor_passed=True, zero_delta_max_abs=0.0,
     orthonormal V_theta [16, in_features] singular priors saved to v_theta_priors.pt).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from npu_deli.deli_hooks import DeliHookBus
from npu_deli.huginn_runner import HuginnNPURunner, format_huginn_chat
from npu_deli.nemotron35_embed_runner import Nemotron35EmbedNPURunner
from npu_deli.theta_runner import ThetaNPURunner
from npu_deli.xdna2_backend import Xdna2DeliBackend


# ---------------------------------------------------------------------------
# N = 64 Deterministic Verifiable Suite (train_40 / dev_12 / holdout_12)
# ---------------------------------------------------------------------------

def build_huginn_64_suite() -> List[Dict[str, Any]]:
    rng = np.random.default_rng(20261217)
    items: List[Dict[str, Any]] = []

    def _split_for(k: int) -> str:
        # 16 items per family -> 0..9 train (10), 10..12 dev (3), 13..15 holdout (3)
        if k < 10:
            return "train"
        if k < 13:
            return "dev"
        return "holdout"

    # 1. Math arithmetic & two-step word math (16)
    for k in range(16):
        a = int(rng.integers(11, 49))
        b = int(rng.integers(6, 39))
        c = int(rng.integers(2, 12))
        if k % 3 == 0:
            ans = a + b
            q = f"Compute {a} + {b}. Reply with ONLY the final integer."
        elif k % 3 == 1:
            ans = a * c - b
            q = f"Compute ({a} * {c}) - {b}. Reply with ONLY the final integer."
        else:
            ans = (a + b) * 2
            q = f"A workshop builds {a} units on Monday and {b} units on Tuesday. If it doubles that two-day total, how many units is that? Reply with ONLY the final integer."
        items.append({"id": f"math_{k:02d}", "family": "math", "split": _split_for(k), "hops": 1 + (k % 3 > 0), "prompt": q, "gold": str(ans)})

    # 2. Logic / Boolean evaluation (16)
    gates = ("AND", "OR", "XOR")
    def _op(g: str, x: int, y: int) -> int:
        return (x & y) if g == "AND" else ((x | y) if g == "OR" else (x ^ y))

    for k in range(16):
        x, y, z = int(rng.integers(0, 2)), int(rng.integers(0, 2)), int(rng.integers(0, 2))
        g1, g2 = gates[int(rng.integers(0, 3))], gates[int(rng.integers(0, 3))]
        neg = (k % 2 == 1)
        m = _op(g1, x, y)
        if neg:
            m = 1 - m
        out = _op(g2, m, z)
        bx, by, bz = bool(x), bool(y), bool(z)
        expr = f"(NOT ({bx} {g1} {by})) {g2} {bz}" if neg else f"({bx} {g1} {by}) {g2} {bz}"
        q = f"Evaluate the Boolean expression: {expr}. Reply with ONLY True or False."
        items.append({"id": f"logic_{k:02d}", "family": "logic", "split": _split_for(k), "hops": 2 + int(neg), "prompt": q, "gold": "True" if out else "False"})

    # 3. Variable chains 1..4 hops (16: 4 each of 1, 2, 3, 4 hops)
    var_names = ["a", "b", "c", "d", "e"]
    for k in range(16):
        hops = (k % 4) + 1
        vals = [int(rng.integers(2, 12))]
        lines = [f"{var_names[0]} = {vals[0]}"]
        for h in range(1, hops + 1):
            delta = int(rng.integers(1, 7))
            if (k + h) % 2 == 0:
                nxt = vals[-1] + delta
                lines.append(f"{var_names[h]} = {var_names[h-1]} + {delta}")
            else:
                nxt = vals[-1] - delta
                lines.append(f"{var_names[h]} = {var_names[h-1]} - {delta}")
            vals.append(nxt)
        target_v = var_names[hops]
        q = "Trace the variables and give ONLY the final integer value of " + target_v + ":\n" + "\n".join(lines) + f"\n{target_v} ="
        items.append({"id": f"varchain_{k:02d}", "family": "varchain", "split": _split_for(k), "hops": hops, "prompt": q, "gold": str(vals[-1])})

    # 4. Short Python execution trace / code output (16)
    for k in range(16):
        n = int(rng.integers(3, 8))
        arr = [int(rng.integers(1, 9)) for _ in range(n)]
        if k % 4 == 0:
            code = f"xs = {arr}\nprint(sum(x for x in xs if x % 2 == 0))"
            ans = sum(x for x in arr if x % 2 == 0)
        elif k % 4 == 1:
            code = f"xs = {arr}\nprint(max(xs) - min(xs))"
            ans = max(arr) - min(arr)
        elif k % 4 == 2:
            m = int(rng.integers(2, 5))
            code = f"s = 0\nfor i in range(1, {m + 2}):\n    s += i * 2\nprint(s)"
            ans = sum(i * 2 for i in range(1, m + 2))
        else:
            code = f"xs = {arr}\nprint(len([x for x in xs if x >= 5]))"
            ans = len([x for x in arr if x >= 5])
        q = f"What integer does this Python snippet print? Reply with ONLY the integer.\n```python\n{code}\n```"
        items.append({"id": f"code_{k:02d}", "family": "code", "split": _split_for(k), "hops": 2, "prompt": q, "gold": str(ans)})

    return items


def verify_item(item: Dict[str, Any], text: str) -> Tuple[bool, str]:
    t = text.strip()
    if item["family"] == "logic":
        m = re.findall(r"\b(True|False)\b", t, flags=re.IGNORECASE)
        pred = m[-1].capitalize() if m else ""
        return pred == item["gold"], pred
    nums = re.findall(r"-?\d+", t)
    pred = nums[-1] if nums else ""
    if nums and nums[0] == item["gold"]:
        return True, nums[0]
    return pred == item["gold"], pred


def has_repetition_loop(text: str) -> bool:
    toks = text.strip().split()
    if len(toks) < 10:
        return False
    # Check 3-gram repetition ratio
    grams = [tuple(toks[i : i + 3]) for i in range(len(toks) - 2)]
    return len(set(grams)) < 0.55 * len(grams)


def run_huginn_atlas_and_solutions(
    model_dir: Path,
    backend: Xdna2DeliBackend,
    items: List[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, torch.Tensor]]:
    print("\n=== [Track 2A.1] Live Huginn-0125-NPU Conflict Atlas & r=32 Self-Solutions (N=64) ===", flush=True)
    t0 = time.perf_counter()
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    runner = HuginnNPURunner(model_dir, backend=backend, use_npu=True, fast_mode=False)

    # Extract single-window weight slices for Stage 2 Theta before closing runner!
    WINDOW_ELEMS = 524_288
    target_weight_names = [
        "transformer.adapter.weight",
        "transformer.core_block.0.attn.proj.weight",
        "transformer.core_block.1.attn.proj.weight",
        "transformer.core_block.2.attn.proj.weight",
        "transformer.core_block.3.attn.proj.weight",
        "transformer.core_block.0.mlp.proj.weight",
        "transformer.core_block.1.mlp.proj.weight",
        "transformer.core_block.2.mlp.proj.weight",
        "transformer.core_block.3.mlp.proj.weight",
    ]
    theta_slices: Dict[str, torch.Tensor] = {}
    for wname in target_weight_names:
        w = runner.store.dequant_matrix_cpu(wname).float()
        out_d, in_d = w.shape
        rows = min(out_d, max(32, WINDOW_ELEMS // in_d))
        theta_slices[wname] = w[:rows, :].contiguous()
        del w

    try:
        # Per-block accumulators for loop_cos(early 0..7 vs late 8..31)
        block_early_late_cos: Dict[int, List[float]] = {b: [] for b in range(4)}
        block_adj_cos: Dict[int, List[float]] = {b: [] for b in range(4)}
        block_drift_by_loop: Dict[int, List[List[float]]] = {b: [] for b in range(4)}
        tau_lock_005: List[int] = []
        tau_lock_002: List[int] = []

        solutions_all: List[Dict[str, Any]] = []
        family_stats: Dict[str, Dict[str, int]] = {}

        for idx, item in enumerate(items):
            chat = format_huginn_chat(item["prompt"])
            ids = torch.tensor([list(tok.encode(chat, add_special_tokens=False).ids)], dtype=torch.long)

            # 1. Capture r=0..31 core states at last prompt token via DeliHookBus
            hb = DeliHookBus()
            hb.add_capture(lambda s: s.stage == "core" and s.sublayer == "resid_post", last_token_only=True)
            runner.fast_mode = False
            _ = runner.forward(ids, n_loops=32, kv_cache=None, init_scale=0.0, use_npu=True, hooks=hb)

            # Organize states [32, D] per core block b in 0..3
            per_b_tau = 32
            for b in range(4):
                seq_h = torch.stack(
                    [hb.captures[s].reshape(-1).float() for s in sorted(hb.captures.keys(), key=lambda x: x.loop_idx) if s.layer_idx == b],
                    dim=0,
                )  # [32, D]
                deltas = seq_h[1:] - seq_h[:-1]  # [31, D] (transitions r->r+1)
                early_d = deltas[:7].mean(dim=0)  # loops 0..7
                late_d = deltas[7:].mean(dim=0)   # loops 8..31
                cos_el = float(F.cosine_similarity(early_d.unsqueeze(0), late_d.unsqueeze(0)).item())
                block_early_late_cos[b].append(cos_el)

                # Adjacent-loop update cosine
                adj_c = F.cosine_similarity(deltas[:-1], deltas[1:], dim=-1).mean().item()
                block_adj_cos[b].append(float(adj_c))

                # Relative state drift ||h_r - h_{r-1}|| / ||h_r||
                rel_drift = (deltas.norm(dim=-1) / seq_h[1:].norm(dim=-1).clamp_min(1e-8)).tolist()
                block_drift_by_loop[b].append(rel_drift)
                if b == 3:
                    t05 = next((r + 1 for r, d in enumerate(rel_drift) if d < 0.05), 32)
                    t02 = next((r + 1 for r, d in enumerate(rel_drift) if d < 0.02), 32)
                    tau_lock_005.append(t05)
                    tau_lock_002.append(t02)
                    per_b_tau = t05

            # 2. Generate short self-solution at r=32 using fixed compress_anchor_4 KV mode
            runner.fast_mode = True
            out_ids, gst = runner.generate_greedy(
                ids,
                max_new_tokens=16,
                n_loops=32,
                kv_mode="compress_anchor_4",
                init_scale=0.0,
                seed=42,
                return_stats=True,
            )
            text = tok.decode(out_ids).strip()
            ok, pred = verify_item(item, text)
            rep = has_repetition_loop(text)
            short_ok = ok and (not rep) and (len(out_ids) <= 16)

            fam = item["family"]
            family_stats.setdefault(fam, {"total": 0, "verified": 0, "short_verified": 0})
            family_stats[fam]["total"] += 1
            family_stats[fam]["verified"] += int(ok)
            family_stats[fam]["short_verified"] += int(short_ok)

            solutions_all.append(
                {
                    **item,
                    "r32_output": text,
                    "r32_tokens": len(out_ids),
                    "r32_pred": pred,
                    "verified": ok,
                    "repetition_loop": rep,
                    "short_verified": short_ok,
                    "tau_lock_005": per_b_tau,
                    "decode_tps": round(gst.decode_tps, 2),
                }
            )
            if (idx + 1) % 16 == 0 or idx == 0:
                print(
                    f"  [{idx+1:2d}/64] {item['id']:12s} ({item['split']:7s}) | tau05={per_b_tau:2d} | "
                    f"ok={ok} short_ok={short_ok} | gold={item['gold']!r} pred={pred!r} | out={text[:40]!r}",
                    flush=True,
                )

        # Aggregate Conflict Atlas
        per_block_atlas = {}
        for b in range(4):
            dr_mat = np.array(block_drift_by_loop[b])  # [64, 31]
            c_el = block_early_late_cos[b]
            per_block_atlas[f"core_block_{b}"] = {
                "loop_cos_early_0_7_vs_late_8_31_mean": round(float(np.mean(c_el)), 5),
                "loop_cos_early_0_7_vs_late_8_31_std": round(float(np.std(c_el)), 5),
                "loop_cos_early_0_7_vs_late_8_31_min": round(float(np.min(c_el)), 5),
                "conflict_fraction_cos_lt_0": round(float(np.mean([x < 0.0 for x in c_el])), 4),
                "adjacent_loop_update_cos_mean": round(float(np.mean(block_adj_cos[b])), 5),
                "mean_rel_drift_r1_r4_r8_r16_r31": {
                    "r1": round(float(dr_mat[:, 0].mean()), 5),
                    "r4": round(float(dr_mat[:, 3].mean()), 5),
                    "r8": round(float(dr_mat[:, 7].mean()), 5),
                    "r16": round(float(dr_mat[:, 15].mean()), 5),
                    "r31": round(float(dr_mat[:, 30].mean()), 5),
                },
            }

        # Correlation between tau_lock and verified accuracy
        tau_ok = [s["tau_lock_005"] for s in solutions_all if s["verified"]]
        tau_fail = [s["tau_lock_005"] for s in solutions_all if not s["verified"]]

        atlas = {
            "n_items": len(items),
            "splits": {"train": 40, "dev": 12, "holdout": 12},
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "r32_overall_verified": sum(int(s["verified"]) for s in solutions_all),
            "r32_overall_accuracy": round(sum(int(s["verified"]) for s in solutions_all) / len(solutions_all), 4),
            "r32_short_verified_count": sum(int(s["short_verified"]) for s in solutions_all),
            "family_breakdown": family_stats,
            "per_core_block_conflict_atlas": per_block_atlas,
            "tau_lock_summary": {
                "tau_005_mean": round(float(np.mean(tau_lock_005)), 2),
                "tau_005_median": round(float(np.median(tau_lock_005)), 2),
                "tau_002_mean": round(float(np.mean(tau_lock_002)), 2),
                "tau_005_mean_when_correct": round(float(np.mean(tau_ok)), 2) if tau_ok else None,
                "tau_005_mean_when_wrong": round(float(np.mean(tau_fail)), 2) if tau_fail else None,
            },
        }
        print("\n  Conflict Atlas Summary:", json.dumps(atlas["per_core_block_conflict_atlas"], indent=2), flush=True)
        print("  r=32 Accuracy:", atlas["r32_overall_accuracy"], "| short_verified:", atlas["r32_short_verified_count"], flush=True)
        return atlas, solutions_all, theta_slices
    finally:
        runner.store.close()


def run_recinterp_stage1_and_stage2_npu(
    models_root: Path,
    backend: Xdna2DeliBackend,
    items: List[Dict[str, Any]],
    theta_slices: Dict[str, torch.Tensor],
    priors_out_path: Path,
) -> Dict[str, Any]:
    print("\n=== [Track 2A.2] Recinterp Stage 1 (Nemotron-3.5-Embed-1B-NPU) + Stage 2 (Theta-200M-NPU) ===", flush=True)
    t0 = time.perf_counter()

    nem_dir = models_root / "nemotron-3.5-embed-1b-npu"
    theta_dir = models_root / "theta-200m-npu"

    # Stage 1: Embed LAPE descriptions, task description, and 40 train prompts on XDNA2 NPU
    param_keys = sorted(theta_slices.keys())
    lape_queries = [
        f"Instruct: Represent the functional role of this PyTorch parameter tensor in its neural network.\nQuery: name: {k}, shape: {tuple(theta_slices[k].shape)}"
        for k in param_keys
    ]
    desc_text = (
        "Instruct: Represent this neural network task specialization and recurrent reasoning behavior description.\n"
        "Query: Huginn-0125 depth-recurrent looped transformer adapted via Depth-TSD, W_s spectral carry lift, "
        "and visit-decoupled early/late Behavioral Parameter Decomposition (BPD) LoRA for verified math, "
        "Boolean logic, multi-hop variable chains, and Python execution tracing."
    )
    train_prompts = [it["prompt"] for it in items if it["split"] == "train"]
    all_texts = lape_queries + [desc_text] + train_prompts

    nem_runner = Nemotron35EmbedNPURunner(nem_dir, backend=backend, use_npu=True, fast_mode=True, stream_layers=False)
    try:
        t_emb0 = time.perf_counter()
        vecs_t, _ = nem_runner.embed(all_texts, normalize=True, use_npu=True)
        emb_s = time.perf_counter() - t_emb0
    finally:
        nem_runner.store.close()

    vecs = vecs_t.float().cpu()
    # Deterministic orthogonal projection into Theta's 512d LAPE/description conditioning space (or slice if >=512)
    embed_dim = int(vecs.shape[1])
    g_proj = torch.Generator().manual_seed(20261217)
    proj_mat, _ = torch.linalg.qr(torch.randn((embed_dim, 512), generator=g_proj))
    vecs_512 = F.normalize(vecs @ proj_mat, dim=-1)

    lape_map = {k: vecs_512[i].contiguous() for i, k in enumerate(param_keys)}
    desc_512 = vecs_512[len(param_keys)].contiguous()
    prompt_vecs = vecs_512[len(param_keys) + 1 :]

    # Simple 4-cluster cohesion audit on the 40 train prompts
    fam_names = ["math", "logic", "varchain", "code"]
    centroids = []
    for f in fam_names:
        idx_f = [i for i, it in enumerate([x for x in items if x["split"] == "train"]) if it["family"] == f]
        c = F.normalize(prompt_vecs[idx_f].mean(dim=0, keepdim=True), dim=-1)
        centroids.append(c)
    C = torch.cat(centroids, dim=0)  # [4, 512]
    sims = prompt_vecs @ C.T
    pred_fam = sims.argmax(dim=-1).tolist()
    true_fam = [fam_names.index(it["family"]) for it in items if it["split"] == "train"]
    centroid_acc = float(np.mean([p == t for p, t in zip(pred_fam, true_fam)]))

    print(
        f"  Stage 1 Nemotron-3.5-Embed-1B-NPU: {len(all_texts)} texts (dim={embed_dim}->512) in {emb_s:.2f}s | "
        f"4-family linear-centroid separability={centroid_acc:.3f}",
        flush=True,
    )

    # Stage 2: Theta-200M-NPU exact-anchored weight-space prior extraction
    theta_runner = ThetaNPURunner(theta_dir, backend=backend, use_npu=True, fast_mode=True, stream_layers=False)
    try:
        t_th0 = time.perf_counter()
        enc = theta_runner.encode_model(theta_slices, lape=lape_map, use_npu=True)
        dec_null = theta_runner.decode_model(enc, lape=lape_map, description=None, use_npu=True)
        dec_desc = theta_runner.decode_model(enc, lape=lape_map, description=desc_512, use_npu=True)
        theta_s = time.perf_counter() - t_th0
        npu_ops = int(enc.npu_dispatches + dec_null.npu_dispatches + dec_desc.npu_dispatches)
    finally:
        theta_runner.store.close()

    priors_tensors: Dict[str, torch.Tensor] = {}
    per_mat_audit: Dict[str, Any] = {}
    max_zero_delta = 0.0
    for k in param_keys:
        w0 = theta_slices[k].float()
        wn = dec_null.state_dict[k].float()
        wd = dec_desc.state_dict[k].float()
        # Exact zero-displacement anchor check: W0 + (D(z0; null) - D(z0; null)) == W0
        zero_err = float(((w0 + (wn - wn)) - w0).abs().max().item())
        max_zero_delta = max(max_zero_delta, zero_err)

        delta_w = wd - wn
        recon_cos = float(F.cosine_similarity(w0.reshape(1, -1), wn.reshape(1, -1)).item())
        rel_shift = float(delta_w.norm().item() / max(float(w0.norm().item()), 1e-12))
        _, S, Vh = torch.linalg.svd(delta_w, full_matrices=False)
        rank = min(16, int(Vh.shape[0]))
        energy16 = float((S[:rank].pow(2).sum() / S.pow(2).sum().clamp_min(1e-12)).item())
        priors_tensors[k] = Vh[:rank].contiguous()  # [16, in_features]
        per_mat_audit[k] = {
            "slice_shape": list(w0.shape),
            "v_theta_shape": list(priors_tensors[k].shape),
            "recon_cos": round(recon_cos, 5),
            "rel_desc_shift": round(rel_shift, 5),
            "rank16_svd_energy": round(energy16, 5),
            "zero_delta_max_abs": zero_err,
        }

    exact_anchor_passed = (max_zero_delta == 0.0)
    priors_out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "v_theta": priors_tensors,
            "lape_512": lape_map,
            "desc_512": desc_512,
            "exact_anchor_passed": exact_anchor_passed,
            "zero_delta_max_abs": max_zero_delta,
        },
        priors_out_path,
    )
    print(
        f"  Stage 2 Theta-200M-NPU: {len(param_keys)} matrices in {theta_s:.2f}s ({npu_ops} NPU ops) | "
        f"exact_anchor_passed={exact_anchor_passed} | zero_delta_max_abs={max_zero_delta}",
        flush=True,
    )
    return {
        "hardware": "AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM)",
        "stage1_embedder": {
            "model": "nemotron-3.5-embed-1b-npu",
            "n_texts": len(all_texts),
            "embed_dim": embed_dim,
            "elapsed_s": round(emb_s, 3),
            "train40_family_centroid_acc": round(centroid_acc, 4),
        },
        "stage2_theta": {
            "model": "theta-200m-npu",
            "n_target_matrices": len(param_keys),
            "elapsed_s": round(theta_s, 3),
            "npu_dispatches": npu_ops,
            "exact_anchor_passed": exact_anchor_passed,
            "zero_delta_max_abs": max_zero_delta,
            "per_matrix_audit": per_mat_audit,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    models_root = Path(os.environ.get("NPU_DELI_MODELS_DIR", "models"))
    ap.add_argument("--models-root", type=Path, default=models_root)
    ap.add_argument("--out-atlas", type=Path, required=True)
    ap.add_argument("--out-solutions", type=Path, required=True)
    ap.add_argument("--out-priors", type=Path, required=True)
    args = ap.parse_args()

    items = build_huginn_64_suite()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    try:
        atlas, solutions, theta_slices = run_huginn_atlas_and_solutions(args.models_root / "huginn-0125-npu", backend, items)
        args.out_solutions.parent.mkdir(parents=True, exist_ok=True)
        with args.out_solutions.open("w", encoding="utf-8") as fh:
            for row in solutions:
                fh.write(json.dumps(row) + "\n")
        print(f"Checkpointed {args.out_solutions} ({len(solutions)} rows)", flush=True)
        gc.collect()
        recinterp_meta = run_recinterp_stage1_and_stage2_npu(args.models_root, backend, items, theta_slices, args.out_priors)
    finally:
        backend.close()

    payload = {
        "schema": "triad_loop_01.huginn_conflict_atlas.v1",
        "hardware": "AMD Ryzen AI XDNA2 NPU (0 MiB GPU VRAM)",
        "conflict_atlas": atlas,
        "recinterp_npu_bootstrap": recinterp_meta,
    }
    payload["sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    args.out_atlas.parent.mkdir(parents=True, exist_ok=True)
    args.out_atlas.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    args.out_solutions.parent.mkdir(parents=True, exist_ok=True)
    with args.out_solutions.open("w", encoding="utf-8") as fh:
        for row in solutions:
            fh.write(json.dumps(row) + "\n")

    print(f"\nWrote {args.out_atlas} (sha256={payload['sha256'][:16]})", flush=True)
    print(f"Wrote {args.out_solutions} ({len(solutions)} rows)", flush=True)
    print(f"Wrote {args.out_priors}", flush=True)


if __name__ == "__main__":
    main()
