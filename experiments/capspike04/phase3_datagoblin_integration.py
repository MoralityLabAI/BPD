"""CAPSPIKE-04 Phase 3: DataGoblin Prelude-Core^L-Coda integration, SmolLM2 control, and BPD-guided selective LoRA.

Implements `program = Coda(Core^L(Prelude(candidate_table)))` eliminating 100% of autoregressive output tokens:
  1. Loads `Aleph-1B-DataGoblin-Native` (999.35M native recurrent architecture: Prelude block 0,
     shared Core blocks 1..10 looped L in {1, 2, 4} times, native coda blocks 11..13) in BF16 (~2.0 GiB VRAM),
     extracting per-candidate token-span hidden states `z_i^(L)` strictly under the 4 GB RTX 3050 VRAM budget.
  2. Attaches a compact structured Computational Coda head emitting unique `[[id, q], ...]` + STOP/abstain
     (0 autoregressive output tokens!) compiled via `coda.compile_ids` — comparing:
       - Pure-LM-Representation Coda (backbone hidden states only, testing text-to-program extraction)
       - Hybrid Backbone + Candidate-Stats Coda (fusing backbone `z_i^(L)` with candidate stats & correlations)
       - Depth sweep `L in {1, 2, 4}` on `Aleph-1B-DataGoblin-Native`
  3. Runs `SmolLM2-135M-Instruct + Structured Coda` (0 output tokens) as the language-model control
     against autoregressive `SmolLM2-135M` (Phase 1) and standalone `<64K` RecurrentCoda (Phase 2).
  4. Runs BPD-guided selective LoRA placement on `SmolLM2-135M` (top-15 BPD-salient layers at rank-32 vs
     equal-trainable-parameter uniform rank-16 across all 30 layers vs bottom-15 BPD layers at rank-32).
  5. Explicitly records `Basil` availability (`no_local_checkpoint_present_on_host`).
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

CAPSPIKE03_DIR = Path(__file__).resolve().parents[1] / "capspike03"
if str(CAPSPIKE03_DIR) not in sys.path:
    sys.path.insert(0, str(CAPSPIKE03_DIR))

import gym_v2
from phase1_baseline import evaluate_direct_classical, summarize_arm
from phase6_distill_discovery import _get_rss_mib

import coda
from capspike04_dataset import parse_strict_id_selection
from phase2_structured_coda import (
    Q_VALUES,
    RecurrentTiedCoda,
    build_world_coda_tensors,
    count_params,
    decode_and_compile_coda,
    _compute_step_loss,
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Native Aleph-1B-DataGoblin Recurrent Model (Prelude -> Core^L -> Coda)
# ---------------------------------------------------------------------------


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1.1920928955078125e-7) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype) * weight


def _build_rope(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rot = torch.cat([-x2, x1], dim=-1)
    return x * cos + rot * sin


class NativeDataGoblinBlock(nn.Module):
    """Exact native block of Aleph-1B-DataGoblin (GQA 16Q/4KV, head_dim=128, SwiGLU, RMSNorm)."""

    def __init__(self, hidden: int, inter: int, n_q: int = 16, n_kv: int = 4, hd: int = 128):
        super().__init__()
        self.n_q, self.n_kv, self.hd = n_q, n_kv, hd
        self.n1 = nn.Parameter(torch.empty(hidden))
        self.n2 = nn.Parameter(torch.empty(hidden))
        self.q = nn.Linear(hidden, n_q * hd, bias=False)
        self.kp = nn.Linear(hidden, n_kv * hd, bias=False)
        self.v = nn.Linear(hidden, n_kv * hd, bias=False)
        self.o = nn.Linear(n_q * hd, hidden, bias=False)
        self.gate = nn.Linear(hidden, inter, bias=False)
        self.up = nn.Linear(hidden, inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = _rms_norm(x, self.n1)
        q = self.q(h).view(B, T, self.n_q, self.hd).transpose(1, 2)
        k = self.kp(h).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        v = self.v(h).view(B, T, self.n_kv, self.hd).transpose(1, 2)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)
        # Repeat KV heads for GQA (16 / 4 = 4)
        rep = self.n_q // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o(attn_out)
        h2 = _rms_norm(x, self.n2)
        x = x + self.down(F.silu(self.gate(h2)) * self.up(h2))
        return x


class AlephDataGoblinNativeBackbone(nn.Module):
    """Native Aleph-1B-DataGoblin (`blocks.0`=Prelude, `blocks.1..10`=Recurrent Core^L, `blocks.11..13`=Coda)."""

    def __init__(self, safetensors_path: str, device: torch.device, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.hidden = 2048
        self.embed = nn.Embedding(49152, 2048)
        self.blocks = nn.ModuleList(
            [NativeDataGoblinBlock(2048, 8192 if i in (0, 11, 12, 13) else 8960) for i in range(14)]
        )
        self.norm = nn.Parameter(torch.empty(2048))

        # Stream-load safetensors directly into BF16 on target device (keeps peak RAM & VRAM minimal!)
        sd: dict[str, torch.Tensor] = {}
        with safe_open(safetensors_path, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                sd[k] = sf.get_tensor(k).to(dtype=dtype)
        # Map exact safetensors keys
        self.embed.weight.data = sd.pop("embed.weight").to(device=device, dtype=dtype)
        self.norm.data = sd.pop("norm.weight").to(device=device, dtype=dtype)
        for i in range(14):
            blk = self.blocks[i]
            blk.n1.data = sd.pop(f"blocks.{i}.n1.weight").to(device=device, dtype=dtype)
            blk.n2.data = sd.pop(f"blocks.{i}.n2.weight").to(device=device, dtype=dtype)
            for name in ("q", "kp", "v", "o", "gate", "up", "down"):
                getattr(blk, name).weight.data = sd.pop(f"blocks.{i}.{name}.weight").to(device=device, dtype=dtype)
        assert not sd, f"Unconsumed safetensors keys: {list(sd.keys())[:5]}"
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward_loops(self, input_ids: torch.Tensor, loop_depths: tuple[int, ...] = (1, 2, 4)) -> dict[int, torch.Tensor]:
        """Run Prelude(block 0) -> Core^L(blocks 1..10) -> Native Coda(blocks 11..13) for requested depths L."""
        B, T = input_ids.shape
        x = self.embed(input_ids)
        cos, sin = _build_rope(T, 128, x.device, x.dtype)
        # Prelude
        h = self.blocks[0](x, cos, sin)
        max_L = max(loop_depths)
        want = set(loop_depths)
        outputs: dict[int, torch.Tensor] = {}
        for l_idx in range(1, max_L + 1):
            for bi in range(1, 11):
                h = self.blocks[bi](h, cos, sin)
            if l_idx in want:
                hc = h
                for ci in (11, 12, 13):
                    hc = self.blocks[ci](hc, cos, sin)
                outputs[l_idx] = _rms_norm(hc, self.norm)
        return outputs


# ---------------------------------------------------------------------------
# Candidate-Table Span Tokenizer & Feature Extraction
# ---------------------------------------------------------------------------


def tokenize_packet_with_spans(tokenizer, packet: dict[str, Any], k_support: int) -> tuple[list[int], list[tuple[int, int]]]:
    """Serialize candidate table into tokens while tracking exact `[start, end)` token span per candidate."""
    p = int(packet["p"])
    header = f"World p={p} rows=12 k={k_support} candidates={len(packet['candidates'])}.\n"
    ids = tokenizer.encode(header, add_special_tokens=True)
    spans: list[tuple[int, int]] = []
    for c in packet["candidates"]:
        f = c["feature"]
        sg, cg, ca = c["stats"]
        line = (
            f"ID {c['id']}: {f['op']} r={f['rows']} c={f['coeffs']} v={f['value']} "
            f"sg={sg:+.3f} cg={cg:+.3f} auc={ca:.3f}\n"
        )
        toks = tokenizer.encode(line, add_special_tokens=False)
        s0 = len(ids)
        ids.extend(toks)
        s1 = len(ids)
        spans.append((s0, max(s0 + 1, s1)))
    return ids, spans


def extract_backbone_candidate_states_datagoblin(
    safetensors_path: str,
    tokenizer_dir: str,
    items: list[dict[str, Any]],
    loop_depths: tuple[int, ...] = (1, 2, 4),
) -> tuple[dict[int, list[torch.Tensor]], dict[str, Any]]:
    """Run Aleph-1B-DataGoblin-Native Prelude-Core^L across worlds and pool per-candidate span representations."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    backbone = AlephDataGoblinNativeBackbone(safetensors_path, device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    load_s = time.perf_counter() - t0

    by_depth: dict[int, list[torch.Tensor]] = {L: [] for L in loop_depths}
    infer_ms_by_depth: dict[int, list[float]] = {L: [] for L in loop_depths}
    n_params = sum(p.numel() for p in backbone.parameters())

    for it in items:
        packet = it["packet"]
        k_sup = int(it["world"]["support"][0]["task"]["k"])
        ids, spans = tokenize_packet_with_spans(tok, packet, k_sup)
        if not spans:
            for L in loop_depths:
                by_depth[L].append(torch.zeros((0, 2048), dtype=torch.float32))
            continue
        inp = torch.tensor([ids[:1900]], dtype=torch.long, device=device)
        t_f = time.perf_counter_ns()
        outs = backbone.forward_loops(inp, loop_depths=loop_depths)
        dt_ms = (time.perf_counter_ns() - t_f) / 1e6
        for L in loop_depths:
            H = outs[L][0].float()  # [T, 2048]
            pooled = []
            for s0, s1 in spans:
                s0c = min(s0, H.shape[0] - 1)
                s1c = min(max(s0c + 1, s1), H.shape[0])
                # Concatenate mean + last token? Keep exact 2048-d mean pool for clean projection
                pooled.append(H[s0c:s1c].mean(dim=0))
            by_depth[L].append(torch.stack(pooled, dim=0).cpu())
            infer_ms_by_depth[L].append(dt_ms * (L / float(max(loop_depths))))

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    assert peak_res < 4096.0, f"DataGoblin exceeded 4 GB VRAM budget: reserved={peak_res} MiB"

    meta = {
        "backbone": "Aleph-1B-DataGoblin-Native",
        "backbone_params": n_params,
        "dtype": "bfloat16" if device.type == "cuda" else "float32",
        "load_s": round(load_s, 2),
        "peak_allocated_mib": peak_alloc,
        "peak_reserved_mib": peak_res,
        "within_4gb_vram_budget": (peak_res < 4096.0),
        "rss_mib": _get_rss_mib(),
        "mean_backbone_ms_by_depth": {str(L): round(float(statistics.mean(v)), 2) if v else 0.0 for L, v in infer_ms_by_depth.items()},
    }
    del backbone
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return by_depth, meta


def extract_backbone_candidate_states_smollm2(
    model_dir: str,
    items: list[dict[str, Any]],
) -> tuple[list[torch.Tensor], dict[str, Any]]:
    """Run SmolLM2-135M backbone (no autoregressive generation!) and pool per-candidate span states."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        local_files_only=True,
    ).to(device)
    mdl.eval()
    h_dim = int(mdl.config.hidden_size)
    n_params = sum(p.numel() for p in mdl.parameters())

    reps: list[torch.Tensor] = []
    ms_list: list[float] = []
    with torch.no_grad():
        for it in items:
            packet = it["packet"]
            k_sup = int(it["world"]["support"][0]["task"]["k"])
            ids, spans = tokenize_packet_with_spans(tok, packet, k_sup)
            if not spans:
                reps.append(torch.zeros((0, h_dim), dtype=torch.float32))
                continue
            inp = torch.tensor([ids[:1900]], dtype=torch.long, device=device)
            t_f = time.perf_counter_ns()
            H = mdl.model(input_ids=inp, use_cache=False).last_hidden_state[0].float()
            ms_list.append((time.perf_counter_ns() - t_f) / 1e6)
            pooled = []
            for s0, s1 in spans:
                s0c = min(s0, H.shape[0] - 1)
                s1c = min(max(s0c + 1, s1), H.shape[0])
                pooled.append(H[s0c:s1c].mean(dim=0))
            reps.append(torch.stack(pooled, dim=0).cpu())

    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2) if device.type == "cuda" else 0.0
    assert peak_res < 4096.0, f"SmolLM2 exceeded 4 GB VRAM budget: reserved={peak_res} MiB"

    meta = {
        "backbone": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "backbone_params": n_params,
        "hidden_size": h_dim,
        "peak_allocated_mib": peak_alloc,
        "peak_reserved_mib": peak_res,
        "within_4gb_vram_budget": (peak_res < 4096.0),
        "rss_mib": _get_rss_mib(),
        "mean_backbone_ms": round(float(statistics.mean(ms_list)), 2) if ms_list else 0.0,
    }
    del mdl
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return reps, meta


# ---------------------------------------------------------------------------
# Integrated Backbone-to-Coda Head (Zero Autoregressive Output Tokens!)
# ---------------------------------------------------------------------------


class IntegratedBackboneCoda(nn.Module):
    """Structured Computational Coda consuming backbone candidate representations `z` (and optionally numeric stats)."""

    def __init__(self, lm_dim: int, num_dim: int = 21, d: int = 40, coda_depth: int = 4, mode: str = "hybrid"):
        super().__init__()
        self.mode = mode  # "lm_only" or "hybrid"
        self.lm_norm = nn.LayerNorm(lm_dim)
        self.lm_proj = nn.Linear(lm_dim, d)
        if mode == "hybrid":
            self.coda = RecurrentTiedCoda(in_dim=d + num_dim, d=d, depth=coda_depth)
        else:
            self.coda = RecurrentTiedCoda(in_dim=d, d=d, depth=coda_depth)

    def forward(self, z_lm: torch.Tensor, feats: torch.Tensor, edges: torch.Tensor) -> dict[str, Any]:
        if feats.shape[0] == 0:
            return self.coda(feats.new_zeros((0, self.coda.in_dim)), edges)
        zp = F.gelu(self.lm_proj(self.lm_norm(z_lm)))
        if self.mode == "hybrid":
            x = torch.cat([zp, feats], dim=-1)
        else:
            x = zp
        return self.coda(x, edges)


def train_and_eval_integrated_coda(
    train_items: list[dict[str, Any]],
    train_z: list[torch.Tensor],
    eval_items: list[dict[str, Any]],
    eval_z: list[torch.Tensor],
    *,
    mode: str,  # "lm_only" or "hybrid"
    d: int = 16,
    coda_depth: int = 4,
    seeds: tuple[int, ...] = (101, 202, 303),
    epochs: int = 22,
) -> dict[str, Any]:
    lm_dim = int(train_z[0].shape[-1])
    num_dim = int(train_items[0]["feats"].shape[-1])
    seed_rows = []
    for sd in seeds:
        set_seed(sd)
        mdl = IntegratedBackboneCoda(lm_dim=lm_dim, num_dim=num_dim, d=d, coda_depth=coda_depth, mode=mode)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2.5e-3, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        rng = random.Random(sd)
        active = [i for i, it in enumerate(train_items) if it["feats"].shape[0] > 0]

        for _ in range(epochs):
            mdl.train()
            order = list(active)
            rng.shuffle(order)
            opt.zero_grad()
            acc = 0
            for idx in order:
                it = train_items[idx]
                out = mdl(train_z[idx], it["feats"], it["edges"])
                loss = _compute_step_loss(out, it, use_cal_surrogate=True)
                if "loop_outputs" in out and len(out["loop_outputs"]) > 1:
                    inter = out["loop_outputs"][:-1]
                    loss = loss + 0.35 * (sum(_compute_step_loss(lo, it, use_cal_surrogate=False) for lo in inter) / len(inter))
                (loss / 8.0).backward()
                acc += 1
                if acc % 8 == 0:
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()
                    opt.zero_grad()
            if acc % 8 != 0:
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                opt.step()
                opt.zero_grad()
            sched.step()

        mdl.eval()
        arm_rows = []
        null_tot, null_ab, nonnull_ab = 0, 0, 0
        coda_ms = []
        with torch.no_grad():
            for it, z in zip(eval_items, eval_z, strict=True):
                w, packet = it["world"], it["packet"]
                t0 = time.perf_counter_ns()
                out = mdl(z, it["feats"], it["edges"])
                dec = decode_and_compile_coda(out, packet)
                coda_ms.append((time.perf_counter_ns() - t0) / 1e6)
                prog, ab = dec["program"], dec["abstained"]
                if w["family"] == "null_v2":
                    null_tot += 1
                    if ab:
                        null_ab += 1
                elif ab:
                    nonnull_ab += 1
                ev = evaluate_direct_classical(w) if ab else gym_v2.evaluate_v2(w, prog)
                arm_rows.append({"root": w["episode_id"], "family": w["family"], "discovery": {"valid": True, "abstained": ab, "terms": len(prog["terms"])}, "eval": ev})
        s = summarize_arm(arm_rows)
        tp, fp, fn = null_ab, nonnull_ab, null_tot - null_ab
        prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        s.update({
            "seed": sd,
            "head_params": count_params(mdl),
            "autoregressive_output_tokens": 0,
            "null_abstain_f1": round(f1, 4),
            "mean_coda_head_ms": round(float(statistics.mean(coda_ms)), 3) if coda_ms else 0.0,
        })
        seed_rows.append(s)

    srs = [r["solve_rate"] for r in seed_rows]
    aucs = [r["mean_auroc"] for r in seed_rows]
    return {
        "mode": mode,
        "head_params": seed_rows[0]["head_params"],
        "autoregressive_output_tokens": 0,
        "mean_solve_rate": round(float(statistics.mean(srs)), 4),
        "std_solve_rate": round(float(statistics.stdev(srs)), 4) if len(srs) >= 2 else 0.0,
        "best_solve_rate": round(max(srs), 4),
        "mean_auroc": round(float(statistics.mean(aucs)), 4),
        "mean_valid_rate": round(float(statistics.mean(r["valid_program_rate"] for r in seed_rows)), 4),
        "mean_null_abstain_f1": round(float(statistics.mean(r["null_abstain_f1"] for r in seed_rows)), 4),
        "mean_coda_head_ms": round(float(statistics.mean(r["mean_coda_head_ms"] for r in seed_rows)), 3),
        "per_seed": seed_rows,
    }


# ---------------------------------------------------------------------------
# Phase 7 Support: BPD-Guided Selective LoRA Placement vs Equal-Param Control
# ---------------------------------------------------------------------------


def run_bpd_selective_lora_control(
    model_dir: str,
    bundle: dict[str, Any],
    *,
    seeds: tuple[int, ...] = (101, 202, 303),
    epochs: int = 4,
) -> dict[str, Any]:
    """Compare BPD-guided selective LoRA (top-15 layers @ r=32) vs equal-parameter uniform LoRA (all 30 @ r=16)
    vs bottom-15 BPD layers (@ r=32) on SmolLM2-135M Arm D1!"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Step 1: Measure physical layer write salience (BPD residual displacement ||Delta h_l||_2) on 16 fresh train prompts
    base = AutoModelForCausalLM.from_pretrained(
        model_dir,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        local_files_only=True,
    ).to(device)
    base.eval()
    n_layers = int(base.config.num_hidden_layers)
    layer_writes = np.zeros(n_layers, dtype=np.float64)
    with torch.no_grad():
        for row in bundle["train"][:16]:
            msgs = [{"role": "user", "content": row["prompt_ids"]}]
            pt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = torch.tensor([tok.encode(pt, add_special_tokens=False)[:1024]], dtype=torch.long, device=device)
            hs = base.model(input_ids=inp, output_hidden_states=True, use_cache=False).hidden_states
            for li in range(n_layers):
                delta = (hs[li + 1][0, -16:, :].float() - hs[li][0, -16:, :].float())
                layer_writes[li] += float(delta.norm(dim=-1).mean().item()) / 16.0
    del base
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    ranked_layers = sorted(range(n_layers), key=lambda i: -layer_writes[i])
    half = n_layers // 2
    top_layers = sorted(ranked_layers[:half])
    bot_layers = sorted(ranked_layers[half:])
    all_layers = list(range(n_layers))

    # Build compact D1 train dataset (all 112 fresh train worlds, ~480 tokens/prompt for fast <2 GiB VRAM training!)
    from phase1_teacher_compression import _compact_equal_prompt
    train_d1 = [
        {
            "episode_id": r["episode_id"],
            "prompt": _compact_equal_prompt(r["packet"], int(r["k_support"]), "ids"),
            "completion": json.dumps(r["arm_D1_compact_ids"], separators=(",", ":")),
        }
        for r in bundle["train"]
    ]
    eval_rows = bundle["eval"]

    def _run_placement(label: str, layers: list[int], rank: int) -> dict[str, Any]:
        per_seed = []
        for sd in seeds:
            set_seed(sd)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            mdl_base = AutoModelForCausalLM.from_pretrained(
                model_dir,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                local_files_only=True,
            ).to(device)
            mdl_base.config.use_cache = False
            mdl_base.gradient_checkpointing_enable()
            mdl_base.enable_input_require_grads()
            cfg = LoraConfig(
                r=rank,
                lora_alpha=rank * 2,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                layers_to_transform=layers,
            )
            mdl = get_peft_model(mdl_base, cfg)
            tr_params = sum(p.numel() for p in mdl.parameters() if p.requires_grad)

            encoded = []
            for ex in train_d1:
                pt = tok.apply_chat_template([{"role": "user", "content": ex["prompt"]}], tokenize=False, add_generation_prompt=True)
                p_ids = tok.encode(pt, add_special_tokens=False)
                c_ids = tok.encode(ex["completion"], add_special_tokens=False) + [tok.eos_token_id]
                ids = p_ids + c_ids
                encoded.append((ids, len(p_ids)))

            rng = random.Random(sd)
            sched_list = []
            for _ in range(epochs):
                blk = list(encoded)
                rng.shuffle(blk)
                sched_list.extend(blk)

            opt = torch.optim.AdamW([p for p in mdl.parameters() if p.requires_grad], lr=2.5e-4, weight_decay=0.01)
            lr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, (len(sched_list) + 7) // 8))
            mdl.train()
            opt.zero_grad()
            for idx, (ids, p_len) in enumerate(sched_list):
                inp = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
                tgt = torch.tensor([ids[1:]], dtype=torch.long, device=device)
                c_start = max(0, p_len - 1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    h = mdl.base_model.model.model(input_ids=inp, use_cache=False).last_hidden_state[:, c_start:, :]
                    logits = mdl.base_model.model.lm_head(h)
                    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt[:, c_start:].reshape(-1))
                (loss / 8.0).backward()
                if (idx + 1) % 8 == 0 or (idx + 1) == len(sched_list):
                    torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                    opt.step()
                    lr_sched.step()
                    opt.zero_grad()

            mdl.eval()
            mdl_base.gradient_checkpointing_disable()
            eval_mdl = mdl.merge_and_unload()
            eval_mdl.eval()
            eval_mdl.config.use_cache = True
            if device.type == "cuda":
                torch.cuda.empty_cache()
            mo_solved, tot_q, valid_w, aurocs = 0, 0, 0, []
            eval_pids = []
            for row in eval_rows:
                pt = tok.apply_chat_template([{"role": "user", "content": _compact_equal_prompt(row["packet"], int(row["k_support"]), "ids")}], tokenize=False, add_generation_prompt=True)
                eval_pids.append(tok.encode(pt, add_special_tokens=False))
            pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            eb = 7 if device.type == "cuda" else 4
            with torch.no_grad():
                for b0 in range(0, len(eval_rows), eb):
                    b_rows = eval_rows[b0 : b0 + eb]
                    b_pids = eval_pids[b0 : b0 + eb]
                    mp = max(len(x) for x in b_pids)
                    imat = torch.full((len(b_pids), mp), pad_id, dtype=torch.long, device=device)
                    amat = torch.zeros((len(b_pids), mp), dtype=torch.long, device=device)
                    for bi, pids in enumerate(b_pids):
                        imat[bi, mp - len(pids) :] = torch.tensor(pids, dtype=torch.long, device=device)
                        amat[bi, mp - len(pids) :] = 1
                    gen = eval_mdl.generate(input_ids=imat, attention_mask=amat, max_new_tokens=48, do_sample=False, pad_token_id=pad_id, eos_token_id=tok.eos_token_id)
                    for bi, row in enumerate(b_rows):
                        w, packet = row["world"], row["packet"]
                        raw_new = gen[bi, mp:].tolist()
                        if tok.eos_token_id in raw_new:
                            new_t = raw_new[: raw_new.index(tok.eos_token_id) + 1]
                            comp = True
                        else:
                            new_t = raw_new
                            comp = (len(new_t) < 48)
                        parsed = parse_strict_id_selection(tok.decode(new_t, skip_special_tokens=True).strip(), packet, completed=comp)
                        tot_q += len(w["query"])
                        if parsed["valid"]:
                            valid_w += 1
                            prog = parsed["program"]
                            ev = evaluate_direct_classical(w) if len(prog["terms"]) == 0 else gym_v2.evaluate_v2(w, prog)
                            mo_solved += sum(int(q["solved"]) for q in ev["query"])
                            aurocs.extend(float(q["auc"]) for q in ev["query"])
                        else:
                            aurocs.extend([0.5] * len(w["query"]))

            peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2) if device.type == "cuda" else 0.0
            assert peak_res < 4096.0, f"BPD Selective LoRA exceeded 4 GB VRAM: {peak_res} MiB"
            per_seed.append({
                "seed": sd,
                "trainable_params": tr_params,
                "model_only_solve_rate": round(mo_solved / max(1, tot_q), 4),
                "valid_rate": round(valid_w / max(1, len(eval_rows)), 4),
                "mean_auroc": round(float(statistics.mean(aurocs)), 4),
                "peak_reserved_mib": peak_res,
                "train_s": round(time.perf_counter() - t0, 1),
            })
            print(
                f"    [{label} s={sd}] solve={mo_solved/max(1,tot_q)*100:5.1f}% valid={valid_w/max(1,len(eval_rows))*100:5.1f}% "
                f"VRAM_res={peak_res:.0f}MiB ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
            del eval_mdl, mdl, mdl_base, opt
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        srs = [r["model_only_solve_rate"] for r in per_seed]
        return {
            "placement": label,
            "layers": layers,
            "rank": rank,
            "trainable_params": per_seed[0]["trainable_params"],
            "mean_model_only_solve_rate": round(float(statistics.mean(srs)), 4),
            "std_model_only_solve_rate": round(float(statistics.stdev(srs)), 4) if len(srs) >= 2 else 0.0,
            "mean_valid_rate": round(float(statistics.mean(r["valid_rate"] for r in per_seed)), 4),
            "mean_auroc": round(float(statistics.mean(r["mean_auroc"] for r in per_seed)), 4),
            "max_peak_reserved_mib": max(r["peak_reserved_mib"] for r in per_seed),
            "per_seed": per_seed,
        }

    bpd_top = _run_placement("bpd_top15_r32", top_layers, 32)
    uniform = _run_placement("uniform_all30_r16", all_layers, 16)
    bpd_bot = _run_placement("bpd_bottom15_r32", bot_layers, 32)
    assert bpd_top["trainable_params"] == uniform["trainable_params"] == bpd_bot["trainable_params"], "Trainable params must match!"
    print(
        f"  [BPD Selective LoRA (params={bpd_top['trainable_params']})] "
        f"top15_r32={bpd_top['mean_model_only_solve_rate']*100:.1f}% | "
        f"uniform_all30_r16={uniform['mean_model_only_solve_rate']*100:.1f}% | "
        f"bot15_r32={bpd_bot['mean_model_only_solve_rate']*100:.1f}%",
        flush=True,
    )
    return {
        "equal_trainable_params": bpd_top["trainable_params"],
        "layer_write_salience_norm": [round(float(x), 4) for x in layer_writes],
        "bpd_top15_r32": bpd_top,
        "uniform_all30_r16": uniform,
        "bpd_bottom15_r32": bpd_bot,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--datagoblin-weights", type=str, required=True)
    ap.add_argument("--datagoblin-tok", type=str, required=True)
    ap.add_argument("--smollm2-dir", type=str, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=22)
    args = ap.parse_args()

    t0 = time.time()
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    print(f"[Phase 3] Host GPU: {gpu_name} | 4 GB RTX 3050 VRAM budget enforced", flush=True)

    train_items = [build_world_coda_tensors(r, is_train=True) for r in bundle["train"]]
    eval_items = [build_world_coda_tensors(r, is_train=False) for r in bundle["eval"]]

    # 1. Aleph-1B-DataGoblin-Native Prelude -> Core^L (L in {1, 2, 4}) -> Structured Coda (0 output tokens!)
    print("[Phase 3] 1/3 Running Aleph-1B-DataGoblin-Native Prelude->Core^L (L in {1, 2, 4})...", flush=True)
    all_items = train_items + eval_items
    dg_states_all, dg_meta = extract_backbone_candidate_states_datagoblin(
        args.datagoblin_weights, args.datagoblin_tok, all_items, loop_depths=(1, 2, 4)
    )
    n_tr = len(train_items)
    print(
        f"  [DataGoblin Native] params={dg_meta['backbone_params']:,} VRAM={dg_meta['peak_allocated_mib']}/{dg_meta['peak_reserved_mib']}MiB "
        f"(<4GB={dg_meta['within_4gb_vram_budget']}) ms/world={dg_meta['mean_backbone_ms_by_depth']}",
        flush=True,
    )

    dg_results: dict[str, Any] = {}
    for L in (1, 2, 4):
        tr_z = dg_states_all[L][:n_tr]
        ev_z = dg_states_all[L][n_tr:]
        lm_only = train_and_eval_integrated_coda(train_items, tr_z, eval_items, ev_z, mode="lm_only", epochs=args.epochs)
        hybrid = train_and_eval_integrated_coda(train_items, tr_z, eval_items, ev_z, mode="hybrid", epochs=args.epochs)
        dg_results[f"L={L}"] = {"lm_only_coda": lm_only, "hybrid_coda": hybrid}
        print(
            f"  [DataGoblin+Coda L={L}] lm_only={lm_only['mean_solve_rate']*100:5.1f}% (valid={lm_only['mean_valid_rate']*100:.0f}%) | "
            f"hybrid={hybrid['mean_solve_rate']*100:5.1f}% (best={hybrid['best_solve_rate']*100:5.1f}%, valid={hybrid['mean_valid_rate']*100:.0f}%) "
            f"output_tokens=0",
            flush=True,
        )

    # 2. SmolLM2-135M + Structured Coda control (0 output tokens!)
    print("[Phase 3] 2/3 Running SmolLM2-135M + Structured Coda control (0 output tokens)...", flush=True)
    sm_states_all, sm_meta = extract_backbone_candidate_states_smollm2(args.smollm2_dir, all_items)
    sm_tr_z, sm_ev_z = sm_states_all[:n_tr], sm_states_all[n_tr:]
    sm_lm_only = train_and_eval_integrated_coda(train_items, sm_tr_z, eval_items, sm_ev_z, mode="lm_only", epochs=args.epochs)
    sm_hybrid = train_and_eval_integrated_coda(train_items, sm_tr_z, eval_items, sm_ev_z, mode="hybrid", epochs=args.epochs)
    print(
        f"  [SmolLM2+Coda] VRAM={sm_meta['peak_allocated_mib']}/{sm_meta['peak_reserved_mib']}MiB | "
        f"lm_only={sm_lm_only['mean_solve_rate']*100:5.1f}% | hybrid={sm_hybrid['mean_solve_rate']*100:5.1f}% "
        f"(best={sm_hybrid['best_solve_rate']*100:5.1f}%) output_tokens=0",
        flush=True,
    )

    # 3. BPD-guided selective LoRA placement vs equal-parameter control on SmolLM2-135M (for Phase 7!)
    print("[Phase 3] 3/3 Running BPD-guided selective LoRA placement control on SmolLM2-135M (3 seeds)...", flush=True)
    bpd_lora = run_bpd_selective_lora_control(args.smollm2_dir, bundle, seeds=(101, 202, 303), epochs=2)

    receipt = {
        "schema": "capspike04-phase3-datagoblin-integration/v1",
        "created_utc": _utc_now(),
        "confirmation_authorized": False,
        "host_gpu": gpu_name,
        "vram_budget_mib": 4096.0,
        "elapsed_s": round(time.time() - t0, 1),
        "basil_status": "unavailable_no_local_checkpoint_present_on_host",
        "datagoblin_native": {
            "backbone_meta": dg_meta,
            "architecture": "program = Coda(Core^L(Prelude(candidate_table)))",
            "loop_results": dg_results,
        },
        "smollm2_coda_control": {
            "backbone_meta": sm_meta,
            "lm_only_coda": sm_lm_only,
            "hybrid_coda": sm_hybrid,
        },
        "bpd_selective_lora_control": bpd_lora,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Phase 3] Wrote scrubbed receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
