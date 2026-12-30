#!/usr/bin/env python3
"""BAE-02 Memory-Safe Checkpointed Recurrent Extractor for Stock Qwen, 30M Q1, and 30M Q2.

Executes exact read-only Q0 (24v), Q1 (44v), and Q2 (44v) schedules on the 4 GiB RTX 3050:
  - Enforces exact SHA-256 verification on all three frozen checkpoints before extraction.
  - Enforces an operator-authorized exclusive GPU lease (`--lease-approved <ID>`).
  - Preserves FP32 precision for `linear_attn.A_log`, `linear_attn.norm.weight`, and
    non-persistent RoPE `inv_freq` (matching DataGoblin `load_exported_checkpoint`).
  - Uses prefix `torch.no_grad()` + per-visit `torch.utils.checkpoint.checkpoint`
    (`use_reentrant=False`) across tail visits ONLY, keeping exact VJP costates with
    low peak VRAM (~1.8-2.3 GiB even at 44 visits on pure-PyTorch GatedDeltaNet fallback).
  - Slices `hidden_states[:, -1:, :]` before `lm_head` projection (zero full-seq vocab tensor).
  - Captures `H_pert` and exact `dy_true` in a single short tail-only `no_grad()` pass
    starting from `r_pert`.
  - Streams tamper-evident `.npz` shards + `fixture_manifest.json` onto external staging (`E:`).
  - Verifies `weights_sha256_before == weights_sha256_after` (`base_weight_updates = 0`).
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from safetensors.torch import load_file as st_load
from torch.utils.checkpoint import checkpoint as torch_ckpt
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.masking_utils import create_causal_mask

BAE02_DIR = Path(__file__).resolve().parent
if str(BAE02_DIR) not in sys.path:
    sys.path.insert(0, str(BAE02_DIR))

from checkpoint_gate import (  # noqa: E402
    PINNED_CHECKPOINTS,
    build_qwen35_24l_schedule,
    require_exclusive_gpu_lease,
    sha256_file,
    verify_checkpoint_file,
)
from fixture_extractor import verify_and_load_fixture_dir, write_streamed_shard  # noqa: E402


def load_frozen_recurrent_qwen35(
    arm_key: str,
    model_dir: Path,
    weights_path: Path,
    *,
    tokenizer_dir: Path | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
) -> tuple[Qwen3_5ForCausalLM, Any, dict[str, Any]]:
    """Load exact pinned Stock / 30M Q1 / 30M Q2 text backbone read-only with tied weights."""
    spec = PINNED_CHECKPOINTS[arm_key]
    man_p = model_dir / "checkpoint_manifest.json"
    cfg_p = model_dir / "config.json"
    ver = verify_checkpoint_file(
        arm_key,
        weights_path,
        manifest_path=man_p if man_p.is_file() else None,
        config_path=cfg_p if cfg_p.is_file() else None,
    )
    if not ver["verified"]:
        raise RuntimeError(f"Checkpoint gate BLOCKED for {arm_key}: {ver}")

    cfg_raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    tcfg_raw = dict(cfg_raw.get("text_config", cfg_raw))
    text_cfg = Qwen3_5TextConfig(**tcfg_raw)
    text_cfg.tie_word_embeddings = True

    with torch.device("meta"):
        backbone = Qwen3_5ForCausalLM(text_cfg)

    raw_sd = st_load(str(weights_path), device="cpu")
    sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        nk = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
        sd[nk] = v.clone()
    del raw_sd

    missing, unexpected = backbone.load_state_dict(sd, strict=False, assign=True)
    del sd
    allowed_missing = {"lm_head.weight"}
    if set(missing) - allowed_missing or unexpected:
        raise RuntimeError(f"State dict mismatch for {arm_key}: missing={missing[:10]}, unexpected={unexpected[:10]}")

    backbone.lm_head.weight = backbone.model.embed_tokens.weight
    backbone.tie_weights()

    for name, p in backbone.named_parameters():
        keep_fp32 = name.endswith("linear_attn.A_log") or name.endswith("linear_attn.norm.weight")
        target = torch.float32 if keep_fp32 else dtype
        if p.dtype != target and p.dtype.is_floating_point:
            p.data = p.data.to(dtype=target)

    if hasattr(backbone.model, "rotary_emb"):
        rot = backbone.model.rotary_emb
        inv_freq, attn_scale = rot.compute_default_rope_parameters(text_cfg, device="cpu")
        rot.inv_freq = nn.Buffer(inv_freq.to(device=device, dtype=torch.float32), persistent=False)
        rot.original_inv_freq = nn.Buffer(inv_freq.clone().to(device=device, dtype=torch.float32), persistent=False)
        rot.attention_scaling = attn_scale

    backbone = backbone.to(device=device)
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)
    assert backbone.lm_head.weight.data_ptr() == backbone.model.embed_tokens.weight.data_ptr(), "Untied embed/lm_head!"

    tok_src = tokenizer_dir if tokenizer_dir is not None else model_dir
    tok = AutoTokenizer.from_pretrained(str(tok_src), local_files_only=True)
    sched = build_qwen35_24l_schedule(spec.schedule_arm)
    return backbone, tok, sched


def _build_masks_and_rope(
    backbone: Qwen3_5ForCausalLM,
    inputs_embeds: torch.Tensor,
) -> tuple[dict[str, Any], Any, torch.Tensor, torch.Tensor]:
    bsz, seq_len = inputs_embeds.shape[:2]
    cache_pos = torch.arange(seq_len, device=inputs_embeds.device)
    rope_pos = cache_pos.view(1, 1, -1).expand(3, bsz, -1)
    text_pos = cache_pos.view(1, -1).expand(bsz, -1)
    full_mask = create_causal_mask(
        config=backbone.config,
        inputs_embeds=inputs_embeds,
        attention_mask=None,
        cache_position=cache_pos,
        past_key_values=None,
    )
    masks = {
        "full_attention": full_mask,
        "linear_attention": None,  # batch_size=1 unpadded sequence
    }
    pos_emb = backbone.model.rotary_emb(inputs_embeds, rope_pos)
    return masks, pos_emb, text_pos, cache_pos


def _run_layer(
    layer: nn.Module,
    h: torch.Tensor,
    pos_emb: Any,
    mask: Any,
    text_pos: torch.Tensor,
    cache_pos: torch.Tensor,
) -> torch.Tensor:
    out = layer(
        h,
        position_embeddings=pos_emb,
        attention_mask=mask,
        position_ids=text_pos,
        past_key_values=None,
        cache_position=cache_pos,
    )
    return out[0] if isinstance(out, tuple) else out


def _run_segment_checkpointed(
    backbone: Qwen3_5ForCausalLM,
    physical_order: list[int],
    layer_types: list[str],
    v_start: int,
    v_end_inclusive: int,
    h_in: torch.Tensor,
    masks: dict[str, Any],
    pos_emb: Any,
    text_pos: torch.Tensor,
    cache_pos: torch.Tensor,
    *,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Execute visits [v_start..v_end_inclusive] reusing physical layers (no cache)."""
    h = h_in
    for vi in range(v_start, v_end_inclusive + 1):
        phys = physical_order[vi]
        ltype = layer_types[phys]
        layer = backbone.model.layers[phys]
        lmask = masks[ltype]
        if use_checkpoint and torch.is_grad_enabled():
            def _fn(x: torch.Tensor, _l: nn.Module = layer, _m: Any = lmask) -> torch.Tensor:
                return _run_layer(_l, x, pos_emb, _m, text_pos, cache_pos)
            h = torch_ckpt(_fn, h, use_reentrant=False)
        else:
            h = _run_layer(layer, h, pos_emb, lmask, text_pos, cache_pos)
    return h


def extract_play_exact(
    backbone: Qwen3_5ForCausalLM,
    sched: dict[str, Any],
    input_ids: torch.Tensor,
    probe_visits: tuple[int, ...],
    ans_ids: list[int],
    w_ans: torch.Tensor,
    *,
    r_pert: int,
    pert_seed: int,
    collect_vjp: bool,
    use_checkpoint: bool = True,
    norm_eps: float = 1e-6,
    compute_full_vocab_entropy: bool = True,
) -> dict[str, np.ndarray]:
    """Single-play exact extraction: H, lens logits, terminal logits/entropy, VJP, H_pert, dy_true."""
    physical_order = sched["physical_order"]
    layer_types = list(backbone.config.layer_types)
    num_visits = len(physical_order)
    p0, p1, p2, p3 = probe_visits
    assert p0 < p1 < p2 < p3 < num_visits

    norm_mod = backbone.model.norm
    lm_head_w = backbone.lm_head.weight.detach()

    with torch.no_grad():
        embeds = backbone.model.embed_tokens(input_ids)
        masks, pos_emb, text_pos, cache_pos = _build_masks_and_rope(backbone, embeds)
        # Prefix strictly under no_grad up to probe 0 (inclusive).
        h0_ng = _run_segment_checkpointed(
            backbone, physical_order, layer_types, 0, p0, embeds, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False
        )

    # Probe boundaries: exact VJP if collect_vjp, else pure no_grad forward.
    h_bounds_full: list[torch.Tensor] = []
    lam_vecs: list[np.ndarray] = []

    if collect_vjp:
        with torch.enable_grad():
            h0 = h0_ng.detach().requires_grad_(True)
            h1 = _run_segment_checkpointed(
                backbone, physical_order, layer_types, p0 + 1, p1, h0, masks, pos_emb, text_pos, cache_pos, use_checkpoint=use_checkpoint
            )
            h2 = _run_segment_checkpointed(
                backbone, physical_order, layer_types, p1 + 1, p2, h1, masks, pos_emb, text_pos, cache_pos, use_checkpoint=use_checkpoint
            )
            h3 = _run_segment_checkpointed(
                backbone, physical_order, layer_types, p2 + 1, p3, h2, masks, pos_emb, text_pos, cache_pos, use_checkpoint=use_checkpoint
            )
            h_end = _run_segment_checkpointed(
                backbone, physical_order, layer_types, p3 + 1, num_visits - 1, h3, masks, pos_emb, text_pos, cache_pos, use_checkpoint=use_checkpoint
            )
            h_final = norm_mod(h_end[:, -1:, :])  # [1, 1, D]
            logits_3 = torch.matmul(h_final.float(), w_ans.float().T)[0, 0]  # [3] = ACTIVE, VOID, UNKNOWN
            score = logits_3[0] - logits_3[1]
            grads = torch.autograd.grad(score, [h0, h1, h2, h3], retain_graph=False, allow_unused=True)
            for g in grads:
                if g is None:
                    lam_vecs.append(np.zeros(h0.shape[-1], dtype=np.float32))
                else:
                    lam_vecs.append(g[0, -1, :].detach().float().cpu().numpy())
            h_bounds_full = [h0.detach(), h1.detach(), h2.detach(), h3.detach()]
            h_final_last = h_final[0, 0, :].detach()
            ans_logits_np = logits_3.detach().float().cpu().numpy().astype(np.float32)
            del h_end, h_final, score, logits_3, grads
    else:
        with torch.no_grad():
            h1 = _run_segment_checkpointed(
                backbone, physical_order, layer_types, p0 + 1, p1, h0_ng, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False
            )
            h2 = _run_segment_checkpointed(
                backbone, physical_order, layer_types, p1 + 1, p2, h1, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False
            )
            h3 = _run_segment_checkpointed(
                backbone, physical_order, layer_types, p2 + 1, p3, h2, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False
            )
            h_end = _run_segment_checkpointed(
                backbone, physical_order, layer_types, p3 + 1, num_visits - 1, h3, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False
            )
            h_final = norm_mod(h_end[:, -1:, :])
            logits_3 = torch.matmul(h_final.float(), w_ans.float().T)[0, 0]
            h_bounds_full = [h0_ng.detach(), h1.detach(), h2.detach(), h3.detach()]
            h_final_last = h_final[0, 0, :].detach()
            ans_logits_np = logits_3.float().cpu().numpy().astype(np.float32)
            for _ in range(4):
                lam_vecs.append(np.zeros(h0_ng.shape[-1], dtype=np.float32))
            del h_end, h_final, logits_3

    with torch.no_grad():
        # Non-invasive intermediate logit-lens at every probe (0..3) using frozen norm + answer head.
        lens_logits = []
        for hb in h_bounds_full:
            hv = norm_mod(hb[:, -1:, :])[0, 0, :].float()
            lens_logits.append(torch.matmul(hv, w_ans.float().T).cpu().numpy().astype(np.float32))
        lens_logits_np = np.stack(lens_logits, axis=0)  # [4, 3]

        # Full-vocab terminal confidence & top-1 token (single last-token matmul only!).
        top1_id = -1
        term_top1_prob = 0.0
        term_entropy = 0.0
        if compute_full_vocab_entropy:
            fv = torch.matmul(h_final_last.to(lm_head_w.dtype), lm_head_w.T).float()
            probs = torch.softmax(fv, dim=-1)
            top1_id = int(torch.argmax(probs).item())
            term_top1_prob = float(probs[top1_id].item())
            term_entropy = float((-(probs * torch.log(probs.clamp_min(1e-12))).sum()).item())
            del fv, probs

        # Exact tail-only causal perturbation starting from probe r_pert (zero prefix re-run!).
        H_np = np.stack([hb[0, -1, :].float().cpu().numpy() for hb in h_bounds_full], axis=0).astype(np.float32)
        H_pert_np = H_np.copy()
        rng = np.random.default_rng(pert_seed)
        d_raw = rng.normal(0.0, 1.0, size=H_np.shape[1]).astype(np.float32)
        scale = 0.08 * (float(np.linalg.norm(H_np[r_pert])) + 1e-6) / (float(np.linalg.norm(d_raw)) + 1e-8)
        dh_np = (d_raw * scale).astype(np.float32)
        d_t = torch.tensor(dh_np, dtype=h_bounds_full[r_pert].dtype, device=h_bounds_full[r_pert].device)
        H_pert_np[r_pert] = H_np[r_pert] + dh_np

        hp = h_bounds_full[r_pert].clone()
        hp[0, -1, :] = hp[0, -1, :] + d_t
        cur = hp
        for idx_next in range(r_pert + 1, 4):
            cur = _run_segment_checkpointed(
                backbone,
                physical_order,
                layer_types,
                probe_visits[idx_next - 1] + 1,
                probe_visits[idx_next],
                cur,
                masks,
                pos_emb,
                text_pos,
                cache_pos,
                use_checkpoint=False,
            )
            H_pert_np[idx_next] = cur[0, -1, :].float().cpu().numpy().astype(np.float32)
        h_end_p = _run_segment_checkpointed(
            backbone, physical_order, layer_types, p3 + 1, num_visits - 1, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False
        )
        hf_p = norm_mod(h_end_p[:, -1:, :])[0, 0, :].float()
        lp3 = torch.matmul(hf_p, w_ans.float().T).cpu().numpy().astype(np.float32)
        dy_true = float((lp3[0] - lp3[1]) - (ans_logits_np[0] - ans_logits_np[1]))

        del h_bounds_full, h0_ng, hp, cur, h_end_p, hf_p, embeds, masks, pos_emb, text_pos, cache_pos

    return {
        "H": H_np,
        "H_pert": H_pert_np,
        "vjp_costates": np.stack(lam_vecs, axis=0).astype(np.float32),
        "logits_ans": ans_logits_np,
        "lens_logits": lens_logits_np,
        "pert_visit": np.array([r_pert], dtype=np.int64),
        "pert_dh": dh_np,
        "dy_true": np.array([dy_true], dtype=np.float32),
        "top1_id": np.array([top1_id], dtype=np.int64),
        "term_top1_prob": np.array([term_top1_prob], dtype=np.float32),
        "term_entropy": np.array([term_entropy], dtype=np.float32),
    }


def extract_arm_split(
    arm_key: str,
    backbone: Qwen3_5ForCausalLM,
    tok: Any,
    sched: dict[str, Any],
    cohort: dict[str, Any],
    out_dir: Path,
    *,
    collect_vjp: bool,
    shard_size: int = 32,
    max_quads: int | None = None,
    device: str = "cuda",
) -> dict[str, Any]:
    """Stream one arm × split fixture cohort to tamper-evident compressed shards."""
    spec = PINNED_CHECKPOINTS[arm_key]
    probe_visits = spec.primary_probe_visits
    id_active = tok.encode(" ACTIVE", add_special_tokens=False)[0]
    id_void = tok.encode(" VOID", add_special_tokens=False)[0]
    id_unk = tok.encode(" UNKNOWN", add_special_tokens=False)[0]
    assert len(tok.encode(" ACTIVE", add_special_tokens=False)) == 1
    assert len(tok.encode(" VOID", add_special_tokens=False)) == 1
    assert len(tok.encode(" UNKNOWN", add_special_tokens=False)) == 1
    ans_ids = [id_active, id_void, id_unk]
    w_ans = backbone.lm_head.weight.detach()[ans_ids].clone()
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "ans_head.npz", w_ans=w_ans.float().cpu().numpy().astype(np.float32), ans_ids=np.array(ans_ids, dtype=np.int64))

    quads = cohort["quads"][:max_quads] if max_quads is not None else cohort["quads"]
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove any stale shards from a partial run before writing fresh deterministic output.
    for old in out_dir.glob("shard_*.npz"):
        old.unlink()

    keys = ("H", "H_pert", "vjp_costates", "logits_ans", "lens_logits", "pert_visit", "pert_dh", "dy_true", "top1_id", "term_top1_prob", "term_entropy")
    buf: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    shards_meta: list[dict[str, Any]] = []
    play_meta: list[dict[str, Any]] = []
    lat_ms: list[float] = []
    all_finite = True
    vjp_nz = 0
    shard_idx = 0
    play_order = ("orig_sat", "orig_unsat", "rewrite_sat", "rewrite_unsat")

    torch.cuda.reset_peak_memory_stats()
    t_all0 = time.perf_counter()
    total_plays = len(quads) * 4

    p_idx = 0
    for q in quads:
        r_pert = int(q["root_index"] % 3)
        for pk in play_order:
            pv = q["plays"][pk]
            enc = tok(pv["prompt"], return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"].to(device)
            t0 = time.perf_counter()
            row = extract_play_exact(
                backbone,
                sched,
                input_ids,
                probe_visits,
                ans_ids,
                w_ans,
                r_pert=r_pert,
                pert_seed=990000 + int(q["seed"]) * 10 + play_order.index(pk),
                collect_vjp=collect_vjp,
                use_checkpoint=True,
                compute_full_vocab_entropy=True,
            )
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if not (np.all(np.isfinite(row["H"])) and np.all(np.isfinite(row["logits_ans"])) and np.all(np.isfinite(row["vjp_costates"]))):
                all_finite = False
            if collect_vjp and np.any(np.abs(row["vjp_costates"]) > 0):
                vjp_nz += 1
            for k in keys:
                buf[k].append(row[k])
            play_meta.append({
                "quad_id": q["quad_id"],
                "root_index": int(q["root_index"]),
                "seed": int(q["seed"]),
                "play_key": pk,
                "regime": q["regime"],
                "gt_status": pv["gt_status"],
                "is_sat": bool(pv["is_sat"]),
                "observable_support": bool(pv["observable_support"]),
            })
            p_idx += 1
            if len(buf["H"]) >= shard_size or p_idx == total_plays:
                meta = write_streamed_shard(
                    out_dir,
                    shard_idx,
                    {k: np.stack(buf[k], axis=0) for k in keys},
                )
                shards_meta.append(meta)
                shard_idx += 1
                for k in keys:
                    buf[k].clear()
                if p_idx % 64 == 0 or p_idx == total_plays:
                    print(
                        f"[{arm_key}/{cohort['split']}] {p_idx}/{total_plays} plays "
                        f"mean={np.mean(lat_ms):.0f}ms/play peak_vram={torch.cuda.max_memory_allocated()/1048576:.1f}MiB",
                        flush=True,
                    )

    peak_vram = round(torch.cuda.max_memory_allocated() / 1048576.0, 2)
    total_wall = round(time.perf_counter() - t_all0, 2)
    manifest = {
        "schema_version": "bae02.streamed_fixture_manifest.v2",
        "extracted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm_key": arm_key,
        "schedule_arm": spec.schedule_arm,
        "lsa_word": spec.lsa_word,
        "schedule_fingerprint": sched["fingerprint"],
        "split": cohort["split"],
        "probe_mode": spec.primary_probe_mode,
        "probe_visits": list(probe_visits),
        "probe_physical_layers": list(spec.primary_probe_physical_layers),
        "collect_vjp": bool(collect_vjp),
        "answer_token_ids": {" ACTIVE": int(id_active), " VOID": int(id_void), " UNKNOWN": int(id_unk)},
        "n_quads": len(quads),
        "n_plays": total_plays,
        "all_finite": all_finite,
        "vjp_nonzero_plays": vjp_nz,
        "mean_wall_ms_per_play": round(float(np.mean(lat_ms)), 2),
        "total_wall_s": total_wall,
        "peak_vram_allocated_mib": peak_vram,
        "shards": shards_meta,
        "play_meta": play_meta,
    }
    (out_dir / "fixture_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description="BAE-02 checkpointed recurrent 3-arm fixture extractor.")
    ap.add_argument("--stock-dir", type=Path, required=True)
    ap.add_argument("--stock-weights", type=Path, required=True)
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--train-json", type=Path, default=BAE02_DIR / "receipts" / "splits" / "bae02_obs_train.json")
    ap.add_argument("--dev-json", type=Path, default=BAE02_DIR / "receipts" / "splits" / "bae02_obs_dev.json")
    ap.add_argument("--fixtures-root", type=Path, required=True)
    ap.add_argument("--lease-approved", type=str, required=True)
    ap.add_argument("--arms", nargs="+", default=["stock_qwen08b", "30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--max-train-quads", type=int, default=None)
    ap.add_argument("--max-dev-quads", type=int, default=None)
    ap.add_argument("--smoke-check", action="store_true")
    ap.add_argument("--summary-out", type=Path, default=None)
    args = ap.parse_args()

    lease = require_exclusive_gpu_lease(args.lease_approved)
    if not lease["authorized"]:
        print(json.dumps({"gate": "BLOCKED", "lease": lease}, indent=2))
        return 2

    train_cohort = json.loads(args.train_json.read_text(encoding="utf-8"))
    dev_cohort = json.loads(args.dev_json.read_text(encoding="utf-8"))
    if args.smoke_check:
        max_tr, max_dv = 1, 1
    else:
        max_tr, max_dv = args.max_train_quads, args.max_dev_quads

    arm_paths = {
        "stock_qwen08b": (args.stock_dir, args.stock_weights),
        "30m_q1_ord": (args.q1_dir, args.q1_dir / "model.safetensors"),
        "30m_q2_ord": (args.q2_dir, args.q2_dir / "model.safetensors"),
    }

    summary: dict[str, Any] = {
        "schema_version": "bae02.full_extraction_summary.v1",
        "lease_id": lease["lease_id"],
        "device": "cuda",
        "dtype": "bfloat16",
        "gradient_checkpointing_tail": True,
        "base_weight_updates": 0,
        "arms": {},
    }

    for arm_key in args.arms:
        mdir, wpath = arm_paths[arm_key]
        sha_before = sha256_file(wpath)
        print(f"=== Loading {arm_key} (sha={sha_before[:16]}) ===", flush=True)
        model, tok, sched = load_frozen_recurrent_qwen35(
            arm_key, mdir, wpath, tokenizer_dir=args.stock_dir, dtype=torch.bfloat16, device="cuda"
        )

        tr_out = args.fixtures_root / f"{arm_key}_train"
        dv_out = args.fixtures_root / f"{arm_key}_dev"
        tr_man = extract_arm_split(
            arm_key, model, tok, sched, train_cohort, tr_out,
            collect_vjp=True, max_quads=max_tr, device="cuda",
        )
        # Strict single-pass no_grad forward on dev (ZERO test-time backward pass!).
        dv_man = extract_arm_split(
            arm_key, model, tok, sched, dev_cohort, dv_out,
            collect_vjp=False, max_quads=max_dv, device="cuda",
        )

        # Quick diagnostic VJP-vs-perturbation cosine on train plays.
        tr_data = verify_and_load_fixture_dir(tr_out)
        lin_p = np.array([float(np.dot(tr_data["vjp_costates"][i, int(tr_data["pert_visit"][i, 0])], tr_data["pert_dh"][i])) for i in range(len(tr_data["H"]))], dtype=np.float64)
        dy_t = tr_data["dy_true"][:, 0].astype(np.float64)
        den = float(np.linalg.norm(dy_t) * np.linalg.norm(lin_p))
        vjp_cos = float(np.dot(dy_t, lin_p) / den) if den > 1e-12 else 0.0

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        sha_after = sha256_file(wpath)
        assert sha_after == sha_before, f"Weight mutation detected for {arm_key}!"

        summary["arms"][arm_key] = {
            "weights_sha256_before": sha_before,
            "weights_sha256_after": sha_after,
            "base_weight_updates": 0,
            "schedule_fingerprint": sched["fingerprint"],
            "train_vjp_vs_pert_cos": round(vjp_cos, 5),
            "train": {k: tr_man[k] for k in ("n_quads", "n_plays", "all_finite", "vjp_nonzero_plays", "mean_wall_ms_per_play", "total_wall_s", "peak_vram_allocated_mib", "probe_visits", "probe_physical_layers", "answer_token_ids")},
            "dev": {k: dv_man[k] for k in ("n_quads", "n_plays", "all_finite", "vjp_nonzero_plays", "mean_wall_ms_per_play", "total_wall_s", "peak_vram_allocated_mib", "probe_visits", "probe_physical_layers", "answer_token_ids")},
            "train_shard_sha256s": [s["sha256"] for s in tr_man["shards"]],
            "dev_shard_sha256s": [s["sha256"] for s in dv_man["shards"]],
        }
        print(f"=== Done {arm_key}: vjp_cos={vjp_cos:.4f} tr_ms={tr_man['mean_wall_ms_per_play']} dv_ms={dv_man['mean_wall_ms_per_play']} peak_tr={tr_man['peak_vram_allocated_mib']}MiB ===", flush=True)

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        args.summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
