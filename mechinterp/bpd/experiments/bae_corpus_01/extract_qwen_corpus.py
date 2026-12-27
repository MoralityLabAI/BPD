#!/usr/bin/env python3
"""BAE-CORPUS-01 Checkpointed Contextual Extractor for Qwen3.5-0.8B Arms (Q0/Q1/Q2).

Extracts frozen BF16 activations (zero weight updates; pre==post SHA-256) with:
  - Contextual token windows [V, W=16, D=1024] in float16 (supporting actual
    decoder-stack contextual Centipede codas, not just last-token vectors!).
  - Explicit (model_revision, pass_idx=0, visit_idx, phys_layer, token_pos) coords.
  - Adjacent visit transitions `dh_adj` and intermediate logit-lens readouts
    (explicitly flagged `has_semantic_label=False` for intermediate hidden states!).
  - Train-split ONLY VJP costates via checkpointed tail backward (`0` test-time bwd!).
  - Bounded tail perturbation response (`eps = 0.05 * ||h||` at `pert_visit_pos`).
  - Resume-safe atomic `.npz` shards + `shard_index.jsonl` + per-model calibration.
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

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from checkpoint_gate import build_qwen35_24l_schedule  # noqa: E402
from data_farm import load_split_jsonl  # noqa: E402
from recurrent_extract_3050 import _build_masks_and_rope, _run_segment_checkpointed  # noqa: E402
from refinery_guards import (  # noqa: E402
    DEFAULT_STAGING_DIR,
    LOCAL_CHECKPOINT_SPECS,
    QWEN_VISIT_CONFIGS,
    LaptopThermalGuard,
    StopSignal,
    check_lease_and_vram,
    sha256_file,
    verify_local_checkpoint,
    write_json_atomic,
    write_npz_atomic,
)

ANSWER_STRINGS = (" ACTIVE", " VOID", " UNKNOWN")
LABEL_TO_IDX = {"ACTIVE": 0, "VOID": 1, "UNKNOWN": 2}


def load_qwen_arm_readonly(arm_key: str, device: str = "cuda") -> tuple[Qwen3_5ForCausalLM, Any, dict[str, Any], dict[str, Any]]:
    spec = LOCAL_CHECKPOINT_SPECS[arm_key]
    ver = verify_local_checkpoint(arm_key)
    if not ver["verified"]:
        raise RuntimeError(f"Checkpoint verification failed for {arm_key}: {ver}")

    model_dir = Path(spec["model_dir"])
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg_raw = dict(cfg_raw.get("text_config", cfg_raw))
    text_cfg = Qwen3_5TextConfig(**tcfg_raw)
    text_cfg.tie_word_embeddings = True

    with torch.device("meta"):
        backbone = Qwen3_5ForCausalLM(text_cfg)

    raw_sd = st_load(spec["weights_path"], device="cpu")
    sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        nk = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
        sd[nk] = v.clone()
    del raw_sd

    missing, unexpected = backbone.load_state_dict(sd, strict=False, assign=True)
    del sd
    if set(missing) - {"lm_head.weight"} or unexpected:
        raise RuntimeError(f"State dict mismatch {arm_key}: missing={missing[:8]}, unexpected={unexpected[:8]}")
    backbone.lm_head.weight = backbone.model.embed_tokens.weight
    backbone.tie_weights()

    for name, p in backbone.named_parameters():
        keep_fp32 = name.endswith("linear_attn.A_log") or name.endswith("linear_attn.norm.weight")
        target = torch.float32 if keep_fp32 else torch.bfloat16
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
    assert backbone.lm_head.weight.data_ptr() == backbone.model.embed_tokens.weight.data_ptr()

    tok = AutoTokenizer.from_pretrained(spec["tokenizer_dir"], local_files_only=True)
    sched_arm = "stock_qwen08b" if arm_key == "stock_qwen08b" else ("30m_q1_ord" if "q1" in arm_key else "30m_q2_ord")
    sched_key = {"stock_qwen08b": "Q0", "30m_q1_ord": "Q1", "30m_q2_ord": "Q2"}[sched_arm]
    sched = build_qwen35_24l_schedule(sched_key)
    return backbone, tok, sched, ver


def resolve_answer_token_ids(tok: Any) -> tuple[list[int], dict[str, int]]:
    ids = []
    mapping = {}
    for s in ANSWER_STRINGS:
        enc = tok.encode(s, add_special_tokens=False)
        if not enc:
            raise RuntimeError(f"Empty encoding for {s!r}")
        ids.append(int(enc[0]))
        mapping[s] = int(enc[0])
    return ids, mapping


def extract_one_play(
    backbone: Qwen3_5ForCausalLM,
    tok: Any,
    sched: dict[str, Any],
    vcfg: dict[str, Any],
    w_ans: torch.Tensor,
    ans_ids: list[int],
    item: dict[str, Any],
    *,
    window_len: int,
    compute_vjp: bool,
    compute_pert: bool,
    pert_eps: float,
    max_seq_len: int,
    device: str,
) -> dict[str, np.ndarray]:
    physical_order = sched["physical_order"]
    layer_types = list(backbone.config.layer_types)
    visits = vcfg["visits"]
    phys_layers = vcfg["phys_layers"]
    n_v = len(visits)
    d_hid = int(backbone.config.hidden_size)
    pert_pos = int(vcfg["pert_visit_pos"])
    vjp_pos_set = set(vcfg["vjp_visit_positions"])
    norm_mod = backbone.model.norm
    num_visits_total = len(physical_order)

    enc = tok(item["prompt"], return_tensors="pt", truncation=True, max_length=max_seq_len, add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)
    seq_len = int(input_ids.shape[1])
    w_start = max(0, seq_len - window_len)
    w_actual = seq_len - w_start

    # Token positions padded left with -1 so index [..., -1, :] is ALWAYS the decision token!
    tok_pos = np.full((window_len,), -1, dtype=np.int32)
    tok_pos[window_len - w_actual:] = np.arange(w_start, seq_len, dtype=np.int32)
    valid_mask = (tok_pos >= 0).astype(np.bool_)

    h_win = np.zeros((n_v, window_len, d_hid), dtype=np.float16)
    logits_ans_v = np.zeros((n_v, len(ans_ids)), dtype=np.float32)
    vjp_last = np.zeros((n_v, d_hid), dtype=np.float32)
    h_pert_last = np.zeros((n_v, d_hid), dtype=np.float16)
    dy_pert = np.zeros((len(ans_ids),), dtype=np.float32)
    pert_vec_last = np.zeros((d_hid,), dtype=np.float32)

    embeds = backbone.model.embed_tokens(input_ids)
    masks, pos_emb, text_pos, cache_pos = _build_masks_and_rope(backbone, embeds)

    if compute_vjp:
        # Prefix up to first visit runs under no_grad; tail runs with activation checkpointing.
        v_first = visits[0]
        with torch.no_grad():
            cur = _run_segment_checkpointed(backbone, physical_order, layer_types, 0, v_first, embeds, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
        leaf_list: list[torch.Tensor] = []
        leaf_idx_map: list[int] = []
        saved_last_t: list[torch.Tensor] = []

        # Enable grad on first probe state and propagate checkpointed tail across visits.
        cur = cur.detach().requires_grad_(True)
        h_clean_leaves: list[torch.Tensor] = [cur]
        saved_last_t.append(cur[0, -1, :])
        if 0 in vjp_pos_set:
            leaf_list.append(cur)
            leaf_idx_map.append(0)

        with torch.no_grad():
            h_win[0, window_len - w_actual:, :] = cur[0, w_start:seq_len, :].float().cpu().numpy().astype(np.float16)
            la0 = torch.matmul(norm_mod(cur[:, -1:, :])[0, 0, :].float(), w_ans.float().T)
            logits_ans_v[0] = la0.cpu().numpy()

        for vi in range(1, n_v):
            prev_v = visits[vi - 1]
            pv = visits[vi]
            cur = _run_segment_checkpointed(backbone, physical_order, layer_types, prev_v + 1, pv, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=True)
            cur.retain_grad()
            h_clean_leaves.append(cur)
            saved_last_t.append(cur[0, -1, :])
            if vi in vjp_pos_set:
                leaf_list.append(cur)
                leaf_idx_map.append(vi)
            with torch.no_grad():
                h_win[vi, window_len - w_actual:, :] = cur[0, w_start:seq_len, :].float().cpu().numpy().astype(np.float16)
                lav = torch.matmul(norm_mod(cur[:, -1:, :])[0, 0, :].float(), w_ans.float().T)
                logits_ans_v[vi] = lav.cpu().numpy()

        if visits[-1] < num_visits_total - 1:
            h_end = _run_segment_checkpointed(backbone, physical_order, layer_types, visits[-1] + 1, num_visits_total - 1, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=True)
        else:
            h_end = cur

        hf = norm_mod(h_end[:, -1:, :])[0, 0, :].float()
        logits_ans_final = torch.matmul(hf, w_ans.float().T)
        margin = logits_ans_final[0] - logits_ans_final[1]  # ACTIVE - VOID margin
        grads = torch.autograd.grad(margin, leaf_list, retain_graph=False, allow_unused=True)
        for vi, g in zip(leaf_idx_map, grads):
            if g is not None:
                vjp_last[vi] = g[0, -1, :].detach().float().cpu().numpy()

        with torch.no_grad():
            full_logits = backbone.lm_head(hf.to(dtype=w_ans.dtype).unsqueeze(0))[0]
            greedy_tok_id = int(torch.argmax(full_logits).item())
            logits_final_np = logits_ans_final.detach().cpu().numpy().astype(np.float32)

        pert_src_t = h_clean_leaves[pert_pos].detach()
        del h_clean_leaves, saved_last_t, leaf_list, grads, h_end, cur, hf, margin, logits_ans_final
    else:
        with torch.no_grad():
            cur = embeds
            v_prev = 0
            pert_src_t = None
            for vi, pv in enumerate(visits):
                cur = _run_segment_checkpointed(backbone, physical_order, layer_types, v_prev, pv, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
                h_win[vi, window_len - w_actual:, :] = cur[0, w_start:seq_len, :].float().cpu().numpy().astype(np.float16)
                lav = torch.matmul(norm_mod(cur[:, -1:, :])[0, 0, :].float(), w_ans.float().T)
                logits_ans_v[vi] = lav.cpu().numpy()
                if vi == pert_pos:
                    pert_src_t = cur.detach().clone()
                v_prev = pv + 1
            if v_prev <= num_visits_total - 1:
                h_end = _run_segment_checkpointed(backbone, physical_order, layer_types, v_prev, num_visits_total - 1, cur, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
            else:
                h_end = cur
            hf = norm_mod(h_end[:, -1:, :])[0, 0, :].float()
            logits_final_np = torch.matmul(hf, w_ans.float().T).cpu().numpy().astype(np.float32)
            full_logits = backbone.lm_head(hf.to(dtype=w_ans.dtype).unsqueeze(0))[0]
            greedy_tok_id = int(torch.argmax(full_logits).item())
            del cur, h_end, hf

    # Deterministic bounded perturbation along root-seeded unit vector at pert_pos!
    if compute_pert and pert_src_t is not None:
        with torch.no_grad():
            h_orig_last = pert_src_t[0, -1, :].float()
            rng_p = np.random.default_rng(int(item["seed"]) * 1009 + 17)
            u = rng_p.standard_normal(d_hid).astype(np.float32)
            u /= (np.linalg.norm(u) + 1e-12)
            h_norm = float(torch.linalg.vector_norm(h_orig_last).item())
            delta_np = (pert_eps * h_norm) * u
            pert_vec_last = delta_np
            delta_t = torch.tensor(delta_np, dtype=pert_src_t.dtype, device=device)

            cur_p = pert_src_t.clone()
            cur_p[0, -1, :] = cur_p[0, -1, :] + delta_t
            for vi in range(pert_pos):
                h_pert_last[vi] = h_win[vi, -1, :]
            h_pert_last[pert_pos] = cur_p[0, -1, :].float().cpu().numpy().astype(np.float16)
            v_prev = visits[pert_pos] + 1
            for vi in range(pert_pos + 1, n_v):
                pv = visits[vi]
                cur_p = _run_segment_checkpointed(backbone, physical_order, layer_types, v_prev, pv, cur_p, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
                h_pert_last[vi] = cur_p[0, -1, :].float().cpu().numpy().astype(np.float16)
                v_prev = pv + 1
            if v_prev <= num_visits_total - 1:
                h_end_p = _run_segment_checkpointed(backbone, physical_order, layer_types, v_prev, num_visits_total - 1, cur_p, masks, pos_emb, text_pos, cache_pos, use_checkpoint=False)
            else:
                h_end_p = cur_p
            hf_p = norm_mod(h_end_p[:, -1:, :])[0, 0, :].float()
            logits_p = torch.matmul(hf_p, w_ans.float().T).cpu().numpy().astype(np.float32)
            dy_pert = logits_p - logits_final_np
            del cur_p, h_end_p, hf_p, pert_src_t

    # Exact adjacent diffs computed directly from saved windows (last-token view).
    adj_pairs = vcfg["adjacent_pairs"]
    v_to_i = {v: i for i, v in enumerate(visits)}
    dh_adj = np.zeros((len(adj_pairs), d_hid), dtype=np.float16)
    for ai, (va, vb) in enumerate(adj_pairs):
        dh_adj[ai] = (h_win[v_to_i[vb], -1, :].astype(np.float32) - h_win[v_to_i[va], -1, :].astype(np.float32)).astype(np.float16)

    del embeds, masks, pos_emb
    return {
        "h_win": h_win,
        "tok_pos": tok_pos,
        "valid_mask": valid_mask,
        "logits_ans_by_visit": logits_ans_v,
        "logits_ans_final": logits_final_np,
        "greedy_tok_id": np.int32(greedy_tok_id),
        "vjp_last": vjp_last,
        "h_pert_last": h_pert_last,
        "pert_vec_last": pert_vec_last,
        "dy_pert": dy_pert,
        "dh_adj": dh_adj,
        "seq_len": np.int32(seq_len),
        "label_idx": np.int32(LABEL_TO_IDX[item["label"]]),
        "phys_layers": np.asarray(phys_layers, dtype=np.int32),
        "visit_indices": np.asarray(visits, dtype=np.int32),
        "pass_indices": np.zeros((n_v,), dtype=np.int32),
    }


def compute_and_save_calibration(arm_key: str, shard_dir: Path, cal_out: Path) -> dict[str, Any]:
    """Compute strictly per-model calibration statistics from train+cal ONLY (never dev!)."""
    stats: dict[str, Any] = {"arm_key": arm_key, "splits_used": ["train", "cal"], "calibration_only_no_dev": True}
    per_v_sum = None
    per_v_sq = None
    n_tok = 0
    for sname in ("train", "cal"):
        sdir = shard_dir / sname
        if not sdir.is_dir():
            continue
        for npz_p in sorted(sdir.glob("shard_*.npz")):
            d = np.load(npz_p, allow_pickle=False)
            h_last = d["h_win"][:, :, -1, :].astype(np.float64)  # [B, V, D]
            if per_v_sum is None:
                V, D = h_last.shape[1], h_last.shape[2]
                per_v_sum = np.zeros((V, D), dtype=np.float64)
                per_v_sq = np.zeros((V, D), dtype=np.float64)
            per_v_sum += h_last.sum(axis=0)
            per_v_sq += (h_last ** 2).sum(axis=0)
            n_tok += h_last.shape[0]
    if per_v_sum is None or n_tok == 0:
        return stats
    mu = per_v_sum / n_tok
    var = np.maximum(0.0, per_v_sq / n_tok - mu ** 2)
    rms = np.sqrt(np.mean(per_v_sq / n_tok, axis=1))
    std_rms = np.sqrt(np.mean(var, axis=1))
    cal_out.mkdir(parents=True, exist_ok=True)
    write_npz_atomic(cal_out / "per_visit_stats.npz", {"mu": mu.astype(np.float32), "var": var.astype(np.float32), "rms": rms.astype(np.float32), "std_rms": std_rms.astype(np.float32)})
    stats.update({
        "n_plays": n_tok,
        "visit_rms": [round(float(x), 5) for x in rms],
        "visit_centered_std_rms": [round(float(x), 5) for x in std_rms],
        "stats_npz_sha256": sha256_file(cal_out / "per_visit_stats.npz"),
    })
    write_json_atomic(cal_out / "calibration_summary.json", stats)
    return stats


def run_extraction(args: argparse.Namespace) -> dict[str, Any]:
    lease_info = check_lease_and_vram(args.lease_id, require_idle=True)
    arm_key = args.arm
    spec = LOCAL_CHECKPOINT_SPECS[arm_key]
    vcfg = QWEN_VISIT_CONFIGS[arm_key]
    staging = Path(args.staging_dir)
    out_root = staging / "shards" / arm_key
    guard = LaptopThermalGuard(
        staging / "logs" / f"thermal_extract_{arm_key}.jsonl",
        sample_every=1,
        base_pace_s=args.pace_s,
    )

    backbone, tok, sched, ver_before = load_qwen_arm_readonly(arm_key, device="cuda")
    ans_ids, ans_map = resolve_answer_token_ids(tok)
    w_ans = backbone.lm_head.weight[ans_ids].detach().clone()

    torch.cuda.reset_peak_memory_stats()
    summary: dict[str, Any] = {
        "schema_version": "bae_corpus_01.qwen_extraction_summary.v1",
        "arm_key": arm_key,
        "model_revision": spec["model_revision"],
        "lsa_word": spec["lsa_word"],
        "clock_kind": spec["clock_kind"],
        "has_diffusion_clock": False,
        "confound_tag": spec["confound_tag"],
        "lease": lease_info,
        "checkpoint_pre": ver_before,
        "answer_token_ids": ans_map,
        "window_len": args.window_len,
        "visit_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vcfg.items()},
        "pert_eps": args.pert_eps,
        "intermediate_semantic_label_assumed": False,
        "base_weight_updates": 0,
        "splits": {},
        "stopped_early": False,
    }

    t_global = time.perf_counter()
    try:
        for split_name in args.splits:
            if guard.past_soft_stop() and split_name != args.splits[0]:
                summary["stopped_early"] = True
                summary["stop_reason"] = f"soft_stop_before_split_{split_name}"
                break
            data_path = staging / "data_farm" / f"{split_name}.jsonl"
            items = load_split_jsonl(data_path)
            if args.max_plays is not None:
                items = items[: args.max_plays]
            sdir = out_root / split_name
            sdir.mkdir(parents=True, exist_ok=True)
            idx_path = sdir / "shard_index.jsonl"
            done_shards: dict[int, str] = {}
            if idx_path.is_file():
                for line in idx_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    sp = sdir / row["file"]
                    if sp.is_file() and sha256_file(sp) == row["sha256"]:
                        done_shards[int(row["shard_idx"])] = row["sha256"]

            shard_sz = args.shard_size
            n_shards = (len(items) + shard_sz - 1) // shard_sz
            compute_vjp = (split_name == "train")  # Zero test-time backward pass on cal/dev!
            split_t0 = time.perf_counter()
            n_new_plays = 0
            n_vjp_nz = 0
            n_finite_ok = 0
            n_correct_3c = 0
            n_total_checked = 0
            vjp_cos_list: list[float] = []

            for si in range(n_shards):
                if si in done_shards:
                    continue
                batch = items[si * shard_sz : (si + 1) * shard_sz]
                recs = []
                meta_rows = []
                for it in batch:
                    guard.check(f"{arm_key}/{split_name}/s{si:03d}/{it['play_id']}", force=True)
                    out = extract_one_play(
                        backbone, tok, sched, vcfg, w_ans, ans_ids, it,
                        window_len=args.window_len,
                        compute_vjp=compute_vjp,
                        compute_pert=True,
                        pert_eps=args.pert_eps,
                        max_seq_len=args.max_seq_len,
                        device="cuda",
                    )
                    recs.append(out)
                    meta_rows.append({
                        "root_id": it["root_id"],
                        "play_id": it["play_id"],
                        "seed": it["seed"],
                        "family": it["family"],
                        "subtask": it["subtask"],
                        "slot": it["slot"],
                        "is_rewrite": it["is_rewrite"],
                        "label": it["label"],
                        "item_sha256": it["item_sha256"],
                        "norm_prompt_sha256": it["norm_prompt_sha256"],
                        "seq_len": int(out["seq_len"]),
                        "greedy_tok_id": int(out["greedy_tok_id"]),
                        "model_revision": spec["model_revision"],
                        "intermediate_has_semantic_label": False,
                    })
                    n_new_plays += 1
                    all_fin = bool(
                        np.all(np.isfinite(out["h_win"]))
                        and np.all(np.isfinite(out["logits_ans_final"]))
                        and np.all(np.isfinite(out["vjp_last"]))
                        and np.all(np.isfinite(out["dy_pert"]))
                    )
                    n_finite_ok += int(all_fin)
                    if compute_vjp and np.linalg.norm(out["vjp_last"]) > 0:
                        n_vjp_nz += 1
                        pv = out["pert_vec_last"]
                        g_m = out["vjp_last"][vcfg["pert_visit_pos"]]
                        lin_dm = float(np.dot(g_m, pv))
                        true_dm = float(out["dy_pert"][0] - out["dy_pert"][1])
                        vjp_cos_list.append(1.0 if (abs(lin_dm) > 1e-9 and abs(true_dm) > 1e-9 and lin_dm * true_dm > 0) else 0.0)
                    pred_idx = int(np.argmax(out["logits_ans_final"]))
                    if pred_idx == int(out["label_idx"]):
                        n_correct_3c += 1
                    n_total_checked += 1

                packed = {
                    k: np.stack([r[k] for r in recs], axis=0)
                    for k in ("h_win", "tok_pos", "valid_mask", "logits_ans_by_visit", "logits_ans_final", "greedy_tok_id", "vjp_last", "h_pert_last", "pert_vec_last", "dy_pert", "dh_adj", "seq_len", "label_idx")
                }
                packed["phys_layers"] = recs[0]["phys_layers"]
                packed["visit_indices"] = recs[0]["visit_indices"]
                packed["pass_indices"] = recs[0]["pass_indices"]

                fname = f"shard_{si:04d}.npz"
                fpath = sdir / fname
                fsha = write_npz_atomic(fpath, packed, compressed=False)
                mname = f"shard_{si:04d}.meta.json"
                msha = write_json_atomic(sdir / mname, {"rows": meta_rows, "shard_npz_sha256": fsha, "arm_key": arm_key, "split": split_name, "shard_idx": si, "compute_vjp": compute_vjp})
                with idx_path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps({
                        "shard_idx": si,
                        "file": fname,
                        "sha256": fsha,
                        "meta_file": mname,
                        "meta_sha256": msha,
                        "n_plays": len(batch),
                        "bytes": fpath.stat().st_size,
                        "compute_vjp": compute_vjp,
                    }, sort_keys=True) + "\n")
                done_shards[si] = fsha
                gc.collect()

            split_s = time.perf_counter() - split_t0
            summary["splits"][split_name] = {
                "n_items_target": len(items),
                "n_shards_total": n_shards,
                "n_shards_verified": len(done_shards),
                "n_new_plays_this_run": n_new_plays,
                "n_finite_ok_this_run": n_finite_ok,
                "n_vjp_nonzero_this_run": n_vjp_nz,
                "compute_vjp": compute_vjp,
                "new_plays_3c_acc": round(n_correct_3c / max(1, n_total_checked), 4) if n_total_checked else None,
                "new_plays_vjp_sign_agree": round(float(np.mean(vjp_cos_list)), 4) if vjp_cos_list else None,
                "wall_s_this_run": round(split_s, 2),
                "ms_per_new_play": round(1000.0 * split_s / max(1, n_new_plays), 2) if n_new_plays else None,
            }
    except StopSignal as exc:
        summary["stopped_early"] = True
        summary["stop_reason"] = str(exc)
    finally:
        peak_alloc_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        peak_res_mib = float(torch.cuda.max_memory_reserved() / (1024 ** 2))
        del backbone, w_ans
        gc.collect()
        torch.cuda.empty_cache()

    ver_after = verify_local_checkpoint(arm_key)
    summary["checkpoint_post"] = ver_after
    summary["weights_unchanged"] = (ver_before["sha256"] == ver_after["sha256"])
    summary["peak_vram_allocated_mib"] = round(peak_alloc_mib, 2)
    summary["peak_vram_reserved_mib"] = round(peak_res_mib, 2)
    summary["total_wall_s"] = round(time.perf_counter() - t_global, 2)
    summary["thermal_guard"] = guard.summary()
    summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()

    if not args.smoke_tag:
        cal_stats = compute_and_save_calibration(arm_key, out_root, staging / "calibration" / arm_key)
        summary["calibration"] = cal_stats

    rec_name = f"extract_{arm_key}_{args.smoke_tag}.json" if args.smoke_tag else f"extract_{arm_key}.json"
    write_json_atomic(staging / "receipts" / rec_name, summary)
    print(json.dumps({
        "arm": arm_key,
        "peak_alloc_mib": summary["peak_vram_allocated_mib"],
        "peak_res_mib": summary["peak_vram_reserved_mib"],
        "max_temp_c": summary["thermal_guard"]["max_temp_c"],
        "weights_unchanged": summary["weights_unchanged"],
        "stopped_early": summary["stopped_early"],
        "splits": summary["splits"],
    }, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=tuple(LOCAL_CHECKPOINT_SPECS.keys()), required=True)
    ap.add_argument("--lease-id", required=True)
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR))
    ap.add_argument("--splits", nargs="+", default=["train", "cal", "dev"])
    ap.add_argument("--window-len", type=int, default=16)
    ap.add_argument("--shard-size", type=int, default=16)
    ap.add_argument("--max-plays", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--pert-eps", type=float, default=0.05)
    ap.add_argument("--pace-s", type=float, default=0.0)
    ap.add_argument("--smoke-tag", default="")
    args = ap.parse_args()
    assert args.arm != "basil_1b", "Use extract_basil_corpus.py for basil_1b"
    run_extraction(args)


if __name__ == "__main__":
    main()
