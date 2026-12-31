#!/usr/bin/env python3
"""CPU-only exact contextual quad extractor for stock Qwen0.8B, 30M Q1/Q2, and Basil-1B.

Zero GPU/NPU usage (`CUDA_VISIBLE_DEVICES=""`), zero weight updates (`pre == post` SHA-256).
Computes:
  - Exact `bs=1` bit-identical contextual token windows `h_win [N, V, W=16, D]` (fp16)
  - Per-visit logit-lens answers `logits_ans_v [N, V, 3]` and exact terminal logits `[N, 3]`
  - Exact PyTorch VJP costates `vjp_last [N, V, D]` (fp16) of `logit(" ACTIVE") - logit(" VOID")`
  - Genuine causal tail perturbations (`full`, `rank4_proj`, `rank4_orth`, `rank8_proj`, `rank8_orth`)
    for independent causal reconstruction fidelity auditing!
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.masking_utils import create_causal_mask, create_recurrent_attention_mask

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from holonomy_core import estimate_subspace_frame
from quad_audit import SealedReserveFirewall, sha256_file, verify_bae_corpus_item

CACHE_ROOT = Path(os.environ.get("BPD_HOLONOMY_CACHE_ROOT", "cache/bpd_holonomy_recon_02"))
STAGING_DIR = CACHE_ROOT / "staging"
BANKS_DIR = CACHE_ROOT / "banks"
BASIL_UPSTREAM_SRC = Path(os.environ.get("BPD_BASIL_UPSTREAM_SRC", "cache/basil-upstream/src"))
MODEL_30M_Q1_DIR = Path(os.environ.get("BPD_30M_Q1_DIR", str(CACHE_ROOT / "models" / "30m_q1_ord")))
MODEL_30M_Q2_DIR = Path(os.environ.get("BPD_30M_Q2_DIR", str(CACHE_ROOT / "models" / "30m_q2_ord")))
MODEL_BASIL_DIR = Path(os.environ.get("BPD_BASIL_1B_DIR", str(CACHE_ROOT / "models" / "basil-1b")))

CHECKPOINT_SPECS: dict[str, dict[str, Any]] = {
    "stock_qwen08b": {
        "model_dir": CACHE_ROOT / "stock_qwen08b",
        "weights_path": CACHE_ROOT / "stock_qwen08b" / "model.safetensors-00001-of-00001.safetensors",
        "tokenizer_dir": CACHE_ROOT / "stock_qwen08b",
        "expected_bytes": 1746942600,
        "expected_sha256": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
        "schedule": "Q0",
        "visits": (11, 12, 13, 14, 15, 22, 23),
        "pert_visit_idx": 1,  # visit 12
        "revision": "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17",
        "lsa_word": "P4 A4 B4 M4 C8",
    },
    "30m_q1_ord": {
        "model_dir": MODEL_30M_Q1_DIR,
        "weights_path": MODEL_30M_Q1_DIR / "model.safetensors",
        "tokenizer_dir": CACHE_ROOT / "stock_qwen08b",
        "expected_bytes": 1504827520,
        "expected_sha256": "00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d",
        "schedule": "Q1",
        "visits": (18, 19, 27, 31, 34, 35, 36, 43),
        "pert_visit_idx": 1,  # visit 19 (rem=24)
        "revision": "gimme:QWEN-GIMME-02/30M/Q1_ord_step610",
        "lsa_word": "P4 A4^4 B4^2 M4^2 C8",
    },
    "30m_q2_ord": {
        "model_dir": MODEL_30M_Q2_DIR,
        "weights_path": MODEL_30M_Q2_DIR / "model.safetensors",
        "tokenizer_dir": CACHE_ROOT / "stock_qwen08b",
        "expected_bytes": 1504827520,
        "expected_sha256": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
        "schedule": "Q2",
        "visits": (11, 15, 18, 19, 27, 31, 35, 43),
        "pert_visit_idx": 3,  # visit 19 (rem=24, matched to Q1)
        "revision": "gimme:QWEN-GIMME-02/30M/Q2_ord_step610",
        "lsa_word": "P4 ((A4)^2 B4 M4)^2 C8",
    },
    "basil_1b": {
        "model_dir": MODEL_BASIL_DIR,
        "weights_path": MODEL_BASIL_DIR / "model.safetensors",
        "tokenizer_dir": MODEL_BASIL_DIR / "tokenizer",
        "expected_bytes": 2000519952,
        "expected_sha256": "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92",
        "diffusion_steps_t": (0.20, 0.50, 0.80),
        "revision": "hf:Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
        "lsa_word": "P2 R5^4 C7",
    },
}

LABEL_TO_IDX = {"ACTIVE": 0, "VOID": 1, "UNKNOWN": 2}
SLOT_ORDER = ("orig_sat", "orig_unsat", "rewrite_sat", "rewrite_unsat")


def build_qwen_physical_order(schedule_key: str) -> list[int]:
    """Exact BAE-02/BAE-CORPUS-01 physical layer execution schedule."""
    p4 = [0, 1, 2, 3]
    a4 = [4, 5, 6, 7]
    b4 = [8, 9, 10, 11]
    m4 = [12, 13, 14, 15]
    c8 = [16, 17, 18, 19, 20, 21, 22, 23]
    if schedule_key == "Q0":
        return p4 + a4 + b4 + m4 + c8
    if schedule_key == "Q1":
        return p4 + a4 * 4 + b4 * 2 + m4 * 2 + c8
    if schedule_key == "Q2":
        return p4 + (a4 * 2 + b4 + m4) * 2 + c8
    raise ValueError(schedule_key)


def verify_checkpoint(arm_key: str) -> dict[str, Any]:
    spec = CHECKPOINT_SPECS[arm_key]
    wp = Path(spec["weights_path"])
    sz = wp.stat().st_size
    sha = sha256_file(wp)
    if sz != spec["expected_bytes"] or sha != spec["expected_sha256"]:
        raise RuntimeError(f"Checkpoint SHA-256 mismatch for {arm_key}: got {sha} ({sz}B)")
    return {"arm_key": arm_key, "bytes": sz, "sha256": sha, "revision": spec["revision"]}


def load_stratified_quad_items(
    split: str,
    max_quads: int | None,
    fw: SealedReserveFirewall,
) -> list[dict[str, Any]]:
    """Load complete quads (4 plays per root, deterministic stratified order by subtask)."""
    p = fw.check_path(STAGING_DIR / f"{split}.jsonl", role=f"extract_{split}", compute_sha=True)
    items = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for it in items:
        assert verify_bae_corpus_item(it) == it["label"]
        if it["family"] == "off_target_decoy_v1":
            continue
        by_root[it["root_id"]][it["slot"]] = it

    # Group roots by subtask for balanced stratification
    by_subtask: dict[str, list[str]] = defaultdict(list)
    for rid, slots in sorted(by_root.items()):
        assert set(slots.keys()) == set(SLOT_ORDER)
        st = f"{slots['orig_sat']['family']}/{slots['orig_sat']['subtask']}"
        by_subtask[st].append(rid)

    subtasks = sorted(by_subtask.keys())
    if max_quads is None or max_quads >= len(by_root):
        selected_roots = sorted(by_root.keys())
    else:
        per_st = max(1, max_quads // len(subtasks))
        selected_roots = []
        for st in subtasks:
            selected_roots.extend(by_subtask[st][:per_st])
        # Fill any remainder deterministically
        if len(selected_roots) < max_quads:
            rem = [r for r in sorted(by_root.keys()) if r not in set(selected_roots)]
            selected_roots.extend(rem[: max_quads - len(selected_roots)])
        selected_roots = sorted(selected_roots[:max_quads])

    out: list[dict[str, Any]] = []
    for rid in selected_roots:
        for sl in SLOT_ORDER:
            out.append(by_root[rid][sl])
    return out


def load_qwen_cpu(arm_key: str) -> tuple[Qwen3_5ForCausalLM, Any, list[int]]:
    spec = CHECKPOINT_SPECS[arm_key]
    cfg_raw = json.loads((Path(spec["model_dir"]) / "config.json").read_text(encoding="utf-8"))
    tcfg = Qwen3_5TextConfig(**dict(cfg_raw.get("text_config", cfg_raw)))
    tcfg.tie_word_embeddings = True
    with torch.device("meta"):
        bb = Qwen3_5ForCausalLM(tcfg)
    raw_sd = st_load(str(spec["weights_path"]), device="cpu")
    sd = {}
    for k, v in raw_sd.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        nk = "model." + k[len("model.language_model.") :] if k.startswith("model.language_model.") else k
        sd[nk] = v.clone()
    del raw_sd
    missing, unexpected = bb.load_state_dict(sd, strict=False, assign=True)
    del sd
    if set(missing) - {"lm_head.weight"} or unexpected:
        raise RuntimeError(f"State dict mismatch {arm_key}: missing={missing[:5]}, unexpected={unexpected[:5]}")
    bb.lm_head.weight = bb.model.embed_tokens.weight
    bb.tie_weights()
    for name, p in bb.named_parameters():
        keep_fp32 = name.endswith("linear_attn.A_log") or name.endswith("linear_attn.norm.weight")
        target = torch.float32 if keep_fp32 else torch.bfloat16
        if p.dtype != target and p.dtype.is_floating_point:
            p.data = p.data.to(dtype=target)
        p.requires_grad_(False)
    rot = bb.model.rotary_emb
    inv_freq, attn_scale = rot.compute_default_rope_parameters(tcfg, device="cpu")
    rot.inv_freq = nn.Buffer(inv_freq.to(dtype=torch.float32), persistent=False)
    rot.original_inv_freq = nn.Buffer(inv_freq.clone().to(dtype=torch.float32), persistent=False)
    rot.attention_scaling = attn_scale
    bb.eval()
    tok = AutoTokenizer.from_pretrained(str(spec["tokenizer_dir"]), local_files_only=True)
    phys = build_qwen_physical_order(spec["schedule"])
    return bb, tok, phys


def _qwen_masks(bb: Qwen3_5ForCausalLM, emb: torch.Tensor) -> tuple[dict[str, Any], Any, torch.Tensor]:
    seq = emb.shape[1]
    pos = torch.arange(seq).view(1, 1, -1).expand(4, emb.shape[0], -1)
    tpos, rpos = pos[0], pos[1:]
    mk = {"config": bb.config, "inputs_embeds": emb, "attention_mask": None, "cache": None, "position_ids": tpos}
    masks = {
        "full_attention": create_causal_mask(**mk),
        "linear_attention": create_recurrent_attention_mask(**mk),
    }
    pe = bb.model.rotary_emb(emb, rpos)
    return masks, pe, tpos


def _qwen_tail_margin(
    bb: Qwen3_5ForCausalLM,
    phys: list[int],
    ltypes: list[str],
    h_start: torch.Tensor,
    start_visit_next: int,
    masks: dict[str, Any],
    pe: Any,
    tpos: torch.Tensor,
    w_ans: torch.Tensor,
) -> float:
    with torch.no_grad():
        cur = h_start
        for v in range(start_visit_next, len(phys)):
            pl = phys[v]
            cur = bb.model.layers[pl](cur, position_embeddings=pe, attention_mask=masks[ltypes[pl]], position_ids=tpos)
        hf = bb.model.norm(cur[:, -1:, :])[0, 0, :].float()
        lg = torch.matmul(hf, w_ans.T)
        return float((lg[0] - lg[1]).item())


def extract_qwen_arm(
    arm_key: str,
    split: str,
    *,
    max_quads: int | None,
    vjp_quads: int | None,
    pert_quads: int,
    quad_start: int = 0,
    quad_end: int | None = None,
    window_len: int = 16,
    num_threads: int = 5,
) -> Path:
    torch.set_num_threads(num_threads)
    fw = SealedReserveFirewall()
    pre = verify_checkpoint(arm_key)
    spec = CHECKPOINT_SPECS[arm_key]
    visits: tuple[int, ...] = spec["visits"]
    pert_vpos: int = int(spec["pert_visit_idx"])
    n_v = len(visits)

    all_items = load_stratified_quad_items(split, max_quads, fw)
    total_quads = len(all_items) // 4
    q0 = max(0, int(quad_start))
    q1 = total_quads if quad_end is None else min(total_quads, int(quad_end))
    is_shard = not (q0 == 0 and q1 == total_quads)
    tag = f"q{max_quads or 'all'}" + (f"_s{q0}_{q1}" if is_shard else "")

    out_dir = BANKS_DIR / arm_key
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"{arm_key}_{split}_{tag}.npz"
    out_meta = out_dir / f"{arm_key}_{split}_{tag}.meta.json"
    if out_npz.is_file() and out_meta.is_file():
        print(f"[SKIP] Already extracted {out_npz.name}", flush=True)
        return out_npz

    # Determine global vjp_roots and pert_roots across the full split BEFORE sharding
    all_roots_ordered = sorted({it["root_id"] for it in all_items})
    vjp_limit_roots = set(all_roots_ordered[: (vjp_quads if vjp_quads is not None else total_quads)])
    by_st_roots: dict[str, list[str]] = defaultdict(list)
    for it in all_items:
        if it["slot"] == "orig_sat":
            by_st_roots[f"{it['family']}/{it['subtask']}"].append(it["root_id"])
    pert_roots: set[str] = set()
    if pert_quads > 0:
        sts = sorted(by_st_roots.keys())
        per_st = max(1, pert_quads // len(sts))
        for st in sts:
            pert_roots.update(by_st_roots[st][:per_st])

    items = all_items[q0 * 4 : q1 * 4]
    n_items = len(items)
    n_quads = n_items // 4

    bb, tok, phys = load_qwen_cpu(arm_key)
    ltypes = list(bb.config.layer_types)
    d_hid = int(bb.config.hidden_size)
    ans_ids = [tok.encode(s, add_special_tokens=False)[0] for s in (" ACTIVE", " VOID", " UNKNOWN")]
    w_ans = bb.lm_head.weight[ans_ids].detach().float()

    h_win = np.zeros((n_items, n_v, window_len, d_hid), dtype=np.float16)
    logits_v = np.zeros((n_items, n_v, 3), dtype=np.float32)
    logits_final = np.zeros((n_items, 3), dtype=np.float32)
    vjp_last = np.zeros((n_items, n_v, d_hid), dtype=np.float16)
    has_vjp = np.zeros((n_items,), dtype=np.bool_)
    seq_lens = np.zeros((n_items,), dtype=np.int32)

    # Genuine counterfactual causal reconstruction fidelity on orig_sat -> orig_unsat at pert_vpos
    pert_has = np.zeros((n_items,), dtype=np.bool_)
    pert_dm_full = np.zeros((n_items,), dtype=np.float32)
    pert_dm_r4_proj = np.zeros((n_items,), dtype=np.float32)
    pert_dm_r4_orth = np.zeros((n_items,), dtype=np.float32)
    pert_dm_r8_proj = np.zeros((n_items,), dtype=np.float32)
    pert_dm_r8_orth = np.zeros((n_items,), dtype=np.float32)
    pert_cf_r4_energy_frac = np.zeros((n_items,), dtype=np.float32)
    pert_cf_r8_energy_frac = np.zeros((n_items,), dtype=np.float32)
    pert_dm_vjp_check = np.zeros((n_items,), dtype=np.float32)
    pert_vjp_pred_check = np.zeros((n_items,), dtype=np.float32)
    pert_vjp_pred_cf_full = np.zeros((n_items,), dtype=np.float32)
    pert_vjp_pred_cf_r4 = np.zeros((n_items,), dtype=np.float32)
    pert_vjp_pred_cf_r8 = np.zeros((n_items,), dtype=np.float32)

    # Cached orig_sat hidden state for counterfactual patching right after orig_unsat finishes
    pending_sat: dict[str, tuple[int, torch.Tensor, dict[str, Any], Any, torch.Tensor]] = {}

    t0 = time.perf_counter()
    for idx, it in enumerate(items):
        ids = tok(it["prompt"], truncation=True, max_length=256, add_special_tokens=True, return_tensors="pt")["input_ids"]
        seq = int(ids.shape[1])
        seq_lens[idx] = seq
        w_start = max(0, seq - window_len)
        w_act = seq - w_start
        do_vjp = it["root_id"] in vjp_limit_roots
        do_pert_sat = (it["root_id"] in pert_roots) and (it["slot"] == "orig_sat")
        do_pert_unsat = (it["root_id"] in pert_roots) and (it["slot"] == "orig_unsat")

        with torch.no_grad():
            emb = bb.model.embed_tokens(ids)
            masks, pe, tpos = _qwen_masks(bb, emb)

        pert_src: torch.Tensor | None = None
        if do_vjp:
            with torch.no_grad():
                cur = emb
                for v in range(0, visits[0] + 1):
                    pl = phys[v]
                    cur = bb.model.layers[pl](cur, position_embeddings=pe, attention_mask=masks[ltypes[pl]], position_ids=tpos)
            cur = cur.detach().requires_grad_(True)
            leaves = [cur]
            with torch.no_grad():
                h_win[idx, 0, window_len - w_act :, :] = cur[0, w_start:seq, :].float().numpy().astype(np.float16)
                logits_v[idx, 0] = torch.matmul(bb.model.norm(cur[:, -1:, :])[0, 0, :].float(), w_ans.T).numpy()
            if pert_vpos == 0 and do_pert_sat:
                pert_src = cur.detach().clone()

            for vi in range(1, n_v):
                for v in range(visits[vi - 1] + 1, visits[vi] + 1):
                    pl = phys[v]
                    cur = bb.model.layers[pl](cur, position_embeddings=pe, attention_mask=masks[ltypes[pl]], position_ids=tpos)
                cur.retain_grad()
                leaves.append(cur)
                with torch.no_grad():
                    h_win[idx, vi, window_len - w_act :, :] = cur[0, w_start:seq, :].float().numpy().astype(np.float16)
                    logits_v[idx, vi] = torch.matmul(bb.model.norm(cur[:, -1:, :])[0, 0, :].float(), w_ans.T).numpy()
                if vi == pert_vpos and do_pert_sat:
                    pert_src = cur.detach().clone()

            if visits[-1] < len(phys) - 1:
                for v in range(visits[-1] + 1, len(phys)):
                    pl = phys[v]
                    cur = bb.model.layers[pl](cur, position_embeddings=pe, attention_mask=masks[ltypes[pl]], position_ids=tpos)
            hf = bb.model.norm(cur[:, -1:, :])[0, 0, :].float()
            lg_fin = torch.matmul(hf, w_ans.T)
            margin = lg_fin[0] - lg_fin[1]
            grads = torch.autograd.grad(margin, leaves, retain_graph=False)
            for vi, g in enumerate(grads):
                vjp_last[idx, vi] = g[0, -1, :].detach().float().numpy().astype(np.float16)
            logits_final[idx] = lg_fin.detach().numpy().astype(np.float32)
            has_vjp[idx] = True
            del leaves, grads, cur, hf, lg_fin, margin
        else:
            with torch.no_grad():
                cur = emb
                v_prev = 0
                for vi, pv in enumerate(visits):
                    for v in range(v_prev, pv + 1):
                        pl = phys[v]
                        cur = bb.model.layers[pl](cur, position_embeddings=pe, attention_mask=masks[ltypes[pl]], position_ids=tpos)
                    h_win[idx, vi, window_len - w_act :, :] = cur[0, w_start:seq, :].float().numpy().astype(np.float16)
                    logits_v[idx, vi] = torch.matmul(bb.model.norm(cur[:, -1:, :])[0, 0, :].float(), w_ans.T).numpy()
                    if vi == pert_vpos and do_pert_sat:
                        pert_src = cur.detach().clone()
                    v_prev = pv + 1
                for v in range(v_prev, len(phys)):
                    pl = phys[v]
                    cur = bb.model.layers[pl](cur, position_embeddings=pe, attention_mask=masks[ltypes[pl]], position_ids=tpos)
                hf = bb.model.norm(cur[:, -1:, :])[0, 0, :].float()
                logits_final[idx] = torch.matmul(hf, w_ans.T).numpy().astype(np.float32)
                del cur, hf

        if do_pert_sat and pert_src is not None:
            pending_sat[it["root_id"]] = (idx, pert_src, masks, pe, tpos)

        # Genuine counterfactual activation-patching reconstruction fidelity (Task 2):
        # Inject d_cf = h_last(orig_unsat) - h_last(orig_sat) decomposed into rank-4/8 frame vs orthogonal complement.
        if do_pert_unsat and it["root_id"] in pending_sat:
            sat_idx, sat_src, sat_masks, sat_pe, sat_tpos = pending_sat.pop(it["root_id"])
            h_mat = h_win[sat_idx, pert_vpos].astype(np.float64)
            u4 = estimate_subspace_frame(h_mat, 4, center=True, compute_split_half=False).frame
            u8 = estimate_subspace_frame(h_mat, 8, center=True, compute_split_half=False).frame
            h_sat = sat_src[0, -1, :].float().numpy().astype(np.float64)
            h_unsat = h_win[idx, pert_vpos, -1, :].astype(np.float64)
            d_cf = h_unsat - h_sat
            d_cf_norm2 = max(float(np.dot(d_cf, d_cf)), 1e-12)
            d_r4_p = u4 @ (u4.T @ d_cf)
            d_r4_o = d_cf - d_r4_p
            d_r8_p = u8 @ (u8.T @ d_cf)
            d_r8_o = d_cf - d_r8_p

            base_m = float(logits_final[sat_idx, 0] - logits_final[sat_idx, 1])
            next_v = visits[pert_vpos] + 1

            def _apply_delta(d_vec: np.ndarray) -> float:
                hp = sat_src.clone()
                hp[0, -1, :] = (sat_src[0, -1, :].float() + torch.from_numpy(d_vec.astype(np.float32))).to(hp.dtype)
                return _qwen_tail_margin(bb, phys, ltypes, hp, next_v, sat_masks, sat_pe, sat_tpos, w_ans) - base_m

            pert_dm_full[sat_idx] = _apply_delta(d_cf)
            pert_dm_r4_proj[sat_idx] = _apply_delta(d_r4_p)
            pert_dm_r4_orth[sat_idx] = _apply_delta(d_r4_o)
            pert_dm_r8_proj[sat_idx] = _apply_delta(d_r8_p)
            pert_dm_r8_orth[sat_idx] = _apply_delta(d_r8_o)
            pert_cf_r4_energy_frac[sat_idx] = float(np.dot(d_r4_p, d_r4_p) / d_cf_norm2)
            pert_cf_r8_energy_frac[sat_idx] = float(np.dot(d_r8_p, d_r8_p) / d_cf_norm2)
            if has_vjp[sat_idx]:
                gv = vjp_last[sat_idx, pert_vpos].astype(np.float64)
                gn = max(float(np.linalg.norm(gv)), 1e-12)
                d_vjp = 0.05 * float(np.linalg.norm(h_sat)) * (gv / gn)
                pert_dm_vjp_check[sat_idx] = _apply_delta(d_vjp)
                pert_vjp_pred_check[sat_idx] = float(np.dot(gv, d_vjp))
                pert_vjp_pred_cf_full[sat_idx] = float(np.dot(gv, d_cf))
                pert_vjp_pred_cf_r4[sat_idx] = float(np.dot(gv, d_r4_p))
                pert_vjp_pred_cf_r8[sat_idx] = float(np.dot(gv, d_r8_p))
            pert_has[sat_idx] = True
            del sat_src, sat_masks, sat_pe, sat_tpos

        if (idx + 1) % 64 == 0 or (idx + 1) == n_items:
            el = time.perf_counter() - t0
            print(f"[{arm_key}/{split} {tag}] {idx+1}/{n_items} plays ({el:.1f}s, {el/(idx+1):.2f}s/play)", flush=True)

    post = verify_checkpoint(arm_key)
    assert pre["sha256"] == post["sha256"], "Base weights changed!"

    np.savez(
        out_npz,
        h_win=h_win,
        logits_v=logits_v,
        logits_final=logits_final,
        vjp_last=vjp_last,
        has_vjp=has_vjp,
        seq_lens=seq_lens,
        visits=np.asarray(visits, dtype=np.int32),
        pert_visit_idx=np.asarray([pert_vpos], dtype=np.int32),
        pert_has=pert_has,
        pert_dm_full=pert_dm_full,
        pert_dm_r4_proj=pert_dm_r4_proj,
        pert_dm_r4_orth=pert_dm_r4_orth,
        pert_dm_r8_proj=pert_dm_r8_proj,
        pert_dm_r8_orth=pert_dm_r8_orth,
        pert_cf_r4_energy_frac=pert_cf_r4_energy_frac,
        pert_cf_r8_energy_frac=pert_cf_r8_energy_frac,
        pert_dm_vjp_check=pert_dm_vjp_check,
        pert_vjp_pred_check=pert_vjp_pred_check,
        pert_vjp_pred_cf_full=pert_vjp_pred_cf_full,
        pert_vjp_pred_cf_r4=pert_vjp_pred_cf_r4,
        pert_vjp_pred_cf_r8=pert_vjp_pred_cf_r8,
    )
    meta = {
        "arm_key": arm_key,
        "split": split,
        "quad_range": [q0, q1],
        "n_items": n_items,
        "n_quads": n_quads,
        "n_vjp_items": int(has_vjp.sum()),
        "n_pert_items": int(pert_has.sum()),
        "visits": list(visits),
        "checkpoint": pre,
        "weights_unchanged": True,
        "npz_sha256": sha256_file(out_npz),
        "wall_seconds": float(time.perf_counter() - t0),
        "sealed_reads": fw.sealed_reads,
        "rows": [
            {
                "root_id": it["root_id"],
                "play_id": it["play_id"],
                "seed": int(it["seed"]),
                "family": it["family"],
                "subtask": it["subtask"],
                "slot": it["slot"],
                "is_rewrite": bool(it["is_rewrite"]),
                "label": it["label"],
                "item_sha256": it["item_sha256"],
            }
            for it in items
        ],
    }
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] {arm_key}/{split} -> {out_npz.name} ({meta['wall_seconds']:.1f}s)", flush=True)
    return out_npz


def _load_basil_cpu() -> tuple[Any, Any, list[int]]:
    if "basil_infer" not in sys.modules:
        pkg = types.ModuleType("basil_infer")
        pkg.__path__ = [str(BASIL_UPSTREAM_SRC / "basil_infer")]
        sys.modules["basil_infer"] = pkg
    if "basil_infer.samplers" not in sys.modules:
        stub = types.ModuleType("basil_infer.samplers")
        stub.top_p_filter = lambda probs, top_p: probs
        sys.modules["basil_infer.samplers"] = stub
    import basil_infer.model as bm

    ckpt_dir = Path(CHECKPOINT_SPECS["basil_1b"]["model_dir"])
    cfg = bm.BasilConfig.from_json(ckpt_dir / "config.json")
    cfg.loop_inference_loops = 4
    tok = bm.ChatTokenizer(str(ckpt_dir / "tokenizer"), cfg.special_tokens)
    model = bm.BasilModel(cfg)
    model.load_state_dict(st_load(str(ckpt_dir / "model.safetensors"), device="cpu"), strict=True)
    model.to(device="cpu", dtype=torch.bfloat16)
    if hasattr(model.backbone, "rotary_emb") and hasattr(model.backbone.rotary_emb, "inv_freq"):
        model.backbone.rotary_emb.inv_freq.data = model.backbone.rotary_emb.inv_freq.data.float()
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    inf = bm.BasilInference(model, tok, device="cpu")
    ans_ids = [tok.encode_text(w)[0] for w in ("ACTIVE", "VOID", "UNKNOWN")]
    return inf, tok, ans_ids


def extract_basil_arm(
    split: str,
    *,
    max_quads: int = 32,
    vjp_quads: int = 16,
    pert_quads: int = 16,
    window_len: int = 16,
    num_threads: int = 6,
) -> Path:
    torch.set_num_threads(num_threads)
    fw = SealedReserveFirewall()
    pre = verify_checkpoint("basil_1b")
    diff_ts = CHECKPOINT_SPECS["basil_1b"]["diffusion_steps_t"]
    block_size = 32

    out_dir = BANKS_DIR / "basil_1b"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_npz = out_dir / f"basil_1b_{split}_q{max_quads}.npz"
    out_meta = out_dir / f"basil_1b_{split}_q{max_quads}.meta.json"
    if out_npz.is_file() and out_meta.is_file():
        print(f"[SKIP] Already extracted {out_npz.name}", flush=True)
        return out_npz

    items = load_stratified_quad_items(split, max_quads, fw)
    n_items = len(items)
    n_quads = n_items // 4
    vjp_roots = set(sorted({it["root_id"] for it in items})[:vjp_quads])
    pert_roots = set(sorted({it["root_id"] for it in items})[:pert_quads])

    inf, tok, ans_ids = _load_basil_cpu()
    bb = inf.model.backbone
    d_hid = int(bb.hidden_size)
    site_map = {(1, None): 0, (6, 0): 1, (6, 1): 2, (6, 2): 3, (6, 3): 4, (13, None): 5}
    schedule, n_loops_eff = bb._schedule(4)

    h_win = np.zeros((n_items, len(diff_ts), 6, window_len, d_hid), dtype=np.float16)
    logits_v = np.zeros((n_items, len(diff_ts), 6, 3), dtype=np.float32)
    vjp_t50 = np.zeros((n_items, 6, d_hid), dtype=np.float16)
    has_vjp = np.zeros((n_items,), dtype=np.bool_)
    pert_has = np.zeros((n_items,), dtype=np.bool_)
    pert_dm_full = np.zeros((n_items,), dtype=np.float32)
    pert_dm_r4_proj = np.zeros((n_items,), dtype=np.float32)
    pert_dm_r4_orth = np.zeros((n_items,), dtype=np.float32)
    pert_dm_r8_proj = np.zeros((n_items,), dtype=np.float32)
    pert_dm_r8_orth = np.zeros((n_items,), dtype=np.float32)
    pert_cf_r4_energy_frac = np.zeros((n_items,), dtype=np.float32)
    pert_cf_r8_energy_frac = np.zeros((n_items,), dtype=np.float32)

    pending_sat: dict[str, tuple[int, torch.Tensor, torch.Tensor | None, int, int, int, torch.Tensor, Any, torch.Tensor, Any, Any, Any, Any, Any]] = {}

    t0 = time.perf_counter()
    for idx, it in enumerate(items):
        ids = list(tok.prompt_ids(it["prompt"], align_block=block_size)) + list(tok.no_think_prefill())
        if len(ids) > 256:
            ids = ids[-256:]
        real_len = len(ids)
        rem = (-len(ids)) % block_size
        if rem > 0:
            ids.extend([int(tok.pad_id)] * rem)
        x0 = torch.tensor([ids], dtype=torch.long)
        seq_len = int(x0.shape[1])
        n_blocks = seq_len // block_size
        b = torch.arange(seq_len) // block_size
        attn_mask = torch.cat(
            [
                torch.cat([b[:, None] >= b[None, :], torch.zeros((seq_len, seq_len), dtype=torch.bool)], dim=1),
                torch.cat([b[:, None] > b[None, :], b[:, None] == b[None, :]], dim=1),
            ],
            dim=0,
        )[None, None]
        pos = torch.cat([torch.arange(seq_len), torch.arange(seq_len)], dim=0)[None]
        blk_ids = torch.arange(seq_len) // block_size
        cond_index = torch.empty((1, 2 * seq_len), dtype=torch.long)
        cond_index[:, :seq_len] = 0
        cond_index[:, seq_len:] = blk_ids + 1
        w_start = max(0, real_len - window_len)
        w_act = real_len - w_start
        last_idx = max(0, real_len - 1)
        last_blk_val = int(blk_ids[last_idx].item()) + 1

        for ti, t_val in enumerate(diff_ts):
            t_blocks = torch.full((1, n_blocks), float(t_val), dtype=torch.float32)
            alpha = inf.noise.alpha_t(t_blocks)
            sigma = -torch.log(alpha.clamp(min=1e-12))
            sigma_compact = torch.cat([torch.zeros((1, 1), dtype=torch.float32), sigma], dim=1)
            g = torch.Generator(device="cpu").manual_seed(int(it["seed"]) * 131 + ti)
            keep = torch.rand(x0.shape, generator=g) < (1.0 - t_val)
            keep[:, : max(0, real_len - 4)] = True
            rtoks = torch.randint(0, int(inf.model.output.out_features), x0.shape, generator=g)
            xt = torch.where(keep, x0, rtoks)

            do_vjp_here = (ti == 1) and (it["root_id"] in vjp_roots)
            do_pert_sat = (ti == 1) and (it["root_id"] in pert_roots) and (it["slot"] == "orig_sat")
            do_pert_unsat = (ti == 1) and (it["root_id"] in pert_roots) and (it["slot"] == "orig_unsat")

            with torch.no_grad():
                cond = bb.conditioning(sigma_compact)
                base_cond = None if cond is None else F.silu(cond)
                loop_conds = bb._loop_conditioning(cond, n_loops_eff)
                c_last = None if base_cond is None else base_cond[:, last_blk_val : last_blk_val + 1, :]
                hidden0 = torch.cat([bb.tok_embeddings(x0), bb.tok_embeddings(xt)], dim=1)
                rotary_cos_sin = bb.rotary_emb(pos, dtype=hidden0.dtype)

            write_src = hidden0 if bb.loop_injection == "embed" else None
            gen = torch.Generator(device="cpu").manual_seed(int(it["seed"]) * 17 + ti)
            pert_src: torch.Tensor | None = None
            pert_write_src: torch.Tensor | None = None
            pert_sched_k: int = -1

            ctx = torch.enable_grad() if do_vjp_here else torch.no_grad()
            with ctx:
                hidden = hidden0.detach()
                captured: dict[int, torch.Tensor] = {}
                for sched_k, (index, iteration) in enumerate(schedule):
                    if iteration is None:
                        c = base_cond
                    else:
                        if bb.loop_write is not None and index == bb.loop_layers[0]:
                            if write_src is None:
                                write_src = hidden
                            if iteration == 0 and bb.loop_state_init == "noise":
                                s0 = torch.randn(hidden.shape, dtype=hidden.dtype, generator=gen)
                                hidden = s0 * (bb.hidden_size ** -0.5)
                            hidden = bb.loop_write(hidden, write_src)
                        c = base_cond if loop_conds is None else loop_conds[iteration]
                    hidden = bb.layers[str(index)](hidden, rotary_cos_sin, c=c, attn_mask=attn_mask, cond_index=cond_index)
                    key = (int(index), None if iteration is None else int(iteration))
                    if key in site_map:
                        s_idx = site_map[key]
                        if do_vjp_here and s_idx == 0:
                            hidden = hidden.detach().requires_grad_(True)
                            captured[s_idx] = hidden
                        elif do_vjp_here and s_idx >= 1:
                            hidden.retain_grad()
                            captured[s_idx] = hidden
                        if do_pert_sat and s_idx == 1:
                            pert_src = hidden.detach().clone()
                            pert_write_src = write_src.detach().clone() if write_src is not None else None
                            pert_sched_k = sched_k
                        with torch.no_grad():
                            sl = hidden[0, seq_len + w_start : seq_len + real_len, :]
                            h_win[idx, ti, s_idx, window_len - w_act :, :] = sl.float().numpy().astype(np.float16)
                            xl = hidden[:, seq_len + last_idx : seq_len + last_idx + 1, :]
                            hn = bb.norm(xl, c_last, None)
                            logits_v[idx, ti, s_idx] = inf.model.output(hn.reshape(1, -1))[0, ans_ids].float().numpy()

                if do_vjp_here and captured:
                    xl = hidden[:, seq_len + last_idx : seq_len + last_idx + 1, :]
                    hn = bb.norm(xl, c_last, None)
                    lg_fin = inf.model.output(hn.reshape(1, -1))[0, ans_ids].float()
                    margin = lg_fin[0] - lg_fin[1]
                    ks = sorted(captured.keys())
                    grads = torch.autograd.grad(margin, [captured[k] for k in ks], allow_unused=True)
                    for k, gr in zip(ks, grads):
                        if gr is not None:
                            vjp_t50[idx, k] = gr[0, seq_len + last_idx, :].detach().float().numpy().astype(np.float16)
                    has_vjp[idx] = True

            if do_pert_sat and pert_src is not None:
                pending_sat[it["root_id"]] = (
                    idx, pert_src, pert_write_src, pert_sched_k, seq_len, last_idx,
                    attn_mask, rotary_cos_sin, cond_index, base_cond, loop_conds, c_last, ti, None
                )

            if do_pert_unsat and it["root_id"] in pending_sat:
                (
                    sat_idx, sat_src, sat_ws, sat_sk, sat_slen, sat_lidx,
                    sat_am, sat_rcs, sat_ci, sat_bc, sat_lc, sat_clast, sat_ti, _
                ) = pending_sat.pop(it["root_id"])
                h_mat = h_win[sat_idx, sat_ti, 1].astype(np.float64)
                u4 = estimate_subspace_frame(h_mat, 4, center=True, compute_split_half=False).frame
                u8 = estimate_subspace_frame(h_mat, 8, center=True, compute_split_half=False).frame
                h_sat = sat_src[0, sat_slen + sat_lidx, :].float().numpy().astype(np.float64)
                h_unsat = h_win[idx, sat_ti, 1, -1, :].astype(np.float64)
                d_cf = h_unsat - h_sat
                d_cf_norm2 = max(float(np.dot(d_cf, d_cf)), 1e-12)
                d_r4_p = u4 @ (u4.T @ d_cf)
                d_r4_o = d_cf - d_r4_p
                d_r8_p = u8 @ (u8.T @ d_cf)
                d_r8_o = d_cf - d_r8_p
                base_m = float(logits_v[sat_idx, sat_ti, 5, 0] - logits_v[sat_idx, sat_ti, 5, 1])

                def _basil_tail(d_vec: np.ndarray) -> float:
                    with torch.no_grad():
                        hp = sat_src.clone()
                        hp[0, sat_slen + sat_lidx, :] = (
                            sat_src[0, sat_slen + sat_lidx, :].float() + torch.from_numpy(d_vec.astype(np.float32))
                        ).to(hp.dtype)
                        ws = sat_ws
                        for index2, iter2 in schedule[sat_sk + 1 :]:
                            if iter2 is None:
                                c2 = sat_bc
                            else:
                                if bb.loop_write is not None and index2 == bb.loop_layers[0]:
                                    hp = bb.loop_write(hp, ws)
                                c2 = sat_bc if sat_lc is None else sat_lc[iter2]
                            hp = bb.layers[str(index2)](hp, sat_rcs, c=c2, attn_mask=sat_am, cond_index=sat_ci)
                        xl2 = hp[:, sat_slen + sat_lidx : sat_slen + sat_lidx + 1, :]
                        hn2 = bb.norm(xl2, sat_clast, None)
                        lg2 = inf.model.output(hn2.reshape(1, -1))[0, ans_ids].float()
                        return float((lg2[0] - lg2[1]).item()) - base_m

                pert_dm_full[sat_idx] = _basil_tail(d_cf)
                pert_dm_r4_proj[sat_idx] = _basil_tail(d_r4_p)
                pert_dm_r4_orth[sat_idx] = _basil_tail(d_r4_o)
                pert_dm_r8_proj[sat_idx] = _basil_tail(d_r8_p)
                pert_dm_r8_orth[sat_idx] = _basil_tail(d_r8_o)
                pert_cf_r4_energy_frac[sat_idx] = float(np.dot(d_r4_p, d_r4_p) / d_cf_norm2)
                pert_cf_r8_energy_frac[sat_idx] = float(np.dot(d_r8_p, d_r8_p) / d_cf_norm2)
                pert_has[sat_idx] = True

        if (idx + 1) % 16 == 0 or (idx + 1) == n_items:
            el = time.perf_counter() - t0
            print(f"[basil_1b/{split}] {idx+1}/{n_items} plays ({el:.1f}s, {el/(idx+1):.2f}s/play)", flush=True)

    post = verify_checkpoint("basil_1b")
    assert pre["sha256"] == post["sha256"]

    np.savez(
        out_npz,
        h_win=h_win,
        logits_v=logits_v,
        vjp_t50=vjp_t50,
        has_vjp=has_vjp,
        diffusion_steps_t=np.asarray(diff_ts, dtype=np.float32),
        pert_has=pert_has,
        pert_dm_full=pert_dm_full,
        pert_dm_r4_proj=pert_dm_r4_proj,
        pert_dm_r4_orth=pert_dm_r4_orth,
        pert_dm_r8_proj=pert_dm_r8_proj,
        pert_dm_r8_orth=pert_dm_r8_orth,
        pert_cf_r4_energy_frac=pert_cf_r4_energy_frac,
        pert_cf_r8_energy_frac=pert_cf_r8_energy_frac,
    )
    meta = {
        "arm_key": "basil_1b",
        "split": split,
        "n_items": n_items,
        "n_quads": n_quads,
        "n_vjp_items": int(has_vjp.sum()),
        "n_pert_items": int(pert_has.sum()),
        "diffusion_steps_t": list(diff_ts),
        "checkpoint": pre,
        "weights_unchanged": True,
        "npz_sha256": sha256_file(out_npz),
        "wall_seconds": float(time.perf_counter() - t0),
        "sealed_reads": fw.sealed_reads,
        "rows": [
            {
                "root_id": it["root_id"],
                "play_id": it["play_id"],
                "seed": int(it["seed"]),
                "family": it["family"],
                "subtask": it["subtask"],
                "slot": it["slot"],
                "is_rewrite": bool(it["is_rewrite"]),
                "label": it["label"],
                "item_sha256": it["item_sha256"],
            }
            for it in items
        ],
    }
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] basil_1b/{split} -> {out_npz.name} ({meta['wall_seconds']:.1f}s)", flush=True)
    return out_npz


def merge_qwen_shards(arm_key: str, split: str, shard_tags: list[str], out_tag: str) -> Path:
    """Concatenate disjoint quad-range shards into a single canonical NPZ + meta.json."""
    out_dir = BANKS_DIR / arm_key
    out_npz = out_dir / f"{arm_key}_{split}_{out_tag}.npz"
    out_meta = out_dir / f"{arm_key}_{split}_{out_tag}.meta.json"
    arrs: dict[str, list[np.ndarray]] = defaultdict(list)
    rows: list[dict[str, Any]] = []
    static_keys = {"visits", "pert_visit_idx"}
    static_vals: dict[str, np.ndarray] = {}
    first_meta: dict[str, Any] | None = None
    wall_sum = 0.0
    for tg in shard_tags:
        sp = out_dir / f"{arm_key}_{split}_{tg}.npz"
        mp = out_dir / f"{arm_key}_{split}_{tg}.meta.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        if first_meta is None:
            first_meta = m
        rows.extend(m["rows"])
        wall_sum += float(m["wall_seconds"])
        z = np.load(sp, allow_pickle=False)
        for k in z.files:
            if k in static_keys:
                static_vals[k] = z[k]
            else:
                arrs[k].append(z[k])
    merged = {k: np.concatenate(v, axis=0) for k, v in arrs.items()}
    merged.update(static_vals)
    np.savez(out_npz, **merged)
    assert first_meta is not None
    meta = {
        "arm_key": arm_key,
        "split": split,
        "n_items": len(rows),
        "n_quads": len(rows) // 4,
        "n_vjp_items": int(merged["has_vjp"].sum()),
        "n_pert_items": int(merged["pert_has"].sum()),
        "visits": first_meta["visits"],
        "checkpoint": first_meta["checkpoint"],
        "weights_unchanged": True,
        "merged_from_shards": shard_tags,
        "npz_sha256": sha256_file(out_npz),
        "wall_seconds": wall_sum,
        "sealed_reads": 0,
        "rows": rows,
    }
    out_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[MERGED] {arm_key}/{split} -> {out_npz.name} ({meta['n_quads']} quads)", flush=True)
    return out_npz


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(CHECKPOINT_SPECS.keys()))
    ap.add_argument("--split", required=True, choices=("train", "cal", "dev"))
    ap.add_argument("--max-quads", type=int, default=0, help="0 = all quads in split")
    ap.add_argument("--vjp-quads", type=int, default=-1, help="-1 = all extracted quads")
    ap.add_argument("--pert-quads", type=int, default=32)
    ap.add_argument("--quad-start", type=int, default=0)
    ap.add_argument("--quad-end", type=int, default=-1)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--merge-shards", nargs="*", default=None)
    ap.add_argument("--merge-out-tag", type=str, default="qall")
    args = ap.parse_args()
    if args.merge_shards:
        merge_qwen_shards(args.arm, args.split, args.merge_shards, args.merge_out_tag)
        return 0
    mq = None if args.max_quads <= 0 else args.max_quads
    vq = None if args.vjp_quads < 0 else args.vjp_quads
    qe = None if args.quad_end < 0 else args.quad_end
    if args.arm == "basil_1b":
        extract_basil_arm(
            args.split,
            max_quads=mq or 32,
            vjp_quads=vq if vq is not None else 16,
            pert_quads=args.pert_quads,
            num_threads=args.threads,
        )
    else:
        extract_qwen_arm(
            args.arm,
            args.split,
            max_quads=mq,
            vjp_quads=vq,
            pert_quads=args.pert_quads,
            quad_start=args.quad_start,
            quad_end=qe,
            num_threads=args.threads,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
