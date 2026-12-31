#!/usr/bin/env python3
"""Pinned checkpoint hash gate, Qwen3.5-0.8B LSA schedules, and read-only loader.

Recovers exact checkpoint pins from MoralityLabAI/BPD #449 (a43a6731), #453 (2fec7ecc),
and bae02 (13e2df2d) with hard fail-closed SHA-256 verification before and after
every GPU extraction pass (`base_weight_updates = 0`).

Zero host-specific paths are hardcoded; model directories are passed via CLI flags
or environment variables (`BAE_STOCK_DIR`, `BAE_Q1_DIR`, `BAE_Q2_DIR`).
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file as st_load
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.masking_utils import create_causal_mask

PROTECTED_SEALED_RESERVES_13: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)

STAGE_BLOCKS_24L: dict[str, tuple[int, ...]] = {
    "P4": (0, 1, 2, 3),
    "A4": (4, 5, 6, 7),
    "B4": (8, 9, 10, 11),
    "M4": (12, 13, 14, 15),
    "C8": (16, 17, 18, 19, 20, 21, 22, 23),
}

CANONICAL_LAYER_TYPES_24L: tuple[str, ...] = tuple(
    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(24)
)


def guard_no_sealed_path(path: Path | str) -> Path:
    """Fail closed if any path references one of the 13 protected sealed reserves."""
    p = Path(path)
    low = str(p).lower().replace("\\", "/")
    for tok in PROTECTED_SEALED_RESERVES_13:
        if tok in low:
            raise RuntimeError(f"CUSTODY SEAL VIOLATION: refused access to protected reserve {p}")
    if "confirm_sealed" in low:
        raise RuntimeError(f"CUSTODY SEAL VIOLATION: refused access to sealed confirm artifact {p}")
    return p


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_qwen35_24l_schedule(arm: str) -> dict[str, Any]:
    """Canonical Qwen3.5-0.8B 24L schedule matching #449/#453/bae02 exactly."""
    arm_key = arm.upper().strip()
    if arm_key == "Q0":
        d_in, d_out = 1, 1
        segments = [
            ("P4", "prelude", 1, 1),
            ("A4", "inner_core", 1, 1),
            ("B4", "slow_integrator", 1, 1),
            ("M4", "metacoda", 1, 1),
            ("C8", "terminal_coda", 1, 1),
        ]
        lsa_word = "P4 A4 B4 M4 C8"
    elif arm_key == "Q1":
        d_in, d_out = 2, 2
        segments = [("P4", "prelude", 1, 1)]
        for a_idx in range(1, 5):
            segments.append(("A4", "inner_core", a_idx, 1))
        for b_idx in range(1, 3):
            segments.append(("B4", "slow_integrator", 1, b_idx))
        for m_idx in range(1, 3):
            segments.append(("M4", "metacoda", 1, m_idx))
        segments.append(("C8", "terminal_coda", 1, 1))
        lsa_word = "P4 A4^4 B4^2 M4^2 C8"
    elif arm_key == "Q2":
        d_in, d_out = 2, 2
        segments = [("P4", "prelude", 1, 1)]
        for outer in range(1, 3):
            for inner in range(1, 3):
                segments.append(("A4", "inner_core", inner, outer))
            segments.append(("B4", "slow_integrator", 1, outer))
            segments.append(("M4", "metacoda", 1, outer))
        segments.append(("C8", "terminal_coda", 1, 1))
        lsa_word = "P4 ((A4)^2 B4 M4)^2 C8"
    else:
        raise ValueError(f"Unsupported schedule arm: {arm!r}")

    physical_order: list[int] = []
    for block_name, _, _, _ in segments:
        physical_order.extend(STAGE_BLOCKS_24L[block_name])

    layer_types = [CANONICAL_LAYER_TYPES_24L[i] for i in physical_order]
    counts = Counter(physical_order)
    lin = sum(1 for t in layer_types if t == "linear_attention")
    full = sum(1 for t in layer_types if t == "full_attention")
    fp_payload = json.dumps(
        {
            "arm": arm_key,
            "d_in": d_in,
            "d_out": d_out,
            "num_layers": 24,
            "profile": "0.8b_24l",
            "physical_order": physical_order,
            "layer_types": layer_types,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "arm": arm_key,
        "d_in": d_in,
        "d_out": d_out,
        "lsa_word": lsa_word,
        "num_physical_layers": 24,
        "num_visits": len(physical_order),
        "linear_visits": lin,
        "full_visits": full,
        "physical_order": physical_order,
        "physical_visit_counts": {str(i): counts[i] for i in range(24)},
        "fingerprint": hashlib.sha256(fp_payload).hexdigest(),
    }


@dataclass(frozen=True)
class PinnedArmSpec:
    arm_key: str
    display_name: str
    schedule_arm: str
    lsa_word: str
    model_revision: str
    weights_bytes: int
    weights_sha256: str
    num_visits: int
    hidden_dim: int
    extract_visits: tuple[int, ...]
    role_matched_indices: tuple[int, ...]
    role_matched_visits: tuple[int, ...]
    role_matched_phys_layers: tuple[int, ...]
    role_matched_rem: tuple[int, ...]
    eq_horizon_indices: tuple[int, ...] | None
    eq_horizon_visits: tuple[int, ...] | None
    eq_horizon_phys_layers: tuple[int, ...] | None
    eq_horizon_rem: tuple[int, ...] | None
    confound_tag: str
    pinned_source_commits: tuple[str, ...]


PINNED_ARMS: dict[str, PinnedArmSpec] = {
    "stock_qwen08b": PinnedArmSpec(
        arm_key="stock_qwen08b",
        display_name="Stock Qwen3.5-0.8B (24v, non-looped)",
        schedule_arm="Q0",
        lsa_word="P4 A4 B4 M4 C8",
        model_revision="Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17",
        weights_bytes=1746942600,
        weights_sha256="04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
        num_visits=24,
        hidden_dim=1024,
        extract_visits=(12, 13, 14, 15),
        role_matched_indices=(0, 1, 2, 3),
        role_matched_visits=(12, 13, 14, 15),
        role_matched_phys_layers=(12, 13, 14, 15),
        role_matched_rem=(11, 10, 9, 8),
        eq_horizon_indices=None,
        eq_horizon_visits=None,
        eq_horizon_phys_layers=None,
        eq_horizon_rem=None,
        confound_tag="CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING_NO_DIFFUSION_CLOCK",
        pinned_source_commits=(
            "a43a67314de04ad2c67d409cde6724f998d4907e",
            "2fec7ecc9a2131854a8409062e15a5d9c45b1536",
        ),
    ),
    "30m_q1_ord": PinnedArmSpec(
        arm_key="30m_q1_ord",
        display_name="Gimme-0.8B 30M Q1 Flat Loop (44v)",
        schedule_arm="Q1",
        lsa_word="P4 A4^4 B4^2 M4^2 C8",
        model_revision="gimme:QWEN-GIMME-02/30M/Q1_ord_step610",
        weights_bytes=1504827520,
        weights_sha256="00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d",
        num_visits=44,
        hidden_dim=1024,
        extract_visits=(19, 27, 31, 35),
        role_matched_indices=(0, 1, 2, 3),
        role_matched_visits=(19, 27, 31, 35),
        role_matched_phys_layers=(7, 11, 15, 15),
        role_matched_rem=(24, 16, 12, 8),
        eq_horizon_indices=(0, 1, 2, 3),
        eq_horizon_visits=(19, 27, 31, 35),
        eq_horizon_phys_layers=(7, 11, 15, 15),
        eq_horizon_rem=(24, 16, 12, 8),
        confound_tag="UNCONFOUNDED_MATCHED_30M_POST_TRAINING_VS_Q2",
        pinned_source_commits=(
            "a43a67314de04ad2c67d409cde6724f998d4907e",
            "2fec7ecc9a2131854a8409062e15a5d9c45b1536",
        ),
    ),
    "30m_q2_ord": PinnedArmSpec(
        arm_key="30m_q2_ord",
        display_name="Gimme-0.8B 30M Q2 Nested Loop (44v)",
        schedule_arm="Q2",
        lsa_word="P4 ((A4)^2 B4 M4)^2 C8",
        model_revision="gimme:QWEN-GIMME-02/30M/Q2_ord_step610",
        weights_bytes=1504827520,
        weights_sha256="947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
        num_visits=44,
        hidden_dim=1024,
        extract_visits=(11, 15, 19, 27, 31, 35),
        role_matched_indices=(0, 1, 2, 5),
        role_matched_visits=(11, 15, 19, 35),
        role_matched_phys_layers=(7, 11, 15, 15),
        role_matched_rem=(32, 28, 24, 8),
        eq_horizon_indices=(2, 3, 4, 5),
        eq_horizon_visits=(19, 27, 31, 35),
        eq_horizon_phys_layers=(15, 11, 15, 15),
        eq_horizon_rem=(24, 16, 12, 8),
        confound_tag="UNCONFOUNDED_MATCHED_30M_POST_TRAINING_VS_Q1",
        pinned_source_commits=(
            "a43a67314de04ad2c67d409cde6724f998d4907e",
            "2fec7ecc9a2131854a8409062e15a5d9c45b1536",
        ),
    ),
}

ANSWER_STRINGS = (" ACTIVE", " VOID", " UNKNOWN")


def find_weights_file(model_dir: Path) -> Path:
    """Resolve exact safetensors file inside a model directory."""
    candidates = [
        model_dir / "model.safetensors",
        model_dir / "model.safetensors-00001-of-00001.safetensors",
    ]
    for c in candidates:
        if c.is_file():
            return c
    st_files = sorted(model_dir.glob("*.safetensors"))
    if len(st_files) == 1:
        return st_files[0]
    raise FileNotFoundError(f"Could not uniquely locate .safetensors weights inside {model_dir}")


def verify_checkpoint(arm_key: str, model_dir: Path) -> dict[str, Any]:
    spec = PINNED_ARMS[arm_key]
    wp = find_weights_file(model_dir)
    sz = wp.stat().st_size
    got_sha = sha256_file(wp)
    ok = (sz == spec.weights_bytes) and (got_sha == spec.weights_sha256)
    return {
        "arm_key": arm_key,
        "display_name": spec.display_name,
        "model_revision": spec.model_revision,
        "lsa_word": spec.lsa_word,
        "weights_filename": wp.name,
        "bytes": sz,
        "expected_bytes": spec.weights_bytes,
        "sha256": got_sha,
        "expected_sha256": spec.weights_sha256,
        "verified": ok,
        "confound_tag": spec.confound_tag,
    }


def load_qwen_arm_readonly(
    arm_key: str,
    model_dir: Path,
    tokenizer_dir: Path,
    *,
    device: str = "cuda",
) -> tuple[Qwen3_5ForCausalLM, Any, dict[str, Any], dict[str, Any]]:
    """Load exact verified stock/Q1/Q2 checkpoint read-only with tied weights."""
    spec = PINNED_ARMS[arm_key]
    ver = verify_checkpoint(arm_key, model_dir)
    if not ver["verified"]:
        raise RuntimeError(f"Checkpoint hash gate BLOCKED {arm_key}: {ver}")

    wp = find_weights_file(model_dir)
    cfg_raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg_raw = dict(cfg_raw.get("text_config", cfg_raw))
    text_cfg = Qwen3_5TextConfig(**tcfg_raw)
    text_cfg.tie_word_embeddings = True

    with torch.device("meta"):
        backbone = Qwen3_5ForCausalLM(text_cfg)

    raw_sd = st_load(str(wp), device="cpu")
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

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    sched = build_qwen35_24l_schedule(spec.schedule_arm)
    return backbone, tok, sched, ver


def resolve_answer_token_ids(tok: Any) -> tuple[list[int], dict[str, int]]:
    ids: list[int] = []
    mapping: dict[str, int] = {}
    for s in ANSWER_STRINGS:
        enc = tok.encode(s, add_special_tokens=False)
        if not enc:
            raise RuntimeError(f"Empty encoding for {s!r}")
        ids.append(int(enc[0]))
        mapping[s] = int(enc[0])
    return ids, mapping


def resolve_model_dirs_from_env(
    stock_dir: str | None = None,
    q1_dir: str | None = None,
    q2_dir: str | None = None,
) -> dict[str, Path]:
    s = stock_dir or os.environ.get("BAE_STOCK_DIR", "")
    q1 = q1_dir or os.environ.get("BAE_Q1_DIR", "")
    q2 = q2_dir or os.environ.get("BAE_Q2_DIR", "")
    if not (s and q1 and q2):
        raise RuntimeError(
            "Provide model directories via --stock-dir/--q1-dir/--q2-dir or "
            "BAE_STOCK_DIR/BAE_Q1_DIR/BAE_Q2_DIR environment variables."
        )
    return {
        "stock_qwen08b": Path(s),
        "30m_q1_ord": Path(q1),
        "30m_q2_ord": Path(q2),
    }


def extract_batched_right_pad(
    backbone: Qwen3_5ForCausalLM,
    tok: Any,
    sched: dict[str, Any],
    extract_visits: tuple[int, ...],
    prompts: list[str],
    *,
    batch_size: int = 16,
    max_seq_len: int = 384,
    device: str = "cuda",
) -> dict[str, Any]:
    """Exact causal RIGHT-padded batched extraction at last real token per prompt.

    Right-padding preserves causal invariance for both full_attention and linear_attention
    / conv1d when reading strictly at each sequence's true final token index `len - 1`.
    """
    import numpy as np

    n = len(prompts)
    tok_lists = [
        tok(p, truncation=True, max_length=max_seq_len, add_special_tokens=True)["input_ids"]
        for p in prompts
    ]
    order = sorted(range(n), key=lambda i: len(tok_lists[i]))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    phys_order = list(sched["physical_order"])
    ltypes = list(backbone.config.layer_types)
    visit_set = set(extract_visits)
    d_hid = int(backbone.config.hidden_size)
    n_v = len(extract_visits)

    ans_ids, ans_map = resolve_answer_token_ids(tok)
    w_ans = backbone.lm_head.weight[ans_ids].detach()  # [3, D]
    norm_mod = backbone.model.norm

    h_out = np.zeros((n, n_v, d_hid), dtype=np.float16)
    logits_out = np.zeros((n, 3), dtype=np.float32)
    seq_lens = np.zeros((n,), dtype=np.int32)

    with torch.no_grad():
        for st in range(0, n, batch_size):
            b_idx = order[st : st + batch_size]
            b_toks = [tok_lists[i] for i in b_idx]
            mx = max(len(x) for x in b_toks)
            inp = torch.full((len(b_idx), mx), pad_id, dtype=torch.long, device=device)
            lens: list[int] = []
            for j, tl in enumerate(b_toks):
                inp[j, : len(tl)] = torch.tensor(tl, dtype=torch.long, device=device)
                lens.append(len(tl))

            h = backbone.model.embed_tokens(inp)
            cache_pos = torch.arange(mx, device=device)
            rope_pos = cache_pos.view(1, 1, -1).expand(3, len(b_idx), -1)
            text_pos = cache_pos.view(1, -1).expand(len(b_idx), -1)
            fmask = create_causal_mask(
                config=backbone.config,
                inputs_embeds=h,
                attention_mask=None,
                cache=None,
                position_ids=text_pos,
            )
            masks = {"full_attention": fmask, "linear_attention": None}
            pos_emb = backbone.model.rotary_emb(h, rope_pos)

            captured: dict[int, torch.Tensor] = {}
            for vi, phys in enumerate(phys_order):
                layer = backbone.model.layers[phys]
                lmask = masks[ltypes[phys]]
                out = layer(
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=lmask,
                    position_ids=text_pos,
                    cache=None,
                )
                h = out[0] if isinstance(out, tuple) else out
                if vi in visit_set:
                    captured[vi] = h

            for j, oi in enumerate(b_idx):
                rl = lens[j] - 1
                seq_lens[oi] = lens[j]
                for pi, vi in enumerate(extract_visits):
                    h_out[oi, pi] = captured[vi][j, rl].float().cpu().numpy().astype(np.float16)
                hf = norm_mod(h[j, rl : rl + 1, :]).float()
                lg = torch.matmul(hf, w_ans.float().T)[0]
                logits_out[oi] = lg.cpu().numpy().astype(np.float32)
            captured.clear()
            del h, inp, fmask, pos_emb

    return {
        "h_last": h_out,
        "logits_ans": logits_out,
        "seq_lens": seq_lens,
        "ans_token_map": ans_map,
        "extract_visits": list(extract_visits),
    }


def export_pinned_specs_dict() -> dict[str, Any]:
    return {k: asdict(v) for k, v in PINNED_ARMS.items()}
