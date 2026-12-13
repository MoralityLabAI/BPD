"""NAN-THETA-02: Multi-Scale Large-Embedding-Bootstrapped Theta-1B + Deep Modified Nanbeige4.3-3B BPD Logic Hill-Climbing.

Phases (atomic-checkpointed under --out-dir):
  parity       : Verify 44-logical-layer KV-cache parity, zero-delta identity, grad-ckpt parity, and freeze dataset.
  baseline     : Evaluate Round-0 untouched Nanbeige4.3-3B on train_probe, val, heldout_dev, and clean_arith_retention.
  embed_theta  : Run Harrier-27B (5376d) + Qwen3-8B (4096d) embeddings, 512-anchor Ridge bridge, 5-class failure
                 clustering audit, Loop-Indexed BPD Conflict Atlas, and Theta-1B / Theta-200M prior extraction.
  arms         : Run all experimental arms (frozen Theta-1B direct shift 27B/8B, tied LoRA uniform, BPD-bottom sham,
                 and 3-round closed-loop BPD feedback hill-climbing with Theta-1B-27B, Theta-1B-8B, and Theta-200M-27B).
  analyze      : Compute paired McNemar, Holm-Bonferroni, 95% bootstrap CIs, EvalMath strict preflight, and summary JSON.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .logic_evals import (
    LOGIC_FAMILIES,
    LogicItem,
    build_logic_suite,
    check_answer,
    extract_answer,
)
from .nanbeige_deep_mod import (
    TARGET_PROJS,
    LoopedNanbeigeWrapper,
    compute_bpd_loop_atlas,
    format_logic_prompt,
    load_nanbeige43_bf16,
)
from .proof_traces import build_computable_proof_trace
from .stats_evalmath import compare_arm_vs_base, run_evalmath_preflight
from .theta_embed_bootstrap import (
    DESC_PROMPT,
    LAPE_PROMPT,
    LOGIC_TASK_DESCRIPTIONS,
    apply_bridge,
    collect_nanbeige_2d_keys,
    compute_full_matrix_theta_desc_deltas,
    embed_with_harrier27b_gguf,
    embed_with_qwen3_8b,
    extract_theta_priors,
    fit_cross_encoder_bridge,
    load_lape_store_rows,
)


DEFAULT_NANBEIGE_DIR = Path(os.environ.get("NAN_THETA02_NANBEIGE_DIR", "./models/nanbeige43-3b-bf16"))
DEFAULT_THETA1B_DIR = Path(os.environ.get("NAN_THETA02_THETA1B_DIR", "./models/theta-1B"))
DEFAULT_THETA200M_DIR = Path(os.environ.get("NAN_THETA02_THETA200M_DIR", "./models/theta-200M"))
DEFAULT_QWEN8B_DIR = Path(os.environ.get("NAN_THETA02_QWEN8B_DIR", "./models/qwen3-embedding-8b"))
DEFAULT_HARRIER_GGUF = Path(os.environ.get("NAN_THETA02_HARRIER_GGUF", "./models/harrier-27b-Q4_K_M.gguf"))
DEFAULT_LLAMA_SERVER = Path(os.environ.get("NAN_THETA02_LLAMA_SERVER", "llama-server"))
DEFAULT_THETA_SRC = Path(os.environ.get("NAN_THETA02_THETA_SRC", "./external/theta"))
DEFAULT_EVALMATH_SCRIPT = Path(os.environ.get("NAN_THETA02_EVALMATH_SCRIPT", "./external/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py"))
DEFAULT_OUT_DIR = Path(os.environ.get("NAN_THETA02_OUT_DIR", "./runs/nan_theta02_v1"))


def _save_json(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_or_freeze_dataset(out_dir: Path) -> Dict[str, List[LogicItem]]:
    ds_path = out_dir / "dataset_frozen.json"
    if ds_path.is_file():
        raw = _load_json(ds_path)
        return {sp: [LogicItem(**row) for row in rows] for sp, rows in raw["splits"].items()}

    suite = build_logic_suite(n_train=192, n_val=32, n_heldout=64, n_retention=48)
    serial = {sp: [asdict(it) for it in items] for sp, items in suite.items()}
    blob = json.dumps(serial, sort_keys=True).encode("utf-8")
    sha = hashlib.sha256(blob).hexdigest()
    _save_json(
        ds_path,
        {
            "sha256": sha,
            "families": list(LOGIC_FAMILIES),
            "counts": {sp: len(items) for sp, items in suite.items()},
            "splits": serial,
        },
    )
    return suite


def evaluate_items(
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    items: Sequence[LogicItem],
    max_new_tokens: int = 160,
    batch_size: int = 32,
    disable_thinking: bool = True,
) -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    prompts = [it.prompt for it in items]
    t0 = time.time()
    outputs = wrapper.generate_batched(
        tokenizer,
        prompts,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        use_chat_template=True,
        disable_thinking=disable_thinking,
        temperature=0.0,
    )
    elapsed = time.time() - t0
    rows: List[Dict[str, object]] = []
    by_fam: Dict[str, List[int]] = defaultdict(list)
    for it, out in zip(items, outputs):
        pred = extract_answer(it.family, out)
        ok = check_answer(it.family, pred, it.gold)
        by_fam[it.family].append(int(ok))
        rows.append(
            {
                "id": it.id,
                "family": it.family,
                "split": it.split,
                "gold": it.gold,
                "pred": pred,
                "correct": bool(ok),
                "output": out,
            }
        )
    summary = {fam: float(np.mean(vals)) for fam, vals in sorted(by_fam.items())}
    logic_vals = [v for fam, vals in by_fam.items() if fam in LOGIC_FAMILIES for v in vals]
    if logic_vals:
        summary["logic_mean"] = float(np.mean(logic_vals))
    summary["_elapsed_s"] = round(elapsed, 2)
    summary["_items_per_s"] = round(len(items) / max(elapsed, 1e-6), 2)
    return rows, summary


def _compute_trace_nll_and_avg_logp(
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    prompts_and_targets: Sequence[Tuple[str, str, float]],
    disable_thinking: bool = True,
    max_target_tokens: int = 280,
    final_weight: float = 2.0,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """Compute weighted supervised CE loss + per-example avg target log-prob with supervised-only lm_head & Flash SDPA.

    When len(prompts_and_targets) == 1 (our zero-spill batch_size=1, grad_accum=8 default), passes
    attention_mask=None so PyTorch dispatches native Flash/mem-efficient is_causal=True SDPA, and
    projects ONLY supervised target hidden states through lm_head (~9x lower peak logits VRAM!).
    """
    device = next(wrapper.base_model.parameters()).device
    eos_id = int(wrapper.config.eos_token_id)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    seqs: List[List[int]] = []
    sup_starts: List[int] = []
    final_starts: List[int] = []
    weights: List[float] = []

    for prompt, trace, w in prompts_and_targets:
        prefix = format_logic_prompt(tokenizer, prompt, disable_thinking=disable_thinking)
        p_ids = tokenizer.encode(prefix, add_special_tokens=False)
        t_ids = tokenizer.encode(trace, add_special_tokens=False)[:max_target_tokens] + [eos_id]
        f_idx = trace.rfind("FINAL:")
        if f_idx >= 0:
            pre_f_len = len(tokenizer.encode(trace[:f_idx], add_special_tokens=False))
        else:
            pre_f_len = max(0, len(t_ids) - 8)
        full = p_ids + t_ids
        seqs.append(full)
        sup_starts.append(len(p_ids) - 1)
        final_starts.append(len(p_ids) - 1 + min(pre_f_len, len(t_ids) - 1))
        weights.append(float(w))

    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)
    inp = torch.full((bsz, max_len - 1), pad_id, dtype=torch.long, device=device)
    tgt = torch.full((bsz, max_len - 1), -100, dtype=torch.long, device=device)
    tok_w = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
    attn_mask = None if bsz == 1 else torch.zeros((bsz, max_len - 1), dtype=torch.long, device=device)

    for bi, s in enumerate(seqs):
        L = len(s) - 1
        inp[bi, :L] = torch.tensor(s[:-1], dtype=torch.long, device=device)
        if attn_mask is not None:
            attn_mask[bi, :L] = 1
        s0 = sup_starts[bi]
        sf = final_starts[bi]
        tgt[bi, s0:L] = torch.tensor(s[s0 + 1 :], dtype=torch.long, device=device)
        tok_w[bi, s0:L] = 1.0
        tok_w[bi, sf:L] = float(final_weight)

    pos_ids = torch.arange(max_len - 1, device=device).unsqueeze(0).expand(bsz, -1)
    hidden = wrapper.forward(
        inp, attention_mask=attn_mask, position_ids=pos_ids, kv_cache=None, return_hidden_only=True
    )

    # Project ONLY supervised target positions through lm_head (saves ~9x logits VRAM & 4x lm_head FLOPs!)
    total_loss = torch.zeros((), dtype=torch.float32, device=device)
    avg_logps: List[torch.Tensor] = []
    w_sum = 0.0
    for bi in range(bsz):
        m = tgt[bi] != -100
        if not m.any():
            avg_logps.append(torch.zeros((), dtype=torch.float32, device=device))
            continue
        sup_h = hidden[bi, m]  # [N_sup, hidden_size]
        sup_logits = wrapper.base_model.lm_head(sup_h).float()  # [N_sup, vocab]
        sup_tgt = tgt[bi, m]
        ce = F.cross_entropy(sup_logits, sup_tgt, reduction="none")
        tw = tok_w[bi, m]
        ex_ce = (ce * tw).sum() / tw.sum().clamp_min(1.0)
        ex_avg_lp = -ce.mean()
        total_loss = total_loss + weights[bi] * ex_ce
        w_sum += weights[bi]
        avg_logps.append(ex_avg_lp)

    return total_loss / max(w_sum, 1e-6), avg_logps


def _theta_prior_reg_loss(wrapper: LoopedNanbeigeWrapper, coeff: float = 1e-3) -> torch.Tensor:
    dev = next(wrapper.base_model.parameters()).device
    if coeff <= 0.0:
        return torch.zeros((), dtype=torch.float32, device=dev)
    acc = torch.zeros((), dtype=torch.float32, device=dev)
    n = 0
    for mod in wrapper.adapters.values():
        ref = getattr(mod, "theta_init_A", None)
        if ref is not None:
            for pA in mod.lora_A:
                acc = acc + (pA.float() - ref.float()).pow(2).mean()
                n += 1
    return (coeff / max(n, 1)) * acc


def _flat_grads(params: Sequence[nn.Parameter]) -> torch.Tensor:
    vecs = []
    for p in params:
        if p.grad is not None:
            vecs.append(p.grad.detach().float().flatten())
        else:
            vecs.append(torch.zeros(p.numel(), dtype=torch.float32, device=p.device))
    return torch.cat(vecs)


def _set_flat_grads(params: Sequence[nn.Parameter], vec: torch.Tensor) -> None:
    off = 0
    for p in params:
        n = p.numel()
        g = vec[off : off + n].reshape_as(p).to(p.dtype)
        p.grad = g
        off += n


def compute_embedding_failure_weights(
    train_items: Sequence[LogicItem],
    train_id_to_emb: Dict[str, np.ndarray],
    failed_ids: set,
) -> Dict[str, float]:
    """Upweight recurring structural failure clusters using high-dim embedding density (27B Harrier or 8B Qwen3)."""
    by_fam_fail: Dict[str, List[str]] = defaultdict(list)
    for it in train_items:
        if it.id in failed_ids and it.id in train_id_to_emb:
            by_fam_fail[it.family].append(it.id)

    weights: Dict[str, float] = {}
    for it in train_items:
        if it.id not in failed_ids:
            weights[it.id] = 1.0
            continue
        f_ids = by_fam_fail.get(it.family, [])
        if len(f_ids) <= 2 or it.id not in train_id_to_emb:
            weights[it.id] = 2.0
            continue
        v = train_id_to_emb[it.id]
        M = np.stack([train_id_to_emb[fid] for fid in f_ids], axis=0)
        sims = M @ v
        # Mean top-5 neighbor cosine inside the same failure cluster -> dense recurring failure mode gets extra focus!
        k = min(6, len(sims))
        topk_sim = float(np.mean(np.sort(sims)[-k:]))
        weights[it.id] = 1.8 + max(0.0, topk_sim) * 1.4
    return weights


def run_phase_parity(args, out_dir: Path) -> None:
    print("=== PHASE: PARITY & CALIBRATION ===", flush=True)
    suite = get_or_freeze_dataset(out_dir)
    wrapper, tok = load_nanbeige43_bf16(args.nanbeige_dir, device="cuda")

    # 1. Exact KV-cache vs non-cached logit & greedy token parity
    sample_prompt = format_logic_prompt(tok, suite["train"][0].prompt, disable_thinking=True)
    enc = tok([sample_prompt], return_tensors="pt", add_special_tokens=False)
    ids = enc["input_ids"].to("cuda")
    mask = enc["attention_mask"].to("cuda")

    with torch.inference_mode():
        # Full forward without cache
        logits_full = wrapper.forward(ids, attention_mask=mask, kv_cache=None)
        # Split prefill + 1-token cached step
        kv: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * (wrapper.n_phys * wrapper.num_loops)
        _ = wrapper.forward(ids[:, :-1], attention_mask=mask[:, :-1], kv_cache=kv)
        logits_cached_last = wrapper.forward(ids[:, -1:], attention_mask=mask, kv_cache=kv)
        kv_max_abs = float((logits_full[:, -1, :].float() - logits_cached_last[:, 0, :].float()).abs().max().item())
        kv_top1_match = bool(logits_full[:, -1, :].argmax(-1).item() == logits_cached_last[:, 0, :].argmax(-1).item())

        # Verify 16-step greedy rollout matches non-cached step-by-step exact forward
        gen_cached = wrapper.generate_batched(tok, [suite["train"][0].prompt], max_new_tokens=16, batch_size=1, disable_thinking=True)[0]
        cur_ids = ids.clone()
        eos_id = int(wrapper.config.eos_token_id)
        seq_nc = []
        for _ in range(16):
            lg = wrapper.forward(cur_ids, attention_mask=torch.ones_like(cur_ids), kv_cache=None)
            nt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
            tid = int(nt.item())
            if tid == eos_id:
                break
            seq_nc.append(tid)
            cur_ids = torch.cat([cur_ids, nt], dim=1)
        gen_nocache = tok.decode(seq_nc, skip_special_tokens=True).strip()
        rollout_exact = (gen_cached == gen_nocache)

    # 2. Exact zero-delta identity check after installing LoopDecoupledLinear + InterLoopBridge + loop1_gates
    trainable = wrapper.install_deep_modifications(
        selected_layers=[4, 10, 16],
        rank=16,
        alpha=32.0,
        adapter_mode="loop_decoupled",
        enable_bridge=True,
        bridge_dim=128,
        enable_loop1_gates=True,
        seed=42,
    )
    with torch.inference_mode():
        logits_mod0 = wrapper.forward(ids, attention_mask=mask, kv_cache=None)
        zero_delta_max_abs = float((logits_full.float() - logits_mod0.float()).abs().max().item())
        del logits_full, logits_mod0, logits_cached_last, kv
    torch.cuda.empty_cache()

    # 3. Gradient checkpointing parity check on Loop-0 & Loop-1 adapters (use short 24-token prefix to fit easily!)
    wrapper.train()
    for p in trainable:
        p.grad = None
    wrapper.gradient_checkpointing = False
    loss_nockpt, _ = _compute_trace_nll_and_avg_logp(
        wrapper, tok, [(suite["train"][0].prompt, suite["train"][0].gold_trace, 1.0)], max_target_tokens=32
    )
    loss_nockpt.backward()
    g_nockpt = _flat_grads(trainable).clone()

    for p in trainable:
        p.grad = None
    wrapper.gradient_checkpointing = True
    loss_ckpt, _ = _compute_trace_nll_and_avg_logp(
        wrapper, tok, [(suite["train"][0].prompt, suite["train"][0].gold_trace, 1.0)], max_target_tokens=32
    )
    loss_ckpt.backward()
    g_ckpt = _flat_grads(trainable).clone()
    grad_ckpt_cos = float(F.cosine_similarity(g_nockpt.unsqueeze(0), g_ckpt.unsqueeze(0)).item())
    del g_nockpt, g_ckpt, loss_nockpt, loss_ckpt
    wrapper.uninstall_modifications()
    wrapper.eval()
    wrapper.gradient_checkpointing = False
    torch.cuda.empty_cache()

    # 4. Train-only format & thinking-mode calibration probe (4 items x 5 families = 20 train items!)
    probe_items: List[LogicItem] = []
    for fam in LOGIC_FAMILIES:
        fam_tr = [it for it in suite["train"] if it.family == fam][:4]
        probe_items.extend(fam_tr)

    _, summ_nothink = evaluate_items(wrapper, tok, probe_items, max_new_tokens=192, batch_size=10, disable_thinking=True)
    _, summ_think = evaluate_items(wrapper, tok, probe_items, max_new_tokens=320, batch_size=10, disable_thinking=False)

    receipt = {
        "kv_cache_last_logit_max_abs": kv_max_abs,
        "kv_cache_top1_match": kv_top1_match,
        "kv_cache_16tok_exact_match": rollout_exact,
        "zero_delta_init_max_abs": zero_delta_max_abs,
        "grad_checkpoint_cos": grad_ckpt_cos,
        "train_probe_disable_thinking_192": summ_nothink,
        "train_probe_enable_thinking_320": summ_think,
    }
    _save_json(out_dir / "parity_receipt.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    assert kv_top1_match and rollout_exact, f"KV cache parity failed! {receipt}"
    assert zero_delta_max_abs == 0.0, f"Zero-delta identity failed! {zero_delta_max_abs}"
    assert grad_ckpt_cos > 0.999, f"Grad checkpoint parity failed! {grad_ckpt_cos}"
    del wrapper
    gc.collect()
    torch.cuda.empty_cache()


def run_phase_baseline(args, out_dir: Path) -> None:
    print("=== PHASE: ROUND-0 BASELINE ===", flush=True)
    suite = get_or_freeze_dataset(out_dir)
    wrapper, tok = load_nanbeige43_bf16(args.nanbeige_dir, device="cuda")

    disable_thinking = not args.enable_thinking
    max_tok = args.max_new_tokens
    bsz = args.eval_batch_size

    # Evaluate first 48 train items per family (240 total) for failure discovery + all val, heldout_dev, retention!
    train_probe: List[LogicItem] = []
    for fam in LOGIC_FAMILIES:
        train_probe.extend([it for it in suite["train"] if it.family == fam][:48])

    tr_rows, tr_sum = evaluate_items(wrapper, tok, train_probe, max_new_tokens=max_tok, batch_size=bsz, disable_thinking=disable_thinking)
    print(f"[baseline] train_240: {tr_sum}", flush=True)
    va_rows, va_sum = evaluate_items(wrapper, tok, suite["val"], max_new_tokens=max_tok, batch_size=bsz, disable_thinking=disable_thinking)
    print(f"[baseline] val_160: {va_sum}", flush=True)
    ho_rows, ho_sum = evaluate_items(wrapper, tok, suite["heldout_dev"], max_new_tokens=max_tok, batch_size=bsz, disable_thinking=disable_thinking)
    print(f"[baseline] heldout_320: {ho_sum}", flush=True)
    ret_rows, ret_sum = evaluate_items(wrapper, tok, suite["retention"], max_new_tokens=max_tok, batch_size=bsz, disable_thinking=disable_thinking)
    print(f"[baseline] retention_48: {ret_sum}", flush=True)

    _save_json(out_dir / "preds_base_train.json", tr_rows)
    _save_json(out_dir / "preds_base_val.json", va_rows)
    _save_json(out_dir / "preds_base_heldout.json", ho_rows + ret_rows)
    base_summary = {
        "disable_thinking": disable_thinking,
        "max_new_tokens": max_tok,
        "train_240": tr_sum,
        "val_160": va_sum,
        "heldout_320": ho_sum,
        "retention_48": ret_sum,
    }
    _save_json(out_dir / "baseline_summary.json", base_summary)
    print(json.dumps(base_summary, indent=2), flush=True)
    del wrapper
    gc.collect()
    torch.cuda.empty_cache()


def _five_fold_linear_probe(X: np.ndarray, y: np.ndarray, lam: float = 10.0) -> Tuple[float, float]:
    """5-fold ridge linear classifier accuracy + cosine silhouette score on normalized embeddings."""
    classes = sorted(set(y.tolist()))
    c2i = {c: i for i, c in enumerate(classes)}
    yi = np.array([c2i[c] for c in y], dtype=np.int64)
    n, d = X.shape
    Y_oh = np.eye(len(classes), dtype=np.float32)[yi]
    idx = np.arange(n)
    accs = []
    for f in range(5):
        va = idx[f::5]
        tr = np.setdiff1d(idx, va)
        Xtr, Ytr = X[tr], Y_oh[tr]
        Xva, yva = X[va], yi[va]
        xm = Xtr.mean(axis=0, keepdims=True)
        Xtrc = Xtr - xm
        K = Xtrc @ Xtrc.T + lam * np.eye(len(tr), dtype=np.float32)
        W = Xtrc.T @ np.linalg.solve(K, Ytr)
        pred = ((Xva - xm) @ W).argmax(axis=1)
        accs.append(float((pred == yva).mean()))

    # Cosine silhouette score
    S = X @ X.T
    sil = []
    for i in range(n):
        same = (yi == yi[i])
        same[i] = False
        a = float(1.0 - S[i, same].mean()) if same.any() else 0.0
        b = min(float(1.0 - S[i, yi == c].mean()) for c in range(len(classes)) if c != yi[i])
        sil.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(accs)), float(np.mean(sil))


def run_phase_embed_theta(args, out_dir: Path) -> None:
    print("=== PHASE: MULTI-SCALE EMBEDDING (27B HARRIER + 8B QWEN3) + BPD ATLAS + THETA-1B/200M ===", flush=True)
    suite = get_or_freeze_dataset(out_dir)
    base_tr_rows = _load_json(out_dir / "preds_base_train.json")
    failed_tr_ids = {r["id"] for r in base_tr_rows if not r["correct"]}
    train_id_map = {it.id: it for it in suite["train"]}

    # 1. Prepare all texts for 27B Harrier + 8B Qwen3 embedding
    meta = collect_nanbeige_2d_keys(args.nanbeige_dir, args.theta200m_dir)
    anchor_keys, anchor_lape_pub = load_lape_store_rows(args.theta200m_dir, meta["anchor_rows"])
    anchor_lape_pub_np = F.normalize(anchor_lape_pub, dim=-1).numpy()

    nb_entries = meta["nanbeige_entries"]
    exact_rows = [e["published_row"] for e in nb_entries if e["published_row"] is not None]
    exact_idx_in_nb = [i for i, e in enumerate(nb_entries) if e["published_row"] is not None]
    _, nb_exact_pub = load_lape_store_rows(args.theta200m_dir, exact_rows)
    nb_exact_pub_np = F.normalize(nb_exact_pub, dim=-1).numpy()

    desc_keys = list(LOGIC_TASK_DESCRIPTIONS.keys())
    # All 960 train prompts (so every round's failure clustering has cached 27B & 8B embeddings!)
    all_train_items = suite["train"]

    texts_all: List[str] = []
    # Slice indices
    s_anc = (0, len(anchor_keys))
    texts_all.extend([LAPE_PROMPT + k for k in anchor_keys])
    s_nb = (len(texts_all), len(texts_all) + len(nb_entries))
    texts_all.extend([LAPE_PROMPT + e["canonical"] for e in nb_entries])
    s_desc = (len(texts_all), len(texts_all) + len(desc_keys))
    texts_all.extend([DESC_PROMPT + LOGIC_TASK_DESCRIPTIONS[k] for k in desc_keys])
    s_tr = (len(texts_all), len(texts_all) + len(all_train_items))
    texts_all.extend([DESC_PROMPT + it.prompt for it in all_train_items])

    embed_cache_path = out_dir / "embed_cache.npz"
    if embed_cache_path.is_file():
        print("[embed_theta] Loading cached Harrier-27B + Qwen3-8B embeddings...", flush=True)
        z = np.load(embed_cache_path)
        H27 = z["H27"]
        Q8_full = z["Q8_full"]
        Q8_512 = z["Q8_512"]
        t_h27 = float(z["t_h27"])
        t_q8 = float(z["t_q8"])
    else:
        print(f"[embed_theta] Running Harrier-OSS-v1-27B (27B, 5376d) on {len(texts_all)} texts...", flush=True)
        t0 = time.time()
        H27 = embed_with_harrier27b_gguf(
            args.harrier_gguf, args.llama_server, texts_all, port=18197, ngl=42, batch_size=8
        )
        t_h27 = time.time() - t0
        print(f"[embed_theta] Harrier-27B done: shape={H27.shape} in {t_h27:.1f}s", flush=True)

        print(f"[embed_theta] Running Qwen3-Embedding-8B (8B, 4096d) on {len(texts_all)} texts...", flush=True)
        t1 = time.time()
        Q8_full, Q8_512 = embed_with_qwen3_8b(args.qwen8b_dir, texts_all, batch_size=32, device="cuda")
        t_q8 = time.time() - t1
        print(f"[embed_theta] Qwen3-8B done: shape={Q8_full.shape} in {t_q8:.1f}s", flush=True)
        np.savez_compressed(
            embed_cache_path,
            H27=H27.astype(np.float16),
            Q8_full=Q8_full.astype(np.float16),
            Q8_512=Q8_512.astype(np.float16),
            t_h27=np.array(t_h27),
            t_q8=np.array(t_q8),
        )
        H27 = H27.astype(np.float32)
        Q8_full = Q8_full.astype(np.float32)
        Q8_512 = Q8_512.astype(np.float32)
    H27 = H27.astype(np.float32)
    Q8_full = Q8_full.astype(np.float32)
    Q8_512 = Q8_512.astype(np.float32)

    # Fit held-out cross-encoder Ridge bridges on 512 disjoint calibration anchors!
    W27, b27, lam27, cv27 = fit_cross_encoder_bridge(H27[s_anc[0] : s_anc[1]], anchor_lape_pub_np)
    W8, b8, lam8, cv8 = fit_cross_encoder_bridge(Q8_full[s_anc[0] : s_anc[1]], anchor_lape_pub_np)

    # Audit out-of-sample LAPE cosine alignment on all 98 exact-matched published Nanbeige LAPE rows!
    nb_h27_bridged = apply_bridge(H27[s_nb[0] : s_nb[1]], W27, b27)
    nb_q8_bridged = apply_bridge(Q8_full[s_nb[0] : s_nb[1]], W8, b8)
    nb_q8_native = Q8_512[s_nb[0] : s_nb[1]]

    cos_27b_nb = float((nb_h27_bridged[exact_idx_in_nb] * nb_exact_pub_np).sum(axis=1).mean())
    cos_8b_br_nb = float((nb_q8_bridged[exact_idx_in_nb] * nb_exact_pub_np).sum(axis=1).mean())
    cos_8b_nat_nb = float((nb_q8_native[exact_idx_in_nb] * nb_exact_pub_np).sum(axis=1).mean())

    # Audit 5-class semantic clustering & failure-mode separability: Harrier-27B vs Qwen3-8B!
    tr_h27 = H27[s_tr[0] : s_tr[1]]
    tr_q8 = Q8_full[s_tr[0] : s_tr[1]]
    tr_fams = np.array([it.family for it in all_train_items])
    acc5_27b, sil5_27b = _five_fold_linear_probe(tr_h27, tr_fams)
    acc5_8b, sil5_8b = _five_fold_linear_probe(tr_q8, tr_fams)

    # Round-0 failure-vs-solved linear separability on the 480 evaluated train items!
    eval_idx = [i for i, it in enumerate(all_train_items) if it.id in {r["id"] for r in base_tr_rows}]
    eval_fail_y = np.array([1 if all_train_items[i].id in failed_tr_ids else 0 for i in eval_idx])
    fail_probe_27b, fail_sil_27b = _five_fold_linear_probe(tr_h27[eval_idx], eval_fail_y)
    fail_probe_8b, fail_sil_8b = _five_fold_linear_probe(tr_q8[eval_idx], eval_fail_y)

    # Build failure-enriched logic task descriptions in Theta's 512-dim conditioning space!
    fail_idx = [i for i, it in enumerate(all_train_items) if it.id in failed_tr_ids]
    desc_h27_joint = H27[s_desc[0]]  # joint_logic
    desc_q8_joint = Q8_full[s_desc[0]]
    if fail_idx:
        f_cent_27 = tr_h27[fail_idx].mean(axis=0)
        f_cent_27 /= max(float(np.linalg.norm(f_cent_27)), 1e-12)
        f_cent_8 = tr_q8[fail_idx].mean(axis=0)
        f_cent_8 /= max(float(np.linalg.norm(f_cent_8)), 1e-12)
        comb_27 = 0.70 * desc_h27_joint + 0.30 * f_cent_27
        comb_27 /= max(float(np.linalg.norm(comb_27)), 1e-12)
        comb_8 = 0.70 * desc_q8_joint + 0.30 * f_cent_8
        comb_8 /= max(float(np.linalg.norm(comb_8)), 1e-12)
    else:
        comb_27 = desc_h27_joint
        comb_8 = desc_q8_joint

    desc_27b_512 = apply_bridge(comb_27[None], W27, b27)[0]
    desc_8b_512 = apply_bridge(comb_8[None], W8, b8)[0]
    desc_8b_native_512 = Q8_512[s_desc[0]]
    desc_27b_vs_8b_cos = float(np.dot(desc_27b_512, desc_8b_512))

    embed_audit = {
        "harrier_27b_dim": int(H27.shape[1]),
        "qwen3_8b_dim": int(Q8_full.shape[1]),
        "n_texts_embedded": len(texts_all),
        "harrier_27b_elapsed_s": round(t_h27, 2),
        "qwen3_8b_elapsed_s": round(t_q8, 2),
        "n_calibration_anchors": len(anchor_keys),
        "n_exact_nanbeige_lape_rows": len(exact_idx_in_nb),
        "bridge_27b_best_lambda": lam27,
        "bridge_27b_anchor_5fold_cv_cos": round(cv27, 5),
        "bridge_8b_best_lambda": lam8,
        "bridge_8b_anchor_5fold_cv_cos": round(cv8, 5),
        "nanbeige_heldout98_cos_harrier27b_bridged": round(cos_27b_nb, 5),
        "nanbeige_heldout98_cos_qwen8b_bridged": round(cos_8b_br_nb, 5),
        "nanbeige_heldout98_cos_qwen8b_native512": round(cos_8b_nat_nb, 5),
        "logic_5class_probe_acc_harrier27b": round(acc5_27b, 5),
        "logic_5class_silhouette_harrier27b": round(sil5_27b, 5),
        "logic_5class_probe_acc_qwen8b": round(acc5_8b, 5),
        "logic_5class_silhouette_qwen8b": round(sil5_8b, 5),
        "round0_failure_probe_acc_harrier27b": round(fail_probe_27b, 5),
        "round0_failure_silhouette_harrier27b": round(fail_sil_27b, 5),
        "round0_failure_probe_acc_qwen8b": round(fail_probe_8b, 5),
        "round0_failure_silhouette_qwen8b": round(fail_sil_8b, 5),
        "desc_27b_vs_8b_theta512_cos": round(desc_27b_vs_8b_cos, 5),
    }
    _save_json(out_dir / "embed_audit.json", embed_audit)
    print("[embed_theta] Embed audit:\n" + json.dumps(embed_audit, indent=2), flush=True)

    # 2. Loop-Indexed BPD Attribution & Weight-Tying Loop-Conflict Atlas on Round-0 train failures!
    atlas_path = out_dir / "bpd_atlas_round0.json"
    if atlas_path.is_file():
        atlas0 = _load_json(atlas_path)
    else:
        print("[embed_theta] Computing Round-0 Loop-Indexed BPD Conflict Atlas across all 154 decoder matrices...", flush=True)
        examples_by_fam: Dict[str, List[Tuple[str, str]]] = {fam: [] for fam in LOGIC_FAMILIES}
        for r in base_tr_rows:
            if not r["correct"] and r["family"] in examples_by_fam:
                it = train_id_map[r["id"]]
                examples_by_fam[r["family"]].append((it.prompt, it.gold_trace))
        # Ensure at least 8 examples per family even if base accuracy is high
        for fam in LOGIC_FAMILIES:
            if len(examples_by_fam[fam]) < 8:
                for it in suite["train"]:
                    if it.family == fam and len(examples_by_fam[fam]) < 8:
                        examples_by_fam[fam].append((it.prompt, it.gold_trace))

        wrapper, tok = load_nanbeige43_bf16(args.nanbeige_dir, device="cuda")
        atlas0 = compute_bpd_loop_atlas(
            wrapper, tok, examples_by_fam, max_per_family=10, disable_thinking=not args.enable_thinking
        )
        _save_json(atlas_path, atlas0)
        del wrapper
        gc.collect()
        torch.cuda.empty_cache()

    ranked_layers = [int(x) for x in atlas0["ranked_layers_by_conflict"]]
    top10_layers = sorted(ranked_layers[:10])
    bottom10_layers = sorted(ranked_layers[-10:])
    top2_layers = ranked_layers[:2]
    print(f"[embed_theta] BPD top-10 conflict layers: {top10_layers} | bottom-10: {bottom10_layers}", flush=True)

    # 3. Extract Theta-1B (Harrier-27B & Qwen3-8B) + Theta-200M (Harrier-27B) priors on all 70 BPD-selected matrices!
    priors_pt = out_dir / "theta_priors.pt"
    if not priors_pt.is_file():
        target_keys_70 = [
            f"model.layers.{li}.{'self_attn' if p in ('q_proj','k_proj','v_proj','o_proj') else 'mlp'}.{p}.weight"
            for li in top10_layers
            for p in TARGET_PROJS
        ]
        target_keys_direct_14 = [
            f"model.layers.{li}.{'self_attn' if p in ('q_proj','k_proj','v_proj','o_proj') else 'mlp'}.{p}.weight"
            for li in top2_layers
            for p in TARGET_PROJS
        ]

        lape_27b_map = {e["key"]: torch.from_numpy(nb_h27_bridged[i]) for i, e in enumerate(nb_entries)}
        lape_8b_map = {e["key"]: torch.from_numpy(nb_q8_bridged[i]) for i, e in enumerate(nb_entries)}

        print("[embed_theta] Extracting Theta-1B priors (Harrier-27B bridged) on 70 BPD-conflict matrices...", flush=True)
        bases_1b_27b, _, sum_1b_27b = extract_theta_priors(
            args.theta1b_dir, args.theta200m_dir, args.theta_src, args.nanbeige_dir,
            target_keys_70, lape_27b_map, torch.from_numpy(desc_27b_512),
            rank=16, n_dirs=16, window_tokens=512, device="cuda",
        )
        print("[embed_theta] Extracting Theta-1B priors (Qwen3-8B bridged) on 70 BPD-conflict matrices...", flush=True)
        bases_1b_8b, _, sum_1b_8b = extract_theta_priors(
            args.theta1b_dir, args.theta200m_dir, args.theta_src, args.nanbeige_dir,
            target_keys_70, lape_8b_map, torch.from_numpy(desc_8b_512),
            rank=16, n_dirs=16, window_tokens=512, device="cuda",
        )
        print("[embed_theta] Extracting Theta-200M comparator priors (Harrier-27B bridged)...", flush=True)
        bases_200m_27b, _, sum_200m_27b = extract_theta_priors(
            args.theta200m_dir, args.theta200m_dir, args.theta_src, args.nanbeige_dir,
            target_keys_70, lape_27b_map, torch.from_numpy(desc_27b_512),
            rank=16, n_dirs=16, window_tokens=512, device="cuda",
        )

        # Full-matrix anchored frozen-Theta-1B description shift on top-2 BPD layers (14 matrices, ZERO truncation!)
        print("[embed_theta] Computing full-matrix frozen Theta-1B direct shifts (Harrier-27B & Qwen3-8B)...", flush=True)
        full_d_1b_27b, sum_fd_27b = compute_full_matrix_theta_desc_deltas(
            args.theta1b_dir, args.theta_src, args.nanbeige_dir,
            target_keys_direct_14, lape_27b_map, torch.from_numpy(desc_27b_512), batch_size=8, device="cuda",
        )
        full_d_1b_8b, sum_fd_8b = compute_full_matrix_theta_desc_deltas(
            args.theta1b_dir, args.theta_src, args.nanbeige_dir,
            target_keys_direct_14, lape_8b_map, torch.from_numpy(desc_8b_512), batch_size=8, device="cuda",
        )

        # Measure basis alignment between Harrier-27B vs Qwen3-8B and Theta-1B vs Theta-200M!
        subspace_27_vs_8 = []
        subspace_1b_vs_200m = []
        for k in target_keys_70:
            V27 = F.normalize(bases_1b_27b[k].float(), dim=-1)
            V8 = F.normalize(bases_1b_8b[k].float(), dim=-1)
            V200 = F.normalize(bases_200m_27b[k].float(), dim=-1)
            # Mean squared principal-angle overlap ||V_a V_b^T||_F^2 / r
            subspace_27_vs_8.append(float((V27 @ V8.T).pow(2).sum().item() / V27.shape[0]))
            subspace_1b_vs_200m.append(float((V27 @ V200.T).pow(2).sum().item() / V27.shape[0]))

        torch.save(
            {
                "top10_layers": top10_layers,
                "bottom10_layers": bottom10_layers,
                "top2_layers": top2_layers,
                "bases_1b_27b": bases_1b_27b,
                "bases_1b_8b": bases_1b_8b,
                "bases_200m_27b": bases_200m_27b,
                "full_deltas_1b_27b": full_d_1b_27b,
                "full_deltas_1b_8b": full_d_1b_8b,
                "train_ids": [it.id for it in all_train_items],
            },
            priors_pt,
        )
        _save_json(
            out_dir / "theta_priors_audit.json",
            {
                "top10_layers": top10_layers,
                "bottom10_layers": bottom10_layers,
                "top2_layers": top2_layers,
                "subspace_overlap_1b_27b_vs_8b": round(float(np.mean(subspace_27_vs_8)), 5),
                "subspace_overlap_1b_vs_200m": round(float(np.mean(subspace_1b_vs_200m)), 5),
                "theta1b_harrier27b": sum_1b_27b,
                "theta1b_qwen8b": sum_1b_8b,
                "theta200m_harrier27b": sum_200m_27b,
                "full_delta_1b_27b": sum_fd_27b,
                "full_delta_1b_8b": sum_fd_8b,
            },
        )
        print("[embed_theta] Saved theta_priors.pt & theta_priors_audit.json!", flush=True)


def _train_sft_round(
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    trainable: List[nn.Parameter],
    train_pool: List[Tuple[LogicItem, str, float]],  # (item, target_trace, weight)
    n_steps: int,
    lr: float,
    grad_accum: int = 4,
    batch_size: int = 2,
    disable_thinking: bool = True,
    theta_reg_coeff: float = 1e-3,
    neg_pairs: Optional[Dict[str, str]] = None,
    lagging_families: Optional[set] = None,
    use_pcgrad: bool = False,
    seed: int = 100,
) -> Dict[str, object]:
    """Run one training round with optional Theta-prior trust-region, SimPO wrong-vs-right contrast, & BPD PCGrad."""
    _seed_everything(seed)
    wrapper.train()
    wrapper.gradient_checkpointing = True

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_steps, 1), eta_min=lr * 0.08)

    # Build weighted sampling probabilities
    probs = np.array([max(w, 0.05) for _, _, w in train_pool], dtype=np.float64)
    probs /= probs.sum()

    lag_idx = [i for i, (it, _, _) in enumerate(train_pool) if lagging_families and it.family in lagging_families]
    anc_idx = [i for i, (it, _, _) in enumerate(train_pool) if not lagging_families or it.family not in lagging_families]
    use_split_pcgrad = bool(use_pcgrad and len(lag_idx) >= 4 and len(anc_idx) >= 4)

    lag_probs = np.array([train_pool[i][2] for i in lag_idx], dtype=np.float64) if use_split_pcgrad else None
    anc_probs = np.array([train_pool[i][2] for i in anc_idx], dtype=np.float64) if use_split_pcgrad else None
    if use_split_pcgrad:
        lag_probs /= lag_probs.sum()
        anc_probs /= anc_probs.sum()

    rng = np.random.default_rng(seed)
    losses = []
    contrast_losses = []
    pcgrad_conflicts = 0
    pcgrad_steps = 0
    t0 = time.time()

    def _backward_chunk_with_zero_spill_simpo(chunk_indices, n_sub_denom: float, include_reg: bool) -> Tuple[float, float]:
        """Compute SFT loss + exact SimPO contrastive margin gradient sequentially (never holding 2 graphs on GPU!)."""
        batch = [(train_pool[i][0].prompt, train_pool[i][1], 1.0) for i in chunk_indices]
        neg_items = []
        if neg_pairs:
            for bi, idx_i in enumerate(chunk_indices):
                it = train_pool[idx_i][0]
                if it.id in neg_pairs:
                    neg_items.append((bi, it.prompt, neg_pairs[it.id]))

        # Step A: Measure scalar neg avg_logp in no_grad (0 activation VRAM!)
        neg_lp_vals: Dict[int, float] = {}
        if neg_items:
            with torch.no_grad():
                _, nlp_ng = _compute_trace_nll_and_avg_logp(
                    wrapper, tokenizer, [(p, t, 1.0) for _, p, t in neg_items],
                    disable_thinking=disable_thinking, max_target_tokens=160,
                )
                for (bi, _, _), val in zip(neg_items, nlp_ng):
                    neg_lp_vals[bi] = float(val.item())

        # Step B: Forward + backward on positive batch (includes exact -coeff*beta*s*lp_pos SimPO gradient!)
        loss, pos_lps = _compute_trace_nll_and_avg_logp(
            wrapper, tokenizer, batch, disable_thinking=disable_thinking, max_target_tokens=280
        )
        reg = _theta_prior_reg_loss(wrapper, coeff=theta_reg_coeff) if include_reg else 0.0
        simpo_weights: List[Tuple[str, str, float]] = []
        c_loss_val = 0.0
        pos_margin_term = torch.zeros((), dtype=torch.float32, device=loss.device)
        if neg_items:
            beta, coeff, mrg = 2.0, 0.22, 0.4
            n_neg = float(len(neg_items))
            for bi, pr, nt in neg_items:
                plp_v = float(pos_lps[bi].detach().item())
                nlp_v = neg_lp_vals[bi]
                z_m = beta * (nlp_v - plp_v) + mrg
                c_loss_val += float(coeff * math.log1p(math.exp(min(max(z_m, -20.0), 20.0)))) / n_neg
                sig = 1.0 / (1.0 + math.exp(-min(max(z_m, -20.0), 20.0)))
                w_grad = (coeff * beta * sig) / n_neg
                pos_margin_term = pos_margin_term - w_grad * pos_lps[bi]
                if sig > 0.05:
                    simpo_weights.append((pr, nt, w_grad))
        ((loss + pos_margin_term + reg) / n_sub_denom).backward()
        loss_val = float(loss.item())
        del loss, pos_lps, pos_margin_term

        # Step C: Backward exact +w_grad * lp_neg sequentially one item at a time -> ZERO extra peak VRAM!
        for pr, nt, w_grad in simpo_weights:
            _, nlps = _compute_trace_nll_and_avg_logp(
                wrapper, tokenizer, [(pr, nt, 1.0)], disable_thinking=disable_thinking, max_target_tokens=160
            )
            ((w_grad * nlps[0]) / n_sub_denom).backward()
            del nlps

        return loss_val, c_loss_val

    for step in range(n_steps):
        opt.zero_grad(set_to_none=True)

        if use_split_pcgrad:
            # 1) Accumulate anchor gradient g_anc on leading/non-lagging families
            anc_picks = rng.choice(anc_idx, size=max(batch_size, (grad_accum // 2) * batch_size), replace=True, p=anc_probs)
            n_anc_sub = max(1, len(anc_picks) // batch_size)
            for s in range(0, len(anc_picks), batch_size):
                chunk = anc_picks[s : s + batch_size]
                batch = [(train_pool[i][0].prompt, train_pool[i][1], 1.0) for i in chunk]
                loss, _ = _compute_trace_nll_and_avg_logp(
                    wrapper, tokenizer, batch, disable_thinking=disable_thinking, max_target_tokens=280
                )
                (loss / n_anc_sub).backward()
                del loss
            g_anc = _flat_grads(trainable).clone()
            opt.zero_grad(set_to_none=True)

            # 2) Accumulate lagging-family gradient g_lag (with zero-spill exact SimPO contrast!)
            lag_picks = rng.choice(lag_idx, size=grad_accum * batch_size, replace=True, p=lag_probs)
            lag_loss_val = 0.0
            c_loss_val = 0.0
            n_sub = max(1, len(lag_picks) // batch_size)
            for s in range(0, len(lag_picks), batch_size):
                chunk = lag_picks[s : s + batch_size]
                lv, cv = _backward_chunk_with_zero_spill_simpo(chunk, float(n_sub), include_reg=True)
                lag_loss_val += lv
                c_loss_val += cv
            g_lag = _flat_grads(trainable).clone()

            # 3) BPD Cross-Eval PCGrad conflict projection!
            dot = float(torch.dot(g_lag, g_anc).item())
            pcgrad_steps += 1
            if dot < 0.0:
                pcgrad_conflicts += 1
                g_lag = g_lag - (dot / (float(torch.dot(g_anc, g_anc).item()) + 1e-12)) * g_anc
            g_comb = 0.65 * g_lag + 0.35 * g_anc
            _set_flat_grads(trainable, g_comb)
            losses.append(lag_loss_val / n_sub)
            if c_loss_val > 0.0:
                contrast_losses.append(c_loss_val / n_sub)
        else:
            picks = rng.choice(len(train_pool), size=grad_accum * batch_size, replace=True, p=probs)
            step_loss = 0.0
            c_loss_val = 0.0
            for s in range(0, len(picks), batch_size):
                chunk = picks[s : s + batch_size]
                lv, cv = _backward_chunk_with_zero_spill_simpo(chunk, float(grad_accum), include_reg=True)
                step_loss += lv
                c_loss_val += cv
            losses.append(step_loss / grad_accum)
            if c_loss_val > 0.0:
                contrast_losses.append(c_loss_val / grad_accum)

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sched.step()
        if (step + 1) % 10 == 0 and torch.cuda.is_available() and torch.cuda.memory_reserved() > 12_500_000_000:
            torch.cuda.empty_cache()
        if (step + 1) % 25 == 0 or (step + 1) == n_steps:
            print(
                f"    step {step+1:3d}/{n_steps} | loss={np.mean(losses[-25:]):.4f} | "
                f"lr={sched.get_last_lr()[0]:.2e} | pcgrad_conflicts={pcgrad_conflicts}/{pcgrad_steps} | "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    wrapper.gradient_checkpointing = False
    wrapper.eval()
    del opt, sched
    torch.cuda.empty_cache()
    return {
        "n_steps": n_steps,
        "mean_loss_start": round(float(np.mean(losses[: max(1, len(losses) // 5)])), 4),
        "mean_loss_end": round(float(np.mean(losses[-max(1, len(losses) // 5) :])), 4),
        "mean_contrast_loss": round(float(np.mean(contrast_losses)), 4) if contrast_losses else 0.0,
        "pcgrad_conflicts": pcgrad_conflicts,
        "pcgrad_steps": pcgrad_steps,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _adapter_dose_metrics(wrapper: LoopedNanbeigeWrapper) -> Dict[str, object]:
    n_params = sum(p.numel() for mod in wrapper.adapters.values() for p in list(mod.lora_A) + list(mod.lora_B))
    if wrapper.bridge is not None:
        n_params += sum(p.numel() for p in wrapper.bridge.parameters())
    if wrapper.loop1_attn_gate is not None:
        n_params += wrapper.loop1_attn_gate.numel() + wrapper.loop1_mlp_gate.numel()

    frob_l0 = [mod.delta_frob_norm(0) for mod in wrapper.adapters.values()]
    frob_l1 = [mod.delta_frob_norm(1) if len(mod.lora_A) > 1 else mod.delta_frob_norm(0) for mod in wrapper.adapters.values()]

    # Measure Loop-0 vs Loop-1 adapter divergence on decoupled layers!
    l01_cos = []
    for mod in wrapper.adapters.values():
        if len(mod.lora_A) > 1:
            with torch.no_grad():
                # Exact inner product <B0 A0, B1 A1>_F = tr((B0^T B1)(A1 A0^T))
                B0, A0 = mod.lora_B[0].float(), mod.lora_A[0].float()
                B1, A1 = mod.lora_B[1].float(), mod.lora_A[1].float()
                num = float(((B0.T @ B1) * (A1 @ A0.T).T).sum().item())
                n0 = math.sqrt(max(float(((B0.T @ B0) * (A0 @ A0.T)).sum().item()), 1e-24))
                n1 = math.sqrt(max(float(((B1.T @ B1) * (A1 @ A1.T)).sum().item()), 1e-24))
                if n0 > 1e-8 and n1 > 1e-8:
                    l01_cos.append(max(-1.0, min(1.0, num / (n0 * n1))))

    bridge_gamma = float(wrapper.bridge.gamma.detach().float().abs().mean().item()) if wrapper.bridge is not None else 0.0
    bridge_mlp_frob = float(wrapper.bridge.w_up.weight.detach().float().norm().item()) if wrapper.bridge is not None else 0.0
    gate_attn = wrapper.loop1_attn_gate.detach().float().cpu().tolist() if wrapper.loop1_attn_gate is not None else []
    gate_mlp = wrapper.loop1_mlp_gate.detach().float().cpu().tolist() if wrapper.loop1_mlp_gate is not None else []
    return {
        "trainable_params": int(n_params),
        "total_frob_loop0": round(float(sum(frob_l0)), 4),
        "total_frob_loop1": round(float(sum(frob_l1)), 4),
        "mean_loop0_vs_loop1_delta_cos": round(float(np.mean(l01_cos)), 4) if l01_cos else None,
        "bridge_gamma_mean_abs": round(bridge_gamma, 5),
        "bridge_mlp_up_frob": round(bridge_mlp_frob, 5),
        "loop1_attn_gate_max_abs": round(max((abs(x) for x in gate_attn), default=0.0), 5),
        "loop1_mlp_gate_max_abs": round(max((abs(x) for x in gate_mlp), default=0.0), 5),
    }


def get_or_build_unified_train_traces(
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    suite: Dict[str, List[LogicItem]],
    base_tr_rows: List[Dict[str, object]],
    out_dir: Path,
    disable_thinking: bool,
    max_tok: int,
    eval_bsz: int,
) -> Dict[str, str]:
    """Build unified train-only supervision traces (shared fairly across ALL trained arms!).

    - For prop_deduction & syllogism_fol (where Base already scores 73-77% in its native voice):
      harvest Base's own verified correct CoT traces on train items (strictly train-only!), and fall
      back to our exact locally-computable symbolic proof trace (proof_traces.py) on items Base missed.
    - For bool_circuit, knights_knaves, constraint_order: use our exact locally-computable step-by-step
      symbolic proof traces (proof_traces.py).
    """
    cache_path = out_dir / "unified_train_traces_v2.json"
    if cache_path.is_file():
        return _load_json(cache_path)

    print("[traces] Building unified locally-computable + Base-verified train trace corpus...", flush=True)
    verified_base: Dict[str, str] = {
        r["id"]: r["output"]
        for r in base_tr_rows
        if r["correct"] and r["output"] and "FINAL:" in r["output"].upper() and len(r["output"]) < 950
    }
    # Harvest remaining prop_deduction & syllogism_fol train items with untouched Base model!
    need_harvest = [
        it for it in suite["train"]
        if it.family in ("prop_deduction", "syllogism_fol") and it.id not in verified_base
    ]
    if need_harvest:
        wrapper.uninstall_modifications()
        h_rows, h_sum = evaluate_items(
            wrapper, tokenizer, need_harvest, max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking
        )
        print(f"[traces] Base train harvest on {len(need_harvest)} prop/syl items: {h_sum}", flush=True)
        for r in h_rows:
            if r["correct"] and r["output"] and "FINAL:" in r["output"].upper() and len(r["output"]) < 950:
                verified_base[r["id"]] = r["output"]

    trace_map: Dict[str, str] = {}
    native_cnt = defaultdict(int)
    for it in suite["train"]:
        if it.family in ("prop_deduction", "syllogism_fol") and it.id in verified_base:
            trace_map[it.id] = verified_base[it.id]
            native_cnt[it.family] += 1
        else:
            trace_map[it.id] = build_computable_proof_trace(it)
    print(f"[traces] Unified corpus ready ({len(trace_map)} items; native Base CoTs used: {dict(native_cnt)})", flush=True)
    _save_json(cache_path, trace_map)
    return trace_map


def run_closed_loop_bpd_arm(
    arm_name: str,
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    suite: Dict[str, List[LogicItem]],
    train_trace_map: Dict[str, str],
    selected_layers: Sequence[int],
    theta_bases: Optional[Dict[str, torch.Tensor]],
    train_id_to_emb: Dict[str, np.ndarray],
    base_val_sum: Dict[str, float],
    base_tr_rows: List[Dict[str, object]],
    out_dir: Path,
    disable_thinking: bool,
    max_tok: int,
    eval_bsz: int,
    n_rounds: int = 3,
    seed: int = 2026,
    compute_post_atlas: bool = False,
) -> Dict[str, object]:
    """Run 3-round closed-loop BPD feedback hill-climbing with Loop-Decoupled Theta-init + InterLoopBridge + PCGrad."""
    receipt_path = out_dir / f"arm_{arm_name}.json"
    if receipt_path.is_file():
        print(f"[arms] Skipping already-completed arm {arm_name}", flush=True)
        return _load_json(receipt_path)

    print(f"\n=== ARM: {arm_name} (layers={list(selected_layers)}, rounds={n_rounds}) ===", flush=True)
    wrapper.uninstall_modifications()
    trainable = wrapper.install_deep_modifications(
        selected_layers=selected_layers,
        rank=16,
        alpha=32.0,
        adapter_mode="loop_decoupled",
        enable_bridge=True,
        bridge_dim=128,
        enable_loop1_gates=True,
        theta_bases=theta_bases,
        seed=seed,
    )

    train_items = suite["train"]
    train_by_id = {it.id: it for it in train_items}
    round_logs = []

    best_val_score = float(base_val_sum.get("logic_mean", 0.0))
    best_sd = wrapper.adapter_state_dict()
    cur_val_sum = dict(base_val_sum)
    cur_tr_rows = list(base_tr_rows)

    round_cfg = [
        {"steps": 120, "lr": 1.1e-4, "pcgrad": False, "rej_sample": False},
        {"steps": 90, "lr": 6.0e-5, "pcgrad": True, "rej_sample": True},
        {"steps": 70, "lr": 3.0e-5, "pcgrad": True, "rej_sample": True},
    ][:n_rounds]

    for r_idx, cfg in enumerate(round_cfg, start=1):
        print(f"  [{arm_name}] --- Round {r_idx}/{n_rounds} ---", flush=True)
        failed_ids = {row["id"] for row in cur_tr_rows if not row["correct"]}
        neg_preds = {row["id"]: row["output"] for row in cur_tr_rows if not row["correct"] and row["output"]}

        # Smooth bounded BPD family weighting + 27B/8B failure-density weighting!
        emb_w = compute_embedding_failure_weights(train_items, train_id_to_emb, failed_ids)
        fam_accs = {fam: float(cur_val_sum.get(fam, 0.25)) for fam in LOGIC_FAMILIES}
        ordered_fams = sorted(LOGIC_FAMILIES, key=lambda f: fam_accs[f])
        lagging = set(ordered_fams[:3])

        # STaR rejection-sampled self-verified trace harvesting on hard failures (Rounds 2 & 3!)
        self_verified_traces: Dict[str, str] = {}
        if cfg["rej_sample"] and failed_ids:
            hard_items = [train_by_id[fid] for fid in sorted(failed_ids) if fid in train_by_id][:48]
            if hard_items:
                for temp_seed in (11, 29):
                    cands = wrapper.generate_batched(
                        tokenizer,
                        [it.prompt for it in hard_items],
                        max_new_tokens=max_tok,
                        batch_size=min(16, eval_bsz),
                        use_chat_template=True,
                        disable_thinking=disable_thinking,
                        temperature=0.65,
                        seed=seed + r_idx * 100 + temp_seed,
                    )
                    for it, txt in zip(hard_items, cands):
                        if it.id not in self_verified_traces:
                            if check_answer(it.family, extract_answer(it.family, txt), it.gold):
                                self_verified_traces[it.id] = txt
                print(f"    [STaR rejection-sampling] harvested {len(self_verified_traces)}/{len(hard_items)} self-verified traces!", flush=True)

        pool: List[Tuple[LogicItem, str, float]] = []
        for it in train_items:
            inv_fam = (1.0 / max(fam_accs[it.family], 0.30)) ** 0.65
            ew = min(emb_w.get(it.id, 1.0), 1.8)
            w = inv_fam * ew
            pool.append((it, train_trace_map[it.id], w))
            if it.id in self_verified_traces:
                pool.append((it, self_verified_traces[it.id], w * 1.15))

        train_stats = _train_sft_round(
            wrapper=wrapper,
            tokenizer=tokenizer,
            trainable=trainable,
            train_pool=pool,
            n_steps=cfg["steps"],
            lr=cfg["lr"],
            grad_accum=8,
            batch_size=1,
            disable_thinking=disable_thinking,
            theta_reg_coeff=1.5e-3 if theta_bases else 0.0,
            neg_pairs=neg_preds if r_idx >= 2 else None,
            lagging_families=lagging,
            use_pcgrad=cfg["pcgrad"],
            seed=seed + r_idx * 17,
        )

        # Evaluate on validation set -> accept / rollback gate!
        va_rows, va_sum = evaluate_items(
            wrapper, tokenizer, suite["val"], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking
        )
        new_score = float(va_sum["logic_mean"])
        accepted = new_score >= best_val_score - 0.005
        if accepted:
            best_val_score = max(best_val_score, new_score)
            best_sd = wrapper.adapter_state_dict()
            cur_val_sum = va_sum
        else:
            print(f"    [val gate] ROLLBACK (new={new_score:.4f} < best={best_val_score:.4f})", flush=True)
            wrapper.load_adapter_state_dict(best_sd)

        # Re-evaluate a 240-item train slice before next round so BPD feedback tracks live remaining failures!
        if r_idx < n_rounds:
            tr_slice: List[LogicItem] = []
            for fam in LOGIC_FAMILIES:
                tr_slice.extend([it for it in train_items if it.family == fam][:48])
            cur_tr_rows, tr_live_sum = evaluate_items(
                wrapper, tokenizer, tr_slice, max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking
            )
        else:
            tr_live_sum = {}

        round_logs.append(
            {
                "round": r_idx,
                "train_stats": train_stats,
                "n_star_harvested": len(self_verified_traces),
                "lagging_families": sorted(lagging),
                "val_summary": va_sum,
                "accepted": accepted,
                "train_live_summary": tr_live_sum,
            }
        )
        print(f"  [{arm_name}] Round {r_idx} val={va_sum}", flush=True)

    # Restore best val checkpoint and score untouched heldout_dev + clean_arith_retention!
    wrapper.load_adapter_state_dict(best_sd)
    ho_rows, ho_sum = evaluate_items(
        wrapper, tokenizer, suite["heldout_dev"], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking
    )
    ret_rows, ret_sum = evaluate_items(
        wrapper, tokenizer, suite["retention"], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking
    )
    dose = _adapter_dose_metrics(wrapper)

    # Optional post-hill-climb Loop-Indexed BPD Conflict Atlas (measures how much weight-tying conflict dropped!)
    if compute_post_atlas:
        examples_by_fam = {fam: [(it.prompt, it.gold_trace) for it in suite["train"] if it.family == fam][:10] for fam in LOGIC_FAMILIES}
        post_atlas = compute_bpd_loop_atlas(wrapper, tokenizer, examples_by_fam, max_per_family=10, disable_thinking=disable_thinking)
        _save_json(out_dir / f"bpd_atlas_post_{arm_name}.json", post_atlas)

    torch.save(best_sd, out_dir / f"ckpt_{arm_name}.pt")
    _save_json(out_dir / f"preds_{arm_name}_heldout.json", ho_rows + ret_rows)
    receipt = {
        "arm": arm_name,
        "selected_layers": list(selected_layers),
        "rounds": round_logs,
        "best_val_logic_mean": round(best_val_score, 5),
        "heldout_summary": ho_sum,
        "retention_summary": ret_sum,
        "dose": dose,
    }
    _save_json(receipt_path, receipt)
    print(f"=== DONE ARM {arm_name}: heldout={ho_sum} | retention={ret_sum} ===", flush=True)
    wrapper.uninstall_modifications()
    return receipt


def run_static_control_arm(
    arm_name: str,
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    suite: Dict[str, List[LogicItem]],
    train_trace_map: Dict[str, str],
    selected_layers: Sequence[int],
    adapter_mode: str,
    rank: int,
    n_steps: int,
    out_dir: Path,
    disable_thinking: bool,
    max_tok: int,
    eval_bsz: int,
    seed: int,
) -> Dict[str, object]:
    """Run matched-budget static control (tied_lora_uniform or sham_bpd_bottom_random — NO Theta, NO bridge, NO BPD feedback)."""
    receipt_path = out_dir / f"arm_{arm_name}.json"
    if receipt_path.is_file():
        print(f"[arms] Skipping already-completed arm {arm_name}", flush=True)
        return _load_json(receipt_path)

    print(f"\n=== CONTROL ARM: {arm_name} (mode={adapter_mode}, rank={rank}, layers={list(selected_layers)}) ===", flush=True)
    wrapper.uninstall_modifications()
    trainable = wrapper.install_deep_modifications(
        selected_layers=selected_layers,
        rank=rank,
        alpha=float(rank * 2),
        adapter_mode=adapter_mode,
        enable_bridge=False,
        enable_loop1_gates=False,
        theta_bases=None,
        seed=seed,
    )

    pool = [(it, train_trace_map[it.id], 1.0) for it in suite["train"]]
    train_stats = _train_sft_round(
        wrapper=wrapper,
        tokenizer=tokenizer,
        trainable=trainable,
        train_pool=pool,
        n_steps=n_steps,
        lr=1.0e-4,
        grad_accum=8,
        batch_size=1,
        disable_thinking=disable_thinking,
        theta_reg_coeff=0.0,
        neg_pairs=None,
        lagging_families=None,
        use_pcgrad=False,
        seed=seed,
    )

    _, va_sum = evaluate_items(wrapper, tokenizer, suite["val"], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking)
    ho_rows, ho_sum = evaluate_items(wrapper, tokenizer, suite["heldout_dev"], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking)
    ret_rows, ret_sum = evaluate_items(wrapper, tokenizer, suite["retention"], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking)
    dose = _adapter_dose_metrics(wrapper)

    torch.save(wrapper.adapter_state_dict(), out_dir / f"ckpt_{arm_name}.pt")
    _save_json(out_dir / f"preds_{arm_name}_heldout.json", ho_rows + ret_rows)
    receipt = {
        "arm": arm_name,
        "adapter_mode": adapter_mode,
        "rank": rank,
        "selected_layers": list(selected_layers),
        "train_stats": train_stats,
        "val_summary": va_sum,
        "heldout_summary": ho_sum,
        "retention_summary": ret_sum,
        "dose": dose,
    }
    _save_json(receipt_path, receipt)
    print(f"=== DONE CONTROL {arm_name}: heldout={ho_sum} | retention={ret_sum} ===", flush=True)
    wrapper.uninstall_modifications()
    return receipt


def run_frozen_theta_direct_arm(
    arm_name: str,
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    suite: Dict[str, List[LogicItem]],
    full_deltas: Dict[str, torch.Tensor],
    out_dir: Path,
    disable_thinking: bool,
    max_tok: int,
    eval_bsz: int,
) -> Dict[str, object]:
    """Arm 1: Direct full-matrix anchored frozen Theta-1B description shift W_0 + alpha * (D(z0; desc) - D(z0; null))."""
    receipt_path = out_dir / f"arm_{arm_name}.json"
    if receipt_path.is_file():
        print(f"[arms] Skipping already-completed arm {arm_name}", flush=True)
        return _load_json(receipt_path)

    print(f"\n=== DIRECT FROZEN THETA-1B ARM: {arm_name} ({len(full_deltas)} full matrices) ===", flush=True)
    wrapper.uninstall_modifications()
    alphas = [-0.15, 0.15, 0.35]
    sweep = []
    best_alpha = 0.05
    best_val = -1.0

    for a in alphas:
        backups = wrapper.apply_anchored_deltas(full_deltas, alpha=a)
        _, va_sum = evaluate_items(wrapper, tokenizer, suite["val"], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking)
        wrapper.restore_weights(backups)
        score = float(va_sum["logic_mean"])
        sweep.append({"alpha": a, "val_summary": va_sum})
        print(f"  [{arm_name}] alpha={a:+.2f} -> val_logic_mean={score:.4f}", flush=True)
        if score > best_val:
            best_val = score
            best_alpha = a

    backups = wrapper.apply_anchored_deltas(full_deltas, alpha=best_alpha)
    ho_rows, ho_sum = evaluate_items(wrapper, tokenizer, suite["heldout_dev"], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking)
    ret_rows, ret_sum = evaluate_items(wrapper, tokenizer, suite["retention"], max_new_tokens=max_tok, batch_size=eval_bsz, disable_thinking=disable_thinking)
    wrapper.restore_weights(backups)

    _save_json(out_dir / f"preds_{arm_name}_heldout.json", ho_rows + ret_rows)
    receipt = {
        "arm": arm_name,
        "n_matrices": len(full_deltas),
        "val_sweep": sweep,
        "best_alpha": best_alpha,
        "best_val_logic_mean": round(best_val, 5),
        "heldout_summary": ho_sum,
        "retention_summary": ret_sum,
    }
    _save_json(receipt_path, receipt)
    print(f"=== DONE DIRECT THETA {arm_name} (alpha={best_alpha}): heldout={ho_sum} ===", flush=True)
    return receipt


def run_phase_arms(args, out_dir: Path) -> None:
    print("=== PHASE: EXPERIMENTAL ARMS & CLOSED-LOOP BPD HILL-CLIMBING ===", flush=True)
    suite = get_or_freeze_dataset(out_dir)
    base_sum = _load_json(out_dir / "baseline_summary.json")
    base_tr_rows = _load_json(out_dir / "preds_base_train.json")
    priors = torch.load(out_dir / "theta_priors.pt", map_location="cpu", weights_only=False)
    z = np.load(out_dir / "embed_cache.npz")

    # Reconstruct train prompt embedding lookups for Harrier-27B and Qwen3-8B
    train_ids = priors["train_ids"]
    n_tr = len(train_ids)
    H27_tr = z["H27"][-n_tr:].astype(np.float32)
    Q8_tr = z["Q8_full"][-n_tr:].astype(np.float32)
    emb_27b_map = {tid: H27_tr[i] for i, tid in enumerate(train_ids)}
    emb_8b_map = {tid: Q8_tr[i] for i, tid in enumerate(train_ids)}

    top10_layers = [int(x) for x in priors["top10_layers"]]
    bottom10_layers = [int(x) for x in priors["bottom10_layers"]]
    uniform10_layers = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]

    disable_thinking = not args.enable_thinking
    max_tok = args.max_new_tokens
    eval_bsz = args.eval_batch_size

    wrapper, tok = load_nanbeige43_bf16(args.nanbeige_dir, device="cuda")
    train_trace_map = get_or_build_unified_train_traces(
        wrapper, tok, suite, base_tr_rows, out_dir, disable_thinking, max_tok, eval_bsz
    )

    # Arm 1 (PRIMARY): BPD Top-10 + Theta-1B (Harrier-27B) + Loop-Decoupled + InterLoopBridge + 3-Round Closed-Loop BPD Feedback
    run_closed_loop_bpd_arm(
        "bpd_theta27b_deep_nanbeige",
        wrapper, tok, suite, train_trace_map, top10_layers, priors["bases_1b_27b"], emb_27b_map,
        base_sum["val_160"], base_tr_rows, out_dir, disable_thinking, max_tok, eval_bsz,
        n_rounds=3, seed=20261, compute_post_atlas=True,
    )
    gc.collect(); torch.cuda.empty_cache()

    # Arm 2 (27B vs 8B Embedding Scale Ablation): Identical 3-Round BPD Deep Arm with Qwen3-8B instead of Harrier-27B!
    run_closed_loop_bpd_arm(
        "bpd_theta8b_deep_nanbeige",
        wrapper, tok, suite, train_trace_map, top10_layers, priors["bases_1b_8b"], emb_8b_map,
        base_sum["val_160"], base_tr_rows, out_dir, disable_thinking, max_tok, eval_bsz,
        n_rounds=3, seed=20261, compute_post_atlas=False,
    )
    gc.collect(); torch.cuda.empty_cache()

    # Arm 3 (Matched-Param Standard Tied LoRA Control): rank=32 tied == exact same adapter params as 2x rank=16 decoupled, uniform 10 layers
    run_static_control_arm(
        "tied_lora_uniform",
        wrapper, tok, suite, train_trace_map, uniform10_layers, adapter_mode="tied", rank=32, n_steps=280,
        out_dir=out_dir, disable_thinking=disable_thinking, max_tok=max_tok, eval_bsz=eval_bsz, seed=20261,
    )
    gc.collect(); torch.cuda.empty_cache()

    # Arm 4 (Causal Localization Sham Control): BPD-Bottom 10 layers, random Kaiming init, no bridge, no BPD feedback
    run_static_control_arm(
        "sham_bpd_bottom_random",
        wrapper, tok, suite, train_trace_map, bottom10_layers, adapter_mode="loop_decoupled", rank=16, n_steps=280,
        out_dir=out_dir, disable_thinking=disable_thinking, max_tok=max_tok, eval_bsz=eval_bsz, seed=20261,
    )
    gc.collect(); torch.cuda.empty_cache()

    # Arm 5 (Theta-1B vs Theta-200M Scale Comparator): same 3-round BPD deep arm initialized from Theta-200M-27B
    run_closed_loop_bpd_arm(
        "bpd_theta200m_27b_deep_nanbeige",
        wrapper, tok, suite, train_trace_map, top10_layers, priors["bases_200m_27b"], emb_27b_map,
        base_sum["val_160"], base_tr_rows, out_dir, disable_thinking, max_tok, eval_bsz,
        n_rounds=3, seed=20261, compute_post_atlas=False,
    )
    gc.collect(); torch.cuda.empty_cache()

    # Arms 6a & 6b (Direct Frozen Theta-1B Description Shift): Full-matrix anchored W_0 + alpha * (D(z0;desc) - D(z0;null))
    run_frozen_theta_direct_arm(
        "theta1b_direct_27b", wrapper, tok, suite, priors["full_deltas_1b_27b"], out_dir, disable_thinking, max_tok, eval_bsz
    )
    run_frozen_theta_direct_arm(
        "theta1b_direct_8b", wrapper, tok, suite, priors["full_deltas_1b_8b"], out_dir, disable_thinking, max_tok, eval_bsz
    )

    del wrapper
    gc.collect()
    torch.cuda.empty_cache()


def run_phase_analyze(args, out_dir: Path) -> None:
    print("=== PHASE: STATISTICAL ANALYSIS & EVALMATH STRICT PREFLIGHT ===", flush=True)
    base_ho = _load_json(out_dir / "preds_base_heldout.json")
    sham_path = out_dir / "preds_sham_bpd_bottom_random_heldout.json"
    sham_ho = _load_json(sham_path) if sham_path.is_file() else None

    arm_names = [
        "theta1b_direct_27b",
        "theta1b_direct_8b",
        "tied_lora_uniform",
        "sham_bpd_bottom_random",
        "bpd_theta200m_27b_deep_nanbeige",
        "bpd_theta8b_deep_nanbeige",
        "bpd_theta27b_deep_nanbeige",
        "bpd_theta27b_mole_nanbeige",
        "bpd_theta8b_mole_v2_nanbeige",
        "bpd_theta27b_mole_v2_nanbeige",
    ]
    report: Dict[str, object] = {
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "families": list(LOGIC_FAMILIES),
        "arms": {},
        "head_to_head": {},
        "evalmath": {},
    }
    loaded_preds: Dict[str, List[Dict[str, object]]] = {}
    for arm in arm_names:
        p = out_dir / f"preds_{arm}_heldout.json"
        if not p.is_file():
            continue
        arm_ho = _load_json(p)
        loaded_preds[arm] = arm_ho
        report["arms"][arm] = compare_arm_vs_base(base_ho, arm_ho, LOGIC_FAMILIES)

    # Head-to-head paired comparisons (Primary Deep MoLE v2 27B & 8B, v1, & Single-Adapter vs all controls!)
    for primary in (
        "bpd_theta27b_mole_v2_nanbeige",
        "bpd_theta8b_mole_v2_nanbeige",
        "bpd_theta27b_mole_nanbeige",
        "bpd_theta27b_deep_nanbeige",
    ):
        if primary not in loaded_preds:
            continue
        for comp in (
            "tied_lora_uniform",
            "sham_bpd_bottom_random",
            "bpd_theta8b_deep_nanbeige",
            "bpd_theta200m_27b_deep_nanbeige",
            "bpd_theta27b_deep_nanbeige",
            "bpd_theta27b_mole_nanbeige",
            "bpd_theta8b_mole_v2_nanbeige",
        ):
            if comp != primary and comp in loaded_preds:
                report["head_to_head"][f"{primary}_vs_{comp}"] = compare_arm_vs_base(
                    loaded_preds[comp], loaded_preds[primary], LOGIC_FAMILIES
                )
        report["evalmath"][primary] = run_evalmath_preflight(
            base_ho, loaded_preds[primary], sham_ho, LOGIC_FAMILIES, out_dir, args.evalmath_script, primary
        )
    if "bpd_theta27b_mole_v2_nanbeige" in loaded_preds and "theta1b_direct_8b" in loaded_preds:
        null_tag = "bpd_theta27b_mole_v2_nanbeige_nullsham"
        report["evalmath"][null_tag] = run_evalmath_preflight(
            base_ho,
            loaded_preds["bpd_theta27b_mole_v2_nanbeige"],
            loaded_preds["theta1b_direct_8b"],
            LOGIC_FAMILIES,
            out_dir,
            args.evalmath_script,
            null_tag,
        )
    if "theta1b_direct_27b" in loaded_preds:
        report["evalmath"]["theta1b_direct_27b"] = run_evalmath_preflight(
            base_ho, loaded_preds["theta1b_direct_27b"], sham_ho, LOGIC_FAMILIES, out_dir, args.evalmath_script, "theta1b_direct_27b"
        )

    _save_json(out_dir / "final_analysis.json", report)
    print(json.dumps({k: v["pooled"] for k, v in report["arms"].items()}, indent=2), flush=True)
    headline = "bpd_theta27b_mole_v2_nanbeige" if "bpd_theta27b_mole_v2_nanbeige" in report["arms"] else "bpd_theta27b_deep_nanbeige"
    if headline in report["arms"]:
        print(f"\n=== PRIMARY ARM PER-EVAL ({headline}) ===", flush=True)
        print(json.dumps(report["arms"][headline]["per_eval"], indent=2), flush=True)
        print(f"\n=== EVALMATH STRICT PREFLIGHT ({headline} vs trained sham_bpd_bottom_random) ===", flush=True)
        print(report["evalmath"][headline]["stdout"], flush=True)
    if "bpd_theta27b_mole_v2_nanbeige_nullsham" in report["evalmath"]:
        print("\n=== EVALMATH STRICT PREFLIGHT (bpd_theta27b_mole_v2_nanbeige vs zero-training null sham theta1b_direct_8b) ===", flush=True)
        print(report["evalmath"]["bpd_theta27b_mole_v2_nanbeige_nullsham"]["stdout"], flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="NAN-THETA-02 Campaign Runner")
    ap.add_argument("--phase", required=True, choices=["parity", "baseline", "embed_theta", "arms", "analyze", "all"])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    ap.add_argument("--theta1b-dir", type=Path, default=DEFAULT_THETA1B_DIR)
    ap.add_argument("--theta200m-dir", type=Path, default=DEFAULT_THETA200M_DIR)
    ap.add_argument("--qwen8b-dir", type=Path, default=DEFAULT_QWEN8B_DIR)
    ap.add_argument("--harrier-gguf", type=Path, default=DEFAULT_HARRIER_GGUF)
    ap.add_argument("--llama-server", type=Path, default=DEFAULT_LLAMA_SERVER)
    ap.add_argument("--theta-src", type=Path, default=DEFAULT_THETA_SRC)
    ap.add_argument("--evalmath-script", type=Path, default=DEFAULT_EVALMATH_SCRIPT)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--eval-batch-size", type=int, default=16)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    phases = ["parity", "baseline", "embed_theta", "arms", "analyze"] if args.phase == "all" else [args.phase]
    for ph in phases:
        if ph == "parity":
            run_phase_parity(args, args.out_dir)
        elif ph == "baseline":
            run_phase_baseline(args, args.out_dir)
        elif ph == "embed_theta":
            run_phase_embed_theta(args, args.out_dir)
        elif ph == "arms":
            run_phase_arms(args, args.out_dir)
        elif ph == "analyze":
            run_phase_analyze(args, args.out_dir)


if __name__ == "__main__":
    main()
