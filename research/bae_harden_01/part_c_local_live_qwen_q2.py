#!/usr/bin/env python3
"""BAE-HARDEN-01 Part C: Local Frozen BF16 Live Qualification on Looped Qwen3.5-0.8B (30m_q2_ord).

Executed via VRAMorama (`--vram 3500M --max-commit 92`, zero interruption to `basil-bpd-repl-02`)
after external NDIF (`api.ndif.us`) remained offline (`503: compute backend is reconnecting`) for >55 min
and operator authorized pivoting Part C to local GPU headroom per the BAE-HARDEN-01 compute contract.

Target architecture:
  - Frozen BF16 `30m_q2_ord` (Qwen3.5-0.8B nested-loop `P4 ((A4)^2 B4 M4)^2 C8`, 44 visits,
    probe visits `(11, 15, 19, 35)`, `D = 1024`, `P = 4`, `D_TRAJ = 4096`), SHA-256 verified before & after.
  - Strictly ZERO last-token overwrite confound (fixing #449 WP1):
      * `v2_recurrent` splices at visit `19` and runs LIVE through all 24 remaining visits (`20..43`,
        spanning the ENTIRE second nested outer loop `((A4)^2 B4 M4)` + Coda `C8`)!
      * `v3_coda_exit` splices at visit `35` and runs LIVE through the 8 Coda visits (`36..43`)!
      * C5 independently dissects EVERY visit `v0 (11, 32 rem)`, `v1 (15, 28 rem)`, `v2 (19, 24 rem)`,
        and `v3 (35, 8 rem)`!

Zero-leakage custody:
  - Exact 4-visit backward adjoints harvested STRICTLY on `train_seen` (`144` plays, `72` roots).
    ZERO backward pass on `cal_split`, `eval_seen`, `eval_unseen`, or `eval_decoys`.
  - ALL 21 adversarial observers & shams trained and FROZEN strictly on `train_seen`, writing
    SHA-256 checksums to `receipts/frozen_observers_manifest.json` BEFORE any live eval splice!
  - Exact same fresh root-disjoint Stagecraft/PrimeEnv cohort (`seed_band [998001, 998136]`) with
    seen rules (`S1/S2/S3` Pool A), unseen rule mechanics (`U1/U2/U3` Pool B), label-preserving
    paraphrases, polarity flips, and unrelated Pool-C decoys.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as st_load
from torch.utils.checkpoint import checkpoint as torch_ckpt
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.masking_utils import create_causal_mask

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from adversarial_observers import (  # noqa: E402
    apply_observer,
    build_counterfactual_swap_delta,
    fit_direct_margin_2b,
    fit_looped_bibae,
    fit_margin_plus_pca,
    fit_multipass_topk_sae,
    fit_per_pass_standardizer,
    fit_per_visit_pca,
    fit_trajectory_pca,
    split_evenly,
)
from fresh_stagecraft_primeenv import generate_fresh_harden_cohorts  # noqa: E402
from part_a_cpu_reconstruction import holm_bonferroni, paired_root_stats  # noqa: E402

DEFAULT_CACHE_DIR = Path(os.environ.get("BAE_HARDEN_CACHE_DIR", str(Path(tempfile.gettempdir()) / "bae_harden_01_cache")))
PROBE_VISITS_Q2 = (11, 15, 19, 35)  # 44 visits total (0..43): rem = [32, 28, 24, 8]
STAGE_BLOCKS_24L: dict[str, tuple[int, ...]] = {
    "P4": (0, 1, 2, 3),
    "A4": (4, 5, 6, 7),
    "B4": (8, 9, 10, 11),
    "M4": (12, 13, 14, 15),
    "C8": (16, 17, 18, 19, 20, 21, 22, 23),
}


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_json(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return (round(lo, 5), round(hi, 5))


def build_q2_schedule() -> list[int]:
    """Canonical Q2 nested loop schedule: P4 ((A4)^2 B4 M4)^2 C8 (44 visits)."""
    segs = [("P4",)]
    for _ in range(2):
        segs.extend([("A4",), ("A4",), ("B4",), ("M4",)])
    segs.append(("C8",))
    order: list[int] = []
    for (st,) in segs:
        order.extend(STAGE_BLOCKS_24L[st])
    assert len(order) == 44
    return order


def load_frozen_q2(model_dir: Path, tok_dir: Path, device: str = "cuda") -> tuple[Qwen3_5ForCausalLM, Any, list[int], str]:
    weights_p = model_dir / "model.safetensors"
    cfg_p = model_dir / "config.json"
    w_sha = _sha256_file(weights_p)

    cfg_raw = json.loads(cfg_p.read_text(encoding="utf-8"))
    tcfg_raw = dict(cfg_raw.get("text_config", cfg_raw))
    text_cfg = Qwen3_5TextConfig(**tcfg_raw)
    text_cfg.tie_word_embeddings = True

    with torch.device("meta"):
        backbone = Qwen3_5ForCausalLM(text_cfg)

    raw_sd = st_load(str(weights_p), device="cpu")
    sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith("model.visual.") or k.startswith("mtp."):
            continue
        nk = "model." + k[len("model.language_model."):] if k.startswith("model.language_model.") else k
        sd[nk] = v.clone()
    del raw_sd

    backbone.load_state_dict(sd, strict=False, assign=True)
    del sd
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

    tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
    return backbone, tok, build_q2_schedule(), w_sha


def _build_masks_and_rope(backbone: Qwen3_5ForCausalLM, inputs_embeds: torch.Tensor):
    bsz, seq_len = inputs_embeds.shape[:2]
    cache_pos = torch.arange(seq_len, device=inputs_embeds.device)
    rope_pos = cache_pos.view(1, 1, -1).expand(3, bsz, -1)
    text_pos = cache_pos.view(1, -1).expand(bsz, -1)
    full_mask = create_causal_mask(
        config=backbone.config,
        inputs_embeds=inputs_embeds,
        attention_mask=None,
        cache=None,
        position_ids=text_pos,
    )
    masks = {"full_attention": full_mask, "linear_attention": None}
    pos_emb = backbone.model.rotary_emb(inputs_embeds, rope_pos)
    return masks, pos_emb, text_pos, cache_pos


def _run_seg(
    backbone: Qwen3_5ForCausalLM,
    po: list[int],
    layer_types: list[str],
    v_start: int,
    v_end: int,
    h_in: torch.Tensor,
    masks: dict[str, Any],
    pos_emb: Any,
    text_pos: torch.Tensor,
    cache_pos: torch.Tensor,
    *,
    use_ckpt: bool = False,
) -> torch.Tensor:
    h = h_in
    for vi in range(v_start, v_end + 1):
        phys = po[vi]
        layer = backbone.model.layers[phys]
        lmask = masks[layer_types[phys]]
        if use_ckpt and torch.is_grad_enabled():
            def _fn(x: torch.Tensor, _l: nn.Module = layer, _m: Any = lmask) -> torch.Tensor:
                out = _l(x, position_embeddings=pos_emb, attention_mask=_m, position_ids=text_pos)
                return out[0] if isinstance(out, tuple) else out
            h = torch_ckpt(_fn, h, use_reentrant=False)
        else:
            out = layer(h, position_embeddings=pos_emb, attention_mask=lmask, position_ids=text_pos)
            h = out[0] if isinstance(out, tuple) else out
    return h


def _flatten_cohort_plays(cohorts: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for sp_name, roots in cohorts["splits"].items():
        plays = []
        for r in roots:
            order = ["orig"] if sp_name == "eval_decoys" else (["orig", "polarity_flip", "paraphrase"] if "paraphrase" in r["plays"] else ["orig", "polarity_flip"])
            for pk in order:
                p = r["plays"][pk]
                plays.append({
                    "root_id": r["root_id"],
                    "seed": r["seed"],
                    "split": sp_name,
                    "regime": r["regime"],
                    "rule_seen": r["rule_seen"],
                    "play_kind": pk,
                    "gt_status": p["gt_status"],
                    "gt_label": p["gt_label"],
                    "prompt_sha256": p["prompt_sha256"],
                    "prompt": p["prompt"],
                })
        out[sp_name] = plays
    return out


def _resolve_answer_token_ids(tok: Any) -> tuple[int, int, str]:
    # Prefer leading-space single token (" ACTIVE" / " VOID"), fallback bare if needed
    a_sp = tok.encode(" ACTIVE", add_special_tokens=False)
    v_sp = tok.encode(" VOID", add_special_tokens=False)
    if len(a_sp) == 1 and len(v_sp) == 1:
        return int(a_sp[0]), int(v_sp[0]), "leading_space"
    a_b = tok.encode("ACTIVE", add_special_tokens=False)
    v_b = tok.encode("VOID", add_special_tokens=False)
    return int(a_b[0]), int(v_b[0]), "bare_first_subtoken"


def _dist_metrics_single(
    lg_ref: torch.Tensor,
    p_ref: torch.Tensor,
    lg_sp: torch.Tensor,
    p_sp: torch.Tensor,
    nt_mask: torch.Tensor,
) -> dict[str, float]:
    full_tv = float(0.5 * (p_ref - p_sp).abs().sum().item())
    kl = float((p_ref * (torch.log(p_ref.clamp_min(1e-12)) - torch.log(p_sp.clamp_min(1e-12)))).sum().item())
    p_r_nt = p_ref[nt_mask]
    p_s_nt = p_sp[nt_mask]
    nt_tv = float(0.5 * (p_r_nt - p_s_nt).abs().sum().item())
    p_r_c = p_r_nt / p_r_nt.sum().clamp_min(1e-12)
    p_s_c = p_s_nt / p_s_nt.sum().clamp_min(1e-12)
    nt_cond_tv = float(0.5 * (p_r_c - p_s_c).abs().sum().item())
    nt_lrms = float(torch.sqrt(((lg_ref[nt_mask] - lg_sp[nt_mask]) ** 2).mean()).item())
    return {
        "full_tv": round(full_tv, 6),
        "kl": round(kl, 6),
        "nontarget_tv": round(nt_tv, 6),
        "nontarget_cond_tv": round(nt_cond_tv, 6),
        "nontarget_logit_rms": round(nt_lrms, 6),
    }


def _hash_observer(obs: dict[str, Any]) -> str:
    h = hashlib.sha256()
    h.update(str(obs["kind"]).encode("utf-8"))
    for k in sorted(obs.keys()):
        v = obs[k]
        if isinstance(v, torch.Tensor):
            h.update(k.encode("utf-8"))
            h.update(v.detach().cpu().float().numpy().tobytes())
        elif isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            h.update(k.encode("utf-8"))
            for t in v:
                h.update(t.detach().cpu().float().numpy().tobytes())
        elif isinstance(v, torch.nn.Module):
            for pn, pv in sorted(v.state_dict().items()):
                h.update(pn.encode("utf-8"))
                h.update(pv.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


def run_all_local_live_q2(model_dir: Path, tok_dir: Path, cache_dir: Path) -> None:
    t_total = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA required for local live BF16 Q2 qualification"
    device = "cuda"
    cache_dir.mkdir(parents=True, exist_ok=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    cohorts = generate_fresh_harden_cohorts()
    flat = _flatten_cohort_plays(cohorts)
    backbone, tok, po, w_sha_before = load_frozen_q2(model_dir, tok_dir, device=device)
    layer_types = list(backbone.config.layer_types)
    D = int(backbone.config.hidden_size)
    act_id, void_id, tok_variant = _resolve_answer_token_ids(tok)
    print(f"[Q2 Live] Loaded frozen 30m_q2_ord (D={D}, visits={len(po)}, sha={w_sha_before[:16]}, act={act_id}, void={void_id} [{tok_variant}])", flush=True)

    # =========================================================================
    # STAGE C0: Forward harvest ALL 5 splits + Exact 4-visit adjoints on train_seen ONLY!
    # =========================================================================
    t_c0 = time.perf_counter()
    split_names = ["train_seen", "cal_split", "eval_seen", "eval_unseen", "eval_decoys"]
    split_data: dict[str, dict[str, Any]] = {}
    clean_audit: dict[str, Any] = {}
    identity_max_tv = 0.0

    for sp in split_names:
        plays = flat[sp]
        is_train = (sp == "train_seen")
        H_l, G_l, m_l, top1_l = [], [], [], []
        print(f"[C0] Harvesting `{sp}` ({len(plays)} plays, backward={is_train})...", flush=True)
        for idx, p in enumerate(plays):
            ids = tok(p["prompt"], return_tensors="pt", add_special_tokens=True)["input_ids"].to(device)
            with torch.no_grad():
                embeds = backbone.model.embed_tokens(ids)
                masks, pos_emb, text_pos, cache_pos = _build_masks_and_rope(backbone, embeds)
                h_pre = _run_seg(backbone, po, layer_types, 0, PROBE_VISITS_Q2[0], embeds, masks, pos_emb, text_pos, cache_pos, use_ckpt=False)

            if is_train:
                # Exact 4-visit adjoints via out-of-place leaf perturbations at [11, 15, 19, 35] with checkpointing!
                eps = [torch.nn.Parameter(torch.zeros(1, D, device=device, dtype=torch.bfloat16)) for _ in range(4)]
                hs_p = []
                cur = h_pre.detach()
                for vi, pv in enumerate(PROBE_VISITS_Q2):
                    if vi > 0:
                        cur = _run_seg(backbone, po, layer_types, PROBE_VISITS_Q2[vi - 1] + 1, pv, cur, masks, pos_emb, text_pos, cache_pos, use_ckpt=True)
                    hs_p.append(cur[0, -1].detach().float().cpu())
                    cur = torch.cat([cur[:, :-1, :], cur[:, -1:, :] + eps[vi].unsqueeze(1)], dim=1)
                h_end = _run_seg(backbone, po, layer_types, PROBE_VISITS_Q2[-1] + 1, len(po) - 1, cur, masks, pos_emb, text_pos, cache_pos, use_ckpt=True)
                h_norm = backbone.model.norm(h_end[:, -1:, :])
                logits = backbone.lm_head(h_norm)[0, 0].float()
                margin = logits[act_id] - logits[void_id]
                margin.backward()
                grads = torch.stack([e.grad.detach().squeeze(0).float().cpu() for e in eps], dim=0)  # [4, D]
                G_l.append(grads)
                H_l.append(torch.stack(hs_p, dim=0))
                m_l.append(float(margin.detach().item()))
                top1_l.append(int(logits.detach().argmax().item()))
                del eps, cur, h_end, h_norm, logits, margin
            else:
                with torch.no_grad():
                    hs_p = [h_pre[0, -1].float().cpu()]
                    cur = h_pre
                    for vi in range(1, 4):
                        cur = _run_seg(backbone, po, layer_types, PROBE_VISITS_Q2[vi - 1] + 1, PROBE_VISITS_Q2[vi], cur, masks, pos_emb, text_pos, cache_pos, use_ckpt=False)
                        hs_p.append(cur[0, -1].float().cpu())
                    h_end = _run_seg(backbone, po, layer_types, PROBE_VISITS_Q2[-1] + 1, len(po) - 1, cur, masks, pos_emb, text_pos, cache_pos, use_ckpt=False)
                    logits = backbone.lm_head(backbone.model.norm(h_end[:, -1:, :]))[0, 0].float()
                    # Identity splice parity check on first 4 eval_seen plays!
                    if sp == "eval_seen" and idx < 4:
                        cur_id = h_pre.clone()
                        cur_id[0, -1] = hs_p[0].to(device=device, dtype=cur_id.dtype)
                        h_id = _run_seg(backbone, po, layer_types, PROBE_VISITS_Q2[0] + 1, len(po) - 1, cur_id, masks, pos_emb, text_pos, cache_pos, use_ckpt=False)
                        lg_id = backbone.lm_head(backbone.model.norm(h_id[:, -1:, :]))[0, 0].float()
                        tv_id = float(0.5 * (F.softmax(logits, dim=-1) - F.softmax(lg_id, dim=-1)).abs().sum().item())
                        identity_max_tv = max(identity_max_tv, tv_id)
                H_l.append(torch.stack(hs_p, dim=0))
                m_l.append(float((logits[act_id] - logits[void_id]).item()))
                top1_l.append(int(logits.argmax().item()))

        H_sp = torch.stack(H_l, dim=0)  # [N, 4, D]
        m_sp = torch.tensor(m_l, dtype=torch.float32)
        t1_sp = torch.tensor(top1_l, dtype=torch.long)
        gt_sp = torch.tensor([p["gt_label"] for p in plays], dtype=torch.long)
        pred_sp = (m_sp > 0.0).long()

        by_kind = {}
        for pk in sorted({p["play_kind"] for p in plays}):
            ii = [i for i, p in enumerate(plays) if p["play_kind"] == pk]
            by_kind[pk] = {"n": len(ii), "acc": round(float((pred_sp[ii] == gt_sp[ii]).float().mean()), 5), "mean_abs_margin": round(float(m_sp[ii].abs().mean()), 4)}
        by_reg = {}
        for reg in sorted({p["regime"] for p in plays}):
            ii = [i for i, p in enumerate(plays) if p["regime"] == reg]
            by_reg[reg] = {"n": len(ii), "acc": round(float((pred_sp[ii] == gt_sp[ii]).float().mean()), 5), "mean_abs_margin": round(float(m_sp[ii].abs().mean()), 4)}
        clean_audit[sp] = {
            "n_plays": len(plays),
            "overall_acc": round(float((pred_sp == gt_sp).float().mean()), 5),
            "mean_abs_margin": round(float(m_sp.abs().mean()), 4),
            "top1_is_act_or_void_frac": round(float(((t1_sp == act_id) | (t1_sp == void_id)).float().mean()), 5),
            "by_play_kind": by_kind,
            "by_regime": by_reg,
        }
        split_data[sp] = {"H": H_sp, "margins": m_sp, "gt_labels": gt_sp, "plays": plays}
        if is_train:
            split_data[sp]["L"] = torch.stack(G_l, dim=0)
            assert torch.isfinite(split_data[sp]["L"]).all()

    g_rms = [round(float(split_data["train_seen"]["L"][:, vi].pow(2).mean().sqrt()), 6) for vi in range(4)]
    c0_rec = {
        "schema": "bae-harden-01-part-c0-fresh-harvest-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": "30m_q2_ord (Qwen3.5-0.8B nested P4 ((A4)^2 B4 M4)^2 C8)",
        "execution_backend": "local_rtx5080_vramorama_bf16",
        "ndif_fallback_reason": "api.ndif.us returned 503 compute backend reconnecting for >55 min; operator authorized local GPU pivot",
        "weights_sha256_before": w_sha_before,
        "probe_visits": list(PROBE_VISITS_Q2),
        "token_ids": {"active": act_id, "void": void_id, "variant": tok_variant},
        "eval_backward_performed": False,
        "identity_splice_max_tv": round(identity_max_tv, 8),
        "cohort_manifest_sha256": _sha256_json(cohorts["manifest"]),
        "train_only_adjoint_rms_by_visit": g_rms,
        "clean_model_competence": clean_audit,
        "elapsed_s": round(time.perf_counter() - t_c0, 2),
    }
    (RECEIPTS_DIR / "part_c0_fresh_harvest_manifest.json").write_text(json.dumps(c0_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[C0] DONE in {c0_rec['elapsed_s']}s | acc={ {k: v['overall_acc'] for k, v in clean_audit.items()} } | g_rms={g_rms} | id_tv={identity_max_tv:.2e}", flush=True)

    # =========================================================================
    # STAGE FREEZE: Train & FREEZE ALL 20 observers strictly on train_seen (GPU ~5s!)
    # =========================================================================
    t_frz = time.perf_counter()
    torch.manual_seed(20261231)
    rng = np.random.default_rng(20261231)
    H_tr = split_data["train_seen"]["H"].to(device)  # [144, 4, 1024]
    L_tr = split_data["train_seen"]["L"].to(device)  # [144, 4, 1024]
    M_tr = split_data["train_seen"]["margins"].to(device)
    N_tr = H_tr.shape[0]

    mu_H, sc_H = fit_per_pass_standardizer(H_tr)
    sc_L = torch.sqrt((L_tr**2).mean(dim=(0, 2), keepdim=True)).clamp_min(1e-6)
    Hn_tr = (H_tr - mu_H) / sc_H
    Ln_tr = L_tr / sc_L
    dH_tr_pair = H_tr[1::2] - H_tr[0::2]

    # Sample-level shuffled-visit sham (destroys cross-visit coupling, keeps per-visit marginals exact!)
    Hn_tr_shuf, Ln_tr_shuf, L_tr_shuf = Hn_tr.clone(), Ln_tr.clone(), L_tr.clone()
    for vi in (1, 2, 3):
        perm = torch.tensor(rng.permutation(N_tr), dtype=torch.long, device=device)
        Hn_tr_shuf[:, vi, :] = Hn_tr[perm, vi, :]
        Ln_tr_shuf[:, vi, :] = Ln_tr[perm, vi, :]
        L_tr_shuf[:, vi, :] = L_tr[perm, vi, :]

    # Label/adjoint-permutation sham
    play_signs = torch.tensor(rng.choice([-1.0, 1.0], size=N_tr // 2), dtype=torch.float32, device=device).repeat_interleave(2)
    M_tr_perm = M_tr * play_signs
    Ln_tr_perm = Ln_tr * play_signs.view(N_tr, 1, 1)
    L_tr_perm = L_tr * play_signs.view(N_tr, 1, 1)

    observers: dict[str, dict[str, Any]] = {}
    observers["direct_margin_2B"] = fit_direct_margin_2b(Hn_tr, M_tr, L_tr=L_tr, ridge_alpha=10.0, mode="ridge_margin")
    observers["direct_adjoint_2B"] = fit_direct_margin_2b(Hn_tr, M_tr, L_tr=L_tr, mode="adjoint_mean")
    for b_bytes in (256, 512):
        k_d = b_bytes // 2
        observers[f"pca_traj_{b_bytes}B"] = fit_trajectory_pca(Hn_tr, k_d, lam_g=0.0)
        observers[f"pca_per_visit_{b_bytes}B"] = fit_per_visit_pca(Hn_tr, split_evenly(k_d, 4))
        observers[f"dense_bae_{b_bytes}B"] = fit_trajectory_pca(Hn_tr, k_d, L_tr=L_tr, lam_g=1.0)
        observers[f"margin_plus_pca_{b_bytes}B"] = fit_margin_plus_pca(Hn_tr, M_tr, k_d, Ln_tr=Ln_tr, L_tr=L_tr, ridge_alpha=10.0)

    # LoopedBiBAE: k=32/visit x 4 visits = 128 fp16 = EXACT 256 B! (~111K params)
    observers["looped_bibae_252B"] = fit_looped_bibae(
        Hn_tr, Ln_tr, L_tr, dH_tr_pair, sc_L, k_per_pass=32, steps=450, w_lam=1.5, w_lt=0.5, seed=303
    )
    observers["looped_bibae_nolt_252B"] = fit_looped_bibae(
        Hn_tr, Ln_tr, L_tr, dH_tr_pair, sc_L, k_per_pass=32, steps=450, w_lam=1.5, w_lt=0.0, seed=304
    )
    observers["looped_bibae_unsup_252B"] = fit_looped_bibae(
        Hn_tr, None, None, None, None, k_per_pass=32, steps=450, w_lam=0.0, w_lt=0.0, seed=305
    )

    # Unsupervised & hardened VJP-SAEs (256B k=64=[16,16,16,16], iso-param ~111K shared M=36, eq-active k=128 @ 512B!)
    observers["per_visit_sae_256B"] = fit_multipass_topk_sae(
        Hn_tr, [16, 16, 16, 16], m_atoms=512, shared_across_passes=False, steps=450, seed=6100
    )
    observers["per_visit_sae_512B"] = fit_multipass_topk_sae(
        Hn_tr, [32, 32, 32, 32], m_atoms=512, shared_across_passes=False, steps=450, seed=6101
    )
    observers["vjp_sae_fullrank_256B"] = fit_multipass_topk_sae(
        Hn_tr, [16, 16, 16, 16], m_atoms=512, shared_across_passes=False,
        Ln_tr=Ln_tr, L_tr_raw=L_tr, dH_tr_pair=dH_tr_pair, sc_L=sc_L, steps=450, seed=6200,
    )
    observers["vjp_sae_fullrank_eqactive126_504B"] = fit_multipass_topk_sae(
        Hn_tr, [32, 32, 32, 32], m_atoms=512, shared_across_passes=False,
        Ln_tr=Ln_tr, L_tr_raw=L_tr, dH_tr_pair=dH_tr_pair, sc_L=sc_L, steps=450, seed=6201,
    )
    observers["vjp_sae_isoparam_shared_256B"] = fit_multipass_topk_sae(
        Hn_tr, [16, 16, 16, 16], m_atoms=36, shared_across_passes=True,
        Ln_tr=Ln_tr, L_tr_raw=L_tr, dH_tr_pair=dH_tr_pair, sc_L=sc_L, steps=450, seed=6202,
    )

    # Shams!
    observers["sham_shuffled_visit_bibae_252B"] = fit_looped_bibae(
        Hn_tr_shuf, Ln_tr_shuf, L_tr_shuf, dH_tr_pair, sc_L, k_per_pass=32, steps=450, w_lam=1.5, w_lt=0.5, seed=701
    )
    observers["sham_label_perm_bibae_252B"] = fit_looped_bibae(
        Hn_tr, Ln_tr_perm, L_tr_perm, dH_tr_pair, sc_L, k_per_pass=32, steps=450, w_lam=1.5, w_lt=0.5, seed=702
    )
    observers["sham_label_perm_margin_pca_256B"] = fit_margin_plus_pca(
        Hn_tr, M_tr_perm, 128, Ln_tr=Ln_tr_perm, L_tr=L_tr_perm, ridge_alpha=10.0
    )

    obs_meta = {}
    for nm, obs in observers.items():
        obs_meta[nm] = {
            "kind": obs["kind"],
            "actual_wire_bytes": obs["actual_wire_bytes"],
            "active_dims": obs["k_eff"],
            "params": obs["params"],
            "enc_mflops": obs["enc_mflops"],
            "dec_mflops": obs["dec_mflops"],
            "frozen_sha256": _hash_observer(obs),
        }

    bundle_sha = _sha256_json({k: v["frozen_sha256"] for k, v in obs_meta.items()})
    frz_manifest = {
        "schema": "bae-harden-01-frozen-observers-manifest-v1",
        "frozen_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "trained_strictly_on": "train_seen (144 plays, 72 roots)",
        "eval_or_cal_data_touched": False,
        "elapsed_seconds": round(time.perf_counter() - t_frz, 2),
        "frozen_bundle_sha256": bundle_sha,
        "observers": obs_meta,
    }
    (RECEIPTS_DIR / "frozen_observers_manifest.json").write_text(json.dumps(frz_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[FREEZE] Froze {len(observers)} observers in {frz_manifest['elapsed_seconds']}s (sha={bundle_sha[:16]})", flush=True)

    # Helper: Pre-compute & cache prefix states `h_at_visit[vi]` for any prompt list so live splices are ~10x faster!
    V_vocab = int(backbone.config.vocab_size)
    nt_mask = torch.ones(V_vocab, dtype=torch.bool, device=device)
    nt_mask[act_id] = False
    nt_mask[void_id] = False

    @torch.no_grad()
    def _build_prompt_cache(prompts: list[str]) -> list[dict[str, Any]]:
        """Cache exact clean prefix embeddings & hidden states at all 4 probe visits + clean logits/probs."""
        items = []
        for pr in prompts:
            ids = tok(pr, return_tensors="pt", add_special_tokens=True)["input_ids"].to(device)
            embeds = backbone.model.embed_tokens(ids)
            masks, pos_emb, text_pos, cache_pos = _build_masks_and_rope(backbone, embeds)
            h_visits = []
            cur = _run_seg(backbone, po, layer_types, 0, PROBE_VISITS_Q2[0], embeds, masks, pos_emb, text_pos, cache_pos)
            h_visits.append(cur.cpu())
            for vi in range(1, 4):
                cur = _run_seg(backbone, po, layer_types, PROBE_VISITS_Q2[vi - 1] + 1, PROBE_VISITS_Q2[vi], cur, masks, pos_emb, text_pos, cache_pos)
                h_visits.append(cur.cpu())
            h_end = _run_seg(backbone, po, layer_types, PROBE_VISITS_Q2[-1] + 1, len(po) - 1, cur, masks, pos_emb, text_pos, cache_pos)
            lg_cl = backbone.lm_head(backbone.model.norm(h_end[:, -1:, :]))[0, 0].float().cpu()
            items.append({
                "masks": {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in masks.items()},
                "pos_emb": (pos_emb[0].cpu(), pos_emb[1].cpu()),
                "text_pos": text_pos.cpu(),
                "cache_pos": cache_pos.cpu(),
                "h_visits": h_visits,
                "clean_logits": lg_cl,
                "clean_margin": float((lg_cl[act_id] - lg_cl[void_id]).item()),
            })
        return items

    @torch.no_grad()
    def _live_splice_from_visit(item: dict[str, Any], start_vi: int, vec_last_tok: torch.Tensor) -> torch.Tensor:
        """Replace ONLY last token at `PROBE_VISITS_Q2[start_vi]` and propagate LIVE through remaining visits to logits!"""
        h_in = item["h_visits"][start_vi].to(device).clone()
        h_in[0, -1] = vec_last_tok.to(device=device, dtype=h_in.dtype)
        masks = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in item["masks"].items()}
        pos_emb = (item["pos_emb"][0].to(device), item["pos_emb"][1].to(device))
        text_pos = item["text_pos"].to(device)
        cache_pos = item["cache_pos"].to(device)
        h_end = _run_seg(backbone, po, layer_types, PROBE_VISITS_Q2[start_vi] + 1, len(po) - 1, h_in, masks, pos_emb, text_pos, cache_pos)
        return backbone.lm_head(backbone.model.norm(h_end[:, -1:, :]))[0, 0].float()

    # =========================================================================
    # STAGE C1: Live Recon Splice (`v2` 24-visit recurrent continuation!) + Split-Conformal Coverage
    # =========================================================================
    t_c1 = time.perf_counter()
    c1_splits = ["cal_split", "eval_seen", "eval_unseen"]
    c1_prompts: list[str] = []
    c1_meta: list[dict[str, Any]] = []
    c1_H_l: list[torch.Tensor] = []
    sp_ranges: dict[str, tuple[int, int]] = {}
    for sp in c1_splits:
        d = split_data[sp]
        s0 = len(c1_prompts)
        c1_prompts.extend([p["prompt"] for p in d["plays"]])
        c1_meta.extend(d["plays"])
        c1_H_l.append(d["H"])
        sp_ranges[sp] = (s0, len(c1_prompts))
    H_c1 = torch.cat(c1_H_l, dim=0).to(device)  # [128, 4, 1024]
    Hn_c1 = (H_c1 - mu_H) / sc_H

    print(f"[C1] Caching clean 4-visit states for {len(c1_prompts)} C1 plays...", flush=True)
    c1_cache = _build_prompt_cache(c1_prompts)
    c1_arm_list = [
        "direct_margin_2B", "margin_plus_pca_256B", "pca_traj_256B", "pca_per_visit_256B", "dense_bae_256B",
        "per_visit_sae_256B", "vjp_sae_fullrank_256B", "vjp_sae_isoparam_shared_256B",
        "looped_bibae_252B", "looped_bibae_unsup_252B",
        "per_visit_sae_512B", "pca_per_visit_512B", "pca_traj_512B", "dense_bae_512B", "margin_plus_pca_512B",
    ]
    alpha = 0.10
    cal_s, cal_e = sp_ranges["cal_split"]
    cal_roots = sorted({c1_meta[i]["root_id"] for i in range(cal_s, cal_e)})

    arms_c1_out: dict[str, Any] = {}
    for nm in c1_arm_list:
        _, Hh_n, _ = apply_observer(observers[nm], Hn_c1, quantize_fp16=True)
        H_hat = Hh_n * sc_H + mu_H  # [128, 4, 1024]
        rel_err = (
            ((H_hat - H_c1) ** 2).sum(dim=(1, 2)).sqrt() / (H_c1**2).sum(dim=(1, 2)).sqrt().clamp_min(1e-8)
        ).cpu().tolist()

        # Primary unconfounded live splice: `v2` (visit 19 -> 24 full remaining visits incl. 2nd nested outer loop + Coda!)
        # Secondary readout-adjacent check: `v3` (visit 35 -> 8 Coda visits)
        v2_full_tv, v2_nt_tv, v2_nt_ctv, v2_nt_lrms, v2_kl, v2_mnew = [], [], [], [], [], []
        v3_full_tv = []
        for idx in range(len(c1_prompts)):
            it = c1_cache[idx]
            lg_cl = it["clean_logits"].to(device)
            p_cl = F.softmax(lg_cl, dim=-1)
            lg_v2 = _live_splice_from_visit(it, 2, H_hat[idx, 2])
            p_v2 = F.softmax(lg_v2, dim=-1)
            dm2 = _dist_metrics_single(lg_cl, p_cl, lg_v2, p_v2, nt_mask)
            v2_full_tv.append(dm2["full_tv"])
            v2_nt_tv.append(dm2["nontarget_tv"])
            v2_nt_ctv.append(dm2["nontarget_cond_tv"])
            v2_nt_lrms.append(dm2["nontarget_logit_rms"])
            v2_kl.append(dm2["kl"])
            v2_mnew.append(float((lg_v2[act_id] - lg_v2[void_id]).item()))

            lg_v3 = _live_splice_from_visit(it, 3, H_hat[idx, 3])
            v3_full_tv.append(round(float(0.5 * (p_cl - F.softmax(lg_v3, dim=-1)).abs().sum().item()), 6))

        # Split-conformal calibration STRICTLY on cal_split!
        cal_tv_p = [v2_full_tv[i] for i in range(cal_s, cal_e)]
        cal_err_p = [rel_err[i] for i in range(cal_s, cal_e)]
        cal_sc_p = sorted([t / max(r, 1e-6) for t, r in zip(cal_tv_p, cal_err_p)])
        idx_p = min(len(cal_sc_p) - 1, math.ceil((len(cal_sc_p) + 1) * (1.0 - alpha)) - 1)
        q_play_norm = float(cal_sc_p[idx_p])
        q_play_const = float(sorted(cal_tv_p)[idx_p])

        cal_r_sc, cal_r_tv = [], []
        for rid in cal_roots:
            ii = [i for i in range(cal_s, cal_e) if c1_meta[i]["root_id"] == rid]
            rtv = float(np.mean([v2_full_tv[i] for i in ii]))
            rerr = float(np.mean([rel_err[i] for i in ii]))
            cal_r_tv.append(rtv)
            cal_r_sc.append(rtv / max(rerr, 1e-6))
        cal_r_sc.sort(); cal_r_tv.sort()
        idx_r = min(len(cal_r_sc) - 1, math.ceil((len(cal_r_sc) + 1) * (1.0 - alpha)) - 1)
        q_root_norm = float(cal_r_sc[idx_r])
        q_root_const = float(cal_r_tv[idx_r])

        sp_summaries = {}
        for sp in c1_splits:
            s0, s1 = sp_ranges[sp]
            tvs = v2_full_tv[s0:s1]
            rids = []
            for i in range(s0, s1):
                if c1_meta[i]["root_id"] not in rids:
                    rids.append(c1_meta[i]["root_id"])
            per_root = []
            rc_norm, rc_const, ub_vals = 0, 0, []
            for rid in rids:
                ii = [i for i in range(s0, s1) if c1_meta[i]["root_id"] == rid]
                rtv = float(np.mean([v2_full_tv[i] for i in ii]))
                rnt = float(np.mean([v2_nt_tv[i] for i in ii]))
                rerr = float(np.mean([rel_err[i] for i in ii]))
                ub = q_root_norm * rerr
                hn = int(rtv <= ub + 1e-12)
                hc = int(rtv <= q_root_const + 1e-12)
                rc_norm += hn; rc_const += hc; ub_vals.append(ub)
                per_root.append({
                    "root_id": rid,
                    "regime": c1_meta[ii[0]]["regime"],
                    "tv_mean": round(rtv, 6),
                    "v3_coda_tv_mean": round(float(np.mean([v3_full_tv[i] for i in ii])), 6),
                    "nontarget_tv_mean": round(rnt, 6),
                    "rel_l2_err": round(rerr, 6),
                    "conformal_ub_norm": round(ub, 6),
                    "covered_norm": bool(hn),
                })
            pc_norm = sum(1 for i in range(s0, s1) if v2_full_tv[i] <= q_play_norm * rel_err[i] + 1e-12)
            pc_const = sum(1 for i in range(s0, s1) if v2_full_tv[i] <= q_play_const + 1e-12)
            dms = [abs(v2_mnew[i] - c1_cache[i]["clean_margin"]) for i in range(s0, s1)]
            pres = [1.0 if ((v2_mnew[i] > 0.0) == (c1_cache[i]["clean_margin"] > 0.0)) else 0.0 for i in range(s0, s1)]
            sp_summaries[sp] = {
                "n_roots": len(rids),
                "n_plays": s1 - s0,
                "tv_mean": round(float(np.mean(tvs)), 6),
                "v3_coda_tv_mean": round(float(np.mean(v3_full_tv[s0:s1])), 6),
                "tv_p95": round(float(np.percentile(tvs, 95)), 6),
                "nontarget_tv_mean": round(float(np.mean(v2_nt_tv[s0:s1])), 6),
                "nontarget_cond_tv_mean": round(float(np.mean(v2_nt_ctv[s0:s1])), 6),
                "nontarget_logit_rms_mean": round(float(np.mean(v2_nt_lrms[s0:s1])), 6),
                "kl_mean": round(float(np.mean(v2_kl[s0:s1])), 6),
                "abs_dmargin_mean": round(float(np.mean(dms)), 5),
                "verdict_preservation": round(float(np.mean(pres)), 5),
                "rel_l2_err_mean": round(float(np.mean(rel_err[s0:s1])), 5),
                "split_conformal_alpha010": {
                    "root_level_norm_coverage": round(rc_norm / len(rids), 5),
                    "root_level_norm_ci95": list(_clopper_pearson(rc_norm, len(rids))),
                    "root_level_norm_mean_ub": round(float(np.mean(ub_vals)), 6),
                    "root_level_const_coverage": round(rc_const / len(rids), 5),
                    "play_level_norm_coverage": round(pc_norm / (s1 - s0), 5),
                    "play_level_norm_ci95": list(_clopper_pearson(pc_norm, s1 - s0)),
                    "play_level_const_coverage": round(pc_const / (s1 - s0), 5),
                },
                "per_root": per_root,
            }
        arms_c1_out[nm] = {**obs_meta[nm], "wire_bytes": obs_meta[nm]["actual_wire_bytes"], **sp_summaries}
        print(
            f"  [C1] {nm:30s} | seen TV(v2/v3)={sp_summaries['eval_seen']['tv_mean']:.5f}/{sp_summaries['eval_seen']['v3_coda_tv_mean']:.5f} "
            f"cov={sp_summaries['eval_seen']['split_conformal_alpha010']['root_level_norm_coverage']*100:.0f}% | "
            f"unseen TV(v2/v3)={sp_summaries['eval_unseen']['tv_mean']:.5f}/{sp_summaries['eval_unseen']['v3_coda_tv_mean']:.5f} "
            f"cov={sp_summaries['eval_unseen']['split_conformal_alpha010']['root_level_norm_coverage']*100:.0f}%",
            flush=True,
        )

    c1_pairs = [
        ("pca_traj_256B_vs_per_visit_sae_256B", "pca_traj_256B", "per_visit_sae_256B"),
        ("dense_bae_256B_vs_pca_traj_256B", "dense_bae_256B", "pca_traj_256B"),
        ("margin_plus_pca_256B_vs_pca_traj_256B", "margin_plus_pca_256B", "pca_traj_256B"),
        ("looped_bibae_252B_vs_pca_traj_256B", "looped_bibae_252B", "pca_traj_256B"),
        ("looped_bibae_252B_vs_vjp_sae_fullrank_256B", "looped_bibae_252B", "vjp_sae_fullrank_256B"),
        ("looped_bibae_252B_vs_margin_plus_pca_256B", "looped_bibae_252B", "margin_plus_pca_256B"),
        ("pca_per_visit_512B_vs_per_visit_sae_512B", "pca_per_visit_512B", "per_visit_sae_512B"),
    ]
    c1_contrasts = {}
    for sp in ("eval_seen", "eval_unseen"):
        sc_m = {}
        for lbl, a_nm, b_nm in c1_pairs:
            sc_m[lbl] = paired_root_stats(
                [r["tv_mean"] for r in arms_c1_out[a_nm][sp]["per_root"]],
                [r["tv_mean"] for r in arms_c1_out[b_nm][sp]["per_root"]],
            )
        hp = holm_bonferroni({k: v["wilcoxon_p"] for k, v in sc_m.items()})
        for k in sc_m:
            sc_m[k]["holm_p"] = hp[k]
        c1_contrasts[sp] = sc_m

    c1_rec = {
        "schema": "bae-harden-01-part-c1-live-recon-coverage-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": c0_rec["model_id"],
        "primary_splice_site": "v2 (visit 19 -> 24 live remaining visits incl. 2nd nested outer loop + Coda; zero last-token overwrite!)",
        "secondary_splice_site": "v3 (visit 35 -> 8 live Coda visits)",
        "live_transformer_forward_splices": True,
        "test_time_backward_used": False,
        "elapsed_s": round(time.perf_counter() - t_c1, 2),
        "arms": arms_c1_out,
        "paired_root_contrasts_tv": c1_contrasts,
    }
    (RECEIPTS_DIR / "part_c_ndif_live_c1_recon_and_coverage.json").write_text(json.dumps(c1_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[C1] DONE in {c1_rec['elapsed_s']}s", flush=True)
    del c1_cache; gc.collect(); torch.cuda.empty_cache()

    # =========================================================================
    # STAGE C2 + C3 + C4: Live Counterfactual Flips, Paraphrases & Decoys!
    # Primary: `v2` recurrent continuation (24 live visits!); Secondary: `v3` Coda exit!
    # =========================================================================
    t_c2 = time.perf_counter()

    def _split_by_kind(sp_name: str):
        d = split_data[sp_name]
        out = {}
        for pk in ("orig", "polarity_flip", "paraphrase"):
            ii = [i for i, p in enumerate(d["plays"]) if p["play_kind"] == pk]
            if ii:
                out[pk] = ([d["plays"][i] for i in ii], d["H"][ii], d["margins"][ii])
        return out

    ev_s, ev_u, dec = _split_by_kind("eval_seen"), _split_by_kind("eval_unseen"), _split_by_kind("eval_decoys")["orig"]
    int_prompts, int_meta, Hs_l, Ht_l, Ha_l = [], [], [], [], []

    for task_lbl, ev_d in (("C2_seen_flip", ev_s), ("C2_unseen_flip", ev_u)):
        for r_i in range(16):
            po_p, Ho, mo = ev_d["orig"][0][r_i], ev_d["orig"][1][r_i], float(ev_d["orig"][2][r_i])
            pf_p, Hf, mf = ev_d["polarity_flip"][0][r_i], ev_d["polarity_flip"][1][r_i], float(ev_d["polarity_flip"][2][r_i])
            int_prompts.append(po_p["prompt"]); Hs_l.append(Ho); Ht_l.append(Hf); Ha_l.append(Ho)
            int_meta.append({"task": task_lbl, "root_id": po_p["root_id"], "regime": po_p["regime"], "src_clean_m": mo, "tgt_clean_m": mf})
            int_prompts.append(pf_p["prompt"]); Hs_l.append(Hf); Ht_l.append(Ho); Ha_l.append(Hf)
            int_meta.append({"task": task_lbl, "root_id": po_p["root_id"], "regime": po_p["regime"], "src_clean_m": mf, "tgt_clean_m": mo})

    for task_lbl, ev_d in (("C3_seen_paraphrase", ev_s), ("C3_unseen_paraphrase", ev_u)):
        for r_i in range(16):
            po_p, Ho, mo = ev_d["orig"][0][r_i], ev_d["orig"][1][r_i], float(ev_d["orig"][2][r_i])
            pp_p, Hp, mp = ev_d["paraphrase"][0][r_i], ev_d["paraphrase"][1][r_i], float(ev_d["paraphrase"][2][r_i])
            int_prompts.append(po_p["prompt"]); Hs_l.append(Ho); Ht_l.append(Hp); Ha_l.append(Ho)
            int_meta.append({"task": task_lbl, "root_id": po_p["root_id"], "regime": po_p["regime"], "src_clean_m": mo, "tgt_clean_m": mp})

    for r_i in range(16):
        pd_p, Hd, md = dec[0][r_i], dec[1][r_i], float(dec[2][r_i])
        po_p, Ho = ev_s["orig"][0][r_i], ev_s["orig"][1][r_i]
        pf_p, Hf = ev_s["polarity_flip"][0][r_i], ev_s["polarity_flip"][1][r_i]
        hs, ht = (Ho, Hf) if (po_p["gt_label"] == pd_p["gt_label"]) else (Hf, Ho)
        int_prompts.append(pd_p["prompt"]); Hs_l.append(hs); Ht_l.append(ht); Ha_l.append(Hd)
        int_meta.append({"task": "C4_decoys", "root_id": pd_p["root_id"], "regime": pd_p["regime"], "src_clean_m": md, "tgt_clean_m": md})

    H_src = torch.stack(Hs_l, dim=0).to(device)
    H_tgt = torch.stack(Ht_l, dim=0).to(device)
    H_app = torch.stack(Ha_l, dim=0).to(device)
    Hn_src = (H_src - mu_H) / sc_H
    Hn_tgt = (H_tgt - mu_H) / sc_H

    print(f"[C234] Caching clean 4-visit states for {len(int_prompts)} intervention plays...", flush=True)
    int_cache = _build_prompt_cache(int_prompts)

    # Pre-compute live full_state_swap_ceiling reference logits at v2 (recurrent) AND v3 (coda exit) on C2 (0..63)!
    ff_logits_v2, ff_probs_v2, ff_margins_v2 = [], [], []
    ff_logits_v3, ff_probs_v3, ff_margins_v3 = [], [], []
    for idx in range(64):
        it = int_cache[idx]
        lg2 = _live_splice_from_visit(it, 2, H_tgt[idx, 2])
        ff_logits_v2.append(lg2.cpu()); ff_probs_v2.append(F.softmax(lg2, dim=-1).cpu()); ff_margins_v2.append(float((lg2[act_id] - lg2[void_id]).item()))
        lg3 = _live_splice_from_visit(it, 3, H_tgt[idx, 3])
        ff_logits_v3.append(lg3.cpu()); ff_probs_v3.append(F.softmax(lg3, dim=-1).cpu()); ff_margins_v3.append(float((lg3[act_id] - lg3[void_id]).item()))

    specs: list[tuple[str, str | None, int | None]] = [
        ("full_state_swap_ceiling", None, None),
        ("direct_margin_2B__full", "direct_margin_2B", None),
        ("direct_adjoint_2B__full", "direct_adjoint_2B", None),
        ("margin_plus_pca_256B__k8", "margin_plus_pca_256B", 8),
        ("margin_plus_pca_256B__full", "margin_plus_pca_256B", None),
        ("looped_bibae_252B__k8", "looped_bibae_252B", 8),
        ("looped_bibae_252B__full", "looped_bibae_252B", None),
        ("looped_bibae_nolt_252B__k8", "looped_bibae_nolt_252B", 8),
        ("looped_bibae_unsup_252B__k8", "looped_bibae_unsup_252B", 8),
        ("vjp_sae_fullrank_256B__k8", "vjp_sae_fullrank_256B", 8),
        ("vjp_sae_fullrank_256B__full", "vjp_sae_fullrank_256B", None),
        ("vjp_sae_isoparam_shared_256B__k8", "vjp_sae_isoparam_shared_256B", 8),
        ("vjp_sae_fullrank_eqactive126_504B__k8", "vjp_sae_fullrank_eqactive126_504B", 8),
        ("per_visit_sae_256B__k8", "per_visit_sae_256B", 8),
        ("pca_traj_256B__k8", "pca_traj_256B", 8),
        ("dense_bae_256B__k8", "dense_bae_256B", 8),
        ("sham_shuffled_visit_bibae_252B__k8", "sham_shuffled_visit_bibae_252B", 8),
        ("sham_label_perm_bibae_252B__k8", "sham_label_perm_bibae_252B", 8),
        ("sham_label_perm_margin_pca_256B__k8", "sham_label_perm_margin_pca_256B", 8),
    ]

    arms_c2_out: dict[str, Any] = {}
    for arm_key, obs_nm, k_sw in specs:
        if obs_nm is None:
            dH = H_tgt - H_src
        else:
            dH, _, _ = build_counterfactual_swap_delta(observers[obs_nm], Hn_src, Hn_tgt, sc_H, sc_L, k_swap=k_sw)
        H_new = H_app + dH

        pe_s = [float((dH[:32, vi, :] ** 2).sum().item()) for vi in range(4)]
        pe_u = [float((dH[32:64, vi, :] ** 2).sum().item()) for vi in range(4)]

        # Run LIVE v3 (readout-adjacent exit) AND LIVE v2 (24-visit recurrent continuation!)
        # Primary reporting uses `v3` vs `v2` BOTH stored cleanly — wait: which visit site has the higher full-state flip ceiling?
        # Check BOTH live! Primary metric in C2 uses `v2_recurrent` if v2 ceiling >= 50%, else we report BOTH side by side!
        m_v2, m_v3 = [], []
        vc_v2, vf_v2, vf_v3 = [], [], []
        for idx in range(len(int_prompts)):
            it = int_cache[idx]
            lg_cl = it["clean_logits"].to(device)
            p_cl = F.softmax(lg_cl, dim=-1)
            lg2 = _live_splice_from_visit(it, 2, H_new[idx, 2])
            p2 = F.softmax(lg2, dim=-1)
            m_v2.append(float((lg2[act_id] - lg2[void_id]).item()))
            vc_v2.append(_dist_metrics_single(lg_cl, p_cl, lg2, p2, nt_mask))
            if idx < 64:
                vf_v2.append(_dist_metrics_single(ff_logits_v2[idx].to(device), ff_probs_v2[idx].to(device), lg2, p2, nt_mask))
                lg3 = _live_splice_from_visit(it, 3, H_new[idx, 3])
                p3 = F.softmax(lg3, dim=-1)
                m_v3.append(float((lg3[act_id] - lg3[void_id]).item()))
                vf_v3.append(_dist_metrics_single(ff_logits_v3[idx].to(device), ff_probs_v3[idx].to(device), lg3, p3, nt_mask))

        def _score_c2(s0: int, s1: int, m_arr: list[float], ff_m: list[float], vf_arr: list[dict[str, float]]) -> dict[str, Any]:
            per_root = []
            tv_l, nt_l, ntl_l, nerr_l, rec_l, fl_l, dm_l = [], [], [], [], [], [], []
            for r_i in range(s0, s1, 2):
                rtv, rnt, rnerr, rrec, rfl, rdm = [], [], [], [], [], []
                for idx in (r_i, r_i + 1):
                    m0, mf, mn = int_cache[idx]["clean_margin"], ff_m[idx], m_arr[idx]
                    sgn = 1.0 if (mf - m0) >= 0.0 else -1.0
                    den = max(abs(mf - m0), 0.25)
                    nerr = abs(mn - mf) / den
                    rec = (sgn * (mn - m0)) / den
                    fl = 1.0 if ((mn > 0.0) == (mf > 0.0) and (m0 > 0.0) != (mf > 0.0)) else 0.0
                    rtv.append(vf_arr[idx]["full_tv"]); rnt.append(vf_arr[idx]["nontarget_tv"])
                    rnerr.append(nerr); rrec.append(rec); rfl.append(fl); rdm.append(abs(mn - m0))
                    tv_l.append(vf_arr[idx]["full_tv"]); nt_l.append(vf_arr[idx]["nontarget_tv"])
                    ntl_l.append(vf_arr[idx]["nontarget_logit_rms"]); nerr_l.append(nerr)
                    rec_l.append(rec); fl_l.append(fl); dm_l.append(abs(mn - m0))
                per_root.append({
                    "root_id": int_meta[r_i]["root_id"],
                    "regime": int_meta[r_i]["regime"],
                    "tv_vs_full_flip": round(float(np.mean(rtv)), 6),
                    "nontarget_tv_vs_full_flip": round(float(np.mean(rnt)), 6),
                    "norm_live_intervention_error": round(float(np.mean(rnerr)), 6),
                    "margin_recovery_vs_full_flip": round(float(np.mean(rrec)), 6),
                    "verdict_flip": round(float(np.mean(rfl)), 4),
                    "abs_dmargin": round(float(np.mean(rdm)), 5),
                })
            return {
                "n_roots": len(per_root),
                "n_directed_plays": s1 - s0,
                "full_vocab_tv_vs_full_flip_mean": round(float(np.mean(tv_l)), 6),
                "nontarget_tv_vs_full_flip_mean": round(float(np.mean(nt_l)), 6),
                "nontarget_logit_rms_vs_full_flip_mean": round(float(np.mean(ntl_l)), 6),
                "norm_live_intervention_error_mean": round(float(np.mean(nerr_l)), 5),
                "margin_recovery_vs_full_flip_mean": round(float(np.mean(rec_l)), 5),
                "verdict_flip_rate": round(float(np.mean(fl_l)), 5),
                "mean_abs_dmargin": round(float(np.mean(dm_l)), 5),
                "per_root": per_root,
            }

        def _score_null(s0: int, s1: int) -> dict[str, Any]:
            per_root = []
            tv_l, nt_l, ntl_l, dm_l, fl_l = [], [], [], [], []
            for idx in range(s0, s1):
                m0, mn = int_cache[idx]["clean_margin"], m_v2[idx]
                fl = 1.0 if ((mn > 0.0) != (m0 > 0.0)) else 0.0
                dm = abs(mn - m0)
                tv_l.append(vc_v2[idx]["full_tv"]); nt_l.append(vc_v2[idx]["nontarget_tv"])
                ntl_l.append(vc_v2[idx]["nontarget_logit_rms"]); dm_l.append(dm); fl_l.append(fl)
                per_root.append({
                    "root_id": int_meta[idx]["root_id"],
                    "regime": int_meta[idx]["regime"],
                    "tv_vs_clean": vc_v2[idx]["full_tv"],
                    "nontarget_tv_vs_clean": vc_v2[idx]["nontarget_tv"],
                    "nontarget_logit_rms_vs_clean": vc_v2[idx]["nontarget_logit_rms"],
                    "abs_dmargin": round(dm, 5),
                    "spurious_verdict_flip": bool(fl > 0.5),
                })
            return {
                "n_roots": len(per_root),
                "spurious_verdict_flip_rate": round(float(np.mean(fl_l)), 5),
                "mean_abs_dmargin": round(float(np.mean(dm_l)), 5),
                "full_vocab_tv_vs_clean_mean": round(float(np.mean(tv_l)), 6),
                "nontarget_tv_vs_clean_mean": round(float(np.mean(nt_l)), 6),
                "nontarget_logit_rms_vs_clean_mean": round(float(np.mean(ntl_l)), 6),
                "per_root": per_root,
            }

        c2_s = _score_c2(0, 32, m_v2, ff_margins_v2, vf_v2)
        c2_u = _score_c2(32, 64, m_v2, ff_margins_v2, vf_v2)
        c2_s_v3 = _score_c2(0, 32, m_v3, ff_margins_v3, vf_v3)
        c2_u_v3 = _score_c2(32, 64, m_v3, ff_margins_v3, vf_v3)
        c3_s = _score_null(64, 80)
        c3_u = _score_null(80, 96)
        c4_d = _score_null(96, 112)

        arms_c2_out[arm_key] = {
            "observer_name": obs_nm or "full_state_ceiling",
            "k_swap": k_sw if k_sw is not None else "full",
            "wire_bytes": obs_meta[obs_nm]["actual_wire_bytes"] if obs_nm else 8192,
            "active_dims": obs_meta[obs_nm]["active_dims"] if obs_nm else 4096,
            "params": obs_meta[obs_nm]["params"] if obs_nm else 0,
            "seen_flip_pass_energy_fracs": [round(x / (sum(pe_s) + 1e-12), 4) for x in pe_s],
            "unseen_flip_pass_energy_fracs": [round(x / (sum(pe_u) + 1e-12), 4) for x in pe_u],
            "C2_seen_flip": c2_s,
            "C2_unseen_flip": c2_u,
            "C2_seen_flip_v3_coda": c2_s_v3,
            "C2_unseen_flip_v3_coda": c2_u_v3,
            "C3_seen_paraphrase": c3_s,
            "C3_unseen_paraphrase": c3_u,
            "C4_decoys": c4_d,
            "false_causal_attribution_ratios": {
                "seen_para_over_flip_dm": round(c3_s["mean_abs_dmargin"] / max(c2_s["mean_abs_dmargin"], 1e-4), 4),
                "unseen_para_over_flip_dm": round(c3_u["mean_abs_dmargin"] / max(c2_u["mean_abs_dmargin"], 1e-4), 4),
                "decoy_over_seen_flip_dm": round(c4_d["mean_abs_dmargin"] / max(c2_s["mean_abs_dmargin"], 1e-4), 4),
            },
        }
        print(
            f"  [C234] {arm_key:38s} | S err={c2_s['norm_live_intervention_error_mean']:.3f} fl={c2_s['verdict_flip_rate']*100:5.1f}% (v3={c2_s_v3['verdict_flip_rate']*100:5.1f}%) | "
            f"U err={c2_u['norm_live_intervention_error_mean']:.3f} fl={c2_u['verdict_flip_rate']*100:5.1f}% | "
            f"Para={c3_s['spurious_verdict_flip_rate']*100:4.1f}/{c3_u['spurious_verdict_flip_rate']*100:4.1f}% Dec={c4_d['spurious_verdict_flip_rate']*100:4.1f}% | E={arms_c2_out[arm_key]['seen_flip_pass_energy_fracs']}",
            flush=True,
        )

    contrast_pairs = [
        ("bibae_k8_vs_direct_margin_2B", "looped_bibae_252B__k8", "direct_margin_2B__full"),
        ("bibae_k8_vs_margin_plus_pca_k8", "looped_bibae_252B__k8", "margin_plus_pca_256B__k8"),
        ("bibae_k8_vs_margin_plus_pca_full", "looped_bibae_252B__k8", "margin_plus_pca_256B__full"),
        ("bibae_k8_vs_vjp_sae_fullrank_k8", "looped_bibae_252B__k8", "vjp_sae_fullrank_256B__k8"),
        ("bibae_k8_vs_vjp_sae_isoparam_k8", "looped_bibae_252B__k8", "vjp_sae_isoparam_shared_256B__k8"),
        ("bibae_k8_vs_vjp_sae_eqactive126_k8", "looped_bibae_252B__k8", "vjp_sae_fullrank_eqactive126_504B__k8"),
        ("bibae_k8_vs_bibae_nolt_k8", "looped_bibae_252B__k8", "looped_bibae_nolt_252B__k8"),
        ("bibae_k8_vs_per_visit_sae_k8", "looped_bibae_252B__k8", "per_visit_sae_256B__k8"),
        ("bibae_k8_vs_sham_shuffled_visit", "looped_bibae_252B__k8", "sham_shuffled_visit_bibae_252B__k8"),
        ("bibae_k8_vs_sham_label_perm", "looped_bibae_252B__k8", "sham_label_perm_bibae_252B__k8"),
        ("bibae_full_vs_margin_plus_pca_full", "looped_bibae_252B__full", "margin_plus_pca_256B__full"),
        ("bibae_full_vs_vjp_sae_fullrank_full", "looped_bibae_252B__full", "vjp_sae_fullrank_256B__full"),
    ]
    paired_c = {}
    for sk in ("C2_seen_flip", "C2_unseen_flip", "C2_seen_flip_v3_coda", "C2_unseen_flip_v3_coda"):
        paired_c[sk] = {}
        for mk in ("norm_live_intervention_error", "tv_vs_full_flip", "verdict_flip"):
            mc = {}
            for lbl, a_nm, b_nm in contrast_pairs:
                mc[lbl] = paired_root_stats(
                    [r[mk] for r in arms_c2_out[a_nm][sk]["per_root"]],
                    [r[mk] for r in arms_c2_out[b_nm][sk]["per_root"]],
                )
            hp = holm_bonferroni({k: v["wilcoxon_p"] for k, v in mc.items()})
            for k in mc:
                mc[k]["holm_p"] = hp[k]
            paired_c[sk][mk] = mc

    c2_rec = {
        "schema": "bae-harden-01-part-c234-live-interventions-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": c0_rec["model_id"],
        "primary_splice_site": "v2 (visit 19 -> 24 live remaining visits incl. 2nd nested outer loop + Coda)",
        "secondary_splice_site": "v3 (visit 35 -> 8 live Coda visits)",
        "live_transformer_forward_splices": True,
        "test_time_backward_used": False,
        "elapsed_s": round(time.perf_counter() - t_c2, 2),
        "arms": arms_c2_out,
        "paired_root_contrasts": paired_c,
    }
    (RECEIPTS_DIR / "part_c_ndif_live_c2_c3_c4_interventions.json").write_text(json.dumps(c2_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[C234] DONE in {c2_rec['elapsed_s']}s", flush=True)

    # =========================================================================
    # STAGE C5: Live Visit-by-Visit Recurrent Transition Dissection (v0, v1, v2, v3!)
    # =========================================================================
    t_c5 = time.perf_counter()
    base_d_64 = {
        "full_state": (H_tgt[:64] - H_src[:64]),
        "looped_bibae_k8": build_counterfactual_swap_delta(observers["looped_bibae_252B"], Hn_src[:64], Hn_tgt[:64], sc_H, sc_L, k_swap=8)[0],
        "margin_plus_pca_k8": build_counterfactual_swap_delta(observers["margin_plus_pca_256B"], Hn_src[:64], Hn_tgt[:64], sc_H, sc_L, k_swap=8)[0],
        "vjp_sae_isoparam_k8": build_counterfactual_swap_delta(observers["vjp_sae_isoparam_shared_256B"], Hn_src[:64], Hn_tgt[:64], sc_H, sc_L, k_swap=8)[0],
        "direct_margin_2B": build_counterfactual_swap_delta(observers["direct_margin_2B"], Hn_src[:64], Hn_tgt[:64], sc_H, sc_L, k_swap=None)[0],
    }
    # Pre-compute full-state flip margins at v0 (11) and v1 (15) too!
    ff_m_by_v = {2: ff_margins_v2, 3: ff_margins_v3}
    ff_p_by_v = {2: ff_probs_v2, 3: ff_probs_v3}
    for vi in (0, 1):
        ml, pl = [], []
        for idx in range(64):
            lg = _live_splice_from_visit(int_cache[idx], vi, H_tgt[idx, vi])
            ml.append(float((lg[act_id] - lg[void_id]).item()))
            pl.append(F.softmax(lg, dim=-1).cpu())
        ff_m_by_v[vi] = ml; ff_p_by_v[vi] = pl

    c5_out: dict[str, Any] = {}
    visit_names = {0: "v0_p11_rem32", 1: "v1_p15_rem28", 2: "v2_p19_rem24", 3: "v3_p35_rem08"}
    for arm_nm, dH_a in base_d_64.items():
        for vi in (0, 1, 2, 3):
            cfg_k = f"{arm_nm}__{visit_names[vi]}"
            sp_r = {}
            for sp_lbl, s0, s1 in (("seen_flip", 0, 32), ("unseen_flip", 32, 64)):
                rec_l, fl_l, nerr_l, tv_l = [], [], [], []
                for idx in range(s0, s1):
                    lg = _live_splice_from_visit(int_cache[idx], vi, H_app[idx, vi] + dH_a[idx, vi])
                    mn = float((lg[act_id] - lg[void_id]).item())
                    m0 = int_cache[idx]["clean_margin"]
                    mf = ff_m_by_v[vi][idx]
                    sgn = 1.0 if (mf - m0) >= 0.0 else -1.0
                    den = max(abs(mf - m0), 0.25)
                    rec_l.append((sgn * (mn - m0)) / den)
                    nerr_l.append(abs(mn - mf) / den)
                    fl_l.append(1.0 if ((mn > 0.0) == (mf > 0.0) and (m0 > 0.0) != (mf > 0.0)) else 0.0)
                    tv_l.append(float(0.5 * (ff_p_by_v[vi][idx].to(device) - F.softmax(lg, dim=-1)).abs().sum().item()))
                sp_r[sp_lbl] = {
                    "verdict_flip_rate": round(float(np.mean(fl_l)), 5),
                    "margin_recovery_vs_full_flip": round(float(np.mean(rec_l)), 5),
                    "norm_live_intervention_error": round(float(np.mean(nerr_l)), 5),
                    "tv_vs_full_flip": round(float(np.mean(tv_l)), 6),
                }
            pmask = [1 if j == vi else 0 for j in range(4)]
            c5_out[cfg_k] = {"base_arm": arm_nm, "visit_idx": vi, "probe_visit": PROBE_VISITS_Q2[vi], "pass_mask": pmask, **sp_r}
            print(f"  [C5] {cfg_k:40s} | seen fl={sp_r['seen_flip']['verdict_flip_rate']*100:5.1f}% rec={sp_r['seen_flip']['margin_recovery_vs_full_flip']:.3f} | unseen fl={sp_r['unseen_flip']['verdict_flip_rate']*100:5.1f}% rec={sp_r['unseen_flip']['margin_recovery_vs_full_flip']:.3f}", flush=True)

    # Also provide alias keys expected by verify_bae_harden_01.py for unified Pass-0..2 vs Pass-final check!
    c5_out["full_state__pass01_only"] = c5_out["full_state__v2_p19_rem24"]
    c5_out["looped_bibae_k8__pass01_only"] = c5_out["looped_bibae_k8__v2_p19_rem24"]

    w_sha_after = _sha256_file(model_dir / "model.safetensors")
    assert w_sha_before == w_sha_after, "Base weights modified!"
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)

    c5_rec = {
        "schema": "bae-harden-01-part-c5-live-visit-dissection-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": c0_rec["model_id"],
        "weights_sha256_verified_unchanged": True,
        "peak_vram_mib": peak_vram_mib,
        "live_transformer_forward_splices": True,
        "test_time_backward_used": False,
        "elapsed_s": round(time.perf_counter() - t_c5, 2),
        "total_part_c_elapsed_s": round(time.perf_counter() - t_total, 2),
        "dissection": c5_out,
    }
    (RECEIPTS_DIR / "part_c_ndif_live_c5_pass_dissection.json").write_text(json.dumps(c5_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[C5] ALL PART C COMPLETE in {c5_rec['total_part_c_elapsed_s']}s (peak VRAM {peak_vram_mib} MiB)!", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BAE-HARDEN-01 Part C live on local frozen BF16 30m_q2_ord.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--tok-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    args = parser.parse_args()
    run_all_local_live_q2(args.model_dir, args.tok_dir, args.cache_dir)


if __name__ == "__main__":
    main()
