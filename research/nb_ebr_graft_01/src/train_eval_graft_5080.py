"""Local RTX 5080 Post-Training & Evaluation Harness for NB-EBR-GRAFT-01 ($0.00 Cloud Spend).

Trains and evaluates coupled inter-pass re-architectures on frozen `Nanbeige/Nanbeige4.3-3B`:
  - `arm0_frozen_base`: unmodified frozen Nanbeige 4.3-3B (0 trainable params)
  - `arm1_ordinary_interpass_mlp`: parameter-matched ordinary MLP at Loop 0 -> Loop 1 (LM CE only)
  - `arm2b_ebr_lm_only`: coupled Inter-Pass EBR (K=3 spherical descent), LM CE only
  - `arm2_interpass_ebr`: coupled Inter-Pass EBR (K=3 spherical descent) + EBR convergence/energy loss

Supports two pre-registered training regimes:
  1. `all_regimes` (Train N1-N4 -> Eval cal, dev_unseen N1-N4, Retention Canary 40, causal ablations)
  2. `ood_n1n3_to_n4` (Train N1-N3 ONLY -> Zero-shot OOD eval on unseen N4 Author A & Author B prose!)

Strictly preserves `nb_ebr_pt_01_sealed_confirm_64` and all 72 BLC-17 sealed CSP hashes (`accessed=False`).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.nb_ebr_graft_01.src.graft_dataset import (  # noqa: E402
    FALSE_TOKEN_ID,
    RETENTION_CANARY_40,
    TRUE_TOKEN_ID,
    build_stagecraft_prefix_ids,
    encode_retention_canary_item,
    encode_stagecraft_play,
    load_stagecraft_graft_splits,
)
from research.nb_ebr_graft_01.src.nanbeige43_ebr_graft import (  # noqa: E402
    CoupledNanbeige43Graft,
    build_graft_module,
    compute_ebr_graft_loss,
)


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Exact rank-based Mann-Whitney U
    order = np.argsort(scores)
    ranks = np.empty_like(scores, dtype=np.float64)
    i = 0
    n = len(scores)
    while i < n:
        j = i + 1
        while j < n and scores[order[j]] == scores[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    u = ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def _brier(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def _fit_platt_1d(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Fit 2-parameter Platt temperature/bias on `cal` ONLY using deterministic L-BFGS."""
    s = torch.tensor(scores, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    w = torch.tensor([1.0], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([0.0], dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=50)

    def _closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(w * s + b, y) + 1e-4 * (w.pow(2) + b.pow(2)).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    return float(w.detach().item()), float(b.detach().item())


def _apply_platt(scores: np.ndarray, w: float, b: float) -> np.ndarray:
    z = np.clip(w * np.asarray(scores, dtype=np.float64) + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _newton_schulz_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step Muon Newton-Schulz orthogonalization (EBR App. A.2)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.float()
    transposed = False
    if X.shape[0] > X.shape[1]:
        X = X.T
        transposed = True
    X = X / (X.norm() + eps)
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


class MuonAdamWOptimizer:
    """Faithful EBR App. A.2 Muon (2D matrices) + AdamW (vectors/scalars) optimizer + bias-corrected EMA."""

    def __init__(
        self,
        module: torch.nn.Module,
        *,
        lr_muon: float = 3e-3,
        lr_adam: float = 1.5e-3,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        ema_decay: float = 0.96,
    ) -> None:
        self.muon_params: list[torch.nn.Parameter] = []
        self.adam_params: list[torch.nn.Parameter] = []
        for name, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 2 and min(p.shape) >= 16 and "verif_head" not in name:
                self.muon_params.append(p)
            else:
                self.adam_params.append(p)
        self.lr_muon = lr_muon
        self.lr_adam = lr_adam
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.muon_buf: dict[int, torch.Tensor] = {id(p): torch.zeros_like(p) for p in self.muon_params}
        self.adam = (
            torch.optim.AdamW(self.adam_params, lr=lr_adam, weight_decay=weight_decay)
            if self.adam_params
            else None
        )
        self.ema_decay = ema_decay
        self.step_count = 0
        self.ema_shadow: dict[str, torch.Tensor] = {
            k: v.detach().float().clone() for k, v in module.state_dict().items()
        }

    def zero_grad(self) -> None:
        for p in self.muon_params:
            p.grad = None
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, module: torch.nn.Module, lr_scale: float = 1.0) -> None:
        self.step_count += 1
        eff_muon_lr = self.lr_muon * lr_scale
        for p in self.muon_params:
            if p.grad is None:
                continue
            g = p.grad
            buf = self.muon_buf[id(p)]
            buf.mul_(self.momentum).add_(g)
            g_nesterov = g + self.momentum * buf
            orth = _newton_schulz_5(g_nesterov)
            scale = max(1.0, p.shape[0] / p.shape[1]) ** 0.5
            if self.weight_decay > 0.0:
                p.mul_(1.0 - eff_muon_lr * self.weight_decay)
            p.add_(orth, alpha=-eff_muon_lr * scale)

        if self.adam is not None:
            for group in self.adam.param_groups:
                group["lr"] = self.lr_adam * lr_scale
            self.adam.step()

        # Bias-corrected EMA (prevents 78% init retention bug caught in NB-EBR-PT-01!)
        eff_decay = min(self.ema_decay, (1.0 + self.step_count) / (10.0 + self.step_count))
        for k, v in module.state_dict().items():
            self.ema_shadow[k].mul_(eff_decay).add_(v.detach().float(), alpha=1.0 - eff_decay)

    @torch.no_grad()
    def apply_ema(self, module: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {k: v.detach().clone() for k, v in module.state_dict().items()}
        module.load_state_dict({k: v.to(backup[k].dtype) for k, v in self.ema_shadow.items()})
        return backup

    @torch.no_grad()
    def restore(self, module: torch.nn.Module, backup: dict[str, torch.Tensor]) -> None:
        module.load_state_dict(backup)


@torch.no_grad()
def evaluate_stagecraft_split(
    wrapped: CoupledNanbeige43Graft,
    items: list[Any],
    encoded: list[tuple[list[int], int]],
    device: torch.device,
    *,
    disable_gate: bool = False,
    shuffle_context_eval: bool = False,
) -> dict[str, Any]:
    wrapped.eval()
    records: list[dict[str, Any]] = []
    # For shuffle_context_eval, process pairs (B=2) with right padding? No: pass clean unpadded B=1
    # except for shuffle_context_eval where we swap h_mid with the previous item's exact h_mid!
    # Wait: even simpler, compute clean B=1 normal pass, and if shuffle_context_eval, run batch of 2
    # with identical-length right-padded mask or just roll inside a small helper!
    # Actually let's use exact B=1 for normal/disable_gate (0 padding artifacts!), and for
    # shuffle_context_eval compute Loop 0 for pairs and swap h_mid cleanly at the boundary!
    if shuffle_context_eval:
        # Pairwise swap of Loop-0 h_mid at last-token aligned length? Since sequences differ slightly,
        # evaluate on B=2 right-padded batches with attention_mask so rolling dim=0 truly swaps worlds!
        pad_id = int(getattr(wrapped.base_model.config, "pad_token_id", 0) or 0)
        for i in range(0, len(items), 2):
            batch_idx = [i, (i + 1) % len(items)]
            lens = [len(encoded[j][0]) for j in batch_idx]
            max_l = max(lens)
            in_ids = torch.full((2, max_l), pad_id, dtype=torch.long, device=device)
            attn_m = torch.zeros((2, max_l), dtype=torch.long, device=device)
            for bi, j in enumerate(batch_idx):
                ids_j = encoded[j][0]
                in_ids[bi, : len(ids_j)] = torch.tensor(ids_j, dtype=torch.long, device=device)
                attn_m[bi, : len(ids_j)] = 1
            pos_keep = torch.tensor([lens[0] - 1, lens[1] - 1], dtype=torch.long, device=device)
            out = wrapped(
                in_ids,
                attention_mask=attn_m,
                use_cache=False,
                logits_to_keep=pos_keep,
                return_pass1_logits=True,
                shuffle_context=True,
                disable_gate=disable_gate,
            )
            take = 2 if (i + 1 < len(items)) else 1
            for bi in range(take):
                idx = batch_idx[bi]
                it = items[idx]
                gold_id = encoded[idx][1]
                pos = lens[bi] - 1
                l1 = out.logits_pass1[bi, bi]
                l2 = out.logits[bi, bi]
                records.append(_record_from_logits(it, gold_id, l1, l2, out.graft_stats, bi, pos))
    else:
        for idx, it in enumerate(items):
            ids_i, gold_id = encoded[idx]
            x = torch.tensor([ids_i], dtype=torch.long, device=device)
            out = wrapped(
                x,
                use_cache=False,
                logits_to_keep=1,
                return_pass1_logits=True,
                disable_gate=disable_gate,
            )
            l1 = out.logits_pass1[0, -1]
            l2 = out.logits[0, -1]
            records.append(_record_from_logits(it, gold_id, l1, l2, out.graft_stats, 0, -1))

    return _summarize_stagecraft_records(records)


def _record_from_logits(
    it: Any,
    gold_id: int,
    l1: torch.Tensor,
    l2: torch.Tensor,
    stats: dict[str, torch.Tensor],
    bi: int,
    pos: int,
) -> dict[str, Any]:
    p1_top = int(l1.argmax().item())
    p2_top = int(l2.argmax().item())
    p1_bin = TRUE_TOKEN_ID if float(l1[TRUE_TOKEN_ID].item()) >= float(l1[FALSE_TOKEN_ID].item()) else FALSE_TOKEN_ID
    p2_bin = TRUE_TOKEN_ID if float(l2[TRUE_TOKEN_ID].item()) >= float(l2[FALSE_TOKEN_ID].item()) else FALSE_TOKEN_ID
    p1_ok = int(p1_bin == gold_id)
    p2_ok = int(p2_top == gold_id)
    p2_bin_ok = int(p2_bin == gold_id)
    format_ok = int(p2_top in (TRUE_TOKEN_ID, FALSE_TOKEN_ID))
    tf_margin = abs(float(l2[TRUE_TOKEN_ID].item() - l2[FALSE_TOKEN_ID].item()))
    probs2 = F.softmax(l2, dim=-1)
    p2_top_prob = float(probs2[p2_top].item())
    p2_gold_prob = float(probs2[gold_id].item())
    p2_nll = float(-torch.log(probs2[gold_id].clamp_min(1e-12)).item())

    if p1_ok == 0 and p2_ok == 1:
        trans = "CORRECT_REVISION"
    elif p1_ok == 1 and p2_ok == 0:
        trans = "REGRESSION"
    elif p1_ok == 1 and p2_ok == 1:
        trans = "STABLE_VALID"
    else:
        trans = "STABLE_WRONG"

    return {
        "root_id": it.root_id,
        "variant": it.variant,
        "regime": it.regime,
        "is_rewrite": bool(it.is_rewrite),
        "pivot_active": bool(it.pivot_active),
        "gold_str": it.gold_str,
        "p1_bin_ok": p1_ok,
        "p2_free_ok": p2_ok,
        "p2_bin_ok": p2_bin_ok,
        "format_ok": format_ok,
        "transition": trans,
        "p2_top_prob": p2_top_prob,
        "p2_gold_prob": p2_gold_prob,
        "p2_nll": p2_nll,
        "tf_margin": tf_margin,
        "e0": float(stats["e0"][bi, pos].item()),
        "e_final": float(stats["e_final"][bi, pos].item()),
        "delta_e": float(stats["delta_e"][bi, pos].item()),
        "r_ebr": float(stats["r_ebr"][bi, pos].item()),
        "p_conv": float(stats["p_conv"][bi, pos].item()),
        "theta_graft": float(stats["theta_graft"][bi, pos].item()),
        "rel_delta_h": float(stats["rel_delta_h"][bi, pos].item()),
        "verif_logit": float(stats["verif_logit"][bi, pos].item()),
    }


def _summarize_stagecraft_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    p1_acc = sum(r["p1_bin_ok"] for r in records) / n
    p2_free = sum(r["p2_free_ok"] for r in records) / n
    p2_bin = sum(r["p2_bin_ok"] for r in records) / n
    fmt_ok = sum(r["format_ok"] for r in records) / n
    mean_nll = sum(r["p2_nll"] for r in records) / n

    trans_counts = {k: 0 for k in ("CORRECT_REVISION", "REGRESSION", "STABLE_VALID", "STABLE_WRONG")}
    for r in records:
        trans_counts[r["transition"]] += 1

    # Rewrite agreement across (orig_sat, rew_sat) and (orig_unsat, rew_unsat) pairs
    by_root: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_root[r["root_id"]][r["variant"]] = r
    rew_pairs_total = 0
    rew_same_pred = 0
    rew_both_ok = 0
    for _rid, vmap in by_root.items():
        for a, b in (("orig_sat", "rew_sat"), ("orig_unsat", "rew_unsat")):
            if a in vmap and b in vmap:
                rew_pairs_total += 1
                ra, rb = vmap[a], vmap[b]
                if ra["p2_free_ok"] == rb["p2_free_ok"]:
                    rew_same_pred += 1
                if ra["p2_free_ok"] == 1 and rb["p2_free_ok"] == 1:
                    rew_both_ok += 1

    # Per-regime breakdown (including N4 Author A = orig vs Author B = rew)
    by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_reg[r["regime"]].append(r)
    per_regime: dict[str, Any] = {}
    for reg, rlist in sorted(by_reg.items()):
        origs = [r for r in rlist if not r["is_rewrite"]]
        rews = [r for r in rlist if r["is_rewrite"]]
        per_regime[reg] = {
            "n": len(rlist),
            "p1_acc": round(sum(r["p1_bin_ok"] for r in rlist) / len(rlist), 4),
            "p2_free_acc": round(sum(r["p2_free_ok"] for r in rlist) / len(rlist), 4),
            "orig_acc": round(sum(r["p2_free_ok"] for r in origs) / max(1, len(origs)), 4),
            "rew_acc": round(sum(r["p2_free_ok"] for r in rews) / max(1, len(rews)), 4),
            "mean_nll": round(sum(r["p2_nll"] for r in rlist) / len(rlist), 4),
        }

    # Intrinsic EBR / native confidence AUROC & Brier
    y_ok = np.array([r["p2_free_ok"] for r in records], dtype=np.int64)
    native_conf = np.array([r["p2_top_prob"] for r in records], dtype=np.float64)
    neg_e = np.array([-r["e_final"] for r in records], dtype=np.float64)
    p_conv = np.array([r["p_conv"] for r in records], dtype=np.float64)
    verif_prob = 1.0 / (1.0 + np.exp(-np.clip(np.array([r["verif_logit"] for r in records]), -30.0, 30.0)))

    return {
        "n_plays": n,
        "p1_bin_acc": round(p1_acc, 4),
        "p2_free_acc": round(p2_free, 4),
        "p2_bin_acc": round(p2_bin, 4),
        "loop2_gain_pp": round((p2_free - p1_acc) * 100.0, 2),
        "format_ok": round(fmt_ok, 4),
        "mean_nll": round(mean_nll, 4),
        "transitions": trans_counts,
        "rewrite_pairs": rew_pairs_total,
        "rewrite_same_outcome_rate": round(rew_same_pred / max(1, rew_pairs_total), 4),
        "rewrite_both_correct_rate": round(rew_both_ok / max(1, rew_pairs_total), 4),
        "per_regime": per_regime,
        "calibration_raw": {
            "native_conf_auroc": round(_auroc(native_conf, y_ok), 4),
            "native_conf_brier": round(_brier(native_conf, y_ok), 4),
            "raw_neg_e_auroc": round(_auroc(neg_e, y_ok), 4),
            "p_conv_auroc": round(_auroc(p_conv, y_ok), 4),
            "verif_head_auroc": round(_auroc(verif_prob, y_ok), 4),
            "verif_head_brier": round(_brier(verif_prob, y_ok), 4),
        },
        "mean_rel_delta_h": round(float(np.mean([r["rel_delta_h"] for r in records])), 5),
        "mean_theta_graft": round(float(np.mean([r["theta_graft"] for r in records])), 5),
        "mean_e0": round(float(np.mean([r["e0"] for r in records])), 5),
        "mean_e_final": round(float(np.mean([r["e_final"] for r in records])), 5),
        "mean_delta_e": round(float(np.mean([r["delta_e"] for r in records])), 5),
        "records": records,
    }


@torch.no_grad()
def evaluate_retention_canary(
    wrapped: CoupledNanbeige43Graft,
    tokenizer: Any,
    canary_encoded: list[tuple[str, str, list[int], str]],
    device: torch.device,
    base_log_probs: list[torch.Tensor] | None = None,
    *,
    max_new_tokens: int = 8,
) -> tuple[dict[str, Any], list[torch.Tensor]]:
    """Measure exact greedy multi-token accuracy (via use_cache=True) and first-token KL vs base."""
    wrapped.eval()
    eos_id = int(getattr(wrapped.base_model.config, "eos_token_id", 166101) or 166101)
    correct = 0
    kls: list[float] = []
    rel_dhs: list[float] = []
    log_probs_out: list[torch.Tensor] = []
    per_domain_ok: dict[str, list[int]] = defaultdict(list)

    for idx, (_cid, dom, ids, gold_str) in enumerate(canary_encoded):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = wrapped(x, use_cache=True, logits_to_keep=1)
        lg = out.logits[0, -1]
        lp = F.log_softmax(lg, dim=-1)
        rel_dhs.append(float(out.graft_stats["rel_delta_h"][0, -1].item()))
        if base_log_probs is not None:
            bp = base_log_probs[idx].to(device)
            kl = float((bp.exp() * (bp - lp)).sum().clamp_min(0.0).item())
            kls.append(kl)
        else:
            log_probs_out.append(lp.cpu())

        # Greedy multi-token decode with live per-loop KV cache
        gen_ids: list[int] = []
        next_tok = int(lg.argmax().item())
        kv = out.past_key_values
        for _step in range(max_new_tokens):
            if next_tok == eos_id:
                break
            gen_ids.append(next_tok)
            dec_txt = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if "\n" in dec_txt and dec_txt.strip():
                break
            step_x = torch.tensor([[next_tok]], dtype=torch.long, device=device)
            step_out = wrapped(step_x, past_key_values=kv, use_cache=True, logits_to_keep=1)
            kv = step_out.past_key_values
            next_tok = int(step_out.logits[0, -1].argmax().item())

        raw_dec = tokenizer.decode(gen_ids, skip_special_tokens=True).strip() if gen_ids else ""
        lines = raw_dec.splitlines()
        pred_norm = lines[0].strip().rstrip(".,!") if lines else ""
        ok = int(pred_norm.lower() == gold_str.strip().lower())
        correct += ok
        per_domain_ok[dom].append(ok)

    summary = {
        "n_items": len(canary_encoded),
        "exact_acc": round(correct / len(canary_encoded), 4),
        "correct_count": correct,
        "mean_kl_vs_base": round(float(np.mean(kls)), 6) if kls else 0.0,
        "max_kl_vs_base": round(float(np.max(kls)), 6) if kls else 0.0,
        "mean_rel_delta_h": round(float(np.mean(rel_dhs)), 5),
        "per_domain_acc": {
            d: round(sum(v) / len(v), 4) for d, v in sorted(per_domain_ok.items())
        },
    }
    return summary, log_probs_out


def _attach_platt_cal(cal_res: dict[str, Any], dev_res: dict[str, Any]) -> dict[str, Any]:
    """Fit 2-param Platt scaling on `cal` ONLY and report calibrated Brier on `dev_unseen`."""
    out: dict[str, Any] = {}
    y_cal = np.array([r["p2_free_ok"] for r in cal_res["records"]], dtype=np.int64)
    y_dev = np.array([r["p2_free_ok"] for r in dev_res["records"]], dtype=np.int64)
    for key, fn in [
        ("native_conf", lambda r: r["p2_top_prob"]),
        ("raw_neg_e", lambda r: -r["e_final"]),
        ("verif_logit", lambda r: r["verif_logit"]),
    ]:
        sc_cal = np.array([fn(r) for r in cal_res["records"]], dtype=np.float64)
        sc_dev = np.array([fn(r) for r in dev_res["records"]], dtype=np.float64)
        if np.std(sc_cal) < 1e-8:
            out[key] = {"dev_cal_brier": round(_brier(np.full_like(y_dev, y_cal.mean(), dtype=np.float64), y_dev), 4)}
            continue
        w, b = _fit_platt_1d(sc_cal, y_cal)
        p_dev = _apply_platt(sc_dev, w, b)
        out[key] = {
            "platt_w": round(w, 4),
            "platt_b": round(b, 4),
            "dev_cal_brier": round(_brier(p_dev, y_dev), 4),
            "dev_auroc": round(_auroc(sc_dev, y_dev), 4),
        }
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Train and evaluate NB-EBR-GRAFT-01 on local RTX 5080")
    p.add_argument("--model-dir", required=True, help="Local path to Nanbeige/Nanbeige4.3-3B@1839e48b checkpoint")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--quant", choices=("bf16", "nf4"), default="bf16")
    p.add_argument(
        "--arms",
        nargs="+",
        default=["arm0_frozen_base", "arm1_ordinary_interpass_mlp", "arm2b_ebr_lm_only", "arm2_interpass_ebr"],
    )
    p.add_argument("--regime-mode", choices=("all_regimes", "ood_n1n3_to_n4"), default="all_regimes")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--d-energy", type=int, default=384)
    p.add_argument("--num-steps", type=int, default=3)
    p.add_argument("--lr-muon", type=float, default=3e-3)
    p.add_argument("--lr-adam", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=True)
    assert tok.decode([TRUE_TOKEN_ID]) == "True" and tok.decode([FALSE_TOKEN_ID]) == "False"

    splits = load_stagecraft_graft_splits()
    prefix_ids = build_stagecraft_prefix_ids(tok)

    train_items = splits["train"]
    cal_items = splits["cal"]
    dev_items = splits["dev_unseen"]
    if args.regime_mode == "ood_n1n3_to_n4":
        train_items = [it for it in train_items if it.regime != "N4_independent_prose"]
        cal_items = [it for it in cal_items if it.regime != "N4_independent_prose"]
        dev_eval_items = [it for it in dev_items if it.regime == "N4_independent_prose"]
    else:
        dev_eval_items = dev_items

    train_enc = [encode_stagecraft_play(tok, prefix_ids, it) for it in train_items]
    cal_enc = [encode_stagecraft_play(tok, prefix_ids, it) for it in cal_items]
    dev_enc = [encode_stagecraft_play(tok, prefix_ids, it) for it in dev_eval_items]
    canary_enc = [
        (c.canary_id, c.domain, *encode_retention_canary_item(tok, c)) for c in RETENTION_CANARY_40
    ]

    print(
        f"[NB-EBR-GRAFT-01] mode={args.regime_mode} quant={args.quant} "
        f"train={len(train_items)} cal={len(cal_items)} dev={len(dev_eval_items)} canary={len(canary_enc)}",
        flush=True,
    )

    # Load frozen Nanbeige 4.3-3B ONCE and share across all arms!
    t_load0 = time.perf_counter()
    if args.quant == "bf16":
        base = AutoModelForCausalLM.from_pretrained(
            args.model_dir,
            local_files_only=True,
            trust_remote_code=True,
            attn_implementation="sdpa",
            torch_dtype=torch.bfloat16,
        ).to(device)
    else:
        from transformers import BitsAndBytesConfig

        base = AutoModelForCausalLM.from_pretrained(
            args.model_dir,
            local_files_only=True,
            trust_remote_code=True,
            attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
            device_map={"": 0},
        )
    base.eval()
    for p_base in base.parameters():
        p_base.requires_grad_(False)
    load_s = time.perf_counter() - t_load0
    d_model = int(base.config.hidden_size)
    print(f"[NB-EBR-GRAFT-01] Loaded frozen Nanbeige4.3-3B ({args.quant}) in {load_s:.2f}s | d={d_model}", flush=True)

    receipt_path = out_dir / f"receipt_{args.regime_mode}_seed{args.seed}.json"
    base_lps_path = out_dir / f"base_canary_lps_{args.regime_mode}_seed{args.seed}.pt"
    if receipt_path.exists():
        results = json.loads(receipt_path.read_text(encoding="utf-8"))
        print(f"[NB-EBR-GRAFT-01] Resuming existing receipt with completed arms: {list(results['arms'].keys())}", flush=True)
    else:
        results = {
            "study_id": "NB-EBR-GRAFT-01",
            "regime_mode": args.regime_mode,
            "quant": args.quant,
            "seed": args.seed,
            "epochs": args.epochs,
            "grad_accum": args.grad_accum,
            "gpu_name": torch.cuda.get_device_name(device),
            "splits": {
                "train_plays": len(train_items),
                "cal_plays": len(cal_items),
                "dev_plays": len(dev_eval_items),
                "canary_items": len(canary_enc),
                "sealed_confirm_64_accessed": False,
                "sealed_confirm_64_sha256": splits["sealed_confirm_64_sha256"],
                "blc17_sealed_72_overlap": splits["disjointness_audit"]["blc17_sealed_72_overlap"],
            },
            "paid_cloud_usd": 0.0,
            "arms": {},
        }

    base_canary_lps: list[torch.Tensor] | None = (
        torch.load(base_lps_path, map_location="cpu") if base_lps_path.exists() else None
    )

    for arm in args.arms:
        if arm in results["arms"]:
            if arm == "arm0_frozen_base" and base_canary_lps is None:
                print("[NB-EBR-GRAFT-01] Recomputing 5s base_canary_lps for KL reference...", flush=True)
                _g0 = build_graft_module("arm0_frozen_base", d_model=d_model).to(device)
                _w0 = CoupledNanbeige43Graft(base, _g0, freeze_backbone=True, checkpoint_loop1=False)
                _, base_canary_lps = evaluate_retention_canary(_w0, tok, canary_enc, device, None)
                torch.save(base_canary_lps, base_lps_path)
            print(f"[NB-EBR-GRAFT-01] Skipping already-completed arm: {arm}", flush=True)
            continue

        _set_seed(args.seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        t_arm0 = time.perf_counter()

        graft_mod = build_graft_module(
            arm, d_model=d_model, d_energy=args.d_energy, num_steps=args.num_steps
        ).to(device)
        wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)

        train_history: list[dict[str, Any]] = []
        best_cal_acc = -1.0
        best_cal_nll = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = 0

        ckpt_path: Path | None = ckpt_dir / f"{arm}_{args.regime_mode}_seed{args.seed}.pt" if arm != "arm0_frozen_base" else None
        ckpt_sha: str | None = None

        if arm != "arm0_frozen_base" and ckpt_path is not None and ckpt_path.exists():
            saved = torch.load(ckpt_path, map_location="cpu")
            best_epoch = int(saved.get("best_epoch", 0))
            graft_mod.load_state_dict({k: v.to(device) for k, v in saved["state_dict"].items()})
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
            print(f"[{arm}] Loaded existing trained checkpoint {ckpt_path.name} (best_epoch={best_epoch}, sha={ckpt_sha[:12]})", flush=True)
        elif arm != "arm0_frozen_base":
            opt = MuonAdamWOptimizer(
                graft_mod,
                lr_muon=args.lr_muon,
                lr_adam=args.lr_adam,
                weight_decay=args.weight_decay,
            )
            use_ebr_aux = arm == "arm2_interpass_ebr"
            lam_conv = 0.25 if use_ebr_aux else 0.0
            lam_energy = 0.20 if use_ebr_aux else 0.0
            lam_verif = 0.25 if use_ebr_aux else 0.0

            total_opt_steps = max(1, math.ceil(len(train_enc) / args.grad_accum) * args.epochs)
            warmup_steps = max(2, int(0.10 * total_opt_steps))
            opt_step_idx = 0

            for ep in range(1, args.epochs + 1):
                wrapped.train()
                wrapped.base_model.eval()
                order = list(range(len(train_enc)))
                random.Random(args.seed * 100 + ep).shuffle(order)

                ep_loss = 0.0
                ep_lm = 0.0
                ep_ok = 0.0
                opt.zero_grad()
                accum_count = 0
                t_ep0 = time.perf_counter()

                for step_i, idx in enumerate(order, start=1):
                    ids_i, gold_i = train_enc[idx]
                    xi = torch.tensor([ids_i], dtype=torch.long, device=device)
                    yi = torch.tensor([gold_i], dtype=torch.long, device=device)

                    out = wrapped(xi, use_cache=False, logits_to_keep=1)
                    loss, m = compute_ebr_graft_loss(
                        logits_p2=out.logits,
                        target_ids=yi,
                        graft_stats=out.graft_stats,
                        lambda_conv=lam_conv,
                        lambda_energy=lam_energy,
                        lambda_verif=lam_verif,
                    )
                    (loss / args.grad_accum).backward()
                    ep_loss += m["loss_total"]
                    ep_lm += m["loss_lm"]
                    ep_ok += m["acc_p2"]
                    accum_count += 1

                    if accum_count == args.grad_accum or step_i == len(order):
                        torch.nn.utils.clip_grad_norm_(wrapped.trainable_parameters(), 1.0)
                        opt_step_idx += 1
                        if opt_step_idx <= warmup_steps:
                            lr_scale = opt_step_idx / warmup_steps
                        else:
                            prog = (opt_step_idx - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                        opt.step(graft_mod, lr_scale=lr_scale)
                        opt.zero_grad()
                        accum_count = 0

                # Evaluate EMA weights on `cal` ONLY for epoch selection (never peek at dev_unseen!)
                backup = opt.apply_ema(graft_mod)
                cal_ep = evaluate_stagecraft_split(wrapped, cal_items, cal_enc, device)
                ema_snap = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
                opt.restore(graft_mod, backup)

                dt_ep = time.perf_counter() - t_ep0
                ep_row = {
                    "epoch": ep,
                    "train_loss": round(ep_loss / len(order), 5),
                    "train_lm": round(ep_lm / len(order), 5),
                    "train_acc": round(ep_ok / len(order), 4),
                    "cal_p2_free_acc": cal_ep["p2_free_acc"],
                    "cal_mean_nll": cal_ep["mean_nll"],
                    "cal_rewrite_same": cal_ep["rewrite_same_outcome_rate"],
                    "cal_rel_dh": cal_ep["mean_rel_delta_h"],
                    "epoch_s": round(dt_ep, 2),
                }
                train_history.append(ep_row)
                print(
                    f"[{arm}] ep {ep}/{args.epochs} train_lm={ep_row['train_lm']:.4f} "
                    f"train_acc={ep_row['train_acc']:.3f} | cal_acc={ep_row['cal_p2_free_acc']:.4f} "
                    f"cal_nll={ep_row['cal_mean_nll']:.4f} rel_dh={ep_row['cal_rel_dh']:.4f} ({dt_ep:.1f}s)",
                    flush=True,
                )
                # Model selection strictly on cal_p2_free_acc (tie-break by lower cal_mean_nll)
                if (cal_ep["p2_free_acc"] > best_cal_acc) or (
                    cal_ep["p2_free_acc"] == best_cal_acc and cal_ep["mean_nll"] < best_cal_nll
                ):
                    best_cal_acc = cal_ep["p2_free_acc"]
                    best_cal_nll = cal_ep["mean_nll"]
                    best_state = ema_snap
                    best_epoch = ep

            assert best_state is not None
            graft_mod.load_state_dict({k: v.to(device) for k, v in best_state.items()})

            torch.save(
                {
                    "arm": arm,
                    "regime_mode": args.regime_mode,
                    "seed": args.seed,
                    "best_epoch": best_epoch,
                    "d_model": d_model,
                    "d_energy": args.d_energy,
                    "num_steps": args.num_steps,
                    "train_history": train_history,
                    "state_dict": best_state,
                },
                ckpt_path,
            )
            ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

        # Final evaluation on cal, dev_unseen, retention canary, and causal ablations
        cal_eval = evaluate_stagecraft_split(wrapped, cal_items, cal_enc, device)
        dev_eval = evaluate_stagecraft_split(wrapped, dev_eval_items, dev_enc, device)
        platt_cal = _attach_platt_cal(cal_eval, dev_eval)

        if arm == "arm0_frozen_base":
            canary_eval, base_canary_lps = evaluate_retention_canary(wrapped, tok, canary_enc, device, None)
            torch.save(base_canary_lps, base_lps_path)
            ablation_disable_gate = None
            ablation_shuffle_ctx = None
        else:
            canary_eval, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, base_canary_lps)
            ab_dg = evaluate_stagecraft_split(wrapped, dev_eval_items, dev_enc, device, disable_gate=True)
            ab_sh = evaluate_stagecraft_split(wrapped, dev_eval_items, dev_enc, device, shuffle_context_eval=True)
            ablation_disable_gate = {
                "p2_free_acc": ab_dg["p2_free_acc"],
                "mean_nll": ab_dg["mean_nll"],
                "rewrite_same_outcome_rate": ab_dg["rewrite_same_outcome_rate"],
            }
            ablation_shuffle_ctx = {
                "p2_free_acc": ab_sh["p2_free_acc"],
                "mean_nll": ab_sh["mean_nll"],
                "rewrite_same_outcome_rate": ab_sh["rewrite_same_outcome_rate"],
            }

        peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
        arm_s = time.perf_counter() - t_arm0

        # Strip per-record lists from top-level summary (save compact records separately)
        cal_compact = {k: v for k, v in cal_eval.items() if k != "records"}
        dev_compact = {k: v for k, v in dev_eval.items() if k != "records"}

        results["arms"][arm] = {
            "trainable_params": wrapped.trainable_param_count(),
            "best_epoch": best_epoch,
            "wall_seconds": round(arm_s, 2),
            "peak_vram_allocated_mib": round(peak_alloc_mib, 1),
            "peak_vram_reserved_mib": round(peak_res_mib, 1),
            "checkpoint_file": ckpt_path.name if ckpt_path else None,
            "checkpoint_sha256": ckpt_sha,
            "train_history": train_history,
            "cal": cal_compact,
            "dev_unseen": dev_compact,
            "platt_calibrated": platt_cal,
            "retention_canary_40": canary_eval,
            "ablation_disable_gate": ablation_disable_gate,
            "ablation_shuffle_context": ablation_shuffle_ctx,
        }

        print(
            f"[SUMMARY {arm}] dev_p2={dev_compact['p2_free_acc']:.4f} (p1={dev_compact['p1_bin_acc']:.4f}, "
            f"gain={dev_compact['loop2_gain_pp']:+.2f}pp) rew_same={dev_compact['rewrite_same_outcome_rate']:.4f} "
            f"rew_both={dev_compact['rewrite_both_correct_rate']:.4f} fmt={dev_compact['format_ok']:.4f} | "
            f"canary_acc={canary_eval['exact_acc']:.4f} kl={canary_eval['mean_kl_vs_base']:.5f} | "
            f"peak_vram={peak_alloc_mib:.0f}/{peak_res_mib:.0f} MiB ({arm_s:.1f}s)",
            flush=True,
        )

        # Save incremental receipt after every arm so nothing is ever lost
        results["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)
        receipt_path = out_dir / f"receipt_{args.regime_mode}_seed{args.seed}.json"
        receipt_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(f"[NB-EBR-GRAFT-01] DONE -> {receipt_path}", flush=True)


if __name__ == "__main__":
    main()
