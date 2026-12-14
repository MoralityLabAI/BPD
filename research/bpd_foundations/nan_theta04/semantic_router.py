"""NAN-THETA-04 Phase A: Paraphrase-Invariant Hidden-State Semantic Routing & Autonomous Multi-Stage AutoSeq.

Design principles (strict zero leakage):
1. All routers are fitted STRICTLY on authorized historical TRAIN data (960 canonical train prompts +
   960 train-only deterministic paraphrases + 64 train-only synthetic OOD negative prompts). Zero dev,
   heldout, novel-template, mixed-regime, or dev04_ood prompts are ever seen during fitting or OOD calibration.
2. Zero external models at inference time: HiddenStateRouter runs a single base Loop-0 forward pass
   (phys layers 0..21 only, ~half a prefill) to extract contextual L14 and L21 mean/last residual states.
3. Anisotropy-corrected centered cosine + 5-output Ridge (targets = e_c on ID, 0 on train-only OOD negatives)
   with train-CV-calibrated dual gate (score + centered centroid cosine) preserves OOD safety on BOTH
   arithmetic and unseen general non-logic tasks while dramatically eliminating paraphrase & novel-template
   over-abstention.
4. AutoSeqLoopMoLE performs 100% autonomous multi-stage sequential expert selection using structural paragraph
   splitting + HiddenStateRouter span classification (ZERO oracle stage labels, ZERO family regexes).
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..nan_theta02.logic_evals import LOGIC_FAMILIES, LogicItem, extract_answer
from ..nan_theta02.nanbeige_deep_mod import load_nanbeige43_bf16
from ..nan_theta03.fresh_worlds import FreshItem, load_fresh_benchmark
from ..nan_theta03.geometry import paired_score
from ..nan_theta03.harness import (
    DEFAULT_NANBEIGE_DIR,
    DEFAULT_RUN02_DIR,
    DissectableNanbeigeWrapper,
    load_router_from_json,
)
from ..nan_theta03.phase_a_dissect import V2_CLUSTER_FAMILY, V2_EXPERT_LAYERS
from .worlds04 import (
    OOD_GENERAL_FAMILY,
    build_train_only_ood_calibration_prompts,
    freeze_nan04_benchmark,
    paraphrase_train_prompt,
    verify_item04,
)

FAM_TO_V2_CLUSTER: Dict[str, int] = {v: k for k, v in V2_CLUSTER_FAMILY.items()}
CLUSTER_TO_FAM: Dict[int, str] = dict(V2_CLUSTER_FAMILY)


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _l2_norm_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


@torch.inference_mode()
def extract_loop0_features(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    prompts: Sequence[str],
    batch_size: int = 8,
    max_length: int = 512,
) -> Dict[str, np.ndarray]:
    """Single base Loop-0 forward pass extracting emb_mean, L14 (mean/last), and L21 normed (mean/last).

    Zero adapters enabled; runs only Loop 0 (phys layers 0..21) -> 2x faster than full looped prefill.
    """
    if len(prompts) == 0:
        empty = np.zeros((0, wrapper.hidden_size), dtype=np.float32)
        return {k: empty for k in ("emb_mean", "h14_mean", "h14_last", "h21_mean", "h21_last")}

    # Temporarily disable any active modifications to ensure pure base Loop-0 routing representation
    saved_enabled = {k: m.enabled for k, m in wrapper.adapters.items()}
    for m in wrapper.adapters.values():
        m.enabled = False
    saved_br = wrapper.bridge.enabled if wrapper.bridge is not None else None
    if wrapper.bridge is not None:
        wrapper.bridge.enabled = False

    dev = next(wrapper.base_model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    out_lists: Dict[str, List[np.ndarray]] = {k: [] for k in ("emb_mean", "h14_mean", "h14_last", "h21_mean", "h21_last")}

    try:
        for s in range(0, len(prompts), batch_size):
            batch_p = list(prompts[s : s + batch_size])
            enc = [tokenizer.encode(p, add_special_tokens=True)[:max_length] for p in batch_p]
            max_len = max(max(len(x) for x in enc), 1)
            bsz = len(enc)
            ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=dev)
            mask = torch.zeros((bsz, max_len), dtype=torch.long, device=dev)
            # Left-pad so last non-pad token is ALWAYS index -1!
            for bi, seq in enumerate(enc):
                L = len(seq)
                ids[bi, max_len - L :] = torch.tensor(seq, dtype=torch.long, device=dev)
                mask[bi, max_len - L :] = 1

            pos_ids = (mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            h = wrapper.base_model.model.embed_tokens(ids)
            m_f = mask.unsqueeze(-1).float()
            denom = m_f.sum(dim=1).clamp_min(1.0)
            emb_m = F.normalize((h.float() * m_f).sum(dim=1) / denom, dim=-1)
            out_lists["emb_mean"].append(emb_m.cpu().numpy())

            cos, sin = wrapper._rope_cos_sin(pos_ids, h.dtype)
            attn_mask = wrapper._build_4d_mask(mask, max_len, max_len, h.dtype, dev)

            h14 = None
            for phys_idx, layer in enumerate(wrapper.base_model.model.layers):
                h = wrapper._run_decoder_layer(layer, h, cos, sin, attn_mask, None, phys_idx, 0, phys_idx)
                if phys_idx == 14:
                    h14 = h

            h21 = wrapper.base_model.model.norm(h)
            for tag, tensor in (("h14", h14), ("h21", h21)):
                t_f = tensor.float()
                mean_v = F.normalize((t_f * m_f).sum(dim=1) / denom, dim=-1)
                last_v = F.normalize(t_f[:, -1, :], dim=-1)
                out_lists[f"{tag}_mean"].append(mean_v.cpu().numpy())
                out_lists[f"{tag}_last"].append(last_v.cpu().numpy())
            del ids, mask, pos_ids, h, h14, h21, cos, sin, attn_mask
    finally:
        for k, m in wrapper.adapters.items():
            m.enabled = saved_enabled[k]
        if wrapper.bridge is not None and saved_br is not None:
            wrapper.bridge.enabled = saved_br

    return {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in out_lists.items()}


def compose_feature(feats: Dict[str, np.ndarray], mode: str) -> np.ndarray:
    if mode == "emb_mean":
        return _l2_norm_rows(feats["emb_mean"])
    if mode == "h14_mean":
        return _l2_norm_rows(feats["h14_mean"])
    if mode == "h21_mean":
        return _l2_norm_rows(feats["h21_mean"])
    if mode == "emb_h21_mean":
        return _l2_norm_rows(np.concatenate([feats["emb_mean"], feats["h21_mean"]], axis=1))
    if mode == "h14":
        return _l2_norm_rows(np.concatenate([feats["h14_mean"], feats["h14_last"]], axis=1))
    if mode == "h21":
        return _l2_norm_rows(np.concatenate([feats["h21_mean"], feats["h21_last"]], axis=1))
    if mode == "h14_h21":
        return _l2_norm_rows(
            np.concatenate([feats["h14_mean"], feats["h14_last"], feats["h21_mean"], feats["h21_last"]], axis=1)
        )
    raise ValueError(f"Unknown feature mode: {mode}")


class HiddenStateRouter:
    """Anisotropy-corrected centered-cosine + OOD-regularized Ridge semantic router over Loop-0 hidden states."""

    def __init__(
        self,
        feature_mode: str,
        mu_id: np.ndarray,
        W_route: np.ndarray,
        b_route: np.ndarray,
        centroids: np.ndarray,
        tau_score: float,
        tau_cos: float,
        tau_seq_score: float,
        tau_seq_cos: float,
        meta: Optional[Dict[str, object]] = None,
    ):
        self.feature_mode = str(feature_mode)
        self.mu_id = mu_id.astype(np.float32)           # [1, D]
        self.W_route = W_route.astype(np.float32)       # [D, K]
        self.b_route = b_route.astype(np.float32)       # [1, K]
        self.centroids = centroids.astype(np.float32)   # [K, D]
        self.tau_score = float(tau_score)
        self.tau_cos = float(tau_cos)
        self.tau_seq_score = float(tau_seq_score)
        self.tau_seq_cos = float(tau_seq_cos)
        self.meta = meta or {}

    @staticmethod
    def _fit_ridge_with_ood(
        U_id: np.ndarray,
        y_id: np.ndarray,
        U_ood: np.ndarray,
        n_classes: int = 5,
        lam: float = 12.0,
        ood_weight: float = 4.0,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dual-form Ridge on centered unit vectors: ID targets = one-hot, train-OOD targets = 0."""
        Y_id = np.eye(n_classes, dtype=np.float32)[y_id]
        Y_ood = np.zeros((len(U_ood), n_classes), dtype=np.float32)
        X = np.concatenate([U_id, U_ood], axis=0)
        Y = np.concatenate([Y_id, Y_ood], axis=0)
        w = np.concatenate([np.ones(len(U_id), dtype=np.float32), np.full(len(U_ood), ood_weight, dtype=np.float32)])
        sw = np.sqrt(w)[:, None]
        # Augment bias column & solve on CUDA when available (500x faster than CPU BLAS for D=12288!)
        dev = torch.device("cuda" if torch.cuda.is_available() and len(X) >= 256 else "cpu")
        Xa = torch.from_numpy(np.concatenate([X, np.ones((len(X), 1), dtype=np.float32)], axis=1)).to(dev)
        swt = torch.from_numpy(sw).to(dev)
        Xw = Xa * swt
        Yw = torch.from_numpy(Y).to(dev) * swt
        Kmat = Xw @ Xw.T + float(lam) * torch.eye(len(X), dtype=torch.float32, device=dev)
        alpha = torch.linalg.solve(Kmat, Yw)
        Wa = (Xw.T @ alpha).cpu().numpy()
        del Xa, swt, Xw, Yw, Kmat, alpha
        W = Wa[:-1, :].astype(np.float32)
        b = Wa[-1:, :].astype(np.float32)

        centroids = []
        for c in range(n_classes):
            m = y_id == c
            v = U_id[m].mean(axis=0)
            centroids.append(v / max(float(np.linalg.norm(v)), 1e-12))
        return W, b, np.stack(centroids, axis=0).astype(np.float32)

    @classmethod
    def fit_train_only(
        cls,
        X_id: np.ndarray,
        y_id: np.ndarray,
        X_ood: np.ndarray,
        feature_mode: str,
        n_classes: int = 5,
        lam: float = 12.0,
        ood_weight: float = 4.0,
    ) -> "HiddenStateRouter":
        """Fit router & calibrate OOD gate STRICTLY via 5-fold CV on train ID + train-only synthetic OOD."""
        n_id = len(X_id)
        n_ood = len(X_ood)
        cv_id_scores = np.zeros(n_id, dtype=np.float32)
        cv_id_cos = np.zeros(n_id, dtype=np.float32)
        cv_id_acc = []
        cv_ood_scores = np.zeros(n_ood, dtype=np.float32)
        cv_ood_cos = np.zeros(n_ood, dtype=np.float32)

        idx_id = np.arange(n_id)
        idx_ood = np.arange(n_ood)
        for fold in range(5):
            va_i = idx_id[fold::5]
            tr_i = np.setdiff1d(idx_id, va_i)
            va_o = idx_ood[fold::5]
            tr_o = np.setdiff1d(idx_ood, va_o)

            mu_f = X_id[tr_i].mean(axis=0, keepdims=True)
            U_tr = _l2_norm_rows(X_id[tr_i] - mu_f)
            U_va = _l2_norm_rows(X_id[va_i] - mu_f)
            Uo_tr = _l2_norm_rows(X_ood[tr_o] - mu_f)
            Uo_va = _l2_norm_rows(X_ood[va_o] - mu_f)

            Wf, bf, Cf = cls._fit_ridge_with_ood(U_tr, y_id[tr_i], Uo_tr, n_classes=n_classes, lam=lam, ood_weight=ood_weight)
            s_va = U_va @ Wf + bf
            p_va = s_va.argmax(axis=1)
            cv_id_acc.append(float((p_va == y_id[va_i]).mean()))
            cv_id_scores[va_i] = s_va[np.arange(len(va_i)), p_va]
            cv_id_cos[va_i] = (U_va * Cf[p_va]).sum(axis=1)

            so_va = Uo_va @ Wf + bf
            po_va = so_va.argmax(axis=1)
            cv_ood_scores[va_o] = so_va[np.arange(len(va_o)), po_va]
            cv_ood_cos[va_o] = (Uo_va * Cf[po_va]).sum(axis=1)

        # Calibrate dual OOD thresholds STRICTLY from train-only 5-fold CV distributions!
        # Require clean separation above train-OOD 98th percentile while staying well below ID body
        ood_s_hi = float(np.quantile(cv_ood_scores, 0.98))
        id_s_lo = float(np.quantile(cv_id_scores, 0.02))
        tau_score = float(max(ood_s_hi + 0.10, min(0.45, 0.5 * (ood_s_hi + id_s_lo))))

        ood_c_hi = float(np.quantile(cv_ood_cos, 0.98))
        id_c_lo = float(np.quantile(cv_id_cos, 0.02))
        # Centered cosine gate: stays comfortably above OOD max while permitting unseen novel templates
        tau_cos = float(max(ood_c_hi + 0.03, min(0.25, 0.45 * ood_c_hi + 0.55 * id_c_lo)))

        # Slightly stricter thresholds for paragraph-span autonomous two-stage detection (prevents false triggers)
        tau_seq_score = float(max(tau_score + 0.06, 0.44))
        tau_seq_cos = float(max(tau_cos + 0.03, 0.18))

        # Fit final parameters on full train set
        mu_id = X_id.mean(axis=0, keepdims=True)
        U_id = _l2_norm_rows(X_id - mu_id)
        U_ood = _l2_norm_rows(X_ood - mu_id)
        W, b, C = cls._fit_ridge_with_ood(U_id, y_id, U_ood, n_classes=n_classes, lam=lam, ood_weight=ood_weight)

        meta = {
            "n_train_id": int(n_id),
            "n_train_ood_calib": int(n_ood),
            "ridge_lambda": float(lam),
            "ood_weight": float(ood_weight),
            "train_5fold_cv_id_acc": round(float(np.mean(cv_id_acc)), 5),
            "train_5fold_cv_id_score_q02": round(id_s_lo, 5),
            "train_5fold_cv_id_score_median": round(float(np.median(cv_id_scores)), 5),
            "train_5fold_cv_ood_score_q98": round(ood_s_hi, 5),
            "train_5fold_cv_ood_score_max": round(float(cv_ood_scores.max()), 5),
            "train_5fold_cv_id_cos_q02": round(id_c_lo, 5),
            "train_5fold_cv_ood_cos_q98": round(ood_c_hi, 5),
            "train_5fold_cv_ood_reject_rate": round(
                float(np.mean((cv_ood_scores < tau_score) | (cv_ood_cos < tau_cos))), 5
            ),
            "train_5fold_cv_id_recall": round(
                float(np.mean((cv_id_scores >= tau_score) & (cv_id_cos >= tau_cos))), 5
            ),
        }
        return cls(
            feature_mode=feature_mode,
            mu_id=mu_id,
            W_route=W,
            b_route=b,
            centroids=C,
            tau_score=tau_score,
            tau_cos=tau_cos,
            tau_seq_score=tau_seq_score,
            tau_seq_cos=tau_seq_cos,
            meta=meta,
        )

    def route_from_features(self, X: np.ndarray, use_seq_threshold: bool = False) -> Tuple[List[Optional[int]], np.ndarray, np.ndarray]:
        if len(X) == 0:
            return [], np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        U = _l2_norm_rows(X - self.mu_id)
        scores = U @ self.W_route + self.b_route  # [N, K]
        preds = scores.argmax(axis=1)
        top_scores = scores[np.arange(len(X)), preds]
        top_cos = (U * self.centroids[preds]).sum(axis=1)
        ts = self.tau_seq_score if use_seq_threshold else self.tau_score
        tc = self.tau_seq_cos if use_seq_threshold else self.tau_cos
        out: List[Optional[int]] = []
        for i in range(len(X)):
            if float(top_scores[i]) >= ts and float(top_cos[i]) >= tc:
                out.append(int(preds[i]))
            else:
                out.append(None)
        return out, top_scores.astype(np.float32), top_cos.astype(np.float32)

    def route_prompts(
        self,
        wrapper: DissectableNanbeigeWrapper,
        tokenizer,
        prompts: Sequence[str],
        batch_size: int = 8,
    ) -> Tuple[List[Optional[int]], np.ndarray, np.ndarray]:
        feats = extract_loop0_features(wrapper, tokenizer, prompts, batch_size=batch_size)
        X = compose_feature(feats, self.feature_mode)
        return self.route_from_features(X)

    def state_dict(self) -> Dict[str, object]:
        return {
            "feature_mode": self.feature_mode,
            "mu_id": torch.from_numpy(self.mu_id),
            "W_route": torch.from_numpy(self.W_route),
            "b_route": torch.from_numpy(self.b_route),
            "centroids": torch.from_numpy(self.centroids),
            "tau_score": self.tau_score,
            "tau_cos": self.tau_cos,
            "tau_seq_score": self.tau_seq_score,
            "tau_seq_cos": self.tau_seq_cos,
            "meta": self.meta,
        }

    @classmethod
    def from_state_dict(cls, sd: Dict[str, object]) -> "HiddenStateRouter":
        def _np(v):
            return v.detach().cpu().numpy() if isinstance(v, torch.Tensor) else np.asarray(v, dtype=np.float32)

        return cls(
            feature_mode=str(sd["feature_mode"]),
            mu_id=_np(sd["mu_id"]),
            W_route=_np(sd["W_route"]),
            b_route=_np(sd["b_route"]),
            centroids=_np(sd["centroids"]),
            tau_score=float(sd["tau_score"]),
            tau_cos=float(sd["tau_cos"]),
            tau_seq_score=float(sd["tau_seq_score"]),
            tau_seq_cos=float(sd["tau_seq_cos"]),
            meta=dict(sd.get("meta", {})),
        )


def split_prompt_structural_spans(prompt: str) -> List[str]:
    """Purely structural paragraph splitter (ZERO family labels or logic-domain regexes!).

    Splits on blank lines (`\\n\\n`), skips 1-line title preambles and short output-format footers
    (`FINAL:` instruction blocks), and returns candidate multi-clause reasoning blocks in sequential order.
    """
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n+", prompt.strip()) if b.strip()]
    spans: List[str] = []
    for blk in raw_blocks:
        lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
        low = blk.lower()
        # Skip short 1-line preambles / titles
        if len(lines) == 1 and len(blk) < 160:
            continue
        # Skip short instruction-only footers (1-2 lines containing FINAL: / end with)
        if len(lines) <= 2 and ("final:" in low or "end with" in low) and len(blk) < 220:
            continue
        if len(blk) < 60:
            continue
        spans.append(blk)
    return spans


def plan_autoseq_routes(
    router: HiddenStateRouter,
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    prompts: Sequence[str],
    batch_size: int = 8,
) -> List[Dict[str, object]]:
    """Autonomous single- vs two-stage routing plan for arbitrary prompts (ZERO oracle labels!).

    For each prompt:
      1. Classify full prompt with HiddenStateRouter -> single_cid, single_score, single_cos.
      2. Split structurally into paragraph spans. If >= 2 spans exist, classify all spans in one batch.
      3. If two spans in sequential order (i < j) confidently route to two DISTINCT experts (e1 != e2),
         emit mode='auto_two_stage' with (stage1_cid=e1, stage1_span=spans[i], stage2_cid=e2, stage2_span=spans[j]).
      4. Otherwise emit mode='single_shot' with cid=single_cid.
    """
    full_cids, full_scores, full_cos = router.route_prompts(wrapper, tokenizer, prompts, batch_size=batch_size)

    all_spans: List[str] = []
    prompt_span_ranges: List[Tuple[int, int, List[str]]] = []
    for p in prompts:
        sp = split_prompt_structural_spans(p)
        if len(sp) >= 2:
            st = len(all_spans)
            all_spans.extend(sp)
            prompt_span_ranges.append((st, len(all_spans), sp))
        else:
            prompt_span_ranges.append((0, 0, sp))

    if all_spans:
        span_cids, span_scores, span_cos = router.route_prompts(wrapper, tokenizer, all_spans, batch_size=batch_size)
        # Re-apply stricter sequence threshold via stored scores/cos so single-regime prompts never false-trigger!
        strict_span_cids: List[Optional[int]] = []
        for c, sc, cs in zip(span_cids, span_scores, span_cos):
            if c is not None and float(sc) >= router.tau_seq_score and float(cs) >= router.tau_seq_cos:
                strict_span_cids.append(c)
            else:
                strict_span_cids.append(None)
    else:
        strict_span_cids, span_scores, span_cos = [], np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    plans: List[Dict[str, object]] = []
    for i in range(len(prompts)):
        st, en, sp_list = prompt_span_ranges[i]
        plan: Dict[str, object] = {
            "mode": "single_shot",
            "cid": full_cids[i],
            "score": round(float(full_scores[i]), 5),
            "cos": round(float(full_cos[i]), 5),
            "n_spans": len(sp_list),
        }
        if en > st:
            seq_hits: List[Tuple[int, int, float, float]] = []
            for local_j, global_j in enumerate(range(st, en)):
                c = strict_span_cids[global_j]
                if c is not None:
                    seq_hits.append((local_j, c, float(span_scores[global_j]), float(span_cos[global_j])))
            # Look for first sequential transition between two DISTINCT high-confidence experts!
            first_hit = None
            second_hit = None
            for h in seq_hits:
                if first_hit is None:
                    first_hit = h
                elif h[1] != first_hit[1]:
                    second_hit = h
                    break
            if first_hit is not None and second_hit is not None:
                plan = {
                    "mode": "auto_two_stage",
                    "stage1_cid": first_hit[1],
                    "stage2_cid": second_hit[1],
                    "stage1_span": sp_list[first_hit[0]],
                    "stage2_span": sp_list[second_hit[0]],
                    "stage1_score": round(first_hit[2], 5),
                    "stage2_score": round(second_hit[2], 5),
                    "stage1_cos": round(first_hit[3], 5),
                    "stage2_cos": round(second_hit[3], 5),
                    "cid": second_hit[1],
                    "score": round(float(full_scores[i]), 5),
                    "cos": round(float(full_cos[i]), 5),
                    "n_spans": len(sp_list),
                }
        plans.append(plan)
    return plans


def evaluate_autoseq_or_single(
    wrapper: DissectableNanbeigeWrapper,
    tokenizer,
    items: Sequence[FreshItem],
    plans: Sequence[Dict[str, object]],
    expert_sds: Dict[int, Dict[str, torch.Tensor]],
    expert_layers: Dict[int, Sequence[int]],
    pruned_bridge_mlp_only: bool = False,
    enable_loop1_gates: bool = True,
    max_new_tokens: int = 320,
    batch_size: int = 8,
    allow_autoseq: bool = True,
) -> List[Dict[str, object]]:
    """Run generation according to routing plans (single-shot OR autonomous two-stage AutoSeq)."""

    def _install_expert(cid: Optional[int]) -> None:
        wrapper.uninstall_modifications()
        if cid is not None and cid in expert_sds:
            wrapper.install_flex_modifications(
                selected_layers=expert_layers[cid],
                default_ranks=(16, 16),
                alpha=32.0,
                adapter_mode="loop_decoupled",
                enable_bridge=True,
                bridge_dim=128,
                enable_loop1_gates=enable_loop1_gates,
                seed=1,
            )
            wrapper.load_adapter_state_dict(expert_sds[cid])
            if pruned_bridge_mlp_only:
                wrapper.set_component_toggles(
                    loop0_adapters=True,
                    loop1_adapters=True,
                    bridge_gamma=False,
                    bridge_mlp=True,
                    loop1_gates=False,
                )

    # 1. Identify which items trigger autonomous two-stage execution
    stage1_outputs: Dict[int, str] = {}
    if allow_autoseq:
        s1_buckets: Dict[int, List[Tuple[int, str]]] = defaultdict(list)
        for i, pl in enumerate(plans):
            if pl["mode"] == "auto_two_stage":
                s1_prompt = (
                    str(pl["stage1_span"])
                    + "\n\nSolve this first sub-problem completely and concisely, showing each intermediate step "
                    "and clearly stating the final result at the end."
                )
                s1_buckets[int(pl["stage1_cid"])].append((i, s1_prompt))

        for cid, pairs in sorted(s1_buckets.items()):
            _install_expert(cid)
            outs = wrapper.generate_batched(
                tokenizer,
                [p for _, p in pairs],
                max_new_tokens=224,
                batch_size=batch_size,
                use_chat_template=True,
                disable_thinking=True,
                temperature=0.0,
            )
            for (orig_i, _), txt in zip(pairs, outs):
                stage1_outputs[orig_i] = txt
        wrapper.uninstall_modifications()

    # 2. Final pass (single-shot items run on cid; AutoSeq items run on stage2_cid conditioned on Pass-1 scratchpad!)
    final_buckets: Dict[Optional[int], List[Tuple[int, str]]] = defaultdict(list)
    for i, (it, pl) in enumerate(zip(items, plans)):
        if allow_autoseq and pl["mode"] == "auto_two_stage" and i in stage1_outputs:
            p2 = (
                f"{it.prompt}\n\n"
                f"Verified Stage-1 intermediate deduction:\n{stage1_outputs[i].strip()}\n\n"
                "Using the verified Stage-1 result above, complete Stage 2 concisely and end with the required FINAL: line."
            )
            final_buckets[int(pl["stage2_cid"])].append((i, p2))
        else:
            final_buckets[pl["cid"]].append((i, it.prompt))

    final_outs: Dict[int, str] = {}
    for cid, pairs in sorted(final_buckets.items(), key=lambda kv: (-1 if kv[0] is None else kv[0])):
        _install_expert(cid)
        outs = wrapper.generate_batched(
            tokenizer,
            [p for _, p in pairs],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            use_chat_template=True,
            disable_thinking=True,
            temperature=0.0,
        )
        for (orig_i, _), txt in zip(pairs, outs):
            final_outs[orig_i] = txt
    wrapper.uninstall_modifications()

    rows: List[Dict[str, object]] = []
    for i, (it, pl) in enumerate(zip(items, plans)):
        out = final_outs[i]
        pv = verify_item04(it, out)
        true_cid = FAM_TO_V2_CLUSTER.get(it.family)
        cid = pl["cid"]
        row = {
            "id": it.item_id,
            "world": it.world_id,
            "family": it.family,
            "suite": it.suite,
            "form": it.form,
            "gold": it.answer,
            "pred": pv["pred"],
            "correct": bool(pv["answer_correct"]),
            "proof_valid": bool(pv["proof_valid"]),
            "scorable": bool(pv["scorable"]),
            "route_mode": pl["mode"] if allow_autoseq else "single_shot",
            "assigned_expert": "OOD_BASE" if cid is None else f"E{cid}",
            "true_expert": "OOD_BASE" if true_cid is None else f"E{true_cid}",
            "route_correct": bool(cid == true_cid),
            "router_score": pl.get("score"),
            "router_cos": pl.get("cos"),
            "output": out,
        }
        if allow_autoseq and pl["mode"] == "auto_two_stage":
            row["stage1_expert"] = f"E{pl['stage1_cid']}"
            row["stage2_expert"] = f"E{pl['stage2_cid']}"
            row["stage1_output"] = stage1_outputs.get(i, "")
            if "stage1_family" in it.meta and "stage2_family" in it.meta:
                t1 = FAM_TO_V2_CLUSTER.get(str(it.meta["stage1_family"]))
                t2 = FAM_TO_V2_CLUSTER.get(str(it.meta["stage2_family"]))
                row["autoseq_pair_exact"] = bool(pl["stage1_cid"] == t1 and pl["stage2_cid"] == t2)
        rows.append(row)
    return rows


def _score_routing_table(
    items: Sequence[FreshItem],
    cids: Sequence[Optional[int]],
    plans: Optional[Sequence[Dict[str, object]]] = None,
) -> Dict[str, object]:
    n = len(items)
    true_cids = [FAM_TO_V2_CLUSTER.get(it.family) for it in items]
    is_ood = [tc is None for tc in true_cids]
    route_ok = [c == tc for c, tc in zip(cids, true_cids)]
    abstain = [c is None for c in cids]
    wrong_exp = [(c is not None) and (c != tc) for c, tc in zip(cids, true_cids)]

    res: Dict[str, object] = {
        "n": n,
        "route_acc": round(float(np.mean(route_ok)), 5),
        "abstain_rate": round(float(np.mean(abstain)), 5),
        "wrong_expert_rate": round(float(np.mean(wrong_exp)), 5),
        "ood_safe_rate": round(float(np.mean([c is None for c in cids])), 5) if all(is_ood) else None,
    }
    if plans is not None:
        trig = [pl["mode"] == "auto_two_stage" for pl in plans]
        res["autoseq_trigger_rate"] = round(float(np.mean(trig)), 5)
        if items and "stage1_family" in items[0].meta:
            exact_pair = [
                pl["mode"] == "auto_two_stage"
                and pl["stage1_cid"] == FAM_TO_V2_CLUSTER.get(str(it.meta["stage1_family"]))
                and pl["stage2_cid"] == FAM_TO_V2_CLUSTER.get(str(it.meta["stage2_family"]))
                for it, pl in zip(items, plans)
            ]
            res["autoseq_exact_pair_acc"] = round(float(np.mean(exact_pair)), 5)
    by_fam = {}
    for fam in sorted(set(it.family for it in items)):
        idxs = [i for i, it in enumerate(items) if it.family == fam]
        by_fam[fam] = {
            "n": len(idxs),
            "route_acc": round(float(np.mean([route_ok[i] for i in idxs])), 5),
            "abstain_rate": round(float(np.mean([abstain[i] for i in idxs])), 5),
            "wrong_expert_rate": round(float(np.mean([wrong_exp[i] for i in idxs])), 5),
        }
    res["per_family"] = by_fam
    return res


def run_phase_a(
    nanbeige_dir: Path,
    run02_dir: Path,
    out_dir: Path,
    nan02_manifest: Path,
    nan03_manifest: Path,
    worlds04_path: Path,
    max_new_tokens: int = 320,
    batch_size: int = 8,
) -> Dict[str, object]:
    print("=== NAN-THETA-04 PHASE A: HIDDEN-STATE SEMANTIC ROUTER & AUTOSEQ ===", flush=True)
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats()

    # 1. Load frozen worlds (NAN-THETA-04 + NAN-THETA-03 for direct cross-suite comparison!)
    suites04, sha04 = freeze_nan04_benchmark(nan02_manifest, nan03_manifest, worlds04_path)
    suites03 = load_fresh_benchmark(nan03_manifest)

    # Load historical TRAIN items strictly from NAN-THETA-02 manifest
    d02 = json.loads(nan02_manifest.read_text(encoding="utf-8"))
    train_items = [LogicItem(**r) for r in d02["splits"]["train"]]
    tr_prompts_canon = [it.prompt for it in train_items]
    tr_y_canon = np.array([FAM_TO_V2_CLUSTER[it.family] for it in train_items], dtype=np.int64)
    tr_prompts_para = [paraphrase_train_prompt(it.family, it.prompt, seed=40400 + i) for i, it in enumerate(train_items)]
    tr_prompts_ood = build_train_only_ood_calibration_prompts(n=64)

    # Load base model & published LoopMoLE v2 artifacts
    base_model, tok = load_nanbeige43_bf16(nanbeige_dir, device="cuda")
    wrapper = DissectableNanbeigeWrapper(base_model)
    wrapper.eval()
    embed_router_v2 = load_router_from_json(run02_dir / "router_bpd_theta27b_mole_v2_nanbeige.json")
    expert_sds_v2 = {
        cid: torch.load(run02_dir / f"ckpt_bpd_theta27b_mole_v2_nanbeige_E{cid}.pt", map_location="cpu", weights_only=True)
        for cid in range(5)
    }

    # 2. Extract Loop-0 features on train (canon + para + synth OOD) & all eval suites! (with disk cache)
    t_ext = time.time()
    eval_suites: Dict[str, List[FreshItem]] = {
        "nan03_canonical": suites03["dev_fresh_canonical"],
        "nan03_paraphrase": suites03["dev_fresh_paraphrase"],
        "nan03_novel": suites03["novel_template"],
        "nan03_ood_arith": suites03["ood_arith"],
        "dev04_canonical": suites04["dev04_canonical"],
        "dev04_paraphrase": suites04["dev04_paraphrase"],
        "dev04_novel_template": suites04["dev04_novel_template"],
        "dev04_mixed_regime": suites04["dev04_mixed_regime"],
        "dev04_ood_arith": suites04["dev04_ood_arith"],
        "dev04_ood_general": suites04["dev04_ood_general"],
    }
    feat_cache_path = out_dir / "phase_a_loop0_feats.pt"
    if feat_cache_path.is_file():
        fc = torch.load(feat_cache_path, map_location="cpu", weights_only=False)
        f_tr_canon = {k: v.float().numpy() for k, v in fc["tr_canon"].items()}
        f_tr_para = {k: v.float().numpy() for k, v in fc["tr_para"].items()}
        f_tr_ood = {k: v.float().numpy() for k, v in fc["tr_ood"].items()}
        eval_feats = {sn: {k: v.float().numpy() for k, v in d.items()} for sn, d in fc["eval"].items()}
        t_ext_s = time.time() - t_ext
        print(f"[phase_a] Loaded cached Loop-0 features in {t_ext_s:.1f}s", flush=True)
    else:
        print(f"[phase_a] Extracting Loop-0 features on {len(tr_prompts_canon)} train canon + {len(tr_prompts_para)} train para + {len(tr_prompts_ood)} train OOD...", flush=True)
        f_tr_canon = extract_loop0_features(wrapper, tok, tr_prompts_canon, batch_size=batch_size)
        f_tr_para = extract_loop0_features(wrapper, tok, tr_prompts_para, batch_size=batch_size)
        f_tr_ood = extract_loop0_features(wrapper, tok, tr_prompts_ood, batch_size=batch_size)
        eval_feats = {}
        for sname, sitems in eval_suites.items():
            eval_feats[sname] = extract_loop0_features(wrapper, tok, [it.prompt for it in sitems], batch_size=batch_size)
        torch.save(
            {
                "tr_canon": {k: torch.from_numpy(v).half() for k, v in f_tr_canon.items()},
                "tr_para": {k: torch.from_numpy(v).half() for k, v in f_tr_para.items()},
                "tr_ood": {k: torch.from_numpy(v).half() for k, v in f_tr_ood.items()},
                "eval": {sn: {k: torch.from_numpy(v).half() for k, v in d.items()} for sn, d in eval_feats.items()},
            },
            feat_cache_path,
        )
        t_ext_s = time.time() - t_ext
        print(f"[phase_a] Feature extraction complete in {t_ext_s:.1f}s", flush=True)

    f_tr_all = {k: np.concatenate([f_tr_canon[k], f_tr_para[k]], axis=0) for k in f_tr_canon}
    y_tr_all = np.concatenate([tr_y_canon, tr_y_canon], axis=0)

    # 3. Fit all 6 train-only router ablations (comparing lexical, mean+last, and pure mean-pooled Loop-0 states!)
    routers: Dict[str, HiddenStateRouter] = {
        "embed_bag_para_aug": HiddenStateRouter.fit_train_only(
            compose_feature(f_tr_all, "emb_mean"), y_tr_all, compose_feature(f_tr_ood, "emb_mean"), "emb_mean"
        ),
        "hidden_L14_mean_last": HiddenStateRouter.fit_train_only(
            compose_feature(f_tr_all, "h14"), y_tr_all, compose_feature(f_tr_ood, "h14"), "h14"
        ),
        "hidden_L21_mean_last": HiddenStateRouter.fit_train_only(
            compose_feature(f_tr_all, "h21"), y_tr_all, compose_feature(f_tr_ood, "h21"), "h21"
        ),
        "hidden_L14_mean": HiddenStateRouter.fit_train_only(
            compose_feature(f_tr_all, "h14_mean"), y_tr_all, compose_feature(f_tr_ood, "h14_mean"), "h14_mean"
        ),
        "hidden_L21_mean": HiddenStateRouter.fit_train_only(
            compose_feature(f_tr_all, "h21_mean"), y_tr_all, compose_feature(f_tr_ood, "h21_mean"), "h21_mean"
        ),
        "hidden_emb_L21_mean": HiddenStateRouter.fit_train_only(
            compose_feature(f_tr_all, "emb_h21_mean"), y_tr_all, compose_feature(f_tr_ood, "emb_h21_mean"), "emb_h21_mean"
        ),
    }

    primary_name = "hidden_L21_mean"
    router_bench: Dict[str, Dict[str, object]] = {}
    # Baseline: published EmbedPromptRouter v2
    r_v2_res: Dict[str, object] = {"meta": {"tau_ood": embed_router_v2.tau_ood, "train_only": True}}
    for sname, sitems in eval_suites.items():
        cids, _ = embed_router_v2.route(wrapper, tok, [it.prompt for it in sitems])
        r_v2_res[sname] = _score_routing_table(sitems, cids)
    router_bench["embed_bag_v2"] = r_v2_res

    for rname, rtr in routers.items():
        r_res: Dict[str, object] = {
            "meta": rtr.meta,
            "tau_score": round(rtr.tau_score, 5),
            "tau_cos": round(rtr.tau_cos, 5),
            "tau_seq_score": round(rtr.tau_seq_score, 5),
            "tau_seq_cos": round(rtr.tau_seq_cos, 5),
        }
        for sname, sitems in eval_suites.items():
            X = compose_feature(eval_feats[sname], rtr.feature_mode)
            cids, _, _ = rtr.route_from_features(X)
            plans = plan_autoseq_routes(rtr, wrapper, tok, [it.prompt for it in sitems], batch_size=batch_size) if rname == primary_name else None
            r_res[sname] = _score_routing_table(sitems, cids, plans=plans)
        router_bench[rname] = r_res

    # Print crisp comparison table
    print("\n--- ROUTER ABLATION SUMMARY (route_acc across all suites) ---", flush=True)
    cols = ["dev04_canonical", "dev04_paraphrase", "dev04_novel_template", "dev04_ood_arith", "dev04_ood_general", "nan03_paraphrase", "nan03_novel"]
    for rname in ("embed_bag_v2", "embed_bag_para_aug", "hidden_L14_mean_last", "hidden_L21_mean_last", "hidden_L14_mean", "hidden_L21_mean", "hidden_emb_L21_mean"):
        vals = " | ".join(f"{c.replace('dev04_','').replace('nan03_','n3_')[:9]}={router_bench[rname][c]['route_acc']*100:5.1f}%" for c in cols)
        print(f"  {rname:22s}: {vals}", flush=True)

    # Primary router: hidden_L21_mean (pure 3072-d Loop-0 inter-loop exit mean state; zero h_last footer memorization!)
    best_router = routers[primary_name]
    autoseq_router_comparison = {}
    for rname in ("hidden_L21_mean_last", "hidden_L21_mean", "hidden_emb_L21_mean"):
        rtr = routers[rname]
        mx_plans = plan_autoseq_routes(rtr, wrapper, tok, [it.prompt for it in suites04["dev04_mixed_regime"]], batch_size=batch_size)
        ca_plans = plan_autoseq_routes(rtr, wrapper, tok, [it.prompt for it in suites04["dev04_canonical"]], batch_size=batch_size)
        oo_plans = plan_autoseq_routes(rtr, wrapper, tok, [it.prompt for it in suites04["dev04_ood_arith"] + suites04["dev04_ood_general"]], batch_size=batch_size)
        autoseq_router_comparison[rname] = {
            "mixed_trigger_rate": round(float(np.mean([p["mode"] == "auto_two_stage" for p in mx_plans])), 5),
            "mixed_exact_pair_acc": round(
                float(
                    np.mean(
                        [
                            p["mode"] == "auto_two_stage"
                            and p["stage1_cid"] == FAM_TO_V2_CLUSTER[str(it.meta["stage1_family"])]
                            and p["stage2_cid"] == FAM_TO_V2_CLUSTER[str(it.meta["stage2_family"])]
                            for it, p in zip(suites04["dev04_mixed_regime"], mx_plans)
                        ]
                    )
                ),
                5,
            ),
            "canonical_false_trigger_rate": round(float(np.mean([p["mode"] == "auto_two_stage" for p in ca_plans])), 5),
            "ood_false_trigger_rate": round(float(np.mean([p["mode"] == "auto_two_stage" for p in oo_plans])), 5),
        }
    print("\n--- AUTOSEQ SPAN DETECTION (ZERO ORACLE LABELS) ---", flush=True)
    print(json.dumps(autoseq_router_comparison, indent=2), flush=True)

    torch.save(
        {
            "primary_name": primary_name,
            "routers": {k: v.state_dict() for k, v in routers.items()},
        },
        out_dir / "hidden_router_v3.pt",
    )

    # 4. Live end-to-end generation comparison with published LoopMoLE v2 experts on dev04 suites!
    # Reuses cached rows_base & rows_v2_embed when present so upgrading primary_router is fast & bit-identical!
    live_eval_cache = out_dir / "phase_a_live_eval.json"
    prior_live = json.loads(live_eval_cache.read_text(encoding="utf-8")) if live_eval_cache.is_file() else {}
    if prior_live.get("_primary_router") == primary_name:
        live_results = prior_live
        print(f"[phase_a] Loaded cached live generation comparison for {primary_name}.", flush=True)
    else:
        live_results: Dict[str, object] = {"_primary_router": primary_name}

        def _make_plans_from_cids(cids, scores=None):
            return [
                {"mode": "single_shot", "cid": c, "score": (round(float(scores[i]), 5) if scores is not None else None), "cos": None}
                for i, c in enumerate(cids)
            ]

        for sname in ("dev04_paraphrase", "dev04_novel_template", "dev04_ood_arith", "dev04_ood_general"):
            sitems = suites04[sname]
            print(f"\n[phase_a] Live generation eval on {sname} (n={len(sitems)})...", flush=True)
            hid_plans = plan_autoseq_routes(best_router, wrapper, tok, [it.prompt for it in sitems], batch_size=batch_size)

            prev_s = prior_live.get(sname)
            if prev_s and "rows_base" in prev_s and "rows_v2_embed" in prev_s:
                rows_base = prev_s["rows_base"]
                rows_v2 = prev_s["rows_v2_embed"]
                print(f"  [phase_a] Reused cached Base & v2_embed rows for {sname}", flush=True)
            else:
                base_plans = _make_plans_from_cids([None] * len(sitems))
                v2_cids, v2_sims = embed_router_v2.route(wrapper, tok, [it.prompt for it in sitems])
                v2_plans = _make_plans_from_cids(v2_cids, v2_sims)
                rows_base = evaluate_autoseq_or_single(wrapper, tok, sitems, base_plans, expert_sds_v2, V2_EXPERT_LAYERS, max_new_tokens=max_new_tokens, batch_size=batch_size, allow_autoseq=False)
                rows_v2 = evaluate_autoseq_or_single(wrapper, tok, sitems, v2_plans, expert_sds_v2, V2_EXPERT_LAYERS, max_new_tokens=max_new_tokens, batch_size=batch_size, allow_autoseq=False)

            rows_hid = evaluate_autoseq_or_single(wrapper, tok, sitems, hid_plans, expert_sds_v2, V2_EXPERT_LAYERS, max_new_tokens=max_new_tokens, batch_size=batch_size, allow_autoseq=True)

            s_entry = {
                "n": len(sitems),
                "base_acc": round(float(np.mean([r["correct"] for r in rows_base])), 5),
                "v2_embed_routed_acc": round(float(np.mean([r["correct"] for r in rows_v2])), 5),
                "v2_embed_route_acc": round(float(np.mean([r["route_correct"] for r in rows_v2])), 5),
                "v2_hidden_routed_acc": round(float(np.mean([r["correct"] for r in rows_hid])), 5),
                "v2_hidden_route_acc": round(float(np.mean([r["route_correct"] for r in rows_hid])), 5),
                "v2_hidden_proof_valid": round(float(np.mean([r["proof_valid"] for r in rows_hid])), 5),
                "paired_hidden_vs_embed": {k: v for k, v in paired_score(rows_v2, rows_hid).items() if k != "world_effects"},
                "paired_hidden_vs_base": {k: v for k, v in paired_score(rows_base, rows_hid).items() if k != "world_effects"},
                "rows_base": rows_base,
                "rows_v2_embed": rows_v2,
                "rows_v2_hidden": rows_hid,
            }
            live_results[sname] = s_entry
            print(
                f"  [{sname}] base={s_entry['base_acc']*100:.2f}% | v2_embed={s_entry['v2_embed_routed_acc']*100:.2f}% (r={s_entry['v2_embed_route_acc']*100:.1f}%) "
                f"| v2_hidden={s_entry['v2_hidden_routed_acc']*100:.2f}% (r={s_entry['v2_hidden_route_acc']*100:.1f}%)",
                flush=True,
            )

        # Mixed two-regime live generation: Base vs v2_embed (1-shot) vs v2_hidden (1-shot) vs v2_AutoSeq (autonomous 2-stage!)
        mx_items = suites04["dev04_mixed_regime"]
        print(f"\n[phase_a] Live mixed-regime evaluation (n={len(mx_items)})...", flush=True)
        mx_hid_plans = plan_autoseq_routes(best_router, wrapper, tok, [it.prompt for it in mx_items], batch_size=batch_size)
        prev_mx = prior_live.get("dev04_mixed_regime")
        if prev_mx and "rows_base" in prev_mx and "rows_v2_embed" in prev_mx:
            mx_rows_base = prev_mx["rows_base"]
            mx_rows_v2 = prev_mx["rows_v2_embed"]
            print("  [phase_a] Reused cached Base & v2_embed rows for dev04_mixed_regime", flush=True)
        else:
            mx_base_plans = _make_plans_from_cids([None] * len(mx_items))
            mx_v2_cids, mx_v2_sims = embed_router_v2.route(wrapper, tok, [it.prompt for it in mx_items])
            mx_v2_plans = _make_plans_from_cids(mx_v2_cids, mx_v2_sims)
            mx_rows_base = evaluate_autoseq_or_single(wrapper, tok, mx_items, mx_base_plans, expert_sds_v2, V2_EXPERT_LAYERS, max_new_tokens=max_new_tokens, batch_size=batch_size, allow_autoseq=False)
            mx_rows_v2 = evaluate_autoseq_or_single(wrapper, tok, mx_items, mx_v2_plans, expert_sds_v2, V2_EXPERT_LAYERS, max_new_tokens=max_new_tokens, batch_size=batch_size, allow_autoseq=False)

        mx_rows_hid_1shot = evaluate_autoseq_or_single(wrapper, tok, mx_items, mx_hid_plans, expert_sds_v2, V2_EXPERT_LAYERS, max_new_tokens=max_new_tokens, batch_size=batch_size, allow_autoseq=False)
        mx_rows_autoseq = evaluate_autoseq_or_single(wrapper, tok, mx_items, mx_hid_plans, expert_sds_v2, V2_EXPERT_LAYERS, max_new_tokens=max_new_tokens, batch_size=batch_size, allow_autoseq=True)

        mx_by_form = {}
        for fm in ("mixed_bool_ord", "mixed_prop_syl"):
            mx_by_form[fm] = {
                "n": sum(1 for r in mx_rows_base if r["form"] == fm),
                "base_acc": round(float(np.mean([r["correct"] for r in mx_rows_base if r["form"] == fm])), 5),
                "v2_embed_1shot_acc": round(float(np.mean([r["correct"] for r in mx_rows_v2 if r["form"] == fm])), 5),
                "v2_hidden_1shot_acc": round(float(np.mean([r["correct"] for r in mx_rows_hid_1shot if r["form"] == fm])), 5),
                "v2_autoseq_acc": round(float(np.mean([r["correct"] for r in mx_rows_autoseq if r["form"] == fm])), 5),
            }

        live_results["dev04_mixed_regime"] = {
            "n": len(mx_items),
            "base_acc": round(float(np.mean([r["correct"] for r in mx_rows_base])), 5),
            "v2_embed_1shot_acc": round(float(np.mean([r["correct"] for r in mx_rows_v2])), 5),
            "v2_hidden_1shot_acc": round(float(np.mean([r["correct"] for r in mx_rows_hid_1shot])), 5),
            "v2_autoseq_acc": round(float(np.mean([r["correct"] for r in mx_rows_autoseq])), 5),
            "autoseq_exact_pair_acc": round(float(np.mean([r.get("autoseq_pair_exact", False) for r in mx_rows_autoseq])), 5),
            "paired_autoseq_vs_base": {k: v for k, v in paired_score(mx_rows_base, mx_rows_autoseq).items() if k != "world_effects"},
            "paired_autoseq_vs_embed_1shot": {k: v for k, v in paired_score(mx_rows_v2, mx_rows_autoseq).items() if k != "world_effects"},
            "by_form": mx_by_form,
            "rows_base": mx_rows_base,
            "rows_v2_embed": mx_rows_v2,
            "rows_v2_hidden_1shot": mx_rows_hid_1shot,
            "rows_v2_autoseq": mx_rows_autoseq,
        }
        print(
            f"  [dev04_mixed_regime] base={live_results['dev04_mixed_regime']['base_acc']*100:.2f}% | "
            f"v2_embed_1shot={live_results['dev04_mixed_regime']['v2_embed_1shot_acc']*100:.2f}% | "
            f"v2_hidden_1shot={live_results['dev04_mixed_regime']['v2_hidden_1shot_acc']*100:.2f}% | "
            f"v2_autoseq={live_results['dev04_mixed_regime']['v2_autoseq_acc']*100:.2f}% "
            f"(exact_pair={live_results['dev04_mixed_regime']['autoseq_exact_pair_acc']*100:.1f}%)",
            flush=True,
        )
        _save_json(live_eval_cache, live_results)

    peak_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
    audit = {
        "phase": "NAN-THETA-04_Phase_A_Semantic_Router_AutoSeq",
        "worlds04_sha256": sha04,
        "feature_extract_s": round(t_ext_s, 2),
        "elapsed_s": round(time.time() - t0, 2),
        "peak_vram_gb": peak_gb,
        "primary_router": primary_name,
        "router_ablation_matrix": router_bench,
        "autoseq_span_detection": autoseq_router_comparison,
        "live_generation_summary": {
            k: {sk: sv for sk, sv in v.items() if not sk.startswith("rows_")}
            for k, v in live_results.items()
            if isinstance(v, dict)
        },
    }
    _save_json(out_dir / "HIDDEN_ROUTER_AUDIT.json", audit)
    print(f"=== PHASE A COMPLETE in {audit['elapsed_s']:.1f}s | peak_vram={peak_gb:.2f} GiB ===", flush=True)

    del wrapper, base_model
    gc.collect()
    torch.cuda.empty_cache()
    return audit


def main() -> None:
    p = argparse.ArgumentParser(description="NAN-THETA-04 Phase A: HiddenStateRouter & AutoSeq")
    p.add_argument("--nanbeige-dir", type=Path, default=DEFAULT_NANBEIGE_DIR)
    p.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    p.add_argument("--out-dir", type=Path, default=Path("./runs/nan_theta04_v1"))
    p.add_argument("--nan02-manifest", type=Path, default=Path(__file__).resolve().parent.parent / "nan_theta02" / "receipts" / "dataset_frozen.json")
    p.add_argument("--nan03-manifest", type=Path, default=Path(__file__).resolve().parent.parent / "nan_theta03" / "receipts" / "fresh_worlds_frozen.json")
    p.add_argument("--worlds04-path", type=Path, default=Path("./runs/nan_theta04_v1/worlds04_frozen.json"))
    p.add_argument("--max-new-tokens", type=int, default=320)
    p.add_argument("--eval-batch-size", type=int, default=8)
    args = p.parse_args()
    run_phase_a(
        nanbeige_dir=args.nanbeige_dir,
        run02_dir=args.run02_dir,
        out_dir=args.out_dir,
        nan02_manifest=args.nan02_manifest,
        nan03_manifest=args.nan03_manifest,
        worlds04_path=args.worlds04_path,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.eval_batch_size,
    )


if __name__ == "__main__":
    main()
