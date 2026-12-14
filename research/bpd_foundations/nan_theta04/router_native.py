"""NAN-THETA-04 Native Python Selective Router (exact parity with router_reference.mjs) + Feature Extractors.

Implements:
1. Exact Python port of `router_reference.mjs`:
   - `normalize_vec`, `dot_vec`, `group_rows`, `assert_disjoint`
   - `fit_centroids` (equal-world-weighted normalized class centroids)
   - `rank_experts`, `route_feature` (score + margin selective routing -> expert or BASE)
   - `evaluate_policy` (world-level logic routing accuracy, wrong-expert rate, abstention, world-level OOD false activation)
   - `choose_policy` (grid search on disjoint tune split subject to OOD & wrong-expert caps)
   - `independent_risk_audit` (exact one-sided Clopper-Pearson upper confidence bound after policy lock)
2. Feature extractors (frozen Base model, NO adapters installed, NO metadata at inference!):
   - `extract_embed_features`: mean input token embeddings (matches EmbedPromptRouter)
   - `extract_hidden_features`: truncated Loop-0 forward through max(layers) (e.g. L10, L14 -> 15/44 of a full looped pass!)
     returning mean-pooled prompt hidden states at each requested layer + exact timing/FLOPs telemetry.
   - `LexicalFeatureExtractor`: inexpensive TF-IDF word/char + prompt-length feature extractor (exposes lexical shortcuts).
   - `CenteredFeatureTransform`: strictly train-only mean subtraction (fixes transformer anisotropy) before L2 normalization.
   - `OriginalEmbedScorer`: exact original EmbedPromptRouter scoring with optional (score, margin) threshold recalibration.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..nan_theta02.nanbeige_deep_mod import LoopedNanbeigeWrapper, format_logic_prompt

EXPERT_LABELS: Tuple[str, ...] = ("E0", "E1", "E2", "E3", "E4")
FAMILY_TO_EXPERT: Dict[str, str] = {
    "constraint_order": "E0",
    "syllogism_fol": "E1",
    "knights_knaves": "E2",
    "bool_circuit": "E3",
    "prop_deduction": "E4",
}
EXPERT_TO_CID: Dict[str, Optional[int]] = {"E0": 0, "E1": 1, "E2": 2, "E3": 3, "E4": 4, "BASE": None}


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


# ---------------------------------------------------------------------------
# 1. Exact Python Mirror of router_reference.mjs
# ---------------------------------------------------------------------------

def normalize_vec(v: Sequence[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    _check(arr.ndim == 1 and arr.size > 0 and bool(np.all(np.isfinite(arr))), "invalid feature")
    n = float(np.linalg.norm(arr))
    _check(n > 0.0 and math.isfinite(n), "zero or nonfinite feature")
    return arr / n


def dot_vec(a: Sequence[float], b: Sequence[float]) -> float:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    _check(aa.shape == bb.shape and aa.ndim == 1, "dimension mismatch")
    return float(np.dot(aa, bb))


def group_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    worlds: Dict[str, List[Dict[str, Any]]] = {}
    ids = set()
    for r in rows:
        _check(
            isinstance(r.get("id"), str) and bool(r["id"])
            and isinstance(r.get("world"), str) and bool(r["world"])
            and isinstance(r.get("label"), str) and bool(r["label"]),
            "invalid row",
        )
        _check(r["id"] not in ids, "duplicate id")
        ids.add(r["id"])
        w = r["world"]
        if w not in worlds:
            worlds[w] = []
        g = worlds[w]
        _check(not g or g[0]["label"] == r["label"], "world label mismatch")
        g.append(r)
    return worlds


def assert_disjoint(*splits: Sequence[Dict[str, Any]]) -> None:
    seen_w = set()
    seen_ids = set()
    for rows in splits:
        for w in group_rows(rows).keys():
            _check(w not in seen_w, "world split leakage")
            seen_w.add(w)
        for r in rows:
            _check(r["id"] not in seen_ids, "id split leakage")
            seen_ids.add(r["id"])


def fit_centroids(train: Sequence[Dict[str, Any]]) -> Dict[str, List[float]]:
    by_label: Dict[str, List[np.ndarray]] = defaultdict(list)
    dim: Optional[int] = None
    for rs in group_rows(train).values():
        label = rs[0]["label"]
        if label == "BASE":
            continue
        us = [normalize_vec(r["feature"]) for r in rs]
        if dim is None:
            dim = us[0].size
        _check(all(u.size == dim for u in us), "dimension mismatch")
        avg = np.mean(np.stack(us, axis=0), axis=0)
        by_label[label].append(avg)
    _check(len(by_label) >= 2, "need two or more experts")
    out: Dict[str, List[float]] = {}
    for k in sorted(by_label.keys()):
        vs = by_label[k]
        _check(all(v.size == dim for v in vs), "dimension mismatch")
        c = normalize_vec(np.sum(np.stack(vs, axis=0), axis=0))
        out[k] = c.tolist()
    return out


def rank_experts(centroids: Dict[str, Sequence[float]], feature: Sequence[float]) -> Dict[str, Any]:
    v = normalize_vec(feature)
    scored = []
    for label, c in centroids.items():
        scored.append((label, dot_vec(c, v)))
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    _check(len(scored) >= 2, "need two experts")
    return {
        "label": scored[0][0],
        "score": float(scored[0][1]),
        "margin": float(scored[0][1] - scored[1][1]),
        "runner_up": scored[1][0],
    }


def route_feature(
    centroids: Dict[str, Sequence[float]],
    feature: Sequence[float],
    policy: Dict[str, float],
) -> Dict[str, Any]:
    sc = float(policy["score"])
    mg = float(policy["margin"])
    _check(math.isfinite(sc) and math.isfinite(mg) and mg >= 0.0, "invalid policy")
    r = rank_experts(centroids, feature)
    action = r["label"] if (r["score"] >= sc and r["margin"] >= mg) else "BASE"
    return {**r, "action": action}


def evaluate_policy_from_ranked(
    rows: Sequence[Dict[str, Any]],
    ranked_by_id: Dict[str, Dict[str, Any]],
    policy: Dict[str, float],
) -> Dict[str, Any]:
    """Fast exact equivalent of router_reference.mjs::evaluate using pre-ranked scores."""
    sc = float(policy["score"])
    mg = float(policy["margin"])
    _check(math.isfinite(sc) and math.isfinite(mg) and mg >= 0.0, "invalid policy")
    ood = false_act = logic = 0
    correct = wrong = abstain = 0.0
    worlds = group_rows(rows)
    for rs in worlds.values():
        actions = [
            ranked_by_id[r["id"]]["label"]
            if (ranked_by_id[r["id"]]["score"] >= sc and ranked_by_id[r["id"]]["margin"] >= mg)
            else "BASE"
            for r in rs
        ]
        if rs[0]["label"] == "BASE":
            ood += 1
            if any(a != "BASE" for a in actions):
                false_act += 1
        else:
            logic += 1
            n_r = float(len(rs))
            correct += sum(1 for a in actions if a == rs[0]["label"]) / n_r
            wrong += sum(1 for a in actions if a != "BASE" and a != rs[0]["label"]) / n_r
            abstain += sum(1 for a in actions if a == "BASE") / n_r
    _check(ood > 0 and logic > 0, "need logic and OOD worlds")
    return {
        "ood_worlds": ood,
        "false_activation_worlds": false_act,
        "logic_worlds": logic,
        "correct_route": correct / logic,
        "wrong_expert": wrong / logic,
        "abstention": abstain / logic,
    }


def evaluate_policy(
    centroids: Dict[str, Sequence[float]],
    rows: Sequence[Dict[str, Any]],
    policy: Dict[str, float],
) -> Dict[str, Any]:
    ranked = {r["id"]: rank_experts(centroids, r["feature"]) for r in rows}
    return evaluate_policy_from_ranked(rows, ranked, policy)


def choose_policy(
    centroids: Dict[str, Sequence[float]],
    tune: Sequence[Dict[str, Any]],
    grid: Sequence[Dict[str, float]],
    max_ood: float = 0.0,
    max_wrong: float = 0.02,
    ranked_override: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    _check(len(grid) > 0 and max_ood >= 0.0 and max_wrong >= 0.0, "invalid grid")
    ranked = ranked_override if ranked_override is not None else {r["id"]: rank_experts(centroids, r["feature"]) for r in tune}
    scored = [{"policy": dict(p), "metrics": evaluate_policy_from_ranked(tune, ranked, p)} for p in grid]
    eligible = [
        x for x in scored
        if (x["metrics"]["false_activation_worlds"] / x["metrics"]["ood_worlds"] <= max_ood)
        and (x["metrics"]["wrong_expert"] <= max_wrong)
    ]
    eligible.sort(
        key=lambda x: (
            -x["metrics"]["correct_route"],
            x["metrics"]["wrong_expert"],
            -x["policy"]["score"],
            -x["policy"]["margin"],
        )
    )
    return {"selected": eligible[0] if eligible else None, "all": scored, "n_candidates": len(grid)}


def independent_risk_audit(ood_worlds: int, false_activation_worlds: int, alpha: float = 0.05) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound (matches router_reference.mjs)."""
    n, k = int(ood_worlds), int(false_activation_worlds)
    _check(n > 0 and 0 <= k <= n and 0.0 < alpha < 1.0, "invalid risk sample")
    if k == n:
        return 1.0
    if k == 0:
        return float(1.0 - (alpha ** (1.0 / n)))

    def cdf(p: float) -> float:
        log_term = n * math.log1p(-p)
        s = log_term
        for i in range(1, k + 1):
            log_term += math.log(n - i + 1) - math.log(i) + math.log(p) - math.log1p(-p)
            m = max(s, log_term)
            s = m + math.log(math.exp(s - m) + math.exp(log_term - m))
        return math.exp(s)

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if cdf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return float(hi)


# ---------------------------------------------------------------------------
# 2. Train-Only Feature Transforms & Lexical Baseline
# ---------------------------------------------------------------------------

class CenteredFeatureTransform:
    """Strictly train-only mean centering (fixes transformer hidden-state anisotropy) before L2 normalization."""

    def __init__(self, mean_vec: np.ndarray):
        self.mean_vec = np.asarray(mean_vec, dtype=np.float64)

    @classmethod
    def fit(cls, features: np.ndarray) -> "CenteredFeatureTransform":
        arr = np.asarray(features, dtype=np.float64)
        norms = np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-12)
        unit = arr / norms
        return cls(unit.mean(axis=0))

    def transform(self, features: np.ndarray) -> np.ndarray:
        arr = np.asarray(features, dtype=np.float64)
        norms = np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-12)
        centered = (arr / norms) - self.mean_vec[None, :]
        cnorms = np.linalg.norm(centered, axis=1, keepdims=True).clip(min=1e-12)
        return centered / cnorms


class LexicalFeatureExtractor:
    """Inexpensive pure-CPU lexical + length baseline (word unigrams/bigrams + prompt structure stats)."""

    def __init__(self, vocab: Dict[str, int], idf: np.ndarray, stat_mean: np.ndarray, stat_std: np.ndarray):
        self.vocab = vocab
        self.idf = idf.astype(np.float64)
        self.stat_mean = stat_mean.astype(np.float64)
        self.stat_std = stat_std.astype(np.float64)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        toks = re.findall(r"[a-zA-Z0-9_]+|[=<>!?:;+\-*/()]", text.lower())
        bigrams = [f"{toks[i]}_{toks[i+1]}" for i in range(len(toks) - 1)]
        return toks + bigrams

    @staticmethod
    def _stats(text: str) -> np.ndarray:
        n_char = len(text)
        lines = text.splitlines()
        n_lines = len(lines)
        n_digits = sum(ch.isdigit() for ch in text)
        n_bullets = sum(1 for ln in lines if ln.lstrip().startswith(("-", "*")))
        n_eq = text.count("=")
        n_quotes = text.count('"')
        return np.array(
            [
                math.log1p(n_char),
                math.log1p(n_lines),
                n_digits / max(n_char, 1),
                n_bullets / max(n_lines, 1),
                n_eq / max(n_char, 1),
                n_quotes / max(n_char, 1),
            ],
            dtype=np.float64,
        )

    @classmethod
    def fit(cls, train_prompts: Sequence[str], max_vocab: int = 1024) -> "LexicalFeatureExtractor":
        df: Counter = Counter()
        n_docs = len(train_prompts)
        stats_mat = []
        for p in train_prompts:
            for tok in set(cls._tokenize(p)):
                df[tok] += 1
            stats_mat.append(cls._stats(p))
        top_toks = [t for t, _c in df.most_common(max_vocab)]
        vocab = {t: i for i, t in enumerate(top_toks)}
        idf = np.array([math.log((1.0 + n_docs) / (1.0 + df[t])) + 1.0 for t in top_toks], dtype=np.float64)
        sm = np.stack(stats_mat, axis=0)
        return cls(vocab=vocab, idf=idf, stat_mean=sm.mean(axis=0), stat_std=sm.std(axis=0).clip(min=1e-6))

    def transform(self, prompts: Sequence[str]) -> np.ndarray:
        V = len(self.vocab)
        out = np.zeros((len(prompts), V + 6), dtype=np.float64)
        for i, p in enumerate(prompts):
            cnt = Counter(self._tokenize(p))
            for tok, c in cnt.items():
                j = self.vocab.get(tok)
                if j is not None:
                    out[i, j] = (1.0 + math.log(c)) * self.idf[j]
            nrm = float(np.linalg.norm(out[i, :V]))
            if nrm > 1e-12:
                out[i, :V] /= nrm
            st = (self._stats(p) - self.stat_mean) / self.stat_std
            st_nrm = float(np.linalg.norm(st))
            if st_nrm > 1e-12:
                st = (st / st_nrm) * 0.25
            out[i, V:] = st
            tot = float(np.linalg.norm(out[i]))
            if tot > 1e-12:
                out[i] /= tot
            else:
                out[i, -1] = 1.0
        return out


# ---------------------------------------------------------------------------
# 3. Native GPU Feature Extractors (Frozen Unmodified Base, Truncated Loop-0!)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def extract_embed_features(
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    prompts: Sequence[str],
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Mean-pooled frozen embed_tokens representation (identical to EmbedPromptRouter)."""
    assert len(wrapper.adapters) == 0 and wrapper.bridge is None, "Feature extraction requires unmodified frozen Base!"
    t0 = time.time()
    emb_w = wrapper.base_model.model.embed_tokens.weight.detach()
    dev = emb_w.device
    vecs = []
    tot_toks = 0
    for p in prompts:
        ids = torch.tensor(tokenizer.encode(p, add_special_tokens=False), dtype=torch.long, device=dev)
        tot_toks += int(ids.numel())
        v = emb_w[ids].float().mean(dim=0)
        v = F.normalize(v, dim=0).cpu().numpy()
        vecs.append(v)
    elapsed = time.time() - t0
    return np.stack(vecs, axis=0).astype(np.float32), {
        "n_prompts": len(prompts),
        "total_tokens": tot_toks,
        "elapsed_s": round(elapsed, 4),
        "ms_per_prompt": round(1000.0 * elapsed / max(len(prompts), 1), 3),
        "layers_executed": 0,
        "frac_of_full_looped_prefill": 0.0,
    }


@torch.inference_mode()
def extract_hidden_features(
    wrapper: LoopedNanbeigeWrapper,
    tokenizer,
    prompts: Sequence[str],
    layers: Sequence[int] = (10, 14),
    batch_size: int = 8,
    use_chat_template: bool = True,
    disable_thinking: bool = True,
) -> Tuple[Dict[int, np.ndarray], Dict[str, float]]:
    """Truncated Loop-0 Base hidden-state pooling up to max(layers) (e.g., L14 = 15/44 logical layers!).

    Runs strictly on the frozen unmodified Base model (zero adapter leakage!).
    Mean-pools over non-padding tokens of the prompt and L2-normalizes each vector.
    Also logs exact elapsed wall time and layer-fraction cost relative to a full 44-logical-layer prefill.
    """
    assert len(wrapper.adapters) == 0 and wrapper.bridge is None, "Feature extraction requires unmodified frozen Base!"
    was_train = wrapper.training
    wrapper.eval()
    device = next(wrapper.base_model.parameters()).device
    req_layers = sorted(set(int(l) for l in layers))
    max_layer = max(req_layers)
    assert 0 <= max_layer < wrapper.n_phys

    formatted = [
        format_logic_prompt(tokenizer, p, disable_thinking=disable_thinking) if use_chat_template else p
        for p in prompts
    ]
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    out_by_layer: Dict[int, List[np.ndarray]] = {l: [] for l in req_layers}
    tot_toks = 0
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    try:
        for start in range(0, len(formatted), batch_size):
            chunk = formatted[start : start + batch_size]
            enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            tot_toks += int(mask.sum().item())

            bsz, q_len = ids.shape
            pos_all = (mask.long().cumsum(dim=-1) - 1).clamp_min(0)
            h = wrapper.base_model.model.embed_tokens(ids)
            cos, sin = wrapper._rope_cos_sin(pos_all, h.dtype)
            attn_mask = wrapper._build_4d_mask(mask, q_len, q_len, h.dtype, device)

            m_f = mask.float().unsqueeze(-1)  # [B, S, 1]
            denom = m_f.sum(dim=1).clamp_min(1.0)  # [B, 1]

            for phys_idx in range(max_layer + 1):
                layer = wrapper.base_model.model.layers[phys_idx]
                h = wrapper._run_decoder_layer(layer, h, cos, sin, attn_mask, None, phys_idx, 0, phys_idx)
                if phys_idx in out_by_layer:
                    pooled = (h.float() * m_f).sum(dim=1) / denom  # [B, D]
                    pooled = F.normalize(pooled, dim=-1).cpu().numpy().astype(np.float32)
                    out_by_layer[phys_idx].append(pooled)
            del ids, mask, h, cos, sin, attn_mask
    finally:
        tokenizer.padding_side = orig_side
        if was_train:
            wrapper.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    n_exec = max_layer + 1
    total_logical = wrapper.n_phys * wrapper.num_loops
    return (
        {l: np.concatenate(chunks, axis=0) for l, chunks in out_by_layer.items()},
        {
            "n_prompts": len(prompts),
            "total_tokens": tot_toks,
            "elapsed_s": round(elapsed, 4),
            "ms_per_prompt": round(1000.0 * elapsed / max(len(prompts), 1), 3),
            "layers_executed": n_exec,
            "total_logical_layers": total_logical,
            "frac_of_full_looped_prefill": round(n_exec / float(total_logical), 4),
            "safe_base_prefix_reusable_on_ood": True,
        },
    )


def concat_normalized_features(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Concatenate two L2-normalized feature arrays and re-normalize to unit norm."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    aa = aa / np.linalg.norm(aa, axis=1, keepdims=True).clip(min=1e-12)
    bb = bb / np.linalg.norm(bb, axis=1, keepdims=True).clip(min=1e-12)
    cat = np.concatenate([aa, bb], axis=1)
    return (cat / np.linalg.norm(cat, axis=1, keepdims=True).clip(min=1e-12)).astype(np.float32)


def build_router_rows(items: Sequence[Any], features: np.ndarray) -> List[Dict[str, Any]]:
    rows = []
    for i, it in enumerate(items):
        lbl = FAMILY_TO_EXPERT.get(it.family, "BASE")
        rows.append(
            {
                "id": it.item_id,
                "world": it.world_id,
                "label": lbl,
                "feature": features[i].astype(np.float64).tolist(),
            }
        )
    return rows


def build_score_margin_grid(
    ranked_rows: Dict[str, Dict[str, Any]],
    n_score: int = 35,
    margins: Sequence[float] = (0.0, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16),
) -> List[Dict[str, float]]:
    """Deterministic calibration grid covering observed tune score quantiles and fixed margins."""
    scores = sorted(float(v["score"]) for v in ranked_rows.values())
    qs = np.linspace(0.05, 0.995, n_score)
    s_vals = sorted(set(round(float(np.quantile(scores, q)), 6) for q in qs))
    grid = [{"score": float(s), "margin": float(m)} for s in s_vals for m in margins]
    return grid


def rank_with_original_embed_router(router_json: Dict[str, Any], features: np.ndarray, ids: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """Score prompts with the exact frozen NAN-THETA-02 EmbedPromptRouter (Ridge argmax + centroid cosine + margin)."""
    u_mean = np.asarray(router_json["u_mean"], dtype=np.float64)
    W_route = np.asarray(router_json["W_route"], dtype=np.float64)
    centroids = np.asarray(router_json["centroids"], dtype=np.float64)  # [5, 3072]
    U = np.asarray(features, dtype=np.float64)
    U = U / np.linalg.norm(U, axis=1, keepdims=True).clip(min=1e-12)
    logits = (U - u_mean) @ W_route
    pred_c = logits.argmax(axis=1)
    sims = U @ centroids.T  # [N, 5]
    ranked: Dict[str, Dict[str, Any]] = {}
    for i, item_id in enumerate(ids):
        order = np.argsort(-sims[i])
        top1_s = float(sims[i, order[0]])
        top2_s = float(sims[i, order[1]])
        # Preserve original Ridge label prediction with cosine score & centroid margin
        ranked[item_id] = {
            "label": f"E{int(pred_c[i])}",
            "score": top1_s,
            "margin": float(top1_s - top2_s),
            "centroid_top1_label": f"E{int(order[0])}",
        }
    return ranked
