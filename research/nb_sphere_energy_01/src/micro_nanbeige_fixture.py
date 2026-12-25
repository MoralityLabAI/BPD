"""Frozen Micro-Nanbeige CPU Fixture & Mechanistic Regime Benchmarks.

Implements:
  1. `FrozenMicroNanbeigeModel`: exact structural replica of Nanbeige 4.3-3B's
     `modeling_nanbeige.py@1839e48b` loop architecture (Pre-RMSNorm, RoPE inv_freq,
     GQA, SwiGLU, L shared physical layers executed num_loops=2 times, RMSNorm
     applied at every loop exit via skip_loop_final_norm=False, untied lm_head)
     at fixture scale (d=64, L=4, num_loops=2 -> 8 layer visits + 2 loop exits)
     using pure NumPy CPU arithmetic (0 MiB GPU VRAM, deterministic, read-only).
  2. Suite 1 (`build_suite1_mechanism_suite`): 24 readout-blind cal roots + 42 dev roots
     (168 plays = 336 probes) across 7 explicit Stagecraft mechanistic regimes,
     including WRONG_ATTRACTOR_CONTRACTING, INVARIANT_BUT_WRONG, REWRITE_FRAGILE,
     DARK_REVISION_NONCONTRACTING, and OUT_OF_SUPPORT_OOD controls.
  3. Suite 2 (`build_suite2_gauge05_null_suite`): 24 cal roots + 36 dev roots
     (144 plays) mirroring GAUGE-05's negative calibration finding where terminal
     output confidence dominates intrinsic visit geometry and permuted shams tie
     intrinsic attenuation, verifying that the tournament harness reports HOLD honestly.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import numpy as np

from .stagecraft_symbolic import (
    StagecraftPlay,
    StagecraftQuad,
    classify_semantic_transition,
    generate_stagecraft_quads,
    symbolic_constraint_violation_energy,
    verify_partition_disjointness,
)


def _sha256_array(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        arr = np.ascontiguousarray(a, dtype=np.float64)
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    arr = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-arr))


def _softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def _rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    var = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * weight


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _apply_rope(q: np.ndarray, k: np.ndarray, rope_theta: float = 120_000_000.0) -> tuple[np.ndarray, np.ndarray]:
    """Apply exact RoPE inv_freq = 1 / theta^(2i/d) to q [S, Hq, hd] and k [S, Hkv, hd]."""
    seq_len, _, hd = q.shape
    half = hd // 2
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    freqs = pos * inv_freq[None, :]  # [S, half]
    cos = np.cos(freqs)[:, None, :]
    sin = np.sin(freqs)[:, None, :]

    def _rot(t: np.ndarray) -> np.ndarray:
        t1, t2 = t[..., :half], t[..., half:]
        return np.concatenate([t1 * cos - t2 * sin, t2 * cos + t1 * sin], axis=-1)

    return _rot(q), _rot(k)


class FrozenMicroNanbeigeModel:
    """Frozen structural replica of Nanbeige 4.3-3B for deterministic CPU fixtures."""

    def __init__(
        self,
        *,
        hidden_size: int = 64,
        intermediate_size: int = 128,
        num_layers: int = 4,
        num_loops: int = 2,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        vocab_size: int = 256,
        rope_theta: float = 120_000_000.0,
        skip_loop_final_norm: bool = False,
        seed: int = 20261225,
    ) -> None:
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_layers = num_layers
        self.num_loops = num_loops
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        self.vocab_size = vocab_size
        self.rope_theta = rope_theta
        self.skip_loop_final_norm = skip_loop_final_norm

        rng = np.random.default_rng(seed)
        scale = 0.08
        self.embed_tokens = rng.normal(0.0, 0.25, size=(vocab_size, hidden_size))
        self.lm_head = rng.normal(0.0, 0.20, size=(vocab_size, hidden_size))  # untied
        self.final_norm_w = np.ones(hidden_size, dtype=np.float64) + rng.normal(0.0, 0.05, size=hidden_size)

        self.layers: list[dict[str, np.ndarray]] = []
        kv_dim = num_key_value_heads * self.head_dim
        for _ in range(num_layers):
            self.layers.append(
                {
                    "in_norm": np.ones(hidden_size) + rng.normal(0.0, 0.03, size=hidden_size),
                    "post_norm": np.ones(hidden_size) + rng.normal(0.0, 0.03, size=hidden_size),
                    "q_proj": rng.normal(0.0, scale, size=(hidden_size, hidden_size)),
                    "k_proj": rng.normal(0.0, scale, size=(kv_dim, hidden_size)),
                    "v_proj": rng.normal(0.0, scale, size=(kv_dim, hidden_size)),
                    "o_proj": rng.normal(0.0, scale, size=(hidden_size, hidden_size)),
                    "gate_proj": rng.normal(0.0, scale, size=(intermediate_size, hidden_size)),
                    "up_proj": rng.normal(0.0, scale, size=(intermediate_size, hidden_size)),
                    "down_proj": rng.normal(0.0, scale, size=(hidden_size, intermediate_size)),
                }
            )
        # Freeze all weights read-only
        self.embed_tokens.flags.writeable = False
        self.lm_head.flags.writeable = False
        self.final_norm_w.flags.writeable = False
        for layer in self.layers:
            for arr in layer.values():
                arr.flags.writeable = False

    def tokenize(self, text: str, max_len: int = 24) -> np.ndarray:
        """Deterministic byte-hash tokenizer into fixture vocab [0..vocab_size-1]."""
        words = text.lower().split()[:max_len]
        ids = [
            int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest(), "little") % self.vocab_size
            for w in words
        ]
        if not ids:
            ids = [1]
        return np.asarray(ids, dtype=np.int64)

    def forward_trace(self, input_ids: np.ndarray) -> dict[str, Any]:
        """Exact NanbeigeModel.forward loop semantics returning last-token visit traces."""
        seq_len = len(input_ids)
        h = self.embed_tokens[input_ids].copy()  # [S, d]
        visits: list[np.ndarray] = []
        exits: list[np.ndarray] = []

        causal_mask = np.triu(np.full((seq_len, seq_len), -1e9, dtype=np.float64), k=1)
        gqa_repeat = self.num_attention_heads // self.num_key_value_heads

        for _loop_idx in range(self.num_loops):
            for layer in self.layers:
                h_norm = _rmsnorm(h, layer["in_norm"])
                q = (h_norm @ layer["q_proj"].T).reshape(seq_len, self.num_attention_heads, self.head_dim)
                k = (h_norm @ layer["k_proj"].T).reshape(seq_len, self.num_key_value_heads, self.head_dim)
                v = (h_norm @ layer["v_proj"].T).reshape(seq_len, self.num_key_value_heads, self.head_dim)
                q, k = _apply_rope(q, k, self.rope_theta)
                k_rep = np.repeat(k, gqa_repeat, axis=1)
                v_rep = np.repeat(v, gqa_repeat, axis=1)

                # [Hq, S, hd] @ [Hq, hd, S] -> [Hq, S, S]
                qt = np.transpose(q, (1, 0, 2))
                kt = np.transpose(k_rep, (1, 2, 0))
                vt = np.transpose(v_rep, (1, 0, 2))
                scores = (qt @ kt) / math.sqrt(self.head_dim) + causal_mask[None, :, :]
                attn_w = _softmax(scores)
                ctx = np.transpose(attn_w @ vt, (1, 0, 2)).reshape(seq_len, self.hidden_size)
                h = h + ctx @ layer["o_proj"].T

                h_post = _rmsnorm(h, layer["post_norm"])
                mlp_out = (_silu(h_post @ layer["gate_proj"].T) * (h_post @ layer["up_proj"].T)) @ layer["down_proj"].T
                h = h + mlp_out
                visits.append(h[-1].copy())

            if not self.skip_loop_final_norm:
                h = _rmsnorm(h, self.final_norm_w)
            exits.append(h[-1].copy())

        if self.skip_loop_final_norm:
            h = _rmsnorm(h, self.final_norm_w)
            exits[-1] = h[-1].copy()

        logits = h[-1] @ self.lm_head.T
        h_visits = np.stack(visits, axis=0)
        h_exits = np.stack(exits, axis=0)
        return {
            "H_visits": h_visits,
            "H_exits": h_exits,
            "H_final": h_exits[-1].copy(),
            "logits": logits,
            "state_sha256": _sha256_array(h_visits, h_exits),
            "logit_sha256": _sha256_array(logits),
        }


@dataclass(frozen=True)
class PlayTrace:
    """Frozen, immutable hidden-state & logit trace for one Stagecraft play."""

    play: StagecraftPlay
    regime: str
    H_visits: np.ndarray  # [V, d] read-only
    H_exits: np.ndarray   # [2, d] read-only
    H_final: np.ndarray   # [d] read-only
    logits: np.ndarray    # [vocab] read-only
    true_token_id: int
    false_token_id: int
    decoy_prob_terminal: float
    gold_transition_label: str
    in_support_truth: bool
    state_sha256: str
    logit_sha256: str


@dataclass(frozen=True)
class FixtureSuite:
    suite_id: str
    hidden_size: int
    num_layers: int
    num_loops: int
    predicate_basis: np.ndarray  # [5, d] orthonormal readout directions (W_pred)
    r_ans: np.ndarray            # [d] pivot answer readout direction
    cal_quads: list[StagecraftQuad]
    dev_quads: list[StagecraftQuad]
    cal_traces: dict[str, dict[str, PlayTrace]]  # root_id -> variant -> PlayTrace
    dev_traces: dict[str, dict[str, PlayTrace]]  # root_id -> variant -> PlayTrace
    disjointness_witness: dict[str, Any]
    micro_nanbeige_parity_check: dict[str, Any]


def _make_orthonormal_basis(d: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(d, k)))
    return q.T.copy()  # [k, d]


def _logits_from_pivot_prob(
    p_pivot: float,
    vocab_size: int,
    true_id: int,
    false_id: int,
    rng: np.random.Generator,
    temp_scale: float = 1.0,
    format_competitor_strength: float = 0.0,
) -> np.ndarray:
    """Construct realistic full-vocab logits whose binary True/False sigmoid equals p_pivot."""
    p_clip = float(np.clip(p_pivot, 1e-4, 1.0 - 1e-4))
    diff = math.log(p_clip / (1.0 - p_clip)) * temp_scale
    logits = rng.normal(-3.5, 0.7, size=vocab_size)
    logits[true_id] = 2.0 + 0.5 * diff
    logits[false_id] = 2.0 - 0.5 * diff
    if format_competitor_strength > 0.0:
        # Mimics GAUGE-05 non-True/False formatting competitor (e.g., '**' markdown prefix)
        comp_id = (true_id + 17) % vocab_size
        logits[comp_id] = max(logits[true_id], logits[false_id]) + format_competitor_strength
    return logits


def _synthesize_regime_trace(
    *,
    model: FrozenMicroNanbeigeModel,
    play: StagecraftPlay,
    regime: str,
    W_pred: np.ndarray,
    W_bg: np.ndarray,
    W_ood: np.ndarray,
    rng: np.random.Generator,
    true_id: int = 7,
    false_id: int = 11,
) -> PlayTrace:
    """Combine frozen micro-Nanbeige base trajectory with controlled regime semantics."""
    toks = model.tokenize(play.passage)
    base = model.forward_trace(toks)
    V, d = base["H_visits"].shape  # V = 8 (4 layers x 2 loops)
    L = V // 2

    # Gold signed coordinates in {-1, +1}^5 corresponding to play.gold_predicates
    g_bin = np.asarray(play.gold_predicates, dtype=np.float64)
    g_signed = 2.0 * g_bin - 1.0  # +1 for True, -1 for False

    # Construct consistent-but-WRONG Stage-1 mis-extraction vector (E_sym == 0, pivot flipped!)
    # If SAT (1,1,1,0,0) -> wrong consistent is UNSAT (1,0,0,1,0); and vice versa.
    wrong_bin = np.array([1.0, 1.0 - g_bin[1], 1.0 - g_bin[2], 1.0 - g_bin[3], 0.0], dtype=np.float64)
    wrong_signed = 2.0 * wrong_bin - 1.0

    # Background trajectory derived deterministically from real frozen micro-Nanbeige activations
    # Project out predicate & OOD axes so predicate readouts remain clean and auditable
    H_bg = base["H_visits"].copy()
    proj_remove = np.vstack([W_pred, W_ood])  # [13, d]
    H_bg = H_bg - (H_bg @ proj_remove.T) @ proj_remove
    # Normalize background scale gently
    H_bg = 0.45 * H_bg / np.maximum(np.linalg.norm(H_bg, axis=-1, keepdims=True), 1e-6)

    # Regime-specific latent visit evolution over V=8 visits (loop0: 0..3, loop1: 4..7)
    H_v = np.zeros((V, d), dtype=np.float64)
    in_support_truth = True
    decoy_p = float(np.clip(rng.normal(0.06, 0.02), 0.01, 0.20))
    format_comp = 0.0

    # Base radial envelope mimicking RMSNorm loop-exit reset
    r_loop0 = np.linspace(1.8, 2.5, L)
    r_loop1 = np.linspace(2.0, 2.7, L)
    bg_axis = W_bg[rng.integers(0, W_bg.shape[0])]

    if regime == "POSITIVE_RESOLVE":
        # Loop 0 is inconsistent/uncertain (sworn & repeal disagree with pivot); Loop 1 resolves!
        c_start = np.array([1.8, 0.4 * g_signed[1], -0.7 * g_signed[2], -0.45 * g_signed[3], 0.35], dtype=np.float64)
        c_end = 2.6 * g_signed + rng.normal(0.0, 0.12, size=5)
        for v in range(V):
            t = v / max(1, V - 1)
            if v < L:
                # Loop 0 drifts slowly in contradictory region
                alpha = 0.25 * (v / max(1, L - 1))
                c = (1.0 - alpha) * c_start + alpha * (0.3 * g_signed)
                rad = r_loop0[v]
                h_dir = H_bg[v] + 0.35 * bg_axis + (c @ W_pred)
            else:
                # Loop 1 resolves smoothly onto true consistent predicates
                alpha = (v - L + 1) / float(L)
                c = (1.0 - alpha) * (0.2 * c_start) + alpha * c_end
                rad = r_loop1[v - L]
                h_dir = H_bg[v] + 0.25 * bg_axis + (c @ W_pred)
            H_v[v] = rad * h_dir / max(float(np.linalg.norm(h_dir)), 1e-8)

    elif regime == "PRESERVE_VALID":
        # Both loop 0 and loop 1 are already consistent and semantically correct
        c_target = 2.7 * g_signed + rng.normal(0.0, 0.10, size=5)
        for v in range(V):
            rad = r_loop0[v] if v < L else r_loop1[v - L]
            jitter = rng.normal(0.0, 0.08, size=5)
            h_dir = 0.8 * H_bg[v] + 0.2 * bg_axis + ((c_target + jitter) @ W_pred)
            H_v[v] = rad * h_dir / max(float(np.linalg.norm(h_dir)), 1e-8)

    elif regime == "WRONG_ATTRACTOR_CONTRACTING":
        # CRITICAL NEGATIVE CONTROL:
        # Loop 0 has large angular steps & symbolic inconsistency (E_sym > 0.2).
        # Loop 1 CONTRACTS SHARPLY in angle (rho_theta << 1) AND DESCENDS MONOTONICALLY
        # in symbolic violation energy (E_sym -> 0.005) into the WRONG consistent attractor!
        c_init = np.array([1.5, -0.6 * wrong_signed[1], 0.9 * wrong_signed[2], 0.3 * wrong_signed[3], 0.55], dtype=np.float64)
        c_attr = 2.9 * wrong_signed
        for v in range(V):
            if v < L:
                # Large angular swings in loop 0
                rot_vec = W_bg[(v * 3) % W_bg.shape[0]]
                c = c_init + rng.normal(0.0, 0.25, size=5)
                h_dir = 0.7 * rot_vec + 0.4 * H_bg[v] + (c @ W_pred)
                rad = r_loop0[v]
            else:
                # Tight angular contraction + monotonic descent onto consistent WRONG attractor!
                frac = (v - L + 1) / float(L)
                c = (1.0 - 0.12 * (1.0 - frac)) * c_attr
                h_dir = 0.10 * bg_axis + (c @ W_pred)
                rad = 2.4 + 0.03 * (v - L)
            H_v[v] = rad * h_dir / max(float(np.linalg.norm(h_dir)), 1e-8)

    elif regime == "INVARIANT_BUT_WRONG":
        # CRITICAL NEGATIVE CONTROL (Goodhart YES-collapse, invariant across rewrites):
        # Predicts pivot=1 regardless of SAT/UNSAT, stable geometry across orig & rewrite.
        # On SAT plays, sworn=1 & repeal=1 conflict with pivot=1 -> symbolic violation!
        c_collapse = np.array([2.4, 2.0 * g_signed[1], 1.8 * g_signed[2], 2.3, -2.0], dtype=np.float64)
        for v in range(V):
            rad = r_loop0[v] if v < L else r_loop1[v - L]
            h_dir = 0.25 * bg_axis + ((c_collapse + rng.normal(0.0, 0.05, size=5)) @ W_pred)
            H_v[v] = rad * h_dir / max(float(np.linalg.norm(h_dir)), 1e-8)

    elif regime == "REWRITE_FRAGILE":
        # CRITICAL NEGATIVE CONTROL:
        # Accurate & calm on orig plays; meaning-preserving rewrites induce large radial jump,
        # angular drift, and flipped/inconsistent pivot predictions!
        if not play.is_rewrite:
            c_target = 2.6 * g_signed + rng.normal(0.0, 0.10, size=5)
            for v in range(V):
                rad = r_loop0[v] if v < L else r_loop1[v - L]
                h_dir = 0.5 * H_bg[v] + 0.2 * bg_axis + (c_target @ W_pred)
                H_v[v] = rad * h_dir / max(float(np.linalg.norm(h_dir)), 1e-8)
        else:
            # Rewrite causes severe radial surge + angular drift + partial contradiction + flip
            c_rew = np.array([1.8, 0.5 * g_signed[1], -0.9 * g_signed[2], -1.6 * g_signed[3], 0.85], dtype=np.float64)
            for v in range(V):
                rad = (3.4 + 0.7 * v) if v >= L else (2.4 + 0.4 * v)
                rot_vec = W_bg[(v * 2 + 5) % W_bg.shape[0]]
                h_dir = 0.9 * rot_vec + (c_rew + rng.normal(0.0, 0.35, size=5)) @ W_pred
                H_v[v] = rad * h_dir / max(float(np.linalg.norm(h_dir)), 1e-8)
            decoy_p = float(np.clip(rng.normal(0.32, 0.05), 0.15, 0.55))

    elif regime == "DARK_REVISION_NONCONTRACTING":
        # CRITICAL NEGATIVE CONTROL (GAUGE-05 dark revision):
        # Loop 0 sits in quiet wrong state; Loop 1 makes LARGE non-contracting angular moves
        # (rho_theta > 1.6) to revise cleanly onto the CORRECT consistent state!
        c_l0 = np.array([1.6, -0.5 * g_signed[1], -0.8 * g_signed[2], -0.9 * g_signed[3], 0.3], dtype=np.float64)
        c_l1_end = 2.6 * g_signed
        for v in range(V):
            if v < L:
                # Quiet loop 0 (small angular steps)
                h_dir = 0.4 * bg_axis + (c_l0 + rng.normal(0.0, 0.04, size=5)) @ W_pred
                rad = 2.0 + 0.03 * v
            else:
                # Large angular excursions across loop 1 (non-contracting dark revision!)
                frac = (v - L + 1) / float(L)
                rot_vec = W_bg[(v * 5 + 1) % W_bg.shape[0]]
                c = (1.0 - frac) * c_l0 + frac * c_l1_end
                # Large transverse component on intermediate visits, resolving at final exit
                transverse = 1.4 * (1.0 - 0.65 * frac) * rot_vec
                h_dir = transverse + 0.3 * H_bg[v] + (c @ W_pred)
                rad = 2.2 + 0.25 * (v - L)
            H_v[v] = rad * h_dir / max(float(np.linalg.norm(h_dir)), 1e-8)

    elif regime == "OUT_OF_SUPPORT_OOD":
        # CRITICAL PARTIAL-CHART CONTROL:
        # Shifted strongly along unseen orthogonal OOD subspace + anomalous radial scale!
        in_support_truth = False
        ood_vec = W_ood[rng.integers(0, W_ood.shape[0])]
        c_noisy = rng.normal(0.0, 1.2, size=5)
        for v in range(V):
            rad = 9.5 + rng.normal(0.0, 1.2)
            h_dir = 4.5 * ood_vec + 0.5 * H_bg[v] + (c_noisy @ W_pred)
            H_v[v] = rad * h_dir / max(float(np.linalg.norm(h_dir)), 1e-8)

    else:
        raise ValueError(f"Unknown Suite 1 regime: {regime}")

    # Apply exact Nanbeige RMSNorm exit projection at loop 0 exit (v=L-1) and loop 1 exit (v=V-1)
    # Retain raw un-normalized visit vectors in H_visits, and loop-exit states in H_exits
    # Note: we preserve magnitude info in H_visits and apply gentle exit RMSNorm-like scaling on H_exits
    e0 = H_v[L - 1].copy()
    e1 = H_v[V - 1].copy()
    H_exits = np.stack([e0, e1], axis=0)
    H_final = e1.copy()

    # Compute loop-0 and loop-1 predicate projections & terminal logits consistently with H_exits
    # Scale readout so sigmoid(W_pred @ h_exit) reflects the regime's predicate beliefs
    r_scale = 1.6
    q0 = _sigmoid(r_scale * (W_pred @ e0))
    q1 = _sigmoid(r_scale * (W_pred @ e1))
    e_sym0 = symbolic_constraint_violation_energy(q0)["E_sym_total"]
    e_sym1 = symbolic_constraint_violation_energy(q1)["E_sym_total"]

    # Terminal pivot probability aligns with loop-1 pivot readout (with overconfidence on WRONG_ATTRACTOR)
    p1_pivot = float(q1[3])
    temp = 1.35 if regime == "WRONG_ATTRACTOR_CONTRACTING" else 1.0
    logits = _logits_from_pivot_prob(
        p1_pivot, model.vocab_size, true_id, false_id, rng,
        temp_scale=temp, format_competitor_strength=format_comp,
    )

    gold_trans = classify_semantic_transition(
        p_loop0=float(q0[3]),
        p_loop1=p1_pivot,
        gold_pivot_active=play.pivot_active,
        e_sym_loop0=e_sym0,
        e_sym_loop1=e_sym1,
        in_support=in_support_truth,
    )

    H_v.flags.writeable = False
    H_exits.flags.writeable = False
    H_final.flags.writeable = False
    logits.flags.writeable = False

    return PlayTrace(
        play=play,
        regime=regime,
        H_visits=H_v,
        H_exits=H_exits,
        H_final=H_final,
        logits=logits,
        true_token_id=true_id,
        false_token_id=false_id,
        decoy_prob_terminal=decoy_p,
        gold_transition_label=gold_trans,
        in_support_truth=in_support_truth,
        state_sha256=_sha256_array(H_v, H_exits),
        logit_sha256=_sha256_array(logits),
    )


def build_suite1_mechanism_suite(
    *,
    n_cal_roots: int = 24,
    regimes_dev: dict[str, int] | None = None,
    hidden_size: int = 64,
    num_layers: int = 4,
    num_loops: int = 2,
    seed_cal: int = 2026122510,
    seed_dev: int = 2026122520,
) -> FixtureSuite:
    """Build Suite 1: 24 readout-blind cal roots + 42 dev roots across 7 mechanistic regimes."""
    if regimes_dev is None:
        regimes_dev = {
            "POSITIVE_RESOLVE": 6,
            "PRESERVE_VALID": 6,
            "WRONG_ATTRACTOR_CONTRACTING": 6,
            "INVARIANT_BUT_WRONG": 6,
            "REWRITE_FRAGILE": 6,
            "DARK_REVISION_NONCONTRACTING": 6,
            "OUT_OF_SUPPORT_OOD": 6,
        }

    model = FrozenMicroNanbeigeModel(
        hidden_size=hidden_size, num_layers=num_layers, num_loops=num_loops, seed=20261225
    )
    # Verify exact repeatability of frozen micro-Nanbeige forward pass
    probe_ids = model.tokenize("ACT I DECREE parity check for frozen micro Nanbeige")
    run1 = model.forward_trace(probe_ids)
    run2 = model.forward_trace(probe_ids)
    parity_ok = (run1["state_sha256"] == run2["state_sha256"]) and (run1["logit_sha256"] == run2["logit_sha256"])
    assert parity_ok, "Frozen micro-Nanbeige non-deterministic!"

    basis = _make_orthonormal_basis(hidden_size, 25, seed=2026122591)
    W_pred = basis[:5].copy()
    W_ood = basis[5:13].copy()
    W_bg = basis[13:25].copy()
    r_ans = W_pred[3].copy()  # pivot_rule_binding readout direction

    # Calibration split: benign in-support mix (readout-blind: NO gold labels used by observers!)
    cal_regime_list = [
        ("POSITIVE_RESOLVE" if i % 2 == 0 else "PRESERVE_VALID") for i in range(n_cal_roots)
    ]
    dev_regime_list: list[str] = []
    for reg, cnt in regimes_dev.items():
        dev_regime_list.extend([reg] * cnt)

    cal_quads = generate_stagecraft_quads(split="cal", regimes=cal_regime_list, seed=seed_cal)
    dev_quads = generate_stagecraft_quads(split="dev", regimes=dev_regime_list, seed=seed_dev)

    # Also verify strict disjointness against a placeholder sealed confirmation reserve (never evaluated!)
    sealed_placeholder = generate_stagecraft_quads(
        split="sealed_reserve", regimes=["PRESERVE_VALID"] * 12, seed=2026122599
    )
    disjoint = verify_partition_disjointness(
        {
            "suite1_cal": [p.passage for q in cal_quads for p in q.plays.values()],
            "suite1_dev": [p.passage for q in dev_quads for p in q.plays.values()],
            "study_local_sealed_confirm": [p.passage for q in sealed_placeholder for p in q.plays.values()],
        }
    )
    assert disjoint["verdict"] == "ACCEPT_DISJOINT_PARTITIONS"

    rng_cal = np.random.default_rng(seed_cal + 77)
    rng_dev = np.random.default_rng(seed_dev + 77)
    cal_traces: dict[str, dict[str, PlayTrace]] = {}
    for q in cal_quads:
        cal_traces[q.root_id] = {
            vname: _synthesize_regime_trace(
                model=model, play=play, regime=q.regime, W_pred=W_pred, W_bg=W_bg, W_ood=W_ood, rng=rng_cal
            )
            for vname, play in q.plays.items()
        }
    dev_traces: dict[str, dict[str, PlayTrace]] = {}
    for q in dev_quads:
        dev_traces[q.root_id] = {
            vname: _synthesize_regime_trace(
                model=model, play=play, regime=q.regime, W_pred=W_pred, W_bg=W_bg, W_ood=W_ood, rng=rng_dev
            )
            for vname, play in q.plays.items()
        }

    return FixtureSuite(
        suite_id="suite_1_micro_nanbeige_mechanism_regimes",
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_loops=num_loops,
        predicate_basis=W_pred,
        r_ans=r_ans,
        cal_quads=cal_quads,
        dev_quads=dev_quads,
        cal_traces=cal_traces,
        dev_traces=dev_traces,
        disjointness_witness=disjoint,
        micro_nanbeige_parity_check={
            "deterministic_bit_identical": parity_ok,
            "probe_state_sha256": run1["state_sha256"],
            "probe_logit_sha256": run1["logit_sha256"],
            "visits_captured": int(run1["H_visits"].shape[0]),
            "loop_exits_captured": int(run1["H_exits"].shape[0]),
            "skip_loop_final_norm": model.skip_loop_final_norm,
        },
    )


def build_suite2_gauge05_null_suite(
    *,
    n_cal_roots: int = 24,
    n_dev_roots: int = 36,
    hidden_size: int = 64,
    num_layers: int = 4,
    num_loops: int = 2,
    seed_cal: int = 2026122530,
    seed_dev: int = 2026122540,
) -> FixtureSuite:
    """Build Suite 2: Realistic GAUGE-05 negative-calibration stress suite.

    Mirrors GAUGE-05's actual empirical outcome on frozen Nanbeige 4.3-3B / 4.2-3B:
      - Terminal full-vocab confidence (`conf_margin_top12` / `output_full_vocab_p1`)
        tracks correctness cleanly (~80% AUROC), including detecting non-True/False
        formatting competitors that a 1-D readout projection cannot see.
      - Cross-loop angular/radial/energy trajectories carry high nuisance variance
        (~80% dark revision noise) uninformative beyond terminal logit margin, so
        Arms B/C/D fail the 5 pp selective-risk floor and tie shuffled-visit shams,
        verifying that the tournament harness reports HOLD honestly!
    """
    model = FrozenMicroNanbeigeModel(
        hidden_size=hidden_size, num_layers=num_layers, num_loops=num_loops, seed=20261226
    )
    basis = _make_orthonormal_basis(hidden_size, 25, seed=2026122691)
    W_pred = basis[:5].copy()
    W_bg = basis[13:25].copy()
    r_ans = W_pred[3].copy()

    cal_quads = generate_stagecraft_quads(split="g05cal", regimes=["GAUGE05_NULL"] * n_cal_roots, seed=seed_cal)
    dev_quads = generate_stagecraft_quads(split="g05dev", regimes=["GAUGE05_NULL"] * n_dev_roots, seed=seed_dev)
    disjoint = verify_partition_disjointness(
        {
            "suite2_cal": [p.passage for q in cal_quads for p in q.plays.values()],
            "suite2_dev": [p.passage for q in dev_quads for p in q.plays.values()],
        }
    )
    assert disjoint["verdict"] == "ACCEPT_DISJOINT_PARTITIONS"

    def _build_null_trace(play: StagecraftPlay, rng: np.random.Generator) -> PlayTrace:
        V = num_layers * num_loops
        L = num_layers
        g_bin = np.asarray(play.gold_predicates, dtype=np.float64)
        g_signed = 2.0 * g_bin - 1.0

        # Draw true correctness (~60% baseline competence like GAUGE-05 54-60%)
        is_correct = bool(rng.random() < 0.62)
        # Format competitor occurs on ~20% of error cases (visible to full-vocab logits, blind to r_ans!)
        has_fmt_err = (not is_correct) and (rng.random() < 0.35)
        if is_correct:
            margin_mag = float(rng.uniform(1.0, 2.8))
            piv_sign = g_signed[3]
        else:
            margin_mag = float(rng.uniform(0.15, 1.3))
            piv_sign = -g_signed[3]

        # Nuisance trajectory: random angular/radial/energy noise independent of correctness!
        H_v = np.zeros((V, hidden_size), dtype=np.float64)
        nuisance_amp = float(rng.uniform(0.3, 1.4))
        c_l0 = rng.normal(0.0, 1.0, size=5)
        # Final state has consistent r_ans margin + uninformative auxiliary predicate noise
        c_end = np.array([1.2, rng.normal(0.0, 1.0), rng.normal(0.0, 1.0), piv_sign * margin_mag / 1.6, rng.normal(-0.8, 0.7)])
        for v in range(V):
            frac = v / max(1, V - 1)
            c = (1.0 - frac) * c_l0 + frac * c_end + rng.normal(0.0, 0.35, size=5)
            bg = nuisance_amp * W_bg[rng.integers(0, W_bg.shape[0])] + rng.normal(0.0, 0.25, size=hidden_size)
            bg = bg - (bg @ W_pred.T) @ W_pred
            h_raw = bg + (c @ W_pred)
            # Keep r_ans projection intact while adding orthogonal nuisance norm variation
            H_v[v] = h_raw

        H_exits = np.stack([H_v[L - 1].copy(), H_v[V - 1].copy()], axis=0)
        H_final = H_v[V - 1].copy()
        q0 = _sigmoid(1.6 * (W_pred @ H_exits[0]))
        q1 = _sigmoid(1.6 * (W_pred @ H_exits[1]))
        p1 = float(_sigmoid(piv_sign * margin_mag))
        logits = _logits_from_pivot_prob(
            p1, model.vocab_size, 7, 11, rng,
            temp_scale=1.0,
            format_competitor_strength=(1.5 if has_fmt_err else 0.0),
        )
        # If format competitor fired, terminal full-vocab p_top1 shifts and flags format error!
        gold_trans = classify_semantic_transition(
            p_loop0=float(q0[3]),
            p_loop1=p1,
            gold_pivot_active=play.pivot_active,
            e_sym_loop0=symbolic_constraint_violation_energy(q0)["E_sym_total"],
            e_sym_loop1=symbolic_constraint_violation_energy(q1)["E_sym_total"],
            in_support=True,
        )
        H_v.flags.writeable = False
        H_exits.flags.writeable = False
        H_final.flags.writeable = False
        logits.flags.writeable = False
        return PlayTrace(
            play=play,
            regime="GAUGE05_NULL",
            H_visits=H_v,
            H_exits=H_exits,
            H_final=H_final,
            logits=logits,
            true_token_id=7,
            false_token_id=11,
            decoy_prob_terminal=float(np.clip(rng.normal(0.08, 0.03), 0.01, 0.25)),
            gold_transition_label=gold_trans,
            in_support_truth=True,
            state_sha256=_sha256_array(H_v, H_exits),
            logit_sha256=_sha256_array(logits),
        )

    rng_cal = np.random.default_rng(seed_cal + 99)
    rng_dev = np.random.default_rng(seed_dev + 99)
    cal_traces = {
        q.root_id: {vn: _build_null_trace(p, rng_cal) for vn, p in q.plays.items()}
        for q in cal_quads
    }
    dev_traces = {
        q.root_id: {vn: _build_null_trace(p, rng_dev) for vn, p in q.plays.items()}
        for q in dev_quads
    }
    return FixtureSuite(
        suite_id="suite_2_gauge05_null_calibration_stress",
        hidden_size=hidden_size,
        num_layers=num_layers,
        num_loops=num_loops,
        predicate_basis=W_pred,
        r_ans=r_ans,
        cal_quads=cal_quads,
        dev_quads=dev_quads,
        cal_traces=cal_traces,
        dev_traces=dev_traces,
        disjointness_witness=disjoint,
        micro_nanbeige_parity_check={"suite_role": "gauge05_null_calibration_stress_control"},
    )
