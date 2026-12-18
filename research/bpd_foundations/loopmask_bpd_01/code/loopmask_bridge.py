"""LoopMask x Recinterp BPD Co-Integration Engine.

Co-integrates upstream `dmodel-ai/loopmask_circuits` (`loopmask.py`, pinned commit
02db8f8f24888bac8103940e0612eff65f1f6a16) with Recinterp's Behavioral Parameter
Decomposition (BPD) on weight-tied recurrent (looped) causal transformers:

1. `LoopedTLTransformer`: Weight-tied pre-LN causal looped transformer (`L_phys` shared
   physical blocks executed for `K` recurrent visits) with optional visit-decoupled
   head/MLP LoRA adapters (`Loop 0 != Loop 1`), exact OOD-nullspace projection on
   shared collision nodes, and inter-loop dark-fiber residual bridge.
2. `unroll_for_loopmask()`: Zero-approximation unrolled TransformerLens-compatible view
   (`K * L_phys` blocks with visit-specific adapters folded in) so unmodified upstream
   `loopmask.py` runs bit-for-bit identically on both pre- and post-adaptation looped models.
3. `RecurrentCircuitSuite`: Deterministic, strict-split-custody (`train`/`val`/`check`/
   `held_out_test` + disjoint `ood_probe_*`/`ood_retention_test`) verifiable algorithmic
   sequence tasks (`ood_induct_copy`, `ood_mod_add`, `hop2_pointer`, `rel_trans_2hop`).
4. Parallel circuit discovery arms (Upstream LoopMask, Edge Pruning, EAP-IG, Random
   matched-size control) + co-integrated `CALoopMask` (BPD Conflict-Atlas-guided LoopMask).
5. Parallel BPD arms (Base, Tied LoRA, Uniform BPD, Conflict-Atlas BPD, Random-Mask BPD)
   + co-integrated `CircuitBPD-Shield` and `Full CALoopMask + CircuitBPD`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Upstream LoopMask loader (pinned to dmodel-ai/loopmask_circuits@02db8f8f)
# ---------------------------------------------------------------------------

DEFAULT_LOOPMASK_REPO = Path(__file__).resolve().parents[3] / "loopmask_circuits"
PINNED_LOOPMASK_COMMIT = "02db8f8f24888bac8103940e0612eff65f1f6a16"

_UPSTREAM_MODULE_CACHE: Optional[Any] = None


def resolve_loopmask_path(repo_dir: Optional[Path] = None) -> Path:
    candidates: List[Path] = []
    if repo_dir is not None:
        candidates.append(Path(repo_dir) / "loopmask.py")
    env_dir = os.environ.get("LOOPMASK_REPO_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "loopmask.py")
    candidates.append(DEFAULT_LOOPMASK_REPO / "loopmask.py")
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Upstream loopmask.py not found in {[str(c) for c in candidates]}. "
        "Clone https://github.com/dmodel-ai/loopmask_circuits or set LOOPMASK_REPO_DIR."
    )


def load_upstream_loopmask(repo_dir: Optional[Path] = None) -> Tuple[Any, Dict[str, Any]]:
    """Dynamically load unmodified upstream `loopmask.py` and return (module, provenance)."""
    global _UPSTREAM_MODULE_CACHE
    path = resolve_loopmask_path(repo_dir)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    prov = {
        "upstream_repo": "https://github.com/dmodel-ai/loopmask_circuits",
        "pinned_commit": PINNED_LOOPMASK_COMMIT,
        "file_name": path.name,
        "sha256": sha256,
    }
    if _UPSTREAM_MODULE_CACHE is not None and getattr(_UPSTREAM_MODULE_CACHE, "__file__", "") == str(path):
        return _UPSTREAM_MODULE_CACHE, prov
    spec = importlib.util.spec_from_file_location("upstream_loopmask_ref", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to build import spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["upstream_loopmask_ref"] = mod
    spec.loader.exec_module(mod)
    _UPSTREAM_MODULE_CACHE = mod
    return mod, prov


# ---------------------------------------------------------------------------
# Verifiable Multi-Task Algorithmic Sequence Suite (Strict Split Custody)
# ---------------------------------------------------------------------------

VOCAB_SIZE = 48
SEQ_LEN = 14

TOK_BOS = 0
TOK_SEP = 1
TOK_EQ = 2
TOK_PAD = 3

TOK_T_OOD_INDUCT = 4
TOK_T_OOD_MOD = 5
TOK_T_HOP2 = 6
TOK_T_REL2 = 7

# Entity/Key tokens: 12..19 (8 distinct keys/entities)
KEY_BASE = 12
N_KEYS = 8

# Value/Digit tokens: 20..27 (8 distinct values/digits 0..7)
VAL_BASE = 20
N_VALS = 8

# Index tokens for mod-add: 28..33 (6 positions 0..5)
IDX_BASE = 28
N_IDX = 6

# Boolean answer tokens for relational transitivity: 34 (FALSE/0), 35 (TRUE/1)
BOOL_FALSE = 34
BOOL_TRUE = 35

ALL_TASKS: Tuple[str, ...] = ("ood_induct_copy", "ood_mod_add", "hop2_pointer", "rel_trans_2hop")
OOD_TASKS: Tuple[str, ...] = ("ood_induct_copy", "ood_mod_add")
TARGET_TASKS: Tuple[str, ...] = ("hop2_pointer", "rel_trans_2hop")


def _sample_ood_induct_copy(rng: np.random.Generator, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """1-hop associative key-value lookup (3 distinct key-value pairs, 6 keys, 6 values):
    [BOS, T_OOD, k0, v0, k1, v1, k2, v2, PAD, PAD, SEP, EQ, k_q, ans].
    """
    toks = np.full((n, SEQ_LEN), TOK_PAD, dtype=np.int64)
    labels = np.zeros((n, 1), dtype=np.int64)
    toks[:, 0] = TOK_BOS
    toks[:, 1] = TOK_T_OOD_INDUCT
    toks[:, 10] = TOK_SEP
    toks[:, 11] = TOK_EQ
    n_pairs = 3
    for i in range(n):
        keys = rng.choice(6, size=n_pairs, replace=False) + KEY_BASE
        vals = rng.choice(6, size=n_pairs, replace=False) + VAL_BASE
        q_idx = int(rng.integers(0, n_pairs))
        for j in range(n_pairs):
            toks[i, 2 + 2 * j] = keys[j]
            toks[i, 3 + 2 * j] = vals[j]
        toks[i, 12] = keys[q_idx]
        toks[i, 13] = vals[q_idx]
        labels[i, 0] = vals[q_idx]
    return torch.from_numpy(toks), torch.from_numpy(labels)


def _sample_ood_mod_add(rng: np.random.Generator, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """2-operand modular addition with distractors (attention-select + MLP mod-8 circuit):
    [BOS, T_MOD, d0, d1, d2, d3, PAD, PAD, SEP, a, b, PAD, EQ, ans], ans = (a + b) mod 8.
    """
    toks = np.full((n, SEQ_LEN), TOK_PAD, dtype=np.int64)
    labels = np.zeros((n, 1), dtype=np.int64)
    toks[:, 0] = TOK_BOS
    toks[:, 1] = TOK_T_OOD_MOD
    toks[:, 8] = TOK_SEP
    toks[:, 11] = TOK_PAD
    toks[:, 12] = TOK_EQ
    for i in range(n):
        xs = rng.integers(0, N_VALS, size=4)
        a = int(rng.integers(0, N_VALS))
        b = int(rng.integers(0, N_VALS))
        ans = int((a + b) % N_VALS) + VAL_BASE
        toks[i, 2:6] = xs + VAL_BASE
        toks[i, 9] = a + VAL_BASE
        toks[i, 10] = b + VAL_BASE
        toks[i, 13] = ans
        labels[i, 0] = ans
    return torch.from_numpy(toks), torch.from_numpy(labels)


def _sample_hop2_pointer(rng: np.random.Generator, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """2-hop pointer chasing across a random no-self-loop functional graph on 3 entities (from 6 keys):
    [BOS, T_HOP2, k0, nxt0, k1, nxt1, k2, nxt2, PAD, PAD, SEP, EQ, k_start, ans].
    Non-bijective random targets prevent elimination shortcuts; requires 2-hop key-value composition.
    """
    toks = np.full((n, SEQ_LEN), TOK_PAD, dtype=np.int64)
    labels = np.zeros((n, 1), dtype=np.int64)
    toks[:, 0] = TOK_BOS
    toks[:, 1] = TOK_T_HOP2
    toks[:, 10] = TOK_SEP
    toks[:, 11] = TOK_EQ
    n_pairs = 3
    for i in range(n):
        ents = rng.choice(6, size=n_pairs, replace=False) + KEY_BASE
        nxt_map: Dict[int, int] = {}
        for j in range(n_pairs):
            k = int(ents[j])
            others = [int(ents[m]) for m in range(n_pairs) if m != j]
            nxt_map[k] = others[int(rng.integers(0, len(others)))]
        order = rng.permutation(n_pairs)
        for slot, idx in enumerate(order):
            k = int(ents[idx])
            toks[i, 2 + 2 * slot] = k
            toks[i, 3 + 2 * slot] = nxt_map[k]
        k_start = int(ents[int(rng.integers(0, n_pairs))])
        k_mid = nxt_map[k_start]
        k_end = nxt_map[k_mid]
        toks[i, 12] = k_start
        toks[i, 13] = k_end
        labels[i, 0] = k_end
    return torch.from_numpy(toks), torch.from_numpy(labels)


def _sample_rel_trans_2hop(rng: np.random.Generator, n: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """2-hop/3-hop transitive ordering over 3 shuffled directed edges (hi > lo):
    [BOS, T_REL2, h0, l0, h1, l1, h2, l2, SEP, qL, qR, PAD, EQ, ans].
    Enforces |rank(qL) - rank(qR)| >= 2 so 1-hop direct edge lookup cannot solve it!
    """
    toks = np.full((n, SEQ_LEN), TOK_PAD, dtype=np.int64)
    labels = np.zeros((n, 1), dtype=np.int64)
    toks[:, 0] = TOK_BOS
    toks[:, 1] = TOK_T_REL2
    toks[:, 8] = TOK_SEP
    toks[:, 11] = TOK_PAD
    toks[:, 12] = TOK_EQ
    # Candidate non-adjacent pairs by rank (0 is highest, 3 is lowest): (0,2), (1,3), (0,3)
    non_adj = [(0, 2), (1, 3), (0, 3)]
    for i in range(n):
        chain = rng.choice(N_KEYS, size=4, replace=False) + KEY_BASE  # chain[0] > chain[1] > chain[2] > chain[3]
        edges = [(int(chain[0]), int(chain[1])), (int(chain[1]), int(chain[2])), (int(chain[2]), int(chain[3]))]
        perm = rng.permutation(3)
        for slot, ei in enumerate(perm):
            toks[i, 2 + 2 * slot] = edges[ei][0]
            toks[i, 3 + 2 * slot] = edges[ei][1]
        r_hi, r_lo = non_adj[int(rng.integers(0, len(non_adj)))]
        if int(rng.integers(0, 2)) == 1:
            qL, qR, ans = int(chain[r_hi]), int(chain[r_lo]), BOOL_TRUE
        else:
            qL, qR, ans = int(chain[r_lo]), int(chain[r_hi]), BOOL_FALSE
        toks[i, 9] = qL
        toks[i, 10] = qR
        toks[i, 13] = ans
        labels[i, 0] = ans
    return torch.from_numpy(toks), torch.from_numpy(labels)


_TASK_SAMPLERS: Dict[str, Callable[[np.random.Generator, int], Tuple[torch.Tensor, torch.Tensor]]] = {
    "ood_induct_copy": _sample_ood_induct_copy,
    "ood_mod_add": _sample_ood_mod_add,
    "hop2_pointer": _sample_hop2_pointer,
    "rel_trans_2hop": _sample_rel_trans_2hop,
}


@dataclass(frozen=True)
class TaskSplits:
    name: str
    train: Tuple[torch.Tensor, torch.Tensor]
    val: Tuple[torch.Tensor, torch.Tensor]
    check: Tuple[torch.Tensor, torch.Tensor]
    test: Tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class RecurrentCircuitSuite:
    seed: int
    tasks: Dict[str, TaskSplits]
    eval_contract_sha256: str


def build_recurrent_circuit_suite(
    seed: int = 20261218,
    *,
    n_train: int = 2400,
    n_val: int = 400,
    n_check: int = 400,
    n_test: int = 600,
) -> RecurrentCircuitSuite:
    """Build deterministic, zero-overlap split-custody datasets for all 4 algorithmic tasks."""
    tasks: Dict[str, TaskSplits] = {}
    contract_hasher = hashlib.sha256()
    for t_idx, name in enumerate(ALL_TASKS):
        sampler = _TASK_SAMPLERS[name]
        # Independent RNG streams per (task, split) + exact deduplication against test!
        rng_test = np.random.default_rng(seed + 10000 * (t_idx + 1) + 4)
        te_x, te_y = sampler(rng_test, n_test)
        test_keys = {tuple(row) for row in te_x[:, :13].tolist()}

        def _sample_disjoint(stream_id: int, count: int) -> Tuple[torch.Tensor, torch.Tensor]:
            rng = np.random.default_rng(seed + 10000 * (t_idx + 1) + stream_id)
            xs_acc: List[torch.Tensor] = []
            ys_acc: List[torch.Tensor] = []
            got = 0
            while got < count:
                bx, by = sampler(rng, max(count - got, 128) * 2)
                keep = [
                    i for i, row in enumerate(bx[:, :13].tolist())
                    if tuple(row) not in test_keys
                ]
                if keep:
                    idx = torch.tensor(keep[: count - got], dtype=torch.long)
                    xs_acc.append(bx[idx])
                    ys_acc.append(by[idx])
                    got += len(idx)
            return torch.cat(xs_acc, dim=0), torch.cat(ys_acc, dim=0)

        tr = _sample_disjoint(1, n_train)
        va = _sample_disjoint(2, n_val)
        ch = _sample_disjoint(3, n_check)
        tasks[name] = TaskSplits(name=name, train=tr, val=va, check=ch, test=(te_x, te_y))
        contract_hasher.update(name.encode("utf-8"))
        contract_hasher.update(te_x.numpy().tobytes())
        contract_hasher.update(te_y.numpy().tobytes())

    return RecurrentCircuitSuite(
        seed=seed,
        tasks=tasks,
        eval_contract_sha256=contract_hasher.hexdigest(),
    )


def concat_task_splits(
    suite: RecurrentCircuitSuite,
    task_names: Sequence[str],
    split_name: str,
) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
    xs, ys, names = [], [], []
    for t in task_names:
        x, y = getattr(suite.tasks[t], split_name)
        xs.append(x)
        ys.append(y)
        names.extend([t] * len(x))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0), names


# ---------------------------------------------------------------------------
# Weight-Tied Looped TransformerLens Model + Visit-Indexed BPD Adapters
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LoopedTLConfig:
    d_vocab: int = VOCAB_SIZE
    n_ctx: int = SEQ_LEN
    d_model: int = 64
    n_heads: int = 4
    d_head: int = 16
    d_mlp: int = 128
    n_phys_layers: int = 2
    n_visits: int = 2

    @property
    def n_layers(self) -> int:
        return self.n_phys_layers * self.n_visits


class TLAttentionWeights(nn.Module):
    """TransformerLens-compatible attention weight container."""

    def __init__(self, d_model: int, n_heads: int, d_head: int, n_ctx: int):
        super().__init__()
        scale = 1.0 / math.sqrt(d_model)
        self.W_Q = nn.Parameter(torch.randn(n_heads, d_model, d_head) * scale)
        self.b_Q = nn.Parameter(torch.zeros(n_heads, d_head))
        self.W_K = nn.Parameter(torch.randn(n_heads, d_model, d_head) * scale)
        self.b_K = nn.Parameter(torch.zeros(n_heads, d_head))
        self.W_V = nn.Parameter(torch.randn(n_heads, d_model, d_head) * scale)
        self.b_V = nn.Parameter(torch.zeros(n_heads, d_head))
        self.W_O = nn.Parameter(torch.randn(n_heads, d_head, d_model) * (1.0 / math.sqrt(n_heads * d_head)))
        self.b_O = nn.Parameter(torch.zeros(d_model))
        self.register_buffer("mask", torch.tril(torch.ones(n_ctx, n_ctx, dtype=torch.bool)))


class TLMLPBlock(nn.Module):
    """TransformerLens-compatible 2-layer GELU MLP."""

    def __init__(self, d_model: int, d_mlp: int):
        super().__init__()
        self.W_in = nn.Parameter(torch.randn(d_model, d_mlp) / math.sqrt(d_model))
        self.b_in = nn.Parameter(torch.zeros(d_mlp))
        self.W_out = nn.Parameter(torch.randn(d_mlp, d_model) / math.sqrt(d_mlp))
        self.b_out = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x @ self.W_in + self.b_in) @ self.W_out + self.b_out


class PhysicalLoopedBlock(nn.Module):
    """One physical transformer layer (pre-LN attention + pre-LN MLP) shared across visits."""

    def __init__(self, cfg: LoopedTLConfig):
        super().__init__()
        self.ln = nn.LayerNorm(cfg.d_model)
        self.attn = TLAttentionWeights(cfg.d_model, cfg.n_heads, cfg.d_head, cfg.n_ctx)
        self.mlp = TLMLPBlock(cfg.d_model, cfg.d_mlp)


class NodeLoRAAdapter(nn.Module):
    """Zero-delta LoRA adapter for a single node (attention head Q/K/V/O or MLP in/out).

    Optional `ood_projector` (shape [d_in, d_in], equal to I - Q_ood Q_ood^T) projects
    the input-side A factor strictly into the orthogonal complement of OOD activations
    so `delta_W(x_ood) == 0` on shared collision nodes!
    """

    def __init__(
        self,
        kind: str,
        d_model: int,
        d_head: int,
        d_mlp: int,
        rank: int,
        *,
        ood_projector: Optional[torch.Tensor] = None,
        seed: int = 0,
    ):
        super().__init__()
        self.kind = kind  # "head" or "mlp"
        self.rank = int(rank)
        gen = torch.Generator().manual_seed(seed)

        def _init_ab(d_in: int, d_out: int, r: int) -> Tuple[nn.Parameter, nn.Parameter]:
            r_eff = max(1, min(r, d_in, d_out))
            a = torch.randn(d_in, r_eff, generator=gen) / math.sqrt(d_in)
            b = torch.zeros(r_eff, d_out)  # EXACT zero-delta init!
            return nn.Parameter(a), nn.Parameter(b)

        if kind == "head":
            self.A_Q, self.B_Q = _init_ab(d_model, d_head, rank)
            self.A_K, self.B_K = _init_ab(d_model, d_head, rank)
            self.A_V, self.B_V = _init_ab(d_model, d_head, rank)
            self.A_O, self.B_O = _init_ab(d_head, d_model, rank)
        elif kind == "mlp":
            self.A_in, self.B_in = _init_ab(d_model, d_mlp, rank)
            self.A_out, self.B_out = _init_ab(d_mlp, d_model, rank)
        else:
            raise ValueError(f"Unknown adapter kind: {kind}")

        if ood_projector is not None:
            self.register_buffer("ood_projector", ood_projector.float().clone())
        else:
            self.ood_projector = None

    def _proj_in(self, A: torch.Tensor) -> torch.Tensor:
        if self.ood_projector is None:
            return A
        return self.ood_projector @ A

    def head_deltas(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        dQ = self._proj_in(self.A_Q) @ self.B_Q
        dK = self._proj_in(self.A_K) @ self.B_K
        dV = self._proj_in(self.A_V) @ self.B_V
        dO = self.A_O @ self.B_O
        return dQ, dK, dV, dO

    def mlp_deltas(self) -> Tuple[torch.Tensor, torch.Tensor]:
        d_in = self._proj_in(self.A_in) @ self.B_in
        d_out = self.A_out @ self.B_out
        return d_in, d_out


class CrossVisitDarkFiberBridge(nn.Module):
    """Zero-delta residual bridge applied between recurrent visit k and visit k+1."""

    def __init__(self, d_model: int, rank: int = 8, ood_projector: Optional[torch.Tensor] = None, seed: int = 0):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.A = nn.Parameter(torch.randn(d_model, rank, generator=gen) / math.sqrt(d_model))
        self.B = nn.Parameter(torch.zeros(rank, d_model))  # EXACT zero-delta init!
        if ood_projector is not None:
            self.register_buffer("ood_projector", ood_projector.float().clone())
        else:
            self.ood_projector = None

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        A_eff = (self.ood_projector @ self.A) if self.ood_projector is not None else self.A
        return r + (r @ A_eff) @ self.B


class _EffectiveMLP(nn.Module):
    def __init__(self, W_in: torch.Tensor, b_in: torch.Tensor, W_out: torch.Tensor, b_out: torch.Tensor):
        super().__init__()
        self.W_in = W_in
        self.b_in = b_in
        self.W_out = W_out
        self.b_out = b_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x @ self.W_in + self.b_in) @ self.W_out + self.b_out


class LoopedTLTransformer(nn.Module):
    """Weight-tied pre-LN looped causal transformer with visit-indexed BPD adapters."""

    def __init__(self, cfg: LoopedTLConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Module()
        self.embed.W_E = nn.Parameter(torch.randn(cfg.d_vocab, cfg.d_model) / math.sqrt(cfg.d_model))
        self.pos_embed = nn.Module()
        self.pos_embed.W_pos = nn.Parameter(torch.randn(cfg.n_ctx, cfg.d_model) / math.sqrt(cfg.d_model))
        self.phys_blocks = nn.ModuleList([PhysicalLoopedBlock(cfg) for _ in range(cfg.n_phys_layers)])
        self.ln_final = nn.LayerNorm(cfg.d_model)
        self.unembed = nn.Module()
        self.unembed.W_U = nn.Parameter(torch.randn(cfg.d_model, cfg.d_vocab) / math.sqrt(cfg.d_model))
        self.unembed.b_U = nn.Parameter(torch.zeros(cfg.d_vocab))

        # Visit-indexed BPD adapters keyed by unrolled LoopMask node name ("a{l_eff}.h{h}" or "m{l_eff}")
        self.node_adapters = nn.ModuleDict()
        # Optional key aliasing for tied adapters: unrolled_node -> storage_key in self.node_adapters
        self.adapter_alias: Dict[str, str] = {}
        # Optional inter-loop dark-fiber bridges keyed by str(visit_k) applied after visit_k
        self.bridges = nn.ModuleDict()

    def clear_adapters(self) -> None:
        self.node_adapters = nn.ModuleDict()
        self.adapter_alias = {}
        self.bridges = nn.ModuleDict()

    def unrolled_node_name(self, visit: int, phys_layer: int, head: Optional[int] = None) -> str:
        l_eff = visit * self.cfg.n_phys_layers + phys_layer
        return f"m{l_eff}" if head is None else f"a{l_eff}.h{head}"

    def parse_node_name(self, name: str) -> Tuple[int, int, Optional[int]]:
        """Parse 'a{l_eff}.h{h}' or 'm{l_eff}' -> (visit, phys_layer, head_or_None)."""
        if name.startswith("m"):
            l_eff = int(name[1:])
            return l_eff // self.cfg.n_phys_layers, l_eff % self.cfg.n_phys_layers, None
        if name.startswith("a") and ".h" in name:
            l_part, h_part = name[1:].split(".h")
            l_eff = int(l_part)
            return l_eff // self.cfg.n_phys_layers, l_eff % self.cfg.n_phys_layers, int(h_part)
        raise ValueError(f"Unrecognized LoopMask node name: {name}")

    def all_unrolled_nodes(self) -> List[str]:
        out: List[str] = []
        for l_eff in range(self.cfg.n_layers):
            for h in range(self.cfg.n_heads):
                out.append(f"a{l_eff}.h{h}")
            out.append(f"m{l_eff}")
        return out

    def attach_bpd_adapters(
        self,
        node_ranks: Dict[str, int],
        *,
        tied_physical: bool = False,
        ood_projectors: Optional[Dict[str, torch.Tensor]] = None,
        bridge_rank: int = 0,
        bridge_ood_projector: Optional[torch.Tensor] = None,
        seed: int = 0,
    ) -> int:
        """Attach zero-delta LoRA adapters to specified unrolled nodes (or tied across visits)."""
        self.clear_adapters()
        device = self.embed.W_E.device
        ood_projectors = ood_projectors or {}
        idx = 0

        if tied_physical:
            # Share a single physical adapter across all visits for any physical component present in node_ranks
            phys_ranks: Dict[Tuple[int, Optional[int]], int] = {}
            phys_projs: Dict[Tuple[int, Optional[int]], Optional[torch.Tensor]] = {}
            for node_name, r in node_ranks.items():
                if r <= 0:
                    continue
                _v, pl, h = self.parse_node_name(node_name)
                key = (pl, h)
                phys_ranks[key] = max(phys_ranks.get(key, 0), int(r))
                if node_name in ood_projectors:
                    phys_projs[key] = ood_projectors[node_name]
            for (pl, h), r in sorted(phys_ranks.items(), key=lambda kv: (kv[0][0], -1 if kv[0][1] is None else kv[0][1])):
                skey = f"phys_l{pl}_mlp" if h is None else f"phys_l{pl}_h{h}"
                kind = "mlp" if h is None else "head"
                self.node_adapters[skey] = NodeLoRAAdapter(
                    kind,
                    self.cfg.d_model,
                    self.cfg.d_head,
                    self.cfg.d_mlp,
                    r,
                    ood_projector=phys_projs.get((pl, h)),
                    seed=seed + 131 * idx,
                ).to(device)
                idx += 1
                for v in range(self.cfg.n_visits):
                    uname = self.unrolled_node_name(v, pl, h)
                    self.adapter_alias[uname] = skey
        else:
            for node_name, r in sorted(node_ranks.items()):
                if r <= 0:
                    continue
                _v, _pl, h = self.parse_node_name(node_name)
                kind = "mlp" if h is None else "head"
                skey = node_name.replace(".", "_")
                self.node_adapters[skey] = NodeLoRAAdapter(
                    kind,
                    self.cfg.d_model,
                    self.cfg.d_head,
                    self.cfg.d_mlp,
                    int(r),
                    ood_projector=ood_projectors.get(node_name),
                    seed=seed + 131 * idx,
                ).to(device)
                self.adapter_alias[node_name] = skey
                idx += 1

        if bridge_rank > 0 and self.cfg.n_visits > 1:
            for v in range(self.cfg.n_visits - 1):
                self.bridges[str(v)] = CrossVisitDarkFiberBridge(
                    self.cfg.d_model,
                    rank=bridge_rank,
                    ood_projector=bridge_ood_projector,
                    seed=seed + 9973 + v,
                ).to(device)

        return sum(p.numel() for p in self.node_adapters.parameters()) + sum(p.numel() for p in self.bridges.parameters())

    def _effective_block_weights(
        self,
        visit: int,
        phys_layer: int,
        use_adapters: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        block = self.phys_blocks[phys_layer]
        a = block.attn
        W_Q, W_K, W_V, W_O = a.W_Q, a.W_K, a.W_V, a.W_O
        W_in, W_out = block.mlp.W_in, block.mlp.W_out
        if not use_adapters or not self.adapter_alias:
            return W_Q, W_K, W_V, W_O, W_in, W_out

        # Build per-head deltas without in-place mutation of base parameters
        dQ_list, dK_list, dV_list, dO_list = [], [], [], []
        any_head = False
        for h in range(self.cfg.n_heads):
            uname = self.unrolled_node_name(visit, phys_layer, h)
            skey = self.adapter_alias.get(uname)
            if skey is not None and skey in self.node_adapters:
                any_head = True
                dq, dk, dv, do = self.node_adapters[skey].head_deltas()
            else:
                dq = torch.zeros_like(W_Q[h])
                dk = torch.zeros_like(W_K[h])
                dv = torch.zeros_like(W_V[h])
                do = torch.zeros_like(W_O[h])
            dQ_list.append(dq)
            dK_list.append(dk)
            dV_list.append(dv)
            dO_list.append(do)
        if any_head:
            W_Q = W_Q + torch.stack(dQ_list, dim=0)
            W_K = W_K + torch.stack(dK_list, dim=0)
            W_V = W_V + torch.stack(dV_list, dim=0)
            W_O = W_O + torch.stack(dO_list, dim=0)

        m_uname = self.unrolled_node_name(visit, phys_layer, None)
        m_skey = self.adapter_alias.get(m_uname)
        if m_skey is not None and m_skey in self.node_adapters:
            din, dout = self.node_adapters[m_skey].mlp_deltas()
            W_in = W_in + din
            W_out = W_out + dout
        return W_Q, W_K, W_V, W_O, W_in, W_out

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        n_visits: Optional[int] = None,
        use_adapters: bool = True,
    ) -> torch.Tensor:
        """Exact causal looped forward pass returning full-sequence logits [B, T, V]."""
        T = tokens.shape[1]
        visits = self.cfg.n_visits if n_visits is None else int(n_visits)
        r = self.embed.W_E[tokens] + self.pos_embed.W_pos[:T]
        for v in range(visits):
            for pl in range(self.cfg.n_phys_layers):
                block = self.phys_blocks[pl]
                a = block.attn
                W_Q, W_K, W_V, W_O, W_in, W_out = self._effective_block_weights(v, pl, use_adapters)
                x = block.ln(r)
                q = torch.einsum("btd,hde->bthe", x, W_Q) + a.b_Q
                k = torch.einsum("btd,hde->bthe", x, W_K) + a.b_K
                v_t = torch.einsum("btd,hde->bthe", x, W_V) + a.b_V
                scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(self.cfg.d_head)
                pattern = scores.masked_fill(~a.mask[:T, :T], torch.finfo(scores.dtype).min).softmax(-1)
                per_head = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", pattern, v_t), W_O)
                r = r + per_head.sum(2) + a.b_O
                mlp_out = F.gelu(block.ln(r) @ W_in + block.mlp.b_in) @ W_out + block.mlp.b_out
                r = r + mlp_out
            if use_adapters and str(v) in self.bridges and v + 1 < visits:
                r = self.bridges[str(v)](r)
        resid = self.ln_final(r)
        return resid @ self.unembed.W_U + self.unembed.b_U

    @torch.no_grad()
    def unroll_for_loopmask(self, *, use_adapters: bool = True) -> SimpleNamespace:
        """Return a zero-approximation TransformerLens-compatible unrolled view for upstream `loopmask.py`."""
        blocks = []
        for v in range(self.cfg.n_visits):
            for pl in range(self.cfg.n_phys_layers):
                phys = self.phys_blocks[pl]
                W_Q, W_K, W_V, W_O, W_in, W_out = self._effective_block_weights(v, pl, use_adapters)
                attn_view = SimpleNamespace(
                    W_Q=W_Q.detach(),
                    b_Q=phys.attn.b_Q.detach(),
                    W_K=W_K.detach(),
                    b_K=phys.attn.b_K.detach(),
                    W_V=W_V.detach(),
                    b_V=phys.attn.b_V.detach(),
                    W_O=W_O.detach(),
                    b_O=phys.attn.b_O.detach(),
                    mask=phys.attn.mask,
                )
                mlp_view = _EffectiveMLP(W_in.detach(), phys.mlp.b_in.detach(), W_out.detach(), phys.mlp.b_out.detach())
                blocks.append(SimpleNamespace(ln=phys.ln, attn=attn_view, mlp=mlp_view))
        cfg_view = SimpleNamespace(
            n_layers=self.cfg.n_layers,
            d_model=self.cfg.d_model,
            n_heads=self.cfg.n_heads,
            d_head=self.cfg.d_head,
            d_mlp=self.cfg.d_mlp,
            n_phys_layers=self.cfg.n_phys_layers,
            n_visits=self.cfg.n_visits,
        )
        return SimpleNamespace(
            cfg=cfg_view,
            embed=self.embed,
            pos_embed=self.pos_embed,
            blocks=blocks,
            ln_final=self.ln_final,
            unembed=self.unembed,
        )


# ---------------------------------------------------------------------------
# Eval & Training Helpers for LoopedTLTransformer
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_tl_task(
    model: LoopedTLTransformer,
    tokens: torch.Tensor,
    labels: torch.Tensor,
    *,
    n_visits: Optional[int] = None,
    use_adapters: bool = True,
    batch_size: int = 512,
) -> Dict[str, Any]:
    device = model.embed.W_E.device
    model.eval()
    preds_all: List[torch.Tensor] = []
    loss_sum = 0.0
    n_tot = len(tokens)
    for i in range(0, n_tot, batch_size):
        bx = tokens[i : i + batch_size].to(device)
        by = labels[i : i + batch_size].to(device).squeeze(-1)
        logits = model(bx, n_visits=n_visits, use_adapters=use_adapters)[:, -2, :]
        loss_sum += float(F.cross_entropy(logits, by, reduction="sum").item())
        preds_all.append(logits.argmax(dim=-1).cpu())
    preds = torch.cat(preds_all, dim=0)
    correct = (preds == labels.squeeze(-1)).to(torch.int64)
    return {
        "accuracy": float(correct.float().mean().item()),
        "ce_loss": float(loss_sum / max(1, n_tot)),
        "n": int(n_tot),
        "correct": correct.tolist(),
    }


def train_looped_base_model(
    suite: RecurrentCircuitSuite,
    *,
    task_weights: Dict[str, float],
    cfg: Optional[LoopedTLConfig] = None,
    steps: int = 1200,
    batch_size: int = 128,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    seed: int = 0,
    device: str = "cuda",
) -> Tuple[LoopedTLTransformer, Dict[str, Any]]:
    """Train a weight-tied LoopedTLTransformer on a weighted mix of train splits."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = cfg or LoopedTLConfig()
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    model = LoopedTLTransformer(cfg).to(dev)

    # Pre-stage train splits on device
    active_tasks = [(t, float(w)) for t, w in task_weights.items() if float(w) > 0.0]
    w_sum = sum(w for _, w in active_tasks)
    probs = np.array([w / w_sum for _, w in active_tasks], dtype=np.float64)
    train_gpu = {
        t: (suite.tasks[t].train[0].to(dev), suite.tasks[t].train[1].to(dev).squeeze(-1))
        for t, _ in active_tasks
    }

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    # Gentle decay only in the last 30% so induction-head phase transitions aren't damped early
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: 1.0 if s < int(0.7 * steps) else max(0.1, 1.0 - 0.9 * (s - 0.7 * steps) / max(1.0, 0.3 * steps)),
    )
    rng = np.random.default_rng(seed + 555)
    t0 = time.perf_counter()

    model.train()
    for _step in range(steps):
        opt.zero_grad()
        # Single fused stratified minibatch across active tasks (1 forward/backward per step!)
        counts = rng.multinomial(batch_size, probs)
        bx_list: List[torch.Tensor] = []
        by_list: List[torch.Tensor] = []
        for (tname, _), cnt in zip(active_tasks, counts):
            if cnt <= 0:
                continue
            tx, ty = train_gpu[tname]
            idx = torch.randint(len(tx), (int(cnt),), device=dev)
            bx_list.append(tx[idx])
            by_list.append(ty[idx])
        bx = torch.cat(bx_list, dim=0)
        by = torch.cat(by_list, dim=0)
        logits = model(bx, use_adapters=False)[:, -2, :]
        loss = F.cross_entropy(logits, by)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

    model.eval()
    val_summary = {}
    for t in ALL_TASKS:
        vx, vy = suite.tasks[t].val
        r_full = eval_tl_task(model, vx, vy, n_visits=cfg.n_visits, use_adapters=False)
        r_v1 = eval_tl_task(model, vx, vy, n_visits=1, use_adapters=False)
        val_summary[t] = {
            f"val_acc_k{cfg.n_visits}": round(r_full["accuracy"], 4),
            "val_acc_k1": round(r_v1["accuracy"], 4),
            "recurrence_gain": round(r_full["accuracy"] - r_v1["accuracy"], 4),
        }
    return model, {
        "seed": seed,
        "steps": steps,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "device": str(dev),
        "val_summary": val_summary,
    }


# ---------------------------------------------------------------------------
# Loop-Indexed BPD Conflict Atlas for LoopedTLTransformer (Head & MLP level!)
# ---------------------------------------------------------------------------

def compute_tl_conflict_atlas(
    model: LoopedTLTransformer,
    tokens: torch.Tensor,
    labels: torch.Tensor,
    *,
    batch_size: int = 256,
    use_adapters: bool = True,
) -> Dict[str, Any]:
    """Compute exact per-visit, per-head and per-MLP BPD Conflict Atlas on `LoopedTLTransformer`.

    Unrolls the forward pass with retained gradients on every head's output and every MLP's output
    per visit, yielding:
    - per-unrolled-node `grad_act_score` (||dL/dy * y|| / B)
    - per-unrolled-node weight-gradient norm `grad_norm`
    - per-physical-component `(phys_layer, head_or_mlp)` cross-visit cosine `loop_cos01`
      and exact BPD `conflict_score = ||g0|| * ||g1|| * (1 - cos01)`!
    """
    t0 = time.perf_counter()
    device = model.embed.W_E.device
    cfg = model.cfg
    model.eval()

    bx = tokens[:batch_size].to(device)
    by = labels[:batch_size].to(device).squeeze(-1)
    T = bx.shape[1]

    # Store per-(visit, phys_layer, kind, head_idx) activation inputs and output tensors
    head_inputs: Dict[Tuple[int, int, int], torch.Tensor] = {}
    head_outputs: Dict[Tuple[int, int, int], torch.Tensor] = {}
    mlp_inputs: Dict[Tuple[int, int], torch.Tensor] = {}
    mlp_outputs: Dict[Tuple[int, int], torch.Tensor] = {}

    model.zero_grad(set_to_none=True)
    # Explicitly attach autograd to the residual stream so retain_grad works even when base weights are frozen!
    r = (model.embed.W_E[bx] + model.pos_embed.W_pos[:T]).detach().requires_grad_(True)
    for v in range(cfg.n_visits):
        for pl in range(cfg.n_phys_layers):
            block = model.phys_blocks[pl]
            a = block.attn
            W_Q, W_K, W_V, W_O, W_in, W_out = model._effective_block_weights(v, pl, use_adapters=use_adapters)
            x = block.ln(r)
            q = torch.einsum("btd,hde->bthe", x, W_Q) + a.b_Q
            k = torch.einsum("btd,hde->bthe", x, W_K) + a.b_K
            v_t = torch.einsum("btd,hde->bthe", x, W_V) + a.b_V
            scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg.d_head)
            pattern = scores.masked_fill(~a.mask[:T, :T], torch.finfo(scores.dtype).min).softmax(-1)
            z = torch.einsum("bhqk,bkhe->bqhe", pattern, v_t)  # [B, T, H, d_head]
            per_head_list = []
            for h in range(cfg.n_heads):
                zh = z[:, :, h, :]  # [B, T, d_head]
                oh = zh @ W_O[h]  # [B, T, d_model]
                oh.retain_grad()
                head_inputs[(v, pl, h)] = zh.detach()
                head_outputs[(v, pl, h)] = oh
                per_head_list.append(oh)
            r = r + torch.stack(per_head_list, dim=2).sum(2) + a.b_O

            x_m = block.ln(r)
            h_m = F.gelu(x_m @ W_in + block.mlp.b_in)  # [B, T, d_mlp]
            o_m = h_m @ W_out + block.mlp.b_out
            o_m.retain_grad()
            mlp_inputs[(v, pl)] = h_m.detach()
            mlp_outputs[(v, pl)] = o_m
            r = r + o_m
        if use_adapters and str(v) in model.bridges and v + 1 < cfg.n_visits:
            r = model.bridges[str(v)](r)

    logits = (model.ln_final(r) @ model.unembed.W_U + model.unembed.b_U)[:, -2, :]
    ce_loss = F.cross_entropy(logits, by)
    # Non-vanishing logit-margin objective: gold_logit - logsumexp(non_gold_logits).
    # Unlike cross-entropy, its gradient stays O(1) even at 100.0% accuracy (loss ~ 1e-7)!
    gold_logits = logits.gather(1, by.unsqueeze(1)).squeeze(1)
    masked_other = logits.masked_fill(
        F.one_hot(by, num_classes=logits.shape[-1]).bool(), float("-inf")
    )
    other_lse = torch.logsumexp(masked_other, dim=-1)
    margin_obj = -(gold_logits - other_lse).mean()
    margin_obj.backward()

    node_scores: Dict[str, Dict[str, float]] = {}
    phys_grads: Dict[str, List[torch.Tensor]] = {}

    for v in range(cfg.n_visits):
        for pl in range(cfg.n_phys_layers):
            for h in range(cfg.n_heads):
                uname = model.unrolled_node_name(v, pl, h)
                pkey = f"phys_l{pl}.h{h}"
                oh = head_outputs[(v, pl, h)]
                zh = head_inputs[(v, pl, h)]
                gh = oh.grad
                # Weight gradient of W_O[h] at this visit: [d_head, d_model]
                gW = torch.einsum("bte,btd->ed", zh, gh).detach()
                gnorm = float(gW.norm().item())
                # First-order Taylor ablation importance |sum(gh * oh)| / B (full precision!)
                ga = float((gh * oh.detach()).sum(dim=-1).abs().mean().item())
                node_scores[uname] = {
                    "visit": v,
                    "phys_layer": pl,
                    "head": h,
                    "phys_key": pkey,
                    "grad_norm": gnorm,
                    "grad_act_score": ga,
                }
                phys_grads.setdefault(pkey, []).append(gW)

            mname = model.unrolled_node_name(v, pl, None)
            mpkey = f"phys_l{pl}.mlp"
            om = mlp_outputs[(v, pl)]
            hm = mlp_inputs[(v, pl)]
            gm = om.grad
            gWm = torch.einsum("btm,btd->md", hm, gm).detach()
            gnorm_m = float(gWm.norm().item())
            ga_m = float((gm * om.detach()).sum(dim=-1).abs().mean().item())
            node_scores[mname] = {
                "visit": v,
                "phys_layer": pl,
                "head": -1,
                "phys_key": mpkey,
                "grad_norm": gnorm_m,
                "grad_act_score": ga_m,
            }
            phys_grads.setdefault(mpkey, []).append(gWm)

    model.zero_grad(set_to_none=True)

    # Physical cross-visit conflict metrics generalized across all visit pairs (i < j)
    phys_conflict: Dict[str, Dict[str, float]] = {}
    for pkey, glist in phys_grads.items():
        norms = [float(g.reshape(-1).norm().item()) for g in glist]
        n0 = norms[0] if len(norms) >= 1 else 0.0
        n1 = norms[1] if len(norms) >= 2 else 0.0
        if len(glist) >= 2:
            cos_vals: List[float] = []
            conflict_sum = 0.0
            for i in range(len(glist)):
                gi = glist[i].reshape(-1)
                ni = norms[i]
                for j in range(i + 1, len(glist)):
                    gj = glist[j].reshape(-1)
                    nj = norms[j]
                    cij = (
                        float(F.cosine_similarity(gi.unsqueeze(0), gj.unsqueeze(0)).item())
                        if (ni > 1e-12 and nj > 1e-12)
                        else 0.0
                    )
                    cos_vals.append(cij)
                    conflict_sum += ni * nj * (1.0 - cij)
            cos_mean = float(np.mean(cos_vals))
            conflict = float(conflict_sum / max(1, len(cos_vals)))
            later_e = sum(nm * nm for nm in norms[1:])
            tot_e = sum(nm * nm for nm in norms)
            l1_share = float(later_e / max(tot_e, 1e-12))
        else:
            cos_mean, conflict, l1_share = 1.0, 0.0, 0.0
        phys_conflict[pkey] = {
            "grad_norm_v0": n0,
            "grad_norm_v1": n1,
            "loop_cos01": round(cos_mean, 5),
            "loop1_energy_share": round(l1_share, 5),
            "conflict_score": conflict,
        }

    # Annotate each unrolled node with its physical conflict score
    for uname, info in node_scores.items():
        info["phys_conflict_score"] = phys_conflict[info["phys_key"]]["conflict_score"]
        info["phys_loop_cos01"] = phys_conflict[info["phys_key"]]["loop_cos01"]

    return {
        "loss": round(float(ce_loss.item()), 6),
        "margin": round(float((-margin_obj).item()), 4),
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "node_scores": node_scores,
        "phys_conflict": phys_conflict,
    }


# ---------------------------------------------------------------------------
# Circuit Metrics & Recurrent Graph Anatomy
# ---------------------------------------------------------------------------

def analyze_recurrent_circuit(
    model: LoopedTLTransformer,
    g: Any,
    circuit_json: Dict[str, List[str]],
) -> Dict[str, Any]:
    """Compute CircuitBench sparsity metrics + visit-indexed recurrent anatomy."""
    nodes = circuit_json["nodes"]
    edges = circuit_json["edges"]
    n_tot, e_tot = len(g.nodes), len(g.edges)
    node_frac = len(nodes) / max(1, n_tot)
    edge_frac = len(edges) / max(1, e_tot)
    sparsity_score = 1.0 - 0.5 * (node_frac + edge_frac)

    visit_nodes: Dict[int, List[str]] = {v: [] for v in range(model.cfg.n_visits)}
    phys_visits: Dict[str, set[int]] = {}
    for n in nodes:
        v, pl, h = model.parse_node_name(n)
        visit_nodes[v].append(n)
        pkey = f"phys_l{pl}.mlp" if h is None else f"phys_l{pl}.h{h}"
        phys_visits.setdefault(pkey, set()).add(v)

    collision_phys = sorted(pk for pk, vs in phys_visits.items() if len(vs) > 1)
    collision_heads = [pk for pk in collision_phys if ".h" in pk]
    collision_mlps = [pk for pk in collision_phys if ".mlp" in pk]

    # Classify edges: input->v, within-visit, cross-visit (v_s < v_r), v->logits
    edge_types = {"input_to_node": 0, "within_visit": 0, "cross_visit": 0, "node_to_terminal": 0, "input_to_terminal": 0}
    for e in edges:
        s_str, r_str = e.split("->", 1)
        r_node = r_str.split("<", 1)[0]
        if s_str == "input" and r_node in ("logits", "readout"):
            edge_types["input_to_terminal"] += 1
        elif s_str == "input":
            edge_types["input_to_node"] += 1
        elif r_node in ("logits", "readout"):
            edge_types["node_to_terminal"] += 1
        else:
            vs, _, _ = model.parse_node_name(s_str)
            vr, _, _ = model.parse_node_name(r_node)
            if vs == vr:
                edge_types["within_visit"] += 1
            else:
                edge_types["cross_visit"] += 1

    internal_edges = edge_types["within_visit"] + edge_types["cross_visit"]
    cross_visit_frac = edge_types["cross_visit"] / max(1, internal_edges)

    return {
        "n_nodes": len(nodes),
        "total_nodes": n_tot,
        "n_edges": len(edges),
        "total_edges": e_tot,
        "node_frac": round(node_frac, 4),
        "edge_frac": round(edge_frac, 4),
        "loopmask_size": round(node_frac + edge_frac, 4),
        "sparsity_score": round(sparsity_score, 4),
        "visit_node_counts": {f"v{v}": len(ns) for v, ns in visit_nodes.items()},
        "collision_phys_count": len(collision_phys),
        "collision_heads": collision_heads,
        "collision_mlps": collision_mlps,
        "edge_types": edge_types,
        "cross_visit_internal_edge_frac": round(cross_visit_frac, 4),
    }


def circuit_iou(c_a: Dict[str, List[str]], c_b: Dict[str, List[str]]) -> Dict[str, float]:
    na, nb = set(c_a["nodes"]), set(c_b["nodes"])
    ea, eb = set(c_a["edges"]), set(c_b["edges"])
    n_iou = len(na & nb) / max(1, len(na | nb))
    e_iou = len(ea & eb) / max(1, len(ea | eb))
    return {"node_iou": round(n_iou, 4), "edge_iou": round(e_iou, 4)}


def _build_loopmask_context(
    lm: Any,
    model: LoopedTLTransformer,
    task_splits: TaskSplits,
    *,
    floor: float,
    seed: int = 0,
    use_adapters: bool = True,
) -> Tuple[Any, Any, Any]:
    """Build exact upstream `loopmask.Context` + held-out `test` split (never touched by discovery!)."""
    view = model.unroll_for_loopmask(use_adapters=use_adapters)
    device = view.embed.W_E.device
    target = lm.Target(floor=float(floor), paired=False, positions=None)
    g = lm.build_graph(view, "logits")

    def _mk_split(xy: Tuple[torch.Tensor, torch.Tensor]) -> Any:
        tx, ty = xy[0].to(device), xy[1].to(device)
        return lm.Split(tx, ty, lm.means(view, tx))

    ctx = lm.Context(
        target=target,
        model=view,
        graph=g,
        readout=None,
        train=_mk_split(task_splits.train),
        val=_mk_split(task_splits.val),
        check=_mk_split(task_splits.check),
        gen=torch.Generator(device).manual_seed(seed),
    )
    test_split = _mk_split(task_splits.test)
    return view, ctx, test_split


def _eval_circuit_on_all_splits(
    lm: Any,
    model: LoopedTLTransformer,
    ctx: Any,
    test_split: Any,
    circuit_json: Dict[str, List[str]],
) -> Dict[str, Any]:
    g = ctx.graph
    device = g.sender.device
    node_set = set(circuit_json["nodes"])
    edge_set = set(circuit_json["edges"])
    n_mask = torch.tensor([n in node_set for n in g.nodes], dtype=torch.bool, device=device)
    e_mask = torch.tensor([e in edge_set for e in g.edges], dtype=torch.bool, device=device)
    val_acc = float(lm.accuracy(ctx, ctx.val, n_mask, e_mask)) if e_mask.any() else 0.0
    check_acc = float(lm.accuracy(ctx, ctx.check, n_mask, e_mask)) if e_mask.any() else 0.0
    test_acc = float(lm.accuracy(ctx, test_split, n_mask, e_mask)) if e_mask.any() else 0.0
    anat = analyze_recurrent_circuit(model, g, circuit_json)
    passed_test = bool(test_acc >= ctx.target.floor)
    gated_sparsity = anat["sparsity_score"] if passed_test else 0.0
    return {
        "val_acc": round(val_acc, 4),
        "check_acc": round(check_acc, 4),
        "test_acc": round(test_acc, 4),
        "floor": round(float(ctx.target.floor), 4),
        "passed_test": passed_test,
        "gated_sparsity_score": round(gated_sparsity, 4),
        **anat,
        "circuit": circuit_json,
    }


# ---------------------------------------------------------------------------
# Phase 1A: Parallel Circuit Discovery Arms + Co-Integrated CALoopMask
# ---------------------------------------------------------------------------

def run_upstream_loopmask_arm(
    model: LoopedTLTransformer,
    task_splits: TaskSplits,
    *,
    floor: float = 0.85,
    seed: int = 0,
    use_adapters: bool = True,
    mask_steps: Optional[int] = None,
    retrain_steps: Optional[int] = None,
    lambdas: Optional[Tuple[float, ...]] = None,
    lm_batch: Optional[int] = None,
    repo_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run UNMODIFIED upstream `dmodel-ai/loopmask_circuits` (`loopmask.loopmask`)."""
    lm, prov = load_upstream_loopmask(repo_dir)
    view, ctx, test_split = _build_loopmask_context(
        lm, model, task_splits, floor=floor, seed=seed, use_adapters=use_adapters
    )
    orig_ms, orig_rs, orig_lam, orig_bs = lm.MASK_STEPS, lm.RETRAIN_STEPS, lm.LAMBDAS, lm.BATCH
    orig_fwd = lm.forward
    fwd_calls = [0]

    def _counted_fwd(*args: Any, **kwargs: Any) -> Any:
        fwd_calls[0] += 1
        return orig_fwd(*args, **kwargs)

    logs: List[str] = []
    t0 = time.perf_counter()
    try:
        if mask_steps is not None:
            lm.MASK_STEPS = int(mask_steps)
        if retrain_steps is not None:
            lm.RETRAIN_STEPS = int(retrain_steps)
        if lambdas is not None:
            lm.LAMBDAS = tuple(lambdas)
        if lm_batch is not None:
            lm.BATCH = int(lm_batch)
        lm.forward = _counted_fwd
        tr_rows = lm.Rows(*task_splits.train)
        va_rows = lm.Rows(*task_splits.val)
        ch_rows = lm.Rows(*task_splits.check)
        circuit_json = lm.loopmask(
            view,
            ctx.target,
            tr_rows,
            va_rows,
            ch_rows,
            readout=None,
            seed=seed,
            log=logs.append,
        )
    finally:
        lm.MASK_STEPS, lm.RETRAIN_STEPS, lm.LAMBDAS, lm.BATCH = orig_ms, orig_rs, orig_lam, orig_bs
        lm.forward = orig_fwd

    elapsed = time.perf_counter() - t0
    res = _eval_circuit_on_all_splits(lm, model, ctx, test_split, circuit_json)
    res.update({
        "method": "upstream_loopmask",
        "elapsed_s": round(elapsed, 3),
        "forward_calls": fwd_calls[0],
        "upstream_provenance": prov,
        "logs": logs,
    })
    return res


def run_edge_pruning_arm(
    model: LoopedTLTransformer,
    task_splits: TaskSplits,
    *,
    floor: float = 0.85,
    seed: int = 0,
    use_adapters: bool = True,
    mask_steps: Optional[int] = None,
    lambdas: Optional[Tuple[float, ...]] = None,
    lm_batch: Optional[int] = None,
    repo_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Edge Pruning baseline: LoopMask Step 1 (hard-concrete masks over LAMBDAS), no Drop-Loop or Edge-Cleanup."""
    lm, _ = load_upstream_loopmask(repo_dir)
    _view, ctx, test_split = _build_loopmask_context(
        lm, model, task_splits, floor=floor, seed=seed, use_adapters=use_adapters
    )
    orig_ms, orig_lam, orig_bs, orig_fwd = lm.MASK_STEPS, lm.LAMBDAS, lm.BATCH, lm.forward
    fwd_calls = [0]

    def _counted_fwd(*args: Any, **kwargs: Any) -> Any:
        fwd_calls[0] += 1
        return orig_fwd(*args, **kwargs)

    t0 = time.perf_counter()
    try:
        if mask_steps is not None:
            lm.MASK_STEPS = int(mask_steps)
        if lambdas is not None:
            lm.LAMBDAS = tuple(lambdas)
        if lm_batch is not None:
            lm.BATCH = int(lm_batch)
        lm.forward = _counted_fwd
        g = ctx.graph
        tried = {lam: lm.masks(ctx, lam) for lam in lm.LAMBDAS}
        val = {lam: lm.accuracy(ctx, ctx.val, c.nodes, c.edges) if c.edges.any() else 0.0 for lam, c in tried.items()}
        passing = sorted((lam for lam in lm.LAMBDAS if val[lam] >= floor + lm.MARGIN), key=lambda l: -tried[l].size(g))
        if not passing:
            chosen = tried[max(lm.LAMBDAS, key=val.get)]
        else:
            chosen = lm.last_passing(ctx, [tried[lam] for lam in passing])
        circuit_json = chosen.to_json(g)
    finally:
        lm.MASK_STEPS, lm.LAMBDAS, lm.BATCH, lm.forward = orig_ms, orig_lam, orig_bs, orig_fwd

    elapsed = time.perf_counter() - t0
    res = _eval_circuit_on_all_splits(lm, model, ctx, test_split, circuit_json)
    res.update({
        "method": "edge_pruning_step1",
        "elapsed_s": round(elapsed, 3),
        "forward_calls": fwd_calls[0],
    })
    return res


def run_eap_ig_arm(
    model: LoopedTLTransformer,
    task_splits: TaskSplits,
    *,
    floor: float = 0.85,
    seed: int = 0,
    ig_steps: int = 5,
    n_batches: int = 4,
    use_adapters: bool = True,
    repo_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """EAP-IG baseline: integrated-gradient edge attribution scores over `edge_gate` in [0, 1],
    followed by binary/grid top-k edge sweep on `val` & `check` (strictly zero test access).
    """
    lm, _ = load_upstream_loopmask(repo_dir)
    _view, ctx, test_split = _build_loopmask_context(
        lm, model, task_splits, floor=floor, seed=seed, use_adapters=use_adapters
    )
    g = ctx.graph
    device = g.sender.device
    t0 = time.perf_counter()
    fwd_calls = 0

    all_nodes = torch.ones(len(g.nodes), device=device)
    edge_ig = torch.zeros(len(g.edges), device=device)

    for _b in range(n_batches):
        rows = torch.randint(len(ctx.train.tokens), (min(128, len(ctx.train.tokens)),), generator=ctx.gen, device=device)
        bx, by = ctx.train.tokens[rows], ctx.train.labels[rows].flatten()
        for step_idx in range(ig_steps):
            alpha = (step_idx + 0.5) / ig_steps
            eg = torch.full((len(g.edges),), alpha, device=device, requires_grad=True)
            _, resid = lm.forward(ctx.model, g, ctx.train.means, bx, eg, all_nodes)
            fwd_calls += 1
            loss = F.cross_entropy(lm.outputs(ctx, resid).flatten(0, 1).float(), by)
            grad = torch.autograd.grad(loss, eg)[0]
            # Removing an edge moves gate 1 -> 0, so positive attribution = -grad (harm of removal)
            edge_ig += (-grad.detach()) / (ig_steps * n_batches)

    # Sort edges by descending attribution magnitude (preferring positive harm-of-removal)
    order = torch.argsort(edge_ig, descending=True)
    # Sweep candidate edge counts cleanly on val + check
    e_tot = len(g.edges)
    grid = sorted(
        {
            max(1, int(round(frac * e_tot)))
            for frac in (
                0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22,
                0.26, 0.30, 0.35, 0.40, 0.48, 0.56, 0.65, 0.75, 0.85, 1.0,
            )
        }
    )

    def _make_k(k: int) -> Tuple[torch.Tensor, torch.Tensor]:
        em = torch.zeros(e_tot, dtype=torch.bool, device=device)
        em[order[:k]] = True
        nm = torch.ones(len(g.nodes), dtype=torch.bool, device=device)
        return lm.prune(g, nm, em)

    passing_circuits: List[Any] = []
    best_fallback: Optional[Tuple[float, Any]] = None
    for k in grid:
        nm, em = _make_k(k)
        if not em.any():
            continue
        va = lm.accuracy(ctx, ctx.val, nm, em)
        fwd_calls += 1
        c = lm.Circuit(nm, em, edge_ig)
        if best_fallback is None or va > best_fallback[0]:
            best_fallback = (va, c)
        if va >= floor + lm.MARGIN:
            passing_circuits.append(c)

    # Binary refine around smallest passing k on val
    if passing_circuits:
        smallest_k = int(passing_circuits[0].edges.sum().item())
        lo, hi = max(1, smallest_k // 2), smallest_k
        while hi - lo > 3:
            mid = (lo + hi) // 2
            nm, em = _make_k(mid)
            va = lm.accuracy(ctx, ctx.val, nm, em) if em.any() else 0.0
            fwd_calls += 1
            if va >= floor + lm.MARGIN:
                passing_circuits.insert(0, lm.Circuit(nm, em, edge_ig))
                hi = mid
            else:
                lo = mid
        passing_circuits.sort(key=lambda c: -c.size(g))
        chosen = lm.last_passing(ctx, passing_circuits)
        fwd_calls += len(passing_circuits)
    else:
        assert best_fallback is not None
        chosen = best_fallback[1]

    elapsed = time.perf_counter() - t0
    res = _eval_circuit_on_all_splits(lm, model, ctx, test_split, chosen.to_json(g))
    res.update({
        "method": "eap_ig",
        "elapsed_s": round(elapsed, 3),
        "forward_calls": fwd_calls,
    })
    return res


def run_random_matched_circuit_control(
    model: LoopedTLTransformer,
    task_splits: TaskSplits,
    *,
    target_n_nodes: int,
    target_n_edges: int,
    floor: float = 0.85,
    seed: int = 0,
    use_adapters: bool = True,
    repo_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Random connected subgraph matched to (target_n_nodes, target_n_edges) as a sham control."""
    lm, _ = load_upstream_loopmask(repo_dir)
    _view, ctx, test_split = _build_loopmask_context(
        lm, model, task_splits, floor=floor, seed=seed, use_adapters=use_adapters
    )
    g = ctx.graph
    device = g.sender.device
    rng = np.random.default_rng(seed + 4242)
    t0 = time.perf_counter()

    n_keep = max(1, min(int(target_n_nodes), len(g.nodes)))
    chosen_nodes = rng.choice(len(g.nodes), size=n_keep, replace=False)
    nm = torch.zeros(len(g.nodes), dtype=torch.bool, device=device)
    nm[torch.tensor(chosen_nodes, dtype=torch.long, device=device)] = True
    avail_edges = lm.between(g, nm).nonzero().flatten().cpu().numpy()
    e_keep = max(1, min(int(target_n_edges), len(avail_edges)))
    em = torch.zeros(len(g.edges), dtype=torch.bool, device=device)
    if len(avail_edges) > 0:
        picked = rng.choice(avail_edges, size=e_keep, replace=False)
        em[torch.tensor(picked, dtype=torch.long, device=device)] = True
    nm, em = lm.prune(g, nm, em)
    circuit_json = lm.Circuit(nm, em, torch.zeros(len(g.edges), device=device)).to_json(g)
    res = _eval_circuit_on_all_splits(lm, model, ctx, test_split, circuit_json)
    res.update({
        "method": "random_matched_control",
        "elapsed_s": round(time.perf_counter() - t0, 4),
        "forward_calls": 3,
    })
    return res


def run_caloopmask_arm(
    model: LoopedTLTransformer,
    task_splits: TaskSplits,
    *,
    floor: float = 0.85,
    seed: int = 0,
    use_adapters: bool = True,
    mask_steps: int = 1200,
    retrain_steps: int = 250,
    lambdas: Tuple[float, ...] = (0.05, 0.15, 0.4, 1.0),
    lm_batch: Optional[int] = None,
    atlas: Optional[Dict[str, Any]] = None,
    repo_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Co-Integrated `CALoopMask` (BPD Conflict-Atlas-Guided LoopMask):

    1. Uses BPD's 1-backward-pass Loop-Indexed Conflict Atlas (`grad_act_score` +
       `phys_conflict_score`) to compute node priors `z_node` and edge priors `z_edge`
       (with cross-visit bonus on `v0 -> v1` edges connecting high-conflict physical heads).
    2. Warm-starts hard-concrete gate logits (`theta_n`, `theta_e`) from BPD priors so
       dead nodes close immediately instead of burning ~800 steps from `OPEN = 3.0`.
    3. Prioritizes Drop-Loop removals directly by ascending BPD importance (evaluating only
       the bottom `min(len(alive), MAX_TRIES)` BPD-ranked alive nodes instead of all alive
       nodes, slashing Drop-Loop evaluations while keeping exact val/check validation).
    4. Runs exact LoopMask Step 3 edge cleanup and `last_passing` check-split verification.
    """
    lm, _ = load_upstream_loopmask(repo_dir)
    _view, ctx, test_split = _build_loopmask_context(
        lm, model, task_splits, floor=floor, seed=seed, use_adapters=use_adapters
    )
    g = ctx.graph
    device = g.sender.device
    t0 = time.perf_counter()

    # 1. Compute (or reuse) BPD Conflict Atlas strictly on train split
    if atlas is None:
        atlas = compute_tl_conflict_atlas(
            model, task_splits.train[0], task_splits.train[1], batch_size=256, use_adapters=use_adapters
        )

    ns = atlas["node_scores"]
    ga_arr = np.array([ns[name]["grad_act_score"] for name in g.nodes], dtype=np.float64)
    cf_arr = np.array([ns[name]["phys_conflict_score"] for name in g.nodes], dtype=np.float64)
    ga_norm = ga_arr / max(float(ga_arr.mean()), 1e-12)
    cf_norm = cf_arr / max(float(cf_arr.mean()), 1e-12)
    raw_imp = ga_norm + 0.25 * cf_norm
    # Sharp BPD warm-start: high-BPD nodes start wide open (~+3.3), low-BPD dead nodes start near -0.5!
    log_imp = np.log1p(np.maximum(raw_imp, 0.0) * 4.0)
    mu, sd = float(log_imp.mean()), float(log_imp.std() + 1e-6)
    z_node = np.clip((log_imp - mu) / sd, -1.5, 1.5)
    init_theta_n = torch.tensor(1.4 + 1.3 * z_node, dtype=torch.float32, device=device)

    # Edge warm-start from sender/receiver BPD importance + modest cross-visit retention boost
    z_sender_full = np.concatenate([[0.5], z_node])
    z_recv_full = np.concatenate([z_node, [0.5]])
    s_idx = g.sender.cpu().numpy()
    r_idx = g.receiver.cpu().numpy()
    edge_prior = 0.5 * (z_sender_full[s_idx] + z_recv_full[r_idx])
    # Boost cross-visit internal edges modestly so recurrent v0->v1 paths aren't prematurely crushed
    for ei, ename in enumerate(g.edges):
        s_str, r_str = ename.split("->", 1)
        r_node = r_str.split("<", 1)[0]
        if s_str != "input" and r_node not in ("logits", "readout"):
            vs, _, _ = model.parse_node_name(s_str)
            vr, _, _ = model.parse_node_name(r_node)
            if vr > vs:
                edge_prior[ei] += 0.35
    init_theta_e = torch.tensor(1.4 + 1.0 * np.clip(edge_prior, -1.5, 1.5), dtype=torch.float32, device=device)

    orig_fwd, orig_bs = lm.forward, lm.BATCH
    fwd_calls = [0]

    def _counted_fwd(*args: Any, **kwargs: Any) -> Any:
        fwd_calls[0] += 1
        return orig_fwd(*args, **kwargs)

    logs: List[str] = []
    try:
        lm.forward = _counted_fwd
        if lm_batch is not None:
            lm.BATCH = int(lm_batch)

        # Step 1: BPD-warm-started hard-concrete masks across lambdas
        tried: Dict[float, Any] = {}
        val_acc: Dict[float, float] = {}
        for lam in lambdas:
            te = init_theta_e.clone()
            tn = init_theta_n.clone()
            lm.train(ctx, te, tn, lam, mask_steps)
            c = lm.Circuit(*lm.prune(g, tn > 0, te > 0), te)
            tried[lam] = c
            val_acc[lam] = lm.accuracy(ctx, ctx.val, c.nodes, c.edges) if c.edges.any() else 0.0

        logs.append(
            "ca_masks: "
            + " ".join(f"{lam}:{int(c.nodes.sum())}/{int(c.edges.sum())}:{val_acc[lam]:.4f}" for lam, c in tried.items())
        )
        passing = sorted((lam for lam in lambdas if val_acc[lam] >= floor + lm.MARGIN), key=lambda l: -tried[l].size(g))
        if not passing:
            chosen = tried[max(lambdas, key=val_acc.get)]
        else:
            first = lm.last_passing(ctx, [tried[lam] for lam in passing])
            lam_best = next(lam for lam in passing if tried[lam] is first)

            # Step 2: BPD-prioritized Zero-Retrain Fast-Drop + bounded-retry Drop-Loop
            history = [first]
            ca_max_tries = 4
            while True:
                current = history[-1]
                alive = current.nodes.nonzero().flatten().tolist()
                if len(alive) <= 1:
                    break
                # Pre-screen by ascending BPD importance to slash Drop-Loop forward evaluations
                bpd_ordered = sorted(alive, key=lambda idx: float(raw_imp[idx]))
                screen_pool = bpd_ordered[: max(ca_max_tries, min(len(alive), 8))]
                base = lm.evaluate(ctx, ctx.val, current.nodes, current.edges, keep=True)[1]

                def _without(i: int) -> torch.Tensor:
                    nm = current.nodes.clone()
                    nm[i] = False
                    return nm

                pruned_candidates = {i: lm.prune(g, _without(i), current.edges) for i in screen_pool}
                drop_acc = {
                    i: (lm.evaluate(ctx, ctx.val, *pruned_candidates[i], base, g.order[i])[0] if pruned_candidates[i][1].any() else 0.0)
                    for i in screen_pool
                }
                del base
                ranked_candidates = sorted(screen_pool, key=lambda idx: (-drop_acc[idx], float(raw_imp[idx])))

                # Fast-path: if dropping the best candidate ALREADY passes val without retraining, accept at 0 retrain cost!
                best_i = ranked_candidates[0]
                if drop_acc[best_i] >= floor + lm.MARGIN and pruned_candidates[best_i][1].any():
                    nodes_new, edges_new = pruned_candidates[best_i]
                    history.append(lm.Circuit(nodes_new, edges_new, current.theta))
                    logs.append(f"ca_fastdrop: dropped {g.nodes[best_i]} (0 retrain) -> {int(nodes_new.sum())}n/{int(edges_new.sum())}e")
                    continue

                dropped = False
                for i in ranked_candidates[:ca_max_tries]:
                    theta = torch.where(current.edges, init_theta_e.clamp(min=1.5), torch.zeros_like(init_theta_e))
                    lm.train(ctx, theta, None, lam_best, retrain_steps, fixed_nodes=_without(i))
                    nodes_new, edges_new = lm.prune(g, _without(i), theta > 0)
                    if lm.passes(ctx, nodes_new, edges_new):
                        history.append(lm.Circuit(nodes_new, edges_new, theta))
                        logs.append(f"ca_loop: dropped {g.nodes[i]} -> {int(nodes_new.sum())}n/{int(edges_new.sum())}e")
                        dropped = True
                        break
                if not dropped:
                    break

            loop_best = lm.last_passing(ctx, history)
            # Step 3: Exact edge cleanup
            chosen = lm.last_passing(ctx, lm.edge_cleanup(ctx, loop_best))

        circuit_json = chosen.to_json(g)
    finally:
        lm.forward, lm.BATCH = orig_fwd, orig_bs

    elapsed = time.perf_counter() - t0
    res = _eval_circuit_on_all_splits(lm, model, ctx, test_split, circuit_json)
    res.update({
        "method": "caloopmask_cointegrated",
        "elapsed_s": round(elapsed, 3),
        "forward_calls": fwd_calls[0],
        "atlas_elapsed_s": atlas["elapsed_s"],
        "logs": logs,
    })
    return res


# ---------------------------------------------------------------------------
# Phase 1B & Phase 2: OOD Nullspace Projection + CircuitBPD Co-Integration
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_ood_input_projectors(
    model: LoopedTLTransformer,
    ood_tokens: torch.Tensor,
    *,
    energy_keep: float = 0.96,
    max_samples: int = 512,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Compute exact orthogonal complement projectors `I - Q Q^T` for every unrolled node's
    input residual stream on strictly `ood_probe` (`train` split of OOD tasks, zero test peeking!).

    Returns `(node_projectors: dict[node_name, [d_model, d_model]], interloop_projector: [d_model, d_model])`.
    """
    device = model.embed.W_E.device
    cfg = model.cfg
    model.eval()
    bx = ood_tokens[:max_samples].to(device)
    T = bx.shape[1]

    node_acts: Dict[str, torch.Tensor] = {}
    inter_acts: List[torch.Tensor] = []

    r = model.embed.W_E[bx] + model.pos_embed.W_pos[:T]
    for v in range(cfg.n_visits):
        for pl in range(cfg.n_phys_layers):
            block = model.phys_blocks[pl]
            a = block.attn
            x_attn = block.ln(r)  # [B, T, d_model]
            for h in range(cfg.n_heads):
                node_acts[model.unrolled_node_name(v, pl, h)] = x_attn.reshape(-1, cfg.d_model).detach()
            q = torch.einsum("btd,hde->bthe", x_attn, a.W_Q) + a.b_Q
            k = torch.einsum("btd,hde->bthe", x_attn, a.W_K) + a.b_K
            v_t = torch.einsum("btd,hde->bthe", x_attn, a.W_V) + a.b_V
            scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / math.sqrt(cfg.d_head)
            pattern = scores.masked_fill(~a.mask[:T, :T], torch.finfo(scores.dtype).min).softmax(-1)
            per_head = torch.einsum("bqhe,hed->bqhd", torch.einsum("bhqk,bkhe->bqhe", pattern, v_t), a.W_O)
            r = r + per_head.sum(2) + a.b_O

            x_mlp = block.ln(r)
            node_acts[model.unrolled_node_name(v, pl, None)] = x_mlp.reshape(-1, cfg.d_model).detach()
            r = r + block.mlp(x_mlp)
        if v + 1 < cfg.n_visits:
            inter_acts.append(r.reshape(-1, cfg.d_model).detach())

    def _null_proj(X: torch.Tensor) -> torch.Tensor:
        # Subsample rows for fast exact SVD
        if len(X) > 2048:
            X = X[:2048]
        _, S, Vh = torch.linalg.svd(X.float(), full_matrices=False)
        e = torch.cumsum(S ** 2, dim=0) / (S.pow(2).sum().clamp_min(1e-12))
        r_keep = int((e < energy_keep).sum().item()) + 1
        # Keep at least 8 free dimensions so target learning isn't completely rank-starved
        r_keep = max(1, min(r_keep, cfg.d_model - 8))
        Q = Vh[:r_keep]  # [r_keep, d_model]
        I = torch.eye(cfg.d_model, device=device, dtype=torch.float32)
        return I - Q.T @ Q

    projs = {name: _null_proj(act) for name, act in node_acts.items()}
    inter_proj = _null_proj(torch.cat(inter_acts, dim=0)) if inter_acts else torch.eye(cfg.d_model, device=device)
    return projs, inter_proj


class SequenceOODRouter:
    """Self-contained internal OOD prompt router on frozen input embeddings (zero external model)."""

    def __init__(self, centroids: np.ndarray, q_sub: np.ndarray, tau_cos: float, tau_sub: float):
        self.centroids = centroids
        self.q_sub = q_sub
        self.tau_cos = float(tau_cos)
        self.tau_sub = float(tau_sub)

    @staticmethod
    @torch.no_grad()
    def _embed(model: LoopedTLTransformer, tokens: torch.Tensor) -> np.ndarray:
        device = model.embed.W_E.device
        tx = tokens.to(device)
        # Mean-pooled + task-token embedding from strictly frozen W_E + W_pos
        e = model.embed.W_E[tx] + model.pos_embed.W_pos[: tx.shape[1]]
        feat = torch.cat([e[:, 1, :], e.mean(dim=1)], dim=-1)
        feat = F.normalize(feat.float(), p=2, dim=-1)
        return feat.cpu().numpy()

    @classmethod
    def fit(cls, model: LoopedTLTransformer, train_tokens: torch.Tensor, task_ids: Sequence[str]) -> "SequenceOODRouter":
        H = cls._embed(model, train_tokens)
        uniq = sorted(set(task_ids))
        cents = []
        for u in uniq:
            m = np.array([t == u for t in task_ids])
            v = H[m].mean(axis=0)
            cents.append(v / max(float(np.linalg.norm(v)), 1e-12))
        C = np.stack(cents, axis=0)
        sims = (H @ C.T).max(axis=1)
        tau_cos = float(np.percentile(sims, 1) - 0.02)
        _, S, Vh = np.linalg.svd(H, full_matrices=False)
        energy = np.cumsum(S ** 2) / max(float((S ** 2).sum()), 1e-12)
        r = max(1, min(int(np.searchsorted(energy, 0.96) + 1), H.shape[1] - 4))
        q_sub = Vh[:r].astype(np.float32)
        sub_s = np.linalg.norm(H @ q_sub.T, axis=1)
        tau_sub = float(np.percentile(sub_s, 1) - 0.05)
        return cls(C.astype(np.float32), q_sub, tau_cos, tau_sub)

    def should_adapt(self, model: LoopedTLTransformer, tokens: torch.Tensor) -> torch.Tensor:
        H = self._embed(model, tokens)
        sims = (H @ self.centroids.T).max(axis=1)
        sub_s = np.linalg.norm(H @ self.q_sub.T, axis=1)
        return torch.tensor((sims >= self.tau_cos) & (sub_s >= self.tau_sub), dtype=torch.bool)


def _node_param_cost(cfg: LoopedTLConfig, node_name: str, rank: int) -> int:
    if node_name.startswith("m"):
        return rank * (cfg.d_model + cfg.d_mlp) * 2
    return rank * (cfg.d_model + cfg.d_head) * 4


def _allocate_matched_ranks(
    cfg: LoopedTLConfig,
    selected_nodes: Sequence[str],
    target_param_budget: int,
    *,
    tied_physical: bool = False,
) -> Dict[str, int]:
    """Allocate integer LoRA ranks across `selected_nodes` to closely match `target_param_budget`."""
    nodes = list(dict.fromkeys(selected_nodes))
    if not nodes:
        return {}
    if tied_physical:
        # Count unique physical components
        phys_rep: Dict[Tuple[int, Optional[int]], str] = {}
        for n in nodes:
            if n.startswith("m"):
                key = (int(n[1:]) % cfg.n_phys_layers, None)
            else:
                l_part, h_part = n[1:].split(".h")
                key = (int(l_part) % cfg.n_phys_layers, int(h_part))
            phys_rep.setdefault(key, n)
        unit_cost = sum(_node_param_cost(cfg, n, 1) for n in phys_rep.values())
    else:
        unit_cost = sum(_node_param_cost(cfg, n, 1) for n in nodes)

    base_r = max(1, min(cfg.d_head, int(round(target_param_budget / max(1, unit_cost)))))
    return {n: base_r for n in nodes}


def run_bpd_adaptation_arm(
    base_model: LoopedTLTransformer,
    suite: RecurrentCircuitSuite,
    *,
    arm: str,
    target_tasks: Sequence[str] = TARGET_TASKS,
    ood_tasks: Sequence[str] = OOD_TASKS,
    ood_circuit_nodes: Optional[Sequence[str]] = None,
    target_circuit_nodes: Optional[Sequence[str]] = None,
    atlas: Optional[Dict[str, Any]] = None,
    ood_projectors: Optional[Dict[str, torch.Tensor]] = None,
    inter_ood_projector: Optional[torch.Tensor] = None,
    param_budget: int = 16384,
    steps: int = 450,
    batch_size: int = 128,
    lr: float = 4e-3,
    seed: int = 0,
    router: Optional[SequenceOODRouter] = None,
    use_bridge: bool = True,
) -> Tuple[LoopedTLTransformer, Dict[str, Any]]:
    """Train one BPD adaptation arm from an exact copy of `base_model` with zero-delta verification.

    Supported arms:
      - `base`: untouched base model
      - `tied_lora`: tied adapters across visits on all physical heads & MLPs
      - `uniform_bpd`: loop-decoupled adapters (`v0 != v1`) on all unrolled nodes + bridge
      - `conflict_atlas_bpd`: standalone Recinterp BPD selecting top-50% nodes by BPD Conflict Atlas
      - `random_mask_bpd`: matched-budget random node subset control
      - `circuit_bpd_shield`: LoopMask `C_OOD` shielding (freezes `C_OOD`, adapts complement + OOD-projected collisions)
      - `cointegrated_caloopmask_bpd`: Full bidirectional co-integration (`C_target` targeted, `C_OOD \\ C_target` frozen,
        `C_target ∩ C_OOD` and `v0 ∩ v1` collisions loop-decoupled + OOD-nullspace projected + OOD-projected bridge)
    """
    t0 = time.perf_counter()
    device = base_model.embed.W_E.device
    cfg = base_model.cfg

    # Clone base model cleanly without mutating caller's base_model
    model = LoopedTLTransformer(cfg).to(device)
    model.load_state_dict(base_model.state_dict(), strict=True)
    for p in model.parameters():
        p.requires_grad_(False)

    all_nodes = model.all_unrolled_nodes()
    ood_set = set(ood_circuit_nodes or [])
    tgt_set = set(target_circuit_nodes or [])
    ood_projectors = ood_projectors or {}

    selected_nodes: List[str] = []
    tied = False
    active_projs: Dict[str, torch.Tensor] = {}
    bridge_rank = 0
    bridge_proj: Optional[torch.Tensor] = None

    if arm == "base":
        trainable_params = 0
    elif arm == "tied_lora":
        tied = True
        selected_nodes = all_nodes
        node_ranks = _allocate_matched_ranks(cfg, selected_nodes, param_budget, tied_physical=True)
        trainable_params = model.attach_bpd_adapters(node_ranks, tied_physical=True, seed=seed)
    elif arm == "uniform_bpd":
        selected_nodes = all_nodes
        bridge_rank = 8 if use_bridge else 0
        b_cost = bridge_rank * cfg.d_model * 2 * max(0, cfg.n_visits - 1)
        node_ranks = _allocate_matched_ranks(cfg, selected_nodes, max(1024, param_budget - b_cost))
        trainable_params = model.attach_bpd_adapters(node_ranks, bridge_rank=bridge_rank, seed=seed)
    elif arm == "conflict_atlas_bpd":
        assert atlas is not None, "conflict_atlas_bpd requires BPD Conflict Atlas"
        scored = sorted(
            all_nodes,
            key=lambda n: atlas["node_scores"][n]["phys_conflict_score"] + 0.5 * atlas["node_scores"][n]["grad_act_score"],
            reverse=True,
        )
        k_sel = max(4, len(all_nodes) // 2)
        selected_nodes = scored[:k_sel]
        bridge_rank = 8 if use_bridge else 0
        b_cost = bridge_rank * cfg.d_model * 2 * max(0, cfg.n_visits - 1)
        node_ranks = _allocate_matched_ranks(cfg, selected_nodes, max(1024, param_budget - b_cost))
        trainable_params = model.attach_bpd_adapters(node_ranks, bridge_rank=bridge_rank, seed=seed)
    elif arm == "random_mask_bpd":
        rng_m = np.random.default_rng(seed + 7001)
        k_sel = max(4, len(tgt_set) if tgt_set else (len(all_nodes) // 2))
        k_sel = min(k_sel, len(all_nodes))
        selected_nodes = [all_nodes[i] for i in sorted(rng_m.choice(len(all_nodes), size=k_sel, replace=False))]
        bridge_rank = 8 if use_bridge else 0
        b_cost = bridge_rank * cfg.d_model * 2 * max(0, cfg.n_visits - 1)
        node_ranks = _allocate_matched_ranks(cfg, selected_nodes, max(1024, param_budget - b_cost))
        trainable_params = model.attach_bpd_adapters(node_ranks, bridge_rank=bridge_rank, seed=seed)
    elif arm == "circuit_bpd_shield":
        # Freeze OOD-circuit nodes; adapt complement freely + allow OOD-nullspace-projected adapters on top conflict OOD nodes
        complement = [n for n in all_nodes if n not in ood_set]
        # Also include top-2 high-conflict OOD nodes STRICTLY with OOD-nullspace projection
        ood_ranked = sorted(
            ood_set,
            key=lambda n: (atlas["node_scores"][n]["phys_conflict_score"] + atlas["node_scores"][n]["grad_act_score"])
            if atlas is not None
            else 0.0,
            reverse=True,
        )
        projected_collisions = ood_ranked[: min(2, len(ood_ranked))]
        selected_nodes = complement + projected_collisions
        for n in projected_collisions:
            if n in ood_projectors:
                active_projs[n] = ood_projectors[n]
        bridge_rank = 8 if use_bridge else 0
        bridge_proj = inter_ood_projector
        b_cost = bridge_rank * cfg.d_model * 2 * max(0, cfg.n_visits - 1)
        node_ranks = _allocate_matched_ranks(cfg, selected_nodes, max(1024, param_budget - b_cost))
        trainable_params = model.attach_bpd_adapters(
            node_ranks,
            ood_projectors=active_projs,
            bridge_rank=bridge_rank,
            bridge_ood_projector=bridge_proj,
            seed=seed,
        )
    elif arm == "cointegrated_caloopmask_bpd":
        # Full bidirectional co-integration:
        # 1. Strictly freeze C_OOD \ C_target (zero params!)
        # 2. Adapt C_target \ C_OOD freely (concentrated rank budget)
        # 3. On C_target ∩ C_OOD collision nodes: loop-decouple with EXACT OOD-nullspace projection!
        # 4. If C_target is tiny (< 4 nodes), backfill with top non-OOD nodes by BPD conflict score
        pure_tgt = [n for n in all_nodes if (n in tgt_set and n not in ood_set)]
        coll_tgt = [n for n in all_nodes if (n in tgt_set and n in ood_set)]
        selected_nodes = pure_tgt + coll_tgt
        if len(selected_nodes) < 4:
            non_ood = [n for n in all_nodes if n not in ood_set and n not in selected_nodes]
            if atlas is not None:
                non_ood.sort(
                    key=lambda n: atlas["node_scores"][n]["phys_conflict_score"] + atlas["node_scores"][n]["grad_act_score"],
                    reverse=True,
                )
            selected_nodes.extend(non_ood[: 4 - len(selected_nodes)])
        for n in selected_nodes:
            if n in ood_set and n in ood_projectors:
                active_projs[n] = ood_projectors[n]
        bridge_rank = 8 if use_bridge else 0
        bridge_proj = inter_ood_projector
        b_cost = bridge_rank * cfg.d_model * 2 * max(0, cfg.n_visits - 1)
        node_ranks = _allocate_matched_ranks(cfg, selected_nodes, max(1024, param_budget - b_cost))
        trainable_params = model.attach_bpd_adapters(
            node_ranks,
            ood_projectors=active_projs,
            bridge_rank=bridge_rank,
            bridge_ood_projector=bridge_proj,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown adaptation arm: {arm}")

    # Verify EXACT zero-delta init before step 1!
    probe_x = suite.tasks[target_tasks[0]].val[0][:32].to(device)
    with torch.no_grad():
        zero_delta_err = float((model(probe_x, use_adapters=True) - model(probe_x, use_adapters=False)).abs().max().item())

    # Train strictly on target_tasks train splits (zero OOD rehearsal -> pure structural forgetting test!)
    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    if arm != "base" and trainable_params > 0:
        tr_x, tr_y, _ = concat_task_splits(suite, target_tasks, "train")
        va_x, va_y, _ = concat_task_splits(suite, target_tasks, "val")
        tr_x_g, tr_y_g = tr_x.to(device), tr_y.to(device).squeeze(-1)

        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
        gen = torch.Generator(device).manual_seed(seed + 919)

        model.train()
        for step in range(1, steps + 1):
            idx = torch.randint(len(tr_x_g), (min(batch_size, len(tr_x_g)),), generator=gen, device=device)
            opt.zero_grad()
            logits = model(tr_x_g[idx], use_adapters=True)[:, -2, :]
            loss = F.cross_entropy(logits, tr_y_g[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()

            if step % 50 == 0 or step == steps:
                va_res = eval_tl_task(model, va_x, va_y, use_adapters=True)
                if va_res["accuracy"] > best_val:
                    best_val = va_res["accuracy"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)

    # Evaluate on strictly held-out test splits: BOTH UNROUTED (structural) AND ROUTED!
    model.eval()
    target_test_by_task: Dict[str, Any] = {}
    target_correct_all: List[int] = []
    for t in target_tasks:
        tx, ty = suite.tasks[t].test
        r_un = eval_tl_task(model, tx, ty, use_adapters=(arm != "base"))
        target_test_by_task[t] = {"accuracy": round(r_un["accuracy"], 4), "ce_loss": round(r_un["ce_loss"], 4), "n": r_un["n"]}
        target_correct_all.extend(r_un["correct"])
    target_acc_unrouted = float(np.mean(target_correct_all))

    ood_test_by_task: Dict[str, Any] = {}
    ood_correct_unrouted: List[int] = []
    ood_correct_routed: List[int] = []
    ood_routed_to_base_cnt = 0
    ood_total_cnt = 0
    for t in ood_tasks:
        tx, ty = suite.tasks[t].test
        r_un = eval_tl_task(model, tx, ty, use_adapters=(arm != "base"))
        ood_correct_unrouted.extend(r_un["correct"])
        ood_test_by_task[t] = {
            "unrouted_accuracy": round(r_un["accuracy"], 4),
            "unrouted_ce_loss": round(r_un["ce_loss"], 4),
            "n": r_un["n"],
        }
        if router is not None and arm != "base":
            adapt_mask = router.should_adapt(model, tx)
            r_base = eval_tl_task(model, tx, ty, use_adapters=False)
            routed_ok = [
                r_un["correct"][i] if bool(adapt_mask[i]) else r_base["correct"][i]
                for i in range(len(tx))
            ]
            ood_correct_routed.extend(routed_ok)
            ood_routed_to_base_cnt += int((~adapt_mask).sum().item())
            ood_test_by_task[t]["routed_accuracy"] = round(float(np.mean(routed_ok)), 4)
        else:
            ood_correct_routed.extend(r_un["correct"])
            ood_routed_to_base_cnt += len(tx) if arm == "base" else 0
            ood_test_by_task[t]["routed_accuracy"] = round(r_un["accuracy"], 4)
        ood_total_cnt += len(tx)

    ood_acc_unrouted = float(np.mean(ood_correct_unrouted))
    ood_acc_routed = float(np.mean(ood_correct_routed))
    harmonic_unrouted = (
        2.0 * target_acc_unrouted * ood_acc_unrouted / max(1e-12, target_acc_unrouted + ood_acc_unrouted)
    )

    return model, {
        "arm": arm,
        "seed": seed,
        "tied_physical": tied,
        "selected_nodes": selected_nodes,
        "n_selected_nodes": len(selected_nodes),
        "n_ood_projected_nodes": len(active_projs),
        "n_frozen_ood_nodes": len(ood_set - set(selected_nodes)),
        "bridge_rank": bridge_rank,
        "trainable_params": int(trainable_params),
        "zero_delta_init_err": zero_delta_err,
        "best_val_acc": round(best_val, 4) if best_val >= 0 else None,
        "target_test_acc_unrouted": round(target_acc_unrouted, 4),
        "ood_test_acc_unrouted": round(ood_acc_unrouted, 4),
        "ood_test_acc_routed": round(ood_acc_routed, 4),
        "ood_routed_to_base_rate": round(ood_routed_to_base_cnt / max(1, ood_total_cnt), 4),
        "harmonic_target_x_unrouted_ood": round(harmonic_unrouted, 4),
        "target_by_task": target_test_by_task,
        "ood_by_task": ood_test_by_task,
        "target_correct": target_correct_all,
        "ood_correct_unrouted": ood_correct_unrouted,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def run_bpd_loopmask_stage(
    out_dir: Path,
    *,
    seed: int = 20261218,
    device: str = "cpu",
    mode: str = "caloopmask",
    train_steps: int = 500,
    mask_steps: int = 400,
    retrain_steps: int = 120,
    floor: float = 0.80,
) -> Dict[str, Any]:
    """Recinterp MCP stage helper: train/evaluate a compact LoopedTLTransformer + run LoopMask/CALoopMask."""
    out_dir.mkdir(parents=True, exist_ok=True)
    suite = build_recurrent_circuit_suite(seed=seed, n_train=800, n_val=200, n_check=200, n_test=240)
    model, tr_info = train_looped_base_model(
        suite,
        task_weights={"ood_induct_copy": 0.5, "hop2_pointer": 0.5},
        steps=train_steps,
        seed=seed,
        device=device,
    )
    atlas = compute_tl_conflict_atlas(model, suite.tasks["hop2_pointer"].train[0], suite.tasks["hop2_pointer"].train[1])
    if mode == "upstream":
        c_res = run_upstream_loopmask_arm(
            model,
            suite.tasks["hop2_pointer"],
            floor=floor,
            seed=seed,
            mask_steps=mask_steps,
            retrain_steps=retrain_steps,
        )
    else:
        c_res = run_caloopmask_arm(
            model,
            suite.tasks["hop2_pointer"],
            floor=floor,
            seed=seed,
            mask_steps=mask_steps,
            retrain_steps=retrain_steps,
            atlas=atlas,
        )
    summary = {
        "stage": "bpd_loopmask_circuit",
        "mode": mode,
        "seed": seed,
        "eval_contract_sha256": suite.eval_contract_sha256,
        "train_info": tr_info,
        "circuit_result": {k: v for k, v in c_res.items() if k != "logs"},
        "phys_conflict": atlas["phys_conflict"],
    }
    (out_dir / "loopmask_circuit_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
