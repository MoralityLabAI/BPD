"""BPD adapter for PocketTl0n PTL-04B shared-weight recurrent evidence selector.

Connects the 6-slot shared-weight looped-transformer evidence selector
(``h_query, h_cands, h_mem, h_req, h_conf, h_budget``) to BPD's causal/spectral
tooling without touching any sealed BPD evaluation cohorts:
  - ``rollout`` returns ``(readouts, boundary_states, visible_states, x_emb)``
    with ``visible_states`` projected strictly onto the linear readout rowspace
    (``action_head`` first-layer projection + ``stop_head``), separating visible
    control dimensions from kernel directions (parity with ``TRMBPDAdapter``).
  - ``default_pockettl0n_c_per_module`` enumerates the shared linear sites inside
    ``shared_loop`` for BPD decomposition & rank-k intervention studies.
  - ``load_ptl04b_mechinterp_fixture`` loads and validates sanitized PTL-04B
    mechanistic receipts (separating observational probes, dose-matched causal
    interventions + shams, and linear-algebraic spectral/Jacobian witnesses).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor, nn

from mechinterp.bpd.adapters.trm import compute_head_projector_f64

D_QUERY_OBS = 20
D_GAP_OBS = 14
D_CAND_OBS = 24
SLOT_NAMES: tuple[str, ...] = ("h_mem", "h_req", "h_conf", "h_budget")
CONTROLLER_ACTIONS: tuple[str, ...] = (
    "retrieve",
    "retain",
    "replace",
    "refine",
    "stop",
    "abstain",
)


class SharedFactoredLoopBlock(nn.Module):
    """Shared-weight TRM/looped-transformer block matching PocketTl0n PTL-04B."""

    def __init__(self, d_slot: int = 64, n_heads: int = 4) -> None:
        super().__init__()
        self.d_slot = d_slot
        self.d_state = d_slot * 4
        self.slot_attn = nn.MultiheadAttention(d_slot, n_heads, batch_first=True)
        self.slot_ln1 = nn.LayerNorm(d_slot)
        self.self_attn = nn.MultiheadAttention(d_slot, n_heads, batch_first=True)
        self.slot_ln2 = nn.LayerNorm(d_slot)
        self.slot_ffn = nn.Sequential(
            nn.Linear(d_slot, d_slot * 3),
            nn.SiLU(),
            nn.Linear(d_slot * 3, d_slot),
        )
        self.slot_gate = nn.Linear(d_slot * 2, d_slot)
        self.slot_ln3 = nn.LayerNorm(d_slot)
        self.cand_ctx_proj = nn.Linear(d_slot * 4, d_slot)
        self.cand_ffn = nn.Sequential(
            nn.Linear(d_slot * 2, d_slot * 2),
            nn.SiLU(),
            nn.Linear(d_slot * 2, d_slot),
        )
        self.cand_ln = nn.LayerNorm(d_slot)
        self.cand_score_head = nn.Linear(d_slot * 2, 1)

    def forward(
        self,
        h_query: Tensor,
        h_cands: Tensor,
        h_mem: Tensor,
        h_req: Tensor,
        h_conf: Tensor,
        h_budget: Tensor,
        cand_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        slots = torch.stack([h_mem, h_req, h_conf, h_budget], dim=1)
        safe_key_pad = (~cand_mask).clone()
        all_pad = safe_key_pad.all(dim=1)
        if all_pad.any():
            safe_key_pad[all_pad, 0] = False

        attn_out, _ = self.slot_attn(
            slots, h_cands, h_cands, key_padding_mask=safe_key_pad, need_weights=False
        )
        slots_1 = self.slot_ln1(slots + attn_out)

        q_and_slots = torch.cat([h_query.unsqueeze(1), slots_1], dim=1)
        sa_out, _ = self.self_attn(
            q_and_slots, q_and_slots, q_and_slots, need_weights=False
        )
        slots_2 = self.slot_ln2(slots_1 + sa_out[:, 1:, :])

        ffn_delta = self.slot_ffn(slots_2)
        gate = torch.sigmoid(self.slot_gate(torch.cat([slots, slots_2], dim=-1)))
        new_slots = self.slot_ln3(slots + gate * ffn_delta)

        new_mem = new_slots[:, 0, :]
        new_req = new_slots[:, 1, :]
        new_conf = new_slots[:, 2, :]
        new_budget = new_slots[:, 3, :]

        ctx = self.cand_ctx_proj(
            torch.cat([h_query, new_mem, new_req, new_budget], dim=-1)
        )
        ctx_exp = ctx.unsqueeze(1).expand_as(h_cands)
        c_delta = self.cand_ffn(torch.cat([h_cands, ctx_exp], dim=-1))
        new_cands = self.cand_ln(h_cands + 0.5 * c_delta)
        cand_logits = (
            self.cand_score_head(torch.cat([new_cands, ctx_exp], dim=-1))
            .squeeze(-1)
            .masked_fill(~cand_mask, -1e4)
        )
        return new_cands, new_mem, new_req, new_conf, new_budget, cand_logits


class PocketTl0nRecurrentSelector(nn.Module):
    """Exact state-dict-compatible PocketTl0n PTL-04B recurrent selector (~248K params)."""

    def __init__(
        self, d_slot: int = 64, n_heads: int = 4, default_loops: int = 4
    ) -> None:
        super().__init__()
        self.arch_name = "recurrent_trm_selector"
        self.d_slot = d_slot
        self.default_loops = default_loops

        self.query_enc = nn.Sequential(
            nn.Linear(D_QUERY_OBS, d_slot * 2),
            nn.SiLU(),
            nn.Linear(d_slot * 2, d_slot),
            nn.LayerNorm(d_slot),
        )
        self.cand_enc = nn.Sequential(
            nn.Linear(D_CAND_OBS, d_slot * 2),
            nn.SiLU(),
            nn.Linear(d_slot * 2, d_slot),
            nn.LayerNorm(d_slot),
        )
        self.gap_to_slots = nn.Sequential(
            nn.Linear(D_GAP_OBS + D_QUERY_OBS, d_slot * 4),
            nn.SiLU(),
            nn.Linear(d_slot * 4, d_slot * 4),
        )
        self.carry_gate = nn.Linear(d_slot * 8, d_slot * 4)
        self.shared_loop = SharedFactoredLoopBlock(d_slot=d_slot, n_heads=n_heads)
        self.action_head = nn.Sequential(
            nn.Linear(d_slot * 4, d_slot * 2),
            nn.SiLU(),
            nn.Linear(d_slot * 2, len(CONTROLLER_ACTIONS)),
        )
        self.stop_head = nn.Linear(d_slot * 2, 1)

    def encode_inputs(
        self, q_vec: Tensor, gap_vec: Tensor, cand_vecs: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        h_query = self.query_enc(q_vec)
        h_cands = self.cand_enc(cand_vecs)
        init_flat = self.gap_to_slots(torch.cat([gap_vec, q_vec], dim=-1))
        return h_query, h_cands, init_flat

    def step_loop(
        self,
        h_query: Tensor,
        h_cands: Tensor,
        flat_state: Tensor,
        cand_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        h_mem, h_req, h_conf, h_budget = flat_state.chunk(4, dim=-1)
        new_cands, n_mem, n_req, n_conf, n_budget, cand_logits = self.shared_loop(
            h_query, h_cands, h_mem, h_req, h_conf, h_budget, cand_mask
        )
        new_flat = torch.cat([n_mem, n_req, n_conf, n_budget], dim=-1)
        act_logits = self.action_head(new_flat)
        stop_prob = torch.sigmoid(
            self.stop_head(torch.cat([n_conf, n_budget], dim=-1))
        ).squeeze(-1)
        return new_cands, new_flat, cand_logits, act_logits, stop_prob


def default_pockettl0n_c_per_module(
    model: PocketTl0nRecurrentSelector, c: int = 16
) -> dict[str, int]:
    """Enumerate shared linear intervention/decomposition sites in ``shared_loop``."""
    _ = model
    return {
        "shared_loop.slot_ffn.0": c,
        "shared_loop.slot_ffn.2": c,
        "shared_loop.slot_gate": c,
        "shared_loop.cand_ctx_proj": c,
        "shared_loop.cand_ffn.0": c,
        "shared_loop.cand_ffn.2": c,
    }


def build_mini_pockettl0n_selector(
    *, d_slot: int = 32, n_heads: int = 4, default_loops: int = 4, seed: int = 0
) -> PocketTl0nRecurrentSelector:
    """Build a compact deterministic selector for fast CPU BPD tests."""
    torch.manual_seed(seed)
    return PocketTl0nRecurrentSelector(
        d_slot=d_slot, n_heads=n_heads, default_loops=default_loops
    ).eval()


@dataclass
class PocketTl0nSelectorBatch:
    """Observable PocketTl0n episode batch with optional clean-state trajectory cache."""

    q_vec: Tensor  # [B, D_QUERY_OBS]
    gap_vec: Tensor  # [B, D_GAP_OBS]
    cand_vecs: Tensor  # [B, M, D_CAND_OBS]
    cand_mask: Tensor  # [B, M] bool
    clean_states: list[tuple[Tensor, Tensor]] | None = None  # [(h_cands, flat_state), ...]


class PocketTl0nSelectorBPDAdapter:
    """BPD adapter exposing visible-rowspace projection, rollouts, and loop Jacobians."""

    def __init__(self, model: PocketTl0nRecurrentSelector) -> None:
        self.model = model
        # Linear readout rowspace over the 4*d_slot state from action_head input projection
        first_lin = model.action_head[0]
        assert isinstance(first_lin, nn.Linear)
        v_head, p_head, p_perp = compute_head_projector_f64(first_lin.weight)
        self.v_head = v_head  # [4*d_slot, r]
        self.p_head = p_head  # [4*d_slot, 4*d_slot]
        self.p_perp = p_perp  # [4*d_slot, 4*d_slot]
        self.visible_dim = int(v_head.shape[1])
        self.state_dim = int(model.d_slot * 4)

    def _visible_projection(self, flat_state: Tensor) -> Tensor:
        vh = self.v_head.to(device=flat_state.device, dtype=torch.float32)
        return flat_state.float() @ vh

    @torch.no_grad()
    def make_batch_with_clean_cache(
        self,
        q_vec: Tensor,
        gap_vec: Tensor,
        cand_vecs: Tensor,
        cand_mask: Tensor,
        total_loops: int,
    ) -> PocketTl0nSelectorBatch:
        h_query, h_cands, flat_state = self.model.encode_inputs(q_vec, gap_vec, cand_vecs)
        states: list[tuple[Tensor, Tensor]] = []
        for _ in range(total_loops):
            states.append((h_cands.detach().clone(), flat_state.detach().clone()))
            h_cands, flat_state, _, _, _ = self.model.step_loop(
                h_query, h_cands, flat_state, cand_mask
            )
        return PocketTl0nSelectorBatch(
            q_vec=q_vec,
            gap_vec=gap_vec,
            cand_vecs=cand_vecs,
            cand_mask=cand_mask,
            clean_states=states,
        )

    def sample_clean_window_state(
        self, batch: PocketTl0nSelectorBatch, tau0: int
    ) -> tuple[Tensor, Tensor]:
        if batch.clean_states is None:
            raise ValueError("PocketTl0nSelectorBatch has no cached clean_states")
        hc, fs = batch.clean_states[tau0]
        return hc.clone(), fs.clone()

    def rollout(
        self,
        batch: PocketTl0nSelectorBatch,
        n_passes: int,
        pass_offset: int = 0,
        init_state: tuple[Tensor, Tensor] | None = None,
        intervention_fn: Callable[[int, Tensor], Tensor] | None = None,
    ) -> tuple[dict[int, Tensor], dict[int, Tensor], dict[int, Tensor], Tensor]:
        """Run ``n_passes`` shared-loop invocations; return readouts, states, visible projections, query emb."""
        h_query, h_cands, flat_state = self.model.encode_inputs(
            batch.q_vec, batch.gap_vec, batch.cand_vecs
        )
        if init_state is not None:
            h_cands, flat_state = init_state[0].clone(), init_state[1].clone()

        readouts: dict[int, Tensor] = {}
        boundary_states: dict[int, Tensor] = {}
        visible_states: dict[int, Tensor] = {}

        for local_k in range(n_passes):
            tau = pass_offset + local_k
            if intervention_fn is not None:
                flat_state = intervention_fn(tau, flat_state)
            visible_states[tau] = self._visible_projection(flat_state)
            h_cands, flat_state, _cand_logits, act_logits, _stop_p = self.model.step_loop(
                h_query, h_cands, flat_state, batch.cand_mask
            )
            readouts[tau] = act_logits
            boundary_states[tau] = flat_state

        return readouts, boundary_states, visible_states, h_query.float()

    def measure_loop_jacobian_spectrum(
        self, batch: PocketTl0nSelectorBatch, *, loop_idx: int = 0
    ) -> dict[str, float]:
        """Compute exact autograd Jacobian ``d s_{t+1} / d s_t`` for item 0 at ``loop_idx``."""
        self.model.eval()
        q0 = batch.q_vec[:1]
        g0 = batch.gap_vec[:1]
        c0 = batch.cand_vecs[:1]
        m0 = batch.cand_mask[:1]
        h_query, h_cands, flat_state = self.model.encode_inputs(q0, g0, c0)
        with torch.no_grad():
            for _ in range(loop_idx):
                h_cands, flat_state, _, _, _ = self.model.step_loop(
                    h_query, h_cands, flat_state, m0
                )
        s0 = flat_state.detach().clone().requires_grad_(True)
        hq_d = h_query.detach()
        hc_d = h_cands.detach()

        def _fn(s_flat: Tensor) -> Tensor:
            _, s_next, _, _, _ = self.model.step_loop(hq_d, hc_d, s_flat.unsqueeze(0), m0)
            return s_next.squeeze(0)

        jac = torch.autograd.functional.jacobian(_fn, s0.squeeze(0))
        eigvals = torch.linalg.eigvals(jac.double()).abs()
        svals = torch.linalg.svdvals(jac.double())
        return {
            "state_dim": float(jac.shape[0]),
            "spectral_radius": round(float(eigvals.max().item()), 6),
            "top_singular_value": round(float(svals[0].item()), 6),
            "frobenius_norm": round(float(torch.linalg.norm(jac.double()).item()), 6),
        }


def load_ptl04b_mechinterp_fixture(path: str | Path) -> dict[str, Any]:
    """Load and validate a sanitized PocketTl0n PTL-04B BPD mechanistic fixture."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "pockettl0n.bpd_mechinterp_receipt.v1":
        raise ValueError(f"Unexpected schema: {data.get('schema')!r}")
    comp = data.get("bpd_protocol_compliance") or {}
    if not comp.get("probes_trained_dev_only"):
        raise ValueError("Fixture violated probes_trained_dev_only invariant")
    if not comp.get("dose_matched_shams_included"):
        raise ValueError("Fixture violated dose_matched_shams_included invariant")
    if not comp.get("sealed_bpd_cohorts_untouched"):
        raise ValueError("Fixture violated sealed_bpd_cohorts_untouched invariant")
    return data
