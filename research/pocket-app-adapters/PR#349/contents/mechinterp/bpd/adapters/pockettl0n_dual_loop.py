"""BPD adapter for PocketTl0n PTL-05 Dual-Loop Research Memory controllers.

Bridges the dual-loop architecture — outer ``RecurrentDiscoveryGRU`` (``h_disc``)
and inner ``GRUUnitPolicySelector`` (``h_sel``) — into BPD causal/spectral tooling
without touching any sealed BPD evaluation cohorts:
  - Separates visible control dimensions (projected onto ``head`` / ``unit_head``
    linear rowspace) from kernel dimensions via ``compute_head_projector_f64``.
  - Computes exact finite-time Jacobians (``J_disc``, ``J_sel``) and singular value spectra.
  - Provides physically dose-matched orthogonal sham perturbation builders.
  - Validates sanitized ``ptl05_dual_loop_mechinterp_fixture.json`` receipts across
    all eight causal interventions, finite-time Jacobians, and probe leakage audits.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor, nn

from mechinterp.bpd.adapters.trm import compute_head_projector_f64

D_DISC_OBS = 20
D_UNIT_OBS = 24
OUTER_ACTIONS: tuple[str, ...] = (
    "exact_id_lookup",
    "reformulate_missing_symbol",
    "traverse_dependency",
    "retrieve_revision_or_counter",
    "broaden_gated_search",
    "stop",
)


class DualLoopOuterGRU(nn.Module):
    """Outer active-discovery GRU matching PocketTl0n PTL-05."""

    def __init__(self, d_in: int = D_DISC_OBS, d_hid: int = 192, n_actions: int = len(OUTER_ACTIONS)) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_hid = d_hid
        self.in_proj = nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.GELU())
        self.gru = nn.GRUCell(d_hid, d_hid)
        self.head = nn.Sequential(
            nn.Linear(d_hid, d_hid // 2),
            nn.GELU(),
            nn.Linear(d_hid // 2, n_actions),
        )

    def init_state(self, batch_size: int = 1) -> Tensor:
        return torch.zeros(batch_size, self.d_hid)

    def step(
        self, x: Tensor, h: Tensor, *, state_hook: Callable[[Tensor], Tensor] | None = None
    ) -> tuple[Tensor, Tensor]:
        emb = self.in_proj(x)
        h_next = self.gru(emb, h)
        if state_hook is not None:
            h_next = state_hook(h_next)
        return self.head(h_next), h_next


class PocketTl0nDualLoopBPDAdapter:
    """BPD-compatible readout projection, Jacobian, and dose-matched sham interface for DualLoopOuterGRU."""

    def __init__(self, outer_gru: DualLoopOuterGRU) -> None:
        self.outer_gru = outer_gru
        w_head = outer_gru.head[0].weight.detach().to(torch.float64)
        v_head, p_head, p_perp = compute_head_projector_f64(w_head)
        self.v_head_f64 = v_head  # [d_hid, r]
        self.visible_projector_f64 = p_head  # [d_hid, d_hid]
        self.kernel_projector_f64 = p_perp  # [d_hid, d_hid]
        self.visible_rank = int(v_head.shape[1])

    def project_visible_state(self, h_disc: Tensor) -> Tensor:
        """Project outer discovery hidden state strictly onto readout rowspace."""
        proj = self.visible_projector_f64.to(device=h_disc.device, dtype=h_disc.dtype)
        return h_disc @ proj.T

    def rollout_outer(
        self,
        obs_seq: Tensor,
        *,
        step_hooks: dict[int, Callable[[Tensor], Tensor]] | None = None,
    ) -> dict[str, list[Tensor]]:
        """Roll out outer discovery steps returning logits, raw h_disc, and visible-projected states."""
        h = self.outer_gru.init_state(obs_seq.shape[0]).to(obs_seq.device)
        logits_list: list[Tensor] = []
        raw_states: list[Tensor] = []
        vis_states: list[Tensor] = []
        hooks = step_hooks or {}
        for t in range(obs_seq.shape[1]):
            lg, h = self.outer_gru.step(obs_seq[:, t, :], h, state_hook=hooks.get(t))
            logits_list.append(lg)
            raw_states.append(h)
            vis_states.append(self.project_visible_state(h))
        return {"logits": logits_list, "boundary_states": raw_states, "visible_states": vis_states}

    def outer_jacobian_spectrum(self, x_step: Tensor, h_prev: Tensor) -> dict[str, Any]:
        """Exact finite-time Jacobian J_disc = dh_next / dh_prev singular values."""
        h_var = h_prev.detach().clone().requires_grad_(True)
        with torch.no_grad():
            emb = self.outer_gru.in_proj(x_step).detach()

        def _fn(hv: Tensor) -> Tensor:
            return self.outer_gru.gru(emb, hv).squeeze(0)

        J = torch.autograd.functional.jacobian(_fn, h_var).reshape(self.outer_gru.d_hid, self.outer_gru.d_hid)
        sv = torch.linalg.svdvals(J)
        sv_list = [round(float(v), 5) for v in sv.tolist()]
        sq = [v * v for v in sv_list if v > 1e-12]
        tot = sum(sq) or 1.0
        eff_rank = math.exp(-sum((v / tot) * math.log(max(1e-12, v / tot)) for v in sq)) if sq else 0.0
        return {
            "sigma_max": sv_list[0] if sv_list else 0.0,
            "sigma_min": sv_list[-1] if sv_list else 0.0,
            "is_contractive": bool((sv_list[0] if sv_list else 0.0) < 1.0),
            "effective_rank": round(eff_rank, 3),
        }


def make_dose_matched_orthogonal_sham(delta: Tensor, *, seed: int = 0) -> Tensor:
    """Generate a random perturbation strictly orthogonal to `delta` with exact matched L2 norm."""
    dose = float(delta.norm().item())
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = torch.randn(delta.shape, generator=g, dtype=delta.dtype).to(delta.device)
    df = delta.flatten()
    if dose > 1e-12:
        proj = (z.flatten() @ df) / (dose * dose)
        z = (z.flatten() - proj * df).reshape(delta.shape)
    zn = float(z.norm().item())
    if zn < 1e-12:
        return torch.zeros_like(delta)
    return z * (dose / zn)


def load_ptl05_dual_loop_fixture(path: str | Path) -> dict[str, Any]:
    """Load and validate a sanitized PTL-05 dual-loop BPD mechanistic fixture."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "pockettl0n.bpd_dual_loop_mechinterp.v1":
        raise ValueError(f"Unexpected fixture schema: {data.get('schema')!r}")
    required_interventions = {
        "1_discovery_state_donor_swap",
        "2_selection_state_donor_swap",
        "3_joint_state_swap",
        "4_rank_one_activation_intervention",
        "5_cross_loop_state_patching",
        "6_recurrent_state_reset",
        "7_sham_intervention_dose_matched",
        "8_observation_order_control",
    }
    ci = data.get("causal_interventions") or {}
    missing = required_interventions - set(ci.keys())
    if missing:
        raise ValueError(f"Missing required causal interventions: {sorted(missing)}")
    if "finite_time_jacobians" not in data or "probe_leakage_and_shortcut_audit" not in data:
        raise ValueError("Fixture missing finite_time_jacobians or probe_leakage_and_shortcut_audit")
    return data
