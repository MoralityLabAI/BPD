"""BPD adapter for PocketTl0n PTL-06 Causal Action-Control & Readout Dissection.

Provides reusable BPD mechanistic diagnostics over discrete action-control heads:
  - Exact per-action Jacobian norms ||d logit_a / d h||_2
  - Linearized Euclidean distance in hidden space to the nearest action decision boundary
  - Dose-response activation steering vs dose-matched orthogonal sham controls
  - Independent 3-factor decomposition (representation vs frozen-rep readout vs calibration)
  - Sanitized PTL-06 fixture validator (`ptl06_bpd_action_control_fixture.json`)

Preserves all sealed BPD cohorts (NC09/AMM11/AMM09R1/AMM-09) untouched.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from mechinterp.bpd.adapters.pockettl0n_dual_loop import make_dose_matched_orthogonal_sham


def action_head_boundary_geometry(
    head: nn.Module,
    h_vec: torch.Tensor,
    action_names: tuple[str, ...],
) -> dict[str, Any]:
    """Compute exact per-action Jacobian norms, top-1/top-2 margin, and distance to boundary."""
    n_actions = len(action_names)
    h_var = h_vec.detach().clone().requires_grad_(True)
    logits = head(h_var).squeeze(0)
    probs = torch.softmax(logits, dim=-1)
    entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item() / math.log(max(2, n_actions)))
    top_vals, top_idx = torch.topk(logits, k=2)
    top1_i = int(top_idx[0].item())
    top2_i = int(top_idx[1].item())
    margin = float((top_vals[0] - top_vals[1]).item())

    j_rows: list[torch.Tensor] = []
    for a_i in range(n_actions):
        grad_a = torch.autograd.grad(logits[a_i], h_var, retain_graph=(a_i < n_actions - 1))[0].squeeze(0)
        j_rows.append(grad_a.detach())
    jac = torch.stack(j_rows, dim=0)

    min_dist = float("inf")
    for j in range(n_actions):
        if j == top1_i:
            continue
        denom = max(1e-9, float((jac[top1_i] - jac[j]).norm().item()))
        dist_j = float((logits[top1_i] - logits[j]).item()) / denom
        if dist_j < min_dist:
            min_dist = dist_j

    return {
        "top1_action": action_names[top1_i],
        "runner_up_action": action_names[top2_i],
        "top1_minus_top2_margin": round(margin, 5),
        "normalized_action_entropy": round(entropy, 5),
        "min_dist_to_any_boundary_l2": round(min_dist, 5),
        "per_action_jacobian_l2": {action_names[i]: round(float(jac[i].norm().item()), 5) for i in range(n_actions)},
    }


def dose_response_steering_vs_sham(
    head: nn.Module,
    h_states: torch.Tensor,
    steer_direction: torch.Tensor,
    multipliers: tuple[float, ...] = (0.5, 1.0, 2.0, 4.0),
    *,
    seed: int = 20261211,
) -> dict[str, dict[str, float]]:
    """Evaluate action flip rates across L2 dose multipliers vs matched orthogonal shams."""
    base_dose = max(1e-6, float(steer_direction.norm().item()))
    unit_dir = (steer_direction / base_dose).reshape(1, -1)
    head.eval()
    with torch.no_grad():
        base_acts = head(h_states).argmax(dim=-1)
        out: dict[str, dict[str, float]] = {}
        for m_idx, mult in enumerate(multipliers):
            dose = mult * base_dose
            st_acts = head(h_states + dose * unit_dir).argmax(dim=-1)
            sham_flips = 0
            for i in range(h_states.shape[0]):
                sh = make_dose_matched_orthogonal_sham(unit_dir * dose, seed=seed + 100 * m_idx + i)
                a_sh = int(head(h_states[i : i + 1] + sh).argmax(dim=-1).item())
                if a_sh != int(base_acts[i].item()):
                    sham_flips += 1
            out[f"{mult}x"] = {
                "dose_l2": round(dose, 5),
                "steer_flip_rate": round(float((st_acts != base_acts).float().mean().item()), 4),
                "sham_flip_rate": round(sham_flips / max(1, h_states.shape[0]), 4),
            }
        return out


def load_ptl06_action_control_fixture(path: str | Path) -> dict[str, Any]:
    """Validate and load a sanitized PTL-06 BPD causal action-control fixture."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("schema") != "pockettl0n.bpd_causal_action_control.v1":
        raise ValueError(f"Unexpected schema: {data.get('schema')!r}")
    if data.get("mechanistic_verdict") not in ("ACTION_READOUT_BOTTLENECK", "REPRESENTATION_BOTTLENECK"):
        raise ValueError(f"Invalid mechanistic_verdict: {data.get('mechanistic_verdict')!r}")
    for key in (
        "boundary_and_head_geometry",
        "factor_a_representation_interventions",
        "factor_b_frozen_rep_alternative_heads",
        "factor_c_decision_calibration_only",
    ):
        if key not in data:
            raise ValueError(f"Missing required section: {key}")
    return data
