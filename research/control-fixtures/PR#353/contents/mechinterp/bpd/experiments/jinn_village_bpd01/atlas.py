"""Stage B: Loop-by-component recurrent weightprint atlas and Dual-LDT-06 extra-recurrence diagnosis.

Audits:
  1. Static additive JinnHeads (4 characters) -> confirms zero recurrence
  2. Frozen Dual-LDT-06 ValueStudent GRU checkpoints (k1 & k4 across seeds 17, 23, 41)
  3. Optional local TRM router checkpoints (router_trm_k1.pt / k4.pt) & HB02 NativeLoopedJinnLDT
     with matrix-free JVP/VJP spectral sketches
  4. Exact 32x32 state-transition Jacobians, spectral radius rho(J_t), directional amplification
     along readout / preference / evidence directions, singular spectra, effective rank,
     cross-pass principal angles, BPD component energies, ranking margins, and MAE trajectories
     across passes t = 1..8!
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from mechinterp.bpd.experiments.jinn_village_bpd01.bridge import (
    CHARACTERS,
    DENOMINATOR,
    FRESH_NAMESPACE,
    PERSONAS,
    PROGRAMS,
    SCALE,
    BPDRecurrentValueWrapper,
    effective_rank,
    evaluate,
    fresh_world,
    fresh_world_ids,
    input_features,
    jvp_vjp_spectral_sketch,
    principal_angles_deg,
)


def audit_static_jinn_heads(fixtures_dir: Path | None) -> list[dict[str, Any]]:
    """Audit the 4 real static additive character JinnHeads from HybridTRMLDT fixtures."""
    audits: list[dict[str, Any]] = []
    if fixtures_dir is None or not fixtures_dir.exists():
        return audits
    for ch in CHARACTERS:
        p = fixtures_dir / f"dual_jinn_{ch}_k0.json"
        if not p.exists():
            continue
        raw = p.read_bytes()
        rec = json.loads(raw.decode("utf-8"))
        w = torch.tensor(rec["weights"], dtype=torch.float64)
        svals = torch.linalg.svdvals(w)
        audits.append(
            {
                "name": f"static_jinn_head_{ch}",
                "module_type": "JinnHead",
                "is_recurrent": False,
                "recurrence_mechanism": "none_static_additive_linear",
                "hidden_dim": 0,
                "input_dim": len(rec["feature_names"]),
                "output_dim": len(rec["classes"]),
                "parameter_count": int(w.numel() + len(rec["bias"])),
                "trained_passes": 0,
                "weight_sha256": sha256(raw).hexdigest(),
                "weight_tied_across_loops": False,
                "weight_singular_values": [round(float(x), 6) for x in svals.tolist()],
                "weight_effective_rank": round(effective_rank(svals.float()), 4),
                "notes": "Static additive 3-lane linear head (W x + b); no hidden state or recurrent transition.",
            }
        )
    return audits


def audit_local_trm_routers(gym_dir: Path | None) -> list[dict[str, Any]]:
    """Audit local frozen JINN-GYM-02 TRM router checkpoints (router_trm_k1.pt / k4.pt) if present."""
    audits: list[dict[str, Any]] = []
    if gym_dir is None or not gym_dir.exists():
        return audits
    for fname in ("router_trm_k1.pt", "router_trm_k4.pt"):
        p = gym_dir / fname
        if not p.exists():
            continue
        sd = torch.load(p, map_location="cpu", weights_only=False)
        tensors = [t for t in sd["state"] if isinstance(t, Tensor)]
        p_count = sum(int(t.numel()) for t in tensors)
        steps = int(sd.get("steps", 1))
        # Hidden dim is row count of first weight matrix
        hdim = int(tensors[0].shape[0]) if tensors else 0
        # Compute JVP/VJP sketch of the recurrent update MLP on a zero-mean state if shapes match
        # router_trm state layout: [W_in (64,49), b_in (64), W_rec (64,128), b_rec (64), W_gate/out ...]
        sketch_info: dict[str, Any] = {}
        if len(tensors) >= 4 and tensors[2].shape == (hdim, 2 * hdim):
            w_rec, b_rec = tensors[2].float(), tensors[3].float()
            z0 = torch.zeros(hdim)
            h0 = torch.zeros(hdim)

            def _step(h_in: Tensor) -> Tensor:
                return torch.tanh(torch.cat([z0, h_in], dim=-1) @ w_rec.T + b_rec)

            sketch_info = jvp_vjp_spectral_sketch(_step, h0, num_vectors=12, power_iters=12, seed=0)
        audits.append(
            {
                "name": p.stem,
                "module_type": "JinnGym02.RouterTRM",
                "is_recurrent": steps > 1,
                "recurrence_mechanism": "shared_mlp_recurrent_cell" if steps > 1 else "single_pass_mlp_cell",
                "hidden_dim": hdim,
                "input_dim": int(tensors[0].shape[1]) if tensors else 0,
                "output_dim": int(tensors[-1].shape[0]) if tensors else 0,
                "parameter_count": p_count,
                "trained_passes": steps,
                "weight_sha256": sha256(p.read_bytes()).hexdigest(),
                "weight_tied_across_loops": steps > 1,
                "jvp_vjp_sketch": sketch_info,
                "notes": "Frozen local JINN-GYM-02 TRM router checkpoint audited via JVP/VJP spectral sketch.",
            }
        )
    return audits


def audit_hb02_looped_transformer(ckpt_path: Path | None) -> list[dict[str, Any]]:
    """Audit local frozen HB02 NativeLoopedJinnLDT (d=256, T=8) via JVP/VJP spectral sketch if present."""
    if ckpt_path is None or not ckpt_path.exists():
        return []
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = sd.get("model_state_dict", sd.get("state_dict", sd))
    if not isinstance(state, Mapping):
        return []
    tensors = [v for v in state.values() if isinstance(v, Tensor)]
    p_count = sum(int(t.numel()) for t in tensors)
    # Build a matrix-free JVP/VJP sketch of the shared weight-tied recurrent MLP transition block (d=256)
    w_in = state.get("block.mlp.w_in.weight") or state.get("core.ffn.0.weight")
    w_out = state.get("block.mlp.w_out.weight") or state.get("core.ffn.2.weight")
    hdim = int(w_in.shape[1]) if isinstance(w_in, Tensor) else 256
    sketch: dict[str, Any] = {}
    if isinstance(w_in, Tensor) and isinstance(w_out, Tensor):
        wi_f, wo_f = w_in.float(), w_out.float()
        h0 = torch.zeros(hdim, dtype=torch.float32)

        def _mlp_step(h_in: Tensor) -> Tensor:
            return h_in + torch.nn.functional.gelu(h_in @ wi_f.T) @ wo_f.T

        sketch = jvp_vjp_spectral_sketch(_mlp_step, h0, num_vectors=8, power_iters=10, seed=0)
    return [
        {
            "name": ckpt_path.stem,
            "module_type": "HB02.NativeLoopedJinnLDT",
            "is_recurrent": True,
            "recurrence_mechanism": "weight_tied_looped_transformer",
            "hidden_dim": hdim,
            "input_dim": hdim,
            "output_dim": 2,
            "parameter_count": p_count,
            "trained_passes": 8,
            "weight_sha256": sha256(ckpt_path.read_bytes()).hexdigest(),
            "weight_tied_across_loops": True,
            "jvp_vjp_sketch": sketch,
            "notes": "Frozen local d=256 weight-tied looped transformer audited via matrix-free JVP/VJP spectral sketch.",
        }
    ]


def build_weightprint_atlas(
    models: Mapping[str, BPDRecurrentValueWrapper],
    *,
    world_ids: Sequence[str] | None = None,
    max_passes: int = 8,
    jacobian_sample_plans: int = 32,
    static_fixtures_dir: Path | None = None,
    trm_router_dir: Path | None = None,
    hb02_ckpt_path: Path | None = None,
    tapes_dir: Path | None = None,
) -> dict[str, Any]:
    """Build Stage B loop-by-component weightprint atlas and Dual-LDT-06 extra-recurrence diagnosis."""
    wids = tuple(world_ids) if world_ids is not None else fresh_world_ids("dev", 16)
    worlds = [fresh_world(wid) for wid in wids]

    # Precompute exact feasible ground-truth numerators per world & character
    feasible_masks: list[list[bool]] = []
    gt_by_char: dict[str, list[list[float]]] = {c: [] for c in CHARACTERS}
    for w in worlds:
        evals = [evaluate(w, p) for p in PROGRAMS]
        feasible_masks.append([ev.feasible for ev in evals])
        for ch in CHARACTERS:
            th = PERSONAS[ch]
            gt_by_char[ch].append([ev.numerator(th) / DENOMINATOR if ev.feasible else float("nan") for ev in evals])

    arch_audits: list[dict[str, Any]] = []
    arch_audits.extend(audit_static_jinn_heads(static_fixtures_dir))
    arch_audits.extend(audit_local_trm_routers(trm_router_dir))
    arch_audits.extend(audit_hb02_looped_transformer(hb02_ckpt_path))

    model_reports: dict[str, Any] = {}
    depth_diag_agg: dict[str, dict[int, list[dict[str, float]]]] = {
        "k1": {t: [] for t in range(1, max_passes + 1)},
        "k4": {t: [] for t in range(1, max_passes + 1)},
    }

    for mname, wrapper in sorted(models.items()):
        fam = "k4" if wrapper.model.passes == 4 else "k1"
        arch_audits.append(
            {
                "name": mname,
                "module_type": "DualLDT06.ValueStudent",
                "is_recurrent": True,
                "recurrence_mechanism": "shared_gru_cell",
                "hidden_dim": wrapper.hidden_dim,
                "input_dim": int(wrapper.model.encoder.in_features),
                "output_dim": int(wrapper.model.readout.out_features),
                "parameter_count": sum(int(p.numel()) for p in wrapper.model.parameters()),
                "trained_passes": int(wrapper.model.passes),
                "weight_sha256": wrapper.weight_sha256,
                "weight_tied_across_loops": True,
                "notes": f"Frozen Dual-LDT-06 {wrapper.model.passes}-pass GRU value student wrapped with TiedComponentLinear.",
            }
        )

        # Verify exact hook parity & Jacobian parity on a representative sample
        sample_x = torch.tensor(
            [input_features(worlds[0], PERSONAS["trickster"], p) for p in PROGRAMS[:16]],
            dtype=torch.float32,
        )
        with torch.no_grad():
            ref_y = wrapper.model(sample_x, passes=wrapper.model.passes)
        tr_chk = wrapper.trace(sample_x, passes=wrapper.model.passes, compute_jacobians=True)
        hook_parity_err = float((tr_chk.final_scores_scaled - ref_y).abs().max().item())

        # Autograd Jacobian parity check on pass 1 (or pass 2 if passes >= 2)
        chk_pass = min(2, wrapper.model.passes)
        z0 = tr_chk.encoded_z[0]
        h_prev = torch.zeros_like(z0) if chk_pass == 1 else tr_chk.states[0, chk_pass - 2]

        def _step_chk(h_in: Tensor) -> Tensor:
            return wrapper.model.recurrent(z0.unsqueeze(0), h_in.unsqueeze(0)).squeeze(0)

        auto_j = torch.autograd.functional.jacobian(_step_chk, h_prev)
        assert tr_chk.jacobians is not None
        jac_parity_err = float((auto_j - tr_chk.jacobians[0, chk_pass - 1]).abs().max().item())
        jvp_sketch = jvp_vjp_spectral_sketch(_step_chk, h_prev, num_vectors=12, power_iters=12, seed=0)

        w_out = wrapper.model.readout.weight.detach().squeeze(0).float()  # [32]
        w_out_hat = w_out / (w_out.norm() + 1e-12)

        char_reports: dict[str, Any] = {}
        for ch in CHARACTERS:
            th = PERSONAS[ch]
            # Collect states & metrics across all worlds
            all_states_by_t: list[list[Tensor]] = [[] for _ in range(max_passes)]
            all_ih_c_by_t: list[list[Tensor]] = [[] for _ in range(max_passes)]
            all_hh_c_by_t: list[list[Tensor]] = [[] for _ in range(max_passes)]
            per_t_stats: list[dict[str, list[float]]] = [
                {
                    "radius": [],
                    "update": [],
                    "u_gate": [],
                    "r_gate": [],
                    "jac_smax": [],
                    "jac_rho": [],
                    "jac_erank": [],
                    "readout_amp": [],
                    "margin": [],
                    "mae": [],
                    "bias_signed": [],
                    "readout_proj_drift_vs_t4": [],
                    "nullspace_drift_vs_t4": [],
                }
                for _ in range(max_passes)
            ]

            for wi, w in enumerate(worlds):
                x = torch.tensor([input_features(w, th, p) for p in PROGRAMS], dtype=torch.float32)
                tr = wrapper.trace(x, passes=max_passes, compute_jacobians=False)
                # Compute exact 32x32 Jacobians on strided subset of feasible + representative plans
                feas_idx = [i for i, f in enumerate(feasible_masks[wi]) if f]
                stride = max(1, len(feas_idx) // max(1, jacobian_sample_plans))
                sub_idx = feas_idx[::stride][:jacobian_sample_plans]
                tr_j = wrapper.trace(x[sub_idx], passes=max_passes, compute_jacobians=True)
                assert tr_j.jacobians is not None

                gt_feas = torch.tensor([gt_by_char[ch][wi][i] for i in feas_idx], dtype=torch.float32)
                h4_ref = tr.states[:, min(3, max_passes - 1), :]  # pass 4 reference

                # Optionally persist local activation tape for first world only (compact local cache)
                if tapes_dir is not None and wi == 0 and mname == "k4_seed17":
                    tapes_dir.mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {
                            "model": mname,
                            "character": ch,
                            "world_id": w.id,
                            "states": tr.states.cpu(),
                            "updates": tr.updates.cpu(),
                            "pass_scores_unscaled": tr.pass_scores_unscaled.cpu(),
                            "ih_bpd_coeffs": tr.ih_bpd_coeffs.cpu(),
                            "hh_bpd_coeffs": tr.hh_bpd_coeffs.cpu(),
                        },
                        tapes_dir / f"tape_{mname}_{ch}_{w.id}.pt",
                    )

                for t_idx in range(max_passes):
                    h_t = tr.states[:, t_idx, :]
                    dh_t = tr.updates[:, t_idx, :]
                    all_states_by_t[t_idx].append(h_t[sub_idx])
                    all_ih_c_by_t[t_idx].append(tr.ih_bpd_coeffs[sub_idx, t_idx, :])
                    all_hh_c_by_t[t_idx].append(tr.hh_bpd_coeffs[sub_idx, t_idx, :])

                    st = per_t_stats[t_idx]
                    st["radius"].append(float(h_t.norm(dim=-1).mean().item()))
                    st["update"].append(float(dh_t.norm(dim=-1).mean().item()))
                    st["u_gate"].append(float(tr.update_gates[:, t_idx, :].mean().item()))
                    st["r_gate"].append(float(tr.reset_gates[:, t_idx, :].mean().item()))

                    # Feasible MAE & signed bias + top1-top2 margin
                    preds_feas = tr.pass_scores_unscaled[feas_idx, t_idx]
                    err = preds_feas - gt_feas
                    st["mae"].append(float(err.abs().mean().item()))
                    st["bias_signed"].append(float(err.mean().item()))
                    if preds_feas.numel() >= 2:
                        top2 = torch.topk(preds_feas, k=2).values
                        st["margin"].append(float((top2[0] - top2[1]).item()))
                    else:
                        st["margin"].append(0.0)

                    # Decompose drift relative to pass 4 along readout rowspace vs nullspace
                    dh4 = h_t[feas_idx] - h4_ref[feas_idx]
                    proj_mag = (dh4 @ w_out_hat).abs()
                    null_vec = dh4 - (dh4 @ w_out_hat).unsqueeze(-1) * w_out_hat.unsqueeze(0)
                    st["readout_proj_drift_vs_t4"].append(float(proj_mag.mean().item()))
                    st["nullspace_drift_vs_t4"].append(float(null_vec.norm(dim=-1).mean().item()))

                    # Exact 32x32 Jacobian metrics on sampled feasible states
                    jac_t = tr_j.jacobians[:, t_idx, :, :].double()  # [S, 32, 32]
                    svals_j = torch.linalg.svdvals(jac_t)            # [S, 32]
                    eigs_j = torch.linalg.eigvals(jac_t).abs()       # [S, 32]
                    # Directional amplification of readout direction under J_t^T (backward sensitivity) and J_t (forward)
                    jw = torch.matmul(jac_t.float(), w_out_hat)      # [S, 32]
                    st["jac_smax"].append(float(svals_j[:, 0].mean().item()))
                    st["jac_rho"].append(float(eigs_j.max(dim=-1).values.mean().item()))
                    st["jac_erank"].append(
                        float(sum(effective_rank(svals_j[k].float()) for k in range(svals_j.shape[0])) / svals_j.shape[0])
                    )
                    st["readout_amp"].append(float(jw.norm(dim=-1).mean().item()))

            # Compute cross-pass singular spectra, effective rank, principal angles, and top BPD component energies
            pass_rows: list[dict[str, Any]] = []
            prev_basis: Tensor | None = None
            basis_t4: Tensor | None = None
            hh_total_energy = torch.zeros(wrapper.bpd_rank, dtype=torch.float64)
            ih_total_energy = torch.zeros(wrapper.bpd_rank, dtype=torch.float64)

            # First pass to get basis_t4
            H4_cat = torch.cat(all_states_by_t[min(3, max_passes - 1)], dim=0).double()
            H4_cat = H4_cat - H4_cat.mean(dim=0, keepdim=True)
            _, _, vh4 = torch.linalg.svd(H4_cat, full_matrices=False)
            basis_t4 = vh4[:4].T

            for t_idx in range(max_passes):
                H_cat = torch.cat(all_states_by_t[t_idx], dim=0).double()
                H_c = H_cat - H_cat.mean(dim=0, keepdim=True)
                _, s_h, vh_h = torch.linalg.svd(H_c, full_matrices=False)
                b_cur = vh_h[:4].T
                ang_prev = principal_angles_deg(prev_basis, b_cur)[0] if prev_basis is not None else 0.0
                ang_t4 = principal_angles_deg(basis_t4, b_cur)[0]
                prev_basis = b_cur

                hh_c = torch.cat(all_hh_c_by_t[t_idx], dim=0).double()
                ih_c = torch.cat(all_ih_c_by_t[t_idx], dim=0).double()
                hh_e = hh_c.pow(2).mean(dim=0)
                ih_e = ih_c.pow(2).mean(dim=0)
                hh_total_energy += hh_e
                ih_total_energy += ih_e

                st = per_t_stats[t_idx]
                row = {
                    "pass_index": t_idx + 1,
                    "state_radius_mean": round(sum(st["radius"]) / len(st["radius"]), 5),
                    "update_norm_mean": round(sum(st["update"]) / len(st["update"]), 5),
                    "update_gate_mean": round(sum(st["u_gate"]) / len(st["u_gate"]), 5),
                    "reset_gate_mean": round(sum(st["r_gate"]) / len(st["r_gate"]), 5),
                    "jacobian_sigma_max": round(sum(st["jac_smax"]) / len(st["jac_smax"]), 5),
                    "jacobian_spectral_radius": round(sum(st["jac_rho"]) / len(st["jac_rho"]), 5),
                    "jacobian_effective_rank": round(sum(st["jac_erank"]) / len(st["jac_erank"]), 4),
                    "readout_amplification": round(sum(st["readout_amp"]) / len(st["readout_amp"]), 5),
                    "state_effective_rank": round(effective_rank(s_h.float()), 4),
                    "state_top8_singulars": [round(float(v), 4) for v in s_h[:8].tolist()],
                    "subspace_angle_to_prev_deg": round(float(ang_prev), 4),
                    "subspace_angle_to_t4_deg": round(float(ang_t4), 4),
                    "ranking_margin_mean": round(sum(st["margin"]) / len(st["margin"]), 5),
                    "feasible_mae": round(sum(st["mae"]) / len(st["mae"]), 5),
                    "feasible_bias_signed": round(sum(st["bias_signed"]) / len(st["bias_signed"]), 5),
                    "readout_proj_drift_vs_t4": round(
                        sum(st["readout_proj_drift_vs_t4"]) / len(st["readout_proj_drift_vs_t4"]), 5
                    ),
                    "nullspace_drift_vs_t4": round(
                        sum(st["nullspace_drift_vs_t4"]) / len(st["nullspace_drift_vs_t4"]), 5
                    ),
                    "hh_component_energy_top8": [round(float(v), 5) for v in hh_e[:8].tolist()],
                    "ih_component_energy_top8": [round(float(v), 5) for v in ih_e[:8].tolist()],
                }
                pass_rows.append(row)
                depth_diag_agg[fam][t_idx + 1].append(
                    {
                        "mae": row["feasible_mae"],
                        "bias": row["feasible_bias_signed"],
                        "radius": row["state_radius_mean"],
                        "update": row["update_norm_mean"],
                        "u_gate": row["update_gate_mean"],
                        "rho": row["jacobian_spectral_radius"],
                        "smax": row["jacobian_sigma_max"],
                        "readout_drift": row["readout_proj_drift_vs_t4"],
                        "null_drift": row["nullspace_drift_vs_t4"],
                    }
                )

            top_hh_idx = torch.topk(hh_total_energy, k=min(8, wrapper.bpd_rank)).indices.tolist()
            top_ih_idx = torch.topk(ih_total_energy, k=min(8, wrapper.bpd_rank)).indices.tolist()
            char_reports[ch] = {
                "passes": pass_rows,
                "top_hh_components": [
                    {"component": int(i), "mean_energy": round(float(hh_total_energy[i] / max_passes), 5)}
                    for i in top_hh_idx
                ],
                "top_ih_components": [
                    {"component": int(i), "mean_energy": round(float(ih_total_energy[i] / max_passes), 5)}
                    for i in top_ih_idx
                ],
            }

        model_reports[mname] = {
            "trained_passes": int(wrapper.model.passes),
            "weight_sha256": wrapper.weight_sha256,
            "param_data_ptrs": wrapper.param_ptrs,
            "hook_parity_max_err": hook_parity_err,
            "jacobian_autograd_max_err": jac_parity_err,
            "jvp_vjp_sketch_pass_check": jvp_sketch,
            "bpd_ih_recon_rel_err": wrapper.ih_recon_rel_err,
            "bpd_hh_recon_rel_err": wrapper.hh_recon_rel_err,
            "bpd_enc_recon_rel_err": wrapper.enc_recon_rel_err,
            "characters": char_reports,
        }

    # Summarize Dual-LDT-06 extra-recurrence degradation across passes 1..8
    by_depth: dict[str, list[dict[str, Any]]] = {}
    for fam in ("k1", "k4"):
        rows_fam = []
        for t in range(1, max_passes + 1):
            entries = depth_diag_agg[fam][t]
            if not entries:
                continue
            rows_fam.append(
                {
                    "pass": t,
                    "mae_mean": round(sum(e["mae"] for e in entries) / len(entries), 5),
                    "signed_bias_mean": round(sum(e["bias"] for e in entries) / len(entries), 5),
                    "state_radius_mean": round(sum(e["radius"] for e in entries) / len(entries), 5),
                    "update_norm_mean": round(sum(e["update"] for e in entries) / len(entries), 5),
                    "update_gate_mean": round(sum(e["u_gate"] for e in entries) / len(entries), 5),
                    "jacobian_rho_mean": round(sum(e["rho"] for e in entries) / len(entries), 5),
                    "jacobian_smax_mean": round(sum(e["smax"] for e in entries) / len(entries), 5),
                    "readout_drift_vs_t4": round(sum(e["readout_drift"] for e in entries) / len(entries), 5),
                    "nullspace_drift_vs_t4": round(sum(e["null_drift"] for e in entries) / len(entries), 5),
                }
            )
        by_depth[fam] = rows_fam

    k4_rows = {r["pass"]: r for r in by_depth.get("k4", [])}
    diag_summary = "no_k4_models"
    if 4 in k4_rows and max_passes in k4_rows:
        mae4, mae8 = k4_rows[4]["mae_mean"], k4_rows[max_passes]["mae_mean"]
        rho4, rho8 = k4_rows[4]["jacobian_rho_mean"], k4_rows[max_passes]["jacobian_rho_mean"]
        dr8 = k4_rows[max_passes]["readout_drift_vs_t4"]
        dn8 = k4_rows[max_passes]["nullspace_drift_vs_t4"]
        diag_summary = (
            f"k4 trained at T=4 achieves MAE={mae4:.3f} (rho={rho4:.3f}); unguided extrapolation to "
            f"T={max_passes} degrades MAE to {mae8:.3f} (+{mae8 - mae4:.3f}, rho={rho8:.3f}) driven by "
            f"unbounded post-horizon readout-aligned drift={dr8:.4f} and nullspace drift={dn8:.4f} "
            f"(no fixed-point contraction loss was applied beyond pass 4)."
        )

    return {
        "schema_version": "jinn_village_weightprint_atlas_v1",
        "experiment_id": "jinn_village_bpd01",
        "fresh_namespace": FRESH_NAMESPACE,
        "worlds_evaluated": list(wids),
        "max_passes": max_passes,
        "architecture_audits": arch_audits,
        "models": model_reports,
        "extra_recurrence_diagnosis": {
            "summary": diag_summary,
            "by_depth": by_depth,
        },
    }
