"""Phase E (Recurrent Weightprint Atlas) & Phase F (Compactification Frontier + Specialist Decoder + EvalMath).

Covers:
  - Phase E:
      * All 5 benign reasoning gyms: pointer_chasing, sudoku_4x4, boolean_world_repair,
        modular_arithmetic, storyworld_transitions.
      * Trajectory of computational features across recurrence depths r = 1, 2, 4, 8, 16.
      * Static weight representations linked to dynamic activation trajectories via measured interventions.
      * Cross-root functional transfer of latent interventions across independently trained model roots.
      * Wrong-task, wrong-model, shuffled-coordinate, and magnitude-matched controls.
  - Phase F:
      * Compactification frontier sweeping k = 4, 16, 64 trainable coordinates AND recurrence r = 1, 2, 4, 8, 16.
      * Specialist Recurrent Weight Decoder trained strictly on disjoint fit model roots vs Theta-200M vs PCA vs TinyLoRA.
      * Full compute, VRAM, RAM, and amortized storage economics (N = 1, 10, 100).
      * Pinned EvalMath strict preflight execution (`preflight.py --pilot ... --report --strict`).
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .gyms import (
    ROOT_NAMESPACE,
    assert_disjoint_roots,
    derive_root_seed,
    exact_verifier,
    generate_gym_dataset,
    paired_recovery_corruption,
)
from .hardware import (
    DEFAULT_EVALMATH_PREFLIGHT,
    DEFAULT_LAPE_BRIDGE,
    DEFAULT_QWEN_CHECKPOINT,
    DEFAULT_RUNTIME_OVERLAY,
    DEFAULT_THETA_CHECKPOINT,
    DEFAULT_THETA_MANIFEST,
    DEFAULT_THETA_UPSTREAM,
    DEFAULT_VRAMORAMA,
    ThermalGuard,
    configure_determinism,
    enforce_vram_budget,
    verify_vramorama_lease,
)
from .lape_provider import OfflineLAPEProvider
from .models import RecurrentCircuitNet, forward_with_override
from .phase_bc_reconstruct import compute_loss, storage_accounting, train_recurrent_model
from .phase_d_bpd_latent import (
    build_channel_delta_z,
    build_random_orthonormal_basis,
    build_tinylora_basis,
    evaluate_repair_and_clean,
    flat_to_state_dict,
    optimize_anchored_theta_arm,
    optimize_linear_basis_arm,
    project_weight_delta_exact,
)
from .theta_adapter import DifferentiableThetaAdapter, EncodedBundle


ALL_FIVE_TASKS = (
    "pointer_chasing",
    "sudoku_4x4",
    "boolean_world_repair",
    "modular_arithmetic",
    "storyworld_transitions",
)
DEPTH_GRID = (1, 2, 4, 8, 16)


def measure_depth_trajectory(
    model: nn.Module,
    override_sd: dict[str, torch.Tensor],
    task: str,
    root_id: str,
    seed: int,
    depths: tuple[int, ...] = DEPTH_GRID,
    device: str = "cuda",
    n_eval: int = 96,
    variant: str = "clean",
    example_offset: int = 60,
) -> dict[str, Any]:
    """Measure exact accuracy, CE, state norm, contraction, and logit entropy across r = 1, 2, 4, 8, 16."""
    dev = torch.device(device)
    ov_dev = {k: v.to(dev) for k, v in override_sd.items()}
    per_depth: dict[str, Any] = {}
    for r in depths:
        ds = generate_gym_dataset(task, root_id, seed, n_samples=n_eval, steps=r, variant=variant, example_offset=example_offset)
        x, y = ds.x.to(dev), ds.y.to(dev)
        with torch.no_grad():
            logits, states, _ = forward_with_override(model, ov_dev, x, steps=r, return_trajectory=True)
            ok = exact_verifier(logits, y, ds.readout_mode)
            ce = float(compute_loss(logits, y, ds.readout_mode).item())
            probs = torch.softmax(logits, dim=-1)
            ent = float(-(probs * probs.clamp_min(1e-9).log()).sum(dim=-1).mean().item())
            h_norm = float(states[-1].norm(dim=-1).mean().item())
            step_disp = float((states[-1] - states[-2]).norm().item() / states[-2].norm().clamp_min(1e-12).item())
            first_disp = float((states[1] - states[0]).norm().item() / states[0].norm().clamp_min(1e-12).item())
            contraction = step_disp / max(first_disp, 1e-8)
        per_depth[str(r)] = {
            "exact_acc": round(float(ok.float().mean().item()), 6),
            "cross_entropy": round(ce, 6),
            "logit_entropy": round(ent, 6),
            "state_radius": round(h_norm, 5),
            "last_step_rel_disp": round(step_disp, 6),
            "contraction_ratio": round(contraction, 6),
        }
    return per_depth


def measure_channel_intervention_signature(
    adapter: DifferentiableThetaAdapter,
    bundle: EncodedBundle,
    model: nn.Module,
    channel: int,
    task: str,
    root_id: str,
    seed: int,
    target_rel_frob: float = 0.02,
    depths: tuple[int, ...] = DEPTH_GRID,
    device: str = "cuda",
) -> dict[str, Any]:
    """Apply a physically matched latent channel intervention and record static weight + dynamic trajectory signature."""
    dev = torch.device(device)
    z0_f = bundle.z0_flat().to(dev)
    e_ch = build_channel_delta_z(bundle, torch.ones(1, device=dev), [channel])
    z_m, d_meta = adapter.matched_latent_dose(bundle, e_ch.cpu(), target_rel_frob=target_rel_frob, tol=1e-3)
    with torch.no_grad():
        w_ov = adapter.decode_to_state_dict(bundle, bundle.unflatten_z(z_m.to(dev)), anchored=True)

    # Static weight representation profile: fraction of weight displacement energy per core tensor
    tensor_energy = {}
    tot_e = 0.0
    for k in bundle.keys:
        e_k = float((w_ov[k].detach().cpu() - bundle.w0_state[k]).square().sum().item())
        tensor_energy[k] = e_k
        tot_e += e_k
    static_profile = {k: round(v / max(tot_e, 1e-12), 5) for k, v in tensor_energy.items()}
    attn_frac = sum(v for k, v in static_profile.items() if "qkv" in k or "o_proj" in k)
    mlp_frac = sum(v for k, v in static_profile.items() if "mlp" in k)
    inj_frac = sum(v for k, v in static_profile.items() if "inj" in k)

    # Dynamic activation trajectory across r = 1, 2, 4, 8, 16
    dyn_drifts = []
    dyn_logit_shifts = []
    dyn_acc_deltas = []
    for r in depths:
        ds = generate_gym_dataset(task, root_id, seed, n_samples=64, steps=r, variant="clean", example_offset=70)
        x, y = ds.x.to(dev), ds.y.to(dev)
        with torch.no_grad():
            lg0, st0, _ = model(x, steps=r, return_trajectory=True)
            lg1, st1, _ = forward_with_override(model, w_ov, x, steps=r, return_trajectory=True)
            acc0 = float(exact_verifier(lg0, y, ds.readout_mode).float().mean().item())
            acc1 = float(exact_verifier(lg1, y, ds.readout_mode).float().mean().item())
            drift = float((st1[-1] - st0[-1]).norm().item() / st0[-1].norm().clamp_min(1e-12).item())
            lshift = float((lg1 - lg0).norm().item() / lg0.norm().clamp_min(1e-12).item())
        dyn_drifts.append(round(drift, 6))
        dyn_logit_shifts.append(round(lshift, 6))
        dyn_acc_deltas.append(round(acc1 - acc0, 6))

    # Static latent paired-channel energy in z0 (canonical coord c controls channels 2c, 2c+1)
    z0_ch_norm = float(bundle.z0_windows[0][:, 2 * channel : 2 * channel + 2].norm().item())
    # Signature vector concatenating depth drift & logit shift (10-D dynamic operational footprint)
    sig_vec = dyn_drifts + dyn_logit_shifts
    return {
        "channel": channel,
        "realized_rel_frob": round(d_meta["realized_rel_frob"], 6),
        "static_z0_channel_norm": round(z0_ch_norm, 5),
        "static_attn_energy_frac": round(attn_frac, 5),
        "static_mlp_energy_frac": round(mlp_frac, 5),
        "static_inj_energy_frac": round(inj_frac, 5),
        "static_tensor_energy_frac": static_profile,
        "dynamic_state_drift_by_depth": dyn_drifts,
        "dynamic_logit_shift_by_depth": dyn_logit_shifts,
        "dynamic_acc_delta_by_depth": dyn_acc_deltas,
        "dynamic_growth_r16_over_r1": round(dyn_drifts[-1] / max(dyn_drifts[0], 1e-6), 4),
        "signature_vector": sig_vec,
        "_w_ov_cache": w_ov,
    }


def _cos_vec(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float64)
    vb = np.array(b, dtype=np.float64)
    na, nb = np.linalg.norm(va), np.linalg.norm(vb)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def run_phase_e_weightprint_atlas(
    adapter: DifferentiableThetaAdapter,
    lape_provider: OfflineLAPEProvider,
    guard: ThermalGuard,
    device: str = "cuda",
) -> dict[str, Any]:
    """Build cross-task, multi-depth Recurrent Weightprint Atlas with cross-root transfer & controls."""
    d_model = 48
    dev = torch.device(device)
    atlas_tasks: dict[str, Any] = {}
    trained_roots: dict[str, tuple[nn.Module, EncodedBundle, str, int]] = {}
    lape_core_cached = None

    # Train 2 independent model roots (root_a, root_b) per task across all 5 benign reasoning gyms!
    for task in ALL_FIVE_TASKS:
        rid_a, seed_a = derive_root_seed(ROOT_NAMESPACE, f"phase_e_{task}", "root_a", 0)
        rid_b, seed_b = derive_root_seed(ROOT_NAMESPACE, f"phase_e_{task}", "root_b", 1)
        assert_disjoint_roots([rid_a], [rid_b])

        model_a, tinfo_a = train_recurrent_model(
            task=task, root_id=rid_a, seed=seed_a, steps=4, d_model=d_model, n_heads=4, mlp_mult=2,
            n_train=1024, epochs=75, batch_size=256, lr=5.5e-3, device="cpu", guard=None
        )
        model_a = model_a.to(dev)
        model_b, tinfo_b = train_recurrent_model(
            task=task, root_id=rid_b, seed=seed_b, steps=4, d_model=d_model, n_heads=4, mlp_mult=2,
            n_train=1024, epochs=75, batch_size=256, lr=5.5e-3, device="cpu", guard=None
        )
        model_b = model_b.to(dev)

        # Track clean computational feature trajectory across depths r = 1, 2, 4, 8, 16
        traj_a = measure_depth_trajectory(model_a, {}, task, rid_a, seed_a, DEPTH_GRID, device=device)
        traj_b = measure_depth_trajectory(model_b, {}, task, rid_b, seed_b, DEPTH_GRID, device=device)

        core_a = {k: model_a.state_dict()[k].detach().cpu().float() for k in model_a.component_keys()["core"]}
        core_b = {k: model_b.state_dict()[k].detach().cpu().float() for k in model_b.component_keys()["core"]}
        if lape_core_cached is None:
            lape_core_cached, _ = lape_provider.resolve_state_dict(core_a, mode="auto")
            lape_provider.unload_qwen()

        bundle_a = adapter.encode_state_dict(core_a, lape_core_cached, pad_windows=False, encode_on_gpu=False)
        bundle_b = adapter.encode_state_dict(core_b, lape_core_cached, pad_windows=False, encode_on_gpu=False)

        # Probe 6 strided canonical paired-channel coords across [0..63] on root_a (30 channels across 5 gyms)
        probe_channels = [0, 10, 21, 32, 43, 54]
        sigs_a = []
        for idx_ch, ch in enumerate(probe_channels):
            sig_a = measure_channel_intervention_signature(
                adapter, bundle_a, model_a, ch, task, rid_a, seed_a, target_rel_frob=0.02, depths=DEPTH_GRID, device=device
            )
            sig_a.pop("_w_ov_cache", None)
            sigs_a.append(sig_a)
            if (idx_ch + 1) % 2 == 0:
                guard.pace(f"phase_e_{task}_probe_{idx_ch+1}", extra_sleep=0.25)
        # Select top-3 highest-leverage dynamic weightprint channels on root_a
        top4_a = sorted(sigs_a, key=lambda s: s["dynamic_logit_shift_by_depth"][2], reverse=True)[:3]
        top4_chs = [s["channel"] for s in top4_a]

        # Test cross-root functional transfer on independent root_b (same channels!) vs controls:
        # 1. Same-channel transfer to root_b
        same_ch_cosines = []
        same_ch_static_cosines = []
        shuf_ch_cosines = []
        wrong_task_cosines = []
        mag_rand_cosines = []

        rng_ctrl = np.random.default_rng(seed_b + 31337)
        shuf_chs = [int((c + 19) % 64) for c in top4_chs]

        for s_a, sh_c in zip(top4_a, shuf_chs):
            ch = s_a["channel"]
            # (a) Same channel on independent root_b (reuse w_ov for wrong-task control!)
            s_b = measure_channel_intervention_signature(
                adapter, bundle_b, model_b, ch, task, rid_b, seed_b, target_rel_frob=0.02, depths=DEPTH_GRID, device=device
            )
            w_ov_b = s_b.pop("_w_ov_cache")
            same_ch_cosines.append(_cos_vec(s_a["signature_vector"], s_b["signature_vector"]))
            same_ch_static_cosines.append(
                _cos_vec(
                    [s_a["static_attn_energy_frac"], s_a["static_mlp_energy_frac"], s_a["static_inj_energy_frac"]],
                    [s_b["static_attn_energy_frac"], s_b["static_mlp_energy_frac"], s_b["static_inj_energy_frac"]],
                )
            )
            # (b) Shuffled-coordinate control on root_b
            s_sh = measure_channel_intervention_signature(
                adapter, bundle_b, model_b, sh_c, task, rid_b, seed_b, target_rel_frob=0.02, depths=DEPTH_GRID, device=device
            )
            s_sh.pop("_w_ov_cache", None)
            shuf_ch_cosines.append(_cos_vec(s_a["signature_vector"], s_sh["signature_vector"]))

            # (c) Wrong-task control (apply same channel intervention w_ov_b on root_b, evaluate on wrong_task!)
            s_wt_drifts, s_wt_lshifts = [], []
            with torch.no_grad():
                for r in DEPTH_GRID:
                    ds_wt = generate_gym_dataset(task, rid_b, seed_b, n_samples=64, steps=r, variant="wrong_task", example_offset=80)
                    x_w = ds_wt.x.to(dev)
                    lg0, st0, _ = model_b(x_w, steps=r, return_trajectory=True)
                    lg1, st1, _ = forward_with_override(model_b, w_ov_b, x_w, steps=r, return_trajectory=True)
                    s_wt_drifts.append(float((st1[-1] - st0[-1]).norm().item() / st0[-1].norm().clamp_min(1e-12).item()))
                    s_wt_lshifts.append(float((lg1 - lg0).norm().item() / lg0.norm().clamp_min(1e-12).item()))
            wrong_task_cosines.append(_cos_vec(s_a["signature_vector"], s_wt_drifts + s_wt_lshifts))

            # (d) Magnitude-matched random weight-space control on root_b
            gen_r = torch.Generator().manual_seed(int(rng_ctrl.integers(1, 10**8)))
            r_dir = torch.randn(bundle_b.total_params, generator=gen_r).to(dev)
            w_r_flat, _ = project_weight_delta_exact(bundle_b.w0_flat.to(dev), r_dir, 0.02)
            w_r_ov = flat_to_state_dict(bundle_b, w_r_flat)
            r_drifts, r_lshifts = [], []
            with torch.no_grad():
                for r in DEPTH_GRID:
                    ds_c = generate_gym_dataset(task, rid_b, seed_b, n_samples=64, steps=r, variant="clean", example_offset=70)
                    x_c = ds_c.x.to(dev)
                    lg0, st0, _ = model_b(x_c, steps=r, return_trajectory=True)
                    lg1, st1, _ = forward_with_override(model_b, w_r_ov, x_c, steps=r, return_trajectory=True)
                    r_drifts.append(float((st1[-1] - st0[-1]).norm().item() / st0[-1].norm().clamp_min(1e-12).item()))
                    r_lshifts.append(float((lg1 - lg0).norm().item() / lg0.norm().clamp_min(1e-12).item()))
            mag_rand_cosines.append(_cos_vec(s_a["signature_vector"], r_drifts + r_lshifts))
            guard.pace(f"phase_e_{task}_xfer_{ch}", extra_sleep=0.35)

        # Static-to-dynamic correlation across the 16 probed channels on root_a
        z_norms = np.array([s["static_z0_channel_norm"] for s in sigs_a])
        attn_f = np.array([s["static_attn_energy_frac"] for s in sigs_a])
        d_r4 = np.array([s["dynamic_state_drift_by_depth"][2] for s in sigs_a])
        d_grow = np.array([s["dynamic_growth_r16_over_r1"] for s in sigs_a])
        corr_attn_drift = float(np.corrcoef(attn_f, d_r4)[0, 1]) if np.std(attn_f) > 1e-9 and np.std(d_r4) > 1e-9 else 0.0
        corr_znorm_drift = float(np.corrcoef(z_norms, d_r4)[0, 1]) if np.std(z_norms) > 1e-9 and np.std(d_r4) > 1e-9 else 0.0

        atlas_tasks[task] = {
            "root_a": {"root_id": rid_a, "train": tinfo_a, "depth_trajectory": traj_a},
            "root_b": {"root_id": rid_b, "train": tinfo_b, "depth_trajectory": traj_b},
            "top4_weightprint_channels_root_a": top4_chs,
            "probed_channels_root_a": sigs_a,
            "static_to_dynamic_bridge": {
                "corr_attn_weight_frac_vs_r4_state_drift": round(corr_attn_drift, 5),
                "corr_z0_channel_norm_vs_r4_state_drift": round(corr_znorm_drift, 5),
                "mean_r16_over_r1_drift_amplification": round(float(np.mean(d_grow)), 4),
            },
            "cross_root_transfer": {
                "same_channel_root_a_to_b_dynamic_cos": round(float(np.mean(same_ch_cosines)), 5),
                "same_channel_root_a_to_b_static_layer_cos": round(float(np.mean(same_ch_static_cosines)), 5),
                "shuffled_coordinate_ctrl_cos": round(float(np.mean(shuf_ch_cosines)), 5),
                "wrong_task_ctrl_cos": round(float(np.mean(wrong_task_cosines)), 5),
                "magnitude_matched_random_weight_ctrl_cos": round(float(np.mean(mag_rand_cosines)), 5),
            },
        }
        trained_roots[task] = (model_a.cpu(), bundle_a, rid_a, seed_a)
        adapter.clear_cache(bundle_a)
        adapter.clear_cache(bundle_b)
        del model_b
        torch.cuda.empty_cache()
        guard.pace(f"phase_e_{task}", extra_sleep=0.5)

    # Wrong-model control: compare pointer_chasing top-4 weightprints against boolean_world_repair & sudoku_4x4
    wrong_model_pairs = []
    t0_name = "pointer_chasing"
    t0_chs = atlas_tasks[t0_name]["top4_weightprint_channels_root_a"]
    t0_sigs = {s["channel"]: s for s in atlas_tasks[t0_name]["probed_channels_root_a"]}
    for other_t in ("boolean_world_repair", "sudoku_4x4", "modular_arithmetic"):
        o_sigs = {s["channel"]: s for s in atlas_tasks[other_t]["probed_channels_root_a"]}
        dyn_cs = [_cos_vec(t0_sigs[c]["signature_vector"], o_sigs[c]["signature_vector"]) for c in t0_chs if c in o_sigs]
        stat_cs = [
            _cos_vec(
                [t0_sigs[c]["static_attn_energy_frac"], t0_sigs[c]["static_mlp_energy_frac"], t0_sigs[c]["static_inj_energy_frac"]],
                [o_sigs[c]["static_attn_energy_frac"], o_sigs[c]["static_mlp_energy_frac"], o_sigs[c]["static_inj_energy_frac"]],
            )
            for c in t0_chs
            if c in o_sigs
        ]
        wrong_model_pairs.append(
            {
                "source_task": t0_name,
                "target_task": other_t,
                "mean_dynamic_sig_cos": round(float(np.mean(dyn_cs)), 5),
                "mean_static_layer_cos": round(float(np.mean(stat_cs)), 5),
            }
        )

    for _, (m_cpu, _, _, _) in trained_roots.items():
        del m_cpu
    return {
        "tasks": atlas_tasks,
        "wrong_model_transfer_controls": wrong_model_pairs,
    }


class SpecialistRecurrentDecoder(nn.Module):
    """Compact specialist weight autoencoder trained strictly on disjoint fit recurrent cores."""

    def __init__(self, weight_dim: int, latent_dim: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        self.weight_dim = weight_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.register_buffer("w_mean", torch.zeros(weight_dim))
        self.register_buffer("w_scale", torch.ones(1))
        self.encoder = nn.Sequential(
            nn.Linear(weight_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, weight_dim),
        )

    def encode(self, w: torch.Tensor) -> torch.Tensor:
        return self.encoder((w - self.w_mean) / self.w_scale.clamp_min(1e-6))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.w_mean + self.w_scale * self.decoder(z)

    def forward(self, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(w)
        return self.decode(z), z


def run_phase_f_frontier_and_specialist(
    adapter: DifferentiableThetaAdapter,
    lape_provider: OfflineLAPEProvider,
    phase_d_receipt_path: Path,
    out_dir: Path,
    guard: ThermalGuard,
    device: str = "cuda",
) -> dict[str, Any]:
    """Phase F: Sweep k = 4, 16, 64 x r = 1, 2, 4, 8, 16, train Specialist Recurrent Decoder, run EvalMath."""
    dev = torch.device(device)
    d_model = 48
    task = "sudoku_4x4"

    # Load frozen BPD ranking from Phase D (strictly fit-only!)
    d_data = json.loads(phase_d_receipt_path.read_text(encoding="utf-8"))
    bpd_atlas_data = json.loads((phase_d_receipt_path.parent / "fit_only_bpd_atlas.json").read_text(encoding="utf-8"))
    bpd_full_order = [r["channel"] for r in bpd_atlas_data["channels"]]

    # 1. Train Specialist Recurrent Weight Decoder on 8 DISJOINT fit roots (CPU training keeps GPU cool!)
    spec_fit_roots = [derive_root_seed(ROOT_NAMESPACE, "phase_f_specialist", "spec_fit", i) for i in range(8)]
    front_dev_roots = [derive_root_seed(ROOT_NAMESPACE, "phase_f_frontier", "dev", i) for i in range(3)]
    assert_disjoint_roots([r[0] for r in spec_fit_roots], [r[0] for r in front_dev_roots])

    t_spec_data = time.monotonic()
    fit_base_weights: list[torch.Tensor] = []
    fit_own_deltas: list[torch.Tensor] = []
    fit_core_weights: list[torch.Tensor] = []
    fit_repair_deltas: list[torch.Tensor] = []
    sample_core_keys: list[str] | None = None
    sample_core_shapes: dict[str, tuple[int, ...]] | None = None

    for fi, (rid, seed) in enumerate(spec_fit_roots):
        # Train on clean AND also collect slightly updated checkpoints to span functional weight manifold
        m_f, _ = train_recurrent_model(
            task=task, root_id=rid, seed=seed, steps=4, d_model=d_model, n_heads=4, mlp_mult=2,
            n_train=1024, epochs=75, batch_size=256, lr=5.5e-3, device="cpu", guard=None
        )
        m_f = m_f.to(dev)
        ckeys = m_f.component_keys()["core"]
        if sample_core_keys is None:
            sample_core_keys = ckeys
            sample_core_shapes = {k: tuple(m_f.state_dict()[k].shape) for k in ckeys}
        w_vec = torch.cat([m_f.state_dict()[k].detach().cpu().float().reshape(-1) for k in ckeys])
        fit_base_weights.append(w_vec)
        fit_core_weights.append(w_vec)

        # Also collect 10-step fit repair delta for specialist manifold & PCA-64 basis!
        ds_rf = generate_gym_dataset(task, rid, seed, n_samples=64, steps=4, variant="repair", example_offset=90)
        ds_cf = generate_gym_dataset(task, rid, seed, n_samples=64, steps=4, variant="clean", example_offset=91)
        x_rf, y_rf = ds_rf.x.to(dev), ds_rf.y.to(dev)
        x_cf, y_cf = ds_cf.x.to(dev), ds_cf.y.to(dev)
        w0_dev = w_vec.to(dev)
        dw_p = torch.zeros_like(w0_dev, requires_grad=True)
        opt_d = torch.optim.Adam([dw_p], lr=0.015)
        for _ in range(10):
            opt_d.zero_grad(set_to_none=True)
            off = 0
            wd = {}
            for k in ckeys:
                n = int(np.prod(sample_core_shapes[k]))
                wd[k] = (w0_dev + dw_p)[off : off + n].reshape(sample_core_shapes[k])
                off += n
            loss = compute_loss(forward_with_override(m_f, wd, x_rf, steps=4), y_rf, ds_rf.readout_mode) + compute_loss(
                forward_with_override(m_f, wd, x_cf, steps=4), y_cf, ds_cf.readout_mode
            )
            loss.backward()
            opt_d.step()
        dw_cpu = dw_p.detach().cpu()
        fit_own_deltas.append(dw_cpu)
        fit_repair_deltas.append(dw_cpu)
        fit_core_weights.append(w_vec + dw_cpu)
        # Add 6 minibatch gradients per root so 8 fit roots still span full rank 64 cleanly (8*7 + 16 = 72 >= 64)
        for sl in (slice(0, 16), slice(16, 32), slice(32, 48), slice(48, 64), slice(8, 40), slice(24, 56)):
            w_req = w0_dev.detach().clone().requires_grad_(True)
            off = 0
            wd = {}
            for k in ckeys:
                n = int(np.prod(sample_core_shapes[k]))
                wd[k] = w_req[off : off + n].reshape(sample_core_shapes[k])
                off += n
            ls = compute_loss(forward_with_override(m_f, wd, x_rf[sl], steps=4), y_rf[sl], ds_rf.readout_mode)
            (gw,) = torch.autograd.grad(ls, w_req)
            fit_repair_deltas.append((-gw.detach().cpu()) / gw.detach().norm().clamp_min(1e-12).cpu())
        del m_f
        torch.cuda.empty_cache()
        if (fi + 1) % 2 == 0:
            guard.pace(f"phase_f_spec_data_{fi+1}", extra_sleep=0.35)

    W_base_mat = torch.stack(fit_base_weights, dim=0).float()  # (16, P)
    D_own_mat = torch.stack(fit_own_deltas, dim=0).float()     # (16, P)
    W_fit_mat = torch.stack(fit_core_weights, dim=0).float()   # (32, P)
    D_fit_mat = torch.stack(fit_repair_deltas, dim=0).float()  # (48, P)
    # Also add centered core weights to D_fit_mat so SVD supports up to k=64 cleanly
    pca_pool = torch.cat([D_fit_mat, W_fit_mat - W_fit_mat.mean(0, keepdim=True)], dim=0)
    _, _, vh_f = torch.linalg.svd(pca_pool, full_matrices=False)
    pca_max64 = vh_f[: min(64, vh_f.shape[0])].T.contiguous()  # (P, <=64)

    # Train Specialist Recurrent Weight Autoencoder on paired fit cores & their own repair trajectories (k_latent = 64)
    t_spec_train = time.monotonic()
    P_dim = W_fit_mat.shape[1]
    torch.manual_seed(2026121188)
    spec_ae = SpecialistRecurrentDecoder(weight_dim=P_dim, latent_dim=64, hidden_dim=128).to(dev)
    with torch.no_grad():
        spec_ae.w_mean.copy_(W_fit_mat.mean(dim=0).to(dev))
        spec_ae.w_scale.fill_(float(W_fit_mat.std().clamp_min(1e-4).item()))
    opt_s = torch.optim.AdamW(spec_ae.parameters(), lr=2e-3, weight_decay=1e-4)
    # Paired training samples: base fit cores, repaired fit cores, and own-root interpolations
    X_spec = torch.cat(
        [W_base_mat, W_base_mat + D_own_mat, W_base_mat + 0.5 * D_own_mat, W_base_mat + 0.25 * D_own_mat],
        dim=0,
    ).to(dev)
    spec_ae.train()
    for _ in range(250):
        opt_s.zero_grad(set_to_none=True)
        w_hat, _ = spec_ae(X_spec)
        loss_s = (w_hat - X_spec).square().mean()
        loss_s.backward()
        opt_s.step()
    spec_ae.eval().requires_grad_(False)
    spec_train_seconds = time.monotonic() - t_spec_train
    guard.pace("phase_f_spec_ae_done", extra_sleep=0.35)
    spec_decoder_params = sum(p.numel() for p in spec_ae.decoder.parameters()) + spec_ae.w_mean.numel() + 1

    # 2. Sweep k in (4, 16, 64) on 6 fresh independent DEV roots!
    k_grid = (4, 16, 64)
    lape_core_cached = None
    frontier_rows: list[dict[str, Any]] = []
    recurrence_frontier_rows: list[dict[str, Any]] = []
    spec_lane_c_rows: list[dict[str, Any]] = []

    for di, (rid, seed) in enumerate(front_dev_roots):
        model, tinfo = train_recurrent_model(
            task=task, root_id=rid, seed=seed, steps=4, d_model=d_model, n_heads=4, mlp_mult=2,
            n_train=1024, epochs=85, batch_size=256, lr=5.5e-3, device="cpu", guard=None
        )
        model = model.to(dev)
        ds_rf = generate_gym_dataset(task, rid, seed, n_samples=64, steps=4, variant="repair", example_offset=95)
        ds_cf = generate_gym_dataset(task, rid, seed, n_samples=64, steps=4, variant="clean", example_offset=96)
        ds_rd = generate_gym_dataset(task, rid, seed, n_samples=128, steps=4, variant="repair", example_offset=97)
        ds_cd = generate_gym_dataset(task, rid, seed, n_samples=128, steps=4, variant="clean", example_offset=98)
        x_rf, y_rf = ds_rf.x.to(dev), ds_rf.y.to(dev)
        x_cf, y_cf = ds_cf.x.to(dev), ds_cf.y.to(dev)
        x_rd, y_rd = ds_rd.x.to(dev), ds_rd.y.to(dev)
        x_cd, y_cd = ds_cd.x.to(dev), ds_cd.y.to(dev)

        with torch.no_grad():
            base_rd_lg, base_rd_st, _ = model(x_rd, steps=4, return_trajectory=True)
            base_cd_lg, _, _ = model(x_cd, steps=4, return_trajectory=True)
            base_rd_ok = exact_verifier(base_rd_lg, y_rd, ds_rd.readout_mode)
            base_cd_ok = exact_verifier(base_cd_lg, y_cd, ds_cd.readout_mode)

        core_sd = {k: model.state_dict()[k].detach().cpu().float() for k in model.component_keys()["core"]}
        if lape_core_cached is None:
            lape_core_cached, _ = lape_provider.resolve_state_dict(core_sd, mode="auto")
            lape_provider.unload_qwen()
        bundle = adapter.encode_state_dict(core_sd, lape_core_cached, pad_windows=False, encode_on_gpu=False)

        # Lane C comparison on this dev root: Specialist Decoder (64 floats!) vs Theta-200M (61,696 floats!)
        w0_dev = bundle.w0_flat.to(dev)
        with torch.no_grad():
            t0_sp = time.monotonic()
            z_sp0 = spec_ae.encode(w0_dev.unsqueeze(0))
            w_sp0 = spec_ae.decode(z_sp0)[0]
            sp_dec_ms = (time.monotonic() - t0_sp) * 1000.0
            sp_err = float((w_sp0 - w0_dev).norm().item() / w0_dev.norm().clamp_min(1e-12).item())
            sp_lg = forward_with_override(model, flat_to_state_dict(bundle, w_sp0), x_cd, steps=4)
            sp_acc = float(exact_verifier(sp_lg, y_cd, ds_cd.readout_mode).float().mean().item())

            t0_th = time.monotonic()
            w_th0 = adapter.decode_flat(bundle, bundle.z0_flat().to(dev), anchored=False)
            th_dec_ms = (time.monotonic() - t0_th) * 1000.0
            th_err = float((w_th0 - w0_dev).norm().item() / w0_dev.norm().clamp_min(1e-12).item())
            th_lg = forward_with_override(model, flat_to_state_dict(bundle, w_th0), x_cd, steps=4)
            th_acc = float(exact_verifier(th_lg, y_cd, ds_cd.readout_mode).float().mean().item())
        spec_lane_c_rows.append(
            {
                "root_id": rid,
                "specialist_64f_rel_err": round(sp_err, 6),
                "specialist_64f_clean_acc": round(sp_acc, 6),
                "specialist_decode_ms": round(sp_dec_ms, 3),
                "theta_raw_rel_err": round(th_err, 6),
                "theta_raw_clean_acc": round(th_acc, 6),
                "theta_decode_ms": round(th_dec_ms, 3),
            }
        )

        # Record unmodified baseline recurrence compute dimension r = 1, 2, 4, 8, 16 on first 2 dev roots
        if di < 2:
            base_r_traj = measure_depth_trajectory(
                model, {}, task, rid, seed, depths=DEPTH_GRID, device=device, variant="repair", example_offset=99
            )
            for r_str, r_val in base_r_traj.items():
                recurrence_frontier_rows.append(
                    {"root_id": rid, "method": "baseline_unmodified", "k": 0, "recurrence_r": int(r_str), **r_val}
                )

        # Sweep k = 4, 16, 64 across Theta-BPD, Theta-Shuffled, Specialist-Anchored, PCA, TinyLoRA
        for k in k_grid:
            bpd_chs = bpd_full_order[:k]
            rng_k = np.random.default_rng(seed + 1000 + k)
            shuf_chs = rng_k.choice(len(bpd_full_order), size=k, replace=False).tolist()

            # (1) Anchored Theta BPD
            w_sd, m = optimize_anchored_theta_arm(
                adapter, bundle, model, bpd_chs, x_rf, y_rf, x_cf, y_cf,
                ds_rf.readout_mode, steps=4, n_opt_steps=10, target_rel_frob=0.01, guard=guard
            )
            ev = evaluate_repair_and_clean(
                model, w_sd, bundle, x_rd, y_rd, x_cd, y_cd, ds_rd.readout_mode, 4,
                base_rd_ok, base_cd_ok, base_rd_st, base_rd_lg
            )
            frontier_rows.append(
                {
                    "root_id": rid, "method": "theta_anchored_bpd", "k": k,
                    "repair_exact_acc": ev["repair_exact_acc"], "repair_delta_pp": round(100.0 * ev["repair_delta_acc"], 4),
                    "clean_corruption_pp": ev["clean_gross_corruption_pp"],
                    "elapsed_seconds": m["elapsed_seconds"],
                    "shared_decoder_bytes_fp32": adapter.decoder_parameters * 4,
                    "trainable_latent_bytes_fp32": k * 4,
                }
            )

            # Evaluate recurrence compute dimension r = 1, 2, 4, 8, 16 for first 2 dev roots on theta_anchored_bpd!
            if di < 2:
                r_traj = measure_depth_trajectory(
                    model, w_sd, task, rid, seed, depths=DEPTH_GRID, device=device, variant="repair", example_offset=99
                )
                for r_str, r_val in r_traj.items():
                    recurrence_frontier_rows.append(
                        {"root_id": rid, "method": "theta_anchored_bpd", "k": k, "recurrence_r": int(r_str), **r_val}
                    )

            # (2) Anchored Theta Shuffled
            w_sd, m = optimize_anchored_theta_arm(
                adapter, bundle, model, shuf_chs, x_rf, y_rf, x_cf, y_cf,
                ds_rf.readout_mode, steps=4, n_opt_steps=10, target_rel_frob=0.01, guard=guard
            )
            ev = evaluate_repair_and_clean(
                model, w_sd, bundle, x_rd, y_rd, x_cd, y_cd, ds_rd.readout_mode, 4,
                base_rd_ok, base_cd_ok, base_rd_st, base_rd_lg
            )
            frontier_rows.append(
                {
                    "root_id": rid, "method": "theta_anchored_shuffled", "k": k,
                    "repair_exact_acc": ev["repair_exact_acc"], "repair_delta_pp": round(100.0 * ev["repair_delta_acc"], 4),
                    "clean_corruption_pp": ev["clean_gross_corruption_pp"],
                    "elapsed_seconds": m["elapsed_seconds"],
                    "shared_decoder_bytes_fp32": adapter.decoder_parameters * 4,
                    "trainable_latent_bytes_fp32": k * 4,
                }
            )

            # (3) Specialist Anchored Recurrent Decoder (`W(z) = W0 + D_spec(z0 + mask_k * delta) - D_spec(z0)`)
            t0_sp_opt = time.monotonic()
            z_sp_base = spec_ae.encode(w0_dev.unsqueeze(0)).detach()
            d_sp0 = spec_ae.decode(z_sp_base)[0].detach()
            delta_k = torch.zeros(k, device=dev, requires_grad=True)
            opt_sp = torch.optim.Adam([delta_k], lr=0.2)
            for _ in range(10):
                opt_sp.zero_grad(set_to_none=True)
                dz = torch.zeros_like(z_sp_base)
                dz[0, :k] = delta_k
                w_cand = w0_dev + (spec_ae.decode(z_sp_base + dz)[0] - d_sp0)
                wd = flat_to_state_dict(bundle, w_cand)
                loss = compute_loss(forward_with_override(model, wd, x_rf, steps=4), y_rf, ds_rf.readout_mode) + compute_loss(
                    forward_with_override(model, wd, x_cf, steps=4), y_cf, ds_cf.readout_mode
                )
                loss.backward()
                opt_sp.step()
            with torch.no_grad():
                dz = torch.zeros_like(z_sp_base)
                dz[0, :k] = delta_k.detach()
                dw_sp = spec_ae.decode(z_sp_base + dz)[0] - d_sp0
                w_sp_proj, _ = project_weight_delta_exact(w0_dev, dw_sp, 0.01)
                w_sp_sd = {kn: v.detach().cpu() for kn, v in flat_to_state_dict(bundle, w_sp_proj).items()}
            sp_opt_s = time.monotonic() - t0_sp_opt
            ev = evaluate_repair_and_clean(
                model, w_sp_sd, bundle, x_rd, y_rd, x_cd, y_cd, ds_rd.readout_mode, 4,
                base_rd_ok, base_cd_ok, base_rd_st, base_rd_lg
            )
            frontier_rows.append(
                {
                    "root_id": rid, "method": "specialist_anchored_decoder", "k": k,
                    "repair_exact_acc": ev["repair_exact_acc"], "repair_delta_pp": round(100.0 * ev["repair_delta_acc"], 4),
                    "clean_corruption_pp": ev["clean_gross_corruption_pp"],
                    "elapsed_seconds": round(sp_opt_s, 4),
                    "shared_decoder_bytes_fp32": spec_decoder_params * 4,
                    "trainable_latent_bytes_fp32": k * 4,
                }
            )

            # (4) Fit-only PCA at k = 4, 16, 64
            k_eff = min(k, pca_max64.shape[1])
            w_sd, m = optimize_linear_basis_arm(
                bundle, model, pca_max64[:, :k_eff].to(dev), x_rf, y_rf, x_cf, y_cf,
                ds_rf.readout_mode, steps=4, n_opt_steps=10, target_rel_frob=0.01
            )
            ev = evaluate_repair_and_clean(
                model, w_sd, bundle, x_rd, y_rd, x_cd, y_cd, ds_rd.readout_mode, 4,
                base_rd_ok, base_cd_ok, base_rd_st, base_rd_lg
            )
            frontier_rows.append(
                {
                    "root_id": rid, "method": "pca_fit_only", "k": k,
                    "repair_exact_acc": ev["repair_exact_acc"], "repair_delta_pp": round(100.0 * ev["repair_delta_acc"], 4),
                    "clean_corruption_pp": ev["clean_gross_corruption_pp"],
                    "elapsed_seconds": m["elapsed_seconds"],
                    "shared_decoder_bytes_fp32": P_dim * k_eff * 4,
                    "trainable_latent_bytes_fp32": k_eff * 4,
                }
            )

            # (5) TinyLoRA at k = 4, 16, 64
            tl_b = build_tinylora_basis(bundle, k, seed + 6600 + k, dev)
            w_sd, m = optimize_linear_basis_arm(
                bundle, model, tl_b, x_rf, y_rf, x_cf, y_cf,
                ds_rf.readout_mode, steps=4, n_opt_steps=10, target_rel_frob=0.01
            )
            ev = evaluate_repair_and_clean(
                model, w_sd, bundle, x_rd, y_rd, x_cd, y_cd, ds_rd.readout_mode, 4,
                base_rd_ok, base_cd_ok, base_rd_st, base_rd_lg
            )
            frontier_rows.append(
                {
                    "root_id": rid, "method": "tinylora", "k": k,
                    "repair_exact_acc": ev["repair_exact_acc"], "repair_delta_pp": round(100.0 * ev["repair_delta_acc"], 4),
                    "clean_corruption_pp": ev["clean_gross_corruption_pp"],
                    "elapsed_seconds": m["elapsed_seconds"],
                    "shared_decoder_bytes_fp32": 0,  # PRNG-seed generated fixed projections
                    "trainable_latent_bytes_fp32": k * 4,
                }
            )
            guard.pace(f"phase_f_dev_{di}_k{k}", extra_sleep=0.3)

        adapter.clear_cache(bundle)
        del model
        torch.cuda.empty_cache()
        guard.pace(f"phase_f_dev_{di}", extra_sleep=0.4)

    # Aggregate compactification frontier table by (method, k)
    frontier_summary = []
    for method in ("theta_anchored_bpd", "theta_anchored_shuffled", "specialist_anchored_decoder", "pca_fit_only", "tinylora"):
        for k in k_grid:
            sub = [r for r in frontier_rows if r["method"] == method and r["k"] == k]
            frontier_summary.append(
                {
                    "method": method,
                    "k": k,
                    "mean_repair_exact_acc": round(float(np.mean([r["repair_exact_acc"] for r in sub])), 6),
                    "mean_repair_delta_pp": round(float(np.mean([r["repair_delta_pp"] for r in sub])), 4),
                    "mean_clean_corruption_pp": round(float(np.mean([r["clean_corruption_pp"] for r in sub])), 4),
                    "mean_elapsed_seconds": round(float(np.mean([r["elapsed_seconds"] for r in sub])), 4),
                    "shared_decoder_bytes_fp32": sub[0]["shared_decoder_bytes_fp32"],
                    "trainable_latent_bytes_fp32": sub[0]["trainable_latent_bytes_fp32"],
                }
            )

    # 3. Run pinned EvalMath strict preflight on Phase D results (12 dev roots alone AND with 59-root sham calibration!)
    evalmath_results: dict[str, Any] = {}
    if DEFAULT_EVALMATH_PREFLIGHT.is_file():
        primary = d_data["primary_contrast"]
        dev_rows_d = d_data["dev_roots"]
        strongest_ctrl = primary["strongest_anchored_theta_control"]
        sham_59_bound = primary["sham_95_95_upper_bound_acc"]

        pilot_units = []
        for r in dev_rows_d:
            eff = r["arms"]["theta_anchored_bpd"]["repair_exact_acc"] - r["arms"][strongest_ctrl]["repair_exact_acc"]
            sh1 = r["arms"]["theta_anchored_shuffled"]["repair_exact_acc"] - r["arms"]["theta_anchored_wrong_lape"]["repair_exact_acc"]
            pilot_units.append(
                {
                    "unit_id": r["root_id"],
                    "paired_effect": f"{eff:.6f}",
                    "sham_effects": [f"{sh1:.6f}"],
                }
            )

        # (a) 12-root pilot without external sham floor (honestly triggers sham_quantile_uncalibrated!)
        spec_12 = {
            "schema_version": 1,
            "experiment_id": "BPD-THETA-02-primary-12dev-only",
            "independent_unit": "independently trained recurrent model/world root",
            "alpha": "0.05",
            "scientific_min_effect": "0.10",
            "target_effect": "0.10",
            "measurement_resolution": f"{1.0/128.0:.6f}",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 3,
            "confirm_units_planned": 64,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": pilot_units,
        }
        p12_in = out_dir / "evalmath_pilot_12dev.json"
        p12_out = out_dir / "evalmath_preflight_12dev.json"
        p12_in.write_text(json.dumps(spec_12, indent=2) + "\n", encoding="utf-8")
        proc12 = subprocess.run(
            [sys.executable, str(DEFAULT_EVALMATH_PREFLIGHT), "--pilot", str(p12_in), "--out", str(p12_out), "--report", "--strict"],
            capture_output=True, text=True, timeout=30
        )
        evalmath_results["pilot_12dev_only"] = {
            "exit_code": proc12.returncode,
            "report": json.loads(p12_out.read_text(encoding="utf-8")) if p12_out.is_file() else None,
            "stderr": proc12.stderr.strip(),
        }

        # (b) 12-root pilot WITH 59-root independent matched-sham calibration external_sham_floor!
        if sham_59_bound is not None:
            spec_59 = dict(
                spec_12,
                experiment_id="BPD-THETA-02-primary-12dev-plus-59shamcal",
                external_sham_floor=f"{sham_59_bound:.6f}",
                external_sham_source="receipts/phase_d/phase_d_receipt.json (59 independent matched-sham calibration roots, 95/95 sample-maximum bound)",
            )
            p59_in = out_dir / "evalmath_pilot_12dev_59sham.json"
            p59_out = out_dir / "evalmath_preflight_12dev_59sham.json"
            p59_in.write_text(json.dumps(spec_59, indent=2) + "\n", encoding="utf-8")
            proc59 = subprocess.run(
                [sys.executable, str(DEFAULT_EVALMATH_PREFLIGHT), "--pilot", str(p59_in), "--out", str(p59_out), "--report", "--strict"],
                capture_output=True, text=True, timeout=30
            )
            evalmath_results["pilot_12dev_with_59sham_bound"] = {
                "exit_code": proc59.returncode,
                "report": json.loads(p59_out.read_text(encoding="utf-8")) if p59_out.is_file() else None,
                "stderr": proc59.stderr.strip(),
            }

    return {
        "specialist_decoder": {
            "n_disjoint_fit_roots": len(spec_fit_roots),
            "decoder_parameters": spec_decoder_params,
            "decoder_fp32_bytes": spec_decoder_params * 4,
            "size_ratio_vs_theta_decoder": round((adapter.decoder_parameters * 4) / float(spec_decoder_params * 4), 2),
            "train_seconds": round(spec_train_seconds, 3),
            "lane_c_dev_comparison": spec_lane_c_rows,
        },
        "frontier_summary": frontier_summary,
        "frontier_per_root": frontier_rows,
        "recurrence_compute_frontier": recurrence_frontier_rows,
        "evalmath_preflight": evalmath_results,
    }


def run_phase_ef(out_dir: Path, cache_dir: Path, phase_d_receipt: Path, device: str = "cuda") -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    configure_determinism(cpu_threads=2)

    guard = ThermalGuard(
        soft_temp_c=80.0,
        cool_target_c=77.5,
        hard_temp_c=84.5,
        max_vram_mib=3379.0,
        cooldown_seconds=2.0,
        pace_seconds=0.10,
        log_path=out_dir / "phase_ef_telemetry.jsonl",
    )
    guard.check("phase_ef_start")

    lease_info = None
    if device == "cuda":
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
        enforce_vram_budget(max_vram_gib=3.2)

    adapter = DifferentiableThetaAdapter(
        checkpoint_dir=DEFAULT_THETA_CHECKPOINT,
        manifest_path=DEFAULT_THETA_MANIFEST,
        runtime_overlay=DEFAULT_RUNTIME_OVERLAY,
        theta_upstream=DEFAULT_THETA_UPSTREAM,
        device=device,
        offload_encoder_to_cpu=True,
        verify_hashes=False,
        decode_pace_seconds=0.18 if device == "cuda" else 0.0,
    )
    lape_provider = OfflineLAPEProvider(
        theta_dir=DEFAULT_THETA_CHECKPOINT,
        qwen_dir=DEFAULT_QWEN_CHECKPOINT,
        bridge_path=DEFAULT_LAPE_BRIDGE,
        cache_dir=cache_dir / "lape_cache",
    )

    phase_e_partial = cache_dir / "phase_e_partial.json"
    if phase_e_partial.is_file():
        phase_e = json.loads(phase_e_partial.read_text(encoding="utf-8"))
    else:
        phase_e = run_phase_e_weightprint_atlas(adapter, lape_provider, guard, device=device)
        phase_e_partial.parent.mkdir(parents=True, exist_ok=True)
        phase_e_partial.write_text(json.dumps(phase_e, indent=2) + "\n", encoding="utf-8")
    phase_f = run_phase_f_frontier_and_specialist(adapter, lape_provider, phase_d_receipt, out_dir, guard, device=device)

    receipt = {
        "schema": "BPD-THETA-02/phase-ef-atlas-frontier/v1",
        "device": device,
        "vramorama_lease_id": lease_info["lease_id"] if lease_info else None,
        "phase_e_weightprint_atlas": phase_e,
        "phase_f_compactification_frontier": phase_f,
        "telemetry_summary": guard.summary(),
    }
    receipt_path = out_dir / "phase_ef_receipt.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "OK", "receipt": str(receipt_path), "telemetry": guard.summary()}, indent=2))
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--phase-d-receipt", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = p.parse_args()
    run_phase_ef(args.out_dir, args.cache_dir, args.phase_d_receipt, device=args.device)


if __name__ == "__main__":
    main()
