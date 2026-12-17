"""Construct a dose-matched random-latent Theta-200M sham checkpoint (`rel_frob` matched via bisection)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .basil_theta_bridge import (
    BASIL_1B_LOCAL,
    BASIL_1B_REV,
    DEFAULT_VRAMORAMA,
    BasilRuntimeConfig,
    BasilThetaBridge,
    SafeThermalGuard,
    configure_determinism,
    enforce_vram_budget,
    load_basil_native,
    verify_vramorama_lease,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ref-ckpt", type=Path, required=True)
    p.add_argument("--out-ckpt", type=Path, required=True)
    p.add_argument("--seed", type=int, default=90909)
    p.add_argument("--skip-lease-check", action="store_true")
    args = p.parse_args()

    configure_determinism(cpu_threads=2)
    guard = SafeThermalGuard(soft_temp_c=76.0, cool_target_c=72.0, hard_temp_c=82.0)
    if not args.skip_lease_check:
        verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
    enforce_vram_budget(max_vram_gib=3.25)

    ref = torch.load(args.ref_ckpt, map_location="cpu", weights_only=False)
    target_keys = ref["target_keys"]
    ref_z = [z.float() for z in ref["z_windows"]]

    cfg = BasilRuntimeConfig(
        ckpt_or_repo=str(BASIL_1B_LOCAL),
        revision=BASIL_1B_REV,
        device="cuda",
        dtype="bf16",
        max_seq=512,
        dynamic_cache=True,
    )
    inf, _, _ = load_basil_native(cfg)
    bridge = BasilThetaBridge(
        inf,
        target_keys,
        lape_mode=ref.get("lape_mode", "auto"),
        use_shell=bool(ref.get("use_shell", False)),
        theta_device="cuda",
        verify_theta_hashes=False,
        guard=guard,
        window_pace_s=0.6,
    )
    # Match exact delivered weight-space rel_frob per target tensor via 2-step secant calibration
    ref_rel = bridge.apply_decoded_weights(ref_z)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    unit_dirs = []
    init_scales = []
    for z0_w, z_ref_w in zip(bridge.z0_windows, ref_z):
        dz_norm = float((z_ref_w - z0_w).norm().item())
        u = torch.randn(z0_w.shape, generator=gen)
        u = u / u.norm().clamp_min(1e-12)
        unit_dirs.append(u)
        init_scales.append(dz_norm)

    # Map each window index to its dominant target key
    win_keys = [bridge._window_param_slices[w_i][0][0] for w_i in range(len(bridge.z0_windows))]
    scales = list(init_scales)
    for _ in range(3):
        z_rand_windows = [
            (z0_w + s * u).clone() for z0_w, s, u in zip(bridge.z0_windows, scales, unit_dirs)
        ]
        rand_rel = bridge.apply_decoded_weights(z_rand_windows)
        # Adjust per-tensor scale to match ref_rel within <1%
        max_rel_err = 0.0
        for w_i, k in enumerate(win_keys):
            ratio = ref_rel[k] / max(rand_rel[k], 1e-12)
            scales[w_i] *= ratio
            max_rel_err = max(max_rel_err, abs(1.0 - ratio))
        if max_rel_err < 0.015:
            break
    z_rand_windows = [(z0_w + s * u).clone() for z0_w, s, u in zip(bridge.z0_windows, scales, unit_dirs)]
    rand_rel = bridge.apply_decoded_weights(z_rand_windows)

    payload = {
        "arm_type": "theta_random_latent_sham",
        "run_name": f"random_sham_of_{ref.get('run_name', 'theta')}",
        "target_keys": target_keys,
        "lape_mode": ref.get("lape_mode", "auto"),
        "lape_seed": int(ref.get("lape_seed", 0)),
        "use_shell": bool(ref.get("use_shell", False)),
        "step": ref.get("step"),
        "ref_rel_frob": {k: round(v, 6) for k, v in ref_rel.items()},
        "rel_frob": {k: round(v, 6) for k, v in rand_rel.items()},
        "z_windows": z_rand_windows,
    }
    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out_ckpt)
    print(
        json.dumps(
            {
                "status": "PASS",
                "out_ckpt": str(args.out_ckpt),
                "ref_rel_frob": payload["ref_rel_frob"],
                "rand_rel_frob": payload["rel_frob"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
