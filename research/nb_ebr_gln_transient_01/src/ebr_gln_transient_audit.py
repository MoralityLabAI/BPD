#!/usr/bin/env python3
"""NB-EBR-GLN-TRANSIENT-01: CPU-Only Non-Normal Transient & Discrete p-Curvature Audit
of Real Trained NB-EBR-GRAFT-01 BF16 Checkpoints on Nanbeige 4.3-3B.

Evaluates ALL 9 trained inter-pass graft checkpoints (`3 arms x 3 regimes`:
`arm1_ordinary_interpass_mlp`, `arm2_interpass_ebr`, `arm2b_ebr_lm_only` across
`all_euclid`, `all_riem`, `ood_riem`) on CPU (`0.0 MiB` GPU VRAM, `$0.0` paid compute)
using exact vectorized analytic forward-mode JVPs (verified to `< 1e-14` vs
`torch.func.jvp` in float64) and multi-step unrolled orbits on real archived
`Nanbeige4.3-3B` Pass-0 exit states (`v2 = p0_B22_norm`, `h_mid = p0_B14`).

Answers four sharp scientific questions grounded in `constantterm/gln`:
  1. TGR #10  — Exact Local Jacobian Non-Normality (spectral radius, operator norm,
                Henrici departure, real Schur shear of J_F and perturbation J_Delta,
                finite-horizon Kreiss/transient overshoot 1 <= t <= 12, and 5-stage
                mechanistic symmetry-breaking ablation isolating the signed per-channel
                gate `tanh(gamma_gate)`).
  2. BPD #459 — Multi-Step Discrete p-Curvature Psi_p(h) (exact full 3072D ambient &
                chart-projected, p in {1, 2, 3, 4, 6, 8}), orbit bulge, step contraction,
                and outer-gated vs inner-spherical vs isotropic-gated EBR energy orbits
                (separating true fixed-point convergence from apparent convergence &
                energy rebound).
  3. BPD #460 — Harder-Narasimhan Subspace Slopes, Arakelov degree shift, oblique
                Pythagorean interference excess, gauge-invariant Grassmannian `distAt`
                (per-play rank-1, 3-visit Pass-0 span, per-root 4-variant quad span),
                and readout-direction vs dark-fiber energy transfer (`frozen_readout_weights.npz`).
  4. Outcome & Failure Correlation — Cross-tabulation against exact recorded BF16 task
                metrics (`dev_unseen` accuracy/NLL/OOD/canary KL drift) AND out-of-sample
                per-play prediction of `nb43` `dev` `terminal_failure` & `premature_convergence`
                (`100` independent roots, `2,000` paired root bootstraps + Holm-Bonferroni).

Strict Governance:
  - `CUDA_VISIBLE_DEVICES=""` set before importing `torch`, asserting
    `not torch.cuda.is_initialized()` at start and end (`0.0 MiB` GPU VRAM).
  - `0` sealed-reserve reads (`PROTECTED_SEALED_RESERVES_13` + `sealed_cohort_exclusions.json`
    + `nb43_full_confirm_confirm.npz` mechanically blocked by `PathAccessLedger`).
  - Zero local absolute Windows or `/home/` paths in committed receipts/reports.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import argparse
import hashlib
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy import linalg as sp_linalg
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.nb_ebr_graft_01.src.nanbeige43_ebr_graft import (  # noqa: E402
    InterPassEBRModule,
    OrdinaryInterPassMLP,
    rms_normalize,
)

# ---------------------------------------------------------------------------
# Strict Governance: Protected Sealed Reserves Blocklist & Hygiene
# ---------------------------------------------------------------------------

PROTECTED_SEALED_RESERVES_13: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "gimme_confirm_sealed_64001_64128",
    "bae02_eval_holdout_930001_930064",
    "basil_bae01_sealed_confirm_144",
    "positron02_conf_fresh_sealed_64",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige_confirm_sealed",
    "bae_corpus_01_confirm_sealed_256",
)

EXPECTED_SEALED_CONFIRM_64_SHA256 = (
    "8c04eb7439c2f99f3a07dd4649da7f8d1d3057afade44913a392c3e2b82d0ea0"
)

BOOT_SEED = 20261230
N_BOOT = 2000
K_SUBSPACES: tuple[int, ...] = (16, 32, 64)
UNROLL_STEPS: tuple[int, ...] = (1, 2, 3, 4, 6, 8)
KREISS_HORIZON = 12


class SealedReserveViolationError(RuntimeError):
    """Raised immediately if any code attempts to open a sealed or confirm reserve."""


class PathAccessLedger:
    """Mechanically audits every opened file against sealed-reserve blocklists."""

    def __init__(self, extra_blocked_tokens: Sequence[str] = ()) -> None:
        self.blocked_tokens: tuple[str, ...] = tuple(
            sorted({t.lower() for t in (*PROTECTED_SEALED_RESERVES_13, *extra_blocked_tokens)})
        )
        self.allowed_reads: list[dict[str, str]] = []
        self.sealed_reads: int = 0

    def check_and_record(self, path: str | Path, *, role: str = "input", allow_exclusions_config: bool = False) -> Path:
        p = Path(path)
        norm = str(p).replace("\\", "/").lower()
        name = p.name.lower()

        if not allow_exclusions_config:
            for tok in self.blocked_tokens:
                if tok in norm:
                    self.sealed_reads += 1
                    raise SealedReserveViolationError(
                        f"BLOCKED read on protected sealed reserve token {tok!r}: {p.name}"
                    )
            if (
                "confirm" in name
                or "/confirm_" in norm
                or "_sealed" in norm
                or "sealed_" in norm
            ):
                self.sealed_reads += 1
                raise SealedReserveViolationError(
                    f"BLOCKED read on non-authorized confirm/sealed path: {p.name}"
                )

        if not p.exists():
            raise FileNotFoundError(f"Required read-only file missing: {p.name}")

        self.allowed_reads.append(
            {
                "role": role,
                "file": p.name,
                "sha256": sha256_file(p),
            }
        )
        return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_hygiene_no_local_paths(payload_text: str) -> None:
    forbidden = [
        r"(?<![A-Za-z0-9_])[A-Za-z]:\\",
        r"(?<![A-Za-z0-9_])[A-Za-z]:/",
        r"Users[/\\][A-Za-z0-9._-]+[/\\]",
        r"(^|[\s\"'])/home/",
    ]
    for pat in forbidden:
        m = re.search(pat, payload_text)
        assert m is None, f"Hygiene violation: forbidden local path pattern {pat!r} matched {m.group(0)!r}"


def load_and_verify_sealed_exclusions(ledger: PathAccessLedger) -> dict[str, Any]:
    excl_path = REPO_ROOT / "research" / "nb_ebr_pt_01" / "configs" / "sealed_cohort_exclusions.json"
    ledger.check_and_record(excl_path, role="custody_config", allow_exclusions_config=True)
    data = json.loads(excl_path.read_text(encoding="utf-8"))
    assert data["blc17_sealed_72_evaluated"] is False
    assert data["study_local_sealed_confirm"]["accessed"] is False
    reserve_ids = [r["reserve_id"] for r in data.get("protected_bpd_reserves", [])]
    reserve_ids.append(data["study_local_sealed_confirm"]["reserve_id"])
    for r in data.get("protected_bpd_reserves", []):
        assert r["accessed"] is False, f"Protected reserve marked accessed: {r['reserve_id']}"
    # Expand ledger blocklist dynamically with every reserve in sealed_cohort_exclusions.json
    ledger.blocked_tokens = tuple(sorted({*ledger.blocked_tokens, *(rid.lower() for rid in reserve_ids)}))
    return {
        "schema_version": data["schema_version"],
        "blc17_sealed_72_count": len(data["blc17_sealed_72_canonical_csp_sha256"]),
        "blc17_sealed_72_evaluated": False,
        "protected_bpd_reserves_count": len(data["protected_bpd_reserves"]),
        "study_local_sealed_confirm_id": data["study_local_sealed_confirm"]["reserve_id"],
        "study_local_sealed_confirm_accessed": False,
        "protected_sealed_reserves_13_count": len(PROTECTED_SEALED_RESERVES_13),
        "total_blocked_tokens": len(ledger.blocked_tokens),
    }


# ---------------------------------------------------------------------------
# Checkpoint Specification (All 9 Trained Checkpoints: 3 Arms x 3 Regimes)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CheckpointSpec:
    ckpt_id: str
    regime_key: str
    regime_mode: str
    run_subdir: str
    arm: str
    grad_scale: float
    repo_receipt_name: str
    work_receipt_name: str


CHECKPOINT_SPECS: tuple[CheckpointSpec, ...] = (
    # Regime 1: all_euclid (unscaled v1, grad_scale = 1.0)
    CheckpointSpec(
        ckpt_id="all_euclid__arm1_ordinary_interpass_mlp",
        regime_key="all_euclid",
        regime_mode="all_regimes",
        run_subdir="run_bf16_all",
        arm="arm1_ordinary_interpass_mlp",
        grad_scale=1.0,
        repo_receipt_name="receipt_all_regimes_unscaled_v1_seed42.json",
        work_receipt_name="receipt_all_regimes_seed42.json",
    ),
    CheckpointSpec(
        ckpt_id="all_euclid__arm2_interpass_ebr",
        regime_key="all_euclid",
        regime_mode="all_regimes",
        run_subdir="run_bf16_all",
        arm="arm2_interpass_ebr",
        grad_scale=1.0,
        repo_receipt_name="receipt_all_regimes_unscaled_v1_seed42.json",
        work_receipt_name="receipt_all_regimes_seed42.json",
    ),
    CheckpointSpec(
        ckpt_id="all_euclid__arm2b_ebr_lm_only",
        regime_key="all_euclid",
        regime_mode="all_regimes",
        run_subdir="run_bf16_all",
        arm="arm2b_ebr_lm_only",
        grad_scale=1.0,
        repo_receipt_name="receipt_all_regimes_unscaled_v1_seed42.json",
        work_receipt_name="receipt_all_regimes_seed42.json",
    ),
    # Regime 2: all_riem (Riemannian v2, grad_scale = d_model = 3072.0)
    CheckpointSpec(
        ckpt_id="all_riem__arm1_ordinary_interpass_mlp",
        regime_key="all_riem",
        regime_mode="all_regimes",
        run_subdir="run_bf16_all_riem",
        arm="arm1_ordinary_interpass_mlp",
        grad_scale=3072.0,
        repo_receipt_name="receipt_all_regimes_riem_seed42.json",
        work_receipt_name="receipt_all_regimes_seed42.json",
    ),
    CheckpointSpec(
        ckpt_id="all_riem__arm2_interpass_ebr",
        regime_key="all_riem",
        regime_mode="all_regimes",
        run_subdir="run_bf16_all_riem",
        arm="arm2_interpass_ebr",
        grad_scale=3072.0,
        repo_receipt_name="receipt_all_regimes_riem_seed42.json",
        work_receipt_name="receipt_all_regimes_seed42.json",
    ),
    CheckpointSpec(
        ckpt_id="all_riem__arm2b_ebr_lm_only",
        regime_key="all_riem",
        regime_mode="all_regimes",
        run_subdir="run_bf16_all_riem",
        arm="arm2b_ebr_lm_only",
        grad_scale=3072.0,
        repo_receipt_name="receipt_all_regimes_riem_seed42.json",
        work_receipt_name="receipt_all_regimes_seed42.json",
    ),
    # Regime 3: ood_riem (Riemannian v2, train N1-N3 -> OOD N4, grad_scale = 3072.0)
    CheckpointSpec(
        ckpt_id="ood_riem__arm1_ordinary_interpass_mlp",
        regime_key="ood_riem",
        regime_mode="ood_n1n3_to_n4",
        run_subdir="run_bf16_ood_riem",
        arm="arm1_ordinary_interpass_mlp",
        grad_scale=3072.0,
        repo_receipt_name="receipt_ood_n1n3_to_n4_riem_seed42.json",
        work_receipt_name="receipt_ood_n1n3_to_n4_seed42.json",
    ),
    CheckpointSpec(
        ckpt_id="ood_riem__arm2_interpass_ebr",
        regime_key="ood_riem",
        regime_mode="ood_n1n3_to_n4",
        run_subdir="run_bf16_ood_riem",
        arm="arm2_interpass_ebr",
        grad_scale=3072.0,
        repo_receipt_name="receipt_ood_n1n3_to_n4_riem_seed42.json",
        work_receipt_name="receipt_ood_n1n3_to_n4_seed42.json",
    ),
    CheckpointSpec(
        ckpt_id="ood_riem__arm2b_ebr_lm_only",
        regime_key="ood_riem",
        regime_mode="ood_n1n3_to_n4",
        run_subdir="run_bf16_ood_riem",
        arm="arm2b_ebr_lm_only",
        grad_scale=3072.0,
        repo_receipt_name="receipt_ood_n1n3_to_n4_riem_seed42.json",
        work_receipt_name="receipt_ood_n1n3_to_n4_seed42.json",
    ),
)


def load_graft_checkpoint(
    spec: CheckpointSpec,
    work_dir: Path,
    ledger: PathAccessLedger,
    *,
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.nn.Module, dict[str, Any], str]:
    ckpt_path = work_dir / spec.run_subdir / "checkpoints" / f"{spec.arm}_{spec.regime_mode}_seed42.pt"
    ledger.check_and_record(ckpt_path, role=f"checkpoint:{spec.ckpt_id}")
    ckpt_sha = sha256_file(ckpt_path)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d_model = int(saved.get("d_model", 3072))
    if spec.arm == "arm1_ordinary_interpass_mlp":
        d_bot = int(saved["state_dict"]["down_z.weight"].shape[0])
        mod: torch.nn.Module = OrdinaryInterPassMLP(d_model=d_model, d_bottleneck=d_bot)
    else:
        d_energy = int(saved.get("d_energy", 384))
        num_steps = int(saved.get("num_steps", 3))
        mod = InterPassEBRModule(d_model=d_model, d_energy=d_energy, num_steps=num_steps)
        mod.arm_id = spec.arm
    mod.load_state_dict({k: v.to(dtype) for k, v in saved["state_dict"].items()})
    mod = mod.to(dtype).eval()
    for p in mod.parameters():
        p.requires_grad_(False)
    meta = {
        "best_epoch": int(saved.get("best_epoch", 0)),
        "d_model": d_model,
        "num_steps": int(saved.get("num_steps", 0)),
        "trainable_params": int(mod.exact_param_count()),
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
    }
    return mod, meta, ckpt_sha


def load_recorded_bf16_outcomes(
    spec: CheckpointSpec,
    work_dir: Path,
    ledger: PathAccessLedger,
) -> dict[str, Any]:
    repo_receipt = REPO_ROOT / "research" / "nb_ebr_graft_01" / "receipts" / spec.repo_receipt_name
    work_receipt = work_dir / spec.run_subdir / spec.work_receipt_name
    ledger.check_and_record(repo_receipt, role=f"repo_receipt:{spec.regime_key}")
    data = json.loads(repo_receipt.read_text(encoding="utf-8"))
    work_matches = False
    if work_receipt.exists():
        ledger.check_and_record(work_receipt, role=f"work_receipt:{spec.regime_key}")
        wdata = json.loads(work_receipt.read_text(encoding="utf-8"))
        work_matches = (
            wdata["arms"][spec.arm]["checkpoint_sha256"]
            == data["arms"][spec.arm]["checkpoint_sha256"]
            and wdata["arms"][spec.arm]["dev_unseen"]["p2_free_acc"]
            == data["arms"][spec.arm]["dev_unseen"]["p2_free_acc"]
        )
    assert data["splits"]["sealed_confirm_64_accessed"] is False
    assert data["splits"]["blc17_sealed_72_overlap"] == 0
    assert data["splits"]["sealed_confirm_64_sha256"] == EXPECTED_SEALED_CONFIRM_64_SHA256

    arm_d = data["arms"][spec.arm]
    dev = arm_d["dev_unseen"]
    cal = arm_d["cal"]
    can = arm_d["retention_canary_40"]
    platt = arm_d["platt_calibrated"]

    def _clean_num(val: Any) -> float | None:
        if val is None:
            return None
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 6)

    return {
        "receipt_file": spec.repo_receipt_name,
        "work_receipt_parity_verified": bool(work_matches),
        "expected_checkpoint_sha256": arm_d["checkpoint_sha256"],
        "dev_n_plays": int(dev["n_plays"]),
        "dev_p2_free_acc": float(dev["p2_free_acc"]),
        "dev_loop2_gain_pp": float(dev["loop2_gain_pp"]),
        "dev_mean_nll": float(dev["mean_nll"]),
        "dev_rewrite_both_ok": float(dev["rewrite_both_correct_rate"]),
        "dev_cal_brier_native_conf": float(platt["native_conf"]["dev_cal_brier"]),
        "dev_raw_neg_e_auroc": _clean_num(dev["calibration_raw"]["raw_neg_e_auroc"]),
        "dev_p_conv_auroc": _clean_num(dev["calibration_raw"]["p_conv_auroc"]),
        "cal_raw_neg_e_auroc": _clean_num(cal["calibration_raw"]["raw_neg_e_auroc"]),
        "cal_p_conv_auroc": _clean_num(cal["calibration_raw"]["p_conv_auroc"]),
        "dev_mean_rel_delta_h": float(dev["mean_rel_delta_h"]),
        "dev_mean_theta_graft": float(dev["mean_theta_graft"]),
        "dev_mean_delta_e": float(dev["mean_delta_e"]),
        "canary40_exact_acc": float(can["exact_acc"]),
        "canary40_mean_kl_vs_base": float(can["mean_kl_vs_base"]),
        "canary40_max_kl_vs_base": float(can["max_kl_vs_base"]),
        "canary40_mean_rel_delta_h": float(can["mean_rel_delta_h"]),
        "ablation_shuffle_ctx_acc": float(arm_d["ablation_shuffle_context"]["p2_free_acc"]),
        "ablation_shuffle_ctx_nll": float(arm_d["ablation_shuffle_context"]["mean_nll"]),
    }


# ---------------------------------------------------------------------------
# Exact Vectorized Analytic Forward-Mode JVP (Machine Precision in float64)
# ---------------------------------------------------------------------------

def _silu_prime_and_second(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = torch.sigmoid(x)
    s1 = s * (1.0 - s)
    sp = s + x * s1
    spp = s1 * (2.0 + x * (1.0 - 2.0 * s))
    return sp, spp


def _rms_norm_jvp(
    x: torch.Tensor, vx: torch.Tensor, eps: float = 1e-6
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ms = x.pow(2).mean(dim=-1, keepdim=True) + eps
    rms = torch.sqrt(ms)
    z = x / rms
    dot = (vx * x.unsqueeze(1)).mean(dim=-1, keepdim=True)
    v_rms = dot / rms.unsqueeze(1)
    vz = (vx - z.unsqueeze(1) * v_rms) / rms.unsqueeze(1)
    return z, rms, vz, v_rms


def _proj_tangent_jvp(
    g: torch.Tensor, vg: torch.Tensor, z: torch.Tensor, vz: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    inner = (g * z).mean(dim=-1, keepdim=True)
    out = g - inner * z
    v_inner = (vg * z.unsqueeze(1) + g.unsqueeze(1) * vz).mean(dim=-1, keepdim=True)
    v_out = vg - v_inner * z.unsqueeze(1) - inner.unsqueeze(1) * vz
    return out, v_out


def _soft_bound_jvp(g: torch.Tensor, vg: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ms1 = g.pow(2).mean(dim=-1, keepdim=True) + 1.0
    sc = torch.sqrt(ms1)
    out = g / sc
    dot = (vg * g.unsqueeze(1)).mean(dim=-1, keepdim=True)
    v_sc = dot / sc.unsqueeze(1)
    v_out = (vg - out.unsqueeze(1) * v_sc) / sc.unsqueeze(1)
    return out, v_out


def _mm2d(x3d: torch.Tensor, w2d: torch.Tensor) -> torch.Tensor:
    """Single fused 2D BLAS GEMM for batched tangent matrices (B, K, In) @ (In, Out)."""
    b, k, d_in = x3d.shape
    return torch.mm(x3d.reshape(b * k, d_in), w2d).view(b, k, w2d.shape[1])


@torch.no_grad()
def exact_mlp_forward_and_jvp(
    mod: OrdinaryInterPassMLP,
    h: torch.Tensor,
    u_hat: torch.Tensor,
    V: torch.Tensor,
    *,
    gate_override: torch.Tensor | None = None,
    ungated_sphere_core: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact analytic forward pass and batched JVP for OrdinaryInterPassMLP.

    Args:
        h: (B, D) ambient input state (or unit-RMS z when `ungated_sphere_core=True`)
        u_hat: (B, D) unit-RMS context state
        V: (B, K, D) batch of K tangent vectors per sample
    Returns:
        (out, v_out) with shapes (B, D) and (B, K, D).
    """
    if ungated_sphere_core:
        z0, vz0 = h, V
        r1 = torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device)
        vr1 = torch.zeros((h.shape[0], V.shape[1], 1), dtype=h.dtype, device=h.device)
    else:
        z0, r1, vz0, vr1 = _rms_norm_jvp(h, V)

    a = mod.down_z(z0) + mod.down_u(u_hat)
    va = _mm2d(vz0, mod.down_z.weight.T)
    ha = F.silu(a)
    sp_a, _ = _silu_prime_and_second(a)
    vha = va * sp_a.unsqueeze(1)

    b = mod.mid(ha)
    vb = _mm2d(vha, mod.mid.weight.T)
    hb = F.silu(b)
    sp_b, _ = _silu_prime_and_second(b)
    vhb = vb * sp_b.unsqueeze(1)

    d_raw = mod.up(hb)
    vd_raw = _mm2d(vhb, mod.up.weight.T)
    delta_dir, v_dir = _soft_bound_jvp(d_raw, vd_raw)

    if ungated_sphere_core:
        return z0 + delta_dir, vz0 + v_dir

    gate = torch.tanh(mod.gamma_gate) if gate_override is None else gate_override
    out = h + gate * r1 * delta_dir
    v_out = V + gate.view(1, 1, -1) * (vr1 * delta_dir.unsqueeze(1) + r1.unsqueeze(1) * v_dir)
    return out, v_out


@torch.no_grad()
def exact_ebr_forward_and_jvp(
    mod: InterPassEBRModule,
    h: torch.Tensor,
    u_hat: torch.Tensor,
    V: torch.Tensor,
    *,
    grad_scale: float = 3072.0,
    num_steps_override: int | None = None,
    gate_override: torch.Tensor | None = None,
    stage_mode: str = "full_gated",
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Exact analytic forward pass and batched JVP for InterPassEBRModule.

    Supports all 5 mechanistic stages:
      - `unconstrained_1step`: z - alpha_0 * grad_scale * grad_E(z) on z directly
      - `spherical_1step`:     1-step tangent-projected, soft-bounded, retracted on z
      - `spherical_kstep`:     K-step ungated spherical flow z^(0) -> z^(K) on z
      - `isotropic_gate`:      outer h + mean(|tanh(gamma)|) * r1 * (z^(K) - z^(0))
      - `full_gated`:          exact trained h + tanh(gamma_gate) * r1 * (z^(K) - z^(0))
    """
    net = mod.energy_net
    Wz = net.proj_z.weight
    WzT = Wz.T
    Wh = net.hidden.weight
    WhT = Wh.T
    w_out = net.out_head.weight.squeeze(0) * net._scale
    u_proj = net.proj_u(u_hat)
    alphas = F.softplus(mod.raw_step_sizes)

    if stage_mode in ("unconstrained_1step", "spherical_1step", "spherical_kstep"):
        z0, vz0 = h, V
        r1 = torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device)
        vr1 = torch.zeros((h.shape[0], V.shape[1], 1), dtype=h.dtype, device=h.device)
    else:
        z0, r1, vz0, vr1 = _rms_norm_jvp(h, V)

    if stage_mode in ("unconstrained_1step", "spherical_1step"):
        n_steps = 1
    elif num_steps_override is not None:
        n_steps = int(num_steps_override)
    else:
        n_steps = int(mod.num_steps)

    z, vz = z0, vz0
    e0: torch.Tensor | None = None
    last_step_norm = torch.zeros((h.shape[0],), dtype=h.dtype, device=h.device)

    for k in range(n_steps):
        alpha_k = alphas[min(k, len(alphas) - 1)]
        a = net.proj_z(z) + u_proj
        va = _mm2d(vz, WzT)
        ha = F.silu(a)
        sp_a, spp_a = _silu_prime_and_second(a)
        vha = va * sp_a.unsqueeze(1)

        b = net.hidden(ha)
        vb = _mm2d(vha, WhT)
        hb = F.silu(b)
        sp_b, spp_b = _silu_prime_and_second(b)
        e_k = net.out_head(hb).squeeze(-1) * net._scale
        if k == 0:
            e0 = e_k

        dE_db = w_out * sp_b
        v_dE_db = (w_out.view(1, 1, -1) * spp_b.unsqueeze(1)) * vb
        t_a = torch.matmul(dE_db, Wh)
        vt_a = _mm2d(v_dE_db, Wh)
        dE_da = t_a * sp_a
        v_dE_da = vt_a * sp_a.unsqueeze(1) + (t_a * spp_a).unsqueeze(1) * va

        grad_sc = float(grad_scale) * torch.matmul(dE_da, Wz)
        v_grad_sc = float(grad_scale) * _mm2d(v_dE_da, Wz)

        if stage_mode == "unconstrained_1step":
            z_next = z - alpha_k * grad_sc
            vz_next = vz - alpha_k * v_grad_sc
        else:
            g_tan, vg_tan = _proj_tangent_jvp(grad_sc, v_grad_sc, z, vz)
            g_safe, vg_safe = _soft_bound_jvp(g_tan, vg_tan)
            z_raw = z - alpha_k * g_safe
            vz_raw = vz - alpha_k * vg_safe
            z_next, _, vz_next, _ = _rms_norm_jvp(z_raw, vz_raw)

        if k == n_steps - 1:
            denom = torch.linalg.norm(z, dim=-1).clamp_min(1e-6)
            last_step_norm = torch.linalg.norm(z_next - z, dim=-1) / denom
        z, vz = z_next, vz_next

    assert e0 is not None
    e_final = net.forward_energy(z, u_hat)
    r_ebr = last_step_norm
    p_conv = torch.sigmoid((mod.delta_conv - r_ebr) / mod.kappa)
    cos_shift = (z * z0).mean(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta_graft = torch.acos(cos_shift)
    stats = {
        "e0": e0,
        "e_final": e_final,
        "delta_e": e_final - e0,
        "r_ebr": r_ebr,
        "p_conv": p_conv,
        "theta_graft": theta_graft,
    }

    if stage_mode in ("unconstrained_1step", "spherical_1step", "spherical_kstep"):
        return z, vz, stats

    if gate_override is not None:
        gate = gate_override
    elif stage_mode == "isotropic_gate":
        mean_abs = torch.tanh(mod.gamma_gate).abs().mean()
        gate = torch.full_like(mod.gamma_gate, float(mean_abs.item()))
    else:
        gate = torch.tanh(mod.gamma_gate)

    out = h + gate * r1 * (z - z0)
    v_out = V + gate.view(1, 1, -1) * (vr1 * (z - z0).unsqueeze(1) + r1.unsqueeze(1) * (vz - vz0))
    return out, v_out, stats


@torch.no_grad()
def compute_projected_jacobians(
    arm: str,
    mod: torch.nn.Module,
    h: torch.Tensor,
    u_hat: torch.Tensor,
    U_basis: torch.Tensor,
    *,
    grad_scale: float = 3072.0,
    stage_mode: str = "full_gated",
    ungated_mlp_core: bool = False,
    batch_size: int = 25,
) -> tuple[np.ndarray, torch.Tensor, dict[str, np.ndarray]]:
    """Compute exact projected Jacobian J(h) = U^T DF(h) U for every sample in `h`.

    Returns:
        J: (N, K, K) float64 array
        h_out: (N, D) tensor F(h)
        extra_stats: dict of per-sample numpy arrays (for EBR: e0, e_final, delta_e, r_ebr, p_conv, theta_graft)
    """
    N = int(h.shape[0])
    K = int(U_basis.shape[1])
    J = np.zeros((N, K, K), dtype=np.float64)
    h_out_chunks: list[torch.Tensor] = []
    extra_lists: dict[str, list[np.ndarray]] = {}

    mod_dtype = next(mod.parameters()).dtype
    h_use = h.to(mod_dtype)
    u_use = u_hat.to(mod_dtype)
    U_use = U_basis.to(mod_dtype)
    Ut = U_use.T  # (K, D)
    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        hb = h_use[start:end]
        ub = u_use[start:end]
        Vb = Ut.unsqueeze(0).expand(end - start, -1, -1)
        if arm == "arm1_ordinary_interpass_mlp":
            assert isinstance(mod, OrdinaryInterPassMLP)
            ob, jvb = exact_mlp_forward_and_jvp(
                mod, hb, ub, Vb, ungated_sphere_core=ungated_mlp_core
            )
            st_b: dict[str, torch.Tensor] = {}
        else:
            assert isinstance(mod, InterPassEBRModule)
            ob, jvb, st_b = exact_ebr_forward_and_jvp(
                mod, hb, ub, Vb, grad_scale=grad_scale, stage_mode=stage_mode
            )
        # jvb: (B, K_in, D); _mm2d(jvb, U_use) -> (B, K_in, K_out); transpose(1,2) -> J[b, out, in]
        Jb = _mm2d(jvb, U_use).transpose(1, 2).cpu().numpy().astype(np.float64)
        J[start:end] = Jb
        h_out_chunks.append(ob.cpu())
        for sk, sv in st_b.items():
            extra_lists.setdefault(sk, []).append(sv.cpu().numpy().astype(np.float64))

    h_out = torch.cat(h_out_chunks, dim=0)
    extra = {sk: np.concatenate(sv, axis=0) for sk, sv in extra_lists.items()}
    return J, h_out, extra


# ---------------------------------------------------------------------------
# Question 1: Real Schur Non-Normality & Finite-Horizon Kreiss Overshoot (TGR #10)
# ---------------------------------------------------------------------------

def analyze_jacobian_batch(
    J_batch: np.ndarray,
    k_sub: int,
    *,
    horizon: int = KREISS_HORIZON,
) -> dict[str, np.ndarray]:
    """Compute exact per-play TGR #10 non-normal spectral & transient metrics on J[:k, :k]."""
    N = int(J_batch.shape[0])
    eye_k = np.eye(k_sub, dtype=np.float64)

    rho = np.zeros(N, dtype=np.float64)
    op_norm = np.zeros(N, dtype=np.float64)
    op_minus_rho = np.zeros(N, dtype=np.float64)
    henrici = np.zeros(N, dtype=np.float64)
    n_frob = np.zeros(N, dtype=np.float64)
    j_frob = np.zeros(N, dtype=np.float64)
    jd_frob = np.zeros(N, dtype=np.float64)
    rel_schur_shear = np.zeros(N, dtype=np.float64)
    rel_schur_shear_delta = np.zeros(N, dtype=np.float64)
    asym_delta = np.zeros(N, dtype=np.float64)
    max_Jt_norm = np.zeros(N, dtype=np.float64)
    argmax_t = np.zeros(N, dtype=np.float64)
    overshoot_clamped = np.zeros(N, dtype=np.float64)
    overshoot_rho = np.zeros(N, dtype=np.float64)
    contractive_flag = np.zeros(N, dtype=np.float64)
    contractive_amp_flag = np.zeros(N, dtype=np.float64)

    for i in range(N):
        M = J_batch[i, :k_sub, :k_sub]
        Md = M - eye_k
        T, _ = sp_linalg.schur(M, output="real")
        D = np.zeros_like(T)
        idx = 0
        while idx < k_sub:
            if idx + 1 < k_sub and abs(T[idx + 1, idx]) > 1e-10:
                D[idx : idx + 2, idx : idx + 2] = T[idx : idx + 2, idx : idx + 2]
                idx += 2
            else:
                D[idx, idx] = T[idx, idx]
                idx += 1
        Nmat = T - D

        eigvals = np.linalg.eigvals(M)
        r_i = float(np.max(np.abs(eigvals)))
        frob_sq = float(np.sum(M ** 2))
        eig_sq = float(np.sum(np.abs(eigvals) ** 2))
        hen_i = math.sqrt(max(0.0, frob_sq - eig_sq))
        nf_i = float(np.linalg.norm(Nmat, ord="fro"))
        mf_i = float(np.linalg.norm(M, ord="fro"))
        mdf_i = float(np.linalg.norm(Md, ord="fro"))
        asym_i = float(np.linalg.norm(Md - Md.T, ord="fro") / (2.0 * max(mdf_i, 1e-12)))

        cur = eye_k.copy()
        best_nrm = 0.0
        best_t = 1
        best_ov_c = 0.0
        best_ov_r = 0.0
        op1 = 0.0
        for t in range(1, horizon + 1):
            cur = cur @ M
            s0 = float(np.linalg.svd(cur, compute_uv=False)[0])
            if t == 1:
                op1 = s0
            if s0 > best_nrm:
                best_nrm = s0
                best_t = t
            ov_c = s0 / max(1.0, r_i ** t)
            ov_r = s0 / max(r_i ** t, 1e-3)
            if ov_c > best_ov_c:
                best_ov_c = ov_c
            if ov_r > best_ov_r:
                best_ov_r = ov_r

        rho[i] = r_i
        op_norm[i] = op1
        op_minus_rho[i] = op1 - r_i
        henrici[i] = hen_i
        n_frob[i] = nf_i
        j_frob[i] = mf_i
        jd_frob[i] = mdf_i
        rel_schur_shear[i] = nf_i / max(mf_i, 1e-12)
        rel_schur_shear_delta[i] = nf_i / max(mdf_i, 1e-12)
        asym_delta[i] = asym_i
        max_Jt_norm[i] = best_nrm
        argmax_t[i] = float(best_t)
        overshoot_clamped[i] = best_ov_c
        overshoot_rho[i] = best_ov_r
        contractive_flag[i] = 1.0 if r_i < 1.0 else 0.0
        contractive_amp_flag[i] = 1.0 if (r_i < 1.0 and best_nrm > 1.0) else 0.0

    return {
        "rho": rho,
        "op_norm": op_norm,
        "op_minus_rho": op_minus_rho,
        "henrici": henrici,
        "n_frob": n_frob,
        "j_frob": j_frob,
        "jd_frob": jd_frob,
        "rel_schur_shear": rel_schur_shear,
        "rel_schur_shear_delta": rel_schur_shear_delta,
        "asym_delta": asym_delta,
        "max_Jt_norm_1_12": max_Jt_norm,
        "argmax_t_1_12": argmax_t,
        "overshoot_clamped": overshoot_clamped,
        "overshoot_rho": overshoot_rho,
        "contractive_frac": contractive_flag,
        "contractive_amp_frac": contractive_amp_flag,
    }


def summarize_per_play_dict(d: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for k, v in d.items():
        arr = np.asarray(v, dtype=np.float64)
        out[k] = {
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr)), 6),
            "median": round(float(np.median(arr)), 6),
            "p95": round(float(np.quantile(arr, 0.95)), 6),
            "max": round(float(np.max(arr)), 6),
        }
    return out


# ---------------------------------------------------------------------------
# Question 2: Multi-Step Discrete p-Curvature & Iterated Orbits (BPD #459)
# ---------------------------------------------------------------------------

@torch.no_grad()
def analyze_multistep_orbits(
    arm: str,
    mod: torch.nn.Module,
    h0: torch.Tensor,
    u_hat: torch.Tensor,
    J32_batch: np.ndarray,
    U32: np.ndarray,
    *,
    grad_scale: float = 3072.0,
    steps: Sequence[int] = UNROLL_STEPS,
) -> dict[str, Any]:
    """Unroll F_arm for p = 1..max(steps) passes on real states, measuring exact ambient
    and chart discrete p-curvature Psi_p(h), orbit bulge, step contraction, and (for EBR)
    outer-gated vs inner-spherical vs isotropic-gated energy trajectories.
    """
    max_p = max(steps)
    N = int(h0.shape[0])
    eps = 1e-8
    mod_dtype = next(mod.parameters()).dtype
    h0 = h0.to(mod_dtype)
    u_hat = u_hat.to(mod_dtype)

    def _step_fn(x: torch.Tensor, v: torch.Tensor, *, stage_mode: str = "full_gated") -> tuple[torch.Tensor, torch.Tensor]:
        if arm == "arm1_ordinary_interpass_mlp":
            assert isinstance(mod, OrdinaryInterPassMLP)
            return exact_mlp_forward_and_jvp(mod, x, u_hat, v)
        assert isinstance(mod, InterPassEBRModule)
        o, vo, _ = exact_ebr_forward_and_jvp(mod, x, u_hat, v, grad_scale=grad_scale, stage_mode=stage_mode)
        return o, vo

    zero_v = torch.zeros((N, 1, h0.shape[1]), dtype=h0.dtype)
    hs: list[torch.Tensor] = [h0.clone()]
    cur = h0.clone()
    for _ in range(max_p):
        cur, _ = _step_fn(cur, zero_v)
        hs.append(cur)

    # Exact full-ambient linearization h_p^lin = h_0 + sum_{j=0}^{p-1} (DF(h_0))^j (F(h_0) - h_0)
    dh0 = hs[1] - hs[0]
    dh0_nrm = torch.linalg.norm(dh0, dim=-1)  # (N,)
    lin_sum = hs[0].clone()
    vj = dh0.clone()

    psi_amb_by_p: dict[int, np.ndarray] = {}
    psi_chart_by_p: dict[int, np.ndarray] = {}
    bulge_by_p: dict[int, np.ndarray] = {}
    drift_ratio_by_p: dict[int, np.ndarray] = {}
    step_contract_by_p: dict[int, np.ndarray] = {}

    # Chart-projected trajectory coords in U32
    h0_np = h0.numpy().astype(np.float64)
    dh0_chart = (hs[1].numpy().astype(np.float64) - h0_np) @ U32  # (N, 32)
    dh0_chart_nrm = np.linalg.norm(dh0_chart, axis=-1)
    lin_chart = np.zeros_like(dh0_chart)
    vj_chart = dh0_chart.copy()

    disps_from_0 = [torch.linalg.norm(hs[t] - hs[0], dim=-1).numpy().astype(np.float64) for t in range(1, max_p + 1)]
    step_norms = [torch.linalg.norm(hs[t] - hs[t - 1], dim=-1).numpy().astype(np.float64) for t in range(1, max_p + 1)]
    dh0_nrm_np = dh0_nrm.numpy().astype(np.float64)

    for p in range(1, max_p + 1):
        lin_sum = lin_sum + vj
        lin_chart = lin_chart + vj_chart

        if p in steps:
            err_amb = torch.linalg.norm(hs[p] - lin_sum, dim=-1).numpy().astype(np.float64)
            psi_amb_by_p[p] = err_amb / (dh0_nrm_np + eps)

            hp_delta_chart = (hs[p].numpy().astype(np.float64) - h0_np) @ U32
            err_chart = np.linalg.norm(hp_delta_chart - lin_chart, axis=-1)
            psi_chart_by_p[p] = err_chart / (dh0_chart_nrm + eps)

            max_disp = np.max(np.stack(disps_from_0[:p], axis=1), axis=1)
            bulge_by_p[p] = max_disp / (disps_from_0[p - 1] + eps)
            drift_ratio_by_p[p] = disps_from_0[p - 1] / (dh0_nrm_np + eps)
            step_contract_by_p[p] = step_norms[p - 1] / (step_norms[0] + eps)

        if p < max_p:
            _, vj_out = _step_fn(hs[0], vj.unsqueeze(1))
            vj = vj_out.squeeze(1)
            vj_chart = np.einsum("nij,nj->ni", J32_batch, vj_chart)

    out: dict[str, Any] = {
        "by_p": {
            str(p): {
                "psi_ambient_mean": round(float(np.mean(psi_amb_by_p[p])), 6),
                "psi_ambient_p95": round(float(np.quantile(psi_amb_by_p[p], 0.95)), 6),
                "psi_chart32_mean": round(float(np.mean(psi_chart_by_p[p])), 6),
                "orbit_bulge_mean": round(float(np.mean(bulge_by_p[p])), 6),
                "orbit_bulge_max": round(float(np.max(bulge_by_p[p])), 6),
                "drift_over_step1_mean": round(float(np.mean(drift_ratio_by_p[p])), 6),
                "step_contraction_mean": round(float(np.mean(step_contract_by_p[p])), 6),
                "disp_norm_mean": round(float(np.mean(disps_from_0[p - 1])), 6),
            }
            for p in steps
        },
        "_per_play": {
            "psi_amb_4": psi_amb_by_p[4],
            "psi_amb_8": psi_amb_by_p[8],
            "psi_chart32_8": psi_chart_by_p[8],
            "bulge_8": bulge_by_p[8],
            "step_contract_8": step_contract_by_p[8],
            "drift_ratio_8": drift_ratio_by_p[8],
        },
    }

    # For EBR arms: track outer gated energy trajectory vs inner spherical vs Stage-3 positive isotropic gate!
    if isinstance(mod, InterPassEBRModule):
        net = mod.energy_net
        # 1. Outer gated energy trajectory E(z_hat(h_t); u_hat) for t = 0..8
        e_outer = np.zeros((N, max_p + 1), dtype=np.float64)
        for t in range(max_p + 1):
            zt, _ = rms_normalize(hs[t])
            e_outer[:, t] = net.forward_energy(zt, u_hat).numpy().astype(np.float64)
        de_outer = np.diff(e_outer, axis=1)  # (N, 8)
        outer_mono_drop = np.all(de_outer < 0.0, axis=1)
        outer_rebound = e_outer[:, -1] > e_outer[:, 1]
        outer_worse_than_0 = e_outer[:, -1] > e_outer[:, 0]

        # 2. Inner ungated spherical single-step flow z^(0) -> z^(1) -> ... -> z^(8)
        z0, _ = rms_normalize(h0)
        z_cur = z0.clone()
        zs = [z0.clone()]
        e_inner = np.zeros((N, max_p + 1), dtype=np.float64)
        e_inner[:, 0] = net.forward_energy(z_cur, u_hat).numpy().astype(np.float64)
        alphas = F.softplus(mod.raw_step_sizes)
        for t in range(1, max_p + 1):
            _, g_eucl = net.energy_and_grad_analytic(z_cur, u_hat)
            g_sc = float(grad_scale) * g_eucl
            inner_dot = (g_sc * z_cur).mean(dim=-1, keepdim=True)
            g_tan = g_sc - inner_dot * z_cur
            g_safe = g_tan / torch.sqrt(g_tan.pow(2).mean(dim=-1, keepdim=True) + 1.0)
            z_raw = z_cur - alphas[min(t - 1, len(alphas) - 1)] * g_safe
            z_cur, _ = rms_normalize(z_raw)
            zs.append(z_cur)
            e_inner[:, t] = net.forward_energy(z_cur, u_hat).numpy().astype(np.float64)
        de_inner = np.diff(e_inner, axis=1)
        inner_mono_drop = np.all(de_inner < 0.0, axis=1)
        inner_rebound = e_inner[:, -1] > e_inner[:, 1]
        z_step1 = torch.linalg.norm(zs[1] - zs[0], dim=-1).numpy().astype(np.float64)
        z_step8 = torch.linalg.norm(zs[-1] - zs[-2], dim=-1).numpy().astype(np.float64)
        z_disp = np.stack([torch.linalg.norm(zs[t] - zs[0], dim=-1).numpy().astype(np.float64) for t in range(1, max_p + 1)], axis=1)
        inner_bulge8 = np.max(z_disp, axis=1) / (z_disp[:, -1] + eps)

        # 3. Stage-3 positive isotropic scalar-gated outer counterfactual h_0 -> h_tilde_1 .. h_tilde_8
        h_iso = h0.clone()
        hs_iso = [h0.clone()]
        e_iso = np.zeros((N, max_p + 1), dtype=np.float64)
        e_iso[:, 0] = e_outer[:, 0]
        for t in range(1, max_p + 1):
            h_iso, _ = _step_fn(h_iso, zero_v, stage_mode="isotropic_gate")
            hs_iso.append(h_iso)
            zt_i, _ = rms_normalize(h_iso)
            e_iso[:, t] = net.forward_energy(zt_i, u_hat).numpy().astype(np.float64)
        de_iso = np.diff(e_iso, axis=1)
        iso_mono_drop = np.all(de_iso < 0.0, axis=1)
        iso_rebound = e_iso[:, -1] > e_iso[:, 1]
        iso_s1 = torch.linalg.norm(hs_iso[1] - hs_iso[0], dim=-1).numpy().astype(np.float64)
        iso_s8 = torch.linalg.norm(hs_iso[-1] - hs_iso[-2], dim=-1).numpy().astype(np.float64)

        out["ebr_energy_dynamics"] = {
            "outer_gated": {
                "mean_e_t0_to_t8": [round(float(x), 6) for x in e_outer.mean(axis=0)],
                "delta_e_step1_mean": round(float(np.mean(e_outer[:, 1] - e_outer[:, 0])), 6),
                "delta_e_step8_mean": round(float(np.mean(e_outer[:, -1] - e_outer[:, 0])), 6),
                "monotone_drop_frac": round(float(np.mean(outer_mono_drop)), 6),
                "energy_rebound_t8_gt_t1_frac": round(float(np.mean(outer_rebound)), 6),
                "energy_climb_t8_gt_t0_frac": round(float(np.mean(outer_worse_than_0)), 6),
            },
            "inner_spherical_ungated": {
                "mean_e_t0_to_t8": [round(float(x), 6) for x in e_inner.mean(axis=0)],
                "delta_e_step1_mean": round(float(np.mean(e_inner[:, 1] - e_inner[:, 0])), 6),
                "delta_e_step8_mean": round(float(np.mean(e_inner[:, -1] - e_inner[:, 0])), 6),
                "monotone_drop_frac": round(float(np.mean(inner_mono_drop)), 6),
                "energy_rebound_t8_gt_t1_frac": round(float(np.mean(inner_rebound)), 6),
                "step_contraction_8_mean": round(float(np.mean(z_step8 / (z_step1 + eps))), 6),
                "orbit_bulge_8_mean": round(float(np.mean(inner_bulge8)), 6),
            },
            "stage3_positive_isotropic_gate": {
                "mean_e_t0_to_t8": [round(float(x), 6) for x in e_iso.mean(axis=0)],
                "delta_e_step1_mean": round(float(np.mean(e_iso[:, 1] - e_iso[:, 0])), 6),
                "delta_e_step8_mean": round(float(np.mean(e_iso[:, -1] - e_iso[:, 0])), 6),
                "monotone_drop_frac": round(float(np.mean(iso_mono_drop)), 6),
                "energy_rebound_t8_gt_t1_frac": round(float(np.mean(iso_rebound)), 6),
                "step_contraction_8_mean": round(float(np.mean(iso_s8 / (iso_s1 + eps))), 6),
            },
        }
        out["_per_play"]["outer_delta_e_8"] = e_outer[:, -1] - e_outer[:, 0]
        out["_per_play"]["outer_energy_rebound"] = e_outer[:, -1] - e_outer[:, 1]

    return out


# ---------------------------------------------------------------------------
# Question 3: Harder-Narasimhan Slopes, distAt, & Dark-Fiber Transfer (BPD #460)
# ---------------------------------------------------------------------------

def _intrinsic_mdl_height(energy: np.ndarray, alpha_ht: float = 0.05, scale_ht: float = 10.0) -> np.ndarray:
    """Strictly convex superadditive intrinsic height from BPD #460."""
    e = np.maximum(np.asarray(energy, dtype=np.float64), 0.0)
    return alpha_ht * e * np.log1p(e / scale_ht)


def _batch_hn_polygon_stats(energies: np.ndarray, height_penalties: np.ndarray) -> dict[str, np.ndarray]:
    vol = np.maximum(np.asarray(energies, dtype=np.float64), 0.0)
    ht = _intrinsic_mdl_height(vol) + height_penalties[None, :]
    deg = vol - ht
    k = deg.shape[1]
    sorted_slopes = np.sort(deg, axis=1)[:, ::-1]
    cum_deg = np.cumsum(sorted_slopes, axis=1)
    total_deg = cum_deg[:, -1]
    mu_max = sorted_slopes[:, 0]
    mu_min = sorted_slopes[:, -1]
    slope_gap = mu_max - mu_min
    chord = (np.arange(1, k + 1, dtype=np.float64)[None, :] / float(k)) * total_deg[:, None]
    concavity_excess = np.mean(np.maximum(cum_deg - chord, 0.0), axis=1)
    return {
        "mu_max": mu_max,
        "mu_min": mu_min,
        "slope_gap": slope_gap,
        "total_deg": total_deg,
        "concavity_excess": concavity_excess,
    }


def continuous_dist_at(A: np.ndarray, B: np.ndarray, tol: float = 1e-8) -> float:
    """Exact gauge-invariant Grassmannian subspace distance from BPD #460:
        distAt(X, Y) = rk(X) + rk(Y) - 2 * ||Q_X^T Q_Y||_F^2.
    Invariant under all O(d) gauge rotations and column permutations.
    """
    ux, sx, _ = np.linalg.svd(A, full_matrices=False)
    uy, sy, _ = np.linalg.svd(B, full_matrices=False)
    rx = int(np.sum(sx > tol * max(float(sx[0]) if len(sx) else 1.0, 1e-8)))
    ry = int(np.sum(sy > tol * max(float(sy[0]) if len(sy) else 1.0, 1e-8)))
    qx = ux[:, :rx]
    qy = uy[:, :ry]
    ov = float(np.sum((qx.T @ qy) ** 2)) if (rx > 0 and ry > 0) else 0.0
    return max(0.0, float(rx + ry) - 2.0 * ov)


@torch.no_grad()
def analyze_hn_and_dark_fiber(
    arm: str,
    mod: torch.nn.Module,
    h_v0: np.ndarray,
    h_v1: np.ndarray,
    h_v2: np.ndarray,
    h_grafted: np.ndarray,
    roots: np.ndarray,
    gt_label: np.ndarray,
    mu_v2_tr: np.ndarray,
    rms_v2_tr: float,
    U32: np.ndarray,
    U64: np.ndarray,
    eig_penalties_32: np.ndarray,
    lm_head_tf: np.ndarray,
    u_hat_t: torch.Tensor,
    *,
    grad_scale: float = 3072.0,
) -> dict[str, Any]:
    """Compute exact BPD #460 Arakelov degree shift, HN polygon shift, gauge-invariant
    `distAt`, and readout-direction vs dark-fiber energy transfer."""
    N, D = h_v2.shape
    eps = 1e-12
    dh = h_grafted - h_v2

    # 1. Ambient Arakelov volume / height / degree shift & oblique Pythagorean interference
    x_std = (h_v2 - mu_v2_tr[None, :]) / rms_v2_tr
    fx_std = (h_grafted - mu_v2_tr[None, :]) / rms_v2_tr
    dh_std = dh / rms_v2_tr

    vol_x = np.sum(x_std ** 2, axis=-1) / float(D)
    vol_fx = np.sum(fx_std ** 2, axis=-1) / float(D)
    vol_dh = np.sum(dh_std ** 2, axis=-1) / float(D)
    deg_x = vol_x - _intrinsic_mdl_height(vol_x)
    deg_fx = vol_fx - _intrinsic_mdl_height(vol_fx)
    delta_deg_amb = deg_fx - deg_x
    oblique_excess = np.abs(vol_fx - (vol_x + vol_dh)) / (vol_x + eps)

    # 2. Harder-Narasimhan polygon in train-fitted U32 chart
    zx = x_std @ U32
    zfx = fx_std @ U32
    ex = (zx ** 2) / (np.sum(zx ** 2, axis=-1, keepdims=True) + eps) * 32.0
    efx = (zfx ** 2) / (np.sum(zfx ** 2, axis=-1, keepdims=True) + eps) * 32.0
    hn_x = _batch_hn_polygon_stats(ex, eig_penalties_32)
    hn_fx = _batch_hn_polygon_stats(efx, eig_penalties_32)

    # 3. Gauge-invariant Grassmannian distAt (3 geometric levels)
    # 3a. Per-play rank-1 distAt(v2, F(v2)) = 2 * sin^2(angle)
    cos_v2_f = np.sum(h_v2 * h_grafted, axis=-1) / (
        np.linalg.norm(h_v2, axis=-1) * np.linalg.norm(h_grafted, axis=-1) + eps
    )
    cos_v2_f = np.clip(cos_v2_f, -1.0, 1.0)
    dist_at_rank1 = np.maximum(0.0, 2.0 * (1.0 - cos_v2_f ** 2))

    # 3b. Per-play 3-visit Pass-0 trajectory span distAt([v0, v1, v2], [v0, v1, F(v2)])
    dist_at_pass0_amb = np.zeros(N, dtype=np.float64)
    dist_at_pass0_u32 = np.zeros(N, dtype=np.float64)
    for i in range(N):
        A_amb = np.stack([h_v0[i], h_v1[i], h_v2[i]], axis=1)
        B_amb = np.stack([h_v0[i], h_v1[i], h_grafted[i]], axis=1)
        dist_at_pass0_amb[i] = continuous_dist_at(A_amb, B_amb)
        dist_at_pass0_u32[i] = continuous_dist_at(U32.T @ A_amb, U32.T @ B_amb)

    # 3c. Per-root 4-variant quad subspace distAt(X_quad, F(X_quad)) (100 independent roots)
    uniq_roots = np.unique(roots)
    dist_at_quad_amb = np.zeros(len(uniq_roots), dtype=np.float64)
    dist_at_quad_u32 = np.zeros(len(uniq_roots), dtype=np.float64)
    for ri, r_id in enumerate(uniq_roots):
        idx = np.flatnonzero(roots == r_id)
        X_q = h_v2[idx].T  # (3072, 4)
        Y_q = h_grafted[idx].T
        dist_at_quad_amb[ri] = continuous_dist_at(X_q, Y_q)
        dist_at_quad_u32[ri] = continuous_dist_at(U32.T @ X_q, U32.T @ Y_q)

    # 4. Readout-direction vs dark-fiber energy transfer (`frozen_readout_weights.npz`)
    w_diff = (lm_head_tf[0] - lm_head_tf[1]).astype(np.float64)
    w_unit = w_diff / (np.linalg.norm(w_diff) + eps)
    Q_tf, _ = np.linalg.qr(lm_head_tf.astype(np.float64).T)  # (3072, 2) orthonormal span of (w_True, w_False)

    dh_sq = np.sum(dh ** 2, axis=-1) + eps
    ro_1d_frac = ((dh @ w_unit) ** 2) / dh_sq
    ro_2d_frac = np.sum((dh @ Q_tf) ** 2, axis=-1) / dh_sq
    u64_frac = np.sum((dh @ U64) ** 2, axis=-1) / dh_sq
    dark_u64_perp_frac = 1.0 - u64_frac
    dark_ro_perp_frac = 1.0 - ro_2d_frac

    raw_margin_shift = dh @ w_diff
    abs_margin_shift = np.abs(raw_margin_shift)
    signed_gt_margin_shift = np.where(gt_label == 1, raw_margin_shift, -raw_margin_shift)

    # Exact JVP along unit readout direction w_unit: ||DF(h) w_unit||_2 and tangent cosine
    mod_dtype = next(mod.parameters()).dtype
    h_t = torch.from_numpy(h_v2).to(mod_dtype)
    u_ro = u_hat_t.to(mod_dtype)
    V_ro = torch.from_numpy(w_unit).to(mod_dtype).view(1, 1, -1).expand(N, -1, -1)
    if arm == "arm1_ordinary_interpass_mlp":
        assert isinstance(mod, OrdinaryInterPassMLP)
        _, jv_ro = exact_mlp_forward_and_jvp(mod, h_t, u_ro, V_ro)
    else:
        assert isinstance(mod, InterPassEBRModule)
        _, jv_ro, _ = exact_ebr_forward_and_jvp(mod, h_t, u_ro, V_ro, grad_scale=grad_scale)
    jv_ro_np = jv_ro.squeeze(1).cpu().numpy().astype(np.float64)
    ro_jvp_amp = np.linalg.norm(jv_ro_np, axis=-1)
    ro_jvp_self_proj = jv_ro_np @ w_unit  # <w_unit, DF(h) w_unit>

    rel_dh = np.linalg.norm(dh, axis=-1) / (np.linalg.norm(h_v2, axis=-1) + eps)

    return {
        "rel_delta_h_mean": round(float(np.mean(rel_dh)), 6),
        "arakelov_ambient": {
            "deg_x_mean": round(float(np.mean(deg_x)), 6),
            "deg_fx_mean": round(float(np.mean(deg_fx)), 6),
            "delta_deg_mean": round(float(np.mean(delta_deg_amb)), 6),
            "delta_deg_std": round(float(np.std(delta_deg_amb)), 6),
            "oblique_pythagorean_excess_mean": round(float(np.mean(oblique_excess)), 6),
        },
        "hn_polygon_u32": {
            "delta_mu_max_mean": round(float(np.mean(hn_fx["mu_max"] - hn_x["mu_max"])), 6),
            "delta_slope_gap_mean": round(float(np.mean(hn_fx["slope_gap"] - hn_x["slope_gap"])), 6),
            "delta_concavity_mean": round(float(np.mean(hn_fx["concavity_excess"] - hn_x["concavity_excess"])), 6),
            "delta_total_deg_mean": round(float(np.mean(hn_fx["total_deg"] - hn_x["total_deg"])), 6),
        },
        "dist_at": {
            "rank1_v2_vs_Fv2_mean": round(float(np.mean(dist_at_rank1)), 6),
            "rank1_v2_vs_Fv2_p95": round(float(np.quantile(dist_at_rank1, 0.95)), 6),
            "pass0_3visit_span_amb_mean": round(float(np.mean(dist_at_pass0_amb)), 6),
            "pass0_3visit_span_u32_mean": round(float(np.mean(dist_at_pass0_u32)), 6),
            "quad_4variant_amb_mean": round(float(np.mean(dist_at_quad_amb)), 6),
            "quad_4variant_u32_mean": round(float(np.mean(dist_at_quad_u32)), 6),
        },
        "dark_fiber_vs_readout": {
            "readout_1d_energy_frac_mean": round(float(np.mean(ro_1d_frac)), 6),
            "readout_1d_enrichment_vs_iso": round(float(np.mean(ro_1d_frac) * float(D)), 4),
            "readout_2d_tf_energy_frac_mean": round(float(np.mean(ro_2d_frac)), 6),
            "dark_readout_orth_energy_frac_mean": round(float(np.mean(dark_ro_perp_frac)), 6),
            "principal_u64_energy_frac_mean": round(float(np.mean(u64_frac)), 6),
            "dark_u64_perp_3008d_energy_frac_mean": round(float(np.mean(dark_u64_perp_frac)), 6),
            "direct_p1_abs_margin_shift_mean": round(float(np.mean(abs_margin_shift)), 6),
            "direct_p1_gt_aligned_margin_shift_mean": round(float(np.mean(signed_gt_margin_shift)), 6),
            "jvp_readout_norm_mean": round(float(np.mean(ro_jvp_amp)), 6),
            "jvp_readout_rayleigh_mean": round(float(np.mean(ro_jvp_self_proj)), 6),
        },
        "_per_play": {
            "rel_delta_h": rel_dh,
            "delta_deg_amb": delta_deg_amb,
            "oblique_excess": oblique_excess,
            "delta_hn_slope_gap": hn_fx["slope_gap"] - hn_x["slope_gap"],
            "delta_hn_concavity": hn_fx["concavity_excess"] - hn_x["concavity_excess"],
            "dist_at_rank1": dist_at_rank1,
            "dist_at_pass0_amb": dist_at_pass0_amb,
            "ro_1d_frac": ro_1d_frac,
            "dark_u64_perp_frac": dark_u64_perp_frac,
            "abs_margin_shift": abs_margin_shift,
            "ro_jvp_amp": ro_jvp_amp,
        },
    }


# ---------------------------------------------------------------------------
# Statistical Inference: Paired Root-Cluster Bootstrap + Wilcoxon + Holm-Bonferroni
# ---------------------------------------------------------------------------

def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda kv: kv[1])
    adj = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, max(running_max, (m - rank) * p))
        running_max = val
        adj[orig_idx] = val
    return adj


def binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_ord = s[order]
    ranks = np.empty_like(s, dtype=np.float64)
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and s_ord[j] == s_ord[i]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    u = float(np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0)
    return u / float(n_pos * n_neg)


def _group_slices(roots: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    r = np.asarray(roots)
    uniq = np.unique(r)
    return uniq, [np.flatnonzero(r == u) for u in uniq]


def _build_bootstrap_play_weights(
    idx_by_root: list[np.ndarray], n_obs: int, n_boot: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_r = len(idx_by_root)
    draws = rng.integers(0, n_r, size=(n_boot, n_r))
    W_root = np.zeros((n_boot, n_r), dtype=np.float64)
    rows = np.repeat(np.arange(n_boot), n_r)
    np.add.at(W_root, (rows, draws.ravel()), 1.0)
    W_play = np.zeros((n_boot, n_obs), dtype=np.float64)
    for ri, idxs in enumerate(idx_by_root):
        W_play[:, idxs] = W_root[:, ri : ri + 1]
    return W_play


def _boot_auroc_vectorized(y: np.ndarray, scores: np.ndarray, W_play: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(scores, kind="mergesort")
    s_ord = scores[order]
    y_ord = y[order]
    W_ord = W_play[:, order]
    n_obs = len(y)
    starts = np.r_[0, np.flatnonzero(np.diff(s_ord) != 0) + 1]
    if len(starts) == n_obs:
        W_pos = W_ord * y_ord[None, :]
        W_neg = W_ord * (1 - y_ord)[None, :]
        cum_neg_lt = np.cumsum(W_neg, axis=1) - W_neg
        num = np.sum(W_pos * (cum_neg_lt + 0.5 * W_neg), axis=1)
        tot_pos = np.sum(W_pos, axis=1)
        tot_neg = np.sum(W_neg, axis=1)
    else:
        W_pos_g = np.add.reduceat(W_ord * y_ord[None, :], starts, axis=1)
        W_neg_g = np.add.reduceat(W_ord * (1 - y_ord)[None, :], starts, axis=1)
        cum_neg_lt = np.cumsum(W_neg_g, axis=1) - W_neg_g
        num = np.sum(W_pos_g * (cum_neg_lt + 0.5 * W_neg_g), axis=1)
        tot_pos = np.sum(W_pos_g, axis=1)
        tot_neg = np.sum(W_neg_g, axis=1)
    valid = (tot_pos > 0.0) & (tot_neg > 0.0)
    auroc = np.where(valid, num / np.maximum(tot_pos * tot_neg, 1e-12), 0.5)
    return auroc, valid


def _safe_wilcoxon_p(diffs: np.ndarray) -> float:
    nz = diffs[np.abs(diffs) > 1e-12]
    if len(nz) < 2:
        return 1.0
    try:
        p = float(sp_stats.wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue)
        return p if math.isfinite(p) else 1.0
    except Exception:
        return 1.0


def paired_root_mean_contrasts(
    metrics_by_arm: dict[str, np.ndarray],
    roots: np.ndarray,
    contrasts: Sequence[tuple[str, str, str]],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> list[dict[str, Any]]:
    """Cluster-valid paired root bootstrap + Wilcoxon + Holm-Bonferroni on continuous per-play metrics."""
    uniq_r, idx_by_root = _group_slices(roots)
    n_r = len(uniq_r)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_r, size=(n_boot, n_r))

    rows: list[dict[str, Any]] = []
    p_boot_list: list[float] = []
    p_wilc_list: list[float] = []
    for cname, a_t, a_c in contrasts:
        vt = np.asarray(metrics_by_arm[a_t], dtype=np.float64)
        vc = np.asarray(metrics_by_arm[a_c], dtype=np.float64)
        diff_root = np.array([float(np.mean(vt[ix] - vc[ix])) for ix in idx_by_root], dtype=np.float64)
        obs_diff = float(np.mean(vt - vc))
        obs_ratio = float(np.mean(vt) / max(float(np.mean(vc)), 1e-12))
        boot_means = diff_root[draws].mean(axis=1)
        ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])
        p_boot = 2.0 * min(float(np.mean(boot_means <= 0.0)), float(np.mean(boot_means >= 0.0)))
        p_boot = min(1.0, max(p_boot, 1.0 / (n_boot + 1.0)))
        p_wilc = _safe_wilcoxon_p(diff_root)
        p_boot_list.append(p_boot)
        p_wilc_list.append(p_wilc)
        rows.append(
            {
                "contrast": cname,
                "treatment": a_t,
                "control": a_c,
                "treat_mean": round(float(np.mean(vt)), 6),
                "ctrl_mean": round(float(np.mean(vc)), 6),
                "delta_mean": round(obs_diff, 6),
                "ratio_treat_over_ctrl": round(obs_ratio, 4),
                "delta_ci95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
                "boot_p": round(p_boot, 6),
                "wilcoxon_p": round(p_wilc, 6),
                "root_pos_frac": round(float(np.mean(diff_root > 0.0)), 4),
            }
        )
    h_boot = holm_bonferroni(p_boot_list)
    h_wilc = holm_bonferroni(p_wilc_list)
    for i, row in enumerate(rows):
        row["holm_boot_p"] = round(float(h_boot[i]), 6)
        row["holm_wilcoxon_p"] = round(float(h_wilc[i]), 6)
        if row["delta_mean"] > 0 and row["delta_ci95"][0] > 0 and h_boot[i] < 0.05:
            row["verdict"] = "HIGHER_SIG"
        elif row["delta_mean"] < 0 and row["delta_ci95"][1] < 0 and h_boot[i] < 0.05:
            row["verdict"] = "LOWER_SIG"
        else:
            row["verdict"] = "NULL"
    return rows


def test_1d_diagnostic_auroc(
    y_true: np.ndarray,
    roots: np.ndarray,
    score_map: dict[str, np.ndarray],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED + 101,
) -> list[dict[str, Any]]:
    """Zero-shot 1D AUROC test vs 0.50 with 2,000 root-cluster bootstraps + Holm-Bonferroni."""
    y = np.asarray(y_true, dtype=np.int64)
    _, idx_by_root = _group_slices(roots)
    W_play = _build_bootstrap_play_weights(idx_by_root, len(y), n_boot, seed)

    rows: list[dict[str, Any]] = []
    p_list: list[float] = []
    for name, sc in score_map.items():
        s = np.asarray(sc, dtype=np.float64)
        obs = binary_auroc(y, s)
        auc_b, valid = _boot_auroc_vectorized(y, s, W_play)
        vb = auc_b[valid]
        ci_lo, ci_hi = np.quantile(vb, [0.025, 0.975])
        p_val = 2.0 * min(float(np.mean(vb <= 0.5)), float(np.mean(vb >= 0.5)))
        p_val = min(1.0, max(p_val, 1.0 / (len(vb) + 1.0)))
        p_list.append(p_val)
        rows.append(
            {
                "feature": name,
                "auroc": round(obs, 6),
                "auroc_ci95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
                "direction": "pos" if obs >= 0.5 else "neg",
                "abs_auc_from_chance": round(abs(obs - 0.5), 6),
                "boot_p": round(p_val, 6),
            }
        )
    h_p = holm_bonferroni(p_list)
    for i, r in enumerate(rows):
        r["holm_p"] = round(float(h_p[i]), 6)
        if r["holm_p"] < 0.05 and (r["auroc_ci95"][0] > 0.5 or r["auroc_ci95"][1] < 0.5):
            r["verdict"] = "SIG_PREDICTOR"
        else:
            r["verdict"] = "NULL"
    return rows


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def fit_eval_multivariate_probe(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    r_tr: np.ndarray,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    r_dev: np.ndarray,
    *,
    seed: int = BOOT_SEED + 303,
) -> dict[str, Any]:
    """Strictly train-fitted grouped-CV LogisticRegression evaluated out-of-sample on dev."""
    X64 = np.nan_to_num(np.asarray(X_tr, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    Xd64 = np.nan_to_num(np.asarray(X_dev, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y_i = np.asarray(y_tr, dtype=np.int64)
    yd_i = np.asarray(y_dev, dtype=np.int64)

    mu = X64.mean(axis=0, keepdims=True)
    sd = X64.std(axis=0, keepdims=True) + 1e-6
    uniq_g = np.unique(r_tr)
    n_folds = min(4, len(uniq_g))
    fold_ids = np.zeros(len(r_tr), dtype=np.int64)
    for fi, g in enumerate(uniq_g):
        fold_ids[r_tr == g] = fi % n_folds

    c_grid = (0.005, 0.02, 0.1, 0.5, 2.0)
    best_c = 0.1
    best_bce = float("inf")
    for c_val in c_grid:
        oof = np.zeros(len(y_i), dtype=np.float64)
        for f in range(n_folds):
            mv = fold_ids == f
            mt = ~mv
            mf = X64[mt].mean(axis=0, keepdims=True)
            sf = X64[mt].std(axis=0, keepdims=True) + 1e-6
            clf = LogisticRegression(C=float(c_val), solver="lbfgs", max_iter=600, random_state=seed)
            clf.fit(np.clip((X64[mt] - mf) / sf, -12.0, 12.0), y_i[mt])
            oof[mv] = np.clip((X64[mv] - mf) / sf, -12.0, 12.0) @ clf.coef_[0] + float(clf.intercept_[0])
        p_oof = _sigmoid(oof)
        bce = -float(np.mean(y_i * np.log(np.clip(p_oof, 1e-8, 1.0)) + (1 - y_i) * np.log(np.clip(1 - p_oof, 1e-8, 1.0))))
        if bce < best_bce:
            best_bce = bce
            best_c = float(c_val)

    Xs = np.clip((X64 - mu) / sd, -12.0, 12.0)
    Xds = np.clip((Xd64 - mu) / sd, -12.0, 12.0)
    clf_f = LogisticRegression(C=best_c, solver="lbfgs", max_iter=800, random_state=seed)
    clf_f.fit(Xs, y_i)
    probs = _sigmoid(Xds @ clf_f.coef_[0] + float(clf_f.intercept_[0]))
    brier = float(np.mean((probs - yd_i.astype(np.float64)) ** 2))
    return {
        "auroc": round(binary_auroc(yd_i, probs), 6),
        "one_minus_brier": round(1.0 - brier, 6),
        "best_c": best_c,
        "n_features": int(X64.shape[1]),
        "_probs": probs,
    }


def paired_probe_contrasts(
    y_dev: np.ndarray,
    r_dev: np.ndarray,
    probes: dict[str, dict[str, Any]],
    contrasts: Sequence[tuple[str, str, str]],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED + 505,
) -> list[dict[str, Any]]:
    y = np.asarray(y_dev, dtype=np.int64)
    _, idx_by_root = _group_slices(r_dev)
    W_play = _build_bootstrap_play_weights(idx_by_root, len(y), n_boot, seed)
    w_sum = W_play.sum(axis=1)

    needed = sorted({m for _, a, b in contrasts for m in (a, b)})
    cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    y_f = y.astype(np.float64)
    for m in needed:
        pm = probes[m]["_probs"]
        auc_b, valid_b = _boot_auroc_vectorized(y, pm, W_play)
        omb_b = 1.0 - (W_play @ ((pm - y_f) ** 2)) / w_sum
        cache[m] = (auc_b, omb_b, valid_b)

    rows: list[dict[str, Any]] = []
    p_auc_list: list[float] = []
    p_omb_list: list[float] = []
    for cname, mt, mc in contrasts:
        at, ot, vt = cache[mt]
        ac, oc, vc = cache[mc]
        v = vt & vc
        da = at[v] - ac[v]
        do = ot - oc
        da_obs = float(probes[mt]["auroc"] - probes[mc]["auroc"])
        do_obs = float(probes[mt]["one_minus_brier"] - probes[mc]["one_minus_brier"])
        a_lo, a_hi = np.quantile(da, [0.025, 0.975])
        o_lo, o_hi = np.quantile(do, [0.025, 0.975])
        pa = min(1.0, max(2.0 * min(float(np.mean(da <= 0.0)), float(np.mean(da >= 0.0))), 1.0 / (len(da) + 1.0)))
        # Per-root Wilcoxon on 1-Brier
        pt_b = (probes[mt]["_probs"] - y_f) ** 2
        pc_b = (probes[mc]["_probs"] - y_f) ** 2
        r_diff = np.array([float(np.mean(pc_b[ix] - pt_b[ix])) for ix in idx_by_root])
        po = _safe_wilcoxon_p(r_diff)
        p_auc_list.append(pa)
        p_omb_list.append(po)
        rows.append(
            {
                "contrast": cname,
                "treatment": mt,
                "control": mc,
                "delta_auroc": round(da_obs, 6),
                "delta_auroc_ci95": [round(float(a_lo), 6), round(float(a_hi), 6)],
                "boot_p_auroc": round(pa, 6),
                "delta_one_minus_brier": round(do_obs, 6),
                "delta_omb_ci95": [round(float(o_lo), 6), round(float(o_hi), 6)],
                "wilcoxon_p_omb": round(po, 6),
            }
        )
    ha = holm_bonferroni(p_auc_list)
    ho = holm_bonferroni(p_omb_list)
    for i, r in enumerate(rows):
        r["holm_p_auroc"] = round(float(ha[i]), 6)
        r["holm_p_omb"] = round(float(ho[i]), 6)
        if r["delta_auroc"] > 0 and r["delta_auroc_ci95"][0] > 0 and ha[i] < 0.05:
            r["verdict_auroc"] = "WIN"
        elif r["delta_auroc"] < 0 and r["delta_auroc_ci95"][1] < 0 and ha[i] < 0.05:
            r["verdict_auroc"] = "LOSS"
        else:
            r["verdict_auroc"] = "NULL"
    return rows


# ---------------------------------------------------------------------------
# Cross-Arm Task Correlation Helper
# ---------------------------------------------------------------------------

def compute_cross_arm_correlations(
    rows: list[dict[str, Any]],
    dyn_keys: Sequence[str],
    task_keys: Sequence[str],
) -> dict[str, dict[str, dict[str, float | None]]]:
    out: dict[str, dict[str, dict[str, float | None]]] = {}
    for dk in dyn_keys:
        out[dk] = {}
        x = np.array([float(r[dk]) for r in rows], dtype=np.float64)
        for tk in task_keys:
            y = np.array([float(r[tk]) for r in rows], dtype=np.float64)
            if np.std(x) < 1e-12 or np.std(y) < 1e-12 or len(x) < 3:
                out[dk][tk] = {"spearman_rho": None, "spearman_p": None, "pearson_r": None}
                continue
            sp = sp_stats.spearmanr(x, y)
            pr = sp_stats.pearsonr(x, y)
            out[dk][tk] = {
                "spearman_rho": round(float(sp.statistic), 4),
                "spearman_p": round(float(sp.pvalue), 4),
                "pearson_r": round(float(pr.statistic), 4),
            }
    return out


# ---------------------------------------------------------------------------
# Main End-to-End CPU-Only Audit
# ---------------------------------------------------------------------------

def run_full_audit(
    *,
    work_dir: Path,
    nb43_dir: Path,
    out_receipt: Path,
    torch_threads: int = 4,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty"
    assert not torch.cuda.is_initialized(), "GPU CUDA must NOT be initialized"
    torch.set_num_threads(torch_threads)

    ledger = PathAccessLedger()
    custody_audit = load_and_verify_sealed_exclusions(ledger)

    # Load strictly non-sealed nb43 train/dev trajectories & frozen readout weights
    f_tr = ledger.check_and_record(nb43_dir / "nb43_full_train_dev_train.npz", role="nb43_train")
    f_dv = ledger.check_and_record(nb43_dir / "nb43_full_train_dev_dev.npz", role="nb43_dev")
    f_ro = ledger.check_and_record(nb43_dir / "frozen_readout_weights.npz", role="nb43_frozen_readout")

    tr = np.load(f_tr)
    dv = np.load(f_dv)
    ro = np.load(f_ro)

    H_v2_tr = tr["H_6"][:, 2, :].astype(np.float64)  # (2000, 3072) p0_B22_norm
    H_v1_tr = tr["H_6"][:, 1, :].astype(np.float64)  # (2000, 3072) p0_B14
    H_v0_dv = dv["H_6"][:, 0, :].astype(np.float64)  # (400, 3072) p0_B07
    H_v1_dv = dv["H_6"][:, 1, :].astype(np.float64)  # (400, 3072) p0_B14
    H_v2_dv = dv["H_6"][:, 2, :].astype(np.float64)  # (400, 3072) p0_B22_norm
    H_pre0_dv = dv["H_pre"][:, 0, :].astype(np.float64)

    roots_tr = tr["root_idx"].astype(np.int64)
    roots_dv = dv["root_idx"].astype(np.int64)
    gt_tr = tr["gt_label"].astype(np.int64)
    gt_dv = dv["gt_label"].astype(np.int64)

    # Exact nb43 targets matching BEHOLDER-GLN-QUAL-01
    s_tr = np.where(gt_tr[:, None] == 1, tr["margins"], -tr["margins"]).astype(np.float64)
    s_dv = np.where(gt_dv[:, None] == 1, dv["margins"], -dv["margins"]).astype(np.float64)
    y_tf_tr = (s_tr[:, -1] <= 0.0).astype(np.int64)
    y_pc_tr = ((s_tr[:, 2] < 0.0) & (s_tr[:, -1] <= 0.0)).astype(np.int64)
    y_tf_dv = (s_dv[:, -1] <= 0.0).astype(np.int64)
    y_pc_dv = ((s_dv[:, 2] < 0.0) & (s_dv[:, -1] <= 0.0)).astype(np.int64)

    lm_head_tf = ro["lm_head_tf"].astype(np.float64)
    norm_weight = ro["norm_weight"].astype(np.float64)
    w_diff = lm_head_tf[0] - lm_head_tf[1]

    # Verify H_pre0 -> v2 RMSNorm consistency & v2 readout margin exactness
    h_pre0_normed = (H_pre0_dv / np.sqrt(np.mean(H_pre0_dv ** 2, axis=-1, keepdims=True) + 1e-6)) * norm_weight[None, :]
    pre_to_v2_corr = float(np.corrcoef(h_pre0_normed.ravel(), H_v2_dv.ravel())[0, 1])
    v2_margin_corr = float(np.corrcoef(H_v2_dv @ w_diff, dv["margins"][:, 2].astype(np.float64))[0, 1])
    assert v2_margin_corr > 0.9999, f"Readout parity check failed: {v2_margin_corr}"

    # Fit nested orthonormal top-k PCA tangent basis U64 STRICTLY on train v2 (p0_B22_norm)
    mu_v2_tr = H_v2_tr.mean(axis=0)
    H_v2_tr_c = H_v2_tr - mu_v2_tr[None, :]
    rms_v2_tr = float(np.sqrt(np.mean(H_v2_tr_c ** 2)) + 1e-8)
    _, S_tr, Vt_tr = np.linalg.svd(H_v2_tr_c / rms_v2_tr, full_matrices=False)
    U64 = Vt_tr[:64].T.copy()  # (3072, 64)
    U32 = U64[:, :32].copy()
    U16 = U64[:, :16].copy()
    assert float(np.max(np.abs(U64.T @ U64 - np.eye(64)))) < 1e-12

    var_tot = float(np.sum(S_tr ** 2))
    pca_var_explained = {
        str(k): round(float(np.sum(S_tr[:k] ** 2) / var_tot), 6) for k in K_SUBSPACES
    }
    lam_32 = (S_tr[:32] ** 2) / float(len(H_v2_tr))
    eig_penalties_32 = 0.02 * np.log1p(max(float(lam_32[0]), 1e-8) / np.maximum(lam_32, 1e-6))

    # Tensors for exact float64 evaluation on ALL 400 dev plays
    h_v2_dv_t = torch.from_numpy(H_v2_dv)
    u_v1_dv_t, _ = rms_normalize(torch.from_numpy(H_v1_dv))
    U64_t = torch.from_numpy(U64)

    # Tensors for train-only multivariate probe feature extraction (float32 for fast 2000-play J16)
    h_v2_tr_32 = torch.from_numpy(H_v2_tr.astype(np.float32))
    u_v1_tr_32, _ = rms_normalize(torch.from_numpy(H_v1_tr.astype(np.float32)))
    U16_32 = torch.from_numpy(U16.astype(np.float32))

    # Evaluate ALL 9 checkpoints!
    checkpoints_report: dict[str, Any] = {}
    per_play_store: dict[str, dict[str, np.ndarray]] = {}
    loaded_mods: dict[str, torch.nn.Module] = {}
    seen_sha_to_id: dict[str, str] = {}
    cross_arm_rows: list[dict[str, Any]] = []

    print("[NB-EBR-GLN-TRANSIENT-01] Auditing all 9 real BF16 checkpoints on CPU (400 dev plays / 100 roots)...", flush=True)

    for spec in CHECKPOINT_SPECS:
        t_ck0 = time.perf_counter()
        # Use float64 strictly for scale-starved Euclidean EBR (Henrici ~ 2e-5) so zero roundoff noise;
        # use float32 for active Riemannian EBR & MLP (Henrici >= 0.004, <1e-6 diff vs f64, ~8x faster!)
        use_f64 = (spec.regime_key == "all_euclid") and (spec.arm != "arm1_ordinary_interpass_mlp")
        ck_dtype = torch.float64 if use_f64 else torch.float32
        mod, meta, ckpt_sha = load_graft_checkpoint(spec, work_dir, ledger, dtype=ck_dtype)
        loaded_mods[spec.ckpt_id] = mod
        recorded = load_recorded_bf16_outcomes(spec, work_dir, ledger)
        assert ckpt_sha == recorded["expected_checkpoint_sha256"], (
            f"SHA mismatch for {spec.ckpt_id}: disk={ckpt_sha} vs receipt={recorded['expected_checkpoint_sha256']}"
        )

        duplicate_of = seen_sha_to_id.get(ckpt_sha)
        if duplicate_of is None:
            seen_sha_to_id[ckpt_sha] = spec.ckpt_id

        # Per-channel gate statistics
        g_vec = torch.tanh(mod.gamma_gate).cpu().numpy().astype(np.float64)
        gate_stats = {
            "mean": round(float(np.mean(g_vec)), 6),
            "std": round(float(np.std(g_vec)), 6),
            "rms": round(float(np.sqrt(np.mean(g_vec ** 2))), 6),
            "mean_abs": round(float(np.mean(np.abs(g_vec))), 6),
            "frac_positive": round(float(np.mean(g_vec > 0.0)), 4),
            "frac_negative": round(float(np.mean(g_vec < 0.0)), 4),
            "min": round(float(np.min(g_vec)), 6),
            "max": round(float(np.max(g_vec)), 6),
        }
        if isinstance(mod, InterPassEBRModule):
            gate_stats["ebr_step_sizes_alpha"] = [
                round(float(x), 5) for x in F.softplus(mod.raw_step_sizes).cpu().tolist()
            ]
            gate_stats["ebr_delta_conv"] = round(float(mod.delta_conv.item()), 5)

        # Q1: Exact J64 across ALL 400 dev plays (nested k = 16, 32, 64!)
        J64_dv, h_out_dv_t, ebr_stats_dv = compute_projected_jacobians(
            spec.arm,
            mod,
            h_v2_dv_t,
            u_v1_dv_t,
            U64_t,
            grad_scale=spec.grad_scale,
            batch_size=16,
        )
        h_out_dv = h_out_dv_t.numpy().astype(np.float64)

        jac_by_k: dict[str, Any] = {}
        jac_pp_by_k: dict[int, dict[str, np.ndarray]] = {}
        for k_sub in K_SUBSPACES:
            j_pp = analyze_jacobian_batch(J64_dv, k_sub, horizon=KREISS_HORIZON)
            jac_pp_by_k[k_sub] = j_pp
            jac_by_k[f"k{k_sub}"] = summarize_per_play_dict(j_pp)

        # Secondary Q1 check: Graft's OWN dark-fiber active tangent subspace W32 (fitted on train Delta_arm!)
        mod32 = _clone_module_float32(spec.arm, mod)
        with torch.no_grad():
            zero_v_tr = torch.zeros((len(h_v2_tr_32), 1, 3072), dtype=torch.float32)
            if spec.arm == "arm1_ordinary_interpass_mlp":
                assert isinstance(mod32, OrdinaryInterPassMLP)
                h_tr_out, _ = exact_mlp_forward_and_jvp(mod32, h_v2_tr_32, u_v1_tr_32, zero_v_tr)
            else:
                assert isinstance(mod32, InterPassEBRModule)
                h_tr_out, _, _ = exact_ebr_forward_and_jvp(mod32, h_v2_tr_32, u_v1_tr_32, zero_v_tr, grad_scale=spec.grad_scale)
            dh_tr_np = (h_tr_out - h_v2_tr_32).numpy().astype(np.float64)
            dh_tr_c = dh_tr_np - dh_tr_np.mean(axis=0, keepdims=True)
            _, _, Vt_w = np.linalg.svd(dh_tr_c, full_matrices=False)
            W32_t = torch.from_numpy(Vt_w[:32].T.copy())
        JW32_dv, _, _ = compute_projected_jacobians(
            spec.arm, mod, h_v2_dv_t, u_v1_dv_t, W32_t, grad_scale=spec.grad_scale, batch_size=16
        )
        jw32_summary = summarize_per_play_dict(analyze_jacobian_batch(JW32_dv, 32, horizon=KREISS_HORIZON))

        # Q2: Multi-step discrete p-curvature Psi_p & iterated orbits (p in 1,2,3,4,6,8)
        orbit_res = analyze_multistep_orbits(
            spec.arm,
            mod,
            h_v2_dv_t,
            u_v1_dv_t,
            J64_dv[:, :32, :32],
            U32,
            grad_scale=spec.grad_scale,
            steps=UNROLL_STEPS,
        )

        # Q3: Harder-Narasimhan slopes, Arakelov degree shift, distAt, dark-fiber vs readout
        hn_res = analyze_hn_and_dark_fiber(
            spec.arm,
            mod,
            H_v0_dv,
            H_v1_dv,
            H_v2_dv,
            h_out_dv,
            roots_dv,
            gt_dv,
            mu_v2_tr,
            rms_v2_tr,
            U32,
            U64,
            eig_penalties_32,
            lm_head_tf,
            u_v1_dv_t,
            grad_scale=spec.grad_scale,
        )

        # Q4a: Zero-shot 1D AUROC of per-play dynamics on nb43 dev terminal_failure & premature_convergence
        j32 = jac_pp_by_k[32]
        score_map_1d: dict[str, np.ndarray] = {
            "henrici_k32": j32["henrici"],
            "rel_schur_shear_k32": j32["rel_schur_shear"],
            "rel_schur_shear_delta_k32": j32["rel_schur_shear_delta"],
            "overshoot_clamped_k32": j32["overshoot_clamped"],
            "max_Jt_norm_k32": j32["max_Jt_norm_1_12"],
            "psi_ambient_p8": orbit_res["_per_play"]["psi_amb_8"],
            "dist_at_rank1": hn_res["_per_play"]["dist_at_rank1"],
            "delta_deg_amb": hn_res["_per_play"]["delta_deg_amb"],
        }
        if ebr_stats_dv:
            score_map_1d["ebr_r_ebr"] = ebr_stats_dv["r_ebr"]
            score_map_1d["ebr_neg_e_final"] = -ebr_stats_dv["e_final"]
            score_map_1d["ebr_delta_e"] = ebr_stats_dv["delta_e"]
            score_map_1d["ebr_theta_graft"] = ebr_stats_dv["theta_graft"]

        auroc_tf_1d = test_1d_diagnostic_auroc(y_tf_dv, roots_dv, score_map_1d, seed=BOOT_SEED + 101)
        auroc_pc_1d = test_1d_diagnostic_auroc(y_pc_dv, roots_dv, score_map_1d, seed=BOOT_SEED + 202)

        # Store per-play arrays for paired arm contrasts
        per_play_store[spec.ckpt_id] = {
            "rho_k32": j32["rho"],
            "op_norm_k32": j32["op_norm"],
            "henrici_k16": jac_pp_by_k[16]["henrici"],
            "henrici_k32": j32["henrici"],
            "henrici_k64": jac_pp_by_k[64]["henrici"],
            "rel_schur_shear_k32": j32["rel_schur_shear"],
            "rel_schur_shear_delta_k32": j32["rel_schur_shear_delta"],
            "asym_delta_k32": j32["asym_delta"],
            "max_Jt_norm_k32": j32["max_Jt_norm_1_12"],
            "overshoot_clamped_k32": j32["overshoot_clamped"],
            "psi_amb_8": orbit_res["_per_play"]["psi_amb_8"],
            "bulge_8": orbit_res["_per_play"]["bulge_8"],
            "dist_at_rank1": hn_res["_per_play"]["dist_at_rank1"],
            "dark_u64_perp_frac": hn_res["_per_play"]["dark_u64_perp_frac"],
        }

        dt_ck = time.perf_counter() - t_ck0
        ebr_summary = (
            {k: round(float(np.mean(v)), 6) for k, v in ebr_stats_dv.items()} if ebr_stats_dv else None
        )

        checkpoints_report[spec.ckpt_id] = {
            "ckpt_id": spec.ckpt_id,
            "regime_key": spec.regime_key,
            "regime_mode": spec.regime_mode,
            "arm": spec.arm,
            "grad_scale_evaluated": spec.grad_scale,
            "jvp_precision": "float64" if use_f64 else "float32",
            "duplicate_weights_of": duplicate_of,
            "checkpoint_meta": meta,
            "gate_and_param_stats": gate_stats,
            "recorded_bf16_outcomes": recorded,
            "nb43_dev_ebr_observables": ebr_summary,
            "q1_jacobian_pca_subspaces": jac_by_k,
            "q1_jacobian_active_dark_fiber_w32": jw32_summary,
            "q2_multistep_pcurvature_orbits": {k: v for k, v in orbit_res.items() if not k.startswith("_")},
            "q3_hn_distat_dark_fiber": {k: v for k, v in hn_res.items() if not k.startswith("_")},
            "q4_nb43_dev_1d_failure_auroc": {
                "terminal_failure": auroc_tf_1d,
                "premature_convergence": auroc_pc_1d,
            },
            "eval_seconds": round(dt_ck, 2),
        }

        cross_arm_rows.append(
            {
                "ckpt_id": spec.ckpt_id,
                "regime_key": spec.regime_key,
                "arm": spec.arm,
                "is_active_regime": spec.regime_key != "all_euclid" or spec.arm == "arm1_ordinary_interpass_mlp",
                "henrici_k32": jac_by_k["k32"]["henrici"]["mean"],
                "rel_schur_shear_k32": jac_by_k["k32"]["rel_schur_shear"]["mean"],
                "rel_schur_shear_delta_k32": jac_by_k["k32"]["rel_schur_shear_delta"]["mean"],
                "overshoot_clamped_k32": jac_by_k["k32"]["overshoot_clamped"]["mean"],
                "max_Jt_norm_k32": jac_by_k["k32"]["max_Jt_norm_1_12"]["mean"],
                "psi_amb_8": orbit_res["by_p"]["8"]["psi_ambient_mean"],
                "dist_at_rank1": hn_res["dist_at"]["rank1_v2_vs_Fv2_mean"],
                "dark_u64_perp_frac": hn_res["dark_fiber_vs_readout"]["dark_u64_perp_3008d_energy_frac_mean"],
                "dev_p2_free_acc": recorded["dev_p2_free_acc"],
                "dev_mean_nll": recorded["dev_mean_nll"],
                "dev_rewrite_both_ok": recorded["dev_rewrite_both_ok"],
                "dev_cal_brier": recorded["dev_cal_brier_native_conf"],
                "canary40_mean_kl": recorded["canary40_mean_kl_vs_base"],
                "canary40_max_kl": recorded["canary40_max_kl_vs_base"],
            }
        )

        print(
            f"  [{spec.ckpt_id:42s}] {dt_ck:5.1f}s | k32 rho={jac_by_k['k32']['rho']['mean']:.4f} "
            f"op2={jac_by_k['k32']['op_norm']['mean']:.4f} H={jac_by_k['k32']['henrici']['mean']:.5f} "
            f"rSh={jac_by_k['k32']['rel_schur_shear']['mean']:.5f} rShD={jac_by_k['k32']['rel_schur_shear_delta']['mean']:.4f} "
            f"ovC={jac_by_k['k32']['overshoot_clamped']['mean']:.4f} Psi8={orbit_res['by_p']['8']['psi_ambient_mean']:.4f}",
            flush=True,
        )

    # -----------------------------------------------------------------------
    # Paired Root-Cluster Arm Contrasts (2,000 bootstraps + Wilcoxon + Holm)
    # -----------------------------------------------------------------------
    arm_contrast_specs = [
        ("all_riem: arm2_ebr vs arm1_mlp", "all_riem__arm2_interpass_ebr", "all_riem__arm1_ordinary_interpass_mlp"),
        ("all_riem: arm2b_ebr_lm vs arm1_mlp", "all_riem__arm2b_ebr_lm_only", "all_riem__arm1_ordinary_interpass_mlp"),
        ("all_riem: arm2b_ebr_lm vs arm2_ebr", "all_riem__arm2b_ebr_lm_only", "all_riem__arm2_interpass_ebr"),
        ("ood_riem: arm2_ebr vs arm1_mlp", "ood_riem__arm2_interpass_ebr", "ood_riem__arm1_ordinary_interpass_mlp"),
        ("ood_riem: arm2b_ebr_lm vs arm1_mlp", "ood_riem__arm2b_ebr_lm_only", "ood_riem__arm1_ordinary_interpass_mlp"),
        ("ood_riem: arm2b_ebr_lm vs arm2_ebr", "ood_riem__arm2b_ebr_lm_only", "ood_riem__arm2_interpass_ebr"),
        ("all_euclid: arm2_ebr vs arm1_mlp", "all_euclid__arm2_interpass_ebr", "all_euclid__arm1_ordinary_interpass_mlp"),
        ("all_euclid: arm2b_ebr_lm vs arm1_mlp", "all_euclid__arm2b_ebr_lm_only", "all_euclid__arm1_ordinary_interpass_mlp"),
        ("riem_vs_euclid: arm2_ebr", "all_riem__arm2_interpass_ebr", "all_euclid__arm2_interpass_ebr"),
        ("riem_vs_euclid: arm2b_ebr_lm", "all_riem__arm2b_ebr_lm_only", "all_euclid__arm2b_ebr_lm_only"),
    ]
    paired_arm_contrasts: dict[str, list[dict[str, Any]]] = {}
    for m_key in (
        "henrici_k32",
        "rel_schur_shear_k32",
        "rel_schur_shear_delta_k32",
        "asym_delta_k32",
        "overshoot_clamped_k32",
        "max_Jt_norm_k32",
        "psi_amb_8",
        "dist_at_rank1",
    ):
        paired_arm_contrasts[m_key] = paired_root_mean_contrasts(
            {cid: per_play_store[cid][m_key] for cid in per_play_store},
            roots_dv,
            arm_contrast_specs,
            n_boot=N_BOOT,
            seed=BOOT_SEED + 700,
        )

    # -----------------------------------------------------------------------
    # Mechanistic 5-Stage Symmetry-Breaking Ablation (All 4 Riemannian EBR + 2 MLP)
    # -----------------------------------------------------------------------
    print("[NB-EBR-GLN-TRANSIENT-01] Running 5-stage symmetry-breaking ablation (400 dev plays, k=32)...", flush=True)
    U32_t = torch.from_numpy(U32)
    z0_dv_t, _ = rms_normalize(h_v2_dv_t)
    symmetry_ablation: dict[str, Any] = {}

    for ck_id in (
        "all_riem__arm2_interpass_ebr",
        "all_riem__arm2b_ebr_lm_only",
        "ood_riem__arm2_interpass_ebr",
        "ood_riem__arm2b_ebr_lm_only",
    ):
        mod = loaded_mods[ck_id]
        stages: dict[str, Any] = {}
        for st_name, inp_t in (
            ("unconstrained_1step", z0_dv_t),
            ("spherical_1step", z0_dv_t),
            ("spherical_kstep", z0_dv_t),
            ("isotropic_gate", h_v2_dv_t),
            ("full_gated", h_v2_dv_t),
        ):
            J_st, _, _ = compute_projected_jacobians(
                "arm2_interpass_ebr", mod, inp_t, u_v1_dv_t, U32_t, grad_scale=3072.0, stage_mode=st_name, batch_size=40
            )
            st_sum = summarize_per_play_dict(analyze_jacobian_batch(J_st, 32, horizon=KREISS_HORIZON))
            stages[st_name] = {
                k: st_sum[k]["mean"]
                for k in ("rho", "op_norm", "henrici", "rel_schur_shear", "rel_schur_shear_delta", "asym_delta", "max_Jt_norm_1_12", "overshoot_clamped", "contractive_frac")
            }
        symmetry_ablation[ck_id] = stages

    for ck_id in ("all_riem__arm1_ordinary_interpass_mlp", "ood_riem__arm1_ordinary_interpass_mlp"):
        mod = loaded_mods[ck_id]
        J_ung, _, _ = compute_projected_jacobians(
            "arm1_ordinary_interpass_mlp", mod, z0_dv_t, u_v1_dv_t, U32_t, ungated_mlp_core=True, batch_size=40
        )
        st_ung = summarize_per_play_dict(analyze_jacobian_batch(J_ung, 32, horizon=KREISS_HORIZON))
        symmetry_ablation[ck_id] = {
            "ungated_mlp_core": {
                k: st_ung[k]["mean"]
                for k in ("rho", "op_norm", "henrici", "rel_schur_shear", "rel_schur_shear_delta", "asym_delta", "max_Jt_norm_1_12", "overshoot_clamped", "contractive_frac")
            },
            "full_gated": {
                k: checkpoints_report[ck_id]["q1_jacobian_pca_subspaces"]["k32"][k]["mean"]
                for k in ("rho", "op_norm", "henrici", "rel_schur_shear", "rel_schur_shear_delta", "asym_delta", "max_Jt_norm_1_12", "overshoot_clamped", "contractive_frac")
            },
        }

    # Counterfactual scale check on all_euclid EBR weights (scale=1.0 trained vs scale=3072.0 uncalibrated)
    euclid_scale_cf: dict[str, Any] = {}
    for ck_id in ("all_euclid__arm2_interpass_ebr", "all_euclid__arm2b_ebr_lm_only"):
        mod32_cf = _clone_module_float32("arm2_interpass_ebr", loaded_mods[ck_id])
        J_cf, _, st_cf = compute_projected_jacobians(
            "arm2_interpass_ebr", mod32_cf, h_v2_dv_t, u_v1_dv_t, U32_t, grad_scale=3072.0, stage_mode="full_gated", batch_size=25
        )
        cf_sum = summarize_per_play_dict(analyze_jacobian_batch(J_cf, 32, horizon=KREISS_HORIZON))
        euclid_scale_cf[ck_id] = {
            "trained_scale_1_henrici": checkpoints_report[ck_id]["q1_jacobian_pca_subspaces"]["k32"]["henrici"]["mean"],
            "counterfactual_scale_3072_henrici": cf_sum["henrici"]["mean"],
            "counterfactual_scale_3072_overshoot": cf_sum["overshoot_clamped"]["mean"],
            "counterfactual_scale_3072_theta": round(float(np.mean(st_cf["theta_graft"])), 6),
        }

    # -----------------------------------------------------------------------
    # Context-Tap Robustness Check (h_mid = v1 vs 0.5*(v0+v1) vs v0 vs v2)
    # -----------------------------------------------------------------------
    print("[NB-EBR-GLN-TRANSIENT-01] Running Loop-0 context-tap sensitivity check...", flush=True)
    ctx_map = {
        "v1_p0_B14_primary": u_v1_dv_t,
        "mid_interp_0.5_v0_v1": rms_normalize(torch.from_numpy(0.5 * (H_v0_dv + H_v1_dv)))[0],
        "v0_p0_B07": rms_normalize(torch.from_numpy(H_v0_dv))[0],
        "v2_self_context": z0_dv_t,
    }
    context_sensitivity: dict[str, Any] = {}
    for ctx_name, u_ctx in ctx_map.items():
        context_sensitivity[ctx_name] = {}
        for ck_id in (
            "all_riem__arm1_ordinary_interpass_mlp",
            "all_riem__arm2_interpass_ebr",
            "all_riem__arm2b_ebr_lm_only",
        ):
            arm_c = checkpoints_report[ck_id]["arm"]
            J_c, _, _ = compute_projected_jacobians(
                arm_c, loaded_mods[ck_id], h_v2_dv_t[:80], u_ctx[:80], U32_t, grad_scale=3072.0, batch_size=40
            )
            sc = summarize_per_play_dict(analyze_jacobian_batch(J_c, 32, horizon=KREISS_HORIZON))
            context_sensitivity[ctx_name][arm_c] = {
                "henrici_k32": sc["henrici"]["mean"],
                "rel_schur_shear_k32": sc["rel_schur_shear"]["mean"],
                "overshoot_clamped_k32": sc["overshoot_clamped"]["mean"],
                "rho_k32": sc["rho"]["mean"],
            }

    # -----------------------------------------------------------------------
    # Question 4b: Strict Train-Fitted Multivariate Probe (500 train -> 100 dev roots)
    # -----------------------------------------------------------------------
    print("[NB-EBR-GLN-TRANSIENT-01] Running train->dev multivariate failure probes (2,000 root bootstraps)...", flush=True)
    Z_v2_tr = (H_v2_tr - mu_v2_tr[None, :]) / rms_v2_tr @ U16
    Z_v2_dv = (H_v2_dv - mu_v2_tr[None, :]) / rms_v2_tr @ U16
    X_base_tr = np.concatenate([Z_v2_tr, np.linalg.norm(H_v2_tr, axis=-1, keepdims=True)], axis=1)
    X_base_dv = np.concatenate([Z_v2_dv, np.linalg.norm(H_v2_dv, axis=-1, keepdims=True)], axis=1)

    # Extract lightweight per-play graft dynamical features (J16 + Psi_4 + distAt + EBR stats) on train (2000) & dev (400)
    probe_arms = (
        "all_riem__arm1_ordinary_interpass_mlp",
        "all_riem__arm2_interpass_ebr",
        "all_riem__arm2b_ebr_lm_only",
        "ood_riem__arm1_ordinary_interpass_mlp",
        "ood_riem__arm2_interpass_ebr",
        "ood_riem__arm2b_ebr_lm_only",
    )
    X_dyn_tr_map: dict[str, np.ndarray] = {}
    X_dyn_dv_map: dict[str, np.ndarray] = {}

    for ck_id in probe_arms:
        arm_p = checkpoints_report[ck_id]["arm"]
        mod32 = _clone_module_float32(arm_p, loaded_mods[ck_id])
        X_dyn_tr_map[ck_id] = _extract_fast_probe_dynamics(arm_p, mod32, h_v2_tr_32, u_v1_tr_32, U16_32, grad_scale=3072.0)
        X_dyn_dv_map[ck_id] = _extract_fast_probe_dynamics(
            arm_p,
            mod32,
            torch.from_numpy(H_v2_dv.astype(np.float32)),
            rms_normalize(torch.from_numpy(H_v1_dv.astype(np.float32)))[0],
            U16_32,
            grad_scale=3072.0,
        )

    multivariate_probes: dict[str, Any] = {}
    for target_name, y_tr_t, y_dv_t in (
        ("terminal_failure", y_tf_tr, y_tf_dv),
        ("premature_convergence", y_pc_tr, y_pc_dv),
    ):
        probes: dict[str, dict[str, Any]] = {}
        probes["BASE_PCA_V2"] = fit_eval_multivariate_probe(X_base_tr, y_tr_t, roots_tr, X_base_dv, y_dv_t, roots_dv)
        contrasts_p: list[tuple[str, str, str]] = []
        for ck_id in probe_arms:
            short = ck_id.replace("_ordinary_interpass_mlp", "_mlp").replace("_interpass_ebr", "_ebr").replace("_ebr_lm_only", "_ebr_lm")
            d_key = f"DYN_ONLY__{short}"
            c_key = f"BASE_PLUS_DYN__{short}"
            probes[d_key] = fit_eval_multivariate_probe(X_dyn_tr_map[ck_id], y_tr_t, roots_tr, X_dyn_dv_map[ck_id], y_dv_t, roots_dv)
            probes[c_key] = fit_eval_multivariate_probe(
                np.concatenate([X_base_tr, X_dyn_tr_map[ck_id]], axis=1),
                y_tr_t,
                roots_tr,
                np.concatenate([X_base_dv, X_dyn_dv_map[ck_id]], axis=1),
                y_dv_t,
                roots_dv,
            )
            contrasts_p.append((f"{c_key} vs BASE_PCA_V2", c_key, "BASE_PCA_V2"))
            contrasts_p.append((f"{d_key} vs BASE_PCA_V2", d_key, "BASE_PCA_V2"))

        multivariate_probes[target_name] = {
            "dev_n_plays": int(len(y_dv_t)),
            "dev_n_pos": int(np.sum(y_dv_t)),
            "dev_n_roots": int(len(np.unique(roots_dv))),
            "by_probe": {k: {pk: pv for pk, pv in v.items() if not pk.startswith("_")} for k, v in probes.items()},
            "paired_contrasts": paired_probe_contrasts(y_dv_t, roots_dv, probes, contrasts_p, n_boot=N_BOOT, seed=BOOT_SEED + 808),
        }

    # -----------------------------------------------------------------------
    # Cross-Arm Task Outcome Correlations (All 9 vs Active 6 Riemannian/MLP)
    # -----------------------------------------------------------------------
    dyn_corr_keys = ("henrici_k32", "rel_schur_shear_k32", "rel_schur_shear_delta_k32", "overshoot_clamped_k32", "psi_amb_8", "dist_at_rank1")
    task_corr_keys = ("dev_p2_free_acc", "dev_mean_nll", "dev_rewrite_both_ok", "dev_cal_brier", "canary40_mean_kl", "canary40_max_kl")
    active_6_rows = [r for r in cross_arm_rows if r["regime_key"] in ("all_riem", "ood_riem")]
    cross_arm_analysis = {
        "summary_table": cross_arm_rows,
        "correlations_all_9_checkpoints": compute_cross_arm_correlations(cross_arm_rows, dyn_corr_keys, task_corr_keys),
        "correlations_active_6_riem_and_mlp": compute_cross_arm_correlations(active_6_rows, dyn_corr_keys, task_corr_keys),
        "sample_size_disclosure": (
            "Cross-arm correlations span n=9 checkpoint entries (8 unique weight sets because all_euclid and all_riem share "
            "the exact same OrdinaryInterPassMLP checkpoint 8b402fc81e5a...) and n=6 active Riemannian/MLP checkpoints; "
            "these are exploratory structural associations, not causal regressions."
        ),
    }

    assert not torch.cuda.is_initialized(), "CUDA must remain uninitialized at end of audit"
    assert ledger.sealed_reads == 0, f"Sealed reserve violation: {ledger.sealed_reads}"

    wall_s = time.perf_counter() - t_start
    receipt = {
        "study_id": "NB-EBR-GLN-TRANSIENT-01",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "governance": {
            "device": "cpu",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
            "gpu_vram_mib": 0.0,
            "paid_compute_usd": 0.0,
            "protected_sealed_reserves_reads": int(ledger.sealed_reads),
            "custody_exclusions_verified": custody_audit,
            "n_audited_input_files": len(ledger.allowed_reads),
            "audited_input_files": ledger.allowed_reads,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "wall_seconds": round(wall_s, 2),
        },
        "data_contract": {
            "nb43_train_plays": int(len(H_v2_tr)),
            "nb43_train_roots": int(len(np.unique(roots_tr))),
            "nb43_dev_plays": int(len(H_v2_dv)),
            "nb43_dev_roots": int(len(np.unique(roots_dv))),
            "nb43_dev_terminal_failure_count": int(np.sum(y_tf_dv)),
            "nb43_dev_premature_convergence_count": int(np.sum(y_pc_dv)),
            "h_pre0_rmsnorm_to_v2_corr": round(pre_to_v2_corr, 6),
            "v2_frozen_readout_margin_corr": round(v2_margin_corr, 6),
            "train_v2_pca_variance_explained": pca_var_explained,
            "k_subspaces": list(K_SUBSPACES),
            "unroll_steps": list(UNROLL_STEPS),
            "kreiss_horizon": KREISS_HORIZON,
            "n_bootstrap": N_BOOT,
            "bootstrap_seed": BOOT_SEED,
        },
        "arm0_frozen_base_reference": {
            "map": "F_base(h) = h (exact identity)",
            "rho": 1.0,
            "op_norm": 1.0,
            "henrici": 0.0,
            "rel_schur_shear": 0.0,
            "overshoot_clamped": 1.0,
            "psi_ambient_all_p": 0.0,
            "dist_at_rank1": 0.0,
        },
        "checkpoints": checkpoints_report,
        "q1_paired_arm_contrasts_dev_100roots": paired_arm_contrasts,
        "q1_mechanistic_5stage_symmetry_ablation": symmetry_ablation,
        "q1_euclid_scale_counterfactual": euclid_scale_cf,
        "q1_context_tap_sensitivity_k32": context_sensitivity,
        "q4_cross_arm_task_outcome_analysis": cross_arm_analysis,
        "q4_nb43_dev_multivariate_failure_probes": multivariate_probes,
    }

    payload_text = json.dumps(receipt, indent=2, sort_keys=False)
    assert_hygiene_no_local_paths(payload_text)
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(payload_text + "\n", encoding="utf-8")
    print(f"[NB-EBR-GLN-TRANSIENT-01] Complete in {wall_s:.2f}s. Receipt written cleanly ({len(payload_text)} bytes).", flush=True)
    return receipt


def _clone_module_float32(arm: str, mod: torch.nn.Module) -> torch.nn.Module:
    if arm == "arm1_ordinary_interpass_mlp":
        assert isinstance(mod, OrdinaryInterPassMLP)
        m32: torch.nn.Module = OrdinaryInterPassMLP(d_model=mod.d_model, d_bottleneck=mod.d_bottleneck).float()
    else:
        assert isinstance(mod, InterPassEBRModule)
        m32 = InterPassEBRModule(d_model=mod.d_model, d_energy=mod.d_energy, num_steps=mod.num_steps).float()
    m32.load_state_dict({k: v.float() for k, v in mod.state_dict().items()})
    return m32.eval()


@torch.no_grad()
def _extract_fast_probe_dynamics(
    arm: str,
    mod32: torch.nn.Module,
    h_t: torch.Tensor,
    u_t: torch.Tensor,
    U16_32: torch.Tensor,
    *,
    grad_scale: float = 3072.0,
) -> np.ndarray:
    """Fast per-play graft dynamics feature extractor for train->dev multivariate probes."""
    J16, h1_t, ebr_st = compute_projected_jacobians(
        arm, mod32, h_t, u_t, U16_32, grad_scale=grad_scale, batch_size=64
    )
    j16 = analyze_jacobian_batch(J16, 16, horizon=8)

    # 4-step ambient discrete p-curvature Psi_4 & distAt
    N = int(h_t.shape[0])
    zero_v = torch.zeros((N, 1, h_t.shape[1]), dtype=torch.float32)

    def _s(x: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if arm == "arm1_ordinary_interpass_mlp":
            assert isinstance(mod32, OrdinaryInterPassMLP)
            return exact_mlp_forward_and_jvp(mod32, x, u_t, v)
        assert isinstance(mod32, InterPassEBRModule)
        o, vo, _ = exact_ebr_forward_and_jvp(mod32, x, u_t, v, grad_scale=grad_scale)
        return o, vo

    cur = h1_t.clone()
    for _ in range(3):
        cur, _ = _s(cur, zero_v)
    dh0 = h1_t - h_t
    lin = h_t + dh0
    vj = dh0.clone()
    for _ in range(3):
        _, vo = _s(h_t, vj.unsqueeze(1))
        vj = vo.squeeze(1)
        lin = lin + vj
    psi4 = (torch.linalg.norm(cur - lin, dim=-1) / (torch.linalg.norm(dh0, dim=-1) + 1e-8)).numpy().astype(np.float64)

    h0_np = h_t.numpy().astype(np.float64)
    h1_np = h1_t.numpy().astype(np.float64)
    cos_v = np.clip(
        np.sum(h0_np * h1_np, axis=-1) / (np.linalg.norm(h0_np, axis=-1) * np.linalg.norm(h1_np, axis=-1) + 1e-12),
        -1.0,
        1.0,
    )
    dist1 = np.maximum(0.0, 2.0 * (1.0 - cos_v ** 2))
    rel_dh = np.linalg.norm(h1_np - h0_np, axis=-1) / (np.linalg.norm(h0_np, axis=-1) + 1e-12)

    cols = [
        j16["rho"],
        j16["op_norm"],
        j16["henrici"],
        j16["rel_schur_shear"],
        j16["rel_schur_shear_delta"],
        j16["asym_delta"],
        j16["max_Jt_norm_1_12"],
        j16["overshoot_clamped"],
        psi4,
        dist1,
        rel_dh,
    ]
    if ebr_st:
        cols.extend([ebr_st["e0"], ebr_st["e_final"], ebr_st["delta_e"], ebr_st["r_ebr"], ebr_st["theta_graft"]])
    return np.column_stack(cols).astype(np.float64)


def main() -> None:
    p = argparse.ArgumentParser(description="NB-EBR-GLN-TRANSIENT-01 CPU-only audit")
    p.add_argument(
        "--work-dir",
        default=os.environ.get("NB_EBR_GRAFT_WORK_DIR", ""),
        help="Read-only directory containing run_bf16_all, run_bf16_all_riem, run_bf16_ood_riem",
    )
    p.add_argument(
        "--nb43-dir",
        default=os.environ.get("NB43_CACHE_DIR", str(REPO_ROOT.parent / "beholder_hive_02_cache" / "centipede" / "nb43")),
        help="Read-only directory containing nb43_full_train_dev_{train,dev}.npz and frozen_readout_weights.npz",
    )
    p.add_argument(
        "--out-receipt",
        default=str(REPO_ROOT / "research" / "nb_ebr_gln_transient_01" / "receipts" / "nb_ebr_gln_transient_01_receipt.json"),
        help="Output JSON receipt path",
    )
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if not args.work_dir:
        raise ValueError("Pass --work-dir or set NB_EBR_GRAFT_WORK_DIR")

    run_full_audit(
        work_dir=Path(args.work_dir),
        nb43_dir=Path(args.nb43_dir),
        out_receipt=Path(args.out_receipt),
        torch_threads=args.threads,
    )


if __name__ == "__main__":
    main()
