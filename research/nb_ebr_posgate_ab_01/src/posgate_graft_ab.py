#!/usr/bin/env python3
"""NB-EBR-POSGATE-AB-01: Surgical Positive-Gate A/B Evaluation on Frozen BF16 Nanbeige 4.3-3B.

Directly tests BPD #468's architectural fix on real frozen BF16 `Nanbeige/Nanbeige4.3-3B`
at exact matched `NB-EBR-GRAFT-01` hyperparameters (`seed=42`, `epochs=3`, `grad_accum=8`,
`d_energy=384`, `num_steps=3`, Riemannian Riesz scaling `d=3072`, `Muon+AdamW`, bias-corrected EMA):

  - Arm A (Control — Signed Per-Channel Diagonal, reused from NB-EBR-GRAFT-01):
        g_i = tanh(gamma_i) in (-1, 1), 3072 signed params.
  - Arm B1 (`pos_scalar` — Positive Isotropic Scalar Gate, #468's exact 1-line fix):
        g = tanh(p_eps(gamma)) in (0, 1), 1 scalar param broadcast across all 3072 channels.
  - Arm B2 (`pos_diag` — Positive Per-Channel Diagonal Gate):
        g_i = tanh(p_eps(gamma_i)) in (0, 1), 3072 strictly positive channel params.

where the cancellation-free smooth hyperbolic positive ramp
    p_eps(gamma) = 0.5 * (gamma + sqrt(gamma^2 + 4 * eps^2))   (eps = 2e-4)
satisfies:
  1. Strict positivity & boundedness: 0 < g(gamma) < 1 for ALL gamma in R (0% negative channels).
  2. Strict monotonicity & C^inf smoothness: dg/dgamma > 0 everywhere, dg/dgamma|_{gamma=0} = 0.5.
  3. Algebraic O(eps^2 / gamma^2) negative tail: immune to exponential dead-gate underflow in Adam.
  4. Zero offset / zero Adam budget theft: for gamma >= 0.01, g(gamma) matches tanh(gamma) to < 4e-6
     with unit slope ~ sech^2(gamma), preserving exact 1-to-1 matched optimization dynamics.
  5. Near-exact step-0 identity: at gamma = 0, g(0) = eps = 2e-4 (rel_dh ~ 1e-4, ~0.0 BF16 shift).

Supports two clean CLI modes:
  - `--mode train_bf16`: Train & evaluate the 6 positive-gate BF16 arms (`all_regimes` + `ood_n1n3_to_n4`)
    on local RTX 5080 (strictly launched via `vramorama run`), storing `.pt` checkpoints outside Git
    and writing path-scrubbed receipts.
  - `--mode audit_cpu`: Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0.0 MiB` VRAM,
    `not torch.cuda.is_initialized()`) full #468 dynamical audit across ALL 12 active checkpoints
    (6 baseline signed/MLP controls + 6 new positive-gate treatments) on all 400 real `nb43` `dev`
    plays (`100` independent roots, `2,000` paired root bootstraps + Wilcoxon + Holm-Bonferroni)
    and train->dev multivariate failure probes.
"""

from __future__ import annotations

import os
import sys

# Enforce strict CPU-only isolation BEFORE importing torch when running `--mode audit_cpu`.
if "--mode" in sys.argv:
    _m_idx = sys.argv.index("--mode")
    if _m_idx + 1 < len(sys.argv) and sys.argv[_m_idx + 1] == "audit_cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
        os.environ.setdefault("OMP_NUM_THREADS", "4")
        os.environ.setdefault("MKL_NUM_THREADS", "4")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

import argparse
import copy
import hashlib
import json
import math
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.nb_ebr_graft_01.src.graft_dataset import (  # noqa: E402
    EXPECTED_SEALED_CONFIRM_SHA256,
    FALSE_TOKEN_ID,
    RETENTION_CANARY_40,
    TRUE_TOKEN_ID,
    build_stagecraft_prefix_ids,
    encode_retention_canary_item,
    encode_stagecraft_play,
    load_stagecraft_graft_splits,
)
from research.nb_ebr_graft_01.src.nanbeige43_ebr_graft import (  # noqa: E402
    CoupledNanbeige43Graft,
    InterPassEBRModule,
    OrdinaryInterPassMLP,
    compute_ebr_graft_loss,
    project_tangent_rms_sphere,
    retract_rms_sphere,
    rms_normalize,
)
from research.nb_ebr_graft_01.src.train_eval_graft_5080 import (  # noqa: E402
    MuonAdamWOptimizer,
    _attach_platt_cal,
    _set_seed,
    evaluate_retention_canary,
    evaluate_stagecraft_split,
)

# ---------------------------------------------------------------------------
# Strict Governance & Hygiene Constants
# ---------------------------------------------------------------------------

STUDY_ID = "NB-EBR-POSGATE-AB-01"
GATE_MODES: tuple[str, ...] = ("signed_diag", "pos_scalar", "pos_diag")
POS_GATE_EPS: float = 2e-4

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


class SealedReserveViolationError(RuntimeError):
    """Raised immediately if any code attempts to access a sealed or confirm reserve."""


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


def sanitize_json_numbers(obj: Any) -> Any:
    """Recursively convert NaN/Inf floats to None for strict RFC-8259 JSON validity."""
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_numbers(v) for v in obj]
    return obj


class PathAccessLedger:
    """Mechanically audits every opened input file against sealed-reserve blocklists."""

    def __init__(self, extra_blocked_tokens: Sequence[str] = ()) -> None:
        self.blocked_tokens: tuple[str, ...] = tuple(
            sorted({t.lower() for t in (*PROTECTED_SEALED_RESERVES_13, *extra_blocked_tokens)})
        )
        self.allowed_reads: list[dict[str, str]] = []
        self.sealed_reads: int = 0

    def check_and_record(
        self, path: str | Path, *, role: str = "input", allow_exclusions_config: bool = False
    ) -> Path:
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
# Smooth Strictly-Positive Gate Parameterization & InterPassEBR Subclass
# ---------------------------------------------------------------------------


def smooth_positive_ramp(gamma: torch.Tensor, eps: float = POS_GATE_EPS) -> torch.Tensor:
    """Exact cancellation-free smooth positive ramp: 0.5 * (gamma + sqrt(gamma^2 + 4*eps^2)).

    Strictly positive (> 0), strictly increasing (derivative > 0), C^inf smooth everywhere,
    matches `max(gamma, 0)` asymptotically with algebraic O(eps^2 / gamma^2) negative tail,
    and evaluates to `eps` with slope `0.5` at `gamma = 0`.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}")
    eps2_x4 = 4.0 * float(eps) * float(eps)
    eps2_x2 = 2.0 * float(eps) * float(eps)
    rad = torch.sqrt(gamma * gamma + eps2_x4)
    pos_branch = 0.5 * (gamma + rad)
    neg_branch = eps2_x2 / (rad - gamma).clamp_min(1e-30)
    return torch.where(gamma >= 0.0, pos_branch, neg_branch)


def compute_gate_tensor(
    gamma: torch.Tensor,
    gate_mode: str,
    d_model: int,
    eps: float = POS_GATE_EPS,
) -> torch.Tensor:
    """Map raw parameter `gamma` to effective `(d_model,)` residual gate tensor."""
    if gate_mode == "signed_diag":
        if gamma.shape != (d_model,):
            raise ValueError(f"signed_diag expects gamma shape ({d_model},), got {tuple(gamma.shape)}")
        return torch.tanh(gamma)
    if gate_mode == "pos_scalar":
        if gamma.shape != (1,):
            raise ValueError(f"pos_scalar expects gamma shape (1,), got {tuple(gamma.shape)}")
        return torch.tanh(smooth_positive_ramp(gamma, eps=eps)).expand(d_model)
    if gate_mode == "pos_diag":
        if gamma.shape != (d_model,):
            raise ValueError(f"pos_diag expects gamma shape ({d_model},), got {tuple(gamma.shape)}")
        return torch.tanh(smooth_positive_ramp(gamma, eps=eps))
    raise ValueError(f"Unknown gate_mode={gate_mode!r}; expected one of {GATE_MODES}")


class PosGateInterPassEBRModule(InterPassEBRModule):
    """Exact `InterPassEBRModule` with configurable gate parameterization (`signed_diag`, `pos_scalar`, `pos_diag`).

    All energy network weights, Riemannian Riesz scaling (`d_model`), tangent projection,
    soft-bounding, spherical retraction, step sizes, and verification head are bit-for-bit
    identical to `InterPassEBRModule`. Only the outer residual gate changes.
    """

    def __init__(
        self,
        d_model: int,
        d_energy: int = 384,
        num_steps: int = 3,
        step_size_init: float = 0.25,
        kappa: float = 0.05,
        grad_mode: str = "analytic",
        gate_mode: str = "pos_scalar",
        pos_gate_eps: float = POS_GATE_EPS,
    ) -> None:
        if gate_mode not in GATE_MODES:
            raise ValueError(f"Unknown gate_mode={gate_mode!r}; expected one of {GATE_MODES}")
        super().__init__(
            d_model=d_model,
            d_energy=d_energy,
            num_steps=num_steps,
            step_size_init=step_size_init,
            kappa=kappa,
            grad_mode=grad_mode,
        )
        self.gate_mode = gate_mode
        self.pos_gate_eps = float(pos_gate_eps)
        if gate_mode == "pos_scalar":
            # Replace (d_model,) vector with single scalar parameter (zero-initialized -> g(0)=eps)
            self.gamma_gate = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def effective_gate(self) -> torch.Tensor:
        return compute_gate_tensor(
            self.gamma_gate,
            self.gate_mode,
            self.d_model,
            eps=self.pos_gate_eps,
        )

    def forward(
        self,
        h_1: torch.Tensor,
        h_mid: torch.Tensor,
        *,
        shuffle_context: bool = False,
        disable_gate: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        orig_dtype = h_1.dtype
        h1_f = h_1.float()
        hm_f = h_mid.float()
        if shuffle_context and hm_f.shape[0] > 1:
            hm_f = torch.roll(hm_f, shifts=1, dims=0)

        z0, r1 = rms_normalize(h1_f)
        u_hat, _ = rms_normalize(hm_f)

        z = z0
        e0: torch.Tensor | None = None
        last_step_norm = torch.zeros(h_1.shape[:-1], dtype=torch.float32, device=h_1.device)
        alphas = F.softplus(self.raw_step_sizes)

        for k in range(self.num_steps):
            e_k, grad_eucl = self._energy_and_grad(z, u_hat)
            if k == 0:
                e0 = e_k
            grad_riem = float(self.d_model) * grad_eucl
            g_tan = project_tangent_rms_sphere(grad_riem, z)
            g_scale = torch.sqrt(g_tan.pow(2).mean(dim=-1, keepdim=True) + 1.0)
            g_safe = g_tan / g_scale
            z_next = retract_rms_sphere(z, -alphas[k] * g_safe)
            if k == self.num_steps - 1:
                denom = torch.linalg.norm(z, dim=-1).clamp_min(1e-6)
                last_step_norm = torch.linalg.norm(z_next - z, dim=-1) / denom
            z = z_next

        assert e0 is not None
        e_final = self.energy_net.forward_energy(z, u_hat)
        delta_e = e_final - e0
        r_ebr = last_step_norm
        p_conv = torch.sigmoid((self.delta_conv - r_ebr) / self.kappa)

        cos_shift = (z * z0).mean(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta_graft = torch.acos(cos_shift)
        log_r1 = torch.log(r1.squeeze(-1).clamp_min(1e-6))

        verif_feats = torch.stack([e0, e_final, delta_e, r_ebr, theta_graft, log_r1], dim=-1)
        verif_logit = self.verif_head(verif_feats).squeeze(-1)

        if disable_gate:
            delta_h = torch.zeros_like(h1_f)
        else:
            gate = self.effective_gate().float()
            delta_h = gate * r1 * (z - z0)

        h1_prime = h_1 + delta_h.to(orig_dtype)
        rel_dh = torch.linalg.norm(delta_h, dim=-1) / torch.linalg.norm(h1_f, dim=-1).clamp_min(1e-6)

        return h1_prime, {
            "e0": e0,
            "e_final": e_final,
            "delta_e": delta_e,
            "r_ebr": r_ebr,
            "p_conv": p_conv,
            "theta_graft": theta_graft,
            "rel_delta_h": rel_dh,
            "log_r1": log_r1,
            "verif_logit": verif_logit,
        }

    def gate_summary(self) -> dict[str, Any]:
        with torch.no_grad():
            g_eff = self.effective_gate().detach().cpu().double().numpy()
            g_raw = self.gamma_gate.detach().cpu().double().numpy()
            return {
                "gate_mode": self.gate_mode,
                "pos_gate_eps": self.pos_gate_eps,
                "gate_param_count": int(self.gamma_gate.numel()),
                "mean": round(float(np.mean(g_eff)), 6),
                "std": round(float(np.std(g_eff)), 6),
                "rms": round(float(np.sqrt(np.mean(g_eff ** 2))), 6),
                "mean_abs": round(float(np.mean(np.abs(g_eff))), 6),
                "frac_positive": round(float(np.mean(g_eff > 0.0)), 4),
                "frac_negative": round(float(np.mean(g_eff < 0.0)), 4),
                "min": round(float(np.min(g_eff)), 6),
                "max": round(float(np.max(g_eff)), 6),
                "raw_gamma_mean": round(float(np.mean(g_raw)), 6),
                "raw_gamma_min": round(float(np.min(g_raw)), 6),
                "raw_gamma_max": round(float(np.max(g_raw)), 6),
                "raw_gamma_frac_neg": round(float(np.mean(g_raw < 0.0)), 4),
                "ebr_step_sizes_alpha": [
                    round(float(x), 5) for x in F.softplus(self.raw_step_sizes).detach().cpu().tolist()
                ],
                "ebr_delta_conv": round(float(self.delta_conv.detach().item()), 5),
            }


def get_module_effective_gate(mod: nn.Module) -> torch.Tensor:
    """Return `(d_model,)` effective residual gate tensor for any graft module."""
    if isinstance(mod, PosGateInterPassEBRModule):
        return mod.effective_gate()
    if isinstance(mod, (InterPassEBRModule, OrdinaryInterPassMLP)):
        return torch.tanh(mod.gamma_gate)
    raise TypeError(f"Unsupported graft module type: {type(mod)}")


# ---------------------------------------------------------------------------
# A/B Arm Matrix Specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PosGateArmSpec:
    arm_key: str
    base_arm: str  # "arm2b_ebr_lm_only" or "arm2_interpass_ebr"
    gate_mode: str  # "pos_scalar" or "pos_diag"
    use_ebr_aux: bool


POSGATE_TRAIN_ARMS: tuple[PosGateArmSpec, ...] = (
    PosGateArmSpec(
        arm_key="arm2b_ebr_lm_only__pos_scalar",
        base_arm="arm2b_ebr_lm_only",
        gate_mode="pos_scalar",
        use_ebr_aux=False,
    ),
    PosGateArmSpec(
        arm_key="arm2b_ebr_lm_only__pos_diag",
        base_arm="arm2b_ebr_lm_only",
        gate_mode="pos_diag",
        use_ebr_aux=False,
    ),
    PosGateArmSpec(
        arm_key="arm2_interpass_ebr__pos_scalar",
        base_arm="arm2_interpass_ebr",
        gate_mode="pos_scalar",
        use_ebr_aux=True,
    ),
)

POSGATE_ARM_BY_KEY: dict[str, PosGateArmSpec] = {s.arm_key: s for s in POSGATE_TRAIN_ARMS}


def build_posgate_module(
    spec: PosGateArmSpec,
    *,
    d_model: int,
    d_energy: int = 384,
    num_steps: int = 3,
    grad_mode: str = "analytic",
    pos_gate_eps: float = POS_GATE_EPS,
) -> PosGateInterPassEBRModule:
    mod = PosGateInterPassEBRModule(
        d_model=d_model,
        d_energy=d_energy,
        num_steps=num_steps,
        grad_mode=grad_mode,
        gate_mode=spec.gate_mode,
        pos_gate_eps=pos_gate_eps,
    )
    mod.arm_id = spec.arm_key
    return mod


# ---------------------------------------------------------------------------
# Mode 1: BF16 RTX 5080 A/B Training & Evaluation (Exact Matched Hyperparams)
# ---------------------------------------------------------------------------


def run_train_bf16(
    *,
    model_dir: Path,
    out_dir: Path,
    baseline_work_dir: Path,
    repo_receipts_dir: Path,
    regimes: Sequence[str] = ("all_regimes", "ood_n1n3_to_n4"),
    arm_keys: Sequence[str] | None = None,
    epochs: int = 3,
    grad_accum: int = 8,
    d_energy: int = 384,
    num_steps: int = 3,
    lr_muon: float = 3e-3,
    lr_adam: float = 1.5e-3,
    weight_decay: float = 0.01,
    seed: int = 42,
    pos_gate_eps: float = POS_GATE_EPS,
) -> dict[str, Any]:
    assert torch.cuda.is_available(), "CUDA GPU required for --mode train_bf16"
    device = torch.device("cuda:0")
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_receipts_dir.mkdir(parents=True, exist_ok=True)

    # Custody verification BEFORE opening any model or data
    ledger = PathAccessLedger()
    custody_audit = load_and_verify_sealed_exclusions(ledger)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_start = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    assert tok.decode([TRUE_TOKEN_ID]) == "True" and tok.decode([FALSE_TOKEN_ID]) == "False"

    splits = load_stagecraft_graft_splits()
    assert splits["sealed_confirm_64_accessed"] is False
    assert splits["disjointness_audit"]["blc17_sealed_72_overlap"] == 0
    assert splits["sealed_confirm_64_sha256"] == EXPECTED_SEALED_CONFIRM_SHA256

    prefix_ids = build_stagecraft_prefix_ids(tok)
    canary_enc = [
        (c.canary_id, c.domain, *encode_retention_canary_item(tok, c)) for c in RETENTION_CANARY_40
    ]

    # Load cached arm0 base_canary_lps from baseline_work_dir (verified bit-exact across regimes!)
    base_lps_candidates = [
        baseline_work_dir / "run_bf16_all_riem" / f"base_canary_lps_all_regimes_seed{seed}.pt",
        baseline_work_dir / "run_bf16_ood_riem" / f"base_canary_lps_ood_n1n3_to_n4_seed{seed}.pt",
    ]
    base_canary_lps: list[torch.Tensor] | None = None
    base_canary_lps_sha: str | None = None
    for cand in base_lps_candidates:
        if cand.exists():
            ledger.check_and_record(cand, role="base_canary_lps_cache")
            base_canary_lps = torch.load(cand, map_location="cpu", weights_only=False)
            base_canary_lps_sha = sha256_file(cand)
            print(
                f"[{STUDY_ID}] Loaded cached arm0 base_canary_lps ({len(base_canary_lps)} items, sha={base_canary_lps_sha[:12]})",
                flush=True,
            )
            break

    # Load frozen unquantized BF16 Nanbeige/Nanbeige4.3-3B ONCE across all regimes & arms!
    t_load0 = time.perf_counter()
    base = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
    ).to(device)
    base.eval()
    for p_base in base.parameters():
        p_base.requires_grad_(False)
    load_s = time.perf_counter() - t_load0
    d_model = int(base.config.hidden_size)
    gpu_name = torch.cuda.get_device_name(device)
    print(
        f"[{STUDY_ID}] Loaded frozen BF16 Nanbeige4.3-3B in {load_s:.2f}s | d={d_model} | gpu={gpu_name}",
        flush=True,
    )

    # Fallback if cached base_canary_lps did not exist
    if base_canary_lps is None:
        from research.nb_ebr_graft_01.src.nanbeige43_ebr_graft import IdentityInterPassGraft

        _g0 = IdentityInterPassGraft(d_model=d_model).to(device)
        _w0 = CoupledNanbeige43Graft(base, _g0, freeze_backbone=True, checkpoint_loop1=False)
        _, base_canary_lps = evaluate_retention_canary(_w0, tok, canary_enc, device, None)
        cache_out = out_dir / f"base_canary_lps_seed{seed}.pt"
        torch.save(base_canary_lps, cache_out)
        base_canary_lps_sha = sha256_file(cache_out)

    selected_specs = (
        [POSGATE_ARM_BY_KEY[k] for k in arm_keys] if arm_keys else list(POSGATE_TRAIN_ARMS)
    )
    all_regime_receipts: dict[str, Any] = {}

    for regime_mode in regimes:
        if regime_mode not in ("all_regimes", "ood_n1n3_to_n4"):
            raise ValueError(f"Unsupported regime_mode={regime_mode!r}")

        reg_subdir = "run_bf16_all_posgate" if regime_mode == "all_regimes" else "run_bf16_ood_posgate"
        reg_dir = out_dir / reg_subdir
        ckpt_dir = reg_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        train_items = splits["train"]
        cal_items = splits["cal"]
        dev_items = splits["dev_unseen"]
        if regime_mode == "ood_n1n3_to_n4":
            train_items = [it for it in train_items if it.regime != "N4_independent_prose"]
            cal_items = [it for it in cal_items if it.regime != "N4_independent_prose"]
            dev_eval_items = [it for it in dev_items if it.regime == "N4_independent_prose"]
        else:
            dev_eval_items = dev_items

        train_enc = [encode_stagecraft_play(tok, prefix_ids, it) for it in train_items]
        cal_enc = [encode_stagecraft_play(tok, prefix_ids, it) for it in cal_items]
        dev_enc = [encode_stagecraft_play(tok, prefix_ids, it) for it in dev_eval_items]

        work_receipt_path = reg_dir / f"receipt_{regime_mode}_posgate_seed{seed}.json"
        repo_receipt_path = repo_receipts_dir / f"receipt_{regime_mode}_posgate_seed{seed}.json"

        if work_receipt_path.exists():
            results = json.loads(work_receipt_path.read_text(encoding="utf-8"))
            print(
                f"[{STUDY_ID}] Resuming {regime_mode} receipt with completed arms: {list(results['arms'].keys())}",
                flush=True,
            )
        else:
            results = {
                "study_id": STUDY_ID,
                "regime_mode": regime_mode,
                "quant": "bf16",
                "seed": seed,
                "epochs": epochs,
                "grad_accum": grad_accum,
                "d_energy": d_energy,
                "num_steps": num_steps,
                "lr_muon": lr_muon,
                "lr_adam": lr_adam,
                "weight_decay": weight_decay,
                "pos_gate_eps": pos_gate_eps,
                "gpu_name": gpu_name,
                "base_canary_lps_sha256": base_canary_lps_sha,
                "splits": {
                    "train_plays": len(train_items),
                    "cal_plays": len(cal_items),
                    "dev_plays": len(dev_eval_items),
                    "canary_items": len(canary_enc),
                    "sealed_confirm_64_accessed": False,
                    "sealed_confirm_64_sha256": splits["sealed_confirm_64_sha256"],
                    "blc17_sealed_72_overlap": splits["disjointness_audit"]["blc17_sealed_72_overlap"],
                },
                "custody_exclusions_verified": custody_audit,
                "paid_cloud_usd": 0.0,
                "arms": {},
            }

        print(
            f"[{STUDY_ID}] === REGIME {regime_mode} | train={len(train_items)} cal={len(cal_items)} "
            f"dev={len(dev_eval_items)} canary={len(canary_enc)} ===",
            flush=True,
        )

        for spec in selected_specs:
            if spec.arm_key in results["arms"]:
                print(f"[{STUDY_ID}] Skipping already-completed {regime_mode}/{spec.arm_key}", flush=True)
                continue

            _set_seed(seed)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            t_arm0 = time.perf_counter()

            graft_mod = build_posgate_module(
                spec,
                d_model=d_model,
                d_energy=d_energy,
                num_steps=num_steps,
                pos_gate_eps=pos_gate_eps,
            ).to(device)
            wrapped = CoupledNanbeige43Graft(base, graft_mod, freeze_backbone=True, checkpoint_loop1=True)

            # Verify near-exact step-0 identity parity vs frozen arm0 on real BF16 weights!
            wrapped.eval()
            with torch.no_grad():
                x_probe = torch.tensor([cal_enc[0][0]], dtype=torch.long, device=device)
                out_ref = wrapped(x_probe, use_cache=False, logits_to_keep=1, disable_gate=True)
                out_init = wrapped(x_probe, use_cache=False, logits_to_keep=1, disable_gate=False)
                step0_max_logit_diff = float((out_init.logits - out_ref.logits).abs().max().item())
                step0_tf_diff = float(
                    abs(
                        (out_init.logits[0, -1, TRUE_TOKEN_ID] - out_init.logits[0, -1, FALSE_TOKEN_ID]).item()
                        - (out_ref.logits[0, -1, TRUE_TOKEN_ID] - out_ref.logits[0, -1, FALSE_TOKEN_ID]).item()
                    )
                )
                step0_pred_match = bool(
                    int(out_init.logits[0, -1].argmax().item()) == int(out_ref.logits[0, -1].argmax().item())
                )
                step0_rel_dh = float(out_init.graft_stats["rel_delta_h"][0, -1].item())
            print(
                f"[{regime_mode}/{spec.arm_key}] Step-0 parity: max_logit_diff={step0_max_logit_diff:.6f} "
                f"tf_diff={step0_tf_diff:.6f} pred_match={step0_pred_match} rel_dh={step0_rel_dh:.6f}",
                flush=True,
            )

            ckpt_path = ckpt_dir / f"{spec.arm_key}_{regime_mode}_seed{seed}.pt"
            train_history: list[dict[str, Any]] = []
            best_cal_acc = -1.0
            best_cal_nll = float("inf")
            best_state: dict[str, torch.Tensor] | None = None
            best_epoch = 0

            if ckpt_path.exists():
                saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                best_epoch = int(saved.get("best_epoch", 0))
                train_history = list(saved.get("train_history", []))
                graft_mod.load_state_dict({k: v.to(device) for k, v in saved["state_dict"].items()})
                ckpt_sha = sha256_file(ckpt_path)
                print(
                    f"[{regime_mode}/{spec.arm_key}] Loaded existing checkpoint {ckpt_path.name} "
                    f"(best_epoch={best_epoch}, sha={ckpt_sha[:12]})",
                    flush=True,
                )
            else:
                opt = MuonAdamWOptimizer(
                    graft_mod,
                    lr_muon=lr_muon,
                    lr_adam=lr_adam,
                    weight_decay=weight_decay,
                )
                lam_conv = 0.25 if spec.use_ebr_aux else 0.0
                lam_energy = 0.20 if spec.use_ebr_aux else 0.0
                lam_verif = 0.25 if spec.use_ebr_aux else 0.0

                total_opt_steps = max(1, math.ceil(len(train_enc) / grad_accum) * epochs)
                warmup_steps = max(2, int(0.10 * total_opt_steps))
                opt_step_idx = 0

                for ep in range(1, epochs + 1):
                    wrapped.train()
                    wrapped.base_model.eval()
                    order = list(range(len(train_enc)))
                    random.Random(seed * 100 + ep).shuffle(order)

                    ep_loss = 0.0
                    ep_lm = 0.0
                    ep_ok = 0.0
                    opt.zero_grad()
                    accum_count = 0
                    t_ep0 = time.perf_counter()

                    for step_i, idx in enumerate(order, start=1):
                        ids_i, gold_i = train_enc[idx]
                        xi = torch.tensor([ids_i], dtype=torch.long, device=device)
                        yi = torch.tensor([gold_i], dtype=torch.long, device=device)

                        out = wrapped(xi, use_cache=False, logits_to_keep=1)
                        loss, m = compute_ebr_graft_loss(
                            logits_p2=out.logits,
                            target_ids=yi,
                            graft_stats=out.graft_stats,
                            lambda_conv=lam_conv,
                            lambda_energy=lam_energy,
                            lambda_verif=lam_verif,
                        )
                        (loss / grad_accum).backward()
                        ep_loss += m["loss_total"]
                        ep_lm += m["loss_lm"]
                        ep_ok += m["acc_p2"]
                        accum_count += 1

                        if accum_count == grad_accum or step_i == len(order):
                            torch.nn.utils.clip_grad_norm_(wrapped.trainable_parameters(), 1.0)
                            opt_step_idx += 1
                            if opt_step_idx <= warmup_steps:
                                lr_scale = opt_step_idx / warmup_steps
                            else:
                                prog = (opt_step_idx - warmup_steps) / max(1, total_opt_steps - warmup_steps)
                                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                            opt.step(graft_mod, lr_scale=lr_scale)
                            opt.zero_grad()
                            accum_count = 0

                    # Strict cal-only EMA epoch selection (never peek at dev_unseen!)
                    backup = opt.apply_ema(graft_mod)
                    cal_ep = evaluate_stagecraft_split(wrapped, cal_items, cal_enc, device)
                    g_ep_sum = graft_mod.gate_summary()
                    ema_snap = copy.deepcopy({k: v.detach().cpu() for k, v in graft_mod.state_dict().items()})
                    opt.restore(graft_mod, backup)

                    dt_ep = time.perf_counter() - t_ep0
                    ep_row = {
                        "epoch": ep,
                        "train_loss": round(ep_loss / len(order), 5),
                        "train_lm": round(ep_lm / len(order), 5),
                        "train_acc": round(ep_ok / len(order), 4),
                        "cal_p2_free_acc": cal_ep["p2_free_acc"],
                        "cal_mean_nll": cal_ep["mean_nll"],
                        "cal_rewrite_same": cal_ep["rewrite_same_outcome_rate"],
                        "cal_rel_dh": cal_ep["mean_rel_delta_h"],
                        "ema_gate_rms": g_ep_sum["rms"],
                        "ema_gate_min": g_ep_sum["min"],
                        "ema_gate_max": g_ep_sum["max"],
                        "epoch_s": round(dt_ep, 2),
                    }
                    train_history.append(ep_row)
                    print(
                        f"[{regime_mode}/{spec.arm_key}] ep {ep}/{epochs} train_lm={ep_row['train_lm']:.4f} "
                        f"train_acc={ep_row['train_acc']:.3f} | cal_acc={ep_row['cal_p2_free_acc']:.4f} "
                        f"cal_nll={ep_row['cal_mean_nll']:.4f} rel_dh={ep_row['cal_rel_dh']:.4f} "
                        f"gate_rms={ep_row['ema_gate_rms']:.4f} ({dt_ep:.1f}s)",
                        flush=True,
                    )
                    if (cal_ep["p2_free_acc"] > best_cal_acc) or (
                        cal_ep["p2_free_acc"] == best_cal_acc and cal_ep["mean_nll"] < best_cal_nll
                    ):
                        best_cal_acc = cal_ep["p2_free_acc"]
                        best_cal_nll = cal_ep["mean_nll"]
                        best_state = ema_snap
                        best_epoch = ep

                assert best_state is not None
                graft_mod.load_state_dict({k: v.to(device) for k, v in best_state.items()})
                torch.save(
                    {
                        "study_id": STUDY_ID,
                        "arm": spec.arm_key,
                        "base_arm": spec.base_arm,
                        "gate_mode": spec.gate_mode,
                        "pos_gate_eps": pos_gate_eps,
                        "regime_mode": regime_mode,
                        "seed": seed,
                        "best_epoch": best_epoch,
                        "d_model": d_model,
                        "d_energy": d_energy,
                        "num_steps": num_steps,
                        "train_history": train_history,
                        "state_dict": best_state,
                    },
                    ckpt_path,
                )
                ckpt_sha = sha256_file(ckpt_path)

            # Final evaluation on cal, dev_unseen, Platt calibration, retention canary 40, and causal ablations
            cal_eval = evaluate_stagecraft_split(wrapped, cal_items, cal_enc, device)
            dev_eval = evaluate_stagecraft_split(wrapped, dev_eval_items, dev_enc, device)
            platt_cal = _attach_platt_cal(cal_eval, dev_eval)
            canary_eval, _ = evaluate_retention_canary(wrapped, tok, canary_enc, device, base_canary_lps)
            ab_dg = evaluate_stagecraft_split(wrapped, dev_eval_items, dev_enc, device, disable_gate=True)
            ab_sh = evaluate_stagecraft_split(wrapped, dev_eval_items, dev_enc, device, shuffle_context_eval=True)

            peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024 * 1024)
            arm_s = time.perf_counter() - t_arm0

            gate_stats = graft_mod.gate_summary()
            assert gate_stats["frac_negative"] == 0.0, f"Positive gate violated positivity: {gate_stats}"
            assert gate_stats["min"] > 0.0, f"Positive gate min <= 0: {gate_stats}"

            cal_compact = {k: v for k, v in cal_eval.items() if k != "records"}
            dev_compact = {k: v for k, v in dev_eval.items() if k != "records"}

            results["arms"][spec.arm_key] = sanitize_json_numbers(
                {
                    "base_arm": spec.base_arm,
                    "gate_mode": spec.gate_mode,
                    "use_ebr_aux": spec.use_ebr_aux,
                    "trainable_params": wrapped.trainable_param_count(),
                    "best_epoch": best_epoch,
                    "wall_seconds": round(arm_s, 2),
                    "peak_vram_allocated_mib": round(peak_alloc_mib, 1),
                    "peak_vram_reserved_mib": round(peak_res_mib, 1),
                    "checkpoint_file": ckpt_path.name,
                    "checkpoint_sha256": ckpt_sha,
                    "step0_parity": {
                        "max_logit_diff": round(step0_max_logit_diff, 6),
                        "tf_margin_diff": round(step0_tf_diff, 6),
                        "pred_match_arm0": step0_pred_match,
                        "rel_delta_h": round(step0_rel_dh, 6),
                    },
                    "gate_stats": gate_stats,
                    "train_history": train_history,
                    "cal": cal_compact,
                    "dev_unseen": dev_compact,
                    "platt_calibrated": platt_cal,
                    "retention_canary_40": canary_eval,
                    "ablation_disable_gate": {
                        "p2_free_acc": ab_dg["p2_free_acc"],
                        "mean_nll": ab_dg["mean_nll"],
                        "rewrite_same_outcome_rate": ab_dg["rewrite_same_outcome_rate"],
                    },
                    "ablation_shuffle_context": {
                        "p2_free_acc": ab_sh["p2_free_acc"],
                        "mean_nll": ab_sh["mean_nll"],
                        "rewrite_same_outcome_rate": ab_sh["rewrite_same_outcome_rate"],
                    },
                }
            )

            print(
                f"[SUMMARY {regime_mode}/{spec.arm_key}] dev_p2={dev_compact['p2_free_acc']:.4f} "
                f"(nll={dev_compact['mean_nll']:.4f}, rew_both={dev_compact['rewrite_both_correct_rate']:.4f}) | "
                f"canary={canary_eval['exact_acc']:.4f} kl={canary_eval['mean_kl_vs_base']:.5f} | "
                f"gate_rms={gate_stats['rms']:.4f} (neg={gate_stats['frac_negative']:.1%}) | "
                f"vram={peak_alloc_mib:.0f}/{peak_res_mib:.0f} MiB ({arm_s:.1f}s)",
                flush=True,
            )

            # Save incremental scrubbed receipt after EVERY arm so zero progress is ever lost
            results["total_wall_seconds"] = round(time.perf_counter() - t_start, 2)
            results["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
            payload_text = json.dumps(sanitize_json_numbers(results), indent=2) + "\n"
            assert_hygiene_no_local_paths(payload_text)
            work_receipt_path.write_text(payload_text, encoding="utf-8")
            repo_receipt_path.write_text(payload_text, encoding="utf-8")

        all_regime_receipts[regime_mode] = results

    print(f"[{STUDY_ID}] BF16 A/B training & evaluation complete in {time.perf_counter() - t_start:.1f}s.", flush=True)
    return all_regime_receipts


# ---------------------------------------------------------------------------
# Mode 2: Exact #468 CPU-Only Dynamical Audit (All 12 Active Checkpoints)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditCheckpointSpec:
    ckpt_id: str
    regime_key: str  # "all_riem" or "ood_riem"
    regime_mode: str  # "all_regimes" or "ood_n1n3_to_n4"
    arm_type: str  # "arm1_ordinary_interpass_mlp", "arm2_interpass_ebr", "arm2b_ebr_lm_only"
    gate_mode: str  # "signed_diag", "pos_scalar", "pos_diag"
    source: str  # "baseline" or "posgate"
    run_subdir: str
    ckpt_filename: str
    receipt_filename: str
    receipt_arm_key: str


AUDIT_SPECS_12: tuple[AuditCheckpointSpec, ...] = (
    # --- all_riem: 3 Baseline Controls (NB-EBR-GRAFT-01) ---
    AuditCheckpointSpec(
        ckpt_id="all_riem__arm1_mlp__signed_diag",
        regime_key="all_riem",
        regime_mode="all_regimes",
        arm_type="arm1_ordinary_interpass_mlp",
        gate_mode="signed_diag",
        source="baseline",
        run_subdir="run_bf16_all_riem",
        ckpt_filename="arm1_ordinary_interpass_mlp_all_regimes_seed42.pt",
        receipt_filename="receipt_all_regimes_riem_seed42.json",
        receipt_arm_key="arm1_ordinary_interpass_mlp",
    ),
    AuditCheckpointSpec(
        ckpt_id="all_riem__arm2b_ebr_lm__signed_diag",
        regime_key="all_riem",
        regime_mode="all_regimes",
        arm_type="arm2b_ebr_lm_only",
        gate_mode="signed_diag",
        source="baseline",
        run_subdir="run_bf16_all_riem",
        ckpt_filename="arm2b_ebr_lm_only_all_regimes_seed42.pt",
        receipt_filename="receipt_all_regimes_riem_seed42.json",
        receipt_arm_key="arm2b_ebr_lm_only",
    ),
    AuditCheckpointSpec(
        ckpt_id="all_riem__arm2_ebr__signed_diag",
        regime_key="all_riem",
        regime_mode="all_regimes",
        arm_type="arm2_interpass_ebr",
        gate_mode="signed_diag",
        source="baseline",
        run_subdir="run_bf16_all_riem",
        ckpt_filename="arm2_interpass_ebr_all_regimes_seed42.pt",
        receipt_filename="receipt_all_regimes_riem_seed42.json",
        receipt_arm_key="arm2_interpass_ebr",
    ),
    # --- all_riem: 3 New Positive-Gate Treatments (NB-EBR-POSGATE-AB-01) ---
    AuditCheckpointSpec(
        ckpt_id="all_riem__arm2b_ebr_lm__pos_scalar",
        regime_key="all_riem",
        regime_mode="all_regimes",
        arm_type="arm2b_ebr_lm_only",
        gate_mode="pos_scalar",
        source="posgate",
        run_subdir="run_bf16_all_posgate",
        ckpt_filename="arm2b_ebr_lm_only__pos_scalar_all_regimes_seed42.pt",
        receipt_filename="receipt_all_regimes_posgate_seed42.json",
        receipt_arm_key="arm2b_ebr_lm_only__pos_scalar",
    ),
    AuditCheckpointSpec(
        ckpt_id="all_riem__arm2b_ebr_lm__pos_diag",
        regime_key="all_riem",
        regime_mode="all_regimes",
        arm_type="arm2b_ebr_lm_only",
        gate_mode="pos_diag",
        source="posgate",
        run_subdir="run_bf16_all_posgate",
        ckpt_filename="arm2b_ebr_lm_only__pos_diag_all_regimes_seed42.pt",
        receipt_filename="receipt_all_regimes_posgate_seed42.json",
        receipt_arm_key="arm2b_ebr_lm_only__pos_diag",
    ),
    AuditCheckpointSpec(
        ckpt_id="all_riem__arm2_ebr__pos_scalar",
        regime_key="all_riem",
        regime_mode="all_regimes",
        arm_type="arm2_interpass_ebr",
        gate_mode="pos_scalar",
        source="posgate",
        run_subdir="run_bf16_all_posgate",
        ckpt_filename="arm2_interpass_ebr__pos_scalar_all_regimes_seed42.pt",
        receipt_filename="receipt_all_regimes_posgate_seed42.json",
        receipt_arm_key="arm2_interpass_ebr__pos_scalar",
    ),
    # --- ood_riem: 3 Baseline Controls (NB-EBR-GRAFT-01) ---
    AuditCheckpointSpec(
        ckpt_id="ood_riem__arm1_mlp__signed_diag",
        regime_key="ood_riem",
        regime_mode="ood_n1n3_to_n4",
        arm_type="arm1_ordinary_interpass_mlp",
        gate_mode="signed_diag",
        source="baseline",
        run_subdir="run_bf16_ood_riem",
        ckpt_filename="arm1_ordinary_interpass_mlp_ood_n1n3_to_n4_seed42.pt",
        receipt_filename="receipt_ood_n1n3_to_n4_riem_seed42.json",
        receipt_arm_key="arm1_ordinary_interpass_mlp",
    ),
    AuditCheckpointSpec(
        ckpt_id="ood_riem__arm2b_ebr_lm__signed_diag",
        regime_key="ood_riem",
        regime_mode="ood_n1n3_to_n4",
        arm_type="arm2b_ebr_lm_only",
        gate_mode="signed_diag",
        source="baseline",
        run_subdir="run_bf16_ood_riem",
        ckpt_filename="arm2b_ebr_lm_only_ood_n1n3_to_n4_seed42.pt",
        receipt_filename="receipt_ood_n1n3_to_n4_riem_seed42.json",
        receipt_arm_key="arm2b_ebr_lm_only",
    ),
    AuditCheckpointSpec(
        ckpt_id="ood_riem__arm2_ebr__signed_diag",
        regime_key="ood_riem",
        regime_mode="ood_n1n3_to_n4",
        arm_type="arm2_interpass_ebr",
        gate_mode="signed_diag",
        source="baseline",
        run_subdir="run_bf16_ood_riem",
        ckpt_filename="arm2_interpass_ebr_ood_n1n3_to_n4_seed42.pt",
        receipt_filename="receipt_ood_n1n3_to_n4_riem_seed42.json",
        receipt_arm_key="arm2_interpass_ebr",
    ),
    # --- ood_riem: 3 New Positive-Gate Treatments (NB-EBR-POSGATE-AB-01) ---
    AuditCheckpointSpec(
        ckpt_id="ood_riem__arm2b_ebr_lm__pos_scalar",
        regime_key="ood_riem",
        regime_mode="ood_n1n3_to_n4",
        arm_type="arm2b_ebr_lm_only",
        gate_mode="pos_scalar",
        source="posgate",
        run_subdir="run_bf16_ood_posgate",
        ckpt_filename="arm2b_ebr_lm_only__pos_scalar_ood_n1n3_to_n4_seed42.pt",
        receipt_filename="receipt_ood_n1n3_to_n4_posgate_seed42.json",
        receipt_arm_key="arm2b_ebr_lm_only__pos_scalar",
    ),
    AuditCheckpointSpec(
        ckpt_id="ood_riem__arm2b_ebr_lm__pos_diag",
        regime_key="ood_riem",
        regime_mode="ood_n1n3_to_n4",
        arm_type="arm2b_ebr_lm_only",
        gate_mode="pos_diag",
        source="posgate",
        run_subdir="run_bf16_ood_posgate",
        ckpt_filename="arm2b_ebr_lm_only__pos_diag_ood_n1n3_to_n4_seed42.pt",
        receipt_filename="receipt_ood_n1n3_to_n4_posgate_seed42.json",
        receipt_arm_key="arm2b_ebr_lm_only__pos_diag",
    ),
    AuditCheckpointSpec(
        ckpt_id="ood_riem__arm2_ebr__pos_scalar",
        regime_key="ood_riem",
        regime_mode="ood_n1n3_to_n4",
        arm_type="arm2_interpass_ebr",
        gate_mode="pos_scalar",
        source="posgate",
        run_subdir="run_bf16_ood_posgate",
        ckpt_filename="arm2_interpass_ebr__pos_scalar_ood_n1n3_to_n4_seed42.pt",
        receipt_filename="receipt_ood_n1n3_to_n4_posgate_seed42.json",
        receipt_arm_key="arm2_interpass_ebr__pos_scalar",
    ),
)


def load_audit_checkpoint(
    spec: AuditCheckpointSpec,
    baseline_work_dir: Path,
    posgate_work_dir: Path,
    ledger: PathAccessLedger,
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[nn.Module, dict[str, Any], str]:
    root_dir = baseline_work_dir if spec.source == "baseline" else posgate_work_dir
    ckpt_path = root_dir / spec.run_subdir / "checkpoints" / spec.ckpt_filename
    ledger.check_and_record(ckpt_path, role=f"checkpoint:{spec.ckpt_id}")
    ckpt_sha = sha256_file(ckpt_path)
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    d_model = int(saved.get("d_model", 3072))

    if spec.arm_type == "arm1_ordinary_interpass_mlp":
        d_bot = int(saved["state_dict"]["down_z.weight"].shape[0])
        mod: nn.Module = OrdinaryInterPassMLP(d_model=d_model, d_bottleneck=d_bot)
    else:
        d_energy = int(saved.get("d_energy", 384))
        num_steps = int(saved.get("num_steps", 3))
        gate_mode = str(saved.get("gate_mode", spec.gate_mode))
        eps = float(saved.get("pos_gate_eps", POS_GATE_EPS))
        mod = PosGateInterPassEBRModule(
            d_model=d_model,
            d_energy=d_energy,
            num_steps=num_steps,
            gate_mode=gate_mode,
            pos_gate_eps=eps,
        )
        mod.arm_id = spec.ckpt_id

    mod.load_state_dict({k: v.to(dtype) for k, v in saved["state_dict"].items()})
    mod = mod.to(dtype).eval()
    for p in mod.parameters():
        p.requires_grad_(False)

    meta = {
        "best_epoch": int(saved.get("best_epoch", 0)),
        "d_model": d_model,
        "num_steps": int(saved.get("num_steps", 0)),
        "gate_mode": spec.gate_mode,
        "trainable_params": int(mod.exact_param_count()),
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
    }
    return mod, meta, ckpt_sha


def load_recorded_bf16_entry(
    spec: AuditCheckpointSpec,
    ledger: PathAccessLedger,
) -> dict[str, Any]:
    if spec.source == "baseline":
        rpath = REPO_ROOT / "research" / "nb_ebr_graft_01" / "receipts" / spec.receipt_filename
    else:
        rpath = REPO_ROOT / "research" / "nb_ebr_posgate_ab_01" / "receipts" / spec.receipt_filename
    ledger.check_and_record(rpath, role=f"receipt:{spec.ckpt_id}")
    data = json.loads(rpath.read_text(encoding="utf-8"))
    assert data["splits"]["sealed_confirm_64_accessed"] is False
    assert data["splits"]["blc17_sealed_72_overlap"] == 0
    assert data["splits"]["sealed_confirm_64_sha256"] == EXPECTED_SEALED_CONFIRM_SHA256

    arm_d = data["arms"][spec.receipt_arm_key]
    dev = arm_d["dev_unseen"]
    cal = arm_d["cal"]
    can = arm_d["retention_canary_40"]
    platt = arm_d["platt_calibrated"]

    def _clean(val: Any) -> float | None:
        if val is None:
            return None
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 6)

    n4_reg = dev.get("per_regime", {}).get("N4_independent_prose", {})
    return {
        "receipt_file": spec.receipt_filename,
        "expected_checkpoint_sha256": arm_d["checkpoint_sha256"],
        "trainable_params": int(arm_d["trainable_params"]),
        "best_epoch": int(arm_d["best_epoch"]),
        "dev_n_plays": int(dev["n_plays"]),
        "dev_p2_free_acc": float(dev["p2_free_acc"]),
        "dev_loop2_gain_pp": float(dev["loop2_gain_pp"]),
        "dev_mean_nll": float(dev["mean_nll"]),
        "dev_rewrite_both_ok": float(dev["rewrite_both_correct_rate"]),
        "dev_n4_acc": _clean(n4_reg.get("p2_free_acc")),
        "dev_n4_author_a_acc": _clean(n4_reg.get("orig_acc")),
        "dev_n4_author_b_acc": _clean(n4_reg.get("rew_acc")),
        "dev_cal_brier_native_conf": float(platt["native_conf"]["dev_cal_brier"]),
        "dev_cal_brier_raw_neg_e": _clean(platt.get("raw_neg_e", {}).get("dev_cal_brier")),
        "dev_raw_neg_e_auroc": _clean(dev["calibration_raw"]["raw_neg_e_auroc"]),
        "dev_p_conv_auroc": _clean(dev["calibration_raw"]["p_conv_auroc"]),
        "dev_verif_head_auroc": _clean(dev["calibration_raw"]["verif_head_auroc"]),
        "cal_raw_neg_e_auroc": _clean(cal["calibration_raw"]["raw_neg_e_auroc"]),
        "cal_p_conv_auroc": _clean(cal["calibration_raw"]["p_conv_auroc"]),
        "dev_mean_rel_delta_h": float(dev["mean_rel_delta_h"]),
        "dev_mean_theta_graft": float(dev["mean_theta_graft"]),
        "dev_mean_delta_e": float(dev["mean_delta_e"]),
        "canary40_exact_acc": float(can["exact_acc"]),
        "canary40_correct_count": int(can["correct_count"]),
        "canary40_mean_kl_vs_base": float(can["mean_kl_vs_base"]),
        "canary40_max_kl_vs_base": float(can["max_kl_vs_base"]),
        "canary40_mean_rel_delta_h": float(can["mean_rel_delta_h"]),
        "ablation_disable_gate_acc": float(arm_d["ablation_disable_gate"]["p2_free_acc"]),
        "ablation_shuffle_ctx_acc": float(arm_d["ablation_shuffle_context"]["p2_free_acc"]),
        "ablation_shuffle_ctx_nll": float(arm_d["ablation_shuffle_context"]["mean_nll"]),
    }


@torch.no_grad()
def exact_graft_forward_and_jvp(
    arm_type: str,
    mod: nn.Module,
    h: torch.Tensor,
    u_hat: torch.Tensor,
    V: torch.Tensor,
    *,
    grad_scale: float = 3072.0,
    stage_mode: str = "full_gated",
    ungated_mlp_core: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Unified exact analytic forward pass and batched JVP supporting all gate modes."""
    from research.nb_ebr_gln_transient_01.src.ebr_gln_transient_audit import (
        exact_ebr_forward_and_jvp,
        exact_mlp_forward_and_jvp,
    )

    if arm_type == "arm1_ordinary_interpass_mlp":
        assert isinstance(mod, OrdinaryInterPassMLP)
        out, v_out = exact_mlp_forward_and_jvp(mod, h, u_hat, V, ungated_sphere_core=ungated_mlp_core)
        return out, v_out, {}

    assert isinstance(mod, InterPassEBRModule)
    gate_ov: torch.Tensor | None = None
    if stage_mode == "full_gated":
        gate_ov = get_module_effective_gate(mod).to(dtype=h.dtype, device=h.device)
    return exact_ebr_forward_and_jvp(
        mod,
        h,
        u_hat,
        V,
        grad_scale=grad_scale,
        gate_override=gate_ov,
        stage_mode=stage_mode,
    )


@torch.no_grad()
def compute_projected_jacobians_posgate(
    arm_type: str,
    mod: nn.Module,
    h: torch.Tensor,
    u_hat: torch.Tensor,
    U_basis: torch.Tensor,
    *,
    grad_scale: float = 3072.0,
    stage_mode: str = "full_gated",
    batch_size: int = 16,
) -> tuple[np.ndarray, torch.Tensor, dict[str, np.ndarray]]:
    from research.nb_ebr_gln_transient_01.src.ebr_gln_transient_audit import _mm2d

    N = int(h.shape[0])
    K = int(U_basis.shape[1])
    J = np.zeros((N, K, K), dtype=np.float64)
    h_out_chunks: list[torch.Tensor] = []
    extra_lists: dict[str, list[np.ndarray]] = {}

    mod_dtype = next(mod.parameters()).dtype
    h_use = h.to(mod_dtype)
    u_use = u_hat.to(mod_dtype)
    U_use = U_basis.to(mod_dtype)
    Ut = U_use.T

    for start in range(0, N, batch_size):
        end = min(N, start + batch_size)
        hb = h_use[start:end]
        ub = u_use[start:end]
        Vb = Ut.unsqueeze(0).expand(end - start, -1, -1)
        ob, jvb, st_b = exact_graft_forward_and_jvp(
            arm_type, mod, hb, ub, Vb, grad_scale=grad_scale, stage_mode=stage_mode
        )
        Jb = _mm2d(jvb, U_use).transpose(1, 2).cpu().numpy().astype(np.float64)
        J[start:end] = Jb
        h_out_chunks.append(ob.cpu())
        for sk, sv in st_b.items():
            extra_lists.setdefault(sk, []).append(sv.cpu().numpy().astype(np.float64))

    h_out = torch.cat(h_out_chunks, dim=0)
    extra = {sk: np.concatenate(sv, axis=0) for sk, sv in extra_lists.items()}
    return J, h_out, extra


@torch.no_grad()
def analyze_multistep_orbits_posgate(
    arm_type: str,
    mod: nn.Module,
    h0: torch.Tensor,
    u_hat: torch.Tensor,
    J32_batch: np.ndarray,
    U32: np.ndarray,
    *,
    grad_scale: float = 3072.0,
    steps: Sequence[int] = (1, 2, 3, 4, 6, 8),
) -> dict[str, Any]:
    """Exact #468 multi-step discrete p-curvature Psi_p & outer vs inner energy orbit audit."""
    max_p = max(steps)
    N = int(h0.shape[0])
    eps = 1e-8
    mod_dtype = next(mod.parameters()).dtype
    h0 = h0.to(mod_dtype)
    u_hat = u_hat.to(mod_dtype)

    def _step(x: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        o, vo, _ = exact_graft_forward_and_jvp(
            arm_type, mod, x, u_hat, v, grad_scale=grad_scale, stage_mode="full_gated"
        )
        return o, vo

    zero_v = torch.zeros((N, 1, h0.shape[1]), dtype=h0.dtype)
    hs: list[torch.Tensor] = [h0.clone()]
    cur = h0.clone()
    for _ in range(max_p):
        cur, _ = _step(cur, zero_v)
        hs.append(cur)

    dh0 = hs[1] - hs[0]
    dh0_nrm = torch.linalg.norm(dh0, dim=-1)
    lin_sum = hs[0].clone()
    vj = dh0.clone()

    psi_amb_by_p: dict[int, np.ndarray] = {}
    psi_chart_by_p: dict[int, np.ndarray] = {}
    bulge_by_p: dict[int, np.ndarray] = {}
    drift_ratio_by_p: dict[int, np.ndarray] = {}
    step_contract_by_p: dict[int, np.ndarray] = {}

    h0_np = h0.numpy().astype(np.float64)
    dh0_chart = (hs[1].numpy().astype(np.float64) - h0_np) @ U32
    dh0_chart_nrm = np.linalg.norm(dh0_chart, axis=-1)
    lin_chart = np.zeros_like(dh0_chart)
    vj_chart = dh0_chart.copy()

    disps_from_0 = [
        torch.linalg.norm(hs[t] - hs[0], dim=-1).numpy().astype(np.float64) for t in range(1, max_p + 1)
    ]
    step_norms = [
        torch.linalg.norm(hs[t] - hs[t - 1], dim=-1).numpy().astype(np.float64) for t in range(1, max_p + 1)
    ]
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
            _, vj_out = _step(hs[0], vj.unsqueeze(1))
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

    if isinstance(mod, InterPassEBRModule):
        net = mod.energy_net
        # 1. Deployed outer-gated energy trajectory E(z_hat(h_t); u_hat), t = 0..8
        e_outer = np.zeros((N, max_p + 1), dtype=np.float64)
        for t in range(max_p + 1):
            zt, _ = rms_normalize(hs[t])
            e_outer[:, t] = net.forward_energy(zt, u_hat).numpy().astype(np.float64)
        de_outer = np.diff(e_outer, axis=1)
        outer_mono_drop = np.all(de_outer < 0.0, axis=1)
        outer_rebound = e_outer[:, -1] > e_outer[:, 1]
        outer_worse_than_0 = e_outer[:, -1] > e_outer[:, 0]

        # 2. Inner ungated spherical descent trajectory z^(0) -> z^(8)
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
            },
        }
        out["_per_play"]["outer_delta_e_8"] = e_outer[:, -1] - e_outer[:, 0]
        out["_per_play"]["outer_energy_rebound"] = e_outer[:, -1] - e_outer[:, 1]
    else:
        out["_per_play"]["outer_delta_e_8"] = np.zeros(N, dtype=np.float64)
        out["_per_play"]["outer_energy_rebound"] = np.zeros(N, dtype=np.float64)

    return out


@torch.no_grad()
def analyze_hn_and_dark_fiber_posgate(
    arm_type: str,
    mod: nn.Module,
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
    from research.nb_ebr_gln_transient_01.src.ebr_gln_transient_audit import (
        _batch_hn_polygon_stats,
        _intrinsic_mdl_height,
        continuous_dist_at,
    )

    N, D = h_v2.shape
    eps = 1e-12
    dh = h_grafted - h_v2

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

    zx = x_std @ U32
    zfx = fx_std @ U32
    ex = (zx ** 2) / (np.sum(zx ** 2, axis=-1, keepdims=True) + eps) * 32.0
    efx = (zfx ** 2) / (np.sum(zfx ** 2, axis=-1, keepdims=True) + eps) * 32.0
    hn_x = _batch_hn_polygon_stats(ex, eig_penalties_32)
    hn_fx = _batch_hn_polygon_stats(efx, eig_penalties_32)

    cos_v2_f = np.sum(h_v2 * h_grafted, axis=-1) / (
        np.linalg.norm(h_v2, axis=-1) * np.linalg.norm(h_grafted, axis=-1) + eps
    )
    cos_v2_f = np.clip(cos_v2_f, -1.0, 1.0)
    dist_at_rank1 = np.maximum(0.0, 2.0 * (1.0 - cos_v2_f ** 2))

    dist_at_pass0_amb = np.zeros(N, dtype=np.float64)
    dist_at_pass0_u32 = np.zeros(N, dtype=np.float64)
    for i in range(N):
        A_amb = np.stack([h_v0[i], h_v1[i], h_v2[i]], axis=1)
        B_amb = np.stack([h_v0[i], h_v1[i], h_grafted[i]], axis=1)
        dist_at_pass0_amb[i] = continuous_dist_at(A_amb, B_amb)
        dist_at_pass0_u32[i] = continuous_dist_at(U32.T @ A_amb, U32.T @ B_amb)

    uniq_roots = np.unique(roots)
    dist_at_quad_amb = np.zeros(len(uniq_roots), dtype=np.float64)
    dist_at_quad_u32 = np.zeros(len(uniq_roots), dtype=np.float64)
    for ri, r_id in enumerate(uniq_roots):
        idx = np.flatnonzero(roots == r_id)
        X_q = h_v2[idx].T
        Y_q = h_grafted[idx].T
        dist_at_quad_amb[ri] = continuous_dist_at(X_q, Y_q)
        dist_at_quad_u32[ri] = continuous_dist_at(U32.T @ X_q, U32.T @ Y_q)

    w_diff = (lm_head_tf[0] - lm_head_tf[1]).astype(np.float64)
    w_unit = w_diff / (np.linalg.norm(w_diff) + eps)
    Q_tf, _ = np.linalg.qr(lm_head_tf.astype(np.float64).T)

    dh_sq = np.sum(dh ** 2, axis=-1) + eps
    ro_1d_frac = ((dh @ w_unit) ** 2) / dh_sq
    ro_2d_frac = np.sum((dh @ Q_tf) ** 2, axis=-1) / dh_sq
    u64_frac = np.sum((dh @ U64) ** 2, axis=-1) / dh_sq
    dark_u64_perp_frac = 1.0 - u64_frac
    dark_ro_perp_frac = 1.0 - ro_2d_frac

    raw_margin_shift = dh @ w_diff
    abs_margin_shift = np.abs(raw_margin_shift)
    signed_gt_margin_shift = np.where(gt_label == 1, raw_margin_shift, -raw_margin_shift)

    mod_dtype = next(mod.parameters()).dtype
    h_t = torch.from_numpy(h_v2).to(mod_dtype)
    u_ro = u_hat_t.to(mod_dtype)
    V_ro = torch.from_numpy(w_unit).to(mod_dtype).view(1, 1, -1).expand(N, -1, -1)
    _, jv_ro, _ = exact_graft_forward_and_jvp(arm_type, mod, h_t, u_ro, V_ro, grad_scale=grad_scale)
    jv_ro_np = jv_ro.squeeze(1).cpu().numpy().astype(np.float64)
    ro_jvp_amp = np.linalg.norm(jv_ro_np, axis=-1)
    ro_jvp_self_proj = jv_ro_np @ w_unit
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
            "dist_at_rank1": dist_at_rank1,
            "dark_u64_perp_frac": dark_u64_perp_frac,
        },
    }


@torch.no_grad()
def _extract_fast_probe_dynamics_posgate(
    arm_type: str,
    mod32: nn.Module,
    h_t: torch.Tensor,
    u_t: torch.Tensor,
    U16_32: torch.Tensor,
    *,
    grad_scale: float = 3072.0,
) -> np.ndarray:
    from research.nb_ebr_gln_transient_01.src.ebr_gln_transient_audit import analyze_jacobian_batch

    J16, h1_t, ebr_st = compute_projected_jacobians_posgate(
        arm_type, mod32, h_t, u_t, U16_32, grad_scale=grad_scale, batch_size=64
    )
    j16 = analyze_jacobian_batch(J16, 16, horizon=8)

    N = int(h_t.shape[0])
    zero_v = torch.zeros((N, 1, h_t.shape[1]), dtype=torch.float32)

    def _s(x: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        o, vo, _ = exact_graft_forward_and_jvp(arm_type, mod32, x, u_t, v, grad_scale=grad_scale)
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
    psi4 = (
        torch.linalg.norm(cur - lin, dim=-1) / (torch.linalg.norm(dh0, dim=-1) + 1e-8)
    ).numpy().astype(np.float64)

    h0_np = h_t.numpy().astype(np.float64)
    h1_np = h1_t.numpy().astype(np.float64)
    cos_v = np.clip(
        np.sum(h0_np * h1_np, axis=-1)
        / (np.linalg.norm(h0_np, axis=-1) * np.linalg.norm(h1_np, axis=-1) + 1e-12),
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


def run_audit_cpu(
    *,
    baseline_work_dir: Path,
    posgate_work_dir: Path,
    nb43_dir: Path,
    out_receipt: Path,
    torch_threads: int = 4,
) -> dict[str, Any]:
    """Strictly CPU-only exact #468 dynamical audit across ALL 12 active A/B checkpoints."""
    t_start = time.perf_counter()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CUDA_VISIBLE_DEVICES must be empty in audit_cpu"
    assert not torch.cuda.is_initialized(), "CUDA must NOT be initialized in audit_cpu"
    torch.set_num_threads(torch_threads)

    from research.nb_ebr_gln_transient_01.src.ebr_gln_transient_audit import (
        BOOT_SEED,
        K_SUBSPACES,
        KREISS_HORIZON,
        N_BOOT,
        UNROLL_STEPS,
        analyze_jacobian_batch,
        fit_eval_multivariate_probe,
        paired_probe_contrasts,
        paired_root_mean_contrasts,
        summarize_per_play_dict,
        test_1d_diagnostic_auroc,
    )

    ledger = PathAccessLedger()
    custody_audit = load_and_verify_sealed_exclusions(ledger)

    # Strictly non-sealed nb43 train/dev trajectories & frozen readout weights
    f_tr = ledger.check_and_record(nb43_dir / "nb43_full_train_dev_train.npz", role="nb43_train")
    f_dv = ledger.check_and_record(nb43_dir / "nb43_full_train_dev_dev.npz", role="nb43_dev")
    f_ro = ledger.check_and_record(nb43_dir / "frozen_readout_weights.npz", role="nb43_frozen_readout")

    tr = np.load(f_tr)
    dv = np.load(f_dv)
    ro = np.load(f_ro)

    H_v2_tr = tr["H_6"][:, 2, :].astype(np.float64)
    H_v1_tr = tr["H_6"][:, 1, :].astype(np.float64)
    H_v0_dv = dv["H_6"][:, 0, :].astype(np.float64)
    H_v1_dv = dv["H_6"][:, 1, :].astype(np.float64)
    H_v2_dv = dv["H_6"][:, 2, :].astype(np.float64)
    H_pre0_dv = dv["H_pre"][:, 0, :].astype(np.float64)

    roots_tr = tr["root_idx"].astype(np.int64)
    roots_dv = dv["root_idx"].astype(np.int64)
    gt_tr = tr["gt_label"].astype(np.int64)
    gt_dv = dv["gt_label"].astype(np.int64)

    s_tr = np.where(gt_tr[:, None] == 1, tr["margins"], -tr["margins"]).astype(np.float64)
    s_dv = np.where(gt_dv[:, None] == 1, dv["margins"], -dv["margins"]).astype(np.float64)
    y_tf_tr = (s_tr[:, -1] <= 0.0).astype(np.int64)
    y_pc_tr = ((s_tr[:, 2] < 0.0) & (s_tr[:, -1] <= 0.0)).astype(np.int64)
    y_tf_dv = (s_dv[:, -1] <= 0.0).astype(np.int64)
    y_pc_dv = ((s_dv[:, 2] < 0.0) & (s_dv[:, -1] <= 0.0)).astype(np.int64)

    lm_head_tf = ro["lm_head_tf"].astype(np.float64)
    norm_weight = ro["norm_weight"].astype(np.float64)
    w_diff = lm_head_tf[0] - lm_head_tf[1]

    h_pre0_normed = (
        H_pre0_dv / np.sqrt(np.mean(H_pre0_dv ** 2, axis=-1, keepdims=True) + 1e-6)
    ) * norm_weight[None, :]
    pre_to_v2_corr = float(np.corrcoef(h_pre0_normed.ravel(), H_v2_dv.ravel())[0, 1])
    v2_margin_corr = float(np.corrcoef(H_v2_dv @ w_diff, dv["margins"][:, 2].astype(np.float64))[0, 1])
    assert v2_margin_corr > 0.9999

    # Train-only nested PCA basis U16 ⊂ U32 ⊂ U64
    mu_v2_tr = H_v2_tr.mean(axis=0)
    H_v2_tr_c = H_v2_tr - mu_v2_tr[None, :]
    rms_v2_tr = float(np.sqrt(np.mean(H_v2_tr_c ** 2)) + 1e-8)
    _, S_tr, Vt_tr = np.linalg.svd(H_v2_tr_c / rms_v2_tr, full_matrices=False)
    U64 = Vt_tr[:64].T.copy()
    U32 = U64[:, :32].copy()
    U16 = U64[:, :16].copy()
    assert float(np.max(np.abs(U64.T @ U64 - np.eye(64)))) < 1e-12

    var_tot = float(np.sum(S_tr ** 2))
    pca_var_explained = {
        str(k): round(float(np.sum(S_tr[:k] ** 2) / var_tot), 6) for k in K_SUBSPACES
    }
    lam_32 = (S_tr[:32] ** 2) / float(len(H_v2_tr))
    eig_penalties_32 = 0.02 * np.log1p(max(float(lam_32[0]), 1e-8) / np.maximum(lam_32, 1e-6))

    h_v2_dv_t = torch.from_numpy(H_v2_dv)
    u_v1_dv_t, _ = rms_normalize(torch.from_numpy(H_v1_dv))
    U64_t = torch.from_numpy(U64)

    h_v2_tr_32 = torch.from_numpy(H_v2_tr.astype(np.float32))
    u_v1_tr_32, _ = rms_normalize(torch.from_numpy(H_v1_tr.astype(np.float32)))
    h_v2_dv_32 = torch.from_numpy(H_v2_dv.astype(np.float32))
    u_v1_dv_32, _ = rms_normalize(torch.from_numpy(H_v1_dv.astype(np.float32)))
    U16_32 = torch.from_numpy(U16.astype(np.float32))

    checkpoints_report: dict[str, Any] = {}
    per_play_store: dict[str, dict[str, np.ndarray]] = {}
    X_dyn_tr_map: dict[str, np.ndarray] = {}
    X_dyn_dv_map: dict[str, np.ndarray] = {}
    ab_table_rows: list[dict[str, Any]] = []

    print(
        f"[{STUDY_ID}] Running CPU-only #468 dynamical audit across all 12 active checkpoints (400 dev plays / 100 roots)...",
        flush=True,
    )

    for spec in AUDIT_SPECS_12:
        t_ck0 = time.perf_counter()
        mod, meta, ckpt_sha = load_audit_checkpoint(
            spec, baseline_work_dir, posgate_work_dir, ledger, dtype=torch.float32
        )
        recorded = load_recorded_bf16_entry(spec, ledger)
        assert ckpt_sha == recorded["expected_checkpoint_sha256"], (
            f"SHA mismatch for {spec.ckpt_id}: disk={ckpt_sha} vs receipt={recorded['expected_checkpoint_sha256']}"
        )

        # Gate statistics
        if isinstance(mod, PosGateInterPassEBRModule):
            gate_stats = mod.gate_summary()
        else:
            g_vec = get_module_effective_gate(mod).detach().cpu().double().numpy()
            gate_stats = {
                "gate_mode": spec.gate_mode,
                "gate_param_count": int(mod.gamma_gate.numel()),
                "mean": round(float(np.mean(g_vec)), 6),
                "std": round(float(np.std(g_vec)), 6),
                "rms": round(float(np.sqrt(np.mean(g_vec ** 2))), 6),
                "mean_abs": round(float(np.mean(np.abs(g_vec))), 6),
                "frac_positive": round(float(np.mean(g_vec > 0.0)), 4),
                "frac_negative": round(float(np.mean(g_vec < 0.0)), 4),
                "min": round(float(np.min(g_vec)), 6),
                "max": round(float(np.max(g_vec)), 6),
            }

        # Q1: Nested J16 / J32 / J64 on PCA basis U64
        J64_dv, h_out_dv_t, ebr_stats_dv = compute_projected_jacobians_posgate(
            spec.arm_type, mod, h_v2_dv_t, u_v1_dv_t, U64_t, grad_scale=3072.0, batch_size=16
        )
        h_out_dv = h_out_dv_t.numpy().astype(np.float64)

        jac_by_k: dict[str, Any] = {}
        jac_pp_by_k: dict[int, dict[str, np.ndarray]] = {}
        for k_sub in K_SUBSPACES:
            j_pp = analyze_jacobian_batch(J64_dv, k_sub, horizon=KREISS_HORIZON)
            jac_pp_by_k[k_sub] = j_pp
            jac_by_k[f"k{k_sub}"] = summarize_per_play_dict(j_pp)

        # Secondary Q1: Graft's own active dark-fiber perturbation SVD subspace W32 (train-fitted!)
        with torch.no_grad():
            zero_v_tr = torch.zeros((len(h_v2_tr_32), 1, 3072), dtype=torch.float32)
            h_tr_out, _, _ = exact_graft_forward_and_jvp(
                spec.arm_type, mod, h_v2_tr_32, u_v1_tr_32, zero_v_tr, grad_scale=3072.0
            )
            dh_tr_np = (h_tr_out - h_v2_tr_32).numpy().astype(np.float64)
            dh_tr_c = dh_tr_np - dh_tr_np.mean(axis=0, keepdims=True)
            _, _, Vt_w = np.linalg.svd(dh_tr_c, full_matrices=False)
            W32_t = torch.from_numpy(Vt_w[:32].T.copy())
        JW32_dv, _, _ = compute_projected_jacobians_posgate(
            spec.arm_type, mod, h_v2_dv_t, u_v1_dv_t, W32_t, grad_scale=3072.0, batch_size=16
        )
        jw32_pp = analyze_jacobian_batch(JW32_dv, 32, horizon=KREISS_HORIZON)
        jw32_summary = summarize_per_play_dict(jw32_pp)

        # Q2: Multi-step discrete p-curvature Psi_p & outer vs inner energy orbits
        orbit_res = analyze_multistep_orbits_posgate(
            spec.arm_type, mod, h_v2_dv_t, u_v1_dv_t, J64_dv[:, :32, :32], U32, grad_scale=3072.0, steps=UNROLL_STEPS
        )

        # Q3: Harder-Narasimhan slopes, Arakelov degree, distAt, dark-fiber steering
        hn_res = analyze_hn_and_dark_fiber_posgate(
            spec.arm_type,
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
            grad_scale=3072.0,
        )

        # Q4a: Zero-shot 1D AUROC on nb43 dev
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

        # Q4b: Fast per-play probe dynamics for train (2000) & dev (400)
        X_dyn_tr_map[spec.ckpt_id] = _extract_fast_probe_dynamics_posgate(
            spec.arm_type, mod, h_v2_tr_32, u_v1_tr_32, U16_32, grad_scale=3072.0
        )
        X_dyn_dv_map[spec.ckpt_id] = _extract_fast_probe_dynamics_posgate(
            spec.arm_type, mod, h_v2_dv_32, u_v1_dv_32, U16_32, grad_scale=3072.0
        )

        per_play_store[spec.ckpt_id] = {
            "rho_k32": j32["rho"],
            "op_norm_k32": j32["op_norm"],
            "henrici_k32": j32["henrici"],
            "rel_schur_shear_k32": j32["rel_schur_shear"],
            "rel_schur_shear_delta_k32": j32["rel_schur_shear_delta"],
            "asym_delta_k32": j32["asym_delta"],
            "max_Jt_norm_k32": j32["max_Jt_norm_1_12"],
            "overshoot_clamped_k32": j32["overshoot_clamped"],
            "henrici_w32": jw32_pp["henrici"],
            "psi_amb_8": orbit_res["_per_play"]["psi_amb_8"],
            "step_contract_8": orbit_res["_per_play"]["step_contract_8"],
            "outer_delta_e_8": orbit_res["_per_play"]["outer_delta_e_8"],
            "dist_at_rank1": hn_res["_per_play"]["dist_at_rank1"],
            "oblique_excess": hn_res["_per_play"]["oblique_excess"],
        }

        dt_ck = time.perf_counter() - t_ck0
        ebr_summary = (
            {k: round(float(np.mean(v)), 6) for k, v in ebr_stats_dv.items()} if ebr_stats_dv else None
        )
        outer_ebr_dyn = orbit_res.get("ebr_energy_dynamics", {}).get("outer_gated")

        checkpoints_report[spec.ckpt_id] = {
            "ckpt_id": spec.ckpt_id,
            "regime_key": spec.regime_key,
            "regime_mode": spec.regime_mode,
            "arm_type": spec.arm_type,
            "gate_mode": spec.gate_mode,
            "source": spec.source,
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

        ab_table_rows.append(
            {
                "ckpt_id": spec.ckpt_id,
                "regime_key": spec.regime_key,
                "arm_type": spec.arm_type,
                "gate_mode": spec.gate_mode,
                "source": spec.source,
                "trainable_params": meta["trainable_params"],
                "gate_rms": gate_stats["rms"],
                "gate_frac_neg": gate_stats["frac_negative"],
                "dev_p2_free_acc": recorded["dev_p2_free_acc"],
                "dev_mean_nll": recorded["dev_mean_nll"],
                "dev_rewrite_both_ok": recorded["dev_rewrite_both_ok"],
                "dev_n4_author_b_acc": recorded["dev_n4_author_b_acc"],
                "dev_cal_brier_native_conf": recorded["dev_cal_brier_native_conf"],
                "dev_raw_neg_e_auroc": recorded["dev_raw_neg_e_auroc"],
                "dev_p_conv_auroc": recorded["dev_p_conv_auroc"],
                "cal_raw_neg_e_auroc": recorded["cal_raw_neg_e_auroc"],
                "cal_p_conv_auroc": recorded["cal_p_conv_auroc"],
                "canary40_exact_acc": recorded["canary40_exact_acc"],
                "canary40_mean_kl_vs_base": recorded["canary40_mean_kl_vs_base"],
                "canary40_max_kl_vs_base": recorded["canary40_max_kl_vs_base"],
                "k32_rho": jac_by_k["k32"]["rho"]["mean"],
                "k32_op_norm": jac_by_k["k32"]["op_norm"]["mean"],
                "k32_henrici": jac_by_k["k32"]["henrici"]["mean"],
                "k32_rShD": jac_by_k["k32"]["rel_schur_shear_delta"]["mean"],
                "k32_asymD": jac_by_k["k32"]["asym_delta"]["mean"],
                "k32_max_Jt_norm": jac_by_k["k32"]["max_Jt_norm_1_12"]["mean"],
                "k32_overshoot_clamped": jac_by_k["k32"]["overshoot_clamped"]["mean"],
                "k32_contractive_frac": jac_by_k["k32"]["contractive_frac"]["mean"],
                "w32_henrici": jw32_summary["henrici"]["mean"],
                "w32_max_Jt_norm": jw32_summary["max_Jt_norm_1_12"]["mean"],
                "psi_amb_8": orbit_res["by_p"]["8"]["psi_ambient_mean"],
                "step_contract_8": orbit_res["by_p"]["8"]["step_contraction_mean"],
                "outer_e_monotone_frac": outer_ebr_dyn["monotone_drop_frac"] if outer_ebr_dyn else None,
                "outer_e_rebound_frac": outer_ebr_dyn["energy_rebound_t8_gt_t1_frac"] if outer_ebr_dyn else None,
                "outer_e_climb_frac": outer_ebr_dyn["energy_climb_t8_gt_t0_frac"] if outer_ebr_dyn else None,
                "outer_delta_e_8": outer_ebr_dyn["delta_e_step8_mean"] if outer_ebr_dyn else None,
                "dist_at_rank1": hn_res["dist_at"]["rank1_v2_vs_Fv2_mean"],
                "dist_at_quad": hn_res["dist_at"]["quad_4variant_amb_mean"],
                "oblique_excess": hn_res["arakelov_ambient"]["oblique_pythagorean_excess_mean"],
                "dark_u64_perp_frac": hn_res["dark_fiber_vs_readout"]["dark_u64_perp_3008d_energy_frac_mean"],
            }
        )

        reb_str = f"{outer_ebr_dyn['energy_rebound_t8_gt_t1_frac']*100:.1f}%" if outer_ebr_dyn else "  —  "
        print(
            f"  [{spec.ckpt_id:38s}] {dt_ck:5.1f}s | rho={jac_by_k['k32']['rho']['mean']:.4f} "
            f"ctr={jac_by_k['k32']['contractive_frac']['mean']*100:5.1f}% H={jac_by_k['k32']['henrici']['mean']:.5f} "
            f"rShD={jac_by_k['k32']['rel_schur_shear_delta']['mean']:.4f} ovC={jac_by_k['k32']['overshoot_clamped']['mean']:.4f} "
            f"Psi8={orbit_res['by_p']['8']['psi_ambient_mean']:.4f} reb={reb_str}",
            flush=True,
        )

    # Paired Root-Cluster A/B Contrasts (100 independent roots, 2,000 bootstraps, Holm-Bonferroni)
    ab_contrast_specs = [
        # all_riem
        ("all_riem: arm2b pos_scalar vs signed_diag", "all_riem__arm2b_ebr_lm__pos_scalar", "all_riem__arm2b_ebr_lm__signed_diag"),
        ("all_riem: arm2b pos_diag vs signed_diag", "all_riem__arm2b_ebr_lm__pos_diag", "all_riem__arm2b_ebr_lm__signed_diag"),
        ("all_riem: arm2b pos_scalar vs pos_diag", "all_riem__arm2b_ebr_lm__pos_scalar", "all_riem__arm2b_ebr_lm__pos_diag"),
        ("all_riem: arm2 pos_scalar vs signed_diag", "all_riem__arm2_ebr__pos_scalar", "all_riem__arm2_ebr__signed_diag"),
        ("all_riem: arm2b pos_scalar vs arm1_mlp", "all_riem__arm2b_ebr_lm__pos_scalar", "all_riem__arm1_mlp__signed_diag"),
        ("all_riem: arm2b pos_diag vs arm1_mlp", "all_riem__arm2b_ebr_lm__pos_diag", "all_riem__arm1_mlp__signed_diag"),
        ("all_riem: arm2 pos_scalar vs arm1_mlp", "all_riem__arm2_ebr__pos_scalar", "all_riem__arm1_mlp__signed_diag"),
        # ood_riem
        ("ood_riem: arm2b pos_scalar vs signed_diag", "ood_riem__arm2b_ebr_lm__pos_scalar", "ood_riem__arm2b_ebr_lm__signed_diag"),
        ("ood_riem: arm2b pos_diag vs signed_diag", "ood_riem__arm2b_ebr_lm__pos_diag", "ood_riem__arm2b_ebr_lm__signed_diag"),
        ("ood_riem: arm2b pos_scalar vs pos_diag", "ood_riem__arm2b_ebr_lm__pos_scalar", "ood_riem__arm2b_ebr_lm__pos_diag"),
        ("ood_riem: arm2 pos_scalar vs signed_diag", "ood_riem__arm2_ebr__pos_scalar", "ood_riem__arm2_ebr__signed_diag"),
        ("ood_riem: arm2b pos_scalar vs arm1_mlp", "ood_riem__arm2b_ebr_lm__pos_scalar", "ood_riem__arm1_mlp__signed_diag"),
        ("ood_riem: arm2b pos_diag vs arm1_mlp", "ood_riem__arm2b_ebr_lm__pos_diag", "ood_riem__arm1_mlp__signed_diag"),
        ("ood_riem: arm2 pos_scalar vs arm1_mlp", "ood_riem__arm2_ebr__pos_scalar", "ood_riem__arm1_mlp__signed_diag"),
    ]

    paired_ab_contrasts: dict[str, list[dict[str, Any]]] = {}
    for m_key in (
        "henrici_k32",
        "rel_schur_shear_delta_k32",
        "asym_delta_k32",
        "rho_k32",
        "overshoot_clamped_k32",
        "max_Jt_norm_k32",
        "henrici_w32",
        "psi_amb_8",
        "step_contract_8",
        "outer_delta_e_8",
        "dist_at_rank1",
        "oblique_excess",
    ):
        paired_ab_contrasts[m_key] = paired_root_mean_contrasts(
            {cid: per_play_store[cid][m_key] for cid in per_play_store},
            roots_dv,
            ab_contrast_specs,
            n_boot=N_BOOT,
            seed=BOOT_SEED + 700,
        )

    # Strict train->dev multivariate failure probes across ALL 12 checkpoints (500 train -> 100 dev roots)
    print(f"[{STUDY_ID}] Running train->dev multivariate failure probes across all 12 checkpoints...", flush=True)
    Z_v2_tr = (H_v2_tr - mu_v2_tr[None, :]) / rms_v2_tr @ U16
    Z_v2_dv = (H_v2_dv - mu_v2_tr[None, :]) / rms_v2_tr @ U16
    X_base_tr = np.concatenate([Z_v2_tr, np.linalg.norm(H_v2_tr, axis=-1, keepdims=True)], axis=1)
    X_base_dv = np.concatenate([Z_v2_dv, np.linalg.norm(H_v2_dv, axis=-1, keepdims=True)], axis=1)

    multivariate_probes: dict[str, Any] = {}
    for target_name, y_tr_t, y_dv_t in (
        ("terminal_failure", y_tf_tr, y_tf_dv),
        ("premature_convergence", y_pc_tr, y_pc_dv),
    ):
        probes: dict[str, dict[str, Any]] = {}
        probes["BASE_PCA_V2"] = fit_eval_multivariate_probe(X_base_tr, y_tr_t, roots_tr, X_base_dv, y_dv_t, roots_dv)
        contrasts_p: list[tuple[str, str, str]] = []
        for spec in AUDIT_SPECS_12:
            ck = spec.ckpt_id
            d_key = f"DYN_ONLY__{ck}"
            c_key = f"BASE_PLUS_DYN__{ck}"
            probes[d_key] = fit_eval_multivariate_probe(
                X_dyn_tr_map[ck], y_tr_t, roots_tr, X_dyn_dv_map[ck], y_dv_t, roots_dv
            )
            probes[c_key] = fit_eval_multivariate_probe(
                np.concatenate([X_base_tr, X_dyn_tr_map[ck]], axis=1),
                y_tr_t,
                roots_tr,
                np.concatenate([X_base_dv, X_dyn_dv_map[ck]], axis=1),
                y_dv_t,
                roots_dv,
            )
            contrasts_p.append((f"{c_key} vs BASE_PCA_V2", c_key, "BASE_PCA_V2"))
            contrasts_p.append((f"{d_key} vs BASE_PCA_V2", d_key, "BASE_PCA_V2"))

        # Direct paired probe contrasts: pos_scalar vs signed_diag on BASE_PLUS_DYN
        for reg in ("all_riem", "ood_riem"):
            contrasts_p.append(
                (
                    f"{reg}: BASE+DYN arm2b pos_scalar vs signed_diag",
                    f"BASE_PLUS_DYN__{reg}__arm2b_ebr_lm__pos_scalar",
                    f"BASE_PLUS_DYN__{reg}__arm2b_ebr_lm__signed_diag",
                )
            )
            contrasts_p.append(
                (
                    f"{reg}: BASE+DYN arm2 pos_scalar vs signed_diag",
                    f"BASE_PLUS_DYN__{reg}__arm2_ebr__pos_scalar",
                    f"BASE_PLUS_DYN__{reg}__arm2_ebr__signed_diag",
                )
            )

        multivariate_probes[target_name] = {
            "dev_n_plays": int(len(y_dv_t)),
            "dev_n_pos": int(np.sum(y_dv_t)),
            "dev_n_roots": int(len(np.unique(roots_dv))),
            "by_probe": {k: {pk: pv for pk, pv in v.items() if not pk.startswith("_")} for k, v in probes.items()},
            "paired_contrasts": paired_probe_contrasts(
                y_dv_t, roots_dv, probes, contrasts_p, n_boot=N_BOOT, seed=BOOT_SEED + 808
            ),
        }

    assert not torch.cuda.is_initialized(), "CUDA must remain uninitialized at end of audit_cpu"
    assert ledger.sealed_reads == 0, f"Sealed reserve violation: {ledger.sealed_reads}"

    wall_s = time.perf_counter() - t_start
    receipt = sanitize_json_numbers(
        {
            "study_id": STUDY_ID,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gate_parameterization": {
                "formula": "gate = tanh(0.5 * (gamma + sqrt(gamma^2 + 4*eps^2)))",
                "pos_gate_eps": POS_GATE_EPS,
                "arms_tested": [s.arm_key for s in POSGATE_TRAIN_ARMS],
                "regimes_tested": ["all_regimes", "ood_n1n3_to_n4"],
            },
            "governance": {
                "audit_device": "cpu",
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
                "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
                "audit_gpu_vram_mib": 0.0,
                "paid_compute_usd": 0.0,
                "protected_sealed_reserves_reads": int(ledger.sealed_reads),
                "custody_exclusions_verified": custody_audit,
                "n_audited_input_files": len(ledger.allowed_reads),
                "audited_input_files": ledger.allowed_reads,
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "audit_wall_seconds": round(wall_s, 2),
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
            "ab_master_table": ab_table_rows,
            "checkpoints": checkpoints_report,
            "paired_ab_contrasts_dev_100roots": paired_ab_contrasts,
            "nb43_dev_multivariate_failure_probes": multivariate_probes,
        }
    )

    payload_text = json.dumps(receipt, indent=2) + "\n"
    assert_hygiene_no_local_paths(payload_text)
    out_receipt.parent.mkdir(parents=True, exist_ok=True)
    out_receipt.write_text(payload_text, encoding="utf-8")
    print(f"[{STUDY_ID}] CPU dynamical audit complete in {wall_s:.2f}s -> {out_receipt.name} ({len(payload_text)} bytes)", flush=True)
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description="NB-EBR-POSGATE-AB-01: Positive-Gate BF16 A/B + CPU Dynamical Audit")
    p.add_argument("--mode", choices=("train_bf16", "audit_cpu"), required=True)
    # train_bf16 args
    p.add_argument("--model-dir", default=os.environ.get("NB43_MODEL_DIR", ""))
    p.add_argument("--out-dir", default=os.environ.get("NB_EBR_POSGATE_WORK_DIR", ""))
    p.add_argument("--baseline-work-dir", default=os.environ.get("NB_EBR_GRAFT_WORK_DIR", ""))
    p.add_argument(
        "--repo-receipts-dir",
        default=str(REPO_ROOT / "research" / "nb_ebr_posgate_ab_01" / "receipts"),
    )
    p.add_argument("--regimes", nargs="+", default=["all_regimes", "ood_n1n3_to_n4"])
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--d-energy", type=int, default=384)
    p.add_argument("--num-steps", type=int, default=3)
    p.add_argument("--lr-muon", type=float, default=3e-3)
    p.add_argument("--lr-adam", type=float, default=1.5e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pos-gate-eps", type=float, default=POS_GATE_EPS)
    # audit_cpu args
    p.add_argument(
        "--nb43-dir",
        default=os.environ.get("NB43_CACHE_DIR", str(REPO_ROOT.parent / "beholder_hive_02_cache" / "centipede" / "nb43")),
    )
    p.add_argument(
        "--out-receipt",
        default=str(REPO_ROOT / "research" / "nb_ebr_posgate_ab_01" / "receipts" / "nb_ebr_posgate_ab_01_receipt.json"),
    )
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()

    if args.mode == "train_bf16":
        if not args.model_dir or not args.out_dir or not args.baseline_work_dir:
            raise ValueError("Pass --model-dir, --out-dir, and --baseline-work-dir for --mode train_bf16")
        run_train_bf16(
            model_dir=Path(args.model_dir),
            out_dir=Path(args.out_dir),
            baseline_work_dir=Path(args.baseline_work_dir),
            repo_receipts_dir=Path(args.repo_receipts_dir),
            regimes=args.regimes,
            arm_keys=args.arms,
            epochs=args.epochs,
            grad_accum=args.grad_accum,
            d_energy=args.d_energy,
            num_steps=args.num_steps,
            lr_muon=args.lr_muon,
            lr_adam=args.lr_adam,
            weight_decay=args.weight_decay,
            seed=args.seed,
            pos_gate_eps=args.pos_gate_eps,
        )
    else:
        if not args.baseline_work_dir or not args.out_dir:
            raise ValueError("Pass --baseline-work-dir and --out-dir (posgate work dir) for --mode audit_cpu")
        run_audit_cpu(
            baseline_work_dir=Path(args.baseline_work_dir),
            posgate_work_dir=Path(args.out_dir),
            nb43_dir=Path(args.nb43_dir),
            out_receipt=Path(args.out_receipt),
            torch_threads=args.threads,
        )


if __name__ == "__main__":
    main()
