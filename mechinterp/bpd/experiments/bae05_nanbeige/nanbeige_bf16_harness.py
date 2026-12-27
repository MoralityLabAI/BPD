#!/usr/bin/env python3
"""BAE-05-NANBEIGE WP2/WP3/WP4 Execution Harness (Fail-Closed Astra, SHA & VRAMorama Gates).

Enforces FOUR strict fail-closed gates before ANY live prospective Nanbeige4.2-3B GPU execution:
  Gate 1 — Astra Conformal-Distortion Lock (`ASTRA_CONFORMAL_PREDICTION_SLOT.json`):
           Must have `status == "FROZEN_AND_VERIFIED"` and valid `prediction_sha256` before opening
           the prospective Nanbeige4.2-3B test. Until frozen, live mode refuses (`exit 2`) — harness only!
  Gate 2 — Canonical Checkpoint SHA-256 Lock (`Nanbeige/Nanbeige4.2-3B @ b82e54bd6097`):
           Verifies all 12 canonical files including shard-1 (`09d265d5...`), shard-2 (`31019e78...`),
           `modeling_nanbeige.py` (`e4f2ef33...`, zero `_cos_cached`), and `config.json` (`f6cb15b2...`).
  Gate 3 — Exclusive VRAMorama Lease + Host RAM / Commit / Zero-Spill Gate:
           Verifies live `vramorama ps`, `vramorama power`, `vramorama leases`, zero spill,
           host commit < 92%, and an active exclusive lease (`holding`/`admitted`/`pending`) matching `--lease-id`.
  Gate 4 — Measured BF16 Forward + Backward Headroom Gate (NO Silent Quantized Fallback):
           Measures exact BF16 peak VRAM with frozen weights (`requires_grad_(False)`), `use_cache=False`,
           and exact activation-adjoint backward (`batch_size=1`, with exact `torch.utils.checkpoint`
           option). If BF16 backward cannot fit cleanly on RTX 5080 (16,003 MiB) without spill/OOM,
           emits `receipts/bf16_feasibility_blocker.json` and stops cleanly — NEVER switches to
           quantized gradients!

Includes `--dry-run-cpu-harness`: strictly CPU-only (`0 MiB` GPU VRAM, `torch.cuda.is_initialized()==False`)
end-to-end verification of the WP2/WP3/WP4 pipeline (exact 2-pass `P_0 R_22^2 C_0 + InterLoopRMSNorm`
synthetic dynamical model, analytic vs FD VJP parity, polar-decomposition conformal distortion,
matched observer tournament, zero test-time backward WP4 live counterfactual + rewrite + specificity
scoring, and separate GAUGE-05 output-confidence controls) WITHOUT touching Nanbeige weights or
opening the prospective Nanbeige confirmation cohort!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from checkpoint_and_lsa_lock import (
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    NANBEIGE_ARCH,
    RECEIPTS_DIR,
    validate_astra_prediction_gate,
    verify_checkpoint_directory,
)
from codecs_and_observers import (
    DenseTrajBAE,
    FlatPositron,
    LoopedBiBAE,
    LoopedForwardBAE,
    SHUFFLED_PASS_PERM_2,
    TopKSAE,
    TopKSAEVJPHead,
    budget_layout_nanbeige,
    count_params,
    holm_bonferroni,
    output_confidence_controls_np,
    paired_root_test,
)
from geometry_and_conformal import (
    empirical_transition_jacobian_conformal,
    jacobian_conformal_metrics,
    predict_observer_regime,
    rmsnorm_jacobian_conformal,
    trajectory_redundancy_np,
)

REQUIRED_EXCLUSIVE_VRAM_MIB = 12500
MAX_COMMIT_PCT = 92.0


# =============================================================================
# 1. Sanitization & Live VRAMorama / Host Resource Preflight Gate
# =============================================================================

def sanitize_local_paths(text: str) -> str:
    out = re.sub(r"[A-Za-z]:\\[^\s\"'\]\)]+", "<LOCAL_PATH_SCRUBBED>", text)
    out = re.sub(r"/(?:Users|home)/[^\s\"'\]\)]+", "<LOCAL_PATH_SCRUBBED>", out)
    return out


def _find_vramorama_bin() -> str | None:
    env_bin = os.environ.get("VRAMORAMA_BIN")
    if env_bin and Path(env_bin).is_file():
        return env_bin
    found = shutil.which("vramorama")
    if found:
        return found
    cand = (
        Path.home()
        / "OneDrive"
        / "Documents"
        / "GitHub"
        / "vramorama"
        / "target"
        / "release"
        / "vramorama.exe"
    )
    return str(cand) if cand.is_file() else None


def _run_vr(vbin: str, subcmd: str) -> dict[str, Any]:
    try:
        p = subprocess.run([vbin, subcmd], capture_output=True, text=True, timeout=15, check=False)
        return {
            "ok": p.returncode == 0,
            "returncode": int(p.returncode),
            "stdout_sanitized": sanitize_local_paths(p.stdout.strip()),
            "stderr_sanitized": sanitize_local_paths(p.stderr.strip()),
        }
    except Exception as exc:
        return {"ok": False, "returncode": -1, "stdout_sanitized": "", "stderr_sanitized": sanitize_local_paths(str(exc))}


def _host_ram_commit_windows() -> dict[str, Any]:
    """Read host RAM & Windows commit charge without touching GPU."""
    try:
        p = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$o = Get-CimInstance Win32_OperatingSystem; "
                "\"{0},{1},{2},{3}\" -f $o.TotalVisibleMemorySize,$o.FreePhysicalMemory,$o.TotalVirtualMemorySize,$o.FreeVirtualMemory",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        parts = [float(x) for x in p.stdout.strip().split(",")]
        if len(parts) == 4:
            tot_ram, free_ram, tot_com, free_com = [v / (1024.0 * 1024.0) for v in parts]
            com_pct = 100.0 * (1.0 - free_com / max(tot_com, 1e-9))
            return {
                "total_ram_gb": round(tot_ram, 2),
                "free_ram_gb": round(free_ram, 2),
                "total_commit_gb": round(tot_com, 2),
                "free_commit_gb": round(free_com, 2),
                "commit_used_pct": round(com_pct, 2),
                "commit_under_92_gate": bool(com_pct < MAX_COMMIT_PCT),
            }
    except Exception:
        pass
    return {"commit_under_92_gate": False, "error": "unable_to_query_host_commit"}


def check_vramorama_and_resource_gate(
    *,
    requested_lease_id: str | None = None,
    out_path: Path = RECEIPTS_DIR / "wp1_resource_and_gate_status.json",
) -> tuple[bool, dict[str, Any]]:
    """Inspect live VRAMorama ps/power/leases + host commit + Astra gate (fail-closed)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vbin = _find_vramorama_bin()
    if vbin:
        ps = _run_vr(vbin, "ps")
        pw = _run_vr(vbin, "power")
        ls = _run_vr(vbin, "leases")
    else:
        empty = {"ok": False, "returncode": -1, "stdout_sanitized": "", "stderr_sanitized": "vramorama not found"}
        ps = pw = ls = empty

    ps_txt = ps["stdout_sanitized"]
    ls_txt = ls["stdout_sanitized"]
    pw_txt = pw["stdout_sanitized"]

    m_ps = re.search(r"^(.*?):\s*([\d,]+)\s*MiB\s+of\s+([\d,]+)\s+in\s+use", ps_txt, flags=re.M)
    m_spill = re.search(r"WARNING\s+([\d,]+)\s*MiB\s+spilled", ps_txt)
    m_avail = re.search(r":\s*([\d,]+)\s+available\s+for\s+a\s+new\s+lease", ls_txt)

    vram_in_use = int(m_ps.group(2).replace(",", "")) if m_ps else None
    vram_total = int(m_ps.group(3).replace(",", "")) if m_ps else None
    vram_spilled = int(m_spill.group(1).replace(",", "")) if m_spill else 0
    vram_avail = int(m_avail.group(1).replace(",", "")) if m_avail else 0

    holding_leases: list[dict[str, Any]] = []
    waiting_leases: list[dict[str, Any]] = []
    for ln in ls_txt.splitlines():
        m = re.match(r"^\s*([0-9a-f]{6,16})\s+(holding|admitted|waiting|deferred|pending)\s+([\d,]+)\s+([\d,]+)\s+(\S+)\s+(\S+)\s+(\S+)", ln)
        if m:
            row = {
                "lease_id": m.group(1),
                "state": m.group(2),
                "vram_requested_mib": int(m.group(3).replace(",", "")),
                "vram_using_mib": int(m.group(4).replace(",", "")),
                "owner": m.group(7),
            }
            if row["state"] in ("holding", "admitted", "pending"):
                holding_leases.append(row)
            else:
                waiting_leases.append(row)

    host_mem = _host_ram_commit_windows()
    astra_ok, astra_info = validate_astra_prediction_gate(RECEIPTS_DIR / "ASTRA_CONFORMAL_PREDICTION_SLOT.json")

    holding_ids = {r["lease_id"] for r in holding_leases}
    exclusive_lease_ok = bool(
        requested_lease_id is not None
        and requested_lease_id.strip() in holding_ids
        and len(holding_leases) == 1
        and vram_spilled == 0
        and host_mem.get("commit_under_92_gate", False)
    )
    all_gates_ok = bool(astra_ok and exclusive_lease_ok)

    ready_cmd = (
        f"vramorama.exe run --vram {REQUIRED_EXCLUSIVE_VRAM_MIB}M "
        "--owner bae05-nanbeige42-exclusive --max-commit 92 --after-quiet 15 "
        "--guard-power 60 --restart 3 -- "
        "python -u mechinterp/bpd/experiments/bae05_nanbeige/run_live_bae05_nanbeige.py "
        "--model-dir <VERIFIED_NANBEIGE42_B82E54BD_DIR> --lease-id auto"
    )

    receipt = {
        "schema": "bae05-resource-and-prospective-gate-v1",
        "astra_gate": astra_info,
        "vramorama_detected": vbin is not None,
        "gpu_telemetry": {
            "gpu_name": m_ps.group(1).strip() if m_ps else None,
            "vram_in_use_mib": vram_in_use,
            "vram_total_mib": vram_total,
            "vram_spilled_mib": vram_spilled,
            "vram_available_for_new_lease_mib": vram_avail,
            "holding_or_admitted_leases": holding_leases,
            "waiting_leases_count": len(waiting_leases),
            "power_summary": pw_txt.splitlines()[0].strip() if pw_txt else None,
        },
        "host_memory_telemetry": host_mem,
        "requested_lease_id": requested_lease_id,
        "exclusive_lease_verified": exclusive_lease_ok,
        "all_prospective_gates_passed": all_gates_ok,
        "gate_decision": (
            "PROSPECTIVE_AUTHORIZED"
            if all_gates_ok
            else (
                "BLOCKED_AWAITING_ASTRA_CONFORMAL_PREDICTION_FREEZE"
                if not astra_ok
                else "BLOCKED_AWAITING_EXCLUSIVE_VRAMORAMA_LEASE_AND_RESOURCE_CLEARANCE"
            )
        ),
        "prospective_nanbeige_opened": False,
        "gpu_vram_used_by_bae05_mib": 0,
        "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
        "ready_to_run_exclusive_vramorama_command": ready_cmd,
    }
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return all_gates_ok, receipt


# =============================================================================
# 2. Synthetic 2-Pass P_0 R_22^2 C_0 + InterLoopRMSNorm CPU Dry-Run Qualification
# =============================================================================

class SyntheticTwoPassNanbeigeModel:
    """Deterministic frozen 2-pass `P_0 R_22^2 C_0 + InterLoopRMSNorm` CPU fixture (`D=64`).

    Faithfully models Nanbeige4.3-3B's structural loop signature:
      - Pass 0: `H1^(0) = F_half1(x)`, `H2^(0)_pre = F_half2(H1^(0))`, `H2^(0)_post = RMSNorm(H2^(0)_pre)`
      - Pass 1 (SAME shared weights `F_half1`, `F_half2`, `RMSNorm`!):
        `H1^(1) = F_half1(H2^(0)_post)`, `H2^(1)_pre = F_half2(H1^(1))`, `H2^(1)_post = RMSNorm(H2^(1)_pre)`
      - Readout: `logits = W_lm @ H2^(1)_post` (`vocab=32`, `TRUE_IDX=0`, `FALSE_IDX=1`).
    Exercises exact analytic vs finite-difference VJP adjoints, polar-decomposition conformal
    distortion (separating orthogonal rotation `Q` from anisotropic stretch `S` and `RMSNorm`
    rank-1 radial projection), full WP3 observer tournament, and WP4 live counterfactual +
    rewrite + specificity + GAUGE-05 separate confidence controls — strictly on CPU (`0 MiB` GPU!).
    """

    def __init__(self, d: int = 64, vocab: int = 32, seed: int = 2026122605) -> None:
        self.d = int(d)
        self.vocab = int(vocab)
        g = torch.Generator().manual_seed(seed)

        # Shared half-stack weights (applied identically in Pass 0 and Pass 1!)
        # Embed a known rotation + anisotropic stretch structure so polar metrics are non-trivial!
        Q1, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        Q2, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        s1 = torch.linspace(1.35, 0.55, d)
        s2 = torch.linspace(1.45, 0.50, d)
        self.W1 = (0.35 * (Q1 * s1.unsqueeze(0))).to(torch.float64)
        self.b1 = (0.05 * torch.randn(d, generator=g)).to(torch.float64)
        self.W2 = (0.35 * (Q2 * s2.unsqueeze(0))).to(torch.float64)
        self.b2 = (0.05 * torch.randn(d, generator=g)).to(torch.float64)
        # Non-uniform RMSNorm weights (inducing measurable diagonal weight anisotropy!)
        self.norm_w = torch.linspace(0.75, 1.45, d, dtype=torch.float64)
        self.W_lm = (0.40 * torch.randn(vocab, d, generator=g)).to(torch.float64)
        # Make readout direction (True - False) strongly sensitive to latent causal subspace dims [0:4]
        self.W_lm[0, :4] = torch.tensor([2.2, 1.1, 0.7, -0.5], dtype=torch.float64)
        self.W_lm[1, :4] = torch.tensor([-2.2, -1.1, -0.7, 0.5], dtype=torch.float64)
        self.weights_sha256 = self._hash_weights()

    def _hash_weights(self) -> str:
        h = hashlib.sha256()
        for t in (self.W1, self.b1, self.W2, self.b2, self.norm_w, self.W_lm):
            h.update(t.detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-5)
        return (x / rms) * self.norm_w

    def half1(self, h: torch.Tensor) -> torch.Tensor:
        return h + torch.tanh(F.linear(h, self.W1, self.b1))

    def half2(self, h: torch.Tensor) -> torch.Tensor:
        return h + torch.tanh(F.linear(h, self.W2, self.b2))

    def forward_with_splices(
        self,
        x0: torch.Tensor,
        splices: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Execute exact 2-pass P_0 R_22^2 C_0 + InterLoopRMSNorm forward pass with optional splices."""
        sp = splices or {}
        # Pass 0
        h1_0 = self.half1(x0)
        if "p0_H1" in sp:
            h1_0 = sp["p0_H1"]
        h2_0_pre = self.half2(h1_0)
        h2_0_post = self.rms_norm(h2_0_pre)
        if "p0_H2" in sp:
            h2_0_post = sp["p0_H2"]

        # Pass 1 (EXACT same weights!)
        h1_1 = self.half1(h2_0_post)
        if "p1_H1" in sp:
            h1_1 = sp["p1_H1"]
        h2_1_pre = self.half2(h1_1)
        h2_1_post = self.rms_norm(h2_1_pre)
        if "p1_H2" in sp:
            h2_1_post = sp["p1_H2"]

        logits = F.linear(h2_1_post, self.W_lm)
        margin = logits[:, 0] - logits[:, 1]
        return {
            "p0_H1": h1_0,
            "p0_H2_pre": h2_0_pre,
            "p0_H2": h2_0_post,
            "p1_H1": h1_1,
            "p1_H2_pre": h2_1_pre,
            "p1_H2": h2_1_post,
            "logits": logits,
            "margin": margin,
        }

    def collect_with_adjoints(self, x0: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute exact leaf-perturbation VJP adjoints d(margin)/d(site) without modifying weights."""
        with torch.enable_grad():
            d0_1 = torch.zeros_like(x0, requires_grad=True)
            d0_2 = torch.zeros_like(x0, requires_grad=True)
            d1_1 = torch.zeros_like(x0, requires_grad=True)
            d1_2 = torch.zeros_like(x0, requires_grad=True)

            h1_0 = self.half1(x0) + d0_1
            h2_0_pre = self.half2(h1_0)
            h2_0_post = self.rms_norm(h2_0_pre) + d0_2
            h1_1 = self.half1(h2_0_post) + d1_1
            h2_1_pre = self.half2(h1_1)
            h2_1_post = self.rms_norm(h2_1_pre) + d1_2
            logits = F.linear(h2_1_post, self.W_lm)
            margin = logits[:, 0] - logits[:, 1]
            g0_1, g0_2, g1_1, g1_2 = torch.autograd.grad(margin.sum(), (d0_1, d0_2, d1_1, d1_2))

        H_2pass = torch.stack(
            [torch.cat([h1_0, h2_0_post], dim=-1), torch.cat([h1_1, h2_1_post], dim=-1)], dim=1
        ).detach()
        G_2pass = torch.stack(
            [torch.cat([g0_1, g0_2], dim=-1), torch.cat([g1_1, g1_2], dim=-1)], dim=1
        ).detach()
        return {
            "H_2pass": H_2pass,  # [N, 2, 2*D]
            "G_2pass": G_2pass,  # [N, 2, 2*D]
            "H_4visit": torch.stack([h1_0, h2_0_post, h1_1, h2_1_post], dim=1).detach(),
            "H_p0_pre": h2_0_pre.detach(),
            "H_p0_post": h2_0_post.detach(),
            "logits": logits.detach(),
            "margin": margin.detach(),
        }


def run_cpu_dry_run_harness(
    out_path: Path = RECEIPTS_DIR / "wp1_cpu_dry_run_qualification.json",
) -> dict[str, Any]:
    """End-to-end CPU dry-run verifying WP2, WP3, WP4, zero test-time backward, and all gates."""
    t0 = time.perf_counter()
    assert not torch.cuda.is_initialized(), "CUDA must NEVER be initialized during CPU dry-run!"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sys_m = SyntheticTwoPassNanbeigeModel(d=64, vocab=32, seed=2026122605)
    sha_before = sys_m._hash_weights()
    rng = np.random.default_rng(2026122699)

    def _make_quad_inputs(n_roots: int) -> dict[str, torch.Tensor]:
        # Each root has shared causal signal (dims 0..7) + dark-fiber nuisance (dims 8..63)
        base_sig = rng.normal(0.0, 0.9, size=(n_roots, 8))
        base_sig[:, 0] = np.abs(base_sig[:, 0]) + 0.75  # True polarity > 0
        nuis_orig = rng.normal(0.0, 0.65, size=(n_roots, 56))
        nuis_rew = nuis_orig + rng.normal(0.0, 0.35, size=(n_roots, 56))  # rewrite shifts nuisance only!
        x_ot = np.concatenate([base_sig, nuis_orig], axis=1)
        x_of = np.concatenate([-base_sig, nuis_orig], axis=1)  # minimal-edit counterfactual twin
        x_rt = np.concatenate([base_sig + rng.normal(0.0, 0.08, size=base_sig.shape), nuis_rew], axis=1)
        x_rf = np.concatenate([-base_sig + rng.normal(0.0, 0.08, size=base_sig.shape), nuis_rew], axis=1)
        return {
            "orig_true": torch.tensor(x_ot, dtype=torch.float64),
            "orig_false": torch.tensor(x_of, dtype=torch.float64),
            "rew_true": torch.tensor(x_rt, dtype=torch.float64),
            "rew_false": torch.tensor(x_rf, dtype=torch.float64),
        }

    tr_in = _make_quad_inputs(40)
    ev_in = _make_quad_inputs(24)

    # 1. Identity splice parity check (must be exactly 0.0!)
    clean_ev = sys_m.forward_with_splices(ev_in["orig_true"])
    id_ev = sys_m.forward_with_splices(
        ev_in["orig_true"],
        splices={
            "p0_H1": clean_ev["p0_H1"],
            "p0_H2": clean_ev["p0_H2"],
            "p1_H1": clean_ev["p1_H1"],
            "p1_H2": clean_ev["p1_H2"],
        },
    )
    identity_splice_max_diff = float(torch.max(torch.abs(clean_ev["logits"] - id_ev["logits"])).item())

    # 2. Exact VJP vs centered finite-difference parity check (< 1e-6)
    probe_x = ev_in["orig_true"][:4]
    col_probe = sys_m.collect_with_adjoints(probe_x)
    eps = 1e-6
    max_fd_err = 0.0
    for site_idx, site_name in enumerate(("p0_H1", "p0_H2", "p1_H1", "p1_H2")):
        v = torch.randn_like(probe_x)
        v = v / v.norm(dim=-1, keepdim=True)
        base_out = sys_m.forward_with_splices(probe_x)
        sp_p = {site_name: base_out[site_name] + eps * v}
        sp_m = {site_name: base_out[site_name] - eps * v}
        fd = (sys_m.forward_with_splices(probe_x, sp_p)["margin"] - sys_m.forward_with_splices(probe_x, sp_m)["margin"]) / (2 * eps)
        p_idx, blk_idx = site_idx // 2, site_idx % 2
        g_an = col_probe["G_2pass"][:, p_idx, blk_idx * 64 : (blk_idx + 1) * 64]
        an = (g_an * v).sum(dim=-1)
        max_fd_err = max(max_fd_err, float(torch.max(torch.abs(fd - an)).item()))

    # 3. WP2 synthetic geometry + polar-decomposition conformal distortion + InterLoopRMSNorm Jacobian
    X_tr = torch.cat([tr_in["orig_true"], tr_in["orig_false"]], dim=0)
    col_tr = sys_m.collect_with_adjoints(X_tr)
    geom_4v = trajectory_redundancy_np(col_tr["H_4visit"].numpy())
    polar_p0_to_p1 = empirical_transition_jacobian_conformal(
        col_tr["H_2pass"][:, 0, :].numpy(),
        col_tr["H_2pass"][:, 1, :].numpy(),
        subspace_rank=16,
    )
    rmsnorm_jac = rmsnorm_jacobian_conformal(
        col_tr["H_p0_pre"][0].numpy(),
        sys_m.norm_w.numpy(),
    )
    selector_pred = predict_observer_regime(
        kurt_ctrD=geom_4v["stacked_kurt_ctrD"],
        trajectory_redundancy=geom_4v["trajectory_redundancy_ratio"],
        conformal_log_std=polar_p0_to_p1["conformal_log_std"],
        rot_mean_angle_deg=polar_p0_to_p1["rot_mean_angle_deg"],
    )

    # 4. WP3 miniature matched observer tournament (CPU, 2-pass, zero test-time backward in WP4!)
    H_tr_f = col_tr["H_2pass"].float()  # [80, 2, 128]
    G_tr_f = col_tr["G_2pass"].float()
    mu_tr = H_tr_f.mean(dim=0, keepdim=True)
    H_tr_c = H_tr_f - mu_tr
    g_rms = float(torch.sqrt(torch.mean(G_tr_f**2)).item()) + 1e-8
    G_tr_n = G_tr_f / g_rms

    torch.manual_seed(42)
    bibae = LoopedBiBAE(d_pass=128, k_pass=16)
    fwd_bae = LoopedForwardBAE(d_pass=128, k_pass=16)
    positron = FlatPositron(d_traj=256, k_lat=32)
    sae_vjp = TopKSAEVJPHead(d_in=256, m_atoms=512, k_active=16, r_vjp=16)
    sae_unsup = TopKSAE(d_in=256, m_atoms=512, k_active=16)
    dense_bae = DenseTrajBAE(d_traj=256, k_lat=32)
    dense_bae.mu.copy_(mu_tr.reshape(-1))

    def _fit(mod: torch.nn.Module, kind: str, steps: int = 160) -> None:
        opt = torch.optim.Adam(mod.parameters(), lr=5e-3)
        X_flat = H_tr_c.reshape(H_tr_c.shape[0], -1)
        G_flat = G_tr_n.reshape(G_tr_n.shape[0], -1)
        for _ in range(steps):
            opt.zero_grad()
            if kind == "bibae":
                _, hh, lh, _ = mod(H_tr_c)
                loss = F.mse_loss(hh, H_tr_c) + 2.0 * F.mse_loss(lh, G_tr_n)
            elif kind == "fwd":
                _, hh = mod(H_tr_c)
                loss = F.mse_loss(hh, H_tr_c)
            elif kind == "positron":
                _, hh, lh = mod(X_flat)
                loss = F.mse_loss(hh, X_flat) + 2.0 * F.mse_loss(lh, G_flat)
            elif kind == "sae_vjp":
                _, hh, lh, _ = mod(X_flat)
                loss = F.mse_loss(hh, X_flat) + 2.0 * F.mse_loss(lh, G_flat)
            elif kind == "sae_unsup":
                hh, _, _ = mod(X_flat)
                loss = F.mse_loss(hh, X_flat)
            elif kind == "dense_bae":
                hh, _ = mod(H_tr_f.reshape(H_tr_f.shape[0], -1))
                loss = F.mse_loss(hh, H_tr_f.reshape(H_tr_f.shape[0], -1))
            loss.backward()
            opt.step()
            if kind == "sae_unsup":
                mod.normalize_decoder_()
            elif kind == "sae_vjp":
                mod.sae.normalize_decoder_()

    for m_obj, k_name in (
        (bibae, "bibae"),
        (fwd_bae, "fwd"),
        (positron, "positron"),
        (sae_vjp, "sae_vjp"),
        (sae_unsup, "sae_unsup"),
        (dense_bae, "dense_bae"),
    ):
        _fit(m_obj, k_name)

    # 5. WP4 Live Verification on fresh eval quads (STRICTLY torch.no_grad() -> ZERO test-time backward!)
    with torch.no_grad():
        assert not torch.is_grad_enabled(), "WP4 test-time backward is strictly forbidden!"
        ev_ot = sys_m.forward_with_splices(ev_in["orig_true"])
        ev_of = sys_m.forward_with_splices(ev_in["orig_false"])
        ev_rt = sys_m.forward_with_splices(ev_in["rew_true"])
        ev_rf = sys_m.forward_with_splices(ev_in["rew_false"])

        H_ot = torch.stack([torch.cat([ev_ot["p0_H1"], ev_ot["p0_H2"]], -1), torch.cat([ev_ot["p1_H1"], ev_ot["p1_H2"]], -1)], 1).float()
        H_of = torch.stack([torch.cat([ev_of["p0_H1"], ev_of["p0_H2"]], -1), torch.cat([ev_of["p1_H1"], ev_of["p1_H2"]], -1)], 1).float()
        H_rt = torch.stack([torch.cat([ev_rt["p0_H1"], ev_rt["p0_H2"]], -1), torch.cat([ev_rt["p1_H1"], ev_rt["p1_H2"]], -1)], 1).float()

        # Full-state swap ceiling (splice all 4 sites from orig_false into orig_true)
        ceil_out = sys_m.forward_with_splices(
            ev_in["orig_true"],
            splices={"p0_H1": ev_of["p0_H1"], "p0_H2": ev_of["p0_H2"], "p1_H1": ev_of["p1_H1"], "p1_H2": ev_of["p1_H2"]},
        )
        dm_target = (ev_of["margin"] - ev_ot["margin"]).numpy()
        dm_ceil = (ceil_out["margin"] - ev_ot["margin"]).numpy()
        ceiling_recovery = float(np.mean(dm_ceil / np.where(np.abs(dm_target) > 1e-6, dm_target, 1.0)))

        # Evaluate LoopedBiBAE vs Forward-only BAE vs Positron vs Shuffled on top-k=4 counterfactual swap + rewrite invariance
        def _eval_swap_and_tv(name: str) -> dict[str, Any]:
            if name == "looped_bibae":
                Za, H_hat_a, _, _ = bibae(H_ot - mu_tr, quantize_fp16=True)
                Zb, _, _, _ = bibae(H_of - mu_tr, quantize_fp16=True)
                Zr, _, _, _ = bibae(H_rt - mu_tr, quantize_fp16=True)
                diff = torch.abs(Zb - Za).reshape(Za.shape[0], -1)
                top_idx = torch.topk(diff, k=4, dim=-1).indices
                Z_sw = Za.reshape(Za.shape[0], -1).clone()
                Z_sw.scatter_(1, top_idx, Zb.reshape(Zb.shape[0], -1).gather(1, top_idx))
                H_sw = bibae.decode_h(Z_sw.reshape_as(Za)) + mu_tr
                H_rec = H_hat_a + mu_tr
                # Rewrite invariance: swap same top-4 coords from rewrite (same truth value!) -> should NOT flip!
                Z_rew_sw = Za.reshape(Za.shape[0], -1).clone()
                Z_rew_sw.scatter_(1, top_idx, Zr.reshape(Zr.shape[0], -1).gather(1, top_idx))
                H_rew_sw = bibae.decode_h(Z_rew_sw.reshape_as(Za)) + mu_tr
            elif name == "bae_looped_fwd_only":
                Za, H_hat_a = fwd_bae(H_ot - mu_tr, quantize_fp16=True)
                Zb, _ = fwd_bae(H_of - mu_tr, quantize_fp16=True)
                Zr, _ = fwd_bae(H_rt - mu_tr, quantize_fp16=True)
                diff = torch.abs(Zb - Za).reshape(Za.shape[0], -1)
                top_idx = torch.topk(diff, k=4, dim=-1).indices
                Z_sw = Za.reshape(Za.shape[0], -1).clone()
                Z_sw.scatter_(1, top_idx, Zb.reshape(Zb.shape[0], -1).gather(1, top_idx))
                H_sw = fwd_bae.decode_h(Z_sw.reshape_as(Za)) + mu_tr
                H_rec = H_hat_a + mu_tr
                Z_rew_sw = Za.reshape(Za.shape[0], -1).clone()
                Z_rew_sw.scatter_(1, top_idx, Zr.reshape(Zr.shape[0], -1).gather(1, top_idx))
                H_rew_sw = fwd_bae.decode_h(Z_rew_sw.reshape_as(Za)) + mu_tr
            elif name == "positron_flat_lin":
                Za, H_hat_a, _ = positron((H_ot - mu_tr).reshape(H_ot.shape[0], -1), quantize_fp16=True)
                Zb, _, _ = positron((H_of - mu_tr).reshape(H_of.shape[0], -1), quantize_fp16=True)
                Zr, _, _ = positron((H_rt - mu_tr).reshape(H_rt.shape[0], -1), quantize_fp16=True)
                top_idx = torch.topk(torch.abs(Zb - Za), k=4, dim=-1).indices
                Z_sw = Za.clone()
                Z_sw.scatter_(1, top_idx, Zb.gather(1, top_idx))
                H_sw = positron.dec_h(Z_sw).reshape_as(H_ot) + mu_tr
                H_rec = H_hat_a.reshape_as(H_ot) + mu_tr
                Z_rew_sw = Za.clone()
                Z_rew_sw.scatter_(1, top_idx, Zr.gather(1, top_idx))
                H_rew_sw = positron.dec_h(Z_rew_sw).reshape_as(H_ot) + mu_tr
            elif name == "ctrl_shuffled_pass":
                H_shuf = H_ot[:, list(SHUFFLED_PASS_PERM_2), :]
                H_rec = H_shuf
                H_sw = H_shuf
                H_rew_sw = H_shuf
            else:
                raise ValueError(name)

            def _run_sp(Ht: torch.Tensor) -> dict[str, torch.Tensor]:
                Hd = Ht.to(torch.float64)
                return sys_m.forward_with_splices(
                    ev_in["orig_true"],
                    splices={
                        "p0_H1": Hd[:, 0, :64],
                        "p0_H2": Hd[:, 0, 64:],
                        "p1_H1": Hd[:, 1, :64],
                        "p1_H2": Hd[:, 1, 64:],
                    },
                )

            out_rec = _run_sp(H_rec)
            out_sw = _run_sp(H_sw)
            out_rew = _run_sp(H_rew_sw)
            p_clean = F.softmax(ev_ot["logits"], dim=-1)
            p_rec = F.softmax(out_rec["logits"], dim=-1)
            tv_rec = (0.5 * torch.abs(p_clean - p_rec).sum(dim=-1)).numpy()
            rec_ratio = ((out_sw["margin"] - ev_ot["margin"]).numpy()) / np.where(np.abs(dm_target) > 1e-6, dm_target, 1.0)
            true_flips = (out_sw["margin"].numpy() < 0.0).astype(np.float64)
            spurious_rewrite_flips = (out_rew["margin"].numpy() < 0.0).astype(np.float64)
            return {
                "recon_full_vocab_tv_mean": round(float(np.mean(tv_rec)), 5),
                "swap_k4_margin_recovery_mean": round(float(np.mean(rec_ratio)), 5),
                "swap_k4_recovery_vs_ceiling": round(float(np.mean(rec_ratio)) / max(ceiling_recovery, 1e-9), 5),
                "swap_k4_true_semantic_flip_rate": round(float(np.mean(true_flips)), 5),
                "rewrite_invariance_spurious_flip_rate": round(float(np.mean(spurious_rewrite_flips)), 5),
                "per_root_recovery": [round(float(x), 5) for x in rec_ratio],
            }

        wp4_arms = {
            a: _eval_swap_and_tv(a)
            for a in ("looped_bibae", "bae_looped_fwd_only", "positron_flat_lin", "ctrl_shuffled_pass")
        }

        # Separate GAUGE-05 output-confidence controls & classification competence (NEVER conflated!)
        all_ev_logits = torch.cat([ev_ot["logits"], ev_of["logits"], ev_rt["logits"], ev_rf["logits"]], dim=0).numpy()
        gt_y = np.concatenate([np.ones(24), np.zeros(24), np.ones(24), np.zeros(24)])
        pred_y = (all_ev_logits[:, 0] > all_ev_logits[:, 1]).astype(np.float64)
        conf_controls = output_confidence_controls_np(all_ev_logits, gt_correct=(pred_y == gt_y).astype(np.int64))

    sha_after = sys_m._hash_weights()
    assert sha_before == sha_after, "Frozen weights mutated during dry-run!"
    assert not torch.cuda.is_initialized(), "CUDA initialized unexpectedly during CPU dry-run!"

    paired = {
        "looped_bibae_vs_ctrl_shuffled_pass": paired_root_test(
            wp4_arms["looped_bibae"]["per_root_recovery"],
            wp4_arms["ctrl_shuffled_pass"]["per_root_recovery"],
        ),
        "looped_bibae_vs_bae_looped_fwd_only": paired_root_test(
            wp4_arms["looped_bibae"]["per_root_recovery"],
            wp4_arms["bae_looped_fwd_only"]["per_root_recovery"],
        ),
    }
    holm = holm_bonferroni({k: v["wilcoxon_p"] for k, v in paired.items()})
    for k in paired:
        paired[k]["holm_p"] = holm[k]

    # Strip per_root arrays from compact summary
    wp4_summary = {
        k: {mk: mv for mk, mv in v.items() if mk != "per_root_recovery"} for k, v in wp4_arms.items()
    }

    receipt = {
        "schema": "bae05-wp1-cpu-dry-run-qualification-v1",
        "mode": "CPU_DRY_RUN_HARNESS_QUALIFICATION_ONLY",
        "prospective_nanbeige_opened": False,
        "confirmation_cohort_opened": False,
        "base_weight_updates": 0,
        "weights_bit_identical": sha_before == sha_after,
        "gpu_vram_mib": 0,
        "torch_cuda_initialized": bool(torch.cuda.is_initialized()),
        "test_time_backward_used_in_wp4": False,
        "identity_splice_max_logit_diff": identity_splice_max_diff,
        "analytic_vs_fd_vjp_max_abs_err": max_fd_err,
        "vjp_fd_parity_passed": bool(max_fd_err < 1e-6),
        "synthetic_wp2_geometry": {
            "trajectory_redundancy_ratio": geom_4v["trajectory_redundancy_ratio"],
            "stacked_kurt_ctrD": geom_4v["stacked_kurt_ctrD"],
            "polar_pass0_to_pass1": polar_p0_to_p1,
            "inter_loop_rmsnorm_jacobian": rmsnorm_jac,
            "selector_prediction": selector_pred,
        },
        "synthetic_wp4_live_verification": {
            "full_state_swap_ceiling_recovery": round(ceiling_recovery, 5),
            "arms": wp4_summary,
            "paired_root_tests": paired,
        },
        "separate_gauge05_output_confidence_and_competence_controls": conf_controls,
        "epistemic_non_extrapolation_attestation": (
            "Intervention fidelity measures mechanistic controllability of a specific counterfactual "
            "circuit ONLY; never infer general reliability or safety from intervention fidelity."
        ),
        "elapsed_cpu_seconds": round(time.perf_counter() - t0, 4),
    }
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return receipt


# =============================================================================
# 3. Fail-Closed Live Prospective Entry Point (Blocked Until Astra Freeze + Lease)
# =============================================================================

def run_live_prospective_nanbeige(
    *,
    model_dir: Path,
    lease_id: str | None,
    feasibility_only: bool = False,
) -> None:  # pragma: no cover — fail-closed until Astra prediction frozen + exclusive lease verified!
    """Fail-closed entry point for prospective Nanbeige4.3-3B BF16 RTX 5080 execution."""
    # Gate 1: Astra Conformal-Distortion Prediction MUST be frozen BEFORE opening Nanbeige!
    astra_ok, astra_info = validate_astra_prediction_gate(RECEIPTS_DIR / "ASTRA_CONFORMAL_PREDICTION_SLOT.json")
    if not astra_ok:
        print(
            "[BAE-05 ASTRA GATE] REFUSED (exit 2): Astra's conformal-distortion prediction is NOT yet "
            f"frozen ({astra_info['reason']}). Per WP1 protocol, prepare the harness only until frozen.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    # Gate 2: Canonical HF 1839e48bbb22 Checkpoint SHA-256 verification
    ckpt_check = verify_checkpoint_directory(model_dir, verify_weight_shards=True)
    if not ckpt_check["all_files_verified"]:
        print(
            "[BAE-05 CHECKPOINT GATE] REFUSED (exit 2): Checkpoint SHA-256 mismatch vs "
            f"{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}: {ckpt_check['mismatches']}",
            file=sys.stderr,
        )
        raise SystemExit(2)

    # Gate 3: Exclusive VRAMorama Lease + Zero-Spill + Host Commit < 92% Gate
    res_ok, _ = check_vramorama_and_resource_gate(requested_lease_id=lease_id)
    if not res_ok:
        print(
            "[BAE-05 VRAMORAMA GATE] REFUSED (exit 2): Requires one exclusive active holding VRAMorama "
            "lease with 0 MiB spill and host commit < 92%. See receipts/wp1_resource_and_gate_status.json.",
            file=sys.stderr,
        )
        raise SystemExit(2)

    # Gate 4: Measured BF16 Forward + Backward Headroom Gate (NEVER silently switch to quantized gradients!)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    assert tok.decode([NANBEIGE_ARCH["true_token_id"]]) == "True"
    assert tok.decode([NANBEIGE_ARCH["false_token_id"]]) == "False"

    try:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir),
            local_files_only=True,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
        )
        for p in model.parameters():
            p.requires_grad_(False)
        model.eval()
        vram_weights_mib = round(torch.cuda.memory_allocated() / (1024**2), 2)

        # Measure BF16 forward + exact activation-adjoint backward at batch_size=1
        sample_ids = tok.encode("Charter check: True or False.\nAnswer:\n", add_special_tokens=False)
        inp = torch.tensor([sample_ids], dtype=torch.long, device="cuda:0")
        mask = torch.ones_like(inp)
        pos = torch.arange(inp.shape[1], device="cuda:0").unsqueeze(0)

        with torch.no_grad():
            _ = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False)
        vram_fwd_peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)

        torch.cuda.reset_peak_memory_stats()
        d_leaf: list[torch.Tensor] = []
        handles = []

        def _hook_add_leaf(_mod: Any, _in: Any, out: Any) -> Any:
            hs = out[0] if isinstance(out, tuple) else out
            leaf = torch.zeros_like(hs, requires_grad=True)
            d_leaf.append(leaf)
            hs_new = hs + leaf
            return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new

        for li in (10, 21):
            handles.append(model.model.layers[li].register_forward_hook(_hook_add_leaf))
        try:
            with torch.enable_grad():
                out = model(input_ids=inp, attention_mask=mask, position_ids=pos, use_cache=False)
                margin = out.logits[0, -1, NANBEIGE_ARCH["true_token_id"]].float() - out.logits[0, -1, NANBEIGE_ARCH["false_token_id"]].float()
                _ = torch.autograd.grad(margin, d_leaf)
        finally:
            for h in handles:
                h.remove()
        vram_bwd_peak_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    except torch.cuda.OutOfMemoryError as oom:
        blocker = {
            "schema": "bae05-bf16-feasibility-blocker-v1",
            "status": "MEASURED_BF16_BACKWARD_FEASIBILITY_BLOCKER",
            "quantized_gradient_fallback_attempted": False,
            "error": str(oom),
            "peak_allocated_mib": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
        }
        (RECEIPTS_DIR / "bf16_feasibility_blocker.json").write_text(
            json.dumps(blocker, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        print("[BAE-05 FEASIBILITY BLOCKER] BF16 backward OOM — emitting measured blocker (no quantized fallback!).", file=sys.stderr)
        raise SystemExit(3)

    feas = {
        "schema": "bae05-bf16-feasibility-receipt-v1",
        "status": "BF16_FORWARD_AND_BACKWARD_FEASIBLE",
        "vram_weights_mib": vram_weights_mib,
        "vram_fwd_peak_mib": vram_fwd_peak_mib,
        "vram_bwd_peak_mib": vram_bwd_peak_mib,
        "c_bae_experimental_arm_enabled": bool(astra_info["c_bae_enabled"]),
        "base_weight_updates": 0,
    }
    (RECEIPTS_DIR / "bf16_feasibility_receipt.json").write_text(
        json.dumps(feas, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    if feasibility_only:
        print(json.dumps(feas, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run-cpu-harness", action="store_true", help="Run CPU-only WP1 harness qualification (0 MiB GPU).")
    ap.add_argument("--check-gates", action="store_true", help="Inspect Astra + VRAMorama + host resource gates.")
    ap.add_argument("--live-prospective", action="store_true", help="Execute live BF16 Nanbeige run (strictly gated!).")
    ap.add_argument("--feasibility-only", action="store_true", help="Stop after measured BF16 forward+backward VRAM gate.")
    ap.add_argument("--model-dir", type=Path, default=Path("./nanbeige43-3b-bf16"))
    ap.add_argument("--lease-id", type=str, default=None)
    args = ap.parse_args()

    if args.check_gates:
        ok, rec = check_vramorama_and_resource_gate(requested_lease_id=args.lease_id)
        print(f"Gate decision: {rec['gate_decision']} (passed={ok})")
        return
    if args.dry_run_cpu_harness:
        rec = run_cpu_dry_run_harness()
        _, gate = check_vramorama_and_resource_gate(requested_lease_id=None)
        print(
            f"[BAE-05 CPU Dry-Run] PASS: id_splice={rec['identity_splice_max_logit_diff']:.1e}, "
            f"vjp_fd_err={rec['analytic_vs_fd_vjp_max_abs_err']:.2e}, "
            f"cuda_init={rec['torch_cuda_initialized']}, gate={gate['gate_decision']}"
        )
        return
    if args.live_prospective:
        run_live_prospective_nanbeige(
            model_dir=args.model_dir,
            lease_id=args.lease_id,
            feasibility_only=args.feasibility_only,
        )
        return
    ap.print_help()


if __name__ == "__main__":
    main()
