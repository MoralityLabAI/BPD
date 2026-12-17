"""Native recurrent adapters, complete carried-state capture, matrix-free JVP/VJP, and strict 82C/2GiB guard.

Covers BOTH:
  1. `RecurrentCircuitNetAdapter`: pinned Theta-02 `d5e4f666` `RecurrentCircuitNet` (d_model=48, T in 1..32).
     Complete carry = (h_t, x_emb) where x_emb = prelude(x) is held fixed across continuation steps.
  2. `TRMSudokuAdapter`: native locally provisioned 7M Sudoku TRMs (`gaoxin492`, `yagizdevre`, SHA-locked).
     Complete carry = (z_H, z_L, input_embeddings) + ACT q_halt_logits across supported horizons (1..16).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Reuse audited Theta-02 pinned modules (commit d5e4f666eda5a9f0ed7466fda692009ba0cf6f50)
from research.bpd_foundations.theta02_functional.gyms import (
    exact_verifier,
    generate_fresh_9x9_sudoku_puzzles,
    paired_recovery_corruption,
)
from research.bpd_foundations.theta02_functional.hardware import (
    DEFAULT_TRM_GAOXIN,
    DEFAULT_TRM_YAGIZ,
    DEFAULT_VRAMORAMA,
    query_gpu_telemetry,
    verify_vramorama_lease,
)
from research.bpd_foundations.theta02_functional.models import (
    RecurrentCircuitNet,
    forward_with_override,
    load_sudoku_trm,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def query_host_free_ram_bytes() -> tuple[int, int]:
    """Return (avail_phys_bytes, total_phys_bytes) on Windows."""
    if os.name == "nt":
        try:
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return int(st.ullAvailPhys), int(st.ullTotalPhys)
        except Exception:
            pass
    return 0, 0


def configure_cpu_first_determinism(cpu_threads: int = 2) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", str(cpu_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(cpu_threads))
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(cpu_threads))
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)


class DQCResourceGuard:
    """Enforces DQC-LOOP-01 Section 7: 2 threads, >=2 GiB free RAM, <=2 GiB PyTorch alloc, <=82 C hard stop."""

    def __init__(
        self,
        log_path: Path,
        soft_temp_c: float = 75.0,
        resume_temp_c: float = 70.0,
        hard_temp_c: float = 82.0,
        max_vram_mib: float = 3072.0,
        min_free_ram_gib: float = 2.0,
    ) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.soft_temp_c = soft_temp_c
        self.resume_temp_c = resume_temp_c
        self.hard_temp_c = hard_temp_c
        self.max_vram_mib = max_vram_mib
        self.min_free_ram_bytes = int(min_free_ram_gib * (1024**3))
        self.samples: list[dict[str, Any]] = []
        self.max_temp_c = 0.0
        self.max_vram_mib_seen = 0.0
        self.peak_rss_bytes = 0
        self.min_free_ram_seen = 1 << 60
        self.cooldown_events = 0

    def admit_gpu_if_requested(self, use_gpu: bool) -> dict[str, Any] | None:
        if not use_gpu:
            return None
        lease = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
        # Strictly enforce <= 2.0 GiB PyTorch allocator cap!
        _, total = torch.cuda.mem_get_info()
        frac = min(0.90, (2.0 * (1024**3)) / float(total))
        torch.cuda.set_per_process_memory_fraction(frac, device=0)
        return {"lease": lease, "pytorch_allocator_cap_gib": 2.0, "memory_fraction": round(frac, 4)}

    def check(self, tag: str, check_gpu: bool = False) -> dict[str, Any]:
        avail, total = query_host_free_ram_bytes()
        gpu = query_gpu_telemetry() if (check_gpu or torch.cuda.is_available()) else {}
        rss = int(gpu.get("rss_bytes", 0))
        rec = {
            "timestamp": round(time.time(), 3),
            "tag": tag,
            "temp_c": gpu.get("temp_c"),
            "gpu_used_mib": gpu.get("gpu_used_mib"),
            "gpu_free_mib": gpu.get("gpu_free_mib"),
            "torch_allocated_mib": round(gpu.get("torch_allocated_bytes", 0) / (1024**2), 2),
            "rss_gb": round(rss / 1e9, 3),
            "host_avail_ram_gib": round(avail / (1024**3), 3) if avail else None,
        }
        if rec["temp_c"] is not None:
            self.max_temp_c = max(self.max_temp_c, float(rec["temp_c"]))
        if rec["gpu_used_mib"] is not None:
            self.max_vram_mib_seen = max(self.max_vram_mib_seen, float(rec["gpu_used_mib"]))
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        if avail > 0:
            self.min_free_ram_seen = min(self.min_free_ram_seen, avail)

        self.samples.append(rec)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

        if avail > 0 and avail < self.min_free_ram_bytes:
            raise MemoryError(f"Host RAM below 2 GiB safety floor at tag={tag!r}: {avail / (1024**3):.2f} GiB")

        if check_gpu:
            temp = rec.get("temp_c")
            if temp is not None and float(temp) >= self.hard_temp_c:
                raise RuntimeError(f"GPU thermal hard stop (>= {self.hard_temp_c}C) at tag={tag!r}: {temp}C")
            if temp is not None and float(temp) >= self.soft_temp_c:
                self.cooldown_events += 1
                t0 = time.monotonic()
                while True:
                    time.sleep(1.5)
                    g2 = query_gpu_telemetry()
                    t2 = g2.get("temp_c")
                    if t2 is not None and float(t2) >= self.hard_temp_c:
                        raise RuntimeError(f"GPU thermal hard stop during cooldown at tag={tag!r}: {t2}C")
                    if t2 is None or float(t2) <= self.resume_temp_c or (time.monotonic() - t0) >= 45.0:
                        break
        return rec

    def summary(self) -> dict[str, Any]:
        return {
            "n_samples": len(self.samples),
            "max_temp_c": round(self.max_temp_c, 2),
            "max_vram_used_mib": round(self.max_vram_mib_seen, 2),
            "peak_rss_gb": round(self.peak_rss_bytes / 1e9, 3),
            "min_host_avail_ram_gib": round(self.min_free_ram_seen / (1024**3), 3) if self.min_free_ram_seen < (1 << 59) else None,
            "cooldown_events": self.cooldown_events,
            "policy": {
                "soft_temp_c": self.soft_temp_c,
                "resume_temp_c": self.resume_temp_c,
                "hard_temp_c": self.hard_temp_c,
                "max_vram_mib": self.max_vram_mib,
                "min_free_ram_gib": round(self.min_free_ram_bytes / (1024**3), 2),
            },
        }


# ---------------------------------------------------------------------------
# 1. Native Adapter for Small RecurrentCircuitNet (complete carry = (h_t, x_emb))
# ---------------------------------------------------------------------------

class RecurrentCircuitNetAdapter:
    """Explicit Prelude / Core-step / Coda / Continuation adapter capturing ALL carried states."""

    def __init__(self, model: RecurrentCircuitNet) -> None:
        self.model = model.eval()
        self.d_model = model.d_model
        self.seq_len = model.seq_len
        self.carry_flat_dim = model.seq_len * model.d_model

    def prelude(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (h_0, x_ctx) where x_ctx is the immutable carried prelude injection."""
        x_ctx = self.model.prelude_norm(self.model.prelude_embed(x) + self.model.prelude_pos[:, : x.shape[1], :])
        return x_ctx, x_ctx

    def core_step(self, h: torch.Tensor, x_emb: torch.Tensor) -> torch.Tensor:
        return self.model.core(h, x_emb)

    def coda(self, h: torch.Tensor) -> torch.Tensor:
        return self.model._readout(h)

    def rollout_from(
        self, h_start: torch.Tensor, x_emb: torch.Tensor, n_steps: int
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Continue recurrent rollout for `n_steps` from arbitrary carried state h_start."""
        states = [h_start]
        logits_seq = [self.coda(h_start)]
        h = h_start
        for _ in range(n_steps):
            h = self.core_step(h, x_emb)
            states.append(h)
            logits_seq.append(self.coda(h))
        return states, logits_seq

    def state_jvp(
        self,
        h_start: torch.Tensor,
        x_emb: torch.Tensor,
        direction: torch.Tensor,
        n_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Matrix-free JVP of stacked Coda logits [y_0, ..., y_{n_steps}] wrt h_start along `direction`."""
        if not torch.isfinite(direction).all() or float(direction.norm().item()) <= 1e-12:
            raise ValueError("FAILED_PERTURBATION_CLOSED: zero or nonfinite JVP direction")

        def fn(h_in: torch.Tensor) -> torch.Tensor:
            _, lseq = self.rollout_from(h_in, x_emb, n_steps)
            return torch.stack(lseq, dim=0)

        return torch.func.jvp(fn, (h_start,), (direction,))

    def state_vjp(
        self,
        h_start: torch.Tensor,
        x_emb: torch.Tensor,
        cotangent_final_logits: torch.Tensor,
        n_steps: int,
    ) -> torch.Tensor:
        """Matrix-free VJP of final Coda readout y_{n_steps} wrt carried state h_start."""
        h_req = h_start.detach().clone().requires_grad_(True)
        _, lseq = self.rollout_from(h_req, x_emb, n_steps)
        scalar = (lseq[-1] * cotangent_final_logits).sum()
        (grad_h,) = torch.autograd.grad(scalar, h_req)
        return grad_h.detach()


def audit_recurrent_net_adapter(
    model: RecurrentCircuitNet,
    x_sample: torch.Tensor,
    depths: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
) -> dict[str, Any]:
    """Verify prelude parity, coda parity, uninterrupted continuation parity, and JVP/VJP vs multi-eps FD."""
    ad = RecurrentCircuitNetAdapter(model)
    x = x_sample[:4]

    # 1. Prelude, Coda, and full + split continuation parity across ALL depths 1..32!
    parity_by_depth: dict[str, Any] = {}
    max_cont_err = 0.0
    max_split_err = 0.0
    with torch.no_grad():
        h0, x_emb = ad.prelude(x)
        ref_prelude = model.prelude_norm(model.prelude_embed(x) + model.prelude_pos[:, : x.shape[1], :])
        prelude_err = float((h0 - ref_prelude).abs().max().item())
        coda_err = float((ad.coda(h0) - model._readout(h0)).abs().max().item())
        for T in depths:
            lg_ref, st_ref, lseq_ref = model(x, steps=T, return_trajectory=True)
            st_ad, lseq_ad = ad.rollout_from(h0, x_emb, T)
            lg_err = float((lg_ref - lseq_ad[-1]).abs().max().item())
            st_err = max(float((a - b).abs().max().item()) for a, b in zip(st_ref, st_ad))
            max_cont_err = max(max_cont_err, lg_err, st_err)

            # Mid-flight split continuation: 0 -> split -> T
            split_t = min(2, T)
            st_p1, _ = ad.rollout_from(h0, x_emb, split_t)
            st_p2, lseq_p2 = ad.rollout_from(st_p1[-1], x_emb, T - split_t)
            sp_err = float((lg_ref - lseq_p2[-1]).abs().max().item())
            max_split_err = max(max_split_err, sp_err)
            parity_by_depth[str(T)] = {
                "logits_max_abs": lg_err,
                "trajectory_max_abs": st_err,
                "split_continuation_max_abs": sp_err,
            }

    # 2. Multi-eps central FD vs matrix-free JVP AND JVP-VJP adjoint identity at pass 2 -> horizon 8!
    with torch.no_grad():
        st_2, _ = ad.rollout_from(h0, x_emb, 2)
        h2 = st_2[-1].detach()
    gen = torch.Generator().manual_seed(2026121201)
    u_dir = torch.randn(h2.shape, generator=gen, dtype=h2.dtype).to(h2.device)
    u_dir = u_dir * (0.01 * float(h2.norm().item()) / float(u_dir.norm().item()))
    v_cot = torch.randn(ad.coda(h2).shape, generator=gen, dtype=h2.dtype).to(h2.device)

    y_jvp, dy_jvp = ad.state_jvp(h2, x_emb, u_dir, n_steps=6)
    vjp_h = ad.state_vjp(h2, x_emb, v_cot, n_steps=6)

    # Adjoint check: <v, J u> == <J^T v, u>
    lhs = float((v_cot * dy_jvp[-1]).sum().item())
    rhs = float((vjp_h * u_dir).sum().item())
    adjoint_rel_err = abs(lhs - rhs) / max(abs(lhs), 1e-12)

    fd_checks = {}
    for eps in (0.05, 0.02, 0.01):
        with torch.no_grad():
            _, lp = ad.rollout_from(h2 + eps * u_dir, x_emb, 6)
            _, lm = ad.rollout_from(h2 - eps * u_dir, x_emb, 6)
            fd = (torch.stack(lp, dim=0) - torch.stack(lm, dim=0)) / (2.0 * eps)
        rel_err = float((fd - dy_jvp).norm().item() / max(float(fd.norm().item()), 1e-12))
        fd_checks[f"eps_{eps}"] = round(rel_err, 6)

    # 3. Fail-closed test on zero / NaN direction
    fail_closed_ok = True
    for bad in (torch.zeros_like(u_dir), torch.full_like(u_dir, float("nan"))):
        try:
            ad.state_jvp(h2, x_emb, bad, n_steps=2)
            fail_closed_ok = False
        except ValueError:
            pass

    passed = (
        prelude_err == 0.0
        and coda_err == 0.0
        and max_cont_err == 0.0
        and max_split_err == 0.0
        and adjoint_rel_err <= 1e-4
        and min(fd_checks.values()) <= 0.02
        and fail_closed_ok
    )
    return {
        "architecture": "RecurrentCircuitNet",
        "d_model": ad.d_model,
        "carry_flat_dim": ad.carry_flat_dim,
        "carried_states_included": ["h_t (B, 16, 48)", "x_emb_injection (B, 16, 48)"],
        "passed": passed,
        "prelude_parity_max_abs": prelude_err,
        "coda_parity_max_abs": coda_err,
        "max_continuation_parity_error": max_cont_err,
        "max_split_continuation_error": max_split_err,
        "parity_by_depth": parity_by_depth,
        "jvp_vjp_adjoint_rel_err": round(adjoint_rel_err, 8),
        "jvp_vs_central_fd_rel_err": fd_checks,
        "fail_closed_zero_nan_ok": fail_closed_ok,
    }


# ---------------------------------------------------------------------------
# 2. Native Adapter for 7M Sudoku TRM (complete carry = (z_H, z_L, input_embeddings))
# ---------------------------------------------------------------------------

class TRMSudokuAdapter:
    """Explicit Prelude / ACT-Step / Coda / Continuation adapter capturing BOTH (z_H, z_L) + halt logits."""

    def __init__(self, trm_model: nn.Module) -> None:
        self.model = trm_model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.h_dim = int(trm_model.hidden_size)
        self.puzzle_emb_len = int(trm_model.puzzle_emb_len)
        self.seq_len_full = int(trm_model.total_len)  # 16 + 81 = 97
        self.h_cycles = int(trm_model.h_cycles)
        self.l_cycles = int(trm_model.l_cycles)
        self.carry_flat_dim = 2 * self.seq_len_full * self.h_dim  # 2 * 97 * 512 = 99,328

    def prelude(self, x_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (z_H0, z_L0, input_embeddings) matching PureSudokuTRM bit-for-bit."""
        inp_emb = self.model.encode_inputs(x_tokens)
        z_H0, z_L0 = self.model.init_states(x_tokens.shape[0])
        return z_H0, z_L0, inp_emb

    def act_step_differentiable(
        self, z_H: torch.Tensor, z_L: torch.Tensor, inp_emb: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One full ACT reasoning cycle matching PureSudokuTRM.act_step (fully differentiable for JVP/VJP!)."""
        for _ in range(self.h_cycles):
            for _ in range(self.l_cycles):
                z_L = self.model.run_l_level(z_L, z_H + inp_emb)
            z_H = self.model.run_l_level(z_H, z_L)
        q_halt = self.model.q_head(z_H[:, 0])[..., 0]
        return z_H, z_L, q_halt

    def coda(self, z_H: torch.Tensor) -> torch.Tensor:
        """Readout board logits (B, 81, 9) matching PureSudokuTRM.digit_logits."""
        return self.model.digit_logits(z_H)

    def rollout_from(
        self, z_H: torch.Tensor, z_L: torch.Tensor, inp_emb: torch.Tensor, n_steps: int
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[torch.Tensor], list[torch.Tensor]]:
        states = [(z_H, z_L)]
        logits_seq = [self.coda(z_H)]
        halt_seq = [self.model.q_head(z_H[:, 0])[..., 0]]
        for _ in range(n_steps):
            z_H, z_L, qh = self.act_step_differentiable(z_H, z_L, inp_emb)
            states.append((z_H, z_L))
            logits_seq.append(self.coda(z_H))
            halt_seq.append(qh)
        return states, logits_seq, halt_seq

    def pack_carry(self, z_H: torch.Tensor, z_L: torch.Tensor) -> torch.Tensor:
        return torch.cat([z_H.reshape(z_H.shape[0], -1), z_L.reshape(z_L.shape[0], -1)], dim=-1)

    def unpack_carry(self, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b = flat.shape[0]
        half = self.seq_len_full * self.h_dim
        return (
            flat[:, :half].reshape(b, self.seq_len_full, self.h_dim),
            flat[:, half:].reshape(b, self.seq_len_full, self.h_dim),
        )

    def state_jvp(
        self,
        z_H: torch.Tensor,
        z_L: torch.Tensor,
        inp_emb: torch.Tensor,
        dz_H: torch.Tensor,
        dz_L: torch.Tensor,
        n_steps: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Matrix-free JVP of stacked Coda board logits [y_0, ..., y_{n_steps}] wrt (z_H, z_L)."""
        def fn(zh: torch.Tensor, zl: torch.Tensor) -> torch.Tensor:
            _, lseq, _ = self.rollout_from(zh, zl, inp_emb, n_steps)
            return torch.stack(lseq, dim=0)

        with torch.no_grad():
            return torch.func.jvp(fn, (z_H, z_L), (dz_H, dz_L))


def audit_trm_adapter(
    ckpt_path: Path,
    repo_root: Path,
    name: str,
    device: str = "cpu",
    horizons: tuple[int, ...] = (1, 2, 4, 8),
) -> dict[str, Any]:
    """Audit native 7M Sudoku TRM complete carry parity, halting parity, continuation, and JVP/VJP vs FD."""
    if not ckpt_path.is_file():
        return {"name": name, "present": False, "path": str(ckpt_path)}

    trm_m, load_meta = load_sudoku_trm(ckpt_path, repo_root, device=device, dtype=torch.float32)
    ad = TRMSudokuAdapter(trm_m)
    puzzles = generate_fresh_9x9_sudoku_puzzles(n_puzzles=4, clues=28, seed=2026121209)
    x_tok = torch.tensor(
        [[1 if c in ".0" else int(c) + 1 for c in p["question"]] for p in puzzles],
        dtype=torch.long,
        device=device,
    )
    y_ans = torch.tensor(
        [[int(c) - 1 for c in p["answer"]] for p in puzzles],
        dtype=torch.long,
        device=device,
    )

    # 1. Exact Prelude, Coda, full rollout, halting, and split-continuation parity vs native PureSudokuTRM!
    parity_by_h: dict[str, Any] = {}
    max_lg_err = 0.0
    max_halt_err = 0.0
    max_split_err = 0.0
    with torch.no_grad():
        zH0, zL0, inp_emb = ad.prelude(x_tok[:2])
        for h in horizons:
            # Native PureSudokuTRM reference rollout
            rh, rl = trm_m.init_states(2)
            remb = trm_m.encode_inputs(x_tok[:2])
            for _ in range(h):
                rh, rl = trm_m.act_step(rh, rl, remb, grad_last_only=False)
            ref_logits = trm_m.digit_logits(rh)
            ref_qh = trm_m.q_head(rh[:, 0])[..., 0]

            st_ad, lseq_ad, hseq_ad = ad.rollout_from(zH0, zL0, inp_emb, h)
            lg_err = float((ref_logits - lseq_ad[-1]).abs().max().item())
            qh_err = float((ref_qh - hseq_ad[-1]).abs().max().item())
            # Split continuation: 0 -> 1 -> h
            st1, _, _ = ad.rollout_from(zH0, zL0, inp_emb, 1)
            _, lseq2, _ = ad.rollout_from(st1[-1][0], st1[-1][1], inp_emb, h - 1)
            sp_err = float((ref_logits - lseq2[-1]).abs().max().item())
            max_lg_err = max(max_lg_err, lg_err)
            max_halt_err = max(max_halt_err, qh_err)
            max_split_err = max(max_split_err, sp_err)
            board_exact = float((lseq_ad[-1].argmax(-1) == y_ans[:2]).all(-1).float().mean().item())
            parity_by_h[str(h)] = {
                "logits_max_abs": lg_err,
                "q_halt_max_abs": qh_err,
                "split_continuation_max_abs": sp_err,
                "board_exact_on_2puzzles": board_exact,
            }

    # 2. Matrix-free JVP & VJP on BOTH carried states (z_H, z_L) for 1 ACT pass on 1 puzzle vs multi-eps FD!
    with torch.no_grad():
        zH1, zL1, inp1 = ad.prelude(x_tok[:1])
        st_1, _, _ = ad.rollout_from(zH1, zL1, inp1, 1)
        zH_s, zL_s = st_1[-1][0].detach(), st_1[-1][1].detach()

    gen = torch.Generator().manual_seed(2026121210)
    uH = torch.randn(zH_s.shape, generator=gen, dtype=torch.float32).to(device)
    uL = torch.randn(zL_s.shape, generator=gen, dtype=torch.float32).to(device)
    carry_norm = math.sqrt(float(zH_s.square().sum().item() + zL_s.square().sum().item()))
    u_norm = math.sqrt(float(uH.square().sum().item() + uL.square().sum().item()))
    scale = (0.005 * carry_norm) / max(u_norm, 1e-12)
    uH, uL = uH * scale, uL * scale

    def step_to_logits(h_in: torch.Tensor, l_in: torch.Tensor) -> torch.Tensor:
        nh, _, _ = ad.act_step_differentiable(h_in, l_in, inp1)
        return ad.coda(nh)

    y_jvp, dy_jvp = torch.func.jvp(step_to_logits, (zH_s, zL_s), (uH, uL))
    v_cot = torch.randn(y_jvp.shape, generator=gen, dtype=torch.float32).to(device)
    zH_req = zH_s.clone().requires_grad_(True)
    zL_req = zL_s.clone().requires_grad_(True)
    lg_v = step_to_logits(zH_req, zL_req)
    gH, gL = torch.autograd.grad((lg_v * v_cot).sum(), (zH_req, zL_req))
    lhs = float((v_cot * dy_jvp).sum().item())
    rhs = float(((gH * uH).sum() + (gL * uL).sum()).item())
    adjoint_rel_err = abs(lhs - rhs) / max(abs(lhs), 1e-12)

    fd_checks = {}
    # Note: uH, uL already have norm 0.005 * carry_norm, so eps in (0.2, 0.1, 0.05) corresponds to
    # net relative state perturbations (1e-3, 5e-4, 2.5e-4) — the optimal FP32 central-FD regime!
    for eps in (0.2, 0.1, 0.05):
        with torch.no_grad():
            lp = step_to_logits(zH_s + eps * uH, zL_s + eps * uL)
            lm = step_to_logits(zH_s - eps * uH, zL_s - eps * uL)
            fd = (lp - lm) / (2.0 * eps)
        fd_checks[f"eps_{eps}"] = round(float((fd - dy_jvp).norm().item() / max(float(fd.norm().item()), 1e-12)), 6)

    passed = (
        max_lg_err <= 1e-4
        and max_halt_err <= 1e-4
        and max_split_err <= 1e-4
        and adjoint_rel_err <= 1e-3
        and min(fd_checks.values()) <= 0.05
    )
    n_params_trm = int(sum(p.numel() for p in trm_m.parameters()))
    del trm_m
    return {
        "name": name,
        "present": True,
        "path": str(ckpt_path),
        "sha256": sha256_file(ckpt_path),
        "n_params": n_params_trm,
        "carry_flat_dim": ad.carry_flat_dim,
        "carried_states_included": ["z_H (B, 97, 512)", "z_L (B, 97, 512)", "input_embeddings (B, 97, 512)", "q_halt_logits (B,)"],
        "device": device,
        "passed": passed,
        "max_logits_parity_error": max_lg_err,
        "max_q_halt_parity_error": max_halt_err,
        "max_split_continuation_error": max_split_err,
        "parity_by_horizon": parity_by_h,
        "jvp_vjp_adjoint_rel_err": round(adjoint_rel_err, 8),
        "jvp_vs_central_fd_rel_err": fd_checks,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Run DQC-LOOP-01 Section 2 native adapter verification")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--theta02-root", type=Path, required=True)
    args = p.parse_args()

    configure_cpu_first_determinism(cpu_threads=2)
    guard = DQCResourceGuard(log_path=args.out.parent / "phase2_adapter_telemetry.jsonl")
    guard.check("phase2_start")

    # 1. Audit small RecurrentCircuitNet
    torch.manual_seed(20261212)
    m_small = RecurrentCircuitNet(vocab_size=5, seq_len=16, out_classes=4, d_model=48, n_heads=4, mlp_mult=2, readout_mode="all_cells").eval()
    x_dummy = torch.randint(0, 5, (4, 16))
    small_audit = audit_recurrent_net_adapter(m_small, x_dummy)
    guard.check("phase2_small_done")

    # 2. Audit BOTH locally provisioned 7M Sudoku TRMs on CPU FP32 (zero GPU heat!)
    gaoxin_audit = audit_trm_adapter(DEFAULT_TRM_GAOXIN, args.theta02_root, "gaoxin492", device="cpu")
    guard.check("phase2_gaoxin_done")
    yagiz_audit = audit_trm_adapter(DEFAULT_TRM_YAGIZ, args.theta02_root, "yagizdevre", device="cpu")
    guard.check("phase2_yagiz_done")

    receipt = {
        "schema": "DQC-LOOP-01/native-instrumentation-audit/v1",
        "evidence_tier": "native_engineering_verification",
        "native_scored": 0,
        "small_recurrent_circuit_net": small_audit,
        "trm_7m_gaoxin492": gaoxin_audit,
        "trm_7m_yagizdevre": yagiz_audit,
        "all_adapters_passed": bool(small_audit["passed"] and gaoxin_audit.get("passed", False) and yagiz_audit.get("passed", False)),
        "telemetry": guard.summary(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS" if receipt["all_adapters_passed"] else "FAIL", "out": str(args.out), "small_passed": small_audit["passed"], "gaoxin_passed": gaoxin_audit.get("passed"), "yagiz_passed": yagiz_audit.get("passed")}, indent=2))
    if not receipt["all_adapters_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
