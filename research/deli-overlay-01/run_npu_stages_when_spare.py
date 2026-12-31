#!/usr/bin/env python3
"""Polite Spare-NPU Orchestrator for DELI-OVERLAY-01 (Phases 0B -> 1 -> 2 -> 3).

Yields cleanly with ~0% CPU and ~30 MB RAM until no external NPU process is running
and host RAM headroom >= 4.0 GB, then executes sequentially:
  1. Phase 0B: Q4 XDNA2 NPU parity & accuracy (40 stratified plays, Q0 then Q2)
  2. Phase 1 : Full 64-root sequential Q0 -> Q2 DeliHookBus capture (352 plays)
  3. Phase 2 : Identical-scale physical-block overlays & Anti-Goodhart #481 SAE/BAE progression
  4. Phase 3 : Genuine live causal ablations + dose-matched sham controls + EvalMath preflight
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deli_overlay.resources import enforce_zero_gpu_env, wait_for_spare_npu


def _run_step(name: str, cmd: list[str]) -> None:
    print(f"\n=== [orchestrator] START {name} ({time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}) ===", flush=True)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env)
    dt = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Step {name} failed with exit code {proc.returncode} after {dt:.1f}s")
    print(f"=== [orchestrator] DONE {name} in {dt:.1f}s ===", flush=True)


def main() -> None:
    enforce_zero_gpu_env()
    print("[orchestrator] Waiting politely for spare XDNA2 NPU (>= 4.0 GB RAM free)...", flush=True)
    snap = wait_for_spare_npu(min_free_ram_gb=4.0, poll_interval_s=20.0, max_wait_s=7200.0)
    print(f"[orchestrator] Spare NPU available! RAM free={snap.ram_available_gb:.2f}GB", flush=True)

    py = sys.executable
    _run_step("Phase 0B (q4_npu parity)", [py, "-u", str(SCRIPT_DIR / "run_phase0_qualification.py"), "--stage", "q4_npu"])
    _run_step("Phase 1 (64-root Q0->Q2 capture)", [py, "-u", str(SCRIPT_DIR / "run_phase1_capture_64roots.py"), "--arms", "Q0", "Q2"])
    _run_step("Phase 2 (overlay & Anti-Goodhart codecs)", [py, "-u", str(SCRIPT_DIR / "run_phase2_overlay_and_codecs.py")])
    _run_step("Phase 3 (live causal ablation & shams)", [py, "-u", str(SCRIPT_DIR / "run_phase3_live_ablation.py"), "--arms", "Q0", "Q2"])
    print("\n=== [orchestrator] ALL NPU STAGES COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
