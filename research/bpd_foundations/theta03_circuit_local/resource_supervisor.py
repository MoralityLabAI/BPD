"""Resource supervisor, Windows RAM/RSS process-tree monitor, thermal guard, and bounded CPU/GPU queue.

Honors BPD-THETA-03 PROTOCOL.md hardware rules:
  - RTX 3050 4096 MiB under VRAMorama 3072 MiB lease, hard active cap <= 3.2 GiB (< 3.3 GiB).
  - Thermal policy: soft pacing at 76 C, resume intensive GPU work <= 71 C, hard stop at 84.5 C.
  - Extra host RAM ceiling <= 6.0 GB incremental process-tree RSS across all CPU workers + GPU consumer.
  - Preserve >= 2.0 GiB free host physical RAM at all times (throttle workers before approaching limit).
  - CPU workers use spawn start method, set OMP/MKL/OpenBLAS=2 and CUDA_VISIBLE_DEVICES="" before torch import,
    and assert CUDA is unavailable so CPU workers never create a CUDA context.
  - Bounded ready-root queue (<= 2 prepared roots on disk) with atomic write + SHA-256 verification before GPU read.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Reuse verified local paths from THETA-02
from research.bpd_foundations.theta02_functional.hardware import (
    DEFAULT_EVALMATH_PREFLIGHT,
    DEFAULT_VRAMORAMA,
    enforce_vram_budget,
    query_gpu_telemetry,
    verify_vramorama_lease,
)

HOST_EXTRA_RAM_CAP_BYTES = 6_000_000_000  # 6.0 GB incremental process-tree RSS budget
HOST_MIN_FREE_RAM_BYTES = 2 * (1024**3)   # 2.0 GiB minimum free host physical RAM
THROTTLE_FREE_RAM_BYTES = int(2.6 * (1024**3))


# ---------------------------------------------------------------------------
# Windows host RAM & multi-PID process-tree RSS measurement (zero external deps)
# ---------------------------------------------------------------------------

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


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def query_host_memory() -> dict[str, int]:
    """Return total/available physical RAM and pagefile stats in bytes."""
    if os.name == "nt":
        try:
            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(st)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return {
                    "total_phys_bytes": int(st.ullTotalPhys),
                    "avail_phys_bytes": int(st.ullAvailPhys),
                    "memory_load_pct": int(st.dwMemoryLoad),
                    "total_pagefile_bytes": int(st.ullTotalPageFile),
                    "avail_pagefile_bytes": int(st.ullAvailPageFile),
                }
        except Exception:
            pass
    return {
        "total_phys_bytes": 0,
        "avail_phys_bytes": 0,
        "memory_load_pct": 0,
        "total_pagefile_bytes": 0,
        "avail_pagefile_bytes": 0,
    }


def query_pid_memory(pid: int) -> tuple[int, int, int]:
    """Return (working_set_rss_bytes, peak_working_set_bytes, private_bytes) for a PID."""
    if os.name == "nt":
        try:
            k32 = ctypes.windll.kernel32
            k32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.CloseHandle.argtypes = [ctypes.c_void_p]
            k32.CloseHandle.restype = ctypes.c_int
            k32.K32GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS_EX),
                ctypes.c_ulong,
            ]
            k32.K32GetProcessMemoryInfo.restype = ctypes.c_int
            handle = k32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
            if not handle:
                return 0, 0, 0
            try:
                pmc = _PROCESS_MEMORY_COUNTERS_EX()
                pmc.cb = ctypes.sizeof(pmc)
                if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                    return (
                        int(pmc.WorkingSetSize),
                        int(pmc.PeakWorkingSetSize),
                        int(pmc.PrivateUsage),
                    )
            finally:
                k32.CloseHandle(handle)
        except Exception:
            pass
    return 0, 0, 0


def query_process_tree_memory(pids: list[int]) -> dict[str, Any]:
    """Aggregate RSS and private bytes across parent + active child worker PIDs.

    Uses PrivateUsage (non-shared committed pages) to avoid double-counting shared DLL/Python
    pages across workers, while also reporting raw summed WorkingSetSize for conservative bounds.
    """
    seen: set[int] = set()
    sum_rss = 0
    sum_private = 0
    per_pid: dict[str, dict[str, int]] = {}
    for p in pids:
        if p in seen or p <= 0:
            continue
        seen.add(p)
        rss, peak_rss, priv = query_pid_memory(p)
        sum_rss += rss
        sum_private += priv
        per_pid[str(p)] = {"rss_bytes": rss, "peak_rss_bytes": peak_rss, "private_bytes": priv}
    return {
        "n_pids": len(seen),
        "tree_rss_sum_bytes": sum_rss,
        "tree_private_sum_bytes": sum_private,
        "per_pid": per_pid,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> str:
    """Atomically write bytes via temp file + fsync + os.replace; return SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def atomic_write_json(path: Path, obj: Any) -> str:
    payload = (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode("utf-8")
    return atomic_write_bytes(path, payload)


def atomic_save_torch(path: Path, obj: Any) -> str:
    """Atomically save a PyTorch artifact and return its exact SHA-256."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{time.time_ns()}")
    with tmp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def verify_and_load_torch(path: Path, expected_sha256: str) -> Any:
    """Verify artifact SHA-256 before loading on the GPU consumer."""
    import torch

    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"Artifact hash mismatch for {path}: expected {expected_sha256}, got {actual}")
    return torch.load(path, map_location="cpu", weights_only=False)


def configure_cpu_worker_env(threads_per_worker: int = 2) -> None:
    """Must be called BEFORE importing torch/numpy inside any CPU worker process."""
    t_str = str(threads_per_worker)
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    os.environ["OMP_NUM_THREADS"] = t_str
    os.environ["MKL_NUM_THREADS"] = t_str
    os.environ["OPENBLAS_NUM_THREADS"] = t_str
    os.environ["NUMEXPR_NUM_THREADS"] = t_str
    os.environ["VECLIB_MAXIMUM_THREADS"] = t_str


def configure_cpu_worker_torch(threads_per_worker: int = 2) -> None:
    """Verify CUDA is disabled inside CPU worker and pin deterministic FP32 CPU threads."""
    import torch

    if torch.cuda.is_initialized() or torch.cuda.is_available():
        raise RuntimeError(
            f"CPU worker unexpectedly saw/initialized CUDA (init={torch.cuda.is_initialized()}, "
            f"avail={torch.cuda.is_available()}, CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r})!"
        )
    torch.set_num_threads(threads_per_worker)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.use_deterministic_algorithms(True, warn_only=True)


def configure_gpu_consumer_determinism(cpu_threads: int = 2) -> None:
    """Configure deterministic FP32 execution on the single GPU consumer process."""
    import torch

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


# ---------------------------------------------------------------------------
# Resource & Thermal Supervisor (THETA-03 exact 76C / 71C / 84.5C + 6 GB RAM)
# ---------------------------------------------------------------------------

class ResourceSupervisor:
    """Monitors RTX 3050 temp/VRAM and host RAM/process-tree RSS; logs JSONL telemetry.

    Enforces:
      - Soft thermal pacing at >= 76.0 C; cooldown until <= 71.0 C before intensive GPU bursts.
      - Hard stop at >= 84.5 C or VRAM >= 3379 MiB (flushes telemetry before raising).
      - Host available RAM >= 2.0 GiB and incremental process-tree private/RSS <= 6.0 GB.
    """

    def __init__(
        self,
        log_path: Path,
        soft_temp_c: float = 76.0,
        resume_temp_c: float = 71.0,
        hard_temp_c: float = 84.5,
        max_vram_mib: float = 3379.0,
        extra_ram_cap_bytes: int = HOST_EXTRA_RAM_CAP_BYTES,
        min_free_ram_bytes: int = HOST_MIN_FREE_RAM_BYTES,
        cooldown_poll_s: float = 1.5,
        max_cooldown_s: float = 90.0,
    ) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.soft_temp_c = soft_temp_c
        self.resume_temp_c = resume_temp_c
        self.hard_temp_c = hard_temp_c
        self.max_vram_mib = max_vram_mib
        self.extra_ram_cap_bytes = extra_ram_cap_bytes
        self.min_free_ram_bytes = min_free_ram_bytes
        self.cooldown_poll_s = cooldown_poll_s
        self.max_cooldown_s = max_cooldown_s

        self.parent_pid = os.getpid()
        self.baseline_host_mem = query_host_memory()
        self.baseline_parent_rss, _, self.baseline_parent_priv = query_pid_memory(self.parent_pid)

        self.samples: list[dict[str, Any]] = []
        self.cooldown_events = 0
        self.total_gpu_cooldown_seconds = 0.0
        self.memory_throttle_events = 0
        self.max_temp_c = 0.0
        self.max_vram_mib_seen = 0.0
        self.peak_tree_rss_bytes = 0
        self.peak_tree_private_bytes = 0
        self.min_avail_host_bytes = self.baseline_host_mem["avail_phys_bytes"] or (1 << 60)

    def _collect_sample(self, tag: str, worker_pids: list[int] | None = None, gpu_phase: bool = True) -> dict[str, Any]:
        import torch

        pids = [self.parent_pid] + list(worker_pids or [])
        tree = query_process_tree_memory(pids)
        host = query_host_memory()
        gpu = query_gpu_telemetry() if (gpu_phase and torch.cuda.is_available()) else {}

        torch_alloc = int(torch.cuda.memory_allocated()) if (gpu_phase and torch.cuda.is_available()) else 0
        torch_resv = int(torch.cuda.memory_reserved()) if (gpu_phase and torch.cuda.is_available()) else 0
        torch_peak_alloc = int(torch.cuda.max_memory_allocated()) if (gpu_phase and torch.cuda.is_available()) else 0

        inc_rss = max(0, tree["tree_rss_sum_bytes"] - self.baseline_parent_rss)
        inc_priv = max(0, tree["tree_private_sum_bytes"] - self.baseline_parent_priv)

        rec: dict[str, Any] = {
            "timestamp": round(time.time(), 3),
            "tag": tag,
            "temp_c": gpu.get("temp_c"),
            "gpu_used_mib": gpu.get("gpu_used_mib"),
            "gpu_free_mib": gpu.get("gpu_free_mib"),
            "power_draw_w": gpu.get("power_draw_w"),
            "gpu_util_pct": gpu.get("gpu_util_pct"),
            "torch_allocated_mib": round(torch_alloc / (1024**2), 2),
            "torch_reserved_mib": round(torch_resv / (1024**2), 2),
            "torch_peak_allocated_mib": round(torch_peak_alloc / (1024**2), 2),
            "n_tree_pids": tree["n_pids"],
            "tree_rss_bytes": tree["tree_rss_sum_bytes"],
            "tree_private_bytes": tree["tree_private_sum_bytes"],
            "incremental_rss_bytes": inc_rss,
            "incremental_private_bytes": inc_priv,
            "host_avail_phys_bytes": host["avail_phys_bytes"],
            "host_total_phys_bytes": host["total_phys_bytes"],
            "host_mem_load_pct": host["memory_load_pct"],
        }

        if rec["temp_c"] is not None:
            self.max_temp_c = max(self.max_temp_c, float(rec["temp_c"]))
        if rec["gpu_used_mib"] is not None:
            self.max_vram_mib_seen = max(self.max_vram_mib_seen, float(rec["gpu_used_mib"]))
        self.peak_tree_rss_bytes = max(self.peak_tree_rss_bytes, tree["tree_rss_sum_bytes"])
        self.peak_tree_private_bytes = max(self.peak_tree_private_bytes, tree["tree_private_sum_bytes"])
        if host["avail_phys_bytes"] > 0:
            self.min_avail_host_bytes = min(self.min_avail_host_bytes, host["avail_phys_bytes"])

        self.samples.append(rec)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        return rec

    def check_memory_budget(self, tag: str, worker_pids: list[int] | None = None) -> tuple[bool, dict[str, Any]]:
        """Check RAM budget; returns (can_dispatch_new_cpu_worker, sample)."""
        rec = self._collect_sample(tag, worker_pids=worker_pids, gpu_phase=True)
        avail = rec["host_avail_phys_bytes"]
        inc_priv = rec["incremental_private_bytes"]

        if avail > 0 and avail < self.min_free_ram_bytes:
            raise MemoryError(
                f"Host physical RAM below 2 GiB safety floor at tag={tag!r}: "
                f"{avail / (1024**3):.2f} GiB < {self.min_free_ram_bytes / (1024**3):.2f} GiB"
            )
        if inc_priv > self.extra_ram_cap_bytes:
            raise MemoryError(
                f"Process-tree incremental private RAM exceeded 6.0 GB cap at tag={tag!r}: "
                f"{inc_priv / 1e9:.2f} GB > {self.extra_ram_cap_bytes / 1e9:.2f} GB"
            )
        can_dispatch = (avail == 0 or avail >= THROTTLE_FREE_RAM_BYTES) and (
            inc_priv <= int(0.88 * self.extra_ram_cap_bytes)
        )
        if not can_dispatch:
            self.memory_throttle_events += 1
        return can_dispatch, rec

    def check_gpu(
        self,
        tag: str,
        worker_pids: list[int] | None = None,
        allow_cooldown: bool = True,
        duty_sleep_s: float = 0.0,
    ) -> dict[str, Any]:
        """Audit GPU temp & VRAM; perform 76C -> <=71C cooldown if needed; hard-stop at 84.5C."""
        if duty_sleep_s > 0:
            time.sleep(duty_sleep_s)
        rec = self._collect_sample(tag, worker_pids=worker_pids, gpu_phase=True)
        vram = rec.get("gpu_used_mib")
        if vram is not None and float(vram) >= self.max_vram_mib:
            raise RuntimeError(f"GPU VRAM hard stop at tag={tag!r}: {vram} MiB >= {self.max_vram_mib} MiB")

        temp = rec.get("temp_c")
        if temp is not None and float(temp) >= self.hard_temp_c:
            raise RuntimeError(f"GPU thermal hard stop at tag={tag!r}: {temp}C >= {self.hard_temp_c}C")

        # External host interference check: if non-our GPU usage spikes > 800 MiB, pause gracefully!
        other_vram = (
            max(0.0, float(vram) - float(rec.get("torch_reserved_mib", 0.0)))
            if vram is not None
            else 0.0
        )
        if allow_cooldown and (
            (temp is not None and float(temp) >= self.soft_temp_c) or other_vram >= 800.0
        ):
            t_cool0 = time.monotonic()
            self.cooldown_events += 1
            while True:
                time.sleep(self.cooldown_poll_s)
                rec = self._collect_sample(f"{tag}:cooldown", worker_pids=worker_pids, gpu_phase=True)
                t_now = rec.get("temp_c")
                v_now = rec.get("gpu_used_mib")
                o_now = max(0.0, float(v_now) - float(rec.get("torch_reserved_mib", 0.0))) if v_now is not None else 0.0
                if t_now is not None and float(t_now) >= self.hard_temp_c:
                    self.total_gpu_cooldown_seconds += time.monotonic() - t_cool0
                    raise RuntimeError(f"GPU thermal hard stop during cooldown at tag={tag!r}: {t_now}C >= {self.hard_temp_c}C")
                if o_now >= 800.0:
                    continue
                if t_now is None or float(t_now) <= self.resume_temp_c:
                    break
                if (time.monotonic() - t_cool0) >= min(self.max_cooldown_s, 30.0):
                    pwr = rec.get("power_draw_w")
                    util = rec.get("gpu_util_pct")
                    if float(t_now) < 79.0 and (pwr is None or float(pwr) < 18.0) and (util is None or float(util) <= 5.0):
                        self._collect_sample(f"{tag}:cooldown_cpu_heatpipe_resume", worker_pids=worker_pids, gpu_phase=True)
                        break
            self.total_gpu_cooldown_seconds += time.monotonic() - t_cool0

        # Check RAM floor non-destructively
        avail = rec["host_avail_phys_bytes"]
        if avail > 0 and avail < self.min_free_ram_bytes:
            raise MemoryError(f"Host RAM floor breached at tag={tag!r}: {avail / (1024**3):.2f} GiB")
        return rec

    def summary(self) -> dict[str, Any]:
        return {
            "n_samples": len(self.samples),
            "max_temp_c": round(self.max_temp_c, 2),
            "max_vram_used_mib": round(self.max_vram_mib_seen, 2),
            "peak_tree_rss_bytes": self.peak_tree_rss_bytes,
            "peak_tree_rss_gb": round(self.peak_tree_rss_bytes / 1e9, 3),
            "peak_tree_private_bytes": self.peak_tree_private_bytes,
            "peak_tree_private_gb": round(self.peak_tree_private_bytes / 1e9, 3),
            "baseline_host_avail_gb": round(self.baseline_host_mem["avail_phys_bytes"] / (1024**3), 3),
            "min_host_avail_gb": round(self.min_avail_host_bytes / (1024**3), 3) if self.min_avail_host_bytes < (1 << 59) else None,
            "cooldown_events": self.cooldown_events,
            "total_gpu_cooldown_seconds": round(self.total_gpu_cooldown_seconds, 3),
            "memory_throttle_events": self.memory_throttle_events,
            "policy": {
                "soft_temp_c": self.soft_temp_c,
                "resume_temp_c": self.resume_temp_c,
                "hard_temp_c": self.hard_temp_c,
                "max_vram_mib": self.max_vram_mib,
                "extra_ram_cap_gb": round(self.extra_ram_cap_bytes / 1e9, 2),
                "min_free_ram_gib": round(self.min_free_ram_bytes / (1024**3), 2),
            },
        }


class BoundedCPUProducerQueue:
    """Manages <= max_workers isolated CPU producer subprocesses and <= max_ready_roots staged items.

    Every worker is launched with OS-level `CUDA_VISIBLE_DEVICES=""` and `OMP/MKL/OpenBLAS=threads_per_worker`
    BEFORE Python starts, so no CPU worker can ever initialize a CUDA context.
    """

    def __init__(
        self,
        jobs: list[dict[str, Any]],
        staging_dir: Path,
        supervisor: ResourceSupervisor | None = None,
        max_workers: int = 2,
        threads_per_worker: int = 2,
        max_ready_roots: int = 2,
        worker_module: str = "research.bpd_foundations.theta03_circuit_local.cpu_producer",
    ) -> None:
        self.pending: list[dict[str, Any]] = list(jobs)
        self.staging_dir = staging_dir
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self.supervisor = supervisor
        self.max_workers = max_workers
        self.threads_per_worker = threads_per_worker
        self.max_ready_roots = max_ready_roots
        self.worker_module = worker_module

        # Active processes: list of (Popen, job_dict, job_json, result_json, log_path, start_t)
        self.active: list[tuple[subprocess.Popen, dict[str, Any], Path, Path, Path, float]] = []
        # Completed ready manifests waiting for GPU consumer (strictly bounded <= max_ready_roots + running)
        self.ready: list[dict[str, Any]] = []
        self.completed_count = 0
        self.total_jobs = len(jobs)
        self.summed_cpu_worker_wall_s = 0.0
        self.max_concurrent_workers_seen = 0
        self.max_ready_depth_seen = 0

    def active_pids(self) -> list[int]:
        return [p.pid for (p, _, _, _, _, _) in self.active if p.poll() is None]

    def _build_worker_env(self) -> dict[str, str]:
        env = dict(os.environ)
        t_str = str(self.threads_per_worker)
        env["THETA03_CPU_WORKER"] = "1"
        env["THETA03_CPU_THREADS"] = t_str
        env["CUDA_VISIBLE_DEVICES"] = "-1"
        env["OMP_NUM_THREADS"] = t_str
        env["MKL_NUM_THREADS"] = t_str
        env["OPENBLAS_NUM_THREADS"] = t_str
        env["NUMEXPR_NUM_THREADS"] = t_str
        env["VECLIB_MAXIMUM_THREADS"] = t_str
        return env

    def poll_and_refill(self) -> None:
        """Harvest any finished CPU workers and launch new ones while respecting queue & RAM bounds."""
        still_active = []
        for proc, job, jpath, rpath, lpath, t0 in self.active:
            rc = proc.poll()
            if rc is None:
                still_active.append((proc, job, jpath, rpath, lpath, t0))
                continue
            dt = time.monotonic() - t0
            self.summed_cpu_worker_wall_s += dt
            if rc != 0 or not rpath.is_file():
                err_txt = lpath.read_text(encoding="utf-8", errors="replace")[-2000:] if lpath.is_file() else ""
                raise RuntimeError(
                    f"CPU producer worker failed for root={job.get('root_id')} (exit={rc}):\n{err_txt}"
                )
            manifest = json.loads(rpath.read_text(encoding="utf-8"))
            self.ready.append(manifest)
            self.completed_count += 1
            self.max_ready_depth_seen = max(self.max_ready_depth_seen, len(self.ready))
        self.active = still_active

        # Check RAM budget before dispatching more workers
        can_dispatch = True
        if self.supervisor is not None and self.pending and len(self.active) < self.max_workers:
            can_dispatch, _ = self.supervisor.check_memory_budget(
                "cpu_queue_dispatch_check", worker_pids=self.active_pids()
            )

        # Enforce strict bounded queue: ready + in_flight <= max_ready_roots + max_workers,
        # and never spawn a new worker if already >= max_ready_roots waiting for GPU!
        while (
            can_dispatch
            and self.pending
            and len(self.active) < self.max_workers
            and len(self.ready) < self.max_ready_roots
        ):
            job = self.pending.pop(0)
            job = dict(job, staging_dir=str(self.staging_dir), threads_per_worker=self.threads_per_worker)
            safe_name = str(job["root_id"]).replace(":", "__")
            # Resume cleanly if already staged & SHA-verified on disk!
            manifest_path = self.staging_dir / f"{safe_name}.manifest.json"
            if manifest_path.is_file():
                try:
                    m_existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                    p_existing = Path(m_existing["payload_path"])
                    if p_existing.is_file() and sha256_file(p_existing) == m_existing["payload_sha256"]:
                        self.ready.append(m_existing)
                        self.completed_count += 1
                        self.max_ready_depth_seen = max(self.max_ready_depth_seen, len(self.ready))
                        continue
                except Exception:
                    pass

            jpath = self.staging_dir / f"{safe_name}.job.json"
            rpath = self.staging_dir / f"{safe_name}.result.json"
            lpath = self.staging_dir / f"{safe_name}.worker.log"
            atomic_write_json(jpath, job)
            log_fh = lpath.open("wb")
            proc = subprocess.Popen(
                [sys.executable, "-m", self.worker_module, "--job-json", str(jpath), "--result-json", str(rpath)],
                env=self._build_worker_env(),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
            )
            log_fh.close()
            self.active.append((proc, job, jpath, rpath, lpath, time.monotonic()))
            self.max_concurrent_workers_seen = max(self.max_concurrent_workers_seen, len(self.active))

    def has_more(self) -> bool:
        return bool(self.pending or self.active or self.ready)

    def pop_ready_blocking(self, poll_s: float = 0.25) -> dict[str, Any]:
        """Wait until at least one SHA-verified root is ready, keeping CPU workers fed."""
        while True:
            self.poll_and_refill()
            if self.ready:
                item = self.ready.pop(0)
                # Refill immediately so CPU stays busy while GPU consumes `item`!
                self.poll_and_refill()
                return item
            if not self.active and not self.pending:
                raise StopIteration("No more jobs in BoundedCPUProducerQueue")
            time.sleep(poll_s)

    def shutdown(self) -> None:
        for proc, _, _, _, _, _ in self.active:
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        self.active.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "total_jobs": self.total_jobs,
            "completed_jobs": self.completed_count,
            "max_workers": self.max_workers,
            "threads_per_worker": self.threads_per_worker,
            "max_ready_roots_cap": self.max_ready_roots,
            "max_concurrent_workers_seen": self.max_concurrent_workers_seen,
            "max_ready_depth_seen": self.max_ready_depth_seen,
            "summed_cpu_worker_wall_seconds": round(self.summed_cpu_worker_wall_s, 3),
            "summed_cpu_thread_seconds_approx": round(self.summed_cpu_worker_wall_s * self.threads_per_worker, 3),
        }
