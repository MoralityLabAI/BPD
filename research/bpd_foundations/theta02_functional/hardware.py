"""Hardware telemetry, VRAMorama lease verification, and thermal guard for RTX 3050."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


DEFAULT_VRAMORAMA = Path(
    r"C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe"
)
DEFAULT_THETA_CHECKPOINT = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\inputs\theta"
)
DEFAULT_THETA_MANIFEST = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\receipts\theta\checkpoint-manifest.json"
)
DEFAULT_THETA_UPSTREAM = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\theta-upstream"
)
DEFAULT_QWEN_CHECKPOINT = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\inputs\qwen"
)
DEFAULT_LAPE_BRIDGE = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\family-bridge\bridge.npz"
)
DEFAULT_TRM_GAOXIN = Path(
    r"C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\campaign_dec06\trm_checkpoints\gaoxin-step_21700"
)
DEFAULT_TRM_YAGIZ = Path(
    r"C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\campaign_dec06\trm_checkpoints\yagiz-model.pt"
)
DEFAULT_EVALMATH_PREFLIGHT = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\dory-rlt-gpu-01-goal-train\work\EvalMath\skills\evalmath-mechinterp-power\scripts\preflight.py"
)
DEFAULT_RUNTIME_OVERLAY = Path(
    r"C:\Users\patri\Documents\Codex\2026-12-08\g\work\provisioning-20261209\runtime"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def configure_determinism(cpu_threads: int = 2) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        # Force deterministic math SDPA so Theta backward passes emit no nondeterminism warnings
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)


def query_gpu_telemetry() -> dict[str, Any]:
    out: dict[str, Any] = {"timestamp": time.time(), "cuda_available": torch.cuda.is_available()}
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,temperature.gpu,memory.used,memory.free,memory.total,power.draw,enforced.power.limit,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        parts = [p.strip() for p in res.stdout.strip().splitlines()[0].split(",")]
        out.update(
            {
                "gpu_name": parts[0],
                "temp_c": float(parts[1]),
                "gpu_used_mib": float(parts[2]),
                "gpu_free_mib": float(parts[3]),
                "gpu_total_mib": float(parts[4]),
                "power_draw_w": float(parts[5]) if parts[5] not in ("N/A", "[N/A]") else None,
                "power_limit_w": float(parts[6]) if parts[6] not in ("N/A", "[N/A]") else None,
                "gpu_util_pct": float(parts[7]) if parts[7] not in ("N/A", "[N/A]") else None,
            }
        )
    except Exception as exc:
        out["nvidia_smi_error"] = str(exc)

    if torch.cuda.is_available():
        try:
            out["torch_allocated_bytes"] = int(torch.cuda.memory_allocated())
            out["torch_reserved_bytes"] = int(torch.cuda.memory_reserved())
            out["torch_peak_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
            out["torch_peak_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
        except Exception:
            pass

    # Process RSS via Windows API or psutil fallback
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            out["rss_bytes"] = int(counters.WorkingSetSize)
            out["peak_rss_bytes"] = int(counters.PeakWorkingSetSize)
    except Exception:
        pass
    return out


def verify_vramorama_lease(
    vramorama_exe: Path = DEFAULT_VRAMORAMA,
    min_mib: int = 2048,
    require_env_lease: bool = True,
) -> dict[str, Any]:
    lease_id = os.environ.get("VRAMORAMA_LEASE")
    if require_env_lease and not lease_id:
        raise RuntimeError(
            "CUDA execution requires an active VRAMorama lease (run via `vramorama run --vram 3072M ...`)."
        )
    ledger = json.loads(
        subprocess.check_output([str(vramorama_exe), "leases", "--json"], text=True, timeout=10)
    )
    if require_env_lease:
        matched = [
            x
            for x in ledger.get("leases", [])
            if x.get("id") == lease_id
            and x.get("state") == "admitted"
            and x.get("vram_mib", 0) >= min_mib
        ]
        if not matched:
            raise RuntimeError(f"Live VRAMorama lease {lease_id!r} (>= {min_mib} MiB) not admitted.")
    return {"lease_id": lease_id, "ledger": ledger}


def enforce_vram_budget(max_vram_gib: float = 3.2) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    free, total = torch.cuda.mem_get_info()
    frac = min(0.95, (max_vram_gib * (2**30)) / float(total))
    torch.cuda.set_per_process_memory_fraction(frac)
    torch.cuda.reset_peak_memory_stats()
    return {
        "free_bytes_before": int(free),
        "total_bytes": int(total),
        "memory_fraction_cap": round(frac, 4),
        "cap_gib": max_vram_gib,
    }


@dataclass
class ThermalGuard:
    """Monitors GPU temperature & VRAM; proactively paces below 80C and halts before 85C."""

    soft_temp_c: float = 79.0
    cool_target_c: float = 74.5
    hard_temp_c: float = 84.5
    max_vram_mib: float = 3379.0  # 3.3 GiB
    cooldown_seconds: float = 3.0
    max_cooldown_rounds: int = 12
    pace_seconds: float = 0.20
    log_path: Path | None = None
    samples: list[dict[str, Any]] = field(default_factory=list)
    max_temp_c: float = 0.0
    max_vram_used_mib: float = 0.0
    peak_rss_bytes: int = 0
    cooldown_events: int = 0

    def pace(self, tag: str = "", extra_sleep: float = 0.0) -> dict[str, Any]:
        """Synchronize GPU, brief thermal breathing pause, and check thermal/VRAM limits."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        delay = self.pace_seconds + extra_sleep
        if delay > 0:
            time.sleep(delay)
        return self.check(tag)

    def sample(self, tag: str = "") -> dict[str, Any]:
        t = query_gpu_telemetry()
        if tag:
            t["tag"] = tag
        self.samples.append(t)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(t) + "\n")
        temp = t.get("temp_c")
        if temp is not None:
            self.max_temp_c = max(self.max_temp_c, float(temp))
        vram = t.get("gpu_used_mib")
        if vram is not None:
            self.max_vram_used_mib = max(self.max_vram_used_mib, float(vram))
        rss = t.get("peak_rss_bytes") or t.get("rss_bytes")
        if rss is not None:
            self.peak_rss_bytes = max(self.peak_rss_bytes, int(rss))
        return t

    def check(self, tag: str = "") -> dict[str, Any]:
        t = self.sample(tag)
        temp = t.get("temp_c")
        vram = t.get("gpu_used_mib")
        if vram is not None and vram > self.max_vram_mib:
            raise RuntimeError(
                f"GPU VRAM safety stop at tag={tag!r}: {vram:.1f} MiB > {self.max_vram_mib:.1f} MiB"
            )
        if temp is not None and temp >= self.hard_temp_c:
            raise RuntimeError(
                f"GPU thermal hard stop at tag={tag!r}: {temp:.1f}C >= {self.hard_temp_c:.1f}C"
            )
        if temp is not None and temp >= self.soft_temp_c:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            for _ in range(self.max_cooldown_rounds):
                self.cooldown_events += 1
                time.sleep(self.cooldown_seconds)
                t = self.sample(f"{tag}:cooldown")
                temp = t.get("temp_c")
                if temp is not None and temp >= self.hard_temp_c:
                    raise RuntimeError(
                        f"GPU thermal hard stop during cooldown: {temp:.1f}C >= {self.hard_temp_c:.1f}C"
                    )
                if temp is None or temp <= self.cool_target_c:
                    break
        return t

    def summary(self) -> dict[str, Any]:
        return {
            "n_samples": len(self.samples),
            "max_temp_c": self.max_temp_c,
            "max_vram_used_mib": self.max_vram_used_mib,
            "peak_rss_bytes": self.peak_rss_bytes,
            "cooldown_events": self.cooldown_events,
            "soft_temp_c": self.soft_temp_c,
            "cool_target_c": self.cool_target_c,
            "hard_temp_c": self.hard_temp_c,
            "max_vram_mib_cap": self.max_vram_mib,
        }
