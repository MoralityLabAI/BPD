"""Resource, spare-NPU yield, zero-GPU, RAM-headroom, and sealed-reserve guards for DELI-OVERLAY-01."""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import psutil

# Protected sealed reserves and prior experiment seed ranges (strictly untouched; sealed_reads == 0).
PROTECTED_SEALED_COHORT_NAMES: tuple[str, ...] = (
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "blc17_72world_reserve",
    "gauge05_conf_split_sealed",
    "nk03_confirm_24",
    "arg03_n",
    "confirm_sealed",
    "bae02_eval_holdout",
)

FORBIDDEN_STAGECRAFT_SEED_RANGES: tuple[tuple[int, int, str], ...] = (
    (50001, 54096, "gimme_train_sft"),
    (61001, 61096, "gimme_dev_eval"),
    (62001, 62096, "gimme_heldout_lineage"),
    (64001, 64128, "gimme_confirm_sealed"),
    (81001, 81999, "ebr01_shared"),
    (910001, 930064, "bae02_train_dev_holdout"),
    (2027000001, 2027000999, "npu_overnight_01"),
)

# Keywords indicating an external process actively using AMD XDNA2 NPU / FLM runtime.
NPU_PROCESS_KEYWORDS: tuple[str, ...] = (
    "run_npu_baseline_rollouts",
    "xdna2",
    "npu_deli.openai_server",
    "npu_deli.cli",
    "npu_deli.bpd_deli_experiments",
    "npu_dispatcher",
    "fastflowlm",
    "flm.exe",
    "deli_overlay",
)


def enforce_zero_gpu_env() -> None:
    """Force zero discrete GPU visibility for the current process."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HIP_VISIBLE_DEVICES"] = ""


@dataclass(frozen=True)
class HostResourceSnapshot:
    ram_available_gb: float
    ram_total_gb: float
    ram_percent_used: float
    ram_ok: bool
    external_npu_pids: tuple[dict[str, Any], ...]
    npu_idle: bool
    timestamp_utc: str


def scan_external_npu_processes(exclude_pids: Iterable[int] = ()) -> list[dict[str, Any]]:
    """Detect any other active process using the AMD XDNA2 NPU."""
    excluded = {os.getpid(), os.getppid(), *exclude_pids}
    found: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pid = int(proc.info["pid"])
            if pid in excluded:
                continue
            name = (proc.info["name"] or "").lower()
            cmdline = " ".join(proc.info["cmdline"] or [])
            low = f"{name} {cmdline}".lower()
            # Ignore Electron/browser renderers, powershell wrappers without python NPU worker, etc.
            if name in ("antigravity.exe", "chatgpt.exe", "discord.exe", "signal.exe", "chrome.exe", "msedge.exe", "code.exe"):
                continue
            if any(kw in low for kw in NPU_PROCESS_KEYWORDS):
                found.append({"pid": pid, "name": proc.info["name"], "cmd_head": cmdline[:140]})
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return found


def snapshot_host_resources(min_free_ram_gb: float = 4.0) -> HostResourceSnapshot:
    vm = psutil.virtual_memory()
    avail_gb = float(vm.available) / 1e9
    total_gb = float(vm.total) / 1e9
    ext_npu = tuple(scan_external_npu_processes())
    return HostResourceSnapshot(
        ram_available_gb=round(avail_gb, 3),
        ram_total_gb=round(total_gb, 3),
        ram_percent_used=round(float(vm.percent), 2),
        ram_ok=avail_gb >= float(min_free_ram_gb),
        external_npu_pids=ext_npu,
        npu_idle=(len(ext_npu) == 0),
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def assert_ram_headroom(min_free_ram_gb: float = 4.0, context: str = "") -> HostResourceSnapshot:
    snap = snapshot_host_resources(min_free_ram_gb=min_free_ram_gb)
    if not snap.ram_ok:
        raise MemoryError(
            f"RAM headroom guard triggered ({context}): avail={snap.ram_available_gb:.2f} GB < {min_free_ram_gb:.2f} GB"
        )
    return snap


def wait_for_spare_npu(
    *,
    min_free_ram_gb: float = 4.0,
    poll_interval_s: float = 15.0,
    max_wait_s: float = 7200.0,
    log_fn=print,
) -> HostResourceSnapshot:
    """Yield politely until no external NPU worker is running and RAM headroom >= min_free_ram_gb."""
    t0 = time.monotonic()
    while True:
        snap = snapshot_host_resources(min_free_ram_gb=min_free_ram_gb)
        if snap.npu_idle and snap.ram_ok:
            return snap
        elapsed = time.monotonic() - t0
        if elapsed >= max_wait_s:
            raise TimeoutError(
                f"Timed out waiting {elapsed:.1f}s for spare NPU/RAM: "
                f"npu_idle={snap.npu_idle} ext={snap.external_npu_pids} ram_avail={snap.ram_available_gb:.2f}GB"
            )
        reason = []
        if not snap.npu_idle:
            pids = [p["pid"] for p in snap.external_npu_pids]
            reason.append(f"external_npu_pids={pids}")
        if not snap.ram_ok:
            reason.append(f"ram_avail={snap.ram_available_gb:.2f}GB<{min_free_ram_gb:.1f}GB")
        log_fn(f"[spare-npu-yield] {snap.timestamp_utc} yielding ({', '.join(reason)}); sleeping {poll_interval_s:.0f}s...")
        time.sleep(poll_interval_s)


class SealedReserveFirewall:
    """Fail-closed guard ensuring zero sealed-reserve reads and strictly fresh seed bands."""

    def __init__(self) -> None:
        self.sealed_reads: int = 0
        self.verified_stagecraft_seeds: list[int] = []
        self.verified_paths: list[str] = []

    def check_path(self, path: str | Path) -> None:
        low = str(path).lower().replace("\\", "/")
        for banned in PROTECTED_SEALED_COHORT_NAMES:
            if banned in low:
                self.sealed_reads += 1
                raise PermissionError(f"SealedReserveFirewall blocked access to protected path token '{banned}': {path}")
        self.verified_paths.append(Path(path).name)

    def check_stagecraft_seed(self, seed: int) -> None:
        s = int(seed)
        for lo, hi, tag in FORBIDDEN_STAGECRAFT_SEED_RANGES:
            if lo <= s <= hi:
                raise ValueError(f"Stagecraft seed {s} collides with reserved band {tag} [{lo}, {hi}]")
        self.verified_stagecraft_seeds.append(s)

    def summary(self) -> dict[str, Any]:
        return {
            "sealed_reads": self.sealed_reads,
            "n_verified_stagecraft_seeds": len(self.verified_stagecraft_seeds),
            "stagecraft_seed_min": min(self.verified_stagecraft_seeds) if self.verified_stagecraft_seeds else None,
            "stagecraft_seed_max": max(self.verified_stagecraft_seeds) if self.verified_stagecraft_seeds else None,
        }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
