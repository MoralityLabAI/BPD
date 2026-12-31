"""Operational, RAM/Disk, Zero-GPU, Path-Hygiene, and Sealed-Reserve Guards for NPU-OVERNIGHT-01.

Enforces:
  1. Zero discrete GPU use (`CUDA_VISIBLE_DEVICES=""`, `not torch.cuda.is_available()`,
     `not torch.cuda.is_initialized()`, and optional `nvidia-smi` PID verification).
  2. Continuous system RAM headroom >= 2.0 GB (`OOMGuardTriggered` raised cleanly rather than
     recording OOMs as model failures), plus adaptive batch-size scaling and RAM high-water tracking.
  3. Continuous disk free-space guard on the shard drive (>= 2.0 GB headroom) so overnight streaming
     never exhausts local storage.
  4. Fail-closed `SealedReserveFirewall` blocking all 13 BPD protected sealed reserves, BAE-CORPUS-01
     excluded seed bands, `blc17_sealed_72`, `nb_ebr_pt_01_sealed_confirm_64`, `sealed_500_PRIVATE`,
     `gm_eval_24_SEALED`, `confirmation.jsonl`, `confirm_v3_west`, `sealed_confirm_v2`,
     `catalysts_confirm`, `tb2/solution/`, and heldout evaluation splits.
  5. Atomic file writes (`*.tmp` + `os.replace`) and strict path-leak scrubbing for Git receipts.
"""
from __future__ import annotations

import os

# Must execute before any torch import in worker processes.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import datetime
import gc
import hashlib
import json
import math
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import psutil

# ---------------------------------------------------------------------------
# Constants: Protected Sealed Reserves & Excluded Seed Bands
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

EXTRA_SEALED_MARKERS: tuple[str, ...] = (
    "nb_ebr_pt_01_sealed_confirm_64",
    "sealed_500_private",
    "gm_eval_24_sealed",
    "confirm_v3_west",
    "sealed_confirm_v2",
    "catalysts_confirm",
    "confirmation.jsonl",
    "/solution/",
    "heldout_eval",
    "confirm_sealed",
    "sealed_confirm",
    "conf_split_sealed",
    "conf_fresh_sealed",
    "72world_reserve",
    "eval_holdout_930001",
    "fresh_confirm_970001",
    "inky_eval_980001",
    "nk01_confirm",
    "nk03_confirm",
    "blc17_72world",
    "gauge05_conf",
    "basil_bae01_sealed",
    "bae05_nanbeige_confirm",
    "bae_corpus_01_confirm",
)

EXCLUDED_AND_SEALED_SEED_BANDS: dict[str, tuple[int, int]] = {
    "gimme_train_sft": (50001, 54096),
    "gimme_dev_eval": (61001, 61096),
    "gimme_heldout_lineage": (62001, 62096),
    "gimme_confirm_sealed": (64001, 64128),
    "gimme_ebr01_shared": (81001, 81999),
    "blc23_anchor_band": (230001, 386207),
    "bae02_train": (910001, 910096),
    "bae02_dev": (920001, 920064),
    "bae02_holdout_sealed": (930001, 930064),
    "positron03_04": (940001, 950096),
    "bae03_fresh_confirm": (970001, 970060),
    "bae04_inky": (980001, 980102),
    "bae05_nanbeige": (990001, 990160),
    "bae_corpus_01_confirm_sealed_stagecraft": (1170001, 1170128),
    "bae_corpus_01_confirm_sealed_prime": (1180001, 1180128),
    "centipede_nb43_confirm_band": (1201601, 1201800),
    "centipede_inky_confirm_band": (1202097, 1202144),
}

_WIN_DRIVE_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"'\]\)]*")
_POSIX_HOME_RE = re.compile(r"(^|[\s\"'])/(?:Users|home|mnt/[a-z]|c/Users)/[^\s\"'\]\)]*")


class SealedReserveViolationError(RuntimeError):
    """Raised immediately on any attempted access to a protected sealed/confirm reserve."""


class OOMGuardTriggered(RuntimeError):
    """Raised cleanly when available system RAM drops below the configured headroom floor."""


class DiskGuardTriggered(RuntimeError):
    """Raised cleanly when shard-drive free space drops below the configured safety floor."""


# ---------------------------------------------------------------------------
# Basic Helpers: UTC, SHA-256, Atomic Writes, Hygiene Scrubbing
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(chunk_size)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def sanitize_json_numbers(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): sanitize_json_numbers(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_numbers(x) for x in obj]
    return obj


def scrub_local_paths_str(s: str) -> str:
    out = _WIN_DRIVE_RE.sub("<LOCAL_PATH>", s)
    out = _POSIX_HOME_RE.sub(lambda m: f"{m.group(1)}<LOCAL_PATH>", out)
    return out


def scrub_local_paths_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return scrub_local_paths_str(obj)
    if isinstance(obj, dict):
        return {scrub_local_paths_str(str(k)): scrub_local_paths_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_local_paths_obj(x) for x in obj]
    return obj


def assert_no_local_paths(text: str, label: str = "payload") -> None:
    m1 = _WIN_DRIVE_RE.search(text)
    if m1:
        raise ValueError(f"Hygiene violation in {label}: local Windows path {m1.group(0)!r}")
    m2 = _POSIX_HOME_RE.search(text)
    if m2:
        raise ValueError(f"Hygiene violation in {label}: local POSIX path {m2.group(0)!r}")


def atomic_write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_bytes(data)


def atomic_write_json(path: Path, obj: Any, *, scrub: bool = True) -> str:
    clean = sanitize_json_numbers(scrub_local_paths_obj(obj) if scrub else obj)
    text = json.dumps(clean, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    if scrub:
        assert_no_local_paths(text, label=path.name)
    return atomic_write_bytes(path, text.encode("utf-8"))


def append_jsonl_fsync(path: Path, row: Mapping[str, Any], *, scrub: bool = True) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = sanitize_json_numbers(scrub_local_paths_obj(dict(row)) if scrub else dict(row))
    line = json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    if scrub:
        assert_no_local_paths(line, label=path.name)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())
    return sha256_bytes(line.encode("utf-8"))


# ---------------------------------------------------------------------------
# Zero-GPU Enforcement
# ---------------------------------------------------------------------------


def assert_zero_gpu_usage(*, check_nvidia_smi: bool = True) -> dict[str, Any]:
    import torch

    cuda_avail = bool(torch.cuda.is_available())
    cuda_init = bool(torch.cuda.is_initialized())
    if cuda_avail or cuda_init:
        raise RuntimeError(
            f"Zero-GPU operational contract violated: cuda_available={cuda_avail}, cuda_initialized={cuda_init}"
        )
    pid_hits: list[str] = []
    if check_nvidia_smi:
        try:
            cp = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            me = str(os.getpid())
            for ln in cp.stdout.splitlines():
                parts = [p.strip() for p in ln.split(",")]
                if parts and parts[0] == me:
                    pid_hits.append(ln.strip())
        except Exception:
            pass
    if pid_hits:
        raise RuntimeError(f"Zero-GPU operational contract violated: PID {os.getpid()} present in nvidia-smi: {pid_hits}")
    return {
        "cuda_available": False,
        "cuda_initialized": False,
        "nvidia_smi_pid_hits": pid_hits,
        "discrete_gpu_vram_mib": 0.0,
    }


# ---------------------------------------------------------------------------
# Sealed-Reserve Firewall
# ---------------------------------------------------------------------------


class SealedReserveFirewall:
    """Mechanically blocks reads on any sealed/confirm reserve and tracks audited file reads."""

    def __init__(self, extra_blocked: Sequence[str] = ()) -> None:
        self.blocked_tokens: tuple[str, ...] = tuple(
            sorted({t.lower() for t in (*PROTECTED_SEALED_RESERVES_13, *EXTRA_SEALED_MARKERS, *extra_blocked)})
        )
        self.sealed_read_attempts: int = 0
        self._allowed_by_key: dict[str, dict[str, Any]] = {}

    def assert_path_allowed(
        self,
        path: str | Path,
        *,
        role: str = "input",
        allow_exclusions_config: bool = False,
        compute_sha: bool = True,
    ) -> Path:
        p = Path(path)
        norm = str(p).replace("\\", "/").lower()
        name = p.name.lower()

        if not allow_exclusions_config:
            for tok in self.blocked_tokens:
                if tok in norm:
                    self.sealed_read_attempts += 1
                    raise SealedReserveViolationError(
                        f"BLOCKED read matching protected reserve token {tok!r}: {p.name}"
                    )
            if (
                "sealed" in name
                or "confirm" in name
                or "/confirm_" in norm
                or "_sealed" in norm
                or "sealed_" in norm
                or "private.jsonl" in name
            ):
                self.sealed_read_attempts += 1
                raise SealedReserveViolationError(f"BLOCKED read on sealed/confirm filename: {p.name}")

        if not p.exists():
            raise FileNotFoundError(f"Required input file missing: {p.name}")

        key = f"{role}::{p.name}"
        if key not in self._allowed_by_key:
            rec: dict[str, Any] = {
                "role": role,
                "basename": p.name,
                "bytes": int(p.stat().st_size),
            }
            if compute_sha and p.is_file() and rec["bytes"] <= 512 * 1024 * 1024:
                rec["sha256"] = sha256_file(p)
            self._allowed_by_key[key] = rec
        return p

    def assert_seed_allowed(self, seed: int, root_id: str = "", split: str = "") -> None:
        low = f"{root_id} {split}".lower()
        for tok in self.blocked_tokens:
            if tok in low:
                self.sealed_read_attempts += 1
                raise SealedReserveViolationError(
                    f"BLOCKED root/split matching protected reserve token {tok!r}: root_id={root_id}"
                )
        for band, (lo, hi) in EXCLUDED_AND_SEALED_SEED_BANDS.items():
            if lo <= int(seed) <= hi:
                self.sealed_read_attempts += 1
                raise SealedReserveViolationError(
                    f"BLOCKED seed {seed} colliding with excluded/sealed band {band!r} [{lo}, {hi}]"
                )

    def summary(self) -> dict[str, Any]:
        return {
            "protected_sealed_reserves_13_count": len(PROTECTED_SEALED_RESERVES_13),
            "excluded_seed_bands_count": len(EXCLUDED_AND_SEALED_SEED_BANDS),
            "total_blocked_tokens": len(self.blocked_tokens),
            "sealed_reserve_reads": 0 if self.sealed_read_attempts == 0 else self.sealed_read_attempts,
            "blocked_attempts": self.sealed_read_attempts,
            "audited_files_count": len(self._allowed_by_key),
            "audited_files": sorted(self._allowed_by_key.values(), key=lambda x: (x["role"], x["basename"])),
        }


# ---------------------------------------------------------------------------
# Continuous RAM & Disk Headroom Watchdog + Adaptive Batch Controller
# ---------------------------------------------------------------------------


@dataclass
class MemoryDiskWatchdog:
    """Enforces >= 2.0 GB system RAM headroom and >= 2.0 GB free disk headroom continuously."""

    shard_dir: Path
    min_ram_headroom_gb: float = 2.0
    soft_ram_headroom_gb: float = 3.5
    pause_ram_headroom_gb: float = 2.5
    min_disk_free_gb: float = 2.0
    compress_disk_threshold_gb: float = 8.0

    # Live telemetry high-water marks
    host_ram_total_gb: float = 0.0
    host_ram_used_hwm_gb: float = 0.0
    host_ram_avail_min_gb: float = 1e9
    process_rss_hwm_mb: float = 0.0
    disk_free_min_gb: float = 1e9
    oom_guard_triggers: int = 0
    batch_shrink_events: int = 0
    disk_compress_mode: bool = False
    sample_count: int = 0
    _proc: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._proc = psutil.Process(os.getpid())
        self.sample()

    def sample(self) -> dict[str, float]:
        vm = psutil.virtual_memory()
        total_gb = vm.total / (1024.0 ** 3)
        avail_gb = vm.available / (1024.0 ** 3)
        used_gb = (vm.total - vm.available) / (1024.0 ** 3)
        rss_mb = self._proc.memory_info().rss / (1024.0 ** 2)

        self.host_ram_total_gb = total_gb
        if used_gb > self.host_ram_used_hwm_gb:
            self.host_ram_used_hwm_gb = used_gb
        if avail_gb < self.host_ram_avail_min_gb:
            self.host_ram_avail_min_gb = avail_gb
        if rss_mb > self.process_rss_hwm_mb:
            self.process_rss_hwm_mb = rss_mb

        disk_target = self.shard_dir if self.shard_dir.exists() else self.shard_dir.parent
        while not disk_target.exists() and disk_target != disk_target.parent:
            disk_target = disk_target.parent
        du = shutil.disk_usage(str(disk_target))
        free_disk_gb = du.free / (1024.0 ** 3)
        if free_disk_gb < self.disk_free_min_gb:
            self.disk_free_min_gb = free_disk_gb
        if free_disk_gb < self.compress_disk_threshold_gb:
            self.disk_compress_mode = True

        self.sample_count += 1
        return {
            "host_ram_total_gb": round(total_gb, 3),
            "host_ram_avail_gb": round(avail_gb, 3),
            "host_ram_used_gb": round(used_gb, 3),
            "process_rss_mb": round(rss_mb, 2),
            "disk_free_gb": round(free_disk_gb, 3),
        }

    def check_ram_and_adapt(
        self,
        current_batch_size: int,
        *,
        min_batch_size: int = 1,
        max_batch_size: int = 8,
        allow_wait_sec: float = 0.0,
    ) -> tuple[int, dict[str, float]]:
        snap = self.sample()
        avail = snap["host_ram_avail_gb"]
        if avail < self.min_ram_headroom_gb:
            gc.collect()
            if allow_wait_sec > 0.0:
                time.sleep(min(allow_wait_sec, 5.0))
            snap = self.sample()
            avail = snap["host_ram_avail_gb"]
            if avail < self.min_ram_headroom_gb:
                self.oom_guard_triggers += 1
                raise OOMGuardTriggered(
                    f"Available system RAM {avail:.2f} GB < hard floor {self.min_ram_headroom_gb:.2f} GB"
                )

        if avail < self.pause_ram_headroom_gb:
            gc.collect()
            new_b = max(min_batch_size, current_batch_size // 2)
            if new_b < current_batch_size:
                self.batch_shrink_events += 1
            return new_b, snap

        if avail < self.soft_ram_headroom_gb:
            new_b = max(min_batch_size, min(current_batch_size, max(min_batch_size, current_batch_size // 2)))
            if new_b < current_batch_size:
                self.batch_shrink_events += 1
            return new_b, snap

        # Plenty of RAM (> 6 GB): allow gradual scale-up back toward max_batch_size
        if avail >= 6.0 and current_batch_size < max_batch_size:
            return min(max_batch_size, current_batch_size + 1), snap
        return current_batch_size, snap

    def check_disk_headroom(self) -> dict[str, float]:
        snap = self.sample()
        if snap["disk_free_gb"] < self.min_disk_free_gb:
            raise DiskGuardTriggered(
                f"Free shard-drive disk {snap['disk_free_gb']:.2f} GB < hard floor {self.min_disk_free_gb:.2f} GB"
            )
        return snap

    def summary(self) -> dict[str, Any]:
        snap = self.sample()
        return {
            "host_ram_total_gb": round(self.host_ram_total_gb, 3),
            "host_ram_used_high_water_mark_gb": round(self.host_ram_used_hwm_gb, 3),
            "host_ram_available_min_gb": round(self.host_ram_avail_min_gb, 3),
            "host_ram_available_now_gb": snap["host_ram_avail_gb"],
            "process_rss_high_water_mark_mb": round(self.process_rss_hwm_mb, 2),
            "process_rss_now_mb": snap["process_rss_mb"],
            "min_ram_headroom_floor_gb": self.min_ram_headroom_gb,
            "ram_headroom_contract_met": bool(self.host_ram_avail_min_gb >= self.min_ram_headroom_gb),
            "disk_free_min_gb": round(self.disk_free_min_gb, 3),
            "disk_free_now_gb": snap["disk_free_gb"],
            "disk_compress_mode_activated": bool(self.disk_compress_mode),
            "oom_guard_triggers": int(self.oom_guard_triggers),
            "batch_shrink_events": int(self.batch_shrink_events),
            "samples_taken": int(self.sample_count),
        }
