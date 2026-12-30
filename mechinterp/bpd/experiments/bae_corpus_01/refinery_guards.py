#!/usr/bin/env python3
"""BAE-CORPUS-01 Resource Guards, Checkpoint Pins, Lease Checks, and Atomic Shard I/O.

Enforces RTX 3050 4 GiB VRAM ceiling, ThermalGuard adaptive pacing & cooldowns,
host RAM reserve, staging disk reserve, wall-clock stop deadline (08:00 local),
exclusive GPU lease transparency, and crash-safe atomic JSON/NPZ persistence.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

LOCAL_TZ = timezone(timedelta(hours=8))
DEFAULT_DEADLINE_ISO = "2026-12-28T08:00:00+08:00"
DEFAULT_SOFT_STOP_ISO = "2026-12-28T07:30:00+08:00"
DEFAULT_HARD_STOP_ISO = "2026-12-28T07:45:00+08:00"
DEFAULT_STAGING_DIR = Path(r"E:\bae_corpus_01_staging")

# Exact verified local checkpoints (pre == post SHA-256 enforced on every GPU stage).
LOCAL_CHECKPOINT_SPECS: dict[str, dict[str, Any]] = {
    "stock_qwen08b": {
        "arm_key": "stock_qwen08b",
        "family": "qwen35_08b",
        "model_revision": "Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17",
        "model_dir": r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct",
        "weights_path": r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct\model.safetensors",
        "tokenizer_dir": r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct",
        "expected_bytes": 1746942600,
        "expected_sha256": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
        "lsa_word": "P4 A4 B4 M4 C8",
        "clock_kind": "autoregressive_visits_no_diffusion_clock",
        "has_diffusion_clock": False,
        "num_visits": 24,
        "hidden_dim": 1024,
        "confound_tag": "CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING_NO_DIFFUSION_CLOCK",
    },
    "30m_q1_ord": {
        "arm_key": "30m_q1_ord",
        "family": "qwen35_08b",
        "model_revision": "gimme:QWEN-GIMME-02/30M/Q1_ord_step610",
        "model_dir": r"E:\bae02_staging\checkpoints\30m_q1_ord",
        "weights_path": r"E:\bae02_staging\checkpoints\30m_q1_ord\model.safetensors",
        "tokenizer_dir": r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct",
        "expected_bytes": 1504827520,
        "expected_sha256": "00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d",
        "lsa_word": "P4 A4^4 B4^2 M4^2 C8",
        "clock_kind": "autoregressive_visits_no_diffusion_clock",
        "has_diffusion_clock": False,
        "num_visits": 44,
        "hidden_dim": 1024,
        "confound_tag": "UNCONFOUNDED_MATCHED_30M_POST_TRAINING_VS_Q2",
    },
    "30m_q2_ord": {
        "arm_key": "30m_q2_ord",
        "family": "qwen35_08b",
        "model_revision": "gimme:QWEN-GIMME-02/30M/Q2_ord_step610",
        "model_dir": r"E:\bae02_staging\checkpoints\30m_q2_ord",
        "weights_path": r"E:\bae02_staging\checkpoints\30m_q2_ord\model.safetensors",
        "tokenizer_dir": r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct",
        "expected_bytes": 1504827520,
        "expected_sha256": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
        "lsa_word": "P4 ((A4)^2 B4 M4)^2 C8",
        "clock_kind": "autoregressive_visits_no_diffusion_clock",
        "has_diffusion_clock": False,
        "num_visits": 44,
        "hidden_dim": 1024,
        "confound_tag": "UNCONFOUNDED_MATCHED_30M_POST_TRAINING_VS_Q1",
    },
    "basil_1b": {
        "arm_key": "basil_1b",
        "family": "basil_duodit_1b",
        "model_revision": "hf:Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
        "model_dir": r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
        "weights_path": r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75\model.safetensors",
        "tokenizer_dir": r"D:\Research_Engine\hf_cache\hub\models--Rhine-AI--basil-1b\snapshots\4a6f256d268118832c62fa6e27aa2df9c3d3bd75\tokenizer",
        "expected_bytes": 2000519952,
        "expected_sha256": "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92",
        "lsa_word": "P2 R5^4 C7",
        "clock_kind": "dual_diffusion_step_and_recurrent_visit",
        "has_diffusion_clock": True,
        "num_visits": 29,
        "hidden_dim": 2048,
        "confound_tag": "SEPARATE_DIFFUSION_ARCHITECTURE_DUAL_CLOCK_BF16_3050_NATIVE",
    },
}

# Remote/oversized architectures explicitly NOT loaded on 4 GiB RTX 3050.
REMOTE_METADATA_ONLY_ARMS: dict[str, dict[str, Any]] = {
    "inkling_2_mini_ndif": {
        "source_pr": "https://github.com/MoralityLabAI/BPD/pull/450",
        "pinned_commit": "af1bc52525befd5f9c1ffbb593944d2d3b7f1ede",
        "model_id": "thinkingmachines/inkling-2-mini",
        "lsa_word": "P6 R12^3 C6 (MoE 26B/3.4B active)",
        "local_raw_trace_shards_available": False,
        "remote_adjoint_cache_sha256": "37850ab909feafb9448fb811fa0264b78362b991a78bf6be25c3fa8dfeebce01",
        "policy": "METADATA_RECEIPT_ONLY_NO_LOCAL_BF16_LOAD_NO_NDIF_KEY_PROBE",
    },
    "nanbeige_42_3b": {
        "source_pr": "https://github.com/MoralityLabAI/BPD/pull/451",
        "pinned_commit": "28701db7c2bce37c0327fed25c236ce22366d0be",
        "model_id": "Nanbeige/Nanbeige4.2-3B@b82e54bd609793562a75cbf9337970a93369eab5",
        "lsa_word": "P0 R22^2 C0 + InterLoopRMSNorm",
        "local_raw_trace_shards_available": False,
        "policy": "METADATA_RECEIPT_ONLY_OVERSIZED_FOR_4GIB_3050",
    },
    "nanbeige_43_3b": {
        "source_pr": None,
        "model_id": "Nanbeige4.3-3B (reserved replication)",
        "local_raw_trace_shards_available": False,
        "policy": "RESERVED_NO_TRACE_SHARDS_LOCAL_NO_LOAD_ON_3050",
    },
}

# Strategic visit lists preserving contextual windows, adjacent transitions,
# BAE-02/03 role-matched probes, AND equal-remaining-horizon Q1==Q2 pairs!
QWEN_VISIT_CONFIGS: dict[str, dict[str, Any]] = {
    "stock_qwen08b": {
        "visits": (11, 12, 13, 14, 15, 22, 23),
        "phys_layers": (11, 12, 13, 14, 15, 22, 23),
        "remaining_visits": (12, 11, 10, 9, 8, 1, 0),
        "adjacent_pairs": ((11, 12), (12, 13), (13, 14), (14, 15), (22, 23)),
        "bae02_probe_indices": (1, 2, 3, 4),      # visits [12, 13, 14, 15]
        "equal_horizon_indices": (1, 2, 3, 4),    # stock has no loop; confounded
        "pert_visit_pos": 1,                      # visit 12
        "vjp_visit_positions": (1, 2, 3, 4),      # visits [12, 13, 14, 15]
    },
    "30m_q1_ord": {
        # Q1 physical_order: P4(0..3) A4^4(4..19) B4^2(20..27) M4^2(28..35) C8(36..43)
        "visits": (18, 19, 27, 31, 34, 35, 36, 43),
        "phys_layers": (6, 7, 11, 15, 14, 15, 16, 23),
        "remaining_visits": (25, 24, 16, 12, 9, 8, 7, 0),
        "adjacent_pairs": ((18, 19), (34, 35), (35, 36)),
        "bae02_probe_indices": (1, 2, 3, 5),      # visits [19, 27, 31, 35] -> phys [7,11,15,15], rem [24,16,12,8]
        "equal_horizon_indices": (1, 2, 3, 5),    # exact rem [24, 16, 12, 8]
        "pert_visit_pos": 1,                      # visit 19 (rem=24)
        "vjp_visit_positions": (1, 2, 3, 5),      # visits [19, 27, 31, 35]
    },
    "30m_q2_ord": {
        # Q2 physical_order: P4(0..3) ((A4)^2(4..11) B4(12..15) M4(16..19))^2(20..35) C8(36..43)
        "visits": (11, 15, 18, 19, 27, 31, 35, 43),
        "phys_layers": (7, 11, 14, 15, 11, 15, 15, 23),
        "remaining_visits": (32, 28, 25, 24, 16, 12, 8, 0),
        "adjacent_pairs": ((18, 19),),
        "bae02_probe_indices": (0, 1, 3, 6),      # visits [11, 15, 19, 35] -> phys [7,11,15,15], rem [32,28,24,8]
        "equal_horizon_indices": (3, 4, 5, 6),    # visits [19, 27, 31, 35] -> exact rem [24,16,12,8] matching Q1!
        "pert_visit_pos": 3,                      # visit 19 (rem=24, horizon-matched with Q1!)
        "vjp_visit_positions": (0, 1, 3, 4, 5, 6),# both role-matched AND horizon-matched!
    },
}

BASIL_SITE_CONFIG: dict[str, Any] = {
    "diffusion_steps_t": (0.20, 0.50, 0.80),
    "sites": (
        {"name": "prelude_exit", "phys_layer": 1, "core_visit": -1, "clock": "prelude"},
        {"name": "core_v0", "phys_layer": 6, "core_visit": 0, "clock": "core_loop"},
        {"name": "core_v1", "phys_layer": 6, "core_visit": 1, "clock": "core_loop"},
        {"name": "core_v2", "phys_layer": 6, "core_visit": 2, "clock": "core_loop"},
        {"name": "core_v3", "phys_layer": 6, "core_visit": 3, "clock": "core_loop"},
        {"name": "coda_exit", "phys_layer": 13, "core_visit": -1, "clock": "coda"},
    ),
    "window_len": 16,
    "block_size": 32,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def write_text_atomic(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    data = text.replace("\r\n", "\n").encode("utf-8")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_bytes(data)


def write_json_atomic(path: Path, obj: Any, *, indent: int = 2) -> str:
    text = json.dumps(obj, indent=indent, sort_keys=True, ensure_ascii=False) + "\n"
    return write_text_atomic(path, text)


def write_npz_atomic(path: Path, arrays: dict[str, np.ndarray], *, compressed: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        if compressed:
            np.savez_compressed(f, **arrays)
        else:
            np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return sha256_file(path)


def verify_local_checkpoint(arm_key: str) -> dict[str, Any]:
    spec = LOCAL_CHECKPOINT_SPECS[arm_key]
    wp = Path(spec["weights_path"])
    exists = wp.is_file()
    if not exists:
        return {"arm_key": arm_key, "verified": False, "reason": "file_missing", "path": str(wp)}
    sz = wp.stat().st_size
    got_sha = sha256_file(wp)
    ok = (sz == spec["expected_bytes"]) and (got_sha == spec["expected_sha256"])
    return {
        "arm_key": arm_key,
        "verified": ok,
        "bytes": sz,
        "expected_bytes": spec["expected_bytes"],
        "sha256": got_sha,
        "expected_sha256": spec["expected_sha256"],
        "model_revision": spec["model_revision"],
        "lsa_word": spec["lsa_word"],
        "clock_kind": spec["clock_kind"],
    }


def query_gpu_telemetry() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total,temperature.gpu,power.draw,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "gpu_used_mib": float(parts[0]),
            "gpu_free_mib": float(parts[1]),
            "gpu_total_mib": float(parts[2]),
            "gpu_temp_c": float(parts[3]),
            "gpu_power_w": float(parts[4]) if parts[4] != "[N/A]" else -1.0,
            "gpu_util_pct": float(parts[5]),
        }
    except Exception as exc:  # pragma: no cover
        return {
            "gpu_used_mib": -1.0,
            "gpu_free_mib": -1.0,
            "gpu_total_mib": -1.0,
            "gpu_temp_c": -1.0,
            "gpu_power_w": -1.0,
            "gpu_util_pct": -1.0,
            "error": str(exc),
        }


def query_host_resources(staging_dir: Path = DEFAULT_STAGING_DIR) -> dict[str, Any]:
    ram_avail_mib = float(psutil.virtual_memory().available / (1024 ** 2)) if psutil else -1.0
    ram_total_mib = float(psutil.virtual_memory().total / (1024 ** 2)) if psutil else -1.0
    try:
        du = shutil.disk_usage(staging_dir if staging_dir.exists() else staging_dir.anchor)
        disk_free_gb = float(du.free / (1024 ** 3))
    except OSError:
        disk_free_gb = -1.0
    return {
        "ram_avail_mib": round(ram_avail_mib, 1),
        "ram_total_mib": round(ram_total_mib, 1),
        "staging_free_gb": round(disk_free_gb, 2),
    }


def check_lease_and_vram(lease_id: str, *, require_idle: bool = True, max_idle_mib: float = 300.0) -> dict[str, Any]:
    if not lease_id or len(lease_id.strip()) < 6:
        raise RuntimeError(f"Refusing GPU run without explicit lease id: {lease_id!r}")
    vramorama_path = shutil.which("vramorama")
    gpu = query_gpu_telemetry()
    if require_idle and gpu["gpu_used_mib"] > max_idle_mib:
        raise RuntimeError(f"GPU not idle before lease {lease_id}: used={gpu['gpu_used_mib']} MiB > {max_idle_mib}")
    return {
        "lease_id": lease_id,
        "vramorama_installed": vramorama_path is not None,
        "lease_mode": "VRAMORAMA" if vramorama_path else "OPERATOR_AUTHORIZED_LOCAL_EXCLUSIVE_CHECKED_VIA_NVIDIA_SMI",
        "initial_gpu": gpu,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }


@dataclass
class ThermalGuardConfig:
    pace_temp_low_c: float = 82.0
    pace_temp_high_c: float = 84.5
    pace_sleep_low_s: float = 0.25
    pace_sleep_high_s: float = 0.75
    pause_temp_c: float = 86.5
    resume_temp_c: float = 81.5
    hard_abort_temp_c: float = 91.0
    max_cooldown_s: float = 120.0
    max_failed_cooldowns: int = 5
    vram_hard_limit_mib: float = 3650.0
    min_ram_avail_mib: float = 2048.0
    min_disk_free_gb: float = 10.0
    soft_stop_iso: str = DEFAULT_SOFT_STOP_ISO
    hard_stop_iso: str = DEFAULT_HARD_STOP_ISO


class StopSignal(RuntimeError):
    """Raised on graceful ThermalGuard / VRAM / RAM / Disk / Clock stop."""


class LaptopThermalGuard:
    """Adaptive thermal, VRAM, RAM, disk, and deadline guard for overnight 3050 runs."""

    def __init__(
        self,
        log_path: Path,
        cfg: ThermalGuardConfig | None = None,
        *,
        sample_every: int = 1,
        base_pace_s: float = 0.0,
    ) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg or ThermalGuardConfig()
        self.sample_every = max(1, int(sample_every))
        self.base_pace_s = float(base_pace_s)
        self._counter = 0
        self._failed_cooldowns = 0
        self.max_temp_c = 0.0
        self.max_vram_used_mib = 0.0
        self.min_ram_avail_mib = 1e9
        self.n_cooldowns = 0
        self.soft_dt = datetime.fromisoformat(self.cfg.soft_stop_iso)
        self.hard_dt = datetime.fromisoformat(self.cfg.hard_stop_iso)

    def _log(self, rec: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")

    def past_soft_stop(self) -> bool:
        return datetime.now(LOCAL_TZ) >= self.soft_dt

    def past_hard_stop(self) -> bool:
        return datetime.now(LOCAL_TZ) >= self.hard_dt

    def check(self, tag: str, *, force: bool = False, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        self._counter += 1
        now_local = datetime.now(LOCAL_TZ)
        if now_local >= self.hard_dt:
            rec = {"ts": now_local.isoformat(), "tag": tag, "event": "HARD_DEADLINE_STOP"}
            self._log(rec)
            raise StopSignal(f"Hard deadline {self.cfg.hard_stop_iso} reached at {now_local.isoformat()}")

        if not force and (self._counter % self.sample_every) != 0:
            if self.base_pace_s > 0:
                time.sleep(self.base_pace_s)
            return {}

        gpu = query_gpu_telemetry()
        host = query_host_resources(self.log_path.parent)
        temp = gpu["gpu_temp_c"]
        vram = gpu["gpu_used_mib"]
        ram = host["ram_avail_mib"]
        disk = host["staging_free_gb"]
        if temp > self.max_temp_c:
            self.max_temp_c = temp
        if vram > self.max_vram_used_mib:
            self.max_vram_used_mib = vram
        if ram > 0 and ram < self.min_ram_avail_mib:
            self.min_ram_avail_mib = ram

        rec = {"ts": now_local.isoformat(), "tag": tag, **gpu, **host}
        if extra:
            rec.update(extra)

        if vram >= 0 and vram > self.cfg.vram_hard_limit_mib:
            rec["event"] = "VRAM_HARD_STOP"
            self._log(rec)
            raise StopSignal(f"VRAM {vram:.1f} MiB > limit {self.cfg.vram_hard_limit_mib:.1f} MiB")
        if ram >= 0 and ram < self.cfg.min_ram_avail_mib:
            rec["event"] = "RAM_HARD_STOP"
            self._log(rec)
            raise StopSignal(f"RAM avail {ram:.1f} MiB < reserve {self.cfg.min_ram_avail_mib:.1f} MiB")
        if disk >= 0 and disk < self.cfg.min_disk_free_gb:
            rec["event"] = "DISK_HARD_STOP"
            self._log(rec)
            raise StopSignal(f"Disk free {disk:.2f} GiB < reserve {self.cfg.min_disk_free_gb:.2f} GiB")

        if temp >= self.cfg.hard_abort_temp_c:
            rec["event"] = "THERMAL_HARD_ABORT"
            self._log(rec)
            raise StopSignal(f"GPU temp {temp:.1f}C >= hard abort {self.cfg.hard_abort_temp_c:.1f}C")

        if temp >= self.cfg.pause_temp_c:
            self.n_cooldowns += 1
            rec["event"] = "THERMAL_COOLDOWN_START"
            self._log(rec)
            t0 = time.monotonic()
            cooled = False
            while time.monotonic() - t0 < self.cfg.max_cooldown_s:
                time.sleep(5.0)
                g2 = query_gpu_telemetry()
                if g2["gpu_temp_c"] >= self.cfg.hard_abort_temp_c:
                    self._log({"ts": datetime.now(LOCAL_TZ).isoformat(), "tag": tag, "event": "THERMAL_HARD_ABORT_IN_COOLDOWN", **g2})
                    raise StopSignal(f"GPU temp {g2['gpu_temp_c']:.1f}C during cooldown")
                if g2["gpu_temp_c"] <= self.cfg.resume_temp_c:
                    cooled = True
                    self._failed_cooldowns = 0
                    self._log({"ts": datetime.now(LOCAL_TZ).isoformat(), "tag": tag, "event": "THERMAL_COOLDOWN_DONE", "waited_s": round(time.monotonic() - t0, 1), **g2})
                    break
            if not cooled:
                self._failed_cooldowns += 1
                self._log({"ts": datetime.now(LOCAL_TZ).isoformat(), "tag": tag, "event": "THERMAL_COOLDOWN_TIMEOUT", "consecutive": self._failed_cooldowns})
                if self._failed_cooldowns >= self.cfg.max_failed_cooldowns:
                    raise StopSignal(f"Failed to cool down {self._failed_cooldowns} times consecutively")
        else:
            self._log(rec)
            sleep_s = self.base_pace_s
            if temp >= self.cfg.pace_temp_high_c:
                sleep_s = max(sleep_s, self.cfg.pace_sleep_high_s)
            elif temp >= self.cfg.pace_temp_low_c:
                sleep_s = max(sleep_s, self.cfg.pace_sleep_low_s)
            if sleep_s > 0:
                time.sleep(sleep_s)
        return rec

    def summary(self) -> dict[str, Any]:
        return {
            "cfg": asdict(self.cfg),
            "max_temp_c": round(self.max_temp_c, 1),
            "max_vram_used_mib": round(self.max_vram_used_mib, 1),
            "min_ram_avail_mib": None if self.min_ram_avail_mib > 1e8 else round(self.min_ram_avail_mib, 1),
            "n_cooldowns": self.n_cooldowns,
            "samples": self._counter,
            "log_path": str(self.log_path),
        }
