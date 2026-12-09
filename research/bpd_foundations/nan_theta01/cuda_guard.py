"""Supervise one RTX 5080 parity worker with a fail-closed thermal stop."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import psutil

from research.bpd_foundations.overnight3050.thermal_limits import parse_hardware_limits

THERMAL_STOP_C = 83
GPU_CAP_MIB = 11264
GPU_START_FREE_MIB = 12288
MIN_AVAILABLE_BYTES = 8 * 1024**3
MAX_PROCESS_RSS_BYTES = 14 * 1024**3
TIMEOUT_S = 240
LAPE_TIMEOUT_S = 480


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=4).strip()


def sample(gpu, worker=None):
    fields = "temperature.gpu,utilization.gpu,memory.used,memory.free"
    temp, utilization, used, free = map(int, smi("-i", gpu, f"--query-gpu={fields}",
                                               "--format=csv,noheader,nounits").split(","))
    pids = smi("-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader,nounits")
    other_compute = sum(int(pid) != worker for pid in pids.splitlines())
    rss = 0
    if worker is not None:
        try:
            rss = psutil.Process(worker).memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return {"timestamp_utc": time.time(), "temperature_c": temp, "utilization_pct": utilization,
            "used_mib": used, "free_mib": free, "other_compute_processes": other_compute,
            "worker_rss_bytes": rss, "host_available_bytes": psutil.virtual_memory().available}


def temperature_limit(gpu):
    text = smi("-i", gpu, "-q", "-d", "TEMPERATURE")
    try:
        limits = parse_hardware_limits(text)
    except ValueError:
        # Current drivers also report the target plus relative T.Limit fields.
        match = re.search(r"^\s*GPU Target Temperature\s*:\s*(\d+) C\s*$", text, re.MULTILINE)
        if not match:
            raise
        limits = {"GPU Target Temperature": int(match.group(1))}
    return min(THERMAL_STOP_C, *limits.values()), limits


def resource_stop(sampled, limit):
    if sampled["temperature_c"] >= limit:
        return "registered thermal stop"
    if sampled["other_compute_processes"]:
        return "competing GPU workload"
    if sampled["host_available_bytes"] < MIN_AVAILABLE_BYTES or sampled["worker_rss_bytes"] > MAX_PROCESS_RSS_BYTES:
        return "host memory cap"
    if sampled["used_mib"] > GPU_CAP_MIB:
        return "GPU memory cap"
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--collatz-smoke", type=Path)
    parser.add_argument("--comparator", action="store_true")
    parser.add_argument("--lape-nanbeige", type=Path)
    parser.add_argument("--lape-theta", type=Path)
    args = parser.parse_args()
    lape = args.lape_nanbeige is not None or args.lape_theta is not None
    if lape and (not args.lape_nanbeige or not args.lape_theta or args.fixture or args.collatz_smoke or args.comparator):
        parser.error("Provide both LAPE inputs and use a separate run from Nanbeige parity or Collatz")
    args.out_dir.mkdir(parents=False, exist_ok=False)
    deadline_s = LAPE_TIMEOUT_S if lape else TIMEOUT_S
    receipt = {"registered_temperature_limit_c": THERMAL_STOP_C, "gpu_cap_mib": GPU_CAP_MIB, "deadline_seconds": deadline_s,
               "start_free_mib": GPU_START_FREE_MIB, "started": False, "child_exit": None}
    started = time.monotonic()
    reason = None
    child = None
    try:
        inventory = csv.reader(smi("--query-gpu=uuid,name,driver_version", "--format=csv,noheader").splitlines(),
                               skipinitialspace=True)
        (gpu, name, driver), = [row for row in inventory if "RTX 5080" in row[1]]
        limit, hardware = temperature_limit(gpu)
        receipt.update({"gpu": name, "driver": driver, "thermal_stop_c": limit, "reported_hardware_limits_c": hardware})
        initial = sample(gpu)
        receipt["initial"] = initial
        reason = resource_stop(initial, limit)
        if reason is None and (initial["free_mib"] < GPU_START_FREE_MIB or initial["utilization_pct"] > 5):
            reason = "GPU admission capacity or utilization"
        if reason is None:
            if lape:
                command = [sys.executable, "-m", "research.bpd_foundations.nan_theta01.native_lape",
                           "--nanbeige", str(args.lape_nanbeige.resolve()), "--theta", str(args.lape_theta.resolve())]
            else:
                command = [sys.executable, "-m", "research.bpd_foundations.nan_theta01.native_parity", "--cuda-worker"]
                if args.fixture:
                    command.append("--fixture")
                if args.collatz_smoke:
                    command.extend(("--collatz-smoke", str(args.collatz_smoke.resolve())))
                if args.comparator:
                    command.append("--comparator")
            command.extend(("--snapshot", str(args.snapshot.resolve()), "--out", str((args.out_dir / "parity.json").resolve())))
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "NAN_THETA01_GUARDED_GPU": "1", "HF_HUB_OFFLINE": "1",
                   "TRANSFORMERS_OFFLINE": "1"}
            with (args.out_dir / "worker.log").open("x", encoding="utf-8") as log, \
                    (args.out_dir / "telemetry.jsonl").open("x", encoding="utf-8") as telemetry:
                child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                receipt["started"] = True
                receipt["maximum_sampled_temperature_c"] = initial["temperature_c"]
                while child.poll() is None:
                    current = sample(gpu, child.pid)
                    telemetry.write(json.dumps(current) + "\n")
                    telemetry.flush()
                    receipt["maximum_sampled_temperature_c"] = max(receipt["maximum_sampled_temperature_c"],
                                                                  current["temperature_c"])
                    reason = resource_stop(current, limit)
                    if reason or time.monotonic() - started >= deadline_s:
                        reason = reason or "worker deadline"
                        break
                    time.sleep(0.5)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        reason = f"GPU telemetry or supervisor failure: {type(exc).__name__}: {exc}"
    finally:
        if child is not None:
            if child.poll() is None:
                child.kill()
            receipt["child_exit"] = child.wait(timeout=15)
        receipt.update({"stop_reason": reason, "wall_seconds": time.monotonic() - started})
        (args.out_dir / "supervisor.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if reason or receipt["child_exit"] != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
