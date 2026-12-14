"""Keep the native Nanbeige worker within the existing RTX 5080 guard."""

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import psutil

from research.bpd_foundations.nan_theta01.cuda_guard import (
    GPU_CAP_MIB, GPU_START_FREE_MIB, resource_stop, smi, temperature_limit,
)


DEADLINE_SECONDS = 720


def read_gpu(device, pid=None):
    fields = "temperature.gpu,utilization.gpu,memory.used,memory.free"
    temp, use, allocated, free = map(float, smi("-i", device, f"--query-gpu={fields}",
                                               "--format=csv,noheader,nounits").split(","))
    active = smi("-i", device, "--query-compute-apps=pid", "--format=csv,noheader,nounits")
    worker_rss = 0
    if pid is not None:
        try:
            worker_rss = psutil.Process(pid).memory_info().rss
        except psutil.NoSuchProcess:
            pass
    return {"timestamp_utc": time.time(), "temperature_c": temp, "utilization_pct": use,
            "used_mib": allocated, "free_mib": free, "other_compute_processes": sum(int(value) != pid for value in active.splitlines()),
            "worker_rss_bytes": worker_rss, "host_available_bytes": psutil.virtual_memory().available}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "preparation", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--calibrate-boundary", action="store_true")
    mode.add_argument("--calibrate-components", action="store_true")
    mode.add_argument("--repair-boundary", action="store_true")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    if args.repair_boundary != (args.calibration is not None):
        parser.error("--repair-boundary and --calibration must be provided together")
    args.out.mkdir()
    receipt = {"deadline_seconds": DEADLINE_SECONDS, "gpu_cap_mib": GPU_CAP_MIB, "started": False}
    start = time.monotonic()
    stop, child = None, None
    try:
        inventory = csv.reader(smi("--query-gpu=uuid,name,driver_version", "--format=csv,noheader").splitlines(),
                               skipinitialspace=True)
        (gpu, name, driver), = [row for row in inventory if "RTX 5080" in row[1]]
        limit, hardware = temperature_limit(gpu)
        initial = read_gpu(gpu)
        receipt.update({"gpu": name, "driver": driver, "thermal_stop_c": limit, "hardware_limits_c": hardware,
                        "initial": initial})
        stop = resource_stop(initial, limit)
        if stop is None and (initial["free_mib"] < GPU_START_FREE_MIB or initial["utilization_pct"] > 5):
            stop = "GPU admission capacity or utilization"
        if stop is None:
            module = "calibrate_nan_boundary" if args.calibrate_boundary else "run_nan_native_feedback"
            if args.calibrate_components:
                module = "calibrate_nan_components"
            if args.repair_boundary:
                module = "run_nan_boundary_repair"
            command = [sys.executable, "-u", "-B", "-m", f"research.bpd_foundations.wemm_theta01.{module}",
                       "--snapshot", str(args.snapshot.resolve()), "--preparation", str(args.preparation.resolve()),
                       "--out", str((args.out / "worker").resolve())]
            if args.repair_boundary:
                command.extend(("--calibration", str(args.calibration.resolve())))
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "NAN_NATIVE_GUARDED_GPU": "1",
                   "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
            with (args.out / "worker.log").open("x", encoding="utf-8") as log, \
                    (args.out / "telemetry.jsonl").open("x", encoding="utf-8") as telemetry:
                child = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                receipt.update({"started": True, "peak_sampled_temperature_c": initial["temperature_c"],
                                "peak_sampled_device_mib": initial["used_mib"]})
                while child.poll() is None:
                    current = read_gpu(gpu, child.pid)
                    telemetry.write(json.dumps(current) + "\n")
                    telemetry.flush()
                    receipt["peak_sampled_temperature_c"] = max(receipt["peak_sampled_temperature_c"], current["temperature_c"])
                    receipt["peak_sampled_device_mib"] = max(receipt["peak_sampled_device_mib"], current["used_mib"])
                    stop = resource_stop(current, limit)
                    if stop or time.monotonic() - start >= DEADLINE_SECONDS:
                        stop = stop or "worker deadline"
                        break
                    time.sleep(0.5)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        stop = f"{type(exc).__name__}: {exc}"
    finally:
        if child is not None:
            if child.poll() is None:
                child.kill()
            receipt["child_exit"] = child.wait(timeout=15)
        receipt.update({"stop_reason": stop, "wall_seconds": time.monotonic() - start})
        (args.out / "supervisor.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    if stop or receipt.get("child_exit") != 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
