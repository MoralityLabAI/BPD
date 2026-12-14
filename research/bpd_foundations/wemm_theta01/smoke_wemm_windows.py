"""Run a bounded text-only smoke test with the pinned Windows WeMM runner."""

import argparse
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import time


GIB = 1024**3
EMBEDDING_TOKEN = 248077
DIMENSIONS = 2048
TEXTS = {
    "dog": "A dog runs on the grass.",
    "dog_repeat": "A dog runs on the grass.",
    "related": "A puppy sprints through a grassy field.",
    "unrelated": "The central bank published its quarterly inflation forecast.",
}


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.DWORD),
        ("memory_load", wintypes.DWORD),
        ("total_phys", ctypes.c_ulonglong),
        ("available_phys", ctypes.c_ulonglong),
        ("total_pagefile", ctypes.c_ulonglong),
        ("available_pagefile", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong),
        ("available_virtual", ctypes.c_ulonglong),
        ("available_extended", ctypes.c_ulonglong),
    ]


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.DWORD),
        ("page_fault_count", wintypes.DWORD),
        ("peak_working_set", ctypes.c_size_t),
        ("working_set", ctypes.c_size_t),
        ("peak_paged_pool", ctypes.c_size_t),
        ("paged_pool", ctypes.c_size_t),
        ("peak_nonpaged_pool", ctypes.c_size_t),
        ("nonpaged_pool", ctypes.c_size_t),
        ("pagefile_usage", ctypes.c_size_t),
        ("peak_pagefile_usage", ctypes.c_size_t),
        ("private_usage", ctypes.c_size_t),
    ]


def peak_working_set(pid):
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    query = ctypes.windll.psapi.GetProcessMemoryInfo
    query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemoryCounters), wintypes.DWORD]
    handle = kernel.OpenProcess(0x1010, False, pid)
    if not handle:
        return None
    try:
        size = ctypes.sizeof(ProcessMemoryCounters)
        counters = ProcessMemoryCounters(length=size)
        return counters.peak_working_set if query(handle, ctypes.byref(counters), size) else None
    finally:
        kernel.CloseHandle(handle)


def limit_working_set(pid, maximum_bytes):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    setter = kernel.SetProcessWorkingSetSizeEx
    setter.argtypes = [wintypes.HANDLE, ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD]
    process_set_quota = 0x0100
    allow_below_minimum = 0x0002
    enforce_maximum = 0x0004
    handle = kernel.OpenProcess(process_set_quota, False, pid)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        if not setter(handle, 50 * 4096, maximum_bytes, allow_below_minimum | enforce_maximum):
            raise ctypes.WinError(ctypes.get_last_error())
    finally:
        kernel.CloseHandle(handle)


def sample_resources(pid=None):
    memory = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise ctypes.WinError()
    model_gpu = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used,memory.free,temperature.gpu",
         "--format=csv,noheader,nounits"],
        text=True,
        timeout=8,
    ).strip()
    used, free, temperature = model_gpu.split(",")
    sample = {
        "available_ram_bytes": memory.available_phys,
        "available_commit_bytes": memory.available_pagefile,
        "device_vram_used_mib": int(used),
        "device_vram_free_mib": int(free),
        "device_temperature_c": float(temperature),
    }
    if pid is not None:
        sample["runner_peak_working_set_bytes"] = peak_working_set(pid)
    return sample


def cosine(first, second):
    numerator = math.fsum(x * y for x, y in zip(first, second, strict=True))
    result = numerator / (math.hypot(*first) * math.hypot(*second))
    return min(1.0, max(-1.0, result))


def validate(output, directory, texts=TEXTS):
    results = json.loads(output.read_text(encoding="utf-8"))
    if set(results) != set(texts):
        raise ValueError("Runner omitted or added a smoke case")
    vectors = {}
    records = {}
    for name, record in results.items():
        tokens = record["token_ids"]
        vector = record["vectors"]["full"]
        if not tokens or tokens[-1] != EMBEDDING_TOKEN:
            raise ValueError(f"Incorrect final token: {name}")
        if len(vector) != DIMENSIONS or not all(map(math.isfinite, vector)):
            raise ValueError(f"Invalid full embedding: {name}")
        norm = math.hypot(*vector)
        if abs(norm - 1) > 0.015:
            raise ValueError(f"Unexpected vector norm for {name}: {norm}")
        vectors[name] = vector
        records[name] = {"token_count": len(tokens), "final_token": tokens[-1], "norm": norm}
    smoke_metrics = {}
    if texts == TEXTS:
        if results["dog"]["token_ids"] != results["dog_repeat"]["token_ids"]:
            raise ValueError("Identical text tokenized differently")
        drift = 1 - cosine(vectors["dog"], vectors["dog_repeat"])
        if drift > 1e-5:
            raise ValueError(f"Repeat drift exceeds smoke tolerance: {drift}")
        smoke_metrics = {
            "repeat_cosine_drift": drift,
            "repeat_bitwise_equal": vectors["dog"] == vectors["dog_repeat"],
            "related_cosine": cosine(vectors["dog"], vectors["related"]),
            "unrelated_cosine": cosine(vectors["dog"], vectors["unrelated"]),
        }
    for name, vector in vectors.items():
        (directory / f"{name}.f32").write_bytes(struct.pack(f"<{DIMENSIONS}f", *vector))
    return {
        "dimensions": DIMENSIONS,
        "dtype": "float32-le",
        "cases": records,
        **smoke_metrics,
    }


def run(runner, model, cuda_bin, directory, gpu_layers, deadline_seconds, working_set_gib, texts,
        thermal_stop_c=None):
    directory.mkdir(parents=True, exist_ok=False)
    request = directory / "request.json"
    response = directory / "response.json"
    request.write_text(json.dumps({
        "embedding_token_id": EMBEDDING_TOKEN,
        "image_token_id": 248056,
        "gpu_layers": gpu_layers,
        "threads": 6,
        "context": 128,
        "batch": 128,
        "contiguous_embeddings": True,
        "mrl_dimensions": [],
        "cases": [
            {"name": name, "prompt": f"\n<|im_start|>user\n{text}<|im_end|>\n<embedding>"}
            for name, text in texts.items()
        ],
    }), encoding="utf-8")
    args = [
        str(runner.resolve()), "--model", str((model / "language-Q8_0.gguf").resolve()),
        "--mmproj", str((model / "mmproj.gguf").resolve()),
        "--input", str(request.resolve()), "--output", str(response.resolve()),
    ]
    env = os.environ | {"PATH": str(cuda_bin.resolve()) + os.pathsep + os.environ["PATH"]}
    samples = [sample_resources()]
    if thermal_stop_c is not None and samples[0]["device_temperature_c"] >= thermal_stop_c:
        raise RuntimeError("Initial device temperature is at or above the stop threshold")
    start = time.monotonic()
    failure = None
    low_ram_samples = 0
    with (directory / "runner.log").open("wb") as log:
        with subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT) as process:
            try:
                if working_set_gib:
                    limit_working_set(process.pid, working_set_gib * GIB)
                while True:
                    try:
                        process.wait(timeout=1.0)
                        break
                    except subprocess.TimeoutExpired:
                        elapsed = time.monotonic() - start
                        measure = sample_resources(process.pid) | {"elapsed_seconds": elapsed}
                        samples.append(measure)
                        low_ram_samples = (
                            low_ram_samples + 1 if measure["available_ram_bytes"] < GIB else 0
                        )
                        if low_ram_samples >= 3:
                            raise RuntimeError("Available host RAM below 1 GiB")
                        if measure["device_vram_free_mib"] < 512:
                            raise RuntimeError("Available device VRAM below 512 MiB")
                        if thermal_stop_c is not None and measure["device_temperature_c"] >= thermal_stop_c:
                            raise RuntimeError("Device temperature reached its stop threshold")
                        if elapsed > deadline_seconds:
                            raise RuntimeError("Smoke deadline reached")
            except (RuntimeError, subprocess.SubprocessError, OSError, ValueError) as error:
                failure = str(error)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
    metrics = {
        "gpu_layers": gpu_layers,
        "working_set_cap_bytes": working_set_gib * GIB if working_set_gib else None,
        "thermal_stop_c": thermal_stop_c,
        "peak_sampled_device_temperature_c": max(s["device_temperature_c"] for s in samples),
        "wall_seconds_including_startup": time.monotonic() - start,
        "exit_code": process.returncode,
        "failure": failure,
        "peak_sampled_device_vram_mib": max(s["device_vram_used_mib"] for s in samples),
        "minimum_available_system_ram_bytes": min(s["available_ram_bytes"] for s in samples),
        "peak_runner_working_set_bytes": max(
            (peak for sample in samples if (peak := sample.get("runner_peak_working_set_bytes"))),
            default=None,
        ),
        "resource_samples": samples,
    }
    try:
        if process.returncode or failure:
            raise RuntimeError(failure or f"Runner exited {process.returncode}. See runner.log.")
        metrics.update(validate(response, directory, texts))
        duration = metrics["wall_seconds_including_startup"]
        metrics["documents_per_second_including_startup"] = len(texts) / duration
        metrics["tokens_per_second_including_startup"] = sum(
            case["token_count"] for case in metrics["cases"].values()
        ) / duration
    except (RuntimeError, ValueError) as error:
        metrics["failure"] = str(error)
        raise
    finally:
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items() if key != "resource_samples"}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("runner", "model", "cuda_bin", "directory"):
        parser.add_argument(path, type=Path)
    parser.add_argument("--gpu-layers", type=int, required=True)
    parser.add_argument("--deadline-seconds", type=int, default=300)
    parser.add_argument("--working-set-gib", type=int, default=0)
    parser.add_argument("--cases-json", type=Path, help="JSON object mapping case names to text")
    parser.add_argument("--thermal-stop-c", type=float)
    args = parser.parse_args()
    if args.gpu_layers < 0 or args.deadline_seconds <= 0 or args.working_set_gib < 0:
        parser.error("GPU layers and working set must be nonnegative and deadline positive")
    if args.thermal_stop_c is not None and not 0 < args.thermal_stop_c <= 100:
        parser.error("thermal stop must be in (0, 100] degrees Celsius")
    texts = TEXTS if args.cases_json is None else json.loads(args.cases_json.read_text(encoding="utf-8"))
    if not isinstance(texts, dict) or not texts or any(
        not re.fullmatch(r"[A-Za-z0-9_-]+", key) or not isinstance(value, str) or not value.strip()
        or "<|" in value or "<embedding>" in value
        for key, value in texts.items()
    ):
        parser.error("cases must map simple names to nonempty text without control tokens")
    run(args.runner, args.model, args.cuda_bin, args.directory, args.gpu_layers,
        args.deadline_seconds, args.working_set_gib, texts, args.thermal_stop_c)
