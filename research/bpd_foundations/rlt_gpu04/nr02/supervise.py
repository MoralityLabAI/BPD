"""BPD-NR02 RTX 3050 GPU watchdog supervisor.

Enforces the registered NR02 execution safeguards:
  - Live 3 GiB VRAMorama lease verified via `vramorama leases --json`
  - 2 GiB PyTorch CUDA allocator ceiling (enforced in nr02.gym)
  - 4 GiB host process-tree working set ceiling
  - 2 GiB output directory ceiling
  - 71 C root/fit-boundary cooldown and 82 C hard stop
  - 120-minute maximum wall time including cooldowns
  - Excluded CUDA smoke verification before the 102-fit diagnostic run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

GIB = 2**30
MAX_WALL_MINUTES = 120
HARD_TEMP_C = 82
COOLDOWN_TEMP_C = 71
MIN_FREE_VRAM_MIB = 512
MAX_WORKING_BYTES = 4 * GIB
MAX_OUTPUT_BYTES = 2 * GIB


def confirm_lease(lease: str) -> None:
    from research.bpd_foundations.rlt_gpu01.supervise import confirm_lease as _check

    _check(lease)


def sample_telemetry(
    out: Path,
    owner: psutil.Process,
    stage: str,
    start: float,
    deadline: float,
    require_gpu_name: str = "RTX 3050",
) -> dict:
    now = time.monotonic()
    if now >= deadline:
        raise RuntimeError(f"NR02 wall-time limit reached ({now - start:.1f}s)")
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            "0",
            "--query-gpu=name,temperature.gpu,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip()
    name, temp_s, free_s, util_s = [s.strip() for s in gpu.split(",")]
    temp_c = int(temp_s)
    free_mib = int(free_s)
    util_pct = int(util_s)

    members = [owner] + owner.children(recursive=True)
    working = 0
    for p in members:
        try:
            working += p.memory_info().rss
        except psutil.Error:
            pass
    ram_free = psutil.virtual_memory().available
    output_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())

    entry = dict(
        epoch=time.time(),
        stage=stage,
        elapsed_seconds=now - start,
        gpu=name,
        temp_c=temp_c,
        free_mib=free_mib,
        util_pct=util_pct,
        working_bytes=working,
        ram_free_bytes=ram_free,
        output_bytes=output_bytes,
    )
    with (out / "telemetry.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

    if require_gpu_name not in name:
        raise RuntimeError(f"GPU mismatch: expected {require_gpu_name}, got {name}")
    if temp_c >= HARD_TEMP_C:
        raise RuntimeError(f"GPU hard thermal stop reached: {temp_c} C >= {HARD_TEMP_C} C")
    if free_mib < MIN_FREE_VRAM_MIB:
        raise RuntimeError(f"GPU free VRAM guard tripped: {free_mib} MiB < {MIN_FREE_VRAM_MIB} MiB")
    if working > MAX_WORKING_BYTES:
        raise RuntimeError(f"Host working set guard tripped: {working} > {MAX_WORKING_BYTES}")
    if ram_free < 2 * GIB + max(0, MAX_WORKING_BYTES - working):
        raise RuntimeError(f"Host free RAM guard tripped: free={ram_free} working={working}")
    if output_bytes > MAX_OUTPUT_BYTES:
        raise RuntimeError(f"Output directory size guard tripped: {output_bytes} > {MAX_OUTPUT_BYTES}")
    return entry


def kill_tree(pid: int) -> None:
    try:
        proc = psutil.Process(pid)
        for child in reversed(proc.children(recursive=True)):
            try:
                child.kill()
            except psutil.Error:
                pass
        proc.kill()
    except psutil.Error:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New output session directory")
    parser.add_argument("--ref-a", type=Path, required=True, help="Verified 5080 CPU reference NPZ")
    parser.add_argument("--ref-b", type=Path, required=True, help="Verified 3050 CPU reference NPZ")
    parser.add_argument("--max-minutes", type=float, default=MAX_WALL_MINUTES)
    parser.add_argument("--resume-from", type=Path, default=None, help="Prior nr02-full directory to resume")
    parser.add_argument("--smoke-receipt", type=Path, default=None, help="Existing smoke receipt when resuming")
    args = parser.parse_args()

    if not (0 < args.max_minutes <= MAX_WALL_MINUTES):
        parser.error(f"--max-minutes must be in (0, {MAX_WALL_MINUTES}]")

    lease = os.environ.get("VRAMORAMA_LEASE")
    if not lease:
        raise SystemExit("no VRAMORAMA_LEASE environment variable; launch via `vramorama run --vram 3G ...`")
    confirm_lease(lease)

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)

    os.environ.update(
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        CUDA_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUTF8="1",
        DORY_RLT_COOL_TO_C=str(COOLDOWN_TEMP_C),
    )

    start = time.monotonic()
    deadline = start + args.max_minutes * 60.0
    owner = psutil.Process()
    print(
        f"NR02 supervisor lease={lease} max_minutes={args.max_minutes:.1f} "
        f"cool_to={COOLDOWN_TEMP_C}C hard_stop={HARD_TEMP_C}C",
        flush=True,
    )

    def run_stage(name: str, module_args: list[str]) -> None:
        print(f"[stage] {name} started", flush=True)
        sample_telemetry(out, owner, name, start, deadline)
        code = None
        failure = None
        log_path = out / f"{name}.log"
        with log_path.open("w", encoding="utf-8") as log_f:
            proc = subprocess.Popen(
                [sys.executable, "-B", "-u", "-m", *module_args],
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            try:
                while proc.poll() is None:
                    time.sleep(2)
                    sample_telemetry(out, owner, name, start, deadline)
                code = proc.returncode
            except Exception as e:
                failure = repr(e)
                kill_tree(proc.pid)
                proc.wait()
            finally:
                (out / f"{name}.status.json").write_text(
                    json.dumps(
                        dict(
                            stage=name,
                            exit_code=code,
                            guard_failure=failure,
                            elapsed_seconds=time.monotonic() - start,
                        ),
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        print(f"[stage] {name} exit={code} guard={failure}", flush=True)
        if code != 0 or failure is not None:
            raise SystemExit(1)

    common = [
        "research.bpd_foundations.rlt_gpu04.nr02.gym",
        "--ref-a",
        str(args.ref_a.resolve()),
        "--ref-b",
        str(args.ref_b.resolve()),
        "--device",
        "cuda",
        "--lease-id",
        lease,
    ]

    if args.resume_from is not None:
        smoke_receipt = (
            args.smoke_receipt.resolve()
            if args.smoke_receipt is not None
            else (args.resume_from.resolve().parent / "cuda-smoke" / "receipt.json")
        )
        run_stage(
            "nr02-full",
            [
                *common,
                "--smoke-receipt",
                str(smoke_receipt),
                "--resume-from",
                str(args.resume_from.resolve()),
                "--out",
                str(out / "nr02-full"),
            ],
        )
    else:
        run_stage("cuda-smoke", [*common, "--smoke", "--out", str(out / "cuda-smoke")])
        smoke_receipt = out / "cuda-smoke" / "receipt.json"
        run_stage(
            "nr02-full",
            [*common, "--smoke-receipt", str(smoke_receipt), "--out", str(out / "nr02-full")],
        )

    print(f"NR02 supervisor completed cleanly in {time.monotonic() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
