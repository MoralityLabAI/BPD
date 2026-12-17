"""Launch one CPU worker under a Windows job before its first instruction."""

import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes as W
from pathlib import Path

MEMORY_BYTES = 6 * 1024**3
DEADLINE_SECONDS = 25


class BasicLimits(C.Structure):
    _fields_ = [
        ("process_time", C.c_longlong), ("job_time", C.c_longlong),
        ("flags", W.DWORD), ("min_working_set", C.c_size_t),
        ("max_working_set", C.c_size_t), ("active_processes", W.DWORD),
        ("affinity", C.c_size_t), ("priority", W.DWORD), ("scheduling", W.DWORD),
    ]


class ExtendedLimits(C.Structure):
    _fields_ = [
        ("basic", BasicLimits), ("io", C.c_ulonglong * 6),
        ("process_memory", C.c_size_t), ("job_memory", C.c_size_t),
        ("peak_process_memory", C.c_size_t), ("peak_job_memory", C.c_size_t),
    ]


class Accounting(C.Structure):
    _fields_ = [
        ("user", C.c_longlong), ("kernel", C.c_longlong),
        ("period_user", C.c_longlong), ("period_kernel", C.c_longlong),
        ("faults", W.DWORD), ("processes", W.DWORD),
        ("active", W.DWORD), ("terminated", W.DWORD),
    ]


def run(command, *, deadline=DEADLINE_SECONDS):
    if sys.platform != "win32" or not 0 < deadline <= DEADLINE_SECONDS:
        raise ValueError("Windows job enforcement and a deadline of at most 25 seconds required")

    import _winapi as win

    kernel = C.WinDLL("kernel32", use_last_error=True)
    signatures = {
        "CreateJobObjectW": (W.HANDLE, [C.c_void_p, W.LPCWSTR]),
        "SetInformationJobObject": (W.BOOL, [W.HANDLE, C.c_int, C.c_void_p, W.DWORD]),
        "QueryInformationJobObject": (
            W.BOOL, [W.HANDLE, C.c_int, C.c_void_p, W.DWORD, C.c_void_p],
        ),
        "AssignProcessToJobObject": (W.BOOL, [W.HANDLE, W.HANDLE]),
        "TerminateJobObject": (W.BOOL, [W.HANDLE, W.UINT]),
        "ResumeThread": (W.DWORD, [W.HANDLE]),
    }
    for name, (result, args) in signatures.items():
        fn = getattr(kernel, name)
        fn.restype, fn.argtypes = result, args

    def checked(result):
        if not result:
            raise C.WinError(C.get_last_error())
        return result

    job = checked(kernel.CreateJobObjectW(None, None))
    process = thread = None
    try:
        limits = ExtendedLimits()
        # ACTIVE_PROCESS | JOB_MEMORY | KILL_ON_JOB_CLOSE; no breakaway.
        limits.basic.flags = 0x8 | 0x200 | 0x2000
        limits.basic.active_processes = 1
        limits.job_memory = MEMORY_BYTES
        checked(kernel.SetInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits)))
        env = os.environ | dict.fromkeys(
            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"), "1",
        ) | {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
        started = time.monotonic()
        process, thread, pid, _ = win.CreateProcess(
            command[0], subprocess.list2cmdline(command), None, None, False,
            0x4 | 0x08000000, env, None, subprocess.STARTUPINFO(),
        )
        checked(kernel.AssignProcessToJobObject(job, process))
        checked(kernel.QueryInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits), None))
        if (limits.basic.flags, limits.basic.active_processes, limits.job_memory) != (
            0x2208, 1, MEMORY_BYTES,
        ):
            raise RuntimeError("Windows job limits failed verification")
        if kernel.ResumeThread(thread) != 1:
            raise RuntimeError("Could not resume bounded worker")
        remaining = max(0, int((deadline - (time.monotonic() - started)) * 1000))
        wait = win.WaitForSingleObject(process, remaining)
        timed_out = wait == win.WAIT_TIMEOUT
        if timed_out:
            checked(kernel.TerminateJobObject(job, 124))
            win.WaitForSingleObject(process, 1000)
        elif wait != win.WAIT_OBJECT_0:
            raise RuntimeError(f"Unexpected worker wait result {wait}")
        elapsed = time.monotonic() - started
        accounting = Accounting()
        checked(kernel.QueryInformationJobObject(
            job, 1, C.byref(accounting), C.sizeof(accounting), None,
        ))
        checked(kernel.QueryInformationJobObject(job, 9, C.byref(limits), C.sizeof(limits), None))
        return {
            "mechanism": "windows_job_object", "reserved_active_process_slots": 1,
            "pid": pid, "limit_commit_bytes": MEMORY_BYTES, "deadline_seconds": deadline,
            "timed_out": timed_out, "exit_code": win.GetExitCodeProcess(process),
            "elapsed_seconds": elapsed, "peak_job_commit_bytes": limits.peak_job_memory,
            "cpu_seconds": (accounting.user + accounting.kernel) / 10_000_000,
            "processes": accounting.processes,
        }
    finally:
        if process is not None:
            if win.GetExitCodeProcess(process) == 259:
                win.TerminateProcess(process, 125)
            win.CloseHandle(process)
            win.CloseHandle(thread)
        win.CloseHandle(job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    worker_args = args.args[1:] if args.args[:1] == ["--"] else args.args
    command = [sys.executable, *worker_args]
    try:
        receipt = run(command)
    except (OSError, RuntimeError, ValueError) as error:
        receipt = {"exit_code": 125, "enforcement_error": str(error)}
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return min(receipt["exit_code"], 125)


if __name__ == "__main__":
    raise SystemExit(main())
