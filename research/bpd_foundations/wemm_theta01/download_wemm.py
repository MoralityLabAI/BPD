"""Download and verify the two pinned files needed by the official native runner."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess


MODEL_URL = (
    "https://huggingface.co/tencent/WeMM-Embedding-Omni-35B-A3B-GGUF/"
    "resolve/948e58f630169ca60de8b986fdd19fe611dde106/"
)
GIB = 1024**3
FILES = {
    "mmproj.gguf": (
        899_283_040,
        "553c9ff6728f84bcf07c457309eab6ab2cfae7a5b46b4176d7ebb25d6906ca24",
    ),
    "language-Q8_0.gguf": (
        38_041_567_968,
        "b75e7eb58a5ef42743b8e966dedffe5fc8c49a13db2d2aba95b299570db3d353",
    ),
}


def verify(path, size, expected_digest):
    if path.stat().st_size != size:
        raise ValueError(f"Size mismatch for {path.name}")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_digest:
            raise ValueError(f"SHA-256 mismatch for {path.name}")


def download(target, host_volume, reserve_bytes):
    target.mkdir(parents=True, exist_ok=True)
    remaining = 0
    for name, (size, _) in FILES.items():
        final = target / name
        partial = target / (name + ".partial")
        if not final.exists():
            previous_bytes = partial.stat().st_size if partial.exists() else 0
            if previous_bytes > size:
                raise ValueError(f"Partial file exceeds the published size: {partial}")
            remaining += size - previous_bytes
    for volume in (target, host_volume):
        if shutil.disk_usage(volume).free < remaining + reserve_bytes:
            raise RuntimeError(f"Insufficient backing space on {volume}")

    for name, (size, digest) in FILES.items():
        final = target / name
        if final.exists():
            verify(final, size, digest)
            print(f"Verified existing {name}", flush=True)
            continue
        partial = target / (name + ".partial")
        print(f"Downloading {name} ({size} bytes)", flush=True)
        if not partial.exists() or partial.stat().st_size != size:
            command = [
                "curl", "--fail", "--silent", "--show-error", "--location",
                "--continue-at", "-", "--connect-timeout", "20",
                "--speed-time", "120", "--speed-limit", "1024",
                "--output", str(partial), MODEL_URL + name,
            ]
            with subprocess.Popen(command) as transfer:
                try:
                    while True:
                        try:
                            status = transfer.wait(timeout=10)
                            break
                        except subprocess.TimeoutExpired:
                            free = shutil.disk_usage(host_volume).free
                            written = partial.stat().st_size if partial.exists() else 0
                            print(f"{name}: {written}/{size} bytes, host free {free}", flush=True)
                            if free < reserve_bytes:
                                raise RuntimeError("Host disk reserve reached; partial file retained")
                    if status:
                        raise subprocess.CalledProcessError(status, command)
                finally:
                    if transfer.poll() is None:
                        transfer.terminate()
        verify(partial, size, digest)
        os.replace(partial, final)
        print(f"Verified {name}: {digest}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--host-volume", required=True, type=Path)
    parser.add_argument("--reserve-gib", type=int, default=8)
    args = parser.parse_args()
    if args.reserve_gib < 1:
        parser.error("--reserve-gib must be positive")
    download(args.destination, args.host_volume, args.reserve_gib * GIB)
