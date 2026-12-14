"""Stage four verified NVIDIA CUDA 12.9.1 archives in the D: runtime cache."""

import argparse
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import zipfile


BASE = "https://developer.download.nvidia.com/compute/cuda/redist/"
PACKAGES = {
    "cuda_nvcc": ("12.9.86", "227b109663b5e57d2718bcabb24a4ba0d9d4e52d958e327dc476f7c28691be85"),
    "cuda_cudart": ("12.9.79", "179e9c43b0735ffe67207b3da556eb5a0c50f3047961882b7657d3b822d34ef8"),
    "cuda_cccl": ("12.9.27", "17aaa7c6b8f94a417d8f3261780b7e34b9cbdfab7513bce86768623b06aa28b5"),
    "libcublas": ("12.9.1.4", "d534d98b0b453a98914dbf3adf47d7e84b55037abf02f87466439e1dcef581ed"),
}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("runtime_directory", type=Path)
root = parser.parse_args().runtime_directory.resolve()
root.mkdir(parents=True, exist_ok=True)

for package, (version, digest) in PACKAGES.items():
    stage = root / "cuda-12.9"
    marker = stage / f".{package}-{version}.verified"
    if marker.exists():
        continue
    name = f"{package}-windows-x86_64-{version}-archive.zip"
    archive_path = root / name
    print(f"Staging {package} {version}", flush=True)
    subprocess.run(
        ["curl.exe", "--fail", "--location", "--silent", "--show-error",
         "--continue-at", "-", "--output", str(archive_path),
         f"{BASE}{package}/windows-x86_64/{name}"],
        check=True,
    )
    with archive_path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
    with zipfile.ZipFile(archive_path) as archive:
        for entry in archive.infolist():
            relative = PurePosixPath(entry.filename).parts[1:]
            if not relative or entry.is_dir():
                continue
            target = stage.joinpath(*relative)
            if relative[0].lower().startswith("license"):
                target = stage / "licenses" / f"{package}-{relative[-1]}"
            if not target.resolve().is_relative_to(stage.resolve()):
                raise ValueError(f"Invalid path in {name}: {entry.filename}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(entry) as source, target.open("wb") as destination:
                shutil.copyfileobj(source, destination)
    marker.write_text(digest + "\n", encoding="ascii")
    archive_path.unlink()

subprocess.run([str(root / "cuda-12.9" / "bin" / "nvcc.exe"), "--version"], check=True)
