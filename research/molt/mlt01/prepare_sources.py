"""Prepare the pinned external MoLT source used by the registered pilot."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

SOURCE = "https://github.com/hustvl/MoLT.git"
REVISION = "16eac5a8af0ebdc72d1b1a3e38ff8fa6ddea5ac5"


def prepare(destination):
    if not destination.exists():
        subprocess.run(["git", "clone", "--no-checkout", "--filter=blob:none", SOURCE, str(destination)], check=True)
        subprocess.run(["git", "-C", str(destination), "checkout", "--detach", REVISION], check=True)
    head = subprocess.check_output(["git", "-C", str(destination), "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise RuntimeError(f"Existing checkout has revision {head}; expected {REVISION}")
    lock = json.loads((Path(__file__).parent / "UPSTREAM_SOURCE.json").read_text())
    for name, expected in lock["sha256"].items():
        actual = hashlib.sha256((destination / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Pinned upstream source mismatch: {name}")
    print(json.dumps({"source": str(destination.resolve()), "commit": head, "hashes_verified": len(lock["sha256"])}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination)
