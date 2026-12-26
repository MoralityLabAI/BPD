"""Offline replay, optional exact Git and EvalMath rechecks."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--preflight", type=Path)
    args = parser.parse_args()
    for line in (HERE / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError("digest mismatch " + name)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")

    def run(*command):
        subprocess.run([sys.executable, *command], cwd=HERE, env=env, check=True)

    run("audit.py", *(["--repo", str(args.repo.resolve())] if args.repo else []))
    run("-m", "unittest", "-v", "test_research")
    run("probe.py")
    run("qualify.py", *(["--preflight", str(args.preflight.resolve())] if args.preflight else []))
    run("compare.py")
    if not args.repo:
        print("Replayed aggregate inputs only. External BPD pin check skipped.")
    if not args.preflight:
        print("Checked stored planner verdict and pilot inputs. External planner skipped.")
    print("CPU replay passed.")


if __name__ == "__main__":
    main()
