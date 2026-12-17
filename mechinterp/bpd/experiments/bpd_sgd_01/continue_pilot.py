"""Run the BPD-SGD-01 Windows CPU development pilot with a fresh receipt folder."""

import argparse
import json
import os
import sys
from pathlib import Path

from .windows_worker import run

MODULE = "mechinterp.bpd.experiments.bpd_sgd_01"
FIT_SEEDS = (269101007, 269102007)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "factors", "upstream-source", "upstream-dependencies", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"

    def worker(label, entry, *extra, required=False):
        output = args.out / f"{label}.json"
        try:
            resources = run([
                sys.executable, "-m", f"{MODULE}.{entry}", *map(str, extra),
                "--checkpoint", str(args.checkpoint), "--factors", str(args.factors), "--out", str(output),
            ])
        except (OSError, RuntimeError, ValueError) as error:
            resources = {"exit_code": 125, "enforcement_error": str(error)}
        written = (args.out / f"{label}.resources.json")
        written.write_text(json.dumps(resources, indent=2) + "\n")
        print(label, resources["exit_code"], resources.get("elapsed_seconds"), flush=True)
        if resources["exit_code"] == 0 and output.is_file():
            return json.loads(output.read_text())
        if required:
            raise RuntimeError(f"required native gate failed: {label}")
        return None

    worker("parity", "native", "parity", required=True)
    worker("upstream-parity", "upstream_parity", "--source", args.upstream_source,
           "--dependencies", args.upstream_dependencies, required=True)
    from .calibrate import calibrate

    for seed in FIT_SEEDS:
        fit = worker(f"fit-{seed}-r4-000", "native", "fit", "--seed", seed, required=True)
        hvps = [
            worker(f"hvp-{seed}-r4-{i:03}", "native", "hvp", "--seed", seed, "--index", i, required=True)
            for i in range(3)
        ]
        worker(f"hvp-{seed}-r8-000", "native", "hvp", "--seed", seed, "--rank", 8)
        (args.out / f"calibration-{seed}.json").write_text(
            json.dumps(calibrate(fit, hvps), indent=2, allow_nan=False) + "\n",
        )
    for seed in FIT_SEEDS:
        fit_path = args.out / f"calibration-{seed}.json"
        for index in range(3):
            for arm in ("shared", "resampled"):
                worker(f"jvp-{seed}-r4-{index:03}-{arm}", "native", "jvp",
                       "--fit", fit_path, "--seed", seed, "--index", index, "--noise-arm", arm)
        for first in range(0, 8, 2):
            worker(f"restart-{seed}-{first:03}", "restart", "--fit", fit_path, "--index", first)
        for index in range(12):
            worker(f"repair-{seed}-r4-{index:03}-single", "native", "repair",
                   "--fit", fit_path, "--seed", seed, "--index", index)
        for cohort, size in (("fit", 8), ("development", 12)):
            for index in range(0, size, 3):
                worker(f"uncertainty-{seed}-{cohort}-{index:03}", "uncertainty", "--fit", fit_path,
                       "--cohort", cohort, "--index", index, "--count", min(3, size - index))


if __name__ == "__main__":
    main()
