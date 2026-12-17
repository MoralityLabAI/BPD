"""Execute the fixed development roster, or replay its saved checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    logdir = args.output / ("replay_logs" if args.replay else "training_logs")
    logdir.mkdir(exist_ok=True)
    registration = json.loads((HERE / "REGISTRATION.json").read_text())

    def job(arm, seed):
        name = f"{arm}_seed{seed}"
        command = [sys.executable, str(HERE / "experiment.py")]
        if args.replay:
            command += ["replay", "--run", str(args.output / name)]
        else:
            command += ["run", "--arm", arm, "--seed", str(seed), "--output", str(args.output)]
        start = time.perf_counter()
        with (logdir / f"{name}.log").open("w") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        receipt = {"name": name, "command": command, "exit_code": process.returncode,
                   "wall_seconds": time.perf_counter() - start}
        print(json.dumps(receipt), flush=True)
        return receipt

    receipts = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(job, arm, seed) for seed in registration["training"]["seeds"]
                for arm in registration["architectures"]]
        for pending in as_completed(jobs):
            receipts.append(pending.result())
    path = args.output / ("REPLAY_JOBS.json" if args.replay else "TRAINING_JOBS.json")
    path.write_text(json.dumps(sorted(receipts, key=lambda x: x["name"]), indent=2) + "\n")
    return int(any(x["exit_code"] != 0 for x in receipts))


if __name__ == "__main__":
    raise SystemExit(main())
