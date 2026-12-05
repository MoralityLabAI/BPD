"""Run source checks and a temporary-bank audit, without native model calls."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    commands = [[sys.executable, "-m", "unittest", "discover", "-s", folder, "-v"]
                for folder in ("tests", "gym/tests")]
    records = []
    for command in commands:
        run = subprocess.run(command, cwd=root, env=env, text=True, capture_output=True)
        output = run.stdout + run.stderr
        print(output, end="")
        match = re.search(r"Ran (\d+) tests?", output)
        records.append({"command": command, "exit_code": run.returncode,
                        "tests": int(match[1]) if match else None,
                        "output_sha256": hashlib.sha256(output.encode()).hexdigest()})
        if run.returncode:
            raise SystemExit(run.returncode)
    from gym.build import build
    from gym.audit import audit
    with tempfile.TemporaryDirectory() as tmp:
        bank = Path(tmp) / "bank"
        build(bank)
        bank_audit = audit(bank)
    files = sorted([*root.glob("gym/*.py"), *root.glob("gym/tests/*.py"), *root.glob("tests/*.py"), root/"validate.py"])
    report = {"schema": "swl01/local-validation/v1", "evidence_class": "source_and_declared_synthetic_fixtures",
              "passed": all(r["exit_code"] == 0 for r in records) and bank_audit["passed"],
              "test_count": sum(r["tests"] or 0 for r in records), "commands": records,
              "bank": {k: bank_audit[k] for k in ("n_roots", "n_cases", "distinct_prompt_hashes", "cross_split_prompt_collisions", "manifest_file_hashes_match")},
              "source_sha256": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              "python": sys.version, "native_neural_runs": 0, "scientific_winner": None,
              "physical_causal_preflight": "PENDING_NATIVE_DEVELOPMENT_EFFECTS"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "test_count", "bank", "native_neural_runs")}))


if __name__ == "__main__":
    main()
