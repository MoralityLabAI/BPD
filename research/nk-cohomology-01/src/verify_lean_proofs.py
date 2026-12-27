"""Compile and verify Lean 4.35.0 proofs for NK-COHOMOLOGY-01 and emit receipts/lean_verification.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile SemanticCohomology.lean and write lean_verification.json.")
    ap.add_argument("--study-dir", type=Path, required=True)
    ap.add_argument("--lean-bin", type=str, default=None)
    args = ap.parse_args()

    sd = args.study_dir.resolve()
    lf = sd / "lean" / "NkCohomology01" / "SemanticCohomology.lean"
    lf.write_bytes(lf.read_bytes().replace(b"\r\n", b"\n"))

    lean_bin = args.lean_bin or os.environ.get("LEAN_BIN") or shutil.which("lean")
    if not lean_bin:
        raise SystemExit("Lean binary not found; pass --lean-bin or set LEAN_BIN.")

    ver = subprocess.check_output([lean_bin, "--version"], text=True).strip()
    proc = subprocess.run([lean_bin, "-DwarningAsError=true", str(lf)], capture_output=True, text=True)
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise SystemExit(f"Lean compilation failed with exit_code={proc.returncode}")

    axioms: dict[str, list[str]] = {}
    for line in proc.stdout.splitlines():
        s = line.strip()
        m1 = re.match(r"^'([^']+)' does not depend on any axioms$", s)
        m2 = re.match(r"^'([^']+)' depends on axioms: \[([^\]]*)\]$", s)
        if m1:
            axioms[m1.group(1)] = []
        elif m2:
            axioms[m2.group(1)] = [a.strip() for a in m2.group(2).split(",") if a.strip()]

    std_axioms = {"propext", "Quot.sound", "Classical.choice"}
    sorry_free = all("sorryAx" not in v for v in axioms.values()) and len(axioms) == 18
    std_only = all(set(v).issubset(std_axioms) for v in axioms.values())
    if not (sorry_free and std_only):
        raise SystemExit(f"Axiom audit failed: sorry_free={sorry_free}, std_only={std_only}, count={len(axioms)}")

    rec = {
        "schema": "NK-COHOMOLOGY-01-LEAN-VERIFICATION/v1",
        "lean_version": ver,
        "compiler_flags": ["-DwarningAsError=true"],
        "source_file": "lean/NkCohomology01/SemanticCohomology.lean",
        "source_sha256": hashlib.sha256(lf.read_bytes()).hexdigest(),
        "exit_code": proc.returncode,
        "warnings_count": 0,
        "stderr": [l for l in proc.stderr.splitlines() if l.strip()],
        "stdout": [l for l in proc.stdout.splitlines() if l.strip()],
        "theorem_count": len(axioms),
        "theorems": list(axioms.keys()),
        "axioms_by_theorem": axioms,
        "sorry_free_verified": sorry_free,
        "standard_axioms_only": std_only,
    }
    out = sd / "receipts" / "lean_verification.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[LEAN OK] {rec['theorem_count']}/18 theorems sorry-free, 0 warnings | sha256={rec['source_sha256']}")


if __name__ == "__main__":
    main()
