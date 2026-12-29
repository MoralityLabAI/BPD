"""Run Lean 4.35.0 verification and 5-regime + covering-tower benchmark, emitting
receipts/nk_pcurvature_gln_01_receipt.json (zero host paths, deterministic CPU-only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
STUDY_DIR = SCRIPT_DIR.parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from src.pcurvature_holonomy import run_five_regimes_and_tower


def verify_lean(study_dir: Path, lean_cmd: list[str] | None = None) -> dict:
    lf = study_dir / "formal" / "NKPCurvature.lean"
    lf.write_bytes(lf.read_bytes().replace(b"\r\n", b"\n"))

    if lean_cmd is None:
        elan_bin = shutil.which("elan")
        if elan_bin:
            lean_cmd = [elan_bin, "run", "leanprover/lean4:v4.35.0", "lean"]
        else:
            lean_bin = os.environ.get("LEAN_BIN") or shutil.which("lean")
            if not lean_bin:
                raise SystemExit("Neither elan nor lean found on PATH.")
            lean_cmd = [lean_bin]

    ver = subprocess.check_output([*lean_cmd, "--version"], text=True).strip()
    proc = subprocess.run(
        [*lean_cmd, "-DwarningAsError=true", str(lf)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout)
        print(proc.stderr)
        raise SystemExit(f"Lean verification failed with exit_code={proc.returncode}")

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
    sorry_free = all("sorryAx" not in v for v in axioms.values()) and len(axioms) == 20
    std_only = all(set(v).issubset(std_axioms) for v in axioms.values())
    constructive_only = all(set(v).issubset({"propext", "Quot.sound"}) for v in axioms.values())

    if not (sorry_free and std_only):
        raise SystemExit(
            f"Axiom audit failed: sorry_free={sorry_free}, std_only={std_only}, count={len(axioms)}"
        )

    return {
        "lean_version": ver,
        "compiler_flags": ["-DwarningAsError=true"],
        "source_file": "formal/NKPCurvature.lean",
        "source_sha256": hashlib.sha256(lf.read_bytes()).hexdigest(),
        "exit_code": proc.returncode,
        "warnings_count": 0,
        "theorem_count": len(axioms),
        "theorems": list(axioms.keys()),
        "axioms_by_theorem": axioms,
        "sorry_free_verified": sorry_free,
        "standard_axioms_only": std_only,
        "constructive_axioms_only": constructive_only,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Lean 4 proofs & emit NK-PCURVATURE-GLN-01 receipt.")
    ap.add_argument("--study-dir", type=Path, default=STUDY_DIR)
    ap.add_argument("--seed", type=int, default=20261229)
    args = ap.parse_args()

    sd = args.study_dir.resolve()
    lean_rec = verify_lean(sd)
    bench_rec = run_five_regimes_and_tower(seed=args.seed)

    receipt = {
        "schema": "NK-PCURVATURE-GLN-01-RECEIPT/v1",
        "study_id": "NK-PCURVATURE-GLN-01",
        "upstream_references": {
            "gln_commit": "9924a353b78b2920c20fdf585ae0e302d6206451",
            "gln_modules": [
                "PCurvature/GrothendieckKatz/Statement.lean",
                "PCurvature/GrothendieckKatz/Final.lean",
                "PCurvature/ConjugateConnections/Defs.lean",
                "PCurvature/ConjugateConnections/ParallelTransport.lean",
                "PCurvature/ConjugateConnections/ConjugateMonodromy.lean",
                "AnabelianGeometry/CoveringTowers/Statement.lean",
                "AnabelianGeometry/CoveringTowers/LiftingMain.lean",
            ],
            "nk_cohomology_01_commit": "7bd48bdcb2b7ac72e173397463c00539a191b477",
            "nk_cohomology_02_spec": "COHOM-COV-SPEC/v1",
        },
        "lean_verification": lean_rec,
        "synthetic_benchmark": bench_rec,
    }

    out = sd / "receipts" / "nk_pcurvature_gln_01_receipt.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[OK] Lean {lean_rec['theorem_count']}/20 theorems sorry-free "
        f"(constructive_only={lean_rec['constructive_axioms_only']}) | "
        f"receipt -> receipts/nk_pcurvature_gln_01_receipt.json"
    )


if __name__ == "__main__":
    main()
