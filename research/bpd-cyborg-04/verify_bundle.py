"""Generate/verify LF-canonical SHA256SUMS.json and bit-exact CPU replay audit for BPD-CYBORG-04."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
CYBORG03_DIR = HERE.parent / "bpd-cyborg-03"
for p in (str(CYBORG03_DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from interface_24d import write_json_lf  # noqa: E402

MANIFEST = "SHA256SUMS.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shareable_files(bundle: Path) -> list[Path]:
    return sorted(
        (
            p for p in bundle.rglob("*")
            if p.is_file()
            and "__pycache__" not in p.relative_to(bundle).parts
            and p.suffix != ".pyc"
            and p.name != MANIFEST
        ),
        key=lambda p: p.relative_to(bundle).as_posix(),
    )


def make_manifest(bundle: Path) -> dict:
    return {
        "schema": "BPD-CYBORG-04/SHA256-manifest/v1",
        "algorithm": "sha256",
        "files": {p.relative_to(bundle).as_posix(): digest(p) for p in shareable_files(bundle)},
    }


def verify_manifest(bundle: Path) -> dict:
    manifest = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") != "BPD-CYBORG-04/SHA256-manifest/v1":
        raise ValueError("unsupported manifest schema")
    actual = make_manifest(bundle)["files"]
    if actual != manifest["files"]:
        missing = sorted(set(manifest["files"]) - set(actual))
        extra = sorted(set(actual) - set(manifest["files"]))
        changed = sorted(k for k in set(actual) & set(manifest["files"]) if actual[k] != manifest["files"][k])
        raise ValueError(f"manifest mismatch: missing={missing}, extra={extra}, changed={changed}")
    return {"files_checked": len(actual), "manifest_sha256": digest(bundle / MANIFEST)}


def verify_replay(bundle: Path) -> dict:
    """Re-run exact integer CPU evaluation on all 256 confirmation models + 12 exposed models and verify exact match."""
    with tempfile.TemporaryDirectory(prefix="cyborg04_replay_") as tmp:
        tmp_dir = Path(tmp)
        proc = subprocess.run(
            [
                sys.executable,
                str(bundle / "run_cyborg04.py"),
                "--out-dir", str(tmp_dir),
                "--models-dir", str(bundle / "results" / "fresh_tied_models"),
                "--reuse-fresh-models",
                "--skip-benchmark",
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Replay failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        orig_an = json.loads((bundle / "results" / "ANALYSIS.json").read_text(encoding="utf-8"))
        rep_an = json.loads((tmp_dir / "ANALYSIS.json").read_text(encoding="utf-8"))
        for k in ("confirmation_tied_cohort", "v3_below_90_accounting", "exposed_cyborg01_diagnostic_summary"):
            if orig_an[k] != rep_an[k]:
                raise ValueError(f"Replay mismatch on {k}")
        return {
            "bit_exact_eval_replay": True,
            "n_confirmation_roots_verified": orig_an["confirmation_tied_cohort"]["n_roots"],
            "n_exposed_roots_verified": orig_an["exposed_cyborg01_diagnostic_summary"]["n_roots"],
            "fresh_evaluation_sha256": digest(bundle / "results" / "fresh_evaluation.json"),
            "analysis_sha256": digest(bundle / "results" / "ANALYSIS.json"),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--verify-manifest", action="store_true")
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    if args.write_manifest:
        write_json_lf(bundle / MANIFEST, make_manifest(bundle))
        print(json.dumps(verify_manifest(bundle), indent=2))
        return 0
    if args.verify_manifest:
        print(json.dumps(verify_manifest(bundle), indent=2))
    if args.replay:
        print(json.dumps(verify_replay(bundle), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
