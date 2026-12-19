"""Generate/verify LF-canonical SHA256SUMS.json and GPU bit-exact re-evaluation check for BPD-UNTIED-QTOK8-01."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from gpu_engine import write_json_lf  # noqa: E402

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
        "schema": "BPD-UNTIED-QTOK8-01/SHA256-manifest/v1",
        "algorithm": "sha256",
        "files": {p.relative_to(bundle).as_posix(): digest(p) for p in shareable_files(bundle)},
    }


def verify_manifest(bundle: Path) -> dict:
    manifest = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") != "BPD-UNTIED-QTOK8-01/SHA256-manifest/v1":
        raise ValueError("unsupported manifest schema")
    actual = make_manifest(bundle)["files"]
    if actual != manifest["files"]:
        missing = sorted(set(manifest["files"]) - set(actual))
        extra = sorted(set(actual) - set(manifest["files"]))
        changed = sorted(k for k in set(actual) & set(manifest["files"]) if actual[k] != manifest["files"][k])
        raise ValueError(f"manifest mismatch: missing={missing}, extra={extra}, changed={changed}")
    return {"files_checked": len(actual), "manifest_sha256": digest(bundle / MANIFEST)}


def verify_gpu_replay(bundle: Path) -> dict:
    """Re-run evaluation on saved fresh exact-integer models on GPU and verify bit-exact JSON equality."""
    with tempfile.TemporaryDirectory(prefix="qtok8_gpu_replay_") as tmp:
        tmp_dir = Path(tmp)
        proc = subprocess.run(
            [sys.executable, str(bundle / "run_qtok8_stress.py"), "--out-dir", str(tmp_dir), "--reuse-fresh-models"],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"GPU replay failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}")
        orig_pr = json.loads((bundle / "results" / "per_root_results.json").read_text(encoding="utf-8"))
        rep_pr = json.loads((tmp_dir / "per_root_results.json").read_text(encoding="utf-8"))
        if orig_pr["roots"] != rep_pr["roots"]:
            raise ValueError("GPU replay roots mismatch!")
        orig_an = json.loads((bundle / "results" / "ANALYSIS.json").read_text(encoding="utf-8"))
        rep_an = json.loads((tmp_dir / "ANALYSIS.json").read_text(encoding="utf-8"))
        for key in ("clean_baseline", "module_1_location_and_dose", "module_2_complement_challenge", "module_3_fake_target_veto", "paired_contrasts", "gates"):
            if orig_an[key] != rep_an[key]:
                raise ValueError(f"GPU replay ANALYSIS mismatch on {key}!")
        return {
            "bit_exact_gpu_eval_replay": True,
            "n_fresh_roots_verified": len(orig_pr["roots"]),
            "per_root_sha256": digest(bundle / "results" / "per_root_results.json"),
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
        print(json.dumps(verify_gpu_replay(bundle), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
