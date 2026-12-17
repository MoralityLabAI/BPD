"""Write or verify SHA-256 locks for the complete MLT-01 bundle."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "MANIFEST.json"


def file_record(path):
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        paths = [p for p in ROOT.rglob("*") if p.is_file() and p != LOCK
                 and not any(part in ("__pycache__", ".sources", ".venv") for part in p.relative_to(ROOT).parts)]
        body = {"schema": "MLT01/sha256-manifest/v1", "files": {
            str(p.relative_to(ROOT)): file_record(p) for p in sorted(paths)}}
        LOCK.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    body = json.loads(LOCK.read_text())
    for name, expected in body["files"].items():
        path = ROOT / name
        if not path.is_file() or file_record(path) != expected:
            raise RuntimeError(f"Bundle hash or size mismatch: {name}")
    print(json.dumps({"verified_files": len(body["files"]),
                      "manifest_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest()}))


if __name__ == "__main__":
    main()
