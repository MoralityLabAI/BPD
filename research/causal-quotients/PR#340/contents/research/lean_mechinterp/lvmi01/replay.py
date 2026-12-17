"""Verify a complete LVMI01 bundle and rebuild every certificate from source."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time

from certify import certify_model
from model import evaluate_exact, write_json

HERE = Path(__file__).resolve().parent
MANIFEST = "SHA256SUMS.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shareable_files(bundle: Path) -> list[Path]:
    return sorted(p for p in bundle.rglob("*") if p.is_file()
                  and not any(part in {"__pycache__", ".lake"} for part in p.relative_to(bundle).parts)
                  and p.suffix not in {".pyc", ".olean", ".ilean"}
                  and p.name != MANIFEST)


def make_manifest(bundle: Path) -> dict:
    return {"schema": "LVMI01/SHA256-manifest/v1", "algorithm": "sha256",
            "files": {str(p.relative_to(bundle)): digest(p) for p in shareable_files(bundle)}}


def verify_manifest(bundle: Path) -> dict:
    manifest = json.loads((bundle / MANIFEST).read_text())
    if manifest.get("schema") != "LVMI01/SHA256-manifest/v1":
        raise ValueError("unsupported manifest")
    actual = make_manifest(bundle)["files"]
    if actual != manifest["files"]:
        missing = sorted(set(manifest["files"]) - set(actual))
        extra = sorted(set(actual) - set(manifest["files"]))
        changed = sorted(k for k in set(actual) & set(manifest["files"]) if actual[k] != manifest["files"][k])
        raise ValueError(f"manifest mismatch: missing={missing}, extra={extra}, changed={changed}")
    return {"files_checked": len(actual), "manifest_sha256": digest(bundle / MANIFEST)}


def check_certificate_files(model_path: Path, cert_dir: Path) -> dict:
    receipt = json.loads((cert_dir / "certificate.json").read_text())
    for key, path in (("model_sha256", model_path), ("source_sha256", cert_dir / "Certificate.lean"),
                      ("log_sha256", cert_dir / "lean.log")):
        if receipt.get(key) != digest(path):
            raise ValueError(f"{key} mismatch at {cert_dir}")
    if receipt.get("semantics_sha256") != digest(HERE / "formal" / "Factory.lean"):
        raise ValueError("semantics hash mismatch")
    if receipt.get("kernel_checked") is not True or receipt.get("status") not in {
        "EXACT_FINITE_DOMAIN", "CERTIFIED_COUNTEREXAMPLES"
    }:
        raise ValueError("archived certificate is not a checked outcome")
    model = json.loads(model_path.read_text())
    exact = evaluate_exact(model)
    for key in ("task_wrong_indices", "interchange_wrong_indices"):
        if exact[key] != receipt[key]:
            raise ValueError(f"wrong-set mismatch: {key}")
    return receipt


def replay(bundle: Path, lean: str, timeout: int, jobs: int = 2) -> dict:
    if jobs < 1:
        raise ValueError("jobs must be positive")
    manifest = verify_manifest(bundle)
    rows = []
    start = time.monotonic()
    certificates = sorted((bundle / "results").rglob("certificate.json"))
    if not certificates:
        raise ValueError("no model certificates in bundle results")
    with tempfile.TemporaryDirectory(prefix="lvmi01-replay-") as scratch:
        def rebuild(item):
            index, receipt_path = item
            cert_dir = receipt_path.parent
            model_path = cert_dir.parent / "model.json"
            archived = check_certificate_files(model_path, cert_dir)
            fresh = certify_model(model_path, Path(scratch) / f"certificate_{index}", lean, timeout)
            for key in ("status", "accepted", "kernel_checked", "model_sha256", "source_sha256",
                        "semantics_sha256", "required_theorems", "task_wrong_indices",
                        "interchange_wrong_indices", "clean_logits", "interchange_logits"):
                if fresh.get(key) != archived.get(key):
                    raise ValueError(f"fresh certificate mismatch at {receipt_path}: {key}")
            if fresh.get("kernel_checked") is not True:
                raise ValueError(f"fresh proof failed at {receipt_path}")
            row = {"certificate": str(receipt_path.relative_to(bundle)),
                   "status": fresh["status"], "source_sha256": fresh["source_sha256"],
                   "elapsed_seconds": fresh["elapsed_seconds"]}
            print(json.dumps(row), flush=True)
            return row
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(rebuild, enumerate(certificates)))
    return {"schema": "LVMI01/replay/v1", **manifest, "certificates_rebuilt": len(rows),
            "all_passed": True, "elapsed_seconds": time.monotonic() - start,
            "rows": rows, "scope": "Every archived model and checkpoint certificate rebuilt from source; training was not rerun."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--write-manifest", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    if args.write_manifest:
        write_json(bundle / MANIFEST, make_manifest(bundle))
        print(json.dumps(verify_manifest(bundle)))
        return 0
    result = replay(bundle, args.lean, args.timeout, args.jobs)
    if args.out:
        write_json(args.out, result)
    else:
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
