"""Verify the complete LVMI02 SHA-256 manifest and rebuild every Lean certificate from source.

Cross-platform POSIX-normalized manifest hashing (works identically on Linux and Windows).
Pure Python standard library; does not require PyTorch.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time

from certify import certify_model, exact_canonical_tables
from model import write_json

HERE = Path(__file__).resolve().parent
MANIFEST = "SHA256SUMS.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shareable_files(bundle: Path) -> list[Path]:
    return sorted(
        (
            p for p in bundle.rglob("*")
            if p.is_file()
            and not any(part in {"__pycache__", ".lake"} for part in p.relative_to(bundle).parts)
            and p.suffix not in {".pyc", ".olean", ".ilean"}
            and p.name != MANIFEST
        ),
        key=lambda p: p.relative_to(bundle).as_posix(),
    )


def make_manifest(bundle: Path) -> dict:
    return {
        "schema": "LVMI02/SHA256-manifest/v1",
        "algorithm": "sha256",
        "files": {p.relative_to(bundle).as_posix(): digest(p) for p in shareable_files(bundle)},
    }


def verify_manifest(bundle: Path) -> dict:
    manifest = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("schema") != "LVMI02/SHA256-manifest/v1":
        raise ValueError("unsupported LVMI02 manifest schema")
    actual = make_manifest(bundle)["files"]
    if actual != manifest["files"]:
        missing = sorted(set(manifest["files"]) - set(actual))
        extra = sorted(set(actual) - set(manifest["files"]))
        changed = sorted(k for k in set(actual) & set(manifest["files"]) if actual[k] != manifest["files"][k])
        raise ValueError(f"manifest mismatch: missing={missing}, extra={extra}, changed={changed}")
    return {"files_checked": len(actual), "manifest_sha256": digest(bundle / MANIFEST)}


def check_certificate_files(model_path: Path, transport_path: Path, cert_dir: Path) -> dict:
    receipt = json.loads((cert_dir / "certificate.json").read_text(encoding="utf-8"))
    for key, path in (
        ("model_sha256", model_path),
        ("transport_spec_sha256", transport_path),
        ("source_sha256", cert_dir / "Certificate.lean"),
        ("log_sha256", cert_dir / "lean.log"),
    ):
        if receipt.get(key) != digest(path):
            raise ValueError(f"{key} mismatch at {cert_dir}")
    if receipt.get("semantics_sha256") != digest(HERE / "formal" / "CrossVisit.lean"):
        raise ValueError(f"semantics hash mismatch at {cert_dir}")
    if receipt.get("kernel_checked") is not True or receipt.get("status") != "EXACT_FINITE_REPLAY_CERTIFIED":
        raise ValueError(f"archived certificate not kernel-checked: {cert_dir}")
    model = json.loads(model_path.read_text(encoding="utf-8"))
    transport_spec = json.loads(transport_path.read_text(encoding="utf-8"))
    tables = exact_canonical_tables(model, transport_spec, include_2visit=bool(receipt.get("include_2visit")))
    for key in (
        "clean_wrong_indices", "v1_pos_wrong_indices", "raw_wrong_indices",
        "trans_wrong_indices", "sham_wrong_indices", "bundle_v2_wrong_indices", "bundle_v1_wrong_indices",
    ):
        if tables[key] != receipt[key]:
            raise ValueError(f"wrong-set mismatch {key} at {cert_dir}")
    return receipt


def replay(bundle: Path, lean: str, timeout: int = 600, jobs: int = 4, lean_threads: int | None = 1) -> dict:
    if jobs < 1:
        raise ValueError("jobs must be positive")
    manifest = verify_manifest(bundle)
    certificates = sorted((bundle / "results").rglob("certificate.json"), key=lambda p: p.as_posix())
    if not certificates:
        raise ValueError("no LVMI02 certificates found in bundle results")
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="lvmi02-replay-") as scratch:
        def rebuild(item):
            idx, receipt_path = item
            cert_dir = receipt_path.parent
            model_path = cert_dir.parent / "model.json"
            transport_path = cert_dir / "transport.snapshot.json"
            archived = check_certificate_files(model_path, transport_path, cert_dir)
            fresh = certify_model(
                model_path,
                transport_path,
                Path(scratch) / f"cert_{idx}",
                lean,
                timeout=timeout,
                include_2visit=bool(archived.get("include_2visit")),
                lean_threads=lean_threads,
            )
            compare_keys = (
                "status", "kernel_checked", "model_sha256", "transport_spec_sha256",
                "source_sha256", "semantics_sha256", "required_theorems",
                "clean_wrong_indices", "v1_pos_wrong_indices", "raw_wrong_indices",
                "trans_wrong_indices", "sham_wrong_indices", "bundle_v2_wrong_indices",
                "bundle_v1_wrong_indices", "clean_logits", "raw_logits", "trans_logits",
                "sham_logits", "bundle_v2_logits", "bundle_v1_logits", "v1_pos_logits",
            )
            for key in compare_keys:
                if fresh.get(key) != archived.get(key):
                    raise ValueError(f"fresh certificate mismatch at {receipt_path}: {key}")
            if fresh.get("kernel_checked") is not True:
                raise ValueError(f"fresh proof failed at {receipt_path}")
            row = {
                "certificate": receipt_path.relative_to(bundle).as_posix(),
                "status": fresh["status"],
                "source_sha256": fresh["source_sha256"],
                "elapsed_seconds": round(fresh["elapsed_seconds"], 3),
            }
            print(json.dumps(row), flush=True)
            return row

        with ThreadPoolExecutor(max_workers=jobs) as pool:
            rows = list(pool.map(rebuild, enumerate(certificates)))

    return {
        "schema": "LVMI02/replay/v1",
        **manifest,
        "certificates_rebuilt": len(rows),
        "all_passed": True,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "rows": rows,
        "scope": "Every archived LVMI02 integer model and transport certificate rebuilt from source with Lean 4.19.0; training was not rerun.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=HERE)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--jobs", type=int, default=4)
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
