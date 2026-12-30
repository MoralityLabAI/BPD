"""Programmatic git object verifier for CROSS_REFERENCE.md citations in RAM-CYBORG-BLC-01.

Verifies that every commit SHA and pinned artifact path cited across the RAM-BPD, LVMI-02,
BPD-CYBORG, and BLC lineages exists in the repository object database, and records exact
git blob SHA-1 and content SHA-256 hashes into results/cross_reference_audit.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

PINNED_REFERENCES: list[dict[str, str]] = [
    {"track": "RAM-BPD", "id": "RAM-BPD-01", "commit": "df527780e41a1541478213f481de64ec606f99a8", "path": "mechinterp/bpd/experiments/ram_bpd_01/RESULTS.md"},
    {"track": "RAM-BPD", "id": "RAM-BPD-01-PROTOCOL", "commit": "df527780e41a1541478213f481de64ec606f99a8", "path": "mechinterp/bpd/experiments/ram_bpd_01/PROTOCOL.md"},
    {"track": "RAM-BPD", "id": "RAM-BPD-02", "commit": "c08bff18821c53fe358ec74976ae8d0a97935c4e", "path": "mechinterp/bpd/experiments/ram_bpd_02/RESULTS.md"},
    {"track": "RAM-BPD", "id": "RAM-BPD-03", "commit": "d206bbdd850e3e79164d6053c1ff720dff694a0a", "path": "mechinterp/bpd/experiments/ram_bpd_03/RESULTS.md"},
    {"track": "RAM-BPD", "id": "RAM-BPD-04-PROTOCOL", "commit": "34f4c35242bfd090225f167cc4ae07d394954655", "path": "mechinterp/bpd/experiments/ram_bpd_04/PROTOCOL.md"},
    {"track": "RAM-BPD", "id": "RAM-BPD-04-PREFLIGHT", "commit": "34f4c35242bfd090225f167cc4ae07d394954655", "path": "mechinterp/bpd/experiments/ram_bpd_04/preflight.json"},
    {"track": "LVMI-02", "id": "LVMI-02", "commit": "2aeb7e100130a404a17641c2dfd9247430383314", "path": "research/lean_mechinterp/lvmi02/RESULTS.md"},
    {"track": "BPD-CYBORG", "id": "BPD-CYBORG-01", "commit": "d02a4a3d86b925e88168e59e073092e4202b703d", "path": "research/bpd-cyborg-01/RESULTS.md"},
    {"track": "BPD-CYBORG", "id": "BPD-CYBORG-02", "commit": "95f0a13f99472a93e67cb017aed77359bc36e8f6", "path": "research/bpd-cyborg-02/RESULTS.md"},
    {"track": "BPD-CYBORG", "id": "BPD-CYBORG-03", "commit": "027cdb3c6185498ea0b33b4b11b318d3e3804eec", "path": "research/bpd-cyborg-03/RESULTS.md"},
    {"track": "BPD-CYBORG", "id": "BPD-CYBORG-03-IFACE", "commit": "027cdb3c6185498ea0b33b4b11b318d3e3804eec", "path": "research/bpd-cyborg-03/interface_24d.py"},
    {"track": "BPD-CYBORG", "id": "BPD-CYBORG-04", "commit": "04ec618e15ba1bd34c34b2163f38f6f48110ba43", "path": "research/bpd-cyborg-04/RESULTS.md"},
    {"track": "BPD-CYBORG", "id": "BPD-CYBORG-SCALE-01", "commit": "4c65caea40faffeec5a7a97c7c7275066df6ca82", "path": "research/bpd-cyborg-scale-01/RESULTS.md"},
    {"track": "BPD-CYBORG", "id": "BPD-CYBORG-SCALE-CONF-01", "commit": "1609386fdd5fa607957306858a5eb8247603437b", "path": "research/bpd-cyborg-scale-conf-01/README.md"},
    {"track": "BLC", "id": "BLC-09B", "commit": "98e656de9843de69f86122eb4e273b31aeb1fefd", "path": "mechinterp/bpd/experiments/blc09/HOSTED_RESULTS.md"},
    {"track": "BLC", "id": "BLC-14", "commit": "28c3622bd5fbab79b78f80a9215fdf10e9624dba", "path": "mechinterp/bpd/experiments/blc14/VERDICT.md"},
    {"track": "BLC", "id": "BLC-15", "commit": "31e5f577ef8c9a106d24741989dbd93d6536c25f", "path": "mechinterp/bpd/experiments/blc15/VERDICT.md"},
    {"track": "BLC", "id": "BLC-16", "commit": "1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed", "path": "mechinterp/bpd/experiments/blc16/VERDICT.md"},
    {"track": "BLC", "id": "BLC-17", "commit": "4b929d250dcdbd9ca49999e07db029d6d41862b1", "path": "mechinterp/bpd/experiments/blc17/VERDICT.md"},
    {"track": "BLC", "id": "BLC-23", "commit": "3fea310d01490f039dc803e709331f0e533ef703", "path": "mechinterp/bpd/experiments/blc23/VERDICT.md"},
    {"track": "BLC", "id": "BLC-24", "commit": "b7d6575c9ca51e274801e99a639528968342cb45", "path": "mechinterp/bpd/experiments/blc24/VERDICT.md"},
    {"track": "BLC-BAE", "id": "CENTIPEDE-BLC-BAE-01", "commit": "222f55b72261d89ce5fb8f55a0dedee702a22c67", "path": "mechinterp/bpd/experiments/centipede_blc_bae_01/VERDICT.md"},
]


def _git_bytes(args: list[str]) -> tuple[int, bytes, bytes]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
    )
    return proc.returncode, proc.stdout, proc.stderr


def verify_all(*, allow_missing_sibling_refs: bool = False) -> dict[str, Any]:
    crossref_md = (HERE / "CROSS_REFERENCE.md").read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = []
    missing_commits: list[str] = []
    missing_blobs: list[str] = []
    uncited_in_md: list[str] = []

    for ref in PINNED_REFERENCES:
        commit = ref["commit"]
        path = ref["path"]
        cited = (commit in crossref_md) or (commit[:8] in crossref_md)
        if not cited:
            uncited_in_md.append(f"{ref['id']}@{commit[:8]}")

        rc_c, out_c, _ = _git_bytes(["cat-file", "-t", commit])
        commit_present = rc_c == 0 and out_c.strip() == b"commit"
        entry: dict[str, Any] = {
            "track": ref["track"],
            "id": ref["id"],
            "commit": commit,
            "path": path,
            "cited_in_cross_reference_md": cited,
            "commit_present_in_local_odb": commit_present,
        }
        if not commit_present:
            missing_commits.append(f"{ref['id']}@{commit}")
            entry["blob_verified"] = False
            entries.append(entry)
            continue

        rc_b, out_b, _ = _git_bytes(["rev-parse", f"{commit}:{path}"])
        if rc_b != 0:
            missing_blobs.append(f"{commit}:{path}")
            entry["blob_verified"] = False
            entries.append(entry)
            continue

        blob_sha1 = out_b.decode("utf-8").strip()
        rc_s, raw_bytes, _ = _git_bytes(["cat-file", "blob", blob_sha1])
        if rc_s != 0:
            missing_blobs.append(f"{commit}:{path}")
            entry["blob_verified"] = False
            entries.append(entry)
            continue

        entry["blob_verified"] = True
        entry["git_blob_sha1"] = blob_sha1
        entry["byte_length"] = len(raw_bytes)
        entry["content_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
        entries.append(entry)

    n_total = len(entries)
    n_verified = sum(1 for e in entries if e["blob_verified"])
    all_cited = len(uncited_in_md) == 0
    strict_ok = (n_verified == n_total) and all_cited
    if not allow_missing_sibling_refs and not strict_ok:
        raise RuntimeError(
            f"Cross-reference verification failed: verified={n_verified}/{n_total}, "
            f"missing_commits={missing_commits}, missing_blobs={missing_blobs}, uncited={uncited_in_md}"
        )
    return {
        "schema": "RAM-CYBORG-BLC-01/cross-reference-audit/v1",
        "total_references": n_total,
        "verified_in_odb": n_verified,
        "all_cited_in_markdown": all_cited,
        "missing_commits": missing_commits,
        "missing_blobs": missing_blobs,
        "uncited_in_markdown": uncited_in_md,
        "references": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results" / "cross_reference_audit.json")
    parser.add_argument("--allow-missing-sibling-refs", action="store_true")
    args = parser.parse_args()
    audit = verify_all(allow_missing_sibling_refs=args.allow_missing_sibling_refs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(audit, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    args.out.write_bytes(payload)
    print(json.dumps({k: audit[k] for k in ("schema", "total_references", "verified_in_odb", "all_cited_in_markdown")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
