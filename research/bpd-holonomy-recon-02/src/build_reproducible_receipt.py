#!/usr/bin/env python3
"""Assemble canonical reproducible_receipt.json, scrub local paths, verify seals, and write SHA256SUMS.txt."""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_DIR = HERE.parent
RECEIPTS_DIR = REPO_DIR / "receipts"
BPD_ROOT = REPO_DIR.parents[1]
ASTRA_REPO = Path(os.environ.get("BPD_ASTRA_REPO_DIR", "cache/kdv-holonomy-01"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _scrub_obj(obj: Any) -> Any:
    """Recursively ensure no host absolute paths leak and sanitize zero-variance constant-target R^2."""
    if isinstance(obj, dict):
        out = {k: _scrub_obj(v) for k, v in obj.items()}
        if "tss" in out and isinstance(out["tss"], (int, float)) and out["tss"] < 1e-12:
            out["degenerate_constant_zero_target"] = True
            for rk in ("baseline_r2", "augmented_r2", "marginal_explained_sse_frac", "marginal_explained_sse_pp"):
                if rk in out:
                    out[rk] = 0.0
            if "marginal_explained_sse_ci95_pp" in out:
                out["marginal_explained_sse_ci95_pp"] = [0.0, 0.0]
        return out
    if isinstance(obj, list):
        return [_scrub_obj(v) for v in obj]
    if isinstance(obj, str):
        if re.search(r"[A-Za-z]:[/\\]", obj):
            return Path(obj.replace("\\", "/")).name
        return obj
    return obj


def _resolve_astra_state() -> dict[str, Any]:
    if not ASTRA_REPO.is_dir():
        return {"status": "local_checkout_not_provided_via_BPD_ASTRA_REPO_DIR"}
    head = subprocess.check_output(
        ["git", "-C", str(ASTRA_REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    status_lines = [
        ln for ln in subprocess.check_output(
            ["git", "-C", str(ASTRA_REPO), "status", "--short"], text=True
        ).splitlines()
        if ln.strip()
    ]
    higher_dir = ASTRA_REPO / "outputs" / "higher"
    higher_files = {}
    if higher_dir.is_dir():
        for p in sorted(higher_dir.rglob("*")):
            if p.is_file() and "__pycache__" not in str(p):
                higher_files[str(p.relative_to(ASTRA_REPO)).replace("\\", "/")] = {
                    "bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
    return {
        "local_head_commit": head,
        "git_status_short": status_lines,
        "untracked_kdv02_higher_artifacts": higher_files,
    }


def main() -> int:
    prereg = json.loads((REPO_DIR / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    req_receipts = [
        "qwen_30m_basil_audit.json",
        "nanbeige_centibeige_audit.json",
        "multiscale_prospective.json",
        "failure_cases.json",
    ]
    loaded: dict[str, Any] = {}
    for name in req_receipts:
        p = RECEIPTS_DIR / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing required receipt: {p}")
        raw = json.loads(p.read_text(encoding="utf-8"))
        cleaned = _scrub_obj(raw)
        p.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8", newline="\n")
        loaded[name] = cleaned

    # Verify zero sealed reads across all receipts
    for name in ("qwen_30m_basil_audit.json", "nanbeige_centibeige_audit.json", "multiscale_prospective.json"):
        sr = int(loaded[name].get("sealed_reads", -1))
        if sr != 0:
            raise RuntimeError(f"Sealed reserve violation in {name}: sealed_reads={sr}")

    astra_state = _resolve_astra_state()
    bpd_head = subprocess.check_output(["git", "-C", str(BPD_ROOT), "rev-parse", "HEAD"], text=True).strip()

    receipt_hashes = {}
    for p in sorted(RECEIPTS_DIR.glob("*")):
        if p.is_file() and p.name != "reproducible_receipt.json":
            receipt_hashes[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    repro = {
        "experiment_id": "BPD-HOLONOMY-RECON-02",
        "bpd_base_commit": bpd_head,
        "preregistration_sha256": sha256_file(REPO_DIR / "PREREGISTRATION.json"),
        "pins": prereg["pins"],
        "source_pin_addendum": {
            "int4_bpd_export": {
                "repo": "MoralityLabAI/BPD",
                "commit": "a0861ec6ba4acfa0575c9ec7f3b63da510c46c28",
                "path": "chats/chat_thread_export.md",
                "finding": "Covers earlier prime-agent session (GLN-SHTUKAS-ATG-01 through beholder_bluedot_campaign_01 / AFFINECAL); 0 occurrences of INT-4 quad-holonomy pilot (5.87 pp, rank-4/8, procrustes, reconstruction error).",
            },
            "preceding_beholder_experiment": {
                "repo": "MoralityLabAI/BPD",
                "commit": "6868b3c08f1f413098a59a71839324bbc5a07390",
                "paths": [
                    "mechinterp/bpd/experiments/beholder_bluedot_campaign_01/AFFINECAL.md",
                    "mechinterp/bpd/experiments/beholder_bluedot_campaign_01/affinecal_result.json",
                    "mechinterp/bpd/experiments/beholder_bluedot_campaign_01/affinecal_run.py",
                ],
                "finding": "Separate preceding Beholder Bluedot per-visit affine calibrator negative on NB43 last-visit (raw SSE acc 0.6471 / AUROC 0.8579 vs affine 0.5882 / 0.8395). Strictly isolated and not conflated with the quad-holonomy reconstruction experiment.",
            },
            "int4_omega_export": {
                "repo": "patrickdugan/TranscendgramReals",
                "commit": "73e72c66aff9541f91a7c0c33d9fc63ee6b78103",
                "path": "research/TGR-IRRCOMP-01/session_log_scrubbed.jsonl",
                "finding": "Covers TGR-IRRCOMP-01 Omega session (1,712 JSONL entries, 2026-12-28 to 2026-12-30); 0 occurrences of holonomy, procrustes, kdv, beholder, or reconstruction error.",
            },
            "astra_kdv_holonomy_01_banked": {
                "repo": "MoralityLabAI/RSITopology",
                "branch": "research/kdv-holonomy-01",
                "pr": 12,
                "commit": "61d2ba6f2c1382ef2d4ad764c0fc078974d21885",
                "path": "research/kdv-holonomy-01",
                "finding": "38 banked files matching local Astra commit 244fef6b1bb98c1058a58f2caf59efa37e11ef25 identically across all 23 code/doc/Lean files and exact JSON semantic equality on receipts (LF vs CRLF line endings only). No KDV-02 branch yet on RSITopology; newer KDV-02 work remains local untracked outputs/higher/.",
            },
            "missing_provenance_disclosure": "The newer INT-4 quad-holonomy pilot (stock Qwen0.8B, 256 quads x 7 visits, rank 4/8, +5.87 pp vs +0.8 pp, omitting reconstruction error) exists only in the unbanked external transcript summary and is absent from committed exports a0861ec6, 6868b3c0, and 73e72c66; its local staging path is absent from this host. All reconstruction metrics are resolved directly from immutable BAE-CORPUS-01 data-farm receipts, SHA-256-verified frozen checkpoints, and local activation banks.",
        },
        "checkpoint_pins": prereg["checkpoint_pins"],
        "astra_resolved_state": astra_state,
        "sealed_reads_total": 0,
        "compute_policy": prereg["compute_policy"],
        "receipt_artifacts": receipt_hashes,
        "reproduction_commands": [
            "python -u research/bpd-holonomy-recon-02/src/audit_nanbeige_centibeige.py",
            "python -u research/bpd-holonomy-recon-02/src/multiscale_prospective.py",
            "python -u research/bpd-holonomy-recon-02/src/audit_qwen_30m_basil.py",
            "pytest -v research/bpd-holonomy-recon-02/tests/test_holonomy_recon_02.py",
        ],
    }
    out_repro = RECEIPTS_DIR / "reproducible_receipt.json"
    out_repro.write_text(json.dumps(repro, indent=2) + "\n", encoding="utf-8", newline="\n")

    # Verify zero Windows absolute paths remain in ANY committed file under REPO_DIR
    leak_hits = []
    for p in sorted(REPO_DIR.rglob("*")):
        if not p.is_file() or "__pycache__" in str(p) or p.suffix in (".pyc",):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"[A-Za-z]:[/\\](Users|Windows|Program|bae|centipede|npu|nietzsche|sites_pdf|Codex)", txt):
            leak_hits.append(str(p.relative_to(REPO_DIR)))
    if leak_hits:
        raise RuntimeError(f"Local path leak detected in committed files: {leak_hits}")

    # Write SHA256SUMS.txt covering all committed files in research/bpd-holonomy-recon-02
    sum_lines = []
    for p in sorted(REPO_DIR.rglob("*")):
        if not p.is_file() or "__pycache__" in str(p) or p.name == "SHA256SUMS.txt" or p.suffix == ".pyc":
            continue
        rel = str(p.relative_to(REPO_DIR)).replace("\\", "/")
        sum_lines.append(f"{sha256_file(p)}  {rel}")
    (REPO_DIR / "SHA256SUMS.txt").write_text("\n".join(sum_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[DONE] Wrote reproducible_receipt.json and SHA256SUMS.txt ({len(sum_lines)} files, 0 leaks, 0 sealed reads)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
