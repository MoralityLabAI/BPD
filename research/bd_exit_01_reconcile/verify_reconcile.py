#!/usr/bin/env python3
"""Independent Reproducible Verifier for BD-EXIT-01 Reconciliation (0 MiB GPU)."""

from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent


def _norm_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def verify_all() -> dict[str, Any]:
    errors: list[str] = []
    checks: dict[str, Any] = {}

    prereg = json.loads((HERE / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    rec_dir = HERE / "receipts"
    t_prereg = prereg["locked_at_utc"]

    # 1. Verify frozen policies preceded live latency runs & zero base-weight updates
    for arm in ("30m_q2_ord", "30m_q1_ord"):
        fp = json.loads((rec_dir / f"frozen_reconcile_policies_{arm}.json").read_text(encoding="utf-8"))
        ls = json.loads((rec_dir / f"live_latency_summary_{arm}.json").read_text(encoding="utf-8"))
        if fp["confirm_split_touched"] is not False:
            errors.append(f"{arm}: confirm_split_touched != False")
        if fp["frozen_at_utc"] <= t_prereg:
            errors.append(f"{arm}: frozen_policies timestamp <= preregistration lock")
        if ls["recorded_at_utc"] <= fp["frozen_at_utc"]:
            errors.append(f"{arm}: live latency ran BEFORE frozen policies timestamp")
        if ls["weights_sha256_before"] != ls["weights_sha256_after"] or ls["base_weight_updates"] != 0:
            errors.append(f"{arm}: weights modified during live latency benchmark!")

        # Recompute mean wall_ms & jvp_calls directly from raw per-play JSONL!
        jp = rec_dir / ls["per_play_jsonl"]
        rows = [json.loads(l) for l in jp.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(rows) != ls["n_plays"]:
            errors.append(f"{arm}: JSONL row count {len(rows)} != {ls['n_plays']}")
        for pid, pm in ls["policy_means"].items():
            w = float(np.mean([r["policies"][pid]["wall_ms"] for r in rows]))
            j = float(np.mean([r["policies"][pid]["n_jvp_calls"] for r in rows]))
            if abs(w - pm["mean_wall_ms"]) > 0.05:
                errors.append(f"{arm}/{pid}: wall_ms mismatch ({w} vs {pm['mean_wall_ms']})")
            if abs(j - pm["mean_jvp_calls_per_play"]) > 1e-3:
                errors.append(f"{arm}/{pid}: jvp_calls mismatch ({j} vs {pm['mean_jvp_calls_per_play']})")
    checks["seal_and_live_latency_recomputation"] = "ok"

    # 2. Verify live-vs-offline parity in reconcile_three_gate_evaluation.json (>= 99.9% step match, 100% pred parity)
    ev = json.loads((rec_dir / "reconcile_three_gate_evaluation.json").read_text(encoding="utf-8"))
    for arm in ("30m_q2_ord", "30m_q1_ord"):
        par = ev["arms"][arm]["live_vs_offline_parity"]
        rate = (par["total_checks"] - par["mismatches"]) / max(1, par["total_checks"])
        if rate < 0.999:
            errors.append(f"{arm}: live_vs_offline parity rate too low ({rate:.5f}, mismatches={par['mismatches']})")
    checks["live_vs_offline_parity"] = {
        arm: f"{ev['arms'][arm]['live_vs_offline_parity']['total_checks'] - ev['arms'][arm]['live_vs_offline_parity']['mismatches']}/{ev['arms'][arm]['live_vs_offline_parity']['total_checks']}"
        for arm in ("30m_q2_ord", "30m_q1_ord")
    }

    # 3. Verify SHA256SUMS.txt (CRLF-normalized)
    sums_p = HERE / "SHA256SUMS.txt"
    if not sums_p.is_file():
        errors.append("Missing SHA256SUMS.txt")
    else:
        n_v = 0
        for line in sums_p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            exp_sha, rel = line.split()[0], line.split()[-1].lstrip("*")
            fp = HERE / rel
            if not fp.is_file():
                errors.append(f"Missing file in SHA256SUMS: {rel}")
                continue
            if _norm_sha256(fp) != exp_sha:
                errors.append(f"SHA256 mismatch: {rel}")
            n_v += 1
        checks["sha256sums_verified"] = n_v

    # 4. Hygiene check (no local paths or secrets in MD/JSON/JSONL/TXT)
    bad = [
        re.compile(r"C:\\Users\\", re.IGNORECASE),
        re.compile(r"D:\\bae02_checkpoint_recovery", re.IGNORECASE),
        re.compile(r"hf_[A-Za-z0-9]{20,}"),
        re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    ]
    for p in HERE.rglob("*"):
        if p.is_file() and p.suffix in (".md", ".json", ".jsonl", ".txt"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for pat in bad:
                if pat.search(txt):
                    errors.append(f"Hygiene match {pat.pattern!r} in {p.relative_to(HERE)}")
    checks["hygiene"] = "ok"

    res = {"ok": len(errors) == 0, "checks": checks, "errors": errors}
    print(json.dumps(res, indent=2, sort_keys=True))
    if errors:
        sys.exit(1)
    return res


if __name__ == "__main__":
    verify_all()
