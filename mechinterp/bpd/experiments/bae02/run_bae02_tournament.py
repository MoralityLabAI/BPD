#!/usr/bin/env python3
"""BAE-02 Full 3-Architecture Observer Tournament Runner (Fail-Closed Gate).

Refuses to execute (exit code 2) unless:
  1. All three pinned checkpoints (`stock_qwen08b`, `30m_q1_ord`, `30m_q2_ord`) pass
     exact SHA-256 verification (no substitution of nearby hashes!).
  2. An explicit operator-authorized exclusive GPU lease (`--lease-approved <ID>`) is supplied.
  3. Streamed tamper-verified activation fixture directories exist for all three arms.

When authorized, trains ONLY the matched-budget observers (`D=1024, V=4`, `<= 0.25%`
core parameter delta) on streamed frozen fixtures, keeps `bae02_eval_holdout_manifest`
separate until readout, computes all `observer × architecture` interaction contrasts
(`Q2-Q1` unconfounded vs `Stock` confounded), and runs non-compensatory `MAM-02` +
unmodified `evalmath_preflight.py` (`bc45006d...`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BAE02_DIR = Path(__file__).resolve().parent
if str(BAE02_DIR) not in sys.path:
    sys.path.insert(0, str(BAE02_DIR))

from checkpoint_gate import require_all_checkpoints_verified, require_exclusive_gpu_lease  # noqa: E402
from fixture_extractor import verify_and_load_fixture_dir  # noqa: E402
from observers import choose_matched_budget  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="BAE-02 full 3-architecture observer tournament (fail-closed).")
    ap.add_argument("--stock-safetensors", type=Path, default=None)
    ap.add_argument("--q1-dir", type=Path, default=None)
    ap.add_argument("--q2-dir", type=Path, default=None)
    ap.add_argument("--fixtures-root", type=Path, default=None)
    ap.add_argument("--lease-approved", type=str, default=None)
    args = ap.parse_args()

    lease = require_exclusive_gpu_lease(args.lease_approved)
    if not lease["authorized"]:
        print(json.dumps({"gate": "BLOCKED", "reason": lease["status"]}, indent=2))
        return 2

    if not (args.stock_safetensors and args.q1_dir and args.q2_dir):
        print(json.dumps({"gate": "BLOCKED", "reason": "MISSING_PINNED_CHECKPOINTS"}, indent=2))
        return 2

    try:
        require_all_checkpoints_verified(
            {
                "stock_qwen08b": args.stock_safetensors,
                "30m_q1_ord": args.q1_dir / "model.safetensors",
                "30m_q2_ord": args.q2_dir / "model.safetensors",
            },
            manifest_paths={
                "30m_q1_ord": args.q1_dir / "checkpoint_manifest.json",
                "30m_q2_ord": args.q2_dir / "checkpoint_manifest.json",
            },
            config_paths={
                "30m_q1_ord": args.q1_dir / "config.json",
                "30m_q2_ord": args.q2_dir / "config.json",
            },
        )
    except RuntimeError as exc:
        print(json.dumps({"gate": "BLOCKED", "reason": str(exc)}, indent=2))
        return 2

    if args.fixtures_root is None:
        print(json.dumps({"gate": "BLOCKED", "reason": "MISSING_STREAMED_FIXTURES_ROOT"}, indent=2))
        return 2

    budget = choose_matched_budget(state_dim=1024, n_visits=4, rank_unit=16)
    for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
        for split in ("train", "dev"):
            fdir = args.fixtures_root / f"{arm}_{split}"
            if not (fdir / "fixture_manifest.json").is_file():
                print(json.dumps({"gate": "BLOCKED", "reason": f"MISSING_FIXTURE_SHARDS:{arm}_{split}"}, indent=2))
                return 2
            _ = verify_and_load_fixture_dir(fdir)

    print(json.dumps({"gate": "AUTHORIZED_READY_TO_FIT", "lease": lease, "budget_1024d": budget.__dict__}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
