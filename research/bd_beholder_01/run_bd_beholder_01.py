#!/usr/bin/env python3
"""End-to-end deterministic CPU-first execution runner for BD-BEHOLDER-01.

Executes in sequence with zero GPU VRAM:
  1. Verifies Astra's exact pinned RSITopology@b2bc6bff witness identities & Sylvester Bezout exponents.
  2. Generates all 462 independent roots / 2,772 ground-truth pairs across 5 generator families and 6 ranks,
     auditing every algebraic invariant to float64 tolerance.
  3. Trains all 13 observers (Tier A coordinate-only + explicitly tagged pair-supervised arm + Tier B intrinsic
     zero-label bilinear pairing stem) on CPU with strictly matched byte/token exposure
     (302,400 step tokens = 29,030,400 fp16 bytes) and k_lat = 16 (256 B/seq) bottleneck.
  4. Evaluates Gate 1 (invariant recovery across held-out ranks, held-out families, and double-OOD).
  5. Evaluates Gate 2 (genuine live matrix-rollout targeted counterfactual interventions vs 20x dose-matched
     orthogonal & null-complement shams + pinned EvalMath preflight).
  6. Writes all compact JSON receipts under `research/bd_beholder_01/receipts/`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bd_beholder_01.astra_pins import verify_astra_fixed_witness
from bd_beholder_01.evaluation import (
    evaluate_invariant_recovery,
    evaluate_live_counterfactual_interventions,
)
from bd_beholder_01.generator import generate_full_benchmark_dataset
from bd_beholder_01.observers import BlockEqualPreprocessor, train_observer_suite


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pinned-refs-dir", type=Path, default=None)
    args = ap.parse_args()

    t_all = time.perf_counter()
    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    evalmath_dir = rec_dir / "evalmath"

    # 1. Verify Astra exact pins & SymPy identities
    print("=== [Phase 0] Verifying Astra RSITopology@b2bc6bff Exact Witness ===", flush=True)
    astra_rec = verify_astra_fixed_witness(L_check=(2, 3, 4), pinned_refs_dir=args.pinned_refs_dir)
    (rec_dir / "astra_pin_verification.json").write_text(
        json.dumps(astra_rec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"  Verified {len(astra_rec['identities_verified'])} exact identities & {len(astra_rec['bezout_sylvester_verified'])} Bezout exponents.", flush=True)

    # 2. Generate exact ground-truth matrix-sequence benchmark dataset
    print("\n=== [Phase 1] Generating 462-Root / 2,772-Pair Ground-Truth Benchmark ===", flush=True)
    ds = generate_full_benchmark_dataset(base_seed=20270101)
    roots = ds["roots"]
    (rec_dir / "dataset_manifest.json").write_text(
        json.dumps(ds["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    # Compact root-level catalog (zero raw matrices; clean metadata for reproducibility)
    root_catalog = [
        {
            "root_id": rb["root_id"],
            "split": rb["split"],
            "family": rb["family"],
            "rank": rb["rank"],
            "seed": rb["seed"],
            "dy_true": round(rb["dy_true"], 6),
            "y_clean": round(rb["y_clean"], 6),
            "y_donor": round(rb["y_donor"], 6),
            "core_meta": rb["core_meta"],
        }
        for rb in roots
    ]
    (rec_dir / "root_catalog.json").write_text(
        json.dumps({"schema": "bd_beholder_01.root_catalog.v1", "roots": root_catalog}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )
    print(f"  Dataset ready: {ds['manifest']['n_roots_total']} roots, {ds['manifest']['n_pairs_total']} pairs, audit={ds['manifest']['algebraic_invariants_audit']}", flush=True)

    # 3. Assemble strictly `train_seen` unique sequences (`180 * 7 = 1,260`) & fit leak-free preprocessor
    train_roots = [rb for rb in roots if rb["split"] == "train_seen"]
    train_seqs = []
    train_pairs_idx: list[tuple[int, int, int, int]] = []
    for rb in train_roots:
        idx1 = len(train_seqs)
        train_seqs.append(rb["tok1"])
        for p in rb["pairs"]:
            idx2 = len(train_seqs)
            train_seqs.append(p["tok2"])
            train_pairs_idx.append((idx1, idx2, p["same_computation"], p["true_rank"]))
    X_train_raw = np.stack(train_seqs, axis=0)  # [1260, 8, 48]
    prep = BlockEqualPreprocessor().fit(X_train_raw)
    X_train_scaled = prep.transform(X_train_raw)
    X_train_bil_scaled = prep.transform_bilinear(X_train_raw)

    # 4. Train matched-exposure observer suite on CPU (Tier A coordinate-only + Tier B intrinsic bilinear!)
    print("\n=== [Phase 2] Training Matched-Exposure Observer Suite on CPU (0 MiB GPU VRAM) ===", flush=True)
    models, exp_audit = train_observer_suite(
        X_train_scaled,
        X_train_bil_scaled,
        train_pairs_idx,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    (rec_dir / "exposure_and_capacity_audit.json").write_text(
        json.dumps(exp_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    # 5. Gate 1: Invariant recovery on in-dist, heldout-rank, heldout-family, double-OOD
    print("\n=== [Phase 3] Gate 1: Invariant Recovery Across Held-Out Families & Ranks ===", flush=True)
    gate1 = evaluate_invariant_recovery(models, roots, prep)
    (rec_dir / "gate1_invariant_recovery.json").write_text(
        json.dumps(gate1, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    # 6. Gate 2: Genuine live targeted counterfactual interventions vs 20x dose-matched shams
    print("\n=== [Phase 4] Gate 2: Live Targeted Counterfactual Interventions vs 20x Shams ===", flush=True)
    gate2 = evaluate_live_counterfactual_interventions(
        models, roots, prep, evalmath_dir=evalmath_dir, sparse_k=4, n_sham_draws=20
    )
    (rec_dir / "gate2_live_counterfactual_interventions.json").write_text(
        json.dumps(gate2, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    print(f"\n=== BD-BEHOLDER-01 COMPLETE IN {time.perf_counter() - t_all:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
