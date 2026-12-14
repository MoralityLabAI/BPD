"""Sequential GPU runner for NAN-THETA-04 Priorities 1 -> 2 -> 3 under a single VRAMorama lease.

Executes P1 -> P2 -> P3 in strict priority order, enforcing the 8-hour campaign deadline
(reserving the final 40 minutes for EvalMath audit, report, checksums, commit, push & PR update).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .phase_p1_router import run_p1
from .phase_p2_sequential import run_p2
from .phase_p3_positive_gain import run_p3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nanbeige-dir", type=Path, required=True)
    ap.add_argument("--run02-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--worlds-path", type=Path, required=True)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--deadline-epoch", type=float, required=True)
    args = ap.parse_args()

    print(f"[campaign] Starting P1 -> P2 -> P3 sequential pipeline (deadline_epoch={args.deadline_epoch}, rem={(args.deadline_epoch - time.time())/3600:.2f}h)", flush=True)

    # Priority 1: Internal semantic router + independent OOD audit
    if not (args.out_dir / "ROUTER_RISK.json").is_file():
        run_p1(args.nanbeige_dir, args.run02_dir, args.out_dir, args.worlds_path, max_new_tokens=320, batch_size=args.eval_batch_size)
    else:
        print("[campaign] P1 ROUTER_RISK.json already exists; skipping P1.", flush=True)

    # Priority 2: Autonomous sequential LoopMoLE (zero metadata)
    if time.time() < args.deadline_epoch:
        if not (args.out_dir / "SEQUENTIAL_HANDOFF.json").is_file():
            run_p2(args.nanbeige_dir, args.run02_dir, args.out_dir, args.worlds_path, max_single_tokens=320, max_stage_tokens=160, batch_size=args.eval_batch_size)
        else:
            print("[campaign] P2 SEQUENTIAL_HANDOFF.json already exists; skipping P2.", flush=True)
    else:
        print("[campaign] Deadline reached before P2 — stopping cleanly.", flush=True)
        return

    # Priority 3: Positive-gain gradient geometry + curvature scaling (blocks 1, 2, 3 with per-run deadline check)
    if time.time() < args.deadline_epoch:
        run_p3(
            args.nanbeige_dir,
            args.run02_dir,
            args.out_dir,
            args.worlds_path,
            blocks=(1, 2, 3),
            max_new_tokens=320,
            eval_batch_size=args.eval_batch_size,
            deadline_epoch=args.deadline_epoch,
        )
    else:
        print("[campaign] Deadline reached before P3 — stopping cleanly.", flush=True)

    print("CAMPAIGN_P123_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
