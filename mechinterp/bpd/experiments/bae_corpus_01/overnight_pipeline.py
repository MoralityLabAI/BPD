#!/usr/bin/env python3
"""BAE-CORPUS-01 Overnight Pipeline Orchestrator (Separate OS Process Per Stage).

Runs sequentially (strictly one GPU process at a time, clean CUDA teardown between
stages, resume-safe via atomic shard indices, stops launching new stages at 07:30 local):
  1. Extract `30m_q1_ord` (train/cal/dev, contextual W=16, train VJP, pert response)
  2. Extract `30m_q2_ord` (train/cal/dev, role-matched + equal-horizon rem 24..8!)
  3. Extract `stock_qwen08b` (train/cal/dev, adjacent visits + terminal coda)
  4. Extract `basil_1b` (dual clock d x r, BF16 native on 3050; capped plays to stay fast!)
  5. Train matched observer suite (incl. contextual Centipede coda, 3 seeds, learning curves)
  6. Run live downstream full-vocab replay verification on frozen Qwen observers
  7. Build mathematical corpus (spectra, rank, conditioning, transitions, CKA, d x r ANOVA)
  8. Run unmodified EvalMath preflight, build ASTRA_MANIFEST.json & immutable shard_manifest.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from refinery_guards import DEFAULT_SOFT_STOP_ISO, DEFAULT_STAGING_DIR, LOCAL_TZ, query_gpu_telemetry, write_json_atomic  # noqa: E402


def _past_soft_stop() -> bool:
    return datetime.now(LOCAL_TZ) >= datetime.fromisoformat(DEFAULT_SOFT_STOP_ISO)


def _run_stage(name: str, cmd: list[str], log_dir: Path, state: dict, state_path: Path) -> bool:
    if _past_soft_stop():
        state["stages"].append({"name": name, "status": "SKIPPED_SOFT_DEADLINE", "ts": datetime.now(LOCAL_TZ).isoformat()})
        write_json_atomic(state_path, state)
        return False
    t0 = time.perf_counter()
    print(f"\n=== [STAGE START] {name} @ {datetime.now(LOCAL_TZ).isoformat()} ===", flush=True)
    gpu_pre = query_gpu_telemetry()
    log_file = log_dir / f"stage_{name}.log"
    with log_file.open("w", encoding="utf-8", newline="\n") as lf:
        proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
    dt = round(time.perf_counter() - t0, 2)
    gpu_post = query_gpu_telemetry()
    rec = {
        "name": name,
        "exit_code": proc.returncode,
        "status": "OK" if proc.returncode == 0 else "FAILED",
        "elapsed_s": dt,
        "gpu_pre": gpu_pre,
        "gpu_post": gpu_post,
        "log_file": str(log_file),
        "finished_local": datetime.now(LOCAL_TZ).isoformat(),
    }
    state["stages"].append(rec)
    write_json_atomic(state_path, state)
    print(f"=== [STAGE END] {name}: rc={proc.returncode} elapsed={dt}s gpu_post={gpu_post['gpu_used_mib']}MiB/{gpu_post['gpu_temp_c']}C ===", flush=True)
    return proc.returncode == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lease-id", required=True)
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR))
    ap.add_argument("--include-basil", action="store_true")
    ap.add_argument("--basil-max-plays", type=int, default=192)
    ap.add_argument("--replay-roots", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=80)
    args = ap.parse_args()

    py = sys.executable
    staging = Path(args.staging_dir)
    log_dir = staging / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    state_path = staging / "receipts" / "pipeline_state.json"
    state = {"lease_id": args.lease_id, "started_local": datetime.now(LOCAL_TZ).isoformat(), "stages": []}

    stages: list[tuple[str, list[str]]] = [
        ("extract_30m_q1_ord", [py, str(HERE / "extract_qwen_corpus.py"), "--arm", "30m_q1_ord", "--lease-id", args.lease_id, "--staging-dir", str(staging), "--shard-size", "16", "--window-len", "16", "--pace-s", "0.2"]),
        ("extract_30m_q2_ord", [py, str(HERE / "extract_qwen_corpus.py"), "--arm", "30m_q2_ord", "--lease-id", args.lease_id, "--staging-dir", str(staging), "--shard-size", "16", "--window-len", "16", "--pace-s", "0.2"]),
        ("extract_stock_qwen08b", [py, str(HERE / "extract_qwen_corpus.py"), "--arm", "stock_qwen08b", "--lease-id", args.lease_id, "--staging-dir", str(staging), "--shard-size", "16", "--window-len", "16", "--pace-s", "0.15"]),
    ]
    if args.include_basil:
        stages.append(
            ("extract_basil_1b", [py, str(HERE / "extract_basil_corpus.py"), "--lease-id", args.lease_id, "--staging-dir", str(staging), "--splits", "train", "cal", "dev", "--max-plays", str(args.basil_max_plays), "--shard-size", "8", "--window-len", "16", "--pace-s", "0.75"])
        )
    stages.extend([
        ("observer_tournament", [py, str(HERE / "observer_tournament.py"), "--staging-dir", str(staging), "--epochs", str(args.epochs), "--seeds", "1101", "2202", "3303"]),
        ("basil_observer_bench", [py, str(HERE / "basil_observer_bench.py"), "--staging-dir", str(staging), "--epochs", "60"]),
        ("live_replay", [py, str(HERE / "live_replay_3050.py"), "--staging-dir", str(staging), "--lease-id", args.lease_id, "--max-roots", str(args.replay_roots), "--seed", "1101"]),
        ("math_corpus", [py, str(HERE / "math_corpus.py"), "--staging-dir", str(staging)]),
        ("astra_and_manifest", [py, str(HERE / "build_astra_and_manifest.py"), "--staging-dir", str(staging), "--repo-dir", str(HERE)]),
    ])

    for sname, cmd in stages:
        ok = _run_stage(sname, cmd, log_dir, state, state_path)
        if not ok and sname in ("extract_30m_q1_ord", "extract_30m_q2_ord"):
            print(f"[WARN] Core Qwen arm {sname} failed or stopped; continuing safely to downstream analysis of completed arms.", flush=True)
        # Brief thermal settle between heavyweight GPU stages.
        time.sleep(5.0)

    state["finished_local"] = datetime.now(LOCAL_TZ).isoformat()
    state["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_atomic(state_path, state)
    print(json.dumps({"pipeline_finished": True, "n_stages": len(state["stages"]), "statuses": {s["name"]: s["status"] for s in state["stages"]}}, indent=2))


if __name__ == "__main__":
    main()
