"""Weighted 75% / 25% XDNA2 NPU Overnight Dispatcher for NPU-OVERNIGHT-01.

Schedules Track A (CentiBeige -> NanBeholder, target 75% measured NPU service time) and
Track B (DataGoblin Latest vs Parent Qualification, target 25% measured NPU service time)
on the local AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM, `>= 2.0 GB` RAM headroom,
`0` sealed reserve reads, zero paid compute).

Key operational guarantees:
  - Waits cleanly for any pre-existing NPU process (`--wait-for-pid`) before claiming the NPU.
  - Strict single-resident NPU model discipline (closes Track A before loading Track B and vice
    versa; keeps process RSS <= ~4.8 GB, preserving >= 10+ GB RAM headroom on a 15-17 GB free host).
  - Closed-loop deficit scheduling purely on measured NPU service seconds (`npu_sec_A`, `npu_sec_B`).
  - Atomic resumable state (`state/dispatcher_state.json`), heartbeat receipts (`state/heartbeat.json`),
    and slice ledger (`state/events.jsonl`) written after EVERY slice.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import psutil

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from centibeige_foundry import CentiBeigeFoundryEngine
from datagoblin_qual import DataGoblinQualEngine
from guards import (
    MemoryDiskWatchdog,
    SealedReserveFirewall,
    append_jsonl_fsync,
    assert_zero_gpu_usage,
    atomic_write_json,
    utc_now_iso,
)


def choose_next_track(
    *,
    npu_sec_a: float,
    npu_sec_b: float,
    target_weight_a: float,
    track_b_has_work: bool,
    remaining_wall_sec: float,
    slice_sec_a: float,
    slice_sec_b: float,
) -> tuple[str, float]:
    """Closed-loop deficit scheduler on measured NPU service seconds."""
    target_weight_b = 1.0 - target_weight_a
    total_npu = npu_sec_a + npu_sec_b
    if not track_b_has_work:
        return "A", min(slice_sec_a, max(30.0, remaining_wall_sec - 30.0))

    if total_npu <= 1e-6:
        # Start with Track A first so corpus foundry begins streaming immediately
        return "A", min(slice_sec_a, max(30.0, remaining_wall_sec - 30.0))

    share_b = npu_sec_b / total_npu
    # Schedule Track B whenever its measured NPU service share is below target_weight_b
    if share_b < target_weight_b:
        deficit_b = max(60.0, (target_weight_b * total_npu - npu_sec_b) / max(target_weight_a, 0.1))
        q_b = min(slice_sec_b, max(120.0, deficit_b), max(30.0, remaining_wall_sec - 30.0))
        return "B", q_b

    q_a = min(slice_sec_a, max(30.0, remaining_wall_sec - 30.0))
    return "A", q_a


def wait_for_external_npu_pid(pid: int | None, poll_sec: float = 15.0, max_wait_sec: float = 3600.0) -> dict[str, Any]:
    """Wait politely for a pre-existing NPU process to exit cleanly before claiming XDNA2 NPU."""
    if pid is None or pid <= 0:
        return {"waited": False, "pid": None, "wait_sec": 0.0}
    t0 = time.monotonic()
    waited = False
    while psutil.pid_exists(pid):
        try:
            proc = psutil.Process(pid)
            if proc.status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        waited = True
        elapsed = time.monotonic() - t0
        if elapsed >= max_wait_sec:
            print(f"[dispatcher] External PID {pid} still alive after {elapsed:.0f}s; aborting wait cleanly.", flush=True)
            raise TimeoutError(f"External NPU PID {pid} did not finish within {max_wait_sec}s")
        print(f"[dispatcher] Waiting politely for pre-existing NPU PID {pid} to finish ({elapsed:.0f}s)...", flush=True)
        time.sleep(poll_sec)
    return {"waited": waited, "pid": pid, "wait_sec": round(time.monotonic() - t0, 2)}


def build_heartbeat(
    *,
    campaign_id: str,
    started_utc: str,
    campaign_elapsed_sec: float,
    target_duration_sec: float,
    slice_index: int,
    last_slice: dict[str, Any] | None,
    track_a: CentiBeigeFoundryEngine,
    track_b: DataGoblinQualEngine,
    watchdog: MemoryDiskWatchdog,
    firewall: SealedReserveFirewall,
    gpu_check: dict[str, Any],
    status: str,
) -> dict[str, Any]:
    npu_a = float(track_a.totals["npu_service_sec"])
    npu_b = float(track_b.totals["npu_service_sec"])
    npu_tot = npu_a + npu_b
    share_a = round(100.0 * npu_a / npu_tot, 2) if npu_tot > 0 else 0.0
    share_b = round(100.0 * npu_b / npu_tot, 2) if npu_tot > 0 else 0.0

    return {
        "schema_version": "npu_overnight_01.heartbeat.v1",
        "campaign_id": campaign_id,
        "status": status,
        "started_utc": started_utc,
        "updated_utc": utc_now_iso(),
        "elapsed_wall_sec": round(campaign_elapsed_sec, 2),
        "target_duration_sec": round(target_duration_sec, 2),
        "remaining_wall_sec": round(max(0.0, target_duration_sec - campaign_elapsed_sec), 2),
        "slice_index": slice_index,
        "npu_service_split": {
            "target_track_a_pct": 75.0,
            "target_track_b_pct": 25.0,
            "track_a_npu_sec": round(npu_a, 2),
            "track_b_npu_sec": round(npu_b, 2),
            "total_npu_sec": round(npu_tot, 2),
            "actual_track_a_pct": share_a,
            "actual_track_b_pct": share_b,
            "track_a_swap_load_sec": round(float(track_a.totals["swap_load_sec"]), 2),
            "track_b_swap_load_sec": round(float(track_b.totals["swap_load_sec"]), 2),
        },
        "track_a_foundry": {
            "trajectories": track_a.totals["trajectories"],
            "vanilla_trajectories": track_a.totals["vanilla_trajectories"],
            "ebr_trajectories": track_a.totals["ebr_trajectories"],
            "source_tokens": track_a.totals["source_tokens"],
            "complete_visits": track_a.totals["complete_visits"],
            "wire_patches_68b": track_a.totals["wire_patches_68b"],
            "equiv_256d_patches": track_a.totals["equiv_256d_patches"],
            "causal_labels": track_a.totals["causal_labels"],
            "shards_flushed": track_a.totals["shards_flushed"],
            "source_tokens_per_npu_sec": round(track_a.totals["source_tokens"] / max(npu_a, 1e-6), 2),
            "complete_visits_per_npu_sec": round(track_a.totals["complete_visits"] / max(npu_a, 1e-6), 2),
            "current_batch_size": track_a.batch_size,
            "by_env": track_a.totals["by_env"],
        },
        "track_b_datagoblin": {
            "items_evaluated": track_b.totals["items_evaluated"],
            "by_arm": track_b.totals["by_arm"],
            "has_remaining_work": track_b.has_remaining_work(),
        },
        "resources": watchdog.summary(),
        "zero_gpu_contract": gpu_check,
        "paid_compute_usd": 0.0,
        "sealed_reserve_reads": firewall.summary()["sealed_reserve_reads"],
        "last_slice": last_slice,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="NPU-OVERNIGHT-01 Weighted 75/25 XDNA2 NPU Dispatcher")
    ap.add_argument("--foundry-root", type=Path, default=Path(r"D:\npu-overnight-01-foundry"))
    ap.add_argument("--duration-hours", type=float, default=10.0)
    ap.add_argument("--target-weight-a", type=float, default=0.75)
    ap.add_argument("--slice-sec-a", type=float, default=1080.0, help="Track A measured NPU quantum (18 min)")
    ap.add_argument("--slice-sec-b", type=float, default=360.0, help="Track B measured NPU quantum (6 min)")
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--init-batch-size", type=int, default=6)
    ap.add_argument("--max-batch-size", type=int, default=8)
    ap.add_argument("--wait-for-pid", type=int, default=None, help="Optional PID of pre-existing NPU job to wait for")
    ap.add_argument("--smoke-mode", action="store_true", help="Run Phase-0 parity + 1 short Track A slice + 1 short Track B slice and exit")
    ap.add_argument("--resume", action="store_true", default=True)
    args = ap.parse_args()

    gpu0 = assert_zero_gpu_usage(check_nvidia_smi=True)
    args.foundry_root.mkdir(parents=True, exist_ok=True)
    state_dir = args.foundry_root / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path = state_dir / "dispatcher_state.json"
    hb_path = state_dir / "heartbeat.json"
    events_path = state_dir / "events.jsonl"
    phase0_path = state_dir / "phase0_parity_receipt.json"

    wait_info = wait_for_external_npu_pid(args.wait_for_pid)
    if wait_info["waited"]:
        print(f"[dispatcher] Pre-existing NPU PID {args.wait_for_pid} exited after {wait_info['wait_sec']}s.", flush=True)

    firewall = SealedReserveFirewall()
    watchdog = MemoryDiskWatchdog(shard_dir=args.foundry_root / "track_a_shards")
    print(f"[dispatcher] Initializing Track A (CentiBeige) & Track B (DataGoblin) | RAM={watchdog.sample()}", flush=True)

    track_a = CentiBeigeFoundryEngine(
        foundry_root=args.foundry_root,
        firewall=firewall,
        watchdog=watchdog,
        max_seq_len=args.max_seq_len,
        init_batch_size=args.init_batch_size,
        max_batch_size=args.max_batch_size,
    )
    track_b = DataGoblinQualEngine(
        foundry_root=args.foundry_root,
        firewall=firewall,
        watchdog=watchdog,
    )

    started_utc = utc_now_iso()
    prior_elapsed_sec = 0.0
    slice_index = 0
    if args.resume and state_path.is_file() and not args.smoke_mode:
        st = json.loads(state_path.read_text(encoding="utf-8"))
        started_utc = str(st.get("started_utc", started_utc))
        prior_elapsed_sec = float(st.get("elapsed_wall_sec", 0.0))
        slice_index = int(st.get("slice_index", 0))
        if "track_a" in st:
            track_a.set_state(st["track_a"])
        if "track_b" in st:
            track_b.set_state(st["track_b"])
        print(
            f"[dispatcher] Resumed state at slice={slice_index}, prior_elapsed={prior_elapsed_sec:.0f}s, "
            f"npu_A={track_a.totals['npu_service_sec']:.0f}s, npu_B={track_b.totals['npu_service_sec']:.0f}s",
            flush=True,
        )

    # Phase-0 Parity Gate (once per campaign)
    if not phase0_path.is_file() or args.smoke_mode:
        print("[dispatcher] Running Track A Phase-0 Parity Gate (68B Pythagoras + #477 EBR + right-pad NPU parity)...", flush=True)
        p0 = track_a.run_phase0_parity_gate()
        track_a.close_npu()
        assert p0["parity_passed"], f"Phase-0 parity gate FAILED: {p0}"
        atomic_write_json(phase0_path, p0, scrub=True)
        print(
            f"[dispatcher] Phase-0 Parity PASS: pyth_f16_err={p0['wire_68b_pythagoras_max_fp16_err']} "
            f"cos={p0['right_pad_batched_vs_b1_exit1_cosine']} "
            f"batched_diff={p0['right_pad_batched_vs_b1_tf_margin_diff']} "
            f"ebr_g={p0['ebr_477_meta']['effective_gate_scalar']} rel_dh={p0['smoke_ebr_mean_rel_dh']}",
            flush=True,
        )

    target_duration_sec = 300.0 if args.smoke_mode else float(args.duration_hours) * 3600.0
    t_run0 = time.monotonic()

    if args.smoke_mode:
        print("[dispatcher] SMOKE MODE: 1 short Track A slice (6 batches across all 6 envs) + 1 short Track B slice (4 items)...", flush=True)
        res_a = track_a.run_slice(budget_npu_sec=180.0, max_batches=6)
        res_b = track_b.run_slice(budget_npu_sec=90.0, max_items=4)
        gpu_chk = assert_zero_gpu_usage(check_nvidia_smi=True)
        hb = build_heartbeat(
            campaign_id="NPU-OVERNIGHT-01-SMOKE",
            started_utc=started_utc,
            campaign_elapsed_sec=time.monotonic() - t_run0,
            target_duration_sec=target_duration_sec,
            slice_index=2,
            last_slice=res_b,
            track_a=track_a,
            track_b=track_b,
            watchdog=watchdog,
            firewall=firewall,
            gpu_check=gpu_chk,
            status="SMOKE_PASS",
        )
        atomic_write_json(hb_path, hb, scrub=True)
        atomic_write_json(state_dir / "sealed_reserve_audit.json", firewall.summary(), scrub=True)
        atomic_write_json(state_dir / "track_b_dg_qual_deltas.json", track_b.aggregate_results(), scrub=True)
        print(
            f"[dispatcher] SMOKE PASS | TrackA tok={res_a['source_tokens']} vis={res_a['complete_visits']} "
            f"causal={res_a['causal_labels']} | TrackB items={res_b['items_evaluated']} | "
            f"RAM min_avail={hb['resources']['host_ram_available_min_gb']}GB | GPU=0 MiB",
            flush=True,
        )
        return

    # ---------------- FULL UNATTENDED WEIGHTED 75/25 OVERNIGHT LOOP ----------------
    print(
        f"[dispatcher] STARTING NPU-OVERNIGHT-01 | target={args.duration_hours:.2f}h ({target_duration_sec:.0f}s) | "
        f"split={args.target_weight_a*100:.0f}/{(1-args.target_weight_a)*100:.0f} | "
        f"quanta A={args.slice_sec_a:.0f}s B={args.slice_sec_b:.0f}s",
        flush=True,
    )

    last_slice: dict[str, Any] | None = None
    while True:
        elapsed_total = prior_elapsed_sec + (time.monotonic() - t_run0)
        remaining = target_duration_sec - elapsed_total
        if remaining <= 45.0:
            print(f"[dispatcher] Target duration reached ({elapsed_total/3600:.2f}h); completing campaign cleanly.", flush=True)
            break

        which, quantum = choose_next_track(
            npu_sec_a=float(track_a.totals["npu_service_sec"]),
            npu_sec_b=float(track_b.totals["npu_service_sec"]),
            target_weight_a=args.target_weight_a,
            track_b_has_work=track_b.has_remaining_work(),
            remaining_wall_sec=remaining,
            slice_sec_a=args.slice_sec_a,
            slice_sec_b=args.slice_sec_b,
        )
        slice_index += 1
        print(
            f"\n[dispatcher] === SLICE #{slice_index} | Track {which} | quantum={quantum:.0f}s | "
            f"elapsed={elapsed_total/3600:.2f}/{args.duration_hours:.2f}h ===",
            flush=True,
        )

        if which == "A":
            last_slice = track_a.run_slice(budget_npu_sec=quantum)
        else:
            last_slice = track_b.run_slice(budget_npu_sec=quantum)

        gpu_chk = assert_zero_gpu_usage(check_nvidia_smi=True)
        elapsed_now = prior_elapsed_sec + (time.monotonic() - t_run0)

        # Persist atomic dispatcher state + heartbeat + slice event log
        st_obj = {
            "schema_version": "npu_overnight_01.dispatcher_state.v1",
            "started_utc": started_utc,
            "updated_utc": utc_now_iso(),
            "elapsed_wall_sec": round(elapsed_now, 2),
            "slice_index": slice_index,
            "wait_for_external_pid": wait_info,
            "track_a": track_a.get_state(),
            "track_b": track_b.get_state(),
        }
        atomic_write_json(state_path, st_obj, scrub=True)

        hb = build_heartbeat(
            campaign_id="NPU-OVERNIGHT-01",
            started_utc=started_utc,
            campaign_elapsed_sec=elapsed_now,
            target_duration_sec=target_duration_sec,
            slice_index=slice_index,
            last_slice=last_slice,
            track_a=track_a,
            track_b=track_b,
            watchdog=watchdog,
            firewall=firewall,
            gpu_check=gpu_chk,
            status="RUNNING",
        )
        atomic_write_json(hb_path, hb, scrub=True)
        append_jsonl_fsync(
            events_path,
            {
                "slice_index": slice_index,
                "utc": utc_now_iso(),
                "elapsed_wall_sec": round(elapsed_now, 2),
                "npu_split_a_pct": hb["npu_service_split"]["actual_track_a_pct"],
                "npu_split_b_pct": hb["npu_service_split"]["actual_track_b_pct"],
                "ram_avail_gb": hb["resources"]["host_ram_available_now_gb"],
                "ram_hwm_gb": hb["resources"]["host_ram_used_high_water_mark_gb"],
                "disk_free_gb": hb["resources"]["disk_free_now_gb"],
                **last_slice,
            },
            scrub=True,
        )

        # If disk guard tripped on Track A, stop gracefully only if Track B is also done
        if str(last_slice.get("stop_reason", "")).startswith("disk_guard") and not track_b.has_remaining_work():
            print("[dispatcher] Disk guard reached and Track B finished; ending cleanly.", flush=True)
            break

    # ---------------- FINAL AGGREGATION & HEARTBEAT RECEIPT ----------------
    elapsed_final = prior_elapsed_sec + (time.monotonic() - t_run0)
    gpu_final = assert_zero_gpu_usage(check_nvidia_smi=True)
    hb_final = build_heartbeat(
        campaign_id="NPU-OVERNIGHT-01",
        started_utc=started_utc,
        campaign_elapsed_sec=elapsed_final,
        target_duration_sec=target_duration_sec,
        slice_index=slice_index,
        last_slice=last_slice,
        track_a=track_a,
        track_b=track_b,
        watchdog=watchdog,
        firewall=firewall,
        gpu_check=gpu_final,
        status="COMPLETED",
    )
    atomic_write_json(hb_path, hb_final, scrub=True)
    atomic_write_json(state_dir / "heartbeat_final.json", hb_final, scrub=True)
    atomic_write_json(state_dir / "sealed_reserve_audit.json", firewall.summary(), scrub=True)
    dg_summary = track_b.aggregate_results()
    atomic_write_json(state_dir / "track_b_dg_qual_deltas.json", dg_summary, scrub=True)
    print(
        f"[dispatcher] CAMPAIGN COMPLETED | wall={elapsed_final/3600:.2f}h | "
        f"NPU split A={hb_final['npu_service_split']['actual_track_a_pct']}% "
        f"B={hb_final['npu_service_split']['actual_track_b_pct']}% | "
        f"TrackA visits={hb_final['track_a_foundry']['complete_visits']:,} "
        f"causal={hb_final['track_a_foundry']['causal_labels']:,} | "
        f"TrackB items={hb_final['track_b_datagoblin']['items_evaluated']} | "
        f"RAM_HWM={hb_final['resources']['host_ram_used_high_water_mark_gb']}GB | GPU=0 MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
