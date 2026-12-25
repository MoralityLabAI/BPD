"""Bounded local BF16 GPU collection runner for NIETZSCHE-KEY-01.

Always invoked via `vramorama run --vram 3500M --owner nietzsche-key-01 ...`.
Verifies frozen BF16 checkpoint custody before and after, executes Stage-0 determinism
qualification on `qualify_12`, and collects read-only P2 R5^4 C7 activation snapshots +
verified behavioral outcomes on `cal_96`, `dev_seen_72`, and `dev_unseen_72`.

Strictly refuses to touch `confirm_seen_72` or `confirm_unseen_72` unless explicitly
authorized via `--unlock-confirmation` AND a verified passing dev gate receipt.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from .basil_readonly import (
    checkpoint_param_digest,
    derive_root_seed,
    generate_root_traced,
    import_basil_core,
    load_basil_low_ram,
    run_determinism_qualification,
)
from .run_prepare_cpu import file_sha256
from .workload import OracleRoot


def load_split_jsonl(path: Path) -> list[OracleRoot]:
    rows: list[OracleRoot] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        d.pop("prompt_aligned_tokens", None)
        rows.append(OracleRoot(**d))
    return rows


def collect_split(
    inf,
    basil_model_mod,
    split_name: str,
    roots: list[OracleRoot],
    *,
    seed_base: int,
    max_new_tokens: int,
    out_dir: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(inf.device)

    records_public: list[dict[str, Any]] = []
    records_local: list[dict[str, Any]] = []
    pl_list, pm_list, db_list = [], [], []

    for i, root in enumerate(roots):
        rs = derive_root_seed(seed_base, root.root_id)
        rec, arrs = generate_root_traced(
            inf, basil_model_mod, root, root_seed=rs, max_new_tokens=max_new_tokens, think=False, trace=True
        )
        assert arrs is not None
        local_text = rec.pop("_local_only_text")
        records_public.append(rec)
        records_local.append({"root_id": root.root_id, "family": root.family, "gold": root.gold_answer, "text": local_text})
        pl_list.append(arrs["prefill_last"])
        pm_list.append(arrs["prefill_mean"])
        db_list.append(arrs["diff_block_mean"])
        if (i + 1) % 24 == 0 or (i + 1) == len(roots):
            acc_so_far = sum(int(r["verification"]["correct"]) for r in records_public)
            print(
                f"[{split_name}] {i+1:3d}/{len(roots)} | acc={acc_so_far}/{i+1} ({100.0*acc_so_far/(i+1):.1f}%) "
                f"| elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / f"{split_name}_activations.npz",
        prefill_last=np.stack(pl_list, axis=0),
        prefill_mean=np.stack(pm_list, axis=0),
        diff_block_mean=np.stack(db_list, axis=0),
    )
    (out_dir / f"{split_name}_records.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=True) for r in records_public) + "\n",
        encoding="utf-8",
    )
    # Quarantined locally (excluded from public Git per undeclared upstream Basil SPDX license)
    (out_dir / f"local_only_{split_name}_texts.jsonl").write_text(
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=True) for r in records_local) + "\n",
        encoding="utf-8",
    )

    peak_alloc = round(torch.cuda.max_memory_allocated(inf.device) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    peak_res = round(torch.cuda.max_memory_reserved(inf.device) / (1024**2), 2) if torch.cuda.is_available() else 0.0
    rss_mib = round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    n_correct = sum(int(r["verification"]["correct"]) for r in records_public)
    n_boxed = sum(int(r["verification"]["boxed_present"]) for r in records_public)
    n_degen = sum(int(r["verification"]["degenerate_loop"]) for r in records_public)
    return {
        "split": split_name,
        "n_roots": len(roots),
        "n_correct": n_correct,
        "verified_accuracy": round(n_correct / len(roots), 6),
        "boxed_rate": round(n_boxed / len(roots), 6),
        "degenerate_loop_rate": round(n_degen / len(roots), 6),
        "wall_seconds": round(time.perf_counter() - t0, 3),
        "mean_ms_per_root": round(float(np.mean([r["elapsed_ms"] for r in records_public])), 3),
        "peak_vram_allocated_mib": peak_alloc,
        "peak_vram_reserved_mib": peak_res,
        "process_rss_mib": rss_mib,
        "records_sha256": file_sha256(out_dir / f"{split_name}_records.jsonl"),
        "activations_npz_sha256": file_sha256(out_dir / f"{split_name}_activations.npz"),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--basil-src", type=Path, required=True)
    p.add_argument("--phase", choices=("dev", "confirm"), default="dev")
    p.add_argument("--unlock-confirmation", action="store_true")
    args = p.parse_args()

    prereg = json.loads((args.study_dir / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    if args.phase == "confirm":
        if not args.unlock_confirmation:
            raise SystemExit("REFUSED: confirmation split is sealed; pass --unlock-confirmation only after dev gate passes.")
        gate_path = args.study_dir / "receipts" / "bae_feasibility_verdict.json"
        if not gate_path.is_file():
            raise SystemExit("REFUSED: dev verdict receipt missing.")
        verdict_obj = json.loads(gate_path.read_text(encoding="utf-8"))
        if not verdict_obj.get("unlock_confirmation_authorized", False):
            raise SystemExit(
                f"REFUSED: dev stopping rule triggered ({verdict_obj.get('verdict')}); confirmation remains SEALED."
            )

    t_all = time.perf_counter()
    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[NIETZSCHE-KEY-01] Starting bounded BF16 GPU run phase={args.phase} on device={device_str}", flush=True)
    if device_str == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)} | VRAMORAMA_LEASE={os.environ.get('VRAMORAMA_LEASE', 'none')}", flush=True)

    # Pre-run file custody check
    pre_file_sha = file_sha256(args.ckpt_dir / "model.safetensors")
    expected_sha = prereg["provenance"]["checkpoint_files"]["model.safetensors"]["sha256"]
    assert pre_file_sha == expected_sha, f"Checkpoint SHA mismatch: {pre_file_sha} != {expected_sha}"

    basil_model_mod, _, basil_fmt_mod = import_basil_core(args.basil_src)
    t_load = time.perf_counter()
    inf = load_basil_low_ram(basil_model_mod, basil_fmt_mod, args.ckpt_dir, device=device_str)
    load_s = time.perf_counter() - t_load
    pre_mem_digest = checkpoint_param_digest(inf.model)
    assert pre_mem_digest["weight_sharing_verified"], "Failed P2 R5^4 C7 weight-sharing verification!"
    assert pre_mem_digest["total_params"] == 1_000_251_648
    print(
        f"  Loaded official frozen BF16 Basil-1B in {load_s:.2f}s | params={pre_mem_digest['total_params']:,} "
        f"| schedule={pre_mem_digest['schedule_len']} | sharing={pre_mem_digest['weight_sharing_verified']}",
        flush=True,
    )

    splits_dir = args.work_dir / "splits"
    captures_dir = args.work_dir / "captures"
    receipts_dir = args.study_dir / "receipts"
    captures_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    seed_base = int(prereg["inference_protocol"]["seed_base"])
    seed_b_offset = int(prereg["inference_protocol"]["seed_b_offset"])
    max_new = int(prereg["inference_protocol"]["max_new_tokens"])

    split_summaries: dict[str, Any] = {}
    if args.phase == "dev":
        # Stage 0: Determinism Qualification on qualify_12
        print("[Stage 0] Running Q1-Q4 determinism & overhead qualification on qualify_12...", flush=True)
        q_roots = load_split_jsonl(splits_dir / "qualify_12.jsonl")
        det_receipt, seed_pair_arrs = run_determinism_qualification(
            inf, basil_model_mod, q_roots, seed_base=seed_base, seed_b_offset=seed_b_offset, max_new_tokens=max_new
        )
        (receipts_dir / "determinism_qualification.json").write_text(
            json.dumps(det_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        np.savez(
            captures_dir / "qualify_12_seed_pairs.npz",
            seed_a_prefill_last=seed_pair_arrs["seed_a"]["prefill_last"],
            seed_a_prefill_mean=seed_pair_arrs["seed_a"]["prefill_mean"],
            seed_a_diff_block_mean=seed_pair_arrs["seed_a"]["diff_block_mean"],
            seed_b_prefill_last=seed_pair_arrs["seed_b"]["prefill_last"],
            seed_b_prefill_mean=seed_pair_arrs["seed_b"]["prefill_mean"],
            seed_b_diff_block_mean=seed_pair_arrs["seed_b"]["diff_block_mean"],
        )
        print(
            f"  [Stage 0 DONE] Q1_pass={det_receipt['Q1_repeat_bs1_same_seed']['passed']} "
            f"Q4_parity={det_receipt['Q4_upstream_parity_and_overhead']['parity_passed']} "
            f"P0_KL={det_receipt['Q4_upstream_parity_and_overhead']['prompt_conditioning_p0_kl']:.4f} "
            f"qualify_acc={det_receipt['Q2_seed_a_vs_seed_b_bs1']['seed_a_correct']}/12 "
            f"overhead={det_receipt['Q4_upstream_parity_and_overhead']['capture_overhead_pct']:.1f}%",
            flush=True,
        )
        assert det_receipt["Q1_repeat_bs1_same_seed"]["passed"], "Determinism Q1 gate FAILED!"
        assert det_receipt["Q4_upstream_parity_and_overhead"]["parity_passed"], "Parity/P0_KL Q4 gate FAILED!"

        for sname in ("cal_96", "dev_seen_72", "dev_unseen_72"):
            roots = load_split_jsonl(splits_dir / f"{sname}.jsonl")
            rec_f = captures_dir / f"{sname}_records.jsonl"
            npz_f = captures_dir / f"{sname}_activations.npz"
            if rec_f.is_file() and npz_f.is_file():
                existing_recs = [json.loads(ln) for ln in rec_f.read_text(encoding="utf-8").splitlines() if ln.strip()]
                if len(existing_recs) == len(roots):
                    print(f"[{sname}] Resuming from verified existing capture ({len(roots)} roots).", flush=True)
                    n_ok = sum(int(r["verification"]["correct"]) for r in existing_recs)
                    split_summaries[sname] = {
                        "split": sname,
                        "n_roots": len(roots),
                        "n_correct": n_ok,
                        "verified_accuracy": round(n_ok / len(roots), 6),
                        "resumed": True,
                        "records_sha256": file_sha256(rec_f),
                        "activations_npz_sha256": file_sha256(npz_f),
                    }
                    continue
            split_summaries[sname] = collect_split(
                inf, basil_model_mod, sname, roots,
                seed_base=seed_base, max_new_tokens=max_new, out_dir=captures_dir,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        for sname in ("confirm_seen_72", "confirm_unseen_72"):
            roots = load_split_jsonl(splits_dir / f"{sname}.jsonl")
            split_summaries[sname] = collect_split(
                inf, basil_model_mod, sname, roots,
                seed_base=seed_base, max_new_tokens=max_new, out_dir=captures_dir,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Post-run immutability verification
    post_mem_digest = checkpoint_param_digest(inf.model)
    post_file_sha = file_sha256(args.ckpt_dir / "model.safetensors")
    assert post_mem_digest["param_memory_sha256"] == pre_mem_digest["param_memory_sha256"], "Weight mutation detected!"
    assert post_file_sha == pre_file_sha, "Checkpoint file modified!"

    custody_receipt = {
        "schema": "NIETZSCHE-KEY-01-COLLECTION-CUSTODY/v1",
        "phase": args.phase,
        "completed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": device_str,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch_version": torch.__version__,
        "vramorama_lease": os.environ.get("VRAMORAMA_LEASE", None),
        "vramorama_owner": os.environ.get("VRAMORAMA_OWNER", None),
        "model_load_seconds": round(load_s, 3),
        "total_wall_seconds": round(time.perf_counter() - t_all, 3),
        "checkpoint_file_sha256_pre": pre_file_sha,
        "checkpoint_file_sha256_post": post_file_sha,
        "checkpoint_param_memory_sha256_pre": pre_mem_digest["param_memory_sha256"],
        "checkpoint_param_memory_sha256_post": post_mem_digest["param_memory_sha256"],
        "checkpoint_untouched_verified": True,
        "weight_sharing_verified": pre_mem_digest["weight_sharing_verified"],
        "total_params": pre_mem_digest["total_params"],
        "param_dtypes": pre_mem_digest["param_dtypes"],
        "schedule_len": pre_mem_digest["schedule_len"],
        "steering_or_latent_comm_performed": False,
        "confirmation_splits_touched": bool(args.phase == "confirm"),
        "split_summaries": split_summaries,
    }
    out_cust = receipts_dir / (
        "collection_custody_dev.json" if args.phase == "dev" else "collection_custody_confirm.json"
    )
    out_cust.write_text(json.dumps(custody_receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[NIETZSCHE-KEY-01] Phase={args.phase} complete in {custody_receipt['total_wall_seconds']:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
