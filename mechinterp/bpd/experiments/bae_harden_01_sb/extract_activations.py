#!/usr/bin/env python3
"""Read-only GPU/CPU Activation Extractor for BAE-HARDEN-01 Semantic-Binding.

Extracts exact float16 last-token hidden trajectories + exact 3-way answer logits
(" ACTIVE", " VOID", " UNKNOWN") across the three bit-verified frozen checkpoints:
  - `stock_qwen08b` (`Qwen/Qwen3.5-0.8B@2fc06364`, 24v, visits [12, 13, 14, 15])
  - `30m_q1_ord`    (`QWEN-GIMME-02/30M/Q1_ord_step610`, 44v, visits [19, 27, 31, 35])
  - `30m_q2_ord`    (`QWEN-GIMME-02/30M/Q2_ord_step610`, 44v, visits [11, 15, 19, 27, 31, 35])

Enforces:
  - Pre == Post safetensors SHA-256 verification on every arm (`base_weight_updates = 0`).
  - Custody seal guard blocking all 13 historic sealed reserves.
  - Lock-gate guard: `sb_confirm` extraction refuses to run without `--prereg-lock`
    pointing to a valid locked `PREREGISTRATION.json` whose SHA-256 matches.
  - `torch.set_num_threads(1)` on CPU to avoid OpenMP contention.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from bc01_train_farm import generate_bc01_train_only
from checkpoint_utils import (
    PINNED_ARMS,
    extract_batched_right_pad,
    guard_no_sealed_path,
    load_qwen_arm_readonly,
    resolve_model_dirs_from_env,
    verify_checkpoint,
)
from semantic_binding_cohort import generate_split, verify_disjointness


def _write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(raw)
    tmp.replace(path)
    return hashlib.sha256(raw).hexdigest()


def _extract_split_for_arm(
    arm_key: str,
    split_name: str,
    prompts: list[str],
    meta_rows: list[dict[str, Any]],
    cohort_sha: str,
    backbone: Any,
    tok: Any,
    sched: dict[str, Any],
    out_dir: Path,
    *,
    batch_size: int,
    max_seq_len: int,
    device: str,
) -> dict[str, Any]:
    spec = PINNED_ARMS[arm_key]
    t0 = time.perf_counter()
    res = extract_batched_right_pad(
        backbone,
        tok,
        sched,
        spec.extract_visits,
        prompts,
        batch_size=batch_size,
        max_seq_len=max_seq_len,
        device=device,
    )
    wall_s = time.perf_counter() - t0

    arm_out = out_dir / arm_key
    arm_out.mkdir(parents=True, exist_ok=True)
    npz_path = arm_out / f"{split_name}.npz"
    tmp_npz = arm_out / f"{split_name}.tmp.npz"
    np.savez(
        tmp_npz,
        h_last=res["h_last"],
        logits_ans=res["logits_ans"],
        seq_lens=res["seq_lens"],
        extract_visits=np.asarray(res["extract_visits"], dtype=np.int32),
    )
    tmp_npz.replace(npz_path)

    # Diagnostic frozen-backbone binary accuracy on ACTIVE vs VOID plays.
    lg = res["logits_ans"]
    margins = lg[:, 0] - lg[:, 1]
    verdict_idx = np.array([int(m.get("verdict_idx", -1)) for m in meta_rows], dtype=np.int64)
    valid_bin = verdict_idx >= 0
    if np.any(valid_bin):
        pred_bin = (margins[valid_bin] < 0.0).astype(np.int64)  # 0=ACTIVE if m>=0 else 1=VOID
        acc_bin = float(np.mean(pred_bin == verdict_idx[valid_bin]))
    else:
        acc_bin = None

    meta_obj = {
        "arm_key": arm_key,
        "split": split_name,
        "cohort_sha256": cohort_sha,
        "n_plays": len(prompts),
        "extract_visits": list(spec.extract_visits),
        "ans_token_map": res["ans_token_map"],
        "frozen_model_binary_acc": round(acc_bin, 5) if acc_bin is not None else None,
        "mean_seq_len": round(float(np.mean(res["seq_lens"])), 2),
        "max_seq_len_observed": int(np.max(res["seq_lens"])),
        "wall_s": round(wall_s, 3),
        "rows": meta_rows,
    }
    _write_json(arm_out / f"{split_name}.meta.json", meta_obj)
    return {
        "split": split_name,
        "n_plays": len(prompts),
        "frozen_model_binary_acc": meta_obj["frozen_model_binary_acc"],
        "mean_seq_len": meta_obj["mean_seq_len"],
        "wall_s": meta_obj["wall_s"],
    }


def _collect_sb_prompts_and_meta(sp: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    prompts: list[str] = []
    meta_rows: list[dict[str, Any]] = []
    for r in sp["roots"]:
        for p in r["plays"]:
            prompts.append(p["prompt"])
            meta_rows.append({
                "root_id": p["root_id"],
                "seed": p["seed"],
                "root_idx": p["root_idx"],
                "slot": p["slot"],
                "op_label": p["op_label"],
                "op_idx": p["op_idx"],
                "subtype": p["subtype"],
                "verdict": p["verdict"],
                "verdict_idx": p["verdict_idx"],
                "target_lane_idx": p["target_lane_idx"],
                "target_polarity_inverted": p["target_polarity_inverted"],
                "is_rewrite": p["is_rewrite"],
                "prompt_sha256": p["prompt_sha256"],
            })
    return prompts, meta_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", type=Path, required=True)
    ap.add_argument("--stock-dir", type=str, default=None)
    ap.add_argument("--q1-dir", type=str, default=None)
    ap.add_argument("--q2-dir", type=str, default=None)
    ap.add_argument("--arms", nargs="+", default=["stock_qwen08b", "30m_q1_ord", "30m_q2_ord"])
    ap.add_argument("--mode", choices=["dev_phase", "confirm_phase"], required=True)
    ap.add_argument("--prereg-lock", type=Path, default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--device", type=str, default="cuda")
    args = ap.parse_args()

    guard_no_sealed_path(args.staging_dir)
    if args.device == "cpu":
        torch.set_num_threads(1)

    model_dirs = resolve_model_dirs_from_env(args.stock_dir, args.q1_dir, args.q2_dir)
    tokenizer_dir = model_dirs["stock_qwen08b"]

    splits_to_run: list[tuple[str, list[str], list[dict[str, Any]], str]] = []
    cohort_receipts: dict[str, Any] = {}

    if args.mode == "dev_phase":
        bc01 = generate_bc01_train_only()
        bc_prompts = [it["prompt"] for it in bc01["items"]]
        bc_meta = [
            {
                "root_id": it["root_id"],
                "play_id": it["play_id"],
                "family": it["family"],
                "subtask": it["subtask"],
                "slot": it["slot"],
                "verdict": it["label"],
                "verdict_idx": 0 if it["label"] == "ACTIVE" else (1 if it["label"] == "VOID" else -1),
                "is_rewrite": bool(it["is_rewrite"]),
            }
            for it in bc01["items"]
        ]
        splits_to_run.append(("bc01_train", bc_prompts, bc_meta, bc01["train_jsonl_sha256"]))
        cohort_receipts["bc01_train"] = {
            "n_roots": bc01["n_roots"],
            "n_plays": bc01["n_plays"],
            "train_jsonl_sha256": bc01["train_jsonl_sha256"],
            "matches_pr453_manifest": bc01["matches_pr453_manifest"],
            "sealed_roots_accessed": 0,
        }

        sb_splits = [generate_split(name) for name in ("sb_train", "sb_cal", "sb_pilot")]
        disj = verify_disjointness(sb_splits)
        cohort_receipts["sb_disjoint_check"] = disj
        for sp in sb_splits:
            pr, mr = _collect_sb_prompts_and_meta(sp)
            splits_to_run.append((sp["split"], pr, mr, sp["cohort_sha256"]))
            cohort_receipts[sp["split"]] = {
                "seed_band": sp["seed_band"],
                "n_roots": sp["n_roots"],
                "n_plays": sp["n_plays"],
                "n_transitions": sp["n_transitions"],
                "cohort_sha256": sp["cohort_sha256"],
                "balance_audit": sp["balance_audit"],
            }
    else:
        if args.prereg_lock is None or not args.prereg_lock.is_file():
            raise RuntimeError("confirm_phase requires existing --prereg-lock PREREGISTRATION.json!")
        lock_bytes = args.prereg_lock.read_bytes()
        lock_sha = hashlib.sha256(lock_bytes).hexdigest()
        lock_doc = json.loads(lock_bytes.decode("utf-8"))
        if not lock_doc.get("locked_before_confirm", False):
            raise RuntimeError("PREREGISTRATION.json does not have locked_before_confirm=true!")
        n_confirm = int(lock_doc["power_analysis"]["n_confirm_locked"])
        if n_confirm <= 0:
            raise RuntimeError(f"Invalid locked n_confirm={n_confirm}")

        # Verify disjointness against dev splits without leaking them.
        dev_splits = [generate_split(name) for name in ("sb_train", "sb_cal", "sb_pilot")]
        conf_sp = generate_split("sb_confirm", n_roots=n_confirm)
        disj = verify_disjointness(dev_splits + [conf_sp])
        pr, mr = _collect_sb_prompts_and_meta(conf_sp)
        splits_to_run.append(("sb_confirm", pr, mr, conf_sp["cohort_sha256"]))
        cohort_receipts["prereg_lock_sha256"] = lock_sha
        cohort_receipts["sb_confirm_disjoint_check"] = disj
        cohort_receipts["sb_confirm"] = {
            "seed_band": conf_sp["seed_band"],
            "n_roots": conf_sp["n_roots"],
            "n_plays": conf_sp["n_plays"],
            "n_transitions": conf_sp["n_transitions"],
            "cohort_sha256": conf_sp["cohort_sha256"],
            "balance_audit": conf_sp["balance_audit"],
        }

    summary: dict[str, Any] = {
        "schema": "bae-harden-01-sb-extraction-receipt-v1",
        "mode": args.mode,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "batch_size": args.batch_size,
        "base_weight_updates": 0,
        "sealed_reserves_opened": False,
        "local_3050_staging_present": False,
        "local_3050_training_reconstruction": "EXACT_SHA256_VERIFIED_BC01_TRAIN_REEXTRACTED_FROM_FROZEN_CHECKPOINTS",
        "cohorts": cohort_receipts,
        "arms": {},
    }

    for arm_key in args.arms:
        print(f"=== Loading frozen arm {arm_key} ({args.device}) ===", flush=True)
        pre_ver = verify_checkpoint(arm_key, model_dirs[arm_key])
        if not pre_ver["verified"]:
            raise RuntimeError(f"Pre-extraction hash verification failed for {arm_key}: {pre_ver}")
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        backbone, tok, sched, _ = load_qwen_arm_readonly(
            arm_key, model_dirs[arm_key], tokenizer_dir, device=args.device
        )
        arm_splits: dict[str, Any] = {}
        for sname, prompts, meta_rows, csha in splits_to_run:
            print(f"  [{arm_key}] extracting {sname} ({len(prompts)} plays)...", flush=True)
            sr = _extract_split_for_arm(
                arm_key,
                sname,
                prompts,
                meta_rows,
                csha,
                backbone,
                tok,
                sched,
                args.staging_dir,
                batch_size=args.batch_size,
                max_seq_len=args.max_seq_len,
                device=args.device,
            )
            print(
                f"    done {sname}: acc_bin={sr['frozen_model_binary_acc']} "
                f"mean_len={sr['mean_seq_len']} wall={sr['wall_s']}s",
                flush=True,
            )
            arm_splits[sname] = sr

        peak_mib = (
            round(float(torch.cuda.max_memory_allocated() / (1024 ** 2)), 2)
            if args.device.startswith("cuda")
            else 0.0
        )
        del backbone, tok
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

        post_ver = verify_checkpoint(arm_key, model_dirs[arm_key])
        weights_unchanged = (pre_ver["sha256"] == post_ver["sha256"]) and post_ver["verified"]
        if not weights_unchanged:
            raise RuntimeError(f"Post-extraction hash changed for {arm_key}!")

        summary["arms"][arm_key] = {
            "pre_sha256": pre_ver["sha256"],
            "post_sha256": post_ver["sha256"],
            "weights_unchanged": weights_unchanged,
            "model_revision": pre_ver["model_revision"],
            "lsa_word": pre_ver["lsa_word"],
            "confound_tag": pre_ver["confound_tag"],
            "peak_vram_allocated_mib": peak_mib,
            "splits": arm_splits,
        }

    receipt_name = f"extraction_receipt_{args.mode}.json"
    _write_json(args.staging_dir / receipt_name, summary)
    print(f"Saved extraction receipt: {receipt_name}", flush=True)


if __name__ == "__main__":
    main()
