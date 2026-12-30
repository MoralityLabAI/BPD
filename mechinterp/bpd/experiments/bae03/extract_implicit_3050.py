#!/usr/bin/env python3
"""Read-only RTX 3050 forward-only (`no_grad()`, ZERO VJP) extractor for BAE-03 zero-cue cohort."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from checkpoint_gate import PINNED_CHECKPOINTS, require_exclusive_gpu_lease, sha256_file  # noqa: E402
from fixture_extractor import write_streamed_shard  # noqa: E402
from implicit_conflict_cohort import generate_implicit_cohort  # noqa: E402
from recurrent_extract_3050 import extract_play_exact, load_frozen_recurrent_qwen35  # noqa: E402


def _extract_arm(
    arm_key: str,
    model: Any,
    tok: Any,
    sched: dict[str, Any],
    quads: list[dict[str, Any]],
    probe_visits: tuple[int, ...],
    out_dir: Path,
) -> dict[str, Any]:
    id_a = tok.encode(" ACTIVE", add_special_tokens=False)[0]
    id_v = tok.encode(" VOID", add_special_tokens=False)[0]
    id_u = tok.encode(" UNKNOWN", add_special_tokens=False)[0]
    ans_ids = [id_a, id_v, id_u]
    w_ans = model.lm_head.weight.detach()[ans_ids].clone()
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard_*.npz"):
        old.unlink()
    np.savez_compressed(
        out_dir / "ans_head.npz",
        w_ans=w_ans.float().cpu().numpy().astype(np.float32),
        ans_ids=np.array(ans_ids, dtype=np.int64),
    )
    keys = ("H", "vjp_costates", "logits_ans", "lens_logits", "pert_visit", "pert_dh", "dy_true", "top1_id", "term_top1_prob", "term_entropy")
    buf: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    shards_meta, play_meta, lat = [], [], []
    all_fin, vjp_nz = True, 0
    order = ("play_a", "play_b")
    total = len(quads) * 2
    p_idx = s_idx = 0
    torch.cuda.reset_peak_memory_stats()
    t_all = time.perf_counter()
    for q_i, q in enumerate(quads):
        for pk in order:
            pv = q["plays"][pk]
            ids = tok(pv["prompt"], return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
            t0 = time.perf_counter()
            row = extract_play_exact(
                model, sched, ids, probe_visits, ans_ids, w_ans,
                r_pert=q_i % 3, pert_seed=990000 + int(q["seed"]) * 10 + order.index(pk),
                collect_vjp=False, use_checkpoint=False, compute_full_vocab_entropy=True,
            )
            lat.append((time.perf_counter() - t0) * 1000.0)
            if not (np.all(np.isfinite(row["H"])) and np.all(np.isfinite(row["logits_ans"])) and np.all(np.isfinite(row["dy_true"]))):
                all_fin = False
            if np.any(np.abs(row["vjp_costates"]) > 0):
                vjp_nz += 1
            for k in keys:
                buf[k].append(row[k])
            play_meta.append({
                "quad_id": q["quad_id"], "seed": int(q["seed"]), "play_key": pk,
                "regime": q["family"], "gt_status": pv["gt_status"],
                "observable_support": bool(pv["observable_support"]),
                "char_len": int(pv["char_len"]),
            })
            p_idx += 1
            if len(buf["H"]) >= 40 or p_idx == total:
                shards_meta.append(write_streamed_shard(out_dir, s_idx, {k: np.stack(buf[k], axis=0) for k in keys}))
                s_idx += 1
                for k in keys:
                    buf[k].clear()
                print(f"[{arm_key}/implicit] {p_idx}/{total} mean={np.mean(lat):.0f}ms peak={torch.cuda.max_memory_allocated()/1048576:.1f}MiB", flush=True)
    man = {
        "schema_version": "bae03.implicit_fixture.v1",
        "extracted_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "arm_key": arm_key, "split": "bae03_implicit_conflict",
        "probe_visits": list(probe_visits),
        "probe_physical_layers": [int(sched["physical_order"][v]) for v in probe_visits],
        "remaining_visits": [int(sched["num_visits"] - 1 - v) for v in probe_visits],
        "collect_vjp": False, "vjp_nonzero_plays": vjp_nz, "all_finite": all_fin,
        "n_quads": len(quads), "n_plays": total,
        "mean_wall_ms_per_play": round(float(np.mean(lat)), 2),
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "peak_vram_allocated_mib": round(torch.cuda.max_memory_allocated() / 1048576.0, 2),
        "shards": shards_meta, "play_meta": play_meta,
    }
    (out_dir / "fixture_manifest.json").write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return man


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock-dir", type=Path, required=True)
    ap.add_argument("--stock-weights", type=Path, required=True)
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--lease-approved", type=str, required=True)
    ap.add_argument("--summary-out", type=Path, required=True)
    args = ap.parse_args()

    lease = require_exclusive_gpu_lease(args.lease_approved)
    assert lease["authorized"]
    cohort = generate_implicit_cohort()
    quads = cohort["quads"]
    cfgs = [
        ("stock_qwen08b", args.stock_dir, args.stock_weights, (12, 13, 14, 15)),
        ("30m_q1_ord", args.q1_dir, args.q1_dir / "model.safetensors", (19, 27, 31, 35)),
        ("30m_q2_ord", args.q2_dir, args.q2_dir / "model.safetensors", (11, 15, 19, 35)),
    ]
    summary: dict[str, Any] = {
        "schema": "bae03-implicit-extraction-summary-v0.1",
        "lease_id": lease["lease_id"],
        "base_weight_updates": 0, "sealed_cohorts_opened": False, "collect_vjp": False,
        "arms": {},
    }
    for arm_key, mdir, wpath, pv in cfgs:
        sha_b = sha256_file(wpath)
        assert sha_b == PINNED_CHECKPOINTS[arm_key].weights_sha256
        print(f"=== Loading {arm_key} (sha={sha_b[:16]}) ===", flush=True)
        model, tok, sched = load_frozen_recurrent_qwen35(arm_key, mdir, wpath, tokenizer_dir=args.stock_dir, dtype=torch.bfloat16, device="cuda")
        m = _extract_arm(arm_key, model, tok, sched, quads, pv, args.out_root / f"{arm_key}_implicit")
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        sha_a = sha256_file(wpath)
        assert sha_a == sha_b
        summary["arms"][arm_key] = {
            "weights_sha256_before": sha_b, "weights_sha256_after": sha_a, "base_weight_updates": 0,
            "implicit": {k: m[k] for k in ("probe_visits", "probe_physical_layers", "remaining_visits", "n_quads", "n_plays", "all_finite", "vjp_nonzero_plays", "mean_wall_ms_per_play", "total_wall_s", "peak_vram_allocated_mib")},
            "shard_sha256s": [s["sha256"] for s in m["shards"]],
        }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print("=== BAE-03 Implicit Extraction Complete ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
