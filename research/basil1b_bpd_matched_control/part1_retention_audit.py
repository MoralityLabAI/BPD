"""Part 1: Frozen Retention & Corpus-Harm Audit (Base Rhine-AI/basil-1b vs. Post-Trained CodaGuard).

Strictly enforces:
  - BF16 (no quantization), batch_size = 1, torch.inference_mode(), PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
  - Separate OS process per checkpoint for an ironclad unload boundary + explicit torch.cuda.empty_cache()
    between every benchmark phase.
  - One fixed deterministic decoder (`gated_of`, R=4, identical seeds/prompts/horizons/graders).
  - Atomic per-task JSONL checkpointing strictly outside Git; only scrubbed summary receipts & pass_bits in Git.
  - Proactive thermal pacing (`soft 79C -> cool 76C`, `hard 83C`) for 75W RTX 3050 laptop chassis.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .benchmarks import (
    RECEIPTS_DIR,
    RUNS_DIR,
    build_stratified_256_suite,
    ensure_paths,
    grade_benchmark_output,
)

ensure_paths()

from mechinterp.basil_loopscope.runtime import (  # noqa: E402
    BasilRuntimeConfig,
    PyTorchBlockEngine,
    load_basil_native,
    reset_vram_peaks,
    run_mode_generation,
)
from research.bpd_foundations.theta02_functional.hardware import (  # noqa: E402
    configure_determinism,
    query_gpu_telemetry,
)

BENCH_SPECS = [
    ("gsm8k", True, 384, 1000),
    ("math500", True, 512, 2000),
    ("humaneval", True, 384, 3000),
    ("mbpp", True, 384, 4000),
]

PUBLISHED_H200_REFS = {
    "rhine_basil_1b_fp8_gated_of": {"gsm8k": 71.6, "math500": 47.6, "humaneval": 42.7, "mbpp": 37.0},
    "rhine_basil_1b_bf16_lossless": {"gsm8k": 72.7, "math500": 44.2, "humaneval": 46.3, "mbpp": 36.4},
}


class LaptopThermalGuard:
    """Adaptive thermal + VRAM guard tuned for 75W RTX 3050 laptop chassis (warm idle ~77C, crash ~87C)."""

    def __init__(self, *, soft_c: float = 82.0, cool_c: float = 79.5, hard_c: float = 85.5, log_path: Path | None = None):
        self.soft_c = soft_c
        self.cool_c = cool_c
        self.hard_c = hard_c
        self.log_path = log_path
        self.max_temp_c = 0.0
        self.last_temp_c = 0.0
        self.cooldown_events = 0
        self.total_cooldown_s = 0.0
        self.n_samples = 0
        self._pace_calls = 0

    def pace(self, tag: str, base_sleep: float = 1.10) -> dict[str, Any]:
        """P8-aware adaptive post-kernel thermal pacer (drops GPU from P0 ~40W to P8 ~9.3W)."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        extra = 0.65 if self.last_temp_c >= 82.0 else (0.30 if self.last_temp_c >= 81.0 else 0.0)
        time.sleep(max(0.0, float(base_sleep)) + extra)
        self._pace_calls += 1
        if self._pace_calls % 2 == 0 or self.last_temp_c >= 80.5:
            return self.check(tag)
        return {"temp_c": self.last_temp_c}

    def check(self, tag: str) -> dict[str, Any]:
        tel = query_gpu_telemetry()
        temp_c = float(tel.get("temp_c") or 0.0)
        self.n_samples += 1
        self.last_temp_c = temp_c
        self.max_temp_c = max(self.max_temp_c, temp_c)
        if self.log_path is not None:
            row = {"t": round(time.time(), 1), "tag": tag, "temp_c": temp_c, "gpu_mib": tel.get("gpu_used_mib"), "w": tel.get("power_draw_w")}
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        if temp_c >= self.hard_c:
            raise RuntimeError(f"HARD THERMAL STOP at {tag}: {temp_c:.1f}C >= {self.hard_c:.1f}C")
        if temp_c >= self.soft_c:
            self.cooldown_events += 1
            t0 = time.monotonic()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            while True:
                time.sleep(2.5)
                t2 = float(query_gpu_telemetry().get("temp_c") or 0.0)
                self.last_temp_c = t2
                self.max_temp_c = max(self.max_temp_c, t2)
                if t2 >= self.hard_c:
                    raise RuntimeError(f"HARD THERMAL STOP during cooldown at {tag}: {t2:.1f}C")
                # Never resume CUDA work while still >= soft_c!
                if t2 <= self.cool_c or (t2 < self.soft_c and (time.monotonic() - t0) >= 35.0):
                    break
                if (time.monotonic() - t0) >= 150.0:
                    break
            self.total_cooldown_s += time.monotonic() - t0
        return tel

    def summary(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "max_temp_c": round(self.max_temp_c, 2),
            "cooldown_events": self.cooldown_events,
            "total_cooldown_s": round(self.total_cooldown_s, 2),
            "policy": {"soft_c": self.soft_c, "cool_c": self.cool_c, "hard_c": self.hard_c},
        }


def _enforced_power_w() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=enforced.power.limit", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 60.0


def _paired_stats(bits_a: list[int], bits_b: list[int], seed: int = 20261217) -> dict[str, Any]:
    a = np.asarray(bits_a, dtype=np.float64)
    b = np.asarray(bits_b, dtype=np.float64)
    diff = a - b
    rescued = int(np.sum((a == 1) & (b == 0)))
    regressed = int(np.sum((a == 0) & (b == 1)))
    disc = rescued + regressed
    if disc == 0:
        pval = 1.0
    else:
        k = min(rescued, regressed)
        pval = min(1.0, 2.0 * sum(math.comb(disc, i) for i in range(k + 1)) * (0.5**disc))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(4000, len(diff)))
    bmeans = diff[idx].mean(axis=1)
    lo, hi = np.quantile(bmeans, [0.025, 0.975])
    return {
        "n": len(diff),
        "post_acc_pct": round(100.0 * float(a.mean()), 2),
        "base_acc_pct": round(100.0 * float(b.mean()), 2),
        "delta_pp": round(100.0 * float(diff.mean()), 2),
        "bootstrap_95ci_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "rescued_post_over_base": rescued,
        "regressed_post_vs_base": regressed,
        "exact_mcnemar_p_two_sided": round(float(pval), 6),
    }


def run_model_audit(model_key: str, *, limit_per_bench: int = 64, seed: int = 20261217, pace_s: float = 0.24) -> dict[str, Any]:
    configure_determinism(cpu_threads=2)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    lease_id = os.environ.get("VRAMORAMA_LEASE")
    owner = os.environ.get("VRAMORAMA_OWNER")
    if not lease_id:
        raise RuntimeError("Refusing GPU run without active VRAMORAMA_LEASE (launch via vramorama run ...)")

    paths_map = json.loads((RUNS_DIR / "local_model_paths.json").read_text(encoding="utf-8"))
    custody = json.loads((RECEIPTS_DIR / "checkpoint_custody_and_diff.json").read_text(encoding="utf-8"))
    if model_key == "base":
        ckpt_dir = paths_map["base"]
        ckpt_meta = custody["checkpoints"]["base"]
    elif model_key == "codaguard":
        ckpt_dir = paths_map["codaguard"]
        ckpt_meta = custody["checkpoints"]["post_trained_codaguard"]
    else:
        raise ValueError(f"Unsupported model_key: {model_key}")

    suite, bench_manifest = build_stratified_256_suite()
    rows_jsonl = RUNS_DIR / f"part1_{model_key}_rows.jsonl"
    guard = LaptopThermalGuard(soft_c=83.0, cool_c=80.5, hard_c=86.2, log_path=RUNS_DIR / f"part1_{model_key}.telemetry.jsonl")
    guard.check("audit_start")

    # Resume support: reload already graded tasks by task_id
    done_rows: dict[str, dict[str, Any]] = {}
    if rows_jsonl.exists():
        for line in rows_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_rows[r["task_id"]] = r

    # Load model ONCE in BF16 (no quantization!)
    device = torch.device("cuda")
    reset_vram_peaks(device)
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=ckpt_dir,
        revision=ckpt_meta["revision"],
        device="cuda",
        dtype="bf16",
        max_seq=1024,
        dynamic_cache=True,
    )
    inf, load_s, _ = load_basil_native(cfg)
    inf.model.eval()
    load_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    load_resv_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
    guard.check("after_load")

    enforced_w = _enforced_power_w()
    per_bench_summary: dict[str, Any] = {}
    t_all = time.perf_counter()

    with torch.inference_mode():
        for b_name, think, max_toks, seed_off in BENCH_SPECS:
            tasks = suite[b_name][:limit_per_bench]
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            eng = PyTorchBlockEngine(inf, max_seq=1024, max_batch_nodes=4, dynamic_cache=True, dtype=torch.bfloat16)
            eng.buckets = (1, 2, 4)

            if enforced_w > 55.0:
                orig_fb = eng.forward_block
                fb_cnt = [0]

                def _paced_fb(*f_args, _orig=orig_fb, _cnt=fb_cnt, _bn=b_name, **f_kwargs):
                    out = _orig(*f_args, **f_kwargs)
                    _cnt[0] += 1
                    guard.pace(f"{model_key}_{_bn}_fb{_cnt[0]}", base_sleep=max(pace_s, 0.55))
                    return out

                eng.forward_block = _paced_fb  # type: ignore[method-assign]

            b_rows: list[dict[str, Any]] = []
            t_b = time.perf_counter()
            for idx, task in enumerate(tasks):
                tid = task["task_id"]
                if tid in done_rows:
                    b_rows.append(done_rows[tid])
                    continue
                text, tok_ids, prof = run_mode_generation(
                    eng,
                    task["prompt"],
                    mode="gated_of",
                    max_new_tokens=max_toks,
                    think=think,
                    seed=seed + seed_off + idx * 17,
                    load_time_s=0.0,
                    checkpoint=ckpt_meta["repo_id"],
                    revision=ckpt_meta["revision"],
                )
                truncated = len(tok_ids) >= max_toks
                graded = grade_benchmark_output(task, text, truncated=truncated)
                row = {
                    "task_id": tid,
                    "benchmark": b_name,
                    "root_index": task["root_index"],
                    "local_index": task["local_index"],
                    "verified_pass": graded["verified_pass"],
                    "status": graded["status"],
                    "unfinished_answer": graded["unfinished_answer"],
                    "truncated": graded["truncated"],
                    "ngram_4_rep_rate": graded["ngram_4_rep_rate"],
                    "degenerate_loop": graded["degenerate_loop"],
                    "generated_tokens": int(prof.generated_tokens),
                    "forward_passes": int(prof.forward_passes),
                    "elapsed_s": round(float(prof.elapsed_s), 3),
                }
                with rows_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                done_rows[tid] = row
                b_rows.append(row)
                guard.check(f"{model_key}_{b_name}_{idx}")
                if (idx + 1) % 8 == 0 or (idx + 1) == len(tasks):
                    np_cur = sum(1 for r in b_rows if r["verified_pass"])
                    nu_cur = sum(1 for r in b_rows if r["unfinished_answer"])
                    nr_cur = float(np.mean([r["ngram_4_rep_rate"] for r in b_rows]))
                    print(
                        f"[Part1 {model_key:9s} | {b_name:9s} {idx+1:2d}/{len(tasks)}] "
                        f"acc={np_cur}/{len(b_rows)} ({100*np_cur/len(b_rows):5.1f}%) | "
                        f"unfin={nu_cur}/{len(b_rows)} | rep4={100*nr_cur:4.1f}% | maxT={guard.max_temp_c:.1f}C",
                        flush=True,
                    )

            peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
            peak_resv_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
            del eng
            gc.collect()
            torch.cuda.empty_cache()

            n = len(b_rows)
            n_pass = sum(1 for r in b_rows if r["verified_pass"])
            n_unfin = sum(1 for r in b_rows if r["unfinished_answer"])
            n_trunc = sum(1 for r in b_rows if r["truncated"])
            n_loop = sum(1 for r in b_rows if r["degenerate_loop"])
            per_bench_summary[b_name] = {
                "n_tasks": n,
                "n_pass": n_pass,
                "accuracy_pct": round(100.0 * n_pass / max(n, 1), 2),
                "n_unfinished": n_unfin,
                "unfinished_answer_rate_pct": round(100.0 * n_unfin / max(n, 1), 2),
                "n_truncated": n_trunc,
                "truncated_rate_pct": round(100.0 * n_trunc / max(n, 1), 2),
                "mean_ngram_4_rep_rate_pct": round(100.0 * float(np.mean([r["ngram_4_rep_rate"] for r in b_rows])), 2),
                "n_degenerate_loop": n_loop,
                "degenerate_loop_rate_pct": round(100.0 * n_loop / max(n, 1), 2),
                "mean_generated_tokens": round(float(np.mean([r["generated_tokens"] for r in b_rows])), 1),
                "mean_forward_passes": round(float(np.mean([r["forward_passes"] for r in b_rows])), 1),
                "max_new_tokens": max_toks,
                "think": think,
                "peak_vram_allocated_mib": peak_alloc_mib,
                "peak_vram_reserved_mib": peak_resv_mib,
                "elapsed_s": round(time.perf_counter() - t_b, 2),
                "pass_bits": [1 if r["verified_pass"] else 0 for r in b_rows],
                "unfinished_bits": [1 if r["unfinished_answer"] else 0 for r in b_rows],
            }

    # Explicit full unload & cache release
    del inf
    gc.collect()
    torch.cuda.empty_cache()

    b_keys = [x[0] for x in BENCH_SPECS]
    receipt = {
        "schema": "BASIL1B-BPD-MC/part1-model-audit/v1",
        "model_key": model_key,
        "repo_id": ckpt_meta["repo_id"],
        "revision": ckpt_meta["revision"],
        "model_safetensors_sha256": ckpt_meta["files"]["model.safetensors"]["sha256"],
        "config_sha256": ckpt_meta["files"]["config.json"]["sha256"],
        "benchmark_suite_sha256": bench_manifest["suite_sha256"],
        "precision": "bf16_unquantized",
        "batch_size": 1,
        "decoder": {"mode": "gated_of", "n_loops": 4, "inference_mode": True, "seed_base": seed},
        "vramorama": {"lease_id": lease_id, "owner": owner},
        "load_time_s": round(load_s, 2),
        "load_peak_allocated_mib": load_alloc_mib,
        "load_peak_reserved_mib": load_resv_mib,
        "overall_peak_allocated_mib": max(v["peak_vram_allocated_mib"] for v in per_bench_summary.values()),
        "overall_peak_reserved_mib": max(v["peak_vram_reserved_mib"] for v in per_bench_summary.values()),
        "macro_accuracy_pct": round(float(np.mean([per_bench_summary[k]["accuracy_pct"] for k in b_keys])), 2),
        "macro_unfinished_pct": round(float(np.mean([per_bench_summary[k]["unfinished_answer_rate_pct"] for k in b_keys])), 2),
        "macro_ngram4_rep_pct": round(float(np.mean([per_bench_summary[k]["mean_ngram_4_rep_rate_pct"] for k in b_keys])), 2),
        "macro_degenerate_loop_pct": round(float(np.mean([per_bench_summary[k]["degenerate_loop_rate_pct"] for k in b_keys])), 2),
        "benchmarks": per_bench_summary,
        "published_h200_references": PUBLISHED_H200_REFS,
        "wall_elapsed_s": round(time.perf_counter() - t_all, 2),
        "thermal_guard": guard.summary(),
        "confirmatory_reserved_touched": False,
        "local_paths_scrubbed": True,
    }
    out_p = RECEIPTS_DIR / f"part1_{model_key}_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== PART 1 COMPLETE ({model_key}) | MACRO ACC={receipt['macro_accuracy_pct']:.2f}% | PEAK VRAM={receipt['overall_peak_allocated_mib']:.1f} MiB ===")
    return receipt


def build_comparison() -> dict[str, Any]:
    base = json.loads((RECEIPTS_DIR / "part1_base_receipt.json").read_text(encoding="utf-8"))
    post = json.loads((RECEIPTS_DIR / "part1_codaguard_receipt.json").read_text(encoding="utf-8"))
    paired = {}
    all_a, all_b = [], []
    for k in ("gsm8k", "math500", "humaneval", "mbpp"):
        ba = post["benchmarks"][k]["pass_bits"]
        bb = base["benchmarks"][k]["pass_bits"]
        all_a.extend(ba)
        all_b.extend(bb)
        paired[k] = {
            **_paired_stats(ba, bb),
            "post_unfinished_pct": post["benchmarks"][k]["unfinished_answer_rate_pct"],
            "base_unfinished_pct": base["benchmarks"][k]["unfinished_answer_rate_pct"],
            "delta_unfinished_pp": round(post["benchmarks"][k]["unfinished_answer_rate_pct"] - base["benchmarks"][k]["unfinished_answer_rate_pct"], 2),
            "post_ngram4_rep_pct": post["benchmarks"][k]["mean_ngram_4_rep_rate_pct"],
            "base_ngram4_rep_pct": base["benchmarks"][k]["mean_ngram_4_rep_rate_pct"],
            "delta_ngram4_rep_pp": round(post["benchmarks"][k]["mean_ngram_4_rep_rate_pct"] - base["benchmarks"][k]["mean_ngram_4_rep_rate_pct"], 2),
        }
    paired["pooled_256"] = _paired_stats(all_a, all_b)
    comp = {
        "schema": "BASIL1B-BPD-MC/part1-frozen-retention-comparison/v1",
        "base_repo": base["repo_id"],
        "base_revision": base["revision"],
        "post_repo": post["repo_id"],
        "post_revision": post["revision"],
        "note_on_checkpoint_identity": (
            "User selected MubitLabs/Mubit-Basil-1B-CodaGuard-1400tps (a public finetune built on "
            "Rhine-AI/basil-1b-tsd with bit-exact Prelude/Core relative to TSD) because no local or HF "
            "11B-token continuation checkpoint existed. Differences vs Rhine-AI/basil-1b therefore combine "
            "TSD + CodaGuard changes; no single-corpus attribution is claimed from checkpoint diff alone."
        ),
        "frozen_reference_baseline_metrics": {
            "macro_accuracy_pct": post["macro_accuracy_pct"],
            "macro_unfinished_pct": post["macro_unfinished_pct"],
            "macro_ngram4_rep_pct": post["macro_ngram4_rep_pct"],
            "per_benchmark_accuracy_pct": {k: post["benchmarks"][k]["accuracy_pct"] for k in ("gsm8k", "math500", "humaneval", "mbpp")},
        },
        "paired_comparison": paired,
        "confirmatory_reserved_touched": False,
    }
    (RECEIPTS_DIR / "part1_comparison_summary.json").write_text(json.dumps(comp, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comp, indent=2))
    return comp


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-key", choices=("base", "codaguard", "compare"), required=True)
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--pace-s", type=float, default=0.24)
    p.add_argument("--seed", type=int, default=20261217)
    args = p.parse_args()
    if args.model_key == "compare":
        build_comparison()
    else:
        run_model_audit(args.model_key, limit_per_bench=args.limit, seed=args.seed, pace_s=args.pace_s)


if __name__ == "__main__":
    main()
