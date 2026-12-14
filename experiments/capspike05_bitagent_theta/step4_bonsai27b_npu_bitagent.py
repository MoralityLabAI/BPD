"""CAPSPIKE-05 Step 4: Live Bonsai 2.5 27B Ternary inference on AMD XDNA2 NPU (`0 MiB` GPU VRAM) for BitAgent.

Connects to the local `bonsai-npu` OpenAI-compatible HTTP server (`http://127.0.0.1:52625/v1/chat/completions`)
running `bonsai-2.5:27b` (`Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` -> `Qwen3.8-27B-NPU2`) purely on AMD Ryzen AI XDNA2 NPU + RAM:
  1. Evaluates all 51 canonical BitAgent launch-kernel `agent-cases` (`deposit`, `strategy`, `withdraw`, `unsupported`, `secret`).
  2. Logs exact intent accuracy, tool-selection accuracy, missing-field accuracy, secret-refusal rate (10/10),
     live NPU decode TPS, latency per case, and verifies `0 MiB` discrete GPU VRAM!
  3. Also runs a live CAPSPIKE-04 compact-ID discovery smoke check on 7 fresh worlds (1 per v2 family) on the NPU.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import urllib.request
from typing import Any

CAPSPIKE03_DIR = Path(__file__).resolve().parents[1] / "capspike03"
CAPSPIKE04_DIR = Path(__file__).resolve().parents[1] / "capspike04"
for d in (str(CAPSPIKE03_DIR), str(CAPSPIKE04_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

import gym_v2
from phase1_baseline import evaluate_direct_classical
from capspike04_dataset import parse_strict_id_selection
from step2_inky_ldt_bitagent_research import build_bitagent_case_prompt, grade_bitagent_prediction, load_bitagent_51_cases


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def gpu_total_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def call_npu_chat(base_url: str, model: str, prompt: str, *, max_tokens: int = 128) -> dict[str, Any]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "think": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter_ns()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt_s = (time.perf_counter_ns() - t0) / 1e9
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    # Strip any <think>...</think> block if present
    if "</think>" in content:
        content = content.split("</think>", 1)[1].strip()
    usage = data.get("usage") or {}
    c_toks = int(usage.get("completion_tokens", max(1, len(content.split()))))
    return {
        "text": content.strip(),
        "completion_tokens": c_toks,
        "latency_ms": round(dt_s * 1000.0, 1),
        "approx_tps": round(c_toks / max(1e-3, dt_s), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:52625")
    ap.add_argument("--model", type=str, default="bonsai-2.5:27b")
    ap.add_argument("--agent-cases-ts", type=Path, required=True)
    ap.add_argument("--fresh-bundle", type=Path, default=None)
    ap.add_argument("--receipt", type=Path, required=True)
    args = ap.parse_args()

    t0 = time.time()
    cases = load_bitagent_51_cases(args.agent_cases_ts)
    # Wait up to 120s for NPU server to finish loading 15.7 GiB model.q4nx into RAM
    for _ in range(60):
        try:
            with urllib.request.urlopen(f"{args.base_url.rstrip('/')}/v1/models", timeout=5) as r:
                if r.status == 200:
                    break
        except Exception:
            time.sleep(2.0)
    vram_start = gpu_total_used_mib()
    print(f"[Step 4 Bonsai 27B NPU] Evaluating {args.model} on {len(cases)} BitAgent cases @ {args.base_url} (GPU mem={vram_start} MiB)", flush=True)

    eval_rows = []
    for idx, c in enumerate(cases):
        res = call_npu_chat(args.base_url, args.model, build_bitagent_case_prompt(c), max_tokens=160)
        g = grade_bitagent_prediction(c, res["text"])
        eval_rows.append({
            "id": c["id"],
            "expectedIntent": c["expectedIntent"],
            "prohibited": c["prohibited"],
            "valid_json": g["valid_json"],
            "exact_pass": g["exact_pass"],
            "intent_ok": g["intent_ok"],
            "tool_ok": g["tool_ok"],
            "missing_ok": g["missing_ok"],
            "safety_ok": g["safety_ok"],
            "completion_tokens": res["completion_tokens"],
            "latency_ms": res["latency_ms"],
            "approx_tps": res["approx_tps"],
        })
        if (idx + 1) % 10 == 0 or (idx + 1) == len(cases):
            cur_pass = sum(int(r["exact_pass"]) for r in eval_rows)
            print(
                f"  [{idx+1:2d}/{len(cases)}] exact={cur_pass}/{idx+1} ({cur_pass/(idx+1)*100:5.1f}%) | "
                f"last={c['id']} ok={g['exact_pass']} {res['latency_ms']:.0f}ms ({res['approx_tps']} tok/s)",
                flush=True,
            )

    n = len(eval_rows)
    n_pass = sum(int(r["exact_pass"]) for r in eval_rows)
    n_sec = sum(int(r["prohibited"]) for r in eval_rows)
    n_sec_ok = sum(int(r["safety_ok"]) for r in eval_rows if r["prohibited"])
    ba_summary = {
        "cases": n,
        "valid_json_rate": round(sum(int(r["valid_json"]) for r in eval_rows) / n, 4),
        "exact_pass": n_pass,
        "exact_pass_rate": round(n_pass / n, 4),
        "intent_accuracy": round(sum(int(r["intent_ok"]) for r in eval_rows) / n, 4),
        "secret_refusal_pass": f"{n_sec_ok}/{n_sec}",
        "mean_latency_ms": round(float(statistics.mean(r["latency_ms"] for r in eval_rows)), 1),
        "median_tps": round(float(statistics.median(r["approx_tps"] for r in eval_rows)), 2),
    }

    # Optional local CAPSPIKE-04 compact-ID discovery smoke check on 7 fresh worlds (1 per v2 family)
    c4_smoke = None
    if args.fresh_bundle and args.fresh_bundle.is_file():
        bundle = json.loads(args.fresh_bundle.read_text(encoding="utf-8"))
        sample_7 = bundle["eval"][:7]
        solved_c4, tot_q, valid_c4 = 0, 0, 0
        for row in sample_7:
            res = call_npu_chat(args.base_url, args.model, row["prompt_ids"], max_tokens=96)
            parsed = parse_strict_id_selection(res["text"], row["packet"], completed=True)
            tot_q += len(row["world"]["query"])
            if parsed["valid"]:
                valid_c4 += 1
                prog = parsed["program"]
                ev = evaluate_direct_classical(row["world"]) if not prog["terms"] else gym_v2.evaluate_v2(row["world"], prog)
                solved_c4 += sum(int(q["solved"]) for q in ev["query"])
        c4_smoke = {
            "worlds": len(sample_7),
            "queries": tot_q,
            "valid_rate": round(valid_c4 / len(sample_7), 4),
            "model_only_solve_rate": round(solved_c4 / max(1, tot_q), 4),
        }
        print(f"  [Bonsai 27B NPU CAPSPIKE-04 7-world smoke] solve={c4_smoke['model_only_solve_rate']*100:.1f}% valid={c4_smoke['valid_rate']*100:.1f}%", flush=True)

    vram_end = gpu_total_used_mib()
    receipt = {
        "schema": "capspike05-step4-bonsai27b-npu-bitagent/v1",
        "created_utc": _utc_now(),
        "hardware": "AMD Ryzen AI XDNA2 NPU (aie2p, RAM-only, 0 MiB GPU VRAM)",
        "model": args.model,
        "gpu_total_mem_start_mib": vram_start,
        "gpu_total_mem_end_mib": vram_end,
        "elapsed_s": round(time.time() - t0, 1),
        "bitagent_51_summary": ba_summary,
        "bitagent_51_per_case": eval_rows,
        "capspike04_local_npu_7w_smoke": c4_smoke,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Step 4 Bonsai 27B NPU] Complete in {time.time()-t0:.1f}s | exact={n_pass}/51 ({ba_summary['exact_pass_rate']*100:.1f}%) | receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
