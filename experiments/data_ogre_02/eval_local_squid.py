"""Evaluate a local squid5080 OpenAI-compatible server on data-ogre-bench-v1."""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import bench
from tinker_utils import OpenAICompatClient


def wait_for_server(base_url: str, timeout_s: int = 120) -> str:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{base_url.rstrip('/')}/v1/models", timeout=5) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                data = obj.get("data", [])
                if data:
                    return str(data[0].get("id", "inkling-2-mini"))
        except Exception:
            time.sleep(2.0)
    raise RuntimeError(f"Server at {base_url} did not become ready within {timeout_s}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:18090")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--effort", default="low")
    args = ap.parse_args()

    model_id = wait_for_server(args.base_url)
    print(f"[eval_local_squid] Connected to {args.base_url} model={model_id}", flush=True)
    client = OpenAICompatClient(args.base_url, model_id, name=args.name, reasoning_effort=args.effort)
    res = bench.evaluate_model(client, splits=("dev", "holdout"), tracks=("A", "B", "C"), verbose=True)

    # Throughput summary
    tot_tok = sum(r["output_tokens"] for r in res["records"])
    tot_s = sum(r["wall_s"] for r in res["records"])
    res["throughput"] = {
        "total_output_tokens": tot_tok,
        "total_wall_s": round(tot_s, 2),
        "mean_tok_per_s": round(tot_tok / max(0.01, tot_s), 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\n=== {args.name} SUMMARY ===")
    print("DEV:    ", res["summary"]["dev"])
    print("HOLDOUT:", res["summary"]["holdout"])
    print("ALL:    ", res["summary"]["all"])
    print("SPEED:  ", res["throughput"])
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
