"""Phase 2 reproducible benchmark harness: paired local precision ladder,
Direct 3D-MoE LoRA vs Merge-Before-Quantization, KV-cache/context-length sweep,
adapter hot-swap latency, and unseen research-gym transfer evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time
from typing import Any

import bridge
import curriculum
import pocketgoblin_harness as pg
import research_gyms as rg


def _free_vram_mib() -> int:
    gm = pg.query_gpu_memory_mib()
    return int(gm.get("vram_free_mib") or 0)


def _auto_cpu_moe(model_gib: float, has_lora: bool, ctx_size: int, free_mib: int) -> int:
    """Choose minimum --n-cpu-moe layers so server fits comfortably inside available VRAM without thrashing."""
    # Non-expert GPU footprint (embed+unembed Q8_0 + attn + norms + loop ctrls + KV + compute buf + optional LoRA)
    base_non_moe_mib = 2400.0 + (1650.0 if has_lora else 0.0) + (ctx_size / 4096.0) * 350.0
    moe_total_mib = max(0.0, model_gib * 1024.0 - 1500.0)
    per_layer_moe_mib = moe_total_mib / 24.0
    usable_mib = max(1500.0, free_mib - 900.0)  # keep >= 900 MiB safety margin against WDDM paging
    avail_for_moe = usable_mib - base_non_moe_mib
    if avail_for_moe <= 0:
        return 24
    gpu_layers = int(avail_for_moe // max(1.0, per_layer_moe_mib))
    return max(0, min(24, 24 - gpu_layers))


class ManagedLlamaServer:
    """Context manager for native WSL2 llama-server with VRAM/RSS telemetry and clean teardown."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        *,
        lora_path: Path | None = None,
        port: int = 18097,
        ctx_size: int = 4096,
        cpu_moe: int | None = None,
        log_path: Path,
        batch_size: int = 512,
        ubatch_size: int = 128,
    ):
        self.server_bin = Path(server_bin)
        self.model_path = Path(model_path)
        self.lora_path = Path(lora_path) if lora_path else None
        self.port = int(port)
        self.ctx_size = int(ctx_size)
        self.cpu_moe = cpu_moe
        self.log_path = Path(log_path)
        self.batch_size = int(batch_size)
        self.ubatch_size = int(ubatch_size)
        self.proc: subprocess.Popen | None = None
        self.meta: dict[str, Any] = {}

    def __enter__(self) -> tuple[pg.LlamaServerClient, dict[str, Any]]:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        vram_before = pg.query_gpu_memory_mib()
        free_mib = int(vram_before.get("vram_free_mib") or 0)
        model_gib = self.model_path.stat().st_size / (1024 ** 3)
        cpu_moe = self.cpu_moe if self.cpu_moe is not None else _auto_cpu_moe(
            model_gib, self.lora_path is not None, self.ctx_size, free_mib
        )
        cmd = [
            str(self.server_bin),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx-size", str(self.ctx_size),
            "--parallel", "1",
            "-b", str(self.batch_size),
            "-ub", str(self.ubatch_size),
            "--n-gpu-layers", "999",
            "--n-cpu-moe", str(cpu_moe),
            "--no-repack",
            "--jinja",
            "--load-mode", "none",
        ]
        if self.lora_path is not None:
            cmd.extend(["--lora", str(self.lora_path)])
        env = dict(os.environ)
        env["LLAMA_ARG_CHAT_TEMPLATE_KWARGS"] = '{"reasoning_effort":0.3}'

        self._log_fh = self.log_path.open("w", encoding="utf-8")
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(cmd, stdout=self._log_fh, stderr=subprocess.STDOUT, env=env)
        client = pg.LlamaServerClient(f"http://127.0.0.1:{self.port}", self.model_path.stem)
        ready = False
        for _ in range(600):
            if self.proc.poll() is not None:
                break
            if client.health():
                ready = True
                break
            time.sleep(0.5)
        load_s = round(time.perf_counter() - t0, 2)
        if not ready:
            tail = self.log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            self.__exit__(None, None, None)
            raise RuntimeError(f"llama-server failed to start ({self.model_path.name}, cpu_moe={cpu_moe}):\n{tail}")

        vram_after = pg.query_gpu_memory_mib()
        rss_mib = pg.query_process_rss_mib(self.proc.pid)
        vram_delta = None
        if vram_before.get("vram_used_mib") is not None and vram_after.get("vram_used_mib") is not None:
            vram_delta = max(0, vram_after["vram_used_mib"] - vram_before["vram_used_mib"])
        self.meta = {
            "pid": self.proc.pid,
            "model_file": self.model_path.name,
            "model_gib": round(model_gib, 3),
            "lora_file": self.lora_path.name if self.lora_path else None,
            "ctx_size": self.ctx_size,
            "n_cpu_moe": cpu_moe,
            "load_s": load_s,
            "vram_before_mib": vram_before.get("vram_used_mib"),
            "vram_loaded_mib": vram_after.get("vram_used_mib"),
            "vram_delta_mib": vram_delta,
            "rss_mib": rss_mib,
        }
        return client, self.meta

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        if hasattr(self, "_log_fh") and self._log_fh:
            try:
                self._log_fh.close()
            except Exception:
                pass


def measure_lora_switch_latency(client: pg.LlamaServerClient, trials: int = 10) -> dict[str, Any]:
    adapters = client.list_lora_adapters()
    if not adapters:
        return {"supported": False, "trials": 0}
    times = []
    for k in range(trials):
        sc = 1.0 if (k % 2 == 0) else 0.0
        res = client.select_lora_adapter(0, sc)
        times.append(res["switch_ms"])
    times_sorted = sorted(times)
    p95_idx = min(len(times_sorted) - 1, int(0.95 * len(times_sorted)))
    return {
        "supported": True,
        "trials": trials,
        "mean_ms": round(statistics.mean(times), 2),
        "p95_ms": round(times_sorted[p95_idx], 2),
        "min_ms": round(min(times), 2),
        "max_ms": round(max(times), 2),
    }


def eval_split_resumable(
    client: pg.LlamaServerClient,
    curriculum_name: str,
    split: str,
    count: int,
    out_jsonl: Path,
    *,
    max_tokens: int = 2048,
    temperature: float = 0.7,
    reasoning_effort: float = 0.3,
    seed: int = 20261209,
    server_pid: int | None = None,
) -> dict[str, Any]:
    """Evaluate paired roots on a live llama-server with per-row resume and full telemetry."""
    task_mod = curriculum.get_curriculum(curriculum_name)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing: dict[str, dict[str, Any]] = {}
    if out_jsonl.exists():
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    row = json.loads(ln)
                    existing[row["root"]] = row
                except Exception:
                    pass

    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    peak_vram = 0
    peak_rss = 0.0

    with out_jsonl.open("a", encoding="utf-8") as fh:
        for i in range(count):
            rec = task_mod.make_task(split, i)
            if rec["root"] in existing:
                rows.append(existing[rec["root"]])
                continue
            resp = client.chat_completion(
                [{"role": "user", "content": task_mod.prompt(rec)}],
                max_tokens=max_tokens,
                temperature=temperature,
                seed=seed + i,
                reasoning_effort=reasoning_effort,
                cache_prompt=False,
                timeout=300.0,
            )
            rew = task_mod.grade(rec, resp["answer"], resp["completed"])
            gm = pg.query_gpu_memory_mib()
            rss = pg.query_process_rss_mib(server_pid) if server_pid else None
            if gm.get("vram_used_mib"):
                peak_vram = max(peak_vram, int(gm["vram_used_mib"]))
            if rss:
                peak_rss = max(peak_rss, float(rss))
            row = {
                "root": rec["root"],
                "task_sha256": rec["task_sha256"],
                "answer": resp["answer"],
                "completed": resp["completed"],
                "finish_reason": resp["finish_reason"],
                "reward": rew,
                "prompt_tokens": resp["prompt_tokens"],
                "output_tokens": resp["completion_tokens"],
                "prompt_per_second": round(resp.get("prompt_per_second", 0.0), 2),
                "predicted_per_second": round(resp.get("predicted_per_second", 0.0), 2),
                "elapsed_s": resp["elapsed_s"],
                "vram_used_mib": gm.get("vram_used_mib"),
                "rss_mib": rss,
            }
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            rows.append(row)

    n = max(1, len(rows))
    n_ok = sum(int(r["reward"]) for r in rows)
    n_comp = sum(1 for r in rows if r.get("completed"))
    pp = [r["prompt_per_second"] for r in rows if r.get("prompt_per_second", 0) > 0]
    tg = [r["predicted_per_second"] for r in rows if r.get("predicted_per_second", 0) > 0]
    vrams = [r["vram_used_mib"] for r in rows if r.get("vram_used_mib")]
    rsss = [r["rss_mib"] for r in rows if r.get("rss_mib")]
    return {
        "curriculum": curriculum_name,
        "split": split,
        "n": len(rows),
        "correct": n_ok,
        "accuracy": round(n_ok / n, 6),
        "completed": n_comp,
        "completion_rate": round(n_comp / n, 6),
        "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / n, 1),
        "mean_output_tokens": round(sum(r["output_tokens"] for r in rows) / n, 1),
        "mean_prefill_tps": round(statistics.mean(pp), 2) if pp else 0.0,
        "mean_decode_tps": round(statistics.mean(tg), 2) if tg else 0.0,
        "peak_vram_mib": max(vrams) if vrams else peak_vram,
        "peak_rss_mib": round(max(rsss), 1) if rsss else peak_rss,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def eval_unseen_research_gyms(
    client: pg.LlamaServerClient,
    gyms_list: list[str],
    split: str,
    count_per_gym: int,
    *,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    reasoning_effort: float = 0.2,
) -> dict[str, Any]:
    """Evaluate zero-shot performance on unseen Phase 5 computational research gym families."""
    per_gym = {}
    tot_ok = 0
    tot_n = 0
    for gname in gyms_list:
        ok = 0
        for i in range(count_per_gym):
            rec = rg.make_research_task(gname, split, i)
            resp = client.chat_completion(
                [{"role": "user", "content": rg.prompt_research_task(rec)}],
                max_tokens=max_tokens,
                temperature=temperature,
                seed=20261209 + i,
                reasoning_effort=reasoning_effort,
                cache_prompt=False,
                timeout=240.0,
            )
            ok += rg.grade_research_task(rec, resp["answer"], resp["completed"])
        per_gym[gname] = {"n": count_per_gym, "correct": ok, "accuracy": round(ok / max(1, count_per_gym), 4)}
        tot_ok += ok
        tot_n += count_per_gym
    return {"split": split, "total_n": tot_n, "total_correct": tot_ok, "accuracy": round(tot_ok / max(1, tot_n), 4), "per_gym": per_gym}


def run_kv_context_sweep(
    server_bin: Path,
    model_path: Path,
    lora_path: Path | None,
    budgets: list[int],
    log_dir: Path,
    *,
    cpu_moe: int | None = None,
    port: int = 18097,
) -> list[dict[str, Any]]:
    """Measure KV-cache VRAM growth, prefill/decode tok/s, and long-context exact recall across 512..32K."""
    v2 = curriculum.get_curriculum("v2")
    rec = v2.make_task("dev", 0)
    base_q = v2.prompt(rec)
    results = []
    filler_unit = (
        "Background note: modular linear recurrences preserve superposition over Z_p; "
        "unrelated telemetry block padding for context-length scaling benchmark. "
    )
    for ctx in budgets:
        with ManagedLlamaServer(
            server_bin, model_path, lora_path=lora_path, port=port,
            ctx_size=ctx, cpu_moe=cpu_moe, log_path=log_dir / f"kv_ctx_{ctx}.log",
        ) as (client, smeta):
            if lora_path is not None:
                client.select_lora_adapter(0, 1.0)
            # Construct a prompt filling ~60% of ctx_size (leaving >=35% for output + KV margin)
            target_prompt_toks = max(128, min(ctx - 320, int(ctx * 0.55))) if ctx >= 2048 else 280
            if ctx <= 512:
                prompt_text = base_q
            else:
                repeats = max(0, (target_prompt_toks - 280) // 26)
                pad = (" ".join([filler_unit] * repeats) + "\n\n") if repeats > 0 else ""
                prompt_text = pad + "Solve the target task below:\n" + base_q
            max_out = 192 if ctx <= 512 else 1536
            resp = client.chat_completion(
                [{"role": "user", "content": prompt_text}],
                max_tokens=max_out,
                temperature=0.0,
                seed=20261209,
                reasoning_effort=0.1 if ctx <= 512 else 0.3,
                cache_prompt=False,
                timeout=300.0,
            )
            rew = v2.grade(rec, resp["answer"], resp["completed"])
            gm = pg.query_gpu_memory_mib()
            rss = pg.query_process_rss_mib(smeta["pid"])
            row = {
                "ctx_size": ctx,
                "n_cpu_moe": smeta["n_cpu_moe"],
                "load_s": smeta["load_s"],
                "vram_loaded_mib": smeta["vram_loaded_mib"],
                "vram_delta_mib": smeta["vram_delta_mib"],
                "vram_peak_mib": gm.get("vram_used_mib"),
                "rss_mib": rss,
                "prompt_tokens": resp["prompt_tokens"],
                "output_tokens": resp["completion_tokens"],
                "prefill_tps": round(resp.get("prompt_per_second", 0.0), 2),
                "decode_tps": round(resp.get("predicted_per_second", 0.0), 2),
                "completed": resp["completed"],
                "reward": rew,
            }
            print(f"[KV ctx={ctx:5d}] vram_delta={row['vram_delta_mib']}MiB rss={row['rss_mib']}MiB "
                  f"ptok={row['prompt_tokens']} otok={row['output_tokens']} "
                  f"pp={row['prefill_tps']} tg={row['decode_tps']} rew={rew}", flush=True)
            results.append(row)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval-pair", help="Evaluate paired untuned vs tuned (direct LoRA or merged) on one precision")
    e.add_argument("--server-bin", required=True)
    e.add_argument("--base-gguf", required=True)
    e.add_argument("--lora-gguf", default="")
    e.add_argument("--merged-gguf", default="")
    e.add_argument("--label", required=True)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--dev-n", type=int, default=32)
    e.add_argument("--transfer-n", type=int, default=16)
    e.add_argument("--unseen-n", type=int, default=4)
    e.add_argument("--ctx-size", type=int, default=4096)
    e.add_argument("--cpu-moe", type=int, default=-1)
    e.add_argument("--port", type=int, default=18097)
    e.add_argument("--api-base-dev", type=float, default=11.0 / 96.0)
    e.add_argument("--api-tuned-dev", type=float, default=72.0 / 96.0)
    e.add_argument("--api-base-transfer", type=float, default=0.0)
    e.add_argument("--api-tuned-transfer", type=float, default=16.0 / 96.0)

    kv = sub.add_parser("kv-sweep", help="Measure KV-cache VRAM & throughput across 512..32K")
    kv.add_argument("--server-bin", required=True)
    kv.add_argument("--model-gguf", required=True)
    kv.add_argument("--lora-gguf", default="")
    kv.add_argument("--budgets", type=int, nargs="+", default=[512, 2048, 8192, 16384, 32768])
    kv.add_argument("--cpu-moe", type=int, default=-1)
    kv.add_argument("--out-json", required=True)
    kv.add_argument("--log-dir", required=True)
    kv.add_argument("--port", type=int, default=18097)

    args = p.parse_args()
    cpu_moe = None if args.cpu_moe < 0 else args.cpu_moe

    if args.cmd == "kv-sweep":
        res = run_kv_context_sweep(
            Path(args.server_bin), Path(args.model_gguf),
            Path(args.lora_gguf) if args.lora_gguf else None,
            args.budgets, Path(args.log_dir), cpu_moe=cpu_moe, port=args.port,
        )
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"label": args.label, "delivery_mode": "direct_lora" if args.lora_gguf else "merged"}

    if args.lora_gguf:
        # Single server load: hot-swap scale=0.0 (untuned baseline) vs scale=1.0 (direct LoRA)
        with ManagedLlamaServer(
            Path(args.server_bin), Path(args.base_gguf), lora_path=Path(args.lora_gguf),
            port=args.port, ctx_size=args.ctx_size, cpu_moe=cpu_moe,
            log_path=out_dir / f"{args.label}_server.log",
        ) as (client, smeta):
            report["server"] = smeta
            report["lora_switch"] = measure_lora_switch_latency(client, trials=10)
            print(f"[{args.label}] Loaded in {smeta['load_s']}s cpu_moe={smeta['n_cpu_moe']} "
                  f"vram_delta={smeta['vram_delta_mib']}MiB rss={smeta['rss_mib']}MiB "
                  f"switch={report['lora_switch'].get('mean_ms')}ms", flush=True)

            client.select_lora_adapter(0, 0.0)
            base_dev = eval_split_resumable(client, "v2", "dev", args.dev_n, out_dir / f"{args.label}_base_dev.jsonl", server_pid=smeta["pid"])
            print(f"[{args.label} BASE dev] {base_dev['correct']}/{base_dev['n']} ({100*base_dev['accuracy']:.1f}%) "
                  f"pp={base_dev['mean_prefill_tps']} tg={base_dev['mean_decode_tps']}", flush=True)
            base_tr = eval_split_resumable(client, "v2", "transfer", args.transfer_n, out_dir / f"{args.label}_base_transfer.jsonl", server_pid=smeta["pid"]) if args.transfer_n > 0 else None
            base_unseen = eval_unseen_research_gyms(client, ["loop_routing", "molt_kv_opt"], "dev", args.unseen_n) if args.unseen_n > 0 else None

            client.select_lora_adapter(0, 1.0)
            tuned_dev = eval_split_resumable(client, "v2", "dev", args.dev_n, out_dir / f"{args.label}_tuned_dev.jsonl", server_pid=smeta["pid"])
            print(f"[{args.label} TUNED dev] {tuned_dev['correct']}/{tuned_dev['n']} ({100*tuned_dev['accuracy']:.1f}%) "
                  f"pp={tuned_dev['mean_prefill_tps']} tg={tuned_dev['mean_decode_tps']}", flush=True)
            tuned_tr = eval_split_resumable(client, "v2", "transfer", args.transfer_n, out_dir / f"{args.label}_tuned_transfer.jsonl", server_pid=smeta["pid"]) if args.transfer_n > 0 else None
            tuned_unseen = eval_unseen_research_gyms(client, ["loop_routing", "molt_kv_opt"], "dev", args.unseen_n) if args.unseen_n > 0 else None
    else:
        # Merged-before-quantization vs untuned base (two separate GGUF loads)
        with ManagedLlamaServer(
            Path(args.server_bin), Path(args.base_gguf), port=args.port, ctx_size=args.ctx_size,
            cpu_moe=cpu_moe, log_path=out_dir / f"{args.label}_base_server.log",
        ) as (client, smeta_b):
            report["server_base"] = smeta_b
            base_dev = eval_split_resumable(client, "v2", "dev", args.dev_n, out_dir / f"{args.label}_base_dev.jsonl", server_pid=smeta_b["pid"])
            base_tr = eval_split_resumable(client, "v2", "transfer", args.transfer_n, out_dir / f"{args.label}_base_transfer.jsonl", server_pid=smeta_b["pid"]) if args.transfer_n > 0 else None
            base_unseen = eval_unseen_research_gyms(client, ["loop_routing", "molt_kv_opt"], "dev", args.unseen_n) if args.unseen_n > 0 else None

        with ManagedLlamaServer(
            Path(args.server_bin), Path(args.merged_gguf), port=args.port, ctx_size=args.ctx_size,
            cpu_moe=cpu_moe, log_path=out_dir / f"{args.label}_merged_server.log",
        ) as (client, smeta_m):
            report["server"] = smeta_m
            tuned_dev = eval_split_resumable(client, "v2", "dev", args.dev_n, out_dir / f"{args.label}_tuned_dev.jsonl", server_pid=smeta_m["pid"])
            tuned_tr = eval_split_resumable(client, "v2", "transfer", args.transfer_n, out_dir / f"{args.label}_tuned_transfer.jsonl", server_pid=smeta_m["pid"]) if args.transfer_n > 0 else None
            tuned_unseen = eval_unseen_research_gyms(client, ["loop_routing", "molt_kv_opt"], "dev", args.unseen_n) if args.unseen_n > 0 else None

    api_gain_dev = args.api_tuned_dev - args.api_base_dev
    local_gain_dev = tuned_dev["accuracy"] - base_dev["accuracy"]
    ret_dev = (local_gain_dev / api_gain_dev) if api_gain_dev > 0 else None

    report["dev"] = {
        "base": base_dev,
        "tuned": tuned_dev,
        "local_gain": round(local_gain_dev, 6),
        "api_gain": round(api_gain_dev, 6),
        "retention": round(ret_dev, 4) if ret_dev is not None else None,
    }
    if base_tr and tuned_tr:
        api_gain_tr = args.api_tuned_transfer - args.api_base_transfer
        local_gain_tr = tuned_tr["accuracy"] - base_tr["accuracy"]
        report["transfer"] = {
            "base": base_tr,
            "tuned": tuned_tr,
            "local_gain": round(local_gain_tr, 6),
            "api_gain": round(api_gain_tr, 6),
            "retention": round(local_gain_tr / api_gain_tr, 4) if api_gain_tr > 0 else None,
        }
    if base_unseen and tuned_unseen:
        report["unseen_research_gyms"] = {"base": base_unseen, "tuned": tuned_unseen}

    out_summary = out_dir / f"{args.label}_summary.json"
    out_summary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"=== {args.label} COMPLETE: dev {100*base_dev['accuracy']:.1f}% -> {100*tuned_dev['accuracy']:.1f}% "
          f"(gain={100*local_gain_dev:+.1f}pp, retention={100*(ret_dev or 0):.1f}%) ===", flush=True)


if __name__ == "__main__":
    main()
