#!/usr/bin/env python3
"""BD-EXIT-02 Step 2: Cross-Runner Full-Depth BF16 Parity & Warm Timing Verification.

Compares exact vendored `runner_487_orig.py` (`#487 @ 8641085c`) and `runner_488_orig.py` (`#488 @ 185f80c2`)
on IDENTICAL rendered inputs, IDENTICAL `input_ids`, IDENTICAL `Q1`/`Q2` 44-visit schedules, and BOTH
`typed` and `native_prefix` tails across all 6 balanced task families (1 root / 2 plays per family = 12 plays).
Also benchmarks warm wall-clock ms for:
  - Full 44v forward
  - 4-block trunk stage (`S` tokens)
  - 4-block prefix-cache capture overhead
  - `#487` `[6, 1, H]` centered-FD 3-dir JVP
  - `#488` `forward_ad` 3-dir analytic sparse JVP (3 single-dir calls vs batched [3,1,H] dual!)
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_02.cohorts import ALL_FAMILIES, build_reconciliation_cohorts  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_runner_487_cls():
    # Shim `deli_overlay.resources.sha256_file` so vendored `runner_487_orig.py` loads untouched!
    pkg = types.ModuleType("deli_overlay")
    res = types.ModuleType("deli_overlay.resources")
    res.sha256_file = _sha256_file
    pkg.resources = res
    sys.modules.setdefault("deli_overlay", pkg)
    sys.modules.setdefault("deli_overlay.resources", res)
    spec = importlib.util.spec_from_file_location("runner_487_orig", ROOT / "bd_exit_02" / "runner_487_orig.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["runner_487_orig"] = mod
    spec.loader.exec_module(mod)
    return mod.TrainedGimmeBF16Runner, mod.Q1_ORDER, mod.Q2_ORDER


def _load_runner_488_cls():
    spec = importlib.util.spec_from_file_location("runner_488_orig", ROOT / "bd_exit_02" / "runner_488_orig.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["runner_488_orig"] = mod
    spec.loader.exec_module(mod)
    return mod.TrainedGimmeRunner, mod.Q1_ORDER, mod.Q2_ORDER


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--q1-dir", type=Path, required=True)
    ap.add_argument("--q2-dir", type=Path, required=True)
    ap.add_argument("--tok-dir", type=Path, required=True)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out", type=Path, default=ROOT / "receipts" / "parity_r487_vs_r488.json")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)
    cohorts = build_reconciliation_cohorts(tok, roots_per_family_split={"train": 1, "cal": 1, "test": 1})
    sample_plays = cohorts["splits"]["train"]  # 12 plays (2 per family across all 6 families)

    R487, Q1_487, Q2_487 = _load_runner_487_cls()
    R488, Q1_488, Q2_488 = _load_runner_488_cls()
    assert Q1_487 == Q1_488 and Q2_487 == Q2_488

    # Encode exact identical inputs & candidate IDs once
    encoded = []
    for p in sample_plays:
        ids = tok(p["prompt"], return_tensors="pt", add_special_tokens=p["add_special_tokens"])["input_ids"]
        cands = [int(tok.encode(cs, add_special_tokens=False)[0]) for cs in p["cand_strs"]]
        encoded.append((p, ids, cands))

    report: dict[str, Any] = {
        "schema": "bd-exit-02-cross-runner-parity-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "runner_487_sha256": _sha256_file(ROOT / "bd_exit_02" / "runner_487_orig.py"),
        "runner_488_sha256": _sha256_file(ROOT / "bd_exit_02" / "runner_488_orig.py"),
        "n_plays_per_arm": len(encoded),
        "arms": {},
    }

    for arm_name, mdir in (("30m_q2_ord", args.q2_dir), ("30m_q1_ord", args.q1_dir)):
        res_487: dict[str, Any] = {}
        res_488: dict[str, Any] = {}
        timings: dict[str, Any] = {}

        # --- Runner #487 ---
        r487 = R487(arm_name, mdir, device=args.device)
        dev = r487.device
        for i, (p, ids_cpu, cands) in enumerate(encoded):
            ids = ids_cpu.to(dev)
            cos, sin = r487.rope(int(ids.shape[1]))
            # Warmup on first play
            if i == 0:
                with torch.inference_mode():
                    hw = r487.embed(ids)
                    for ph in r487.physical_order:
                        hw, _ = r487.run_physical_block(hw, ph, cos, sin, return_prefix_cache=False)
                _sync(dev)
            t0 = time.perf_counter()
            with torch.inference_mode():
                h = r487.embed(ids)
                for ph in r487.physical_order:
                    h, _ = r487.run_physical_block(h, ph, cos, sin, return_prefix_cache=False)
                hn = (h[0, -1].float() * torch.rsqrt(h[0, -1].float().pow(2).mean(-1, keepdim=True) + r487.rms_norm_eps)) * r487._final_norm_w1
                wc = r487.weights["model.embed_tokens.weight"][cands].float()
                lg = torch.matmul(wc, hn)
            _sync(dev)
            ms = (time.perf_counter() - t0) * 1000.0
            res_487[p["play_id"]] = {"logits": lg.cpu().tolist(), "pred": int(torch.argmax(lg).item()), "ms": ms, "seq_len": int(ids.shape[1])}

        # Warm micro-benchmark of stage + cache + [6,1,H] FD JVP on first gimme_kv_recall play
        _, ids0, cands0 = encoded[0]
        ids0 = ids0.to(dev)
        cos0, sin0 = r487.rope(int(ids0.shape[1]))
        with torch.inference_mode():
            h0 = r487.embed(ids0)
            for v in range(8):
                h0, _ = r487.run_physical_block(h0, r487.physical_order[v], cos0, sin0, return_prefix_cache=False)
            stage_ph = r487.physical_order[8:12]
            # Warmup
            h_in = h0.clone()
            caches = []
            for ph in stage_ph:
                h_in, c = r487.run_physical_block(h_in, ph, cos0, sin0, return_prefix_cache=True)
                caches.append(c)
            pert = h0[0, -1].unsqueeze(0).repeat(6, 1).unsqueeze(1)
            r487.run_stage_last_token_cached(pert, caches)
            _sync(dev)

            t0 = time.perf_counter()
            for _ in range(5):
                ht = h0.clone()
                for ph in stage_ph:
                    ht, _ = r487.run_physical_block(ht, ph, cos0, sin0, return_prefix_cache=False)
            _sync(dev)
            st_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

            t0 = time.perf_counter()
            for _ in range(5):
                ht = h0.clone()
                cs_l = []
                for ph in stage_ph:
                    ht, c = r487.run_physical_block(ht, ph, cos0, sin0, return_prefix_cache=True)
                    cs_l.append(c)
            _sync(dev)
            st_cap_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

            t0 = time.perf_counter()
            for _ in range(10):
                r487.run_stage_last_token_cached(pert, cs_l)
            _sync(dev)
            fd6_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

        timings["r487"] = {
            "bench_seq_len": int(ids0.shape[1]),
            "mean_full_44v_ms": round(sum(v["ms"] for v in res_487.values()) / len(res_487), 2),
            "stage_4block_ms": round(st_ms, 2),
            "stage_4block_with_cache_ms": round(st_cap_ms, 2),
            "cache_overhead_ms": round(st_cap_ms - st_ms, 2),
            "jvp_fd6_ms": round(fd6_ms, 2),
        }
        del r487
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # --- Runner #488 ---
        r488 = R488(arm_name, mdir, device=args.device, weight_dtype="bf16")
        dev = r488.device
        for i, (p, ids_cpu, cands) in enumerate(encoded):
            ids = ids_cpu.to(dev)
            cos, sin = r488.rope(int(ids.shape[1]))
            if i == 0:
                with torch.inference_mode():
                    hw = r488.embed(ids)
                    for ph in r488.physical_order:
                        hw, _ = r488.run_physical_block(hw, ph, cos, sin, return_prefix_cache=False)
                _sync(dev)
            t0 = time.perf_counter()
            with torch.inference_mode():
                h = r488.embed(ids)
                for ph in r488.physical_order:
                    h, _ = r488.run_physical_block(h, ph, cos, sin, return_prefix_cache=False)
                hn = (h[0, -1].float() * torch.rsqrt(h[0, -1].float().pow(2).mean(-1, keepdim=True) + r488.rms_norm_eps)) * r488._final_norm_w1
                wc = r488.weights["model.embed_tokens.weight"][cands].float()
                lg = torch.matmul(wc, hn)
            _sync(dev)
            ms = (time.perf_counter() - t0) * 1000.0
            res_488[p["play_id"]] = {"logits": lg.cpu().tolist(), "pred": int(torch.argmax(lg).item()), "ms": ms, "seq_len": int(ids.shape[1])}

        _, ids0, _ = encoded[0]
        ids0 = ids0.to(dev)
        cos0, sin0 = r488.rope(int(ids0.shape[1]))
        with torch.no_grad():
            h0 = r488.embed(ids0)
            for v in range(8):
                h0, _ = r488.run_physical_block(h0, r488.physical_order[v], cos0, sin0, return_prefix_cache=False)
            stage_ph = r488.physical_order[8:12]
            ht = h0.clone()
            cs_l = []
            for ph in stage_ph:
                ht, c = r488.run_physical_block(ht, ph, cos0, sin0, return_prefix_cache=True)
                cs_l.append(c)
            h_in_last = h0[:, -1:, :].clone()
            u3 = torch.randn((3, 1, r488.hidden_size), device=dev, dtype=torch.float32)
            u3 = u3 / u3.norm(dim=-1, keepdim=True)
            for j in range(3):
                r488.exact_jvp_stage_last_token(h_in_last, u3[j : j + 1], cs_l)
            _sync(dev)

            t0 = time.perf_counter()
            for _ in range(5):
                ht = h0.clone()
                for ph in stage_ph:
                    ht, _ = r488.run_physical_block(ht, ph, cos0, sin0, return_prefix_cache=False)
            _sync(dev)
            st_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

            t0 = time.perf_counter()
            for _ in range(5):
                ht = h0.clone()
                cs_l = []
                for ph in stage_ph:
                    ht, c = r488.run_physical_block(ht, ph, cos0, sin0, return_prefix_cache=True)
                    cs_l.append(c)
            _sync(dev)
            st_cap_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

            t0 = time.perf_counter()
            for _ in range(5):
                for j in range(3):
                    r488.exact_jvp_stage_last_token(h_in_last, u3[j : j + 1], cs_l)
            _sync(dev)
            fwad3_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        timings["r488"] = {
            "bench_seq_len": int(ids0.shape[1]),
            "mean_full_44v_ms": round(sum(v["ms"] for v in res_488.values()) / len(res_488), 2),
            "stage_4block_ms": round(st_ms, 2),
            "stage_4block_with_cache_ms": round(st_cap_ms, 2),
            "cache_overhead_ms": round(st_cap_ms - st_ms, 2),
            "jvp_fwad_batched3_ms": round(fwad3_ms, 2),
        }
        r488.close()

        # Compare exact parity across all 12 plays!
        max_abs_logit_diff = 0.0
        n_pred_match = 0
        n_487_corr = 0
        n_488_corr = 0
        per_play = []
        for p, _, _ in encoded:
            pid = p["play_id"]
            a, b = res_487[pid], res_488[pid]
            d_max = max(abs(x - y) for x, y in zip(a["logits"], b["logits"]))
            max_abs_logit_diff = max(max_abs_logit_diff, d_max)
            match = a["pred"] == b["pred"]
            n_pred_match += int(match)
            c487 = int(a["pred"] == p["gold_cand_idx"])
            c488 = int(b["pred"] == p["gold_cand_idx"])
            n_487_corr += c487
            n_488_corr += c488
            per_play.append({
                "play_id": pid,
                "family": p["family"],
                "seq_len": a["seq_len"],
                "max_abs_logit_diff": round(d_max, 6),
                "pred_match": match,
                "r487_correct": c487,
                "r488_correct": c488,
            })

        report["arms"][arm_name] = {
            "max_abs_logit_diff": float(f"{max_abs_logit_diff:.3e}"),
            "pred_match_rate": round(n_pred_match / len(encoded), 4),
            "r487_acc": round(n_487_corr / len(encoded), 4),
            "r488_acc": round(n_488_corr / len(encoded), 4),
            "parity_pass": bool(max_abs_logit_diff < 1e-2 and n_pred_match == len(encoded)),
            "timings": timings,
            "per_play": per_play,
        }
        print(
            f"[Parity/{arm_name}] max_logit_diff={max_abs_logit_diff:.2e} match={n_pred_match}/{len(encoded)} "
            f"acc487={n_487_corr}/{len(encoded)} acc488={n_488_corr}/{len(encoded)} | "
            f"44v={timings['r487']['mean_full_44v_ms']:.0f}/{timings['r488']['mean_full_44v_ms']:.0f}ms | "
            f"fd6={timings['r487']['jvp_fd6_ms']:.1f}ms fwad3={timings['r488']['jvp_fwad_batched3_ms']:.1f}ms",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[Parity] Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
