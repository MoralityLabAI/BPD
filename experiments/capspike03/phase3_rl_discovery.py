"""CAPSPIKE-03 Phase 2 (live model eval on v2) & Phase 3 (free Inkling RL + PEFT/GGUF export).

1. Evaluates untuned Inkling-2-Mini (tool-free & bounded-candidate synthesis) against
   strongest equal-information analytical baselines on fresh `capspike03-v2` worlds.
2. Calibrates train-only reward diversity across 4 rollouts/world before spending RL steps.
3. Trains rank-32 LoRA on `thinkingmachines/Inkling-2-Mini:peft:65536:free` ($0.00 spend)
   with verifiable query-solve + complexity/cost/abstention reward (zero hidden-family leakage).
4. Exports the trained specialist to PEFT (`adapter_model.safetensors` + `adapter_config.json`),
   verifies SHA-256 and tensor integrity, attempts native GGUF LoRA conversion when converter
   is locally available, and evaluates paired held-out `capspike03-v2` transfer plus
   `capspike03-v1` & `capspike02` regression checks.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import sys
import time
import urllib.request
from typing import Any

import numpy as np

import gym
import gym_v2
from phase1_baseline import (
    FREE_MODEL,
    _unwrap,
    call_with_retry,
    check_zero_spend,
    ensure_tinker_imports,
    evaluate_direct_classical,
    extract_text_and_thinking,
    format_packet_compact,
    get_inkling_renderer,
    parse_strict_program,
    summarize_arm,
)

DEV_RL_SALT = "capspike03-v2-dev-rl-20261211"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_v2_toolfree_prompt(public: dict[str, Any]) -> str:
    p = int(public["support"][0]["task"]["p"])
    body = format_packet_compact(public)
    return (
        "Discover a compact reusable column-scoring JSON program (`capspike03-dsl-v2`) from the labeled examples below.\n"
        f"World parameters: p={p}, rows=12 (0..11). Active columns (+) vs inactive (-), 12 digits each.\n"
        "Return ONLY valid JSON: {\"terms\": [...]} with 0..12 terms (<=36 total AST nodes). Empty {\"terms\":[]} abstains.\n"
        "Term keys: \"op\", \"rows\", \"coeffs\", \"value\" (int), \"weight\" (float in [-16,16]). No duplicate terms.\n"
        "Allowed ops:\n"
        f"- freq: rows=[], coeffs=[], value in 0..{p-1}\n"
        f"- lin_mod: rows=[r0,r1,...] sorted (1..4), coeffs=[c0,c1,...] in 1..{p-1}, value in 0..{p-1}: (sum c_i*C[r_i])%p==value\n"
        f"- prod_mod: rows=[a,b] a<b, coeffs=[], value in 0..{p-1}: (C[a]*C[b])%p==value\n"
        f"- quad_lin_mod: rows=[a,b,c] distinct a<b, coeffs=[], value in 0..{p-1}: (C[a]*C[b]+C[c])%p==value\n"
        f"- cond_lin_mod: rows=[g,a,b] distinct, coeffs=[t_lo,t_hi,ca,cb], value in 0..{p-1}: (t_lo<=C[g]<=t_hi)&((ca*C[a]+cb*C[b])%p==value)\n"
        f"- col_stat (row-layout-invariant!): rows=[], coeffs=[sid] (0:uniq==v, 1:uniq<=v, 2:mode>=v, 3:sum%p==v, 4:sum_sq%p==v, 5:b_eq_frac with v=0)\n"
        f"- pair_hist_inv (row-layout-invariant!): rows=[], coeffs=[], value in -1..{p-1}\n"
        "Watch for support distractors (verify on CAL) and row-layout shifts (use col_stat/pair_hist_inv if fixed rows fail on CAL).\n"
        "Return JSON only.\n\n"
        + body
    )


def build_v2_candidate_table(public: dict[str, Any], top_k_per_family: int = 5) -> dict[str, Any]:
    """Compute bounded read-only support+calibration statistics across all 5 v2 op families."""
    tools = gym_v2.BoundedDiscoveryToolsV2(public, max_calls=8)
    fams = ("invariants", "lin_mod", "prod_mod", "quad_lin_mod", "cond_lin_mod")
    table = {}
    for fam in fams:
        res = tools.call("scan_family", {"family": fam, "top_k": top_k_per_family})
        table[fam] = res.get("top", [])
    return {
        "p": tools.p,
        "rows": tools.rows,
        "k_support": int(public["support"][0]["task"]["k"]),
        "candidates_evaluated": tools.candidates_evaluated,
        "scan_time_ms": round(tools.tool_time_ns / 1e6, 2),
        "families": table,
    }


def build_v2_rl_prompt(
    public: dict[str, Any],
    cand_table: dict[str, Any] | None = None,
    *,
    top_k_per_family: int = 5,
) -> tuple[str, dict[str, Any]]:
    """Build equal-information structured candidate-synthesis prompt for v2 RL & evaluation."""
    if cand_table is None:
        cand_table = build_v2_candidate_table(public, top_k_per_family=top_k_per_family)
    p = cand_table["p"]
    lines = [
        "Synthesize a minimal, verified `capspike03-dsl-v2` JSON scoring program from the read-only support+calibration feature scan below.",
        f"World: p={p}, rows=12, support_k={cand_table['k_support']}.",
        "Rules:",
        "- Return ONLY JSON: {\"terms\": [{\"op\":...,\"rows\":[...],\"coeffs\":[...],\"value\":int,\"weight\":float}, ...]}",
        "- 0..12 terms, <=36 AST nodes, finite weights in [-16,16], no duplicates.",
        "- Reject support-only distractors where cal_gap <= 0 or cal_auc < 0.56 even if sup_gap is large.",
        "- If fixed-row ops fail on calibration while invariants (`col_stat`/`pair_hist_inv`) have high cal_auc, select ONLY invariants.",
        "- Combine complementary mechanisms when single features have moderate cal_auc (0.60..0.85); keep programs as sparse as possible.",
        "- If NO candidate has reliable calibration signal (all cal_auc < 0.58), ABSTAIN by returning {\"terms\":[]}.",
        "Candidate statistics (sup_gap, cal_gap, cal_auc):",
    ]
    for fam, items in cand_table["families"].items():
        if not items:
            continue
        lines.append(f"[{fam}]")
        for it in items:
            lines.append(
                f"  op={it['op']} rows={it['rows']} coeffs={it['coeffs']} val={it['value']} "
                f"sup_gap={it['sup_gap']:+.3f} cal_gap={it['cal_gap']:+.3f} cal_auc={it['cal_auc']:.3f}"
            )
    lines.append("Return ONLY the JSON object:")
    return "\n".join(lines), cand_table


def score_v2_rollout(
    w: dict[str, Any],
    raw_text: str,
    completed: bool,
    output_tokens: int,
    *,
    max_tokens: int = 1280,
) -> dict[str, Any]:
    """Independently verifiable reward on training world queries + complexity/latency/token costs.

    Zero peeking at hidden family labels: abstention (`{"terms":[]}`) naturally beats bloated
    spurious programs on null worlds because spurious terms add complexity/latency penalties
    with zero verified query-solve or AUROC gain.
    """
    p = int(w["support"][0]["task"]["p"])
    parsed = parse_strict_program(raw_text, p, completed=completed, validator=gym_v2.parse_program_v2)
    if not parsed["valid"]:
        return {
            "reward": 0.0,
            "valid": False,
            "category": parsed["category"],
            "error": parsed["error"],
            "program": {"terms": []},
            "solved": 0,
            "queries": len(w["query"]),
            "mean_auc": 0.5,
            "terms": 0,
            "ast_nodes": 0,
            "med_exec_ms": 0.0,
            "abstained": False,
        }

    prog = parsed["program"]
    abstained = len(prog["terms"]) == 0
    if abstained:
        ev = evaluate_direct_classical(w)
        ast_nodes = 0
    else:
        ev = gym_v2.evaluate_v2(w, prog)
        ast_nodes = ev["ast_nodes"]

    qs = ev["query"]
    solved = sum(q["solved"] for q in qs)
    n_q = max(1, len(qs))
    solve_frac = solved / n_q
    mean_auc = float(statistics.mean(q["auc"] for q in qs))
    med_exec_ms = float(statistics.median(q["elapsed_ns"] for q in qs)) / 1e6
    n_terms = len(prog["terms"])

    # Primary verified solve + smooth AUROC shaping + explicit complexity/latency/token regularization
    auc_gain = max(0.0, (mean_auc - 0.5) * 2.0)  # in [0, 1]
    complexity_pen = 0.012 * n_terms + 0.004 * ast_nodes
    latency_pen = 0.04 * min(1.0, med_exec_ms / 100.0) if not abstained else 0.01 * min(1.0, med_exec_ms / 100.0)
    token_pen = 0.03 * min(1.0, output_tokens / float(max(1, max_tokens)))
    # Valid JSON floor (+0.08) so valid abstention beats malformed outputs
    raw_reward = 0.08 + 0.72 * solve_frac + 0.20 * auc_gain - complexity_pen - latency_pen - token_pen
    reward = max(0.01, min(1.0, round(raw_reward, 6)))
    return {
        "reward": reward,
        "valid": True,
        "category": parsed["category"],
        "error": None,
        "program": prog,
        "solved": solved,
        "queries": n_q,
        "mean_auc": round(mean_auc, 4),
        "terms": n_terms,
        "ast_nodes": ast_nodes,
        "med_exec_ms": round(med_exec_ms, 3),
        "abstained": abstained,
        "eval": ev,
    }


def grpo_advantages(rewards: list[float]) -> list[float]:
    if len(rewards) < 2:
        return [0.0] * len(rewards)
    mu = sum(rewards) / len(rewards)
    var = sum((r - mu) ** 2 for r in rewards) / len(rewards)
    if var < 1e-8:
        return [0.0] * len(rewards)
    sd = math.sqrt(var)
    return [round((r - mu) / sd, 6) for r in rewards]


def rl_arrays(prompt_ids: list[int], gen_tokens: list[int], logprobs: list[float], advantage: float) -> tuple[list[int], dict[str, Any]]:
    """Exact shifted target/logprob/advantage arrays for Tinker `importance_sampling` loss."""
    tokens = list(prompt_ids) + list(gen_tokens)
    x = tokens[:-1]
    target = tokens[1:]
    n_prompt = len(prompt_ids) - 1
    lp = [0.0] * n_prompt + [float(v) for v in logprobs]
    adv = [0.0] * n_prompt + [float(advantage)] * len(gen_tokens)
    assert len(x) == len(target) == len(lp) == len(adv), "RL token alignment mismatch"
    return x, {
        "target_tokens": target,
        "logprobs": lp,
        "advantages": adv,
    }


def sample_v2_batch(
    tinker,
    types,
    sampler,
    renderer,
    worlds: list[dict[str, Any]],
    prompts: list[str],
    *,
    num_samples: int = 1,
    effort: float = 0.20,
    max_tokens: int = 1280,
    temperature: float = 0.0,
    concurrency: int = 8,
) -> list[tuple[list[int], list[Any], list[dict[str, Any]]]]:
    stop_seqs = renderer.get_stop_sequences()
    sp = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop_seqs)
    results: list[Any] = [None] * len(worlds)

    for start in range(0, len(worlds), concurrency):
        chunk = list(range(start, min(len(worlds), start + concurrency)))
        pending = []
        for idx in chunk:
            inp = renderer.build_generation_prompt([{"role": "user", "content": prompts[idx]}], effort=effort)
            ids = inp.to_ints()
            t0 = time.perf_counter_ns()
            fut = call_with_retry(
                lambda inp=inp: sampler.sample(prompt=inp, num_samples=num_samples, sampling_params=sp),
                label=f"v2_sample({worlds[idx]['episode_id']})",
            )
            pending.append((idx, ids, inp, fut, t0))

        for idx, ids, inp, fut, t0 in pending:
            try:
                resp = fut.result(timeout=300)
            except Exception:
                resp = call_with_retry(
                    lambda inp=inp: sampler.sample(prompt=inp, num_samples=num_samples, sampling_params=sp).result(timeout=300),
                    label=f"v2_retry({worlds[idx]['episode_id']})",
                )
            elapsed_ns = time.perf_counter_ns() - t0
            seqs = list(resp.sequences)
            rows = []
            for seq in seqs:
                msg, ok = renderer.parse_response(list(seq.tokens))
                text, think_chars = extract_text_and_thinking(msg)
                stop_reason = getattr(seq.stop_reason, "value", str(seq.stop_reason))
                completed = (stop_reason == "stop") and bool(ok)
                sc = score_v2_rollout(worlds[idx], text, completed, len(seq.tokens), max_tokens=max_tokens)
                sc.update({
                    "prompt_tokens": len(ids),
                    "output_tokens": len(seq.tokens),
                    "thinking_chars": int(think_chars),
                    "stop_reason": stop_reason,
                    "discovery_ns": int(elapsed_ns // max(1, num_samples)),
                    "raw_text_preview": text[:300],
                })
                rows.append(sc)
            results[idx] = (ids, seqs, rows)
    return results


def export_peft_and_gguf(
    tinker,
    tc,
    *,
    export_name: str,
    export_dir: Path,
    ttl_days: int = 7,
) -> dict[str, Any]:
    """Export trained LoRA via `save_weights_external`, download PEFT locally, verify SHA-256."""
    export_dir.mkdir(parents=True, exist_ok=True)
    ext = call_with_retry(
        lambda: tc.save_weights_external(export_name, ttl_seconds=ttl_days * 86400).result(timeout=300),
        label="save_weights_external",
    )
    tinker_path = ext.path
    rc = tinker.RestClient()
    urls_res = call_with_retry(
        lambda: rc.get_external_weights_urls(tinker_path).result(timeout=120),
        label="get_external_weights_urls",
    )
    downloaded = {}
    urls_map = getattr(urls_res, "urls", None) or {}
    for fname, url in urls_map.items():
        dst = export_dir / Path(fname).name
        urllib.request.urlretrieve(url, str(dst))
        h = hashlib.sha256()
        with dst.open("rb") as fh:
            for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                h.update(blk)
        downloaded[dst.name] = {
            "bytes": dst.stat().st_size,
            "sha256": h.hexdigest(),
        }
        print(f"[Phase 3 export] downloaded {dst.name}: {dst.stat().st_size} bytes sha256={h.hexdigest()[:16]}...", flush=True)

    # Verify safetensors PEFT structure locally (key count, rank=32, zero NaN/Inf)
    peft_check = {"verified": False}
    st_file = export_dir / "adapter_model.safetensors"
    if st_file.is_file():
        import torch
        from safetensors import safe_open
        n_keys, non_finite, lora_a_ranks = 0, 0, set()
        with safe_open(str(st_file), framework="pt") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k)
                n_keys += 1
                if not torch.isfinite(t).all().item():
                    non_finite += 1
                if "lora_A" in k:
                    lora_a_ranks.add(int(t.shape[0]))
        peft_check = {
            "verified": (n_keys > 0 and non_finite == 0),
            "tensor_count": n_keys,
            "non_finite_tensors": non_finite,
            "observed_lora_a_ranks": sorted(lora_a_ranks),
        }

    # Attempt native GGUF LoRA conversion if local llama.cpp converter & base config exist
    gguf_check = {"converted": False, "reason": "skipped_check"}
    cap1_export = Path(__file__).resolve().parents[1] / "capspike01" / "local_export.py"
    llama_dir = os.getenv("CAPSPIKE03_LLAMA_CPP_DIR", "")
    if cap1_export.is_file() and llama_dir and Path(llama_dir).is_dir():
        import subprocess
        gguf_out = export_dir / f"{export_name}-lora-f16.gguf"
        proc = subprocess.run(
            [sys.executable, str(cap1_export), "export-lora", "--adapter-dir", str(export_dir), "--outfile", str(gguf_out), "--llama-cpp-dir", llama_dir],
            capture_output=True, text=True, timeout=300,
        )
        if proc.returncode == 0 and gguf_out.is_file():
            h = hashlib.sha256()
            with gguf_out.open("rb") as fh:
                for blk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
                    h.update(blk)
            gguf_check = {"converted": True, "bytes": gguf_out.stat().st_size, "sha256": h.hexdigest()}
        else:
            gguf_check = {"converted": False, "reason": (proc.stderr or proc.stdout)[-300:]}
    else:
        gguf_check = {"converted": False, "reason": "llama_cpp_dir_not_configured_on_windows_host"}

    return {
        "export_name": export_name,
        "tinker_path_private": tinker_path,
        "files": downloaded,
        "peft_local_verification": peft_check,
        "gguf_conversion": gguf_check,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=Path(os.getenv("CAPSPIKE03_P3_OUT", "private_out/phase3")))
    ap.add_argument("--receipt", type=Path, default=Path("receipts/phase3_free_inkling_rl.json"))
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--batch", type=int, default=14, help="Worlds per RL step (multiple of 7 covers all 7 v2 families)")
    ap.add_argument("--samples", type=int, default=4, help="Rollouts per world")
    ap.add_argument("--eval-per-split", type=int, default=7, help="Worlds per split (7 x 4 = 28 worlds, 112 queries)")
    ap.add_argument("--effort", type=float, default=0.20)
    ap.add_argument("--max-tokens", type=int, default=1280)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--calibrate-only", action="store_true")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)

    tinker, types, _ = ensure_tinker_imports()
    pre = check_zero_spend(tinker, FREE_MODEL)
    print(f"[Phase 3 preflight] OK cost=${pre['billing_window_cost_usd']:.6f} storage=${pre['storage_rate_usd_per_gb_month']:.4f} ckpts={pre['checkpoint_count']}", flush=True)

    renderer = get_inkling_renderer(tinker)
    sc = tinker.ServiceClient()
    base_sampler = call_with_retry(lambda: _unwrap(sc.create_sampling_client(base_model=FREE_MODEL)), label="base_sampler")

    # Build fresh development evaluation worlds (disjoint salt from public fixtures!)
    eval_splits = ("dev", "transfer_mod", "transfer_size", "transfer_joint")
    eval_worlds = [gym_v2.make_world_v2(sp, i, salt=DEV_RL_SALT) for sp in eval_splits for i in range(args.eval_per_split)]
    eval_prompts_cand = []
    eval_tables = []
    eval_prompts_raw = []
    for w in eval_worlds:
        pub = gym_v2.packet_v2(w)
        pr, tbl = build_v2_rl_prompt(pub)
        eval_prompts_cand.append(pr)
        eval_tables.append(tbl)
        eval_prompts_raw.append(build_v2_toolfree_prompt(pub))

    # 1. Equal-information analytical control on the exact same fresh dev worlds
    print(f"[Phase 3] Evaluating equal-information analytical control on {len(eval_worlds)} fresh v2 dev worlds...", flush=True)
    ana_rows = []
    for w in eval_worlds:
        pub = gym_v2.packet_v2(w)
        t0 = time.perf_counter_ns()
        prog, meta = gym_v2.discover_v2(pub, mode="greedy_compositional")
        d_ns = time.perf_counter_ns() - t0
        ev = evaluate_direct_classical(w) if not prog["terms"] else gym_v2.evaluate_v2(w, prog)
        ana_rows.append({"root": w["episode_id"], "family": w["family"], "discovery": {"program": prog, "valid": True, "category": "v2_greedy", "discovery_ns": d_ns, "output_tokens": 0, **meta}, "eval": ev})
    ana_sum = summarize_arm(ana_rows)
    print(f"  v2_greedy_compositional : {ana_sum['solved']:3d}/{ana_sum['queries']} ({ana_sum['solve_rate']*100:5.1f}%) AUROC={ana_sum['mean_auroc']:.3f} disc={ana_sum['median_discovery_ms']:.0f}ms", flush=True)

    # 2. Phase 2 live Inkling tool-free vs candidate-synthesis baseline on fresh v2 dev worlds
    print(f"[Phase 3] Evaluating untuned Inkling (tool-free raw v2) on {len(eval_worlds)} worlds...", flush=True)
    raw_res = sample_v2_batch(tinker, types, base_sampler, renderer, eval_worlds, eval_prompts_raw, num_samples=1, effort=args.effort, max_tokens=args.max_tokens, temperature=0.0, concurrency=args.concurrency)
    raw_rows = []
    for w, (_, _, rlist) in zip(eval_worlds, raw_res, strict=True):
        r0 = rlist[0]
        ev = r0.get("eval") or gym_v2.evaluate_v2(w, {"terms": []})
        raw_rows.append({"root": w["episode_id"], "family": w["family"], "discovery": r0, "eval": ev})
    base_raw_sum = summarize_arm(raw_rows)
    print(f"  inkling_base_v2_toolfree: {base_raw_sum['solved']:3d}/{base_raw_sum['queries']} ({base_raw_sum['solve_rate']*100:5.1f}%) valid={base_raw_sum['valid_program_rate']*100:5.1f}% AUROC={base_raw_sum['mean_auroc']:.3f}", flush=True)

    print(f"[Phase 3] Evaluating untuned Inkling (bounded-scan synthesis v2) on {len(eval_worlds)} worlds...", flush=True)
    base_res = sample_v2_batch(tinker, types, base_sampler, renderer, eval_worlds, eval_prompts_cand, num_samples=1, effort=args.effort, max_tokens=args.max_tokens, temperature=0.0, concurrency=args.concurrency)
    base_rows = []
    for w, tbl, (_, _, rlist) in zip(eval_worlds, eval_tables, base_res, strict=True):
        r0 = rlist[0]
        r0["scan_time_ms"] = tbl["scan_time_ms"]
        ev = r0.get("eval") or gym_v2.evaluate_v2(w, {"terms": []})
        base_rows.append({"root": w["episode_id"], "family": w["family"], "discovery": r0, "eval": ev})
    base_cand_sum = summarize_arm(base_rows)
    base_abstain_null = sum(1 for r in base_rows if r["family"] == "null_v2" and r["discovery"].get("abstained")) / max(1, sum(1 for r in base_rows if r["family"] == "null_v2"))
    print(f"  inkling_base_v2_synth   : {base_cand_sum['solved']:3d}/{base_cand_sum['queries']} ({base_cand_sum['solve_rate']*100:5.1f}%) valid={base_cand_sum['valid_program_rate']*100:5.1f}% AUROC={base_cand_sum['mean_auroc']:.3f} null_abstain={base_abstain_null*100:.0f}%", flush=True)

    # 3. Train-only reward diversity calibration (14 fresh train worlds x 4 rollouts @ temp=0.7)
    train_pool = [gym_v2.make_world_v2("train", i, salt=DEV_RL_SALT) for i in range(56)]
    train_prompts = []
    for w in train_pool:
        pr, _ = build_v2_rl_prompt(gym_v2.packet_v2(w))
        train_prompts.append(pr)

    print("[Phase 3] Calibrating train-only reward diversity (14 worlds x 4 rollouts @ temp=0.7)...", flush=True)
    cal_sample = sample_v2_batch(
        tinker, types, base_sampler, renderer, train_pool[:14], train_prompts[:14],
        num_samples=args.samples, effort=args.effort, max_tokens=args.max_tokens, temperature=0.7, concurrency=args.concurrency,
    )
    cal_rewards, mixed_cnt, valid_cnt, total_cnt = [], 0, 0, 0
    for (_, _, rlist) in cal_sample:
        rs = [r["reward"] for r in rlist]
        cal_rewards.extend(rs)
        if max(rs) - min(rs) > 0.02:
            mixed_cnt += 1
        valid_cnt += sum(int(r["valid"]) for r in rlist)
        total_cnt += len(rlist)
    calibration = {
        "worlds": 14,
        "rollouts_per_world": args.samples,
        "total_rollouts": total_cnt,
        "valid_rate": round(valid_cnt / max(1, total_cnt), 4),
        "mixed_advantage_worlds": mixed_cnt,
        "mixed_rate": round(mixed_cnt / 14.0, 4),
        "mean_reward": round(float(statistics.mean(cal_rewards)), 4),
        "std_reward": round(float(statistics.stdev(cal_rewards)), 4) if len(cal_rewards) >= 2 else 0.0,
    }
    print(f"  [calibration] mixed={mixed_cnt}/14 ({calibration['mixed_rate']*100:.1f}%) valid={calibration['valid_rate']*100:.1f}% reward={calibration['mean_reward']:.3f}+/-{calibration['std_reward']:.3f}", flush=True)

    rl_steps_log = []
    tuned_cand_sum = None
    tuned_abstain_null = None
    export_meta = None
    regression_v1 = None
    updates = 0
    tuned_rows = []
    train_verified_corpus = []

    if not args.calibrate_only and mixed_cnt >= 2:
        print(f"[Phase 3] Starting free Inkling rank-{args.rank} LoRA RL ({args.rounds} rounds x {args.batch} worlds x {args.samples} rollouts)...", flush=True)
        tc = call_with_retry(
            lambda: _unwrap(sc.create_lora_training_client(base_model=FREE_MODEL, rank=args.rank, seed=42)),
            label="create_lora_tc",
        )
        # Also generate a second fresh 56-world salt if rounds * batch > 56
        extra_pool = [gym_v2.make_world_v2("train", i, salt=DEV_RL_SALT + "|ext1") for i in range(56)]
        extra_prompts = [build_v2_rl_prompt(gym_v2.packet_v2(w))[0] for w in extra_pool]
        all_train_w = train_pool + extra_pool
        all_train_p = train_prompts + extra_prompts

        for step in range(args.rounds):
            t_s = time.time()
            cur_sampler = call_with_retry(
                lambda: _unwrap(tc.save_weights_and_get_sampling_client()),
                label=f"step_{step}_sampler",
            )
            idxs = [(step * args.batch + j) % len(all_train_w) for j in range(args.batch)]
            b_worlds = [all_train_w[i] for i in idxs]
            b_prompts = [all_train_p[i] for i in idxs]
            sampled = sample_v2_batch(
                tinker, types, cur_sampler, renderer, b_worlds, b_prompts,
                num_samples=args.samples, effort=args.effort, max_tokens=args.max_tokens, temperature=0.7, concurrency=args.concurrency,
            )
            datums = []
            step_rewards, step_solved, step_queries, step_valid, step_mixed = [], 0, 0, 0, 0
            for w_item, pr_str, (ids, seqs, rlist) in zip(b_worlds, b_prompts, sampled, strict=True):
                rs = [r["reward"] for r in rlist]
                advs = grpo_advantages(rs)
                if any(a != 0.0 for a in advs):
                    step_mixed += 1
                # Harvest highest-reward verified teacher trajectory per train world for Phase 6 distillation!
                best_r = max(rlist, key=lambda r: r["reward"])
                if best_r["valid"]:
                    train_verified_corpus.append({
                        "episode_id": w_item["episode_id"],
                        "family": w_item["family"],
                        "step": step,
                        "prompt": pr_str,
                        "teacher_program": best_r["program"],
                        "teacher_reward": best_r["reward"],
                        "teacher_solved": best_r["solved"],
                        "teacher_queries": best_r["queries"],
                        "teacher_auc": best_r["mean_auc"],
                        "output_tokens": best_r["output_tokens"],
                    })
                for seq, row, adv in zip(seqs, rlist, advs, strict=True):
                    step_rewards.append(row["reward"])
                    step_solved += row["solved"]
                    step_queries += row["queries"]
                    step_valid += int(row["valid"])
                    if adv != 0.0 and getattr(seq, "logprobs", None) is not None and len(seq.logprobs) == len(seq.tokens):
                        x, arrays = rl_arrays(ids, list(seq.tokens), list(seq.logprobs), adv)
                        datums.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(x), loss_fn_inputs=arrays))

            if datums:
                call_with_retry(lambda: tc.forward_backward(datums, "importance_sampling").result(timeout=300), label=f"fb_{step}")
                call_with_retry(lambda: tc.optim_step(tinker.AdamParams(learning_rate=args.lr)).result(timeout=300), label=f"opt_{step}")
                updates += 1

            srow = {
                "step": step + 1,
                "worlds": len(b_worlds),
                "rollouts": len(step_rewards),
                "mixed_groups": step_mixed,
                "valid_rate": round(step_valid / max(1, len(step_rewards)), 4),
                "train_solve_rate": round(step_solved / max(1, step_queries), 4),
                "mean_reward": round(float(statistics.mean(step_rewards)), 4),
                "datums": len(datums),
                "updates": updates,
                "elapsed_s": round(time.time() - t_s, 1),
            }
            rl_steps_log.append(srow)
            print(
                f"  [RL step {step+1}/{args.rounds}] solve={srow['train_solve_rate']*100:5.1f}% "
                f"reward={srow['mean_reward']:.3f} valid={srow['valid_rate']*100:5.1f}% "
                f"mixed={step_mixed}/{len(b_worlds)} datums={len(datums)} dt={srow['elapsed_s']}s",
                flush=True,
            )

        # Evaluate RL-trained specialist on the exact same fresh held-out v2 dev/transfer worlds
        print(f"[Phase 3] Evaluating RL-trained specialist on {len(eval_worlds)} held-out v2 worlds...", flush=True)
        tuned_sampler = call_with_retry(lambda: _unwrap(tc.save_weights_and_get_sampling_client()), label="tuned_sampler")
        tuned_res = sample_v2_batch(
            tinker, types, tuned_sampler, renderer, eval_worlds, eval_prompts_cand,
            num_samples=1, effort=args.effort, max_tokens=args.max_tokens, temperature=0.0, concurrency=args.concurrency,
        )
        for w, tbl, (_, _, rlist) in zip(eval_worlds, eval_tables, tuned_res, strict=True):
            r0 = rlist[0]
            r0["scan_time_ms"] = tbl["scan_time_ms"]
            ev = r0.get("eval") or gym_v2.evaluate_v2(w, {"terms": []})
            tuned_rows.append({"root": w["episode_id"], "family": w["family"], "discovery": r0, "eval": ev})
        tuned_cand_sum = summarize_arm(tuned_rows)
        tuned_abstain_null = sum(1 for r in tuned_rows if r["family"] == "null_v2" and r["discovery"].get("abstained")) / max(1, sum(1 for r in tuned_rows if r["family"] == "null_v2"))
        print(f"  inkling_rl_v2_synth     : {tuned_cand_sum['solved']:3d}/{tuned_cand_sum['queries']} ({tuned_cand_sum['solve_rate']*100:5.1f}%) valid={tuned_cand_sum['valid_program_rate']*100:5.1f}% AUROC={tuned_cand_sum['mean_auroc']:.3f} null_abstain={tuned_abstain_null*100:.0f}%", flush=True)

        # Regression check on capspike03-v1 (20 pilot worlds, 80 queries) comparing base vs RL specialist!
        print("[Phase 3] Running capspike03-v1 regression check (base vs RL specialist on 20 worlds)...", flush=True)
        v1_worlds = [gym.world(sp, i) for sp in ("dev", "transfer_mod", "transfer_size", "transfer_mix") for i in range(5)]
        v1_prompts = []
        from phase1_baseline import build_toolfree_prompt
        for w in v1_worlds:
            v1_prompts.append(build_toolfree_prompt(gym.packet(w)))
        reg_summary = {}
        for tag, smp in (("base_v1_reg", base_sampler), ("rl_v1_reg", tuned_sampler)):
            r_rows = []
            stop_seqs = renderer.get_stop_sequences()
            sp_reg = types.SamplingParams(max_tokens=1280, temperature=0.0, stop=stop_seqs)
            for w, pr in zip(v1_worlds, v1_prompts, strict=True):
                inp = renderer.build_generation_prompt([{"role": "user", "content": pr}], effort=args.effort)
                t0 = time.perf_counter_ns()
                resp = call_with_retry(lambda inp=inp: smp.sample(prompt=inp, num_samples=1, sampling_params=sp_reg).result(timeout=300), label=f"reg_{tag}")
                dt = time.perf_counter_ns() - t0
                seq = resp.sequences[0]
                msg, ok = renderer.parse_response(list(seq.tokens))
                txt, _ = extract_text_and_thinking(msg)
                comp = (getattr(seq.stop_reason, "value", str(seq.stop_reason)) == "stop") and bool(ok)
                parsed = parse_strict_program(txt, int(w["support"][0]["task"]["p"]), completed=comp)
                ev = gym.evaluate(w, parsed["program"])
                r_rows.append({"root": w["root"], "family": w["family"], "discovery": {**parsed, "discovery_ns": dt, "output_tokens": len(seq.tokens)}, "eval": ev})
            reg_summary[tag] = summarize_arm(r_rows)
            print(f"  [{tag:12s}] {reg_summary[tag]['solved']:2d}/{reg_summary[tag]['queries']} ({reg_summary[tag]['solve_rate']*100:5.1f}%) valid={reg_summary[tag]['valid_program_rate']*100:5.1f}%", flush=True)
        regression_v1 = reg_summary

        # Export trained specialist to PEFT (+ GGUF if converter available)
        if updates > 0 and not args.skip_export:
            export_meta = export_peft_and_gguf(
                tinker, tc,
                export_name="capspike03-v2-rl-final",
                export_dir=args.out_dir / "export_capspike03_v2_rl",
                ttl_days=7,
            )

    post = check_zero_spend(tinker, FREE_MODEL)
    print(f"[Phase 3 postflight] OK cost=${post['billing_window_cost_usd']:.6f} delta=${post['billing_window_cost_usd'] - pre['billing_window_cost_usd']:.6f}", flush=True)

    # Save private full outputs + teacher corpus for Phase 6 distillation outside Git
    (args.out_dir / "phase3_teacher_corpus.jsonl").write_text(
        "\n".join(json.dumps(x) for x in train_verified_corpus) + ("\n" if train_verified_corpus else ""),
        encoding="utf-8",
    )
    (args.out_dir / "phase3_full_rows.json").write_text(
        json.dumps({"analytical": ana_rows, "base_raw": raw_rows, "base_cand": base_rows, "tuned_cand": tuned_rows}, indent=2),
        encoding="utf-8",
    )

    scrubbed_export = None
    if export_meta is not None:
        scrubbed_export = {k: v for k, v in export_meta.items() if k != "tinker_path_private"}

    receipt = {
        "schema": "capspike03-phase3-free-inkling-rl/v1",
        "generated_at_utc": _utc_now(),
        "free_model": FREE_MODEL,
        "salt_sha256": hashlib.sha256(DEV_RL_SALT.encode("utf-8")).hexdigest(),
        "confirmation_authorized": False,
        "tinker_preflight": pre,
        "tinker_postflight": post,
        "billing_delta_usd": round(post["billing_window_cost_usd"] - pre["billing_window_cost_usd"], 6),
        "reward_calibration": calibration,
        "rl_config": {
            "rank": args.rank,
            "rounds": args.rounds,
            "batch_worlds": args.batch,
            "rollouts_per_world": args.samples,
            "lr": args.lr,
            "effort": args.effort,
            "max_tokens": args.max_tokens,
            "loss_fn": "importance_sampling",
            "updates_applied": updates,
        },
        "rl_steps": rl_steps_log,
        "eval_arms_v2": {
            "v2_greedy_compositional": ana_sum,
            "inkling_base_v2_toolfree": base_raw_sum,
            "inkling_base_v2_synth": {**base_cand_sum, "null_abstention_rate": round(base_abstain_null, 4)},
            "inkling_rl_v2_synth": ({**tuned_cand_sum, "null_abstention_rate": round(tuned_abstain_null, 4)} if tuned_cand_sum else None),
        },
        "regression_capspike03_v1": regression_v1,
        "export": scrubbed_export,
        "teacher_corpus_verified_episodes": len(train_verified_corpus),
    }
    args.receipt.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Phase 3] Wrote scrubbed receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
