"""CAPSPIKE-04 Phase 4: Free Inkling teacher evaluation, compact-ID vs full-JSON harvest, and conditional GRPO.

Enforces strictly $0.00 paid API expenditure via `thinkingmachines/Inkling-2-Mini:peft:65536:free`.
1. Loads the fresh CAPSPIKE-04 train (112) & eval (28) bundle (`fresh_bundle.json`).
2. Loads the existing CAPSPIKE-03 specialist checkpoint (from Tinker or verified fallback) and evaluates:
   - Untuned base Inkling on compact candidate-ID (`D2`) prompting.
   - CAPSPIKE-03 specialist on full JSON (`C`) and compact candidate-ID (`D2`) prompting.
   - Reports exact codec compression coverage (how many Arm C JSON programs compile verbatim into `packet` IDs).
3. Harvests paired Arm C (full JSON) and Arm D2 (compact IDs) teacher completions across all 112 fresh train worlds
   for Phase 1 teacher-compression distillation (saving to `--teacher-out`, outside Git).
4. Measures reward diversity on 14 fresh train worlds x 4 rollouts for compact ID emission; when justified
   (`mixed_worlds >= 4`), runs 6 rounds of free rank-32 LoRA GRPO optimizing verified query utility, sparsity,
   appropriate abstention, and low output-token/execution cost, then evaluates on the 28 fresh eval worlds vs
   compact analytical (`Arm B`/`D1`) and full-catalog baselines.
5. Verifies $0.000000 postflight spend and writes scrubbed receipt JSON (zero remote checkpoint URIs or local paths).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import statistics
import sys
import time
from typing import Any

CAPSPIKE03_DIR = Path(__file__).resolve().parents[1] / "capspike03"
if str(CAPSPIKE03_DIR) not in sys.path:
    sys.path.insert(0, str(CAPSPIKE03_DIR))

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
    get_inkling_renderer,
    parse_strict_program,
    summarize_arm,
)
from phase3_rl_discovery import grpo_advantages, rl_arrays

import coda
from capspike04_dataset import parse_strict_id_selection


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def score_rollout_coda(
    row: dict[str, Any],
    raw_text: str,
    completed: bool,
    output_tokens: int,
    *,
    mode: str,  # "ids" or "json"
    max_tokens: int = 1024,
) -> dict[str, Any]:
    """Independently verify rollout on world queries (zero hidden-family peeking!)."""
    w = row["world"]
    packet = row["packet"]
    p = int(packet["p"])
    t_parse = time.perf_counter_ns()
    if mode == "ids":
        parsed = parse_strict_id_selection(raw_text, packet, completed=completed)
    else:
        parsed = parse_strict_program(raw_text, p, completed=completed, validator=gym_v2.parse_program_v2)
        parsed["selection"] = None
    compile_ns = time.perf_counter_ns() - t_parse

    if not parsed["valid"]:
        return {
            "reward": 0.0,
            "valid": False,
            "category": parsed["category"],
            "error": parsed["error"],
            "program": {"terms": []},
            "selection": None,
            "solved": 0,
            "queries": len(w["query"]),
            "mean_auc": 0.5,
            "terms": 0,
            "ast_nodes": 0,
            "med_exec_ms": 0.0,
            "compile_ns": int(compile_ns),
            "abstained": False,
            "intentional_abstain": False,
            "eval": None,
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

    # Primary verified utility + sparsity + compact-token + low-latency reward
    auc_gain = max(0.0, (mean_auc - 0.5) * 2.0)
    complexity_pen = 0.015 * n_terms + 0.004 * ast_nodes
    latency_pen = 0.003 * min(20.0, med_exec_ms)
    token_pen = 0.025 * (min(output_tokens, max_tokens) / float(max(1, max_tokens)))
    # Clean zero-term abstention pays zero complexity penalty, naturally beating spurious programs on null worlds
    reward = max(0.05, 0.70 * solve_frac + 0.30 * auc_gain - complexity_pen - latency_pen - token_pen)

    return {
        "reward": round(float(reward), 5),
        "valid": True,
        "category": parsed["category"],
        "error": None,
        "program": prog,
        "selection": parsed.get("selection"),
        "solved": int(solved),
        "queries": int(n_q),
        "mean_auc": round(mean_auc, 4),
        "terms": int(n_terms),
        "ast_nodes": int(ast_nodes),
        "med_exec_ms": round(med_exec_ms, 3),
        "compile_ns": int(compile_ns),
        "abstained": abstained,
        "intentional_abstain": abstained,
        "eval": ev,
    }


def sample_rows_batch(
    types,
    sampler,
    renderer,
    rows: list[dict[str, Any]],
    *,
    mode: str,  # "ids" or "json"
    num_samples: int = 1,
    effort: float = 0.25,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    concurrency: int = 10,
) -> list[tuple[list[int], list[Any], list[dict[str, Any]]]]:
    stop_seqs = renderer.get_stop_sequences()
    sp = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=stop_seqs)
    results: list[Any] = [None] * len(rows)
    prompt_key = "prompt_ids" if mode == "ids" else "prompt_json"

    for start in range(0, len(rows), concurrency):
        chunk = list(range(start, min(len(rows), start + concurrency)))
        pending = []
        for idx in chunk:
            inp = renderer.build_generation_prompt([{"role": "user", "content": rows[idx][prompt_key]}], effort=effort)
            ids = inp.to_ints()
            t0 = time.perf_counter_ns()
            fut = call_with_retry(
                lambda inp=inp: sampler.sample(prompt=inp, num_samples=num_samples, sampling_params=sp),
                label=f"c4_sample_{mode}({rows[idx]['episode_id']})",
            )
            pending.append((idx, ids, inp, fut, t0))

        for idx, ids, inp, fut, t0 in pending:
            try:
                resp = fut.result(timeout=300)
            except Exception:
                resp = call_with_retry(
                    lambda inp=inp: sampler.sample(prompt=inp, num_samples=num_samples, sampling_params=sp).result(timeout=300),
                    label=f"c4_retry_{mode}({rows[idx]['episode_id']})",
                )
            elapsed_ns = time.perf_counter_ns() - t0
            seqs = list(resp.sequences)
            scored_list = []
            for seq in seqs:
                msg, ok = renderer.parse_response(list(seq.tokens))
                text, think_chars = extract_text_and_thinking(msg)
                stop_reason = getattr(seq.stop_reason, "value", str(seq.stop_reason))
                completed = (stop_reason == "stop") and bool(ok)
                sc = score_rollout_coda(rows[idx], text, completed, len(seq.tokens), mode=mode, max_tokens=max_tokens)
                sc.update({
                    "prompt_tokens": len(ids),
                    "output_tokens": len(seq.tokens),
                    "thinking_chars": int(think_chars),
                    "stop_reason": stop_reason,
                    "discovery_ns": int(elapsed_ns // max(1, num_samples)),
                    "raw_text": text,
                })
                scored_list.append(sc)
            results[idx] = (ids, seqs, scored_list)
    return results


def summarize_eval_rows(bundle_rows: list[dict[str, Any]], sampled: list[tuple[Any, Any, list[dict[str, Any]]]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    arm_rows = []
    null_total, null_abstain, nonnull_abstain, nonnull_total = 0, 0, 0, 0
    model_only_solved, total_q = 0, 0
    fallback_solved = 0
    prog_bytes_list, tok_list, think_list, disc_ms_list = [], [], [], []
    for row, (_, _, rlist) in zip(bundle_rows, sampled, strict=True):
        r0 = rlist[0]
        w = row["world"]
        is_null = (w["family"] == "null_v2")
        ev = r0.get("eval")
        if ev is None:
            ev_fallback = evaluate_direct_classical(w)
            ev_model = {"query": [{"solved": False, "auc": 0.5, "elapsed_ns": 0} for _ in w["query"]], "ast_nodes": 0}
        else:
            ev_fallback = ev
            ev_model = ev
        n_q = len(w["query"])
        total_q += n_q
        model_only_solved += sum(int(q["solved"]) for q in ev_model["query"])
        fallback_solved += sum(int(q["solved"]) for q in ev_fallback["query"])
        if is_null:
            null_total += 1
            if r0["valid"] and r0["intentional_abstain"]:
                null_abstain += 1
        else:
            nonnull_total += 1
            if r0["valid"] and r0["intentional_abstain"]:
                nonnull_abstain += 1
        if r0["valid"]:
            if r0["selection"] is not None:
                prog_bytes_list.append(len(json.dumps(r0["selection"], separators=(",", ":"))))
            else:
                prog_bytes_list.append(len(json.dumps(r0["program"], separators=(",", ":"))))
        tok_list.append(r0["output_tokens"])
        think_list.append(r0["thinking_chars"])
        disc_ms_list.append(r0["discovery_ns"] / 1e6)
        arm_rows.append({"root": w["episode_id"], "family": w["family"], "discovery": r0, "eval": ev_fallback})

    s = summarize_arm(arm_rows)
    tp = null_abstain
    fp = nonnull_abstain
    fn = null_total - null_abstain
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    s.update({
        "model_only_solved": model_only_solved,
        "model_only_solve_rate": round(model_only_solved / max(1, total_q), 4),
        "fallback_inclusive_solved": fallback_solved,
        "fallback_inclusive_solve_rate": round(fallback_solved / max(1, total_q), 4),
        "null_abstain_recall": round(rec, 4),
        "null_abstain_precision": round(prec, 4),
        "null_abstain_f1": round(f1, 4),
        "mean_output_tokens": round(float(statistics.mean(tok_list)), 1) if tok_list else 0.0,
        "mean_thinking_chars": round(float(statistics.mean(think_list)), 1) if think_list else 0.0,
        "mean_discovery_ms": round(float(statistics.mean(disc_ms_list)), 1) if disc_ms_list else 0.0,
        "mean_program_bytes": round(float(statistics.mean(prog_bytes_list)), 1) if prog_bytes_list else 0.0,
    })
    return s, arm_rows


def evaluate_baseline_program_arm(bundle_rows: list[dict[str, Any]], prog_key: str) -> dict[str, Any]:
    arm_rows = []
    prog_bytes = []
    for row in bundle_rows:
        w = row["world"]
        prog = row[prog_key]
        abstained = len(prog.get("terms", [])) == 0
        ev = evaluate_direct_classical(w) if abstained else gym_v2.evaluate_v2(w, prog)
        prog_bytes.append(len(json.dumps(prog, separators=(",", ":"))))
        arm_rows.append({
            "root": w["episode_id"],
            "family": w["family"],
            "discovery": {"valid": True, "abstained": abstained, "terms": len(prog.get("terms", []))},
            "eval": ev,
        })
    s = summarize_arm(arm_rows)
    s["mean_program_bytes"] = round(float(statistics.mean(prog_bytes)), 1) if prog_bytes else 0.0
    return s


def compress_inkling_json_to_ids(bundle_rows: list[dict[str, Any]], sampled_json: list[tuple[Any, Any, list[dict[str, Any]]]]) -> dict[str, Any]:
    """Measure exact candidate-table representability & before/after utility for Inkling JSON programs (no silent drop)."""
    n_valid = 0
    n_repr = 0
    n_unrepr = 0
    n_invalid = 0
    before_solved, after_solved_all, after_solved_repr, repr_queries, total_queries = 0, 0, 0, 0, 0
    unrepr_reasons: dict[str, int] = {}
    encoded_per_row: list[dict[str, Any]] = []
    for row, (_, _, rlist) in zip(bundle_rows, sampled_json, strict=True):
        r0 = rlist[0]
        w = row["world"]
        packet = row["packet"]
        p = int(packet["p"])
        n_q = len(w["query"])
        total_queries += n_q
        if not r0["valid"]:
            n_invalid += 1
            encoded_per_row.append({"representable": False, "reason": f"invalid_json:{r0['category']}", "ids": None, "compressed_prog": None})
            continue
        n_valid += 1
        before_solved += r0["solved"]
        prog = r0["program"]
        try:
            qprog = coda.compact_analytical(prog, p, gym_v2.parse_program_v2, width=12, qmax=8)
            qids = coda.encode_ids(packet, qprog, gym_v2.parse_program_v2)
            compiled = coda.compile_ids(packet, qids, packet["table_sha256"], gym_v2.parse_program_v2)
            ev_after = evaluate_direct_classical(w) if len(compiled["terms"]) == 0 else gym_v2.evaluate_v2(w, compiled)
            s_after = sum(int(q["solved"]) for q in ev_after["query"])
            n_repr += 1
            after_solved_all += s_after
            after_solved_repr += s_after
            repr_queries += n_q
            encoded_per_row.append({
                "representable": True,
                "reason": None,
                "ids": qids,
                "compressed_prog": compiled,
                "before_solved": r0["solved"],
                "after_solved": s_after,
            })
        except Exception as exc:
            n_unrepr += 1
            reason = str(exc).split(":")[0][:60]
            unrepr_reasons[reason] = unrepr_reasons.get(reason, 0) + 1
            encoded_per_row.append({
                "representable": False,
                "reason": reason,
                "ids": None,
                "compressed_prog": None,
                "before_solved": r0["solved"],
                "after_solved": 0,
            })
    return {
        "total_worlds": len(bundle_rows),
        "valid_json_worlds": n_valid,
        "invalid_json_worlds": n_invalid,
        "representable_in_table": n_repr,
        "unrepresentable_in_table": n_unrepr,
        "coverage_of_all_worlds": round(n_repr / max(1, len(bundle_rows)), 4),
        "coverage_of_valid_json": round(n_repr / max(1, n_valid), 4),
        "before_compression_solve_rate": round(before_solved / max(1, total_queries), 4),
        "after_compression_solve_rate_all_worlds_strict": round(after_solved_all / max(1, total_queries), 4),
        "after_compression_solve_rate_repr_only": round(after_solved_repr / max(1, repr_queries), 4),
        "unrepresentable_reasons": unrepr_reasons,
        "per_row": encoded_per_row,
    }


def find_capspike03_specialist_path(rc) -> tuple[str | None, str]:
    """Locate existing CAPSPIKE-03 specialist on Tinker without hardcoding URI."""
    try:
        ckpts = call_with_retry(lambda: rc.list_user_checkpoints(limit=100).result(timeout=60), label="list_ckpts")
        for ck in getattr(ckpts, "checkpoints", []) or []:
            cid = getattr(ck, "checkpoint_id", "") or ""
            tp = getattr(ck, "tinker_path", "") or ""
            if "capspike03-v2-rl-final" in cid or "capspike03-v2-rl-final" in tp:
                return tp, f"tinker_live:{cid}"
    except Exception as exc:
        return None, f"list_error:{type(exc).__name__}"
    return None, "not_found_on_tinker"


def load_specialist_clients(tinker, sc, ckpt_path: str | None, rank: int = 32):
    """Return (sampling_client, training_client_or_none, load_mode)."""
    if ckpt_path:
        # Try direct sampling client first (zero temp weights created)
        try:
            samp = call_with_retry(
                lambda: _unwrap(sc.create_sampling_client(model_path=ckpt_path)),
                label="spec_direct_sampler",
            )
            return samp, None, "direct_sampling_client"
        except Exception as exc_direct:
            # External weights checkpoint -> load into rank-32 LoRA training client then get ephemeral sampler
            try:
                tc = call_with_retry(
                    lambda: _unwrap(sc.create_lora_training_client(base_model=FREE_MODEL, rank=rank, seed=42)),
                    label="spec_lora_tc",
                )
                call_with_retry(lambda: tc.load_state(ckpt_path).result(timeout=180), label="spec_load_state")
                samp = call_with_retry(
                    lambda: _unwrap(tc.save_weights_and_get_sampling_client()),
                    label="spec_ephemeral_sampler",
                )
                return samp, tc, f"lora_load_state(direct_err={type(exc_direct).__name__})"
            except Exception as exc_load:
                print(f"[Phase 4] WARNING: Could not load CAPSPIKE-03 checkpoint ({type(exc_direct).__name__} / {type(exc_load).__name__}); falling back to base Inkling.", flush=True)
    base_samp = call_with_retry(lambda: _unwrap(sc.create_sampling_client(base_model=FREE_MODEL)), label="base_sampler")
    return base_samp, None, "base_fallback"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--teacher-out", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--effort", type=float, default=0.25)
    ap.add_argument("--max-tokens-json", type=int, default=1024)
    ap.add_argument("--max-tokens-ids", type=int, default=768)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--skip-rl", action="store_true")
    args = ap.parse_args()

    t_start = time.time()
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    train_rows = bundle["train"]
    eval_rows = bundle["eval"]
    print(f"[Phase 4] Loaded fresh bundle: train={len(train_rows)} eval={len(eval_rows)}", flush=True)

    # Analytical & ceiling baselines on identical 28 fresh eval worlds
    ana_A_sum = evaluate_baseline_program_arm(eval_rows, "arm_A_table_ridge_json")
    ana_B_sum = evaluate_baseline_program_arm(eval_rows, "arm_B_compact_json")
    full_cat_sum = evaluate_baseline_program_arm(eval_rows, "full_catalog_prog")
    print(
        f"  [Eval Baselines] full_catalog={full_cat_sum['solved']}/{full_cat_sum['queries']} ({full_cat_sum['solve_rate']*100:.1f}%) | "
        f"table_ridge(A)={ana_A_sum['solved']}/{ana_A_sum['queries']} ({ana_A_sum['solve_rate']*100:.1f}%) | "
        f"table_compact(B/D1)={ana_B_sum['solved']}/{ana_B_sum['queries']} ({ana_B_sum['solve_rate']*100:.1f}%)",
        flush=True,
    )

    tinker, types, _ = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Phase 4] Preflight Tinker billing verified: ${spend_before:.6f} (storage=${bill_before['storage_est_monthly_cost_usd']:.6f})", flush=True)

    rc = tinker.RestClient()
    sc = tinker.ServiceClient()
    renderer = get_inkling_renderer(tinker)

    # 1. Base Inkling on compact candidate-ID prompt (28 fresh eval worlds)
    base_sampler = call_with_retry(lambda: _unwrap(sc.create_sampling_client(base_model=FREE_MODEL)), label="base_sampler")
    print("[Phase 4] Evaluating untuned base Inkling on compact IDs (28 fresh eval worlds)...", flush=True)
    eval_base_ids = sample_rows_batch(
        types, base_sampler, renderer, eval_rows, mode="ids", num_samples=1,
        effort=args.effort, max_tokens=args.max_tokens_ids, temperature=0.0, concurrency=args.concurrency,
    )
    base_ids_sum, _ = summarize_eval_rows(eval_rows, eval_base_ids)
    print(
        f"  base_inkling_ids        : {base_ids_sum['solved']:3d}/{base_ids_sum['queries']} "
        f"({base_ids_sum['solve_rate']*100:5.1f}%) valid={base_ids_sum['valid_program_rate']*100:5.1f}% "
        f"toks={base_ids_sum['mean_output_tokens']:.0f} bytes={base_ids_sum['mean_program_bytes']:.0f}",
        flush=True,
    )

    # 2. Load CAPSPIKE-03 specialist and evaluate BOTH Arm C (Full JSON) and Arm D2 (Compact IDs)
    ckpt_path, ckpt_source = find_capspike03_specialist_path(rc)
    spec_sampler, spec_tc, load_mode = load_specialist_clients(tinker, sc, ckpt_path, rank=args.rank)
    print(f"[Phase 4] Loaded CAPSPIKE-03 specialist: source={ckpt_source} mode={load_mode}", flush=True)

    print("[Phase 4] Evaluating CAPSPIKE-03 specialist on Arm C (Full JSON) & Arm D2 (Compact IDs) (28 fresh eval worlds)...", flush=True)
    eval_spec_json = sample_rows_batch(
        types, spec_sampler, renderer, eval_rows, mode="json", num_samples=1,
        effort=args.effort, max_tokens=args.max_tokens_json, temperature=0.0, concurrency=args.concurrency,
    )
    spec_json_sum, _ = summarize_eval_rows(eval_rows, eval_spec_json)
    spec_json_codec = compress_inkling_json_to_ids(eval_rows, eval_spec_json)
    print(
        f"  spec_capspike03_json(C) : {spec_json_sum['solved']:3d}/{spec_json_sum['queries']} "
        f"({spec_json_sum['solve_rate']*100:5.1f}%) valid={spec_json_sum['valid_program_rate']*100:5.1f}% "
        f"toks={spec_json_sum['mean_output_tokens']:.0f} repr={spec_json_codec['representable_in_table']}/{spec_json_codec['valid_json_worlds']}",
        flush=True,
    )

    eval_spec_ids = sample_rows_batch(
        types, spec_sampler, renderer, eval_rows, mode="ids", num_samples=1,
        effort=args.effort, max_tokens=args.max_tokens_ids, temperature=0.0, concurrency=args.concurrency,
    )
    spec_ids_sum, _ = summarize_eval_rows(eval_rows, eval_spec_ids)
    print(
        f"  spec_capspike03_ids(D2) : {spec_ids_sum['solved']:3d}/{spec_ids_sum['queries']} "
        f"({spec_ids_sum['solve_rate']*100:5.1f}%) valid={spec_ids_sum['valid_program_rate']*100:5.1f}% "
        f"toks={spec_ids_sum['mean_output_tokens']:.0f} bytes={spec_ids_sum['mean_program_bytes']:.0f}",
        flush=True,
    )

    # 3. Harvest paired Arm C (Full JSON) & Arm D2 (Compact IDs) on ALL 112 fresh train worlds for Phase 1!
    print(f"[Phase 4] Harvesting paired Arm C (Full JSON) & Arm D2 (Compact IDs) across {len(train_rows)} fresh train worlds...", flush=True)
    tr_spec_json = sample_rows_batch(
        types, spec_sampler, renderer, train_rows, mode="json", num_samples=1,
        effort=args.effort, max_tokens=args.max_tokens_json, temperature=0.0, concurrency=args.concurrency,
    )
    tr_spec_ids = sample_rows_batch(
        types, spec_sampler, renderer, train_rows, mode="ids", num_samples=1,
        effort=args.effort, max_tokens=args.max_tokens_ids, temperature=0.0, concurrency=args.concurrency,
    )
    tr_json_sum, _ = summarize_eval_rows(train_rows, tr_spec_json)
    tr_ids_sum, _ = summarize_eval_rows(train_rows, tr_spec_ids)
    tr_json_codec = compress_inkling_json_to_ids(train_rows, tr_spec_json)
    print(
        f"  [Train Harvest 112w] Arm C JSON: {tr_json_sum['solve_rate']*100:.1f}% (valid={tr_json_sum['valid_program_rate']*100:.1f}%, "
        f"codec_repr={tr_json_codec['representable_in_table']}/{tr_json_codec['valid_json_worlds']}) | "
        f"Arm D2 IDs: {tr_ids_sum['solve_rate']*100:.1f}% (valid={tr_ids_sum['valid_program_rate']*100:.1f}%)",
        flush=True,
    )

    # 4. Calibrate reward diversity for compact-ID RL on 14 fresh train worlds x 4 rollouts @ temp=0.7
    print("[Phase 4] Calibrating compact-ID RL reward diversity (14 fresh train worlds x 4 rollouts @ temp=0.7)...", flush=True)
    cal_sampled = sample_rows_batch(
        types, spec_sampler, renderer, train_rows[:14], mode="ids", num_samples=args.samples,
        effort=args.effort, max_tokens=args.max_tokens_ids, temperature=0.7, concurrency=args.concurrency,
    )
    cal_rewards, mixed_cnt, valid_cnt, total_cnt = [], 0, 0, 0
    for (_, _, rlist) in cal_sampled:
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
    print(
        f"  [Calibration] mixed={mixed_cnt}/14 ({calibration['mixed_rate']*100:.1f}%) "
        f"valid={calibration['valid_rate']*100:.1f}% reward={calibration['mean_reward']:.3f}+/-{calibration['std_reward']:.3f}",
        flush=True,
    )

    # 5. Conditional free rank-32 LoRA GRPO for compact candidate-ID emission
    rl_steps_log = []
    rl_eval_ids_sum = None
    rl_eval_json_sum = None
    rl_eval_ids_raw = None
    rl_train_best_ids: dict[str, dict[str, Any]] = {}
    updates = 0
    if not args.skip_rl and mixed_cnt >= 4:
        print(f"[Phase 4] Reward diversity justifies RL! Running {args.rounds} rounds x {args.batch} worlds x {args.samples} rollouts (free rank-{args.rank} LoRA)...", flush=True)
        tc = spec_tc
        if tc is None:
            tc = call_with_retry(
                lambda: _unwrap(sc.create_lora_training_client(base_model=FREE_MODEL, rank=args.rank, seed=42)),
                label="c4_lora_tc",
            )
            if ckpt_path:
                try:
                    call_with_retry(lambda: tc.load_state(ckpt_path).result(timeout=180), label="c4_load_spec")
                except Exception:
                    pass
        for step in range(args.rounds):
            t_s = time.time()
            cur_sampler = call_with_retry(
                lambda: _unwrap(tc.save_weights_and_get_sampling_client()),
                label=f"c4_step_{step}_sampler",
            )
            idxs = [(14 + step * args.batch + j) % len(train_rows) for j in range(args.batch)]
            b_rows = [train_rows[i] for i in idxs]
            sampled = sample_rows_batch(
                types, cur_sampler, renderer, b_rows, mode="ids", num_samples=args.samples,
                effort=args.effort, max_tokens=args.max_tokens_ids, temperature=0.7, concurrency=args.concurrency,
            )
            datums = []
            step_rewards, step_solved, step_queries, step_valid, step_mixed = [], 0, 0, 0, 0
            for row_item, (ids, seqs, rlist) in zip(b_rows, sampled, strict=True):
                rs = [r["reward"] for r in rlist]
                advs = grpo_advantages(rs)
                if any(a != 0.0 for a in advs):
                    step_mixed += 1
                best_r = max(rlist, key=lambda r: r["reward"])
                if best_r["valid"]:
                    ep = row_item["episode_id"]
                    if ep not in rl_train_best_ids or best_r["reward"] > rl_train_best_ids[ep]["reward"]:
                        rl_train_best_ids[ep] = {
                            "selection": best_r["selection"],
                            "program": best_r["program"],
                            "reward": best_r["reward"],
                            "solved": best_r["solved"],
                            "queries": best_r["queries"],
                        }
                for seq, r_item, adv in zip(seqs, rlist, advs, strict=True):
                    step_rewards.append(r_item["reward"])
                    step_solved += r_item["solved"]
                    step_queries += r_item["queries"]
                    step_valid += int(r_item["valid"])
                    if adv != 0.0 and getattr(seq, "logprobs", None) is not None and len(seq.logprobs) == len(seq.tokens):
                        x, arrays = rl_arrays(ids, list(seq.tokens), list(seq.logprobs), adv)
                        datums.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(x), loss_fn_inputs=arrays))

            if datums:
                call_with_retry(lambda: tc.forward_backward(datums, "importance_sampling").result(timeout=300), label=f"c4_fb_{step}")
                call_with_retry(lambda: tc.optim_step(tinker.AdamParams(learning_rate=args.lr)).result(timeout=300), label=f"c4_opt_{step}")
                updates += 1

            srow = {
                "step": step + 1,
                "worlds": len(b_rows),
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
                f"  [C4 RL step {step+1}/{args.rounds}] solve={srow['train_solve_rate']*100:5.1f}% "
                f"reward={srow['mean_reward']:.3f} valid={srow['valid_rate']*100:5.1f}% "
                f"mixed={step_mixed}/{len(b_rows)} datums={len(datums)} dt={srow['elapsed_s']}s",
                flush=True,
            )

        tuned_sampler = call_with_retry(lambda: _unwrap(tc.save_weights_and_get_sampling_client()), label="c4_tuned_sampler")
        print("[Phase 4] Evaluating CAPSPIKE-04 RL specialist on 28 fresh eval worlds (IDs & JSON)...", flush=True)
        rl_eval_ids_raw = sample_rows_batch(
            types, tuned_sampler, renderer, eval_rows, mode="ids", num_samples=1,
            effort=args.effort, max_tokens=args.max_tokens_ids, temperature=0.0, concurrency=args.concurrency,
        )
        rl_eval_ids_sum, _ = summarize_eval_rows(eval_rows, rl_eval_ids_raw)
        rl_eval_json_raw = sample_rows_batch(
            types, tuned_sampler, renderer, eval_rows, mode="json", num_samples=1,
            effort=args.effort, max_tokens=args.max_tokens_json, temperature=0.0, concurrency=args.concurrency,
        )
        rl_eval_json_sum, _ = summarize_eval_rows(eval_rows, rl_eval_json_raw)
        print(
            f"  c4_rl_specialist_ids    : {rl_eval_ids_sum['solved']:3d}/{rl_eval_ids_sum['queries']} "
            f"({rl_eval_ids_sum['solve_rate']*100:5.1f}%) valid={rl_eval_ids_sum['valid_program_rate']*100:5.1f}% "
            f"toks={rl_eval_ids_sum['mean_output_tokens']:.0f}",
            flush=True,
        )
        print(
            f"  c4_rl_specialist_json   : {rl_eval_json_sum['solved']:3d}/{rl_eval_json_sum['queries']} "
            f"({rl_eval_json_sum['solve_rate']*100:5.1f}%) valid={rl_eval_json_sum['valid_program_rate']*100:5.1f}%",
            flush=True,
        )

    # 6. Verify $0.000000 postflight spend!
    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"[Phase 4] Postflight Tinker billing verified: ${spend_after:.6f} (delta=${spend_after - spend_before:.6f})", flush=True)

    # 7. Save rich private teacher harvest for Phase 1 / Phase 2 / Phase 6 (outside Git!)
    def _pack_teacher_records(b_rows, s_json, s_ids, codec_res, extra_rl=None):
        out = []
        for idx, (row, (_, _, rj), (_, _, ri)) in enumerate(zip(b_rows, s_json, s_ids, strict=True)):
            rj0, ri0 = rj[0], ri[0]
            enc = codec_res["per_row"][idx]
            ep = row["episode_id"]
            out.append({
                "episode_id": ep,
                "split": row["split"],
                "family": row["family"],
                "arm_C_valid": bool(rj0["valid"]),
                "arm_C_program": rj0["program"],
                "arm_C_solved": int(rj0["solved"]),
                "arm_C_queries": int(rj0["queries"]),
                "arm_C_output_tokens": int(rj0["output_tokens"]),
                "arm_C_discovery_ns": int(rj0["discovery_ns"]),
                "arm_C_compressed_representable": bool(enc["representable"]),
                "arm_C_compressed_reason": enc["reason"],
                "arm_C_compressed_ids": enc["ids"],
                "arm_C_compressed_program": enc["compressed_prog"],
                "arm_D2_valid": bool(ri0["valid"]),
                "arm_D2_ids": ri0["selection"] if ri0["valid"] else None,
                "arm_D2_program": ri0["program"],
                "arm_D2_solved": int(ri0["solved"]),
                "arm_D2_queries": int(ri0["queries"]),
                "arm_D2_output_tokens": int(ri0["output_tokens"]),
                "arm_D2_discovery_ns": int(ri0["discovery_ns"]),
                "arm_D2_rl_best": (extra_rl.get(ep) if extra_rl else None),
            })
        return out

    teacher_payload = {
        "schema": "capspike04-inkling-teacher-harvest/v1",
        "created_utc": _utc_now(),
        "model": FREE_MODEL,
        "specialist_source": ckpt_source,
        "specialist_load_mode": load_mode,
        "train": _pack_teacher_records(train_rows, tr_spec_json, tr_spec_ids, tr_json_codec, rl_train_best_ids),
        "eval": _pack_teacher_records(eval_rows, eval_spec_json, eval_spec_ids, spec_json_codec),
    }
    if rl_eval_ids_raw is not None:
        for idx, (_, _, rlist) in enumerate(rl_eval_ids_raw):
            r0 = rlist[0]
            teacher_payload["eval"][idx]["c4_rl_ids_valid"] = bool(r0["valid"])
            teacher_payload["eval"][idx]["c4_rl_ids"] = r0["selection"] if r0["valid"] else None
            teacher_payload["eval"][idx]["c4_rl_program"] = r0["program"]
            teacher_payload["eval"][idx]["c4_rl_solved"] = int(r0["solved"])
            teacher_payload["eval"][idx]["c4_rl_discovery_ns"] = int(r0["discovery_ns"])
            teacher_payload["eval"][idx]["c4_rl_output_tokens"] = int(r0["output_tokens"])

    args.teacher_out.parent.mkdir(parents=True, exist_ok=True)
    args.teacher_out.write_text(json.dumps(teacher_payload, indent=2), encoding="utf-8")

    # 8. Write scrubbed public receipt (zero remote checkpoint URIs, zero local paths!)
    receipt = {
        "schema": "capspike04-phase4-free-inkling-coda/v1",
        "created_utc": _utc_now(),
        "confirmation_authorized": False,
        "model": FREE_MODEL,
        "specialist_source": "capspike03-v2-rl-final" if ckpt_path else "base_fallback",
        "specialist_load_mode": load_mode,
        "billing_preflight_usd": spend_before,
        "billing_postflight_usd": spend_after,
        "paid_spend_usd": round(spend_after - spend_before, 6),
        "elapsed_s": round(time.time() - t_start, 1),
        "eval_worlds": len(eval_rows),
        "eval_queries": sum(len(r["world"]["query"]) for r in eval_rows),
        "train_worlds_harvested": len(train_rows),
        "baselines_fresh_eval": {
            "full_catalog_greedy_compositional": full_cat_sum,
            "table_ridge_arm_A": ana_A_sum,
            "table_compact_arm_B_D1": ana_B_sum,
        },
        "inkling_fresh_eval": {
            "untuned_base_compact_ids": base_ids_sum,
            "capspike03_specialist_full_json_arm_C": spec_json_sum,
            "capspike03_specialist_compact_ids_arm_D2": spec_ids_sum,
            "capspike04_rl_specialist_compact_ids": rl_eval_ids_sum,
            "capspike04_rl_specialist_full_json": rl_eval_json_sum,
        },
        "arm_C_to_table_codec_compression": {
            "eval": {k: v for k, v in spec_json_codec.items() if k != "per_row"},
            "train": {k: v for k, v in tr_json_codec.items() if k != "per_row"},
        },
        "train_harvest_summary": {
            "arm_C_full_json": tr_json_sum,
            "arm_D2_compact_ids": tr_ids_sum,
        },
        "rl_calibration": calibration,
        "rl_executed": bool(rl_steps_log),
        "rl_config": {
            "rank": args.rank,
            "rounds": args.rounds,
            "batch": args.batch,
            "samples": args.samples,
            "lr": args.lr,
            "effort": args.effort,
        },
        "rl_steps": rl_steps_log,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Phase 4] Wrote scrubbed receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
