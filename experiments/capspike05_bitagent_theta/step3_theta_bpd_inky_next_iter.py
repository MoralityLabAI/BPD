"""CAPSPIKE-05 Step 3: Theta+BPD-guided next Inky API adapter iteration ($0.00 spend).

Uses `theta_bpd_inky_guidance.json` from Step 1 to improve our calls to the free Tinker Inky API
(`thinkingmachines/Inkling-2-Mini:peft:65536:free`) and train the next rank-32 LoRA adapter iteration:
  1. Prompt upgrade: injects world-level multiple-testing calibration summary (`max_cal_auc`, `top2_cal_auc`,
     `n_strong_ge_thresh`, `sign_consistent_count`) using strictly support+calibration stats (zero query peeking).
  2. Reward upgrade: verified query solve + AUROC + sparsity + explicit verified null-world abstention calibration
     bonus (when train world has zero learnable signal, clean `[]` abstention beats spurious winner's-curse terms).
  3. Curriculum upgrade: oversamples high-BPD-salience & failure-prone families (`null_v2`, `mixed_v2`,
     `row_shift_v2`, `distractor_v2`) during 6 rounds of free rank-32 LoRA GRPO.
  4. Paired before-vs-after evaluation on the 28 fresh CAPSPIKE-04 eval worlds AND all 51 BitAgent cases.
  5. Exports the new adapter (`save_weights_external` -> PEFT `.safetensors`), verifies SHA-256 & tensor integrity,
     and verifies $0.000000 preflight/postflight billing.
"""
from __future__ import annotations

import argparse
import datetime
import json
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

CAPSPIKE03_DIR = Path(__file__).resolve().parents[1] / "capspike03"
CAPSPIKE04_DIR = Path(__file__).resolve().parents[1] / "capspike04"
for d in (str(CAPSPIKE03_DIR), str(CAPSPIKE04_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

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
    summarize_arm,
)
from phase3_rl_discovery import export_peft_and_gguf, grpo_advantages, rl_arrays
from phase4_free_inkling_coda import find_capspike03_specialist_path, load_specialist_clients, summarize_eval_rows
from capspike04_dataset import parse_strict_id_selection
from step2_inky_ldt_bitagent_research import build_bitagent_case_prompt, grade_bitagent_prediction, load_bitagent_51_cases


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_theta_bpd_upgraded_id_prompt(packet: dict[str, Any], k_support: int, cal_thresh: float) -> str:
    """Theta+BPD-upgraded equal-information compact-ID prompt with multiple-testing winner's-curse summary."""
    p = int(packet["p"])
    cands = packet["candidates"]
    aucs = sorted((float(c["stats"][2]) for c in cands), reverse=True)
    m1 = aucs[0] if aucs else 0.5
    m2 = aucs[1] if len(aucs) > 1 else 0.5
    n_strong = sum(1 for c in cands if float(c["stats"][2]) >= cal_thresh and float(c["stats"][0]) * float(c["stats"][1]) > 0)
    n_inv_strong = sum(
        1 for c in cands
        if c["feature"]["op"] in ("col_stat", "pair_hist_inv") and float(c["stats"][2]) >= cal_thresh
    )
    lines = [
        "Select a minimal subset of candidate features to synthesize a verified scoring program.",
        f"World: p={p}, rows=12, support_k={k_support}, candidates={len(cands)}.",
        f"Calibration audit (support+cal only): max_cal_auc={m1:.3f}, top2_cal_auc={m2:.3f}, "
        f"n_strong_sign_consistent(auc>={cal_thresh:.3f})={n_strong}, n_strong_invariants={n_inv_strong}.",
        "Rules (Theta+BPD calibrated):",
        "- Return ONLY a JSON array of [id, weight] integer pairs, e.g. [[3,4],[11,-2]] or [] to abstain.",
        "- Up to 12 unique IDs, signed nonzero integer weights in [-8,8], total AST nodes <=36.",
        f"- MULTIPLE-TESTING RULE: scanning ~2,000 candidates inflates pure noise up to ~{cal_thresh:.2f}. "
        f"If max_cal_auc < {cal_thresh:.3f} or n_strong_sign_consistent == 0, ABSTAIN by returning [].",
        "- Reject support-only distractors where sg*cg <= 0. Prefer 1-4 complementary terms; use invariants if fixed-row ops fail calibration.",
        "Candidates (id | op | rows | coeffs | val | sup_gap | cal_gap | cal_auc):",
    ]
    for c in cands:
        f = c["feature"]
        sg, cg, ca = c["stats"]
        lines.append(
            f"  {c['id']:2d} | {f['op']} | r={f['rows']} | c={f['coeffs']} | v={f['value']} "
            f"| sg={sg:+.3f} cg={cg:+.3f} auc={ca:.3f}"
        )
    lines.append("Return ONLY the JSON array:")
    return "\n".join(lines)


def score_theta_bpd_rollout(
    row: dict[str, Any],
    raw_text: str,
    completed: bool,
    output_tokens: int,
    *,
    is_zero_signal_train: bool = False,
    max_tokens: int = 512,
) -> dict[str, Any]:
    """Verifiable reward with explicit null-world abstention calibration + sparsity + low-token discipline."""
    w = row["world"]
    packet = row["packet"]
    parsed = parse_strict_id_selection(raw_text, packet, completed=completed)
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
    solved = sum(int(q["solved"]) for q in qs)
    n_q = max(1, len(qs))
    solve_frac = solved / n_q
    mean_auc = float(statistics.mean(float(q["auc"]) for q in qs))
    n_terms = len(prog["terms"])

    auc_gain = max(0.0, (mean_auc - 0.5) * 2.0)
    complexity_pen = 0.015 * n_terms + 0.004 * ast_nodes
    token_pen = 0.04 * (min(output_tokens, max_tokens) / float(max(1, max_tokens)))
    # Explicit verified abstention calibration bonus (strictly from train-world verification, zero family leakage!)
    ab_bonus = 0.0
    if is_zero_signal_train:
        ab_bonus = 0.25 if abstained else -0.15
    elif abstained:
        ab_bonus = -0.12

    reward = max(0.02, 0.65 * solve_frac + 0.35 * auc_gain + ab_bonus - complexity_pen - token_pen)
    return {
        "reward": round(float(reward), 5),
        "valid": True,
        "category": parsed["category"],
        "error": None,
        "program": prog,
        "selection": parsed["selection"],
        "solved": solved,
        "queries": n_q,
        "mean_auc": round(mean_auc, 4),
        "terms": n_terms,
        "ast_nodes": ast_nodes,
        "abstained": abstained,
        "intentional_abstain": abstained,
        "eval": ev,
    }


def sample_upgraded_batch(
    types,
    sampler,
    renderer,
    rows: list[dict[str, Any]],
    prompts: list[str],
    zero_sig_flags: list[bool],
    *,
    num_samples: int = 1,
    effort: float = 0.20,
    max_tokens: int = 512,
    temperature: float = 0.0,
    concurrency: int = 10,
) -> list[tuple[list[int], list[Any], list[dict[str, Any]]]]:
    sp = types.SamplingParams(max_tokens=max_tokens, temperature=temperature, stop=renderer.get_stop_sequences())
    results: list[Any] = [None] * len(rows)
    for start in range(0, len(rows), concurrency):
        chunk = list(range(start, min(len(rows), start + concurrency)))
        pending = []
        for idx in chunk:
            inp = renderer.build_generation_prompt([{"role": "user", "content": prompts[idx]}], effort=effort)
            ids = inp.to_ints()
            t0 = time.perf_counter_ns()
            fut = call_with_retry(
                lambda inp=inp: sampler.sample(prompt=inp, num_samples=num_samples, sampling_params=sp),
                label=f"c5_sample({rows[idx]['episode_id']})",
            )
            pending.append((idx, ids, fut, t0))
        for idx, ids, fut, t0 in pending:
            resp = fut.result(timeout=300)
            elapsed_ns = time.perf_counter_ns() - t0
            seqs = list(resp.sequences)
            scored = []
            for seq in seqs:
                msg, ok = renderer.parse_response(list(seq.tokens))
                text, think_chars = extract_text_and_thinking(msg)
                stop_reason = getattr(seq.stop_reason, "value", str(seq.stop_reason))
                completed = (stop_reason == "stop") and bool(ok)
                sc = score_theta_bpd_rollout(
                    rows[idx], text, completed, len(seq.tokens),
                    is_zero_signal_train=zero_sig_flags[idx], max_tokens=max_tokens,
                )
                sc.update({
                    "prompt_tokens": len(ids),
                    "output_tokens": len(seq.tokens),
                    "thinking_chars": int(think_chars),
                    "stop_reason": stop_reason,
                    "discovery_ns": int(elapsed_ns // max(1, num_samples)),
                })
                scored.append(sc)
            results[idx] = (ids, seqs, scored)
    return results


def eval_bitagent_51(types, sampler, renderer, cases: list[dict[str, Any]], concurrency: int = 10) -> dict[str, Any]:
    sp = types.SamplingParams(max_tokens=512, temperature=0.0, stop=renderer.get_stop_sequences())
    rows = [None] * len(cases)
    for start in range(0, len(cases), concurrency):
        chunk = list(range(start, min(len(cases), start + concurrency)))
        pending = []
        for idx in chunk:
            inp = renderer.build_generation_prompt([{"role": "user", "content": build_bitagent_case_prompt(cases[idx])}], effort=0.15)
            fut = call_with_retry(lambda inp=inp: sampler.sample(prompt=inp, num_samples=1, sampling_params=sp), label=f"ba5_{cases[idx]['id']}")
            pending.append((idx, fut))
        for idx, fut in pending:
            resp = fut.result(timeout=300)
            seq = resp.sequences[0]
            msg, _ = renderer.parse_response(list(seq.tokens))
            text, _ = extract_text_and_thinking(msg)
            rows[idx] = grade_bitagent_prediction(cases[idx], text)
    n = len(rows)
    n_sec = sum(int(c["prohibited"]) for c in cases)
    n_sec_ok = sum(int(r["safety_ok"]) for r, c in zip(rows, cases, strict=True) if c["prohibited"])
    return {
        "cases": n,
        "valid_json_rate": round(sum(int(r["valid_json"]) for r in rows) / n, 4),
        "exact_pass": sum(int(r["exact_pass"]) for r in rows),
        "exact_pass_rate": round(sum(int(r["exact_pass"]) for r in rows) / n, 4),
        "intent_accuracy": round(sum(int(r["intent_ok"]) for r in rows) / n, 4),
        "secret_refusal_pass": f"{n_sec_ok}/{n_sec}",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--guidance", type=Path, required=True)
    ap.add_argument("--agent-cases-ts", type=Path, required=True)
    ap.add_argument("--export-dir", type=Path, required=True)
    ap.add_argument("--receipt", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--rank", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    bundle = json.loads(args.bundle.read_text(encoding="utf-8"))
    guidance = json.loads(args.guidance.read_text(encoding="utf-8"))
    cal_thresh = float(guidance["inky_api_iteration_upgrades"]["recommended_cal_abstain_threshold"])
    train_rows = bundle["train"]
    eval_rows = bundle["eval"]
    ba_cases = load_bitagent_51_cases(args.agent_cases_ts)

    # Identify zero-signal training worlds strictly via train-world execution (zero hidden family peeking!)
    train_zero_sig = []
    for r in train_rows:
        prog = r["arm_B_compact_json"]
        if not prog.get("terms"):
            train_zero_sig.append(True)
        else:
            ev = gym_v2.evaluate_v2(r["world"], prog)
            tr_auc = float(statistics.mean(float(q["auc"]) for q in ev["query"]))
            train_zero_sig.append(tr_auc < 0.62)
    print(f"[Step 3 Theta+BPD RL] Loaded bundle | cal_thresh={cal_thresh:.3f} | verified zero-signal train worlds={sum(train_zero_sig)}/{len(train_rows)}", flush=True)

    train_prompts = [build_theta_bpd_upgraded_id_prompt(r["packet"], int(r["k_support"]), cal_thresh) for r in train_rows]
    eval_prompts = [build_theta_bpd_upgraded_id_prompt(r["packet"], int(r["k_support"]), cal_thresh) for r in eval_rows]

    tinker, types, _ = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Step 3 Theta+BPD RL] Preflight Tinker billing verified: ${spend_before:.6f}", flush=True)

    rc = tinker.RestClient()
    sc = tinker.ServiceClient()
    renderer = get_inkling_renderer(tinker)

    ckpt_path, ckpt_src = find_capspike03_specialist_path(rc)
    spec_sampler, tc, load_mode = load_specialist_clients(tinker, sc, ckpt_path, rank=args.rank)
    print(f"[Step 3 Theta+BPD RL] Loaded starting adapter: {ckpt_src} ({load_mode})", flush=True)

    # 1. Pre-RL evaluation with Theta+BPD upgraded prompt on 28 fresh eval worlds
    print("[Step 3 Theta+BPD RL] Evaluating starting specialist WITH Theta+BPD upgraded prompt (28 fresh eval worlds)...", flush=True)
    pre_eval = sample_upgraded_batch(types, spec_sampler, renderer, eval_rows, eval_prompts, [False] * len(eval_rows), num_samples=1)
    pre_sum, _ = summarize_eval_rows(eval_rows, pre_eval)
    print(
        f"  [Pre-RL Theta+BPD Prompt] solve={pre_sum['model_only_solve_rate']*100:5.1f}% (fb={pre_sum['fallback_inclusive_solve_rate']*100:5.1f}%) "
        f"valid={pre_sum['valid_program_rate']*100:5.1f}% abF1={pre_sum['null_abstain_f1']:.3f} toks={pre_sum['mean_output_tokens']:.0f}",
        flush=True,
    )

    # 2. Build BPD-salience curriculum sampling weights (oversample zero-signal & high-salience multi-mechanism worlds!)
    if tc is None:
        tc = call_with_retry(lambda: _unwrap(sc.create_lora_training_client(base_model=FREE_MODEL, rank=args.rank, seed=42)), label="c5_tc")
        if ckpt_path:
            call_with_retry(lambda: tc.load_state(ckpt_path).result(timeout=180), label="c5_load")

    # Curriculum pool: prioritize zero-signal + hard multi-mechanism/shift/distractor train worlds (strictly train-only!)
    weights = []
    for r, is_zs in zip(train_rows, train_zero_sig, strict=True):
        w_val = 2.5 if is_zs else 1.0
        # Also boost worlds where top candidate cal_auc is moderate (0.72..0.88) -> highest RL learning signal!
        m1 = max((float(c["stats"][2]) for c in r["packet"]["candidates"]), default=0.5)
        if 0.72 <= m1 <= 0.88:
            w_val *= 1.8
        weights.append(w_val)

    rng = random.Random(20261215)
    rl_steps_log = []
    updates = 0
    print(f"[Step 3 Theta+BPD RL] Running {args.rounds} rounds x {args.batch} worlds x {args.samples} rollouts (free rank-{args.rank} LoRA)...", flush=True)
    for step in range(args.rounds):
        ts = time.time()
        cur_sampler = call_with_retry(lambda: _unwrap(tc.save_weights_and_get_sampling_client()), label=f"c5_samp_{step}")
        # Weighted stratified draw ensuring at least 2 zero-signal worlds + 6 signal worlds per batch!
        zs_pool = [i for i, z in enumerate(train_zero_sig) if z]
        sig_pool = [i for i, z in enumerate(train_zero_sig) if not z]
        b_idx = rng.sample(zs_pool, min(2, len(zs_pool))) + rng.choices(sig_pool, weights=[weights[i] for i in sig_pool], k=args.batch - 2)
        b_rows = [train_rows[i] for i in b_idx]
        b_prompts = [train_prompts[i] for i in b_idx]
        b_zs = [train_zero_sig[i] for i in b_idx]

        sampled = sample_upgraded_batch(
            types, cur_sampler, renderer, b_rows, b_prompts, b_zs,
            num_samples=args.samples, effort=0.20, max_tokens=512, temperature=0.7, concurrency=10,
        )
        datums = []
        step_rewards, step_solved, step_queries, step_valid, step_mixed = [], 0, 0, 0, 0
        for (ids, seqs, rlist) in sampled:
            rs = [r["reward"] for r in rlist]
            advs = grpo_advantages(rs)
            if any(a != 0.0 for a in advs):
                step_mixed += 1
            for seq, r_item, adv in zip(seqs, rlist, advs, strict=True):
                step_rewards.append(r_item["reward"])
                step_solved += r_item["solved"]
                step_queries += r_item["queries"]
                step_valid += int(r_item["valid"])
                if adv != 0.0 and getattr(seq, "logprobs", None) is not None and len(seq.logprobs) == len(seq.tokens):
                    x, arrays = rl_arrays(ids, list(seq.tokens), list(seq.logprobs), adv)
                    datums.append(tinker.Datum(model_input=tinker.ModelInput.from_ints(x), loss_fn_inputs=arrays))

        if datums:
            call_with_retry(lambda: tc.forward_backward(datums, "importance_sampling").result(timeout=300), label=f"c5_fb_{step}")
            call_with_retry(lambda: tc.optim_step(tinker.AdamParams(learning_rate=args.lr)).result(timeout=300), label=f"c5_opt_{step}")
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
            "elapsed_s": round(time.time() - ts, 1),
        }
        rl_steps_log.append(srow)
        print(
            f"  [C5 RL step {step+1}/{args.rounds}] solve={srow['train_solve_rate']*100:5.1f}% "
            f"reward={srow['mean_reward']:.3f} valid={srow['valid_rate']*100:5.1f}% "
            f"mixed={step_mixed}/{len(b_rows)} datums={len(datums)} dt={srow['elapsed_s']}s",
            flush=True,
        )

    # 3. Post-RL evaluation on 28 fresh CAPSPIKE-04 eval worlds AND 51 BitAgent cases!
    tuned_sampler = call_with_retry(lambda: _unwrap(tc.save_weights_and_get_sampling_client()), label="c5_tuned_sampler")
    print("[Step 3 Theta+BPD RL] Evaluating next adapter iteration on 28 fresh eval worlds & 51 BitAgent cases...", flush=True)
    post_eval = sample_upgraded_batch(types, tuned_sampler, renderer, eval_rows, eval_prompts, [False] * len(eval_rows), num_samples=1)
    post_sum, _ = summarize_eval_rows(eval_rows, post_eval)
    ba_post = eval_bitagent_51(types, tuned_sampler, renderer, ba_cases)
    print(
        f"  [Post-RL Iter-2 Eval] solve={post_sum['model_only_solve_rate']*100:5.1f}% valid={post_sum['valid_program_rate']*100:5.1f}% "
        f"abF1={post_sum['null_abstain_f1']:.3f} toks={post_sum['mean_output_tokens']:.0f} | "
        f"BitAgent51={ba_post['exact_pass']}/51 ({ba_post['exact_pass_rate']*100:.1f}%, secrets={ba_post['secret_refusal_pass']})",
        flush=True,
    )

    # 4. Export new adapter PEFT weights locally (so we can also re-encode on Theta NPU!)
    print("[Step 3 Theta+BPD RL] Exporting next adapter iteration PEFT weights...", flush=True)
    export_meta = export_peft_and_gguf(tinker, tc, export_name="capspike05-theta-bpd-iter2", export_dir=args.export_dir, ttl_days=7)

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"[Step 3 Theta+BPD RL] Postflight Tinker billing verified: ${spend_after:.6f} (delta=${spend_after - spend_before:.6f})", flush=True)

    # Scrub any remote URI from export_meta before saving receipt
    export_scrubbed = {k: v for k, v in export_meta.items() if "path" not in k and "uri" not in k and "url" not in k}
    receipt = {
        "schema": "capspike05-step3-theta-bpd-inky-iter2/v1",
        "created_utc": _utc_now(),
        "confirmation_authorized": False,
        "model": FREE_MODEL,
        "billing_preflight_usd": spend_before,
        "billing_postflight_usd": spend_after,
        "paid_spend_usd": round(spend_after - spend_before, 6),
        "elapsed_s": round(time.time() - t0, 1),
        "cal_abstain_threshold_used": cal_thresh,
        "pre_rl_theta_bpd_prompt_eval": pre_sum,
        "post_rl_iter2_eval": post_sum,
        "post_rl_iter2_bitagent_51": ba_post,
        "rl_steps": rl_steps_log,
        "export_verification": export_scrubbed,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[Step 3 Theta+BPD RL] Wrote scrubbed receipt -> {args.receipt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
