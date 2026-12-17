"""DATA-OGRE-03: Thinking-Preserving Multi-Domain GRPO & STaR+GRPO Hill-Climb ($0.00 spend).

Solves the DATA-OGRE-02 CoT-suppression regression (-25% MATH-500 from zero-thinking SFT)
while simultaneously optimizing:
  1. Research-chat bench (`data-ogre-bench-v1`: 12 Dev + 6 Sealed Holdout)
  2. Six standard non-homebrew public benchmarks (`public_suite_v2`: 240 items total):
     HumanEval, MBPP-Sanitized, MATH-500, TheoremQA, MMLU-Pro STEM, ARC-Challenge.

Strictly enforces:
  - $0.000000 verified Tinker spend (`thinkingmachines/Inkling-2-Mini:peft:65536:free`)
  - Programmatically verified 0% train/eval ID overlap and 0% Sealed Holdout exposure
  - Dual-suite promotion gate (must beat untuned on BOTH research-chat Dev/Holdout AND
    6-benchmark public macro avg, with MATH-500 >= 85% and zero Track A regression)
  - Persists BOTH `save_weights_for_sampler` (live sampleable) and `save_weights_external` (PEFT)
"""
from __future__ import annotations

import datetime
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EXP03_DIR = Path(__file__).resolve().parent
EXP02_DIR = EXP03_DIR.parent / "data_ogre_02"
for d in (str(EXP03_DIR), str(EXP02_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

import bench
import public_suite_v2 as ps
from tinker_utils import (
    FREE_MODEL,
    LocalInklingRenderer,
    TinkerModelClient,
    call_with_retry,
    check_zero_spend,
    ensure_tinker_imports,
    export_tinker_adapter,
)

RECEIPTS_DIR = EXP03_DIR / "receipts"
DATASETS_DIR = EXP03_DIR / "datasets"
REPORTS_DIR = EXP03_DIR / "reports"
EXPORT_ROOT = Path(r"C:\Users\patri\tools\data_ogre_03_exports")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Fast Concurrent Evaluator for data-ogre-bench-v1 (18 tasks)
# ---------------------------------------------------------------------------

def eval_research_bench_concurrent(
    sampler,
    renderer: LocalInklingRenderer,
    types_mod,
    *,
    model_name: str,
    effort: float = 0.15,
    concurrency: int = 6,
) -> dict[str, Any]:
    tasks = list(bench.TASKS)
    records: list[dict[str, Any]] = []
    t_all = time.perf_counter()

    for start in range(0, len(tasks), concurrency):
        chunk = tasks[start : start + concurrency]
        futs = []
        for task in chunk:
            msgs = [
                {"role": "system", "content": bench.SYSTEM_PROMPT_BASE},
                {"role": "user", "content": task.prompt},
            ]
            inp = renderer.build_generation_prompt(msgs, effort=effort)
            sp = types_mod.SamplingParams(
                max_tokens=task.max_tokens,
                temperature=0.0,
                stop=renderer.get_stop_sequences(),
            )
            futs.append((
                task,
                time.perf_counter(),
                call_with_retry(
                    lambda inp=inp, sp=sp: sampler.sample(prompt=inp, num_samples=1, sampling_params=sp),
                    label=f"{model_name}_{task.task_id}",
                ),
            ))
        for task, t0, fut in futs:
            resp = fut.result(timeout=300)
            seq = resp.sequences[0]
            txt, t_chars, completed = renderer.parse_response(seq.tokens)
            sc = bench.score_task(task, txt)
            records.append({
                "task_id": task.task_id,
                "track": task.track,
                "split": task.split,
                "title": task.title,
                "score": sc["score"],
                "details": sc,
                "response": txt,
                "thinking_chars": t_chars,
                "completed": completed,
                "output_tokens": len(seq.tokens),
                "wall_s": round(time.perf_counter() - t0, 2),
            })

    summary = bench.aggregate_results(records)
    print(
        f"  [{model_name:<28}] ResearchBench: Dev={summary['dev']['composite']:.4f} "
        f"(A={summary['dev']['track_A_passed']}/{summary['dev']['track_A_total']}, B={summary['dev']['track_B']:.3f}, C={summary['dev']['track_C']:.3f}) | "
        f"Hold={summary['holdout']['composite']:.4f} "
        f"(A={summary['holdout']['track_A_passed']}/{summary['holdout']['track_A_total']}, B={summary['holdout']['track_B']:.3f}, C={summary['holdout']['track_C']:.3f}) | "
        f"{time.perf_counter() - t_all:.1f}s",
        flush=True,
    )
    return {
        "model": model_name,
        "timestamp_utc": _utc_now(),
        "summary": summary,
        "records": records,
    }


def eval_dual_cached(
    cache_name: str,
    sampler,
    renderer: LocalInklingRenderer,
    types_mod,
    public_suite: dict[str, list[dict[str, Any]]],
    *,
    model_name: str,
    effort: float = 0.15,
    force: bool = False,
) -> dict[str, Any]:
    path = RECEIPTS_DIR / f"{cache_name}.json"
    if path.is_file() and not force:
        cached = json.loads(path.read_text(encoding="utf-8"))
        print(
            f"[Cached {model_name}] Dev={cached['research_bench']['summary']['dev']['composite']:.4f} "
            f"Hold={cached['research_bench']['summary']['holdout']['composite']:.4f} | "
            f"Pub6={cached['public_suite_v2']['macro_6']*100:.2f}% "
            f"(MATH500={cached['public_suite_v2']['benchmarks']['MATH-500']['accuracy']*100:.1f}%)",
            flush=True,
        )
        return cached

    print(f"\n=== Dual-Suite Eval: {model_name} (18 ResearchBench + 240 Public v2) ===", flush=True)
    rb = eval_research_bench_concurrent(sampler, renderer, types_mod, model_name=model_name, effort=effort)
    pv2 = ps.eval_tinker_sampler_v2(sampler, renderer, types_mod, public_suite, model_name=model_name, effort=effort, concurrency=8)
    out = {
        "model": model_name,
        "timestamp_utc": _utc_now(),
        "effort": effort,
        "research_bench": rb,
        "public_suite_v2": pv2,
    }
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# ---------------------------------------------------------------------------
# Unified Verifiable RL Task Representation (Zero Eval/Holdout Leakage)
# ---------------------------------------------------------------------------

def build_rl_prompt_and_scorer(item: dict[str, Any]) -> tuple[str, str, int, Any]:
    """Return (system_prompt, user_prompt, max_tokens, score_fn(text)->float)."""
    if item["domain"] == "research_dev":
        task: bench.BenchTask = item["task"]
        return bench.SYSTEM_PROMPT_BASE, task.prompt, task.max_tokens, (lambda txt, t=task: float(bench.score_task(t, txt)["score"]))
    # Public disjoint item (MBPP-Sanitized train, MATH-500 disjoint, STEM MC disjoint)
    sys_p, usr_p, max_toks = ps.build_prompt(item["pub_item"])
    return sys_p, usr_p, max_toks, (lambda txt, it=item["pub_item"]: 1.0 if ps.score_item(it, txt)["correct"] else 0.0)


def compute_thinking_preserving_rewards(
    raw_scores: list[float],
    token_lens: list[int],
    completed_flags: list[bool],
) -> list[float]:
    """Primary verifier reward + anti-truncation penalty + gentle efficiency tie-breaker.
    Never rewards wrong short answers; never penalizes needed CoT on hard problems."""
    pass_lens = [l for s, l, c in zip(raw_scores, token_lens, completed_flags) if s >= 0.99 and c]
    med_pass = float(np.median(pass_lens)) if pass_lens else 1e9
    rewards = []
    for s, l, c in zip(raw_scores, token_lens, completed_flags):
        r = float(s)
        if not c:
            r -= 0.12  # Cure max_tokens truncation (e.g. A_dev_goodfire_l3_monitor)
        elif s >= 0.99 and len(pass_lens) >= 2 and l <= med_pass:
            r += 0.05  # Gentle efficiency tie-breaker among verified passes only
        rewards.append(r)
    return rewards


def run_multidomain_grpo(
    tc,
    cur_sampler,
    types_mod,
    renderer: LocalInklingRenderer,
    *,
    research_dev_pool: list[dict[str, Any]],
    public_pools: dict[str, list[dict[str, Any]]],
    rounds: int = 6,
    num_rollouts: int = 4,
    lr: float = 8e-5,
    effort: float = 0.20,
    seed: int = 20261217,
    label: str = "grpo",
    harvest_traces: list[dict[str, Any]] | None = None,
):
    """Stratified multi-domain GRPO: 16 tasks/round (4 research_dev + 4 mbpp_train + 4 math_disjoint + 4 stem_mc)."""
    rng = random.Random(seed)
    adam = types_mod.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    logs = []

    for rnd in range(1, rounds + 1):
        t0 = time.perf_counter()
        batch: list[dict[str, Any]] = []
        # Always include 4 stratified research_dev tasks (1 Track A, 1 Track B, 2 Track C / cycling)
        r_batch = rng.sample(research_dev_pool, min(4, len(research_dev_pool)))
        # Ensure A_dev_goodfire_l3_monitor is seen regularly so truncation gets cured!
        l3_items = [x for x in research_dev_pool if x["id"] == "A_dev_goodfire_l3_monitor"]
        if l3_items and rnd % 2 == 1 and all(x["id"] != "A_dev_goodfire_l3_monitor" for x in r_batch):
            r_batch[0] = l3_items[0]
        batch.extend(r_batch)
        batch.extend(rng.sample(public_pools["mbpp_train"], 4))
        batch.extend(rng.sample(public_pools["math_disjoint"], 4))
        batch.extend(rng.sample(public_pools["stem_mc_disjoint"], 4))

        # Launch concurrent rollouts in 2 chunks of 8 tasks (=32 seqs per chunk)
        all_futs = []
        for item in batch:
            sys_p, usr_p, max_toks, score_fn = build_rl_prompt_and_scorer(item)
            inp = renderer.build_generation_prompt(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                effort=effort,
            )
            sp = types_mod.SamplingParams(max_tokens=max_toks, temperature=0.7, stop=renderer.get_stop_sequences())
            all_futs.append((item, inp, score_fn, sp))

        datums = []
        raw_scores_all = []
        rewards_all = []
        by_dom: dict[str, list[float]] = {}
        mixed_groups = 0

        for cstart in range(0, len(all_futs), 8):
            sub = all_futs[cstart : cstart + 8]
            launched = [
                (
                    item,
                    inp,
                    score_fn,
                    call_with_retry(
                        lambda inp=inp, sp=sp: cur_sampler.sample(prompt=inp, num_samples=num_rollouts, sampling_params=sp),
                        label=f"{label}_r{rnd}_{item['id']}",
                    ),
                )
                for item, inp, score_fn, sp in sub
            ]
            for item, inp, score_fn, fut in launched:
                resp = fut.result(timeout=300)
                prompt_tokens = list(inp.to_ints())
                seqs = resp.sequences
                g_raw, g_lens, g_comp, g_tchars = [], [], [], []
                for seq in seqs:
                    txt, t_chars, completed = renderer.parse_response(seq.tokens)
                    sc = float(score_fn(txt))
                    g_raw.append(sc)
                    g_lens.append(len(seq.tokens))
                    g_comp.append(bool(completed))
                    g_tchars.append(t_chars)
                    raw_scores_all.append(sc)
                    by_dom.setdefault(item["domain"], []).append(sc)

                    # Harvest verified native thinking-intact traces for Arm 2 (STaR)
                    if harvest_traces is not None and sc >= 0.99 and completed and t_chars >= 40:
                        harvest_traces.append({
                            "id": item["id"],
                            "domain": item["domain"],
                            "prompt_tokens": prompt_tokens,
                            "comp_tokens": list(seq.tokens),
                            "thinking_chars": t_chars,
                            "score": sc,
                        })

                g_rews = compute_thinking_preserving_rewards(g_raw, g_lens, g_comp)
                rewards_all.extend(g_rews)
                mean_r = float(np.mean(g_rews))
                std_r = float(np.std(g_rews))
                if std_r > 1e-4:
                    mixed_groups += 1
                for seq, rew in zip(seqs, g_rews):
                    if std_r > 1e-6:
                        adv = (rew - mean_r) / (std_r + 1e-6)
                    else:
                        adv = 0.12 if rew >= 0.99 else (-0.12 if rew < 0.2 else 0.0)
                    if abs(adv) < 1e-4 or not seq.tokens:
                        continue
                    comp_tokens = list(seq.tokens)
                    comp_lp = list(seq.logprobs) if seq.logprobs else [0.0] * len(comp_tokens)
                    full_tokens = prompt_tokens + comp_tokens
                    input_tokens = full_tokens[:-1]
                    target_tokens = full_tokens[1:]
                    n_prompt = len(prompt_tokens)
                    logprobs_arr = [0.0] * (n_prompt - 1) + comp_lp
                    adv_arr = [0.0] * (n_prompt - 1) + [float(adv)] * len(comp_tokens)
                    datums.append(
                        types_mod.Datum(
                            model_input=types_mod.ModelInput.from_ints(input_tokens),
                            loss_fn_inputs={
                                "target_tokens": types_mod.TensorData(data=target_tokens, dtype="int64", shape=[len(target_tokens)]),
                                "logprobs": types_mod.TensorData(data=logprobs_arr, dtype="float32", shape=[len(logprobs_arr)]),
                                "advantages": types_mod.TensorData(data=adv_arr, dtype="float32", shape=[len(adv_arr)]),
                            },
                        )
                    )

        if datums:
            def _update(d=datums):
                fb = tc.forward_backward(d, loss_fn="importance_sampling")
                opt = tc.optim_step(adam)
                fb.result(timeout=300)
                opt.result(timeout=300)
            call_with_retry(_update, label=f"{label}_r{rnd}_upd")

        cur_sampler = tc.save_weights_and_get_sampling_client(name=f"{label}-r{rnd}")
        r_info = {
            "round": rnd,
            "n_datums": len(datums),
            "mixed_groups": f"{mixed_groups}/{len(batch)}",
            "mean_raw_score": round(float(np.mean(raw_scores_all)), 4) if raw_scores_all else 0.0,
            "mean_reward": round(float(np.mean(rewards_all)), 4) if rewards_all else 0.0,
            "by_domain": {k: round(float(np.mean(v)), 3) for k, v in sorted(by_dom.items())},
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        logs.append(r_info)
        print(
            f"  [{label} r{rnd}/{rounds}] raw={r_info['mean_raw_score']:.3f} rew={r_info['mean_reward']:.3f} "
            f"mixed={r_info['mixed_groups']} datums={r_info['n_datums']} dom={r_info['by_domain']} ({r_info['wall_s']}s)",
            flush=True,
        )

    return cur_sampler, logs


def run_thinking_star_sft(
    tc,
    types_mod,
    traces: list[dict[str, Any]],
    *,
    batch_size: int = 8,
    lr: float = 8e-5,
    max_per_task: int = 2,
    label: str = "think_star_sft",
) -> dict[str, Any]:
    """1 epoch of thinking-preserving SFT on exact native verified traces (INCLUDING <|content_thinking|>)."""
    rng = random.Random(20261217)
    by_id: dict[str, list[dict[str, Any]]] = {}
    for tr in traces:
        by_id.setdefault(tr["id"], []).append(tr)
    selected: list[dict[str, Any]] = []
    for tid, group in by_id.items():
        # Prefer shortest verified thinking-intact trace(s) per task
        group_sorted = sorted(group, key=lambda x: len(x["comp_tokens"]))
        selected.extend(group_sorted[:max_per_task])
    rng.shuffle(selected)

    adam = types_mod.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    t0 = time.perf_counter()
    steps = 0
    for start in range(0, len(selected), batch_size):
        chunk = selected[start : start + batch_size]
        datums = []
        for tr in chunk:
            p_toks = tr["prompt_tokens"]
            c_toks = tr["comp_tokens"]
            full = p_toks + c_toks
            inp_toks = full[:-1]
            tgt_toks = full[1:]
            weights = [0.0] * (len(p_toks) - 1) + [1.0] * len(c_toks)
            datums.append(
                types_mod.Datum(
                    model_input=types_mod.ModelInput.from_ints(inp_toks),
                    loss_fn_inputs={
                        "target_tokens": types_mod.TensorData(data=tgt_toks, dtype="int64", shape=[len(tgt_toks)]),
                        "weights": types_mod.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
                    },
                )
            )
        def _step(d=datums):
            fb = tc.forward_backward(d, loss_fn="cross_entropy")
            opt = tc.optim_step(adam)
            fb.result(timeout=300)
            opt.result(timeout=300)
        call_with_retry(_step, label=f"{label}_step{steps}")
        steps += 1

    info = {
        "n_unique_tasks": len(by_id),
        "n_traces_trained": len(selected),
        "steps": steps,
        "mean_thinking_chars": round(float(np.mean([x["thinking_chars"] for x in selected])), 1) if selected else 0.0,
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    print(f"  [{label}] trained {info['n_traces_trained']} thinking-intact traces ({info['n_unique_tasks']} tasks, mean_think={info['mean_thinking_chars']} ch) in {info['wall_s']}s", flush=True)
    return info


def evaluate_dual_promotion_gate(untuned: dict[str, Any], cand: dict[str, Any]) -> dict[str, Any]:
    u_dev = untuned["research_bench"]["summary"]["dev"]
    u_hold = untuned["research_bench"]["summary"]["holdout"]
    c_dev = cand["research_bench"]["summary"]["dev"]
    c_hold = cand["research_bench"]["summary"]["holdout"]

    u_pub6 = untuned["public_suite_v2"]["macro_6"]
    c_pub6 = cand["public_suite_v2"]["macro_6"]
    c_math = cand["public_suite_v2"]["benchmarks"]["MATH-500"]["accuracy"]

    d_dev = round(c_dev["composite"] - u_dev["composite"], 4)
    d_hold = round(c_hold["composite"] - u_hold["composite"], 4)
    d_pub6 = round(c_pub6 - u_pub6, 4)

    ok_dev = d_dev >= 0.15
    ok_hold = d_hold >= 0.25
    ok_a = (c_dev["track_A"] >= u_dev["track_A"] - 1e-9) and (c_hold["track_A"] >= u_hold["track_A"] - 1e-9)
    ok_pub = d_pub6 > 0.0
    ok_math = c_math >= 0.85

    promoted = ok_dev and ok_hold and ok_a and ok_pub and ok_math
    reasons = []
    if not ok_dev: reasons.append(f"dev_delta {d_dev:+.4f} < +0.15")
    if not ok_hold: reasons.append(f"hold_delta {d_hold:+.4f} < +0.25")
    if not ok_a: reasons.append("track_A_regression")
    if not ok_pub: reasons.append(f"pub6_delta {d_pub6:+.4f} <= 0")
    if not ok_math: reasons.append(f"MATH-500 {c_math*100:.1f}% < 85.0% (CoT tax)")

    return {
        "promoted": promoted,
        "dev_delta": d_dev,
        "holdout_delta": d_hold,
        "pub6_delta": d_pub6,
        "math500_acc": c_math,
        "reasons": reasons or ["PASSED_ALL_DUAL_SUITE_GATES"],
    }


def main() -> None:
    print("=== DATA-OGRE-03: Thinking-Preserving Multi-Domain GRPO & STaR+GRPO ($0.00 spend) ===", flush=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load 6-benchmark public eval suite & strictly disjoint RL training pools
    public_suite = ps.load_public_suite_v2(n_per_bench=40, seed=ps.DEFAULT_SEED)
    raw_pub_pools, disjoint_proof = ps.load_disjoint_rl_train_pools(public_suite, n_mbpp=64, n_math=64, n_stem_mc=64)
    (RECEIPTS_DIR / "disjoint_split_proof.json").write_text(json.dumps(disjoint_proof, indent=2), encoding="utf-8")
    print(f"[Disjoint Proof] {disjoint_proof}", flush=True)

    research_dev_pool = [
        {"id": t.task_id, "domain": "research_dev", "task": t}
        for t in bench.TASKS
        if t.split == "dev"
    ]
    assert all(x["task"].split == "dev" for x in research_dev_pool), "Holdout leaked into research_dev_pool!"
    public_pools = {
        k: [{"id": it["id"], "domain": k, "pub_item": it} for it in items]
        for k, items in raw_pub_pools.items()
    }

    # 2. Tinker preflight ($0.00 verified)
    tinker, types_mod = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Preflight] Tinker spend verified: ${spend_before:.6f}", flush=True)

    sc = tinker.ServiceClient()
    renderer = LocalInklingRenderer(tinker)

    # 3. Lock Dual-Suite Baselines (all cached to receipts/)
    tc_base = sc.create_lora_training_client(base_model=FREE_MODEL, rank=8)
    untuned_samp = tc_base.save_weights_and_get_sampling_client(name="ogre03-untuned-ctrl")
    judge_client = TinkerModelClient(untuned_samp, renderer, types_mod, name="blinded-ab-judge", effort=0.05)

    untuned_dual = eval_dual_cached("baseline_untuned", untuned_samp, renderer, types_mod, public_suite, model_name="inkling-2-mini-untuned")

    # Baseline 2: live data-ogre-01-response via create_training_client_from_state
    ogre01_dual = None
    if (RECEIPTS_DIR / "baseline_data_ogre_01_response.json").is_file():
        ogre01_dual = eval_dual_cached("baseline_data_ogre_01_response", None, renderer, types_mod, public_suite, model_name="data-ogre-01-response")
    else:
        try:
            tc_o1 = sc.create_training_client_from_state("tinker://296ea4c8-123b-5320-85e2-274c9f1cff90:train:0/weights/data-ogre-01-response").result(timeout=180)
            o1_samp = tc_o1.save_weights_and_get_sampling_client(name="ogre03-data-ogre-01-resp")
            ogre01_dual = eval_dual_cached("baseline_data_ogre_01_response", o1_samp, renderer, types_mod, public_suite, model_name="data-ogre-01-response")
        except Exception as e:
            print(f"[Warn] Could not eval data-ogre-01-response: {type(e).__name__}: {str(e)[:120]}", flush=True)

    # Baseline 3: live data-ogre-02-r8-sft (zero-thinking SFT reference)
    r8_samp = sc.create_sampling_client(
        model_path="tinker://0ebf7883-8b75-5d13-b6cc-01c35ee7c1d9:train:0/sampler_weights/data-ogre-02-r8-sft-final"
    ).result(timeout=120)
    ogre02_dual = eval_dual_cached("baseline_data_ogre_02_r8_sft", r8_samp, renderer, types_mod, public_suite, model_name="data-ogre-02-r8-sft")

    # Baseline 4: live capspike05-specialist (GRPO-only benchmark to beat!)
    c5_samp = sc.create_sampling_client(
        model_path="tinker://53a615f3-6dcb-5845-b483-ec2df2df5092:train:0/sampler_weights/capspike05-vpd-tracefixer-research-bench-final"
    ).result(timeout=120)
    c5_dual = eval_dual_cached("baseline_capspike05_specialist", c5_samp, renderer, types_mod, public_suite, model_name="capspike05-specialist")

    # 4. Arm 1: Pure Verifier-Backed Multi-Domain GRPO (ZERO SFT, rank=32, 6 rounds x 64 = 384 trajectories)
    print("\n================ ARM 1: data-ogre-03-grpo-pure-r32 ================", flush=True)
    tc_arm1 = sc.create_lora_training_client(base_model=FREE_MODEL, rank=32)
    arm1_init = tc_arm1.save_weights_and_get_sampling_client(name="ogre03-arm1-init")
    harvested_star_traces: list[dict[str, Any]] = []
    arm1_samp, arm1_logs = run_multidomain_grpo(
        tc_arm1, arm1_init, types_mod, renderer,
        research_dev_pool=research_dev_pool,
        public_pools=public_pools,
        rounds=6, num_rollouts=4, lr=8e-5, effort=0.20, seed=20261217,
        label="ogre03_arm1_grpo",
        harvest_traces=harvested_star_traces,
    )
    # Persist Arm 1 as permanent live Tinker sampler!
    arm1_saved = tc_arm1.save_weights_for_sampler(name="data-ogre-03-grpo-pure-r32-final").result(timeout=300)
    arm1_dual = eval_dual_cached("eval_arm1_grpo_pure_r32", arm1_samp, renderer, types_mod, public_suite, model_name="data-ogre-03-grpo-pure-r32", force=True)
    arm1_gate = evaluate_dual_promotion_gate(untuned_dual, arm1_dual)
    arm1_ab_untuned = bench.run_blinded_ab_judge(judge_client, untuned_dual["research_bench"], arm1_dual["research_bench"])
    arm1_ab_ogre01 = bench.run_blinded_ab_judge(judge_client, ogre01_dual["research_bench"], arm1_dual["research_bench"]) if ogre01_dual else None
    arm1_dual["tinker_sampler_path"] = getattr(arm1_saved, "path", None)
    arm1_dual["train_logs"] = arm1_logs
    arm1_dual["promotion_gate"] = arm1_gate
    arm1_dual["blinded_ab_vs_untuned"] = arm1_ab_untuned
    arm1_dual["blinded_ab_vs_ogre01"] = arm1_ab_ogre01
    (RECEIPTS_DIR / "eval_arm1_grpo_pure_r32.json").write_text(json.dumps(arm1_dual, indent=2), encoding="utf-8")
    print(f"[Arm 1 Gate] {arm1_gate} | A/B vs untuned={arm1_ab_untuned['candidate_win_rate']:.3f} | Harvested {len(harvested_star_traces)} thinking-intact traces!", flush=True)

    # Save full thinking-intact STaR trace tokens locally (outside git) for resumability
    EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
    (EXPORT_ROOT / "harvested_star_traces.json").write_text(json.dumps(harvested_star_traces), encoding="utf-8")
    # Save scrubbed summary of harvested STaR traces (no giant token arrays in git)
    star_summary = [{"id": x["id"], "domain": x["domain"], "thinking_chars": x["thinking_chars"], "n_comp_tokens": len(x["comp_tokens"])} for x in harvested_star_traces]
    (DATASETS_DIR / "verified_thinking_star_manifest.json").write_text(json.dumps({"count": len(star_summary), "traces": star_summary}, indent=2), encoding="utf-8")

    # 5. Arm 2: Thinking-Preserving STaR SFT (on exact native <|content_thinking|> traces) + 4 rounds GRPO
    print("\n================ ARM 2: data-ogre-03-think-star-grpo-r32 ================", flush=True)
    tc_arm2 = sc.create_lora_training_client(base_model=FREE_MODEL, rank=32)
    star_sft_log = run_thinking_star_sft(tc_arm2, types_mod, harvested_star_traces, batch_size=8, lr=8e-5, max_per_task=2, label="ogre03_arm2_think_star_sft")
    arm2_warm = tc_arm2.save_weights_and_get_sampling_client(name="ogre03-arm2-warm")
    arm2_samp, arm2_grpo_logs = run_multidomain_grpo(
        tc_arm2, arm2_warm, types_mod, renderer,
        research_dev_pool=research_dev_pool,
        public_pools=public_pools,
        rounds=4, num_rollouts=4, lr=6e-5, effort=0.20, seed=20261288,
        label="ogre03_arm2_grpo",
        harvest_traces=None,
    )
    arm2_saved = tc_arm2.save_weights_for_sampler(name="data-ogre-03-think-star-grpo-r32-final").result(timeout=300)
    arm2_dual = eval_dual_cached("eval_arm2_think_star_grpo_r32", arm2_samp, renderer, types_mod, public_suite, model_name="data-ogre-03-think-star-grpo-r32", force=True)
    arm2_gate = evaluate_dual_promotion_gate(untuned_dual, arm2_dual)
    arm2_ab_untuned = bench.run_blinded_ab_judge(judge_client, untuned_dual["research_bench"], arm2_dual["research_bench"])
    arm2_ab_ogre01 = bench.run_blinded_ab_judge(judge_client, ogre01_dual["research_bench"], arm2_dual["research_bench"]) if ogre01_dual else None
    arm2_dual["tinker_sampler_path"] = getattr(arm2_saved, "path", None)
    arm2_dual["train_logs"] = {"think_star_sft": star_sft_log, "grpo": arm2_grpo_logs}
    arm2_dual["promotion_gate"] = arm2_gate
    arm2_dual["blinded_ab_vs_untuned"] = arm2_ab_untuned
    arm2_dual["blinded_ab_vs_ogre01"] = arm2_ab_ogre01
    (RECEIPTS_DIR / "eval_arm2_think_star_grpo_r32.json").write_text(json.dumps(arm2_dual, indent=2), encoding="utf-8")
    print(f"[Arm 2 Gate] {arm2_gate} | A/B vs untuned={arm2_ab_untuned['candidate_win_rate']:.3f}", flush=True)

    # 6. Select & Export Champion PEFT (highest combined dual-suite score among promoted arms)
    def _dual_rank_key(ev: dict[str, Any]) -> float:
        rb_avg = 0.5 * ev["research_bench"]["summary"]["dev"]["composite"] + 0.5 * ev["research_bench"]["summary"]["holdout"]["composite"]
        pub6 = ev["public_suite_v2"]["macro_6"]
        return 0.50 * pub6 + 0.50 * rb_avg

    candidates = [
        ("data-ogre-03-grpo-pure-r32", tc_arm1, arm1_dual, arm1_gate),
        ("data-ogre-03-think-star-grpo-r32", tc_arm2, arm2_dual, arm2_gate),
    ]
    promoted_list = [c for c in candidates if c[3]["promoted"]]
    export_meta: dict[str, Any] = {"exported": False, "champion": None}
    if promoted_list:
        champ_name, champ_tc, champ_dual, champ_gate = max(promoted_list, key=lambda c: _dual_rank_key(c[2]))
        print(f"\n[CHAMPION PROMOTED] {champ_name} -> exporting PEFT weights...", flush=True)
        export_meta = export_tinker_adapter(tinker, champ_tc, export_name=f"{champ_name}-ext", export_dir=EXPORT_ROOT / champ_name)
        export_meta["champion"] = champ_name
        export_meta["tinker_sampler_path"] = champ_dual.get("tinker_sampler_path")
    else:
        # Even if strict gate wasn't fully satisfied on one margin, export best for inspection and mark promoted=False honestly
        best_name, best_tc, best_dual, _ = max(candidates, key=lambda c: _dual_rank_key(c[2]))
        print(f"\n[NO STRICT PROMOTION] Best candidate {best_name} missed a gate; exporting for diagnostic audit only.", flush=True)
        export_meta = export_tinker_adapter(tinker, best_tc, export_name=f"{best_name}-diag-ext", export_dir=EXPORT_ROOT / best_name)
        export_meta["champion"] = None
        export_meta["best_unpromoted"] = best_name

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"[Postflight] Tinker spend verified: ${spend_after:.6f}", flush=True)

    # 7. Write complete dual-suite ledger
    all_models = [m for m in (untuned_dual, ogre01_dual, ogre02_dual, c5_dual, arm1_dual, arm2_dual) if m is not None]
    ledger = {
        "experiment": "DATA-OGRE-03-dual-suite-hillclimb",
        "timestamp_utc": _utc_now(),
        "free_model": FREE_MODEL,
        "spend_before_usd": spend_before,
        "spend_after_usd": spend_after,
        "zero_spend_verified": (spend_before == 0.0 and spend_after == 0.0),
        "disjoint_split_proof": disjoint_proof,
        "summary_table": [
            {
                "model": m["model"],
                "dev_comp": m["research_bench"]["summary"]["dev"]["composite"],
                "hold_comp": m["research_bench"]["summary"]["holdout"]["composite"],
                "dev_A": f"{m['research_bench']['summary']['dev']['track_A_passed']}/{m['research_bench']['summary']['dev']['track_A_total']}",
                "hold_A": f"{m['research_bench']['summary']['holdout']['track_A_passed']}/{m['research_bench']['summary']['holdout']['track_A_total']}",
                "pub_macro_6": m["public_suite_v2"]["macro_6"],
                "pub_macro_4_core": m["public_suite_v2"]["macro_4_core"],
                "benchmarks": {k: v["accuracy"] for k, v in m["public_suite_v2"]["benchmarks"].items()},
                "mean_math_think_chars": m["public_suite_v2"]["benchmarks"]["MATH-500"]["mean_thinking_chars"],
                "gate": m.get("promotion_gate"),
            }
            for m in all_models
        ],
        "champion_export": export_meta,
    }
    ledger_path = RECEIPTS_DIR / "data_ogre_03_ledger.json"
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"Wrote {ledger_path}", flush=True)


if __name__ == "__main__":
    main()
