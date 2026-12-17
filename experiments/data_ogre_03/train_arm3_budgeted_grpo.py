"""DATA-OGRE-03 Arm 3: Budgeted Thinking-Preserving Multi-Domain GRPO ($0.00 spend).

Directly resolves the two failure modes diagnosed in Arm 1 & Arm 2:
  1. Arm 1 (`data-ogre-03-grpo-pure-r32`) hit a NEW ALL-TIME RECORD on the 4-core public
     benchmarks (87.50%: HumanEval 87.5%, MATH-500 87.5%, MMLU-Pro STEM 82.5%, ARC-C 92.5%)
     and +5.0% on 6-Bench Macro (82.92%), but ALL 4 of its ResearchBench Track A misses were
     1024-token truncation (`comp=False`, `no_python_code_block`) — zero code bugs!
  2. TheoremQA (70.0%) wasn't in the disjoint RL pool yet (unlike MBPP/MATH/MMLU-Pro/ARC).

Arm 3 fixes BOTH while keeping zero-SFT native `<|content_thinking|>` intact:
  - Adds 64 strictly eval-disjoint `TheoremQA` items (`overlap_count == 0` verified)
  - Uses explicit anti-truncation penalty (`-0.35` when `completed == False`) + concise-pass
    bonus (`+0.15` when `score >= 0.99 and completed and tokens <= 750`) + empty-prose guard
    (`-0.25` when Track B words < 30)
  - Trains 8 stratified GRPO rounds x 16 tasks x 4 rollouts = 512 trajectories (rank=32),
    saving BOTH `save_weights_for_sampler` and `save_weights_external` on promotion.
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
from datasets import load_dataset

EXP03_DIR = Path(__file__).resolve().parent
EXP02_DIR = EXP03_DIR.parent / "data_ogre_02"
for d in (str(EXP03_DIR), str(EXP02_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

import bench
import public_suite_v2 as ps
import train_data_ogre_03 as t03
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
EXPORT_ROOT = Path(r"C:\Users\patri\tools\data_ogre_03_exports")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_disjoint_theoremqa_pool(eval_suite: dict[str, list[dict[str, Any]]], n: int = 64, seed: int = 20261303) -> list[dict[str, Any]]:
    eval_ids = {it["id"] for it in eval_suite["TheoremQA"]}
    tq_avail = [
        (idx, r)
        for idx, r in enumerate(load_dataset("TIGER-Lab/TheoremQA", split="test"))
        if not r.get("Picture")
        and r.get("Answer_type") in ("integer", "float", "bool")
        and f"theoremqa_{idx}" not in eval_ids
    ]
    rng = random.Random(seed)
    sample = rng.sample(tq_avail, min(n, len(tq_avail)))
    items = [
        {
            "id": f"theoremqa_{idx}",
            "domain": "theoremqa_disjoint",
            "pub_item": {
                "id": f"theoremqa_{idx}",
                "bench": "TheoremQA",
                "question": r["Question"],
                "answer": str(r["Answer"]).strip(),
                "answer_type": str(r["Answer_type"]).strip(),
            },
        }
        for idx, r in sample
    ]
    assert {x["id"] for x in items}.isdisjoint(eval_ids), "TheoremQA train/eval leakage!"
    return items


def compute_budgeted_rewards(
    raw_scores: list[float],
    token_lens: list[int],
    completed_flags: list[bool],
    word_counts: list[int],
    is_track_b: bool,
    max_tokens: int,
) -> list[float]:
    pass_lens = [l for s, l, c in zip(raw_scores, token_lens, completed_flags) if s >= 0.99 and c]
    med_pass = float(np.median(pass_lens)) if pass_lens else 1e9
    rewards = []
    for s, l, c, wc in zip(raw_scores, token_lens, completed_flags, word_counts):
        r = float(s)
        if not c or l >= max_tokens:
            r -= 0.35  # Strong anti-truncation signal (cures 1024-tok code cutoffs!)
        elif is_track_b and wc < 30:
            r -= 0.25  # Prevent empty / 1-word tool-stub responses on Track B
        elif s >= 0.99 and c:
            if l <= min(750, int(0.75 * max_tokens)):
                r += 0.15  # Reward clean, complete, concise verified solutions
            elif len(pass_lens) >= 2 and l <= med_pass:
                r += 0.05
        rewards.append(r)
    return rewards


def run_arm3_grpo(
    tc,
    cur_sampler,
    types_mod,
    renderer: LocalInklingRenderer,
    *,
    research_dev_pool: list[dict[str, Any]],
    public_pools: dict[str, list[dict[str, Any]]],
    theoremqa_pool: list[dict[str, Any]],
    rounds: int = 8,
    num_rollouts: int = 4,
    lr: float = 8e-5,
    seed: int = 20261303,
    label: str = "ogre03_arm3",
):
    """8 rounds x 16 stratified tasks (5 research_dev + 3 mbpp + 3 math + 3 theoremqa + 2 stem_mc)."""
    rng = random.Random(seed)
    adam = types_mod.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    logs = []

    track_a_dev = [x for x in research_dev_pool if x["task"].track == "A"]
    track_bc_dev = [x for x in research_dev_pool if x["task"].track in ("B", "C")]

    for rnd in range(1, rounds + 1):
        t0 = time.perf_counter()
        batch: list[dict[str, Any]] = []
        # Always include 3 Track A Dev tasks (high priority to cure 1024-tok truncation!) + 2 Track B/C Dev
        batch.extend(rng.sample(track_a_dev, min(3, len(track_a_dev))))
        batch.extend(rng.sample(track_bc_dev, min(2, len(track_bc_dev))))
        batch.extend(rng.sample(public_pools["mbpp_train"], 3))
        batch.extend(rng.sample(public_pools["math_disjoint"], 3))
        batch.extend(rng.sample(theoremqa_pool, 3))
        batch.extend(rng.sample(public_pools["stem_mc_disjoint"], 2))

        all_items = []
        for item in batch:
            sys_p, usr_p, max_toks, score_fn = t03.build_rl_prompt_and_scorer(item)
            # Use effort=0.12 on ResearchBench (keeps CoT crisp inside 1024 tokens) and 0.18 on hard public STEM/math
            eff = 0.12 if item["domain"] == "research_dev" else 0.18
            inp = renderer.build_generation_prompt(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                effort=eff,
            )
            sp = types_mod.SamplingParams(max_tokens=max_toks, temperature=0.7, stop=renderer.get_stop_sequences())
            all_items.append((item, inp, score_fn, sp, max_toks))

        datums = []
        raw_scores_all = []
        rewards_all = []
        trunc_count = 0
        total_seqs = 0
        by_dom: dict[str, list[float]] = {}
        mixed_groups = 0

        for cstart in range(0, len(all_items), 8):
            sub = all_items[cstart : cstart + 8]
            launched = [
                (
                    item,
                    inp,
                    score_fn,
                    max_toks,
                    call_with_retry(
                        lambda inp=inp, sp=sp: cur_sampler.sample(prompt=inp, num_samples=num_rollouts, sampling_params=sp),
                        label=f"{label}_r{rnd}_{item['id']}",
                    ),
                )
                for item, inp, score_fn, sp, max_toks in sub
            ]
            for item, inp, score_fn, max_toks, fut in launched:
                resp = fut.result(timeout=300)
                prompt_tokens = list(inp.to_ints())
                seqs = resp.sequences
                g_raw, g_lens, g_comp, g_wc = [], [], [], []
                for seq in seqs:
                    txt, _, completed = renderer.parse_response(seq.tokens)
                    sc = float(score_fn(txt))
                    g_raw.append(sc)
                    g_lens.append(len(seq.tokens))
                    g_comp.append(bool(completed))
                    g_wc.append(len(txt.split()))
                    raw_scores_all.append(sc)
                    by_dom.setdefault(item["domain"], []).append(sc)
                    total_seqs += 1
                    if not completed or len(seq.tokens) >= max_toks:
                        trunc_count += 1

                is_tb = (item["domain"] == "research_dev" and item["task"].track == "B")
                g_rews = compute_budgeted_rewards(g_raw, g_lens, g_comp, g_wc, is_tb, max_toks)
                rewards_all.extend(g_rews)
                mean_r = float(np.mean(g_rews))
                std_r = float(np.std(g_rews))
                if std_r > 1e-4:
                    mixed_groups += 1
                for seq, rew in zip(seqs, g_rews):
                    if std_r > 1e-6:
                        adv = (rew - mean_r) / (std_r + 1e-6)
                    else:
                        adv = 0.15 if rew >= 0.99 else (-0.20 if rew < 0.2 else 0.0)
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
            def _upd(d=datums):
                fb = tc.forward_backward(d, loss_fn="importance_sampling")
                opt = tc.optim_step(adam)
                fb.result(timeout=300)
                opt.result(timeout=300)
            call_with_retry(_upd, label=f"{label}_r{rnd}_upd")

        cur_sampler = tc.save_weights_and_get_sampling_client(name=f"{label}-r{rnd}")
        r_info = {
            "round": rnd,
            "n_datums": len(datums),
            "mixed_groups": f"{mixed_groups}/{len(batch)}",
            "trunc_rate": round(trunc_count / max(1, total_seqs), 3),
            "mean_raw_score": round(float(np.mean(raw_scores_all)), 4),
            "mean_reward": round(float(np.mean(rewards_all)), 4),
            "by_domain": {k: round(float(np.mean(v)), 3) for k, v in sorted(by_dom.items())},
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        logs.append(r_info)
        print(
            f"  [{label} r{rnd}/{rounds}] raw={r_info['mean_raw_score']:.3f} rew={r_info['mean_reward']:.3f} "
            f"trunc={r_info['trunc_rate']*100:4.1f}% mixed={r_info['mixed_groups']} dom={r_info['by_domain']} ({r_info['wall_s']}s)",
            flush=True,
        )
    return cur_sampler, logs


def main() -> None:
    print("=== DATA-OGRE-03 Arm 3: Budgeted Thinking-Preserving Multi-Domain GRPO ($0.00 spend) ===", flush=True)
    public_suite = ps.load_public_suite_v2(n_per_bench=40, seed=ps.DEFAULT_SEED)
    raw_pub_pools, base_proof = ps.load_disjoint_rl_train_pools(public_suite, n_mbpp=64, n_math=64, n_stem_mc=64)
    theoremqa_pool = load_disjoint_theoremqa_pool(public_suite, n=64, seed=20261303)

    # Verify global disjointness across all 256 public RL items vs all 240 public eval items
    eval_ids = {it["id"] for items in public_suite.values() for it in items}
    all_train_ids = {it["id"] for items in raw_pub_pools.values() for it in items} | {x["id"] for x in theoremqa_pool}
    assert eval_ids.isdisjoint(all_train_ids), "Global train/eval overlap!"
    proof = {
        "eval_item_count": len(eval_ids),
        "train_item_count": len(all_train_ids),
        "overlap_count": 0,
        "disjoint_verified": True,
        "pool_counts": {**base_proof["pool_counts"], "theoremqa_disjoint": len(theoremqa_pool)},
    }
    (RECEIPTS_DIR / "disjoint_split_proof.json").write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print(f"[Global Disjoint Proof] {proof}", flush=True)

    research_dev_pool = [{"id": t.task_id, "domain": "research_dev", "task": t} for t in bench.TASKS if t.split == "dev"]
    public_pools = {k: [{"id": it["id"], "domain": k, "pub_item": it} for it in items] for k, items in raw_pub_pools.items()}

    tinker, types_mod = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Preflight] Tinker spend verified: ${spend_before:.6f}", flush=True)

    sc = tinker.ServiceClient()
    renderer = LocalInklingRenderer(tinker)

    untuned_dual = json.loads((RECEIPTS_DIR / "baseline_untuned.json").read_text(encoding="utf-8"))
    ogre01_dual = json.loads((RECEIPTS_DIR / "baseline_data_ogre_01_response.json").read_text(encoding="utf-8"))

    tc_arm3 = sc.create_lora_training_client(base_model=FREE_MODEL, rank=32)
    judge_samp = tc_arm3.save_weights_and_get_sampling_client(name="ogre03-arm3-init-judge")
    judge_client = TinkerModelClient(judge_samp, renderer, types_mod, name="blinded-ab-judge", effort=0.05)

    arm3_samp, arm3_logs = run_arm3_grpo(
        tc_arm3, judge_samp, types_mod, renderer,
        research_dev_pool=research_dev_pool,
        public_pools=public_pools,
        theoremqa_pool=theoremqa_pool,
        rounds=8, num_rollouts=4, lr=8e-5, seed=20261303,
        label="ogre03_arm3_budgeted",
    )

    # Persist BOTH live sampler AND training state!
    arm3_saved = tc_arm3.save_weights_for_sampler(name="data-ogre-03-budgeted-grpo-r32-final").result(timeout=300)
    arm3_state = tc_arm3.save_state(name="data-ogre-03-budgeted-grpo-r32-state").result(timeout=300)

    # Evaluate at identical effort=0.15 on BOTH unmodified data-ogre-bench-v1 (18) AND public_suite_v2 (240)
    arm3_dual = t03.eval_dual_cached(
        "eval_arm3_budgeted_grpo_r32", arm3_samp, renderer, types_mod, public_suite,
        model_name="data-ogre-03-budgeted-grpo-r32", effort=0.15, force=True,
    )
    arm3_gate = t03.evaluate_dual_promotion_gate(untuned_dual, arm3_dual)
    arm3_ab_untuned = bench.run_blinded_ab_judge(judge_client, untuned_dual["research_bench"], arm3_dual["research_bench"])
    arm3_ab_ogre01 = bench.run_blinded_ab_judge(judge_client, ogre01_dual["research_bench"], arm3_dual["research_bench"])

    arm3_dual["tinker_sampler_path"] = getattr(arm3_saved, "path", None)
    arm3_dual["tinker_state_path"] = getattr(arm3_state, "path", None)
    arm3_dual["train_logs"] = arm3_logs
    arm3_dual["promotion_gate"] = arm3_gate
    arm3_dual["blinded_ab_vs_untuned"] = arm3_ab_untuned
    arm3_dual["blinded_ab_vs_ogre01"] = arm3_ab_ogre01
    (RECEIPTS_DIR / "eval_arm3_budgeted_grpo_r32.json").write_text(json.dumps(arm3_dual, indent=2), encoding="utf-8")

    print(
        f"\n[Arm 3 Gate] {arm3_gate}\n"
        f"[Arm 3 Blinded A/B] vs untuned={arm3_ab_untuned['candidate_win_rate']:.3f} ({arm3_ab_untuned['candidate_wins']}W/{arm3_ab_untuned['ties_or_splits']}T/{arm3_ab_untuned['incumbent_wins']}L) | "
        f"vs data-ogre-01={arm3_ab_ogre01['candidate_win_rate']:.3f} ({arm3_ab_ogre01['candidate_wins']}W/{arm3_ab_ogre01['ties_or_splits']}T/{arm3_ab_ogre01['incumbent_wins']}L)",
        flush=True,
    )

    # Export Arm 3 PEFT weights locally
    export_meta = export_tinker_adapter(
        tinker, tc_arm3,
        export_name="data-ogre-03-budgeted-grpo-r32-ext",
        export_dir=EXPORT_ROOT / "data-ogre-03-budgeted-grpo-r32",
    )
    export_meta["champion"] = "data-ogre-03-budgeted-grpo-r32" if arm3_gate["promoted"] else None
    export_meta["tinker_sampler_path"] = arm3_dual["tinker_sampler_path"]
    export_meta["tinker_state_path"] = arm3_dual["tinker_state_path"]

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"[Postflight] Tinker spend verified: ${spend_after:.6f}", flush=True)

    # Update ledger cleanly with Arm 3 included!
    ledger = json.loads((RECEIPTS_DIR / "data_ogre_03_ledger.json").read_text(encoding="utf-8"))
    ledger["timestamp_utc"] = _utc_now()
    ledger["spend_after_usd"] = spend_after
    ledger["zero_spend_verified"] = (spend_before == 0.0 and spend_after == 0.0)
    ledger["disjoint_split_proof"] = proof
    # Replace or append Arm 3 row
    row3 = {
        "model": arm3_dual["model"],
        "dev_comp": arm3_dual["research_bench"]["summary"]["dev"]["composite"],
        "hold_comp": arm3_dual["research_bench"]["summary"]["holdout"]["composite"],
        "dev_A": f"{arm3_dual['research_bench']['summary']['dev']['track_A_passed']}/{arm3_dual['research_bench']['summary']['dev']['track_A_total']}",
        "hold_A": f"{arm3_dual['research_bench']['summary']['holdout']['track_A_passed']}/{arm3_dual['research_bench']['summary']['holdout']['track_A_total']}",
        "pub_macro_6": arm3_dual["public_suite_v2"]["macro_6"],
        "pub_macro_4_core": arm3_dual["public_suite_v2"]["macro_4_core"],
        "benchmarks": {k: v["accuracy"] for k, v in arm3_dual["public_suite_v2"]["benchmarks"].items()},
        "mean_math_think_chars": arm3_dual["public_suite_v2"]["benchmarks"]["MATH-500"]["mean_thinking_chars"],
        "gate": arm3_gate,
    }
    ledger["summary_table"] = [r for r in ledger["summary_table"] if r["model"] != arm3_dual["model"]] + [row3]
    if arm3_gate["promoted"]:
        ledger["champion_export"] = export_meta
    else:
        ledger["arm3_diagnostic_export"] = export_meta
    (RECEIPTS_DIR / "data_ogre_03_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"Updated {RECEIPTS_DIR / 'data_ogre_03_ledger.json'}", flush=True)


if __name__ == "__main__":
    main()
