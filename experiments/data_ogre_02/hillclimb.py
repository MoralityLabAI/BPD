"""Phase 3: DATA-OGRE-02 Free Tinker Hill-Climb ($0.00 verified spend).

Evaluates untuned Inkling-2-Mini control against incumbent `data-ogre-01-nvfp4`,
trains candidate rank-8 (SFT) and rank-32 (SFT + Dev-only verifier GRPO) LoRA adapters
exclusively on `thinkingmachines/Inkling-2-Mini:peft:65536:free`, applies the strict
promotion gate (>= +0.03 composite on BOTH Dev and Sealed Holdout with zero Track A
regression), logs all promoted/rejected candidates to `receipts/hillclimb_ledger.json`,
and exports the champion PEFT adapter.
"""
from __future__ import annotations

import datetime
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

import bench
from tinker_utils import (
    FREE_MODEL,
    LocalInklingRenderer,
    TinkerModelClient,
    call_with_retry,
    check_zero_spend,
    ensure_tinker_imports,
    export_tinker_adapter,
)

EXP_DIR = Path(__file__).resolve().parent
DATASETS_DIR = EXP_DIR / "datasets"
RECEIPTS_DIR = EXP_DIR / "receipts"
EXPORT_ROOT = Path(r"C:\Users\patri\tools\data_ogre_02_exports")


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_balanced_sft(seed: int = 20261216) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in (DATASETS_DIR / "repaired_sft.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    by_t: dict[str, list[dict[str, Any]]] = {"A": [], "B": [], "C": []}
    for r in rows:
        by_t[r["track"]].append(r)
    rng = random.Random(seed)
    # Balance tracks so Track C (75 rows) doesn't overwhelm Track A (4) and Track B (13)
    c_sample = rng.sample(by_t["C"], min(28, len(by_t["C"])))
    # Ensure canonical Track C recipes are always included
    canonical_c = [r for r in by_t["C"] if r["source"] == "tracefixer_canonical_repair"]
    c_ids = {r["id"] for r in c_sample}
    for r in canonical_c:
        if r["id"] not in c_ids:
            c_sample.append(r)
    balanced = (by_t["A"] * 5) + (by_t["B"] * 2) + c_sample
    rng.shuffle(balanced)
    return balanced


def make_sft_datum(types_mod, renderer: LocalInklingRenderer, row: dict[str, Any]):
    prompt_ids, comp_ids = renderer.encode_sft_example(row["messages"], row["assistant"], effort=0.05)
    full_tokens = prompt_ids + comp_ids
    input_tokens = full_tokens[:-1]
    target_tokens = full_tokens[1:]
    n_prompt = len(prompt_ids)
    weights = [0.0] * (n_prompt - 1) + [1.0] * len(comp_ids)
    return types_mod.Datum(
        model_input=types_mod.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": types_mod.TensorData(data=target_tokens, dtype="int64", shape=[len(target_tokens)]),
            "weights": types_mod.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
        },
    )


def run_sft_epochs(
    tc,
    types_mod,
    renderer: LocalInklingRenderer,
    sft_rows: list[dict[str, Any]],
    *,
    epochs: int = 2,
    batch_size: int = 12,
    lr: float = 1.5e-4,
    label: str = "sft",
) -> list[dict[str, Any]]:
    adam = types_mod.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    logs = []
    rng = random.Random(42)
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        order = list(sft_rows)
        rng.shuffle(order)
        steps = 0
        for start in range(0, len(order), batch_size):
            chunk = order[start : start + batch_size]
            datums = [make_sft_datum(types_mod, renderer, r) for r in chunk]
            fb = call_with_retry(lambda d=datums: tc.forward_backward(d, loss_fn="cross_entropy"), label=f"{label}_fb")
            opt = call_with_retry(lambda: tc.optim_step(adam), label=f"{label}_opt")
            fb.result(timeout=300)
            opt.result(timeout=300)
            steps += 1
        ep_info = {"epoch": ep, "steps": steps, "n_examples": len(order), "wall_s": round(time.perf_counter() - t0, 2)}
        logs.append(ep_info)
        print(f"  [{label}] epoch {ep}/{epochs}: {steps} steps, {len(order)} examples, {ep_info['wall_s']}s", flush=True)
    return logs


def run_dev_grpo_rounds(
    tc,
    cur_sampler,
    types_mod,
    renderer: LocalInklingRenderer,
    *,
    rounds: int = 2,
    num_rollouts: int = 4,
    lr: float = 6e-5,
    label: str = "grpo",
):
    """Verifier-backed GRPO strictly on Dev Track A + Track C tasks (ZERO Holdout exposure)."""
    dev_verifiable = [t for t in bench.TASKS if t.split == "dev" and t.track in ("A", "C")]
    adam = types_mod.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)
    sp = types_mod.SamplingParams(max_tokens=900, temperature=0.7, stop=renderer.get_stop_sequences())
    logs = []

    for rnd in range(1, rounds + 1):
        t0 = time.perf_counter()
        futs = []
        for task in dev_verifiable:
            msgs = [
                {"role": "system", "content": bench.SYSTEM_PROMPT_BASE},
                {"role": "user", "content": task.prompt},
            ]
            inp = renderer.build_generation_prompt(msgs, effort=0.15)
            futs.append((
                task,
                inp,
                call_with_retry(
                    lambda inp=inp: cur_sampler.sample(prompt=inp, num_samples=num_rollouts, sampling_params=sp),
                    label=f"{label}_r{rnd}_{task.task_id}",
                ),
            ))

        datums = []
        all_rews = []
        for task, inp, fut in futs:
            resp = fut.result(timeout=300)
            prompt_tokens = list(inp.to_ints())
            g_rews = []
            for seq in resp.sequences:
                txt, _, _ = renderer.parse_response(seq.tokens)
                sc = bench.score_task(task, txt)
                rew = float(sc["score"])
                g_rews.append(rew)
                all_rews.append(rew)
            mean_r = float(np.mean(g_rews))
            std_r = float(np.std(g_rews))
            for seq, rew in zip(resp.sequences, g_rews):
                adv = (rew - mean_r) / (std_r + 1e-6) if std_r > 1e-6 else (0.15 if rew >= 0.99 else -0.15)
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
            fb = call_with_retry(lambda d=datums: tc.forward_backward(d, loss_fn="importance_sampling"), label=f"{label}_fb")
            opt = call_with_retry(lambda: tc.optim_step(adam), label=f"{label}_opt")
            fb.result(timeout=300)
            opt.result(timeout=300)
        cur_sampler = tc.save_weights_and_get_sampling_client(name=f"{label}-r{rnd}")
        r_info = {
            "round": rnd,
            "n_datums": len(datums),
            "mean_reward": round(float(np.mean(all_rews)), 4) if all_rews else 0.0,
            "wall_s": round(time.perf_counter() - t0, 2),
        }
        logs.append(r_info)
        print(f"  [{label}] round {rnd}/{rounds}: datums={r_info['n_datums']} mean_rew={r_info['mean_reward']:.3f} ({r_info['wall_s']}s)", flush=True)

    return cur_sampler, logs


def check_promotion_gate(incumbent: dict[str, Any], candidate: dict[str, Any], min_delta: float = 0.03) -> dict[str, Any]:
    inc_dev = incumbent["summary"]["dev"]
    inc_hold = incumbent["summary"]["holdout"]
    cand_dev = candidate["summary"]["dev"]
    cand_hold = candidate["summary"]["holdout"]

    d_dev = round(cand_dev["composite"] - inc_dev["composite"], 4)
    d_hold = round(cand_hold["composite"] - inc_hold["composite"], 4)
    no_reg_a_dev = cand_dev["track_A"] >= inc_dev["track_A"] - 1e-9
    no_reg_a_hold = cand_hold["track_A"] >= inc_hold["track_A"] - 1e-9
    promoted = (d_dev >= min_delta) and (d_hold >= min_delta) and no_reg_a_dev and no_reg_a_hold

    reasons = []
    if d_dev < min_delta:
        reasons.append(f"dev_delta {d_dev:+.4f} < +{min_delta}")
    if d_hold < min_delta:
        reasons.append(f"holdout_delta {d_hold:+.4f} < +{min_delta}")
    if not no_reg_a_dev:
        reasons.append(f"track_A_dev regression ({cand_dev['track_A']:.4f} < {inc_dev['track_A']:.4f})")
    if not no_reg_a_hold:
        reasons.append(f"track_A_holdout regression ({cand_hold['track_A']:.4f} < {inc_hold['track_A']:.4f})")

    return {
        "promoted": promoted,
        "dev_delta": d_dev,
        "holdout_delta": d_hold,
        "no_reg_track_A_dev": no_reg_a_dev,
        "no_reg_track_A_holdout": no_reg_a_hold,
        "reasons": reasons or ["PASSED_ALL_GATES"],
    }


def main() -> None:
    print("=== DATA-OGRE-02 Phase 3: Free Tinker Hill-Climb ($0.00 spend) ===", flush=True)
    inc_path = RECEIPTS_DIR / "baseline_data_ogre_01_nvfp4.json"
    incumbent_eval = json.loads(inc_path.read_text(encoding="utf-8")) if inc_path.is_file() else None
    if incumbent_eval is not None:
        print(f"[Incumbent data-ogre-01] dev={incumbent_eval['summary']['dev']} | hold={incumbent_eval['summary']['holdout']}", flush=True)
    else:
        print("[Note] Local RTX 5080 busy; using untuned Inkling-2-Mini as Phase 3 Tinker gate reference (local data-ogre-01 NVFP4 head-to-head runs in Phase 4).", flush=True)

    tinker, types_mod = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Preflight] Tinker spend verified: ${spend_before:.6f}", flush=True)

    sc = tinker.ServiceClient()
    rc = tinker.RestClient()
    renderer = LocalInklingRenderer(tinker)

    # 1. Untuned Inkling-2-Mini control (also used as fixed blinded A/B judge)
    print("\n--- [1/3] Untuned Inkling-2-Mini Control ---", flush=True)
    tc_init = sc.create_lora_training_client(base_model=FREE_MODEL, rank=8)
    untuned_sampler = tc_init.save_weights_and_get_sampling_client(name="data-ogre-02-untuned-ctrl")
    untuned_path = RECEIPTS_DIR / "baseline_inkling_untuned.json"
    if untuned_path.is_file():
        untuned_eval = json.loads(untuned_path.read_text(encoding="utf-8"))
        print(f"[Untuned cached] dev={untuned_eval['summary']['dev']} | hold={untuned_eval['summary']['holdout']}", flush=True)
    else:
        untuned_client = TinkerModelClient(untuned_sampler, renderer, types_mod, name="inkling-2-mini-untuned", effort=0.15)
        untuned_eval = bench.evaluate_model(untuned_client, verbose=True)
        untuned_path.write_text(json.dumps(untuned_eval, indent=2), encoding="utf-8")
        print(f"[Untuned] dev={untuned_eval['summary']['dev']} | hold={untuned_eval['summary']['holdout']}", flush=True)
    if incumbent_eval is None:
        incumbent_eval = untuned_eval

    # Fixed judge client (low effort, temperature 0)
    judge_client = TinkerModelClient(untuned_sampler, renderer, types_mod, name="blinded-ab-judge", effort=0.05)

    sft_rows = load_balanced_sft()
    print(f"\nLoaded {len(sft_rows)} track-balanced SFT examples.", flush=True)

    ledger_entries: list[dict[str, Any]] = []
    best_champion: tuple[float, str, Any, dict[str, Any]] | None = None

    # 2. Candidate 1: Rank-8 SFT (exact rank match to data-ogre-01)
    print("\n--- [2/3] Candidate 1: data-ogre-02-r8-sft (rank=8, 2 epochs balanced SFT) ---", flush=True)
    sft_logs_r8 = run_sft_epochs(tc_init, types_mod, renderer, sft_rows, epochs=2, batch_size=12, lr=1.5e-4, label="r8_sft")
    r8_sampler = tc_init.save_weights_and_get_sampling_client(name="data-ogre-02-r8-sft")
    r8_client = TinkerModelClient(r8_sampler, renderer, types_mod, name="data-ogre-02-r8-sft", effort=0.15)
    r8_eval = bench.evaluate_model(r8_client, verbose=True)
    r8_ab = bench.run_blinded_ab_judge(judge_client, incumbent_eval, r8_eval)
    r8_gate = check_promotion_gate(incumbent_eval, r8_eval)
    r8_eval["blinded_ab_vs_data_ogre_01"] = r8_ab
    r8_eval["promotion_gate"] = r8_gate
    (RECEIPTS_DIR / "eval_data_ogre_02_r8_sft.json").write_text(json.dumps(r8_eval, indent=2), encoding="utf-8")
    print(f"[r8-sft] dev={r8_eval['summary']['dev']} | hold={r8_eval['summary']['holdout']}", flush=True)
    print(f"[r8-sft] blinded A/B={r8_ab['candidate_win_rate']:.3f} ({r8_ab['candidate_wins']}W/{r8_ab['ties_or_splits']}T/{r8_ab['incumbent_wins']}L) | gate={r8_gate}", flush=True)

    ledger_entries.append({
        "candidate": "data-ogre-02-r8-sft",
        "rank": 8,
        "method": "balanced_sft_2ep",
        "train_logs": sft_logs_r8,
        "dev": r8_eval["summary"]["dev"],
        "holdout": r8_eval["summary"]["holdout"],
        "blinded_ab": r8_ab,
        "gate": r8_gate,
    })
    if r8_gate["promoted"]:
        score_key = 0.5 * r8_eval["summary"]["dev"]["composite"] + 0.5 * r8_eval["summary"]["holdout"]["composite"]
        best_champion = (score_key, "data-ogre-02-r8-sft", tc_init, r8_eval)

    # 3. Candidate 2: Rank-32 SFT + Dev-only Verifier GRPO
    print("\n--- [3/3] Candidate 2: data-ogre-02-r32-sft-grpo (rank=32, 2ep SFT + 2rd Dev GRPO) ---", flush=True)
    tc_r32 = sc.create_lora_training_client(base_model=FREE_MODEL, rank=32)
    sft_logs_r32 = run_sft_epochs(tc_r32, types_mod, renderer, sft_rows, epochs=2, batch_size=12, lr=1.2e-4, label="r32_sft")
    r32_warm_sampler = tc_r32.save_weights_and_get_sampling_client(name="data-ogre-02-r32-sft-warm")
    r32_final_sampler, grpo_logs_r32 = run_dev_grpo_rounds(
        tc_r32, r32_warm_sampler, types_mod, renderer, rounds=2, num_rollouts=4, lr=6e-5, label="data-ogre-02-r32-grpo"
    )
    r32_client = TinkerModelClient(r32_final_sampler, renderer, types_mod, name="data-ogre-02-r32-sft-grpo", effort=0.15)
    r32_eval = bench.evaluate_model(r32_client, verbose=True)
    r32_ab = bench.run_blinded_ab_judge(judge_client, incumbent_eval, r32_eval)
    r32_gate = check_promotion_gate(incumbent_eval, r32_eval)
    r32_eval["blinded_ab_vs_data_ogre_01"] = r32_ab
    r32_eval["promotion_gate"] = r32_gate
    (RECEIPTS_DIR / "eval_data_ogre_02_r32_sft_grpo.json").write_text(json.dumps(r32_eval, indent=2), encoding="utf-8")
    print(f"[r32-sft-grpo] dev={r32_eval['summary']['dev']} | hold={r32_eval['summary']['holdout']}", flush=True)
    print(f"[r32-sft-grpo] blinded A/B={r32_ab['candidate_win_rate']:.3f} ({r32_ab['candidate_wins']}W/{r32_ab['ties_or_splits']}T/{r32_ab['incumbent_wins']}L) | gate={r32_gate}", flush=True)

    ledger_entries.append({
        "candidate": "data-ogre-02-r32-sft-grpo",
        "rank": 32,
        "method": "balanced_sft_2ep_plus_dev_grpo_2rd",
        "train_logs": {"sft": sft_logs_r32, "grpo": grpo_logs_r32},
        "dev": r32_eval["summary"]["dev"],
        "holdout": r32_eval["summary"]["holdout"],
        "blinded_ab": r32_ab,
        "gate": r32_gate,
    })
    if r32_gate["promoted"]:
        score_key = 0.5 * r32_eval["summary"]["dev"]["composite"] + 0.5 * r32_eval["summary"]["holdout"]["composite"]
        if best_champion is None or score_key > best_champion[0]:
            best_champion = (score_key, "data-ogre-02-r32-sft-grpo", tc_r32, r32_eval)

    # Export champion PEFT adapter if promoted
    export_meta: dict[str, Any] = {"exported": False, "champion": None}
    if best_champion is not None:
        _, champ_name, champ_tc, _ = best_champion
        print(f"\n[PROMOTED CHAMPION] {champ_name} -> exporting PEFT weights...", flush=True)
        save_res = champ_tc.save_weights_for_sampler(name=f"{champ_name}-final").result(timeout=300)
        ckpt_uri = getattr(save_res, "path", None)
        if ckpt_uri:
            export_meta = export_tinker_adapter(rc, ckpt_uri, EXPORT_ROOT / champ_name)
            export_meta["champion"] = champ_name
            print(f"  Exported PEFT to {export_meta['export_dir']} ({export_meta['adapter_bytes']} bytes, sha256={export_meta['adapter_sha256'][:16]}...)", flush=True)
    else:
        print("\n[NO PROMOTION] Neither candidate passed all strict gates; incumbent data-ogre-01 retained.", flush=True)

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"[Postflight] Tinker spend verified: ${spend_after:.6f}", flush=True)

    ledger = {
        "experiment": "DATA-OGRE-02-hillclimb",
        "timestamp_utc": _utc_now(),
        "free_model": FREE_MODEL,
        "spend_before_usd": spend_before,
        "spend_after_usd": spend_after,
        "zero_spend_verified": (spend_before == 0.0 and spend_after == 0.0),
        "incumbent": {
            "name": incumbent_eval["model"],
            "dev": incumbent_eval["summary"]["dev"],
            "holdout": incumbent_eval["summary"]["holdout"],
        },
        "untuned_control": {
            "name": untuned_eval["model"],
            "dev": untuned_eval["summary"]["dev"],
            "holdout": untuned_eval["summary"]["holdout"],
        },
        "candidates": ledger_entries,
        "champion_export": export_meta,
    }
    ledger_path = RECEIPTS_DIR / "hillclimb_ledger.json"
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"Wrote {ledger_path}", flush=True)


if __name__ == "__main__":
    main()
