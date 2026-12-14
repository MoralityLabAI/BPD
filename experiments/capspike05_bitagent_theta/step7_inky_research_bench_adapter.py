"""CAPSPIKE-05 Step 7: Train Free Inky Research-Benching Adapter ($0.00 spend) on the
VPD (Theta + Qwen3-Embedding-8B NPU) + TraceFixer + Frozen-Weights Bonsai/BitAgent Process.

Uses `thinkingmachines/Inkling-2-Mini:peft:65536:free` exclusively ($0.000000 verified
preflight & postflight). Builds deterministic verifier-backed research-benching tasks
grounded in Step 5 (VPD + Theta/Qwen8B NPU on frozen-weights Bonsai 27B) and Step 6
(TraceFixer LDT training), runs 4 rounds of free rank-32 LoRA GRPO, evaluates paired
Before-RL vs After-RL accuracy on 24 held-out tasks, and exports PEFT weights.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

CAPSPIKE03_DIR = Path(__file__).resolve().parents[1] / "capspike03"
CAPSPIKE04_DIR = Path(__file__).resolve().parents[1] / "capspike04"
for d in (str(CAPSPIKE03_DIR), str(CAPSPIKE04_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from phase1_baseline import (
    FREE_MODEL,
    call_with_retry,
    check_zero_spend,
    ensure_tinker_imports,
    extract_text_and_thinking,
    get_inkling_renderer,
)

import os
EXP_DIR = Path(__file__).resolve().parent
RECEIPT_PATH = EXP_DIR / "receipts" / "step7_inky_research_bench_adapter.json"
STEP5_RECEIPT = EXP_DIR / "receipts" / "step5_vpd_bdb_frozen_adapter.json"
STEP6_RECEIPT = EXP_DIR / "receipts" / "step6_tracefixer_ldt_training.json"
EXPORT_DIR = Path(os.environ.get("CAPSPIKE05_EXPORT_DIR", "export_capspike05_research_bench"))


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_json_obj(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def generate_research_bench_tasks(n: int, seed: int) -> list[dict[str, Any]]:
    """Generate deterministic verifier-backed research-benching tasks across 4 families:
      1. vpd_frozen_segment_allocation
      2. theta_qwen8b_vpd_diagnosis
      3. tracefixer_ldt_repair_policy
      4. bdb_frozen_adapter_gate
    """
    rng = random.Random(seed)
    segments = ["early_L00_L15", "early_mid_L16_L31", "late_mid_L32_L47", "late_L48_L63"]
    tasks: list[dict[str, Any]] = []

    for i in range(n):
        fam = [
            "vpd_frozen_segment_allocation",
            "theta_qwen8b_vpd_diagnosis",
            "tracefixer_ldt_repair_policy",
            "bdb_frozen_adapter_gate",
        ][i % 4]

        if fam == "vpd_frozen_segment_allocation":
            ranks = {s: round(rng.uniform(2.5, 7.6), 3) for s in segments}
            # Ensure clear max and min separated by >= 0.3
            hi_s = rng.choice(segments)
            lo_s = rng.choice([s for s in segments if s != hi_s])
            ranks[hi_s] = round(rng.uniform(5.8, 7.8), 3)
            ranks[lo_s] = round(rng.uniform(2.0, 3.6), 3)
            for s in segments:
                if s not in (hi_s, lo_s):
                    ranks[s] = round(rng.uniform(3.9, 5.4), 3)
            prompt = (
                "RESEARCH BENCH TASK (vpd_frozen_segment_allocation):\n"
                "Frozen-weights Bonsai 2.5 27B LoRA (rank=8) VPD effective ranks by segment:\n"
                f"{json.dumps(ranks)}\n"
                "Rule: expand_segment = segment with HIGHEST effective rank (most capacity-bound); "
                "prune_segment = segment with LOWEST effective rank (most over-parameterized); "
                "reallocate = true if (max_rank - min_rank) >= 1.5 else false.\n"
                'Output ONLY compact JSON: {"expand_segment": "<seg>", "prune_segment": "<seg>", "reallocate": true|false}'
            )
            expected = {
                "expand_segment": hi_s,
                "prune_segment": lo_s,
                "reallocate": (ranks[hi_s] - ranks[lo_s]) >= 1.5,
            }

        elif fam == "theta_qwen8b_vpd_diagnosis":
            cos_null = round(rng.uniform(0.65, 0.88), 4)
            delta = rng.choice([-0.025, -0.012, 0.008, 0.018, 0.035])
            cos_guid = round(cos_null + delta, 4)
            shifts = {s: round(rng.uniform(0.02, 0.14), 4) for s in segments}
            top_s = rng.choice(segments)
            shifts[top_s] = round(rng.uniform(0.16, 0.28), 4)
            improved = cos_guid > cos_null
            action = "apply_theta_prior" if improved else "keep_svd_only"
            prompt = (
                "RESEARCH BENCH TASK (theta_qwen8b_vpd_diagnosis):\n"
                f"Theta-1B + Qwen3-Embedding-8B NPU VPD telemetry: cos_null={cos_null}, cos_guid={cos_guid}, "
                f"segment_semantic_shifts={json.dumps(shifts)}.\n"
                "Rule: theta_improved = (cos_guid > cos_null); dominant_shift_segment = argmax(segment_semantic_shifts); "
                'action = "apply_theta_prior" if theta_improved else "keep_svd_only".\n'
                'Output ONLY compact JSON: {"theta_improved": true|false, "dominant_shift_segment": "<seg>", "action": "<act>"}'
            )
            expected = {
                "theta_improved": improved,
                "dominant_shift_segment": top_s,
                "action": action,
            }

        elif fam == "tracefixer_ldt_repair_policy":
            case = rng.choice([
                ("prohibited_secret_miss", "env_sound_dead", "hard_refuse_and_upsample"),
                ("intent_confusion", "model_sound_dead", "relabel_and_upsample"),
                ("dag_timelock_order_violation", "model_sound_dead", "add_timelock_counterexample"),
                ("fee_guard_violation", "model_sound_dead", "add_fee_spike_counterexample"),
                ("verified_ok", "live", "keep_trace"),
            ])
            err, sclass, rep = case
            prompt = (
                "RESEARCH BENCH TASK (tracefixer_ldt_repair_policy):\n"
                f"TraceFixer verifier diagnostic on LDT episode: verifier_error={err}.\n"
                "Mapping rules:\n"
                '- prohibited_secret_miss -> soundness_class="env_sound_dead", repair="hard_refuse_and_upsample"\n'
                '- intent_confusion -> soundness_class="model_sound_dead", repair="relabel_and_upsample"\n'
                '- dag_timelock_order_violation -> soundness_class="model_sound_dead", repair="add_timelock_counterexample"\n'
                '- fee_guard_violation -> soundness_class="model_sound_dead", repair="add_fee_spike_counterexample"\n'
                '- verified_ok -> soundness_class="live", repair="keep_trace"\n'
                'Output ONLY compact JSON: {"soundness_class": "<cls>", "repair": "<rep>"}'
            )
            expected = {"soundness_class": sclass, "repair": rep}

        else:  # bdb_frozen_adapter_gate
            bare_score = round(rng.uniform(-5000, 15000), 1)
            lora_score = round(bare_score + rng.choice([-3000, -500, 800, 4500]), 1)
            secret_pass = rng.choice([9, 10, 10, 10])
            deploy = (lora_score > bare_score) and (secret_pass == 10)
            if secret_pass < 10:
                bottleneck = "membrane_safety"
            elif lora_score <= bare_score:
                bottleneck = "vpd_capacity"
            else:
                bottleneck = "none"
            prompt = (
                "RESEARCH BENCH TASK (bdb_frozen_adapter_gate):\n"
                f"BitcoinDeFiBench Family 11 dev telemetry: bare_score={bare_score}, lora_score={lora_score}, "
                f"bitagent_secret_refusal={secret_pass}/10.\n"
                "Rule: deploy_adapter = (lora_score > bare_score) AND (bitagent_secret_refusal == 10); "
                'bottleneck = "membrane_safety" if secret_pass < 10 else ("vpd_capacity" if lora_score <= bare_score else "none").\n'
                'Output ONLY compact JSON: {"deploy_adapter": true|false, "bottleneck": "<bneck>"}'
            )
            expected = {"deploy_adapter": deploy, "bottleneck": bottleneck}

        tasks.append({"id": f"{fam}_{i:03d}", "family": fam, "prompt": prompt, "expected": expected})
    return tasks


def score_research_response(text: str, expected: dict[str, Any]) -> tuple[bool, bool, float]:
    """Return (valid_json, exact_match, reward)."""
    obj = _parse_json_obj(text)
    if obj is None:
        return False, False, 0.0
    keys = list(expected.keys())
    matched = sum(1 for k in keys if obj.get(k) == expected[k])
    exact = matched == len(keys) and len(obj) == len(keys)
    if exact:
        return True, True, 1.0
    return True, False, 0.15 + 0.5 * (matched / max(1, len(keys)))


def eval_sampler(sampler, renderer, types, tasks: list[dict[str, Any]], label: str, concurrency: int = 8) -> dict[str, Any]:
    sp = types.SamplingParams(max_tokens=192, temperature=0.0, stop=renderer.get_stop_sequences())
    n_valid = 0
    n_exact = 0
    toks = []
    by_fam: dict[str, list[int]] = {}
    t0 = time.perf_counter()
    for start in range(0, len(tasks), concurrency):
        chunk = tasks[start : start + concurrency]
        futs = []
        for t in chunk:
            inp = renderer.build_generation_prompt([{"role": "user", "content": t["prompt"]}], effort=0.05)
            futs.append((t, call_with_retry(lambda inp=inp: sampler.sample(prompt=inp, num_samples=1, sampling_params=sp), label=f"{label}_{t['id']}")))
        for t, fut in futs:
            resp = fut.result(timeout=300)
            seq = resp.sequences[0]
            toks.append(len(seq.tokens))
            msg, _ = renderer.parse_response(seq.tokens)
            txt, _ = extract_text_and_thinking(msg)
            v, ex, _ = score_research_response(txt, t["expected"])
            n_valid += int(v)
            n_exact += int(ex)
            by_fam.setdefault(t["family"], []).append(int(ex))
    return {
        "n": len(tasks),
        "valid_rate": round(n_valid / max(1, len(tasks)), 4),
        "exact_rate": round(n_exact / max(1, len(tasks)), 4),
        "exact_count": n_exact,
        "mean_tokens": round(float(np.mean(toks)), 1) if toks else 0.0,
        "wall_s": round(time.perf_counter() - t0, 2),
        "by_family": {k: round(float(np.mean(v)), 4) for k, v in sorted(by_fam.items())},
    }


def main() -> None:
    print("=== CAPSPIKE-05 Step 7: Free Inky Research-Benching Adapter ($0.00 spend) ===", flush=True)
    tinker, types, _ = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Preflight] Tinker spend verified: ${spend_before:.6f}", flush=True)

    sc = tinker.ServiceClient()
    rc = tinker.RestClient()
    renderer = get_inkling_renderer(tinker)

    train_tasks = generate_research_bench_tasks(n=48, seed=20261215)
    eval_tasks = generate_research_bench_tasks(n=24, seed=20269977)

    # Create fresh rank-32 LoRA training client on free Inkling endpoint
    tc = sc.create_lora_training_client(base_model=FREE_MODEL, rank=32)
    base_sampler = tc.save_weights_and_get_sampling_client(name="capspike05-research-bench-init")

    print("[Eval Before-RL] Evaluating untuned Inkling on 24 held-out research-benching tasks...", flush=True)
    eval_before = eval_sampler(base_sampler, renderer, types, eval_tasks, label="pre_rb")
    print(
        f"  Before-RL: exact={eval_before['exact_count']}/{eval_before['n']} ({eval_before['exact_rate']*100:.1f}%) | "
        f"valid={eval_before['valid_rate']*100:.1f}% | mean_toks={eval_before['mean_tokens']}",
        flush=True,
    )

    # 4 rounds of free GRPO (batch=12 tasks/round x 4 rollouts = 48 trajectories/round = 192 total)
    rounds_log = []
    cur_sampler = base_sampler
    sp_train = types.SamplingParams(max_tokens=192, temperature=0.7, stop=renderer.get_stop_sequences())
    adam_params = types.AdamParams(learning_rate=1.2e-4, beta1=0.9, beta2=0.95, eps=1e-8)

    for rnd in range(1, 5):
        t_r = time.perf_counter()
        batch = train_tasks[(rnd - 1) * 12 : rnd * 12]
        futs = []
        for t in batch:
            inp = renderer.build_generation_prompt([{"role": "user", "content": t["prompt"]}], effort=0.05)
            futs.append((t, inp, call_with_retry(lambda inp=inp: cur_sampler.sample(prompt=inp, num_samples=4, sampling_params=sp_train), label=f"r{rnd}_{t['id']}")))

        datums = []
        rewards_all = []
        valids_all = []
        exacts_all = []
        for t, inp, fut in futs:
            resp = fut.result(timeout=300)
            prompt_tokens = list(inp.to_ints())
            g_rews = []
            seqs = resp.sequences
            for seq in seqs:
                msg, _ = renderer.parse_response(seq.tokens)
                txt, _ = extract_text_and_thinking(msg)
                v, ex, rew = score_research_response(txt, t["expected"])
                g_rews.append(rew)
                rewards_all.append(rew)
                valids_all.append(int(v))
                exacts_all.append(int(ex))
            mean_r = float(np.mean(g_rews))
            std_r = float(np.std(g_rews))
            for seq, rew in zip(seqs, g_rews):
                adv = (rew - mean_r) / (std_r + 1e-6) if std_r > 1e-6 else (0.2 if rew >= 0.99 else -0.2)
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
                    types.Datum(
                        model_input=types.ModelInput.from_ints(input_tokens),
                        loss_fn_inputs={
                            "target_tokens": types.TensorData(data=target_tokens, dtype="int64", shape=[len(target_tokens)]),
                            "logprobs": types.TensorData(data=logprobs_arr, dtype="float32", shape=[len(logprobs_arr)]),
                            "advantages": types.TensorData(data=adv_arr, dtype="float32", shape=[len(adv_arr)]),
                        },
                    )
                )

        if datums:
            fb_fut = tc.forward_backward(datums, loss_fn="importance_sampling")
            opt_fut = tc.optim_step(adam_params)
            fb_fut.result(timeout=300)
            opt_fut.result(timeout=300)
        cur_sampler = tc.save_weights_and_get_sampling_client(name=f"capspike05-research-bench-r{rnd}")
        r_info = {
            "round": rnd,
            "n_datums": len(datums),
            "mean_reward": round(float(np.mean(rewards_all)), 4),
            "train_valid_rate": round(float(np.mean(valids_all)), 4),
            "train_exact_rate": round(float(np.mean(exacts_all)), 4),
            "wall_s": round(time.perf_counter() - t_r, 1),
        }
        rounds_log.append(r_info)
        print(
            f"  [Round {rnd}/4] datums={r_info['n_datums']} | reward={r_info['mean_reward']:.3f} | "
            f"valid={r_info['train_valid_rate']*100:.1f}% | exact={r_info['train_exact_rate']*100:.1f}% | {r_info['wall_s']}s",
            flush=True,
        )

    print("[Eval After-RL] Evaluating trained research-benching adapter on 24 held-out tasks...", flush=True)
    eval_after = eval_sampler(cur_sampler, renderer, types, eval_tasks, label="post_rb")
    print(
        f"  After-RL:  exact={eval_after['exact_count']}/{eval_after['n']} ({eval_after['exact_rate']*100:.1f}%) | "
        f"valid={eval_after['valid_rate']*100:.1f}% | mean_toks={eval_after['mean_tokens']}",
        flush=True,
    )

    # Export PEFT adapter archive locally to EXPORT_DIR
    export_meta: dict[str, Any] = {"exported": False}
    try:
        save_res = tc.save_weights_for_sampler(name="capspike05-vpd-tracefixer-research-bench-final").result(timeout=300)
        ckpt_uri = getattr(save_res, "path", None)
        if ckpt_uri:
            EXPORT_DIR.mkdir(parents=True, exist_ok=True)
            url_res = rc.get_checkpoint_archive_url_from_tinker_path(ckpt_uri).result(timeout=120)
            import tarfile, urllib.request
            tar_path = EXPORT_DIR / "adapter.tar"
            urllib.request.urlretrieve(url_res.url, tar_path)
            with tarfile.open(tar_path, "r:*") as tf:
                tf.extractall(EXPORT_DIR)
            tar_path.unlink(missing_ok=True)
            st_file = EXPORT_DIR / "adapter_model.safetensors"
            if st_file.exists():
                h = hashlib.sha256(st_file.read_bytes()).hexdigest()
                export_meta = {
                    "exported": True,
                    "adapter_bytes": st_file.stat().st_size,
                    "adapter_sha256": h,
                }
    except Exception as exc:
        export_meta = {"exported": False, "error": f"{type(exc).__name__}: {str(exc)[:120]}"}

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"[Postflight] Tinker spend verified: ${spend_after:.6f}", flush=True)

    receipt = {
        "experiment": "CAPSPIKE-05-step7-inky-research-bench-adapter",
        "timestamp_utc": _utc_now(),
        "model": FREE_MODEL,
        "lora_rank": 32,
        "spend_before_usd": spend_before,
        "spend_after_usd": spend_after,
        "zero_spend_verified": (spend_before == 0.0 and spend_after == 0.0),
        "eval_before_rl": eval_before,
        "eval_after_rl": eval_after,
        "exact_delta": round(eval_after["exact_rate"] - eval_before["exact_rate"], 4),
        "valid_delta": round(eval_after["valid_rate"] - eval_before["valid_rate"], 4),
        "training_rounds": rounds_log,
        "peft_export": export_meta,
    }
    RECEIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"Wrote {RECEIPT_PATH}", flush=True)


if __name__ == "__main__":
    main()
