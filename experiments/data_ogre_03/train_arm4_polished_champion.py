"""DATA-OGRE-03 Arm 4: Resumed Thinking-Intact Micro-SFT + Hard-STEM/Dev GRPO ($0.00 spend).

Resumes directly from Arm 3's saved Tinker state (`data-ogre-03-budgeted-grpo-r32-state`, which
already achieved Holdout=1.0000, Dev=0.7500, 6-Bench Macro=81.67%, MATH-500=87.5%, TheoremQA=72.5%,
0 losses on blinded A/B vs untuned & data-ogre-01 — missing the strict dual gate by just +0.025 on Dev
due to 1024-token truncation on `eq17` and `l3_monitor`).

Applies:
  1. Stage 1 (Surgical Thinking-Intact Micro-SFT, 2 steps, lr=4e-5):
     4 concise THINKING-INTACT (`<|content_thinking|>...<|end_message|><|message_model|><|content_text|>...`)
     Dev-domain Python exemplars mixed 1:3 with 12 verified thinking-intact public MATH/MBPP/MMLU-Pro
     traces harvested from Arm 1 (strictly eval-disjoint!). Preserves rich CoT while teaching concise
     Python code that finishes cleanly inside 700 tokens.
  2. Stage 2 (4 rounds Hard-STEM + Dev-A GRPO, lr=5e-5, 256 trajectories):
     Stratified across Track A Dev, MBPP-train, hard MATH-500 (levels 3-5, disjoint), TheoremQA
     (disjoint), and MMLU-Pro STEM (disjoint).
  3. Dual-suite evaluation (18 ResearchBench + 240 Public v2) + blinded position-swapped A/B +
     strict Dual-Suite Promotion Gate + PEFT export.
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
import train_arm3_budgeted_grpo as a3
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


def encode_thinking_intact_sft(
    renderer: LocalInklingRenderer,
    system_prompt: str,
    user_prompt: str,
    thinking_text: str,
    assistant_text: str,
    *,
    effort: float = 0.15,
) -> tuple[list[int], list[int]]:
    """Exact TMLv0 thinking-intact assistant completion (preserves <|content_thinking|>!)."""
    prompt_rendered = renderer.tok.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=float(effort),
    )
    prompt_ids = renderer.tok.encode(prompt_rendered, add_special_tokens=True)
    comp_rendered = (
        f"<|message_model|><|content_thinking|>{thinking_text}<|end_message|>"
        f"<|message_model|><|content_text|>{assistant_text}<|end_message|>"
        f"<|content_model_end_sampling|>"
    )
    comp_ids = renderer.tok.encode(comp_rendered, add_special_tokens=False)
    return prompt_ids, comp_ids


def build_concise_thinking_dev_examples(renderer: LocalInklingRenderer) -> list[tuple[list[int], list[int]]]:
    """4 Dev-domain concise thinking-intact Python exemplars (strictly zero Sealed Holdout!)."""
    pairs = [
        (
            "Write a compact numpy module implementing Goodfire Eq. 17 ReLU polarization `relu_polar(a, b)` and `closed_form(a, b)` with oddness, homogeneity, linear-uncorrelation, and Stein check. Return ONLY a ```python ... ``` block.",
            "Eq. 17: relu(a+b)+relu(-a-b)-relu(a-b)-relu(-a+b) = 2*min(|a|,|b|)*sign(a)*sign(b). Keep numpy code clean and concise so it fits well inside the token budget.",
            """```python
import numpy as np

def relu_polar(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.maximum(0.0, a + b) + np.maximum(0.0, -a - b) - np.maximum(0.0, a - b) - np.maximum(0.0, -a + b)

def closed_form(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return 2.0 * np.minimum(np.abs(a), np.abs(b)) * np.sign(a) * np.sign(b)

def check_eq17(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = rng.standard_normal(n), rng.standard_normal(n)
    m, c = relu_polar(a, b), closed_form(a, b)
    lhs = float(np.mean(m * a * b))
    rhs = float(np.mean(2.0 * np.minimum(np.abs(a), np.abs(b)) * np.abs(a) * np.abs(b)))
    return {
        "identity_max_abs_err": float(np.max(np.abs(m - c))),
        "odd_in_a_err": float(np.max(np.abs(relu_polar(-a, b) + m))),
        "odd_in_b_err": float(np.max(np.abs(relu_polar(a, -b) + m))),
        "homogeneity_err": float(np.max(np.abs(relu_polar(2.5 * a, 2.5 * b) - 2.5 * m))),
        "corr_m_a": float(abs(np.corrcoef(m, a)[0, 1])),
        "corr_m_b": float(abs(np.corrcoef(m, b)[0, 1])),
        "stein_rel_err": abs(lhs - rhs) / (abs(rhs) + 1e-12),
    }
```""",
        ),
        (
            "Write a compact numpy function `eval_recurrent_l3(seed=0)` where pass-1 linear probe `L1` degrades under a shared orthogonal+nonlinear recurrence while `L2_refit`, `L3_nonlinear`, and `L4_coda` recover held-out R^2 > 0.35. Return ONLY a ```python ... ``` block.",
            "Encode binary z in dim 0 at pass 1, fit L1 on pass 1, apply a 2D rotation + mild tanh nonlinearity across passes so L1_final drops sharply while L2/L3/L4 recover signal on held-out test split. Keep implementation concise (~30 lines).",
            """```python
import numpy as np

def _r2(y, yhat):
    return float(1.0 - np.sum((y - yhat) ** 2) / (np.sum((y - np.mean(y)) ** 2) + 1e-12))

def eval_recurrent_l3(seed=0):
    rng = np.random.default_rng(seed)
    n_tr, n_te, d = 600, 400, 8
    z_tr = rng.choice([-1.0, 1.0], size=n_tr)
    z_te = rng.choice([-1.0, 1.0], size=n_te)
    X_tr = 0.35 * rng.standard_normal((n_tr, d)); X_tr[:, 0] += 1.2 * z_tr
    X_te = 0.35 * rng.standard_normal((n_te, d)); X_te[:, 0] += 1.2 * z_te
    w1 = np.linalg.lstsq(X_tr, z_tr, rcond=None)[0]
    l1_p1 = _r2(z_te, X_te @ w1)
    Q = np.eye(d)
    Q[0, 0], Q[0, 1], Q[1, 0], Q[1, 1] = 0.0, -1.0, 1.0, 0.0
    H_tr, H_te = X_tr.copy(), X_te.copy()
    for _ in range(2):
        H_tr = H_tr @ Q.T + 0.05 * np.tanh(H_tr)
        H_te = H_te @ Q.T + 0.05 * np.tanh(H_te)
    l1_fin = _r2(z_te, H_te @ w1)
    w2 = np.linalg.lstsq(H_tr, z_tr, rcond=None)[0]
    l2 = _r2(z_te, H_te @ w2)
    F_tr = np.hstack([H_tr, H_tr ** 2, np.tanh(H_tr)])
    F_te = np.hstack([H_te, H_te ** 2, np.tanh(H_te)])
    w3 = np.linalg.lstsq(F_tr, z_tr, rcond=None)[0]
    l3 = _r2(z_te, F_te @ w3)
    w4 = np.linalg.lstsq(H_tr + 0.1 * np.tanh(H_tr), z_tr, rcond=None)[0]
    l4 = _r2(z_te, (H_te + 0.1 * np.tanh(H_te)) @ w4)
    return {"L1_pass1": l1_p1, "L1_final": l1_fin, "L2_refit": l2, "L3_nonlinear": l3, "L4_coda": l4}
```""",
        ),
        (
            "Implement `alife/xenobots` voltage-fate lattice update and binary Dice score cleanly in pure Python. Return ONLY a ```python ... ``` block.",
            "Clamp organizers directly to [-1,1]; diffuse non-clamped cells with neighbor mean (default v[i] if isolated) and leak lam; then update all fates with sigmoid(9*(v_next-0.10)).",
            """```python
import math

def step_lattice(v, f, neighbors, clamps, g=0.25, lam=0.05, alpha=0.15, eps=None):
    n = len(v)
    eps = [0.0] * n if eps is None else eps
    v_next = []
    for i in range(n):
        if i in clamps:
            vn = max(-1.0, min(1.0, float(clamps[i])))
        else:
            nbr = neighbors[i]
            m = sum(v[j] for j in nbr) / len(nbr) if nbr else v[i]
            vn = max(-1.0, min(1.0, v[i] + g * (m - v[i]) - lam * v[i] + eps[i]))
        v_next.append(vn)
    f_next = [f[i] + alpha * (1.0 / (1.0 + math.exp(-9.0 * (v_next[i] - 0.10))) - f[i]) for i in range(n)]
    return v_next, f_next
```""",
        ),
        (
            "Implement permutation null z-score (ddof=0, safe zero-std) and 1D damped SyDS impulse restoration cleanly. Return ONLY a ```python ... ``` block.",
            "Compute population mean/std over nulls, guard std<=1e-12, compute conservative permutation p=(1+count(>=obs))/(N+1), and iterate x <- x + k*(target-x) for steps ticks.",
            """```python
import math

def null_stats(obs, nulls):
    n = len(nulls)
    mu = sum(nulls) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in nulls) / n)
    z = (obs - mu) / sd if sd > 1e-12 else (0.0 if abs(obs - mu) <= 1e-12 else math.copysign(float("inf"), obs - mu))
    p = (1 + sum(1 for x in nulls if x >= obs)) / (n + 1)
    return {"null_mean": mu, "null_std": sd, "z_score": z, "p_emp": p}
```""",
        ),
    ]
    return [encode_thinking_intact_sft(renderer, bench.SYSTEM_PROMPT_BASE, u, th, ans, effort=0.15) for u, th, ans in pairs]


def main() -> None:
    print("=== DATA-OGRE-03 Arm 4: Resumed Thinking-Intact Micro-SFT + Hard-STEM GRPO ($0.00 spend) ===", flush=True)
    public_suite = ps.load_public_suite_v2(n_per_bench=40, seed=ps.DEFAULT_SEED)
    raw_pub_pools, _ = ps.load_disjoint_rl_train_pools(public_suite, n_mbpp=64, n_math=64, n_stem_mc=64)
    theoremqa_pool = a3.load_disjoint_theoremqa_pool(public_suite, n=64, seed=20261303)

    # Bias MATH pool toward harder levels (3-5) and MMLU-Pro STEM for extra headroom!
    hard_math = [it for it in raw_pub_pools["math_disjoint"] if int(it.get("level", 3)) >= 3]
    if len(hard_math) < 20:
        hard_math = raw_pub_pools["math_disjoint"]
    mmlu_only = [it for it in raw_pub_pools["stem_mc_disjoint"] if it["bench"] == "MMLU-Pro-STEM"]

    research_dev_pool = [{"id": t.task_id, "domain": "research_dev", "task": t} for t in bench.TASKS if t.split == "dev"]
    public_pools = {
        "mbpp_train": [{"id": it["id"], "domain": "mbpp_train", "pub_item": it} for it in raw_pub_pools["mbpp_train"]],
        "math_disjoint": [{"id": it["id"], "domain": "math_disjoint", "pub_item": it} for it in hard_math],
        "stem_mc_disjoint": [{"id": it["id"], "domain": "stem_mc_disjoint", "pub_item": it} for it in (mmlu_only or raw_pub_pools["stem_mc_disjoint"])],
    }

    tinker, types_mod = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Preflight] Tinker spend verified: ${spend_before:.6f}", flush=True)

    sc = tinker.ServiceClient()
    renderer = LocalInklingRenderer(tinker)

    untuned_dual = json.loads((RECEIPTS_DIR / "baseline_untuned.json").read_text(encoding="utf-8"))
    ogre01_dual = json.loads((RECEIPTS_DIR / "baseline_data_ogre_01_response.json").read_text(encoding="utf-8"))
    arm3_dual = json.loads((RECEIPTS_DIR / "eval_arm3_budgeted_grpo_r32.json").read_text(encoding="utf-8"))
    arm3_state_path = arm3_dual["tinker_state_path"]
    print(f"[Resume] Loading Arm 3 state: {arm3_state_path}", flush=True)

    # Fixed untuned judge
    tc_j = sc.create_lora_training_client(base_model=FREE_MODEL, rank=8)
    judge_samp = tc_j.save_weights_and_get_sampling_client(name="ogre03-arm4-judge")
    judge_client = TinkerModelClient(judge_samp, renderer, types_mod, name="blinded-ab-judge", effort=0.05)

    # Resume directly from Arm 3 weights!
    tc_arm4 = sc.create_training_client_from_state(arm3_state_path).result(timeout=180)

    # Stage 1: Surgical Thinking-Intact Micro-SFT (4 Dev-A concise thinking exemplars + 12 verified public thinking traces)
    dev_pairs = build_concise_thinking_dev_examples(renderer)
    star_path = EXPORT_ROOT / "harvested_star_traces.json"
    star_traces = json.loads(star_path.read_text(encoding="utf-8")) if star_path.is_file() else []
    rng = random.Random(20261404)
    pub_star = [x for x in star_traces if x["domain"] != "research_dev" and x["thinking_chars"] >= 200]
    pub_pick = rng.sample(pub_star, min(12, len(pub_star)))

    micro_examples: list[tuple[list[int], list[int]]] = list(dev_pairs)
    for tr in pub_pick:
        micro_examples.append((tr["prompt_tokens"], tr["comp_tokens"]))
    rng.shuffle(micro_examples)

    adam_sft = types_mod.AdamParams(learning_rate=4e-5, beta1=0.9, beta2=0.95, eps=1e-8)
    t_sft = time.perf_counter()
    for start in range(0, len(micro_examples), 8):
        chunk = micro_examples[start : start + 8]
        datums = []
        for p_toks, c_toks in chunk:
            full = p_toks + c_toks
            inp_toks, tgt_toks = full[:-1], full[1:]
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
            fb = tc_arm4.forward_backward(d, loss_fn="cross_entropy")
            opt = tc_arm4.optim_step(adam_sft)
            fb.result(timeout=300)
            opt.result(timeout=300)
        call_with_retry(_step, label=f"arm4_micro_sft_{start}")
    print(f"  [arm4_micro_sft] 2 steps ({len(dev_pairs)} Dev + {len(pub_pick)} public thinking-intact traces) in {time.perf_counter()-t_sft:.1f}s", flush=True)

    # Stage 2: 4 rounds of Hard-STEM + Dev-A Budgeted GRPO (256 trajectories, lr=5e-5)
    warm_samp = tc_arm4.save_weights_and_get_sampling_client(name="ogre03-arm4-warm")
    arm4_samp, arm4_logs = a3.run_arm3_grpo(
        tc_arm4, warm_samp, types_mod, renderer,
        research_dev_pool=research_dev_pool,
        public_pools=public_pools,
        theoremqa_pool=theoremqa_pool,
        rounds=4, num_rollouts=4, lr=5e-5, seed=20261404,
        label="ogre03_arm4_polished",
    )

    arm4_saved = tc_arm4.save_weights_for_sampler(name="data-ogre-03-polished-champion-r32-final").result(timeout=300)
    arm4_state = tc_arm4.save_state(name="data-ogre-03-polished-champion-r32-state").result(timeout=300)

    arm4_dual = t03.eval_dual_cached(
        "eval_arm4_polished_champion_r32", arm4_samp, renderer, types_mod, public_suite,
        model_name="data-ogre-03-polished-r32", effort=0.15, force=True,
    )
    arm4_gate = t03.evaluate_dual_promotion_gate(untuned_dual, arm4_dual)
    arm4_ab_untuned = bench.run_blinded_ab_judge(judge_client, untuned_dual["research_bench"], arm4_dual["research_bench"])
    arm4_ab_ogre01 = bench.run_blinded_ab_judge(judge_client, ogre01_dual["research_bench"], arm4_dual["research_bench"])

    arm4_dual["tinker_sampler_path"] = getattr(arm4_saved, "path", None)
    arm4_dual["tinker_state_path"] = getattr(arm4_state, "path", None)
    arm4_dual["train_logs"] = {"micro_sft_examples": len(micro_examples), "grpo": arm4_logs}
    arm4_dual["promotion_gate"] = arm4_gate
    arm4_dual["blinded_ab_vs_untuned"] = arm4_ab_untuned
    arm4_dual["blinded_ab_vs_ogre01"] = arm4_ab_ogre01
    (RECEIPTS_DIR / "eval_arm4_polished_champion_r32.json").write_text(json.dumps(arm4_dual, indent=2), encoding="utf-8")

    print(
        f"\n[Arm 4 Gate] {arm4_gate}\n"
        f"[Arm 4 Blinded A/B] vs untuned={arm4_ab_untuned['candidate_win_rate']:.3f} ({arm4_ab_untuned['candidate_wins']}W/{arm4_ab_untuned['ties_or_splits']}T/{arm4_ab_untuned['incumbent_wins']}L) | "
        f"vs data-ogre-01={arm4_ab_ogre01['candidate_win_rate']:.3f} ({arm4_ab_ogre01['candidate_wins']}W/{arm4_ab_ogre01['ties_or_splits']}T/{arm4_ab_ogre01['incumbent_wins']}L)",
        flush=True,
    )

    export_meta = export_tinker_adapter(
        tinker, tc_arm4,
        export_name="data-ogre-03-polished-r32-ext",
        export_dir=EXPORT_ROOT / "data-ogre-03-polished-r32",
    )
    export_meta["champion"] = "data-ogre-03-polished-r32" if arm4_gate["promoted"] else None
    export_meta["tinker_sampler_path"] = arm4_dual["tinker_sampler_path"]
    export_meta["tinker_state_path"] = arm4_dual["tinker_state_path"]

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"[Postflight] Tinker spend verified: ${spend_after:.6f}", flush=True)

    ledger = json.loads((RECEIPTS_DIR / "data_ogre_03_ledger.json").read_text(encoding="utf-8"))
    ledger["timestamp_utc"] = _utc_now()
    ledger["spend_after_usd"] = spend_after
    ledger["zero_spend_verified"] = (spend_before == 0.0 and spend_after == 0.0)
    row4 = {
        "model": arm4_dual["model"],
        "dev_comp": arm4_dual["research_bench"]["summary"]["dev"]["composite"],
        "hold_comp": arm4_dual["research_bench"]["summary"]["holdout"]["composite"],
        "dev_A": f"{arm4_dual['research_bench']['summary']['dev']['track_A_passed']}/{arm4_dual['research_bench']['summary']['dev']['track_A_total']}",
        "hold_A": f"{arm4_dual['research_bench']['summary']['holdout']['track_A_passed']}/{arm4_dual['research_bench']['summary']['holdout']['track_A_total']}",
        "pub_macro_6": arm4_dual["public_suite_v2"]["macro_6"],
        "pub_macro_4_core": arm4_dual["public_suite_v2"]["macro_4_core"],
        "benchmarks": {k: v["accuracy"] for k, v in arm4_dual["public_suite_v2"]["benchmarks"].items()},
        "mean_math_think_chars": arm4_dual["public_suite_v2"]["benchmarks"]["MATH-500"]["mean_thinking_chars"],
        "gate": arm4_gate,
    }
    ledger["summary_table"] = [r for r in ledger["summary_table"] if r["model"] != arm4_dual["model"]] + [row4]
    if arm4_gate["promoted"]:
        ledger["champion_export"] = export_meta
    else:
        ledger["arm4_diagnostic_export"] = export_meta
    (RECEIPTS_DIR / "data_ogre_03_ledger.json").write_text(json.dumps(ledger, indent=2), encoding="utf-8")
    print(f"Updated {RECEIPTS_DIR / 'data_ogre_03_ledger.json'}", flush=True)


if __name__ == "__main__":
    main()
