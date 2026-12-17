"""Standard Non-Homebrew Public Benchmark Suite for DATA-OGRE-02.

Evaluates models on 4 widely recognized public benchmarks from Hugging Face (160 items total,
40 per benchmark, deterministic seed=20261217):
  1. HumanEval      (openai/openai_humaneval)        — executable Python pass@1 (official tests)
  2. MATH-500       (HuggingFaceH4/MATH-500)         — competition math exact equivalence
  3. MMLU-Pro STEM  (TIGER-Lab/MMLU-Pro)             — 10-option hard STEM multiple choice (chance=10%)
  4. ARC-Challenge  (allenai/ai2_arc ARC-Challenge)  — scientific reasoning multiple choice

Runs at $0.00 verified spend on Tinker `thinkingmachines/Inkling-2-Mini:peft:65536:free`
(with concurrent batching) OR against a local squid5080 OpenAI-compatible endpoint.
"""
from __future__ import annotations

import argparse
import datetime
import fractions
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from datasets import load_dataset

from tinker_utils import (
    FREE_MODEL,
    LocalInklingRenderer,
    OpenAICompatClient,
    call_with_retry,
    check_zero_spend,
    ensure_tinker_imports,
)

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
REPORTS_DIR = EXP_DIR / "reports"

DEFAULT_SEED = 20261217
STEM_CATEGORIES = ("math", "physics", "computer science", "biology", "chemistry", "engineering")


# ---------------------------------------------------------------------------
# Dataset Loaders (Deterministic Stratified Slices)
# ---------------------------------------------------------------------------

def load_public_suite(n_per_bench: int = 40, seed: int = DEFAULT_SEED) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)

    # 1. HumanEval (164 total)
    he_ds = list(load_dataset("openai/openai_humaneval", split="test"))
    he_idx = sorted(rng.sample(range(len(he_ds)), min(n_per_bench, len(he_ds))))
    humaneval = [
        {
            "id": he_ds[i]["task_id"],
            "bench": "HumanEval",
            "prompt": he_ds[i]["prompt"],
            "test": he_ds[i]["test"],
            "entry_point": he_ds[i]["entry_point"],
        }
        for i in he_idx
    ]

    # 2. MATH-500 (500 total, stratified by level 1..5)
    m500_ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    by_lvl: dict[int, list[dict[str, Any]]] = {}
    for row in m500_ds:
        by_lvl.setdefault(int(row["level"]), []).append(row)
    math500 = []
    per_lvl = max(1, n_per_bench // max(1, len(by_lvl)))
    for lvl in sorted(by_lvl):
        pool = by_lvl[lvl]
        take = rng.sample(pool, min(per_lvl, len(pool)))
        for r in take:
            math500.append({
                "id": r["unique_id"],
                "bench": "MATH-500",
                "problem": r["problem"],
                "answer": r["answer"],
                "subject": r["subject"],
                "level": int(r["level"]),
            })
    math500 = math500[:n_per_bench]

    # 3. MMLU-Pro STEM (10-option hard multiple choice)
    mp_ds = [r for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test") if str(r.get("category", "")).lower() in STEM_CATEGORIES]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in mp_ds:
        by_cat.setdefault(str(r["category"]).lower(), []).append(r)
    mmlu_pro = []
    per_cat = max(1, (n_per_bench + len(by_cat) - 1) // max(1, len(by_cat)))
    for cat in sorted(by_cat):
        pool = by_cat[cat]
        take = rng.sample(pool, min(per_cat, len(pool)))
        for r in take:
            mmlu_pro.append({
                "id": f"mmlu_pro_{r['question_id']}",
                "bench": "MMLU-Pro-STEM",
                "question": r["question"],
                "options": list(r["options"]),
                "answer": str(r["answer"]).strip().upper(),
                "category": cat,
            })
    mmlu_pro = mmlu_pro[:n_per_bench]

    # 4. ARC-Challenge (1,172 total)
    arc_ds = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"))
    arc_idx = sorted(rng.sample(range(len(arc_ds)), min(n_per_bench, len(arc_ds))))
    arc_c = [
        {
            "id": str(arc_ds[i]["id"]),
            "bench": "ARC-Challenge",
            "question": arc_ds[i]["question"],
            "labels": list(arc_ds[i]["choices"]["label"]),
            "texts": list(arc_ds[i]["choices"]["text"]),
            "answer": str(arc_ds[i]["answerKey"]).strip().upper(),
        }
        for i in arc_idx
    ]

    return {
        "HumanEval": humaneval,
        "MATH-500": math500,
        "MMLU-Pro-STEM": mmlu_pro,
        "ARC-Challenge": arc_c,
    }


# ---------------------------------------------------------------------------
# Prompt Builders & Deterministic Verifiers
# ---------------------------------------------------------------------------

def build_prompt(item: dict[str, Any]) -> tuple[str, str, int]:
    b = item["bench"]
    if b == "HumanEval":
        sys_p = "You are an expert Python programmer. Complete the requested function cleanly and accurately. Output ONLY a single ```python ... ``` code block containing the complete function (including any needed imports)."
        usr_p = f"Complete the following Python function so it passes all edge cases:\n\n```python\n{item['prompt']}\n```"
        return sys_p, usr_p, 768
    if b == "MATH-500":
        sys_p = "You are a rigorous mathematician. Solve the problem concisely and put your final simplified answer inside \\boxed{...}."
        usr_p = f"Problem:\n{item['problem']}\n\nGive your final answer inside \\boxed{{...}}."
        return sys_p, usr_p, 1024
    if b == "MMLU-Pro-STEM":
        sys_p = "You are a scientific reasoning assistant. Choose the single best option and end your response with `Answer: <LETTER>`."
        opts = "\n".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(item["options"]))
        usr_p = f"Question ({item['category']}):\n{item['question']}\n\nOptions:\n{opts}\n\nEnd with `Answer: <LETTER>` (e.g. `Answer: C`)."
        return sys_p, usr_p, 768
    if b == "ARC-Challenge":
        sys_p = "You are a scientific reasoning assistant. Choose the single best option and end your response with `Answer: <LABEL>`."
        opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(item["labels"], item["texts"]))
        usr_p = f"Question:\n{item['question']}\n\nChoices:\n{opts}\n\nEnd with `Answer: <LABEL>`."
        return sys_p, usr_p, 512
    raise ValueError(f"Unknown bench: {b}")


def _extract_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text.strip()


def score_humaneval(item: dict[str, Any], response: str) -> dict[str, Any]:
    code = _extract_code(response)
    if not code:
        return {"correct": False, "error": "empty_code"}
    # If model returned only the body (indented) without def, prepend official prompt
    if f"def {item['entry_point']}" not in code:
        candidate = item["prompt"] + "\n" + code
    else:
        # Include any imports/helpers from prompt if missing
        candidate = item["prompt"].split(f"def {item['entry_point']}")[0] + "\n" + code
    script = f"{candidate}\n\n{item['test']}\n\ncheck({item['entry_point']})\nprint('HE_PASS')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp = Path(tf.name)
    try:
        p = subprocess.run(
            [sys.executable, str(tmp)],
            capture_output=True,
            text=True,
            timeout=8,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        ok = (p.returncode == 0 and "HE_PASS" in p.stdout)
        return {"correct": ok, "error": "" if ok else (p.stderr.strip() or p.stdout.strip())[-220:]}
    except subprocess.TimeoutExpired:
        return {"correct": False, "error": "timeout_8s"}
    finally:
        tmp.unlink(missing_ok=True)


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                if depth == 0:
                    return text[start:i].strip()
                depth -= 1
    m = re.search(r"(?:final answer|answer)\s*(?:is|:)\s*\$?([^\n$]+)\$?", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip().rstrip(".")
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _norm_math(s: str) -> str:
    s = s.strip()
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\ ", "")
    s = s.replace("$", "").replace(" ", "").rstrip(".")
    # Strip trailing text units if wrapped in \text{...}
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s


def _try_float(s: str) -> float | None:
    s = _norm_math(s)
    # Handle \frac{a}{b}
    m = re.fullmatch(r"(-?)\\frac\{([+-]?\d+(?:\.\d+)?)\}\{([+-]?\d+(?:\.\d+)?)\}", s)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        den = float(m.group(3))
        return sign * float(m.group(2)) / den if den != 0 else None
    try:
        if "/" in s and s.count("/") == 1:
            return float(fractions.Fraction(s))
        return float(s.replace(",", ""))
    except Exception:
        return None


def score_math500(item: dict[str, Any], response: str) -> dict[str, Any]:
    pred_raw = extract_boxed(response)
    gold_raw = str(item["answer"]).strip()
    pn, gn = _norm_math(pred_raw), _norm_math(gold_raw)
    if pn == gn and pn != "":
        return {"correct": True, "pred": pred_raw, "gold": gold_raw}
    pf, gf = _try_float(pn), _try_float(gn)
    if pf is not None and gf is not None and math.isfinite(pf) and math.isfinite(gf):
        if abs(pf - gf) <= 1e-6 * max(1.0, abs(gf)):
            return {"correct": True, "pred": pred_raw, "gold": gold_raw}
    return {"correct": False, "pred": pred_raw[:80], "gold": gold_raw}


def extract_choice(text: str, valid_labels: list[str]) -> str:
    vset = {v.upper() for v in valid_labels}
    # 1. Explicit Answer: X or \boxed{X}
    for pat in (
        r"(?:final\s+)?answer\s*(?:is|:)\s*\*?\*?\(?([A-J1-9])\)?\*?\*?",
        r"\\boxed\{\s*\(?([A-J1-9])\)?\s*\}",
        r"(?:option|choice)\s+\(?([A-J1-9])\)?\s*(?:is correct|\.?$)",
    ):
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        for m in reversed(matches):
            if m.upper() in vset:
                return m.upper()
    # 2. Fallback: last standalone valid label token near end
    tail = text[-120:]
    tokens = re.findall(r"\b([A-J1-9])\b", tail)
    for t in reversed(tokens):
        if t.upper() in vset:
            return t.upper()
    return ""


def score_item(item: dict[str, Any], response: str) -> dict[str, Any]:
    b = item["bench"]
    if b == "HumanEval":
        return score_humaneval(item, response)
    if b == "MATH-500":
        return score_math500(item, response)
    if b == "MMLU-Pro-STEM":
        valid = [chr(65 + i) for i in range(len(item["options"]))]
        pred = extract_choice(response, valid)
        return {"correct": pred == item["answer"], "pred": pred, "gold": item["answer"]}
    if b == "ARC-Challenge":
        valid = [str(l).upper() for l in item["labels"]]
        pred = extract_choice(response, valid)
        return {"correct": pred == item["answer"], "pred": pred, "gold": item["answer"]}
    raise ValueError(b)


# ---------------------------------------------------------------------------
# Concurrent Tinker & Local Evaluation Engine
# ---------------------------------------------------------------------------

def eval_tinker_sampler(
    sampler,
    renderer: LocalInklingRenderer,
    types_mod,
    suite: dict[str, list[dict[str, Any]]],
    *,
    model_name: str,
    effort: float = 0.15,
    concurrency: int = 8,
) -> dict[str, Any]:
    out_summary: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []
    t_total = time.perf_counter()

    for bname, items in suite.items():
        t0 = time.perf_counter()
        n_correct = 0
        toks = []
        for start in range(0, len(items), concurrency):
            chunk = items[start : start + concurrency]
            futs = []
            for it in chunk:
                sys_p, usr_p, max_toks = build_prompt(it)
                inp = renderer.build_generation_prompt(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    effort=effort,
                )
                sp = types_mod.SamplingParams(max_tokens=max_toks, temperature=0.0, stop=renderer.get_stop_sequences())
                futs.append((
                    it,
                    call_with_retry(lambda inp=inp, sp=sp: sampler.sample(prompt=inp, num_samples=1, sampling_params=sp), label=f"{model_name}_{bname}"),
                ))
            for it, fut in futs:
                resp = fut.result(timeout=300)
                seq = resp.sequences[0]
                txt, think_chars, _ = renderer.parse_response(seq.tokens)
                sc = score_item(it, txt)
                n_correct += int(sc["correct"])
                toks.append(len(seq.tokens))
                all_records.append({
                    "bench": bname,
                    "id": it["id"],
                    "correct": sc["correct"],
                    "score_info": sc,
                    "output_tokens": len(seq.tokens),
                    "thinking_chars": think_chars,
                })
        acc = round(n_correct / max(1, len(items)), 4)
        out_summary[bname] = {
            "correct": n_correct,
            "total": len(items),
            "accuracy": acc,
            "mean_tokens": round(sum(toks) / max(1, len(toks)), 1),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(f"  [{model_name:<24}] {bname:<14}: {n_correct:2d}/{len(items)} ({acc*100:5.1f}%) | mean_tok={out_summary[bname]['mean_tokens']:5.1f} | {out_summary[bname]['wall_s']}s", flush=True)

    macro_avg = round(sum(v["accuracy"] for v in out_summary.values()) / max(1, len(out_summary)), 4)
    return {
        "model": model_name,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "macro_average": macro_avg,
        "wall_s_total": round(time.perf_counter() - t_total, 1),
        "benchmarks": out_summary,
        "records": all_records,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-bench", type=int, default=40)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--effort", type=float, default=0.15)
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()

    print(f"=== DATA-OGRE-02 Standard Public Benchmark Suite (n={args.n_per_bench}/bench, seed={args.seed}) ===", flush=True)
    suite = load_public_suite(n_per_bench=args.n_per_bench, seed=args.seed)
    print("Loaded benchmarks:", {k: len(v) for k, v in suite.items()}, flush=True)

    tinker, types_mod = ensure_tinker_imports()
    bill_before = check_zero_spend(tinker, FREE_MODEL)
    spend_before = float(bill_before["billing_window_cost_usd"])
    print(f"[Preflight] Tinker spend verified: ${spend_before:.6f}", flush=True)

    sc = tinker.ServiceClient()
    renderer = LocalInklingRenderer(tinker)

    models_to_eval: list[tuple[str, Any]] = []

    # 1. Untuned Inkling-2-Mini control
    tc_base = sc.create_lora_training_client(base_model=FREE_MODEL, rank=8)
    untuned_samp = tc_base.save_weights_and_get_sampling_client(name="pubbench-untuned-ctrl")
    models_to_eval.append(("inkling-2-mini-untuned", untuned_samp))

    # 2. Incumbent data-ogre-01-response (loaded from Tinker training checkpoint)
    try:
        tc_o1 = sc.create_lora_training_client(base_model=FREE_MODEL, rank=8)
        tc_o1.load_state("tinker://296ea4c8-123b-5320-85e2-274c9f1cff90:train:0/weights/data-ogre-01-response").result(timeout=180)
        o1_samp = tc_o1.save_weights_and_get_sampling_client(name="pubbench-data-ogre-01-resp")
        models_to_eval.append(("data-ogre-01-response", o1_samp))
        print("[Loaded] data-ogre-01-response from Tinker training state", flush=True)
    except Exception as e:
        print(f"[Skip] data-ogre-01-response load_state failed: {type(e).__name__}: {str(e)[:120]}", flush=True)

    # 3. data-ogre-02-r8-sft (live sampler checkpoint on Tinker)
    r8_samp = sc.create_sampling_client(
        model_path="tinker://0ebf7883-8b75-5d13-b6cc-01c35ee7c1d9:train:0/sampler_weights/data-ogre-02-r8-sft-final"
    ).result(timeout=120)
    models_to_eval.append(("data-ogre-02-r8-sft", r8_samp))
    print("[Loaded] data-ogre-02-r8-sft from live Tinker sampler checkpoint", flush=True)

    # 4. Also check CAPSPIKE-05 specialist for cross-specialist comparison
    try:
        c5_samp = sc.create_sampling_client(
            model_path="tinker://53a615f3-6dcb-5845-b483-ec2df2df5092:train:0/sampler_weights/capspike05-vpd-tracefixer-research-bench-final"
        ).result(timeout=120)
        models_to_eval.append(("capspike05-specialist", c5_samp))
        print("[Loaded] capspike05-specialist from live Tinker sampler checkpoint", flush=True)
    except Exception as e:
        print(f"[Skip] capspike05-specialist: {type(e).__name__}", flush=True)

    results = []
    for name, samp in models_to_eval:
        print(f"\n--- Evaluating {name} ---", flush=True)
        res = eval_tinker_sampler(
            samp, renderer, types_mod, suite,
            model_name=name, effort=args.effort, concurrency=args.concurrency,
        )
        results.append(res)

    bill_after = check_zero_spend(tinker, FREE_MODEL)
    spend_after = float(bill_after["billing_window_cost_usd"])
    print(f"\n[Postflight] Tinker spend verified: ${spend_after:.6f}", flush=True)

    out_obj = {
        "suite": "DATA-OGRE-02-standard-public-benchmarks-v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": args.seed,
        "n_per_bench": args.n_per_bench,
        "effort": args.effort,
        "spend_before_usd": spend_before,
        "spend_after_usd": spend_after,
        "zero_spend_verified": (spend_before == 0.0 and spend_after == 0.0),
        "models": results,
    }
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    rec_path = RECEIPTS_DIR / "public_benchmarks_tinker.json"
    rec_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    # Write Markdown summary table
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    md = [
        "# DATA-OGRE-02 Standard Public Benchmark Table (Non-Homebrew)",
        "",
        f"- **Benchmarks (`n={args.n_per_bench}` each, seed `{args.seed}`, `160` total items/model):** `HumanEval` (`openai/openai_humaneval`), `MATH-500` (`HuggingFaceH4/MATH-500`), `MMLU-Pro STEM` (`TIGER-Lab/MMLU-Pro`, 10-option), `ARC-Challenge` (`allenai/ai2_arc`).",
        f"- **Endpoint:** `{FREE_MODEL}` | **Verified Paid Spend:** `${spend_before:.6f}` -> `${spend_after:.6f}`",
        "",
        "| Model | HumanEval (pass@1) | MATH-500 | MMLU-Pro STEM (10-opt) | ARC-Challenge | **Macro Avg** | Avg Tok/Item |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m in results:
        bs = m["benchmarks"]
        avg_tok = round(sum(v["mean_tokens"] for v in bs.values()) / len(bs), 1)
        md.append(
            f"| `{m['model']}` "
            f"| {bs['HumanEval']['accuracy']*100:.1f}% ({bs['HumanEval']['correct']}/{bs['HumanEval']['total']}) "
            f"| {bs['MATH-500']['accuracy']*100:.1f}% ({bs['MATH-500']['correct']}/{bs['MATH-500']['total']}) "
            f"| {bs['MMLU-Pro-STEM']['accuracy']*100:.1f}% ({bs['MMLU-Pro-STEM']['correct']}/{bs['MMLU-Pro-STEM']['total']}) "
            f"| {bs['ARC-Challenge']['accuracy']*100:.1f}% ({bs['ARC-Challenge']['correct']}/{bs['ARC-Challenge']['total']}) "
            f"| **{m['macro_average']*100:.2f}%** | {avg_tok} |"
        )
    md_path = REPORTS_DIR / "PUBLIC_BENCHMARKS_TABLE.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {rec_path} and {md_path}", flush=True)


if __name__ == "__main__":
    main()
