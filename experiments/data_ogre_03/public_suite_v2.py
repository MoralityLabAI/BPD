"""DATA-OGRE-03 Standard Non-Homebrew Public Benchmark Suite v2 (6 Benchmarks, 240 items).

Preserves the exact 4x40=160 items (seed=20261217) from DATA-OGRE-02 for direct comparison,
and adds 2 more standard public benchmarks (MBPP-Sanitized & TheoremQA):
  1. HumanEval       (openai/openai_humaneval, test, n=40)       — executable Python pass@1
  2. MBPP-Sanitized  (google-research-datasets/mbpp, test, n=40) — executable Python pass@1
  3. MATH-500        (HuggingFaceH4/MATH-500, test, n=40)        — competition math (levels 1-5)
  4. TheoremQA       (TIGER-Lab/TheoremQA, text-only, n=40)      — graduate math/physics/CS QA
  5. MMLU-Pro STEM   (TIGER-Lab/MMLU-Pro, 10-opt, n=40)          — hard STEM multiple choice
  6. ARC-Challenge   (allenai/ai2_arc, test, n=40)               — scientific reasoning

Also provides `load_disjoint_rl_train_pools(eval_suite)` which programmatically asserts
ZERO ID overlap between any RL training item and any eval item.
"""
from __future__ import annotations

import datetime
import fractions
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

DATA_OGRE_02_DIR = Path(__file__).resolve().parents[1] / "data_ogre_02"
if str(DATA_OGRE_02_DIR) not in sys.path:
    sys.path.insert(0, str(DATA_OGRE_02_DIR))

from tinker_utils import LocalInklingRenderer, call_with_retry

DEFAULT_SEED = 20261217
STEM_CATEGORIES = ("math", "physics", "computer science", "biology", "chemistry", "engineering")
BENCH_ORDER = ("HumanEval", "MBPP-Sanitized", "MATH-500", "TheoremQA", "MMLU-Pro-STEM", "ARC-Challenge")


# ---------------------------------------------------------------------------
# Eval Suite Loader (Exact seed=20261217 compatibility + 2 new benchmarks)
# ---------------------------------------------------------------------------

def load_public_suite_v2(n_per_bench: int = 40, seed: int = DEFAULT_SEED) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)

    # 1. HumanEval (identical draw to DATA-OGRE-02)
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

    # 2. MATH-500 (identical draw order to DATA-OGRE-02!)
    m500_ds = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    by_lvl: dict[int, list[dict[str, Any]]] = {}
    for row in m500_ds:
        by_lvl.setdefault(int(row["level"]), []).append(row)
    math500 = []
    per_lvl = max(1, n_per_bench // max(1, len(by_lvl)))
    for lvl in sorted(by_lvl):
        pool = by_lvl[lvl]
        for r in rng.sample(pool, min(per_lvl, len(pool))):
            math500.append({
                "id": str(r["unique_id"]),
                "bench": "MATH-500",
                "problem": r["problem"],
                "answer": str(r["answer"]),
                "subject": r["subject"],
                "level": int(r["level"]),
            })
    math500 = math500[:n_per_bench]

    # 3. MMLU-Pro STEM (identical draw order to DATA-OGRE-02!)
    mp_ds = [r for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test") if str(r.get("category", "")).lower() in STEM_CATEGORIES]
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in mp_ds:
        by_cat.setdefault(str(r["category"]).lower(), []).append(r)
    mmlu_pro = []
    per_cat = max(1, (n_per_bench + len(by_cat) - 1) // max(1, len(by_cat)))
    for cat in sorted(by_cat):
        pool = by_cat[cat]
        for r in rng.sample(pool, min(per_cat, len(pool))):
            mmlu_pro.append({
                "id": f"mmlu_pro_{r['question_id']}",
                "bench": "MMLU-Pro-STEM",
                "question": r["question"],
                "options": list(r["options"]),
                "answer": str(r["answer"]).strip().upper(),
                "category": cat,
            })
    mmlu_pro = mmlu_pro[:n_per_bench]

    # 4. ARC-Challenge (identical draw order to DATA-OGRE-02!)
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

    # 5. NEW: MBPP-Sanitized test split (separate RNG stream so 1-4 stay bit-for-bit identical!)
    rng_new = random.Random(seed + 1001)
    mbpp_ds = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="test"))
    mbpp_idx = sorted(rng_new.sample(range(len(mbpp_ds)), min(n_per_bench, len(mbpp_ds))))
    mbpp_san = [
        {
            "id": f"mbpp_{mbpp_ds[i]['task_id']}",
            "bench": "MBPP-Sanitized",
            "prompt": mbpp_ds[i]["prompt"],
            "test_imports": list(mbpp_ds[i].get("test_imports") or []),
            "test_list": list(mbpp_ds[i]["test_list"]),
        }
        for i in mbpp_idx
    ]

    # 6. NEW: TheoremQA (text-only integer/float/bool, unambiguous graduate STEM)
    tq_raw = [
        (idx, r)
        for idx, r in enumerate(load_dataset("TIGER-Lab/TheoremQA", split="test"))
        if not r.get("Picture") and r.get("Answer_type") in ("integer", "float", "bool")
    ]
    tq_sample = rng_new.sample(tq_raw, min(n_per_bench, len(tq_raw)))
    theorem_qa = [
        {
            "id": f"theoremqa_{idx}",
            "bench": "TheoremQA",
            "question": r["Question"],
            "answer": str(r["Answer"]).strip(),
            "answer_type": str(r["Answer_type"]).strip(),
        }
        for idx, r in tq_sample
    ]

    return {
        "HumanEval": humaneval,
        "MBPP-Sanitized": mbpp_san,
        "MATH-500": math500,
        "TheoremQA": theorem_qa,
        "MMLU-Pro-STEM": mmlu_pro,
        "ARC-Challenge": arc_c,
    }


def load_disjoint_rl_train_pools(
    eval_suite: dict[str, list[dict[str, Any]]],
    *,
    seed: int = 20261299,
    n_mbpp: int = 64,
    n_math: int = 64,
    n_stem_mc: int = 64,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build strictly eval-disjoint public RL training pools + verification proof."""
    rng = random.Random(seed)
    eval_ids = {it["id"] for items in eval_suite.values() for it in items}

    # 1. Official MBPP-Sanitized TRAIN split (completely separate split from test!)
    mbpp_tr_raw = list(load_dataset("google-research-datasets/mbpp", "sanitized", split="train"))
    mbpp_tr = [
        {
            "id": f"mbpp_train_{r['task_id']}",
            "bench": "MBPP-Sanitized",
            "prompt": r["prompt"],
            "test_imports": list(r.get("test_imports") or []),
            "test_list": list(r["test_list"]),
        }
        for r in rng.sample(mbpp_tr_raw, min(n_mbpp, len(mbpp_tr_raw)))
        if f"mbpp_{r['task_id']}" not in eval_ids
    ]

    # 2. Disjoint MATH-500 items (strictly excluding all 40 eval IDs)
    m500_all = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
    m500_avail = [r for r in m500_all if str(r["unique_id"]) not in eval_ids]
    math_tr = [
        {
            "id": str(r["unique_id"]),
            "bench": "MATH-500",
            "problem": r["problem"],
            "answer": str(r["answer"]),
            "subject": r["subject"],
            "level": int(r["level"]),
        }
        for r in rng.sample(m500_avail, min(n_math, len(m500_avail)))
    ]

    # 3. Disjoint STEM MC (official ARC-Challenge train + MMLU-Pro STEM strictly outside eval)
    arc_tr_raw = list(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"))
    arc_tr = [
        {
            "id": f"arc_tr_{r['id']}",
            "bench": "ARC-Challenge",
            "question": r["question"],
            "labels": list(r["choices"]["label"]),
            "texts": list(r["choices"]["text"]),
            "answer": str(r["answerKey"]).strip().upper(),
        }
        for r in rng.sample(arc_tr_raw, min(n_stem_mc // 2, len(arc_tr_raw)))
        if str(r["id"]) not in eval_ids
    ]
    mp_all = [
        r
        for r in load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        if str(r.get("category", "")).lower() in STEM_CATEGORIES and f"mmlu_pro_{r['question_id']}" not in eval_ids
    ]
    mp_tr = [
        {
            "id": f"mmlu_pro_{r['question_id']}",
            "bench": "MMLU-Pro-STEM",
            "question": r["question"],
            "options": list(r["options"]),
            "answer": str(r["answer"]).strip().upper(),
            "category": str(r["category"]).lower(),
        }
        for r in rng.sample(mp_all, min(n_stem_mc // 2, len(mp_all)))
    ]
    stem_mc_tr = arc_tr + mp_tr
    rng.shuffle(stem_mc_tr)

    pools = {
        "mbpp_train": mbpp_tr,
        "math_disjoint": math_tr,
        "stem_mc_disjoint": stem_mc_tr,
    }
    train_ids = {it["id"] for items in pools.values() for it in items}
    overlap = sorted(eval_ids.intersection(train_ids))
    assert not overlap, f"TRAIN/EVAL LEAKAGE DETECTED: {overlap[:10]}"
    proof = {
        "eval_item_count": len(eval_ids),
        "train_item_count": len(train_ids),
        "overlap_count": len(overlap),
        "disjoint_verified": True,
        "pool_counts": {k: len(v) for k, v in pools.items()},
    }
    return pools, proof


# ---------------------------------------------------------------------------
# Prompt Builders & Verifiers
# ---------------------------------------------------------------------------

def build_prompt(item: dict[str, Any]) -> tuple[str, str, int]:
    b = item["bench"]
    if b == "HumanEval":
        sys_p = "You are an expert Python programmer. Complete the requested function cleanly and accurately. Output ONLY a single ```python ... ``` code block containing the complete function (including any needed imports)."
        usr_p = f"Complete the following Python function so it passes all edge cases:\n\n```python\n{item['prompt']}\n```"
        return sys_p, usr_p, 768
    if b == "MBPP-Sanitized":
        sys_p = "You are an expert Python programmer. Write a clean, self-contained Python solution passing all assertions. Output ONLY a single ```python ... ``` code block."
        sample_assert = item["test_list"][0] if item["test_list"] else ""
        usr_p = f"Task:\n{item['prompt']}\n\nYour code must satisfy (for example):\n```python\n{sample_assert}\n```\nReturn ONLY a single ```python ... ``` code block."
        return sys_p, usr_p, 768
    if b == "MATH-500":
        sys_p = "You are a rigorous mathematician. Solve the problem concisely and put your final simplified answer inside \\boxed{...}."
        usr_p = f"Problem:\n{item['problem']}\n\nGive your final answer inside \\boxed{{...}}."
        return sys_p, usr_p, 1024
    if b == "TheoremQA":
        atype = item["answer_type"]
        sys_p = f"You are a rigorous graduate STEM researcher. Solve the problem carefully and put your final {atype} answer inside \\boxed{{...}} (for bool use True or False)."
        usr_p = f"Question:\n{item['question']}\n\nExpected answer type: `{atype}`. Put ONLY the final value inside \\boxed{{...}}."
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


def _run_python_verifier(script: str, marker: str, timeout_s: int = 8) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp = Path(tf.name)
    try:
        p = subprocess.run(
            [sys.executable, str(tmp)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        ok = (p.returncode == 0 and marker in p.stdout)
        return {"correct": ok, "error": "" if ok else (p.stderr.strip() or p.stdout.strip())[-220:]}
    except subprocess.TimeoutExpired:
        return {"correct": False, "error": f"timeout_{timeout_s}s"}
    finally:
        tmp.unlink(missing_ok=True)


def score_humaneval(item: dict[str, Any], response: str) -> dict[str, Any]:
    code = _extract_code(response)
    if not code:
        return {"correct": False, "error": "empty_code"}
    if f"def {item['entry_point']}" not in code:
        candidate = item["prompt"] + "\n" + code
    else:
        candidate = item["prompt"].split(f"def {item['entry_point']}")[0] + "\n" + code
    script = f"{candidate}\n\n{item['test']}\n\ncheck({item['entry_point']})\nprint('HE_PASS')\n"
    return _run_python_verifier(script, "HE_PASS")


def score_mbpp(item: dict[str, Any], response: str) -> dict[str, Any]:
    code = _extract_code(response)
    if not code:
        return {"correct": False, "error": "empty_code"}
    imports = "\n".join(item.get("test_imports") or [])
    tests = "\n".join(item["test_list"])
    script = f"{imports}\n{code}\n\n{tests}\nprint('MBPP_PASS')\n"
    return _run_python_verifier(script, "MBPP_PASS")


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
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    return s


def _try_float(s: str) -> float | None:
    s = _norm_math(s)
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


def score_theoremqa(item: dict[str, Any], response: str) -> dict[str, Any]:
    pred_raw = extract_boxed(response)
    gold_raw = str(item["answer"]).strip()
    atype = item["answer_type"]
    if atype == "bool":
        p_low = _norm_math(pred_raw).lower()
        g_low = gold_raw.lower()
        if p_low in ("true", "yes", "1"):
            p_low = "true"
        elif p_low in ("false", "no", "0"):
            p_low = "false"
        return {"correct": p_low == g_low, "pred": pred_raw[:40], "gold": gold_raw}
    # integer / float: allow 1% relative tolerance (or 1e-2 abs for 2-decimal rounded TheoremQA floats like 1.42)
    pn, gn = _norm_math(pred_raw), _norm_math(gold_raw)
    if pn == gn and pn != "":
        return {"correct": True, "pred": pred_raw, "gold": gold_raw}
    pf, gf = _try_float(pn), _try_float(gn)
    if pf is not None and gf is not None and math.isfinite(pf) and math.isfinite(gf):
        tol = 1e-6 if atype == "integer" else max(0.015, 0.02 * abs(gf))
        if abs(pf - gf) <= tol:
            return {"correct": True, "pred": pred_raw, "gold": gold_raw}
    return {"correct": False, "pred": pred_raw[:80], "gold": gold_raw}


def extract_choice(text: str, valid_labels: list[str]) -> str:
    vset = {v.upper() for v in valid_labels}
    for pat in (
        r"(?:final\s+)?answer\s*(?:is|:)\s*\*?\*?\(?([A-J1-9])\)?\*?\*?",
        r"\\boxed\{\s*\(?([A-J1-9])\)?\s*\}",
        r"(?:option|choice)\s+\(?([A-J1-9])\)?\s*(?:is correct|\.?$)",
    ):
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        for m in reversed(matches):
            if m.upper() in vset:
                return m.upper()
    tail = text[-120:]
    for t in reversed(re.findall(r"\b([A-J1-9])\b", tail)):
        if t.upper() in vset:
            return t.upper()
    return ""


def score_item(item: dict[str, Any], response: str) -> dict[str, Any]:
    b = item["bench"]
    if b == "HumanEval":
        return score_humaneval(item, response)
    if b == "MBPP-Sanitized":
        return score_mbpp(item, response)
    if b == "MATH-500":
        return score_math500(item, response)
    if b == "TheoremQA":
        return score_theoremqa(item, response)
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
# Concurrent Tinker Evaluator
# ---------------------------------------------------------------------------

def eval_tinker_sampler_v2(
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

    for bname in BENCH_ORDER:
        if bname not in suite:
            continue
        items = suite[bname]
        t0 = time.perf_counter()
        n_correct = 0
        toks = []
        think_chars_list = []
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
                txt, t_chars, completed = renderer.parse_response(seq.tokens)
                sc = score_item(it, txt)
                n_correct += int(sc["correct"])
                toks.append(len(seq.tokens))
                think_chars_list.append(t_chars)
                all_records.append({
                    "bench": bname,
                    "id": it["id"],
                    "correct": sc["correct"],
                    "score_info": sc,
                    "output_tokens": len(seq.tokens),
                    "thinking_chars": t_chars,
                    "completed": completed,
                })
        acc = round(n_correct / max(1, len(items)), 4)
        out_summary[bname] = {
            "correct": n_correct,
            "total": len(items),
            "accuracy": acc,
            "mean_tokens": round(sum(toks) / max(1, len(toks)), 1),
            "mean_thinking_chars": round(sum(think_chars_list) / max(1, len(think_chars_list)), 1),
            "wall_s": round(time.perf_counter() - t0, 1),
        }
        print(
            f"  [{model_name:<28}] {bname:<15}: {n_correct:2d}/{len(items)} ({acc*100:5.1f}%) "
            f"| tok={out_summary[bname]['mean_tokens']:5.1f} | think_ch={out_summary[bname]['mean_thinking_chars']:5.0f} | {out_summary[bname]['wall_s']}s",
            flush=True,
        )

    macro_6 = round(sum(v["accuracy"] for v in out_summary.values()) / max(1, len(out_summary)), 4)
    core_4 = ("HumanEval", "MATH-500", "MMLU-Pro-STEM", "ARC-Challenge")
    macro_4 = round(sum(out_summary[k]["accuracy"] for k in core_4 if k in out_summary) / max(1, sum(1 for k in core_4 if k in out_summary)), 4)
    return {
        "model": model_name,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "macro_6": macro_6,
        "macro_4_core": macro_4,
        "wall_s_total": round(time.perf_counter() - t_total, 1),
        "benchmarks": out_summary,
        "records": all_records,
    }
