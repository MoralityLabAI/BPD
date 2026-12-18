"""Deterministic stratified 256-task benchmark builder & isolated graders for Basil-1B audit.

Fetches canonical test splits via HuggingFace datasets-server (64 tasks each on GSM8K, MATH-500,
HumanEval, and MBPP sanitized = 256 tasks total), strictly avoiding `BASIL-GAUNTLET-01` reserved
indices [0..39] where possible so `confirmatory_reserved` remains untouched.

Freezes exact definitions BEFORE any readout (per PREFLIGHT.md):
  - exact_accuracy       : exact arithmetic equivalence (GSM8K, MATH-500) or isolated subprocess
                           pass@1 with 6s timeout (HumanEval, MBPP).
  - unfinished_answer    : hit max_new_tokens without EOS/im_end OR missing final answer container
                           (\\boxed{} for math; Python code/def block for code).
  - ngram_repetition_4   : 1 - (|unique word 4-grams| / |total word 4-grams|) for >=4 4-grams,
                           plus binary `degenerate_loop` flag (`detect_repetition`).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

BUNDLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = BUNDLE_DIR.parents[1]
SCRATCH = Path(os.environ.get("BASIL1B_WORKSPACE_PARENT", str(REPO_ROOT.parent)))
RUNS_DIR = Path(os.environ.get("BASIL1B_RUNS_DIR", str(SCRATCH / "basil1b-matched-runs")))
RECEIPTS_DIR = BUNDLE_DIR / "receipts"


def ensure_paths() -> None:
    ordered = [
        str(SCRATCH / "LoopedTransformers"),
        str(SCRATCH / "DataGoblin" / "src"),
        str(REPO_ROOT),
    ]
    extra_rt = os.environ.get("BASIL_RUNTIME_DIR", "").strip()
    if extra_rt:
        ordered.append(extra_rt)
    for p in reversed(ordered):
        if Path(p).exists():
            if p in sys.path:
                sys.path.remove(p)
            sys.path.insert(0, p)


ensure_paths()

from datagoblin.research.basil_gauntlet import (  # noqa: E402
    GauntletTask,
    _extract_boxed,
    _extract_code_block,
    _strip_think,
    detect_repetition,
    verify_task_output,
)


def _fetch_hf_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict[str, Any]]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length={length}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "bpd-basil1b-audit/0.1 (python)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    return [r["row"] for r in data.get("rows", [])]


def _fetch_indices(dataset: str, config: str, split: str, indices: list[int]) -> list[tuple[int, dict[str, Any]]]:
    """Fetch arbitrary sorted row indices efficiently in <=100-row chunks from HF datasets-server."""
    if not indices:
        return []
    lo, hi = min(indices), max(indices)
    needed = set(indices)
    out: dict[int, dict[str, Any]] = {}
    cur = lo
    while cur <= hi:
        chunk_len = min(100, hi - cur + 1)
        # Skip chunks that contain no needed index
        if any((cur + j) in needed for j in range(chunk_len)):
            rows = _fetch_hf_rows(dataset, config, split, cur, chunk_len)
            for j, row in enumerate(rows):
                if (cur + j) in needed:
                    out[cur + j] = row
            time.sleep(0.15)
        cur += chunk_len
    missing = [idx for idx in indices if idx not in out]
    if missing:
        raise RuntimeError(f"Missing fetched indices for {dataset}/{config}/{split}: {missing[:10]}")
    return [(idx, out[idx]) for idx in indices]


def compute_ngram_repetition(text: str, n: int = 4) -> dict[str, Any]:
    """Frozen n-gram repetition metrics (4-gram duplicate fraction + degenerate loop detector)."""
    words = re.findall(r"\S+", text)
    if len(words) < n:
        return {"ngram_4_rep_rate": 0.0, "total_4grams": 0, "unique_4grams": 0, "degenerate_loop": False}
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    total = len(grams)
    uniq = len(set(grams))
    return {
        "ngram_4_rep_rate": round(1.0 - (uniq / float(total)), 6),
        "total_4grams": total,
        "unique_4grams": uniq,
        "degenerate_loop": bool(detect_repetition(text)),
    }


def is_unfinished_answer(domain: str, text: str, *, truncated: bool) -> bool:
    """Frozen unfinished-answer predicate: truncated OR missing required final answer container."""
    if truncated:
        return True
    ans = _strip_think(text)
    if not ans:
        return True
    if domain in ("arithmetic_gsm8k", "math500"):
        return _extract_boxed(ans) is None
    if domain == "code_mbpp_humaneval":
        code = _extract_code_block(text, "python")
        if not code:
            return True
        return ("def " not in code) and ("return " not in code)
    return False


def grade_benchmark_output(task_dict: dict[str, Any], text: str, *, truncated: bool) -> dict[str, Any]:
    """Run exact isolated grader + frozen unfinished-answer & n-gram repetition metrics."""
    payload = dict(task_dict["verifier_payload"])
    if task_dict["domain"] == "arithmetic_gsm8k" and "gold_number" not in payload and "gold_answer" in payload:
        payload["gold_number"] = payload["gold_answer"]
    task = GauntletTask(
        task_id=task_dict["task_id"],
        domain=task_dict["domain"],
        split=task_dict["split"],
        root_index=int(task_dict["root_index"]),
        prompt=task_dict["prompt"],
        verifier_payload=payload,
        provenance=task_dict["provenance"],
        difficulty_tag=task_dict.get("difficulty_tag", ""),
    )
    ver = verify_task_output(task, text, truncated=truncated)
    rep = compute_ngram_repetition(text, n=4)
    unfin = is_unfinished_answer(task.domain, text, truncated=truncated)
    return {
        "verified_pass": bool(ver.verified_pass),
        "status": ver.status,
        "extracted": ver.extracted,
        "expected": ver.expected,
        "detail": (ver.detail or "")[:160],
        "truncated": bool(truncated),
        "unfinished_answer": bool(unfin),
        "ngram_4_rep_rate": rep["ngram_4_rep_rate"],
        "degenerate_loop": rep["degenerate_loop"],
    }


def build_stratified_256_suite(force_refresh: bool = False) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Build or load the frozen deterministic 64/benchmark (256-task) Part 1 benchmark suite."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = RUNS_DIR / "benchmarks_256_suite.json"
    manifest_path = RECEIPTS_DIR / "benchmark_manifest_256.json"

    if cache_path.exists() and manifest_path.exists() and not force_refresh:
        suite = json.loads(cache_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return suite, manifest

    # Deterministic stratified index sets across canonical test splits, strictly >= 40 to avoid
    # BASIL-GAUNTLET-01 reserved indices [0..39] on GSM8K, MATH-500, and MBPP, and >= 36 on HumanEval
    # (note: BASIL-GAUNTLET-01 HumanEval uses [0..15] dev & [16..31] conf, so >= 36 is 100% disjoint!).
    idx_gsm8k = [44 + i * 20 for i in range(64)]     # 44..1304 within [0..1318]
    idx_math500 = [44 + i * 7 for i in range(64)]    # 44..485 within [0..499]
    idx_humaneval = [36 + i * 2 for i in range(64)]  # 36..162 within [0..163]
    idx_mbpp = [44 + i * 3 for i in range(64)]       # 44..233 within [0..256] (sanitized/test)

    print("Fetching stratified 64-task slices from HF datasets-server...", flush=True)
    raw_gsm = _fetch_indices("openai/gsm8k", "main", "test", idx_gsm8k)
    raw_math = _fetch_indices("HuggingFaceH4/MATH-500", "default", "test", idx_math500)
    raw_he = _fetch_indices("openai/openai_humaneval", "openai_humaneval", "test", idx_humaneval)
    raw_mbpp = _fetch_indices("google-research-datasets/mbpp", "sanitized", "test", idx_mbpp)

    suite: dict[str, list[dict[str, Any]]] = {"gsm8k": [], "math500": [], "humaneval": [], "mbpp": []}

    for local_i, (row_i, row) in enumerate(raw_gsm):
        gold_raw = str(row["answer"]).split("####")[-1].strip()
        prompt = (
            f"{row['question'].strip()}\n"
            "Show your work concisely and put the final numerical answer inside \\boxed{}."
        )
        suite["gsm8k"].append(
            {
                "task_id": f"gsm8k_test_{row_i:04d}",
                "benchmark": "gsm8k",
                "domain": "arithmetic_gsm8k",
                "split": "audit_strat64",
                "root_index": row_i,
                "local_index": local_i,
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "verifier_payload": {"gold_answer": gold_raw},
                "provenance": {"dataset": "openai/gsm8k", "config": "main", "split": "test", "row_index": row_i},
                "difficulty_tag": "gsm8k_test",
            }
        )

    for local_i, (row_i, row) in enumerate(raw_math):
        prompt = f"{row['problem'].strip()}\nGive your final simplified answer inside \\boxed{{}}."
        suite["math500"].append(
            {
                "task_id": f"math500_test_{row_i:04d}",
                "benchmark": "math500",
                "domain": "math500",
                "split": "audit_strat64",
                "root_index": row_i,
                "local_index": local_i,
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "verifier_payload": {"gold_answer": str(row["answer"]).strip()},
                "provenance": {
                    "dataset": "HuggingFaceH4/MATH-500",
                    "config": "default",
                    "split": "test",
                    "row_index": row_i,
                    "subject": row.get("subject", ""),
                    "level": row.get("level", 0),
                },
                "difficulty_tag": f"L{row.get('level', 0)}_{row.get('subject', '')}",
            }
        )

    for local_i, (row_i, row) in enumerate(raw_he):
        prompt = (
            "Complete the following Python function. Return ONLY valid Python code inside a ```python ... ``` block.\n"
            f"```python\n{row['prompt'].rstrip()}\n```"
        )
        suite["humaneval"].append(
            {
                "task_id": f"humaneval_test_{row_i:04d}",
                "benchmark": "humaneval",
                "domain": "code_mbpp_humaneval",
                "split": "audit_strat64",
                "root_index": row_i,
                "local_index": local_i,
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "verifier_payload": {
                    "kind": "humaneval",
                    "prompt_prefix": row["prompt"],
                    "test_code": row["test"],
                    "entry_point": row["entry_point"],
                },
                "provenance": {
                    "dataset": "openai/openai_humaneval",
                    "config": "openai_humaneval",
                    "split": "test",
                    "row_index": row_i,
                    "he_task_id": row["task_id"],
                },
                "difficulty_tag": "humaneval",
            }
        )

    for local_i, (row_i, row) in enumerate(raw_mbpp):
        tests = row.get("test_list", [])
        test_imports = row.get("test_imports", [])
        sig_match = re.search(r"def\s+[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\)\s*:", row.get("code", ""))
        sig_hint = f"\nUse signature `{sig_match.group(0)}`." if sig_match else ""
        prompt = (
            f"Write a Python function for the following specification:{sig_hint}\n"
            f"{row['prompt'].strip()}\n"
            f"Example assertion: `{tests[0]}`\n"
            "Return ONLY valid Python code inside a ```python ... ``` block."
        )
        suite["mbpp"].append(
            {
                "task_id": f"mbpp_test_{row_i:04d}",
                "benchmark": "mbpp",
                "domain": "code_mbpp_humaneval",
                "split": "audit_strat64",
                "root_index": row_i,
                "local_index": local_i,
                "prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "verifier_payload": {
                    "kind": "mbpp",
                    "test_imports": test_imports,
                    "test_list": tests,
                },
                "provenance": {
                    "dataset": "google-research-datasets/mbpp",
                    "config": "sanitized",
                    "split": "test",
                    "row_index": row_i,
                    "mbpp_task_id": row["task_id"],
                },
                "difficulty_tag": "mbpp_sanitized",
            }
        )

    # Audit zero prompt collision with BASIL-GAUNTLET-01 confirmatory_reserved!
    from datagoblin.research.basil_gauntlet import build_gauntlet_suite

    g_suite = build_gauntlet_suite(SCRATCH / "BASIL-GAUNTLET-01" / "data", n_dev_per_domain=16, n_conf_per_domain=16)
    conf_hashes = {hashlib.sha256(t.prompt.encode("utf-8")).hexdigest() for t in g_suite if t.split == "confirmatory_reserved"}
    all_audit_hashes = {item["prompt_sha256"] for rows in suite.values() for item in rows}
    collisions = len(all_audit_hashes & conf_hashes)
    assert collisions == 0, f"Collision with BASIL-GAUNTLET-01 confirmatory_reserved: {collisions}"

    cache_bytes = (json.dumps(suite, indent=2) + "\n").encode("utf-8")
    cache_path.write_bytes(cache_bytes)
    suite_sha = hashlib.sha256(cache_bytes).hexdigest()

    manifest = {
        "schema": "BASIL1B-BPD-MC/benchmark-manifest-256/v1",
        "total_tasks": sum(len(v) for v in suite.values()),
        "suite_sha256": suite_sha,
        "confirmatory_reserved_collisions": collisions,
        "confirmatory_reserved_touched": False,
        "benchmarks": {
            k: {
                "n_tasks": len(v),
                "dataset": v[0]["provenance"]["dataset"],
                "config": v[0]["provenance"]["config"],
                "split": v[0]["provenance"]["split"],
                "row_index_min": min(x["root_index"] for x in v),
                "row_index_max": max(x["root_index"] for x in v),
                "task_ids_sha256": hashlib.sha256(",".join(x["task_id"] for x in v).encode()).hexdigest(),
            }
            for k, v in suite.items()
        },
        "frozen_metric_definitions": {
            "exact_accuracy": "Isolated exact arithmetic equivalence (GSM8K, MATH-500) and isolated subprocess pass@1 with 6s timeout (HumanEval, MBPP).",
            "unfinished_answer_rate": "Hit max_new_tokens without im_end/EOS OR missing final answer container (\\boxed{} for math, Python def/return code block for code).",
            "ngram_4_rep_rate": "1 - (unique_word_4grams / total_word_4grams) for outputs with >=4 word 4-grams (0.0 otherwise), plus binary 4x-cycle degenerate_loop detector.",
        },
        "raw_benchmark_rows_stored_outside_git": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return suite, manifest


if __name__ == "__main__":
    _, man = build_stratified_256_suite()
    print(json.dumps(man, indent=2))
