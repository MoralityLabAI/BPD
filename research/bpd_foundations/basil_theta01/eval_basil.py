"""Exact-verifier evaluation harness for BASIL-THETA-01 (val, fresh test, gauntlet_dev, and collateral guardrails).

Evaluates any Basil-1B weight state (frozen base, Theta-200M decoded latents, direct-weight AdamW,
or wrong-LAPE/random-latent shams) via live BF16 `PyTorchBlockEngine` (`gated_of`, `R=4`) and
exact domain verifiers from `DataGoblin/src/datagoblin/research/basil_gauntlet.py` (including live
Lean 4.34.1 compiler + `#print axioms` audit).
"""
from __future__ import annotations

import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .basil_theta_bridge import (
    SafeThermalGuard,
    ensure_unified_paths,
)

ensure_unified_paths()

from datagoblin.research.basil_gauntlet import (  # noqa: E402
    DEFAULT_LEAN_EXE,
    GauntletTask,
    verify_task_output,
)
from mechinterp.basil_loopscope.runtime import (  # noqa: E402
    PyTorchBlockEngine,
    run_mode_generation,
)


def max_new_tokens_for(eval_name: str, think: bool) -> int:
    if not think:
        return 96
    if eval_name in ("arithmetic_gsm8k", "math500", "code_mbpp_humaneval"):
        return 384
    if eval_name in ("lean_proof_step", "storyworld_hidden_state", "boolean_world_repair"):
        return 192
    return 256


def _query_enforced_power_limit_w() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=enforced.power.limit", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return 45.0


@torch.no_grad()
def evaluate_task_list(
    inf,
    tasks: list[GauntletTask],
    *,
    eval_name: str,
    think: bool,
    mode: str = "gated_of",
    seed: int = 20261212,
    guard: SafeThermalGuard | None = None,
    pace_s: float = 0.4,
    max_new_tokens: int | None = None,
) -> dict[str, Any]:
    """Run live block-diffusion decoding & exact verification on a list of tasks."""
    inf.model.eval()
    eng = PyTorchBlockEngine(inf, max_seq=1024, dynamic_cache=True, dtype=torch.bfloat16)

    # Automatic duty-cycle protection when laptop firmware unlocks >55W boost mode (e.g., 75W AC boost)
    enforced_w = _query_enforced_power_limit_w()
    if enforced_w > 55.0:
        if guard is not None:
            guard.soft_temp_c = min(guard.soft_temp_c, 75.0)
            guard.cool_target_c = min(guard.cool_target_c, 72.0)
        orig_fb = eng.forward_block
        fb_calls = [0]

        def _paced_forward_block(*f_args, **f_kwargs):
            res_fb = orig_fb(*f_args, **f_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            time.sleep(0.38)
            fb_calls[0] += 1
            if guard is not None and (fb_calls[0] % 2 == 0):
                guard.check(f"mid_{eval_name}_{fb_calls[0]}")
            return res_fb

        eng.forward_block = _paced_forward_block  # type: ignore[method-assign]

    max_toks = max_new_tokens if max_new_tokens is not None else max_new_tokens_for(eval_name, think)

    rows: list[dict[str, Any]] = []
    n_pass = 0
    status_counts: dict[str, int] = {}
    t0_all = time.perf_counter()

    for idx, task in enumerate(tasks):
        text, tok_ids, prof = run_mode_generation(
            eng,
            task.prompt,
            mode=mode,
            max_new_tokens=max_toks,
            think=think,
            seed=seed + idx * 17,
            load_time_s=0.0,
            checkpoint="basil-1b-eval",
            revision="runtime",
        )
        truncated = len(tok_ids) >= max_toks
        ver = verify_task_output(task, text, truncated=truncated, lean_exe=DEFAULT_LEAN_EXE)
        if ver.verified_pass:
            n_pass += 1
        status_counts[ver.status] = status_counts.get(ver.status, 0) + 1
        rows.append(
            {
                "task_id": task.task_id,
                "domain": task.domain,
                "split": task.split,
                "difficulty_tag": task.difficulty_tag,
                "verified_pass": bool(ver.verified_pass),
                "status": ver.status,
                "extracted": ver.extracted,
                "expected": ver.expected,
                "detail": ver.detail[:160],
                "generated_tokens": int(prof.generated_tokens),
                "forward_passes": int(prof.forward_passes),
                "elapsed_s": round(float(prof.elapsed_s), 3),
                "repeated_text": bool(ver.flags.get("repeated_text", False)),
            }
        )
        if pace_s > 0:
            time.sleep(pace_s)
        if guard is not None:
            guard.check(f"eval_{eval_name}_{idx}")

    elapsed = time.perf_counter() - t0_all
    n = len(tasks)
    return {
        "eval_name": eval_name,
        "think": bool(think),
        "mode": mode,
        "max_new_tokens": int(max_toks),
        "n_tasks": n,
        "n_pass": n_pass,
        "accuracy": round(n_pass / max(1, n), 6),
        "accuracy_pct": round(100.0 * n_pass / max(1, n), 2),
        "status_counts": status_counts,
        "mean_generated_tokens": round(float(np.mean([r["generated_tokens"] for r in rows])), 2) if rows else 0.0,
        "mean_forward_passes": round(float(np.mean([r["forward_passes"] for r in rows])), 2) if rows else 0.0,
        "elapsed_s": round(elapsed, 2),
        "pass_bits": [1 if r["verified_pass"] else 0 for r in rows],
        "rows": rows,
    }


def paired_eval_stats(bits_a: list[int], bits_b: list[int], *, n_boot: int = 4000, seed: int = 2026) -> dict[str, Any]:
    """Compute paired accuracy gain, exact McNemar / two-sided sign test p-value, and bootstrap 95% CI."""
    assert len(bits_a) == len(bits_b) and len(bits_a) > 0
    a = np.asarray(bits_a, dtype=np.float64)
    b = np.asarray(bits_b, dtype=np.float64)
    diff = a - b
    n = len(diff)
    rescued = int(np.sum((a == 1) & (b == 0)))
    regressed = int(np.sum((a == 0) & (b == 1)))
    both_pass = int(np.sum((a == 1) & (b == 1)))
    both_fail = int(np.sum((a == 0) & (b == 0)))
    discordant = rescued + regressed

    # Exact two-sided McNemar binomial p-value
    if discordant == 0:
        p_val = 1.0
    else:
        k = min(rescued, regressed)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5 ** discordant)
        p_val = min(1.0, 2.0 * tail)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return {
        "n": n,
        "acc_a_pct": round(100.0 * float(a.mean()), 2),
        "acc_b_pct": round(100.0 * float(b.mean()), 2),
        "delta_pp": round(100.0 * float(diff.mean()), 2),
        "bootstrap_95ci_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "rescued": rescued,
        "regressed": regressed,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "exact_mcnemar_p_two_sided": round(float(p_val), 6),
    }
