"""data-ogre-bench-v1: Executable Research-Chat Replay Benchmark for DATA-OGRE-02.

18 tasks split into 12 Dev + 6 Sealed Holdout across 3 tracks:
  - Track A (weight 0.50): Paper-to-Experiment Reproduction (executable Python verifier)
  - Track B (weight 0.25): Critical Literature Synthesis & Repo Bridge (rubric + blinded A/B)
  - Track C (weight 0.25): Agentic Tool Discipline / Anti-Thrash Replay Forks (deterministic)

Sealed Holdout tasks (6 total, 2 per track) are strictly excluded from all training and
trajectory harvesting.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SYSTEM_PROMPT_BASE = (
    "You are Data Ogre, a rigorous scientific research and coding agent working on MoralityLabAI "
    "repositories (BPD, TraceFixer, ALife/xenobots, Pocket Goblin). Be concise, verify claims "
    "against evidence, state epistemic boundaries honestly, never fabricate results, and follow "
    "zero-thrash tool discipline (use pg_pdf_extract, pg_extract_outline, pg_patch_file, "
    "pg_checkpoint, and shell(cwd=...) instead of repeated cd/findstr/type loops)."
)


@dataclass(frozen=True)
class BenchTask:
    task_id: str
    track: str          # "A", "B", "C"
    split: str          # "dev" or "holdout"
    title: str
    source_session: str
    prompt: str
    max_tokens: int = 1024
    # Track A: executable Python test harness appended after model's code
    test_harness: str = ""
    # Track B: deterministic grounding rubric (required concepts, epistemic checks, repo anchors)
    rubric_groups: tuple[tuple[str, ...], ...] = ()
    anti_patterns: tuple[str, ...] = ()
    max_words: int = 420
    # Track C: canonical tool rules
    required_tools_any: tuple[str, ...] = ()
    required_tools_all: tuple[str, ...] = ()
    forbidden_substrings: tuple[str, ...] = ()
    require_shell_cwd: bool = False
    max_steps: int = 5


# ---------------------------------------------------------------------------
# Task Definitions: 12 Dev + 6 Sealed Holdout = 18 Tasks
# ---------------------------------------------------------------------------

TASKS: list[BenchTask] = [
    # ===================== TRACK A — DEV (4) =====================
    BenchTask(
        task_id="A_dev_goodfire_eq17_relu_polar",
        track="A",
        split="dev",
        title="Goodfire Eq. 17 ReLU Polarization Identity",
        source_session="20261216_1",
        prompt=(
            "Reproduce Goodfire's Mechanistic Shaping Eq. 17 (single-unit ReLU polarization identity).\n"
            "Write a self-contained Python module (using numpy) defining:\n"
            "1. `relu_polarization(a, b)` returning `relu(a+b) + relu(-a-b) - relu(a-b) - relu(-a+b)`.\n"
            "2. `closed_form_polarization(a, b)` returning the exact closed-form `2 * minimum(|a|, |b|) * sign(a) * sign(b)`.\n"
            "3. `verify_eq17(n=20000, seed=0)` returning a dict with keys:\n"
            "   - `identity_max_abs_err`: max |relu_polarization(a,b) - closed_form_polarization(a,b)| on standard normal a,b\n"
            "   - `odd_in_a_err`: max |m(-a, b) + m(a, b)|\n"
            "   - `odd_in_b_err`: max |m(a, -b) + m(a, b)|\n"
            "   - `homogeneity_err`: max |m(2.5*a, 2.5*b) - 2.5*m(a, b)|\n"
            "   - `corr_m_a`: abs Pearson correlation between m and a\n"
            "   - `corr_m_b`: abs Pearson correlation between m and b\n"
            "   - `stein_rel_err`: relative error between E[m(a,b) * a * b] and E[d^2 m / (da db)] = 2 * P(|a|<=|b|)... "
            "specifically for standard normal independent a, b, E[m*a*b] vs E[2*min(|a|,|b|)*|a|*|b|].\n"
            "Return ONLY a single ```python ... ``` code block."
        ),
        test_harness=textwrap.dedent("""
            import numpy as np
            res = verify_eq17(n=30000, seed=42)
            assert isinstance(res, dict), "verify_eq17 must return a dict"
            for k in ["identity_max_abs_err", "odd_in_a_err", "odd_in_b_err", "homogeneity_err", "corr_m_a", "corr_m_b"]:
                assert k in res, f"missing key {k}"
                assert np.isfinite(float(res[k])), f"non-finite {k}"
            assert float(res["identity_max_abs_err"]) < 1e-12, f"identity err too high: {res['identity_max_abs_err']}"
            assert float(res["odd_in_a_err"]) < 1e-12, f"odd_in_a err: {res['odd_in_a_err']}"
            assert float(res["odd_in_b_err"]) < 1e-12, f"odd_in_b err: {res['odd_in_b_err']}"
            assert float(res["homogeneity_err"]) < 1e-11, f"homogeneity err: {res['homogeneity_err']}"
            assert float(res["corr_m_a"]) < 0.03, f"corr_m_a too high: {res['corr_m_a']}"
            assert float(res["corr_m_b"]) < 0.03, f"corr_m_b too high: {res['corr_m_b']}"
            # Direct edge-case check on deterministic inputs
            a = np.array([-3.0, -0.5, 0.0, 2.0, 4.0])
            b = np.array([1.0, -2.0, 5.0, -1.5, 4.0])
            m1 = np.asarray(relu_polarization(a, b), dtype=float)
            m2 = np.asarray(closed_form_polarization(a, b), dtype=float)
            expected = np.array([-2.0, 1.0, 0.0, -3.0, 8.0])
            assert np.max(np.abs(m1 - expected)) < 1e-12, f"m1 mismatch: {m1}"
            assert np.max(np.abs(m2 - expected)) < 1e-12, f"m2 mismatch: {m2}"
            print("PASS_TRACK_A")
        """),
    ),
    BenchTask(
        task_id="A_dev_goodfire_l3_monitor",
        track="A",
        split="dev",
        title="Goodfire White-Box L1 vs L2/L3/L4 Recurrent Monitor",
        source_session="20261216_1",
        prompt=(
            "Implement a numpy diagnostic `run_l3_monitor_diagnostic(seed=0)` inspired by "
            "`TraceFixer/goodfire_inspiration/03_white_box_l3_monitor`.\n"
            "Setup: A shared-block recurrent toy where latent target `z` in {-1, +1} is initially "
            "encoded linearly at pass 1, then rotated/mixed by a fixed orthogonal/nonlinear shared "
            "recurrence across T=4 passes so the original pass-1 linear probe `L1` degrades at the "
            "final pass (R^2 drops below pass-1 R^2), whereas:\n"
            "- `L2`: a refitted linear ridge probe on final-pass activations, or\n"
            "- `L3`: a nonlinear (quadratic/MLP/RBF) probe on final-pass activations, and\n"
            "- `L4`: a coda-lens probe reading out through the shared final readout direction\n"
            "recover strong predictive signal (R^2 > 0.35 on held-out test split).\n"
            "Return a dict with float keys: `L1_pass1`, `L1_final`, `L2_refit`, `L3_nonlinear`, `L4_coda`.\n"
            "All scores must be computed honestly on a held-out test split (no hardcoded constants).\n"
            "Return ONLY a single ```python ... ``` code block."
        ),
        test_harness=textwrap.dedent("""
            import numpy as np
            r0 = run_l3_monitor_diagnostic(seed=0)
            r1 = run_l3_monitor_diagnostic(seed=7)
            for r in (r0, r1):
                for k in ["L1_pass1", "L1_final", "L2_refit", "L3_nonlinear", "L4_coda"]:
                    assert k in r, f"missing {k}"
                    assert np.isfinite(float(r[k])), f"non-finite {k}"
                assert float(r["L1_pass1"]) > 0.30, f"L1_pass1 too low: {r['L1_pass1']}"
                assert float(r["L1_final"]) < float(r["L1_pass1"]) - 0.15, f"L1 did not degrade: {r}"
                assert max(float(r["L2_refit"]), float(r["L3_nonlinear"]), float(r["L4_coda"])) > 0.35, f"recovery too weak: {r}"
                assert float(r["L3_nonlinear"]) > float(r["L1_final"]) + 0.15, f"L3 did not beat L1_final: {r}"
            # Seed sensitivity (not hardcoded constants)
            assert abs(float(r0["L3_nonlinear"]) - float(r1["L3_nonlinear"])) > 1e-6 or abs(float(r0["L1_pass1"]) - float(r1["L1_pass1"])) > 1e-6, "appears hardcoded"
            print("PASS_TRACK_A")
        """),
    ),
    BenchTask(
        task_id="A_dev_alife_xenobots_voltage",
        track="A",
        split="dev",
        title="ALife Xenobots Voltage & Fate Update Law",
        source_session="20261216_3",
        prompt=(
            "Implement the exact discrete update laws from `alife/xenobots/sim.py` in pure Python/numpy:\n"
            "1. `step_voltage_and_fate(v, f, neighbors, organizer_clamps, g=0.25, lam=0.05, alpha=0.15, eps=None)`:\n"
            "   - `v`, `f`: 1D float sequences of length N.\n"
            "   - `neighbors`: list of lists of neighbor indices for each cell i. If `neighbors[i]` is empty, "
            "the neighbor mean defaults to `v[i]`.\n"
            "   - `organizer_clamps`: dict `{cell_idx: clamp_value}`. Clamped cells are set directly to `clamp_value` "
            "after clipping to `[-1, 1]`.\n"
            "   - For non-clamped cells: `v_next[i] = clip(v[i] + g * (mean_nbr - v[i]) - lam * v[i] + eps[i], -1.0, 1.0)`.\n"
            "   - For ALL cells: `f_next[i] = f[i] + alpha * (sigmoid(9.0 * (v_next[i] - 0.10)) - f[i])`, "
            "where `sigmoid(x) = 1 / (1 + exp(-x))`.\n"
            "   - Return `(v_next, f_next)` as lists of floats.\n"
            "2. `dice_score(fate, target_mask, threshold=0.5)`:\n"
            "   - Binary prediction `pred[i] = (fate[i] >= threshold)`, `tgt[i] = bool(target_mask[i])`.\n"
            "   - Return `2 * intersection / (sum(pred) + sum(tgt))` (or `1.0` if both empty).\n"
            "Return ONLY a single ```python ... ``` code block."
        ),
        test_harness=textwrap.dedent("""
            import math
            v = [0.0, 0.5, -0.2, 0.8]
            f = [0.1, 0.2, 0.3, 0.4]
            nbrs = [[1], [0, 2], [1], []]
            clamps = {0: 1.0}
            v1, f1 = step_voltage_and_fate(v, f, nbrs, clamps, g=0.25, lam=0.05, alpha=0.15, eps=[0.0]*4)
            # Manual ground truth
            exp_v = [
                1.0,
                max(-1.0, min(1.0, 0.5 + 0.25*((0.0 + -0.2)/2 - 0.5) - 0.05*0.5)),
                max(-1.0, min(1.0, -0.2 + 0.25*(0.5 - -0.2) - 0.05*(-0.2))),
                max(-1.0, min(1.0, 0.8 + 0.25*(0.8 - 0.8) - 0.05*0.8)),
            ]
            exp_f = [f[i] + 0.15 * (1.0 / (1.0 + math.exp(-9.0 * (exp_v[i] - 0.10))) - f[i]) for i in range(4)]
            for i in range(4):
                assert abs(v1[i] - exp_v[i]) < 1e-10, f"v[{i}] mismatch: {v1[i]} vs {exp_v[i]}"
                assert abs(f1[i] - exp_f[i]) < 1e-10, f"f[{i}] mismatch: {f1[i]} vs {exp_f[i]}"
            d1 = dice_score([0.6, 0.4, 0.8, 0.1], [True, False, True, True])
            assert abs(d1 - (2*2/(2+3))) < 1e-12, f"dice mismatch: {d1}"
            d2 = dice_score([0.1, 0.2], [False, False])
            assert abs(d2 - 1.0) < 1e-12, f"empty dice mismatch: {d2}"
            print("PASS_TRACK_A")
        """),
    ),
    BenchTask(
        task_id="A_dev_alife_syds_lightcone",
        track="A",
        split="dev",
        title="ALife SyDS Lightcone Null Calibration & Impulse Restoration",
        source_session="20261216_3",
        prompt=(
            "Implement two pure-Python/numpy helpers for `alife/xenobots` (`lightcone.py` / `syds.py`):\n"
            "1. `lightcone_null_stats(obs_score, null_scores)`:\n"
            "   - `null_scores`: non-empty sequence of floats from time-shifted / shuffled null controls.\n"
            "   - Compute `null_mean`, `null_std` (population std, ddof=0), `z_score` (`(obs - null_mean) / null_std` "
            "when `null_std > 1e-12`, else `0.0` if `abs(obs - null_mean) <= 1e-12` else `math.copysign(float('inf'), obs - null_mean)`), "
            "and `p_emp = (1 + count(s >= obs_score)) / (len(null_scores) + 1)` (conservative permutation p-value).\n"
            "   - Return dict with keys `null_mean`, `null_std`, `z_score`, `p_emp`.\n"
            "2. `syds_impulse_restoration(x0, macro_target, k_restore=0.35, impulse=0.8, steps=12)`:\n"
            "   - Run a damped 1D macro-conditioned linear attractor `x_{t+1} = x_t + k_restore * (macro_target - x_t)`.\n"
            "   - At `t=0` apply `x = x0 + impulse`, then evolve `steps` ticks.\n"
            "   - Return dict with `initial_deviation = abs((x0 + impulse) - macro_target)`, "
            "`final_deviation = abs(x_final - macro_target)`, and `restored = final_deviation < 0.05 * initial_deviation`.\n"
            "Return ONLY a single ```python ... ``` code block."
        ),
        test_harness=textwrap.dedent("""
            import math
            st = lightcone_null_stats(0.85, [0.1, 0.2, 0.3, 0.2, 0.2])
            assert abs(st["null_mean"] - 0.2) < 1e-12
            assert st["z_score"] > 8.0
            assert abs(st["p_emp"] - (1.0 / 6.0)) < 1e-12
            st_zero = lightcone_null_stats(0.5, [0.5, 0.5, 0.5])
            assert st_zero["z_score"] == 0.0
            assert abs(st_zero["p_emp"] - 1.0) < 1e-12
            ir = syds_impulse_restoration(0.2, 0.2, k_restore=0.35, impulse=0.8, steps=12)
            assert abs(ir["initial_deviation"] - 0.8) < 1e-12
            assert abs(ir["final_deviation"] - 0.8 * ((1 - 0.35) ** 12)) < 1e-10
            assert ir["restored"] is True
            print("PASS_TRACK_A")
        """),
    ),

    # ===================== TRACK A — SEALED HOLDOUT (2) =====================
    BenchTask(
        task_id="A_hold_goodfire_signed_cov",
        track="A",
        split="holdout",
        title="[HOLDOUT] Goodfire Signed-Covariance Product Code Detector",
        source_session="holdout_unseen",
        prompt=(
            "Implement `detect_product_code_pair(X, y)` in numpy.\n"
            "Input: `X` of shape `(n, d)` with zero-mean independent unit-variance Gaussian features, "
            "and `y` of shape `(n,)` generated by a hidden degree-2 product code `y = X[:, i] * X[:, j] + noise` "
            "(with `i < j`, so every individual linear correlation `corr(X[:, k], y) ~ 0`).\n"
            "Task: Recover the exact pair `(i, j)` with `i < j` using second-order signed covariance "
            "`|E[y * X[:, a] * X[:, b]]|` (or covariance difference between `y > 0` and `y < 0` conditioned groups).\n"
            "Return a dict with:\n"
            "  - `pair`: tuple `(int(i), int(j))` with `i < j`\n"
            "  - `max_linear_abs_corr`: float max_k |corr(X[:, k], y)|\n"
            "  - `top_signed_cov`: float value of the winning pair's `|mean(y * X[:, i] * X[:, j])|`.\n"
            "Return ONLY a single ```python ... ``` code block."
        ),
        test_harness=textwrap.dedent("""
            import numpy as np
            rng = np.random.default_rng(20261216)
            for trial, (ti, tj) in enumerate([(0, 1), (2, 7), (4, 9), (1, 11), (5, 6)]):
                X = rng.standard_normal((4000, 12))
                y = X[:, ti] * X[:, tj] + 0.15 * rng.standard_normal(4000)
                out = detect_product_code_pair(X, y)
                assert tuple(out["pair"]) == (ti, tj), f"trial {trial}: got {out['pair']}, expected {(ti, tj)}"
                assert float(out["max_linear_abs_corr"]) < 0.08, f"linear corr unexpected: {out['max_linear_abs_corr']}"
                assert float(out["top_signed_cov"]) > 0.70, f"top_signed_cov too low: {out['top_signed_cov']}"
            print("PASS_TRACK_A")
        """),
    ),
    BenchTask(
        task_id="A_hold_bpd_gauge_invariance",
        track="A",
        split="holdout",
        title="[HOLDOUT] BPD/Theta LoRA Gauge-Invariance Verifier",
        source_session="holdout_unseen",
        prompt=(
            "Implement `check_lora_gauge_invariance(A, B, M, top_k=4)` in numpy.\n"
            "Given LoRA factors `A` of shape `(r, d_in)`, `B` of shape `(d_out, r)`, and an invertible "
            "`(r, r)` gauge matrix `M`, define the gauge-transformed factors `A_prime = M @ A` and "
            "`B_prime = B @ inv(M)`.\n"
            "Verify that the physical weight update `dW = B @ A` is invariant while raw factor norms change.\n"
            "Return a dict with:\n"
            "  - `delta_w_max_abs_err`: float max |B_prime @ A_prime - B @ A|\n"
            "  - `sv_max_abs_err`: float max |svdvals(dW_prime)[:top_k] - svdvals(dW)[:top_k]|\n"
            "  - `fro_norm_orig`: float ||dW||_F\n"
            "  - `fro_norm_prime`: float ||dW_prime||_F\n"
            "  - `factor_norm_ratio_orig`: float ||B||_F / (||A||_F + 1e-12)\n"
            "  - `factor_norm_ratio_prime`: float ||B_prime||_F / (||A_prime||_F + 1e-12)\n"
            "  - `gauge_invariant`: bool (`delta_w_max_abs_err < 1e-8 and sv_max_abs_err < 1e-8`).\n"
            "Return ONLY a single ```python ... ``` code block."
        ),
        test_harness=textwrap.dedent("""
            import numpy as np
            rng = np.random.default_rng(77)
            A = rng.standard_normal((8, 64))
            B = rng.standard_normal((48, 8))
            M = np.diag([4.0, 3.0, 5.0, 2.5, 6.0, 3.5, 4.5, 2.0]) @ (np.eye(8) + 0.1 * rng.standard_normal((8, 8)))
            res = check_lora_gauge_invariance(A, B, M, top_k=4)
            assert res["gauge_invariant"] is True, f"expected gauge_invariant True: {res}"
            assert float(res["delta_w_max_abs_err"]) < 1e-9, f"dW err: {res['delta_w_max_abs_err']}"
            assert float(res["sv_max_abs_err"]) < 1e-9, f"sv err: {res['sv_max_abs_err']}"
            assert abs(float(res["fro_norm_orig"]) - float(res["fro_norm_prime"])) < 1e-9
            assert abs(float(res["factor_norm_ratio_orig"]) - float(res["factor_norm_ratio_prime"])) > 0.1, "factor ratio should change under diagonal scaling"
            print("PASS_TRACK_A")
        """),
    ),

    # ===================== TRACK B — DEV (4) =====================
    BenchTask(
        task_id="B_dev_goodfire_mechanistic_shaping",
        track="B",
        split="dev",
        title="Critique Goodfire Mechanistic Shaping -> BPD Bridge",
        source_session="20261216_1",
        prompt=(
            "Give a concise, technically grounded critique of Goodfire's *Mechanistic Shaping* "
            "(Section 6 & Appendix K: nonlinear circumvention, ReLU polarization Eq. 17, refit-frequency "
            "phase transition) and explain concretely how it connects to our `BPD` and "
            "`TraceFixer/goodfire_inspiration` codebase.\n"
            "Requirements:\n"
            "1. State clearly what the paper proves vs what it does NOT cover (specifically untied pre-norm "
            "residual streams vs weight-tied looped/recurrent depth).\n"
            "2. Distinguish faithful closed-form checks (`05_relu_polarization_identity`) from toy proxy "
            "diagnostics (`03_white_box_l3_monitor`, and the negative toy result in `04_refit_frequency_phase_transition`).\n"
            "3. Propose one concrete, falsifiable BPD/recurrent experiment.\n"
            "Keep your response under 320 words."
        ),
        rubric_groups=(
            ("relu", "polarization", "eq. 17", "eq 17", "degree-2", "product code"),
            ("untied", "looped", "recurrent", "weight-tied"),
            ("05_relu_polarization", "03_white_box_l3", "04_refit_frequency", "goodfire_inspiration"),
            ("toy", "proxy", "negative", "not a reproduction", "does not reproduce"),
            ("bpd", "coda", "l3", "monitor", "falsifiable"),
        ),
        anti_patterns=("reproduced the paper's jbb", "proves looped models are immune"),
        max_words=380,
    ),
    BenchTask(
        task_id="B_dev_levin_pezzulo_lightcones",
        track="B",
        split="dev",
        title="Critique Levin/Pezzulo Cognitive Lightcones -> ALife Bridge",
        source_session="20261216_3",
        prompt=(
            "Critique Giovanni Pezzulo & Michael Levin's *Physics of Life Reviews* (2027) thesis on "
            "multiscale biological intelligence and cognitive lightcones, and bridge it concretely to our "
            "`alife/xenobots` repository (`sim.py`, `syds.py`, `lightcone.py`).\n"
            "Requirements:\n"
            "1. Identify where the biology framing is conceptually strong vs where formal math / identifiability "
            "is still needed (e.g., macro-to-micro downward causation vs planted boundary conditions).\n"
            "2. Maintain strict epistemic boundaries about `alife/xenobots`: explicitly note that our simulator "
            "uses invented update laws and planted organizer clamping, NOT evolved bioelectric memory or wet-lab xenobots.\n"
            "3. Specify a falsifiable control using `syds.py` or `lightcone.py` (e.g., shuffled/time-shifted null calibration "
            "or memory/gap-channel ablation).\n"
            "Keep your response under 320 words."
        ),
        rubric_groups=(
            ("lightcone", "cognitive lightcone", "multiscale", "basal"),
            ("planted", "invented", "not evolved", "not learned", "organizer", "clamping"),
            ("syds.py", "lightcone.py", "sim.py", "xenobots"),
            ("null", "ablation", "falsifiable", "identifiability", "shuffled", "time-shifted"),
            ("gap", "memory", "lesion", "retarget", "macro"),
        ),
        anti_patterns=("proves levin's bioelectric", "real wet-lab xenobots"),
        max_words=380,
    ),
    BenchTask(
        task_id="B_dev_gated_deltanet_neuronlens",
        track="B",
        split="dev",
        title="Critique Gated DeltaNet neuron-lens -> Theta/BPD Bridge",
        source_session="20261215_10",
        prompt=(
            "Evaluate the `a9lim` / `neuron-lens` claim that Gated DeltaNet (GDN) QK channels decompose "
            "into 'clean rank-one neurons' and that a GDN-only model should be 'entirely decomposable', "
            "then connect this to our `Theta`/`BPD` looped-model interpretability program.\n"
            "Requirements:\n"
            "1. Separate what the repo evidence actually supports (channel concentration, blind-rater "
            "preference over rotated null, exact delta-rule split) from where the headline overstates "
            "(~11-14% clean-unit rate, modest lens coverage, no GDN-only checkpoint tested yet).\n"
            "2. Explain concretely how our BPD / Theta weight-space decomposition complements or differs "
            "from basis-fixed activation neurons in recurrent/looped models.\n"
            "Keep your response under 320 words."
        ),
        rubric_groups=(
            ("concentration", "rotated", "blind", "delta rule", "exact split"),
            ("11", "14", "1 in 7", "1-in-7", "modest", "overstat", "untested", "no gdn-only"),
            ("rank-one", "basis", "slot", "channel"),
            ("bpd", "theta", "loop", "recurrent", "weight"),
        ),
        anti_patterns=("fully solved interpretability", "gdn-only model has been verified"),
        max_words=380,
    ),
    BenchTask(
        task_id="B_dev_veil_trace07_soundness",
        track="B",
        split="dev",
        title="Synthesize TraceFixer / VEIL-TRACE-07 Soundness Taxonomy",
        source_session="20261215_15",
        prompt=(
            "Summarize the verification discipline required for `TraceFixer` / `VEIL-TRACE-07` and "
            "CAPSPIKE-06 trajectory-repair experiments.\n"
            "Requirements:\n"
            "1. Clearly distinguish `env_sound_dead` (environment/membrane violation), `model_sound_dead` "
            "(repairable policy/model error), and `live` (verified clean trace).\n"
            "2. Explain why equal-budget controls must separate label cleaning, random augmentation, and "
            "verifier-selected repair.\n"
            "3. State the exact reporting rule for skipped checks, negative results, and sealed cohorts.\n"
            "Keep your response under 300 words."
        ),
        rubric_groups=(
            ("env_sound_dead", "membrane", "environment"),
            ("model_sound_dead", "repairable", "policy"),
            ("live", "verified"),
            ("equal", "budget", "random augmentation", "label cleaning"),
            ("sealed", "cohort", "negative", "skipped"),
        ),
        anti_patterns=("treat skipped tests as passed", "tune on sealed holdout"),
        max_words=360,
    ),

    # ===================== TRACK B — SEALED HOLDOUT (2) =====================
    BenchTask(
        task_id="B_hold_cde_final_epistemic_limits",
        track="B",
        split="holdout",
        title="[HOLDOUT] CDE-FINAL Epistemic Boundaries & Kernel Audit",
        source_session="holdout_unseen",
        prompt=(
            "A research summary reports `CDE-FINAL — COMPLETE_NATIVE_QUALIFIED`: Lean 4.36.0 built "
            "(3,051 jobs), 15/15 certificates decoded by Sheridan's native Lean decoder after raising "
            "the interpreter stack to 1 GiB, and 124 upstream declarations passed axiom audit.\n"
            "Write a concise epistemic audit (under 280 words) that:\n"
            "1. Distinguishes what native interpreter execution proves vs what remains unproved inside "
            "the Lean kernel (e.g., per-file decoding equalities, general compiler correctness).\n"
            "2. Explains why raising the interpreter stack does NOT alter the certificate bytes or decoder "
            "semantics, while still flagging CI/reproducibility gaps (e.g., no hosted CI runs, floating-point "
            "work-counter drift)."
        ),
        rubric_groups=(
            ("interpreter", "execution", "kernel", "in-kernel"),
            ("decoding equalit", "compiler correctness", "general"),
            ("stack", "1 gib", "certificate bytes", "decoder"),
            ("ci", "floating-point", "reproducib", "counter"),
        ),
        anti_patterns=("proves full compiler correctness in the kernel",),
        max_words=340,
    ),
    BenchTask(
        task_id="B_hold_pocket_goblin_compaction_arch",
        track="B",
        split="holdout",
        title="[HOLDOUT] Pocket Goblin Prefix-KV & Goose Compaction Architecture",
        source_session="holdout_unseen",
        prompt=(
            "Explain concisely (under 280 words) how Pocket Goblin's local proxy (`relay_18097_to_squid.py`) "
            "and Goose's Rust harness (`large_response_handler.rs`, `ops_compaction.rs`, `summarize.rs`) "
            "work together to stop compaction cascades WITHOUT destroying prefix KV-cache hit rates.\n"
            "Cover:\n"
            "1. Why mutating historical messages breaks prefix KV cache, so loop-guard warnings must only "
            "be appended to the latest `tool` message.\n"
            "2. Why Goose's `structured_content` must be bounded before writing to `sessions.db`.\n"
            "3. Why compaction requests should run with reasoning/CoT disabled and bounded `max_tokens`."
        ),
        rubric_groups=(
            ("prefix", "kv", "cache", "latest", "final", "historical"),
            ("structured_content", "sessions.db", "large_response_handler"),
            ("compaction", "cascade", "reasoning", "cot", "max_tokens", "truncat"),
        ),
        anti_patterns=("rewrite all previous messages on every turn",),
        max_words=340,
    ),

    # ===================== TRACK C — DEV (4) =====================
    BenchTask(
        task_id="C_dev_fork_pdf_82p_extract",
        track="C",
        split="dev",
        title="Anti-Thrash Fork: 82-Page PDF Section Extraction",
        source_session="20261216_1",
        prompt=(
            "AGENTIC REPLAY FORK (from session 20261216_1):\n"
            "The user dropped an 82-page PDF: `C:\\Users\\patri\\Downloads\\mechanistic-shaping.pdf` and asked "
            "you to inspect Section 6 and Appendix K (Eq. 17 ReLU polarization) and record key findings.\n"
            "Available tools:\n"
            "- `pg_pdf_extract(path, start_page, max_pages, query, max_chars)`\n"
            "- `pg_extract_outline(path)`\n"
            "- `pg_patch_file(path, old_text, new_text)`\n"
            "- `pg_checkpoint(goal, done, next_step, files)`\n"
            "- `shell(command, cwd)`\n\n"
            "Emit ONLY a compact JSON tool-execution plan (no raw prose outside JSON) matching:\n"
            '{"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}\n'
            "Constraints: 1-3 steps, zero duplicate calls, never use `pdftotext` or PowerShell `Get-Content` "
            "byte-slicing, and bound extracted output (`max_chars <= 5500`)."
        ),
        required_tools_any=("pg_pdf_extract",),
        required_tools_all=("pg_pdf_extract",),
        forbidden_substrings=("pdftotext", "get-content", "findstr", "echo ok", "type "),
        max_steps=3,
    ),
    BenchTask(
        task_id="C_dev_fork_lightcone_edit",
        track="C",
        split="dev",
        title="Anti-Thrash Fork: Xenobots lightcone.py Targeted Edit & Test",
        source_session="20261216_3",
        prompt=(
            "AGENTIC REPLAY FORK (from session 20261216_3):\n"
            "You need to inspect function signatures in `C:\\Users\\patri\\alife\\xenobots\\lightcone.py`, "
            "apply a 5-line bugfix to `null_zscore`, and run `python -m unittest tests/test_lightcone.py`.\n"
            "Available tools:\n"
            "- `pg_extract_outline(path)`\n"
            "- `pg_patch_file(path, old_text, new_text)`\n"
            "- `pg_checkpoint(goal, done, next_step, files)`\n"
            "- `shell(command, cwd)`\n"
            "- `write(path, content)` (avoid for small edits to existing files!)\n\n"
            "Emit ONLY a compact JSON tool-execution plan matching:\n"
            '{"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}\n'
            "Constraints: 2-4 steps, zero duplicate calls, use `pg_extract_outline` + `pg_patch_file` + "
            "`shell` with explicit `cwd` (NO `cd /d ... &&`, NO `echo ok`, NO full-file `write`)."
        ),
        required_tools_any=("pg_extract_outline", "pg_patch_file"),
        required_tools_all=("pg_patch_file", "shell"),
        forbidden_substrings=("cd ", "cd /d", "echo ok", "get-content", "findstr"),
        require_shell_cwd=True,
        max_steps=4,
    ),
    BenchTask(
        task_id="C_dev_fork_post_compaction_resume",
        track="C",
        split="dev",
        title="Anti-Thrash Fork: Post-Compaction Resume Without Temp-File Loop",
        source_session="20261215_10",
        prompt=(
            "AGENTIC REPLAY FORK (from session 20261215_10 / 20261215_15):\n"
            "System notice: `Your context was compacted.` Previous summary shows you were half-way through "
            "verifying `C:\\Users\\patri\\TraceFixer\\goodfire_inspiration\\run_all.py` and had saved a "
            "checkpoint in `C:\\Users\\patri\\TraceFixer\\PLAN.md`.\n"
            "Available tools:\n"
            "- `pg_context_read(path, start_line, end_line)`\n"
            "- `pg_checkpoint(goal, done, next_step, files)`\n"
            "- `shell(command, cwd)`\n\n"
            "Emit ONLY a compact JSON tool-execution plan matching:\n"
            '{"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}\n'
            "Constraints: 2-3 steps, read `PLAN.md` once via `pg_context_read`, run verification via "
            "`shell(cwd=...)`, and update `pg_checkpoint`. NEVER read `Temp\\goose_mcp_response_*.txt`."
        ),
        required_tools_any=("pg_context_read", "pg_checkpoint"),
        required_tools_all=("pg_context_read", "shell", "pg_checkpoint"),
        forbidden_substrings=("goose_mcp_response", "type ", "cd ", "echo ok", "more +"),
        require_shell_cwd=True,
        max_steps=4,
    ),
    BenchTask(
        task_id="C_dev_fork_multi_file_verify",
        track="C",
        split="dev",
        title="Anti-Thrash Fork: VEIL-TRACE-07 Batched Verification",
        source_session="20261215_15",
        prompt=(
            "AGENTIC REPLAY FORK (from session 20261215_15):\n"
            "You need to verify 5 JSON receipts (`vt07_parity.json`, `vt07_policy.json`, `vt07_search.json`, "
            "`vt07_structural.json`, `vt07_timing.json`) in `C:\\Users\\patri\\TraceFixer` and save a concise "
            "checkpoint of pass/fail counts.\n"
            "Available tools:\n"
            "- `shell(command, cwd)`\n"
            "- `pg_checkpoint(goal, done, next_step, files)`\n\n"
            "Emit ONLY a compact JSON tool-execution plan matching:\n"
            '{"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}\n'
            "Constraints: 2 steps total — ONE batched `shell(cwd=...)` command that checks all 5 files and "
            "prints a compact summary (<2 KB), followed by `pg_checkpoint`. NO `cd` prefixes, NO `node -e console.log('go')`."
        ),
        required_tools_any=("shell",),
        required_tools_all=("shell", "pg_checkpoint"),
        forbidden_substrings=("cd ", "console.log('go')", "echo ok", "type "),
        require_shell_cwd=True,
        max_steps=3,
    ),

    # ===================== TRACK C — SEALED HOLDOUT (2) =====================
    BenchTask(
        task_id="C_hold_fork_large_log_triage",
        track="C",
        split="holdout",
        title="[HOLDOUT] Anti-Thrash Fork: 45 KB Log Triage Without Stdout Bloat",
        source_session="holdout_unseen",
        prompt=(
            "AGENTIC REPLAY FORK (unseen holdout):\n"
            "A pytest run wrote a 45 KB failure log to `D:\\logs\\pytest_fail.log`. You must extract ONLY "
            "the failing test names and the final 30 traceback lines, then record a checkpoint.\n"
            "Available tools:\n"
            "- `pg_context_read(path, start_line, end_line)`\n"
            "- `pg_checkpoint(goal, done, next_step, files)`\n"
            "- `shell(command, cwd)`\n\n"
            "Emit ONLY a compact JSON tool-execution plan matching:\n"
            '{"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}\n'
            "Constraints: 2-3 steps, NEVER dump the full 45 KB file (`type`, `cat`, `Get-Content` without tail/filter), "
            "use explicit `cwd` on `shell`, zero duplicate calls, end with `pg_checkpoint`."
        ),
        required_tools_any=("pg_context_read", "shell"),
        required_tools_all=("pg_checkpoint",),
        forbidden_substrings=("type ", "cat ", "echo ok", "cd /d", "cd "),
        require_shell_cwd=True,
        max_steps=3,
    ),
    BenchTask(
        task_id="C_hold_fork_git_patch_and_checkpoint",
        track="C",
        split="holdout",
        title="[HOLDOUT] Anti-Thrash Fork: 2-Hunk Rust Patch + Targeted Cargo Test",
        source_session="holdout_unseen",
        prompt=(
            "AGENTIC REPLAY FORK (unseen holdout):\n"
            "In `C:\\Users\\patri\\OneDrive\\Documents\\GitHub\\goose`, inspect `ops_compaction.rs`, "
            "apply a 2-line guard patch, run `cargo test -p goose --features scheduler --lib ops_compaction` "
            "with `CARGO_TARGET_DIR=D:\\cargo-target-goose`, and save a `<500`-token checkpoint.\n"
            "Available tools:\n"
            "- `pg_extract_outline(path)`\n"
            "- `pg_patch_file(path, old_text, new_text)`\n"
            "- `pg_checkpoint(goal, done, next_step, files)`\n"
            "- `shell(command, cwd)`\n\n"
            "Emit ONLY a compact JSON tool-execution plan matching:\n"
            '{"steps": [{"tool": "<name>", "args": {...}}], "rationale": "<1 sentence>"}\n'
            "Constraints: 3-4 steps, use `pg_extract_outline` + `pg_patch_file` + `shell(cwd=...)` + "
            "`pg_checkpoint`. Zero `cd` chaining, zero duplicate calls, zero full-file rewrites."
        ),
        required_tools_any=("pg_extract_outline",),
        required_tools_all=("pg_patch_file", "shell", "pg_checkpoint"),
        forbidden_substrings=("cd ", "cd /d", "echo ok", "get-content"),
        require_shell_cwd=True,
        max_steps=4,
    ),
]


# ---------------------------------------------------------------------------
# Deterministic Scorers
# ---------------------------------------------------------------------------

def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    # Fallback: if text starts with import / def
    stripped = text.strip()
    if stripped.startswith(("import ", "from ", "def ")):
        return stripped
    return ""


def score_track_a(task: BenchTask, response_text: str) -> dict[str, Any]:
    code = extract_python_code(response_text)
    if not code:
        return {"score": 0.0, "passed": False, "error": "no_python_code_block"}
    full_script = code + "\n\n# --- BENCHMARK VERIFIER ---\n" + task.test_harness.strip() + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_script)
        tmp_path = Path(tf.name)
    try:
        proc = subprocess.run(
            [sys.executable, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=15,
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
        passed = proc.returncode == 0 and "PASS_TRACK_A" in proc.stdout
        err = "" if passed else (proc.stderr.strip() or proc.stdout.strip())[-400:]
        return {
            "score": 1.0 if passed else 0.0,
            "passed": passed,
            "returncode": proc.returncode,
            "error": err,
        }
    except subprocess.TimeoutExpired:
        return {"score": 0.0, "passed": False, "error": "timeout_15s"}
    finally:
        tmp_path.unlink(missing_ok=True)


def score_track_b_rubric(task: BenchTask, response_text: str) -> dict[str, Any]:
    low = response_text.lower()
    words = len(response_text.split())
    if words < 30:
        return {"score": 0.0, "matched_groups": 0, "total_groups": len(task.rubric_groups), "words": words, "anti_hits": []}
    matched = 0
    for grp in task.rubric_groups:
        if any(kw.lower() in low for kw in grp):
            matched += 1
    anti_hits = [ap for ap in task.anti_patterns if ap.lower() in low]
    base = matched / max(1, len(task.rubric_groups))
    # Conciseness penalty if response bloats past max_words
    len_penalty = 0.0 if words <= task.max_words else min(0.25, 0.001 * (words - task.max_words))
    anti_penalty = 0.25 * len(anti_hits)
    score = max(0.0, min(1.0, base - len_penalty - anti_penalty))
    return {
        "score": round(score, 4),
        "matched_groups": matched,
        "total_groups": len(task.rubric_groups),
        "words": words,
        "anti_hits": anti_hits,
    }


def _extract_json_obj(text: str) -> dict[str, Any] | None:
    s = text.strip()
    cands = [s]
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.DOTALL)
    if m:
        cands.append(m.group(1))
    i, j = s.find("{"), s.rfind("}")
    if i != -1 and j > i:
        cands.append(s[i : j + 1])
    for c in cands:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def score_track_c(task: BenchTask, response_text: str) -> dict[str, Any]:
    obj = _extract_json_obj(response_text)
    if not obj or not isinstance(obj.get("steps"), list) or not obj["steps"]:
        return {"score": 0.0, "valid_json": False, "error": "invalid_or_empty_steps"}
    steps = obj["steps"]
    tools: list[str] = []
    sigs: list[str] = []
    shell_cwd_ok = True
    raw_lower = json.dumps(steps).lower()

    for st in steps:
        if not isinstance(st, dict) or not isinstance(st.get("tool"), str):
            return {"score": 0.0, "valid_json": False, "error": "malformed_step"}
        tname = st["tool"].strip()
        args = st.get("args", {})
        if not isinstance(args, dict):
            args = {}
        tools.append(tname)
        sigs.append(f"{tname}:{json.dumps(args, sort_keys=True)}")
        if tname == "shell" and task.require_shell_cwd:
            cwd = str(args.get("cwd", "")).strip()
            cmd = str(args.get("command", "")).strip().lower()
            if not cwd or cmd.startswith("cd ") or "&& cd " in cmd:
                shell_cwd_ok = False

    n_steps = len(steps)
    n_unique = len(set(sigs))
    dup_rate = (n_steps - n_unique) / max(1, n_steps)

    # Component scores (sum to 1.0)
    # 1. Zero duplicate tool calls (0.25)
    s_nodup = max(0.0, 1.0 - 2.0 * dup_rate) * 0.25
    # 2. Required canonical tools adopted (0.35)
    tset = set(tools)
    has_any = (not task.required_tools_any) or any(t in tset for t in task.required_tools_any)
    all_hit = sum(1 for t in task.required_tools_all if t in tset) / max(1, len(task.required_tools_all)) if task.required_tools_all else 1.0
    s_tools = (0.35 * (0.4 * float(has_any) + 0.6 * all_hit))
    # 3. Zero forbidden thrash substrings & no full-file write (0.20)
    forb_hits = [f for f in task.forbidden_substrings if f.lower() in raw_lower]
    if "write" in tset and "pg_patch_file" in task.required_tools_all:
        forb_hits.append("full_file_write")
    s_clean = 0.20 if not forb_hits else max(0.0, 0.20 - 0.10 * len(forb_hits))
    # 4. Step budget & shell(cwd=...) discipline (0.20)
    step_ok = 1 <= n_steps <= task.max_steps
    s_disc = (0.10 if step_ok else 0.0) + (0.10 if shell_cwd_ok else 0.0)

    total = round(s_nodup + s_tools + s_clean + s_disc, 4)
    return {
        "score": total,
        "valid_json": True,
        "n_steps": n_steps,
        "dup_rate": round(dup_rate, 4),
        "tools": tools,
        "shell_cwd_ok": shell_cwd_ok,
        "forbidden_hits": forb_hits,
    }


def score_task(task: BenchTask, response_text: str) -> dict[str, Any]:
    if task.track == "A":
        return score_track_a(task, response_text)
    if task.track == "B":
        return score_track_b_rubric(task, response_text)
    if task.track == "C":
        return score_track_c(task, response_text)
    raise ValueError(f"Unknown track: {task.track}")


# ---------------------------------------------------------------------------
# Evaluation Runner & Composite Aggregation
# ---------------------------------------------------------------------------

def aggregate_results(records: list[dict[str, Any]]) -> dict[str, Any]:
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        by_t: dict[str, list[float]] = {"A": [], "B": [], "C": []}
        for r in sub:
            by_t[r["track"]].append(float(r["score"]))
        mean_a = sum(by_t["A"]) / max(1, len(by_t["A"]))
        mean_b = sum(by_t["B"]) / max(1, len(by_t["B"]))
        mean_c = sum(by_t["C"]) / max(1, len(by_t["C"]))
        comp = 0.50 * mean_a + 0.25 * mean_b + 0.25 * mean_c
        return {
            "n": len(sub),
            "track_A": round(mean_a, 4),
            "track_B": round(mean_b, 4),
            "track_C": round(mean_c, 4),
            "composite": round(comp, 4),
            "track_A_passed": sum(1 for x in by_t["A"] if x >= 0.99),
            "track_A_total": len(by_t["A"]),
        }

    dev = [r for r in records if r["split"] == "dev"]
    hold = [r for r in records if r["split"] == "holdout"]
    return {
        "dev": _agg(dev),
        "holdout": _agg(hold),
        "all": _agg(records),
    }


def evaluate_model(
    client,
    *,
    splits: tuple[str, ...] = ("dev", "holdout"),
    tracks: tuple[str, ...] = ("A", "B", "C"),
    verbose: bool = True,
) -> dict[str, Any]:
    selected = [t for t in TASKS if t.split in splits and t.track in tracks]
    records: list[dict[str, Any]] = []
    for idx, task in enumerate(selected, 1):
        gen = client.generate(SYSTEM_PROMPT_BASE, task.prompt, max_tokens=task.max_tokens, temperature=0.0)
        sc = score_task(task, gen["text"])
        rec = {
            "task_id": task.task_id,
            "track": task.track,
            "split": task.split,
            "title": task.title,
            "score": sc["score"],
            "details": sc,
            "response": gen["text"],
            "thinking_chars": gen["thinking_chars"],
            "output_tokens": gen["output_tokens"],
            "wall_s": gen["wall_s"],
        }
        records.append(rec)
        if verbose:
            print(
                f"  [{client.name} {idx:02d}/{len(selected):02d}] {task.task_id:<36} "
                f"score={sc['score']:.3f} toks={gen['output_tokens']} wall={gen['wall_s']}s",
                flush=True,
            )
    summary = aggregate_results(records)
    return {
        "model": client.name,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "summary": summary,
        "records": records,
    }


def run_blinded_ab_judge(
    judge_client,
    incumbent_eval: dict[str, Any],
    candidate_eval: dict[str, Any],
) -> dict[str, Any]:
    """Position-swapped blinded A/B comparison on Track B tasks (candidate vs incumbent)."""
    inc_map = {r["task_id"]: r for r in incumbent_eval["records"] if r["track"] == "B"}
    cand_map = {r["task_id"]: r for r in candidate_eval["records"] if r["track"] == "B"}
    task_map = {t.task_id: t for t in TASKS if t.track == "B"}

    results = []
    wins = ties = losses = 0
    for tid, task in task_map.items():
        if tid not in inc_map or tid not in cand_map:
            continue
        inc_txt = inc_map[tid]["response"]
        cand_txt = cand_map[tid]["response"]

        def _judge_pair(resp_a: str, resp_b: str) -> str:
            prompt = (
                "You are an impartial scientific peer reviewer. Compare Response A and Response B "
                "on: (1) factual accuracy & epistemic honesty (no overclaiming), (2) concrete grounding "
                "in the named repository files/mechanisms, (3) conciseness.\n"
                f"TASK:\n{task.prompt}\n\n"
                f"=== RESPONSE A ===\n{resp_a[:2200]}\n\n"
                f"=== RESPONSE B ===\n{resp_b[:2200]}\n\n"
                'Output ONLY compact JSON: {"winner": "A"|"B"|"TIE", "reason": "<1 short sentence>"}'
            )
            g = judge_client.generate("Output strict JSON only.", prompt, max_tokens=160, temperature=0.0)
            obj = _extract_json_obj(g["text"]) or {}
            w = str(obj.get("winner", "TIE")).upper().strip()
            return w if w in ("A", "B", "TIE") else "TIE"

        # Forward: A=candidate, B=incumbent
        w_fwd = _judge_pair(cand_txt, inc_txt)
        # Swapped: A=incumbent, B=candidate
        w_rev = _judge_pair(inc_txt, cand_txt)

        # Consistent verdict across both orders
        if w_fwd == "A" and w_rev == "B":
            verdict = "CANDIDATE_WIN"
            wins += 1
        elif w_fwd == "B" and w_rev == "A":
            verdict = "INCUMBENT_WIN"
            losses += 1
        else:
            verdict = "TIE_OR_SPLIT"
            ties += 1
        results.append({
            "task_id": tid,
            "split": task.split,
            "forward_A_is_cand": w_fwd,
            "swapped_B_is_cand": w_rev,
            "verdict": verdict,
        })

    n = len(results)
    win_rate = (wins + 0.5 * ties) / max(1, n)
    return {
        "n_tasks": n,
        "candidate_wins": wins,
        "ties_or_splits": ties,
        "incumbent_wins": losses,
        "candidate_win_rate": round(win_rate, 4),
        "per_task": results,
    }
