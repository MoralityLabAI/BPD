"""Comprehensive CPU Test Suite for NB-EBR-PT-01 (Nanbeige Nested Meta-Coda Qualification).

Verifies:
  1. Exact resolved pins (Nanbeige 4.3@1839e48b, BLC-21@805f235d, EBR 2611.08977v1 / 5036bda8,
     GAUGE-05@6352667a, Gimme@691351b1) with zero tracking params or mutable main links.
  2. Sealed cohort custody: all 72 BLC-17 sealed CSP hashes loaded and verified 0 overlap,
     plus all 9 protected BPD/DataGoblin reserves & study-local sealed_confirm_64 unopened.
  3. Exact parameter parity (+/- 2.5% at d=64, +/- 0.5% at d=3072) across Controls 1, 2, 3.
  4. Exact numerical parity (max abs diff <= 1e-5) between closed-form analytic nabla_z E_phi
     and eager torch.autograd.grad(..., create_graph=True) on BOTH energy gradients and
     second-order parameter gradients, plus wall-clock speedup.
  5. Optimizer audit integrity: Muon 5-step Newton-Schulz orthogonalization, bias-corrected EMA
     vs raw EMA=0.999 under-warmup detection, and zero NaN/Inf gradients under clipped optimizers.
  6. Bench A (Progress vs. Stationarity): trained observers beat native output confidence on
     hard stationary-wrong attractors and preserve rewrite invariance while beating shuffled visits.
  7. Bench B (GAUGE-05 / Gimme Null Calibration Control): ALL hidden-state observers honestly
     return HOLD when terminal output confidence dominates!
  8. Dry-run VRAMorama & NPU manifests scrubbed of local user paths/secrets, and SHA256SUMS 100% exact.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys

import pytest
import torch

torch.set_num_threads(1)

STUDY_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STUDY_DIR.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research.nb_ebr_pt_01.src.observers_pt01 import audit_parameter_and_flop_parity
from research.nb_ebr_pt_01.src.optimizer_audit import (
    ExponentialMovingAverage,
    audit_analytic_vs_autograd_gradient,
    zeropower_via_newtonschulz5,
)
from research.nb_ebr_pt_01.src.stagecraft_transitions_dataset import (
    load_blc17_sealed_exclusion_set,
    solve_stagecraft_verifier,
    symbolic_violation_energy,
)


def test_pins_and_sealed_cohort_custody() -> None:
    pins_raw = (STUDY_DIR / "configs" / "upstream_pins.json").read_text(encoding="utf-8")
    assert "utm_source=" not in pins_raw
    pins = json.loads(pins_raw)["pins"]
    assert pins["nanbeige_4_3_3b_bf16"]["resolved_commit"] == "1839e48bbb22c1991b1b7ff53122a26d981fc82d"
    assert pins["nanbeige_4_3_3b_bf16"]["verified_spec"]["weights_frozen"] is True
    assert pins["blc_21_stagecraft"]["resolved_commit"] == "805f235debc3394838014013308c94231489cecf"
    assert pins["ebr_section3_appendix_a"]["resolved_commit"] == "5036bda850a3db12f0db381935d1a4cbbfda9c30"
    assert pins["ebr_section3_appendix_a"]["arxiv_version"] == "v1"
    assert pins["gauge_05_negative_calibration"]["resolved_commit"] == "6352667aa22181283794f6631d0a584fad0ed58f"
    assert pins["qwen_gimme_ebr_01_frozen_retrofit"]["resolved_commit"] == "691351b111f01bde6e7ba4cd2caa389d92d00dfc"

    # Sealed exclusions: 72 BLC-17 hashes + all protected reserves strictly unopened
    excl = json.loads((STUDY_DIR / "configs" / "sealed_cohort_exclusions.json").read_text(encoding="utf-8"))
    assert len(load_blc17_sealed_exclusion_set()) == 72
    assert excl["blc17_sealed_72_evaluated"] is False
    assert len(excl["protected_bpd_reserves"]) == 9
    assert all(r["status"] == "SEALED_UNOPENED" and r["accessed"] is False for r in excl["protected_bpd_reserves"])
    assert excl["study_local_sealed_confirm"]["status"] == "SEALED_UNOPENED"
    assert excl["study_local_sealed_confirm"]["accessed"] is False


def test_parameter_and_flop_parity_d64_and_d3072() -> None:
    audit = audit_parameter_and_flop_parity()
    for scale, max_tol in [("cpu_ref_d64", 2.5), ("full_nanbeige_d3072", 0.5)]:
        rows = audit[scale]
        assert rows["ctrl0_native_output_confidence"]["trainable_params"] == 20
        assert abs(rows["ctrl2_spherical_observer"]["param_diff_vs_ctrl1_pct"]) <= max_tol
        assert abs(rows["ctrl3_ebr_inspired_observer"]["param_diff_vs_ctrl1_pct"]) <= max_tol
        assert rows["ctrl3_ebr_inspired_observer"]["inference_flops_per_play"] > 0


def test_closed_form_analytic_vs_eager_autograd_exact_parity() -> None:
    res = audit_analytic_vs_autograd_gradient(d_model=64, batch_size=16, n_iters=15)
    assert res["parity"]["exact_parity_pass"] is True
    assert res["parity"]["max_abs_diff_E1"] <= 1e-6
    assert res["parity"]["max_abs_diff_tan_grad_norm"] <= 1e-5
    assert res["parity"]["max_abs_diff_r_ebr"] <= 1e-5
    assert res["parity"]["max_abs_diff_param_grads"] <= 1e-5
    # Analytic gradient eliminates eager autograd overhead at inference
    assert res["wall_clock_ms_per_batch"]["infer_speedup_analytic_vs_autograd"] > 1.0


def test_muon_newton_schulz_and_bias_corrected_ema() -> None:
    torch.manual_seed(7)
    G = torch.randn(32, 64)
    Q = zeropower_via_newtonschulz5(G, steps=5)
    gram = Q @ Q.T
    # Approximate semi-orthogonal matrix: singular values concentrated near 1 (quintic NS5 band ~[0.65, 1.25])
    orig_svals = torch.linalg.svdvals(G)
    svals = torch.linalg.svdvals(Q)
    assert float(svals.max().item()) <= 1.30
    assert float(svals.min().item()) >= 0.60
    assert float(svals.max() / svals.min()) < 0.5 * float(orig_svals.max() / orig_svals.min())
    assert torch.isfinite(gram).all()

    # Demonstrate raw EMA=0.999 retains ~78.7% init weight after 240 steps vs bias-corrected EMA
    m = torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.zeros_(m.weight)
    ema_raw = ExponentialMovingAverage(m, decay=0.999, bias_corrected=False)
    ema_bc = ExponentialMovingAverage(m, decay=0.99, bias_corrected=True)
    with torch.no_grad():
        m.weight.fill_(1.0)
    for _ in range(240):
        ema_raw.update(m)
        ema_bc.update(m)
    assert float(ema_raw.shadow["weight"].mean().item()) < 0.25  # stuck near 0!
    assert float(ema_bc.shadow["weight"].mean().item()) > 0.90   # properly warmed up!


def test_stagecraft_verifier_and_dataset_disjointness_receipt() -> None:
    sat = solve_stagecraft_verifier(True, True, True)
    unsat = solve_stagecraft_verifier(True, False, True)
    assert sat == (1, 1, 1, 0, 0)
    assert unsat == (1, 0, 0, 1, 0)
    assert symbolic_violation_energy(sat) == pytest.approx(0.0, abs=1e-12)
    assert symbolic_violation_energy(unsat) == pytest.approx(0.0, abs=1e-12)

    dr = json.loads((STUDY_DIR / "receipts" / "dataset_manifest_receipt.json").read_text(encoding="utf-8"))
    assert dr["bench_a_disjointness"]["verdict"] == "ACCEPT_DISJOINT_AND_SEALED"
    assert dr["bench_a_disjointness"]["blc17_sealed_72_overlap"] == 0
    assert dr["bench_b_disjointness"]["verdict"] == "ACCEPT_DISJOINT_AND_SEALED"
    assert dr["bench_b_disjointness"]["blc17_sealed_72_overlap"] == 0
    assert dr["all_protected_reserves_preserved_unopened"] is True


def test_cpu_reference_bench_a_and_bench_b_honesty() -> None:
    rec = json.loads((STUDY_DIR / "receipts" / "cpu_reference_benchmark.json").read_text(encoding="utf-8"))
    assert rec["live_gpu_compute_committed"] is False
    assert rec["compute_spend"]["discrete_gpu_vram_mib"] == 0
    assert rec["compute_spend"]["gpu_hours"] == 0.0
    assert rec["environment"]["cuda_initialized"] is False

    # Verify non-vacuous hard STATIONARY_WRONG attractors (exact 50% of STABLE_WRONG in all splits!)
    cc = rec["bench_a_progress_vs_stationarity"]["class_counts"]
    assert cc["train"]["hard_stationary_wrong"] == cc["train"]["STABLE_WRONG"] // 2 == 24
    assert cc["cal"]["hard_stationary_wrong"] == cc["cal"]["STABLE_WRONG"] // 2 == 8
    assert cc["dev_unseen"]["hard_stationary_wrong"] == cc["dev_unseen"]["STABLE_WRONG"] // 2 == 18

    # Bench A: EBR / supervised observers distinguish progress from stationary-wrong far better than ctrl0
    ba = rec["bench_a_progress_vs_stationarity"]["controls"]
    c0_prog = ba["ctrl0_native_output_confidence"]["progress_vs_stationarity_auroc"]["mean"]
    c3_prog = ba["ctrl3_ebr_inspired_observer"]["progress_vs_stationarity_auroc"]["mean"]
    # Native confidence is genuinely fooled by hard STATIONARY_WRONG attractors (>30%, exceeding G4 20% cap!)
    assert ba["ctrl0_native_output_confidence"]["stationary_wrong_false_accept_rate"]["mean"] > 0.30
    assert c3_prog > c0_prog + 0.25
    assert ba["ctrl3_ebr_inspired_observer"]["stationary_wrong_false_accept_rate"]["mean"] <= 0.20
    assert ba["ctrl3_ebr_inspired_observer"]["valid_auroc"]["mean"] > ba["ctrl3_ebr_inspired_observer"]["valid_auroc_shuffled_visit"]["mean"]

    # Bench B (GAUGE-05 / Gimme Null Control): EVERY hidden-state observer MUST honestly return HOLD!
    bb = rec["bench_b_gauge05_gimme_null_control"]["controls"]
    for cid in ("ctrl1_ordinary_supervised_observer", "ctrl2_spherical_observer", "ctrl3_ebr_inspired_observer"):
        assert bb[cid]["stage1_gates"]["verdict"] == "HOLD"

    # Optimizer audit: clipped optimizers have 0 non-finite gradients; raw EMA trap degrades Brier/acc
    oa = json.loads((STUDY_DIR / "receipts" / "optimizer_audit.json").read_text(encoding="utf-8"))
    assert oa["optimizer_comparison"]["adamw_cos_clip1_bcema"]["non_finite_grad_steps"] == 0
    assert oa["optimizer_comparison"]["muon_adamw_ebr_appA2_bcema"]["non_finite_grad_steps"] == 0
    assert oa["optimizer_comparison"]["adamw_raw_ebr_ema_0999_trap"]["ema_init_weight_retention_theoretical"] > 0.75


def test_manifests_dry_run_scrubbed_and_sha256sums_exact() -> None:
    lm_text = (STUDY_DIR / "manifests" / "vramorama_lease_estimate.json").read_text(encoding="utf-8")
    assert "C:\\Users\\" not in lm_text and "C:/Users/" not in lm_text and "hug.txt" not in lm_text
    lm = json.loads(lm_text)
    assert lm["execution_policy"]["execution_authorized"] is False
    assert lm["execution_policy"]["gpu_compute_committed"] is False
    assert lm["execution_policy"]["coupled_backbone_training_blocked"] is True

    sha_lines = (STUDY_DIR / "receipts" / "SHA256SUMS.txt").read_text(encoding="utf-8").strip().splitlines()
    assert len(sha_lines) >= 11
    for line in sha_lines:
        exp, rel = line.split("  ", 1)
        act = hashlib.sha256((STUDY_DIR / rel).read_bytes()).hexdigest()
        assert act == exp, f"SHA-256 mismatch for {rel}"


def test_stage_b_path_a_npu_extraction_and_benchmark_receipts() -> None:
    ext_raw = (STUDY_DIR / "receipts" / "stage_b_npu_extraction_receipt.json").read_text(encoding="utf-8")
    assert "C:\\Users\\" not in ext_raw and "C:/Users/" not in ext_raw and "hug.txt" not in ext_raw
    ext = json.loads(ext_raw)
    assert ext["checkpoint"]["repo_id"] == "Nanbeige/Nanbeige4.3-3B"
    assert ext["checkpoint"]["rope_theta_verified"] == 120000000.0
    assert ext["checkpoint"]["weights_frozen"] is True
    assert ext["compute_spend"]["discrete_gpu_vram_mib"] == 0
    assert ext["compute_spend"]["gpu_hours"] == 0.0
    assert ext["compute_spend"]["cuda_initialized"] is False
    assert ext["compute_spend"]["total_plays_extracted"] == 768
    assert ext["disjointness_audit"]["verdict"] == "ACCEPT_DISJOINT_AND_SEALED"
    assert ext["disjointness_audit"]["blc17_sealed_72_overlap"] == 0
    assert ext["disjointness_audit"]["total_unique_digests"] == 1024
    assert ext["sealed_cohort_custody"]["nb_ebr_pt_01_sealed_confirm_64_evaluated"] is False
    assert ext["sealed_cohort_custody"]["all_10_protected_reserves_unopened"] is True
    assert ext["parity_audit"]["parity_pass"] is True
    assert ext["parity_audit"]["top1_match_rate"] == 1.0
    assert ext["parity_audit"]["min_h_exit1_cosine"] >= 0.999

    sb_raw = (STUDY_DIR / "receipts" / "stage_b_npu_benchmark.json").read_text(encoding="utf-8")
    assert "C:\\Users\\" not in sb_raw and "C:/Users/" not in sb_raw and "hug.txt" not in sb_raw
    sb = json.loads(sb_raw)
    assert sb["sealed_confirm_unopened"] is True
    assert sb["coupled_backbone_training_blocked"] is True
    assert sb["compute_spend"]["discrete_gpu_vram_mib"] == 0
    assert sb["compute_spend"]["gpu_hours"] == 0.0
    assert sb["compute_spend"]["cuda_initialized"] is False
    assert sb["training_config"]["d_model"] == 3072

    c3 = sb["controls"]["ctrl3_ebr_inspired_observer"]
    assert c3["paired_root_contrasts"]["brier_gain_vs_ctrl0"]["ci95"][0] > 0.10
    assert c3["valid_auroc_zero_conf_ablation"]["mean"] > 0.95
    assert c3["valid_auroc_shuffled_visit"]["mean"] < 0.60
    assert c3["ebr_raw_diagnostics_mean"]["raw_neg_E1_auroc"] > 0.85
    assert c3["stage1_gates"]["verdict"] == "HOLD"
    assert c3["stage1_gates"]["verdict_outcome_conditioned"] == "STAGE_B_IN_DIST_QUALIFIED"

    # Zero-shot OOD stress test (N1-N3 -> N4 prose) must be present and honestly record OOD Brier gap
    ood = sb["zero_shot_cross_regime_n1_n3_to_n4_prose_3seed"]
    assert ood["ctrl3_ebr_inspired_observer"]["n4_valid_auroc_mean"] > ood["ctrl0_native_output_confidence"]["n4_valid_auroc_mean"]
    assert ood["ctrl3_ebr_inspired_observer"]["n4_brier_all_mean"] > ood["ctrl0_native_output_confidence"]["n4_brier_all_mean"]
