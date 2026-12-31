"""Unit & invariant verification suite for DELI-OVERLAY-01."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from deli_overlay.cohorts import build_64_root_pilot_bundle
from deli_overlay.instrumented_runner import (
    EXPECTED_BF16_SHA256,
    EXPECTED_Q4_SHA256,
    Q0_PHYSICAL_ORDER,
    Q2_PHYSICAL_ORDER,
    build_schedule_overlay_map,
    make_ortho_dose_matched_sham,
)
from deli_overlay.overlay_analysis import (
    binary_auroc,
    compute_shared_physical_block_scales,
    exact_two_sided_sign_p,
    holm_bonferroni,
    paired_root_bootstrap_ci,
)
from deli_overlay.resources import SealedReserveFirewall


def test_schedule_overlay_exact_visit_mapping() -> None:
    sched = build_schedule_overlay_map()
    assert sched["q0_num_visits"] == 24
    assert sched["q2_num_visits"] == 44
    assert len(Q0_PHYSICAL_ORDER) == 24
    assert len(Q2_PHYSICAL_ORDER) == 44
    for p in range(0, 4):
        assert sched["by_physical_block"][p]["q2_occurrences"] == 1
    for p in range(4, 8):
        assert sched["by_physical_block"][p]["q2_occurrences"] == 4
    for p in range(8, 16):
        assert sched["by_physical_block"][p]["q2_occurrences"] == 2
    for p in range(16, 24):
        assert sched["by_physical_block"][p]["q2_occurrences"] == 1
    # Every 4th block is full_attention (3, 7, 11, 15, 19, 23)
    full_phys = [p for p in range(24) if sched["by_physical_block"][p]["layer_type"] == "full_attention"]
    assert full_phys == [3, 7, 11, 15, 19, 23]


def test_preregistration_weight_custody_locks() -> None:
    prereg = json.loads((EXP_ROOT / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    assert prereg["weight_custody"]["same_weights_only"] is True
    assert prereg["weight_custody"]["forbid_gimme_trained_checkpoint_substitution"] is True
    assert prereg["weight_custody"]["bf16_safetensors_sha256"] == EXPECTED_BF16_SHA256
    assert prereg["weight_custody"]["derived_q4_sha256"] == EXPECTED_Q4_SHA256
    assert prereg["pilot_cohort"]["sealed_reads_allowed"] == 0


def test_sealed_reserve_firewall_blocks_protected_bands_and_paths() -> None:
    fw = SealedReserveFirewall()
    with pytest.raises(PermissionError):
        fw.check_path("data/nk01_confirm_seen_72/roots.jsonl")
    assert fw.sealed_reads == 1
    with pytest.raises(ValueError):
        fw.check_stagecraft_seed(64050)
    with pytest.raises(ValueError):
        fw.check_stagecraft_seed(920010)
    fw.check_stagecraft_seed(2027500001)
    assert fw.verified_stagecraft_seeds == [2027500001]


def test_64_root_cohort_structure_and_disjoint_folds() -> None:
    bundle = build_64_root_pilot_bundle()
    assert bundle["n_roots"] == 64
    assert bundle["n_sudoku_roots"] == 32
    assert bundle["n_stagecraft_roots"] == 32
    assert bundle["firewall"]["sealed_reads"] == 0
    assert len(bundle["stagecraft_plays"]) == 128
    assert len(bundle["sudoku_step_plays"]) == 128
    assert len(bundle["sudoku_grid_plays"]) == 96
    # Verify exact 16 roots per CV fold (8 Sudoku + 8 Stagecraft)
    for f in range(4):
        in_fold = [r for r in bundle["roots"] if r["cv_fold"] == f]
        assert len(in_fold) == 16
        assert sum(1 for r in in_fold if r["domain"] == "sudoku") == 8
        assert sum(1 for r in in_fold if r["domain"] == "stagecraft") == 8


def test_identical_shared_physical_block_scale_invariant() -> None:
    rng = np.random.default_rng(7)
    # Construct synthetic Q0 (24v) & Q2 (44v) where physical block 5 has identical norm=3.0 across all visits
    q0 = {
        "resid_post_f16": np.ones((4, 24, 16), dtype=np.float16),
        "mixer_out_f16": np.ones((4, 24, 16), dtype=np.float16),
        "mlp_out_f16": np.ones((4, 24, 16), dtype=np.float16),
    }
    q2 = {
        "resid_post_f16": np.ones((4, 44, 16), dtype=np.float16),
        "mixer_out_f16": np.ones((4, 44, 16), dtype=np.float16),
        "mlp_out_f16": np.ones((4, 44, 16), dtype=np.float16),
    }
    # Scale physical block 5 in BOTH Q0 (visit 5) and Q2 (visits 5, 9, 21, 25) by 3.0
    q0["mlp_out_f16"][:, 5, :] *= 3.0
    for v2 in (5, 9, 21, 25):
        q2["mlp_out_f16"][:, v2, :] *= 3.0
    scales = compute_shared_physical_block_scales(q0, q2)
    # Norm of 16-dim vector of 1s is 4.0; scaled by 3.0 is 12.0!
    assert abs(scales["mlp_out"][5] - 12.0) < 1e-3
    assert abs(scales["mlp_out"][0] - 4.0) < 1e-3


def test_ortho_dose_matched_sham_exact_dose_and_orthogonality() -> None:
    gen = torch.Generator().manual_seed(42)
    hc = torch.randn(1024, generator=gen)
    ht = hc - 0.5 * (torch.randn(1024, generator=gen) / 10.0)
    target_delta = ht - hc
    target_dose = float(target_delta.norm().item())

    # (a) Unconstrained ortho sham: exact dose AND strictly orthogonal to delta & hc
    hs = make_ortho_dose_matched_sham(hc, ht, seed=99, preserve_radius=False)
    sham_delta = hs - hc
    assert abs(float(sham_delta.norm().item()) - target_dose) < 1e-5
    cos_dd = float(torch.dot(sham_delta, target_delta).item() / (sham_delta.norm() * target_delta.norm() + 1e-12))
    assert abs(cos_dd) < 1e-5

    # (b) Sphere-preserving ortho sham: exact dose AND exact radius preservation ||hs|| == ||hc||!
    hs_sph = make_ortho_dose_matched_sham(hc, ht, seed=99, preserve_radius=True)
    assert abs(float((hs_sph - hc).norm().item()) - target_dose) < 1e-5
    assert abs(float(hs_sph.norm().item()) - float(hc.norm().item())) < 1e-4


def test_root_stats_and_receipts_no_host_path_leaks() -> None:
    assert binary_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    w, t, l, p = exact_two_sided_sign_p([1.0] * 16)
    assert (w, t, l) == (16, 0, 0) and p < 1e-4
    lo, hi = paired_root_bootstrap_ci([0.5, 0.6, 0.7, 0.8])
    assert 0.5 <= lo <= hi <= 0.8
    assert holm_bonferroni([0.01, 0.04, 0.5]) == [0.03, 0.08, 0.5]

    # Verify zero host path leaks across all committed JSON receipts and markdown reports
    for p_file in list((EXP_ROOT / "receipts").glob("*.json")) + list(EXP_ROOT.glob("*.md")):
        txt = p_file.read_text(encoding="utf-8")
        assert "C:\\Users\\" not in txt and "C:/Users/" not in txt and "D:\\bonsai" not in txt
