"""Unit tests for BPD-HOLONOMY-RECON-02 core math, governance firewall, and statistical parity."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from holonomy_core import (
    ASTRA_LINEAGE_FLOOR,
    JULY_LINEAGE_FLOOR,
    _resample_frames_tangent,
    _sample_flat_null_loop_stats,
    canonical_rotation_angles_deg,
    estimate_subspace_frame,
    loop_holonomy,
    matched_flat_noise_null,
    procrustes_transport,
    qualify_cycle,
    verify_july_synthetic_fixtures,
)
from quad_audit import (
    PROTECTED_SEALED_TOKENS,
    SealedReserveFirewall,
    SealedReserveViolation,
    _fit_predict_train_test,
    classify_behavioral_edge,
    evaluate_four_control_regression,
    paired_root_bootstrap_sse,
)


def test_july_synthetic_fixtures_parity() -> None:
    """Reproduce July flat/curved fixtures, gauge invariance, reversal, and Mobius reflection."""
    res = verify_july_synthetic_fixtures()
    jg = res["july_gr24_matched"]
    assert abs(jg["flat_min_retention"] - 0.9900332889) < 1e-6
    assert abs(jg["flat_angle_deg"]) < 1e-10
    assert abs(jg["curved_min_retention"] - 0.9900332889) < 1e-6
    assert abs(jg["curved_angle_deg"] - 62.172645) < 1e-3
    assert abs(jg["curved_signed_return"] - 0.466809) < 1e-4
    assert res["perimeter_vs_area"]["curved_angle_vs_area"]["r2"] > 0.999
    assert res["perimeter_vs_area"]["flat_noise_var_vs_perimeter"]["slope"] < 0.01
    for rk in ("rank_4", "rank_8"):
        hr = res["higher_rank_controls"][rk]
        assert hr["gauge_covariance_error"] < 1e-12
        assert hr["reversal_error"] < 1e-12
        assert hr["mobius_det"] < -0.999
        assert hr["mobius_orientation_reversing"] is True
        assert hr["mobius_canonical_angles_suppressed"] is True
        assert hr["mobius_liveness_status"] == "live_reversing"


def test_orientation_liveness_forced_positive_when_budget_below_pi() -> None:
    """Any loop with sum arccos(prod sigma_i) < pi must have det(H) == +1 and orientation_forced_positive."""
    rng = np.random.default_rng(12345)
    base = np.eye(32, 4)
    for _ in range(30):
        samp = _resample_frames_tangent([base] * 4, 0.02, rng)
        rec = loop_holonomy(samp)
        assert rec.orientation_budget_deg < 180.0
        assert rec.determinant > 0.999999
        assert rec.orientation_reversing is False
        assert rec.orientation_liveness_status == "orientation_forced_positive"


def test_bartlett_wishart_null_matches_bruteforce_qr_distribution() -> None:
    """Bartlett Wishart Gram null must match brute-force QR tangent resampling in distribution."""
    rank, dim, perim, sigma = 4, 64, 4, 0.06
    base = np.eye(dim, rank)
    rng_qr = np.random.default_rng(701)
    qr_rets, qr_ids = [], []
    for _ in range(400):
        samp = _resample_frames_tangent([base] * perim, sigma, rng_qr)
        rec = loop_holonomy(samp)
        qr_rets.append(rec.min_edge_retention)
        qr_ids.append(rec.identity_loss)

    rng_bw = np.random.default_rng(702)
    bw_rets, bw_ids = [], []
    for _ in range(400):
        mr, _, idl, _, _, _ = _sample_flat_null_loop_stats(rank, dim, perim, sigma, rng_bw)
        bw_rets.append(mr)
        bw_ids.append(idl)

    assert abs(np.mean(qr_rets) - np.mean(bw_rets)) < 0.01
    assert abs(np.mean(qr_ids) - np.mean(bw_ids)) < 0.005


def test_matched_flat_noise_null_hits_target_retention() -> None:
    """Calibrated noise null should match requested retention closely across ambient dims."""
    null_res = matched_flat_noise_null(
        rank=4,
        ambient_dim=1024,
        perimeter=4,
        target_min_retention=0.85,
        sample_size=32,
        replicates=128,
        seed=99,
    )
    assert abs(null_res["achieved_mean_min_retention"] - 0.85) < 0.02
    assert null_res["cohort_mean_identity_loss"]["p95"] >= null_res["cohort_mean_identity_loss"]["mean"]


def test_dense_ridge_exact_parity_with_sklearn_pipeline() -> None:
    """Vectorized closed-form Ridge must match sklearn StandardScaler+OneHot+Ridge to < 1e-11."""
    rng = np.random.default_rng(42)
    rows = [
        {"x1": float(rng.normal(2.0, 5.0)), "x2": float(rng.normal(-1.0, 0.2)), "cat": f"v{i % 4}", "y": float(rng.normal())}
        for i in range(80)
    ]
    tr, te = rows[:55], rows[55:]
    p_dense = _fit_predict_train_test(tr, te, numeric_fields=["x1", "x2"], categorical_fields=["cat"], target_field="y", alpha=1.0)

    def _tbl(rs: list[dict]) -> np.ndarray:
        a = np.empty((len(rs), 3), dtype=object)
        for i, r in enumerate(rs):
            a[i] = [r["x1"], r["x2"], r["cat"]]
        return a

    pipe = Pipeline(
        [
            ("prep", ColumnTransformer([("n", StandardScaler(), [0, 1]), ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [2])])),
            ("ridge", Ridge(alpha=1.0)),
        ]
    )
    pipe.fit(_tbl(tr), [r["y"] for r in tr])
    p_sk = pipe.predict(_tbl(te))
    assert float(np.max(np.abs(p_dense - p_sk))) < 1e-11


def test_sealed_reserve_firewall_blocks_all_protected_tokens() -> None:
    """Every protected sealed/confirm cohort token must raise SealedReserveViolation."""
    fw = SealedReserveFirewall()
    for tok in PROTECTED_SEALED_TOKENS:
        with pytest.raises(SealedReserveViolation):
            fw.check_path(Path(f"/data/{tok}.npz"))
    assert fw.sealed_reads == len(PROTECTED_SEALED_TOKENS)


def test_behavioral_edge_classification() -> None:
    """Correct semantic flips, constant-label exclusions, reversed flips, and rewrite drift separate cleanly."""
    assert classify_behavioral_edge("ACTIVE", "VOID", "ACTIVE", "VOID", "polarity") == "correct_semantic_flip"
    assert classify_behavioral_edge("ACTIVE", "VOID", "VOID", "ACTIVE", "polarity") == "reversed_output_flip"
    assert classify_behavioral_edge("ACTIVE", "VOID", "ACTIVE", "ACTIVE", "polarity") == "no_output_flip"
    assert classify_behavioral_edge("ACTIVE", "VOID", "ACTIVE", "UNKNOWN", "polarity") == "arbitrary_or_partial_flip"
    assert classify_behavioral_edge("UNKNOWN", "UNKNOWN", "UNKNOWN", "UNKNOWN", "polarity") == "excluded_no_verified_label_change"
    assert classify_behavioral_edge("ACTIVE", "ACTIVE", "ACTIVE", "ACTIVE", "rewrite") == "correct_invariant"
    assert classify_behavioral_edge("ACTIVE", "ACTIVE", "ACTIVE", "VOID", "rewrite") == "rewrite_spurious_flip"
    assert classify_behavioral_edge("ACTIVE", "VOID", "ACTIVE", "VOID", "rewrite") == "excluded_rewrite_label_violation"


def test_four_control_regression_null_signal_gives_zero_lift() -> None:
    """Adding pure noise holonomy features to a strong 4-control baseline should not beat permuted null."""
    rng = np.random.default_rng(2026)
    rows = []
    for r in range(60):
        base_sig = rng.normal()
        for v in range(4):
            c1 = base_sig + 0.2 * rng.normal()
            c2 = rng.normal()
            y = 1.5 * c1 - 0.8 * c2 + 0.3 * v + 0.5 * rng.normal()
            rows.append(
                {
                    "root_id": f"r{r:03d}",
                    "visit_pair": f"v{v}",
                    "c1": float(c1),
                    "c2": float(c2),
                    "h1": float(rng.normal()),
                    "h2": float(rng.normal()),
                    "y": float(y),
                }
            )
    res = evaluate_four_control_regression(
        rows,
        baseline_numeric=["c1", "c2"],
        baseline_categorical=["visit_pair"],
        holonomy_numeric=["h1", "h2"],
        target_field="y",
        n_perm=32,
        n_boot=512,
        seed=11,
    )
    assert res["relative_sse_reduction_pp"] <= 1.0
    assert res["permuted_feature_null"]["p_value_relative_sse"] > 0.05


def test_committed_receipts_integrity_and_zero_leaks() -> None:
    """Validate committed receipts: zero sealed reads, zero host path leaks, exact Astra replication."""
    import re

    receipts_dir = REPO_ROOT / "receipts"
    repro = json.loads((receipts_dir / "reproducible_receipt.json").read_text(encoding="utf-8"))
    assert repro["sealed_reads_total"] == 0

    nb = json.loads((receipts_dir / "nanbeige_centibeige_audit.json").read_text(encoding="utf-8"))
    assert nb["sealed_reads"] == 0
    ar = nb["centipede_nb43_inky"]["astra_exact_replication"]
    assert ar["combined_dev_admitted_095"] == 0
    assert ar["combined_dev_total"] == 660
    assert abs(ar["nb43_dev"]["max_worst_edge_retention"] - 0.081048) < 1e-4
    assert abs(ar["inky_dev"]["max_worst_edge_retention"] - 0.004534) < 1e-4
    p0 = nb["centibeige_foundry"]["pass0_exact_zero_holonomy_control"]
    assert p0["rank_4_max_abs_identity_loss"] < 1e-13
    assert p0["rank_8_max_abs_identity_loss"] < 1e-13

    qb = json.loads((receipts_dir / "qwen_30m_basil_audit.json").read_text(encoding="utf-8"))
    assert qb["sealed_reads"] == 0
    assert qb["task1_corpus_and_join_audit"]["join_audit"]["all_disjoint"] is True
    assert qb["model_arms"]["stock_qwen08b"]["by_rank"]["rank_4"]["frozen_gates_train"]["polarity_verified"]["n_admitted_090"] == 0
    assert qb["model_arms"]["stock_qwen08b"]["by_rank"]["rank_8"]["frozen_gates_train"]["polarity_verified"]["n_admitted_090"] == 0

    ms = json.loads((receipts_dir / "multiscale_prospective.json").read_text(encoding="utf-8"))
    assert ms["sealed_reads"] == 0

    # Zero Windows absolute host paths across all committed files in research/bpd-holonomy-recon-02
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file() or "__pycache__" in str(p) or p.suffix == ".pyc":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not re.search(r"[A-Za-z]:[/\\](Users|Windows|Program|bae|centipede|npu|nietzsche|sites_pdf|Codex)", txt), (
            f"Host path leak in {p.relative_to(REPO_ROOT)}"
        )

