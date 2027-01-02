"""Deterministic CPU-only verification, seal-ordering, hygiene, and SHA-256 test suite for CATERPILLAR-CACHE-01."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from caterpillar_cache_01.cohorts import (
    FAMILIES,
    SealedReserveFirewall,
    generate_cf5_cohorts,
    generate_kv_json_suite,
)
from caterpillar_cache_01.features_and_gates import (
    apply_sequential_threshold_policy,
    calibrate_conformal_threshold,
    holm_bonferroni,
    paired_root_contrast,
    train_boundary_bae,
)


def test_preregistration_pins_and_evalmath_blob() -> None:
    prereg = json.loads((EXP_ROOT / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    assert prereg["experiment_id"] == "CATERPILLAR-CACHE-01"
    assert prereg["checkpoints"]["qwen_100m_q2_ord"]["weights_sha256"] == "26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73"
    assert prereg["checkpoints"]["qwen_30m_q2_ord"]["weights_sha256"] == "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180"
    assert prereg["checkpoints"]["aleph_s1_500m_scale06"]["parent_sha256"] == "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271"

    ep_bytes = (EXP_ROOT / "caterpillar_cache_01" / "evalmath_preflight.py").read_bytes()
    blob_sha1 = hashlib.sha1(f"blob {len(ep_bytes)}\0".encode() + ep_bytes).hexdigest()
    assert blob_sha1 == "bc45006d675378ab963aae42dd3270939e25e150"


def test_cohort_firewall_disjointness_and_balance() -> None:
    cf5 = generate_cf5_cohorts()
    assert cf5["manifest"]["firewall"]["sealed_reads"] == 0
    assert cf5["manifest"]["splits"]["train"]["n_roots"] == 100
    assert cf5["manifest"]["splits"]["cal"]["n_roots"] == 60
    assert cf5["manifest"]["splits"]["dev"]["n_roots"] == 40
    assert cf5["manifest"]["splits"]["confirm"]["n_roots"] == 120

    # Verify firewall rejects forbidden bands
    fw = SealedReserveFirewall()
    for bad_seed in (50010, 64005, 730005, 2027800005):
        raised = False
        try:
            fw.check_seed(bad_seed)
        except ValueError:
            raised = True
        assert raised, f"Firewall failed to block {bad_seed}"

    kvj = generate_kv_json_suite()
    assert kvj["manifest"]["firewall"]["sealed_reads"] == 0
    assert kvj["manifest"]["splits"]["json_confirm"]["n_roots"] == 32


def test_boundary_bae_matched_exposure_and_conformal_helpers() -> None:
    rng = np.random.default_rng(123)
    x_seq = rng.standard_normal((32, 4, 128)).astype(np.float32)
    m1, meta1 = train_boundary_bae(x_seq, shuffle_visits=False, epochs=5, batch_size=16, seed=7)
    m2, meta2 = train_boundary_bae(x_seq, shuffle_visits=True, epochs=5, batch_size=16, seed=7)
    assert meta1["trainable_params"] == meta2["trainable_params"]
    assert meta1["tokens_exposed"] == meta2["tokens_exposed"]
    f1 = m1.extract_boundary_features(torch.from_numpy(x_seq))
    assert f1.shape == (32, 4, 12)

    scores = np.array([[0.9, 0.9, 0.9, 0.9], [0.1, 0.2, 0.8, 0.9], [0.1, 0.1, 0.1, 0.1]], dtype=np.float32)
    tail_p = np.array([[1, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 0]])
    full_p = np.array([1, 1, 1])
    res = apply_sequential_threshold_policy(scores, [0.5, 0.5, 0.5, 0.5], tail_p, full_p)
    assert res["chosen_k"].tolist() == [0, 2, 4]
    assert res["gross_saved"].tolist() == [16.0, 8.0, 0.0]
    assert res["preds"].tolist() == [1, 1, 1]

    c = paired_root_contrast([1.0] * 12, [0.5] * 12, n_boot=500)
    assert c["wins"] == 12 and c["sign_p"] < 1e-3
    assert holm_bonferroni([0.01, 0.04, 0.5]) == [0.03, 0.08, 0.5]


def test_receipts_seal_order_hygiene_and_sha256sums() -> None:
    rec_dir = EXP_ROOT / "receipts"
    frozen_p = rec_dir / "frozen_caterpillar_gates.json"
    confirm_p = rec_dir / "confirm_evaluation.json"
    if frozen_p.is_file() and confirm_p.is_file():
        fr = json.loads(frozen_p.read_text(encoding="utf-8"))
        cf = json.loads(confirm_p.read_text(encoding="utf-8"))
        assert fr["sealed_reads"] == 0
        # Strict UTC seal ordering: gates frozen BEFORE confirm evaluated!
        assert fr["frozen_utc"] <= cf["evaluated_utc"]
        for ck in ("100M_Q2_ord", "30M_Q2_ord"):
            ext_cf = rec_dir / f"extraction_{ck}_confirm.json"
            if ext_cf.is_file():
                ex = json.loads(ext_cf.read_text(encoding="utf-8"))
                assert ex["hook_zero_drift_parity"] == 0.0
                assert fr["frozen_utc"] <= ex["extracted_utc"]

    evalmath_p = rec_dir / "evalmath_dev_preflight_summary.json"
    if evalmath_p.is_file():
        em = json.loads(evalmath_p.read_text(encoding="utf-8"))
        assert em["sealed_reads"] == 0
        assert em["n_independent_dev_roots"] == 100
        assert em["evalmath_script_pinned_sha1"] == "bc45006d675378ab963aae42dd3270939e25e150"
        for ck in ("100M_Q2_ord", "30M_Q2_ord"):
            for reg in ("budget_save_8v", "budget_save_12v"):
                for cname in ("vs_fixed_skip", "vs_resid_norm"):
                    row = em["checkpoints"][ck][reg][cname]
                    assert row["pilot_observation"] == "PILOT_SIGNAL_ABOVE_FLOOR"
                    assert row["upper_sham_quantile"] is not None

    aleph_p = rec_dir / "aleph_cross_arch_validation.json"
    if aleph_p.is_file():
        al = json.loads(aleph_p.read_text(encoding="utf-8"))
        assert al["parent_sha256"] == "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271"
        assert al["adapter_sha256"] == "088b5f233249596ca9b2164e73bd4942fcff4c33e6f0311104b52498b3354022"
        assert al["n_items"]["total"] == 144

    # Zero host path or credential leaks in committed docs & receipts
    user_tag = Path.home().name
    for p_file in list(rec_dir.rglob("*.json")) + list(EXP_ROOT.glob("*.md")):
        txt = p_file.read_text(encoding="utf-8")
        for bad in ("C:\\Users\\", "C:/Users/", f"Users\\{user_tag}", f"Users/{user_tag}", "ghp_", "github_pat_"):
            assert bad not in txt, f"Leak ({bad}) in {p_file.name}"

    sums_path = EXP_ROOT / "SHA256SUMS.txt"
    if sums_path.is_file():
        rows = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) >= 15
        for ln in rows:
            expected_hex, rel = ln.split("  ", 1)
            actual_hex = hashlib.sha256((EXP_ROOT / rel).read_bytes()).hexdigest()
            assert actual_hex == expected_hex, f"SHA-256 mismatch on {rel}"
