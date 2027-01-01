"""Deterministic unit & invariant verification suite for DELI-OVERLAY-02."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from deli_overlay_02.analysis import (
    binary_auroc,
    build_root_quads,
    exact_two_sided_sign_p,
    holm_bonferroni,
    paired_root_bootstrap_ci,
)
from deli_overlay_02.bf16_runner import (
    EXPECTED_CKPT_SHA256,
    Q1_PHYSICAL_ORDER,
    Q2_PHYSICAL_ORDER,
    build_visit_metadata,
    make_ortho_dose_matched_sham,
)
from deli_overlay_02.cohorts import SealedReserveFirewall, build_64_root_deli02_bundle


def test_q1_q2_exact_44_visit_schedule_invariants() -> None:
    assert len(Q1_PHYSICAL_ORDER) == 44
    assert len(Q2_PHYSICAL_ORDER) == 44
    for arm, order in (("Q1", Q1_PHYSICAL_ORDER), ("Q2", Q2_PHYSICAL_ORDER)):
        vm = build_visit_metadata(arm)
        assert len(vm) == 44
        # Identical physical visit counts across Q1 and Q2 (44v total: 33 linear + 11 full!)
        assert sum(1 for r in vm if r["layer_type"] == "linear_attention") == 33
        assert sum(1 for r in vm if r["layer_type"] == "full_attention") == 11
        for p in range(0, 4):
            assert sum(1 for x in order if x == p) == 1
        for p in range(4, 8):
            assert sum(1 for x in order if x == p) == 4
        for p in range(8, 16):
            assert sum(1 for x in order if x == p) == 2
        for p in range(16, 24):
            assert sum(1 for x in order if x == p) == 1
    # Schedules must differ in order while matching total counts
    assert Q1_PHYSICAL_ORDER != Q2_PHYSICAL_ORDER


def test_preregistration_locks_and_evalmath_pin() -> None:
    prereg = json.loads((EXP_ROOT / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    for name, (arm, sha) in EXPECTED_CKPT_SHA256.items():
        assert prereg["checkpoints_bf16"][name]["schedule_arm"] == arm
        assert prereg["checkpoints_bf16"][name]["weights_sha256"] == sha
    assert prereg["cohort"]["sealed_reads_allowed"] == 0
    assert prereg["causal_semantic_gate"]["precision"] == "native_bf16_zero_q4"

    ep_bytes = (EXP_ROOT / "deli_overlay_02" / "evalmath_preflight.py").read_bytes()
    blob_sha1 = hashlib.sha1(f"blob {len(ep_bytes)}\0".encode() + ep_bytes).hexdigest()
    assert blob_sha1 == "bc45006d675378ab963aae42dd3270939e25e150"


def test_firewall_and_balanced_64_root_counterfactual_cohort() -> None:
    fw = SealedReserveFirewall()
    for banned_seed in (50009, 61050, 62050, 64050, 71050, 100050, 920010):
        with pytest.raises(ValueError):
            fw.check_seed(banned_seed)
    assert fw.sealed_reads == 7

    bundle = build_64_root_deli02_bundle(tokenizer=None, n_per_family=32)
    assert bundle["n_roots"] == 64
    assert bundle["n_plays"] == 256
    assert bundle["firewall"]["sealed_reads"] == 0
    # Verify exact 16 roots per CV fold (8 kv_recall + 8 logic_dependency)
    for f in range(4):
        in_fold = [r for r in bundle["roots"] if r["cv_fold"] == f]
        assert len(in_fold) == 16
        assert sum(1 for r in in_fold if r["domain"] == "kv_recall") == 8
        assert sum(1 for r in in_fold if r["domain"] == "logic_dependency") == 8

    # Verify every root quad has balanced answer-changing AND answer-preserving edges!
    for fam in ("kv_recall", "logic_dependency"):
        quads = build_root_quads(bundle["plays"], fam)
        assert len(quads) == 32
        for q in quads:
            for a, b in q["flip_edges"]:
                assert bundle["plays"][a]["answer_class"] != bundle["plays"][b]["answer_class"]
                assert bundle["plays"][a]["gold_json"] != bundle["plays"][b]["gold_json"]
            for a, b in q["preserve_edges"]:
                assert bundle["plays"][a]["answer_class"] == bundle["plays"][b]["answer_class"]
                assert bundle["plays"][a]["gold_json"] == bundle["plays"][b]["gold_json"]


def test_ortho_dose_matched_sham_invariants() -> None:
    gen = torch.Generator().manual_seed(123)
    hc = torch.randn(1024, generator=gen)
    ht = hc - 0.7 * (torch.randn(1024, generator=gen) / 8.0)
    delta = ht - hc
    dose = float(delta.norm().item())

    hs = make_ortho_dose_matched_sham(hc, ht, seed=77, preserve_radius=False)
    sd = hs - hc
    assert abs(float(sd.norm().item()) - dose) < 1e-5
    cos_dd = float(torch.dot(sd, delta).item() / (sd.norm() * delta.norm() + 1e-12))
    assert abs(cos_dd) < 1e-5

    hs_sph = make_ortho_dose_matched_sham(hc, ht, seed=77, preserve_radius=True)
    assert abs(float((hs_sph - hc).norm().item()) - dose) < 1e-5
    assert abs(float(hs_sph.norm().item()) - float(hc.norm().item())) < 1e-4


def test_stats_and_zero_host_path_leaks() -> None:
    assert binary_auroc(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    w, t, l, p = exact_two_sided_sign_p([1.0] * 16)
    assert (w, t, l) == (16, 0, 0) and p < 1e-4
    lo, hi = paired_root_bootstrap_ci([0.4, 0.5, 0.6, 0.7])
    assert 0.4 <= lo <= hi <= 0.7
    assert holm_bonferroni([0.01, 0.04, 0.5]) == [0.03, 0.08, 0.5]

    user_tag = Path.home().name
    for p_file in list((EXP_ROOT / "receipts").rglob("*.json")) + list(EXP_ROOT.glob("*.md")):
        txt = p_file.read_text(encoding="utf-8")
        for bad in ("C:\\Users\\", "C:/Users/", "D:\\deli", "D:/deli", f"Users\\{user_tag}", f"Users/{user_tag}"):
            assert bad not in txt, f"Host path leak ({bad}) in {p_file.name}"


def test_receipts_and_sha256sums_integrity() -> None:
    master = json.loads((EXP_ROOT / "receipts" / "reproducible_receipt.json").read_text(encoding="utf-8"))
    assert master["sealed_reads"] == 0
    assert master["evalmath_preflight_git_blob_sha1"] == "bc45006d675378ab963aae42dd3270939e25e150"
    for ck in ("100M_Q2_ord", "30M_Q2_ord", "30M_Q1_ord"):
        hp = master["hook_parity_verified_zero_drift"][ck]
        assert hp["direct_layer_max_abs_err"] == 0.0
        assert hp["full_batch_B32_identity_kv_recall"] == 0.0
        assert hp["full_batch_B32_identity_logic_dependency"] == 0.0

    sums_path = EXP_ROOT / "SHA256SUMS.txt"
    rows = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 80
    for ln in rows:
        expected_hex, rel = ln.split("  ", 1)
        actual_hex = hashlib.sha256((EXP_ROOT / rel).read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch on {rel}"
