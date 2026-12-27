#!/usr/bin/env python3
"""Pytest verification suite for CENTIPEDE-BLC-BAE-01 (strictly CPU-only, 0 MiB GPU)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch

from mechinterp.bpd.experiments.centipede_blc_bae_01.blc_transition_labels import (
    STATUS_UNCERTAIN,
    STATUS_VERIFIED_OK,
    STATUS_VERIFIED_WRONG,
    TRANS_PRESERVATION,
    TRANS_REGRESSION,
    TRANS_RESOLUTION,
    TRANS_UNKNOWN,
    build_blc_transition_targets,
    label_transition_step,
    verify_visit_statuses,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.checkpoint_lock import (
    NANBEIGE43_ARCH,
    NANBEIGE_VISIT_SPECS,
    PROTECTED_SEALED_RESERVES,
    VISIT_NAMES,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.eval_stats_mam02 import (
    analyze_mam02_frontier,
    verify_mam02_rational_witness,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.interloop_calibration import VisitInterLoopCalibrator
from mechinterp.bpd.experiments.centipede_blc_bae_01.observers_and_centipede import (
    CentipedeObserver,
    count_parameters,
    hash_module_weights,
    train_inky_adapter_for_frozen_head,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.run_cpu_harness import (
    SyntheticTwoPassNanbeige43,
    run_cpu_dry_run_harness,
)
from mechinterp.bpd.experiments.centipede_blc_bae_01.stagecraft_blc_worlds import (
    audit_zero_leakage,
    generate_full_500_100_200_cohort,
    generate_pilot_cohort,
    qualify_inky_candidate_story,
)

HERE = Path(__file__).resolve().parent


def test_six_coda_visit_topology_and_arch_pin() -> None:
    assert len(NANBEIGE_VISIT_SPECS) == 6
    assert tuple(s["phys_block_1idx"] for s in NANBEIGE_VISIT_SPECS) == (7, 14, 22, 7, 14, 22)
    assert tuple(s["layer_idx_0idx"] for s in NANBEIGE_VISIT_SPECS) == (6, 13, 21, 6, 13, 21)
    assert tuple(s["pass_idx"] for s in NANBEIGE_VISIT_SPECS) == (0, 0, 0, 1, 1, 1)
    assert tuple(s["visit_id"] for s in NANBEIGE_VISIT_SPECS) == (0, 1, 2, 3, 4, 5)
    assert NANBEIGE43_ARCH["hidden_size"] == 3072
    assert NANBEIGE43_ARCH["coda_proj_dim"] == 128
    assert NANBEIGE43_ARCH["rope_theta"] == 120_000_000.0
    assert len(PROTECTED_SEALED_RESERVES) >= 14


def test_stagecraft_cohorts_disjoint_balanced_and_zero_leakage() -> None:
    pilot = generate_pilot_cohort()
    full = generate_full_500_100_200_cohort()
    assert pilot["manifest"]["splits"]["train"]["n_roots"] == 32
    assert pilot["manifest"]["splits"]["dev"]["n_roots"] == 16
    assert full["manifest"]["splits"]["train"]["n_roots"] == 500
    assert full["manifest"]["splits"]["dev"]["n_roots"] == 100
    assert full["manifest"]["splits"]["confirm"]["n_roots"] == 200
    # Strict 50/50 orig label balance (no variant shortcut!)
    for sp_meta in full["manifest"]["splits"].values():
        assert sp_meta["orig_true_frac"] == 0.5
        assert sp_meta["mean_rewrite_jaccard4"] < 0.25

    p_hashes = {p["prompt_sha256"] for sp in pilot["splits"].values() for r in sp for p in r["plays"].values()}
    f_hashes = {p["prompt_sha256"] for sp in full["splits"].values() for r in sp for p in r["plays"].values()}
    assert p_hashes.isdisjoint(f_hashes)

    # Check orig/flip opposite truth & rewrite/flip_rewrite exact equivalence
    for r in pilot["splits"]["train"]:
        pl = r["plays"]
        assert pl["orig"]["gt_label"] == 1 - pl["flip"]["gt_label"]
        assert pl["rewrite"]["gt_label"] == pl["orig"]["gt_label"]
        assert pl["flip_rewrite"]["gt_label"] == pl["flip"]["gt_label"]
        for p in pl.values():
            assert audit_zero_leakage(p["body"]) == []


def test_external_oracle_inky_story_qualifier_rejects_bad_candidates() -> None:
    pilot = generate_pilot_cohort()
    r = pilot["splits"]["train"][0]
    spec = r["spec_orig"]
    oracle = r["plays"]["orig"]["oracle"]
    orig_body = r["plays"]["orig"]["body"]
    good_rew = r["plays"]["rewrite"]["body"]

    # Good deterministic rewrite must qualify
    q_good = qualify_inky_candidate_story(spec, oracle, orig_body, good_rew)
    assert q_good["qualified"] is True

    # Verbatim copy must be rejected
    q_copy = qualify_inky_candidate_story(spec, oracle, orig_body, orig_body)
    assert q_copy["qualified"] is False

    # Gold-token leak must be rejected
    q_leak = qualify_inky_candidate_story(spec, oracle, orig_body, good_rew + " The answer is True.")
    assert q_leak["qualified"] is False

    # Missing entity must be rejected
    missing_text = re.sub(re.escape(spec["station"]), "Unknown Harbor", good_rew, flags=re.IGNORECASE)
    q_miss = qualify_inky_candidate_story(spec, oracle, orig_body, missing_text)
    assert q_miss["qualified"] is False


def test_blc_transition_labeling_and_no_terminal_back_attribution() -> None:
    # Verify exact 4-class transition state machine
    prev = np.array([STATUS_UNCERTAIN, STATUS_VERIFIED_WRONG, STATUS_VERIFIED_OK, STATUS_VERIFIED_OK, STATUS_UNCERTAIN, STATUS_VERIFIED_WRONG])
    curr = np.array([STATUS_VERIFIED_OK, STATUS_VERIFIED_OK, STATUS_VERIFIED_OK, STATUS_VERIFIED_WRONG, STATUS_UNCERTAIN, STATUS_VERIFIED_WRONG])
    tr = label_transition_step(prev, curr)
    assert list(tr) == [TRANS_RESOLUTION, TRANS_RESOLUTION, TRANS_PRESERVATION, TRANS_REGRESSION, TRANS_UNKNOWN, TRANS_UNKNOWN]

    # Terminal v=5 VERIFIED_OK must NEVER retroactively mark uncertain v=2 as OK!
    margins = np.array([[0.05, 0.05, 0.05, 0.8, 1.2, 2.0]], dtype=np.float64)
    gt = np.array([1], dtype=np.int64)
    st = verify_visit_statuses(margins, gt, tau_margin=0.25)
    assert st[0, 2] == STATUS_UNCERTAIN
    assert st[0, 5] == STATUS_VERIFIED_OK
    res = build_blc_transition_targets(margins, gt, gt, gt, tau_margin=0.25)
    assert res["pass_transitions"][0] == TRANS_RESOLUTION
    assert res["summary"]["pass0_unverified_when_terminal_ok_rate"] == 1.0


def test_matched_budget_independent_vs_chained_centipede_and_causality() -> None:
    ind = CentipedeObserver(3072, head_mode="independent", d_lat=128, n_visits=6)
    chn = CentipedeObserver(3072, head_mode="chained_causal", d_lat=128, n_visits=6)
    bid = CentipedeObserver(3072, head_mode="chained_bidir", d_lat=128, n_visits=6)

    p_ind = count_parameters(ind.head)
    p_chn = count_parameters(chn.head)
    p_bid = count_parameters(bid.head)
    assert abs(p_ind - p_chn) / p_chn < 0.01
    assert abs(p_bid - p_chn) / p_chn < 0.02

    # Strict causality test: mutating future visits (v=3..5) MUST NOT change chained_causal outputs at v=0..2!
    x1 = torch.randn(4, 6, 3072)
    x2 = x1.clone()
    x2[:, 3:, :] = torch.randn(4, 3, 3072)
    chn.eval()
    with torch.no_grad():
        o1 = chn(x1)
        o2 = chn(x2)
    max_leak = float(torch.max(torch.abs(o1["pass_trans_logits"][:, :3, :] - o2["pass_trans_logits"][:, :3, :])).item())
    assert max_leak == 0.0, f"Future leakage detected in causal Centipede head: {max_leak}"


def test_interloop_calibrator_invertible_and_scale_equalizing() -> None:
    rng = np.random.default_rng(7)
    H = rng.normal(0.0, 1.0, size=(32, 6, 64)).astype(np.float32)
    H[:, 2, :] *= 0.4
    H[:, 5, :] *= 3.8  # 9.5x scale jump!
    cal = VisitInterLoopCalibrator(n_visits=6, calibrate=True, clip_std=0.0)
    cal.fit(H)
    Hc = cal.transform(H)
    H_inv = cal.inverse_transform(Hc)
    assert np.allclose(H, H_inv, atol=1e-4)
    # Calibrated RMS per visit should all be ~1.0!
    for v in range(6):
        rms_v = float(np.sqrt(np.mean(Hc[:, v, :] ** 2)))
        assert 0.95 <= rms_v <= 1.05


def test_inky_transfer_freezes_shared_head_bit_exact() -> None:
    nb_obs = CentipedeObserver(64, head_mode="chained_causal", d_lat=16, n_visits=6)
    sha0 = hash_module_weights(nb_obs.head)
    rng = np.random.default_rng(11)
    H_inky = rng.normal(0.0, 1.0, size=(16, 6, 48)).astype(np.float32)
    margins = rng.normal(0.0, 1.0, size=(16, 6)).astype(np.float32)
    gt = np.array([i % 2 for i in range(16)], dtype=np.int64)
    targets = build_blc_transition_targets(margins, gt, gt, gt, tau_margin=0.2)
    obs, _, meta = train_inky_adapter_for_frozen_head(H_inky, targets, nb_obs.head, d_lat=16, epochs=3)
    assert meta["shared_head_frozen_verified"] is True
    assert meta["shared_head_sha256_before"] == sha0
    assert meta["shared_head_sha256_after"] == sha0
    assert hash_module_weights(obs.head) == sha0


def test_mam02_rational_witness_and_cpu_dry_run_harness(tmp_path: Path) -> None:
    assert verify_mam02_rational_witness()["exact_rational_witness_verified"] is True
    rec = run_cpu_dry_run_harness(out_path=tmp_path / "cpu_dry_run.json")
    assert rec["gpu_vram_mib"] == 0
    assert rec["torch_cuda_initialized"] is False
    assert rec["base_weight_updates"] == 0
    assert rec["weight_sha256_match"] is True
    assert rec["stock_vs_6coda_max_logit_diff"] == 0.0
    assert rec["synthetic_inky_transfer_check"]["shared_head_frozen_verified"] is True


def test_receipts_scrubbed_of_local_paths_and_secrets() -> None:
    rec_dir = HERE / "receipts"
    if not rec_dir.is_dir():
        return
    pat_path = re.compile(r"(?:[A-Za-z]:\\Users\\|C:\\Users\\|D:\\models\\|D:\\centipede)")
    pat_sec = re.compile(r"(?:hf_[A-Za-z0-9]{20,}|tml-[A-Za-z0-9_\-]{12,})")
    for p in list(rec_dir.rglob("*.json")) + list(HERE.glob("*.md")):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not pat_path.search(txt), f"Unscrubbed local path in {p.name}"
        assert not pat_sec.search(txt), f"Credential leak in {p.name}"
