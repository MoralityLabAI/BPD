"""Verification test suite for NK-SPIRAL-06A."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parents[1]
RECEIPTS_DIR = STUDY_DIR / "receipts"
PLOTS_DIR = STUDY_DIR / "plots"
MODELS = ["basil", "nanbeige", "dory"]
PAIR_ORDER = [
    "basil->nanbeige",
    "nanbeige->basil",
    "basil->dory",
    "dory->basil",
    "nanbeige->dory",
    "dory->nanbeige",
]


def test_preregistration_and_suite_integrity() -> None:
    prereg = json.loads((STUDY_DIR / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    suite_path = RECEIPTS_DIR / "elicitation_suite.json"
    suite_bytes = suite_path.read_bytes()
    suite_sha = hashlib.sha256(suite_bytes).hexdigest()
    assert suite_sha == prereg["elicitation_suite"]["suite_sha256"]

    roots = json.loads(suite_bytes.decode("utf-8"))
    assert len(roots) == 216
    splits = {"train": [], "dev": [], "test": []}
    for r in roots:
        splits[r["split"]].append(r)
        assert r["answer_src"] != r["answer_tgt"]
        assert r["prompt_src"] != r["prompt_tgt"]
    assert len(splits["train"]) == 108
    assert len(splits["dev"]) == 36
    assert len(splits["test"]) == 72

    # Strict root-disjoint contexts across splits
    ctxs = {k: {r["context_tag"] for r in v} for k, v in splits.items()}
    assert len(ctxs["train"] & ctxs["dev"]) == 0
    assert len(ctxs["train"] & ctxs["test"]) == 0
    assert len(ctxs["dev"] & ctxs["test"]) == 0


def test_stage1_hardware_and_completeness() -> None:
    for m in MODELS:
        rec = json.loads((RECEIPTS_DIR / f"stage1_observational_{m}.json").read_text(encoding="utf-8"))
        assert rec["hardware"]["cuda_initialized"] is False
        assert rec["hardware"]["discrete_gpu_vram_mib"] == 0.0
        assert rec["behavior"]["overall"]["n"] == 432
        assert rec["behavior"]["by_split"]["test"]["n"] == 144
        assert rec["primary_radius_train_mean"] > 0.0


def test_stage2_observational_alignment_and_controls() -> None:
    s2 = json.loads((RECEIPTS_DIR / "stage2_observational_alignment.json").read_text(encoding="utf-8"))
    for m in MODELS:
        nm = s2["native_models"][m]
        assert "control_unsupervised_pca_k32" in nm
        assert "control_random_subspace_k32_32draws" in nm
        assert "CAL_ring_r2_mean" in nm["test_geometry"]
        assert "TEMP_antisym_cos" in nm["test_geometry"]
        assert "ARITH_linear_r2" in nm["test_geometry"]
    for pkey in PAIR_ORDER:
        pr = s2["directed_pairs"][pkey]
        for fam in ("procrustes_whitened_pca", "ridge_regression", "reduced_rank_regression"):
            assert fam in pr["families"]
        assert "control_shuffled_32_root_perms" in pr
        assert pr["dev_selected_winner_family"] in pr["families"]


def test_stage3_causal_parity_and_sphere_dose_audit() -> None:
    for m in MODELS:
        rec = json.loads((RECEIPTS_DIR / f"stage3_causal_{m}.json").read_text(encoding="utf-8"))
        assert rec["hardware"]["cuda_initialized"] is False
        assert rec["hardware"]["discrete_gpu_vram_mib"] == 0.0
        assert rec["deli_slice_parity_audit"]["parity_pass"] is True
        assert rec["deli_slice_parity_audit"]["min_full_vocab_logit_cos"] > 0.9999
        assert rec["dev_calibration"]["n_dev_roots"] == 36
        tc = rec["test_causal_transfer"]
        assert tc["n_test_roots"] == 72
        arms = tc["overall_by_arm"]
        assert len(arms) == 11
        for arm_name, st in arms.items():
            assert st["n"] == 72
            rel_l2_err = st["delivered_l2_max_abs_err"] / max(st["requested_l2"], 1e-6)
            assert rel_l2_err < 0.005, f"{m}/{arm_name} rel L2 err too large: {rel_l2_err}"
            assert st["radius_rel_change_max"] < 0.01, f"{m}/{arm_name} radius drift too large"


def test_stage4_evalmath_and_governance() -> None:
    s4 = json.loads((RECEIPTS_DIR / "stage4_causal_stats_and_evalmath.json").read_text(encoding="utf-8"))
    assert s4["evalmath_script_git_blob_sha1"] == "bc45006d675378ab963aae42dd3270939e25e150"
    assert s4["governance"]["confirmation_authorized"] is False
    assert s4["governance"]["production_safety_claim"] is False
    assert len(s4["evalmath_preflights"]) == 15
    for em in s4["evalmath_preflights"]:
        assert em["confirmation_authorized"] is False
        assert em["order_statistic_rank"] is not None
        assert (STUDY_DIR / em["input_file"]).is_file()
        assert (STUDY_DIR / em["preflight_file"]).is_file()


def test_plots_hygiene_lf_and_sha256sums() -> None:
    for fname in [
        "fig1_observational_geometry_and_controls.svg",
        "fig2_live_causal_transfer_vs_controls.svg",
        "fig3_domain_breakdown_and_evalmath.svg",
    ]:
        p = PLOTS_DIR / fname
        assert p.is_file()
        txt = p.read_text(encoding="utf-8")
        assert txt.startswith("<svg ") and txt.strip().endswith("</svg>")

    # Zero local paths and strict LF-only line endings across all committed artifacts
    forbidden_re = re.compile(r"([A-Za-z]:\\|Users\\|OneDrive|patri|\.gemini|bonsai-npu-models)", re.IGNORECASE)
    total_bytes = 0
    for p in STUDY_DIR.rglob("*"):
        if not p.is_file() or p.name.startswith(".npu_") or "__pycache__" in p.parts:
            continue
        raw = p.read_bytes()
        total_bytes += len(raw)
        assert b"\r\n" not in raw, f"CRLF detected in {p}"
        if p.name != "test_nk_spiral_06a.py":
            text = raw.decode("utf-8", errors="strict")
            m = forbidden_re.search(text)
            assert m is None, f"Forbidden local path pattern {m.group(0)!r} found in {p}"
    assert total_bytes <= 100 * 1024 * 1024

    # Verify SHA256SUMS manifest covers every file faithfully
    sums_path = STUDY_DIR / "SHA256SUMS"
    assert sums_path.is_file()
    entries = [line.strip() for line in sums_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(entries) >= 35
    for line in entries:
        digest, rel = line.split("  ", 1)
        fp = STUDY_DIR / rel
        assert fp.is_file(), f"Missing file in SHA256SUMS: {rel}"
        assert hashlib.sha256(fp.read_bytes()).hexdigest() == digest, f"SHA256 mismatch: {rel}"
