"""Regression tests for TRIAD-LOOP-01 Track 2 (HUG-TSD-BPD-01) and BPD-CODA-01 receipts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _verify_embedded_sha(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    expected = data.pop("sha256")
    actual = hashlib.sha256(json.dumps(data, sort_keys=True).encode("utf-8")).hexdigest()
    assert actual == expected, f"SHA-256 mismatch in {path.name}"
    return data


def test_conflict_atlas_and_self_solutions():
    atlas = _verify_embedded_sha(ROOT / "conflict_atlas.json")
    assert atlas["schema"] == "triad_loop_01.huginn_conflict_atlas.v1"
    boot = atlas["recinterp_npu_bootstrap"]
    assert boot["stage2_theta"]["exact_anchor_passed"] is True
    assert boot["stage2_theta"]["zero_delta_max_abs"] == 0.0
    assert boot["stage1_embedder"]["train40_family_centroid_acc"] == 1.0
    for blk in ("core_block_0", "core_block_1", "core_block_2", "core_block_3"):
        assert atlas["conflict_atlas"]["per_core_block_conflict_atlas"][blk]["conflict_fraction_cos_lt_0"] == 1.0
    rows = [json.loads(l) for l in (ROOT / "huginn_r32_self_solutions.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 64
    splits = {r["split"] for r in rows}
    assert splits == {"train", "dev", "holdout"}


def test_adapter_tournament_and_ws_spectrum():
    tourn = _verify_embedded_sha(ROOT / "adapter_tournament.json")
    assert tourn["schema"] == "triad_loop_01.hug_tsd_bpd_01.v1"
    arms = tourn["arms"]
    for key in ("BASE_FROZEN", "DEPTH_TSD_TIED_LORA", "WS_CARRY_BPD_LORA", "VISIT_DECOUPLED_BPD_LORA", "TIED_RANDOM_LORA_CTRL"):
        assert key in arms

    # Depth-TSD r=8 beats frozen r=8 (8.3%) on both seeds
    base_r8 = arms["BASE_FROZEN"]["r8_noise"]["accuracy"]
    for seed_run in arms["DEPTH_TSD_TIED_LORA"]:
        assert seed_run["holdout_r8"]["accuracy"] > base_r8

    # Visit-decoupled achieves orthogonal early/late subspaces & asymmetric HUG-CAL-02 ablation
    for seed_run in arms["VISIT_DECOUPLED_BPD_LORA"]:
        assert abs(seed_run["loop_cos_mean"]) < 0.02
        abl = seed_run["hug_cal_02_ablation"]
        assert abl["ablate_late_kl"] > 20.0 * abl["ablate_early_kl"]

    ws = _verify_embedded_sha(ROOT / "ws_spectrum_post_train.json")
    assert ws["base_frozen"]["count_gt_100"] == 0
    s42 = next(x for x in ws["post_train_seeds"] if x["seed"] == 42)
    assert s42["carry_audit"]["loopscope03_r32_all_finite"] is True
    assert s42["carry_audit"]["continuous_compute_vs_noise_kl"]["r8"] > 0.1

    dg = _verify_embedded_sha(ROOT / "dg_dr_01_audit.json")
    assert dg["ws_carry_seeds"][0]["dg_dr_01_readout_dissociation"]["r8_vs_r32"]["D_directional_gold_to_wrong"] == 0.0


def test_bpd_coda_01_receipt_and_manifest():
    coda = _verify_embedded_sha(ROOT / "bpd_coda_01_results.json")
    assert coda["schema"] == "triad_loop_01.bpd_coda_01.v1"
    manifest = json.loads((ROOT / "SHA256SUMS.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["files"].items():
        actual = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert actual == expected, f"Manifest hash mismatch for {rel}"
