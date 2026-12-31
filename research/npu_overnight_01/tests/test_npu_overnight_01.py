"""CPU-only verification tests for NPU-OVERNIGHT-01 (0 MiB GPU VRAM, 0 NPU contention)."""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from centibeige_foundry import BLC_CLASSES, DEFAULT_EBR_477_PT, ShardAccumulator
from datagoblin_qual import classify_generation_status, mcnemar_exact
from ebr_posgate_adapter import QualifiedPosScalarEBRGate, load_qualified_pos_scalar_ebr
from env_providers import ENV_FAMILIES, MultiEnvTrajectoryStream
from guards import (
    MemoryDiskWatchdog,
    OOMGuardTriggered,
    SealedReserveFirewall,
    SealedReserveViolationError,
    assert_no_local_paths,
    assert_zero_gpu_usage,
    scrub_local_paths_str,
)
from npu_dispatcher import choose_next_track
from wire_68b_adapter import (
    WIRE_FRAME_68B_BYTES,
    WIRE_FRAME_68B_DIM,
    extract_sidecar_only_6,
    fit_wire68b_codec_train_only,
    pack_68b,
    unpack_68b,
)


def test_zero_gpu_contract() -> None:
    res = assert_zero_gpu_usage(check_nvidia_smi=False)
    assert res["cuda_available"] is False
    assert res["cuda_initialized"] is False
    assert res["discrete_gpu_vram_mib"] == 0.0


def test_sealed_reserve_firewall_blocks_all_reserves(tmp_path: Path) -> None:
    fw = SealedReserveFirewall()
    for bad in (
        "sealed_500_PRIVATE.jsonl",
        "confirmation.jsonl",
        "gm_eval_24_SEALED.json",
        "nb_ebr_pt_01_sealed_confirm_64.json",
        "blc17_72world_reserve.json",
    ):
        p = tmp_path / bad
        p.write_text("{}\n", encoding="utf-8")
        with pytest.raises(SealedReserveViolationError):
            fw.assert_path_allowed(p, role="test")
    with pytest.raises(SealedReserveViolationError):
        fw.assert_seed_allowed(64050, root_id="bad_seed", split="train")
    with pytest.raises(SealedReserveViolationError):
        fw.assert_seed_allowed(1170050, root_id="bad_band", split="train")
    fw.assert_seed_allowed(2027000042, root_id="NP01_SC_R000042", split="foundry_stream")


def test_bpd_474_wire_68b_pythagoras_and_roundtrip() -> None:
    rng = np.random.default_rng(42)
    H_tr = rng.standard_normal((120, 6, 128)).astype(np.float64)
    H_te = rng.standard_normal((24, 6, 128)).astype(np.float64)
    codec = fit_wire68b_codec_train_only(H_tr, d_patch=32, seed=7)

    ns64, nr64 = codec.encode_exact_fp64_sidecar(H_te)
    # Verify exact Pythagoras identity against direct reconstruction
    for v in range(6):
        pi = 0 if v < 3 else 1
        hc = (H_te[:, v, :] - codec.visit_mu[v]) / codec.visit_norm_rms[v]
        W = codec.pass_bases[pi]
        recon = (hc @ W) @ W.T
        ns_ref = np.linalg.norm(hc, axis=-1)
        nr_ref = np.linalg.norm(hc - recon, axis=-1)
        assert float(np.max(np.abs(ns64[:, v] - ns_ref))) < 1e-11
        assert float(np.max(np.abs(nr64[:, v] - nr_ref))) < 1e-11

    f68 = codec.encode_all_visits_68b(H_te.astype(np.float32))
    assert f68.shape == (24, 6, WIRE_FRAME_68B_DIM)
    raw = pack_68b(f68[..., :32], f68[..., 32:34])
    assert len(raw) == 24 * 6 * WIRE_FRAME_68B_BYTES
    zw, sc = unpack_68b(raw, (24, 6))
    assert np.array_equal(zw, f68[..., :32])
    assert np.array_equal(sc, f68[..., 32:34])
    sc6 = extract_sidecar_only_6(sc)
    assert sc6.shape == (24, 6) and np.all(np.isfinite(sc6))


def test_bpd_477_pos_scalar_ebr_gate_strictly_positive() -> None:
    mod = QualifiedPosScalarEBRGate(d_model=64, d_energy=32, num_steps=3)
    with torch.no_grad():
        mod.gamma_gate.fill_(-5.0)
        assert 0.0 < mod.effective_gate_scalar() < 1.0
        mod.gamma_gate.fill_(0.0)
        assert 0.0 < mod.effective_gate_scalar() < 1.0
        mod.gamma_gate.fill_(1.5)
        assert 0.0 < mod.effective_gate_scalar() < 1.0
    h1 = torch.randn(2, 5, 64)
    hm = torch.randn(2, 5, 64)
    hp, st = mod(h1, hm, disable_gate=False)
    assert hp.shape == h1.shape
    assert torch.all(st["rel_delta_h"] > 0.0)

    # Also verify real BPD #477 checkpoint loads cleanly if present on host
    if DEFAULT_EBR_477_PT.is_file():
        fw = SealedReserveFirewall()
        real_mod, meta = load_qualified_pos_scalar_ebr(DEFAULT_EBR_477_PT, firewall=fw)
        assert meta["gate_mode"] == "pos_scalar"
        assert 0.0 < meta["effective_gate_scalar"] < 1.0
        assert meta["frac_negative_channels"] == 0.0
        assert real_mod.d_model == 3072


def test_weighted_75_25_deficit_scheduler() -> None:
    npu_a = 0.0
    npu_b = 0.0
    for _ in range(40):
        tr, q = choose_next_track(
            npu_sec_a=npu_a,
            npu_sec_b=npu_b,
            target_weight_a=0.75,
            track_b_has_work=True,
            remaining_wall_sec=36000.0,
            slice_sec_a=1080.0,
            slice_sec_b=360.0,
        )
        if tr == "A":
            npu_a += q
        else:
            npu_b += q
    share_a = npu_a / (npu_a + npu_b)
    assert 0.72 <= share_a <= 0.78, f"Unexpected share_a={share_a:.4f}"


def test_datagoblin_truncation_and_oom_classification() -> None:
    c_pass = classify_generation_status(passed=True, finish_reason="stop")
    assert c_pass["status"] == "PASS"

    c_trunc = classify_generation_status(passed=False, finish_reason="length", raw_text="<think>reasoning...")
    assert c_trunc["status"] == "TRUNCATED_AT_CAP"
    assert c_trunc["truncated_at_cap"] is True
    assert c_trunc["truncated_inside_think"] is True

    c_tool = classify_generation_status(passed=False, finish_reason="stop", tool_budget_exhausted=True)
    assert c_tool["status"] == "TOOL_BUDGET_EXHAUSTED"

    c_oom = classify_generation_status(passed=False, finish_reason="oom_guard", oom_guarded=True)
    assert c_oom["status"] == "OOM_GUARD_ABORT"

    c_fail = classify_generation_status(passed=False, finish_reason="stop")
    assert c_fail["status"] == "FAIL_CLEAN"

    mc = mcnemar_exact([False, False, True, False], [True, True, True, False])
    assert mc["wins"] == 2 and mc["losses"] == 0 and mc["delta_pp"] == 50.0


def test_shard_accumulator_separate_counters_and_atomic_flush(tmp_path: Path) -> None:
    acc = ShardAccumulator(shard_dir=tmp_path / "shards", raw_audit_dir=tmp_path / "raw")
    for i, arm in enumerate(("vanilla_control", "ebr_pos_scalar_477")):
        L = 16
        acc.add_trajectory(
            tok_ids=np.arange(L, dtype=np.int32),
            dec_pos=10,
            wire_68b=np.zeros((L, 6, 34), dtype=np.float16),
            delta_norm_5=np.ones((L, 5), dtype=np.float16),
            traj_meta={
                "env_family": "stagecraft",
                "subfamily": "N1_repealed_protocol",
                "root_id": f"R_{i}",
                "seed": 2027000001 + i,
                "variant": "orig_sat",
                "prompt_sha256": "a" * 64,
                "verifier_id": "test",
                "arm": arm,
                "has_causal_label": arm == "ebr_pos_scalar_477",
                "causal_delta_margin": 0.5 if arm == "ebr_pos_scalar_477" else 0.0,
                "causal_verdict_flip": False,
                "coda_top1_ids": [1] * 6,
                "coda_top1_probs": [0.9] * 6,
                "coda_top12_margins": [2.0] * 6,
                "coda_neg_entropies": [-0.2] * 6,
                "coda_target_margins": [2.0] * 6,
                "sidecar_only_6": [0.1] * 6,
                "verified_pass0": True,
                "verified_pass1": True,
                "transition_class": BLC_CLASSES[1],
            },
        )
    meta = acc.flush(
        pins={"xdna2_npu_runtime": {"npu_format": "xdna2_deli_q4_1_v1", "manifest_sha256": "b" * 64}},
        codec_sha256="c" * 64,
        ebr_meta={"checkpoint_sha256": "d" * 64, "effective_gate_scalar": 0.5},
    )
    assert meta is not None
    c = meta["counts"]
    assert c["source_tokens"] == 32
    assert c["complete_visits"] == 32 * 6
    assert c["wire_patches_68b"] == 32 * 6
    assert c["equiv_256d_patches"] == 32 * 6 * 12
    assert c["causal_labels"] == 1
    assert c["vanilla_trajectories"] == 1
    assert c["ebr_trajectories"] == 1


def test_path_hygiene_scrubbing_and_oom_watchdog(tmp_path: Path) -> None:
    s = scrub_local_paths_str(r"loaded C:\Users\alice\secret\file.pt and /home/bob/data")
    assert_no_local_paths(s)
    wd = MemoryDiskWatchdog(shard_dir=tmp_path, min_ram_headroom_gb=1e6)
    with pytest.raises(OOMGuardTriggered):
        wd.check_ram_and_adapt(4)


def test_all_six_env_providers_nonsealed_batches() -> None:
    fw = SealedReserveFirewall()
    stream = MultiEnvTrajectoryStream(fw)
    seen = set()
    for _ in range(len(ENV_FAMILIES)):
        env_name, tasks = stream.next_env_batch(2)
        assert len(tasks) == 2
        seen.add(env_name)
    assert seen == set(ENV_FAMILIES)
    assert fw.summary()["sealed_reserve_reads"] == 0
