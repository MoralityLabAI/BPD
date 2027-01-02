"""Deterministic CPU-only verification, seal-ordering, hygiene, and SHA-256 tests for CATERPILLAR-CACHE-02."""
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

from caterpillar_cache_02.bpd_bae_separate import (
    holm_bonferroni,
    paired_root_contrast,
    train_boundary_bae,
)
from caterpillar_cache_02.cohorts import (
    SealedReserveFirewall,
    generate_cf5_fresh_02,
    generate_distillbench_fresh_02,
    generate_mt_kvjson_02,
    verify_distillbench_output,
    verify_mt_kvjson_output,
)
from caterpillar_cache_02.fused_static_gate import FusedStaticLinearGate, FusedStaticMLPGate


def test_preregistration_pins_and_evalmath_blob() -> None:
    pre = json.loads((EXP_ROOT / "PREREGISTRATION.json").read_text(encoding="utf-8"))
    assert pre["experiment_id"] == "CATERPILLAR-CACHE-02"
    assert pre["parent_experiment"]["commit_sha"] == "2bf1f2d138a9fdc25a58a81accc1a72af6f502b4"
    assert pre["checkpoints"]["qwen_100m_q2_ord"]["weights_sha256"] == "26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73"
    assert pre["checkpoints"]["qwen_30m_q2_ord"]["weights_sha256"] == "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180"
    assert pre["checkpoints"]["aleph_s1_500m_scale06"]["parent_sha256"] == "cca5dc2d35a6c2d7eede0fa99f57dd5d00978594de85c433b4dc07c78337b271"

    ep_bytes = (EXP_ROOT / "caterpillar_cache_02" / "evalmath_preflight.py").read_bytes()
    blob_sha1 = hashlib.sha1(f"blob {len(ep_bytes)}\0".encode() + ep_bytes).hexdigest()
    assert blob_sha1 == "bc45006d675378ab963aae42dd3270939e25e150"


def test_fresh_cohorts_disjoint_from_pr491_and_verifiers() -> None:
    cf5 = generate_cf5_fresh_02()
    assert cf5["manifest"]["firewall"]["sealed_reads"] == 0
    assert cf5["manifest"]["splits"]["confirm"]["n_roots"] == 120

    mt = generate_mt_kvjson_02()
    assert mt["manifest"]["firewall"]["sealed_reads"] == 0
    assert mt["manifest"]["splits"]["mt_confirm"]["n_roots"] == 80
    sample_play = mt["splits"]["mt_dev"][0]["plays"]["orig"]
    gold_txt = json.dumps(sample_play["gold_obj"], separators=(",", ":"))
    assert verify_mt_kvjson_output(gold_txt, sample_play)["all_exact"] is True

    db = generate_distillbench_fresh_02()
    assert db["manifest"]["splits"]["db_confirm"]["n_roots"] == 80
    legacy = {
        "solar_array", "clinic_triage", "transit_rail", "civic_grants",
        "harbor_berth", "bakery_chain", "water_meter", "apple_orchard",
        "stadium_gates", "parcel_hub", "wind_turbine", "cold_storage",
        "cryo_manifold", "seismic_array", "lidar_rig", "cleanroom_hvac",
        "subsea_relay", "optical_cavity", "battery_bms", "hydro_dosing",
    }
    fresh_doms = {d for lst in db["manifest"]["fresh_domains"].values() for d in lst}
    assert fresh_doms.isdisjoint(legacy)
    sample_db = db["splits"]["db_fit"][0]
    gold_db = json.dumps({"decision": sample_db["gold_decision"], "reason_code": sample_db["gold_reason_code"], "evidence_ids": []})
    assert verify_distillbench_output(gold_db, sample_db)["strict_pass"] is True

    fw = SealedReserveFirewall()
    for bad in (50010, 64005, 2027900001, 2027950010):
        try:
            fw.check_seed(bad)
            assert False, f"Firewall failed to block {bad}"
        except ValueError:
            pass


def test_fused_static_gates_and_separate_bae_controls() -> None:
    rng = np.random.default_rng(7)
    N, K, H = 40, 4, 64
    h = rng.standard_normal((N, K, H)).astype(np.float32)
    sc = rng.uniform(0.0, 1.0, size=(N, K, 2)).astype(np.float32)
    y = ((h[:, :, 0] + sc[:, :, 0]) > 0.5).astype(int)
    rids = [f"r_{i // 2}" for i in range(N)]

    lin_g, lin_m = FusedStaticLinearGate.fit_from_arrays(h, y, rids, scalars_train_nks=sc)
    mlp_g, mlp_m = FusedStaticMLPGate.fit_from_arrays(h, y, scalars_train_nks=sc, hidden_dim=16, epochs=20)
    assert lin_m["total_params"] == K * (H + 2 + 1)
    assert mlp_m["gate_type"] == "FusedStaticMLPGate"
    lin_g.set_prob_thresholds([0.5] * K)
    mlp_g.set_prob_thresholds([0.5] * K)
    p_lin = lin_g.predict_probs_np(h, sc)
    p_mlp = mlp_g.predict_probs_np(h, sc)
    assert p_lin.shape == (N, K) and p_mlp.shape == (N, K)
    assert isinstance(lin_g.should_reuse_single(0, torch.from_numpy(h[0:1, 0]), torch.from_numpy(sc[0:1, 0])), bool)

    x_seq = rng.standard_normal((24, 4, 128)).astype(np.float32)
    _, m1 = train_boundary_bae(x_seq, shuffle_visits=False, epochs=5, batch_size=12, seed=9)
    _, m2 = train_boundary_bae(x_seq, shuffle_visits=True, epochs=5, batch_size=12, seed=9)
    assert m1["trainable_params"] == m2["trainable_params"]
    assert m1["tokens_exposed"] == m2["tokens_exposed"]

    c = paired_root_contrast([1.0] * 12, [0.5] * 12, n_boot=500)
    assert c["wins"] == 12 and c["sign_p"] < 1e-3
    assert holm_bonferroni([0.01, 0.04, 0.5]) == [0.03, 0.08, 0.5]


def test_receipts_seal_order_hygiene_and_sha256sums() -> None:
    rec_dir = EXP_ROOT / "receipts"
    assert rec_dir.is_dir()

    # 1. Hygiene scan across all committed receipts & markdown docs (no host paths, usernames, or tokens)
    user_tag = Path.home().name
    forbidden = (
        "C:" + "\\Users\\",
        "C:" + "/Users/",
        f"Users\\{user_tag}",
        f"Users/{user_tag}",
        "ghp" + "_",
        "github_" + "pat_",
        "hf" + "_",
    )
    for p_file in list(rec_dir.rglob("*.json")) + list(EXP_ROOT.glob("*.md")):
        txt = p_file.read_text(encoding="utf-8")
        for bad in forbidden:
            assert bad not in txt, f"Leak ({bad}) in {p_file.name}"

    # 2. Verify all 4 track receipts exist and strictly obey freeze-before-confirm seal order
    t1_fr = json.loads((rec_dir / "track1_fused_gates_frozen.json").read_text(encoding="utf-8"))
    t1_cf = json.loads((rec_dir / "track1_qwen_cf5_confirm.json").read_text(encoding="utf-8"))
    assert t1_fr["sealed_reads"] == 0
    assert t1_fr["frozen_utc"] <= t1_cf["evaluated_utc"]
    assert t1_cf["live_cuda_zero_sync_100m_n120"]["FUSED_LINEAR_12v"]["real_cuda_wallclock_speedup"] > 1.4

    t2_fr = json.loads((rec_dir / "track2_mt_gates_frozen.json").read_text(encoding="utf-8"))
    t2_cf = json.loads((rec_dir / "track2_qwen_multitoken_confirm.json").read_text(encoding="utf-8"))
    assert t2_fr["sealed_reads"] == 0
    for ck in ("100M_Q2_ord", "30M_Q2_ord"):
        assert t2_fr["checkpoints"][ck]["frozen_utc"] <= t2_cf["checkpoints"][ck]["evaluated_utc"]
        assert t2_cf["checkpoints"][ck]["n_roots"] == 64

    t3_fr = json.loads((rec_dir / "track3_aleph_gates_frozen.json").read_text(encoding="utf-8"))
    t3_cf = json.loads((rec_dir / "track3_aleph_competent_multitoken.json").read_text(encoding="utf-8"))
    assert t3_fr["sealed_reads"] == 0
    assert t3_fr["frozen_utc"] <= t3_cf["evaluated_utc"]
    assert t3_cf["mrmb_dev_eval_42"]["arms"]["FULL_24v"]["strict_pass"] >= 0.95

    em = json.loads((rec_dir / "evalmath_dev_preflight_summary.json").read_text(encoding="utf-8"))
    assert em["sealed_reads"] == 0 and em["n_independent_dev_roots"] == 100
    assert em["evalmath_script_pinned_sha1"] == "bc45006d675378ab963aae42dd3270939e25e150"

    sep = json.loads((rec_dir / "bpd_vs_bae_separate_audit.json").read_text(encoding="utf-8"))
    assert sep["qwen_cf5_fresh_02"] is not None and sep["aleph_competent_02"] is not None

    master = json.loads((rec_dir / "reproducible_receipt.json").read_text(encoding="utf-8"))
    assert master["clean_room_and_accounting"]["clean_room"] is True
    assert master["seal_order_audit"]["all_freezes_precede_evaluations"] is True

    # 3. SHA256SUMS.txt full integrity verification
    sums_path = EXP_ROOT / "SHA256SUMS.txt"
    assert sums_path.is_file()
    rows = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 20
    for ln in rows:
        expected_hex, rel = ln.split("  ", 1)
        actual_hex = hashlib.sha256((EXP_ROOT / rel).read_bytes()).hexdigest()
        assert actual_hex == expected_hex, f"SHA-256 mismatch on {rel}"
