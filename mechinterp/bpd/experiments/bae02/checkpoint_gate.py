#!/usr/bin/env python3
"""BAE-02 Checkpoint Hash Gate, LSA Schedule Contracts & Lease Guard.

Enforces exact SHA-256, byte-size, config, manifest, and LSA schedule-fingerprint
verification for the three frozen BAE-02 tournament arms:
  - `stock_qwen08b`: Qwen/Qwen3.5-0.8B @ 2fc06364 (24v, adjacent-layer probes)
  - `30m_q1_ord`:    QWEN-GIMME-02 banked 30M Q1 flat (44v, step 610, 29,988,864 pos)
  - `30m_q2_ord`:    QWEN-GIMME-02 matched 30M Q2 nested (44v, step 610, 29,988,864 pos)

Hard fail-closed invariants:
  1. Never substitutes a nearby checkpoint with a different hash (e.g., rejects
     Qwen3.5-0.8B-Base-HF SHA-256 `c2b1e5a1...`).
  2. Tags `30m_q2_ord` vs `30m_q1_ord` as `UNCONFOUNDED_MATCHED_30M_POST_TRAINING`,
     and any `stock_qwen08b` vs looped arm contrast as
     `CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING`.
  3. Full extraction / tournament execution refuses to run (exit code 2) without
     all 3 verified safetensors AND an explicit `--lease-approved <LEASE_ID>`.
  4. Records exact A100 Run-1/Run-2 export custody (Google Drive paths, parent hashes,
     and pinned DataGoblin commit `af53fb3f`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BAE02_DIR = Path(__file__).resolve().parent
CUSTODY_OUT_DEFAULT = BAE02_DIR / "receipts" / "custody" / "checkpoint_custody_and_pins.json"

DATAGOBLIN_PIN_COMMIT = "af53fb3ff549e753a115a687f8c36dee51268d66"
BASE_MODEL_REPO = "Qwen/Qwen3.5-0.8B"
BASE_MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"

STAGE_BLOCKS_24L: dict[str, tuple[int, ...]] = {
    "P4": (0, 1, 2, 3),
    "A4": (4, 5, 6, 7),
    "B4": (8, 9, 10, 11),
    "M4": (12, 13, 14, 15),
    "C8": (16, 17, 18, 19, 20, 21, 22, 23),
}

CANONICAL_LAYER_TYPES_24L: tuple[str, ...] = tuple(
    "full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(24)
)


@dataclass(frozen=True)
class PinnedCheckpointSpec:
    arm_key: str
    display_name: str
    schedule_arm: str  # "Q0", "Q1", "Q2"
    lsa_word: str
    d_in: int
    d_out: int
    num_physical_layers: int
    num_visits: int
    linear_visits: int
    full_visits: int
    schedule_fingerprint: str
    weights_bytes: int
    weights_sha256: str
    expected_num_tensors: int | None
    steps_completed: int
    cumulative_positions: int
    stage_forward_positions: int
    stage_supervised_tokens: int
    parent_checkpoint: str | None
    parent_sha256: str | None
    source_receipt: str
    origin_artifact_uri: str
    primary_probe_visits: tuple[int, ...]
    primary_probe_physical_layers: tuple[int, ...]
    primary_probe_mode: str
    alt_probe_visits: tuple[int, ...]
    post_training_exposure_tag: str
    weights_format: str


def build_qwen35_24l_schedule(arm: str) -> dict[str, Any]:
    """Build canonical Qwen3.5-0.8B 24L Q0/Q1/Q2 schedule matching DataGoblin schedules.py."""
    arm_key = arm.upper().strip()
    if arm_key == "Q0":
        d_in, d_out = 1, 1
        segments = [
            ("P4", "prelude", 1, 1),
            ("A4", "inner_core", 1, 1),
            ("B4", "slow_integrator", 1, 1),
            ("M4", "metacoda", 1, 1),
            ("C8", "terminal_coda", 1, 1),
        ]
        lsa_word = "P4 A4 B4 M4 C8"
    elif arm_key == "Q1":
        d_in, d_out = 2, 2
        segments = [("P4", "prelude", 1, 1)]
        for a_idx in range(1, 5):
            segments.append(("A4", "inner_core", a_idx, 1))
        for b_idx in range(1, 3):
            segments.append(("B4", "slow_integrator", 1, b_idx))
        for m_idx in range(1, 3):
            segments.append(("M4", "metacoda", 1, m_idx))
        segments.append(("C8", "terminal_coda", 1, 1))
        lsa_word = "P4 A4^4 B4^2 M4^2 C8"
    elif arm_key == "Q2":
        d_in, d_out = 2, 2
        segments = [("P4", "prelude", 1, 1)]
        for out_idx in range(1, 3):
            for in_idx in range(1, 3):
                segments.append(("A4", "inner_core", in_idx, out_idx))
            segments.append(("B4", "slow_integrator", 2, out_idx))
            segments.append(("M4", "metacoda", 2, out_idx))
        segments.append(("C8", "terminal_coda", 1, 1))
        lsa_word = "P4 ((A4)^2 B4 M4)^2 C8"
    else:
        raise ValueError(f"Unsupported schedule arm: {arm!r}")

    physical_order: list[int] = []
    metacoda_exits: list[int] = []
    stage_tags: list[str] = []
    visit_idx = 0
    for st, role, _, _ in segments:
        blocks = STAGE_BLOCKS_24L[st]
        for pos, phys_idx in enumerate(blocks):
            physical_order.append(phys_idx)
            stage_tags.append(st)
            if role == "metacoda" and pos == len(blocks) - 1:
                metacoda_exits.append(visit_idx)
            visit_idx += 1

    layer_types = [CANONICAL_LAYER_TYPES_24L[i] for i in physical_order]
    counts = Counter(physical_order)
    fp_payload = json.dumps(
        {
            "arm": arm_key,
            "d_in": d_in,
            "d_out": d_out,
            "num_layers": 24,
            "profile": "0.8b_24l",
            "physical_order": physical_order,
            "layer_types": layer_types,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    fingerprint = hashlib.sha256(fp_payload).hexdigest()

    return {
        "arm": arm_key,
        "lsa_word": lsa_word,
        "d_in": d_in,
        "d_out": d_out,
        "num_physical_layers": 24,
        "num_visits": len(physical_order),
        "linear_visits": sum(1 for lt in layer_types if lt == "linear_attention"),
        "full_visits": sum(1 for lt in layer_types if lt == "full_attention"),
        "physical_order": physical_order,
        "stage_tags": stage_tags,
        "physical_visit_counts": {str(i): counts[i] for i in range(24)},
        "metacoda_exit_visits": metacoda_exits,
        "fingerprint": fingerprint,
    }


_SCHED_Q0 = build_qwen35_24l_schedule("Q0")
_SCHED_Q1 = build_qwen35_24l_schedule("Q1")
_SCHED_Q2 = build_qwen35_24l_schedule("Q2")

PINNED_CHECKPOINTS: dict[str, PinnedCheckpointSpec] = {
    "stock_qwen08b": PinnedCheckpointSpec(
        arm_key="stock_qwen08b",
        display_name="Stock Qwen3.5-0.8B (24v)",
        schedule_arm="Q0",
        lsa_word=_SCHED_Q0["lsa_word"],
        d_in=1,
        d_out=1,
        num_physical_layers=24,
        num_visits=24,
        linear_visits=18,
        full_visits=6,
        schedule_fingerprint=_SCHED_Q0["fingerprint"],
        weights_bytes=1746942600,
        weights_sha256="04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
        expected_num_tensors=None,
        steps_completed=0,
        cumulative_positions=0,
        stage_forward_positions=0,
        stage_supervised_tokens=0,
        parent_checkpoint=None,
        parent_sha256=None,
        source_receipt=f"hf:{BASE_MODEL_REPO}@{BASE_MODEL_REVISION}",
        origin_artifact_uri=f"https://huggingface.co/{BASE_MODEL_REPO}/resolve/{BASE_MODEL_REVISION}/model.safetensors-00001-of-00001.safetensors",
        primary_probe_visits=(12, 13, 14, 15),
        primary_probe_physical_layers=(12, 13, 14, 15),
        primary_probe_mode="adjacent_layers_m4",
        alt_probe_visits=(20, 21, 22, 23),
        post_training_exposure_tag="STOCK_ZERO_GIMME_SFT",
        weights_format="bf16_multimodal_safetensors",
    ),
    "30m_q1_ord": PinnedCheckpointSpec(
        arm_key="30m_q1_ord",
        display_name="Gimme-0.8B 30M Q1 Flat (44v)",
        schedule_arm="Q1",
        lsa_word=_SCHED_Q1["lsa_word"],
        d_in=2,
        d_out=2,
        num_physical_layers=24,
        num_visits=44,
        linear_visits=33,
        full_visits=11,
        schedule_fingerprint=_SCHED_Q1["fingerprint"],
        weights_bytes=1504827520,
        weights_sha256="00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d",
        expected_num_tensors=320,
        steps_completed=610,
        cumulative_positions=29988864,
        stage_forward_positions=19988480,
        stage_supervised_tokens=6267303,
        parent_checkpoint="Q1_step305",
        parent_sha256="d75bcd8df9bbefdbe4d50259d057a9dd2260a0ba78a83c3c884878b8b5d39a3f",
        source_receipt=f"MoralityLabAI/DataGoblin@{DATAGOBLIN_PIN_COMMIT}:Gimme/qwen_gimme_ebr_01/receipts/BANKED_COST_BASELINE.json",
        origin_artifact_uri="gdrive://MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/Q1_ord_step610/model.safetensors",
        primary_probe_visits=(19, 27, 31, 35),
        primary_probe_physical_layers=(7, 11, 15, 15),
        primary_probe_mode="role_matched_a4_b4_m4_m4",
        alt_probe_visits=(19, 27, 31, 35),
        post_training_exposure_tag="MATCHED_30M_GIMME_ORD_SFT",
        weights_format="bf16_text_only_tied_safetensors",
    ),
    "30m_q2_ord": PinnedCheckpointSpec(
        arm_key="30m_q2_ord",
        display_name="Gimme-0.8B 30M Q2 Nested (44v)",
        schedule_arm="Q2",
        lsa_word=_SCHED_Q2["lsa_word"],
        d_in=2,
        d_out=2,
        num_physical_layers=24,
        num_visits=44,
        linear_visits=33,
        full_visits=11,
        schedule_fingerprint=_SCHED_Q2["fingerprint"],
        weights_bytes=1504827520,
        weights_sha256="947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
        expected_num_tensors=320,
        steps_completed=610,
        cumulative_positions=29988864,
        stage_forward_positions=19988480,
        stage_supervised_tokens=6267303,
        parent_checkpoint="Q2_step305",
        parent_sha256="0a784e2113176963c00cb026d5eae75af64f8c2449b5677df33eaa014d6a1e44",
        source_receipt=f"MoralityLabAI/DataGoblin@{DATAGOBLIN_PIN_COMMIT}:Gimme/qwen_gimme_ebr_01/receipts/PARENT_VERIFICATION_RECEIPT.json",
        origin_artifact_uri="gdrive://MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/Q2_ord_step610/model.safetensors",
        primary_probe_visits=(11, 15, 19, 35),
        primary_probe_physical_layers=(7, 11, 15, 15),
        primary_probe_mode="role_matched_a4_b4_m4_m4",
        alt_probe_visits=(19, 27, 31, 35),
        post_training_exposure_tag="MATCHED_30M_GIMME_ORD_SFT",
        weights_format="bf16_text_only_tied_safetensors",
    ),
}

# Known non-matching nearby checkpoints explicitly blocked by the hash gate.
BLOCKED_NEARBY_CHECKPOINTS: tuple[dict[str, Any], ...] = (
    {
        "label": "Qwen3.5-0.8B-Base-HF",
        "bytes": 1746942600,
        "sha256": "c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c",
        "reason": "Base model hash differs from pinned Qwen/Qwen3.5-0.8B@2fc06364 (04b1c301...); never substitute.",
    },
    {
        "label": "100M_Q1_ord (60M cumulative positions)",
        "bytes": 1504827520,
        "sha256": "8883a29dfbd05607702ab77e48a2b9adccc691cf83d7a37d0af0e6beae5073b8",
        "reason": "Stage-2 60M checkpoint (+15% specialist lane); distinct from primary 30M Q1_ord baseline.",
    },
    {
        "label": "100M_Q2_ord (60M cumulative positions)",
        "bytes": 1504827520,
        "sha256": "26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73",
        "reason": "Stage-2 60M checkpoint (+15% specialist lane); distinct from primary 30M Q2_ord comparison arm.",
    },
)

# Full A100 Run-1 / Run-2 custody lineage recovered from DataGoblin@af53fb3f receipts.
GIMME_ANCESTRY_LEDGER: dict[str, Any] = {
    "round1_10m_run": {
        "program": "QWEN-GIMME-01",
        "hardware": "NVIDIA A100-SXM4-80GB (cuda, adamw_bf16_kahan, xla_delta_rule=True)",
        "seed": 20261223,
        "wall_seconds": 21554.26,
        "default_drive_dir": "gdrive://MyDrive/qwen_gimme_01_tpu_artifacts",
        "naming_note": "Retained default TPU runbook folder name while executing on Colab A100.",
        "source_receipt": f"MoralityLabAI/DataGoblin@{DATAGOBLIN_PIN_COMMIT}:Gimme/qwen_gimme_01/receipts/colab_a100_10m/run_summary.json",
        "checkpoints": {
            "10M/Q0": {"steps": 305, "bytes": 1504827520, "sha256": "ffdc4cc0ea845e14442947b8078b55d169e711b5882c7397c079f23981e4bd4b"},
            "10M/Q1": {"steps": 305, "bytes": 1504827520, "sha256": "d75bcd8df9bbefdbe4d50259d057a9dd2260a0ba78a83c3c884878b8b5d39a3f"},
            "10M/Q2": {"steps": 305, "bytes": 1504827520, "sha256": "0a784e2113176963c00cb026d5eae75af64f8c2449b5677df33eaa014d6a1e44"},
        },
    },
    "round2_30m_100m_run": {
        "program": "QWEN-GIMME-02",
        "hardware": "NVIDIA A100-SXM4-80GB (same held 24h Colab allocation)",
        "wall_hours": 2.388,
        "default_drive_dir": "gdrive://MyDrive/qwen_gimme_02_artifacts",
        "source_receipt": f"MoralityLabAI/DataGoblin@{DATAGOBLIN_PIN_COMMIT}:Gimme/qwen_gimme_02/receipts/colab_a100_r2/r2_master_summary.json",
        "checkpoints_30m": {
            "30M/Q1_ord": {"steps": 610, "pos": 29988864, "bytes": 1504827520, "rel_dir": "checkpoints/30M/Q1_ord_step610", "sha256": "00f03ac87a0ed24af7caa79a7163013e87542a2302e49fd6c8e470361fbd7f3d"},
            "30M/Q2_ord": {"steps": 610, "pos": 29988864, "bytes": 1504827520, "rel_dir": "checkpoints/30M/Q2_ord_step610", "sha256": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180"},
            "30M/Q1_bpd": {"steps": 610, "pos": 29988864, "bytes": 1504827520, "rel_dir": "checkpoints/30M/Q1_bpd_step610", "sha256": "c66ecab37b85f2f067fb8c230e9d32123bb4100d673615a82fa80522759de62e"},
            "30M/Q2_bpd": {"steps": 610, "pos": 29988864, "bytes": 1504827520, "rel_dir": "checkpoints/30M/Q2_bpd_step610", "sha256": "2a34617ad605fb40f8d650ffcfed67f71682a4d8fbf41d931fa05eaab42bb3ff"},
            "30M/Q1_shuf": {"steps": 610, "pos": 29988864, "bytes": 1504827520, "rel_dir": "checkpoints/30M/Q1_shuf_step610", "sha256": "2744c6ce7e270f5aa60e182550cd59052172863aded20cb15a1d7f419f3c483f"},
            "30M/Q2_shuf": {"steps": 610, "pos": 29988864, "bytes": 1504827520, "rel_dir": "checkpoints/30M/Q2_shuf_step610", "sha256": "9c0d74da21accc2c5cbbfe788678fc3cb335bcb29f422308c33ca020d457c539"},
        },
        "checkpoints_100m": {
            "100M/Q1_ord": {"steps": 916, "pos": 60004352, "bytes": 1504827520, "rel_dir": "checkpoints/100M/Q1_ord_step916", "sha256": "8883a29dfbd05607702ab77e48a2b9adccc691cf83d7a37d0af0e6beae5073b8"},
            "100M/Q2_ord": {"steps": 916, "pos": 60004352, "bytes": 1504827520, "rel_dir": "checkpoints/100M/Q2_ord_step916", "sha256": "26cdcd9f34726353ad2c406374eb43be3f80da7b2df41cc9ed43a7eb9a078b73"},
        },
    },
    "npu_conversion_runner": "patrickdugan/Dexys-NPU-Runners@4b1f81ff3fec003a4134c1062f938447d297428b",
}

PINNED_REFERENCES: dict[str, Any] = {
    "stock_qwen35_08b": f"{BASE_MODEL_REPO}@{BASE_MODEL_REVISION}",
    "datagoblin_gimme_commit": DATAGOBLIN_PIN_COMMIT,
    "positron01_commit": "889e4cb63f0bf2c4e7b4dcf7e986e7730e6a453b",
    "positron02_pr446_commit_verified": "be90b2fb10050a9a1693ae4078c79274c176976d",
    "positron02_pin_note": (
        "Brief cited be90b2fb10050a9a1693ae4078c36dee51268d66 (GitHub 404); live PR #446 "
        "head verified via gh api is be90b2fb10050a9a1693ae4078c79274c176976d."
    ),
    "blc23_commit": "3fea310d01490f039dc803e709331f0e533ef703",
    "blc24_commit": "b7d6575c9ca51e274801e99a639528968342cb45",
    "nietzsche_key_atlas_commit": "d48c5360d06aa4918cc0512cb1929973fbf70de4",
    "lsa_typed_calculus_commit": "47c7b70d253388e5331cae42bef77bf92ffc7e34",
    "evalmath_mam02_pr149_commit": "dc5a0d28b731c2d25cfff02d5b08ec0062767577",
    "evalmath_preflight_blob_sha1": "bc45006d675378ab963aae42dd3270939e25e150",
    "sae_objective_ref": "transformer-circuits.pub/2024/scaling-monosemanticity",
}

COMPARISON_CONFOUND_MATRIX: dict[str, str] = {
    "30m_q2_ord_vs_30m_q1_ord": "UNCONFOUNDED_MATCHED_30M_POST_TRAINING",
    "30m_q1_ord_vs_stock_qwen08b": "CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING",
    "30m_q2_ord_vs_stock_qwen08b": "CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING",
}


def sha256_file(path: Path, chunk_bytes: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_file(
    arm_key: str,
    weights_path: Path,
    *,
    manifest_path: Path | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Strictly verify a local safetensors file (and optional manifest/config) against pins."""
    if arm_key not in PINNED_CHECKPOINTS:
        raise KeyError(f"Unknown arm_key: {arm_key!r}")
    spec = PINNED_CHECKPOINTS[arm_key]
    if not weights_path.is_file():
        return {
            "arm_key": arm_key,
            "status": "MISSING_FILE",
            "verified": False,
            "expected_bytes": spec.weights_bytes,
            "expected_sha256": spec.weights_sha256,
            "actual_bytes": None,
            "actual_sha256": None,
            "checks": {"file_exists": False},
        }

    actual_bytes = int(weights_path.stat().st_size)
    actual_sha = sha256_file(weights_path)
    blocked_match = [b["label"] for b in BLOCKED_NEARBY_CHECKPOINTS if b["sha256"] == actual_sha]

    checks: dict[str, bool] = {
        "file_exists": True,
        "bytes_match": actual_bytes == spec.weights_bytes,
        "sha256_match": actual_sha == spec.weights_sha256,
        "not_blocked_nearby": len(blocked_match) == 0,
    }

    if manifest_path is not None and manifest_path.is_file():
        man = json.loads(manifest_path.read_text(encoding="utf-8"))
        sched = man.get("schedule", {})
        meta = man.get("metadata", {})
        checks["manifest_sha256_match"] = str(man.get("weights_sha256", "")) == spec.weights_sha256
        checks["manifest_bytes_match"] = int(man.get("weights_bytes", -1)) == spec.weights_bytes
        checks["manifest_lsa_word_match"] = str(sched.get("lsa_word", "")) == spec.lsa_word
        checks["manifest_num_visits_match"] = int(sched.get("num_visits", -1)) == spec.num_visits
        checks["manifest_fingerprint_match"] = str(sched.get("fingerprint", "")) == spec.schedule_fingerprint
        checks["manifest_steps_match"] = int(meta.get("steps_completed", -1)) == spec.steps_completed
        checks["manifest_positions_match"] = int(meta.get("cumulative_positions", -1)) == spec.cumulative_positions
        if spec.expected_num_tensors is not None:
            checks["manifest_num_tensors_match"] = int(man.get("num_tensors", -1)) == spec.expected_num_tensors

    if config_path is not None and config_path.is_file():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        tcfg = cfg.get("text_config", cfg)
        expected_layers = tuple(CANONICAL_LAYER_TYPES_24L)
        checks["config_24l_hybrid_valid"] = (
            int(tcfg.get("num_hidden_layers", -1)) == 24
            and int(tcfg.get("hidden_size", -1)) == 1024
            and int(tcfg.get("full_attention_interval", -1)) == 4
            and bool(tcfg.get("tie_word_embeddings", False))
            and tuple(tcfg.get("layer_types", ())) == expected_layers
        )

    ok = all(checks.values())
    return {
        "arm_key": arm_key,
        "status": "VERIFIED_EXACT_SHA256" if ok else "REJECTED_HASH_OR_METADATA_MISMATCH",
        "verified": ok,
        "blocked_nearby_match": blocked_match,
        "expected_bytes": spec.weights_bytes,
        "expected_sha256": spec.weights_sha256,
        "actual_bytes": actual_bytes,
        "actual_sha256": actual_sha,
        "checks": checks,
    }


def require_all_checkpoints_verified(
    arm_paths: dict[str, Path],
    *,
    manifest_paths: dict[str, Path] | None = None,
    config_paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Fail closed unless every required tournament arm passes exact hash verification."""
    results: dict[str, Any] = {}
    for arm_key in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
        wp = arm_paths.get(arm_key)
        mp = manifest_paths.get(arm_key) if manifest_paths else None
        cp = config_paths.get(arm_key) if config_paths else None
        if wp is None:
            results[arm_key] = {
                "arm_key": arm_key,
                "status": "MISSING_PATH",
                "verified": False,
                "expected_sha256": PINNED_CHECKPOINTS[arm_key].weights_sha256,
            }
        else:
            results[arm_key] = verify_checkpoint_file(arm_key, wp, manifest_path=mp, config_path=cp)
    all_ok = all(r["verified"] for r in results.values())
    if not all_ok:
        failed = {k: v["status"] for k, v in results.items() if not v["verified"]}
        raise RuntimeError(f"BAE-02 checkpoint hash gate BLOCKED: {failed}")
    return {"all_verified": True, "arms": results}


def require_exclusive_gpu_lease(lease_id: str | None) -> dict[str, Any]:
    """Fail closed unless an operator-authorized exclusive GPU lease identifier is supplied."""
    cleaned = (lease_id or "").strip()
    if not cleaned or cleaned.lower() in {"none", "null", "auto", "skip"}:
        return {
            "authorized": False,
            "lease_id": None,
            "status": "REFUSED_AWAITING_AUTHORIZED_EXCLUSIVE_GPU_LEASE",
        }
    return {
        "authorized": True,
        "lease_id": cleaned,
        "status": "AUTHORIZED_LEASE_FLAG_SUPPLIED",
    }


def build_custody_receipt(
    *,
    arm_statuses: dict[str, dict[str, Any]],
    recovery_search_summary: dict[str, Any],
    hardware_envelope: dict[str, Any],
) -> dict[str, Any]:
    """Build sanitized, repo-safe custody receipt (zero local absolute paths)."""
    pins_serial = {
        k: {
            **asdict(v),
            "primary_probe_visits": list(v.primary_probe_visits),
            "primary_probe_physical_layers": list(v.primary_probe_physical_layers),
            "alt_probe_visits": list(v.alt_probe_visits),
        }
        for k, v in PINNED_CHECKPOINTS.items()
    }
    return {
        "schema_version": "bae02.checkpoint_custody_and_pins.v1",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "full_tournament_authorized": False,
        "all_three_checkpoints_local": all(
            bool(arm_statuses.get(k, {}).get("verified", False))
            for k in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord")
        ),
        "comparison_confound_matrix": COMPARISON_CONFOUND_MATRIX,
        "pinned_checkpoints": pins_serial,
        "arm_local_statuses": arm_statuses,
        "blocked_nearby_checkpoints": list(BLOCKED_NEARBY_CHECKPOINTS),
        "gimme_ancestry_ledger": GIMME_ANCESTRY_LEDGER,
        "recovery_search_summary": recovery_search_summary,
        "pinned_references": PINNED_REFERENCES,
        "hardware_envelope": hardware_envelope,
        "exact_recovery_instructions": [
            "Locate the banked Google Drive artifacts from Colab A100 Run 2 (`QWEN-GIMME-02`):",
            "  - `MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/Q1_ord_step610/{model.safetensors,checkpoint_manifest.json,config.json}`",
            "  - `MyDrive/qwen_gimme_02_artifacts/checkpoints/30M/Q2_ord_step610/{model.safetensors,checkpoint_manifest.json,config.json}`",
            "Copy into external staging volume (`<STAGING_E>/bae02_staging/checkpoints/{30m_q1_ord,30m_q2_ord}/`; avoid nearly-full secondary disk).",
            "Verify exact SHA-256 via `checkpoint_gate.py --verify-staged <STAGING_DIR>` (`00f03ac8...` and `947c2e5b...`).",
            "Wait for an authorized exclusive RTX 3050 GPU lease before running `fixture_extractor.py --live-full --lease-approved <LEASE_ID>`.",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="BAE-02 checkpoint hash gate and custody verifier.")
    ap.add_argument("--stock-safetensors", type=Path, default=None)
    ap.add_argument("--stock-config", type=Path, default=None)
    ap.add_argument("--q1-dir", type=Path, default=None)
    ap.add_argument("--q2-dir", type=Path, default=None)
    ap.add_argument("--require-all", action="store_true")
    ap.add_argument("--lease-approved", type=str, default=None)
    ap.add_argument("--write-default-receipt", action="store_true")
    ap.add_argument("--out", type=Path, default=CUSTODY_OUT_DEFAULT)
    args = ap.parse_args()

    arm_results: dict[str, dict[str, Any]] = {}
    if args.stock_safetensors is not None:
        arm_results["stock_qwen08b"] = verify_checkpoint_file(
            "stock_qwen08b",
            args.stock_safetensors,
            config_path=args.stock_config,
        )
    if args.q1_dir is not None:
        arm_results["30m_q1_ord"] = verify_checkpoint_file(
            "30m_q1_ord",
            args.q1_dir / "model.safetensors",
            manifest_path=args.q1_dir / "checkpoint_manifest.json",
            config_path=args.q1_dir / "config.json",
        )
    if args.q2_dir is not None:
        arm_results["30m_q2_ord"] = verify_checkpoint_file(
            "30m_q2_ord",
            args.q2_dir / "model.safetensors",
            manifest_path=args.q2_dir / "checkpoint_manifest.json",
            config_path=args.q2_dir / "config.json",
        )

    if args.require_all:
        for k in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
            if not arm_results.get(k, {}).get("verified", False):
                print(json.dumps({"gate": "BLOCKED", "missing_or_invalid": k, "results": arm_results}, indent=2))
                return 2
        lease = require_exclusive_gpu_lease(args.lease_approved)
        if not lease["authorized"]:
            print(json.dumps({"gate": "BLOCKED", "lease": lease}, indent=2))
            return 2

    if args.write_default_receipt:
        summary = {
            "local_drives_checked": ["C:", "D:", "E:"],
            "drivefs_installed": False,
            "rclone_or_gsutil_installed": False,
            "hf_token_present": False,
            "public_hf_models_found": False,
            "public_hf_datasets_found": ["AlephFunk/qwen-gimme-01-data-v1"],
            "private_or_unauthorized_hf_endpoints": [
                "AlephFunk/qwen-gimme-02-data-v1 (HTTP 401)",
                "AlephFunk/qwen-gimme-01 (HTTP 401)",
                "AlephFunk/qwen-gimme-02 (HTTP 401)",
            ],
            "github_releases_on_datagoblin": 0,
            "q1_30m_found_locally": bool(arm_results.get("30m_q1_ord", {}).get("verified", False)),
            "q2_30m_found_locally": bool(arm_results.get("30m_q2_ord", {}).get("verified", False)),
            "stock_08b_found_locally": bool(arm_results.get("stock_qwen08b", {}).get("verified", False)),
        }
        hw = {
            "gpu_model": "NVIDIA GeForce RTX 3050 Laptop GPU",
            "gpu_vram_total_mib": 4096,
            "vramorama_installed": False,
            "disk_layout_note": "Staging routed to Elements volume (>490 GB free); DATA volume nearly full (<0.1 GB free).",
            "exclusive_gpu_lease_authorized": bool(args.lease_approved and require_exclusive_gpu_lease(args.lease_approved)["authorized"]),
            "exclusive_gpu_lease_id": args.lease_approved if (args.lease_approved and require_exclusive_gpu_lease(args.lease_approved)["authorized"]) else None,
        }
        receipt = build_custody_receipt(
            arm_statuses=arm_results,
            recovery_search_summary=summary,
            hardware_envelope=hw,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote custody receipt -> {args.out.name}")
    else:
        print(json.dumps(arm_results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
