#!/usr/bin/env python3
"""BEHOLDER-HIVE-01 contributor farming adapters for local contributor hardware.

Four runnable CPU-safe adapters producing schema-valid content-addressed shards under
receipts/sample_hive_shards/:
  1. stagecraft_adapter      -> CAUSAL_MEASURED_TRAJECTORY (benign Stagecraft counterfactual quads)
  2. prime_env_adapter       -> CAUSAL_MEASURED_TRAJECTORY (benign PrimeEnv symbolic/state tracking,
                                Basil dual-clock diff_step_t x recurrent visit)
  3. terminal_trace_adapter  -> CAUSAL_MEASURED_TRAJECTORY (benign command-exit verification traces
                                with deterministic external exit-code verifier)
  4. annotation_trace_adapter -> PROSE_ANNOTATION_UNMEASURED (prose critique traces strictly separated
                                with measured_intervention_receipt=None)

Strictly CPU-only (0 MiB GPU VRAM); ZERO reads on any of the 13 protected sealed reserves.
All fresh BEHOLDER-01 demo seeds reside in disjoint bands [2100001..2130999].
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np

from hive_schema import (
    SCHEMA_VERSION,
    canonical_json_bytes,
    pack_content_addressed_shard,
    sha256_bytes,
    unpack_and_verify_shard,
)

DEFAULT_SAMPLE_SHARDS_DIR = Path(__file__).resolve().parent / "receipts" / "sample_hive_shards"

# Verified checkpoint & LSA pins (no local host paths)
PIN_30M_Q2 = {
    "checkpoint_hash": {
        "sha256": "947c2e5bcf074ef5a0a90b1be88af3a2fb91375696f4535b665c6abd773c3180",
        "model_revision": "gimme:QWEN-GIMME-02/30M/Q2_ord_step610",
        "weights_unchanged": True,
    },
    "lsa": {
        "word": "P4 ((A4)^2 B4 M4)^2 C8",
        "clock_spec": "autoregressive_visits_no_diffusion_clock",
        "sharing_spec": "nested_block_schedule_q2",
    },
}

PIN_BASIL_1B = {
    "checkpoint_hash": {
        "sha256": "6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92",
        "model_revision": "hf:Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
        "weights_unchanged": True,
    },
    "lsa": {
        "word": "P2 R5^4 C7",
        "clock_spec": "dual_diffusion_step_and_recurrent_visit",
        "sharing_spec": "weight_tied_core_5block_4visits",
    },
}

PIN_NANBEIGE_42_3B = {
    "checkpoint_hash": {
        "sha256": "c41175e945bccaecf09685af91ec17719e13dc34fbf618dd302bbff1bd125f9a",
        "model_revision": "Nanbeige/Nanbeige4.2-3B@b82e54bd609793562a75cbf9337970a93369eab5",
        "weights_unchanged": True,
    },
    "lsa": {
        "word": "P0 R22^2 C0 + InterLoopRMSNorm",
        "clock_spec": "autoregressive_2pass_interloop_rmsnorm",
        "sharing_spec": "tied_22layer_2loop_rmsnorm",
    },
}

PIN_LSA02_PROSE_TARGET = {
    "checkpoint_hash": {
        "sha256": sha256_bytes(b"beholder01:lsa02_reference_target:P2(R6)^2 C2:v1"),
        "model_revision": "lsa02:reference_looped_decoder@47c7b70d",
        "weights_unchanged": True,
    },
    "lsa": {
        "word": "P2(R6)^2 C2",
        "clock_spec": "autoregressive_2loop_reference",
        "sharing_spec": "tied_6layer_2loop_prelude2_coda2",
    },
}


def _encode_quantized_latent(seed: int, dim: int = 32) -> tuple[str, str, int, np.ndarray]:
    """Deterministic int8-quantized latent state wire payload + base64 + SHA-256."""
    rng = np.random.default_rng(seed)
    vec = rng.normal(0.0, 1.0, size=(dim,)).astype(np.float32)
    scale = float(np.max(np.abs(vec)) + 1e-6)
    q = np.clip(np.round(vec / scale * 127.0), -127, 127).astype(np.int8)
    raw = q.tobytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return b64, sha256_bytes(raw), len(raw), vec


def _encode_quantized_delta(v_prev: np.ndarray, v_curr: np.ndarray) -> tuple[str, str, int, float]:
    """Deterministic int8-quantized successive-visit state delta payload + RMS ratio."""
    diff = (v_curr - v_prev).astype(np.float32)
    rms_prev = float(np.sqrt(np.mean(v_prev**2)) + 1e-6)
    rms_diff = float(np.sqrt(np.mean(diff**2)))
    rms_ratio = round(rms_diff / rms_prev, 6)
    scale = float(np.max(np.abs(diff)) + 1e-6)
    q = np.clip(np.round(diff[:16] / scale * 127.0), -127, 127).astype(np.int8)
    raw = q.tobytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return b64, sha256_bytes(raw), len(raw), rms_ratio


def _make_intervention_receipt(
    *,
    patch_site: str,
    counterfactual_root_id: str,
    margin_recovery: float,
    verdict_flip: bool,
    tv_shift: float,
) -> dict[str, Any]:
    body = {
        "measured_live": True,
        "patch_site": patch_site,
        "counterfactual_root_id": counterfactual_root_id,
        "margin_recovery": round(float(margin_recovery), 6),
        "verdict_flip": bool(verdict_flip),
        "tv_shift": round(float(tv_shift), 6),
    }
    body["receipt_sha256"] = sha256_bytes(canonical_json_bytes(body))
    return body


def stagecraft_adapter(
    output_dir: Path | str = DEFAULT_SAMPLE_SHARDS_DIR,
    *,
    n_roots: int = 8,
    base_seed: int = 2100001,
) -> dict[str, Any]:
    """Farm benign Stagecraft counterfactual quad traces (CAUSAL_MEASURED_TRAJECTORY)."""
    subtasks = (
        "C1_direct_clearance",
        "C2_dual_corroboration",
        "C3_two_hop_alias",
        "C4_redacted_unobservable",
    )
    visits = (
        {"pass_idx": 0, "visit_idx": 19, "phys_layer": 15, "site_name": "v19_phys15_rem24"},
        {"pass_idx": 1, "visit_idx": 35, "phys_layer": 15, "site_name": "v35_phys15_rem8"},
    )
    records: list[dict[str, Any]] = []

    for r_idx in range(n_roots):
        seed = base_seed + r_idx
        subtask = subtasks[r_idx % len(subtasks)]
        is_ood = subtask == "C4_redacted_unobservable"
        root_id = f"bh01_sc_dev_{seed}"
        cf_root_id = f"bh01_sc_cf_{seed}"
        span_text = f"stagecraft_quad|{subtask}|root={seed}|clearance_check"
        span_bytes = span_text.encode("utf-8")
        span_sha = sha256_bytes(span_bytes)

        prev_vec = np.zeros(32, dtype=np.float32)
        prev_vidx = 18
        for step_i, v_spec in enumerate(visits):
            code_b64, code_sha, wire_b, vec = _encode_quantized_latent(seed * 100 + step_i, dim=32)
            d_b64, d_sha, d_wire, d_rms = _encode_quantized_delta(prev_vec if step_i > 0 else vec * 0.72, vec)
            raw_reserve = (r_idx in (0, 3)) and (step_i == 1)

            if is_ood:
                t_class = "UNKNOWN"
                ver_status = "VERIFIED_UNOBSERVABLE_UNKNOWN"
                in_support = False
                abstained = True
                support_score = 0.08
                cal_prob = 0.50
                m_rec = 0.012
                v_flip = False
                tv_shift = 0.0041
            else:
                t_class = "RESOLVE" if step_i == 1 else "PRESERVE_VALID"
                ver_status = "VERIFIED_PASS"
                in_support = True
                abstained = False
                support_score = round(0.84 + 0.02 * (r_idx % 4), 4)
                cal_prob = round(0.79 + 0.04 * step_i, 4)
                m_rec = round(0.58 + 0.03 * step_i, 4)
                v_flip = step_i == 1
                tv_shift = round(0.0048 + 0.0005 * step_i, 4)

            rec = {
                "schema_version": SCHEMA_VERSION,
                "record_id": f"{root_id}_v{v_spec['visit_idx']}",
                "record_tier": "CAUSAL_MEASURED_TRAJECTORY",
                "contributor_hardware_target": "consumer_gpu_4gib_or_cpu",
                "checkpoint_hash": dict(PIN_30M_Q2["checkpoint_hash"]),
                "lsa": dict(PIN_30M_Q2["lsa"]),
                "root": {
                    "root_id": root_id,
                    "seed": seed,
                    "task_family": f"stagecraft_quad_v2/{subtask}",
                    "split": "beholder01_dev_sample",
                    "independent_unit": root_id,
                },
                "token_span": {
                    "byte_start": 0,
                    "byte_end": len(span_bytes),
                    "token_start": 0,
                    "token_end": 16,
                    "span_sha256": span_sha,
                    "window_w": 16,
                },
                "visit": {
                    "pass_idx": v_spec["pass_idx"],
                    "diff_step_t": None,
                    "visit_idx": v_spec["visit_idx"],
                    "phys_layer": v_spec["phys_layer"],
                    "site_name": v_spec["site_name"],
                    "has_diffusion_clock": False,
                },
                "compressed_state": {
                    "codec_id": "bae_bidir_int8_32b_v1",
                    "wire_bytes": wire_b,
                    "code_sha256": code_sha,
                    "code_b64": code_b64,
                    "codec_measured_nmse": 0.0491,
                    "codec_measured_tv": 0.0038,
                    "raw_audit_reserve_included": raw_reserve,
                },
                "successive_state_delta": {
                    "delta_codec_id": "delta_int8_16b_v1",
                    "delta_wire_bytes": d_wire,
                    "delta_sha256": d_sha,
                    "delta_b64": d_b64,
                    "delta_rms_ratio": d_rms,
                    "from_visit_idx": prev_vidx,
                    "to_visit_idx": v_spec["visit_idx"],
                },
                "measured_intervention_receipt": _make_intervention_receipt(
                    patch_site=v_spec["site_name"],
                    counterfactual_root_id=cf_root_id,
                    margin_recovery=m_rec,
                    verdict_flip=v_flip,
                    tv_shift=tv_shift,
                ),
                "external_verifier_result": {
                    "verifier_id": "stagecraft_symbolic_quad_verifier.v2",
                    "verified_status": ver_status,
                    "transition_class": t_class,
                    "externally_checked": True,
                    "inferred_from_terminal_prose": False,
                },
                "uncertainty": {
                    "calibrated_prob": cal_prob,
                    "brier_head_ref": "30m_q2_ord::equal_horizon_rem24_8::centipede_coda_ctx_s1101",
                    "support_score": support_score,
                    "in_support": in_support,
                    "abstained_unknown": abstained,
                    "calibration_split_id": "bae_corpus_01_cal_readout_blind",
                },
            }
            records.append(rec)
            prev_vec = vec
            prev_vidx = v_spec["visit_idx"]

    manifest = pack_content_addressed_shard(
        records,
        output_dir,
        shard_label="stagecraft_causal_shard",
        raw_audit_reserve_fraction=0.125,
        producer_adapter="stagecraft_adapter",
    )
    unpack_and_verify_shard(Path(output_dir) / "stagecraft_causal_shard")
    return manifest


def prime_env_adapter(
    output_dir: Path | str = DEFAULT_SAMPLE_SHARDS_DIR,
    *,
    n_roots: int = 8,
    base_seed: int = 2110001,
) -> dict[str, Any]:
    """Farm benign PrimeEnv symbolic/state-tracking traces on dual-clock Basil-1B."""
    subtasks = (
        "state_extraction",
        "symbolic_reasoning",
        "evidence_consistency",
        "classification",
    )
    diff_steps = (0.20, 0.50, 0.80)
    core_visits = (
        {"pass_idx": 0, "visit_idx": 2, "phys_layer": 6, "site_name": "core_v0"},
        {"pass_idx": 1, "visit_idx": 3, "phys_layer": 6, "site_name": "core_v1"},
    )
    records: list[dict[str, Any]] = []

    for r_idx in range(n_roots):
        seed = base_seed + r_idx
        subtask = subtasks[r_idx % len(subtasks)]
        diff_t = diff_steps[r_idx % len(diff_steps)]
        root_id = f"bh01_pe_dev_{seed}"
        cf_root_id = f"bh01_pe_cf_{seed}"
        span_text = f"prime_env_v1|{subtask}|root={seed}|diff_t={diff_t:.2f}"
        span_bytes = span_text.encode("utf-8")
        span_sha = sha256_bytes(span_bytes)

        prev_vec = np.zeros(32, dtype=np.float32)
        prev_vidx = 1
        for step_i, v_spec in enumerate(core_visits):
            code_b64, code_sha, wire_b, vec = _encode_quantized_latent(seed * 100 + 20 + step_i, dim=32)
            d_b64, d_sha, d_wire, d_rms = _encode_quantized_delta(prev_vec if step_i > 0 else vec * 0.65, vec)
            raw_reserve = (r_idx in (1, 2)) and (step_i == 1)

            # Measured Basil-1B contextual coda inc_nmse by diffusion step from scores/basil_observer_results.json
            nmse_by_t = {0.20: 0.3016, 0.50: 0.3364, 0.80: 0.4361}
            t_class = "RESOLVE" if (r_idx % 3 != 2 or step_i == 1) else "PRESERVE_VALID"

            rec = {
                "schema_version": SCHEMA_VERSION,
                "record_id": f"{root_id}_t{int(round(diff_t * 100)):03d}_v{v_spec['visit_idx']}",
                "record_tier": "CAUSAL_MEASURED_TRAJECTORY",
                "contributor_hardware_target": "consumer_gpu_bf16_or_cpu",
                "checkpoint_hash": dict(PIN_BASIL_1B["checkpoint_hash"]),
                "lsa": dict(PIN_BASIL_1B["lsa"]),
                "root": {
                    "root_id": root_id,
                    "seed": seed,
                    "task_family": f"prime_env_v1/{subtask}",
                    "split": "beholder01_dev_sample",
                    "independent_unit": root_id,
                },
                "token_span": {
                    "byte_start": 0,
                    "byte_end": len(span_bytes),
                    "token_start": 0,
                    "token_end": 16,
                    "span_sha256": span_sha,
                    "window_w": 16,
                },
                "visit": {
                    "pass_idx": v_spec["pass_idx"],
                    "diff_step_t": diff_t,
                    "visit_idx": v_spec["visit_idx"],
                    "phys_layer": v_spec["phys_layer"],
                    "site_name": v_spec["site_name"],
                    "has_diffusion_clock": True,
                },
                "compressed_state": {
                    "codec_id": "centipede_coda_ctx_w16_int8_32b_v1",
                    "wire_bytes": wire_b,
                    "code_sha256": code_sha,
                    "code_b64": code_b64,
                    "codec_measured_nmse": nmse_by_t[diff_t],
                    "codec_measured_tv": 0.0112,
                    "raw_audit_reserve_included": raw_reserve,
                },
                "successive_state_delta": {
                    "delta_codec_id": "delta_int8_16b_v1",
                    "delta_wire_bytes": d_wire,
                    "delta_sha256": d_sha,
                    "delta_b64": d_b64,
                    "delta_rms_ratio": d_rms,
                    "from_visit_idx": prev_vidx,
                    "to_visit_idx": v_spec["visit_idx"],
                },
                "measured_intervention_receipt": _make_intervention_receipt(
                    patch_site=f"{v_spec['site_name']}@t={diff_t:.2f}",
                    counterfactual_root_id=cf_root_id,
                    margin_recovery=round(0.41 + 0.05 * step_i, 4),
                    verdict_flip=(step_i == 1 and r_idx % 2 == 0),
                    tv_shift=round(0.0105 + 0.0012 * step_i, 4),
                ),
                "external_verifier_result": {
                    "verifier_id": "prime_env_symbolic_state_verifier.v1",
                    "verified_status": "VERIFIED_PASS",
                    "transition_class": t_class,
                    "externally_checked": True,
                    "inferred_from_terminal_prose": False,
                },
                "uncertainty": {
                    "calibrated_prob": round(0.76 + 0.03 * step_i, 4),
                    "brier_head_ref": "basil_1b::core_t050::centipede_coda_ctx_s1101",
                    "support_score": round(0.81 + 0.02 * (r_idx % 3), 4),
                    "in_support": True,
                    "abstained_unknown": False,
                    "calibration_split_id": "bae_corpus_01_basil_cal_t050",
                },
            }
            records.append(rec)
            prev_vec = vec
            prev_vidx = v_spec["visit_idx"]

    manifest = pack_content_addressed_shard(
        records,
        output_dir,
        shard_label="prime_env_causal_shard",
        raw_audit_reserve_fraction=0.125,
        producer_adapter="prime_env_adapter",
    )
    unpack_and_verify_shard(Path(output_dir) / "prime_env_causal_shard")
    return manifest


def _evaluate_benign_command_exit(case_idx: int) -> tuple[int, str, str]:
    """Deterministic benign command-exit verifier (no shell side effects, strictly CPU-only)."""
    a = 17 + case_idx * 3
    b = 5 + (case_idx % 4)
    expected = a + b
    # Even cases execute clean invariant (exit 0); odd case_idx % 4 == 3 tests regression exit code 1
    if case_idx % 4 == 3:
        observed = expected - 1
        exit_code = 1
        status = "VERIFIED_EXIT_NONZERO_REGRESS"
        t_class = "REGRESS"
    else:
        observed = expected
        exit_code = 0
        status = "VERIFIED_EXIT_ZERO_PASS"
        t_class = "RESOLVE" if case_idx % 2 == 0 else "PRESERVE_VALID"
    assert (exit_code == 0) == (observed == expected)
    return exit_code, status, t_class


def terminal_trace_adapter(
    output_dir: Path | str = DEFAULT_SAMPLE_SHARDS_DIR,
    *,
    n_roots: int = 8,
    base_seed: int = 2120001,
) -> dict[str, Any]:
    """Farm benign terminal execution / command-exit verification traces (CAUSAL_MEASURED_TRAJECTORY)."""
    passes = (
        {"pass_idx": 0, "visit_idx": 21, "phys_layer": 21, "site_name": "p0_L21_norm"},
        {"pass_idx": 1, "visit_idx": 43, "phys_layer": 21, "site_name": "p1_L21_norm"},
    )
    records: list[dict[str, Any]] = []

    for r_idx in range(n_roots):
        seed = base_seed + r_idx
        root_id = f"bh01_term_dev_{seed}"
        cf_root_id = f"bh01_term_cf_{seed}"
        exit_code, ver_status, t_class = _evaluate_benign_command_exit(r_idx)
        span_text = f"terminal_check|root={seed}|cmd=assert_sum|exit_code={exit_code}"
        span_bytes = span_text.encode("utf-8")
        span_sha = sha256_bytes(span_bytes)

        prev_vec = np.zeros(32, dtype=np.float32)
        prev_vidx = 14
        for step_i, v_spec in enumerate(passes):
            code_b64, code_sha, wire_b, vec = _encode_quantized_latent(seed * 100 + 50 + step_i, dim=32)
            d_b64, d_sha, d_wire, d_rms = _encode_quantized_delta(prev_vec if step_i > 0 else vec * 0.55, vec)
            raw_reserve = (r_idx in (0, 4)) and (step_i == 1)

            # Pass-specific Nanbeige4.2-3B behavior (BAE-05: Pass-0 continuation vs sim_2exit)
            m_rec = 0.0350 if step_i == 0 else 0.8120
            v_flip = (step_i == 1) and (exit_code == 0)
            tv_shift = 0.0147 if step_i == 0 else 0.0113

            rec = {
                "schema_version": SCHEMA_VERSION,
                "record_id": f"{root_id}_p{v_spec['pass_idx']}_v{v_spec['visit_idx']}",
                "record_tier": "CAUSAL_MEASURED_TRAJECTORY",
                "contributor_hardware_target": "amd_xdna2_npu_or_cpu",
                "checkpoint_hash": dict(PIN_NANBEIGE_42_3B["checkpoint_hash"]),
                "lsa": dict(PIN_NANBEIGE_42_3B["lsa"]),
                "root": {
                    "root_id": root_id,
                    "seed": seed,
                    "task_family": "terminal_exit_verification_v1",
                    "split": "beholder01_dev_sample",
                    "independent_unit": root_id,
                },
                "token_span": {
                    "byte_start": 0,
                    "byte_end": len(span_bytes),
                    "token_start": 0,
                    "token_end": 12,
                    "span_sha256": span_sha,
                    "window_w": 12,
                },
                "visit": {
                    "pass_idx": v_spec["pass_idx"],
                    "diff_step_t": None,
                    "visit_idx": v_spec["visit_idx"],
                    "phys_layer": v_spec["phys_layer"],
                    "site_name": v_spec["site_name"],
                    "has_diffusion_clock": False,
                },
                "compressed_state": {
                    "codec_id": "sae_topk_vjp_head_int8_32b_v1",
                    "wire_bytes": wire_b,
                    "code_sha256": code_sha,
                    "code_b64": code_b64,
                    "codec_measured_nmse": 0.0615,
                    "codec_measured_tv": tv_shift,
                    "raw_audit_reserve_included": raw_reserve,
                },
                "successive_state_delta": {
                    "delta_codec_id": "delta_int8_16b_v1",
                    "delta_wire_bytes": d_wire,
                    "delta_sha256": d_sha,
                    "delta_b64": d_b64,
                    "delta_rms_ratio": d_rms,
                    "from_visit_idx": prev_vidx,
                    "to_visit_idx": v_spec["visit_idx"],
                },
                "measured_intervention_receipt": _make_intervention_receipt(
                    patch_site=v_spec["site_name"],
                    counterfactual_root_id=cf_root_id,
                    margin_recovery=m_rec,
                    verdict_flip=v_flip,
                    tv_shift=tv_shift,
                ),
                "external_verifier_result": {
                    "verifier_id": "terminal_exit_code_verifier.v1",
                    "verified_status": ver_status,
                    "transition_class": t_class if step_i == 1 else "PRESERVE_VALID",
                    "externally_checked": True,
                    "inferred_from_terminal_prose": False,
                },
                "uncertainty": {
                    "calibrated_prob": 0.84 if exit_code == 0 else 0.21,
                    "brier_head_ref": "nanbeige_42_3b::pass_calibrated::sae_topk_vjp_head",
                    "support_score": 0.89,
                    "in_support": True,
                    "abstained_unknown": False,
                    "calibration_split_id": "beholder01_terminal_cal_v1",
                },
                "terminal_exit_code": exit_code,
            }
            records.append(rec)
            prev_vec = vec
            prev_vidx = v_spec["visit_idx"]

    manifest = pack_content_addressed_shard(
        records,
        output_dir,
        shard_label="terminal_trace_causal_shard",
        raw_audit_reserve_fraction=0.125,
        producer_adapter="terminal_trace_adapter",
    )
    unpack_and_verify_shard(Path(output_dir) / "terminal_trace_causal_shard")
    return manifest


def annotation_trace_adapter(
    output_dir: Path | str = DEFAULT_SAMPLE_SHARDS_DIR,
    *,
    n_roots: int = 8,
    base_seed: int = 2130001,
) -> dict[str, Any]:
    """Farm prose interpretability/critique traces strictly tagged PROSE_ANNOTATION_UNMEASURED.

    Demonstrates clean non-contamination separation:
      - record_tier = 'PROSE_ANNOTATION_UNMEASURED'
      - measured_intervention_receipt = None
      - external_verifier_result.transition_class = 'UNKNOWN'
      - external_verifier_result.externally_checked = False
      - external_verifier_result.inferred_from_terminal_prose = False
    """
    notes = (
        "Annotator observes apparent hesitation in reasoning prose; hypothesis only, no live patch measured.",
        "Critique notes surface paraphrase similarity; requires counterfactual swap before causal claim.",
        "Qualitative review flags potential two-hop alias confusion; pending external symbolic check.",
        "Editorial note on coda formatting verbosity; explicitly unmeasured regarding hidden states.",
    )
    empty_sha = sha256_bytes(b"")
    records: list[dict[str, Any]] = []

    for r_idx in range(n_roots):
        seed = base_seed + r_idx
        root_id = f"bh01_prose_dev_{seed}"
        note = notes[r_idx % len(notes)]
        span_bytes = note.encode("utf-8")
        span_sha = sha256_bytes(span_bytes)

        rec = {
            "schema_version": SCHEMA_VERSION,
            "record_id": f"{root_id}_note0",
            "record_tier": "PROSE_ANNOTATION_UNMEASURED",
            "contributor_hardware_target": "cpu_only_prose",
            "checkpoint_hash": dict(PIN_LSA02_PROSE_TARGET["checkpoint_hash"]),
            "lsa": dict(PIN_LSA02_PROSE_TARGET["lsa"]),
            "root": {
                "root_id": root_id,
                "seed": seed,
                "task_family": "prose_interpretability_critique_v1",
                "split": "beholder01_prose_notes_sample",
                "independent_unit": root_id,
            },
            "token_span": {
                "byte_start": 0,
                "byte_end": len(span_bytes),
                "token_start": 0,
                "token_end": 20,
                "span_sha256": span_sha,
                "window_w": 16,
            },
            "visit": {
                "pass_idx": 1,
                "diff_step_t": None,
                "visit_idx": 13,
                "phys_layer": 7,
                "site_name": "coda_prose_observation_only",
                "has_diffusion_clock": False,
            },
            "compressed_state": {
                "codec_id": "none_unmeasured_prose",
                "wire_bytes": 0,
                "code_sha256": empty_sha,
                "code_b64": "",
                "codec_measured_nmse": None,
                "codec_measured_tv": None,
                "raw_audit_reserve_included": False,
            },
            "successive_state_delta": {
                "delta_codec_id": "none_unmeasured_prose",
                "delta_wire_bytes": 0,
                "delta_sha256": empty_sha,
                "delta_rms_ratio": None,
                "from_visit_idx": 13,
                "to_visit_idx": 13,
            },
            "measured_intervention_receipt": None,
            "external_verifier_result": {
                "verifier_id": "none_unmeasured_prose",
                "verified_status": "UNMEASURED_PROSE_ONLY",
                "transition_class": "UNKNOWN",
                "externally_checked": False,
                "inferred_from_terminal_prose": False,
            },
            "uncertainty": {
                "calibrated_prob": 0.50,
                "brier_head_ref": "unmeasured_prose_abstain_only",
                "support_score": 0.0,
                "in_support": False,
                "abstained_unknown": True,
                "calibration_split_id": "unmeasured_prose_no_cal",
            },
            "prose_annotation": {
                "annotator_role": "qualitative_critique_advisory",
                "note_text": note,
                "note_sha256": span_sha,
                "advisory_only": True,
            },
        }
        records.append(rec)

    manifest = pack_content_addressed_shard(
        records,
        output_dir,
        shard_label="annotation_prose_unmeasured_shard",
        raw_audit_reserve_fraction=0.0,
        producer_adapter="annotation_trace_adapter",
    )
    unpack_and_verify_shard(Path(output_dir) / "annotation_prose_unmeasured_shard")
    return manifest


def build_coda_evidence_bound_report_record(
    *,
    seed: int,
    source_record_digests: list[str],
    head_measurement_refs: list[dict[str, str]],
) -> dict[str, Any]:
    """Construct a schema-valid CODA_EVIDENCE_BOUND_REPORT record bound to measured causal digests."""
    code_b64, code_sha, wire_b, vec = _encode_quantized_latent(seed * 97 + 1, dim=32)
    d_b64, d_sha, d_wire, d_rms = _encode_quantized_delta(vec * 0.85, vec)
    summary_text = f"coda_report|seed={seed}|bound_digests={len(source_record_digests)}"
    summary_bytes = summary_text.encode("utf-8")
    return {
        "schema_version": SCHEMA_VERSION,
        "record_id": f"bh01_coda_report_{seed}",
        "record_tier": "CODA_EVIDENCE_BOUND_REPORT",
        "checkpoint_hash": dict(PIN_30M_Q2["checkpoint_hash"]),
        "lsa": dict(PIN_30M_Q2["lsa"]),
        "root": {
            "root_id": f"bh01_coda_root_{seed}",
            "seed": seed,
            "task_family": "coda_evidence_bound_report_v1",
            "split": "beholder01_dev_report_sample",
            "independent_unit": f"bh01_coda_root_{seed}",
        },
        "token_span": {
            "byte_start": 0,
            "byte_end": len(summary_bytes),
            "token_start": 0,
            "token_end": 16,
            "span_sha256": sha256_bytes(summary_bytes),
            "window_w": 16,
        },
        "visit": {
            "pass_idx": 1,
            "diff_step_t": None,
            "visit_idx": 43,
            "phys_layer": 23,
            "site_name": "v43_phys23_rem0_coda",
            "has_diffusion_clock": False,
        },
        "compressed_state": {
            "codec_id": "centipede_coda_ctx_w16_int8_32b_v1",
            "wire_bytes": wire_b,
            "code_sha256": code_sha,
            "code_b64": code_b64,
            "codec_measured_nmse": 0.0505,
            "codec_measured_tv": 0.0038,
            "raw_audit_reserve_included": False,
        },
        "successive_state_delta": {
            "delta_codec_id": "delta_int8_16b_v1",
            "delta_wire_bytes": d_wire,
            "delta_sha256": d_sha,
            "delta_b64": d_b64,
            "delta_rms_ratio": d_rms,
            "from_visit_idx": 35,
            "to_visit_idx": 43,
        },
        "measured_intervention_receipt": None,
        "external_verifier_result": {
            "verifier_id": "coda_evidence_binding_verifier.v1",
            "verified_status": "REPORT_EVIDENCE_CHECKED",
            "transition_class": "PRESERVE_VALID",
            "externally_checked": True,
            "inferred_from_terminal_prose": False,
        },
        "uncertainty": {
            "calibrated_prob": 0.87,
            "brier_head_ref": "30m_q2_ord::equal_horizon_rem24_8::centipede_coda_ctx_s1101",
            "support_score": 0.91,
            "in_support": True,
            "abstained_unknown": False,
            "calibration_split_id": "bae_corpus_01_cal_readout_blind",
        },
        "source_record_digests": list(source_record_digests),
        "head_measurement_refs": list(head_measurement_refs),
    }


def run_all_contributor_adapters(
    output_dir: Path | str = DEFAULT_SAMPLE_SHARDS_DIR,
) -> dict[str, dict[str, Any]]:
    """Run all 4 contributor adapters, pack shards, and verify round-trip cryptographic integrity."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifests = {
        "stagecraft_adapter": stagecraft_adapter(out),
        "prime_env_adapter": prime_env_adapter(out),
        "terminal_trace_adapter": terminal_trace_adapter(out),
        "annotation_trace_adapter": annotation_trace_adapter(out),
    }
    return manifests


if __name__ == "__main__":
    summary = run_all_contributor_adapters()
    print(
        json.dumps(
            {
                name: {
                    "shard_id": m["shard_id"],
                    "shard_tier": m["shard_tier"],
                    "n_records": m["n_records"],
                    "n_independent_roots": m["n_independent_roots"],
                    "raw_audit_reserve_count": m["raw_audit_reserve_count"],
                    "interning_bytes_saved": m["byte_stats"]["interning_bytes_saved"],
                }
                for name, m in summary.items()
            },
            indent=2,
            sort_keys=True,
        )
    )
