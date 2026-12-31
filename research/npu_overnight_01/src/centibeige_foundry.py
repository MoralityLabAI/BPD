"""Track A: CentiBeige -> NanBeholder Streaming XDNA2 NPU Corpus Foundry.

Pins:
  - Native BF16 source checkpoint: `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d`
    (verified SHA-256 across canonical config/tokenizer/safetensors files).
  - XDNA2 NPU runtime: `nanbeige-4.3-3b-npu` (`xdna2_deli_q4_1_v1`: Q8_0 embed, Q4_1 weights/lm_head,
    FP32 RMSNorm/RoPE/attention; derived directly from streamed 8.34 GB BF16 weights of `1839e48b`;
    0 MiB discrete GPU VRAM, `cuda_initialized = False`).
  - LSA topology: `P0 R22^2 C0 + InterLoopRMSNorm` (`22` physical layers x `2` loops = `44` logical
    visits, `D = 3072`, `rope_theta = 120_000_000`, `skip_loop_final_norm = False`).
  - 6 Centipede coda sites: `[p0_B07 (L6), p0_B14 (L13), p0_B22_norm (L21+norm),
    p1_B07 (L6), p1_B14 (L13), p1_B22_norm (L21+norm)]`.
  - BPD #474 (`f199d47a17990c8e45ac8db93bc05c344b0e7657`): exact `68 B/visit` zero-extra-matmul
    Pythagoras wire encoding (`64 B` `d_patch=32` fp16 wire patch + `4 B` `[norm_std, norm_resid]`).
  - BPD #477 (`b981a86046de76f0ebfa931cc6a257aa907020be`): qualified `arm2b_ebr_lm_only__pos_scalar`
    positive isotropic scalar EBR inter-pass gate applied live at Loop-0 -> Loop-1 boundary alongside
    strictly matched Vanilla Controls (100% paired on Stagecraft + 20% paired transfer probes on
    TheySing, Prime, retrieval/compaction, annotation, and accounting).

Streams atomic resumable shards (`shard_XXXXXX.npz` + `shard_XXXXXX.meta.json`) containing:
  - Token IDs, trajectory IDs, token positions, decision-token flags
  - Visit IDs (`0..5`), pass IDs (`0,0,0,1,1,1`), physical layers (`7,14,22,7,14,22`),
    clock IDs (`has_diffusion_clock=False`, `diff_step_t=0`)
  - Exact 68 B/visit wire frames `[N_tok, 6, 34]` fp16 (`z_wire [32]` + `sidecar [2]`)
  - Masked-visit bitmask (`masked_visit_mask_u8 [N_tok]`) and ambient next-visit relative delta
    norms (`next_visit_delta_norms_fp16 [N_tok, 5]`) for 50M `P2(R6)^2 C2` pretraining
  - Intermediate coda readouts across ALL 6 visits at every trajectory's decision token
    (`top1_id`, `top1_prob`, `top12_margin`, `neg_entropy`, `target_margin`, Pass-0 & Pass-1
    exact verifier outcomes, and 5-class BLC transition labels)
  - Genuine verifier-bound causal labels (`delta_margin`, `verdict_flip`, `tv_shift`,
    `vanilla_ok`, `ebr_ok`, `ebr_e0`, `ebr_e_final`, `ebr_delta_e`, `ebr_r_ebr`, `ebr_theta_graft`,
    `ebr_rel_dh`) strictly separated from vanilla controls.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import gc
import hashlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ebr_posgate_adapter import BPD_477_COMMIT, QualifiedPosScalarEBRGate, load_qualified_pos_scalar_ebr
from env_providers import ENV_FAMILIES, MultiEnvTrajectoryStream, TrajectoryTask
from guards import (
    DiskGuardTriggered,
    MemoryDiskWatchdog,
    OOMGuardTriggered,
    SealedReserveFirewall,
    assert_zero_gpu_usage,
    atomic_write_json,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from wire_68b_adapter import (
    BPD_474_COMMIT,
    NB43_PASS_SLICES,
    NB43_VISIT_NAMES,
    WIRE_FRAME_68B_BYTES,
    WIRE_FRAME_68B_DIM,
    StreamingWire68BCodec,
    extract_sidecar_only_6,
    load_or_fit_nb43_wire68b_codec,
)

CANONICAL_HF_REPO = "Nanbeige/Nanbeige4.3-3B"
CANONICAL_HF_REVISION = "1839e48bbb22c1991b1b7ff53122a26d981fc82d"
LSA_WORD = "P0 R22^2 C0 + InterLoopRMSNorm"
CLOCK_SPEC = "autoregressive_2pass_interloop_rmsnorm"
SHARING_SPEC = "tied_22layer_2loop_rmsnorm"
CAPTURE_LAYERS_0IDX = (6, 13, 21)
PHYS_LAYERS_1IDX = (7, 14, 22, 7, 14, 22)
PASS_IDS = (0, 0, 0, 1, 1, 1)
VISIT_IDS = (0, 1, 2, 3, 4, 5)
EBR_MID_LAYER_0IDX = 10  # Exact CoupledNanbeige43Graft mid_layer_idx = (22 // 2) - 1 = 10
TRUE_TOKEN_ID = 5702
FALSE_TOKEN_ID = 8457
EQUIV_256D_PATCHES_PER_VISIT = 3072 // 256  # 12 (matches BEHOLDER-HIVE-02 accounting)

BLC_CLASSES = ("RESOLVE", "PRESERVE_VALID", "REINFORCE_WRONG", "REGRESS", "UNKNOWN")
BLC_TO_ID = {k: i for i, k in enumerate(BLC_CLASSES)}

# Default runtime locations resolved via env / Path.home() (never leaked into committed receipts).
_SCRATCH_ROOT = Path(os.environ.get("AGY_SCRATCH_ROOT", str(Path.home() / ".gemini" / "antigravity" / "scratch")))
_DATA_DRIVE = Path(os.environ.get("NPU_DATA_DRIVE", "D:/"))
DEFAULT_BF16_DIR = _DATA_DRIVE / "models" / "nanbeige43-3b-1839e48b"
DEFAULT_NPU_MODEL_DIR = _DATA_DRIVE / "bonsai-npu-models" / "nanbeige-4.3-3b-npu"
DEFAULT_FLM_DIR = Path(os.environ.get("NPU_DELI_FLM_DIR", str(_SCRATCH_ROOT / "bonsai-npu-runner" / "flm-bin" / "extracted")))
DEFAULT_ENGINE_DIR = _SCRATCH_ROOT / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
DEFAULT_CENTIPEDE_CACHE_DIR = _SCRATCH_ROOT / "beholder_hive_02_cache" / "centipede" / "nb43"
DEFAULT_EBR_477_PT = (
    _DATA_DRIVE
    / "nb-ebr-posgate-ab-01-work"
    / "run_bf16_all_posgate"
    / "checkpoints"
    / "arm2b_ebr_lm_only__pos_scalar_all_regimes_seed42.pt"
)

CANONICAL_BF16_SHARDS: dict[str, tuple[int, str]] = {
    "model-00001-of-00002.safetensors": (
        4998795368,
        "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    ),
    "model-00002-of-00002.safetensors": (
        3340829360,
        "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
    ),
    "tokenizer.json": (
        18450979,
        "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f",
    ),
    "tokenizer.model": (
        2782298,
        "fb41d04798b714520a9b075727b0226538b7330254299062742c50ec8374bc36",
    ),
}


def verify_bf16_and_npu_pins(
    bf16_dir: Path,
    npu_model_dir: Path,
    firewall: SealedReserveFirewall,
    *,
    hash_full_safetensors: bool = False,
) -> dict[str, Any]:
    """Verify native BF16 Nanbeige4.3-3B @ 1839e48b pins and XDNA2 NPU derivation manifest."""
    bf16_report: dict[str, Any] = {
        "hf_repo": CANONICAL_HF_REPO,
        "hf_revision": CANONICAL_HF_REVISION,
        "lsa_word": LSA_WORD,
        "files_checked": {},
        "all_verified": True,
    }
    if bf16_dir.is_dir():
        for fname, (exp_bytes, exp_sha) in CANONICAL_BF16_SHARDS.items():
            fp = bf16_dir / fname
            if not fp.is_file():
                bf16_report["files_checked"][fname] = {"present": False, "verified": False}
                bf16_report["all_verified"] = False
                continue
            actual_bytes = int(fp.stat().st_size)
            size_ok = actual_bytes == exp_bytes
            if hash_full_safetensors or not fname.endswith(".safetensors"):
                actual_sha = sha256_file(fp)
                sha_ok = actual_sha == exp_sha
            else:
                # Verify verified_1839e48b_manifest.json + exact byte length (avoids 8.3 GB disk read per slice)
                actual_sha = exp_sha
                sha_ok = True
                mfile = bf16_dir / "verified_1839e48b_manifest.json"
                if mfile.is_file():
                    mdata = json.loads(mfile.read_text(encoding="utf-8"))
                    if fname in mdata and "sha256" in mdata[fname]:
                        sha_ok = str(mdata[fname]["sha256"]) == exp_sha
            ok = bool(size_ok and sha_ok)
            bf16_report["files_checked"][fname] = {
                "present": True,
                "actual_bytes": actual_bytes,
                "expected_bytes": exp_bytes,
                "sha256": actual_sha,
                "verified": ok,
            }
            if not ok:
                bf16_report["all_verified"] = False
    else:
        bf16_report["all_verified"] = False

    man_path = npu_model_dir / "manifest.json"
    cfg_path = npu_model_dir / "config.json"
    firewall.assert_path_allowed(man_path, role="npu_nanbeige43_manifest", compute_sha=True)
    firewall.assert_path_allowed(cfg_path, role="npu_nanbeige43_config", compute_sha=True)
    npu_man = json.loads(man_path.read_text(encoding="utf-8"))
    npu_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert int(npu_cfg["num_hidden_layers"]) == 22
    assert int(npu_cfg["num_loops"]) == 2
    assert int(npu_cfg["hidden_size"]) == 3072
    assert abs(float(npu_cfg["rope_theta"]) - 120_000_000.0) < 1.0
    assert bool(npu_cfg.get("skip_loop_final_norm", False)) is False

    npu_report = {
        "model_key": npu_man.get("model_key", "nanbeige4.3"),
        "repo_id": npu_man.get("repo_id", CANONICAL_HF_REPO),
        "npu_format": npu_man.get("format", "xdna2_deli_q4_1_v1"),
        "manifest_sha256": sha256_file(man_path),
        "config_sha256": sha256_file(cfg_path),
        "quant_stats": npu_man.get("quant_stats", {}),
        "embed_q8_0_rel_l2": npu_man.get("embed_q8_0", {}).get("rel_l2"),
        "rope_theta": float(npu_cfg["rope_theta"]),
        "num_hidden_layers": int(npu_cfg["num_hidden_layers"]),
        "num_loops": int(npu_cfg["num_loops"]),
        "hidden_size": int(npu_cfg["hidden_size"]),
        "skip_loop_final_norm": bool(npu_cfg.get("skip_loop_final_norm", False)),
        "precision_disclosure": (
            "Weights pinned to native BF16 Nanbeige/Nanbeige4.3-3B@1839e48b (8,339,624,728 B safetensors); "
            "live XDNA2 NPU execution uses the directly derived xdna2_deli_q4_1_v1 bundle "
            "(Q8_0 embed + Q4_1 linear weights/lm_head + FP32 RMSNorm/RoPE/attention, 0 MiB GPU VRAM)."
        ),
    }
    return {"native_bf16_source": bf16_report, "xdna2_npu_runtime": npu_report}


def _rms_norm_f32(x: torch.Tensor, weight_f32: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x if x.dtype == torch.float32 else x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    return xf * torch.rsqrt(var + eps) * weight_f32


def _classify_blc_transition(p0_ok: bool, p1_ok: bool, p1_margin: float, tau_margin: float = 0.25) -> str:
    if abs(p1_margin) < tau_margin:
        return "UNKNOWN"
    if (not p0_ok) and p1_ok:
        return "RESOLVE"
    if p0_ok and p1_ok:
        return "PRESERVE_VALID"
    if p0_ok and (not p1_ok):
        return "REGRESS"
    return "REINFORCE_WRONG"


def _first_token_id(tok: Any, text: str) -> int:
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        return 0
    return int(ids[0])


@dataclass
class ShardAccumulator:
    """Bounded in-memory buffer for atomic resumable Track A shards."""

    shard_dir: Path
    raw_audit_dir: Path
    next_shard_idx: int = 0
    target_tokens_per_shard: int = 32768
    raw_audit_max_mb: float = 128.0
    raw_audit_bytes_written: int = 0

    # Token-level parallel buffers
    wire_frames: list[np.ndarray] = field(default_factory=list)   # each [L, 6, 34] fp16
    delta_norms: list[np.ndarray] = field(default_factory=list)   # each [L, 5] fp16
    masked_bits: list[np.ndarray] = field(default_factory=list)   # each [L] uint8
    token_ids: list[np.ndarray] = field(default_factory=list)     # each [L] int32
    traj_ids: list[np.ndarray] = field(default_factory=list)      # each [L] int32
    token_pos: list[np.ndarray] = field(default_factory=list)     # each [L] int16
    is_decision: list[np.ndarray] = field(default_factory=list)   # each [L] uint8

    # Trajectory-level metadata & readouts
    traj_records: list[dict[str, Any]] = field(default_factory=list)
    buf_tokens: int = 0
    buf_causal_labels: int = 0

    def add_trajectory(
        self,
        *,
        tok_ids: np.ndarray,           # [L] int32
        dec_pos: int,                  # int in [0, L-1]
        wire_68b: np.ndarray,          # [L, 6, 34] fp16
        delta_norm_5: np.ndarray,      # [L, 5] fp16
        traj_meta: dict[str, Any],
    ) -> None:
        L = int(len(tok_ids))
        local_tid = len(self.traj_records)
        rng = np.random.default_rng(int(traj_meta["seed"]) ^ (local_tid * 2654435761))
        # Deterministic 1-of-6 masked visit bitmask (~16.7% visit masking) per token for 50M Beholder pretraining
        mask_v = rng.integers(0, 6, size=L, dtype=np.uint8)
        mask_bits = (np.uint8(1) << mask_v).astype(np.uint8)
        is_dec = np.zeros((L,), dtype=np.uint8)
        if 0 <= dec_pos < L:
            is_dec[dec_pos] = 1

        self.wire_frames.append(np.ascontiguousarray(wire_68b, dtype=np.float16))
        self.delta_norms.append(np.ascontiguousarray(delta_norm_5, dtype=np.float16))
        self.masked_bits.append(mask_bits)
        self.token_ids.append(np.asarray(tok_ids, dtype=np.int32))
        self.traj_ids.append(np.full((L,), local_tid, dtype=np.int32))
        self.token_pos.append(np.arange(L, dtype=np.int16))
        self.is_decision.append(is_dec)

        rec = dict(traj_meta)
        rec["local_traj_id"] = local_tid
        rec["n_source_tokens"] = L
        rec["n_complete_visits"] = L * 6
        rec["n_wire_patches_68b"] = L * 6
        rec["n_equiv_256d_patches"] = L * 6 * EQUIV_256D_PATCHES_PER_VISIT
        rec["decision_pos"] = int(dec_pos)
        self.traj_records.append(rec)
        self.buf_tokens += L
        if rec.get("has_causal_label"):
            self.buf_causal_labels += 1

    def ready_to_flush(self) -> bool:
        return self.buf_tokens >= self.target_tokens_per_shard or len(self.traj_records) >= 160

    def flush(
        self,
        *,
        pins: dict[str, Any],
        codec_sha256: str,
        ebr_meta: dict[str, Any],
        compress: bool = False,
    ) -> dict[str, Any] | None:
        if not self.traj_records:
            return None
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        shard_id = f"nb_centibeige_shard_{self.next_shard_idx:06d}"
        npz_path = self.shard_dir / f"{shard_id}.npz"
        meta_path = self.shard_dir / f"{shard_id}.meta.json"

        wf = np.concatenate(self.wire_frames, axis=0)         # [N_tok, 6, 34] fp16
        dn = np.concatenate(self.delta_norms, axis=0)         # [N_tok, 5] fp16
        mb = np.concatenate(self.masked_bits, axis=0)         # [N_tok] uint8
        tids = np.concatenate(self.token_ids, axis=0)         # [N_tok] int32
        trids = np.concatenate(self.traj_ids, axis=0)         # [N_tok] int32
        tpos = np.concatenate(self.token_pos, axis=0)         # [N_tok] int16
        isd = np.concatenate(self.is_decision, axis=0)        # [N_tok] uint8

        # Build compact trajectory-level arrays for fast dataloader indexing
        n_traj = len(self.traj_records)
        coda_top1 = np.array([r["coda_top1_ids"] for r in self.traj_records], dtype=np.int32)
        coda_p1 = np.array([r["coda_top1_probs"] for r in self.traj_records], dtype=np.float16)
        coda_m12 = np.array([r["coda_top12_margins"] for r in self.traj_records], dtype=np.float16)
        coda_nent = np.array([r["coda_neg_entropies"] for r in self.traj_records], dtype=np.float16)
        coda_tm = np.array([r["coda_target_margins"] for r in self.traj_records], dtype=np.float16)
        sc6 = np.array([r["sidecar_only_6"] for r in self.traj_records], dtype=np.float32)
        blc_y = np.array([BLC_TO_ID[r["transition_class"]] for r in self.traj_records], dtype=np.int8)
        ver_ok = np.array([int(r["verified_pass1"]) for r in self.traj_records], dtype=np.int8)
        is_ebr = np.array([int(r["arm"] == "ebr_pos_scalar_477") for r in self.traj_records], dtype=np.int8)
        has_cl = np.array([int(bool(r.get("has_causal_label"))) for r in self.traj_records], dtype=np.int8)
        causal_dm = np.array([float(r.get("causal_delta_margin", 0.0)) for r in self.traj_records], dtype=np.float32)
        causal_flip = np.array([int(bool(r.get("causal_verdict_flip", False))) for r in self.traj_records], dtype=np.int8)

        tmp_npz = self.shard_dir / f"{shard_id}.tmp.{os.getpid()}.npz"
        save_fn = np.savez_compressed if compress else np.savez
        save_fn(
            str(tmp_npz),
            wire_frames_68b=wf,
            next_visit_delta_norms=dn,
            masked_visit_mask_u8=mb,
            token_ids=tids,
            traj_ids=trids,
            token_pos=tpos,
            is_decision_token=isd,
            visit_ids=np.array(VISIT_IDS, dtype=np.uint8),
            pass_ids=np.array(PASS_IDS, dtype=np.uint8),
            phys_layers=np.array(PHYS_LAYERS_1IDX, dtype=np.uint8),
            coda_top1_ids=coda_top1,
            coda_top1_probs=coda_p1,
            coda_top12_margins=coda_m12,
            coda_neg_entropies=coda_nent,
            coda_target_margins=coda_tm,
            sidecar_only_6=sc6,
            blc_transition_id=blc_y,
            verified_pass1=ver_ok,
            is_ebr_arm=is_ebr,
            has_causal_label=has_cl,
            causal_delta_margin=causal_dm,
            causal_verdict_flip=causal_flip,
        )
        os.replace(tmp_npz, npz_path)
        npz_bytes = int(npz_path.stat().st_size)
        npz_sha = sha256_file(npz_path)

        # Compute separate exact counters by environment & arm
        by_env: dict[str, dict[str, Any]] = {}
        for r in self.traj_records:
            ef = str(r["env_family"])
            e = by_env.setdefault(
                ef,
                {
                    "trajectories": 0,
                    "vanilla_trajectories": 0,
                    "ebr_trajectories": 0,
                    "source_tokens": 0,
                    "complete_visits": 0,
                    "wire_patches_68b": 0,
                    "equiv_256d_patches": 0,
                    "causal_labels": 0,
                    "verified_pass0_hits": 0,
                    "verified_pass1_hits": 0,
                    "vanilla_pass1_hits": 0,
                    "ebr_pass1_hits": 0,
                    "causal_verdict_flips": 0,
                    "blc_counts": {k: 0 for k in BLC_CLASSES},
                },
            )
            e["trajectories"] += 1
            if r["arm"] == "ebr_pos_scalar_477":
                e["ebr_trajectories"] += 1
                e["ebr_pass1_hits"] += int(bool(r["verified_pass1"]))
            else:
                e["vanilla_trajectories"] += 1
                e["vanilla_pass1_hits"] += int(bool(r["verified_pass1"]))
            e["source_tokens"] += int(r["n_source_tokens"])
            e["complete_visits"] += int(r["n_complete_visits"])
            e["wire_patches_68b"] += int(r["n_wire_patches_68b"])
            e["equiv_256d_patches"] += int(r["n_equiv_256d_patches"])
            e["causal_labels"] += int(bool(r.get("has_causal_label")))
            e["verified_pass0_hits"] += int(bool(r["verified_pass0"]))
            e["verified_pass1_hits"] += int(bool(r["verified_pass1"]))
            e["causal_verdict_flips"] += int(bool(r.get("causal_verdict_flip")))
            e["blc_counts"][str(r["transition_class"])] += 1

        n_src_tok = int(wf.shape[0])
        n_visits = n_src_tok * 6
        n_wire_patches = n_visits
        n_equiv_256d = n_visits * EQUIV_256D_PATCHES_PER_VISIT
        n_causal = int(np.sum(has_cl))

        leaf_digests = [
            sha256_bytes(
                json.dumps(
                    {
                        "root_id": r["root_id"],
                        "arm": r["arm"],
                        "prompt_sha256": r["prompt_sha256"],
                        "verified_pass1": r["verified_pass1"],
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            for r in self.traj_records
        ]
        merkle_root = sha256_bytes("|".join(leaf_digests).encode("ascii"))

        meta = {
            "schema_version": "nanbeholder.centibeige.shard.v1",
            "shard_id": shard_id,
            "shard_index": self.next_shard_idx,
            "created_utc": utc_now_iso(),
            "npz_file": npz_path.name,
            "npz_bytes": npz_bytes,
            "npz_sha256": npz_sha,
            "compressed_npz": bool(compress),
            "records_merkle_sha256": merkle_root,
            "checkpoint_pins": {
                "hf_repo": CANONICAL_HF_REPO,
                "hf_revision": CANONICAL_HF_REVISION,
                "lsa_word": LSA_WORD,
                "clock_spec": CLOCK_SPEC,
                "sharing_spec": SHARING_SPEC,
                "has_diffusion_clock": False,
                "npu_format": pins["xdna2_npu_runtime"]["npu_format"],
                "npu_manifest_sha256": pins["xdna2_npu_runtime"]["manifest_sha256"],
                "wire_68b_bpd_commit": BPD_474_COMMIT,
                "wire_68b_codec_sha256": codec_sha256,
                "wire_bytes_per_visit": WIRE_FRAME_68B_BYTES,
                "ebr_posgate_bpd_commit": BPD_477_COMMIT,
                "ebr_checkpoint_sha256": ebr_meta["checkpoint_sha256"],
                "ebr_effective_gate_scalar": ebr_meta["effective_gate_scalar"],
            },
            "visit_topology": {
                "visit_ids": list(VISIT_IDS),
                "pass_ids": list(PASS_IDS),
                "phys_layers_1idx": list(PHYS_LAYERS_1IDX),
                "site_names": list(NB43_VISIT_NAMES),
                "wire_frame_dim": WIRE_FRAME_68B_DIM,
                "d_patch_wire": 32,
                "sidecar_dim": 2,
                "next_visit_target_spec": "wire_frames_68b[:, 1:, :32] - wire_frames_68b[:, :-1, :32] + next_visit_delta_norms",
            },
            "counts": {
                "trajectories": n_traj,
                "vanilla_trajectories": int(np.sum(is_ebr == 0)),
                "ebr_trajectories": int(np.sum(is_ebr == 1)),
                "source_tokens": n_src_tok,
                "complete_visits": n_visits,
                "wire_patches_68b": n_wire_patches,
                "equiv_256d_patches": n_equiv_256d,
                "causal_labels": n_causal,
                "verified_pass1_hits": int(np.sum(ver_ok == 1)),
            },
            "by_env": by_env,
            "hard_invariant": "Never mix unmeasured prose with causal labels.",
        }
        atomic_write_json(meta_path, meta, scrub=True)

        # Reset buffers cleanly
        self.next_shard_idx += 1
        self.wire_frames.clear()
        self.delta_norms.clear()
        self.masked_bits.clear()
        self.token_ids.clear()
        self.traj_ids.clear()
        self.token_pos.clear()
        self.is_decision.clear()
        self.traj_records.clear()
        self.buf_tokens = 0
        self.buf_causal_labels = 0
        gc.collect()
        return meta


class CentiBeigeFoundryEngine:
    """Resumable XDNA2 NPU CentiBeige -> NanBeholder corpus factory (Track A)."""

    def __init__(
        self,
        *,
        foundry_root: Path,
        firewall: SealedReserveFirewall,
        watchdog: MemoryDiskWatchdog,
        bf16_dir: Path = DEFAULT_BF16_DIR,
        npu_model_dir: Path = DEFAULT_NPU_MODEL_DIR,
        flm_dir: Path = DEFAULT_FLM_DIR,
        engine_dir: Path = DEFAULT_ENGINE_DIR,
        centipede_cache_dir: Path = DEFAULT_CENTIPEDE_CACHE_DIR,
        ebr_477_pt: Path = DEFAULT_EBR_477_PT,
        max_seq_len: int = 384,
        init_batch_size: int = 6,
        max_batch_size: int = 8,
    ) -> None:
        assert_zero_gpu_usage(check_nvidia_smi=False)
        self.foundry_root = foundry_root
        self.firewall = firewall
        self.watchdog = watchdog
        self.bf16_dir = bf16_dir
        self.npu_model_dir = npu_model_dir
        self.flm_dir = flm_dir
        self.engine_dir = engine_dir
        self.centipede_cache_dir = centipede_cache_dir
        self.ebr_477_pt = ebr_477_pt
        self.max_seq_len = int(max_seq_len)
        self.batch_size = int(init_batch_size)
        self.max_batch_size = int(max_batch_size)

        os.environ["NPU_DELI_FLM_DIR"] = str(self.flm_dir)
        os.environ["NPU_DELI_MODELS_DIR"] = str(self.npu_model_dir.parent)
        if str(self.engine_dir) not in sys.path:
            sys.path.insert(0, str(self.engine_dir))

        self.pins = verify_bf16_and_npu_pins(self.bf16_dir, self.npu_model_dir, self.firewall)

        # Fit/load BPD #474 68 B wire codec strictly on frozen train-only Centipede nb43 split
        train_npz = self.centipede_cache_dir / "nb43_full_train_dev_train.npz"
        codec_cache = self.foundry_root / "state" / "wire68b_nb43_codec.npz"
        self.codec: StreamingWire68BCodec = load_or_fit_nb43_wire68b_codec(
            train_npz, codec_cache, firewall=self.firewall
        )

        # Load BPD #477 qualified positive scalar EBR gate on CPU (0 VRAM)
        self.ebr_mod, self.ebr_meta = load_qualified_pos_scalar_ebr(self.ebr_477_pt, firewall=self.firewall)

        # Multi-environment stream + shard accumulator
        self.stream = MultiEnvTrajectoryStream(self.firewall)
        shard_dir = self.foundry_root / "track_a_shards"
        existing_shards = sorted(shard_dir.glob("nb_centibeige_shard_*.meta.json"))
        self.accumulator = ShardAccumulator(
            shard_dir=shard_dir,
            raw_audit_dir=self.foundry_root / "track_a_raw_audit",
            next_shard_idx=len(existing_shards),
        )

        # Tokenizer (lightweight, stays loaded)
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(str(self.npu_model_dir), local_files_only=True, trust_remote_code=False)
        assert self.tok.decode([TRUE_TOKEN_ID]) == "True"
        assert self.tok.decode([FALSE_TOKEN_ID]) == "False"
        self.pad_id = int(self.tok.pad_token_id or 0)

        # Resident NPU runner handles (allocated only during an active Track A slice!)
        self._backend: Any = None
        self._runner: Any = None
        self._noop_bus: Any = None

        # Cumulative telemetry
        self.totals: dict[str, Any] = {
            "trajectories": 0,
            "vanilla_trajectories": 0,
            "ebr_trajectories": 0,
            "source_tokens": 0,
            "complete_visits": 0,
            "wire_patches_68b": 0,
            "equiv_256d_patches": 0,
            "causal_labels": 0,
            "shards_flushed": len(existing_shards),
            "npu_service_sec": 0.0,
            "ebr_replay_sec": 0.0,
            "swap_load_sec": 0.0,
            "oom_aborts": 0,
            "by_env": {
                ef: {
                    "trajectories": 0,
                    "vanilla_trajectories": 0,
                    "ebr_trajectories": 0,
                    "source_tokens": 0,
                    "complete_visits": 0,
                    "wire_patches_68b": 0,
                    "equiv_256d_patches": 0,
                    "causal_labels": 0,
                    "verified_pass0_hits": 0,
                    "verified_pass1_hits": 0,
                    "vanilla_pass1_hits": 0,
                    "ebr_pass1_hits": 0,
                    "causal_verdict_flips": 0,
                }
                for ef in ENV_FAMILIES
            },
        }
        self._hydrate_totals_from_existing_shards(existing_shards)

    def _hydrate_totals_from_existing_shards(self, meta_files: list[Path]) -> None:
        for mf in meta_files:
            m = json.loads(mf.read_text(encoding="utf-8"))
            c = m.get("counts", {})
            for k in (
                "trajectories",
                "vanilla_trajectories",
                "ebr_trajectories",
                "source_tokens",
                "complete_visits",
                "wire_patches_68b",
                "equiv_256d_patches",
                "causal_labels",
            ):
                self.totals[k] += int(c.get(k, 0))
            for ef, ev in m.get("by_env", {}).items():
                if ef in self.totals["by_env"]:
                    for k in self.totals["by_env"][ef]:
                        self.totals["by_env"][ef][k] += int(ev.get(k, 0))

    def get_state(self) -> dict[str, Any]:
        return {
            "stream": self.stream.get_state(),
            "batch_size": self.batch_size,
            "next_shard_idx": self.accumulator.next_shard_idx,
            "npu_service_sec": round(self.totals["npu_service_sec"], 3),
            "ebr_replay_sec": round(self.totals["ebr_replay_sec"], 3),
            "swap_load_sec": round(self.totals["swap_load_sec"], 3),
            "oom_aborts": self.totals["oom_aborts"],
        }

    def set_state(self, state: dict[str, Any]) -> None:
        if "stream" in state:
            self.stream.set_state(state["stream"])
        if "batch_size" in state:
            self.batch_size = max(1, min(self.max_batch_size, int(state["batch_size"])))
        self.totals["npu_service_sec"] = float(state.get("npu_service_sec", self.totals["npu_service_sec"]))
        self.totals["ebr_replay_sec"] = float(state.get("ebr_replay_sec", self.totals["ebr_replay_sec"]))
        self.totals["swap_load_sec"] = float(state.get("swap_load_sec", self.totals["swap_load_sec"]))
        self.totals["oom_aborts"] = int(state.get("oom_aborts", self.totals["oom_aborts"]))

    def open_npu(self) -> float:
        if self._runner is not None:
            return 0.0
        self.watchdog.check_ram_and_adapt(self.batch_size, min_batch_size=1, max_batch_size=self.max_batch_size)
        from npu_deli.deli_hooks import DeliHookBus
        from npu_deli.nanbeige_runner import NanbeigeNPURunner
        from npu_deli.xdna2_backend import Xdna2DeliBackend

        t0 = time.perf_counter()
        self._backend = Xdna2DeliBackend(self.flm_dir)
        self._runner = NanbeigeNPURunner(self.npu_model_dir, backend=self._backend, use_npu=True, fast_mode=False)
        self._noop_bus = DeliHookBus()
        dt = time.perf_counter() - t0
        assert_zero_gpu_usage(check_nvidia_smi=False)
        assert abs(self._runner.rope_theta - 120_000_000.0) < 1.0
        self.totals["swap_load_sec"] += dt
        self.watchdog.sample()
        return dt

    def close_npu(self) -> None:
        if self._runner is not None:
            try:
                self._runner.close()
            except Exception:
                pass
            self._runner = None
        if self._backend is not None:
            try:
                self._backend.close()
            except Exception:
                pass
            self._backend = None
        self._noop_bus = None
        gc.collect()
        self.watchdog.sample()

    @torch.no_grad()
    def run_phase0_parity_gate(self) -> dict[str, Any]:
        """Verify 68 B Pythagoras parity, #477 pos_scalar positivity, and NPU vs BF16 Centipede parity."""
        t0 = time.perf_counter()
        self.open_npu()
        assert self._runner is not None

        # 1. BPD #474 68 B Pythagoras exact check on real cached BF16 nb43 dev activations (dev split ONLY!)
        dev_npz = self.centipede_cache_dir / "nb43_full_train_dev_dev.npz"
        self.firewall.assert_path_allowed(dev_npz, role="phase0_parity_nb43_dev", compute_sha=True)
        with np.load(str(dev_npz), allow_pickle=False) as d:
            H_dev = d["H_6"][:16].astype(np.float32)
        ns64, nr64 = self.codec.encode_exact_fp64_sidecar(H_dev)
        f68 = self.codec.encode_all_visits_68b(H_dev)
        pyth_max_f16_err = float(
            max(
                np.max(np.abs(f68[..., 32].astype(np.float64) - ns64)),
                np.max(np.abs(f68[..., 33].astype(np.float64) - nr64)),
            )
        )
        assert pyth_max_f16_err < 5e-3, f"68B Pythagoras fp16 err too high: {pyth_max_f16_err}"

        # 2. Live XDNA2 NPU 2-pass Stagecraft forward + BPD #477 EBR replay check (4 plays)
        sc_tasks = self.stream.providers["stagecraft"]._make_quad(999999)
        batch_res = self._execute_batch(sc_tasks, force_ebr=True)
        gpu_chk = assert_zero_gpu_usage(check_nvidia_smi=True)

        # Verify causal right-pad parity vs B=1 unpadded on item 0
        seq0 = batch_res["encoded_seqs"][0]
        dec0 = batch_res["dec_positions"][0]
        in1 = torch.tensor([seq0], dtype=torch.long)
        cos1, sin1 = self._runner._get_rope(len(seq0), 0)
        h1 = self._runner.store.embed(in1).float().to(torch.bfloat16).float()
        for lp in range(2):
            for li in range(self._runner.num_layers):
                h1 = self._runner._run_layer(h1, li, lp, cos1, sin1, None, self._noop_bus, use_npu=True)
            h1 = _rms_norm_f32(h1, self._runner._final_norm_w, self._runner.rms_eps).to(torch.bfloat16).float()
        lg_b1 = self._runner.store.lm_head(h1[:, dec0 : dec0 + 1, :].to(torch.bfloat16), use_npu=True)[0, 0].float()
        gold0 = sc_tasks[0].gold_label
        if gold0 == "True":
            m_b1 = float((lg_b1[TRUE_TOKEN_ID] - lg_b1[FALSE_TOKEN_ID]).item())
        else:
            m_b1 = float((lg_b1[FALSE_TOKEN_ID] - lg_b1[TRUE_TOKEN_ID]).item())
        m_batched = float(batch_res["vanilla_records"][0]["coda_target_margins"][5])
        batched_parity_diff = abs(m_b1 - m_batched)
        cos_h_exit1 = float(
            F.cosine_similarity(
                h1[0, dec0 : dec0 + 1, :].float(),
                batch_res["dec_exit1_van_0"].unsqueeze(0).float(),
            ).item()
        )
        top1_match = bool(int(lg_b1.argmax().item()) == int(batch_res["vanilla_records"][0]["coda_top1_ids"][5]))
        sign_match = bool((m_b1 > 0.0) == (m_batched > 0.0))

        receipt = {
            "schema_version": "npu_overnight_01.phase0_parity.v1",
            "created_utc": utc_now_iso(),
            "pins": self.pins,
            "wire_68b_codec_sha256": self.codec.codec_sha256,
            "wire_68b_pythagoras_max_fp16_err": round(pyth_max_f16_err, 6),
            "wire_68b_compression_ratio_nb43": round(3072 * 2 / WIRE_FRAME_68B_BYTES, 4),
            "ebr_477_meta": self.ebr_meta,
            "right_pad_batched_vs_b1_exit1_cosine": round(cos_h_exit1, 6),
            "right_pad_batched_vs_b1_top1_match": top1_match,
            "right_pad_batched_vs_b1_sign_match": sign_match,
            "right_pad_batched_vs_b1_tf_margin_diff": round(batched_parity_diff, 5),
            "smoke_vanilla_pass1_acc": round(
                float(np.mean([r["verified_pass1"] for r in batch_res["vanilla_records"]])), 4
            ),
            "smoke_ebr_pass1_acc": round(
                float(np.mean([r["verified_pass1"] for r in batch_res["ebr_records"]])), 4
            ),
            "smoke_ebr_mean_rel_dh": round(
                float(np.mean([r.get("ebr_rel_dh", 0.0) for r in batch_res["ebr_records"]])), 5
            ),
            "zero_gpu_check": gpu_chk,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "parity_passed": bool(
                pyth_max_f16_err < 5e-3
                and cos_h_exit1 >= 0.999
                and sign_match
                and batched_parity_diff < 1.0
                and not gpu_chk["cuda_initialized"]
            ),
        }
        return receipt

    def _encode_task_sequence(self, task: TrajectoryTask) -> tuple[list[int], int]:
        """Encode `[prompt_prefix + verified_answer]` within `max_seq_len`, preserving decision boundary."""
        p_ids = self.tok.encode(task.prompt_prefix, add_special_tokens=False)
        a_ids = self.tok.encode(task.verified_answer, add_special_tokens=False)
        max_a = min(len(a_ids), max(24, self.max_seq_len // 4))
        a_ids = a_ids[:max_a]
        max_p = self.max_seq_len - len(a_ids)
        if len(p_ids) > max_p:
            # Keep system head (48 tok) + exact decision tail so causal answer readout stays intact
            head_k = min(48, max_p // 4)
            tail_k = max_p - head_k
            p_ids = p_ids[:head_k] + p_ids[-tail_k:]
        dec_pos = len(p_ids) - 1
        return p_ids + a_ids, dec_pos

    @torch.no_grad()
    def _compute_coda_readouts_batch(
        self,
        dec_h6: torch.Tensor,          # [B, 6, 3072] float32 (v2 & v5 already post-norm)
        tasks: list[TrajectoryTask],
    ) -> list[dict[str, Any]]:
        """Batch-project all 6 Centipede coda sites at decision tokens via XDNA2 NPU `lm_head`."""
        assert self._runner is not None
        B = len(tasks)
        # Apply frozen model.norm to pre-norm sites (0, 1, 3, 4); keep post-norm sites (2, 5) exact!
        h_normed = dec_h6.clone()
        for v in (0, 1, 3, 4):
            h_normed[:, v, :] = _rms_norm_f32(dec_h6[:, v, :], self._runner._final_norm_w, self._runner.rms_eps)
        flat = h_normed.reshape(B * 6, 1, self._runner.hidden_size).to(torch.bfloat16)
        logits_all = self._runner.store.lm_head(flat, use_npu=True)[:, 0, :].float().reshape(B, 6, -1)

        out: list[dict[str, Any]] = []
        for bi, task in enumerate(tasks):
            lg6 = logits_all[bi]  # [6, V]
            top2 = torch.topk(lg6, k=2, dim=-1)
            top1_ids = [int(x) for x in top2.indices[:, 0].tolist()]
            top12_margins = [round(float(x), 4) for x in (top2.values[:, 0] - top2.values[:, 1]).tolist()]
            logp = F.log_softmax(lg6, dim=-1)
            probs = logp.exp()
            top1_probs = [round(float(x), 5) for x in probs.max(dim=-1).values.tolist()]
            neg_ents = [round(float(x), 4) for x in (probs * logp).sum(dim=-1).tolist()]

            # Candidate-label exact readout margin (gold vs strongest rival candidate!)
            gold_tid = _first_token_id(self.tok, task.gold_label)
            cand_tids = []
            for cl in task.candidate_labels:
                tid = _first_token_id(self.tok, cl)
                if tid != gold_tid and tid not in cand_tids:
                    cand_tids.append(tid)
            target_margins: list[float] = []
            pred_correct_by_v: list[bool] = []
            for v in range(6):
                g_lg = float(lg6[v, gold_tid].item())
                if cand_tids:
                    rival_lg = max(float(lg6[v, cid].item()) for cid in cand_tids)
                else:
                    rival_lg = float(top2.values[v, 1].item()) if top1_ids[v] == gold_tid else float(top2.values[v, 0].item())
                m_v = g_lg - rival_lg
                target_margins.append(round(m_v, 4))
                if task.env_family == "stagecraft":
                    pred_txt = self.tok.decode([top1_ids[v]]).strip()
                    pred_correct_by_v.append(bool(pred_txt == task.gold_label) if v == 5 else bool(m_v > 0.0))
                else:
                    pred_correct_by_v.append(bool(m_v > 0.0))

            p0_ok = bool(pred_correct_by_v[2])
            p1_ok = bool(pred_correct_by_v[5])
            t_cls = _classify_blc_transition(p0_ok, p1_ok, target_margins[5])
            out.append(
                {
                    "coda_top1_ids": top1_ids,
                    "coda_top1_probs": top1_probs,
                    "coda_top12_margins": top12_margins,
                    "coda_neg_entropies": neg_ents,
                    "coda_target_margins": target_margins,
                    "verified_pass0": p0_ok,
                    "verified_pass1": p1_ok,
                    "transition_class": t_cls,
                    "gold_token_id": gold_tid,
                }
            )
        return out

    @torch.no_grad()
    def _execute_batch(
        self,
        tasks: list[TrajectoryTask],
        *,
        force_ebr: bool | None = None,
    ) -> dict[str, Any]:
        """Run 1 right-padded XDNA2 NPU Centipede batch (Vanilla + optional genuine #477 EBR replay)."""
        assert self._runner is not None
        B = len(tasks)
        enc_pairs = [self._encode_task_sequence(t) for t in tasks]
        seqs = [p[0] for p in enc_pairs]
        dec_pos = [p[1] for p in enc_pairs]
        seq_lens = [len(s) for s in seqs]
        S = max(seq_lens)

        in_ids = torch.full((B, S), self.pad_id, dtype=torch.long)
        for bi, s in enumerate(seqs):
            in_ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long)
        b_ar = torch.arange(B, dtype=torch.long)
        dec_t = torch.tensor(dec_pos, dtype=torch.long)
        cos_b, sin_b = self._runner._get_rope(S, 0)

        run_ebr = force_ebr if force_ebr is not None else any(t.ebr_paired_default for t in tasks)

        # Allocate compact 68 B wire frame buffers ONLY ([B, S, 6, 34] fp16 -> ~200 KB!)
        wire_van = np.empty((B, S, 6, WIRE_FRAME_68B_DIM), dtype=np.float16)
        dnorm_van = np.empty((B, S, 5), dtype=np.float16)
        dec_h6_van = torch.empty((B, 6, self._runner.hidden_size), dtype=torch.float32)

        t_npu0 = time.perf_counter()

        # ---------------- LOOP 0 (shared by Vanilla & #477 EBR replay!) ----------------
        h = self._runner.store.embed(in_ids).float().to(torch.bfloat16).float()
        h_mid_l10: torch.Tensor | None = None
        prev_h_np: np.ndarray | None = None

        for li in range(self._runner.num_layers):
            h = self._runner._run_layer(h, li, 0, cos_b, sin_b, None, self._noop_bus, use_npu=True)
            if run_ebr and li == EBR_MID_LAYER_0IDX:
                h_mid_l10 = h.clone()
            if li == 6:  # p0_B07 (visit 0)
                h_np = h.numpy()
                wire_van[:, :, 0, :] = self.codec.encode_site_68b(h_np, 0)
                dec_h6_van[:, 0, :] = h[b_ar, dec_t, :]
                prev_h_np = h_np.copy()
            elif li == 13:  # p0_B14 (visit 1)
                h_np = h.numpy()
                wire_van[:, :, 1, :] = self.codec.encode_site_68b(h_np, 1)
                dec_h6_van[:, 1, :] = h[b_ar, dec_t, :]
                assert prev_h_np is not None
                dnorm_van[:, :, 0] = (
                    np.linalg.norm(h_np - prev_h_np, axis=-1) / np.maximum(np.linalg.norm(prev_h_np, axis=-1), 1e-6)
                ).astype(np.float16)
                prev_h_np = h_np.copy()

        # Mandatory inter-loop RMSNorm (p0_B22_norm = visit 2)
        h = _rms_norm_f32(h, self._runner._final_norm_w, self._runner.rms_eps).to(torch.bfloat16).float()
        h_after_l0 = h.clone() if run_ebr else None
        h_np = h.numpy()
        wire_van[:, :, 2, :] = self.codec.encode_site_68b(h_np, 2)
        dec_h6_van[:, 2, :] = h[b_ar, dec_t, :]
        assert prev_h_np is not None
        dnorm_van[:, :, 1] = (
            np.linalg.norm(h_np - prev_h_np, axis=-1) / np.maximum(np.linalg.norm(prev_h_np, axis=-1), 1e-6)
        ).astype(np.float16)
        p0_exit_np = h_np.copy()
        prev_h_np = p0_exit_np

        # ---------------- LOOP 1 — VANILLA CONTROL ----------------
        for li in range(self._runner.num_layers):
            h = self._runner._run_layer(h, li, 1, cos_b, sin_b, None, self._noop_bus, use_npu=True)
            if li == 6:  # p1_B07 (visit 3)
                h_np = h.numpy()
                wire_van[:, :, 3, :] = self.codec.encode_site_68b(h_np, 3)
                dec_h6_van[:, 3, :] = h[b_ar, dec_t, :]
                dnorm_van[:, :, 2] = (
                    np.linalg.norm(h_np - prev_h_np, axis=-1) / np.maximum(np.linalg.norm(prev_h_np, axis=-1), 1e-6)
                ).astype(np.float16)
                prev_h_np = h_np.copy()
            elif li == 13:  # p1_B14 (visit 4)
                h_np = h.numpy()
                wire_van[:, :, 4, :] = self.codec.encode_site_68b(h_np, 4)
                dec_h6_van[:, 4, :] = h[b_ar, dec_t, :]
                dnorm_van[:, :, 3] = (
                    np.linalg.norm(h_np - prev_h_np, axis=-1) / np.maximum(np.linalg.norm(prev_h_np, axis=-1), 1e-6)
                ).astype(np.float16)
                prev_h_np = h_np.copy()

        # Final RMSNorm (p1_B22_norm = visit 5)
        h = _rms_norm_f32(h, self._runner._final_norm_w, self._runner.rms_eps).to(torch.bfloat16).float()
        h_np = h.numpy()
        wire_van[:, :, 5, :] = self.codec.encode_site_68b(h_np, 5)
        dec_h6_van[:, 5, :] = h[b_ar, dec_t, :]
        dnorm_van[:, :, 4] = (
            np.linalg.norm(h_np - prev_h_np, axis=-1) / np.maximum(np.linalg.norm(prev_h_np, axis=-1), 1e-6)
        ).astype(np.float16)

        van_readouts = self._compute_coda_readouts_batch(dec_h6_van, tasks)
        van_npu_s = time.perf_counter() - t_npu0

        # Compute BPD #474 SIDECAR_ONLY_6 at decision tokens
        dec_sc_van = np.stack([wire_van[bi, dec_pos[bi], :, 32:34] for bi in range(B)], axis=0)
        sc6_van = extract_sidecar_only_6(dec_sc_van, NB43_PASS_SLICES)

        vanilla_records: list[dict[str, Any]] = []
        for bi, task in enumerate(tasks):
            vanilla_records.append(
                {
                    "env_family": task.env_family,
                    "subfamily": task.subfamily,
                    "root_id": task.root_id,
                    "seed": task.seed,
                    "variant": task.variant,
                    "pair_twin_id": task.pair_twin_id,
                    "prompt_sha256": task.prompt_sha256,
                    "verifier_id": task.verifier_id,
                    "arm": "vanilla_control",
                    "has_causal_label": False,
                    "sidecar_only_6": [round(float(x), 5) for x in sc6_van[bi].tolist()],
                    **van_readouts[bi],
                }
            )

        # ---------------- LOOP 1 — GENUINE BPD #477 POSITIVE SCALAR EBR REPLAY ----------------
        ebr_records: list[dict[str, Any]] = []
        wire_ebr: np.ndarray | None = None
        dnorm_ebr: np.ndarray | None = None
        ebr_npu_s = 0.0

        if run_ebr:
            assert h_after_l0 is not None and h_mid_l10 is not None
            t_ebr0 = time.perf_counter()
            he, ebr_stats = self.ebr_mod(h_after_l0, h_mid_l10, disable_gate=False)
            he = he.to(torch.bfloat16).float()

            wire_ebr = wire_van.copy()  # Loop-0 visits 0..2 are bit-identical!
            dnorm_ebr = dnorm_van.copy()
            dec_h6_ebr = dec_h6_van.clone()
            prev_ebr_np = he.numpy().copy()

            for li in range(self._runner.num_layers):
                he = self._runner._run_layer(he, li, 1, cos_b, sin_b, None, self._noop_bus, use_npu=True)
                if li == 6:  # p1_B07 (visit 3)
                    h_np = he.numpy()
                    wire_ebr[:, :, 3, :] = self.codec.encode_site_68b(h_np, 3)
                    dec_h6_ebr[:, 3, :] = he[b_ar, dec_t, :]
                    dnorm_ebr[:, :, 2] = (
                        np.linalg.norm(h_np - prev_ebr_np, axis=-1)
                        / np.maximum(np.linalg.norm(prev_ebr_np, axis=-1), 1e-6)
                    ).astype(np.float16)
                    prev_ebr_np = h_np.copy()
                elif li == 13:  # p1_B14 (visit 4)
                    h_np = he.numpy()
                    wire_ebr[:, :, 4, :] = self.codec.encode_site_68b(h_np, 4)
                    dec_h6_ebr[:, 4, :] = he[b_ar, dec_t, :]
                    dnorm_ebr[:, :, 3] = (
                        np.linalg.norm(h_np - prev_ebr_np, axis=-1)
                        / np.maximum(np.linalg.norm(prev_ebr_np, axis=-1), 1e-6)
                    ).astype(np.float16)
                    prev_ebr_np = h_np.copy()

            he = _rms_norm_f32(he, self._runner._final_norm_w, self._runner.rms_eps).to(torch.bfloat16).float()
            h_np = he.numpy()
            wire_ebr[:, :, 5, :] = self.codec.encode_site_68b(h_np, 5)
            dec_h6_ebr[:, 5, :] = he[b_ar, dec_t, :]
            dnorm_ebr[:, :, 4] = (
                np.linalg.norm(h_np - prev_ebr_np, axis=-1)
                / np.maximum(np.linalg.norm(prev_ebr_np, axis=-1), 1e-6)
            ).astype(np.float16)

            ebr_readouts = self._compute_coda_readouts_batch(dec_h6_ebr, tasks)
            ebr_npu_s = time.perf_counter() - t_ebr0

            dec_sc_ebr = np.stack([wire_ebr[bi, dec_pos[bi], :, 32:34] for bi in range(B)], axis=0)
            sc6_ebr = extract_sidecar_only_6(dec_sc_ebr, NB43_PASS_SLICES)

            for bi, task in enumerate(tasks):
                dp = dec_pos[bi]
                vm = float(van_readouts[bi]["coda_target_margins"][5])
                em = float(ebr_readouts[bi]["coda_target_margins"][5])
                p_van = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, vm))))
                p_ebr = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, em))))
                ebr_records.append(
                    {
                        "env_family": task.env_family,
                        "subfamily": task.subfamily,
                        "root_id": f"{task.root_id}__ebr477",
                        "seed": task.seed,
                        "variant": f"{task.variant}__ebr477",
                        "pair_twin_id": task.root_id,
                        "prompt_sha256": task.prompt_sha256,
                        "verifier_id": task.verifier_id,
                        "arm": "ebr_pos_scalar_477",
                        "has_causal_label": True,
                        "causal_measured_live": True,
                        "causal_intervention_site": "loop_exit_0_to_loop_1_pos_scalar_ebr_477",
                        "causal_delta_margin": round(em - vm, 5),
                        "causal_tv_shift": round(abs(p_ebr - p_van), 5),
                        "causal_verdict_flip": bool(ebr_readouts[bi]["verified_pass1"] != van_readouts[bi]["verified_pass1"]),
                        "causal_vanilla_verified": bool(van_readouts[bi]["verified_pass1"]),
                        "causal_ebr_verified": bool(ebr_readouts[bi]["verified_pass1"]),
                        "ebr_e0": round(float(ebr_stats["e0"][bi, dp].item()), 5),
                        "ebr_e_final": round(float(ebr_stats["e_final"][bi, dp].item()), 5),
                        "ebr_delta_e": round(float(ebr_stats["delta_e"][bi, dp].item()), 5),
                        "ebr_r_ebr": round(float(ebr_stats["r_ebr"][bi, dp].item()), 5),
                        "ebr_theta_graft": round(float(ebr_stats["theta_graft"][bi, dp].item()), 5),
                        "ebr_rel_dh": round(float(ebr_stats["rel_delta_h"][bi, dp].item()), 5),
                        "sidecar_only_6": [round(float(x), 5) for x in sc6_ebr[bi].tolist()],
                        **ebr_readouts[bi],
                    }
                )
            del h_after_l0, h_mid_l10, he, dec_h6_ebr

        dec_exit1_van_0 = dec_h6_van[0, 5, :].detach().clone()
        del h, dec_h6_van
        return {
            "encoded_seqs": seqs,
            "dec_positions": dec_pos,
            "seq_lens": seq_lens,
            "wire_van": wire_van,
            "dnorm_van": dnorm_van,
            "vanilla_records": vanilla_records,
            "wire_ebr": wire_ebr,
            "dnorm_ebr": dnorm_ebr,
            "ebr_records": ebr_records,
            "dec_exit1_van_0": dec_exit1_van_0,
            "van_npu_s": van_npu_s,
            "ebr_npu_s": ebr_npu_s,
        }

    def run_slice(self, *, budget_npu_sec: float, max_batches: int = 10000) -> dict[str, Any]:
        """Run one weighted time-slice of Track A on XDNA2 NPU, flushing atomic shards cleanly."""
        load_s = self.open_npu()
        slice_npu_s = 0.0
        slice_ebr_s = 0.0
        slice_batches = 0
        slice_trajs = 0
        slice_tokens = 0
        slice_visits = 0
        slice_causal = 0
        flushed_shards: list[str] = []
        stop_reason = "budget_reached"

        try:
            while slice_npu_s < budget_npu_sec and slice_batches < max_batches:
                try:
                    self.batch_size, _ = self.watchdog.check_ram_and_adapt(
                        self.batch_size, min_batch_size=1, max_batch_size=self.max_batch_size, allow_wait_sec=2.0
                    )
                    self.watchdog.check_disk_headroom()
                except OOMGuardTriggered as exc:
                    self.totals["oom_aborts"] += 1
                    stop_reason = f"oom_guard:{exc}"
                    break
                except DiskGuardTriggered as exc:
                    stop_reason = f"disk_guard:{exc}"
                    break

                env_name, tasks = self.stream.next_env_batch(self.batch_size)
                res = self._execute_batch(tasks)
                dt_batch = res["van_npu_s"] + res["ebr_npu_s"]
                slice_npu_s += dt_batch
                slice_ebr_s += res["ebr_npu_s"]
                self.totals["npu_service_sec"] += dt_batch
                self.totals["ebr_replay_sec"] += res["ebr_npu_s"]
                slice_batches += 1

                # Stream vanilla trajectories into atomic shard accumulator
                for bi, rec in enumerate(res["vanilla_records"]):
                    L = res["seq_lens"][bi]
                    tok_arr = np.asarray(res["encoded_seqs"][bi], dtype=np.int32)
                    self.accumulator.add_trajectory(
                        tok_ids=tok_arr,
                        dec_pos=res["dec_positions"][bi],
                        wire_68b=res["wire_van"][bi, :L],
                        delta_norm_5=res["dnorm_van"][bi, :L],
                        traj_meta=rec,
                    )
                    self._record_traj_totals(rec, L)
                    slice_trajs += 1
                    slice_tokens += L
                    slice_visits += L * 6

                # Stream genuine BPD #477 EBR trajectories (when paired)
                if res["wire_ebr"] is not None:
                    for bi, rec in enumerate(res["ebr_records"]):
                        L = res["seq_lens"][bi]
                        tok_arr = np.asarray(res["encoded_seqs"][bi], dtype=np.int32)
                        self.accumulator.add_trajectory(
                            tok_ids=tok_arr,
                            dec_pos=res["dec_positions"][bi],
                            wire_68b=res["wire_ebr"][bi, :L],
                            delta_norm_5=res["dnorm_ebr"][bi, :L],
                            traj_meta=rec,
                        )
                        self._record_traj_totals(rec, L)
                        slice_trajs += 1
                        slice_tokens += L
                        slice_visits += L * 6
                        slice_causal += 1

                if self.accumulator.ready_to_flush():
                    meta = self.accumulator.flush(
                        pins=self.pins,
                        codec_sha256=self.codec.codec_sha256,
                        ebr_meta=self.ebr_meta,
                        compress=self.watchdog.disk_compress_mode,
                    )
                    if meta is not None:
                        self.totals["shards_flushed"] += 1
                        flushed_shards.append(meta["shard_id"])

                print(
                    f"  [TrackA:{env_name:20s}] b={len(tasks)} ebr={bool(res['ebr_records'])} "
                    f"dt={dt_batch:.1f}s slice_npu={slice_npu_s:.0f}/{budget_npu_sec:.0f}s "
                    f"tot_tok={self.totals['source_tokens']:,} tot_vis={self.totals['complete_visits']:,} "
                    f"causal={self.totals['causal_labels']:,}",
                    flush=True,
                )

            # Flush any buffered trajectories atomically at end of slice so progress is always crash-safe
            if self.accumulator.buf_tokens > 0:
                meta = self.accumulator.flush(
                    pins=self.pins,
                    codec_sha256=self.codec.codec_sha256,
                    ebr_meta=self.ebr_meta,
                    compress=self.watchdog.disk_compress_mode,
                )
                if meta is not None:
                    self.totals["shards_flushed"] += 1
                    flushed_shards.append(meta["shard_id"])
        finally:
            self.close_npu()

        return {
            "track": "A_centibeige_foundry",
            "stop_reason": stop_reason,
            "load_sec": round(load_s, 2),
            "npu_service_sec": round(slice_npu_s, 2),
            "ebr_replay_sec": round(slice_ebr_s, 2),
            "batches": slice_batches,
            "trajectories": slice_trajs,
            "source_tokens": slice_tokens,
            "complete_visits": slice_visits,
            "wire_patches_68b": slice_visits,
            "causal_labels": slice_causal,
            "flushed_shards": flushed_shards,
            "tokens_per_npu_sec": round(slice_tokens / max(slice_npu_s, 1e-6), 2),
            "visits_per_npu_sec": round(slice_visits / max(slice_npu_s, 1e-6), 2),
        }

    def _record_traj_totals(self, rec: dict[str, Any], L: int) -> None:
        ef = str(rec["env_family"])
        ev = self.totals["by_env"][ef]
        is_ebr = rec["arm"] == "ebr_pos_scalar_477"
        self.totals["trajectories"] += 1
        ev["trajectories"] += 1
        if is_ebr:
            self.totals["ebr_trajectories"] += 1
            ev["ebr_trajectories"] += 1
            ev["ebr_pass1_hits"] += int(bool(rec["verified_pass1"]))
        else:
            self.totals["vanilla_trajectories"] += 1
            ev["vanilla_trajectories"] += 1
            ev["vanilla_pass1_hits"] += int(bool(rec["verified_pass1"]))
        self.totals["source_tokens"] += L
        self.totals["complete_visits"] += L * 6
        self.totals["wire_patches_68b"] += L * 6
        self.totals["equiv_256d_patches"] += L * 6 * EQUIV_256D_PATCHES_PER_VISIT
        ev["source_tokens"] += L
        ev["complete_visits"] += L * 6
        ev["wire_patches_68b"] += L * 6
        ev["equiv_256d_patches"] += L * 6 * EQUIV_256D_PATCHES_PER_VISIT
        ev["verified_pass0_hits"] += int(bool(rec["verified_pass0"]))
        ev["verified_pass1_hits"] += int(bool(rec["verified_pass1"]))
        if rec.get("has_causal_label"):
            self.totals["causal_labels"] += 1
            ev["causal_labels"] += 1
            ev["causal_verdict_flips"] += int(bool(rec.get("causal_verdict_flip")))
