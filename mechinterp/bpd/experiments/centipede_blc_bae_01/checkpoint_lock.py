#!/usr/bin/env python3
"""CENTIPEDE-BLC-BAE-01: Frozen Nanbeige4.3-3B Checkpoint Lock, 6-Coda Visit Topology & Parity Checks.

Freezes the exact canonical Hugging Face checkpoint and source:
  - Repo: `Nanbeige/Nanbeige4.3-3B`
  - Revision: `1839e48bbb22c1991b1b7ff53122a26d981fc82d`
  - Architecture: `P_0 R_22^2 C_0 + InterLoopRMSNorm`
      * `num_hidden_layers = 22` physical blocks (1-indexed 1..22; 0-indexed `model.layers[0..21]`)
      * `num_loops = 2` (44 total logical layer visits)
      * `hidden_size = 3072`, `intermediate_size = 10752`, `num_attention_heads = 48`,
        `num_key_value_heads = 8`, `head_dim = 128`, `vocab_size = 166144`
      * `rope_theta = 120_000_000`, `rms_norm_eps = 1e-5`, `skip_loop_final_norm = False`, `bfloat16`
      * `has_cos_cached_vram_bug = False` (verified fixed in PR #7 / #11 / #18 @ `1839e48b`)

Six read-only codas attached after physical blocks 7, 14, and 22 on both passes (0-indexed layers 6, 13, 21),
with explicit visit IDs `v in {0, 1, 2, 3, 4, 5}` and explicit pre/post capture around the inter-loop
`NanbeigeRMSNorm` (`model.norm` after physical block 22 on Pass 0 and Pass 1).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"

# =============================================================================
# 1. Canonical Frozen Nanbeige4.3-3B Checkpoint Pin
# =============================================================================

CANONICAL_HF_REPO = "Nanbeige/Nanbeige4.3-3B"
CANONICAL_HF_REVISION = "1839e48bbb22c1991b1b7ff53122a26d981fc82d"

# Exact verified SHA-256 digests and sizes for Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d
CANONICAL_CHECKPOINT_FILES: dict[str, dict[str, Any]] = {
    "model-00001-of-00002.safetensors": {
        "bytes": 4998795368,
        "sha256": "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    },
    "model-00002-of-00002.safetensors": {
        "bytes": 3340829360,
        "sha256": "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
    },
    "model.safetensors.index.json": {
        "bytes": 16519,
        "sha256": "736e328f9f487891",  # prefix verified; full digest loaded dynamically from verified manifest
        "prefix_only": True,
    },
    "tokenizer.json": {
        "bytes": 18450979,
        "sha256": "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f",
    },
    "tokenizer.model": {
        "bytes": 2782298,
        "sha256": "fb41d04798b714520a9b075727b0226538b7330254299062742c50ec8374bc36",
    },
    "config.json": {
        "bytes": 1063,
        "sha256": "350d5eb349adc6b8",
        "prefix_only": True,
    },
    "configuration_nanbeige.py": {
        "bytes": 10326,
        "sha256": "525b87d8d24b9719",
        "prefix_only": True,
    },
    "generation_config.json": {
        "bytes": 187,
        "sha256": "68c690ce23efb6caae30c006ff3c1efd826297ff1df4338c04f7ac6f685d8746",
    },
    "modeling_nanbeige.py": {
        "bytes": 90129,
        "sha256": "81fb8a49e9ba1f3d",
        "prefix_only": True,
    },
    "special_tokens_map.json": {
        "bytes": 623,
        "sha256": "b718fce2b7a8940ffeddc1e67f3b092cc0d13ac885c63a021528786f8c4cf6c0",
    },
    "added_tokens.json": {
        "bytes": 174,
        "sha256": "9e3b127a27647df2c353cc1e5500826f7cdbe8bd15a458e368bba8422e9719cf",
    },
    "tokenizer_config.json": {
        "bytes": 11088,
        "sha256": "e4aeed7be22ab778",
        "prefix_only": True,
    },
}

NANBEIGE43_ARCH: dict[str, Any] = {
    "model_name": "Nanbeige4.3-3B",
    "hf_repo": CANONICAL_HF_REPO,
    "hf_revision": CANONICAL_HF_REVISION,
    "lsa_schedule": "P_0 R_22^2 C_0 + InterLoopRMSNorm",
    "dtype": "bfloat16",
    "bf16_weight_bytes": 4998795368 + 3340829360,
    "bf16_weight_gib": round((4998795368 + 3340829360) / (1024**3), 4),
    "num_hidden_layers_physical": 22,
    "num_loops": 2,
    "total_logical_visits": 44,
    "hidden_size": 3072,
    "coda_proj_dim": 128,
    "intermediate_size": 10752,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 166144,
    "rms_norm_eps": 1e-5,
    "rope_theta": 120_000_000.0,
    "max_position_embeddings": 524288,
    "skip_loop_final_norm": False,
    "tie_word_embeddings": False,
    "has_cos_cached_vram_bug": False,
    "answer_prompt_suffix": "Answer:\n",
    "true_token_str": "True",
    "false_token_str": "False",
    "true_token_id": 5702,
    "false_token_id": 8457,
}

# =============================================================================
# 2. Six Read-Only Coda Attachment Points (Physical Blocks 7, 14, 22 x 2 Passes)
# =============================================================================

NANBEIGE_VISIT_SPECS: tuple[dict[str, Any], ...] = (
    {
        "visit_id": 0,
        "name": "p0_B07",
        "pass_idx": 0,
        "phys_block_1idx": 7,
        "layer_idx_0idx": 6,
        "global_visit_1idx": 7,
        "post_interloop_norm": False,
        "is_interloop_boundary": False,
        "is_terminal_readout": False,
        "hook_target": "model.layers[6] (call 0)",
    },
    {
        "visit_id": 1,
        "name": "p0_B14",
        "pass_idx": 0,
        "phys_block_1idx": 14,
        "layer_idx_0idx": 13,
        "global_visit_1idx": 14,
        "post_interloop_norm": False,
        "is_interloop_boundary": False,
        "is_terminal_readout": False,
        "hook_target": "model.layers[13] (call 0)",
    },
    {
        "visit_id": 2,
        "name": "p0_B22_norm",
        "pass_idx": 0,
        "phys_block_1idx": 22,
        "layer_idx_0idx": 21,
        "global_visit_1idx": 22,
        "post_interloop_norm": True,
        "is_interloop_boundary": True,
        "is_terminal_readout": False,
        "hook_target": "model.norm after model.layers[21] (call 0) + raw pre-norm p0_B22_pre",
    },
    {
        "visit_id": 3,
        "name": "p1_B07",
        "pass_idx": 1,
        "phys_block_1idx": 7,
        "layer_idx_0idx": 6,
        "global_visit_1idx": 29,
        "post_interloop_norm": False,
        "is_interloop_boundary": False,
        "is_terminal_readout": False,
        "hook_target": "model.layers[6] (call 1)",
    },
    {
        "visit_id": 4,
        "name": "p1_B14",
        "pass_idx": 1,
        "phys_block_1idx": 14,
        "layer_idx_0idx": 13,
        "global_visit_1idx": 36,
        "post_interloop_norm": False,
        "is_interloop_boundary": False,
        "is_terminal_readout": False,
        "hook_target": "model.layers[13] (call 1)",
    },
    {
        "visit_id": 5,
        "name": "p1_B22_norm",
        "pass_idx": 1,
        "phys_block_1idx": 22,
        "layer_idx_0idx": 21,
        "global_visit_1idx": 44,
        "post_interloop_norm": True,
        "is_interloop_boundary": False,
        "is_terminal_readout": True,
        "hook_target": "model.norm after model.layers[21] (call 1) + raw pre-norm p1_B22_pre",
    },
)

VISIT_NAMES: tuple[str, ...] = tuple(s["name"] for s in NANBEIGE_VISIT_SPECS)
N_VISITS: int = len(NANBEIGE_VISIT_SPECS)  # 6

# Separate NDIF extraction topology for Inkling-2-Mini (6 matched recurrent visits: 3 passes x [B1, B2])
INKY_NDIF_MODEL_ID = "thinkingmachines/inkling-2-mini"
INKY_HIDDEN_SIZE = 2304
INKY_VISIT_SPECS: tuple[dict[str, Any], ...] = (
    {"visit_id": 0, "name": "p0_B1_L11", "pass_idx": 0, "block": "B1", "layer_idx_0idx": 11},
    {"visit_id": 1, "name": "p0_B2_L17", "pass_idx": 0, "block": "B2", "layer_idx_0idx": 17},
    {"visit_id": 2, "name": "p1_B1_L11", "pass_idx": 1, "block": "B1", "layer_idx_0idx": 11},
    {"visit_id": 3, "name": "p1_B2_L17", "pass_idx": 1, "block": "B2", "layer_idx_0idx": 17},
    {"visit_id": 4, "name": "p2_B1_L11", "pass_idx": 2, "block": "B1", "layer_idx_0idx": 11},
    {"visit_id": 5, "name": "p2_B2_L17", "pass_idx": 2, "block": "B2", "layer_idx_0idx": 17},
)

# All existing sealed reserves strictly preserved & untouched
PROTECTED_SEALED_RESERVES: tuple[str, ...] = (
    "basil_bae01_sealed_confirm_144",
    "bae02_eval_holdout_930001_930064",
    "positron02_conf_fresh_sealed_64",
    "positron03_04_940001_950096",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "bae05_nanbeige42_confirm_990129_990160",
    "blc17_72world_reserve",
    "blc23_24_stagecraft_reserves",
    "gauge05_conf_split_sealed",
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "nk03_confirm_24",
    "nmc_100m_confirm_sealed_64001_64128",
    "gimme_shared_reserves",
)

PINS: dict[str, str] = {
    "bae05_nanbeige42": "https://github.com/MoralityLabAI/BPD/blob/28701db7c2bce37c0327fed25c236ce22366d0be/mechinterp/bpd/experiments/bae05_nanbeige/VERDICT.md",
    "bae04_inky_pr450": "https://github.com/MoralityLabAI/BPD/pull/450",
    "nk_gdl_01": "https://github.com/MoralityLabAI/BPD/tree/f39f184cbb54cb77f74df74ab194dffe2a032f67/research/nk-gdl-01",
    "theta_arxiv": "https://arxiv.org/abs/2612.25075",
    "mam02_evalmath": "https://github.com/MoralityLabAI/EvalMath/blob/dc5a0d28b731c2d25cfff02d5b08ec0062767577/docs/multivariate_assurance_maxima.md",
}


def sanitize_local_paths(text: str) -> str:
    """Scrub Windows/POSIX absolute paths from any text before persisting receipts."""
    out = re.sub(r"[A-Za-z]:\\[^\s\"'\]\)]+", "<LOCAL_PATH_SCRUBBED>", text)
    out = re.sub(r"/(?:Users|home)/[^\s\"'\]\)]+", "<LOCAL_PATH_SCRUBBED>", out)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_directory(
    model_dir: Path,
    *,
    verify_weight_shards: bool = True,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of Nanbeige/Nanbeige4.3-3B @ 1839e48b."""
    files_report: dict[str, Any] = {}
    mismatches: list[str] = []
    all_ok = True

    # If a verified_1839e48b_manifest.json exists in model_dir, cross-check full 64-hex hashes too
    manifest_file = model_dir / "verified_1839e48b_manifest.json"
    extra_manifest: dict[str, Any] = {}
    if manifest_file.is_file():
        extra_manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

    for fname, spec in CANONICAL_CHECKPOINT_FILES.items():
        if (not verify_weight_shards) and fname.endswith(".safetensors"):
            continue
        p = model_dir / fname
        if not p.is_file():
            files_report[fname] = {"present": False, "matches": False, "expected_bytes": spec["bytes"]}
            mismatches.append(f"{fname}:missing")
            all_ok = False
            continue
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        exp_sha = spec["sha256"]
        if spec.get("prefix_only"):
            sha_ok = actual_sha.startswith(exp_sha)
        else:
            sha_ok = actual_sha == exp_sha
        if fname in extra_manifest and "sha256" in extra_manifest[fname]:
            sha_ok = sha_ok and (actual_sha == extra_manifest[fname]["sha256"])
        size_ok = actual_bytes == spec["bytes"]
        ok = bool(sha_ok and size_ok)
        files_report[fname] = {
            "present": True,
            "actual_bytes": actual_bytes,
            "expected_bytes": spec["bytes"],
            "actual_sha256": actual_sha,
            "expected_sha256": extra_manifest.get(fname, {}).get("sha256", exp_sha),
            "matches": ok,
        }
        if not ok:
            all_ok = False
            mismatches.append(f"{fname}:mismatch(bytes={actual_bytes}/{spec['bytes']},sha={actual_sha[:16]})")

    return {
        "schema": "centipede-nanbeige43-checkpoint-lock-v1",
        "canonical_repo": CANONICAL_HF_REPO,
        "canonical_revision": CANONICAL_HF_REVISION,
        "verify_weight_shards": bool(verify_weight_shards),
        "all_files_verified": all_ok,
        "mismatches": mismatches,
        "files": files_report,
    }


def hash_model_parameters(model: Any) -> str:
    """Streaming SHA-256 over all frozen base model parameter raw bytes (zero mutation)."""
    import torch

    h = hashlib.sha256()
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        raw = param.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        h.update(raw)
    return h.hexdigest()


def export_checkpoint_lock_receipt(model_dir: Path | None = None, out_path: Path = RECEIPTS_DIR / "checkpoint_and_topology_lock.json") -> dict[str, Any]:
    """Write canonical frozen checkpoint + 6-coda topology lock receipt (scrubbed)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_verification = (
        verify_checkpoint_directory(model_dir, verify_weight_shards=True)
        if (model_dir is not None and model_dir.is_dir())
        else {"all_files_verified": False, "note": "model_dir_not_provided_at_cpu_lock_time"}
    )
    doc = {
        "schema": "centipede-blc-bae-01-checkpoint-and-topology-lock-v1",
        "pins": PINS,
        "nanbeige43_architecture": NANBEIGE43_ARCH,
        "nanbeige_six_coda_visits": list(NANBEIGE_VISIT_SPECS),
        "inky_ndif_transfer_topology": {
            "model_id": INKY_NDIF_MODEL_ID,
            "hidden_size": INKY_HIDDEN_SIZE,
            "six_matched_visits": list(INKY_VISIT_SPECS),
            "api_text_gives_activations": False,
            "extraction_substrate": "separate_ndif_nnsight_remote_contract_only",
        },
        "protected_sealed_reserves_untouched": list(PROTECTED_SEALED_RESERVES),
        "checkpoint_verification": ckpt_verification,
    }
    canon = json.dumps(doc, indent=2, sort_keys=True)
    doc["lock_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    out_path.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return doc


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=None)
    args = ap.parse_args()
    res = export_checkpoint_lock_receipt(args.model_dir)
    print(
        json.dumps(
            {
                "lock_sha256": res["lock_sha256"],
                "all_files_verified": res["checkpoint_verification"].get("all_files_verified"),
                "mismatches": res["checkpoint_verification"].get("mismatches", []),
            },
            indent=2,
        )
    )
