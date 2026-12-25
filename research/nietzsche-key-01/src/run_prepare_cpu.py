"""CPU preparation & preregistration freeze for NIETZSCHE-KEY-01.

Generates all strictly disjoint root splits (qualify_12, cal_96, dev_seen_72,
dev_unseen_72, sealed confirm_seen_72, sealed confirm_unseen_72), checks Basil-1B
tokenizer alignment on CPU, verifies frozen checkpoint SHA-256 hashes, and writes
PREREGISTRATION.json and SPLITS_MANIFEST.json BEFORE any GPU execution.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
import types
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .workload import (
    ALL_FAMILIES,
    FAMILY_DOMAIN,
    SEEN_FAMILIES,
    SPLIT_SPECS,
    UNSEEN_FAMILIES,
    WORKLOAD_SCHEMA,
    canonical_json,
    generate_all_splits,
    sha256_text,
)

BASIL_HF_REPO = "Rhine-AI/basil-1b"
BASIL_HF_REVISION = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
BASIL_UPSTREAM_COMMIT = "e3a743a21e294576e3daacb8799cbf51a4f2185c"
EVALMATH_PINNED_COMMIT = "3f79deadc4aa94baecdbb49031e701ca63289d19"
BPD_BASE_COMMIT = "f0b81303995b429b9d60b3f73bf88cec59145df2"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_basil_chat_tokenizer(ckpt_dir: Path, basil_src_dir: Path):
    """Load official Basil ChatTokenizer purely on CPU without importing Triton."""
    src_str = str(basil_src_dir)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    if "basil_infer" not in sys.modules:
        pkg = types.ModuleType("basil_infer")
        pkg.__path__ = [str(basil_src_dir / "basil_infer")]  # type: ignore[attr-defined]
        pkg.__package__ = "basil_infer"
        sys.modules["basil_infer"] = pkg
    formatting = importlib.import_module("basil_infer.formatting")
    cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
    tok = formatting.ChatTokenizer(ckpt_dir / "tokenizer", cfg["special_tokens"])
    return tok, cfg


def build_preregistration_and_splits(
    *,
    repo_study_dir: Path,
    work_dir: Path,
    ckpt_dir: Path,
    basil_src_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    splits = generate_all_splits()
    tok, cfg = load_basil_chat_tokenizer(ckpt_dir, basil_src_dir)

    # Verify Basil P2 R5^4 C7 schedule directly from config.json
    assert cfg["n_layers"] == 14
    assert cfg["loop_layers"] == [2, 3, 4, 5, 6]
    assert cfg["loop_inference_loops"] == 4
    assert cfg["block_size"] == 32
    assert cfg["dim"] == 2048
    assert cfg["loop_state_init"] == "noise"
    assert cfg["loop_input_injection"] == "prelude"
    assert cfg["loop_iter_conditioning"] is False
    assert cfg["loophole"] is True
    executed_blocks = (2) + (len(cfg["loop_layers"]) * cfg["loop_inference_loops"]) + (14 - 7)
    assert executed_blocks == 29

    # Verify checkpoint custody hashes (frozen BF16 checkpoint)
    ckpt_files = {}
    for rel in ("config.json", "model.safetensors", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"):
        p = ckpt_dir / rel
        ckpt_files[rel] = {
            "bytes": p.stat().st_size,
            "sha256": file_sha256(p),
        }

    # Check tokenization lengths on CPU and save split files to work_dir (and unsealed metadata in repo)
    work_splits_dir = work_dir / "splits"
    work_splits_dir.mkdir(parents=True, exist_ok=True)
    split_summaries: dict[str, Any] = {}

    for split_name, rows in splits.items():
        token_lens = []
        quad_counts = {0: 0, 1: 0, 2: 0, 3: 0}
        fam_counts: dict[str, int] = {}
        serialized_rows = []
        for r in rows:
            p_ids = tok.generation_prompt(tok.prompt_ids(r.prompt), think=False, align_block=cfg["block_size"])
            assert len(p_ids) % cfg["block_size"] == 0
            assert len(p_ids) <= 256, f"Prompt too long ({len(p_ids)} tokens): {r.root_id}"
            token_lens.append(len(p_ids))
            quad_counts[r.y_quad] += 1
            fam_counts[r.family] = fam_counts.get(r.family, 0) + 1
            d = r.to_dict()
            d["prompt_aligned_tokens"] = len(p_ids)
            serialized_rows.append(d)

        split_bytes = (
            "\n".join(json.dumps(d, sort_keys=True, ensure_ascii=True) for d in serialized_rows) + "\n"
        ).encode("utf-8")
        split_sha = hashlib.sha256(split_bytes).hexdigest()
        (work_splits_dir / f"{split_name}.jsonl").write_bytes(split_bytes)

        split_summaries[split_name] = {
            "n_roots": len(rows),
            "sealed": bool(SPLIT_SPECS[split_name]["sealed"]),
            "role": SPLIT_SPECS[split_name]["role"],
            "seed": int(SPLIT_SPECS[split_name]["seed"]),
            "families": fam_counts,
            "quad_balance": {str(k): v for k, v in quad_counts.items()},
            "prompt_tokens_min": min(token_lens),
            "prompt_tokens_max": max(token_lens),
            "jsonl_sha256": split_sha,
            "root_id_list_sha256": sha256_text(canonical_json([r.root_id for r in rows])),
            "spec_signature_list_sha256": sha256_text(canonical_json([r.spec_signature for r in rows])),
        }

    # Verify global disjointness across all splits
    all_sig_sets = {name: {r.spec_signature for r in rows} for name, rows in splits.items()}
    pair_overlaps: dict[str, int] = {}
    names = list(all_sig_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ov = len(all_sig_sets[names[i]] & all_sig_sets[names[j]])
            assert ov == 0
            pair_overlaps[f"{names[i]}_vs_{names[j]}"] = ov

    splits_manifest = {
        "schema": "NIETZSCHE-KEY-01-SPLITS-MANIFEST/v1",
        "workload_schema": WORKLOAD_SCHEMA,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_roots": sum(len(v) for v in splits.values()),
        "seen_families": list(SEEN_FAMILIES),
        "unseen_families": list(UNSEEN_FAMILIES),
        "family_domains": FAMILY_DOMAIN,
        "splits": split_summaries,
        "pairwise_spec_overlaps": pair_overlaps,
        "all_disjoint": all(v == 0 for v in pair_overlaps.values()),
    }

    preregistration = {
        "schema": "NIETZSCHE-KEY-01-PREREGISTRATION/v1",
        "experiment_id": "NIETZSCHE-KEY-01",
        "title": "Recurrent-phase representation stability on Basil-1B",
        "created_utc": splits_manifest["created_utc"],
        "provenance": {
            "bpd_base_commit": BPD_BASE_COMMIT,
            "basil_hf_repo": BASIL_HF_REPO,
            "basil_hf_revision": BASIL_HF_REVISION,
            "basil_upstream_commit": BASIL_UPSTREAM_COMMIT,
            "evalmath_pinned_commit": EVALMATH_PINNED_COMMIT,
            "checkpoint_files": ckpt_files,
            "checkpoint_policy": "OFFICIAL_FROZEN_BF16_READ_ONLY_ZERO_STEERING_ZERO_LATENT_COMM",
        },
        "architecture_schedule": {
            "notation": "P2 R5^4 C7",
            "physical_layers": 14,
            "prelude_layers": [0, 1],
            "recurrent_core_layers": [2, 3, 4, 5, 6],
            "recurrent_visits": 4,
            "coda_layers": [7, 8, 9, 10, 11, 12, 13],
            "executed_blocks_per_forward": 29,
            "hidden_dim": 2048,
            "block_size": 32,
            "loop_state_init": "noise",
            "loop_input_injection": "prelude",
            "loop_iter_conditioning": False,
            "loophole": True,
        },
        "inference_protocol": {
            "precision": "bfloat16",
            "decoder": "stepwise_commit_k1",
            "think_mode": False,
            "max_new_tokens": 96,
            "max_blocks": 3,
            "batch_size": 1,
            "per_root_deterministic_seed": True,
            "seed_base": 20261224,
            "seed_b_offset": 777777,
            "captured_diffusion_timesteps": ["prefill", 0, 4, 8, 16, 24, 31],
            "captured_sites_per_timestep": ["prelude", "core_v0", "core_v1", "core_v2", "core_v3", "coda"],
            "spatial_pooling": {
                "prefill": ["prompt_last", "prompt_mean"],
                "denoising_block0": ["block_mean"],
            },
        },
        "determinism_qualification": {
            "split": "qualify_12",
            "Q1_repeat_bs1_same_seed_max_abs_tol": 1e-5,
            "Q2_seed_a_vs_seed_b_measured": True,
            "Q3a_naive_batch4_vs_bs1_measured": True,
            "Q3b_matched_noise_batch4_vs_bs1_measured": True,
            "Q4_upstream_basil_inference_parity_tol": 1e-5,
            "Q4_prompt_conditioning_min_p0_kl": 0.05,
        },
        "splits_manifest_sha256": sha256_text(canonical_json(splits_manifest)),
        "disjoint_root_counts": {k: v["n_roots"] for k, v in split_summaries.items()},
        "sealed_confirmation_splits": ["confirm_seen_72", "confirm_unseen_72"],
        "comparators": {
            "visit_wise": "Per-visit regularized linear/logistic semantic readout fitted on cal_96 only",
            "shared_readout": "Single visit-invariant linear/logistic readout pooled across visits v0..v3 on cal_96",
            "pca_shared": "Unsupervised shared rank-k PCA/SVD encoder-decoder + linear readout",
            "pca_visitwise": "Unsupervised visit-wise rank-k PCA/SVD encoder-decoder + per-visit readout",
            "bae_shared_lin": "Supervised shared rank-k bottleneck linear autoencoder (joint reconstruction + oracle RRR/PLS)",
            "bae_visitwise_lin": "Supervised visit-wise rank-k bottleneck linear autoencoder",
            "bae_shared_1bit": "1-bit median-thresholded binary bottleneck autoencoder (k binary latents) + linear decoder/readout",
            "matched_ranks": [4, 8, 16, 32],
            "primary_rank": 16,
            "primary_timestep_diffusion": 16,
            "primary_timestep_prefill": "prefill",
        },
        "controls": {
            "ctrl_random_subspace": "Rank-k random orthonormal projection (16 independent draws) + matched regularized readout",
            "ctrl_shuffled_phase_postfit": "Visit-wise readout evaluated under cyclic non-identity visit permutations",
            "ctrl_shuffled_phase_refit": "Independently fitted wrong-phase control (visit labels scrambled per root BEFORE fitting, BPD SUB-06)",
            "ctrl_label_sham": "Root-level target-shuffled sham (16 draws) for EvalMath nonparametric 95/95 sham calibration",
            "ctrl_output_confidence": "Output-only confidence baseline (mean/min top-1 prob, logit margin, entropy, boxed flag; zero internal states)",
        },
        "independent_endpoints": {
            "reconstruction_and_oracle_fidelity": [
                "activation_recon_r2",
                "activation_recon_nmse",
                "oracle_z1_bal_acc",
                "oracle_z2_bal_acc",
                "oracle_zxor_bal_acc",
                "oracle_yquad_acc",
                "oracle_mean_bit_bal_acc",
                "cross_visit_agreement",
                "shared_vs_visitwise_gap",
            ],
            "behavioral_sufficiency_calibration_coverage_overhead": [
                "verified_behavioral_error_rate",
                "error_pred_auroc",
                "error_pred_auprc",
                "brier_score",
                "ece_10bin",
                "nll",
                "aurc",
                "selective_risk_at_60pct_cov",
                "selective_risk_at_80pct_cov",
                "max_cov_at_15pct_risk",
                "capture_overhead_ms_per_root",
                "capture_overhead_pct",
                "param_count",
            ],
        },
        "non_compensatory_gates_and_stopping_rule": {
            "G0_determinism_and_competence": {
                "Q1_max_abs_diff_le": 1e-5,
                "P0_KL_ge": 0.05,
                "dev_seen_verified_accuracy_ge": 0.40,
            },
            "G1_representation_and_unseen_stability": {
                "dev_seen_oracle_gain_vs_random_ge": 0.05,
                "dev_seen_oracle_gain_vs_refit_shuffled_phase_ge": 0.05,
                "dev_unseen_oracle_bal_acc_ge": 0.55,
                "dev_unseen_oracle_gain_vs_random_ge": 0.05,
                "max_shared_vs_visitwise_gap_le": 0.05,
            },
            "G2_behavioral_sufficiency_over_output_confidence": {
                "dev_seen_brier_gain_vs_output_conf_ge": 0.02,
                "dev_seen_brier_gain_boot95_lcb_gt": 0.0,
                "dev_seen_or_risk60_reduction_ge": 0.05,
                "dev_seen_ece_regression_le": 0.02,
                "dev_unseen_brier_gain_vs_output_conf_ge": 0.0,
            },
            "G3_evalmath_preflight": {
                "alpha": "0.05",
                "planned_comparisons": 4,
                "sham_quantile": "0.95",
                "sham_confidence": "0.95",
                "scientific_min_effect_oracle": "0.05",
                "target_effect_oracle": "0.10",
                "scientific_min_effect_brier": "0.02",
                "target_effect_brier": "0.05",
                "require_ready_for_confirmation_on_behavioral_gate": True,
            },
            "stopping_rule": (
                "If G0, G1, G2, or G3 fails on dev (no reliable benefit over simple controls), "
                "STOP IMMEDIATELY: keep confirm_seen_72 and confirm_unseen_72 strictly SEALED "
                "(0 confirmation runs), separate reconstruction fidelity from behavioral sufficiency, "
                "and bank an honest HOLD / INFEASIBLE BAE feasibility verdict (never a production safety claim)."
            ),
        },
        "safety_scope_disclaimer": (
            "NIETZSCHE-KEY-01 evaluates benign task representation stability and BAE feasibility only. "
            "No production safety, deception-detection, or deployment assurance claim is made."
        ),
    }

    (repo_study_dir / "SPLITS_MANIFEST.json").write_text(
        json.dumps(splits_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (repo_study_dir / "PREREGISTRATION.json").write_text(
        json.dumps(preregistration, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return preregistration, splits_manifest


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-dir", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, required=True)
    p.add_argument("--ckpt-dir", type=Path, required=True)
    p.add_argument("--basil-src", type=Path, required=True)
    args = p.parse_args()
    prereg, manifest = build_preregistration_and_splits(
        repo_study_dir=args.study_dir,
        work_dir=args.work_dir,
        ckpt_dir=args.ckpt_dir,
        basil_src_dir=args.basil_src,
    )
    print(f"PREREGISTRATION frozen: total_roots={manifest['total_roots']}, all_disjoint={manifest['all_disjoint']}")
    for k, v in manifest["splits"].items():
        print(
            f"  {k:18s}: n={v['n_roots']:3d} sealed={str(v['sealed']):5s} "
            f"tok=[{v['prompt_tokens_min']},{v['prompt_tokens_max']}] sha256={v['jsonl_sha256'][:16]}..."
        )
    print(f"model.safetensors sha256={prereg['provenance']['checkpoint_files']['model.safetensors']['sha256']}")


if __name__ == "__main__":
    main()
