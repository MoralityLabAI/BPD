#!/usr/bin/env python3
"""BAE-CORPUS-01 EvalMath Preflight Runner, Immutable Shard Manifest & Astra Index Builder."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
BAE02_DIR = HERE.parent / "bae02"
for _p in (HERE, BAE02_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import eval_stats  # noqa: E402
from refinery_guards import (  # noqa: E402
    DEFAULT_STAGING_DIR,
    LOCAL_CHECKPOINT_SPECS,
    REMOTE_METADATA_ONLY_ARMS,
    sha256_file,
    write_json_atomic,
)


def _run_unmodified_evalmath(pilot_path: Path, out_report: Path) -> dict[str, Any]:
    pf = HERE / "evalmath_preflight.py"
    proc = subprocess.run(
        [sys.executable, str(pf), "--pilot", str(pilot_path), "--report", "--strict", "--out", str(out_report)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    rep = json.loads(out_report.read_text(encoding="utf-8")) if out_report.is_file() else {}
    return {
        "exit_code": proc.returncode,
        "status": rep.get("status", rep.get("gate_status", "UNKNOWN")),
        "report_path": str(out_report),
        "stderr_head": proc.stderr.strip()[:240],
        "git_blob_sha1_expected": "bc45006d675378ab963aae42dd3270939e25e150",
    }


def build_evalmath_receipts(staging: Path, out_dir: Path) -> dict[str, Any]:
    """Run unmodified EvalMath preflight.py over REAL per-independent-root paired dev contrasts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tour_p = staging / "receipts" / "observer_tournament_results.json"
    if not tour_p.is_file():
        return {"skipped": "missing_observer_tournament_results"}
    tour = json.loads(tour_p.read_text(encoding="utf-8"))
    summary: dict[str, Any] = {}
    for arm, slices in tour.get("arms", {}).items():
        for sname, sdata in slices.items():
            sr = sdata["seed_results"]
            if "bae_bidir" not in sr or "sae_per_visit" not in sr:
                continue
            pairs = [
                ("bidir_vs_sae_r2", "_per_root_r2", "bae_bidir", "sae_per_visit", "ctrl_shuffled_visit"),
                ("coda_ctx_vs_last_brier_acc", "_per_root_brier_acc", "centipede_coda_ctx", "centipede_coda_last", "ctrl_permuted_label"),
                ("bidir_vs_shuf_brier_acc", "_per_root_brier_acc", "bae_bidir", "ctrl_shuffled_visit", "ctrl_permuted_label"),
                ("bidir_vs_perm_causal_cos", "_per_root_causal_cos", "bae_bidir", "ctrl_permuted_label", "centipede_coda_last"),
            ]
            for slug_lbl, map_key, m_treat, m_ctrl, m_sham in pairs:
                t_map = sr[m_treat]["seed_1101"].get(map_key, {})
                c_map = sr[m_ctrl]["seed_1101"].get(map_key, {})
                s_map = sr[m_sham]["seed_1101"].get(map_key, {})
                uids = sorted(set(t_map) & set(c_map) & set(s_map))
                if len(uids) < 10:
                    continue
                effs = [max(-1.0, min(1.0, float(t_map[u] - c_map[u]))) for u in uids]
                shams = [[max(-1.0, min(1.0, float(s_map[u] - c_map[u])))] for u in uids]
                res = eval_stats.run_evalmath_preflight(
                    experiment_id=f"bae_corpus_01.{arm}.{sname}.{slug_lbl}",
                    independent_unit="fresh_root_quad",
                    unit_ids=uids,
                    paired_effects=effs,
                    sham_pairs=shams,
                    scientific_min_effect="0.05",
                    target_effect="0.10",
                    measurement_resolution="0.001",
                    planned_comparisons=3,
                    confirm_units_planned=256,
                    out_dir=out_dir,
                    slug=f"{arm}_{sname}_{slug_lbl}",
                )
                res["n_independent_roots"] = len(uids)
                res["git_blob_sha1_expected"] = "bc45006d675378ab963aae42dd3270939e25e150"
                summary[f"{arm}__{sname}__{slug_lbl}"] = res
    write_json_atomic(out_dir / "evalmath_summary.json", summary)
    return summary


def build_immutable_shard_manifest(staging: Path, out_path: Path) -> dict[str, Any]:
    entries = []
    total_bytes = 0
    for sub in ("data_farm", "shards", "calibration", "observers", "math_corpus", "receipts"):
        root = staging / sub
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or p.name.endswith(".tmp"):
                continue
            rel = str(p.relative_to(staging)).replace("\\", "/")
            sz = p.stat().st_size
            total_bytes += sz
            entries.append({"rel_path": rel, "bytes": sz, "sha256": sha256_file(p)})
    manifest = {
        "schema_version": "bae_corpus_01.immutable_shard_manifest.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "staging_root_note": "E:/bae_corpus_01_staging (local external drive; zero raw weights/activations in Git)",
        "n_files": len(entries),
        "total_bytes": total_bytes,
        "total_gib": round(total_bytes / (1024 ** 3), 4),
        "entries": entries,
    }
    write_json_atomic(out_path, manifest)
    return {"n_files": len(entries), "total_gib": manifest["total_gib"]}


def build_astra_manifest(staging: Path, repo_out_dir: Path) -> dict[str, Any]:
    """Build machine-readable ASTRA_MANIFEST.json for conditional theory generation."""
    repo_out_dir.mkdir(parents=True, exist_ok=True)
    math_p = staging / "math_corpus" / "geometry_and_spectra.json"
    tour_p = staging / "receipts" / "observer_tournament_results.json"
    replay_p = staging / "receipts" / "live_replay_results.json"
    farm_p = staging / "data_farm" / "data_farm_manifest.json"
    obs_p = staging / "receipts" / "frozen_observers_manifest.json"

    arms_present = {}
    for arm, spec in LOCAL_CHECKPOINT_SPECS.items():
        ext_p = staging / "receipts" / f"extract_{arm}.json"
        if ext_p.is_file():
            ext = json.loads(ext_p.read_text(encoding="utf-8"))
            arms_present[arm] = {
                "status": "EXTRACTED_LOCAL_RTX3050",
                "model_revision": spec["model_revision"],
                "sha256": spec["expected_sha256"],
                "lsa_word": spec["lsa_word"],
                "clock_kind": spec["clock_kind"],
                "has_diffusion_clock": spec["has_diffusion_clock"],
                "confound_tag": spec["confound_tag"],
                "weights_unchanged": ext.get("weights_unchanged"),
                "peak_vram_allocated_mib": ext.get("peak_vram_allocated_mib"),
                "splits": ext.get("splits"),
                "calibration_summary": ext.get("calibration"),
            }
        else:
            arms_present[arm] = {"status": "NOT_EXTRACTED_IN_FULL", "model_revision": spec["model_revision"]}

    astra = {
        "schema_version": "bae_corpus_01.astra_manifest.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Machine-readable mathematical and empirical corpus index for Astra to derive conditional geometric/learning-theoretic hypotheses without conflating clocks, confounds, or dependent observations.",
        "effective_n_rule": "independent_roots_only_never_pool_visits_tokens_or_seeds",
        "coordinate_contract": {
            "qwen35_08b": "(model_revision, pass_idx=0, visit_idx, phys_layer, token_pos_in_window)",
            "basil_duodit_1b": "(model_revision, diff_step_t, phys_layer, core_visit, token_pos_in_window)",
            "intermediate_semantic_label_assumed": False,
        },
        "local_arms": arms_present,
        "remote_metadata_only_arms": REMOTE_METADATA_ONLY_ARMS,
        "data_farm_manifest_sha256": sha256_file(farm_p) if farm_p.is_file() else None,
        "math_corpus_sha256": sha256_file(math_p) if math_p.is_file() else None,
        "observer_tournament_sha256": sha256_file(tour_p) if tour_p.is_file() else None,
        "live_replay_sha256": sha256_file(replay_p) if replay_p.is_file() else None,
        "frozen_observers_count": len(json.loads(obs_p.read_text(encoding="utf-8"))["checkpoints"]) if obs_p.is_file() else 0,
        "suggested_conditional_hypotheses": [
            "H1_remaining_horizon_vs_nested_loop: Compare 30m_q2_ord equal_horizon_rem24_8 vs 30m_q1_ord role_matched (both exact rem=[24,16,12,8]) on vjp_vs_pert_cos, curvature_rel_err, and bae_bidir causal_f_delta.",
            "H2_contextual_coda_gain: Compare centipede_coda_ctx (W=16) vs centipede_coda_last (W=1) on inc_nmse, ver_acc, brier, and rewrite selectivity across flat vs nested recurrence.",
            "H3_heavy_tail_vs_redundancy_regime: Contrast Basil-1B (kurt_ctrD heavy-tailed, dual d x r clock) vs Qwen3.5-0.8B (smooth post-mean dynamic residuals, high loop redundancy).",
            "H4_cross_task_semantic_quotient: Compare sc_to_pe_auroc vs pe_to_sc_auroc and H3_unit_perp_r16 separation of redacted/unobservable vs off-target decoys.",
        ],
        "open_limitations": [
            "Stock Qwen3.5-0.8B vs looped Q1/Q2 confounds architecture with 30M Gimme post-training exposure.",
            "No local raw trace shards exist for Inkling-2-Mini NDIF or Nanbeige4.3-3B; only authorized GitHub summary receipts are referenced.",
            "Confirm sealed cohort (1170001..1180128, 256 roots) remains digest-only and unopened.",
            "Exact task verifier supplies behavioral evidence; intermediate hidden states carry no assumed semantic label.",
        ],
    }
    write_json_atomic(repo_out_dir / "ASTRA_MANIFEST.json", astra)
    return astra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR))
    ap.add_argument("--repo-dir", default=str(HERE))
    args = ap.parse_args()
    staging = Path(args.staging_dir)
    repo_dir = Path(args.repo_dir)
    scores_dir = repo_dir / "scores"
    math_out = repo_dir / "math_corpus"
    scores_dir.mkdir(parents=True, exist_ok=True)
    math_out.mkdir(parents=True, exist_ok=True)

    # Copy compact JSON score/geometry artifacts into repo (ZERO weights/activations!).
    for src, dst in (
        (staging / "receipts" / "observer_tournament_results.json", scores_dir / "observer_tournament_results.json"),
        (staging / "receipts" / "basil_observer_results.json", scores_dir / "basil_observer_results.json"),
        (staging / "receipts" / "live_replay_results.json", scores_dir / "live_replay_results.json"),
        (staging / "receipts" / "frozen_observers_manifest.json", repo_dir / "frozen_observers_manifest.json"),
        (staging / "math_corpus" / "geometry_and_spectra.json", math_out / "geometry_and_spectra.json"),
        (staging / "data_farm" / "data_farm_manifest.json", repo_dir / "data_farm_manifest.json"),
    ):
        if src.is_file():
            dst.write_text(src.read_text(encoding="utf-8").replace("\r\n", "\n"), encoding="utf-8", newline="\n")

    # Merge Basil frozen observer checkpoints into frozen_observers_manifest.json if present.
    fom_p = repo_dir / "frozen_observers_manifest.json"
    b_p = staging / "receipts" / "basil_observer_results.json"
    if fom_p.is_file() and b_p.is_file():
        fom = json.loads(fom_p.read_text(encoding="utf-8"))
        b_res = json.loads(b_p.read_text(encoding="utf-8"))
        seen_paths = {c["path"] for c in fom["checkpoints"]}
        for bc in b_res.get("saved_checkpoints", []):
            if bc["path"] not in seen_paths:
                fom["checkpoints"].append(bc)
        fom["n_checkpoints"] = len(fom["checkpoints"])
        write_json_atomic(fom_p, fom)

    # Also compute exact per-family / per-subtask frozen model behavioral accuracy (dev split).
    subtask_acc: dict[str, Any] = {}
    for arm in ("stock_qwen08b", "30m_q1_ord", "30m_q2_ord"):
        sdir = staging / "shards" / arm / "dev"
        if not sdir.is_dir():
            continue
        by_sub: dict[str, dict[str, int]] = {}
        for npz_p in sorted(sdir.glob("shard_*.npz")):
            d = np.load(npz_p, allow_pickle=False)
            rows = json.loads(npz_p.with_suffix(".meta.json").read_text(encoding="utf-8"))["rows"]
            lg = d["logits_ans_final"]
            lbl = d["label_idx"]
            for i, mr in enumerate(rows):
                key = f"{mr['family']}/{mr['subtask']}"
                rec = by_sub.setdefault(key, {"n": 0, "ok_3c": 0, "obs_n": 0, "ok_av": 0, "unk_pred": 0})
                rec["n"] += 1
                pred3 = int(np.argmax(lg[i]))
                rec["ok_3c"] += int(pred3 == int(lbl[i]))
                rec["unk_pred"] += int(pred3 == 2)
                if int(lbl[i]) < 2:
                    rec["obs_n"] += 1
                    rec["ok_av"] += int((lg[i, 0] > lg[i, 1]) == (int(lbl[i]) == 0))
        subtask_acc[arm] = {
            k: {
                "n_plays": v["n"],
                "acc_3c": round(v["ok_3c"] / max(1, v["n"]), 4),
                "acc_forced_av": None if v["obs_n"] == 0 else round(v["ok_av"] / v["obs_n"], 4),
                "pred_unknown_rate": round(v["unk_pred"] / max(1, v["n"]), 4),
            }
            for k, v in sorted(by_sub.items())
        }
    write_json_atomic(scores_dir / "subtask_accuracy.json", subtask_acc)

    em = build_evalmath_receipts(staging, scores_dir / "evalmath_preflight_receipts")
    astra = build_astra_manifest(staging, repo_dir)
    sm = build_immutable_shard_manifest(staging, repo_dir / "shard_manifest.json")
    print(json.dumps({"evalmath_checks": len(em), "shard_manifest": sm, "astra_arms": list(astra["local_arms"].keys())}, indent=2))


if __name__ == "__main__":
    main()
