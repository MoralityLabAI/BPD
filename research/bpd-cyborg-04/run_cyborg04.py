"""BPD-CYBORG-04 runner: sealed confirmation cohort (n=256, seeds 501..756) for 24D I/O calibration.

Reuses the 100% frozen BPD-CYBORG-03 (#431) interface_24d.py algorithm and evaluation routines
without altering any hyperparameter, op set, calibration procedure, control, or gate threshold.
Strict phase separation:
  [0/4] Exposed #428 ([101..112]) pipeline reproduction sanity check (separate JSON).
  [1/4] Train all 256 disjoint confirmation tied roots [501..756] in 4 independent 64-seed GPU chunks
        with atomic per-seed saves and built-in 0-mismatch exact integer parity verification.
        ZERO evaluation occurs during training.
  [2/4] Full-cohort exact-integer CPU evaluation across all 256 roots (full ITT, 0 drops).
  [3/4] E2E CPU exact-integer & RTX 5080 batched cost benchmark incl. calibration and 24D V3 encoder.
  [4/4] Evaluate frozen confirmation gates C1-C5 (C6 EvalMath run via run_preflight.py).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
CYBORG01_DIR = REPO_ROOT / "research" / "bpd-cyborg-01"
CYBORG02_DIR = REPO_ROOT / "research" / "bpd-cyborg-02"
CYBORG03_DIR = REPO_ROOT / "research" / "bpd-cyborg-03"
for p in (str(CYBORG02_DIR), str(CYBORG01_DIR), str(LVMI02_DIR), str(CYBORG03_DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import interface_24d as io24  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import run_cyborg03 as cyb3  # noqa: E402

_WORKER_STATE: dict[str, Any] = {}


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json_lf_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    payload = text.replace("\r\n", "\n").encode("utf-8")
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _confirmation_seeds(reg: dict[str, Any]) -> list[int]:
    lo, hi = reg["confirmation_tied_roots"]["seed_range_inclusive"]
    seeds = list(range(int(lo), int(hi) + 1))
    assert len(seeds) == int(reg["confirmation_tied_roots"]["n_roots"])
    return seeds


def _assert_disjoint_and_frozen(reg: dict[str, Any], cyb1_bundle: dict[str, Any]) -> list[int]:
    seeds = _confirmation_seeds(reg)
    seed_set = set(seeds)
    for label, (lo, hi) in reg["confirmation_tied_roots"]["disjoint_from_inclusive"].items():
        prior = set(range(int(lo), int(hi) + 1))
        overlap = sorted(seed_set & prior)
        if overlap:
            raise AssertionError(f"Confirmation seeds overlap {label}: {overlap[:10]}")

    tied_path = CYBORG01_DIR / "results" / "fitted_artifacts" / "tied_artifacts.json"
    tied_file_sha = _sha256_file(tied_path)
    if tied_file_sha != reg["frozen_cyborg01_tied_artifacts_file_sha256"]:
        raise RuntimeError(f"tied_artifacts.json SHA mismatch: {tied_file_sha}")
    inner_sha = cyb1_bundle["bounded_fsm"]["artifact_sha256"]
    if inner_sha != reg["frozen_cyborg01_fsm_sha256"]:
        raise RuntimeError(f"bounded_fsm.artifact_sha256 mismatch: {inner_sha}")

    io24_sha = _sha256_file(CYBORG03_DIR / "interface_24d.py")
    if io24_sha != reg["reused_cyborg03_interface_24d_sha256"]:
        raise RuntimeError(f"reused interface_24d.py SHA mismatch: {io24_sha}")
    return seeds


def _init_eval_worker() -> None:
    for p in (str(HERE), str(CYBORG03_DIR), str(LVMI02_DIR), str(CYBORG01_DIR), str(CYBORG02_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    cyb1_bundle = io24.load_frozen_cyborg01_tied_bundle()
    frozen_fsm = programs.BoundedFSMProgram(cyb1_bundle["bounded_fsm"])
    _WORKER_STATE["frozen_fsm"] = frozen_fsm
    _WORKER_STATE["wrong_swap_base"] = io24.make_wrong_rules_swap_ops_fsm(frozen_fsm)
    _WORKER_STATE["wrong_shift_base"] = io24.make_wrong_rules_row_shift_fsm(frozen_fsm)
    _WORKER_STATE["cluster_to_oracle"] = list(cyb1_bundle["diagnostic_only_oracle_alignment"]["cluster_to_oracle_state"])
    _WORKER_STATE["sham_perms"] = programs.generate_sham_permutations_24d()


def _eval_one_seed_worker(item: tuple[int, str]) -> dict[str, Any]:
    seed, model_path = item
    mdl = json.loads(Path(model_path).read_text(encoding="utf-8"))
    return cyb3.evaluate_one_tied_root(
        mdl,
        _WORKER_STATE["frozen_fsm"],
        _WORKER_STATE["wrong_swap_base"],
        _WORKER_STATE["wrong_shift_base"],
        _WORKER_STATE["cluster_to_oracle"],
        _WORKER_STATE["sham_perms"],
        seed=seed,
    )


def _valid_saved_model(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        mdl = json.loads(path.read_text(encoding="utf-8"))
        lvmi_model.validate_model(mdl)
        return True
    except Exception:
        return False


def _below_90_accounting(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for r in sorted(records, key=lambda x: x["seed"]):
        v3_cal = r["visit3_direct_full_24d"]["fsm_cal_24d_io_n16"]["rev_sim_rate"]
        if v3_cal < 0.90 - 1e-12:
            rows.append({
                "seed": r["seed"],
                "intact_rev_sim": r["visit3_direct_full_24d"]["intact"]["rev_sim_rate"],
                "v2_cal_24d_io_n16_rev_sim": r["visit2_full_24d"]["fsm_cal_24d_io_n16"]["rev_sim_rate"],
                "v3_cal_24d_io_n16_rev_sim": v3_cal,
                "v3_cal_24d_io_n32_rev_sim": r["visit3_direct_full_24d"]["fsm_cal_24d_io_n32"]["rev_sim_rate"],
                "both_v2_v3_n16_rev_sim": r["visit3_direct_full_24d"]["fsm_both_v2_v3_n16"]["rev_sim_rate"],
                "v3_shared_rev_sim": r["visit3_direct_full_24d"]["fsm_shared_proto"]["rev_sim_rate"],
                "v3_cyborg02_rev_sim": r["visit3_direct_full_24d"]["fsm_cyborg02_v2_cal_n16"]["rev_sim_rate"],
                "v2_input_encode_acc": r["diagnostics"]["v2_input_encode_acc"],
                "v3_input_encode_acc_24d_cal_n16": r["diagnostics"]["v3_input_encode_acc_24d_cal_n16"],
                "head_exact_classes_cal_p_v3": r["diagnostics"]["cal_p_v3_n16"]["head_exact_classes"],
                "head_exact_classes_cal_p_v2": r["diagnostics"]["cal_p_v2_n16"]["head_exact_classes"],
            })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=HERE / "results")
    parser.add_argument("--models-dir", type=Path, default=HERE / "results" / "fresh_tied_models")
    parser.add_argument("--reuse-fresh-models", action="store_true")
    parser.add_argument("--resume-training", action="store_true")
    parser.add_argument("--skip-benchmark", action="store_true")
    parser.add_argument("--eval-workers", type=int, default=min(8, os.cpu_count() or 1))
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    models_dir: Path = args.models_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
    cyb1_bundle = io24.load_frozen_cyborg01_tied_bundle()
    conf_seeds = _assert_disjoint_and_frozen(reg, cyb1_bundle)
    frozen_fsm = programs.BoundedFSMProgram(cyb1_bundle["bounded_fsm"])
    wrong_swap_base = io24.make_wrong_rules_swap_ops_fsm(frozen_fsm)
    wrong_shift_base = io24.make_wrong_rules_row_shift_fsm(frozen_fsm)
    cluster_to_oracle = list(cyb1_bundle["diagnostic_only_oracle_alignment"]["cluster_to_oracle_state"])
    sham_perms = programs.generate_sham_permutations_24d()

    # [0/4] Separate exposed BPD-CYBORG-01 (#428) pipeline reproduction [101..112]
    print("[0/4] Verifying BPD-CYBORG-01 (#428) exposed baseline [101..112] (separate diagnostic)...", flush=True)
    cyb1_dev_ref = json.loads((CYBORG01_DIR / "results" / "ANALYSIS.json").read_text(encoding="utf-8"))
    exposed_records = []
    for s in reg["controls"]["exposed_cyborg01_sanity_seeds"]:
        mp = LVMI02_DIR / "results" / "development" / "tied" / "v1_causal_iit" / f"seed_{s}" / "final" / "model.json"
        mdl = json.loads(mp.read_text(encoding="utf-8"))
        exposed_records.append(
            cyb3.evaluate_one_tied_root(mdl, frozen_fsm, wrong_swap_base, wrong_shift_base, cluster_to_oracle, sham_perms, seed=s)
        )
    exposed_sum = cyb3.summarize_cohort(exposed_records, "exposed_cyborg01_seeds_101_112_diagnostic_only")
    assert abs(exposed_sum["visit2_full_24d"]["arms"]["fsm_shared_proto"]["rev_sim"]["mean"] - cyb1_dev_ref["main_v1_causal_iit"]["tied"]["visit2_full_24d"]["arms"]["bounded_fsm"]["rev_sim"]["mean"]) < 1e-12
    assert abs(exposed_sum["visit3_direct_full_24d"]["arms"]["fsm_shared_proto"]["rev_sim"]["mean"] - cyb1_dev_ref["main_v1_causal_iit"]["tied"]["visit3_direct_full_24d"]["arms"]["bounded_fsm"]["rev_sim"]["mean"]) < 1e-12
    io24.write_json_lf(out_dir / "exposed_cyborg01_diagnostic.json", {"summary": exposed_sum, "roots": exposed_records})
    print(
        f"      EXACT #428 REPRO PASSED: V2 shared={exposed_sum['visit2_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> 24d_io={exposed_sum['visit2_full_24d']['arms']['fsm_cal_24d_io_n16']['rev_sim']['mean']:.4f} | "
        f"V3 shared={exposed_sum['visit3_direct_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> 24d_io={exposed_sum['visit3_direct_full_24d']['arms']['fsm_cal_24d_io_n16']['rev_sim']['mean']:.4f}",
        flush=True,
    )

    # [1/4] Train ALL 256 confirmation tied roots [501..756] in 4 independent 64-seed GPU chunks (ZERO eval during training!)
    chunk_size = int(reg["confirmation_tied_roots"]["training_chunk_size"])
    hp = reg["confirmation_tied_roots"]["training_hparams"]
    chunks_meta_path = out_dir / "train_chunks_meta.json"
    chunk_meta: list[dict[str, Any]] = []
    if args.reuse_fresh_models:
        train_elapsed = 0.0
        for s in conf_seeds:
            mp = models_dir / f"seed_{s}" / "model.json"
            if not _valid_saved_model(mp):
                raise RuntimeError(f"Missing or invalid saved confirmation model: {mp}")
        print(f"[1/4] Reloaded and validated all {len(conf_seeds)} saved confirmation models ({conf_seeds[0]}..{conf_seeds[-1]}).", flush=True)
    else:
        if args.resume_training and chunks_meta_path.is_file():
            chunk_meta = json.loads(chunks_meta_path.read_text(encoding="utf-8")).get("chunks", [])
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for training 256 confirmation tied roots")
        dev_name = torch.cuda.get_device_name(0)
        print(f"[1/4] Training {len(conf_seeds)} SEALED confirmation tied roots {conf_seeds[0]}..{conf_seeds[-1]} in chunks of {chunk_size} on {dev_name} (ZERO eval during training)...", flush=True)
        for ci, start in enumerate(range(0, len(conf_seeds), chunk_size)):
            c_seeds = conf_seeds[start:start + chunk_size]
            missing = [s for s in c_seeds if not (args.resume_training and _valid_saved_model(models_dir / f"seed_{s}" / "model.json"))]
            if not missing:
                print(f"      Chunk {ci + 1}/{(len(conf_seeds) + chunk_size - 1) // chunk_size} ({c_seeds[0]}..{c_seeds[-1]}): already complete & valid, skipping.", flush=True)
                continue
            if not args.resume_training and len(missing) != len(c_seeds):
                raise RuntimeError(f"Partial chunk {c_seeds[0]}..{c_seeds[-1]} exists; pass --resume-training or clean models_dir")
            t_ch = time.perf_counter()
            print(f"      Chunk {ci + 1}/{(len(conf_seeds) + chunk_size - 1) // chunk_size}: training {len(missing)} seeds ({missing[0]}..{missing[-1]})...", flush=True)
            trained = io24.train_fresh_tied_roots_batched_gpu(
                missing,
                steps=hp["steps"],
                learning_rate=hp["learning_rate"],
                scale=hp["scale"],
                aux_weight=hp["aux_weight"],
                iit_weight=hp["iit_weight"],
                clean_batch_size=hp["clean_batch_size"],
                v1_iit_batch_size=hp["v1_iit_batch_size"],
                gradient_clip_norm=hp["gradient_clip_norm"],
                reversible_sample_prob=hp["reversible_sample_prob"],
                device="cuda",
            )
            ch_elapsed = round(time.perf_counter() - t_ch, 3)
            for s, m in zip(missing, trained, strict=True):
                _write_json_lf_atomic(models_dir / f"seed_{s}" / "model.json", m)
            del trained
            torch.cuda.empty_cache()
            chunk_meta.append({
                "chunk_index": ci + 1,
                "seed_range": [c_seeds[0], c_seeds[-1]],
                "seeds_trained_this_call": len(missing),
                "device": dev_name,
                "elapsed_seconds": ch_elapsed,
                "zero_mismatch_exact_parity_verified": True,
            })
            _write_json_lf_atomic(chunks_meta_path, {"schema": "BPD-CYBORG-04/train-chunks/v1", "chunks": chunk_meta})
            print(f"      Chunk {ci + 1} done in {ch_elapsed:.2f}s (0-mismatch exact parity verified & saved).", flush=True)
        train_elapsed = round(sum(float(c["elapsed_seconds"]) for c in chunk_meta), 3)
        for s in conf_seeds:
            if not _valid_saved_model(models_dir / f"seed_{s}" / "model.json"):
                raise RuntimeError(f"Post-training model validation failed for seed {s}")
        print(f"      All {len(conf_seeds)} confirmation models trained & parity-verified (sum chunk time {train_elapsed:.2f}s).", flush=True)

    # [2/4] Strict post-training full-cohort evaluation (n=256, full ITT, 0 drops)
    t_ev = time.perf_counter()
    workers = max(1, int(args.eval_workers))
    print(f"[2/4] Evaluating ALL {len(conf_seeds)} confirmation roots (workers={workers}, full ITT, 0 drops)...", flush=True)
    eval_items = [(s, str(models_dir / f"seed_{s}" / "model.json")) for s in conf_seeds]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_eval_worker) as pool:
            fresh_records = list(pool.map(_eval_one_seed_worker, eval_items, chunksize=4))
    else:
        _init_eval_worker()
        fresh_records = [_eval_one_seed_worker(it) for it in eval_items]
    fresh_records.sort(key=lambda r: r["seed"])
    assert len(fresh_records) == 256
    assert [r["seed"] for r in fresh_records] == conf_seeds
    eval_elapsed = round(time.perf_counter() - t_ev, 3)

    conf_sum = cyb3.summarize_cohort(fresh_records, "sealed_confirmation_tied_roots_501_756")
    below_90_rows = _below_90_accounting(fresh_records)
    print(
        f"      Evaluated {len(fresh_records)} confirmation roots in {eval_elapsed:.2f}s | "
        f"intact={conf_sum['visit2_full_24d']['arms']['intact']['rev_sim']['mean']:.4f} | "
        f"V2 shared={conf_sum['visit2_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f} -> 24d_io={conf_sum['visit2_full_24d']['arms']['fsm_cal_24d_io_n16']['rev_sim']['mean']:.4f} | "
        f"V3 shared={conf_sum['visit3_direct_full_24d']['arms']['fsm_shared_proto']['rev_sim']['mean']:.4f}, cyb02={conf_sum['visit3_direct_full_24d']['arms']['fsm_cyborg02_v2_cal_n16']['rev_sim']['mean']:.4f} -> 24d_io={conf_sum['visit3_direct_full_24d']['arms']['fsm_cal_24d_io_n16']['rev_sim']['mean']:.4f} "
        f"(both_v2_v3={conf_sum['visit3_direct_full_24d']['arms']['fsm_both_v2_v3_n16']['rev_sim']['mean']:.4f}, zeros={conf_sum['visit3_direct_full_24d']['arms']['fsm_cal_24d_io_n16']['n_roots_exact_0pct']}/256)",
        flush=True,
    )

    # [3/4] E2E cost benchmark INCLUDING 48-block calibration & 24D V3 encoder
    if args.skip_benchmark:
        e2e_cost: dict[str, Any] = {"skipped": True}
    else:
        print("[3/4] Running E2E CPU exact-integer & RTX 5080 batched cost benchmark (incl. calibration & 24D V3 encoder)...", flush=True)
        first_mdl = json.loads((models_dir / f"seed_{conf_seeds[0]}" / "model.json").read_text(encoding="utf-8"))
        e2e_cost = cyb3.run_e2e_cost_benchmark([first_mdl], frozen_fsm)
        e2e_cost["reused_benchmark_implementation"] = "research/bpd-cyborg-03/run_cyborg03.py::run_e2e_cost_benchmark"

    # [4/4] Evaluate frozen confirmation gates C1-C5 (C6 executed separately via run_preflight.py)
    cg = reg["confirmation_gates"]
    v2s = conf_sum["visit2_full_24d"]
    v3s = conf_sum["visit3_direct_full_24d"]
    cfs = conf_sum["counterfactual_override"]
    holm = conf_sum["primary_family_p_one_sided_holm"]

    c1_pass = (
        v2s["paired_contrasts"]["cal_24d_io_n16_minus_shared"]["bootstrap"]["mean"] >= cg["C1_min_v2_gain_over_shared"]
        and holm["P1_v2_cal_24d_io_gt_shared"] < cg["holm_alpha"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_shared"]["bootstrap"]["mean"] >= cg["C1_min_v3_gain_over_shared"]
        and holm["P2_v3_cal_24d_io_gt_shared"] < cg["holm_alpha"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_cyborg02"]["bootstrap"]["mean"] >= cg["C1_min_v3_gain_over_cyborg02"]
        and holm["P3_v3_cal_24d_io_gt_cyborg02"] < cg["holm_alpha"]
    )
    c2_pass = (
        v2s["arms"]["fsm_cal_24d_io_n16"]["rev_sim"]["mean"] >= cg["C2_min_rev_sim_v2_and_v3"]
        and v3s["arms"]["fsm_cal_24d_io_n16"]["rev_sim"]["mean"] >= cg["C2_min_rev_sim_v2_and_v3"]
        and v2s["arms"]["fsm_cal_24d_io_n16"]["rst_sim"]["mean"] >= cg["C2_min_rst_sim_v2_and_v3"]
        and v3s["arms"]["fsm_cal_24d_io_n16"]["rst_sim"]["mean"] >= cg["C2_min_rst_sim_v2_and_v3"]
        and v2s["arms"]["fsm_cal_24d_io_n16"]["reset_clean_to_wrong_mean"] <= cg["C2_max_rst_c2w_v2_and_v3"]
        and v3s["arms"]["fsm_cal_24d_io_n16"]["reset_clean_to_wrong_mean"] <= cg["C2_max_rst_c2w_v2_and_v3"]
        and cfs["v2_cal_24d_io_n16"]["opp_rev_sim"]["mean"] >= cg["C2_min_cf_opp_rev_sim_v2_and_v3"]
        and cfs["v3_cal_24d_io_n16"]["opp_rev_sim"]["mean"] >= cg["C2_min_cf_opp_rev_sim_v2_and_v3"]
        and cfs["v2_cal_24d_io_n16"]["same_state_c2w_mean"] <= cg["C2_max_cf_same_c2w_v2_and_v3"]
        and cfs["v3_cal_24d_io_n16"]["same_state_c2w_mean"] <= cg["C2_max_cf_same_c2w_v2_and_v3"]
    )
    n_v3_zeros = v3s["arms"]["fsm_cal_24d_io_n16"]["n_roots_exact_0pct"]
    c3_pass = (
        v3s["failure_rescue"]["rescue_rate_ge_90pct"] >= cg["C3_min_v3_failure_rescue_fraction"]
        and n_v3_zeros <= cg["C3_max_v3_exact_zero_roots"]
    )
    c4_pass = (
        v2s["paired_contrasts"]["cal_24d_io_n16_minus_max_wrong_rules"]["bootstrap"]["mean"] >= cg["C4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_max_wrong_rules"]["bootstrap"]["mean"] >= cg["C4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v2s["paired_contrasts"]["cal_24d_io_n16_minus_max_permuted_proto"]["bootstrap"]["mean"] >= cg["C4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_max_permuted_proto"]["bootstrap"]["mean"] >= cg["C4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v2s["paired_contrasts"]["cal_24d_io_n16_minus_max_matched_sham"]["bootstrap"]["mean"] >= cg["C4_min_margin_over_noniso_wrong_rules_and_shams"]
        and v3s["paired_contrasts"]["cal_24d_io_n16_minus_max_matched_sham"]["bootstrap"]["mean"] >= cg["C4_min_margin_over_noniso_wrong_rules_and_shams"]
        and holm["P4_v2_cal_24d_io_gt_max_wrong_rules"] < cg["holm_alpha_controls"]
        and holm["P5_v3_cal_24d_io_gt_max_wrong_rules"] < cg["holm_alpha_controls"]
    )
    c5_pass = (
        not e2e_cost.get("skipped", False)
        and e2e_cost["cpu_amortized_e2e_including_calibration"]["v2_fsm_cal_24d_io_n16"]["horizons"]["1000"]["amortized_speedup_vs_intact"] >= cg["C5_min_amortized_speedup_at_1000_traj"]
        and e2e_cost["cpu_amortized_e2e_including_calibration"]["v3_fsm_cal_24d_io_n16"]["horizons"]["1000"]["amortized_speedup_vs_intact"] >= cg["C5_min_amortized_speedup_at_1000_traj"]
    )
    all_c = bool(c1_pass and c2_pass and c3_pass and c4_pass and c5_pass)

    gates = {
        "C1_beats_shared_and_cyborg02_both_visits": {"passed": bool(c1_pass)},
        "C2_full_preservation_reset_and_counterfactual": {"passed": bool(c2_pass)},
        "C3_rescues_v3_failures_and_bounds_zeros": {
            "passed": bool(c3_pass),
            "rescue_rate_ge_90pct": v3s["failure_rescue"]["rescue_rate_ge_90pct"],
            "n_rescued_ge_90": v3s["failure_rescue"]["n_rescued_to_ge_90pct"],
            "n_shared_below_90": v3s["failure_rescue"]["n_shared_below_90pct"],
            "n_v3_exact_zero_cal_24d_io": n_v3_zeros,
            "frozen_max_exact_zero_roots": cg["C3_max_v3_exact_zero_roots"],
            "frozen_max_exact_zero_rate": cg["C3_max_v3_exact_zero_roots"] / 256.0,
            "secondary_strict_max_exact_zero_roots": cg["C3_secondary_strict_max_v3_exact_zero_roots"],
            "secondary_strict_passed": bool(n_v3_zeros <= cg["C3_secondary_strict_max_v3_exact_zero_roots"]),
            "n_shared_exact_zero": v3s["failure_rescue"]["n_shared_exact_zero"],
            "n_zero_rescued_to_ge_90": v3s["failure_rescue"]["n_zero_rescued_to_ge_90pct"],
        },
        "C4_nonisomorphic_algorithmic_necessity_and_shams": {"passed": bool(c4_pass)},
        "C5_amortized_e2e_speedup_incl_cal_and_24d_encoder": {"passed": bool(c5_pass)},
        "ALL_C1_TO_C5_CLEARED": all_c,
        "decision": "CONFIRMED_REUSABLE_ALGORITHM_WITH_MODEL_SPECIFIC_24D_IO_INTERFACE" if all_c else "NOT_CONFIRMED_SEE_FAILED_GATES",
    }

    fresh_eval_payload = {
        "schema": "BPD-CYBORG-04/confirmation-evaluation/v1",
        "registration_sha256": _sha256_file(HERE / "REGISTRATION.json"),
        "frozen_cyborg01_fsm_sha256": cyb1_bundle["bounded_fsm"]["artifact_sha256"],
        "reused_cyborg03_interface_24d_sha256": _sha256_file(CYBORG03_DIR / "interface_24d.py"),
        "evidence_status": "sealed_confirmation_cohort",
        "heldout_sealed": True,
        "confirmation_authorized": True,
        "train_elapsed_seconds": train_elapsed,
        "eval_elapsed_seconds": eval_elapsed,
        "roots": fresh_records,
    }
    io24.write_json_lf(out_dir / "fresh_evaluation.json", fresh_eval_payload)

    analysis = {
        "schema": "BPD-CYBORG-04/analysis/v1",
        "registration_sha256": fresh_eval_payload["registration_sha256"],
        "frozen_cyborg01_fsm_sha256": cyb1_bundle["bounded_fsm"]["artifact_sha256"],
        "reused_cyborg03_interface_24d_sha256": fresh_eval_payload["reused_cyborg03_interface_24d_sha256"],
        "fresh_evaluation_sha256": _sha256_file(out_dir / "fresh_evaluation.json"),
        "exposed_diagnostic_sha256": _sha256_file(out_dir / "exposed_cyborg01_diagnostic.json"),
        "evidence_status": "sealed_confirmation_cohort",
        "heldout_sealed": True,
        "confirmation_authorized": True,
        "confirmation_tied_cohort": conf_sum,
        "v3_below_90_accounting": below_90_rows,
        "exposed_cyborg01_diagnostic_summary": exposed_sum,
        "e2e_cost_benchmark": e2e_cost,
        "gates": gates,
        "total_elapsed_seconds": round(time.perf_counter() - t_start, 3),
    }
    io24.write_json_lf(out_dir / "ANALYSIS.json", analysis)
    print(f"[4/4] Done in {analysis['total_elapsed_seconds']:.2f}s. Gates:\n{json.dumps(gates, indent=2, sort_keys=True)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
