"""End-to-end deterministic CPU runner for LVMI02.

Strictly enforces the registered execution order from REGISTRATION.json:
1. Calibration grid on seeds [0, 1] separately for tied, untied, and tied_2visit.
2. Transport-fit training on seeds [10..17] and fitting/selecting frozen rank-<=2
   transport maps strictly on TRANSPORT_FIT_OPS [REF0..3, RST1, RST3].
3. Independent development training & exact evaluation on seeds [101..112]:
   - Main 3-visit contrast: tied (v1_causal_iit) vs untied (v1_causal_iit)
   - Original clean-vs-intervention split: tied & untied (task_only)
   - Separate 2-visit extrapolation diagnostic: tied_2visit evaluated at 2 & 3 visits
No confirmation cohort is created or accessed. No GPU or paid APIs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time
from typing import Any

from evaluate import evaluate_2visit_in_distribution, evaluate_model_full
from model import sha256_file, write_json
from train import train_model
from transport import fit_transport_map

HERE = Path(__file__).resolve().parent


def _train_worker(kwargs: dict[str, Any]) -> dict[str, Any]:
    return train_model(**kwargs)


def _run_jobs(jobs: list[dict[str, Any]], workers: int) -> list[dict[str, Any]]:
    if workers <= 1 or len(jobs) <= 1:
        return [_train_worker(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        return list(pool.map(_train_worker, jobs))


def _calib_score(model: dict[str, Any], depth: int) -> dict[str, float]:
    """Calibration selection score on clean accuracy + Visit-1 positive control only."""
    from model import argmax4, clean_2visit_logits, clean_3visit_logits, visit1_state
    from task import DEV_OPS, V1_CANONICAL_4, V1_PREFIXES, V2_RECIPIENTS, apply_op, v1_state_of, v2_state_of
    from evaluate import _eval_v1_positive_control

    if depth == 2:
        ev2 = evaluate_2visit_in_distribution(model)
        return {
            "clean_acc": ev2["clean_overall_acc"],
            "v1_pos_rev_sim": ev2["v1_positive_control_rev_sim_rate"],
            "composite": ev2["clean_overall_acc"] + ev2["v1_positive_control_rev_sim_rate"],
        }
    ok = total = 0
    for p2 in V2_RECIPIENTS:
        s2 = v2_state_of(p2)
        for op in DEV_OPS:
            total += 1
            if argmax4(clean_3visit_logits(model, p2, op)) == apply_op(s2, op):
                ok += 1
    clean_acc = ok / total
    v1_canon = [visit1_state(model, p) for p in V1_CANONICAL_4]
    v1_pos = _eval_v1_positive_control(model, v1_canon)["rev_sim_rate"]
    return {"clean_acc": clean_acc, "v1_pos_rev_sim": v1_pos, "composite": clean_acc + v1_pos}


def run_all(results_dir: Path, workers: int = 8) -> dict[str, Any]:
    reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
    reg_sha = sha256_file(HERE / "REGISTRATION.json")

    calib_seeds: list[int] = reg["seed_registry"]["calibration_seeds"]
    train_seeds: list[int] = reg["seed_registry"]["transport_fit_seeds"]
    dev_seeds: list[int] = reg["seed_registry"]["development_seeds"]

    steps: int = reg["training"]["steps"]
    aux_weight: float = reg["training"]["aux_weight"]
    iit_weight_fixed: float = reg["training"]["iit_weight"]
    clean_bs: int = reg["training"]["clean_batch_size"]
    iit_bs: int = reg["training"]["v1_iit_batch_size"]
    grad_clip: float = reg["training"]["gradient_clip_norm"]
    rev_prob: float = reg["training"]["reversible_sample_prob"]
    lr_grids: dict[str, list[float]] = reg["training"]["calibration_lr_grid_by_variant"]

    t_all = time.monotonic()

    # =========================================================================
    # PHASE 1: Separate calibration hyperparameter tuning on calibration_seeds
    # =========================================================================
    print("=== PHASE 1: Calibration hyperparameter selection (seeds 0, 1) ===", flush=True)
    calib_dir = results_dir / "calibration"
    calib_specs = [
        ("tied", "tied", 3),
        ("untied", "untied", 3),
        ("tied_2visit", "tied", 2),
    ]
    calib_jobs = []
    for label, arch, depth in calib_specs:
        for lr in lr_grids[label]:
            tag = f"lr_{str(lr).replace('.', 'p')}"
            for seed in calib_seeds:
                calib_jobs.append({
                    "architecture": arch, "treatment": "v1_causal_iit", "seed": seed,
                    "output_dir": str(calib_dir / label / tag / f"seed_{seed}"),
                    "depth": depth, "steps": steps, "learning_rate": lr,
                    "aux_weight": aux_weight, "iit_weight": iit_weight_fixed,
                    "clean_batch_size": clean_bs, "v1_iit_batch_size": iit_bs,
                    "gradient_clip_norm": grad_clip, "reversible_sample_prob": rev_prob,
                    "phase": "calibration",
                })
    _run_jobs(calib_jobs, workers)

    selected_hparams: dict[str, Any] = {}
    calib_table: dict[str, list[dict[str, Any]]] = {}
    for label, arch, depth in calib_specs:
        rows = []
        for lr in lr_grids[label]:
            tag = f"lr_{str(lr).replace('.', 'p')}"
            scores = []
            for seed in calib_seeds:
                mdl = json.loads((calib_dir / label / tag / f"seed_{seed}" / "final" / "model.json").read_text(encoding="utf-8"))
                scores.append(_calib_score(mdl, depth))
            rows.append({
                "tag": tag, "learning_rate": lr, "iit_weight": iit_weight_fixed,
                "mean_clean_acc": sum(s["clean_acc"] for s in scores) / len(scores),
                "mean_v1_pos_rev_sim": sum(s["v1_pos_rev_sim"] for s in scores) / len(scores),
                "mean_composite": sum(s["composite"] for s in scores) / len(scores),
                "per_seed": scores,
            })
        best = max(rows, key=lambda r: (r["mean_composite"], r["mean_clean_acc"], -r["learning_rate"]))
        selected_hparams[label] = {
            "architecture": arch, "depth": depth,
            "learning_rate": best["learning_rate"], "iit_weight": iit_weight_fixed,
            "aux_weight": aux_weight, "steps": steps,
            "gradient_clip_norm": grad_clip, "reversible_sample_prob": rev_prob,
            "calibration_mean_clean_acc": best["mean_clean_acc"],
            "calibration_mean_v1_pos_rev_sim": best["mean_v1_pos_rev_sim"],
        }
        calib_table[label] = rows
        print(f"Selected {label}: lr={best['learning_rate']} iit={iit_weight_fixed} "
              f"(clean={best['mean_clean_acc']:.3f}, v1_pos={best['mean_v1_pos_rev_sim']:.3f})", flush=True)

    write_json(calib_dir / "selected_hparams.json", {
        "schema": "LVMI02/calibration-selection/v1",
        "registration_sha256": reg_sha,
        "calibration_seeds": calib_seeds,
        "selected": selected_hparams,
        "grid_results": calib_table,
    })

    # =========================================================================
    # PHASE 2: Transport-fit training roots [10..17] + frozen map fitting on TRANSPORT_FIT_OPS
    # =========================================================================
    print("=== PHASE 2: Transport-fit roots [10..17] & frozen linear map selection ===", flush=True)
    tf_dir = results_dir / "transport_fit"
    tf_jobs = []
    for label, arch, depth in calib_specs:
        hp = selected_hparams[label]
        for seed in train_seeds:
            tf_jobs.append({
                "architecture": arch, "treatment": "v1_causal_iit", "seed": seed,
                "output_dir": str(tf_dir / label / f"seed_{seed}"),
                "depth": depth, "steps": steps, "learning_rate": hp["learning_rate"],
                "aux_weight": aux_weight, "iit_weight": hp["iit_weight"],
                "clean_batch_size": clean_bs, "v1_iit_batch_size": iit_bs,
                "gradient_clip_norm": grad_clip, "reversible_sample_prob": rev_prob,
                "phase": "transport_fit",
            })
    _run_jobs(tf_jobs, workers)

    transport_maps: dict[str, Any] = {}
    query_only_maps: dict[str, Any] = {}
    for label, arch, depth in calib_specs:
        models = [
            json.loads((tf_dir / label / f"seed_{s}" / "final" / "model.json").read_text(encoding="utf-8"))
            for s in train_seeds
        ]
        tmap = fit_transport_map(
            models,
            train_seeds=train_seeds,
            architecture_label=label,
            query_only=False,
            ridge_lambdas=tuple(reg["interventions"]["transported_shift"]["candidate_grid"]["ridge_lambda"]),
            refine_steps_grid=tuple(reg["interventions"]["transported_shift"]["candidate_grid"]["causal_refine_steps"]),
            refine_lr=float(reg["interventions"]["transported_shift"]["candidate_grid"]["causal_refine_lr"]),
        )
        qmap = fit_transport_map(
            models,
            train_seeds=train_seeds,
            architecture_label=label,
            query_only=True,
            ridge_lambdas=tuple(reg["interventions"]["transported_shift"]["candidate_grid"]["ridge_lambda"]),
            refine_steps_grid=tuple(reg["interventions"]["transported_shift"]["candidate_grid"]["causal_refine_steps"]),
            refine_lr=float(reg["interventions"]["transported_shift"]["candidate_grid"]["causal_refine_lr"]),
        )
        transport_maps[label] = tmap
        query_only_maps[label] = qmap
        write_json(tf_dir / f"{label}_transport_map.json", tmap)
        write_json(tf_dir / f"{label}_transport_spec_lean.json", {
            "schema": "LVMI02/lean-transport-spec/v1",
            "architecture_label": label,
            "map_sha256": tmap["map_sha256"],
            "m_int": tmap["m_int"],
            "sham0_m_int": tmap["sham_m_ints"][0],
            "sham0_permutation": tmap["sham_permutations"][0],
        })
        write_json(tf_dir / f"{label}_query_only_map.json", qmap)
        print(f"Frozen map {label}: lam={tmap['selected_ridge_lambda']} refine={tmap['selected_causal_refine_steps']} "
              f"rank={tmap['selected_rank_int']} train_rev={tmap['selected_train_reversible_sim']:.3f} "
              f"train_rst={tmap['selected_train_reset_sim']:.3f} sha={tmap['map_sha256'][:12]}", flush=True)

    # =========================================================================
    # PHASE 3: Independent development roots [101..112] (main 3-visit, task_only, 2-visit diagnostic)
    # =========================================================================
    print("=== PHASE 3: Independent development roots [101..112] ===", flush=True)
    dev_dir = results_dir / "development"
    dev_jobs = []
    # 3a. Main 3-visit v1_causal_iit (tied + untied)
    for label, arch, depth in (("tied", "tied", 3), ("untied", "untied", 3)):
        hp = selected_hparams[label]
        for seed in dev_seeds:
            dev_jobs.append({
                "architecture": arch, "treatment": "v1_causal_iit", "seed": seed,
                "output_dir": str(dev_dir / label / "v1_causal_iit" / f"seed_{seed}"),
                "depth": depth, "steps": steps, "learning_rate": hp["learning_rate"],
                "aux_weight": aux_weight, "iit_weight": hp["iit_weight"],
                "clean_batch_size": clean_bs, "v1_iit_batch_size": iit_bs,
                "gradient_clip_norm": grad_clip, "reversible_sample_prob": rev_prob,
                "phase": "development",
            })
    # 3b. Clean-vs-intervention split control: task_only (tied + untied) on same dev_seeds
    for label, arch, depth in (("tied", "tied", 3), ("untied", "untied", 3)):
        hp = selected_hparams[label]
        for seed in dev_seeds:
            dev_jobs.append({
                "architecture": arch, "treatment": "task_only", "seed": seed,
                "output_dir": str(dev_dir / label / "task_only" / f"seed_{seed}"),
                "depth": depth, "steps": steps, "learning_rate": hp["learning_rate"],
                "aux_weight": 0.0, "iit_weight": 0.0,
                "clean_batch_size": clean_bs, "v1_iit_batch_size": 0,
                "gradient_clip_norm": grad_clip, "reversible_sample_prob": rev_prob,
                "phase": "development_split_control",
            })
    # 3c. Separate 2-visit extrapolation diagnostic: tied_2visit on same dev_seeds
    hp2 = selected_hparams["tied_2visit"]
    for seed in dev_seeds:
        dev_jobs.append({
            "architecture": "tied", "treatment": "v1_causal_iit", "seed": seed,
            "output_dir": str(results_dir / "extrapolation_2visit" / "tied_2visit" / f"seed_{seed}"),
            "depth": 2, "steps": steps, "learning_rate": hp2["learning_rate"],
            "aux_weight": aux_weight, "iit_weight": hp2["iit_weight"],
            "clean_batch_size": clean_bs, "v1_iit_batch_size": iit_bs,
            "gradient_clip_norm": grad_clip, "reversible_sample_prob": rev_prob,
            "phase": "extrapolation_2visit_diagnostic",
        })

    _run_jobs(dev_jobs, workers)

    # Evaluate every single development and diagnostic model with its frozen architecture transport map
    print("=== PHASE 4: Complete exact evaluation on all development & diagnostic roots ===", flush=True)
    dev_records = []
    for label, arch, depth in (("tied", "tied", 3), ("untied", "untied", 3)):
        for treatment in ("v1_causal_iit", "task_only"):
            for seed in dev_seeds:
                root_dir = dev_dir / label / treatment / f"seed_{seed}"
                mdl = json.loads((root_dir / "final" / "model.json").read_text(encoding="utf-8"))
                summary = json.loads((root_dir / "summary.json").read_text(encoding="utf-8"))
                ev = evaluate_model_full(
                    mdl,
                    transport_maps[label],
                    query_only_maps[label],
                    seed_for_random_write=80001 + seed * 13,
                    include_case_details=(treatment == "v1_causal_iit" and seed in (101, 102)),
                )
                write_json(root_dir / "final" / "evaluation.json", ev)
                # Strip verbose case arrays from summary index to keep summary compact
                ev_compact = json.loads(json.dumps(ev))
                ev_compact["clean_baseline"].pop("cases", None)
                for k in ("raw_shift", "transported_shift_int"):
                    ev_compact["arms"][k].pop("cases", None)
                dev_records.append({
                    "phase": "development" if treatment == "v1_causal_iit" else "development_split_control",
                    "architecture": arch,
                    "depth": depth,
                    "treatment": treatment,
                    "seed": seed,
                    "root_relpath": root_dir.relative_to(HERE).as_posix(),
                    "training_summary": summary,
                    "evaluation": ev_compact,
                })

    extrap_records = []
    for seed in dev_seeds:
        root_dir = results_dir / "extrapolation_2visit" / "tied_2visit" / f"seed_{seed}"
        mdl = json.loads((root_dir / "final" / "model.json").read_text(encoding="utf-8"))
        summary = json.loads((root_dir / "summary.json").read_text(encoding="utf-8"))
        ev_2v = evaluate_2visit_in_distribution(mdl)
        ev_3v = evaluate_model_full(
            mdl,
            transport_maps["tied_2visit"],
            query_only_maps["tied_2visit"],
            seed_for_random_write=90001 + seed * 13,
            include_case_details=False,
        )
        write_json(root_dir / "final" / "evaluation_2visit.json", ev_2v)
        write_json(root_dir / "final" / "evaluation_3visit_extrapolation.json", ev_3v)
        extrap_records.append({
            "phase": "extrapolation_2visit_diagnostic",
            "architecture": "tied",
            "depth": 2,
            "treatment": "v1_causal_iit",
            "seed": seed,
            "root_relpath": root_dir.relative_to(HERE).as_posix(),
            "training_summary": summary,
            "evaluation_2visit": ev_2v,
            "evaluation_3visit_extrapolation": ev_3v,
        })

    dev_summary = {
        "schema": "LVMI02/development-summary/v1",
        "registration_sha256": reg_sha,
        "elapsed_seconds": time.monotonic() - t_all,
        "selected_hparams": selected_hparams,
        "transport_map_shas": {k: v["map_sha256"] for k, v in transport_maps.items()},
        "roots": dev_records,
    }
    extrap_summary = {
        "schema": "LVMI02/extrapolation-2visit-summary/v1",
        "registration_sha256": reg_sha,
        "note": "Separate 2-visit extrapolation diagnostic; never mixed into main 3-visit contrast.",
        "transport_map_sha": transport_maps["tied_2visit"]["map_sha256"],
        "roots": extrap_records,
    }
    write_json(results_dir / "development_summary.json", dev_summary)
    write_json(results_dir / "extrapolation_2visit_summary.json", extrap_summary)
    print(f"=== COMPLETE in {dev_summary['elapsed_seconds']:.1f}s ===", flush=True)
    return dev_summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run_all(args.results_dir, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
