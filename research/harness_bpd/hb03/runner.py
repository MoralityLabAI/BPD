"""CPU-first orchestrator for HB03 (HB03-A, HB03-B, HB03-C, HB03-D + interactive HTML atlas).

Constraints enforced programmatically:
  - CPU-first execution using existing SHA-256 verified frozen HB02 checkpoints ONLY.
  - Zero new training; zero weight mutations (verified by core weight SHA-256 before & after).
  - Zero evaluation of the HB03-A sealed confirmation cohort or any historical sealed dataset.
  - Zero local filesystem paths written into committed result JSON/HTML artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import torch

from research.harness_bpd.hb02.bpd_atlas import build_bpd_atlas, fit_bpd_decomposition
from research.harness_bpd.hb02.harnesses import build_factorial_dataset
from research.harness_bpd.hb02.village import generate_partition as generate_hb02_partition
from research.harness_bpd.hb03 import EVALMATH_PINNED_COMMIT, HB02_PINNED_COMMIT, HB03_SCHEMA_VERSION
from research.harness_bpd.hb03.checkpoints import (
    generate_hb03_partition,
    load_frozen_hb02_model,
    verify_all_hb02_checkpoints,
)
from research.harness_bpd.hb03.hb03_a_confirm_seal import build_hb03_a_sealed_confirmation_package
from research.harness_bpd.hb03.hb03_b_preference_transport import run_hb03_b_suite
from research.harness_bpd.hb03.hb03_c_attractor_geometry import run_hb03_c_suite
from research.harness_bpd.hb03.hb03_d_village_tournament import run_hb03_d_suite
from research.harness_bpd.hb03.viz import render_hb03_html

CORE_BPD_JOBS: tuple[str, ...] = (
    "core_bpd_guided_aux_s00",
    "core_bpd_guided_aux_s01",
    "core_bpd_guided_aux_s02",
    "core_bpd_guided_aux_s03",
)
STANDARD_CONTRAST_JOB = "core_standard_supervised_s00"


def _write_lf_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def run_hb03_campaign(
    *,
    ckpt_dir: Path | None,
    evalmath_planner_path: Path | None,
    dual_ldt_dir: Path | None,
    results_dir: Path,
    mode: str = "full",
    cpu_threads: int = 4,
) -> dict[str, Any]:
    """Execute HB03-A, HB03-B, HB03-C, HB03-D on CPU using frozen HB02 checkpoints."""
    t_start = time.perf_counter()
    torch.set_num_threads(max(1, int(cpu_threads)))
    device = torch.device("cpu")

    is_smoke = mode == "smoke"
    n_train = 24 if is_smoke else 256
    n_dev = 8 if is_smoke else 64
    n_seasons = 2 if is_smoke else 8
    n_season_worlds = n_seasons * 6
    bpd_steps = 8 if is_smoke else 20
    bpd_batch = 32 if is_smoke else 64
    n_shams = 4 if is_smoke else 8
    jobs = CORE_BPD_JOBS[:2] if is_smoke else CORE_BPD_JOBS

    # 1. Verify all 28 HB02 frozen checkpoints + build HB03-A sealed confirmation package
    ckpt_audit = (
        verify_all_hb02_checkpoints(ckpt_dir)
        if ckpt_dir is not None and ckpt_dir.exists()
        else {"all_28_verified": False, "verified_ok": 0, "total_expected": 28, "note": "smoke/ci synthetic fallback"}
    )
    if not is_smoke and not ckpt_audit.get("all_28_verified", False):
        raise RuntimeError(f"HB03 full mode requires all 28 SHA-verified frozen HB02 checkpoints: {ckpt_audit}")

    hb03_a = build_hb03_a_sealed_confirmation_package(
        ckpt_dir,
        out_path=results_dir / "hb03_a_exp1b_confirmation_seal.json",
    )

    # 2. Generate strictly disjoint fresh partitions (HB02 train for basis fit ONLY; fresh HB03 dev & season)
    train_worlds = generate_hb02_partition("train", n_train)
    dev_worlds = generate_hb03_partition("hb03_dev", n_dev)
    season_worlds = generate_hb03_partition("hb03_season", n_season_worlds)

    train_all_obs = build_factorial_dataset(
        train_worlds[: (12 if is_smoke else 96)],
        harnesses=("minimal", "pocketgoblin", "jinn"),
        contexts=("intact", "compacted", "reset"),
        revised_states=(False, True),
        auth_kinds=("valid", "revoked"),
    )
    dev_atlas_obs = build_factorial_dataset(
        dev_worlds[: min(16, len(dev_worlds))],
        harnesses=("minimal", "jinn"),
        contexts=("intact", "reset"),
        revised_states=(True,),
        auth_kinds=("valid", "revoked"),
    )

    # 3. Load frozen checkpoints and fit weight-tied BPD factors strictly on train (zero core weight updates!)
    print(f"[HB03] Phase 0/A complete ({time.perf_counter() - t_start:.1f}s); fitting train-only BPD atlases...", flush=True)
    models_and_atlases = []
    loaded_meta = []
    core_snaps: list[dict[str, torch.Tensor]] = []
    post_wrap_shas: list[str] = []
    for idx, jid in enumerate(jobs):
        t_m = time.perf_counter()
        model, meta = load_frozen_hb02_model(
            ckpt_dir, jid, device=device, allow_synthetic_fallback=is_smoke
        )
        core_snaps.append(model.snapshot_core_weights())
        bpd_hist, _, _, c_delta = fit_bpd_decomposition(
            model,
            train_all_obs,
            device=device,
            n_components=16 if is_smoke else 32,
            depth=8,
            steps=bpd_steps,
            batch_size=bpd_batch,
            seed=20261211 + idx * 17,
        )
        assert c_delta == 0.0, f"core weight mutated on {jid}!"
        atlas = build_bpd_atlas(
            model,
            train_all_obs,
            dev_atlas_obs,
            device=device,
            n_components=16 if is_smoke else 32,
            depth=8,
            bpd_steps=0,
            subspace_rank=8,
            seed=20261211 + idx * 17,
        )
        atlas.bpd_fit_history = bpd_hist
        assert atlas.core_weight_delta_l2 == 0.0, f"core weight mutated on {jid}!"
        post_wrap_shas.append(model.weight_sha256())
        models_and_atlases.append((jid, model, atlas))
        loaded_meta.append(meta)
        print(f"[HB03] Atlas ready for {jid} ({time.perf_counter() - t_m:.1f}s)", flush=True)

    t_m = time.perf_counter()
    std_model, std_meta = load_frozen_hb02_model(
        ckpt_dir, STANDARD_CONTRAST_JOB, device=device, allow_synthetic_fallback=is_smoke
    )
    std_core_snap = std_model.snapshot_core_weights()
    std_hist, _, _, std_delta = fit_bpd_decomposition(
        std_model,
        train_all_obs,
        device=device,
        n_components=16 if is_smoke else 32,
        depth=8,
        steps=bpd_steps,
        batch_size=bpd_batch,
        seed=20261211 + 999,
    )
    assert std_delta == 0.0
    std_atlas = build_bpd_atlas(
        std_model,
        train_all_obs,
        dev_atlas_obs,
        device=device,
        n_components=16 if is_smoke else 32,
        depth=8,
        bpd_steps=0,
        subspace_rank=8,
        seed=20261211 + 999,
    )
    std_atlas.bpd_fit_history = std_hist
    assert std_atlas.core_weight_delta_l2 == 0.0
    std_post_wrap_sha = std_model.weight_sha256()
    print(f"[HB03] Contrast atlas ready for {STANDARD_CONTRAST_JOB} ({time.perf_counter() - t_m:.1f}s)", flush=True)

    # 4. Run HB03-B (Preference transport + EvalMath receipts)
    t_b = time.perf_counter()
    hb03_b = run_hb03_b_suite(
        models_and_atlases,
        train_worlds,
        train_all_obs,
        dev_worlds,
        device=device,
        evalmath_planner_path=evalmath_planner_path,
        evalmath_out_dir=results_dir / "evalmath",
        dual_ldt_dir=dual_ldt_dir,
        depth=8,
        target_pass=4,
        n_sham_replicates=n_shams,
        seed=20261211,
    )
    _write_lf_json(results_dir / "hb03_b_preference_transport.json", hb03_b)
    print(f"[HB03] HB03-B complete ({time.perf_counter() - t_b:.1f}s)", flush=True)

    # 5. Run HB03-C (Directional attractor geometry, Jacobians, p2 forward transport & adaptive stopping)
    t_c = time.perf_counter()
    hb03_c = run_hb03_c_suite(
        models_and_atlases,
        dev_worlds,
        device=device,
        standard_contrast=(STANDARD_CONTRAST_JOB, std_model, std_atlas),
        depth=8,
        seed=20261211,
    )
    _write_lf_json(results_dir / "hb03_c_attractor_geometry.json", hb03_c)
    print(f"[HB03] HB03-C complete ({time.perf_counter() - t_c:.1f}s)", flush=True)

    # 6. Run HB03-D (Persistent multi-Jinn village council tournament across fresh development seasons)
    t_d = time.perf_counter()
    hb03_d = run_hb03_d_suite(
        models_and_atlases,
        train_worlds,
        train_all_obs,
        season_worlds,
        device=device,
        n_seasons=n_seasons,
        seed=20261211,
    )
    _write_lf_json(results_dir / "hb03_d_village_tournament.json", hb03_d)
    print(f"[HB03] HB03-D complete ({time.perf_counter() - t_d:.1f}s)", flush=True)

    # 7. Final frozen-weight verification across every loaded model (both core delta == 0 AND post-wrap SHA!)
    core_deltas_ok = all(
        m.core_weight_delta_l2(snap) == 0.0
        for (_, m, _), snap in zip(models_and_atlases, core_snaps)
    ) and (std_model.core_weight_delta_l2(std_core_snap) == 0.0)
    wrap_shas_ok = all(
        m.weight_sha256() == psha
        for (_, m, _), psha in zip(models_and_atlases, post_wrap_shas)
    ) and (std_model.weight_sha256() == std_post_wrap_sha)
    post_weight_ok = core_deltas_ok and wrap_shas_ok
    if not post_weight_ok:
        raise AssertionError("Frozen model core weight SHA-256 changed during HB03 execution!")

    # 8. Render interactive offline HTML atlas
    html_path = render_hb03_html(
        hb03_a=hb03_a,
        hb03_b=hb03_b,
        hb03_c=hb03_c,
        hb03_d=hb03_d,
        out_path=results_dir / "hb03_interactive_atlas.html",
    )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    summary = {
        "schema_version": HB03_SCHEMA_VERSION,
        "mode": mode,
        "execution_device": "cpu",
        "cpu_threads": cpu_threads,
        "elapsed_seconds": elapsed_s,
        "new_training_executed": False,
        "confirmation_cohort_opened": False,
        "weights_verified_frozen_end_to_end": post_weight_ok,
        "hb02_pinned_commit": HB02_PINNED_COMMIT,
        "evalmath_pinned_commit": EVALMATH_PINNED_COMMIT,
        "checkpoint_audit": {
            "all_28_verified": ckpt_audit.get("all_28_verified", False),
            "verified_ok": ckpt_audit.get("verified_ok", 0),
            "total_expected": ckpt_audit.get("total_expected", 28),
        },
        "loaded_models": loaded_meta + [std_meta],
        "artifacts": {
            "hb03_a_seal": "hb03_a_exp1b_confirmation_seal.json",
            "hb03_b_transport": "hb03_b_preference_transport.json",
            "hb03_c_attractors": "hb03_c_attractor_geometry.json",
            "hb03_d_village": "hb03_d_village_tournament.json",
            "html_atlas": html_path.name,
            "html_atlas_sha256": hashlib.sha256(html_path.read_bytes()).hexdigest(),
        },
    }
    _write_lf_json(results_dir / "hb03_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run HB03 CPU-first frozen-checkpoint campaign.")
    parser.add_argument("--mode", choices=("full", "smoke"), default="full")
    parser.add_argument("--ckpt-dir", type=Path, default=None)
    parser.add_argument("--evalmath-planner", type=Path, default=None)
    parser.add_argument("--dual-ldt-dir", type=Path, default=None)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    summary = run_hb03_campaign(
        ckpt_dir=args.ckpt_dir,
        evalmath_planner_path=args.evalmath_planner,
        dual_ldt_dir=args.dual_ldt_dir,
        results_dir=args.results_dir,
        mode=args.mode,
        cpu_threads=args.cpu_threads,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
