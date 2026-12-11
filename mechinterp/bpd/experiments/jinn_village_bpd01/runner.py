"""End-to-end runner for JINN-VILLAGE-BPD-01 (Stages A–F + HTML weightprint explorer).

Usage:
    python -m mechinterp.bpd.experiments.jinn_village_bpd01.runner --stage bce --weights-dir ...
    python -m mechinterp.bpd.experiments.jinn_village_bpd01.runner --stage village --mode gpu|cpu
    python -m mechinterp.bpd.experiments.jinn_village_bpd01.runner --stage viz
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

from mechinterp.bpd.experiments.jinn_village_bpd01.atlas import build_weightprint_atlas
from mechinterp.bpd.experiments.jinn_village_bpd01.bridge import (
    BPDRecurrentValueWrapper,
    ValueStudent,
    fresh_world_ids,
    load_frozen_dual_ldt06_models,
)
from mechinterp.bpd.experiments.jinn_village_bpd01.causal_tournament import run_stage_d_and_e
from mechinterp.bpd.experiments.jinn_village_bpd01.factorization import run_counterfactual_factorization

EXP_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = EXP_ROOT / "results"


def _write_json(path: Path, data: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


def run_stages_b_to_e(
    *,
    weights_dir: Path | None,
    out_dir: Path = RESULTS_DIR,
    static_fixtures_dir: Path | None = None,
    trm_router_dir: Path | None = None,
    hb02_ckpt_path: Path | None = None,
    evalmath_preflight: Path | None = None,
    tapes_dir: Path | None = None,
    n_disc: int = 64,
    n_dev: int = 64,
    atlas_worlds: int = 16,
    smoke: bool = False,
) -> dict[str, Any]:
    torch.set_num_threads(4)
    t0 = perf_counter()

    if weights_dir is not None and (weights_dir / "FREEZE.json").exists():
        all_models, ckpt_meta = load_frozen_dual_ldt06_models(weights_dir, bpd_rank=32)
    else:
        # Synthetic deterministic frozen models for CI / smoke without external cache
        all_models, ckpt_meta = {}, {}
        for passes in (1, 4):
            torch.manual_seed(17 + passes)
            m = ValueStudent(passes)
            m.eval()
            w = BPDRecurrentValueWrapper(m, name=f"k{passes}_smoke", bpd_rank=32)
            all_models[w.name] = w
            ckpt_meta[w.name] = {
                "file_sha256": "synthetic_smoke",
                "weight_sha256": w.weight_sha256,
                "seed": 17,
                "passes": passes,
                "parameters": sum(p.numel() for p in m.parameters()),
            }

    k4_models = {k: v for k, v in all_models.items() if v.model.passes == 4}
    k1_models = {k: v for k, v in all_models.items() if v.model.passes == 1}
    if smoke:
        n_disc = min(n_disc, 8)
        n_dev = min(n_dev, 8)
        atlas_worlds = min(atlas_worlds, 4)

    # Stage B: Weightprint Atlas
    t_b0 = perf_counter()
    atlas = build_weightprint_atlas(
        all_models,
        world_ids=fresh_world_ids("dev", atlas_worlds),
        max_passes=8,
        jacobian_sample_plans=16 if smoke else 32,
        static_fixtures_dir=static_fixtures_dir,
        trm_router_dir=trm_router_dir,
        hb02_ckpt_path=hb02_ckpt_path,
        tapes_dir=tapes_dir,
    )
    t_b = perf_counter() - t_b0
    atlas_sha = _write_json(out_dir / "weightprint_atlas.json", atlas)
    print(f"[Stage B] atlas done in {t_b:.2f}s | sha256={atlas_sha[:16]} | diag: {atlas['extra_recurrence_diagnosis']['summary']}", flush=True)

    # Stage C: Counterfactual Factorization on Discovery Roots ONLY
    t_c0 = perf_counter()
    fact_reports: dict[str, Any] = {}
    subspaces_by_model = {}
    disc_wids = fresh_world_ids("disc", n_disc)
    for mname, wrapper in sorted(k4_models.items()):
        rep, subs = run_counterfactual_factorization(
            wrapper,
            discovery_world_ids=disc_wids,
            max_passes=8,
            subspace_rank=3,
            plans_per_world=12 if smoke else 20,
        )
        fact_reports[mname] = rep
        subspaces_by_model[mname] = subs
    t_c = perf_counter() - t_c0
    fact_payload = {
        "schema_version": "jinn_village_bpd01_factorization_v1",
        "discovery_worlds": list(disc_wids),
        "models": fact_reports,
    }
    fact_sha = _write_json(out_dir / "counterfactual_factorization.json", fact_payload)
    print(f"[Stage C] factorization done in {t_c:.2f}s | sha256={fact_sha[:16]}", flush=True)

    # Stage D & E: Causal Tournament + Adaptive Recurrence + EvalMath Preflight
    t_de0 = perf_counter()
    de_result = run_stage_d_and_e(
        k4_models,
        k1_models,
        subspaces_by_model,
        dev_world_ids=fresh_world_ids("dev", n_dev),
        evalmath_preflight_script=evalmath_preflight,
        out_dir=out_dir,
        sham_replicates=2 if smoke else 4,
    )
    t_de = perf_counter() - t_de0
    de_sha = _write_json(out_dir / "causal_tournament.json", de_result)
    pol_sha = _write_json(out_dir / "frozen_policy_manifest.json", de_result["frozen_policy_manifest"])
    print(f"[Stage D+E] tournament done in {t_de:.2f}s | sha256={de_sha[:16]} | policy={pol_sha[:16]}", flush=True)

    receipt = {
        "experiment_id": "jinn_village_bpd01",
        "smoke": smoke,
        "wall_seconds": round(perf_counter() - t0, 3),
        "stage_seconds": {"stage_b": round(t_b, 3), "stage_c": round(t_c, 3), "stage_d_e": round(t_de, 3)},
        "checkpoints_audited": ckpt_meta,
        "artifact_sha256": {
            "weightprint_atlas.json": atlas_sha,
            "counterfactual_factorization.json": fact_sha,
            "causal_tournament.json": de_sha,
            "frozen_policy_manifest.json": pol_sha,
        },
    }
    _write_json(out_dir / "stages_bce_receipt.json", receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="JINN-VILLAGE-BPD-01 Runner")
    p.add_argument("--stage", choices=("bce", "village", "viz", "all"), default="bce")
    p.add_argument("--weights-dir", type=Path, default=None)
    p.add_argument("--static-fixtures-dir", type=Path, default=None)
    p.add_argument("--trm-router-dir", type=Path, default=None)
    p.add_argument("--hb02-ckpt", type=Path, default=None)
    p.add_argument("--evalmath-preflight", type=Path, default=None)
    p.add_argument("--tapes-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=RESULTS_DIR)
    p.add_argument("--n-disc", type=int, default=64)
    p.add_argument("--n-dev", type=int, default=64)
    p.add_argument("--atlas-worlds", type=int, default=16)
    p.add_argument("--llm-mode", choices=("cpu_deterministic", "qwen3_4b_gpu"), default="cpu_deterministic")
    p.add_argument("--qwen-model-path", type=Path, default=None)
    p.add_argument("--paper-root", type=Path, default=None)
    p.add_argument("--local-cache-dir", type=Path, default=None)
    p.add_argument("--n-seasons", type=int, default=4)
    p.add_argument("--councils-per-season", type=int, default=4)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args(argv)

    if args.stage in ("bce", "all"):
        run_stages_b_to_e(
            weights_dir=args.weights_dir,
            out_dir=args.out_dir,
            static_fixtures_dir=args.static_fixtures_dir,
            trm_router_dir=args.trm_router_dir,
            hb02_ckpt_path=args.hb02_ckpt,
            evalmath_preflight=args.evalmath_preflight,
            tapes_dir=args.tapes_dir,
            n_disc=args.n_disc,
            n_dev=args.n_dev,
            atlas_worlds=args.atlas_worlds,
            smoke=args.smoke,
        )
    if args.stage in ("village", "all"):
        from mechinterp.bpd.experiments.jinn_village_bpd01.village_rollout import run_village_stage_a_and_f

        if args.weights_dir is not None and (args.weights_dir / "FREEZE.json").exists():
            all_models, _ = load_frozen_dual_ldt06_models(args.weights_dir, bpd_rank=32)
            wrapper = all_models["k4_seed17"]
        else:
            torch.manual_seed(21)
            m = ValueStudent(4)
            m.eval()
            wrapper = BPDRecurrentValueWrapper(m, name="k4_smoke", bpd_rank=32)
        _, subs = run_counterfactual_factorization(
            wrapper,
            discovery_world_ids=fresh_world_ids("disc", 8 if args.smoke else args.n_disc),
            max_passes=8,
            subspace_rank=3,
            plans_per_world=12 if args.smoke else 20,
        )
        v_res = run_village_stage_a_and_f(
            wrapper,
            subs,
            llm_mode=args.llm_mode,
            qwen_model_path=args.qwen_model_path,
            paper_root=args.paper_root,
            local_cache_dir=args.local_cache_dir,
            n_seasons=2 if args.smoke else args.n_seasons,
            councils_per_season=2 if args.smoke else args.councils_per_season,
        )
        out_name = (
            "village_rollout_gpu.json" if args.llm_mode == "qwen3_4b_gpu" else "village_rollout_cpu.json"
        )
        v_sha = _write_json(args.out_dir / out_name, v_res)
        print(
            f"[Stage A+F village ({args.llm_mode})] done in {v_res['wall_seconds']}s | sha256={v_sha[:16]} | "
            f"delta={v_res['paired_season_deltas_f_minus_a']} | beast={v_res['beast_invariants']}",
            flush=True,
        )
    if args.stage in ("viz", "all"):
        from mechinterp.bpd.experiments.jinn_village_bpd01.viz import build_explorer_html

        out_html = build_explorer_html(args.out_dir)
        print(f"[Viz] wrote {out_html}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
