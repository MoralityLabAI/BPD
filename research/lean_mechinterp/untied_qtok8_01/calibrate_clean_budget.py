"""Calibrate complement-perturbation budget strictly on untouched clean runs of disjoint untied roots.

Uses saved LVMI-02 transport_fit/untied roots [10..17] (n=8, strictly disjoint from both
LVMI-02 dev [101..112] and fresh evaluation roots [201..224]) and evaluates UNTOUCHED CLEAN
models ONLY (zero edited outcomes inspected).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LVMI_DIR = HERE.parent / "lvmi02"
COMP_DIR = HERE.parent / "comp_robust01"
for p in (str(HERE), str(LVMI_DIR), str(COMP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import core as comp_core  # noqa: E402
import gpu_engine  # noqa: E402
from model import persistent_state_radius_sq, visit1_state, visit2_state  # noqa: E402
from task import DEV_RESET_OPS, V1_CANONICAL_4, V2_RECIPIENTS, apply_op, v1_state_of, v2_donor_index_for_state, v2_state_of  # noqa: E402
from transport import PERSISTENT_DIM  # noqa: E402

CAL_SEEDS = list(range(10, 18))
EPS_GRID = [0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15]


def load_cal_models() -> list[dict[str, Any]]:
    models = []
    for seed in CAL_SEEDS:
        p = LVMI_DIR / "results" / "transport_fit" / "untied" / f"seed_{seed}" / "final" / "model.json"
        if not p.exists():
            p = LVMI_DIR / "results" / "transport_fit" / "untied" / f"seed_{seed}" / "model.json"
        models.append(json.loads(p.read_text(encoding="utf-8")))
    return models


def main() -> int:
    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    dev = torch.device("cuda")
    models = load_cal_models()
    gmdl = gpu_engine.BatchedGPUExactModel(models, device=dev)
    R = len(models)
    N = len(V2_RECIPIENTS)

    v1_base = torch.tensor(
        [[visit1_state(m, (p[0], p[1], p[2])) for p in V2_RECIPIENTS] for m in models],
        dtype=torch.float64, device=dev,
    )
    v1_alt = torch.tensor(
        [[visit1_state(m, V1_CANONICAL_4[(v1_state_of((p[0], p[1], p[2])) + 2) % 4]) for p in V2_RECIPIENTS] for m in models],
        dtype=torch.float64, device=dev,
    )
    v2_all = [[visit2_state(m, p) for p in V2_RECIPIENTS] for m in models]
    v2_base = torch.tensor(v2_all, dtype=torch.float64, device=dev)
    v2_alt = torch.tensor(
        [[v2_all[ri][v2_donor_index_for_state((v2_state_of(p) + 2) % 4, r_idx)] for r_idx, p in enumerate(V2_RECIPIENTS)] for ri in range(R)],
        dtype=torch.float64, device=dev,
    )
    op2_embs = torch.stack([gmdl.op_embs[p[3]] for p in V2_RECIPIENTS], dim=0).unsqueeze(0).expand(R, N, -1).contiguous()
    rev_t = torch.tensor(
        comp_core.build_target_tuples("real_target", [v2_state_of(p) for p in V2_RECIPIENTS]),
        dtype=torch.int64, device=dev,
    ).unsqueeze(0).expand(R, N, 4).contiguous()
    rst_t = torch.tensor(
        [[apply_op(v2_state_of(p), op) for op in DEV_RESET_OPS] for p in V2_RECIPIENTS],
        dtype=torch.int64, device=dev,
    ).unsqueeze(0).expand(R, N, 2).contiguous()
    v2_rads = torch.tensor(
        [[math.sqrt(persistent_state_radius_sq(v2_all[ri][r_idx])) for r_idx in range(N)] for ri in range(R)],
        dtype=torch.float64, device=dev,
    )
    zero_edit = torch.zeros((R, N, PERSISTENT_DIM), dtype=torch.float64, device=dev)

    # Clean untouched baseline (eps = 0)
    base_rev_mask = (gmdl.v2_to_rev_logits(v2_base).argmax(dim=-1) == rev_t).all(dim=-1)  # (R, 16)
    base_rst_mask = (gmdl.v2_to_rst_logits(v2_base).argmax(dim=-1) == rst_t).all(dim=-1)
    base_rev_mean = float(base_rev_mask.to(torch.float64).mean().item())
    base_rst_mean = float(base_rst_mask.to(torch.float64).mean().item())
    mean_v2_rad = float(v2_rads.mean().item())

    sweep: dict[str, list[dict[str, Any]]] = {"v2_only": [], "joint_v1_v2": []}
    for scope in ("v2_only", "joint_v1_v2"):
        v1_b, v2_b = comp_core.active_anatomical_blocks((), scope)
        v1_c, v2_c = comp_core.active_complement_coords((), scope)
        d1, d2 = len(v1_c), len(v2_c)
        d_act = d1 + d2
        for eps in EPS_GRID:
            b_int = torch.round(eps * v2_rads)
            b_sq = b_int * b_int

            # Random (4 exact L2^2 draws)
            rng = random.Random(20261219 + int(round(eps * 1000)) + (0 if scope == "v2_only" else 10000))
            rand_rev_rates = []
            for _ in range(4):
                c1_l = np.zeros((R, N, PERSISTENT_DIM), dtype=np.float64)
                c2_l = np.zeros((R, N, PERSISTENT_DIM), dtype=np.float64)
                b_sq_np = b_sq.cpu().numpy().astype(np.int64)
                for ri in range(R):
                    for ni in range(N):
                        vec = comp_core.matched_random_on_support(d_act, int(b_sq_np[ri, ni]), rng)
                        if d1 > 0:
                            c1_l[ri, ni, v1_c] = vec[:d1]
                        if d2 > 0:
                            c2_l[ri, ni, v2_c] = vec[d1:]
                c1_t = torch.tensor(c1_l, dtype=torch.float64, device=dev)
                c2_t = torch.tensor(c2_l, dtype=torch.float64, device=dev)
                if d1 > 0:
                    h2_p = gmdl.step_visit_full(gpu_engine.add_persistent_delta_gpu(v1_base, c1_t), op2_embs, 1)
                else:
                    h2_p = v2_base
                h2_tot = gpu_engine.add_persistent_delta_gpu(h2_p, c2_t) if d2 > 0 else h2_p
                ok = (gmdl.v2_to_rev_logits(h2_tot).argmax(dim=-1) == rev_t).all(dim=-1)
                rand_rev_rates.append(float(ok.to(torch.float64).mean().item()))

            ex = gpu_engine.evaluate_exhaustive_complement_gpu(
                gmdl, v1_base, v1_alt, v2_base, v2_alt, op2_embs,
                zero_edit, v1_b, v2_b, (), rev_t, rst_t, b_sq,
            )
            adv = gpu_engine.evaluate_adversarial_coord_complement_gpu(
                gmdl, v1_base, v2_base, op2_embs,
                zero_edit, v1_c, v2_c, (), rev_t, rst_t, b_sq,
                budget_evals=192, seed=20261221 + int(round(eps * 1000)),
            )

            ex_rev = float(ex["rev_sim_mask"].to(torch.float64).mean().item())
            adv_rev = float(adv["rev_sim_mask"].to(torch.float64).mean().item())
            adv_rst = float(adv["rst_sim_mask"].to(torch.float64).mean().item())
            clean_to_wrong_adv = float((base_rev_mask & (~adv["rev_sim_mask"])).sum().item() / max(1, int(base_rev_mask.sum().item())))
            clean_to_wrong_ex = float((base_rev_mask & (~ex["rev_sim_mask"])).sum().item() / max(1, int(base_rev_mask.sum().item())))
            row = {
                "eps_comp_rel": eps,
                "mean_budget_l2": float(b_int.mean().item()),
                "rand_mean_rev_sim": float(np.mean(rand_rev_rates)),
                "exh_rev_sim": ex_rev,
                "exh_retention": ex_rev / base_rev_mean if base_rev_mean > 0 else 0.0,
                "exh_clean_to_wrong_rev": clean_to_wrong_ex,
                "coord_adv_rev_sim": adv_rev,
                "coord_adv_retention": adv_rev / base_rev_mean if base_rev_mean > 0 else 0.0,
                "coord_adv_clean_to_wrong_rev": clean_to_wrong_adv,
                "coord_adv_rst_sim": adv_rst,
            }
            sweep[scope].append(row)
            print(
                f"[{scope:11s}] eps={eps:.2f} (B={row['mean_budget_l2']:4.1f}) | "
                f"rand={row['rand_mean_rev_sim']:.3f} | exh={ex_rev:.3f} (ret={row['exh_retention']:.3f}) | "
                f"coord192={adv_rev:.3f} (ret={row['coord_adv_retention']:.3f}, corr={clean_to_wrong_adv:.3f}, rst={adv_rst:.3f})",
                flush=True,
            )

    # Apply pre-committed calibration selection rule on primary same-visit scope (v2_only):
    # Largest eps > 0 with coord_adv_retention >= 0.85 AND exh_retention >= 0.90
    v2_nonzero = [r for r in sweep["v2_only"] if r["eps_comp_rel"] > 0.0]
    eligible_primary = [r for r in v2_nonzero if r["coord_adv_retention"] >= 0.85 and r["exh_retention"] >= 0.90]
    selected_primary = max(eligible_primary, key=lambda r: r["eps_comp_rel"]) if eligible_primary else v2_nonzero[0]

    # Secondary stress dose: largest eps > selected_primary with exh_retention >= 0.80 (still informative on exhaustive fixture)
    eligible_stress = [r for r in v2_nonzero if r["eps_comp_rel"] > selected_primary["eps_comp_rel"] and r["exh_retention"] >= 0.80]
    selected_stress = max(eligible_stress, key=lambda r: r["eps_comp_rel"]) if eligible_stress else selected_primary

    out = {
        "schema": "BPD-UNTIED-QTOK8-01/clean-budget-calibration/v1",
        "calibration_cohort": "lvmi02/results/transport_fit/untied seeds [10..17] (disjoint from LVMI-02 dev and fresh roots)",
        "n_calibration_roots": R,
        "edited_outcomes_inspected": False,
        "device": torch.cuda.get_device_name(0),
        "base_clean_rev_sim": base_rev_mean,
        "base_clean_rst_sim": base_rst_mean,
        "mean_v2_radius": mean_v2_rad,
        "selection_rule_primary": "largest eps_comp_rel > 0 on v2_only with coord_adv_retention >= 0.85 AND exh_retention >= 0.90",
        "selected_primary_eps_comp_rel": selected_primary["eps_comp_rel"],
        "selected_primary_summary": selected_primary,
        "selection_rule_secondary_stress": "largest eps_comp_rel > primary on v2_only with exh_retention >= 0.80",
        "selected_secondary_stress_eps_comp_rel": selected_stress["eps_comp_rel"],
        "selected_secondary_stress_summary": selected_stress,
        "sweep": sweep,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
    }
    gpu_engine.write_json_lf(HERE / "results" / "clean_budget_calibration.json", out)
    print(f"\nCALIBRATION SELECTED: primary eps={selected_primary['eps_comp_rel']:.2f}, secondary_stress eps={selected_stress['eps_comp_rel']:.2f} ({out['elapsed_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
