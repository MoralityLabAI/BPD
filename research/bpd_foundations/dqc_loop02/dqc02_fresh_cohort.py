"""DQC-LOOP-02 Section 4: Fresh Prospective Developmental Cohort (12 Independent FIT + 12 Fresh DEV Roots).

Strictly separated from DQC-LOOP-01 exposed roots under brand-new namespace `DQC-LOOP-02-fresh`:
  1. Trains 12 independent FIT roots and evaluates matched-rank (m=64 independent coefficients)
     continuous actuators (`local64`, `global64`, `random_local64`, `random_global64`, exact 1% FP32 dose,
     18 fwd / 16 bwd search budget) strictly on outer FIT.
  2. Enforces the registered +15.0 pp offline attainable recovery gate on outer FIT BEFORE advancing
     to DEV observer contrasts; locks winning actuator (`local64` vs `global64` on FIT) AND strongest
     Coda observer (`coda_readout` vs `coda_history`) AND saves `fresh_fit_lock.json` BEFORE DEV!
  3. Trains 12 fresh independent DEV roots and scores ALL registered observation/control arms:
     `hybrid` (4 PCA + 4 BPD, Primary), `coda_readout`, `coda_history`, `pca_carry`, `bpd_carry`,
     `action_sufficient_d8`, `obs_regression_d8`, `random_carry`, `shuffled_observation` (sham),
     `full_carry_learned` (768-D learned, NOT an exact oracle), `fixed_best_action`,
     `random_action_sham`, `no_op_disturbed`, and `offline_searched_lower_bound`.
  4. Records exact final board success (T=8), separate late-trajectory preservation (T=8 & T=10),
     clean 5-blank gross corruption (<= 5 pp cap), exact dose delivery errors, quantized `local64`
     discrete fiber decomposition (b in {1,2,4}), exact safe-action covers N_cover / b_min,
     Holm-Bonferroni 5-comparison family, and pinned EvalMath strict preflight (`heldout_sealed=false`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.bpd_foundations.dqc_loop01.dqc_atlas_and_confinement import (
    ROOT_NAMESPACE_DQC,
    build_dqc_root_splits,
    build_model_intrinsic_k_basis,
    fit_observation_interfaces,
    generate_benign_disturbance,
    project_observation,
    train_t8_recurrent_model,
)
from research.bpd_foundations.dqc_loop01.native_adapters import (
    DQCResourceGuard,
    RecurrentCircuitNetAdapter,
    configure_cpu_first_determinism,
)
from research.bpd_foundations.theta02_functional.gyms import (
    assert_disjoint_roots,
    derive_root_seed,
    exact_verifier,
)
from research.bpd_foundations.theta02_functional.hardware import DEFAULT_EVALMATH_PREFLIGHT
from .action_cover_math import exact_finite_audit, solve_action_cover
from .audit_discrete import menus, quantize, score as score_discrete
from .continuous import edit, fit_policy, predict, search, unit
from .exposed_actuator_and_observer_study import (
    _bases_for_rank,
    fit_action_sufficient_observer,
    fit_obs_regression_control,
    verify_all,
)

FRESH_NAMESPACE = "DQC-LOOP-02-fresh"


def _exact_sign_test_p(diffs: np.ndarray) -> tuple[int, int, int, float]:
    pos, neg, tie = int((diffs > 0).sum()), int((diffs < 0).sum()), int((diffs == 0).sum())
    nz = pos + neg
    if nz == 0:
        return pos, neg, tie, 1.0
    p = min(1.0, 2.0 * sum(math.comb(nz, j) for j in range(min(pos, neg) + 1)) * (0.5**nz))
    return pos, neg, tie, float(p)


def _paired_contrast(rows: list[dict[str, Any]], a: str, b: str, seed: int) -> dict[str, Any]:
    diffs = np.array([r["policies"][a]["query_acc"] - r["policies"][b]["query_acc"] for r in rows], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = np.mean(rng.choice(diffs, size=(4000, len(diffs)), replace=True), axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    pos, neg, tie, pv = _exact_sign_test_p(diffs)
    return {
        "arm_a": a, "arm_b": b, "n_roots": len(rows),
        "mean_effect_acc": round(float(diffs.mean()), 6),
        "mean_effect_pp": round(100.0 * float(diffs.mean()), 4),
        "std_effect_pp": round(100.0 * float(diffs.std(ddof=1)), 4) if len(diffs) > 1 else 0.0,
        "root_bootstrap_95ci_pp": [round(100.0 * float(lo), 4), round(100.0 * float(hi), 4)],
        "positive_roots": pos, "negative_roots": neg, "tied_roots": tie,
        "exact_sign_test_p_two_sided": round(pv, 6),
        "per_root_effects_acc": [round(float(x), 6) for x in diffs],
    }


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.zeros(m)
    rmax = 0.0
    for rank, idx in enumerate(order):
        rmax = max(rmax, min(1.0, (m - rank) * pvals[idx]))
        adj[idx] = rmax
    return [round(float(x), 6) for x in adj]


def _eval_root(
    rid: str,
    seed: int,
    epochs: int,
    local_rank: int,
    locked_actuator_name: str | None,
    run_all_actuators_search: bool,
    run_discrete_cover_audit: bool,
    guard: DQCResourceGuard,
) -> dict[str, Any]:
    dev = torch.device("cpu")
    splits = build_dqc_root_splits(rid, seed)
    model, tinfo = train_t8_recurrent_model(
        splits["x_train"], splits["y_train"], seed=seed, device=dev, steps=8, epochs=epochs, guard=guard
    )
    ad = RecurrentCircuitNetAdapter(model)
    def roll_t8(h, xe): return ad.rollout_from(h, xe, 6)[1][-1]

    def roll_t8_and_t10(h, xe):
        _, lseq = ad.rollout_from(h, xe, 8)  # pass 2 -> pass 10; lseq[6]=pass 8, lseq[8]=pass 10
        return lseq[6], lseq[8]

    x_if, y_if = splits["x_ifit"], splits["y_ifit"]
    x_qu, y_qu = splits["x_query"], splits["y_query"]
    x_qu5, y_qu5 = splits["x_query_clean5"], splits["y_query_clean5"]

    with torch.no_grad():
        h0_if, xe_if = ad.prelude(x_if); st_if, lg_if = ad.rollout_from(h0_if, xe_if, 2)
        h0_qu, xe_qu = ad.prelude(x_qu); st_qu, lg_qu = ad.rollout_from(h0_qu, xe_qu, 2)
        h0_c5, xe_c5 = ad.prelude(x_qu5); st_c5, lg_c5 = ad.rollout_from(h0_c5, xe_c5, 2)

    dist_basis, null_frac = build_model_intrinsic_k_basis(ad, x_if, seed=seed, rank=8, boundary_pass=2, horizon=8)
    h2_if_d, _, _ = generate_benign_disturbance(
        st_if[2], ad, xe_if, y_if, subspace_seed=seed, sample_seed=seed + 1001,
        disturbance_rel_norm=0.04, basis_override=dist_basis,
    )
    h2_qu_d, _, _ = generate_benign_disturbance(
        st_qu[2], ad, xe_qu, y_qu, subspace_seed=seed, sample_seed=seed + 2002,
        disturbance_rel_norm=0.04, basis_override=dist_basis,
    )
    bases = fit_observation_interfaces(ad, x_if, y_if, st_if[2], h2_if_d, st_if[1], xe_if, seed=seed)

    with torch.no_grad():
        lg_if_d8 = roll_t8(h2_if_d, xe_if)
        bf = verify_all(lg_if_d8, y_if)
        cef = F.cross_entropy(lg_if_d8.reshape(-1, 4), y_if.reshape(-1), reduction="none").reshape(len(y_if), -1).mean(1)

        lg_qu_d8, lg_qu_d10 = roll_t8_and_t10(h2_qu_d, xe_qu)
        bq = verify_all(lg_qu_d8, y_qu)
        bq_traj = bq & verify_all(lg_qu_d10, y_qu)

        bc = verify_all(roll_t8(st_c5[2], xe_c5), y_qu5)

        def _build_z(h_cur, lg_prev):
            now = ad.coda(h_cur)
            z = {
                name: project_observation(name, 8, h_cur, now, lg_prev, bases).double()
                for name in ("coda_readout", "coda_history", "pca_carry", "bpd_carry", "random_carry")
            }
            z["hybrid"] = torch.cat([z["pca_carry"][:, :4], z["bpd_carry"][:, :4]], dim=1)
            z["full_carry_learned"] = project_observation("full_state_oracle", 768, h_cur, now, lg_prev, bases).double()
            return z

        zf = _build_z(h2_if_d, lg_if[1])
        zq = _build_z(h2_qu_d, lg_qu[1])
        zc = _build_z(st_c5[2], lg_c5[1])

    def _offline_search(h, xe, y, basis, tag):
        rows = []
        for i in range(0, len(h), 16):
            guard.check(f"{tag}_{i}", check_gpu=False)
            rows.append(search(roll_t8, h[i : i + 16], xe[i : i + 16], y[i : i + 16], basis, seed=seed + i + 713, verify=verify_all))
        return {
            "coefficients": torch.cat([r["coefficients"] for r in rows]),
            "ok": torch.cat([r["ok"] for r in rows]),
            "max_dose_error": max(r["max_dose_error"] for r in rows),
            "forwards_per_case": rows[0]["forwards_per_case"],
            "backwards_per_case": rows[0]["backwards_per_case"],
        }

    # Build matched-rank m = 16 * local_rank (64 independent coefficients!) continuous write bases strictly from FIT!
    cont_bases = _bases_for_rank(bases["V_bpd"], tokens=16, local_rank=local_rank, seed=seed + 5)
    actuators_to_search = ("local", "global", "random_local", "random_global") if run_all_actuators_search else (locked_actuator_name or "local",)
    actuator_search_summary: dict[str, Any] = {}
    fit_searches: dict[str, Any] = {}
    for aname in actuators_to_search:
        fo = _offline_search(h2_if_d, xe_if, y_if, cont_bases[aname], f"{rid[-8:]}_{aname}_f")
        fit_searches[aname] = fo
        # Query offline search only as a non-deployable lower-bound diagnostic!
        qo = _offline_search(h2_qu_d, xe_qu, y_qu, cont_bases[aname], f"{rid[-8:]}_{aname}_q")
        actuator_search_summary[aname] = {
            "rank_coefficients": int(cont_bases[aname].shape[1]),
            "fit_mandatory_acc": round(float(fo["ok"].double().mean().item()), 6),
            "fit_mandatory_gain_pp": round(100.0 * float((fo["ok"].double() - bf.double()).mean().item()), 4),
            "fit_optional_noop_acc": round(float((fo["ok"] | bf).double().mean().item()), 6),
            "query_mandatory_acc": round(float(qo["ok"].double().mean().item()), 6),
            "query_mandatory_gain_pp": round(100.0 * float((qo["ok"].double() - bq.double()).mean().item()), 4),
            "query_optional_noop_acc": round(float((qo["ok"] | bq).double().mean().item()), 6),
            "query_recoveries": int((qo["ok"] & ~bq).sum()),
            "query_corruptions": int((~qo["ok"] & bq).sum()),
            "max_dose_error": max(fo["max_dose_error"], qo["max_dose_error"]),
            "forwards_per_case": qo["forwards_per_case"],
            "backwards_per_case": qo["backwards_per_case"],
        }

    # Evaluate deployed FIT-only controllers on the primary actuator (`locked_actuator_name` or `"local"` on FIT)!
    act_use = locked_actuator_name or "local"
    b_use = cont_bases[act_use]
    fo_use = fit_searches[act_use]

    # Add FIT-only action-sufficient contrastive observer & scalar observational regression control!
    hm_as, W_as = fit_action_sufficient_observer(h2_if_d.reshape(len(h2_if_d), -1), fo_use["coefficients"], ~bf, d_obs=8, seed=seed)
    hm_or, W_or = fit_obs_regression_control(h2_if_d.reshape(len(h2_if_d), -1), cef, (~bf).float(), d_obs=8, seed=seed)
    for z_d, h_c in ((zf, h2_if_d), (zq, h2_qu_d), (zc, st_c5[2])):
        hf_f = h_c.reshape(len(h_c), -1)
        z_d["action_sufficient_d8"] = ((hf_f - hm_as) @ W_as).double()
        z_d["obs_regression_d8"] = ((hf_f - hm_or) @ W_or).double()

    def _score_coeffs(c_q: torch.Tensor, c_c: torch.Tensor, sensor_d: int, hist_bufs: int = 0) -> dict[str, Any]:
        with torch.no_grad():
            hq_e, eq = edit(h2_qu_d, c_q, b_use)
            hc_e, ec = edit(st_c5[2], c_c, b_use)
            lq8, lq10 = roll_t8_and_t10(hq_e, xe_qu)
            oq8 = verify_all(lq8, y_qu)
            oq_traj = oq8 & verify_all(lq10, y_qu)
            oc8 = verify_all(roll_t8(hc_e, xe_c5), y_qu5)
        return {
            "delivery_failed": False,
            "sensor_dim_d": sensor_d,
            "stored_history_buffers": hist_bufs,
            "read_ports": 1 + hist_bufs,
            "write_coefficients": int(b_use.shape[1]),
            "query_acc": round(float(oq8.double().mean().item()), 6),
            "query_gain_vs_noop_pp": round(100.0 * float((oq8.double() - bq.double()).mean().item()), 4),
            "query_recoveries": int((oq8 & ~bq).sum()),
            "query_corruptions": int((~oq8 & bq).sum()),
            "trajectory_T8_T10_acc": round(float(oq_traj.double().mean().item()), 6),
            "trajectory_gain_pp": round(100.0 * float((oq_traj.double() - bq_traj.double()).mean().item()), 4),
            "clean5_gross_corr_pp": round(100.0 * float((~oc8 & bc).double().mean().item()), 4),
            "max_dose_error": max(eq, ec),
        }

    policies: dict[str, Any] = {}
    sensor_specs = [
        ("hybrid", 8, 0),
        ("coda_readout", 8, 0),
        ("coda_history", 8, 1),
        ("pca_carry", 8, 0),
        ("bpd_carry", 8, 0),
        ("action_sufficient_d8", 8, 0),
        ("obs_regression_d8", 8, 0),
        ("random_carry", 8, 0),
        ("full_carry_learned", 768, 0),
    ]
    for name, sdim, hbuf in sensor_specs:
        pol = fit_policy(zf[name], fo_use["coefficients"], ridge=10.0 if sdim > 64 else 1.0)
        cq, fbq = predict(pol, zq[name])
        cc, fbc = predict(pol, zc[name])
        policies[name] = {**_score_coeffs(cq, cc, sdim, hbuf), "fallbacks": fbq + fbc}

        # Matched shuffled-observation sham (permute query observations of hybrid!)
        if name == "hybrid":
            rng_s = np.random.default_rng(seed + 81818)
            pq = torch.from_numpy(rng_s.permutation(len(zq[name])))
            pc = torch.from_numpy(rng_s.permutation(len(zc[name])))
            policies["shuffled_observation"] = {**_score_coeffs(cq[pq], cc[pc], 8, 0), "fallbacks": fbq + fbc}

    # Fixed best action (mean FIT searched unit direction)
    mean_dir = fo_use["coefficients"].mean(dim=0, keepdim=True)
    if float(mean_dir.norm().item()) <= 1e-12:
        mean_dir[0, 0] = 1.0
    fixed_c = unit(mean_dir).expand(len(h2_qu_d), -1)
    policies["fixed_best_action"] = _score_coeffs(fixed_c, fixed_c[: len(st_c5[2])], 0, 0)

    # Dose-matched random action sham
    gen_ra = torch.Generator().manual_seed(seed + 82828)
    ra_q = unit(torch.randn(len(h2_qu_d), b_use.shape[1], generator=gen_ra))
    ra_c = unit(torch.randn(len(st_c5[2]), b_use.shape[1], generator=gen_ra))
    policies["random_action_sham"] = _score_coeffs(ra_q, ra_c, 0, 0)

    # Separate No-Op diagnostic baseline
    policies["no_op_disturbed"] = {
        "delivery_failed": False,
        "sensor_dim_d": 0,
        "stored_history_buffers": 0,
        "read_ports": 0,
        "write_coefficients": 0,
        "query_acc": round(float(bq.double().mean().item()), 6),
        "query_gain_vs_noop_pp": 0.0,
        "query_recoveries": 0,
        "query_corruptions": 0,
        "trajectory_T8_T10_acc": round(float(bq_traj.double().mean().item()), 6),
        "trajectory_gain_pp": 0.0,
        "clean5_gross_corr_pp": 0.0,
        "max_dose_error": 0.0,
    }

    # Optional discrete `local64` quantized fiber & exact action-cover audit on first 6 DEV roots
    discrete_cover_audit = None
    if run_discrete_cover_audit:
        ms = menus(bases["action_library"], seed)
        qb_loc, _, _ = score_discrete(ad, h2_qu_d, xe_qu, y_qu, ms["local64"], guard, f"{rid[-8:]}_loc64_d")
        cov0 = solve_action_cover(qb_loc.int().numpy(), delta_rel=0.0)
        cov5 = solve_action_cover(qb_loc.int().numpy(), delta_rel=0.05)
        fib = {}
        for iface in ("hybrid", "coda_readout", "coda_history", "action_sufficient_d8", "obs_regression_d8"):
            fib[iface] = {}
            for b_bits in (1, 2, 4):
                sym = quantize(zf[iface], zq[iface], b_bits)
                au = exact_finite_audit(qb_loc.int().numpy(), [tuple(r) for r in sym.tolist()])
                fib[iface][str(b_bits)] = {
                    "U": round(au["U"], 6),
                    "U_phi": round(au["U_phi"], 6),
                    "obs_regret_pp": round(100.0 * (au["U"] - au["U_phi"]), 4),
                    "groups": au["groups"],
                }
        discrete_cover_audit = {
            "local64_U": round(float(qb_loc.any(dim=1).double().mean().item()), 6),
            "local64_gain_pp": round(100.0 * float((qb_loc.any(dim=1).double() - bq.double()).mean().item()), 4),
            "n_cover_exact": cov0["n_cover"],
            "b_min_exact_bits": cov0["b_min_bits"],
            "certified_exact": cov0["certified_exact"],
            "n_cover_delta5": cov5["n_cover"],
            "fibers": fib,
        }

    return {
        "root_id": rid,
        "seed": seed,
        "train_info": tinfo,
        "split_hashes": splits["hashes"],
        "admissible_clean5_60pct": bool(float(bc.double().mean().item()) >= 0.60),
        "clean5_baseline_acc": round(float(bc.double().mean().item()), 6),
        "disturbed_baseline_acc": round(float(bq.double().mean().item()), 6),
        "disturbed_trajectory_T8_T10_acc": round(float(bq_traj.double().mean().item()), 6),
        "dist_basis_coda_null_frac": round(null_frac, 6),
        "actuator_used_for_policies": act_use,
        "actuator_search_summary": actuator_search_summary,
        "policies": policies,
        "discrete_local64_cover_audit": discrete_cover_audit,
    }


def run_evalmath_dqc02(dev_rows: list[dict[str, Any]], strongest_coda: str, out_dir: Path) -> dict[str, Any]:
    pilot_units = []
    for r in dev_rows:
        pol = r["policies"]
        eff = pol["hybrid"]["query_acc"] - pol[strongest_coda]["query_acc"]
        sh1 = pol["shuffled_observation"]["query_acc"] - pol["random_action_sham"]["query_acc"]
        pilot_units.append({"unit_id": r["root_id"], "paired_effect": f"{eff:.6f}", "sham_effects": [f"{sh1:.6f}"]})

    spec = {
        "schema_version": 1,
        "experiment_id": "DQC-LOOP-02-fresh-continuous-hybrid-vs-coda-12dev",
        "independent_unit": "independently trained 8-pass recurrent model/world root",
        "alpha": "0.05",
        "scientific_min_effect": "0.10",
        "target_effect": "0.15",
        "measurement_resolution": f"{1.0 / 128.0:.6f}",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 5,
        "confirm_units_planned": 64,
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "pilot": pilot_units,
    }
    p_in = out_dir / "evalmath_pilot_dqc02_12dev.json"
    p_out = out_dir / "evalmath_preflight_dqc02_12dev.json"
    p_in.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(DEFAULT_EVALMATH_PREFLIGHT), "--pilot", str(p_in), "--out", str(p_out), "--report", "--strict"],
        capture_output=True, text=True, timeout=30,
    )
    return {
        "exit_code": proc.returncode,
        "report": json.loads(p_out.read_text(encoding="utf-8")) if p_out.is_file() else None,
        "stderr": proc.stderr.strip(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-fit", type=int, default=12)
    p.add_argument("--n-dev", type=int, default=12)
    p.add_argument("--epochs", type=int, default=95)
    p.add_argument("--local-rank", type=int, default=4)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_cpu_first_determinism(cpu_threads=2)
    guard = DQCResourceGuard(log_path=args.out_dir / "dqc02_fresh_cohort_telemetry.jsonl")
    guard.check("fresh_start", check_gpu=False)

    # Assert strict disjointness from DQC-LOOP-01 roots!
    old_roots = [derive_root_seed(ROOT_NAMESPACE_DQC, "run_cd_sudoku4_t8", c, i)[0] for c in ("fit", "dev") for i in range(12)]
    fit_roots = [derive_root_seed(FRESH_NAMESPACE, "fresh_cont_sudoku4_t8", "fit", i) for i in range(args.n_fit)]
    dev_roots = [derive_root_seed(FRESH_NAMESPACE, "fresh_cont_sudoku4_t8", "dev", i) for i in range(args.n_dev)]
    assert_disjoint_roots([r[0] for r in fit_roots], [r[0] for r in dev_roots], old_roots)

    reg_path = Path(__file__).resolve().parent / "REGISTRATION_DQC02_FRESH.json"
    reg_sha = hashlib.sha256(reg_path.read_bytes()).hexdigest()

    ledger = {
        "schema": "DQC-LOOP-02/fresh-root-ledger/v1",
        "namespace": FRESH_NAMESPACE,
        "registration_sha256": reg_sha,
        "local_rank": args.local_rank,
        "write_coefficients": 16 * args.local_rank,
        "confirmation_authorized": False,
        "heldout_sealed": False,
        "fit_roots": [{"root_id": r, "seed": s} for r, s in fit_roots],
        "dev_roots": [{"root_id": r, "seed": s} for r, s in dev_roots],
    }
    ledger_bytes = (json.dumps(ledger, indent=2) + "\n").encode("utf-8")
    (args.out_dir / "fresh_root_ledger.json").write_bytes(ledger_bytes)
    ledger_sha = hashlib.sha256(ledger_bytes).hexdigest()

    # --- STAGE 1: 12 INDEPENDENT OUTER FIT ROOTS ---
    fit_part = args.out_dir / "fresh_fit_partial.json"
    fit_rows: list[dict[str, Any]] = json.loads(fit_part.read_text(encoding="utf-8")) if fit_part.is_file() else []
    done_f = {r["root_id"] for r in fit_rows}
    for idx, (rid, seed) in enumerate(fit_roots):
        if rid in done_f:
            continue
        row = _eval_root(
            rid, seed, args.epochs, args.local_rank, locked_actuator_name=None,
            run_all_actuators_search=True, run_discrete_cover_audit=False, guard=guard,
        )
        fit_rows.append(row)
        fit_part.write_text(json.dumps(fit_rows, indent=2) + "\n", encoding="utf-8")
        loc_g = row["actuator_search_summary"]["local"]["query_mandatory_gain_pp"]
        glo_g = row["actuator_search_summary"]["global"]["query_mandatory_gain_pp"]
        print(
            f"[FIT {idx+1:02d}/{args.n_fit:02d}] {rid[-12:]} | cln5={row['clean5_baseline_acc']:.3f} dst={row['disturbed_baseline_acc']:.3f} | "
            f"loc64_srch={loc_g:+.1f}pp glo64_srch={glo_g:+.1f}pp | hyb={row['policies']['hybrid']['query_acc']:.3f} "
            f"coda={row['policies']['coda_readout']['query_acc']:.3f} chist={row['policies']['coda_history']['query_acc']:.3f}",
            flush=True,
        )
        guard.check(f"fit_root_{idx:02d}", check_gpu=False)

    # Lock actuator, strongest Coda observer, and enforce >= +15 pp outer-FIT expressivity gate BEFORE DEV!
    fit_act_means = {
        aname: {
            "mean_fit_gain_pp": round(float(np.mean([r["actuator_search_summary"][aname]["fit_mandatory_gain_pp"] for r in fit_rows])), 4),
            "mean_query_gain_pp": round(float(np.mean([r["actuator_search_summary"][aname]["query_mandatory_gain_pp"] for r in fit_rows])), 4),
        }
        for aname in ("local", "global", "random_local", "random_global")
    }
    locked_actuator = max(("local", "global"), key=lambda a: fit_act_means[a]["mean_query_gain_pp"])
    best_fit_attainable_gain = fit_act_means[locked_actuator]["mean_query_gain_pp"]
    expressivity_gate_passed = bool(best_fit_attainable_gain >= 15.0)

    coda_fit_means = {
        c: round(float(np.mean([r["policies"][c]["query_acc"] for r in fit_rows])), 6)
        for c in ("coda_readout", "coda_history")
    }
    locked_strongest_coda = max(("coda_readout", "coda_history"), key=lambda c: coda_fit_means[c])
    fit_lock = {
        "schema": "DQC-LOOP-02/fresh-fit-lock/v1",
        "registration_sha256": reg_sha,
        "root_ledger_sha256": ledger_sha,
        "n_fit_roots": len(fit_rows),
        "fit_admissible_clean5_60pct": sum(1 for r in fit_rows if r["admissible_clean5_60pct"]),
        "fit_actuator_searched_gains_pp": fit_act_means,
        "locked_actuator": locked_actuator,
        "locked_actuator_fit_query_gain_pp": best_fit_attainable_gain,
        "outer_fit_15pp_expressivity_gate_passed": expressivity_gate_passed,
        "fit_coda_policy_means": coda_fit_means,
        "locked_strongest_coda": locked_strongest_coda,
        "locked_primary_contrast": f"hybrid vs {locked_strongest_coda}",
    }
    (args.out_dir / "fresh_fit_lock.json").write_text(json.dumps(fit_lock, indent=2) + "\n", encoding="utf-8")
    print("LOCKED ON 12 OUTER FIT ROOTS:", json.dumps(fit_lock, indent=2), flush=True)

    # --- STAGE 2: 12 FRESH INDEPENDENT DEV ROOTS (ONLY IF FIT EXPRESSIVITY GATE PASSED!) ---
    dev_rows: list[dict[str, Any]] = []
    if expressivity_gate_passed:
        dev_part = args.out_dir / "fresh_dev_partial.json"
        dev_rows = json.loads(dev_part.read_text(encoding="utf-8")) if dev_part.is_file() else []
        done_d = {r["root_id"] for r in dev_rows}
        for idx, (rid, seed) in enumerate(dev_roots):
            if rid in done_d:
                continue
            row = _eval_root(
                rid, seed, args.epochs, args.local_rank, locked_actuator_name=locked_actuator,
                run_all_actuators_search=(idx < 6), run_discrete_cover_audit=(idx < 6), guard=guard,
            )
            dev_rows.append(row)
            dev_part.write_text(json.dumps(dev_rows, indent=2) + "\n", encoding="utf-8")
            ag = row["actuator_search_summary"][locked_actuator]["query_mandatory_gain_pp"]
            print(
                f"[DEV {idx+1:02d}/{args.n_dev:02d}] {rid[-12:]} | cln5={row['clean5_baseline_acc']:.3f} dst={row['disturbed_baseline_acc']:.3f} | "
                f"{locked_actuator}64_srch={ag:+.1f}pp | hyb={row['policies']['hybrid']['query_acc']:.3f} "
                f"coda={row['policies'][locked_strongest_coda]['query_acc']:.3f} as={row['policies']['action_sufficient_d8']['query_acc']:.3f} "
                f"full={row['policies']['full_carry_learned']['query_acc']:.3f}",
                flush=True,
            )
            guard.check(f"dev_root_{idx:02d}", check_gpu=False)

    # Aggregate DEV results & run pinned EvalMath strict preflight
    dev_summary: dict[str, Any] = {}
    evalmath_res: dict[str, Any] = {}
    if dev_rows:
        # Actuator searched summary on DEV
        act_dev_agg: dict[str, Any] = {}
        for aname in ("local", "global", "random_local", "random_global"):
            sub = [r["actuator_search_summary"][aname] for r in dev_rows if aname in r["actuator_search_summary"]]
            if sub:
                act_dev_agg[aname] = {
                    "n_roots": len(sub),
                    "rank_coefficients": sub[0]["rank_coefficients"],
                    "mean_query_mandatory_acc": round(float(np.mean([x["query_mandatory_acc"] for x in sub])), 6),
                    "mean_query_mandatory_gain_pp": round(float(np.mean([x["query_mandatory_gain_pp"] for x in sub])), 4),
                    "mean_query_optional_noop_acc": round(float(np.mean([x["query_optional_noop_acc"] for x in sub])), 6),
                    "mean_query_corruptions": round(float(np.mean([x["query_corruptions"] for x in sub])), 3),
                }

        # Policy arms summary on DEV (ITT across all 12 roots!)
        arm_names = list(dev_rows[0]["policies"].keys())
        arms_agg: dict[str, Any] = {}
        for aname in arm_names:
            accs = [r["policies"][aname]["query_acc"] for r in dev_rows]
            gains = [r["policies"][aname]["query_gain_vs_noop_pp"] for r in dev_rows]
            trajs = [r["policies"][aname]["trajectory_T8_T10_acc"] for r in dev_rows]
            corrs = [r["policies"][aname]["clean5_gross_corr_pp"] for r in dev_rows]
            arms_agg[aname] = {
                "sensor_dim_d": dev_rows[0]["policies"][aname]["sensor_dim_d"],
                "stored_history_buffers": dev_rows[0]["policies"][aname]["stored_history_buffers"],
                "read_ports": dev_rows[0]["policies"][aname]["read_ports"],
                "write_coefficients": dev_rows[0]["policies"][aname]["write_coefficients"],
                "mean_query_acc": round(float(np.mean(accs)), 6),
                "std_query_acc": round(float(np.std(accs, ddof=1)), 6),
                "mean_gain_vs_noop_pp": round(float(np.mean(gains)), 4),
                "mean_trajectory_T8_T10_acc": round(float(np.mean(trajs)), 6),
                "mean_clean5_gross_corr_pp": round(float(np.mean(corrs)), 4),
                "max_clean5_gross_corr_pp": round(float(np.max(corrs)), 4),
            }

        # 5-comparison Holm family + diagnostic contrasts
        c_prim = _paired_contrast(dev_rows, "hybrid", locked_strongest_coda, seed=20261201)
        c_pca = _paired_contrast(dev_rows, "hybrid", "pca_carry", seed=20261202)
        c_bpd = _paired_contrast(dev_rows, "hybrid", "bpd_carry", seed=20261203)
        c_rnd = _paired_contrast(dev_rows, "hybrid", "random_carry", seed=20261204)
        c_shf = _paired_contrast(dev_rows, "hybrid", "shuffled_observation", seed=20261205)
        fam = [c_prim, c_pca, c_bpd, c_rnd, c_shf]
        for obj, hp in zip(fam, _holm([c["exact_sign_test_p_two_sided"] for c in fam])):
            obj["holm_adjusted_p"] = hp

        c_as_or = _paired_contrast(dev_rows, "action_sufficient_d8", "obs_regression_d8", seed=20261206)
        c_hyb_noop = _paired_contrast(dev_rows, "hybrid", "no_op_disturbed", seed=20261207)
        c_full_noop = _paired_contrast(dev_rows, "full_carry_learned", "no_op_disturbed", seed=20261208)

        evalmath_res = run_evalmath_dqc02(dev_rows, locked_strongest_coda, args.out_dir)

        # Aggregate discrete local64 cover audit across audited dev roots
        cov_rows = [r["discrete_local64_cover_audit"] for r in dev_rows if r["discrete_local64_cover_audit"] is not None]
        cov_agg = {
            "n_roots": len(cov_rows),
            "mean_local64_U": round(float(np.mean([x["local64_U"] for x in cov_rows])), 6),
            "mean_local64_gain_pp": round(float(np.mean([x["local64_gain_pp"] for x in cov_rows])), 4),
            "mean_n_cover_exact": round(float(np.mean([x["n_cover_exact"] for x in cov_rows])), 3),
            "mean_b_min_exact_bits": round(float(np.mean([x["b_min_exact_bits"] for x in cov_rows])), 3),
            "mean_n_cover_delta5": round(float(np.mean([x["n_cover_delta5"] for x in cov_rows])), 3),
        } if cov_rows else None

        dev_summary = {
            "n_dev_roots": len(dev_rows),
            "dev_admissible_clean5_60pct": sum(1 for r in dev_rows if r["admissible_clean5_60pct"]),
            "dev_mean_clean5_acc": round(float(np.mean([r["clean5_baseline_acc"] for r in dev_rows])), 6),
            "dev_mean_disturbed_acc": round(float(np.mean([r["disturbed_baseline_acc"] for r in dev_rows])), 6),
            "dev_mean_trajectory_T8_T10_acc": round(float(np.mean([r["disturbed_trajectory_T8_T10_acc"] for r in dev_rows])), 6),
            "actuator_searched_summary": act_dev_agg,
            "summary_by_arm": arms_agg,
            "primary_contrast": {
                **c_prim,
                "locked_strongest_coda": locked_strongest_coda,
                "hybrid_clean5_gross_corr_pp": arms_agg["hybrid"]["mean_clean5_gross_corr_pp"],
                "passes_10pp_gain": bool(c_prim["mean_effect_pp"] >= 10.0),
                "passes_5pp_corruption": bool(arms_agg["hybrid"]["mean_clean5_gross_corr_pp"] <= 5.0),
            },
            "planned_family_secondary": {
                "hybrid_vs_pca_carry": c_pca,
                "hybrid_vs_bpd_carry": c_bpd,
                "hybrid_vs_random_carry": c_rnd,
                "hybrid_vs_shuffled_observation": c_shf,
            },
            "diagnostic_contrasts": {
                "action_sufficient_vs_obs_regression": c_as_or,
                "hybrid_vs_no_op_disturbed": c_hyb_noop,
                "full_carry_learned_vs_no_op": c_full_noop,
            },
            "discrete_local64_cover_summary": cov_agg,
        }

    receipt = {
        "schema": "DQC-LOOP-02/fresh-prospective-cohort/v1",
        "evidence_tier": "fresh_developmental_pilot",
        "namespace": FRESH_NAMESPACE,
        "registration_sha256": reg_sha,
        "root_ledger_sha256": ledger_sha,
        "confirmation_authorized": False,
        "heldout_sealed": False,
        "sealed_cohorts_touched": False,
        "fit_lock": fit_lock,
        "dev_summary_itt": dev_summary,
        "evalmath_preflight": evalmath_res,
        "telemetry": guard.summary(),
        "dev_roots": dev_rows,
        "fit_roots_summary": [
            {
                "root_id": r["root_id"],
                "clean5": r["clean5_baseline_acc"],
                "dist": r["disturbed_baseline_acc"],
                "local64_srch_gain_pp": r["actuator_search_summary"]["local"]["query_mandatory_gain_pp"],
                "global64_srch_gain_pp": r["actuator_search_summary"]["global"]["query_mandatory_gain_pp"],
                "hybrid_acc": r["policies"]["hybrid"]["query_acc"],
                "coda_readout_acc": r["policies"]["coda_readout"]["query_acc"],
                "coda_history_acc": r["policies"]["coda_history"]["query_acc"],
            }
            for r in fit_rows
        ],
    }
    out_p = args.out_dir / "dqc02_fresh_cohort_receipt.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "out": str(out_p),
        "expressivity_gate_passed": expressivity_gate_passed,
        "primary_contrast": dev_summary.get("primary_contrast"),
        "evalmath_exit": evalmath_res.get("exit_code"),
        "evalmath_verdict": evalmath_res["report"]["verdict"] if evalmath_res.get("report") else None,
        "telemetry": guard.summary(),
    }, indent=2))


if __name__ == "__main__":
    main()
