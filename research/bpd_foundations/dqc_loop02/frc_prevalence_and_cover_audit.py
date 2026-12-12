"""DQC-LOOP-02 Section 6: Prevalence-Aware FRC Reanalysis, Stale vs Coef-Only vs Full Refit,
Weight-Update Safe-Action-Cover Complexity N_cover(k), and Localized TinyLoRA Geometry Preservation.

Runs strictly on the six exposed saved DQC-LOOP-01 DEV checkpoints (`weights_only=True`, CPU-first,
2 host threads). Labeled strictly `evidence_tier: "retrospective_exposed_only"`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.bpd_foundations.dqc_loop01.dqc_atlas_and_confinement import (
    build_dqc_root_splits,
    fit_observation_interfaces,
    generate_benign_disturbance,
    project_observation,
)
from research.bpd_foundations.dqc_loop01.dqc_weight_geometry_and_frc import (
    _functional_rollout_winj,
    _load_model_from_sd,
)
from research.bpd_foundations.dqc_loop01.gym import fit_closure
from research.bpd_foundations.dqc_loop01.native_adapters import (
    DQCResourceGuard,
    RecurrentCircuitNetAdapter,
    configure_cpu_first_determinism,
)
from research.bpd_foundations.theta02_functional.gyms import exact_verifier
from .action_cover_math import exact_finite_audit, solve_action_cover
from .audit_discrete import PARENT, checked_sha, menus, quantize, score
from .continuous import metrics as prev_metrics

CAL_BUDGETS = (32, 64, 128)
INTERFACES = ("coda_readout", "coda_history", "pca_carry", "bpd_carry", "hybrid")


def _ece_5bin(prob: torch.Tensor, truth: torch.Tensor) -> float:
    """5-bin expected calibration error (reliability diagnostic)."""
    p = prob.detach().double().flatten()
    y = truth.detach().double().flatten()
    edges = torch.linspace(0.0, 1.0, 6, dtype=torch.float64)
    ece = 0.0
    n = max(len(p), 1)
    for i in range(5):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == 4 else p < hi)
        if m.any():
            ece += (float(m.sum().item()) / n) * abs(float(p[m].mean().item()) - float(y[m].mean().item()))
    return round(float(ece), 6)


def _obs_dict(h: torch.Tensor, lg_cur: torch.Tensor, lg_prev: torch.Tensor, bases: dict[str, Any]) -> dict[str, torch.Tensor]:
    z = {
        iface: project_observation(iface, 8, h, lg_cur, lg_prev, bases).double()
        for iface in ("coda_readout", "coda_history", "pca_carry", "bpd_carry")
    }
    z["hybrid"] = torch.cat([z["pca_carry"][:, :4], z["bpd_carry"][:, :4]], dim=1)
    return z


def _fit_probes(
    z_fit: dict[str, torch.Tensor],
    ce_fit: torch.Tensor,
    fail_fit: torch.Tensor,
    ridge: float = 1e-1,
) -> dict[str, dict[str, Any]]:
    fit_prev = float(fail_fit.double().mean().item())
    out = {}
    for iface, z in z_fit.items():
        out[iface] = {
            "W_ce": fit_closure(z, ce_fit.double().unsqueeze(-1), ridge=ridge),
            "W_fail": fit_closure(z, fail_fit.double().unsqueeze(-1), ridge=ridge),
            "fit_prevalence": fit_prev,
        }
    return out


def _eval_probes(
    z_q: dict[str, torch.Tensor],
    probes: dict[str, dict[str, Any]],
    ce_q: torch.Tensor,
    fail_q: torch.Tensor,
) -> dict[str, Any]:
    res = {}
    for iface, z in z_q.items():
        pr = probes[iface]
        z_aug = torch.cat([z, torch.ones_like(z[:, :1])], dim=1)
        ce_hat = (z_aug @ pr["W_ce"]).squeeze(-1)
        p_hat = (z_aug @ pr["W_fail"]).squeeze(-1).clamp(0.0, 1.0)
        m = prev_metrics(p_hat, fail_q.bool(), pr["fit_prevalence"])
        bss = (
            1.0 - (m["brier"] / m["fit_prevalence_brier"])
            if m["fit_prevalence_brier"] > 1e-12
            else 0.0
        )
        res[iface] = {
            **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in m.items()},
            "brier_skill_vs_fit_prev": round(float(bss), 6),
            "reliability_ece_5bin": _ece_5bin(p_hat, fail_q),
            "ce_mae": round(float((ce_hat - ce_q.double()).abs().mean().item()), 6),
        }
    return res


def _audit_cover_at_round(
    ad: RecurrentCircuitNetAdapter,
    hq: torch.Tensor,
    xq_emb: torch.Tensor,
    yq: torch.Tensor,
    bq: torch.Tensor,
    zf_k0: dict[str, torch.Tensor],
    zq_k0: dict[str, torch.Tensor],
    action_lib_k0: torch.Tensor,
    seed: int,
    guard: DQCResourceGuard,
    tag: str,
) -> dict[str, Any]:
    """Measure exact safe-action-cover complexity N_cover(k), b_min(k), and b=2 fiber regret on original16 & local64."""
    ms = menus(action_lib_k0, seed)
    out = {}
    for mname in ("original16", "local64"):
        qb, _, fa = score(ad, hq, xq_emb, yq, ms[mname], guard, f"{tag}_{mname}")
        att = qb.any(dim=1)
        cov0 = solve_action_cover(qb.int().numpy(), delta_rel=0.0)
        cov5 = solve_action_cover(qb.int().numpy(), delta_rel=0.05)
        # Quantized b=2 fiber ambiguity for hybrid & coda_readout
        fib = {}
        for iface in ("hybrid", "coda_readout"):
            sym = quantize(zf_k0[iface], zq_k0[iface], 2)
            au = exact_finite_audit(qb.int().numpy(), [tuple(row) for row in sym.tolist()])
            fib[iface] = {
                "U": round(au["U"], 6),
                "U_phi_b2": round(au["U_phi"], 6),
                "obs_regret_b2_pp": round(100.0 * (au["U"] - au["U_phi"]), 4),
                "groups_b2": au["groups"],
            }
        out[mname] = {
            "baseline_acc": round(float(bq.double().mean().item()), 6),
            "exact_attainable_U": round(float(att.double().mean().item()), 6),
            "gain_vs_noop_pp": round(100.0 * float((att.double() - bq.double()).mean().item()), 4),
            "n_cover_exact": cov0["n_cover"],
            "b_min_exact_bits": cov0["b_min_bits"],
            "certified_exact": cov0["certified_exact"],
            "n_cover_delta5pct": cov5["n_cover"],
            "b_min_delta5pct_bits": cov5["b_min_bits"],
            "max_dose_error": max(fa),
            "fibers_b2": fib,
        }
    return out


def audit_single_root(cp: Path, expected: dict[str, Any], guard: DQCResourceGuard) -> dict[str, Any]:
    data = torch.load(cp, map_location="cpu", weights_only=True)
    rid, seed = data["root_id"], int(data["seed"])
    if rid != expected["root_id"] or seed != expected["seed"]:
        raise RuntimeError(f"Custody mismatch on {cp.name}")
    splits = data["splits"]
    ref = build_dqc_root_splits(rid, seed)
    for k in ("x_ifit", "y_ifit", "x_query", "y_query", "x_query_clean5", "y_query_clean5"):
        if not torch.equal(splits[k], ref[k]):
            raise RuntimeError(f"Split mismatch: {k}")

    dev = torch.device("cpu")
    model_k0 = _load_model_from_sd(data["state_dict"], dev)
    bases_k0 = {k: v.to(dev) for k, v in data["bases"].items()}
    dist_basis = data["dist_basis"].to(dev)
    x_if, y_if = splits["x_ifit"], splits["y_ifit"]
    x_qu, y_qu = splits["x_query"], splits["y_query"]
    x_qu5, y_qu5 = splits["x_query_clean5"], splits["y_query_clean5"]
    frc_batches = splits["frc_batches"]

    w0_flat = torch.cat([p.detach().float().reshape(-1) for p in model_k0.parameters()])
    w0_norm = float(w0_flat.norm().item())

    def _roll_prep(ad_cur: RecurrentCircuitNetAdapter, x_in: torch.Tensor, y_in: torch.Tensor, s_seed: int, bases_use: dict[str, Any]):
        with torch.no_grad():
            h0, xe = ad_cur.prelude(x_in)
            st, lg = ad_cur.rollout_from(h0, xe, 2)
            hd, _, _ = generate_benign_disturbance(
                st[2], ad_cur, xe, y_in, subspace_seed=seed, sample_seed=s_seed,
                disturbance_rel_norm=0.04, basis_override=dist_basis,
            )
            _, ld = ad_cur.rollout_from(hd, xe, 6)
            ok = exact_verifier(ld[-1], y_in, "all_cells").reshape(-1)
            ce = F.cross_entropy(ld[-1].reshape(-1, 4), y_in.reshape(-1), reduction="none").reshape(len(y_in), -1).mean(-1)
            z = _obs_dict(hd, ld[0], lg[1], bases_use)
            return hd, xe, st[1], st[2], ok, ce, z

    ad0 = RecurrentCircuitNetAdapter(model_k0)
    hf0, xef0, h1f0, h2f0, bf0, cef0, zf0_k0 = _roll_prep(ad0, x_if, y_if, seed + 1001, bases_k0)
    hq0, xeq0, _, _, bq0, ceq0, zq0_k0 = _roll_prep(ad0, x_qu, y_qu, seed + 2002, bases_k0)
    if abs(float(bq0.double().mean().item()) - expected["confinement"]["disturbed_baseline_exact_acc"]) > 1e-6:
        raise RuntimeError("k=0 disturbed baseline parity failure")

    probes_k0 = _fit_probes(zf0_k0, cef0, (~bf0).float())

    # 1. Ordinary full-model supervised update chain k = 0, 1, 2, 3, 4
    model_k = copy.deepcopy(model_k0)
    rounds_out = []
    for k in range(len(frc_batches) + 1):
        if k > 0:
            xf, yf = frc_batches[k - 1]
            model_k.train()
            for p in model_k.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model_k.parameters(), lr=2.0e-3, weight_decay=1e-4)
            for _ in range(12):
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model_k(xf, steps=8).reshape(-1, 4), yf.reshape(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_k.parameters(), 1.0)
                opt.step()
            model_k.eval()
            for p in model_k.parameters():
                p.requires_grad_(False)

        wk_flat = torch.cat([p.detach().float().reshape(-1) for p in model_k.parameters()])
        drift = float((wk_flat - w0_flat).norm().item()) / w0_norm
        ad_k = RecurrentCircuitNetAdapter(model_k)

        with torch.no_grad():
            clean5_acc = float(exact_verifier(model_k(x_qu5, steps=8), y_qu5, "all_cells").double().mean().item())

        hfk, xefk, h1fk, h2fk, bfk, cefk, zfk_k0 = _roll_prep(ad_k, x_if, y_if, seed + 1001, bases_k0)
        hqk, xeqk, _, _, bqk, ceqk, zqk_k0 = _roll_prep(ad_k, x_qu, y_qu, seed + 2002, bases_k0)
        fail_qk = (~bqk).float()

        # (a) Stale k=0 observer (frozen V_0 and frozen W_0)
        stale_eval = _eval_probes(zqk_k0, probes_k0, ceqk, fail_qk)

        # (b) Coefficient-only recalibration (frozen V_0, refitted W_k on calibration sample budget n_cal)
        # (c) Full observer refit (recomputed V_k and W_k on calibration sample budget n_cal)
        coef_only_by_n = {}
        full_refit_by_n = {}
        for n_cal in CAL_BUDGETS:
            t_c0 = time.monotonic()
            z_sub = {iface: z[:n_cal] for iface, z in zfk_k0.items()}
            p_coef = _fit_probes(z_sub, cefk[:n_cal], (~bfk[:n_cal]).float())
            c_ms = round(1000.0 * (time.monotonic() - t_c0), 2)
            coef_only_by_n[str(n_cal)] = {
                "wall_ms": c_ms,
                "metrics": _eval_probes(zqk_k0, p_coef, ceqk, fail_qk),
            }

            t_f0 = time.monotonic()
            b_ref = fit_observation_interfaces(
                ad_k, x_if[:n_cal], y_if[:n_cal], h2fk[:n_cal], hfk[:n_cal], h1fk[:n_cal], xefk[:n_cal], seed=seed + k * 100
            )
            _, _, _, _, bfr, cefr, zfr = _roll_prep(ad_k, x_if[:n_cal], y_if[:n_cal], seed + 1001, b_ref)
            p_full = _fit_probes(zfr, cefr, (~bfr).float())
            f_ms = round(1000.0 * (time.monotonic() - t_f0), 2)
            _, _, _, _, _, _, zqr = _roll_prep(ad_k, x_qu, y_qu, seed + 2002, b_ref)
            full_refit_by_n[str(n_cal)] = {
                "wall_ms": f_ms,
                "metrics": _eval_probes(zqr, p_full, ceqk, fail_qk),
            }

        # (d) Safe-action-cover complexity N_cover(k) & b_min(k) at k in {0, 1, 2, 4}
        cover_audit = None
        if k in (0, 1, 2, 4):
            cover_audit = _audit_cover_at_round(
                ad_k, hqk, xeqk, y_qu, bqk, zfk_k0, zqk_k0, bases_k0["action_library"], seed, guard, f"{rid[:8]}_k{k}"
            )

        rounds_out.append({
            "k": k,
            "cum_weight_drift_rel_frob": round(drift, 6),
            "clean5_exact_acc": round(clean5_acc, 6),
            "disturbed_exact_acc": round(float(bqk.double().mean().item()), 6),
            "failure_prevalence": round(float(fail_qk.double().mean().item()), 6),
            "stale_k0": stale_eval,
            "coef_only_recal": coef_only_by_n,
            "full_observer_refit": full_refit_by_n,
            "action_cover_audit": cover_audit,
        })
        guard.check(f"frc_{rid[:8]}_k{k}", check_gpu=False)

    # 2. Localized TinyLoRA supervised update on frc_batches[0] (frozen Prelude, Coda, and non-inj core weights!)
    xf0, yf0 = frc_batches[0]
    w0_inj = model_k0.core.inj_proj.weight.detach().clone()
    gen_l = torch.Generator().manual_seed(seed + 7711)
    A_l = (torch.randn(4, 48, generator=gen_l) * 0.02).requires_grad_(True)
    B_l = torch.zeros(48, 4, requires_grad=True)
    opt_l = torch.optim.AdamW([A_l, B_l], lr=1.5e-2, weight_decay=1e-4)
    with torch.no_grad():
        h0_f0, xe_f0 = ad0.prelude(xf0)
    for _ in range(12):
        opt_l.zero_grad()
        lg_l = _functional_rollout_winj(model_k0, h0_f0, xe_f0, w0_inj + B_l @ A_l, 8)
        loss_l = F.cross_entropy(lg_l.reshape(-1, 4), yf0.reshape(-1))
        loss_l.backward()
        opt_l.step()

    model_lora = copy.deepcopy(model_k0)
    sd_l = model_lora.state_dict()
    sd_l["core.inj_proj.weight"] = (w0_inj + (B_l @ A_l).detach()).to(w0_inj.dtype)
    model_lora.load_state_dict(sd_l)
    model_lora.eval()
    for p in model_lora.parameters():
        p.requires_grad_(False)
    wl_flat = torch.cat([p.detach().float().reshape(-1) for p in model_lora.parameters()])
    lora_drift_whole = float((wl_flat - w0_flat).norm().item()) / w0_norm
    lora_drift_layer = float((B_l @ A_l).detach().norm().item()) / float(w0_inj.norm().item())

    ad_l = RecurrentCircuitNetAdapter(model_lora)
    with torch.no_grad():
        lora_clean5 = float(exact_verifier(model_lora(x_qu5, steps=8), y_qu5, "all_cells").double().mean().item())
    hfl, xefl, _, _, bfl, cefl, zfl_k0 = _roll_prep(ad_l, x_if, y_if, seed + 1001, bases_k0)
    hql, xeql, _, _, bql, ceql, zql_k0 = _roll_prep(ad_l, x_qu, y_qu, seed + 2002, bases_k0)
    lora_stale = _eval_probes(zql_k0, probes_k0, ceql, (~bql).float())
    lora_cover = _audit_cover_at_round(
        ad_l, hql, xeql, y_qu, bql, zfl_k0, zql_k0, bases_k0["action_library"], seed, guard, f"{rid[:8]}_lora_k1"
    )

    return {
        "root_id": rid,
        "seed": seed,
        "checkpoint_sha256": checked_sha(cp),
        "ordinary_update_rounds": rounds_out,
        "localized_tinylora_k1": {
            "rank": 4,
            "scope": "core.inj_proj.weight (Prelude, Coda & other core tensors frozen)",
            "whole_model_drift_rel_frob": round(lora_drift_whole, 6),
            "layer_drift_rel_frob": round(lora_drift_layer, 6),
            "clean5_exact_acc": round(lora_clean5, 6),
            "disturbed_exact_acc": round(float(bql.double().mean().item()), 6),
            "failure_prevalence": round(float((~bql).double().mean().item()), 6),
            "stale_k0": lora_stale,
            "action_cover_audit": lora_cover,
        },
    }


def _agg_metrics(dicts: list[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    keys = dicts[0].keys()
    for k in keys:
        vals = [d[k] for d in dicts if d[k] is not None]
        if not vals:
            out[k] = None
        elif isinstance(vals[0], (int, float)):
            out[k] = round(float(np.mean(vals)), 6)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    configure_cpu_first_determinism(cpu_threads=2)
    guard = DQCResourceGuard(log_path=args.out.with_suffix(".telemetry.jsonl"))
    guard.check("frc_audit_start", check_gpu=False)

    src = PARENT / "dqc_atlas_and_confinement_receipt.json"
    expected = json.loads(src.read_text(encoding="utf-8"))["dev_roots"][:6]

    roots_res = []
    for i, row in enumerate(expected):
        cp = args.checkpoint_dir / f"dev_root_{i:02d}.pt"
        roots_res.append(audit_single_root(cp, row, guard))

    # Aggregate across 6 exposed roots
    n_k = len(roots_res[0]["ordinary_update_rounds"])
    summary_by_k = []
    for k in range(n_k):
        rk = [r["ordinary_update_rounds"][k] for r in roots_res]
        entry: dict[str, Any] = {
            "k": k,
            "mean_drift": round(float(np.mean([x["cum_weight_drift_rel_frob"] for x in rk])), 6),
            "mean_clean5_acc": round(float(np.mean([x["clean5_exact_acc"] for x in rk])), 6),
            "mean_disturbed_acc": round(float(np.mean([x["disturbed_exact_acc"] for x in rk])), 6),
            "mean_failure_prevalence": round(float(np.mean([x["failure_prevalence"] for x in rk])), 6),
            "stale_k0_mean": {iface: _agg_metrics([x["stale_k0"][iface] for x in rk]) for iface in INTERFACES},
            "coef_only_n64_mean": {
                "wall_ms": round(float(np.mean([x["coef_only_recal"]["64"]["wall_ms"] for x in rk])), 2),
                **{iface: _agg_metrics([x["coef_only_recal"]["64"]["metrics"][iface] for x in rk]) for iface in INTERFACES},
            },
            "full_refit_n64_mean": {
                "wall_ms": round(float(np.mean([x["full_observer_refit"]["64"]["wall_ms"] for x in rk])), 2),
                **{iface: _agg_metrics([x["full_observer_refit"]["64"]["metrics"][iface] for x in rk]) for iface in INTERFACES},
            },
            "coef_only_n128_mean": {
                "wall_ms": round(float(np.mean([x["coef_only_recal"]["128"]["wall_ms"] for x in rk])), 2),
                **{iface: _agg_metrics([x["coef_only_recal"]["128"]["metrics"][iface] for x in rk]) for iface in INTERFACES},
            },
            "full_refit_n128_mean": {
                "wall_ms": round(float(np.mean([x["full_observer_refit"]["128"]["wall_ms"] for x in rk])), 2),
                **{iface: _agg_metrics([x["full_observer_refit"]["128"]["metrics"][iface] for x in rk]) for iface in INTERFACES},
            },
        }
        if rk[0]["action_cover_audit"] is not None:
            entry["action_cover_mean"] = {
                mname: {
                    "mean_U": round(float(np.mean([x["action_cover_audit"][mname]["exact_attainable_U"] for x in rk])), 6),
                    "mean_gain_pp": round(float(np.mean([x["action_cover_audit"][mname]["gain_vs_noop_pp"] for x in rk])), 4),
                    "mean_n_cover_exact": round(float(np.mean([x["action_cover_audit"][mname]["n_cover_exact"] for x in rk])), 3),
                    "mean_b_min_exact": round(float(np.mean([x["action_cover_audit"][mname]["b_min_exact_bits"] for x in rk])), 3),
                    "mean_n_cover_delta5": round(float(np.mean([x["action_cover_audit"][mname]["n_cover_delta5pct"] for x in rk])), 3),
                    "mean_hybrid_obs_regret_b2_pp": round(float(np.mean([x["action_cover_audit"][mname]["fibers_b2"]["hybrid"]["obs_regret_b2_pp"] for x in rk])), 4),
                }
                for mname in ("original16", "local64")
            }
        summary_by_k.append(entry)

    l_list = [r["localized_tinylora_k1"] for r in roots_res]
    lora_summary = {
        "mean_whole_model_drift": round(float(np.mean([x["whole_model_drift_rel_frob"] for x in l_list])), 6),
        "mean_layer_drift": round(float(np.mean([x["layer_drift_rel_frob"] for x in l_list])), 6),
        "mean_clean5_acc": round(float(np.mean([x["clean5_exact_acc"] for x in l_list])), 6),
        "mean_disturbed_acc": round(float(np.mean([x["disturbed_exact_acc"] for x in l_list])), 6),
        "mean_failure_prevalence": round(float(np.mean([x["failure_prevalence"] for x in l_list])), 6),
        "stale_k0_mean": {iface: _agg_metrics([x["stale_k0"][iface] for x in l_list]) for iface in INTERFACES},
        "action_cover_mean": {
            mname: {
                "mean_U": round(float(np.mean([x["action_cover_audit"][mname]["exact_attainable_U"] for x in l_list])), 6),
                "mean_gain_pp": round(float(np.mean([x["action_cover_audit"][mname]["gain_vs_noop_pp"] for x in l_list])), 4),
                "mean_n_cover_exact": round(float(np.mean([x["action_cover_audit"][mname]["n_cover_exact"] for x in l_list])), 3),
                "mean_b_min_exact": round(float(np.mean([x["action_cover_audit"][mname]["b_min_exact_bits"] for x in l_list])), 3),
            }
            for mname in ("original16", "local64")
        },
    }

    receipt = {
        "schema": "DQC-LOOP-02/frc-prevalence-and-cover-audit/v1",
        "evidence_tier": "retrospective_exposed_only",
        "confirmation_authorized": False,
        "heldout_sealed": False,
        "epistemic_note": "Exposed reanalysis on six saved DQC-LOOP-01 DEV roots. Calibration sample budget uses prefixes of inner_fit; paired query puzzles across k; NOT a fresh independent maintenance claim.",
        "parent_receipt_sha256": checked_sha(src),
        "summary_by_k": summary_by_k,
        "localized_tinylora_k1_summary": lora_summary,
        "per_root": roots_res,
        "telemetry": guard.summary(),
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "out": str(args.out),
        "k0_hybrid_bal_acc": summary_by_k[0]["stale_k0_mean"]["hybrid"]["balanced_accuracy"],
        "k4_stale_hybrid_bal_acc": summary_by_k[4]["stale_k0_mean"]["hybrid"]["balanced_accuracy"],
        "k4_full64_hybrid_bal_acc": summary_by_k[4]["full_refit_n64_mean"]["hybrid"]["balanced_accuracy"],
        "lora_k1_clean5": lora_summary["mean_clean5_acc"],
        "telemetry": guard.summary(),
    }, indent=2))


if __name__ == "__main__":
    main()
