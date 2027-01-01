"""Intervention headroom diagnostic across sites, Frobenius doses, steps, and oracle capacity.

Strictly diagnostic (post-hoc on cached converged THETA-03 roots; NOT a confirmatory test,
NOT a BPD-vs-PCA attribution tournament). Separates:
  - Dose bottleneck (`rel_dose` in {0.01, 0.03, 0.05, 0.10, 0.20, 0.40, unbounded})
  - Optimizer/step bottleneck (`10` steps vs `50` steps; projected ball vs THETA-03 ray rescale)
  - Site bottleneck (`inj_proj`, `attn_projs`, `mlp_all`, `all_core`, `all_model`)
  - Generalization vs capacity bottleneck (`support_transfer` vs `ORACLE_CAPACITY_UPPER_BOUND_NOT_TRANSFER`)
  - Non-parametric depth reference (unmodified model at `r=8` vs `r=4`)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.bpd_foundations.theta02_functional.gyms import exact_verifier, paired_recovery_corruption
from research.bpd_foundations.theta02_functional.models import forward_with_override
from research.bpd_foundations.theta03_circuit_local.gpu_tournament import reconstruct_model_from_payload
from research.bpd_foundations.theta03_circuit_local.resource_supervisor import (
    DEFAULT_VRAMORAMA,
    ResourceSupervisor,
    atomic_write_json,
    configure_gpu_consumer_determinism,
    enforce_vram_budget,
    verify_and_load_torch,
    verify_vramorama_lease,
)

DOSES: tuple[float | None, ...] = (0.01, 0.03, 0.05, 0.10, 0.20, 0.40, None)
SITE_ORDER: tuple[str, ...] = ("inj_proj", "attn_projs", "mlp_all", "all_core", "all_model")


def _ce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def _site_keys(model: torch.nn.Module) -> dict[str, list[str]]:
    comp = model.component_keys()
    return {
        "inj_proj": ["core.inj_proj.weight"],
        "attn_projs": ["core.qkv_proj.weight", "core.o_proj.weight"],
        "mlp_all": ["core.mlp_up.weight", "core.mlp_gate.weight", "core.mlp_down.weight"],
        "all_core": list(comp["core"]),
        "all_model": list(comp["all"]),
    }


def _project_ball(dws: dict[str, torch.Tensor], max_abs_norm: float | None) -> float:
    with torch.no_grad():
        sq = sum(float(v.detach().float().pow(2).sum().item()) for v in dws.values())
        norm = math.sqrt(max(sq, 0.0))
        if max_abs_norm is not None and norm > max_abs_norm and norm > 1e-12:
            scale = max_abs_norm / norm
            for v in dws.values():
                v.mul_(scale)
            return max_abs_norm
        return norm


def _fit_and_eval(
    model: torch.nn.Module,
    keys: list[str],
    x_fit_rep: torch.Tensor,
    y_fit_rep: torch.Tensor,
    x_fit_cln: torch.Tensor,
    y_fit_cln: torch.Tensor,
    x_qr: torch.Tensor,
    y_qr: torch.Tensor,
    x_qc: torch.Tensor,
    y_qc: torch.Tensor,
    base_qr_ok: torch.Tensor,
    base_qc_ok: torch.Tensor,
    base_fit_rep_ok: torch.Tensor,
    base_fit_cln_ok: torch.Tensor,
    rel_dose: float | None,
    n_steps: int,
    lr: float,
    clean_weight: float = 1.0,
    steps_loop: int = 4,
    mode: str = "ball_proj",
) -> dict[str, Any]:
    w0 = {k: model.state_dict()[k].detach().float().clone() for k in keys}
    g_norm = math.sqrt(sum(float(v.pow(2).sum().item()) for v in w0.values()))
    max_abs = None if rel_dose is None else rel_dose * g_norm

    dws = {k: torch.zeros_like(w0[k], requires_grad=True) for k in keys}
    opt = torch.optim.AdamW(list(dws.values()), lr=lr, weight_decay=0.0)

    for _ in range(n_steps):
        opt.zero_grad(set_to_none=True)
        ov = {k: w0[k] + dws[k] for k in keys}
        loss = _ce(forward_with_override(model, ov, x_fit_rep, steps=steps_loop), y_fit_rep) + clean_weight * _ce(
            forward_with_override(model, ov, x_fit_cln, steps=steps_loop), y_fit_cln
        )
        loss.backward()
        opt.step()
        if mode == "ball_proj":
            _project_ball(dws, max_abs)

    with torch.no_grad():
        if mode == "ray_rescale" and max_abs is not None:
            raw_norm = math.sqrt(sum(float(dws[k].detach().pow(2).sum().item()) for k in keys))
            if raw_norm > 1e-12:
                sc = max_abs / raw_norm
                ov_final = {k: w0[k] + dws[k].detach() * sc for k in keys}
            else:
                ov_final = {k: w0[k].clone() for k in keys}
        else:
            ov_final = {k: w0[k] + dws[k].detach() for k in keys}

        actual_abs = math.sqrt(sum(float((ov_final[k] - w0[k]).pow(2).sum().item()) for k in keys))
        actual_rel = actual_abs / max(g_norm, 1e-12)

        fit_rep_lg = forward_with_override(model, ov_final, x_fit_rep, steps=steps_loop)
        fit_cln_lg = forward_with_override(model, ov_final, x_fit_cln, steps=steps_loop)
        qr_lg = forward_with_override(model, ov_final, x_qr, steps=steps_loop)
        qc_lg = forward_with_override(model, ov_final, x_qc, steps=steps_loop)

        fit_rep_p = paired_recovery_corruption(base_fit_rep_ok, exact_verifier(fit_rep_lg, y_fit_rep, "all_cells"))
        fit_cln_p = paired_recovery_corruption(base_fit_cln_ok, exact_verifier(fit_cln_lg, y_fit_cln, "all_cells"))
        qr_p = paired_recovery_corruption(base_qr_ok, exact_verifier(qr_lg, y_qr, "all_cells"))
        qc_p = paired_recovery_corruption(base_qc_ok, exact_verifier(qc_lg, y_qc, "all_cells"))

        qr_ce = float(_ce(qr_lg, y_qr).item())
        qc_ce = float(_ce(qc_lg, y_qc).item())

    return {
        "group_w0_norm": round(g_norm, 6),
        "actual_abs_dose": round(actual_abs, 6),
        "actual_rel_dose": round(actual_rel, 6),
        "fit_repair_delta_pp": round(100.0 * fit_rep_p["delta_acc"], 4),
        "fit_clean_gross_corr_pp": round(100.0 * fit_cln_p["corruption_rate"], 4),
        "query_repair_exact": round(qr_p["after_acc"], 6),
        "query_repair_delta_pp": round(100.0 * qr_p["delta_acc"], 4),
        "query_repair_ce": round(qr_ce, 6),
        "query_clean_exact": round(qc_p["after_acc"], 6),
        "query_clean_gross_corr_pp": round(100.0 * qc_p["corruption_rate"], 4),
        "query_clean_delta_pp": round(100.0 * qc_p["delta_acc"], 4),
        "query_clean_ce": round(qc_ce, 6),
        "clean_safe_5pp": bool(100.0 * qc_p["corruption_rate"] <= 5.0),
    }


def _discover_cached_roots(staging_dir: Path) -> list[tuple[str, Path, str]]:
    found: list[tuple[str, Path, str]] = []
    for cohort_dir, cohort_label in ((staging_dir / "frontier_stage", "frontier"), (staging_dir / "dev_stage", "dev")):
        if not cohort_dir.is_dir():
            continue
        for mp in sorted(cohort_dir.glob("*.manifest.json")):
            m = json.loads(mp.read_text(encoding="utf-8"))
            p = Path(m["payload_path"])
            if p.is_file():
                found.append((cohort_label, p, str(m["payload_sha256"])))
    return found


def _summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = sorted({(r["regime"], r["site"], r["dose_label"], r["n_steps"], r["mode"]) for r in rows})
    out: list[dict[str, Any]] = []
    for regime, site, dose_label, n_steps, mode in keys:
        sub = [
            r for r in rows
            if r["regime"] == regime and r["site"] == site and r["dose_label"] == dose_label
            and r["n_steps"] == n_steps and r["mode"] == mode
        ]
        safe = [r for r in sub if r["clean_safe_5pp"]]
        out.append(
            {
                "regime": regime,
                "site": site,
                "dose_label": dose_label,
                "n_steps": n_steps,
                "mode": mode,
                "n_roots": len(sub),
                "n_roots_clean_safe_5pp": len(safe),
                "mean_actual_rel_dose": round(float(np.mean([r["actual_rel_dose"] for r in sub])), 5),
                "mean_fit_repair_delta_pp": round(float(np.mean([r["fit_repair_delta_pp"] for r in sub])), 3),
                "mean_query_repair_delta_pp": round(float(np.mean([r["query_repair_delta_pp"] for r in sub])), 3),
                "median_query_repair_delta_pp": round(float(np.median([r["query_repair_delta_pp"] for r in sub])), 3),
                "mean_query_repair_exact": round(float(np.mean([r["query_repair_exact"] for r in sub])), 5),
                "mean_query_repair_ce": round(float(np.mean([r["query_repair_ce"] for r in sub])), 5),
                "mean_query_clean_gross_corr_pp": round(float(np.mean([r["query_clean_gross_corr_pp"] for r in sub])), 3),
                "mean_query_clean_delta_pp": round(float(np.mean([r["query_clean_delta_pp"] for r in sub])), 3),
                "mean_query_clean_ce": round(float(np.mean([r["query_clean_ce"] for r in sub])), 5),
                "n_roots_gain_ge_10pp_and_safe": sum(
                    1 for r in sub if r["clean_safe_5pp"] and r["query_repair_delta_pp"] >= 10.0
                ),
            }
        )
    return out


def _best_clean_safe(summary: list[dict[str, Any]], regime: str, site: str | None = None) -> dict[str, Any] | None:
    cands = [
        r for r in summary
        if r["regime"] == regime and (site is None or r["site"] == site) and r["mean_query_clean_gross_corr_pp"] <= 5.0
    ]
    if not cands:
        return None
    return max(cands, key=lambda r: r["mean_query_repair_delta_pp"])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--lr-dense", type=float, default=0.015)
    args = p.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    configure_gpu_consumer_determinism(cpu_threads=2)

    supervisor = ResourceSupervisor(
        log_path=args.out_dir / "headroom_telemetry.jsonl",
        soft_temp_c=79.0,
        resume_temp_c=74.0,
        hard_temp_c=84.5,
        max_vram_mib=3379.0,
    )
    supervisor.check_gpu("headroom_start", allow_cooldown=False)

    lease_info = None
    if args.device == "cuda":
        lease_info = verify_vramorama_lease(DEFAULT_VRAMORAMA, min_mib=2048, require_env_lease=True)
        enforce_vram_budget(max_vram_gib=3.2)
    device = torch.device(args.device)

    cached = _discover_cached_roots(args.staging_dir)
    if not cached:
        raise RuntimeError(f"No cached roots found under {args.staging_dir}")

    partial_path = args.out_dir / "headroom_partial.json"
    if partial_path.is_file():
        p_data = json.loads(partial_path.read_text(encoding="utf-8"))
        root_baselines = list(p_data.get("root_baselines", []))
        rows = list(p_data.get("per_root_rows", []))
        site_param_counts = dict(p_data.get("site_param_counts", {}))
    else:
        root_baselines = []
        rows = []
        site_param_counts = {}
    done_ids = {b["root_id"] for b in root_baselines}

    for cohort, pt_path, expected_sha in cached:
        payload = verify_and_load_torch(pt_path, expected_sha)
        rid = str(payload["root_id"])
        if rid in done_ids:
            del payload
            continue
        supervisor.check_gpu(f"headroom_{cohort}_{rid[-4:]}_start", duty_sleep_s=0.5)
        model = reconstruct_model_from_payload(payload, device)
        sites = _site_keys(model)
        if not site_param_counts:
            sd = model.state_dict()
            site_param_counts = {s: int(sum(sd[k].numel() for k in ks)) for s, ks in sites.items()}

        x_ar, y_ar = payload["x_adapt_rep"].to(device), payload["y_adapt_rep"].to(device)
        x_ac, y_ac = payload["x_adapt_cln"].to(device), payload["y_adapt_cln"].to(device)
        x_qr, y_qr = payload["x_query_rep"].to(device), payload["y_query_rep"].to(device)
        x_qc, y_qc = payload["x_query_cln"].to(device), payload["y_query_cln"].to(device)

        with torch.no_grad():
            base_ar_ok = exact_verifier(model(x_ar, steps=4), y_ar, "all_cells")
            base_ac_ok = exact_verifier(model(x_ac, steps=4), y_ac, "all_cells")
            base_qr_lg4 = model(x_qr, steps=4)
            base_qc_lg4 = model(x_qc, steps=4)
            base_qr_ok = exact_verifier(base_qr_lg4, y_qr, "all_cells")
            base_qc_ok = exact_verifier(base_qc_lg4, y_qc, "all_cells")
            # Non-parametric test-time depth reference (r=8, zero weight edits)
            qr_lg8 = model(x_qr, steps=8)
            qc_lg8 = model(x_qc, steps=8)
            qr_p8 = paired_recovery_corruption(base_qr_ok, exact_verifier(qr_lg8, y_qr, "all_cells"))
            qc_p8 = paired_recovery_corruption(base_qc_ok, exact_verifier(qc_lg8, y_qc, "all_cells"))

        bl_row = {
            "root_id": rid,
            "cohort": cohort,
            "shapes": {
                "adapt_rep": int(x_ar.shape[0]),
                "adapt_cln": int(x_ac.shape[0]),
                "query_rep": int(x_qr.shape[0]),
                "query_cln": int(x_qc.shape[0]),
            },
            "base_adapt_rep_exact": round(float(base_ar_ok.float().mean().item()), 6),
            "base_adapt_cln_exact": round(float(base_ac_ok.float().mean().item()), 6),
            "base_query_rep_exact": round(float(base_qr_ok.float().mean().item()), 6),
            "base_query_cln_exact": round(float(base_qc_ok.float().mean().item()), 6),
            "base_query_rep_ce": round(float(_ce(base_qr_lg4, y_qr).item()), 6),
            "base_query_cln_ce": round(float(_ce(base_qc_lg4, y_qc).item()), 6),
            "headroom_to_100_rep_pp": round(100.0 * (1.0 - float(base_qr_ok.float().mean().item())), 3),
            "depth_r8_no_edit_rep_delta_pp": round(100.0 * qr_p8["delta_acc"], 4),
            "depth_r8_no_edit_cln_corr_pp": round(100.0 * qc_p8["corruption_rate"], 4),
            "depth_r8_no_edit_rep_ce": round(float(_ce(qr_lg8, y_qr).item()), 6),
        }

        # 1) Support-transfer sweep: all 5 sites x full dose ladder at 50 steps (ball_proj)
        #    plus THETA-03 exact comparator: inj_proj at 0.01/0.05/0.10 with 10 steps (ray_rescale)
        root_rows: list[dict[str, Any]] = []
        for site in SITE_ORDER:
            keys = sites[site]
            for dose in DOSES:
                d_label = "unbounded" if dose is None else f"{dose:.2f}"
                # Step/projection control on inj_proj (and 10-step comparison on all_core)
                if site in ("inj_proj", "all_core") and dose in (0.01, 0.05, 0.10):
                    r10 = _fit_and_eval(
                        model, keys, x_ar, y_ar, x_ac, y_ac, x_qr, y_qr, x_qc, y_qc,
                        base_qr_ok, base_qc_ok, base_ar_ok, base_ac_ok,
                        rel_dose=dose, n_steps=10, lr=args.lr_dense,
                        mode="ray_rescale" if site == "inj_proj" else "ball_proj",
                    )
                    root_rows.append({
                        "root_id": rid, "cohort": cohort, "regime": "support_transfer",
                        "site": site, "dose_label": d_label, "n_steps": 10,
                        "mode": "ray_rescale" if site == "inj_proj" else "ball_proj", **r10,
                    })

                r50 = _fit_and_eval(
                    model, keys, x_ar, y_ar, x_ac, y_ac, x_qr, y_qr, x_qc, y_qc,
                    base_qr_ok, base_qc_ok, base_ar_ok, base_ac_ok,
                    rel_dose=dose, n_steps=50, lr=args.lr_dense, mode="ball_proj",
                )
                root_rows.append({
                    "root_id": rid, "cohort": cohort, "regime": "support_transfer",
                    "site": site, "dose_label": d_label, "n_steps": 50, "mode": "ball_proj", **r50,
                })
            supervisor.check_gpu(f"headroom_{cohort}_{rid[-4:]}_{site}_sup", duty_sleep_s=0.2)

            # 2) Oracle capacity upper bound (NEVER transfer evidence!) on key doses
            for dose in (0.01, 0.05, 0.10, 0.20, None):
                d_label = "unbounded" if dose is None else f"{dose:.2f}"
                ro = _fit_and_eval(
                    model, keys, x_qr, y_qr, x_qc, y_qc, x_qr, y_qr, x_qc, y_qc,
                    base_qr_ok, base_qc_ok, base_qr_ok, base_qc_ok,
                    rel_dose=dose, n_steps=50, lr=args.lr_dense, mode="ball_proj",
                )
                root_rows.append({
                    "root_id": rid, "cohort": cohort,
                    "regime": "ORACLE_CAPACITY_UPPER_BOUND_NOT_TRANSFER",
                    "site": site, "dose_label": d_label, "n_steps": 50, "mode": "ball_proj", **ro,
                })
            supervisor.check_gpu(f"headroom_{cohort}_{rid[-4:]}_{site}_ora", duty_sleep_s=0.2)

        root_baselines.append(bl_row)
        rows.extend(root_rows)
        done_ids.add(rid)
        atomic_write_json(partial_path, {
            "site_param_counts": site_param_counts,
            "root_baselines": root_baselines,
            "per_root_rows": rows,
        })
        print(f"COMPLETED {len(done_ids)}/{len(cached)} {cohort}:{rid[-4:]} base_rep={bl_row['base_query_rep_exact']:.4f} temp={supervisor.samples[-1].get('temp_c')}", flush=True)
        del payload, model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary_all = _summarize(rows)
    summary_frontier = _summarize([r for r in rows if r["cohort"] == "frontier"])
    summary_dev = _summarize([r for r in rows if r["cohort"] == "dev"])

    best_transfer_by_site = {s: _best_clean_safe(summary_all, "support_transfer", s) for s in SITE_ORDER}
    best_oracle_by_site = {
        s: _best_clean_safe(summary_all, "ORACLE_CAPACITY_UPPER_BOUND_NOT_TRANSFER", s) for s in SITE_ORDER
    }

    # Automated bottleneck classification
    best_t_inj = best_transfer_by_site["inj_proj"]
    best_t_any = _best_clean_safe(summary_all, "support_transfer")
    best_o_inj = best_oracle_by_site["inj_proj"]
    best_o_any = _best_clean_safe(summary_all, "ORACLE_CAPACITY_UPPER_BOUND_NOT_TRANSFER")

    flags = []
    if best_t_inj and best_t_inj["mean_query_repair_delta_pp"] >= 10.0:
        flags.append("INJ_PROJ_TRANSFER_HEADROOM_GE_10PP")
    elif best_t_any and best_t_any["mean_query_repair_delta_pp"] >= 10.0:
        flags.append(f"SITE_BOUND_TRANSFER_GE_10PP_AT_{best_t_any['site'].upper()}_{best_t_any['dose_label']}")
    else:
        flags.append("NO_SITE_REACHED_10PP_CLEAN_SAFE_TRANSFER")

    if best_o_any and best_o_any["mean_query_repair_delta_pp"] >= 10.0 and (
        not best_t_any or best_t_any["mean_query_repair_delta_pp"] < 10.0
    ):
        flags.append("GENERALIZATION_OR_SUPPORT_SIZE_BOUND_ORACLE_GE_10PP")
    if best_o_inj and best_o_inj["mean_query_repair_delta_pp"] < 10.0 and best_o_any and best_o_any["mean_query_repair_delta_pp"] >= 10.0:
        flags.append("INJ_PROJ_CAPACITY_BOUND_EVEN_ORACLE")

    r8_deltas = [b["depth_r8_no_edit_rep_delta_pp"] for b in root_baselines]
    r8_corrs = [b["depth_r8_no_edit_cln_corr_pp"] for b in root_baselines]

    receipt = {
        "schema": "BPD-THETA-04/intervention-headroom-diagnostic/v1",
        "diagnostic_only": True,
        "sealed_cohorts_touched": False,
        "confirmation_authorized": False,
        "parent_theta03_commit": "b91d99a5e2cde0bc1d5471d572bb0efeeafb872b",
        "device": args.device,
        "vramorama_lease_id": lease_info["lease_id"] if lease_info else None,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "n_roots_total": len(root_baselines),
        "n_frontier_roots": sum(1 for b in root_baselines if b["cohort"] == "frontier"),
        "n_dev_roots_posthoc": sum(1 for b in root_baselines if b["cohort"] == "dev"),
        "site_param_counts": site_param_counts,
        "mean_base_query_rep_exact": round(float(np.mean([b["base_query_rep_exact"] for b in root_baselines])), 5),
        "mean_base_query_cln_exact": round(float(np.mean([b["base_query_cln_exact"] for b in root_baselines])), 5),
        "mean_headroom_to_100_rep_pp": round(float(np.mean([b["headroom_to_100_rep_pp"] for b in root_baselines])), 3),
        "depth_r8_no_edit_summary": {
            "mean_rep_delta_pp": round(float(np.mean(r8_deltas)), 3),
            "median_rep_delta_pp": round(float(np.median(r8_deltas)), 3),
            "mean_cln_gross_corr_pp": round(float(np.mean(r8_corrs)), 3),
        },
        "best_clean_safe_transfer_by_site": best_transfer_by_site,
        "best_clean_safe_oracle_by_site": best_oracle_by_site,
        "diagnosis_flags": flags,
        "root_baselines": root_baselines,
        "summary_all_11": summary_all,
        "summary_frontier_4": summary_frontier,
        "summary_dev_7_posthoc": summary_dev,
        "telemetry_summary": supervisor.summary(),
        "per_root_rows": rows,
    }
    out_path = args.out_dir / "headroom_diag_receipt.json"
    sha = atomic_write_json(out_path, receipt)
    print(json.dumps({
        "status": "OK",
        "receipt": str(out_path),
        "sha256": sha,
        "n_roots": len(root_baselines),
        "elapsed_s": receipt["elapsed_seconds"],
        "mean_base_rep": receipt["mean_base_query_rep_exact"],
        "mean_headroom_to_100_pp": receipt["mean_headroom_to_100_rep_pp"],
        "depth_r8_no_edit": receipt["depth_r8_no_edit_summary"],
        "diagnosis_flags": flags,
        "best_transfer_by_site": {
            k: (None if v is None else {
                "dose": v["dose_label"], "steps": v["n_steps"],
                "rep_delta_pp": v["mean_query_repair_delta_pp"],
                "fit_delta_pp": v["mean_fit_repair_delta_pp"],
                "cln_corr_pp": v["mean_query_clean_gross_corr_pp"],
            }) for k, v in best_transfer_by_site.items()
        },
        "best_oracle_by_site": {
            k: (None if v is None else {
                "dose": v["dose_label"],
                "rep_delta_pp": v["mean_query_repair_delta_pp"],
                "cln_corr_pp": v["mean_query_clean_gross_corr_pp"],
            }) for k, v in best_oracle_by_site.items()
        },
        "telemetry": supervisor.summary(),
    }, indent=2))


if __name__ == "__main__":
    main()
