"""DQC-LOOP-02 Sections 2 & 3 (Exposed Calibration Only): Write-Rank Scaling (m=16,32,64),
Action-Sufficient Contrastive Observer vs Observational Regression Control, and
End-to-End Differentiable Controller Regret Study on the 6 Saved DQC-01 DEV Roots.

Strictly labeled `evidence_tier: "retrospective_exposed_only"` (instrument calibration only;
NEVER counted as fresh developmental evidence).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research.bpd_foundations.dqc_loop01.dqc_atlas_and_confinement import (
    build_dqc_root_splits,
    generate_benign_disturbance,
    project_observation,
)
from research.bpd_foundations.dqc_loop01.dqc_weight_geometry_and_frc import _load_model_from_sd
from research.bpd_foundations.dqc_loop01.native_adapters import (
    DQCResourceGuard,
    RecurrentCircuitNetAdapter,
    configure_cpu_first_determinism,
)
from research.bpd_foundations.theta02_functional.gyms import exact_verifier
from .action_cover_math import exact_finite_audit
from .audit_discrete import PARENT, checked_sha, menus, quantize, score
from .continuous import bases_from_fit, edit, fit_policy, predict, search, unit


def verify_all(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return exact_verifier(logits, y, "all_cells").reshape(-1).bool()


def fit_action_sufficient_observer(
    H_fit: torch.Tensor,
    action_targets: torch.Tensor,
    fail_mask: torch.Tensor,
    d_obs: int = 8,
    seed: int = 0,
    steps: int = 120,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Train an orthonormal d_obs-dimensional linear carry observer W_obs (768, d_obs) strictly on FIT
    so its Euclidean geometry separates states requiring INCOMPATIBLE continuous actions (low/negative cosine
    between optimal FIT repair vectors) while clustering states sharing compatible actions!"""
    N, D = H_fit.shape
    H_mean = H_fit.mean(dim=0, keepdim=True)
    Xc = (H_fit - H_mean).float()
    X_std = Xc.norm(dim=1, keepdim=True).mean().clamp_min(1e-6)
    Xn = Xc / X_std

    # Unit FIT action directions & pairwise compatibility matrix S_ij = <c_i, c_j>
    C_u = unit(action_targets.float())
    S_act = C_u @ C_u.T  # (N, N) in [-1, 1]
    # Weight pairs involving baseline failures higher so failure action conflicts drive geometry!
    fw = torch.where(fail_mask.bool(), torch.ones(N), torch.full((N,), 0.35))
    pair_w = (fw[:, None] * fw[None, :])
    pair_w.fill_diagonal_(0.0)

    # Incompatible pairs: S_act < 0.0 (opposing actions -> push apart to margin 1.5!)
    # Compatible pairs:   S_act > 0.35 (aligned actions -> pull closer!)
    incompat = (S_act < 0.0) & (pair_w > 0)
    compat = (S_act > 0.35) & (pair_w > 0)

    # Initialize from SVD of cross-covariance between Xn and failure-weighted C_u (PLS / action-CCA init)
    U_init, _, _ = torch.linalg.svd(Xn.T @ (fw[:, None] * C_u), full_matrices=False)
    W = U_init[:, :d_obs].clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([W], lr=2e-2)
    margin = 1.5
    for _ in range(steps):
        opt.zero_grad()
        # Soft orthonormality via polar projection on forward
        Z = Xn @ W  # (N, d_obs)
        dist_sq = torch.cdist(Z, Z).square()
        loss_pull = (pair_w[compat] * dist_sq[compat]).mean() if compat.any() else torch.tensor(0.0)
        loss_push = (pair_w[incompat] * F.relu(margin - dist_sq[incompat].clamp_min(1e-6).sqrt()).square()).mean() if incompat.any() else torch.tensor(0.0)
        ortho_pen = (W.T @ W - torch.eye(d_obs)).square().mean()
        loss = loss_pull + 2.0 * loss_push + 5.0 * ortho_pen
        loss.backward()
        opt.step()

    with torch.no_grad():
        Q, _ = torch.linalg.qr(W.detach(), mode="reduced")
    return H_mean.detach(), Q.contiguous()


def fit_obs_regression_control(
    H_fit: torch.Tensor,
    ce_fit: torch.Tensor,
    fail_fit: torch.Tensor,
    d_obs: int = 8,
    seed: int = 0,
    steps: int = 120,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ordinary observational regression control observer W_reg (768, d_obs): trained strictly on FIT
    to predict scalar CE loss & failure indicator (NO action-conflict geometry!)."""
    N, D = H_fit.shape
    H_mean = H_fit.mean(dim=0, keepdim=True)
    Xn = (H_fit - H_mean).float()
    Xn = Xn / Xn.norm(dim=1, keepdim=True).mean().clamp_min(1e-6)
    Y_obs = torch.stack([
        (ce_fit.float() - ce_fit.float().mean()) / ce_fit.float().std().clamp_min(1e-6),
        fail_fit.float() * 2.0 - 1.0,
    ], dim=1)  # (N, 2)

    gen = torch.Generator().manual_seed(seed + 881)
    W = (torch.randn(D, d_obs, generator=gen) * 0.05).requires_grad_(True)
    head = nn.Linear(d_obs, 2)
    torch.manual_seed(seed + 882)
    opt = torch.optim.Adam([W, *head.parameters()], lr=2e-2)
    for _ in range(steps):
        opt.zero_grad()
        pred = head(Xn @ W)
        ortho_pen = (W.T @ W - torch.eye(d_obs)).square().mean()
        loss = F.mse_loss(pred, Y_obs) + 5.0 * ortho_pen
        loss.backward()
        opt.step()
    with torch.no_grad():
        Q, _ = torch.linalg.qr(W.detach(), mode="reduced")
    return H_mean.detach(), Q.contiguous()


def fit_e2e_differentiable_controller(
    ad: RecurrentCircuitNetAdapter,
    z_fit: torch.Tensor,
    h_fit: torch.Tensor,
    xe_fit: torch.Tensor,
    y_fit: torch.Tensor,
    fail_fit: torch.Tensor,
    basis: torch.Tensor,
    seed: int,
    hidden: int = 32,
    steps: int = 30,
    lr: float = 2e-2,
) -> tuple[torch.Tensor, torch.Tensor, nn.Module]:
    """Train a small matched-capacity 2-layer MLP controller (d_in -> 32 -> m_write) strictly on FIT
    by backpropagating exact FIT cross-entropy through the frozen 6-pass recurrence and exact 1% sphere edit!"""
    z_f = z_fit.detach().float()
    mean = z_f.mean(0, keepdim=True)
    scale = z_f.std(0, unbiased=False, keepdim=True).clamp_min(1e-6)
    zn = (z_f - mean) / scale
    d_in = zn.shape[1]
    m_out = basis.shape[1]

    torch.manual_seed(seed + 919)
    net = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, m_out))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)

    # Weight baseline failures 3x higher than already-passing FIT puzzles so repair gradients dominate!
    sample_w = torch.where(fail_fit.bool(), torch.full((len(h_fit),), 3.0), torch.ones(len(h_fit)))
    sample_w = sample_w / sample_w.mean()

    for _ in range(steps):
        opt.zero_grad()
        c_raw = net(zn)
        # Safe differentiable normalization on sphere (never zero!)
        c_norm = c_raw.norm(dim=1, keepdim=True).clamp_min(1e-6)
        c_u = c_raw / c_norm
        flat = h_fit.reshape(len(h_fit), -1)
        hn = flat.norm(dim=1, keepdim=True)
        delta_raw = c_u @ basis.T
        delta = (delta_raw / delta_raw.norm(dim=1, keepdim=True).clamp_min(1e-8)) * (0.01 * hn)
        h_ed = (flat + delta).reshape_as(h_fit)
        _, lseq = ad.rollout_from(h_ed, xe_fit, 6)
        ce_vec = F.cross_entropy(lseq[-1].reshape(-1, 4), y_fit.reshape(-1), reduction="none").reshape(len(y_fit), -1).mean(1)
        loss = (sample_w * ce_vec).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()

    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return mean.detach(), scale.detach(), net


def predict_e2e_controller(ctrl: tuple[torch.Tensor, torch.Tensor, nn.Module], z: torch.Tensor) -> torch.Tensor:
    mean, scale, net = ctrl
    with torch.no_grad():
        c = net((z.detach().float() - mean) / scale)
        fb = c.norm(dim=1) <= 1e-12
        if fb.any():
            c[fb, 0] = 1.0
        return unit(c)


def _bases_for_rank(v: torch.Tensor, tokens: int, local_rank: int, seed: int) -> dict[str, torch.Tensor]:
    if local_rank == 2:
        return bases_from_fit(v, tokens=tokens, local_rank=2, seed=seed)
    n, k = v.shape
    m = tokens * local_rank
    d = n // tokens
    g = v[:, :m].float().cpu().contiguous()
    _, _, vh = torch.linalg.svd(g.T.reshape(m * tokens, d), full_matrices=False)
    blk = vh[:local_rank].T.contiguous()
    l = torch.block_diag(*([blk] * tokens)).contiguous()
    rng = torch.Generator().manual_seed(seed)
    rnd = torch.linalg.qr(torch.randn(n, m, generator=rng), mode="reduced")[0].contiguous()
    lr_m = torch.linalg.qr(torch.randn(d, local_rank, generator=rng), mode="reduced")[0].contiguous()
    rl = torch.block_diag(*([lr_m] * tokens)).contiguous()
    return {"global": g, "local": l, "random_global": rnd, "random_local": rl}


def run_root(cp: Path, expected: dict[str, Any], guard: DQCResourceGuard) -> dict[str, Any]:
    data = torch.load(cp, map_location="cpu", weights_only=True)
    rid, seed = data["root_id"], int(data["seed"])
    splits = data["splits"]
    ref = build_dqc_root_splits(rid, seed)
    for k in ("x_ifit", "y_ifit", "x_query", "y_query", "x_query_clean5", "y_query_clean5"):
        if not torch.equal(splits[k], ref[k]):
            raise ValueError(f"Split mismatch: {k}")

    ad = RecurrentCircuitNetAdapter(_load_model_from_sd(data["state_dict"], torch.device("cpu")))
    bases = data["bases"]
    dist_basis = data["dist_basis"]
    def roll(h, xe): return ad.rollout_from(h, xe, 6)[1][-1]

    def prep_clean(part: str, suffix: int, disturbed: bool):
        with torch.no_grad():
            x, y = splits["x_" + part], splits["y_" + part]
            h0, xe = ad.prelude(x)
            st, lg = ad.rollout_from(h0, xe, 2)
            h = st[2]
            if disturbed:
                h, _, _ = generate_benign_disturbance(
                    h, ad, xe, y, subspace_seed=seed, sample_seed=seed + suffix,
                    disturbance_rel_norm=0.04, basis_override=dist_basis,
                )
            now = ad.coda(h)
            lg_final = roll(h, xe)
            ok = verify_all(lg_final, y)
            ce = F.cross_entropy(lg_final.reshape(-1, 4), y.reshape(-1), reduction="none").reshape(len(y), -1).mean(1)
            z = {
                name: project_observation(name, d, h, now, lg[1], bases).double()
                for name, d in (
                    ("coda_readout", 8), ("coda_history", 8), ("pca_carry", 8),
                    ("bpd_carry", 8), ("random_carry", 8),
                )
            }
            z["hybrid"] = torch.cat([z["pca_carry"][:, :4], z["bpd_carry"][:, :4]], dim=1)
            z["full_carry_learned"] = project_observation("full_state_oracle", 768, h, now, lg[1], bases).double()
            return h, xe, y, ok, ce, z

    hf, xf, yf, bf, cef, zf = prep_clean("ifit", 1001, True)
    hq, xq, yq, bq, ceq, zq = prep_clean("query", 2002, True)
    hc, xc, yc, bc, _, zc = prep_clean("query_clean5", 0, False)

    def offline_search(h, xe, y, basis, tag):
        rows = []
        for i in range(0, len(h), 16):
            guard.check(f"{tag}_{i}", check_gpu=False)
            rows.append(search(roll, h[i : i + 16], xe[i : i + 16], y[i : i + 16], basis, seed=seed + i + 713, verify=verify_all))
        return {
            "coefficients": torch.cat([r["coefficients"] for r in rows]),
            "ok": torch.cat([r["ok"] for r in rows]),
            "max_dose_error": max(r["max_dose_error"] for r in rows),
        }

    # --- Part 1 (Section 2): Write-Rank Scaling m in {16, 32, 64} (local_rank in {1, 2, 4}) ---
    rank_scaling = {}
    local32_fit_search = None
    local32_basis = None
    local64_basis = None
    for lr_k in (1, 2, 4):
        m_dim = 16 * lr_k
        bs = _bases_for_rank(bases["V_bpd"], tokens=16, local_rank=lr_k, seed=seed + 5)
        rank_scaling[str(m_dim)] = {}
        for arm_name in ("local", "global"):
            fo = offline_search(hf, xf, yf, bs[arm_name], f"{rid[:6]}_m{m_dim}_{arm_name}_f")
            qo = offline_search(hq, xq, yq, bs[arm_name], f"{rid[:6]}_m{m_dim}_{arm_name}_q")
            rank_scaling[str(m_dim)][arm_name] = {
                "m_coefficients": m_dim,
                "local_rank_per_cell": lr_k if arm_name == "local" else None,
                "fit_searched_acc": round(float(fo["ok"].double().mean().item()), 6),
                "fit_searched_gain_pp": round(100.0 * float((fo["ok"].double() - bf.double()).mean().item()), 4),
                "query_searched_acc": round(float(qo["ok"].double().mean().item()), 6),
                "query_searched_gain_pp": round(100.0 * float((qo["ok"].double() - bq.double()).mean().item()), 4),
                "query_corruptions": int((~qo["ok"] & bq).sum()),
                "max_dose_error": max(fo["max_dose_error"], qo["max_dose_error"]),
            }
            if lr_k == 2 and arm_name == "local":
                local32_fit_search = fo
                local32_basis = bs["local"]
            if lr_k == 4 and arm_name == "local":
                local64_basis = bs["local"]

    # --- Part 2 (Section 3): Action-Sufficient Contrastive Observer vs Observational Regression Control ---
    assert local32_fit_search is not None and local32_basis is not None and local64_basis is not None
    hm_as, W_as = fit_action_sufficient_observer(hf.reshape(len(hf), -1), local32_fit_search["coefficients"], ~bf, d_obs=8, seed=seed)
    hm_or, W_or = fit_obs_regression_control(hf.reshape(len(hf), -1), cef, (~bf).float(), d_obs=8, seed=seed)

    for z_dict, h_cur in ((zf, hf), (zq, hq), (zc, hc)):
        hf_flat = h_cur.reshape(len(h_cur), -1)
        z_dict["action_sufficient_d8"] = ((hf_flat - hm_as) @ W_as).double()
        z_dict["obs_regression_d8"] = ((hf_flat - hm_or) @ W_or).double()

    # Exact quantized action-fiber audit on discrete `local64` menu for ALL observers (including new action_sufficient vs obs_regression!)
    ms_disc = menus(bases["action_library"], seed)
    qb_loc64, _, _ = score(ad, hq, xq, yq, ms_disc["local64"], guard, f"{rid[:6]}_loc64_fib")
    fiber_comparison = {}
    for iface in ("coda_readout", "coda_history", "pca_carry", "bpd_carry", "hybrid", "action_sufficient_d8", "obs_regression_d8", "random_carry"):
        fiber_comparison[iface] = {}
        for b_bits in (1, 2, 4):
            sym = quantize(zf[iface], zq[iface], b_bits)
            au = exact_finite_audit(qb_loc64.int().numpy(), [tuple(r) for r in sym.tolist()])
            fiber_comparison[iface][str(b_bits)] = {
                "U": round(au["U"], 6),
                "U_phi": round(au["U_phi"], 6),
                "obs_regret_pp": round(100.0 * (au["U"] - au["U_phi"]), 4),
                "groups": au["groups"],
                "total_obs_bits": 8 * b_bits,
            }

    # --- Part 3 (Sections 2 & 3): Controller Regret Comparison on local32 (and local64) ---
    # Compare: (a) Failure-weighted ridge imitation vs (b) End-to-End Differentiable 2-Layer MLP Controller!
    controllers_out: dict[str, Any] = {"local32_fail_ridge": {}, "local32_e2e_mlp": {}, "local64_e2e_mlp": {}}

    # Failure-only / failure-weighted targets for ridge imitation
    fail_idx = (~bf).nonzero(as_tuple=False).reshape(-1)
    if len(fail_idx) < 8:
        fail_idx = torch.arange(len(bf))

    def _eval_c(basis_use: torch.Tensor, c_q: torch.Tensor, c_c: torch.Tensor) -> dict[str, Any]:
        with torch.no_grad():
            hq_e, eq = edit(hq, c_q, basis_use)
            hc_e, ec = edit(hc, c_c, basis_use)
            oq = verify_all(roll(hq_e, xq), yq)
            oc = verify_all(roll(hc_e, xc), yc)
        return {
            "query_acc": round(float(oq.double().mean().item()), 6),
            "query_gain_pp": round(100.0 * float((oq.double() - bq.double()).mean().item()), 4),
            "query_recoveries": int((oq & ~bq).sum()),
            "query_corruptions": int((~oq & bq).sum()),
            "clean5_gross_corr_pp": round(100.0 * float((~oc & bc).double().mean().item()), 4),
            "max_dose_error": max(eq, ec),
        }

    all_ifaces = ("coda_readout", "coda_history", "pca_carry", "bpd_carry", "hybrid", "action_sufficient_d8", "obs_regression_d8", "random_carry", "full_carry_learned")
    for iface in all_ifaces:
        # (a) Failure-only ridge imitation on local32
        pol_fr = fit_policy(zf[iface][fail_idx], local32_fit_search["coefficients"][fail_idx], ridge=2.0)
        cq_fr, _ = predict(pol_fr, zq[iface])
        cc_fr, _ = predict(pol_fr, zc[iface])
        controllers_out["local32_fail_ridge"][iface] = _eval_c(local32_basis, cq_fr, cc_fr)

        # (b) End-to-End Differentiable 2-Layer MLP Controller on local32 (identical budget across ALL arms!)
        ctrl32 = fit_e2e_differentiable_controller(ad, zf[iface], hf, xf, yf, ~bf, local32_basis, seed=seed, hidden=32, steps=28)
        cq_32 = predict_e2e_controller(ctrl32, zq[iface])
        cc_32 = predict_e2e_controller(ctrl32, zc[iface])
        controllers_out["local32_e2e_mlp"][iface] = _eval_c(local32_basis, cq_32, cc_32)

        # (c) End-to-End Differentiable 2-Layer MLP Controller on local64 (4 coeffs/cell!)
        ctrl64 = fit_e2e_differentiable_controller(ad, zf[iface], hf, xf, yf, ~bf, local64_basis, seed=seed, hidden=32, steps=28)
        cq_64 = predict_e2e_controller(ctrl64, zq[iface])
        cc_64 = predict_e2e_controller(ctrl64, zc[iface])
        controllers_out["local64_e2e_mlp"][iface] = _eval_c(local64_basis, cq_64, cc_64)
        guard.check(f"{rid[:6]}_ctrl_{iface[:6]}", check_gpu=False)

    return {
        "root_id": rid,
        "seed": seed,
        "checkpoint_sha256": checked_sha(cp),
        "baseline_query_acc": round(float(bq.double().mean().item()), 6),
        "baseline_clean5_acc": round(float(bc.double().mean().item()), 6),
        "write_rank_scaling": rank_scaling,
        "local64_quantized_fibers": fiber_comparison,
        "controllers": controllers_out,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    configure_cpu_first_determinism(cpu_threads=2)
    guard = DQCResourceGuard(log_path=args.out.with_suffix(".telemetry.jsonl"))
    guard.check("sec23_exposed_start", check_gpu=False)

    src = PARENT / "dqc_atlas_and_confinement_receipt.json"
    expected = json.loads(src.read_text(encoding="utf-8"))["dev_roots"][:6]
    roots = [run_root(args.checkpoint_dir / f"dev_root_{i:02d}.pt", row, guard) for i, row in enumerate(expected)]

    # Aggregate summaries
    rank_agg: dict[str, Any] = {}
    for m_str in ("16", "32", "64"):
        rank_agg[m_str] = {}
        for arm in ("local", "global"):
            sub = [r["write_rank_scaling"][m_str][arm] for r in roots]
            rank_agg[m_str][arm] = {
                "mean_fit_gain_pp": round(float(np.mean([x["fit_searched_gain_pp"] for x in sub])), 4),
                "mean_query_acc": round(float(np.mean([x["query_searched_acc"] for x in sub])), 6),
                "mean_query_gain_pp": round(float(np.mean([x["query_searched_gain_pp"] for x in sub])), 4),
                "mean_query_corruptions": round(float(np.mean([x["query_corruptions"] for x in sub])), 3),
            }

    ctrl_agg: dict[str, Any] = {}
    for cname in ("local32_fail_ridge", "local32_e2e_mlp", "local64_e2e_mlp"):
        ctrl_agg[cname] = {}
        for iface in roots[0]["controllers"][cname].keys():
            sub = [r["controllers"][cname][iface] for r in roots]
            ctrl_agg[cname][iface] = {
                "mean_query_acc": round(float(np.mean([x["query_acc"] for x in sub])), 6),
                "mean_query_gain_pp": round(float(np.mean([x["query_gain_pp"] for x in sub])), 4),
                "mean_clean5_corr_pp": round(float(np.mean([x["clean5_gross_corr_pp"] for x in sub])), 4),
            }

    fib_agg: dict[str, Any] = {}
    for iface in roots[0]["local64_quantized_fibers"].keys():
        fib_agg[iface] = {}
        for b_bits in ("1", "2", "4"):
            sub = [r["local64_quantized_fibers"][iface][b_bits] for r in roots]
            fib_agg[iface][b_bits] = {
                "mean_U_phi": round(float(np.mean([x["U_phi"] for x in sub])), 6),
                "mean_obs_regret_pp": round(float(np.mean([x["obs_regret_pp"] for x in sub])), 4),
                "mean_groups": round(float(np.mean([x["groups"] for x in sub])), 2),
            }

    receipt = {
        "schema": "DQC-LOOP-02/exposed-actuator-and-observer-calibration/v1",
        "evidence_tier": "retrospective_exposed_only",
        "confirmation_authorized": False,
        "heldout_sealed": False,
        "parent_receipt_sha256": checked_sha(src),
        "write_rank_scaling_mean": rank_agg,
        "controllers_mean": ctrl_agg,
        "local64_quantized_fibers_mean": fib_agg,
        "per_root": roots,
        "telemetry": guard.summary(),
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "PASS",
        "out": str(args.out),
        "write_rank_scaling_mean": rank_agg,
        "controllers_mean": ctrl_agg,
        "telemetry": guard.summary(),
    }, indent=2))


if __name__ == "__main__":
    main()
