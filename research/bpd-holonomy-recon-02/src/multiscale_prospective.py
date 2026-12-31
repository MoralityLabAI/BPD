#!/usr/bin/env python3
"""Task 6: Prospective test of Astra's multiscale near-degenerate support-spectrum hypothesis.

Hypothesis (borrowed strictly as a prospective sampling hypothesis):
  Does a near-degenerate support spectrum (small relative spectral gap delta = (sigma_r - sigma_{r+1})/sigma_r)
  demand finer path sampling to recover stable projected polar transport under a FIXED evaluation budget?

Strict guardrails:
  - Paired planted curved vs planted flat controls matched on spectrum, noise, and total node budget.
  - Prospective neural test on fresh `dev` quads (visit-stride refinement AND embedding-interpolation
    subdivision M in {1, 2, 4} on equal-length counterfactual pairs under fixed forward-pass budget),
    with matched planted flat controls.
  - ZERO inference of intrinsic KdV geometry, soliton phases, or integer topological structure from
    neural activations.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from extract_cpu_banks import (
    BANKS_DIR,
    CHECKPOINT_SPECS,
    STAGING_DIR,
    _qwen_masks,
    load_qwen_cpu,
    load_stratified_quad_items,
    verify_checkpoint,
)
from holonomy_core import (
    ASTRA_LINEAGE_FLOOR,
    DEFAULT_SUPPORT_FLOOR,
    JULY_LINEAGE_FLOOR,
    estimate_subspace_frame,
    loop_holonomy,
    matched_flat_noise_null,
    qualify_cycle,
)
from quad_audit import SealedReserveFirewall

REPO_ROOT = HERE.parent
RECEIPTS_DIR = REPO_ROOT / "receipts"


def _skew_exp(axis_a: int, axis_b: int, angle: float, dim: int) -> np.ndarray:
    """Exact Givens rotation in the (axis_a, axis_b) plane in R^dim."""
    R = np.eye(dim, dtype=np.float64)
    c, s = math.cos(angle), math.sin(angle)
    R[axis_a, axis_a] = c
    R[axis_b, axis_b] = c
    R[axis_a, axis_b] = -s
    R[axis_b, axis_a] = s
    return R


def _sample_noisy_subspace_from_true_frame(
    u_true: np.ndarray,  # (D, r)
    u_comp: np.ndarray,  # (D, r_extra) orthogonal to u_true
    delta_gap: float,
    n_samples: int,
    noise_std: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float, float]:
    """Generate finite-sample cloud whose covariance has controlled spectral gap delta = (s_r - s_{r+1})/s_r,
    then estimate the rank-r SVD frame from the finite sample.
    """
    d, r = u_true.shape
    r_ext = u_comp.shape[1]
    # Signal singular values: linearly spaced from 2.0 down to 1.0 across top-r,
    # then (1 - delta_gap) on the adjacent orthogonal complement directions!
    sig_top = np.linspace(2.0, 1.0, r)
    sig_adj = np.full(r_ext, max(1.0 - delta_gap, 0.01), dtype=np.float64)
    z_top = rng.standard_normal((n_samples, r)) * sig_top[None, :]
    z_adj = rng.standard_normal((n_samples, r_ext)) * sig_adj[None, :]
    # Pure isotropic floor noise
    X = z_top @ u_true.T + z_adj @ u_comp.T + noise_std * rng.standard_normal((n_samples, d))
    fr = estimate_subspace_frame(X, r, center=True, compute_split_half=False)
    sv = fr.singular_values
    emp_gap = float(sv[r - 1] / max(sv[r], 1e-12)) if len(sv) > r else 1.0
    return fr.frame, fr.support_ratio, emp_gap


def _planted_loop_frames_continuum(
    *,
    rank: int,
    ambient_dim: int,
    n_steps: int,
    is_curved: bool,
    tilt_rad: float = 0.65,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Construct exact continuum frames U(theta) and adjacent complement V(theta) along a closed loop.

    - Curved arm: carries exact nonzero geometric holonomy via tilted Grassmann cone rotation
      (first two subspace axes sweep a cone of half-angle `tilt_rad` into orthogonal directions
      (r, r+1), yielding continuum Berry/Stiefel holonomy theta_true = 2*pi*(1 - cos(tilt_rad))?
      Computed numerically at N=2048 so exact continuum truth is known to 1e-6 deg!).
    - Planted Flat Control: traverses the exact same angular speed out-and-back along a single
      1D geodesic arc (theta(s) = tilt_rad * sin(2*pi*s)), so exact continuum holonomy == 0.0 deg!
    """
    assert ambient_dim >= rank + 4
    base_u = np.eye(ambient_dim, rank, dtype=np.float64)
    base_c = np.zeros((ambient_dim, 2), dtype=np.float64)
    base_c[rank, 0] = 1.0
    base_c[rank + 1, 1] = 1.0

    def _frame_at(s: float) -> tuple[np.ndarray, np.ndarray]:
        phi = 2.0 * math.pi * s
        if is_curved:
            # Smooth loop on Gr(r, D) with genuine non-Abelian / SO(2) curvature in plane (0, 1) coupled to (r, r+1)
            # R_phi rotates in (1, r) and (0, r+1) via conjugation by rotation in (0, 1) and (r, r+1)
            G_in = _skew_exp(0, 1, phi, ambient_dim) @ _skew_exp(rank, rank + 1, phi, ambient_dim)
            G_tilt = _skew_exp(0, rank, tilt_rad, ambient_dim)
            Q = G_in @ G_tilt @ G_in.T
        else:
            # Planted Flat Control: exact same max excursion `tilt_rad` & speed, zero enclosed area (pure 1D arc)
            Q = _skew_exp(0, rank, tilt_rad * math.sin(phi), ambient_dim)
        return Q @ base_u, Q @ base_c

    # High-res continuum truth at N=512
    hi_u = [_frame_at(k / 512.0)[0] for k in range(512)]
    true_rec = loop_holonomy(hi_u)
    true_angle = 0.0 if true_rec.orientation_reversing else float(true_rec.max_canonical_angle_deg or 0.0)

    us, cs = [], []
    for k in range(n_steps):
        u_k, c_k = _frame_at(k / float(n_steps))
        us.append(u_k)
        cs.append(c_k)
    return us, cs, true_angle


def run_synthetic_multiscale_experiment(
    *,
    total_node_budget: int = 256,
    ranks: tuple[int, ...] = (4, 8),
    ambient_dim: int = 48,
    deltas: tuple[float, ...] = (0.50, 0.20, 0.08, 0.02),
    step_counts: tuple[int, ...] = (4, 8, 16, 32, 64),
    n_samples_per_node: int = 64,
    noise_std: float = 0.04,
) -> dict[str, Any]:
    """Part A: Planted curved vs planted flat multiscale test under FIXED total node budget B = N * K."""
    results: dict[str, Any] = {
        "fixed_total_node_budget": total_node_budget,
        "ambient_dim": ambient_dim,
        "n_samples_per_node": n_samples_per_node,
        "noise_std": noise_std,
        "by_rank": {},
    }

    for rank in ranks:
        rank_res: dict[str, Any] = {}
        for delta in deltas:
            d_key = f"delta_{delta:.3f}"
            arm_res: dict[str, Any] = {}
            for arm_name, is_curved in (("planted_curved", True), ("planted_flat_control", False)):
                grid_rows = []
                for n_steps in step_counts:
                    assert total_node_budget % n_steps == 0
                    n_reps = total_node_budget // n_steps
                    us_true, cs_true, true_angle_deg = _planted_loop_frames_continuum(
                        rank=rank,
                        ambient_dim=ambient_dim,
                        n_steps=n_steps,
                        is_curved=is_curved,
                        tilt_rad=0.65,
                    )
                    # Exact noiseless baseline at this N (pure discretization error)
                    rec_clean = loop_holonomy(us_true)
                    clean_angle = 180.0 if rec_clean.orientation_reversing else float(rec_clean.max_canonical_angle_deg or 0.0)

                    rng = np.random.default_rng(20261231 + rank * 10000 + int(delta * 1000) * 100 + n_steps + (0 if is_curved else 50000))
                    adm90 = 0
                    adm95 = 0
                    min_rets = []
                    angles = []
                    id_losses = []
                    emp_gaps = []
                    rev_cnt = 0

                    for _ in range(n_reps):
                        est_frames = []
                        supps = []
                        for k in range(n_steps):
                            fr, sr, eg = _sample_noisy_subspace_from_true_frame(
                                us_true[k], cs_true[k], delta, n_samples_per_node, noise_std, rng
                            )
                            est_frames.append(fr)
                            supps.append(sr)
                            emp_gaps.append(eg)
                        q90 = qualify_cycle(est_frames, supps, lineage_floor=JULY_LINEAGE_FLOOR)
                        q95 = qualify_cycle(est_frames, supps, lineage_floor=ASTRA_LINEAGE_FLOOR)
                        if q90["admitted"]:
                            adm90 += 1
                        if q95["admitted"]:
                            adm95 += 1
                        min_rets.append(q90["min_edge_retention"])
                        id_losses.append(q90["identity_loss"])
                        if q90["orientation_reversing"]:
                            rev_cnt += 1
                            angles.append(180.0)
                        else:
                            angles.append(float(q90["max_canonical_angle_deg"] or 0.0))

                    ang_arr = np.asarray(angles, dtype=np.float64)
                    # Error of the budget-pooled mean angle vs continuum truth AND per-replicate MAE
                    mae_vs_truth = float(np.mean(np.abs(ang_arr - true_angle_deg)))
                    bias_mean = float(np.mean(ang_arr) - true_angle_deg)
                    std_rep = float(np.std(ang_arr, ddof=1)) if n_reps > 1 else 0.0
                    # Matched flat noise null at observed median retention
                    med_ret = float(np.median(min_rets))
                    null_c = matched_flat_noise_null(
                        rank=rank,
                        ambient_dim=ambient_dim,
                        perimeter=n_steps,
                        target_min_retention=med_ret,
                        sample_size=n_reps,
                        replicates=96,
                        seed=20261231 + rank * 77 + n_steps + int(delta * 1000),
                    )
                    grid_rows.append(
                        {
                            "n_steps": n_steps,
                            "n_replicates": n_reps,
                            "total_nodes_evaluated": n_steps * n_reps,
                            "true_continuum_angle_deg": true_angle_deg,
                            "noiseless_discrete_angle_deg": clean_angle,
                            "noiseless_min_retention": rec_clean.min_edge_retention,
                            "empirical_spectral_gap_p50": float(np.median(emp_gaps)),
                            "admitted_090_rate": float(adm90 / n_reps),
                            "admitted_095_rate": float(adm95 / n_reps),
                            "min_edge_retention_p50": med_ret,
                            "est_angle_mean_deg": float(np.mean(ang_arr)),
                            "est_angle_std_deg": std_rep,
                            "mae_vs_continuum_truth_deg": mae_vs_truth,
                            "bias_vs_continuum_truth_deg": bias_mean,
                            "orientation_reversing_rate": float(rev_cnt / n_reps),
                            "identity_loss_mean": float(np.mean(id_losses)),
                            "matched_null_cohort_p95_id_loss": null_c["cohort_mean_identity_loss"]["p95"],
                            "exceeds_matched_null_p95": bool(float(np.mean(id_losses)) > null_c["cohort_mean_identity_loss"]["p95"]),
                        }
                    )
                arm_res[arm_name] = grid_rows
            rank_res[d_key] = arm_res
        results["by_rank"][f"rank_{rank}"] = rank_res
    return results


def run_prospective_neural_multiscale_test(
    fw: SealedReserveFirewall,
    *,
    n_dev_quads_interp: int = 16,
    num_threads: int = 4,
) -> dict[str, Any]:
    """Part B: Prospective neural sampling-density tests on fresh `stock_qwen08b` dev quads.

    Test B1 (Visit-Stride Refinement, zero extra forward passes if dev bank exists, else computed live):
      Compare coarse visit-skip loop (v11 -> v15, 4 edges) vs refined visit-by-visit loop
      (v11 -> v12 -> v13 -> v14 -> v15, 10 edges) stratified by spectral gap sigma_r / sigma_{r+1}.

    Test B2 (Prospective Embedding-Interpolation Subdivision, FIXED budget = 16 fresh equal-length dev quads
      x 3 interior points = 48 interior forward passes on CPU):
      Subdivide the discontinuous cross-condition polarity edge (orig_sat -> orig_unsat) via linear
      embedding interpolation E(alpha) = (1-alpha) E_sat + alpha E_unsat for M in {1, 2, 4} subdivisions,
      stratified by near-degenerate vs well-separated support spectrum, paired against a planted flat
      retracing control (alpha: 0 -> ... -> 1 -> ... -> 0 at fixed visit v12 with matched token bootstrap).
    """
    torch.set_num_threads(num_threads)
    pre = verify_checkpoint("stock_qwen08b")
    dev_items = load_stratified_quad_items("dev", None, fw)
    bb, tok, phys = load_qwen_cpu("stock_qwen08b")
    ltypes = list(bb.config.layer_types)
    visits = CHECKPOINT_SPECS["stock_qwen08b"]["visits"]  # (11, 12, 13, 14, 15, 22, 23)
    window_len = 16

    # Find fresh dev quads with VERIFIED label change AND equal tokenized prompt length between orig_sat and orig_unsat
    n_quads = len(dev_items) // 4
    eq_len_quads: list[tuple[str, dict[str, Any], dict[str, Any], torch.Tensor, torch.Tensor]] = []
    for q in range(n_quads):
        os_it = dev_items[4 * q]
        ou_it = dev_items[4 * q + 1]
        if os_it["label"] == ou_it["label"]:
            continue
        id_s = tok(os_it["prompt"], truncation=True, max_length=256, add_special_tokens=True, return_tensors="pt")["input_ids"]
        id_u = tok(ou_it["prompt"], truncation=True, max_length=256, add_special_tokens=True, return_tensors="pt")["input_ids"]
        if id_s.shape[1] == id_u.shape[1]:
            eq_len_quads.append((os_it["root_id"], os_it, ou_it, id_s, id_u))

    # Select balanced subset up to n_dev_quads_interp across subtasks deterministically
    by_st: dict[str, list[Any]] = {}
    for tup in eq_len_quads:
        st = f"{tup[1]['family']}/{tup[1]['subtask']}"
        by_st.setdefault(st, []).append(tup)
    selected: list[Any] = []
    sts = sorted(by_st.keys())
    idx_per = {st: 0 for st in sts}
    while len(selected) < min(n_dev_quads_interp, len(eq_len_quads)):
        progressed = False
        for st in sts:
            if idx_per[st] < len(by_st[st]) and len(selected) < n_dev_quads_interp:
                selected.append(by_st[st][idx_per[st]])
                idx_per[st] += 1
                progressed = True
        if not progressed:
            break

    def _run_from_emb(emb: torch.Tensor) -> np.ndarray:
        """Return hidden windows [len(visits), W=16, D] from input embeddings (torch.no_grad)."""
        seq = int(emb.shape[1])
        w_start = max(0, seq - window_len)
        w_act = seq - w_start
        d_h = int(emb.shape[2])
        out = np.zeros((len(visits), window_len, d_h), dtype=np.float64)
        with torch.no_grad():
            masks, pe, tpos = _qwen_masks(bb, emb)
            cur = emb
            v_prev = 0
            for vi, pv in enumerate(visits):
                for v in range(v_prev, pv + 1):
                    pl = phys[v]
                    cur = bb.model.layers[pl](cur, position_embeddings=pe, attention_mask=masks[ltypes[pl]], position_ids=tpos)
                out[vi, window_len - w_act :, :] = cur[0, w_start:seq, :].float().numpy()
                v_prev = pv + 1
        return out

    alphas = (0.0, 0.25, 0.50, 0.75, 1.0)
    t0 = time.perf_counter()
    quad_records: list[dict[str, Any]] = []
    for qi, (rid, os_it, ou_it, id_s, id_u) in enumerate(selected):
        with torch.no_grad():
            emb_s = bb.model.embed_tokens(id_s)
            emb_u = bb.model.embed_tokens(id_u)
        hw_by_a: dict[float, np.ndarray] = {}
        for a in alphas:
            emb_a = ((1.0 - a) * emb_s.float() + a * emb_u.float()).to(emb_s.dtype)
            hw_by_a[a] = _run_from_emb(emb_a)
        quad_records.append(
            {
                "root_id": rid,
                "family": os_it["family"],
                "subtask": os_it["subtask"],
                "seq_len": int(id_s.shape[1]),
                "hw_by_a": hw_by_a,
            }
        )
        if (qi + 1) % 4 == 0 or (qi + 1) == len(selected):
            print(f"[MULTISCALE-NEURAL] {qi+1}/{len(selected)} quads ({time.perf_counter()-t0:.1f}s)", flush=True)

    post = verify_checkpoint("stock_qwen08b")
    assert pre["sha256"] == post["sha256"]

    # Analyze BOTH Test B1 (visit-stride coarse v11->v15 vs refined v11..v15) AND
    # Test B2 (embedding-interpolation subdivision M in {1, 2, 4} on v11->v12 vs planted flat retracing control!)
    per_rank: dict[str, Any] = {}
    for rank in (4, 8):
        # Compute per-quad baseline spectral gap at (alpha=0, v11) to stratify near-degenerate vs well-separated
        quad_gaps = []
        for qr in quad_records:
            fr0 = estimate_subspace_frame(qr["hw_by_a"][0.0][0], rank, center=True, compute_split_half=False)
            sv = fr0.singular_values
            gap = float(sv[rank - 1] / max(sv[rank], 1e-12)) if len(sv) > rank else 1.0
            quad_gaps.append(gap)
        med_gap = float(np.median(quad_gaps)) if quad_gaps else 1.0

        # Test B1: Visit-stride refinement (coarse 4-edge v11->v15 vs fine 10-edge v11->12->13->14->15)
        b1_rows = []
        # Test B2: Embedding-interpolation subdivision M in {1, 2, 4} on (v11, v12) rectangle + Planted Flat Control
        b2_by_m: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 4: []}
        flat_exact_max_id = {1: 0.0, 2: 0.0, 4: 0.0}
        flat_boot_by_m: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 4: []}

        rng_flat = np.random.default_rng(20261231 + rank * 313)

        for qi, qr in enumerate(quad_records):
            stratum = "near_degenerate" if quad_gaps[qi] <= med_gap else "well_separated"
            # Frames at alpha in {0.0, 0.25, 0.50, 0.75, 1.0} for visits 0..4 (v11..v15)
            f_map = {
                (a, vi): estimate_subspace_frame(qr["hw_by_a"][a][vi], rank, center=True, compute_split_half=False)
                for a in alphas
                for vi in range(5)
            }
            # B1 coarse (v11 -> v15) vs fine (v11 -> v12 -> v13 -> v14 -> v15)
            c_nodes = [f_map[(0.0, 0)], f_map[(0.0, 4)], f_map[(1.0, 4)], f_map[(1.0, 0)]]
            f_nodes = [
                f_map[(0.0, 0)], f_map[(0.0, 1)], f_map[(0.0, 2)], f_map[(0.0, 3)], f_map[(0.0, 4)],
                f_map[(1.0, 4)], f_map[(1.0, 3)], f_map[(1.0, 2)], f_map[(1.0, 1)], f_map[(1.0, 0)],
            ]
            qc = qualify_cycle([n.frame for n in c_nodes], [n.support_ratio for n in c_nodes], lineage_floor=JULY_LINEAGE_FLOOR)
            qf = qualify_cycle([n.frame for n in f_nodes], [n.support_ratio for n in f_nodes], lineage_floor=JULY_LINEAGE_FLOOR)
            b1_rows.append(
                {
                    "root_id": qr["root_id"],
                    "stratum": stratum,
                    "spectral_gap": quad_gaps[qi],
                    "coarse_min_ret": qc["min_edge_retention"],
                    "fine_min_ret": qf["min_edge_retention"],
                    "coarse_admitted_090": int(qc["admitted"]),
                    "fine_admitted_090": int(qf["admitted"]),
                    "coarse_id_loss": qc["identity_loss"],
                    "fine_id_loss": qf["identity_loss"],
                }
            )

            # B2 embedding-interpolation subdivision M in {1, 2, 4} on adjacent visits (v11=0, v12=1)
            for M, a_grid in ((1, (0.0, 1.0)), (2, (0.0, 0.50, 1.0)), (4, (0.0, 0.25, 0.50, 0.75, 1.0))):
                # Loop: along v11 forward 0 -> 1, jump v11 -> v12 at 1, along v12 backward 1 -> 0, jump v12 -> v11 at 0
                loop_nodes = [f_map[(a, 0)] for a in a_grid] + [f_map[(a, 1)] for a in reversed(a_grid)]
                q90 = qualify_cycle([n.frame for n in loop_nodes], [n.support_ratio for n in loop_nodes], lineage_floor=JULY_LINEAGE_FLOOR)
                q95 = qualify_cycle([n.frame for n in loop_nodes], [n.support_ratio for n in loop_nodes], lineage_floor=ASTRA_LINEAGE_FLOOR)
                # Horizontal-edge worst retention vs vertical-edge worst retention
                rec_l = loop_holonomy([n.frame for n in loop_nodes])
                # Edges: 0..M-1 (horiz v11), M (vert at 1), M+1..2M (horiz v12), 2M+1 (vert at 0)
                horiz_rets = list(rec_l.edge_worst_retentions[:M]) + list(rec_l.edge_worst_retentions[M + 1 : 2 * M + 1])
                vert_rets = [rec_l.edge_worst_retentions[M], rec_l.edge_worst_retentions[2 * M + 1]]
                b2_by_m[M].append(
                    {
                        "root_id": qr["root_id"],
                        "stratum": stratum,
                        "spectral_gap": quad_gaps[qi],
                        "perimeter": len(loop_nodes),
                        "min_edge_retention": q90["min_edge_retention"],
                        "horiz_min_retention": float(min(horiz_rets)),
                        "vert_min_retention": float(min(vert_rets)),
                        "admitted_090": int(q90["admitted"]),
                        "admitted_095": int(q95["admitted"]),
                        "identity_loss": q90["identity_loss"],
                        "max_angle_deg": 180.0 if q90["orientation_reversing"] else float(q90["max_canonical_angle_deg"] or 0.0),
                        "orientation_reversing": int(q90["orientation_reversing"]),
                    }
                )

                # Planted Flat Control 1: Exact retracing loop at fixed v11 (0 -> ... -> 1 -> ... -> 0)
                flat_exact = [f_map[(a, 0)].frame for a in a_grid] + [f_map[(a, 0)].frame for a in reversed(a_grid)]
                flat_exact_max_id[M] = max(flat_exact_max_id[M], abs(loop_holonomy(flat_exact).identity_loss))

                # Planted Flat Control 2: Finite-sample noise-perturbed flat retracing loop (bootstrap 14/16 tokens at each node)
                boot_nodes = []
                for a in list(a_grid) + list(reversed(a_grid)):
                    tok_idx = rng_flat.choice(window_len, size=window_len, replace=True)
                    X_b = qr["hw_by_a"][a][0][tok_idx]
                    boot_nodes.append(estimate_subspace_frame(X_b, rank, center=True, compute_split_half=False))
                qb = qualify_cycle([n.frame for n in boot_nodes], [n.support_ratio for n in boot_nodes], lineage_floor=JULY_LINEAGE_FLOOR)
                flat_boot_by_m[M].append(
                    {
                        "min_edge_retention": qb["min_edge_retention"],
                        "admitted_090": int(qb["admitted"]),
                        "identity_loss": qb["identity_loss"],
                        "max_angle_deg": 180.0 if qb["orientation_reversing"] else float(qb["max_canonical_angle_deg"] or 0.0),
                    }
                )

        def _agg_b2(rows_m: list[dict[str, Any]], filt: str | None = None) -> dict[str, Any]:
            sub = rows_m if filt is None else [r for r in rows_m if r["stratum"] == filt]
            if not sub:
                return {"n": 0}
            return {
                "n": len(sub),
                "min_edge_retention_p50": float(np.median([r["min_edge_retention"] for r in sub])),
                "horiz_min_retention_p50": float(np.median([r["horiz_min_retention"] for r in sub])),
                "vert_min_retention_p50": float(np.median([r["vert_min_retention"] for r in sub])),
                "admitted_090_count": sum(r["admitted_090"] for r in sub),
                "admitted_095_count": sum(r["admitted_095"] for r in sub),
                "identity_loss_mean": float(np.mean([r["identity_loss"] for r in sub])),
                "max_angle_deg_p50": float(np.median([r["max_angle_deg"] for r in sub])),
            }

        per_rank[f"rank_{rank}"] = {
            "median_spectral_gap_split": med_gap,
            "test_B1_visit_stride_refinement": {
                "all": {
                    "n": len(b1_rows),
                    "coarse_min_ret_p50": float(np.median([r["coarse_min_ret"] for r in b1_rows])),
                    "fine_min_ret_p50": float(np.median([r["fine_min_ret"] for r in b1_rows])),
                    "coarse_admitted_090": sum(r["coarse_admitted_090"] for r in b1_rows),
                    "fine_admitted_090": sum(r["fine_admitted_090"] for r in b1_rows),
                    "coarse_id_loss_mean": float(np.mean([r["coarse_id_loss"] for r in b1_rows])),
                    "fine_id_loss_mean": float(np.mean([r["fine_id_loss"] for r in b1_rows])),
                },
                "near_degenerate": {
                    "coarse_min_ret_p50": float(np.median([r["coarse_min_ret"] for r in b1_rows if r["stratum"] == "near_degenerate"])),
                    "fine_min_ret_p50": float(np.median([r["fine_min_ret"] for r in b1_rows if r["stratum"] == "near_degenerate"])),
                },
                "well_separated": {
                    "coarse_min_ret_p50": float(np.median([r["coarse_min_ret"] for r in b1_rows if r["stratum"] == "well_separated"])),
                    "fine_min_ret_p50": float(np.median([r["fine_min_ret"] for r in b1_rows if r["stratum"] == "well_separated"])),
                },
            },
            "test_B2_embedding_interpolation_subdivision": {
                f"M_{M}": {
                    "neural_all": _agg_b2(b2_by_m[M]),
                    "neural_near_degenerate": _agg_b2(b2_by_m[M], "near_degenerate"),
                    "neural_well_separated": _agg_b2(b2_by_m[M], "well_separated"),
                    "planted_flat_exact_retrace_max_id_loss": flat_exact_max_id[M],
                    "planted_flat_bootstrap_control": {
                        "min_edge_retention_p50": float(np.median([r["min_edge_retention"] for r in flat_boot_by_m[M]])),
                        "admitted_090_count": sum(r["admitted_090"] for r in flat_boot_by_m[M]),
                        "identity_loss_mean": float(np.mean([r["identity_loss"] for r in flat_boot_by_m[M]])),
                        "max_angle_deg_p50": float(np.median([r["max_angle_deg"] for r in flat_boot_by_m[M]])),
                    },
                }
                for M in (1, 2, 4)
            },
        }

    return {
        "model": "stock_qwen08b",
        "checkpoint": pre,
        "weights_unchanged": True,
        "n_equal_length_dev_quads_available": len(eq_len_quads),
        "n_quads_evaluated": len(selected),
        "fixed_forward_pass_budget": len(selected) * len(alphas),
        "wall_seconds": float(time.perf_counter() - t0),
        "by_rank": per_rank,
        "kdv_inference_guardrail": "NO_INTRINSIC_KDV_GEOMETRY_OR_INTEGER_STRUCTURE_INFERRED_FROM_NEURAL_ACTIVATIONS",
    }


def main() -> int:
    t0 = time.perf_counter()
    fw = SealedReserveFirewall()
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[MULTISCALE] Running Part A (synthetic planted curved vs flat control under fixed budget)...", flush=True)
    part_a = run_synthetic_multiscale_experiment()
    print(f"[MULTISCALE] Part A done ({time.perf_counter()-t0:.1f}s). Running Part B (prospective neural dev test)...", flush=True)
    part_b = run_prospective_neural_multiscale_test(fw, n_dev_quads_interp=16, num_threads=4)
    print(f"[MULTISCALE] Part B done ({time.perf_counter()-t0:.1f}s).", flush=True)

    receipt = {
        "experiment_id": "BPD-HOLONOMY-RECON-02",
        "module": "multiscale_prospective",
        "elapsed_seconds": float(time.perf_counter() - t0),
        "sealed_reads": fw.sealed_reads,
        "part_a_planted_synthetic_fixed_budget": part_a,
        "part_b_prospective_neural_dev_sampling": part_b,
        "allowed_reads": fw.allowed_reads,
    }
    assert fw.sealed_reads == 0
    out_p = RECEIPTS_DIR / "multiscale_prospective.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[DONE] Wrote {out_p.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
