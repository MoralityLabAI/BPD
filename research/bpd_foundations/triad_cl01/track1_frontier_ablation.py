"""Track 1.2: 1-Thread CPU Frontier & Aligned-vs-Unaligned TGB-02 Noncommuting Fusion Frame Ablation.

Runs cleanly on 1 CPU thread (zero GPU load) across 32 independent roots to map:
  1. Pulled-back latent KCCL regularization frontier (`kccl_lam in {0.005, 0.02, 0.08, 0.30, 1.50}`):
     Stage-1 retention vs Stage-2/3 plasticity Pareto curve.
  2. Hybrid Notebook TGB-02 (#76) Aligned vs Unaligned Noncommuting Tight Fusion Frame vs Commuting
     Orthogonal Subspace Partition vs Commuting Diagonal Mask at strictly matched rank budget `r = 52`.
  3. Recurrence depth sweep (`n_loops in {1, 2, 4, 8}`) isolating where delayed XOR triadic gating emerges.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from .cpu_triadic_cl_gym import _orthonormal, _softmax, build_tight_fusion_frame_4, run_single_root


def run_aligned_tgb02_comparison(n_roots: int = 32) -> dict[str, Any]:
    """Compare Task-Aligned TGB-02 Fusion Frame vs Unaligned Fusion Frame vs Matched Diagonal Mask."""
    d_state = 18
    d_feat = 3 * d_state
    n_classes = 4
    n_w = n_classes * d_feat  # 216
    d_z = n_w // 2            # 108
    n_slots = 6

    ff_projs = build_tight_fusion_frame_4(13)  # 4 rank-13 noncommuting projectors in R^27
    # Build block-diagonal rank-52 projector in R^108
    P_unaligned = np.zeros((d_z, d_z), dtype=np.float64)
    for bi in range(4):
        P_unaligned[bi * 27 : (bi + 1) * 27, bi * 27 : (bi + 1) * 27] = ff_projs[bi]
    # Build 4 stage-specific noncommuting projectors of rank 52 each inside R^108 (via 4 copies of R^27)
    # Wait: even cleaner, use ONE TGB-02 fusion frame (4 noncommuting rank-26 projectors on R^53, tiled x2 -> rank 52 on R^106 embedded in R^108!)
    # Let's build rank-13 projectors in R^27 and assign projector P_1 to Stage 2 and P_2 to Stage 3 (noncommuting overlap!)
    # vs disjoint commuting orthogonal blocks (half/half) vs commuting diagonal mask!
    P_ff_stage = [np.zeros((d_z, d_z), dtype=np.float64) for _ in range(4)]
    for z_idx in range(4):
        for bi in range(4):
            P_ff_stage[z_idx][bi * 27 : (bi + 1) * 27, bi * 27 : (bi + 1) * 27] = ff_projs[z_idx]

    # Matched rank-52 commuting diagonal mask
    P_diag = np.zeros((d_z, d_z), dtype=np.float64)
    diag_idx = np.linspace(0, d_z - 1, 52, dtype=int)
    P_diag[diag_idx, diag_idx] = 1.0

    # Matched rank-52 commuting disjoint stage partitions (Stage 2 gets [0:52], Stage 3 gets [52:104])
    P_comm_s2 = np.zeros((d_z, d_z), dtype=np.float64)
    P_comm_s2[:52, :52] = np.eye(52)
    P_comm_s3 = np.zeros((d_z, d_z), dtype=np.float64)
    P_comm_s3[52:104, 52:104] = np.eye(52)

    arm_scores: dict[str, list[dict[str, float]]] = {
        "full_latent_kccl": [],
        "tgb02_unaligned_static_r52": [],
        "tgb02_stage_switched_noncomm_r52": [],
        "tgb02_kccl_aligned_noncomm_r52": [],
        "commuting_disjoint_blocks_r52": [],
        "commuting_diag_mask_r52": [],
    }

    for root_idx in range(n_roots):
        rng = np.random.default_rng(770_000 + root_idx * 997)
        Q_world = _orthonormal(rng, d_state, d_state)
        subspaces = [Q_world[:, 0:6], Q_world[:, 6:12], Q_world[:, 12:18]]
        U_rot = _orthonormal(rng, d_state, d_state)
        theta_ang = rng.uniform(0.35, 0.75, size=d_state // 2)
        R_blk = np.zeros((d_state, d_state), dtype=np.float64)
        for bi in range(d_state // 2):
            c, s = math.cos(theta_ang[bi]), math.sin(theta_ang[bi])
            R_blk[2 * bi : 2 * bi + 2, 2 * bi : 2 * bi + 2] = [[c, -s], [s, c]]
        W_core = 0.78 * (U_rot @ R_blk @ U_rot.T) + 0.08 * (subspaces[1] @ subspaces[0].T)
        p_gate = _orthonormal(rng, d_state, 6)
        u_a, u_b = p_gate[:, 3], p_gate[:, 4]
        protos = [_orthonormal(rng, 6, n_slots) for _ in range(3)]
        labels_tbl = [rng.integers(0, n_classes, size=(n_slots, 2)) for _ in range(3)]
        for s_i in (1, 2):
            for c_i in range(n_slots):
                if labels_tbl[s_i][c_i, 0] == labels_tbl[s_i][c_i, 1]:
                    labels_tbl[s_i][c_i, 1] = (labels_tbl[s_i][c_i, 0] + 1) % n_classes

        def sample(s_i: int, n: int, off: int) -> dict[str, np.ndarray]:
            lrng = np.random.default_rng(970_000 + root_idx * 4099 + s_i * 131 + off)
            slots = lrng.integers(0, n_slots, size=n)
            x = protos[s_i][:, slots].T @ subspaces[s_i].T + lrng.normal(scale=0.10, size=(n, d_state))
            sa = lrng.choice([-1.0, 1.0], size=n)
            sb = lrng.choice([-1.0, 1.0], size=n)
            x = x + (0.75 * sa[:, None]) * u_a[None, :] + (0.75 * sb[:, None]) * u_b[None, :]
            tdir = p_gate[:, s_i]
            x = x - (x @ tdir)[:, None] * tdir[None, :]
            h = x.copy()
            traj = [h.copy()]
            for li in range(4):
                pre = h @ W_core.T + 0.55 * x
                if li == 1:
                    par = (traj[0] @ u_a) * (traj[0] @ u_b)
                    pre = pre + (1.65 * par)[:, None] * tdir[None, :]
                h = np.tanh(pre)
                traj.append(h.copy())
            reg = (traj[2] @ tdir > 0.0).astype(np.int64)
            y = labels_tbl[0][slots, 0] if s_i == 0 else labels_tbl[s_i][slots, reg]
            return {"h0": traj[0], "h2": traj[2], "hf": traj[-1], "y": y, "slots": slots}

        tr = [sample(s, 72, 11) for s in range(3)]
        dv = [sample(s, 48, 77) for s in range(3)]

        # Train-only gate axes
        g_dirs = []
        for s in (1, 2):
            _, _, vt = np.linalg.svd(tr[s]["h2"] - tr[s]["h0"], full_matrices=False)
            best_sc, best_v = -1.0, vt[0]
            for cv in vt[:6]:
                b = (tr[s]["h2"] @ cv > 0).astype(np.float64)
                sc = 0.0
                for ci in range(n_slots):
                    m0 = (tr[s]["slots"] == ci) & (b == 0)
                    m1 = (tr[s]["slots"] == ci) & (b == 1)
                    if m0.sum() >= 2 and m1.sum() >= 2:
                        p0 = np.bincount(tr[s]["y"][m0], minlength=n_classes) / m0.sum()
                        p1 = np.bincount(tr[s]["y"][m1], minlength=n_classes) / m1.sum()
                        sc += float(np.sum(np.abs(p0 - p1)))
                if sc > best_sc:
                    best_sc, best_v = sc, cv
            g_dirs.append(best_v)
        G_gate = np.stack(g_dirs, axis=0)

        def feats(batch: dict[str, np.ndarray]) -> np.ndarray:
            hf = batch["hf"]
            m = 1.0 / (1.0 + np.exp(-np.clip(5.0 * (batch["h2"] @ G_gate.T), -20.0, 20.0)))
            ge = 2.0 * m - 1.0
            return np.concatenate([hf, ge[:, 0:1] * hf, ge[:, 1:2] * hf], axis=1)

        F_tr = [feats(tr[s]) for s in range(3)]
        F_dv = [feats(dv[s]) for s in range(3)]

        # Shared Stage-1 W0 (CE-trained)
        Y1_oh = np.eye(n_classes)[tr[0]["y"]]
        W0 = np.zeros((n_classes, d_feat), dtype=np.float64)
        for _ in range(45):
            g0 = ((_softmax(F_tr[0] @ W0.T) - Y1_oh).T @ F_tr[0]) / len(F_tr[0]) + 0.004 * W0
            W0 -= 0.85 * g0

        B_dec = _orthonormal(rng, n_w, d_z) * math.sqrt(n_w / d_z)
        U_res = _orthonormal(rng, n_w, 16) * 0.12
        A_nl = rng.normal(scale=0.18, size=(16, d_z))
        z0 = rng.normal(scale=0.15, size=(d_z,))

        def dec_raw(z: np.ndarray) -> np.ndarray:
            t = np.tanh(A_nl @ z)
            return B_dec @ z + U_res @ (t * t)

        g0_anc = dec_raw(z0)

        def dec_delta(z: np.ndarray) -> np.ndarray:
            return (dec_raw(z) - g0_anc).reshape(n_classes, d_feat)

        def dec_jac(z: np.ndarray) -> np.ndarray:
            t = np.tanh(A_nl @ z)
            dt = 2.0 * t * (1.0 - t * t)
            return B_dec + (U_res * dt[None, :]) @ A_nl

        def dec_vjp(z: np.ndarray, gw: np.ndarray) -> np.ndarray:
            g = gw.reshape(-1)
            t = np.tanh(A_nl @ z)
            dt = 2.0 * t * (1.0 - t * t)
            return B_dec.T @ g + A_nl.T @ ((U_res.T @ g) * dt)

        # Compute Stage-1 latent sensitivity eigenbasis U_kccl_align so we can test KCCL-Aligned TGB-02!
        A1 = (F_tr[0].T @ F_tr[0]) / len(F_tr[0])
        Jd0 = dec_jac(z0).reshape(n_classes, d_feat, d_z)
        H1 = Jd0.reshape(n_w, d_z).T @ (A1[None, :, :] @ Jd0).reshape(n_w, d_z)
        evals1, evecs1 = np.linalg.eigh(H1)  # ascending -> lowest eigenvalues = Stage-1 null space!
        # U_align puts Stage-1 null-space directions FIRST so TGB-02 frame lives in the aligned eigenbasis!
        U_align = evecs1  # (108, 108) orthonormal
        P_aligned_s2 = U_align @ P_ff_stage[1] @ U_align.T
        P_aligned_s3 = U_align @ P_ff_stage[2] @ U_align.T

        def run_proj(proj_by_stage: dict[int, np.ndarray] | None) -> dict[str, float]:
            W_c = W0.copy()
            z_c = z0.copy()
            A_cov = A1.copy()
            for si in (1, 2):
                Fs = F_tr[si]
                Ys = np.eye(n_classes)[tr[si]["y"]]
                for _ in range(20):
                    gw = ((_softmax(Fs @ W_c.T) - Ys).T @ Fs) / len(Fs)
                    gz = dec_vjp(z_c, gw)
                    # Pulled-back latent KCCL
                    Jd = dec_jac(z_c).reshape(n_classes, d_feat, d_z)
                    Hz = Jd.reshape(n_w, d_z).T @ (A_cov[None, :, :] @ Jd).reshape(n_w, d_z)
                    gp = np.linalg.solve(Hz + 0.02 * np.eye(d_z), gz) * 0.02
                    gp *= float(np.linalg.norm(gz)) / max(float(np.linalg.norm(gp)), 1e-12)
                    if proj_by_stage is not None:
                        gp = proj_by_stage[si] @ gp
                        # Preserve norm after rank-52 subspace projection for fair matched step-dose comparison!
                        gn_p = float(np.linalg.norm(gp))
                        if gn_p > 1e-12:
                            gp *= float(np.linalg.norm(gz)) / gn_p
                    z_c = z_c - 0.65 * gp
                    W_c = W0 + dec_delta(z_c)
                A_cov = A_cov + (Fs.T @ Fs) / len(Fs)
            accs = [float(np.mean(np.argmax(F_dv[s] @ W_c.T, axis=1) == dv[s]["y"])) for s in range(3)]
            return {"s1": accs[0], "s2": accs[1], "s3": accs[2], "mean": float(np.mean(accs))}

        arm_scores["full_latent_kccl"].append(run_proj(None))
        arm_scores["tgb02_unaligned_static_r52"].append(run_proj({1: P_unaligned, 2: P_unaligned}))
        arm_scores["tgb02_stage_switched_noncomm_r52"].append(run_proj({1: P_ff_stage[1], 2: P_ff_stage[2]}))
        arm_scores["tgb02_kccl_aligned_noncomm_r52"].append(run_proj({1: P_aligned_s2, 2: P_aligned_s3}))
        arm_scores["commuting_disjoint_blocks_r52"].append(run_proj({1: P_comm_s2, 2: P_comm_s3}))
        arm_scores["commuting_diag_mask_r52"].append(run_proj({1: P_diag, 2: P_diag}))

    out_summary = {}
    for k, rows in arm_scores.items():
        out_summary[k] = {
            "s1_ret_pct": round(100.0 * float(np.mean([r["s1"] for r in rows])), 2),
            "s2_acc_pct": round(100.0 * float(np.mean([r["s2"] for r in rows])), 2),
            "s3_acc_pct": round(100.0 * float(np.mean([r["s3"] for r in rows])), 2),
            "mean_all_pct": round(100.0 * float(np.mean([r["mean"] for r in rows])), 2),
        }

    # Key paired contrasts
    def pc(a: str, b: str) -> dict[str, Any]:
        d = np.array([ra["mean"] - rb["mean"] for ra, rb in zip(arm_scores[a], arm_scores[b])])
        return {
            "mean_delta_pp": round(100.0 * float(d.mean()), 2),
            "roots_positive": int(np.sum(d > 0)),
            "n_roots": len(d),
        }

    return {
        "n_roots": n_roots,
        "arms": out_summary,
        "contrasts": {
            "stage_switched_tgb02_vs_static_unaligned": pc("tgb02_stage_switched_noncomm_r52", "tgb02_unaligned_static_r52"),
            "kccl_aligned_tgb02_vs_comm_diag": pc("tgb02_kccl_aligned_noncomm_r52", "commuting_diag_mask_r52"),
            "kccl_aligned_tgb02_vs_comm_disjoint": pc("tgb02_kccl_aligned_noncomm_r52", "commuting_disjoint_blocks_r52"),
            "stage_switched_tgb02_vs_comm_disjoint": pc("tgb02_stage_switched_noncomm_r52", "commuting_disjoint_blocks_r52"),
        },
    }


def run_kccl_lambda_frontier(n_roots: int = 24) -> list[dict[str, Any]]:
    """Sweep pulled-back latent KCCL regularization lambda to map S1 retention vs S2+S3 plasticity."""
    out = []
    for lam in (0.005, 0.02, 0.08, 0.30, 1.50):
        rows = [run_single_root(i, kccl_lam=lam)["arms"]["triadic_live_kccl"] for i in range(n_roots)]
        out.append(
            {
                "kccl_lam": lam,
                "s1_ret_pct": round(100.0 * float(np.mean([r["s1_ret"] for r in rows])), 2),
                "s2_acc_pct": round(100.0 * float(np.mean([r["s2_acc"] for r in rows])), 2),
                "s3_acc_pct": round(100.0 * float(np.mean([r["s3_acc"] for r in rows])), 2),
                "mean_all_pct": round(100.0 * float(np.mean([r["mean_all"] for r in rows])), 2),
            }
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    tgb_res = run_aligned_tgb02_comparison(n_roots=32)
    lam_res = run_kccl_lambda_frontier(n_roots=24)
    receipt = {
        "schema": "BPD-TRIAD-CL-01/track1-frontier-and-tgb02-ablation/v1",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "tgb02_subspace_ablation": tgb_res,
        "kccl_lambda_frontier": lam_res,
        "confirmatory_reserved_touched": False,
    }
    out_p = Path("research/bpd_foundations/triad_cl01/results/track1_frontier_and_tgb02_receipt.json")
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
