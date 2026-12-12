"""DQC-LOOP-01 Section 3 (Conditional 7M TRM Lane): Native 7M Sudoku TRM Observability Atlas.

Runs on both locally provisioned SHA-verified 7M Sudoku TRMs (`gaoxin492`, `yagizdevre`) strictly
on CPU FP32 (2 host threads) using fresh, uniquely-solvable, collision-audited 9x9 Sudoku puzzles
(NEVER touching sealed ARG-03). Captures BOTH carried latent states `(z_H, z_L)` (99,328 floats/puzzle),
carried `input_embeddings`, Coda digit logits `(81, 9)`, and ACT `q_halt_logits`.

Labeled strictly as `evidence_tier: "native_7m_trm_fixed_checkpoint_conditional"`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research.bpd_foundations.theta02_functional.gyms import generate_fresh_9x9_sudoku_puzzles
from research.bpd_foundations.theta02_functional.hardware import DEFAULT_TRM_GAOXIN, DEFAULT_TRM_YAGIZ, sha256_file
from research.bpd_foundations.theta02_functional.models import load_sudoku_trm
from .gym import closure_errors, fit_closure, null_direction
from .native_adapters import (
    DQCResourceGuard,
    TRMSudokuAdapter,
    configure_cpu_first_determinism,
)

D_SWEEP = (1, 2, 4, 8, 16, 32, 64)
TRM_HORIZONS = (1, 2, 4, 8)


def _encode_9x9(puzzles: list[dict[str, str]], trm_mod: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    xs = [[1 if c in ".0" else int(c) + 1 for c in p["question"]] for p in puzzles]
    ys = [[int(ch) - 1 for ch in p["answer"]] for p in puzzles]
    return torch.tensor(xs, dtype=torch.long, device=device), torch.tensor(ys, dtype=torch.long, device=device)


def _exact_9x9(logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return (logits.argmax(dim=-1) == y_true).all(dim=-1)


def _dual_ridge_predict(Z_tr: torch.Tensor, Y_tr: torch.Tensor, Z_te: torch.Tensor, ridge: float = 1e-1) -> torch.Tensor:
    """Exact ridge regression via dual kernel trick (handles D=99,328 full-state oracle in milliseconds!)."""
    n = Z_tr.shape[0]
    Ztr1 = torch.cat([Z_tr, torch.ones(n, 1, dtype=Z_tr.dtype, device=Z_tr.device)], dim=1)
    Zte1 = torch.cat([Z_te, torch.ones(Z_te.shape[0], 1, dtype=Z_te.dtype, device=Z_te.device)], dim=1)
    if Ztr1.shape[1] <= n:
        gram = Ztr1.T @ Ztr1 + ridge * torch.eye(Ztr1.shape[1], dtype=Z_tr.dtype, device=Z_tr.device)
        W = torch.linalg.solve(gram, Ztr1.T @ Y_tr)
        return Zte1 @ W
    K_tr = Ztr1 @ Ztr1.T + ridge * torch.eye(n, dtype=Z_tr.dtype, device=Z_tr.device)
    alpha = torch.linalg.solve(K_tr, Y_tr)
    return (Zte1 @ Ztr1.T) @ alpha


def run_trm_atlas_for_checkpoint(
    name: str,
    ckpt_path: Path,
    theta02_root: Path,
    puzzles_fit: list[dict[str, str]],
    puzzles_query: list[dict[str, str]],
    seed: int,
    guard: DQCResourceGuard,
) -> dict[str, Any]:
    t0 = time.monotonic()
    dev = torch.device("cpu")
    sha = sha256_file(ckpt_path)
    model, trm_mod = load_sudoku_trm(ckpt_path, theta02_root, device="cpu")
    ad = TRMSudokuAdapter(model)

    x_if, y_if = _encode_9x9(puzzles_fit, trm_mod, dev)
    x_qu, y_qu = _encode_9x9(puzzles_query, trm_mod, dev)
    N_if, N_qu = x_if.shape[0], x_qu.shape[0]

    with torch.no_grad():
        zh0_if, zl0_if, emb_if = ad.prelude(x_if)
        st_if, lg_if, qh_if = ad.rollout_from(zh0_if, zl0_if, emb_if, max(TRM_HORIZONS))

        zh0_qu, zl0_qu, emb_qu = ad.prelude(x_qu)
        st_qu, lg_qu, qh_qu = ad.rollout_from(zh0_qu, zl0_qu, emb_qu, max(TRM_HORIZONS))

        clean_acc_by_T = {str(T): round(float(_exact_9x9(lg_qu[T], y_qu).float().mean().item()), 6) for T in TRM_HORIZONS}
        clean_cell_acc_by_T = {
            str(T): round(float((lg_qu[T].argmax(dim=-1) == y_qu).float().mean().item()), 6) for T in TRM_HORIZONS
        }
        q_halt_mean_by_T = {str(T): round(float(qh_qu[T].mean().item()), 6) for T in TRM_HORIZONS}

        # Pack full carry (z_H, z_L) across clean & mildly-perturbed pass-1 trajectories for observability atlas!
        C1_if = ad.pack_carry(*st_if[1])  # (N_if, 99328)
        C2_if = ad.pack_carry(*st_if[2])
        C1_qu = ad.pack_carry(*st_qu[1])
        C2_qu = ad.pack_carry(*st_qu[2])

        # Build mild unbiased rank-8 carry perturbation at ACT pass 1 (rel_norm = 0.05) to probe hidden-fiber sensitivity!
        gen = torch.Generator().manual_seed(seed + 1337)
        # Orthonormal random directions in 99,328-dim carry
        raw_d = torch.randn(8, ad.carry_flat_dim, generator=gen, dtype=torch.float32)
        B_d, _ = torch.linalg.qr(raw_d.T, mode="reduced")
        B_d = B_d.T  # (8, 99328)

        def _perturb_carry(C: torch.Tensor, s_seed: int, rel: float = 0.05) -> torch.Tensor:
            rng = np.random.default_rng(s_seed)
            c = torch.from_numpy(rng.choice([-1.0, 1.0], size=(C.shape[0], 8)).astype(np.float32))
            delta = c @ B_d
            delta = delta * ((rel * C.norm(dim=-1, keepdim=True)) / delta.norm(dim=-1, keepdim=True).clamp_min(1e-12))
            return C + delta

        C1_if_d = _perturb_carry(C1_if, seed + 11, rel=0.05)
        C1_qu_d = _perturb_carry(C1_qu, seed + 22, rel=0.05)
        zh1_if_d, zl1_if_d = ad.unpack_carry(C1_if_d)
        zh1_qu_d, zl1_qu_d = ad.unpack_carry(C1_qu_d)
        st_if_d, lg_if_d, _ = ad.rollout_from(zh1_if_d, zl1_if_d, emb_if, max(TRM_HORIZONS) - 1)
        st_qu_d, lg_qu_d, _ = ad.rollout_from(zh1_qu_d, zl1_qu_d, emb_qu, max(TRM_HORIZONS) - 1)
        C2_if_d = ad.pack_carry(*st_if_d[1])
        C2_qu_d = ad.pack_carry(*st_qu_d[1])

    guard.check(f"trm_{name}_rollouts", check_gpu=False)

    # FIT-only VJP directions for BPD carry observer on a subset of 12 fit puzzles (ACT step 1 -> 2, fast & exact!)
    n_vjp = min(12, N_if)
    vjp_vecs = []
    for i in range(n_vjp):
        zh_i = zh1_if_d[i : i + 1].detach().clone().requires_grad_(True)
        zl_i = zl1_if_d[i : i + 1].detach().clone().requires_grad_(True)
        zh_n, zl_n, _ = ad.act_step_differentiable(zh_i, zl_i, emb_if[i : i + 1])
        lg_n = ad.coda(zh_n)
        loss_i = F.cross_entropy(lg_n.reshape(-1, 9), y_if[i : i + 1].reshape(-1))
        gzh, gzl = torch.autograd.grad(loss_i, (zh_i, zl_i))
        g_flat = torch.cat([gzh.detach().reshape(-1), gzl.detach().reshape(-1)], dim=0)
        g_flat = g_flat / g_flat.norm().clamp_min(1e-12)
        vjp_vecs.append(g_flat)
    G_vjp = torch.stack(vjp_vecs, dim=0)  # (n_vjp, 99328)
    guard.check(f"trm_{name}_vjp", check_gpu=False)

    with torch.no_grad():
        # Stack clean + perturbed FIT samples for rich bases (N_stack = 2 * N_if)
        C_tr = torch.cat([C1_if, C1_if_d], dim=0)  # (2*N_if, 99328)
        C_tr_next = torch.cat([C2_if, C2_if_d], dim=0)
        C_te = torch.cat([C1_qu, C1_qu_d], dim=0)
        C_te_next = torch.cat([C2_qu, C2_qu_d], dim=0)

        Y_tr = torch.cat([lg_if[1].reshape(N_if, -1), lg_if_d[0].reshape(N_if, -1)], dim=0)  # (2*N_if, 729)
        Y_tr_next = torch.cat([lg_if[2].reshape(N_if, -1), lg_if_d[1].reshape(N_if, -1)], dim=0)
        Y_tr_prev = torch.cat([lg_if[0].reshape(N_if, -1), lg_if[0].reshape(N_if, -1)], dim=0)

        Y_te = torch.cat([lg_qu[1].reshape(N_qu, -1), lg_qu_d[0].reshape(N_qu, -1)], dim=0)
        Y_te_next = torch.cat([lg_qu[2].reshape(N_qu, -1), lg_qu_d[1].reshape(N_qu, -1)], dim=0)
        Y_te_prev = torch.cat([lg_qu[0].reshape(N_qu, -1), lg_qu[0].reshape(N_qu, -1)], dim=0)

        # Target evaluator at T = 8: final per-puzzle CE loss
        ce_tr = torch.cat([
            F.cross_entropy(lg_if[8].reshape(-1, 9), y_if.reshape(-1), reduction="none").reshape(N_if, 81).mean(-1, keepdim=True),
            F.cross_entropy(lg_if_d[-1].reshape(-1, 9), y_if.reshape(-1), reduction="none").reshape(N_if, 81).mean(-1, keepdim=True),
        ], dim=0).double()
        ce_te = torch.cat([
            F.cross_entropy(lg_qu[8].reshape(-1, 9), y_qu.reshape(-1), reduction="none").reshape(N_qu, 81).mean(-1, keepdim=True),
            F.cross_entropy(lg_qu_d[-1].reshape(-1, 9), y_qu.reshape(-1), reduction="none").reshape(N_qu, 81).mean(-1, keepdim=True),
        ], dim=0).double()

        # Fit bases strictly on FIT!
        C_mean = C_tr.mean(dim=0, keepdim=True)
        Y_mean = Y_tr.mean(dim=0, keepdim=True)
        Yp_mean = Y_tr_prev.mean(dim=0, keepdim=True)

        # Efficient thin SVD via dual Gram for 99,328-dim carry!
        Xc = C_tr - C_mean
        U_p, S_p, _ = torch.linalg.svd(Xc, full_matrices=False)
        nz_p = S_p > 1e-7
        V_pca = (Xc.T @ (U_p[:, nz_p] / S_p[nz_p].unsqueeze(0)))[:, :64].contiguous()  # (99328, <=64)

        # BPD carry basis: Gram-Schmidt VJP directions + disturbed-clean causal carry shifts!
        dC = (C1_if_d - C1_if)
        dC = dC / dC.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        bpd_rows = torch.cat([G_vjp, dC, Xc / Xc.norm(dim=-1, keepdim=True).clamp_min(1e-12)], dim=0)
        U_b, S_b, _ = torch.linalg.svd(bpd_rows, full_matrices=False)
        nz_b = S_b > 1e-7
        V_bpd = (bpd_rows.T @ (U_b[:, nz_b] / S_b[nz_b].unsqueeze(0)))[:, :64].contiguous()
        V_bpd, _ = torch.linalg.qr(V_bpd, mode="reduced")

        # Random orthonormal carry basis (99328, 64)
        gen_r = torch.Generator().manual_seed(seed + 7777)
        V_rand, _ = torch.linalg.qr(torch.randn(ad.carry_flat_dim, 64, generator=gen_r), mode="reduced")

        # Coda SVD bases (729, <=64)
        _, _, vh_y = torch.linalg.svd(Y_tr - Y_mean, full_matrices=False)
        V_coda = vh_y[:64].T.contiguous()
        _, _, vh_yp = torch.linalg.svd(Y_tr_prev - Yp_mean, full_matrices=False)
        V_coda_prev = vh_yp[:64].T.contiguous()

        def _proj(iface: str, d: int, C: torch.Tensor, Y: torch.Tensor, Yp: torch.Tensor) -> torch.Tensor:
            if iface == "full_state_oracle":
                return (C - C_mean).double()
            if iface == "bpd_carry":
                de = min(d, V_bpd.shape[1])
                return ((C - C_mean) @ V_bpd[:, :de]).double()
            if iface == "pca_carry":
                de = min(d, V_pca.shape[1])
                return ((C - C_mean) @ V_pca[:, :de]).double()
            if iface == "random_carry":
                de = min(d, V_rand.shape[1])
                return ((C - C_mean) @ V_rand[:, :de]).double()
            if iface == "coda_readout":
                de = min(d, V_coda.shape[1])
                return ((Y - Y_mean) @ V_coda[:, :de]).double()
            if iface == "coda_history":
                if d == 1:
                    return ((Y - Y_mean) @ V_coda[:, :1]).double()
                dh = min(d // 2, V_coda_prev.shape[1])
                dc = min(d - dh, V_coda.shape[1])
                return torch.cat([(Yp - Yp_mean) @ V_coda_prev[:, :dh], (Y - Y_mean) @ V_coda[:, :dc]], dim=1).double()
            raise ValueError(iface)

        dim_surface: list[dict[str, Any]] = []
        for iface in ("coda_readout", "coda_history", "bpd_carry", "pca_carry", "random_carry", "full_state_oracle"):
            d_list = (ad.carry_flat_dim,) if iface == "full_state_oracle" else D_SWEEP
            for d in d_list:
                Ztr1 = _proj(iface, d, C_tr, Y_tr, Y_tr_prev)
                Ztr2 = _proj(iface, d, C_tr_next, Y_tr_next, Y_tr)
                Zte1 = _proj(iface, d, C_te, Y_te, Y_te_prev)
                Zte2 = _proj(iface, d, C_te_next, Y_te_next, Y_te)

                ridge_v = 1e-1 if d >= 32 else 1e-2
                Zte2_pred = _dual_ridge_predict(Ztr1, Ztr2, Zte1, ridge=ridge_v)
                cl_err = (Zte2_pred - Zte2).norm(dim=-1)
                denom = float(Zte2.norm(dim=-1).mean().clamp_min(1e-8).item())
                eta_mean = float(cl_err.mean().item()) / denom
                eta_p95 = float(torch.quantile(cl_err, 0.95).item()) / denom

                ce_pred = _dual_ridge_predict(Ztr1, ce_tr, Zte1, ridge=1.0)
                eps_mae = float((ce_pred - ce_te).abs().mean().item())
                eps_rmse = float((ce_pred - ce_te).square().mean().sqrt().item())

                dim_surface.append({
                    "interface": iface,
                    "d_requested": d,
                    "d_effective": int(Ztr1.shape[1]),
                    "closure_eta_rel_mean": round(eta_mean, 6),
                    "closure_eta_rel_p95": round(eta_p95, 6),
                    "sufficiency_ce_mae_T8": round(eps_mae, 6),
                    "sufficiency_ce_rmse_T8": round(eps_rmse, 6),
                })

        # Nonlinear Coda null perturbation on single TRM puzzle (using exact linear lm_head nullspace on z_H + z_L!)
        zh_1 = st_qu[1][0][:1].detach()
        zl_1 = st_qu[1][1][:1].detach()
        emb_1 = emb_qu[:1].detach()
        # Exact nullspace of lm_head[:, 2:11] on z_H[:, puzzle_emb_len:, :] (and ANY z_L is 100% Coda-null at t=1!)
        W_lm = model.lm_head.weight.detach().float()[2:11, :]  # (9, 512)
        _, _, vh_lm = torch.linalg.svd(W_lm, full_matrices=False)
        P_null_zh = torch.eye(ad.h_dim) - vh_lm.T @ vh_lm
        gen_n = torch.Generator().manual_seed(seed + 4242)
        dzh_raw = torch.randn_like(zh_1)
        dzh_null = dzh_raw @ P_null_zh.T  # strictly orthogonal to digit_logits at t=1!
        dzl_null = torch.randn_like(zl_1)  # 100% invisible to Coda(z_H) at t=1!
        c1_norm = float(torch.cat([zh_1.reshape(-1), zl_1.reshape(-1)]).norm().item())
        d_full = torch.cat([dzh_null.reshape(-1), dzl_null.reshape(-1)])
        scale_n = 0.02 * c1_norm / float(d_full.norm().item())
        dzh_null = dzh_null * scale_n
        dzl_null = dzl_null * scale_n

        _, lg_b, qh_b = ad.rollout_from(zh_1, zl_1, emb_1, 7)
        _, lg_p, qh_p = ad.rollout_from(zh_1 + dzh_null, zl_1 + dzl_null, emb_1, 7)
        nl_gap_t1 = float((lg_p[0] - lg_b[0]).norm().item() / lg_b[0].norm().clamp_min(1e-12).item())
        nl_gap_t2 = float((lg_p[1] - lg_b[1]).norm().item() / lg_b[1].norm().clamp_min(1e-12).item())
        nl_gap_t8 = float((lg_p[-1] - lg_b[-1]).norm().item() / lg_b[-1].norm().clamp_min(1e-12).item())
        nl_audit = {
            "exact_coda_null_dose_rel_carry": 0.02,
            "coda_rel_gap_at_t1": nl_gap_t1,
            "coda_rel_gap_at_t2": round(nl_gap_t2, 6),
            "coda_rel_gap_at_t8": round(nl_gap_t8, 6),
            "leakage_amplification_t8_over_t1": round(nl_gap_t8 / max(nl_gap_t1, 1e-12), 2),
            "q_halt_shift_t8": round(float((qh_p[-1] - qh_b[-1]).abs().item()), 6),
        }

    # Matrix-free JVP finite-time expansion spectrum across ACT horizons T in {1, 2, 4, 8} (6 orthonormal carry dirs)
    jvp_spec: dict[str, Any] = {}
    n_jdirs = 6
    gen_j = torch.Generator().manual_seed(seed + 8888)
    Q_j, _ = torch.linalg.qr(torch.randn(ad.carry_flat_dim, n_jdirs, generator=gen_j), mode="reduced")
    resp_T: dict[int, list[torch.Tensor]] = {T: [] for T in TRM_HORIZONS}
    zh0_1, zl0_1 = st_qu[0][0][:1].detach(), st_qu[0][1][:1].detach()
    del st_if, st_qu, st_if_d, st_qu_d, C_tr, C_tr_next, C_te, C_te_next, V_bpd, V_pca, V_rand
    gc.collect()
    for j in range(n_jdirs):
        dzh_j, dzl_j = ad.unpack_carry(Q_j[:, j].unsqueeze(0))
        _, dy_all = ad.state_jvp(zh0_1, zl0_1, emb_1, dzh_j, dzl_j, n_steps=max(TRM_HORIZONS))
        for T in TRM_HORIZONS:
            resp_T[T].append(dy_all[T].detach().reshape(-1))
        del dy_all
        gc.collect()
    for T in TRM_HORIZONS:
        K_m = torch.stack(resp_T[T], dim=1).double()  # (729, 6)
        sv = torch.linalg.svdvals(K_m).cpu().numpy()
        p_s = (sv**2) / max(float((sv**2).sum()), 1e-24)
        eff_r = float(math.exp(-np.sum(p_s * np.log(np.maximum(p_s, 1e-30)))))
        jvp_spec[str(T)] = {
            "sigma_max": round(float(sv[0]), 6),
            "frob_norm": round(float(np.sqrt((sv**2).sum())), 6),
            "effective_rank": round(eff_r, 4),
            "singular_values": [round(float(x), 5) for x in sv],
        }
    guard.check(f"trm_{name}_done", check_gpu=False)

    return {
        "checkpoint_name": name,
        "checkpoint_sha256": sha,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "carry_flat_dim": ad.carry_flat_dim,
        "n_fit_puzzles": N_if,
        "n_query_puzzles": N_qu,
        "clean_exact_acc_by_T": clean_acc_by_T,
        "clean_cell_acc_by_T": clean_cell_acc_by_T,
        "q_halt_mean_by_T": q_halt_mean_by_T,
        "dim_surface_T8": dim_surface,
        "exact_coda_null_leakage_audit": nl_audit,
        "jvp_expansion_spectrum_by_T": jvp_spec,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--theta02-root", type=Path, required=True)
    p.add_argument("--n-fit", type=int, default=20)
    p.add_argument("--n-query", type=int, default=16)
    p.add_argument("--clues", type=int, default=30)
    args = p.parse_args()

    configure_cpu_first_determinism(2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    telem_p = args.out.parent / "trm_atlas_telemetry.jsonl"
    if telem_p.is_file():
        telem_p.unlink()
    guard = DQCResourceGuard(log_path=telem_p)
    guard.check("trm_atlas_start", check_gpu=False)

    puzzles = generate_fresh_9x9_sudoku_puzzles(
        n_puzzles=args.n_fit + args.n_query, clues=args.clues, seed=2026121299
    )
    p_fit = puzzles[: args.n_fit]
    p_qu = puzzles[args.n_fit :]
    assert len({p["question"] for p in puzzles}) == len(puzzles), "Duplicate 9x9 puzzle!"

    res_gaoxin = run_trm_atlas_for_checkpoint("gaoxin492", DEFAULT_TRM_GAOXIN, args.theta02_root, p_fit, p_qu, 202612121, guard)
    res_yagiz = run_trm_atlas_for_checkpoint("yagizdevre", DEFAULT_TRM_YAGIZ, args.theta02_root, p_fit, p_qu, 202612122, guard)

    receipt = {
        "schema": "DQC-LOOP-01/trm-7m-observability-atlas/v1",
        "evidence_tier": "native_7m_trm_fixed_checkpoint_conditional",
        "sealed_cohorts_touched": False,
        "confirmation_authorized": False,
        "puzzles_sha256": hashlib.sha256(json.dumps(puzzles, sort_keys=True).encode()).hexdigest(),
        "clues": args.clues,
        "n_fit_puzzles": args.n_fit,
        "n_query_puzzles": args.n_query,
        "checkpoints": {
            "gaoxin492": res_gaoxin,
            "yagizdevre": res_yagiz,
        },
        "telemetry": guard.summary(),
    }
    args.out.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": "OK",
        "out": str(args.out),
        "gaoxin_clean_T8": res_gaoxin["clean_exact_acc_by_T"]["8"],
        "gaoxin_null_leakage_t8": res_gaoxin["exact_coda_null_leakage_audit"]["coda_rel_gap_at_t8"],
        "yagiz_clean_T8": res_yagiz["clean_exact_acc_by_T"]["8"],
        "yagiz_null_leakage_t8": res_yagiz["exact_coda_null_leakage_audit"]["coda_rel_gap_at_t8"],
        "telemetry": guard.summary(),
    }, indent=2))


if __name__ == "__main__":
    main()
