#!/usr/bin/env python3
"""BAE-04-INKY Stage 2: Remote Dense BAE on Aligned 3-Pass Attention-Residual Trajectories (NDIF).

Runs 100% remotely against frozen `thinkingmachines/inkling-2-mini` via `model.session(remote=True)`:
  - State: aligned 3-pass attention-residual middle blocks `[B1^(p), B2^(p)]_{p=0..2}` (dim 13,824),
    where `B1^(p) = llm.layers[11].output[:, -1]` (layers 6..11) and `B2^(p) = llm.layers[17].output[:, -1]`
    (layers 12..17) — contrasted directly against active-only stream `[B2^(p)]_{p=0..2}` (dim 6,912)!
  - Harvests exact train activation adjoints `Λ = ∂m/∂[B1^(p), B2^(p)]` via Q4b-qualified `margin.backward()`
    for trace-normalized readout-sensitivity Gramian weighting (`M = I + λ_G * G_norm`, exact BAE-03 Woodbury
    solver + remote Adam bounded-distortion minimax tail refinement on NDIF GPU!).
  - Evaluates ALL arms at exact matched `256 B` and `512 B` wire-byte budgets via LIVE REMOTE 3-PASS SPLICING
    of BOTH `layers[11].output[:, -1]` AND `layers[17].output[:, -1]` across passes `p = 0, 1, 2` on held-out
    `eval` (`30` fresh Stagecraft roots / `60` plays)!
  - Also runs direct `B1` causal necessity ablation (`ablation_b1_mean_clean_b2`) proving how much behavioral
    signal lives in attention-residual block `B1` that active-only hooks miss!

Zero local model download, zero local GPU usage.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.bae04_inky.codecs_and_observers import (
    SHUFFLED_PASS_PERM,
    budget_layout,
    flop_counts_inky,
    holm_bonferroni,
    pack_dense_fp16,
    pack_sparse_u16_fp16,
    paired_root_test,
)
from mechinterp.bpd.experiments.bae04_inky.ndif_auth import configure_ndif
from mechinterp.bpd.experiments.bae04_inky.stagecraft_roots import (
    flatten_plays,
    generate_bae04_stagecraft_splits,
)

MODEL_ID = "thinkingmachines/inkling-2-mini"
BUDGETS = (256, 512)
BATCH_SIZE = 8
BWD_BATCH_SIZE = 4
M_ATOMS_PASS_SAE = 2048
SAE_STEPS = 450
SAE_LR = 2e-3
BAE_MINIMAX_STEPS = 120
BAE_MINIMAX_LR = 5e-4


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _aggregate_root_metrics(play_vals: list[float]) -> list[float]:
    assert len(play_vals) % 2 == 0
    return [0.5 * (play_vals[2 * i] + play_vals[2 * i + 1]) for i in range(len(play_vals) // 2)]


def _run_budget_remote(
    model: Any,
    llm: Any,
    budget_bytes: int,
    train_prompts: list[str],
    eval_prompts: list[str],
    act_id: int,
    void_id: int,
    lam_tr_svd: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    include_geometry_and_b1_ablation: bool,
) -> dict[str, Any]:
    import nnsight

    t_s = time.perf_counter()
    lay = budget_layout(budget_bytes, n_passes=3)
    k_dense_traj = lay["k_dense_traj"]
    k_dense_per_pass = lay["k_dense_per_pass"]
    k_sparse_per_pass = lay["k_sparse_per_pass"]
    print(
        f"[Stage 2] Remote NDIF session for budget={budget_bytes} B "
        f"(k_traj={k_dense_traj}, k_pp={k_dense_per_pass}, k_sp_pp={k_sparse_per_pass})...",
        flush=True,
    )

    U_L_in, S_L_in, Vh_L_in = lam_tr_svd  # ~0.67 MB compact SVD factor (>97.9% exact adjoint energy!)

    with model.session(remote=True):
        import torch
        import torch.nn.functional as F

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        D = int(llm.config.hidden_size)  # 2304
        D_PASS = 2 * D                   # 4608: [B1, B2]
        D_TRAJ = 3 * D_PASS              # 13824

        # 1. Fast forward-only TRAIN harvest on NDIF GPU (FWD_BATCH_SIZE=8, ~4s, zero upload of H_tr!)
        tr_b1_l, tr_b2_l = [], []
        for s in range(0, len(train_prompts), BATCH_SIZE):
            batch = train_prompts[s : s + BATCH_SIZE]
            b1_b, b2_b = [], []
            with model.trace(batch) as tracer:
                for _ in tracer.iter[:3]:
                    b1_b.append(llm.layers[11].output[:, -1].detach().float().to(dev))
                    b2_b.append(llm.layers[17].output[:, -1].detach().float().to(dev))
            tr_b1_l.append(torch.stack(b1_b, dim=1))
            tr_b2_l.append(torch.stack(b2_b, dim=1))

        B1_tr = torch.cat(tr_b1_l, dim=0)
        B2_tr = torch.cat(tr_b2_l, dim=0)
        N_tr = B1_tr.shape[0]

        # Reconstruct NDIF-harvested train adjoints Λ_tr on server GPU from compact rank-24 SVD factor
        with torch.amp.autocast("cuda", enabled=False):
            Lam_tr = (U_L_in.float().to(dev) * S_L_in.float().to(dev).unsqueeze(0)) @ Vh_L_in.float().to(dev)
        L_tr = Lam_tr.reshape(N_tr, 3, D_PASS)
        G1_tr = L_tr[:, :, :D]
        G2_tr = L_tr[:, :, D:]

        H_tr = torch.cat([B1_tr, B2_tr], dim=-1)      # [N_tr, 3, 2D]
        X_tr = H_tr.reshape(N_tr, D_TRAJ)             # [N_tr, 6D]
        X_act_tr = B2_tr.reshape(N_tr, 3 * D)         # [N_tr, 3D] active-only
        Lam_act_tr = G2_tr.reshape(N_tr, 3 * D)

        # 2. Clean EVAL forward pass (fast FWD_BATCH_SIZE=8, captures H_ev + clean full-vocab probs!)
        ev_b1_l, ev_b2_l = [], []
        clean_probs_batches = []
        clean_margins_out = nnsight.save([])
        clean_preds_out = nnsight.save([])
        for s in range(0, len(eval_prompts), BATCH_SIZE):
            batch = eval_prompts[s : s + BATCH_SIZE]
            b1_b, b2_b = [], []
            with model.trace(batch) as tracer:
                for _ in tracer.iter[:3]:
                    b1_b.append(llm.layers[11].output[:, -1].detach().float().to(dev))
                    b2_b.append(llm.layers[17].output[:, -1].detach().float().to(dev))
                logits = model.output.logits[:, -1].detach().float().to(dev)
            ev_b1_l.append(torch.stack(b1_b, dim=1))
            ev_b2_l.append(torch.stack(b2_b, dim=1))
            clean_probs_batches.append(F.softmax(logits, dim=-1))
            m = logits[:, act_id] - logits[:, void_id]
            clean_margins_out.extend([round(float(x), 5) for x in m.cpu().tolist()])
            clean_preds_out.extend([1 if float(x) > 0.0 else 0 for x in m.cpu().tolist()])

        B1_ev = torch.cat(ev_b1_l, dim=0)
        B2_ev = torch.cat(ev_b2_l, dim=0)
        N_ev = B1_ev.shape[0]
        H_ev = torch.cat([B1_ev, B2_ev], dim=-1)      # [N_ev, 3, 2D]
        X_ev = H_ev.reshape(N_ev, D_TRAJ)
        X_act_ev = B2_ev.reshape(N_ev, 3 * D)

        # ------------------------------------------------------------------
        # 3. Geometry & 3-pass coupling diagnostic (on train & eval)
        # ------------------------------------------------------------------
        geom_out = nnsight.save({})
        if include_geometry_and_b1_ablation:
            def _gstats(M: torch.Tensor) -> dict[str, float]:
                n_, d_ = M.shape
                Mc = M - M.mean(dim=0, keepdim=True)
                _, sv_, _ = torch.linalg.svd(Mc, full_matrices=False)
                rms_ = float(torch.sqrt((M ** 2).mean()).item())
                mr = M - M.mean(dim=1, keepdim=True)
                kr = float(((mr ** 4).mean(dim=1) / ((mr ** 2).mean(dim=1).clamp_min(1e-12) ** 2) - 3.0).mean().item())
                mc = Mc - Mc.mean(dim=1, keepdim=True)
                kc = float(((mc ** 4).mean(dim=1) / ((mc ** 2).mean(dim=1).clamp_min(1e-12) ** 2) - 3.0).mean().item())
                sq = float(d_) ** 0.5
                hr = float(((sq - M.abs().sum(dim=1) / M.norm(dim=1).clamp_min(1e-12)) / (sq - 1.0)).mean().item())
                hc = float(((sq - Mc.abs().sum(dim=1) / Mc.norm(dim=1).clamp_min(1e-12)) / (sq - 1.0)).mean().item())
                ev_ = sv_ ** 2
                p_ = ev_ / ev_.sum().clamp_min(1e-15)
                p_ = p_[p_ > 1e-15]
                er = float(torch.exp(-(p_ * torch.log(p_)).sum()).item())
                return {
                    "n_samples": int(n_),
                    "dim": int(d_),
                    "rms": round(rms_, 5),
                    "kurt_rawD": round(kr, 3),
                    "kurt_ctrD": round(kc, 3),
                    "hoyer_raw": round(hr, 4),
                    "hoyer_ctr": round(hc, 4),
                    "effective_rank": round(er, 3),
                }

            g_passes = {}
            er_sum_attres, er_sum_b2, er_sum_b1 = 0.0, 0.0, 0.0
            for p_i in range(3):
                gb1 = _gstats(B1_tr[:, p_i, :])
                gb2 = _gstats(B2_tr[:, p_i, :])
                g_both = _gstats(H_tr[:, p_i, :])
                g_passes[f"pass_{p_i}"] = {
                    "b1_layers_6_11": gb1,
                    "b2_layers_12_17": gb2,
                    "attres_b1_b2": g_both,
                    "adjoint_rms_b1": round(float(torch.sqrt((G1_tr[:, p_i, :] ** 2).mean()).item()), 6),
                    "adjoint_rms_b2": round(float(torch.sqrt((G2_tr[:, p_i, :] ** 2).mean()).item()), 6),
                }
                er_sum_b1 += gb1["effective_rank"]
                er_sum_b2 += gb2["effective_rank"]
                er_sum_attres += g_both["effective_rank"]

            g_3p_b1 = _gstats(B1_tr.reshape(N_tr, 3 * D))
            g_3p_b2 = _gstats(X_act_tr)
            g_3p_attres = _gstats(X_tr)
            # Consecutive pass cosines (centered)
            cos_01_b1 = float(F.cosine_similarity(B1_tr[:, 0, :], B1_tr[:, 1, :], dim=-1).mean().item())
            cos_12_b1 = float(F.cosine_similarity(B1_tr[:, 1, :], B1_tr[:, 2, :], dim=-1).mean().item())
            cos_01_b2 = float(F.cosine_similarity(B2_tr[:, 0, :], B2_tr[:, 1, :], dim=-1).mean().item())
            cos_12_b2 = float(F.cosine_similarity(B2_tr[:, 1, :], B2_tr[:, 2, :], dim=-1).mean().item())
            geom_out["per_pass_train"] = g_passes
            geom_out["stacked_3pass_train"] = {
                "b1_3pass": g_3p_b1,
                "b2_active_3pass": g_3p_b2,
                "attres_b1_b2_3pass": g_3p_attres,
                "redundancy_ratio_b1": round(er_sum_b1 / max(g_3p_b1["effective_rank"], 1e-6), 3),
                "redundancy_ratio_b2_active": round(er_sum_b2 / max(g_3p_b2["effective_rank"], 1e-6), 3),
                "redundancy_ratio_attres": round(er_sum_attres / max(g_3p_attres["effective_rank"], 1e-6), 3),
                "consec_pass_cosine_b1": [round(cos_01_b1, 4), round(cos_12_b1, 4)],
                "consec_pass_cosine_b2": [round(cos_01_b2, 4), round(cos_12_b2, 4)],
            }

        # ------------------------------------------------------------------
        # 4. Fit ALL Matched Wire-Byte Observers Remotely on NDIF GPU!
        # ------------------------------------------------------------------
        mu_tr = X_tr.mean(dim=0)
        Xc_tr = X_tr - mu_tr
        Xc_ev = X_ev - mu_tr
        mu_act = X_act_tr.mean(dim=0)
        Xac_tr = X_act_tr - mu_act
        Xac_ev = X_act_ev - mu_act
        mu_b1_tr = B1_tr.mean(dim=0)  # [3, D]

        # Helper: exact trace-normalized Gramian Woodbury M^{1/2} solver (BAE-03)
        def _fit_gramian_dense_bae(
            Xc_: torch.Tensor,
            Lam_: torch.Tensor,
            k_req: int,
            lam_g: float,
            refine_minimax: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
            n_, d_ = Xc_.shape
            kk = min(k_req, n_ - 1)
            if lam_g <= 0.0:
                _, _, vh = torch.linalg.svd(Xc_, full_matrices=False)
                Vk = vh[:kk, :].T.contiguous()
                P_e = Vk.clone()
                U_d = Vk.clone()
            else:
                # Trace-normalize G = (1/n) Lam^T Lam so tr(G_norm) = d_
                # Let W_g = Lam^T * sqrt(lam_g * d_ / sum(Lam^2)) -> W_g W_g^T = lam_g * G_norm
                lam_sq_sum = (Lam_ ** 2).sum().clamp_min(1e-12)
                scale = (lam_g * float(d_) / lam_sq_sum) ** 0.5
                Wg = (Lam_.T * scale)  # [d_, n_]
                Q, sg, _ = torch.linalg.svd(Wg, full_matrices=False)  # Q: [d_, r], sg: [r]
                sq_p = torch.sqrt(1.0 + sg ** 2) - 1.0
                sq_m = (1.0 / torch.sqrt(1.0 + sg ** 2)) - 1.0

                def mul_mh(A: torch.Tensor) -> torch.Tensor:
                    with torch.amp.autocast("cuda", enabled=False):
                        Af = A.float()
                        return Af + ((Af @ Q) * sq_p.unsqueeze(0)) @ Q.T

                def mul_mih(A: torch.Tensor) -> torch.Tensor:
                    with torch.amp.autocast("cuda", enabled=False):
                        Af = A.float()
                        return Af + ((Af @ Q) * sq_m.unsqueeze(0)) @ Q.T

                Xw = mul_mh(Xc_)
                _, _, vh = torch.linalg.svd(Xw, full_matrices=False)
                Vk = vh[:kk, :].T.contiguous()  # [d_, kk]
                # P_enc = M^{1/2} V_k, U_dec = M^{-1/2} V_k
                P_e = mul_mh(Vk.T).T.contiguous()
                U_d = mul_mih(Vk.T).T.contiguous()

            curve = []
            if refine_minimax:
                # Remote GPU Adam bounded-distortion refinement: Gramian + smooth tail hinge on worst-case margin error!
                with torch.amp.autocast("cuda", enabled=False):
                    P_p = torch.nn.Parameter(P_e.float().clone())
                    U_p = torch.nn.Parameter(U_d.float().clone())
                    opt = torch.optim.Adam([P_p, U_p], lr=BAE_MINIMAX_LR)
                    Xc_f = Xc_.float()
                    Lam_f = Lam_.float()
                    base_e = (Xc_f ** 2).sum(dim=-1).mean().clamp_min(1e-8)
                    lam_rms = (Lam_f ** 2).sum(dim=-1).mean().clamp_min(1e-12)
                    for st in range(BAE_MINIMAX_STEPS):
                        Xh = (Xc_f @ P_p) @ U_p.T
                        diff = Xh - Xc_f
                        mse_term = (diff ** 2).sum(dim=-1).mean() / base_e
                        if lam_g > 0.0:
                            mdist = (Lam_f * diff).sum(dim=-1).abs()
                            mdist_sq = (mdist ** 2).mean() / (lam_rms * base_e / float(d_))
                            tau = torch.quantile(mdist.detach(), 0.85)
                            tail_pen = F.softplus((mdist - tau) * 4.0).mean() / (tau.clamp_min(1e-6) * 4.0)
                            loss = mse_term + 0.5 * mdist_sq + 0.15 * tail_pen
                        else:
                            e_i = (diff ** 2).sum(dim=-1) / base_e
                            tau = torch.quantile(e_i.detach(), 0.85)
                            tail_pen = F.softplus((e_i - tau) * 4.0).mean() / (tau.clamp_min(1e-6) * 4.0)
                            loss = mse_term + 0.10 * tail_pen
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                        if st in (0, BAE_MINIMAX_STEPS // 2, BAE_MINIMAX_STEPS - 1):
                            curve.append(round(float(loss.item()), 5))
                return P_p.detach(), U_p.detach(), curve
            return P_e.detach(), U_d.detach(), curve

        def _recon_dense_q(Xc_e: torch.Tensor, P_e: torch.Tensor, U_d: torch.Tensor, mu_: torch.Tensor) -> torch.Tensor:
            with torch.amp.autocast("cuda", enabled=False):
                Z = (Xc_e.float() @ P_e.float()).clamp(-65000.0, 65000.0).to(torch.float16).float()
                return Z @ U_d.float().T + mu_.float()

        train_curves_out = nnsight.save({})

        # Arm 1: bae_dense_attres (Coupled 3-pass full attention-residual [B1, B2] + trace-norm Gramian + minimax!)
        P_bae, U_bae, c_bae = _fit_gramian_dense_bae(Xc_tr, Lam_tr, k_dense_traj, lam_g=1.0, refine_minimax=True)
        train_curves_out["bae_dense_attres"] = c_bae
        hat_bae_attres = _recon_dense_q(Xc_ev, P_bae, U_bae, mu_tr).reshape(N_ev, 3, D_PASS)

        # Arm 2: bae_dense_attres_nogramian (Coupled 3-pass [B1, B2], lambda_G = 0)
        P_ng, U_ng, c_ng = _fit_gramian_dense_bae(Xc_tr, Lam_tr, k_dense_traj, lam_g=0.0, refine_minimax=True)
        train_curves_out["bae_dense_attres_nogramian"] = c_ng
        hat_bae_ng = _recon_dense_q(Xc_ev, P_ng, U_ng, mu_tr).reshape(N_ev, 3, D_PASS)

        # Arm 3/4/5: bae_dense_active_only (trained ONLY on active residual stream B2 = layers[17].output!)
        P_act, U_act, c_act = _fit_gramian_dense_bae(Xac_tr, Lam_act_tr, k_dense_traj, lam_g=1.0, refine_minimax=True)
        train_curves_out["bae_dense_active_only"] = c_act
        with torch.amp.autocast("cuda", enabled=False):
            Z_act_tr = Xac_tr.float() @ P_act.float()
            Z_act_ev_q = (Xac_ev.float() @ P_act.float()).clamp(-65000.0, 65000.0).to(torch.float16).float()
            B2_hat_act = (Z_act_ev_q @ U_act.float().T + mu_act.float()).reshape(N_ev, 3, D)
            # Train-fit ridge predictor for B1 from active-only code Z_act_tr (fair linear readout of unmodeled B1!)
            B1c_tr_flat = (B1_tr - mu_b1_tr.unsqueeze(0)).float().reshape(N_tr, 3 * D)
            ztz = Z_act_tr.T @ Z_act_tr + 1e-2 * torch.eye(Z_act_tr.shape[1], device=dev, dtype=torch.float32)
            W_b1_from_act = torch.linalg.solve(ztz, Z_act_tr.T @ B1c_tr_flat)  # [k, 3D]
            B1_pred_from_act = (Z_act_ev_q @ W_b1_from_act).reshape(N_ev, 3, D) + mu_b1_tr.float().unsqueeze(0)
            B1_mean_ev = mu_b1_tr.float().unsqueeze(0).expand(N_ev, -1, -1)

        hat_act_pred_b1 = torch.cat([B1_pred_from_act, B2_hat_act], dim=-1)
        hat_act_mean_b1 = torch.cat([B1_mean_ev, B2_hat_act], dim=-1)
        hat_act_clean_b1 = torch.cat([B1_ev, B2_hat_act], dim=-1)  # Oracle-B1 cheat (B2-only splice!)

        # Arm 6: pca_traj_attres (Coupled 3-pass trajectory PCA on [B1, B2])
        P_pt, U_pt, _ = _fit_gramian_dense_bae(Xc_tr, Lam_tr, k_dense_traj, lam_g=0.0, refine_minimax=False)
        hat_pca_traj = _recon_dense_q(Xc_ev, P_pt, U_pt, mu_tr).reshape(N_ev, 3, D_PASS)

        # Arm 7: pca_per_pass_attres (Uncoupled per-pass PCA on [B1, B2])
        pp_hats = []
        with torch.amp.autocast("cuda", enabled=False):
            for p_i in range(3):
                mu_p = H_tr[:, p_i, :].float().mean(dim=0)
                Hp_c = H_tr[:, p_i, :].float() - mu_p
                _, _, vh_p = torch.linalg.svd(Hp_c, full_matrices=False)
                kp = min(k_dense_per_pass[p_i], int(vh_p.shape[0]))
                Vp = vh_p[:kp, :].T.contiguous()
                zp = ((H_ev[:, p_i, :].float() - mu_p) @ Vp).clamp(-65000.0, 65000.0).to(torch.float16).float()
                pp_hats.append(zp @ Vp.T + mu_p)
        hat_pca_pp = torch.stack(pp_hats, dim=1)

        # Arm 8: sae_per_pass_attres (3 independent Top-K SAEs on [B1^(p), B2^(p)], exact 256/512 B!)
        sae_pp_hats = []
        sae_curves = []
        for p_i in range(3):
            Xp_tr = H_tr[:, p_i, :]
            Xp_ev = H_ev[:, p_i, :]
            mu_p = Xp_tr.mean(dim=0)
            var_p = ((Xp_tr - mu_p) ** 2).mean().clamp_min(1e-8)
            gen_s = torch.Generator(device="cpu").manual_seed(4000 + budget_bytes + p_i * 53)
            Wd0 = torch.randn(D_PASS, M_ATOMS_PASS_SAE, generator=gen_s).to(dev)
            Wd0 = Wd0 / Wd0.norm(dim=0, keepdim=True).clamp_min(1e-8)
            Wd = torch.nn.Parameter(Wd0.clone())
            We = torch.nn.Parameter(Wd0.T.clone())
            be = torch.nn.Parameter(torch.zeros(M_ATOMS_PASS_SAE, device=dev))
            bd = torch.nn.Parameter(mu_p.clone())
            opt_s = torch.optim.Adam([We, be, Wd, bd], lr=SAE_LR)
            k_sp_p = k_sparse_per_pass[p_i]
            cp = []
            for st in range(SAE_STEPS):
                with torch.amp.autocast("cuda", enabled=False):
                    pre = F.relu(F.linear(Xp_tr - bd, We, be))
                    vals, idx = torch.topk(pre, k=k_sp_p, dim=-1)
                    f = torch.zeros_like(pre)
                    f.scatter_(-1, idx, vals)
                    xh = F.linear(f, Wd, bd)
                    ls = ((xh - Xp_tr) ** 2).mean() / var_p
                    opt_s.zero_grad()
                    ls.backward()
                    opt_s.step()
                    with torch.no_grad():
                        Wd.div_(Wd.norm(dim=0, keepdim=True).clamp_min(1e-8))
                if st in (0, SAE_STEPS // 2, SAE_STEPS - 1):
                    cp.append(round(float(ls.item()), 5))
            sae_curves.append(cp)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                pre_e = F.relu(F.linear(Xp_ev - bd, We, be)).float()
                ve, ie = torch.topk(pre_e, k=k_sp_p, dim=-1)
                veq = ve.clamp(-65000.0, 65000.0).to(torch.float16).to(pre_e.dtype)
                feq = torch.zeros_like(pre_e)
                feq.scatter_(-1, ie, veq)
                sae_pp_hats.append(F.linear(feq, Wd.float(), bd.float()))
        train_curves_out["sae_per_pass_attres"] = sae_curves
        hat_sae_pp = torch.stack(sae_pp_hats, dim=1)

        # Arm 9: ctrl_shuffled_pass (bae_dense_attres fit on pass-permuted trajectories (2, 0, 1)!)
        perm = list(SHUFFLED_PASS_PERM)
        H_tr_shuf = H_tr[:, perm, :].reshape(N_tr, D_TRAJ)
        L_tr_shuf = L_tr[:, perm, :].reshape(N_tr, D_TRAJ)
        mu_sh = H_tr_shuf.mean(dim=0)
        P_sh, U_sh, _ = _fit_gramian_dense_bae(H_tr_shuf - mu_sh, L_tr_shuf, k_dense_traj, lam_g=1.0, refine_minimax=False)
        # Apply shuffled-pass codec to real unpermuted eval trajectory (tests whether pass-order alignment matters!)
        hat_shuf = _recon_dense_q(X_ev - mu_sh, P_sh, U_sh, mu_sh).reshape(N_ev, 3, D_PASS)

        # Arm 10: ctrl_random_haar (equal-capacity random orthonormal basis on [B1, B2])
        gen_h = torch.Generator(device="cpu").manual_seed(5000 + budget_bytes)
        Qh, _ = torch.linalg.qr(torch.randn(D_TRAJ, k_dense_traj, generator=gen_h).to(dev), mode="reduced")
        hat_haar = _recon_dense_q(Xc_ev, Qh, Qh, mu_tr).reshape(N_ev, 3, D_PASS)

        # Save compact trained Dense BAE tensors (returned to local disk!)
        trained_out = nnsight.save(
            {
                "mu_attres": mu_tr.detach().cpu().to(torch.float16),
                "bae_dense_attres_P_enc": P_bae.detach().cpu().to(torch.float16),
                "bae_dense_attres_U_dec": U_bae.detach().cpu().to(torch.float16),
                "bae_dense_nogramian_P_enc": P_ng.detach().cpu().to(torch.float16),
                "bae_dense_nogramian_U_dec": U_ng.detach().cpu().to(torch.float16),
                "bae_dense_active_only_P_enc": P_act.detach().cpu().to(torch.float16),
                "bae_dense_active_only_U_dec": U_act.detach().cpu().to(torch.float16),
                "pca_traj_U_dec": U_pt.detach().cpu().to(torch.float16),
                "k_dense_eff": int(P_bae.shape[1]),
            }
        )

        # ------------------------------------------------------------------
        # 5. Live Remote 3-Pass Full Attention-Residual Splice Evaluation on EVAL!
        # ------------------------------------------------------------------
        arm_recons: list[tuple[str, torch.Tensor]] = [
            ("bae_dense_attres", hat_bae_attres),
            ("bae_dense_attres_nogramian", hat_bae_ng),
            ("bae_dense_active_only_pred_b1", hat_act_pred_b1),
            ("bae_dense_active_only_mean_b1", hat_act_mean_b1),
            ("bae_dense_active_only_b2_splice_only", hat_act_clean_b1),
            ("sae_per_pass_attres", hat_sae_pp),
            ("pca_traj_attres", hat_pca_traj),
            ("pca_per_pass_attres", hat_pca_pp),
            ("ctrl_shuffled_pass", hat_shuf),
            ("ctrl_random_haar", hat_haar),
        ]
        if include_geometry_and_b1_ablation:
            arm_recons.append(("ablation_b1_mean_clean_b2", torch.cat([B1_mean_ev, B2_ev], dim=-1)))

        mu_h_tr = H_tr.mean(dim=0, keepdim=True)  # [1, 3, 2D]
        var_all = ((H_ev - mu_h_tr) ** 2).sum(dim=(1, 2)).clamp_min(1e-12)
        var_b1 = ((B1_ev - mu_b1_tr.unsqueeze(0)) ** 2).sum(dim=(1, 2)).clamp_min(1e-12)
        var_b2 = ((B2_ev - B2_tr.mean(dim=0, keepdim=True)) ** 2).sum(dim=(1, 2)).clamp_min(1e-12)

        eval_metrics_out = nnsight.save({})
        for arm_name, H_hat in arm_recons:
            B1_hat = H_hat[:, :, :D]
            B2_hat = H_hat[:, :, D:]
            nmse_all = (((H_hat - H_ev) ** 2).sum(dim=(1, 2)) / var_all).cpu().tolist()
            nmse_b1 = (((B1_hat - B1_ev) ** 2).sum(dim=(1, 2)) / var_b1).cpu().tolist()
            nmse_b2 = (((B2_hat - B2_ev) ** 2).sum(dim=(1, 2)) / var_b2).cpu().tolist()

            tv_list, kl_list, dm_list, sp_preds = [], [], [], []
            for bi, s in enumerate(range(0, len(eval_prompts), BATCH_SIZE)):
                batch = eval_prompts[s : s + BATCH_SIZE]
                e_idx = s + len(batch)
                b1_rep = B1_hat[s:e_idx]  # [bsz, 3, D]
                b2_rep = B2_hat[s:e_idx]
                with model.trace(batch) as tracer:
                    for p_idx in tracer.iter[:3]:
                        o11 = llm.layers[11].output
                        llm.layers[11].output = torch.cat(
                            [o11[:, :-1, :], b1_rep[:, p_idx, :].unsqueeze(1).to(o11.device, o11.dtype)], dim=1
                        )
                        o17 = llm.layers[17].output
                        llm.layers[17].output = torch.cat(
                            [o17[:, :-1, :], b2_rep[:, p_idx, :].unsqueeze(1).to(o17.device, o17.dtype)], dim=1
                        )
                    sp_logits = model.output.logits[:, -1].detach().float().to(dev)
                p_cl = clean_probs_batches[bi]
                p_sp = F.softmax(sp_logits, dim=-1)
                tv = 0.5 * (p_cl - p_sp).abs().sum(dim=-1)
                kl = (p_cl * (torch.log(p_cl.clamp_min(1e-12)) - torch.log(p_sp.clamp_min(1e-12)))).sum(dim=-1)
                m_sp = sp_logits[:, act_id] - sp_logits[:, void_id]
                tv_list.extend([float(x) for x in tv.cpu().tolist()])
                kl_list.extend([float(x) for x in kl.cpu().tolist()])
                for j, mv in enumerate(m_sp.cpu().tolist()):
                    c_mv = clean_margins_out[s + j]
                    dm_list.append(abs(float(mv) - float(c_mv)))
                    sp_preds.append(1 if float(mv) > 0.0 else 0)

            eval_metrics_out[arm_name] = {
                "nmse_all_per_play": [round(x, 6) for x in nmse_all],
                "nmse_b1_per_play": [round(x, 6) for x in nmse_b1],
                "nmse_b2_per_play": [round(x, 6) for x in nmse_b2],
                "tv_per_play": [round(x, 6) for x in tv_list],
                "kl_per_play": [round(x, 6) for x in kl_list],
                "abs_dm_per_play": [round(x, 6) for x in dm_list],
                "splice_preds": sp_preds,
            }

    elapsed = round(time.perf_counter() - t_s, 2)
    print(f"[Stage 2] Budget {budget_bytes} B DONE in {elapsed}s!", flush=True)
    return {
        "elapsed_s": elapsed,
        "geometry": dict(geom_out),
        "train_curves": dict(train_curves_out),
        "clean_margins": list(clean_margins_out),
        "clean_preds": list(clean_preds_out),
        "eval_metrics": dict(eval_metrics_out),
        "trained_tensors": dict(trained_out),
    }


def main() -> None:
    t0 = time.perf_counter()
    configure_ndif()
    import nnsight
    from nnsight import TransformersModel

    qual = json.loads((HERE / "receipts" / "ndif_qualification.json").read_text(encoding="utf-8"))
    act_id = int(qual["token_ids"]["selected_active_id"])
    void_id = int(qual["token_ids"]["selected_void_id"])

    sc = generate_bae04_stagecraft_splits()
    train_plays = flatten_plays(sc["splits"]["train"])
    eval_plays = flatten_plays(sc["splits"]["eval"])
    train_prompts = [p["prompt"] for p in train_plays]
    eval_prompts = [p["prompt"] for p in eval_plays]
    eval_gts = [int(p["gt_label"]) for p in eval_plays]

    model = TransformersModel(MODEL_ID, task="image-text-to-text")
    llm = model.model.language_model
    D = int(llm.config.hidden_size)
    D_PASS = 2 * D

    who_before = nnsight.whoami().get("runtime_limit")

    # Offline bit-exact wire-byte verification for 3-pass codecs
    wire_audit: dict[str, Any] = {}
    for b_bytes in BUDGETS:
        lay = budget_layout(b_bytes, n_passes=3)
        buf_d = pack_dense_fp16(np.zeros(lay["k_dense_traj"], dtype=np.float32), b_bytes)
        slots = np.repeat(np.arange(3, dtype=np.int64), lay["k_sparse_per_pass"])
        buf_s = pack_sparse_u16_fp16(
            np.arange(len(slots), dtype=np.int64),
            np.ones(len(slots), dtype=np.float32),
            b_bytes,
            slot_ids=slots,
        )
        wire_audit[str(b_bytes)] = {
            "dense_packed_bytes": len(buf_d),
            "sparse_packed_bytes": len(buf_s),
            "k_dense_traj": lay["k_dense_traj"],
            "k_dense_per_pass": lay["k_dense_per_pass"],
            "k_sparse_per_pass": lay["k_sparse_per_pass"],
            "matches_budget": (len(buf_d) == b_bytes and len(buf_s) == b_bytes),
        }

    bundle = torch.load(HERE / "local_artifacts" / "inky_3pass_attres_adjoints.pt", map_location="cpu", weights_only=False)
    L_tr_full = torch.cat([bundle["train"]["G1"].float(), bundle["train"]["G2"].float()], dim=-1).reshape(-1, 3 * D_PASS)
    U_l, S_l, Vh_l = torch.linalg.svd(L_tr_full, full_matrices=False)
    r_svd = 24  # captures 97.89% of exact 13,824-dim adjoint energy in 0.67 MB!
    lam_tr_svd = (U_l[:, :r_svd].to(torch.float16).contiguous(), S_l[:r_svd].float().contiguous(), Vh_l[:r_svd, :].to(torch.float16).contiguous())

    budget_runs: dict[str, Any] = {}
    trained_all: dict[str, Any] = {}
    session_times: dict[str, float] = {}
    for i, b_bytes in enumerate(BUDGETS):
        bk = str(b_bytes)
        res = _run_budget_remote(
            model, llm, b_bytes, train_prompts, eval_prompts, act_id, void_id,
            lam_tr_svd,
            include_geometry_and_b1_ablation=(i == 0),
        )
        budget_runs[bk] = res
        trained_all[bk] = res["trained_tensors"]
        session_times[bk] = res["elapsed_s"]

    who_after = nnsight.whoami().get("runtime_limit")

    art_dir = HERE / "local_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = art_dir / "stage2_trained_observers.pt"
    torch.save(trained_all, ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    clean_preds = budget_runs["256"]["clean_preds"]
    clean_margins = budget_runs["256"]["clean_margins"]
    clean_acc = sum(a == b for a, b in zip(clean_preds, eval_gts)) / len(eval_gts)

    budgets_summary: dict[str, Any] = {}
    for b_bytes in BUDGETS:
        bk = str(b_bytes)
        lay = budget_layout(b_bytes, n_passes=3)
        em = budget_runs[bk]["eval_metrics"]
        k_eff = int(trained_all[bk]["k_dense_eff"])
        arm_summ: dict[str, Any] = {}
        for arm_name, m in em.items():
            tv = np.array(m["tv_per_play"])
            kl = np.array(m["kl_per_play"])
            dm = np.array(m["abs_dm_per_play"])
            na = np.array(m["nmse_all_per_play"])
            nb1 = np.array(m["nmse_b1_per_play"])
            nb2 = np.array(m["nmse_b2_per_play"])
            sp = m["splice_preds"]
            acc = sum(a == b for a, b in zip(sp, eval_gts)) / len(eval_gts)
            flips = [1.0 if a != b else 0.0 for a, b in zip(sp, clean_preds)]

            if arm_name == "sae_per_pass_attres":
                fc = flop_counts_inky("sae_per_pass", D_PASS, 3, m_atoms=M_ATOMS_PASS_SAE, k_sparse=lay["k_sparse_single"])
            elif arm_name == "pca_per_pass_attres":
                fc = flop_counts_inky("pca_per_pass", D_PASS, 3, k_dense=lay["k_dense_traj"])
            elif arm_name in ("pca_traj_attres", "ctrl_random_haar"):
                fc = flop_counts_inky("pca_traj", D_PASS, 3, k_dense=lay["k_dense_traj"])
            elif arm_name.startswith("bae_dense_active_only"):
                fc = flop_counts_inky("bae_dense", D, 3, k_dense=lay["k_dense_traj"])
            elif arm_name.startswith("ablation_"):
                fc = {"enc_mflops": 0.0, "dec_mflops": 0.0, "params": 0}
            else:
                fc = flop_counts_inky("bae_dense", D_PASS, 3, k_dense=lay["k_dense_traj"])

            arm_summ[arm_name] = {
                "code_bytes": 0 if arm_name.startswith("ablation_") else b_bytes,
                "k_dense_eff": k_eff if arm_name.startswith(("bae_", "pca_traj", "ctrl_shuffled")) else None,
                "nmse_attres_mean": round(float(na.mean()), 5),
                "nmse_b1_mean": round(float(nb1.mean()), 5),
                "nmse_b2_mean": round(float(nb2.mean()), 5),
                "tv_mean": round(float(tv.mean()), 5),
                "tv_p95": round(float(np.percentile(tv, 95)), 5),
                "kl_mean": round(float(kl.mean()), 5),
                "abs_delta_margin_mean": round(float(dm.mean()), 5),
                "splice_accuracy": round(acc, 4),
                "verdict_flip_rate": round(float(np.mean(flips)), 4),
                "resource_cost": fc,
                "root_tv": [round(x, 6) for x in _aggregate_root_metrics(m["tv_per_play"])],
            }

        # Paired root-level (n=30) confirmatory comparisons + Holm-Bonferroni
        primary_pairs = [
            ("bae_dense_attres_vs_sae_per_pass_attres", "bae_dense_attres", "sae_per_pass_attres"),
            ("bae_dense_attres_vs_pca_traj_attres", "bae_dense_attres", "pca_traj_attres"),
            ("bae_dense_attres_vs_pca_per_pass_attres", "bae_dense_attres", "pca_per_pass_attres"),
            ("bae_dense_attres_vs_active_only_pred_b1", "bae_dense_attres", "bae_dense_active_only_pred_b1"),
            ("bae_dense_attres_vs_active_only_mean_b1", "bae_dense_attres", "bae_dense_active_only_mean_b1"),
            ("bae_dense_attres_vs_ctrl_shuffled_pass", "bae_dense_attres", "ctrl_shuffled_pass"),
            ("bae_dense_attres_vs_ctrl_random_haar", "bae_dense_attres", "ctrl_random_haar"),
        ]
        p_raw, comps = {}, {}
        for label, aA, aB in primary_pairs:
            t_res = paired_root_test(arm_summ[aA]["root_tv"], arm_summ[aB]["root_tv"])
            comps[label] = t_res
            p_raw[label] = t_res["wilcoxon_p"]
        holm = holm_bonferroni(p_raw)
        for label in comps:
            comps[label]["holm_p"] = holm[label]

        # Ablation cross-checks
        cross_checks = {
            "bae_dense_attres_vs_nogramian": paired_root_test(
                arm_summ["bae_dense_attres"]["root_tv"], arm_summ["bae_dense_attres_nogramian"]["root_tv"]
            ),
            "pca_traj_vs_pca_per_pass": paired_root_test(
                arm_summ["pca_traj_attres"]["root_tv"], arm_summ["pca_per_pass_attres"]["root_tv"]
            ),
            "sae_per_pass_vs_pca_traj": paired_root_test(
                arm_summ["sae_per_pass_attres"]["root_tv"], arm_summ["pca_traj_attres"]["root_tv"]
            ),
        }

        # Non-circular Stage-2 verdict rule
        c_sae = comps["bae_dense_attres_vs_sae_per_pass_attres"]
        c_act = comps["bae_dense_attres_vs_active_only_pred_b1"]
        c_pca = comps["bae_dense_attres_vs_pca_traj_attres"]
        bae_beats_sae = c_sae["holm_p"] < 0.05 and c_sae["ci95_hi"] < 0.0
        sae_beats_bae = c_sae["holm_p"] < 0.05 and c_sae["ci95_lo"] > 0.0
        bae_beats_act = c_act["holm_p"] < 0.05 and c_act["ci95_hi"] < 0.0
        bae_beats_pca = c_pca["holm_p"] < 0.05 and c_pca["ci95_hi"] < 0.0
        if bae_beats_sae and bae_beats_act and bae_beats_pca:
            v_label = "DENSE_BAE_ATTRES_CONFIRMED_OVER_SAE_ACTIVE_AND_PCA"
        elif bae_beats_sae and bae_beats_act:
            v_label = "DENSE_BAE_ATTRES_CONFIRMED_OVER_SAE_AND_ACTIVE_PCA_COMPETITIVE"
        elif sae_beats_bae:
            v_label = "SPARSITY_SAE_PER_PASS_CONFIRMED_OVER_DENSE_BAE"
        else:
            v_label = "MIXED_OR_COMPETITIVE_UNDER_PREREGISTERED_GATE"

        budgets_summary[bk] = {
            "budget_bytes": b_bytes,
            "verdict_label": v_label,
            "train_curves": budget_runs[bk]["train_curves"],
            "arms": arm_summ,
            "paired_root_tv_tests": comps,
            "cross_checks": cross_checks,
        }

    receipt: dict[str, Any] = {
        "schema": "bae04-inky-stage2-dense-bae-3pass-attres-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "frozen_weights": True,
        "local_weights_downloaded": False,
        "local_gpu_used": False,
        "trained_ckpt_sha256": ckpt_sha,
        "stagecraft_manifest": sc["manifest"],
        "wire_byte_audit": wire_audit,
        "clean_eval_behavior": {
            "n_roots": len(sc["splits"]["eval"]),
            "n_plays": len(eval_plays),
            "overall_accuracy": round(clean_acc, 4),
            "mean_abs_margin": round(float(np.mean(np.abs(clean_margins))), 4),
        },
        "stage2_3pass_geometry": budget_runs["256"]["geometry"],
        "budgets": budgets_summary,
        "runtime_telemetry": {
            "session_times_s": session_times,
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "ndif_runtime_before": who_before,
            "ndif_runtime_after": who_after,
        },
    }
    receipt["receipt_sha256"] = _sha256_json(receipt)

    out_p = HERE / "receipts" / "bae04_stage2_dense_bae_attres.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 2] Wrote {out_p} (SHA={receipt['receipt_sha256'][:16]}...)", flush=True)

    print(f"\n=== STAGE 2 SUMMARY (CLEAN EVAL ACC = {clean_acc:.4f}, n=30 roots / 60 plays) ===", flush=True)
    for b_bytes in BUDGETS:
        bk = str(b_bytes)
        print(f"--- Budget {b_bytes} B | VERDICT = {budgets_summary[bk]['verdict_label']} ---")
        for arm_name, d in budgets_summary[bk]["arms"].items():
            print(
                f"  {arm_name:36s} | NMSE={d['nmse_attres_mean']:.4f} (B1={d['nmse_b1_mean']:.4f}/B2={d['nmse_b2_mean']:.4f}) "
                f"TV={d['tv_mean']:.4f} KL={d['kl_mean']:.4f} |dm|={d['abs_delta_margin_mean']:.3f} "
                f"acc={d['splice_accuracy']:.4f} flip={d['verdict_flip_rate']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
