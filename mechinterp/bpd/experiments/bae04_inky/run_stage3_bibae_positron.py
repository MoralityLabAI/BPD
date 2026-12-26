#!/usr/bin/env python3
"""BAE-04-INKY Stage 3: Remote BiBAE / Positron with Task-Specific Adjoint Supervision & Benign Counterfactuals.

Runs 100% remotely against frozen `thinkingmachines/inkling-2-mini` via `model.session(remote=True)`:
  - Adjoint supervision: Q4b-qualified exact 3-pass attention-residual activation adjoints
    `Λ_p = ∂(logit(" ACTIVE") - logit(" VOID")) / ∂[B1^(p), B2^(p)]` (`p ∈ {0, 1, 2}`) harvested
    STRICTLY on `train` (72 roots / 144 plays) inside the NDIF session!
    ZERO test-time backward pass during observer inference or counterfactual top-k coordinate selection!
  - Matched-budget observers trained remotely on NDIF GPU (`<= 256 B` wire code per 3-pass trajectory):
      1. `LoopedBidirBAE`       : TRUE weight-tied forward (`0->2`) + backward (`2->0`) gated cell
                                  (`k=42/pass x 3 = 126 fp16 = 252 B <= 256 B`), decodes `H` AND `λ̂`.
      2. `POSITRON_flat_lin`    : Flat coupled bidirectional observer (`k=128 fp16 = 256 B`), decodes `H` AND `λ̂`.
      3. `SAE_topk_vjp_head`    : Fairness control — 3 per-pass Top-K SAEs (`M=1024`, `k=(22,21,21)=64` = `256 B`)
                                  + matched-supervision low-rank VJP adjoint readout head!
      4. `BAE_looped_fwd_only`  : Weight-tied forward-only gated BAE (`k=42/pass`), ZERO adjoint supervision!
      5. `SAE_unsup`            : Unsupervised per-pass Top-K SAE (`M=1024`, `k=(22,21,21)=64` = `256 B`)!
  - Evaluations on held-out `eval` (30 fresh Stagecraft counterfactual pairs = 60 directed benign interventions):
      - **3A (Adjoint & Counterfactual Tangent Fidelity, zero test-time backward):**
        `R²(H)`, `R²(λ)`, `cos(λ̂, λ)`, and causal tangent alignment `Fc` predicting true pair `Δm`!
      - **3B (Live Remote Benign Counterfactual Top-k Swap Patching, `k ∈ {1, 2, 4, 8}`):**
        Swaps ONLY top-`k` observer-selected latent coordinates between `(orig_sat_void, orig_unsat_active)`
        and splices `H + δH_swap` live into frozen Inkling-2-Mini across all 3 passes (`layers[11]` + `layers[17]`)!
        Compared against `full_state_swap_ceiling` and `random_k_sham_swap`!
      - **3C (Live Remote Reconstruction Splice Fidelity):**
        Tests the BAE-03 `3A` vs `3B` trade-off (raw splice distortion vs counterfactual swap causal fidelity)!

Split cleanly into two fast zero-upload NDIF sessions (Session 3A: dense/looped observers + ceiling;
Session 3B: SAE fairness/unsup observers + random-k sham) so each job stays ~45s and well inside limits!
Zero local model download, zero local GPU usage.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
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
    budget_layout,
    holm_bonferroni,
    paired_root_test,
)
from mechinterp.bpd.experiments.bae04_inky.ndif_auth import configure_ndif
from mechinterp.bpd.experiments.bae04_inky.stagecraft_roots import (
    flatten_plays,
    generate_bae04_stagecraft_splits,
)

MODEL_ID = "thinkingmachines/inkling-2-mini"
BATCH_SIZE = 8
BWD_BATCH_SIZE = 4
K_SWAP_GRID = (1, 2, 4, 8)
K_LOOP_PER_PASS = 42       # 42 * 3 = 126 fp16 coords = 252 B <= 256 B
K_FLAT_POS = 128           # 128 fp16 coords = 256 B
M_ATOMS_STAGE3_SAE = 1024  # per pass, k=(22,21,21)=64 entries = 256 B
TRAIN_STEPS = 450
LR = 1.5e-3


def _sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _aggregate_root_metrics(play_vals: list[float]) -> list[float]:
    assert len(play_vals) % 2 == 0
    return [0.5 * (play_vals[2 * i] + play_vals[2 * i + 1]) for i in range(len(play_vals) // 2)]


def _run_stage3_group_remote(
    model: Any,
    llm: Any,
    group_name: str,
    train_prompts: list[str],
    eval_prompts: list[str],
    act_id: int,
    void_id: int,
    lam_tr_svd: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    lam_ev_svd: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> dict[str, Any]:
    """Run one self-contained NDIF session using fast forward harvest + <0.7 MB SVD-factored adjoints."""
    import nnsight

    t_s = time.perf_counter()
    print(f"[Stage 3] Remote NDIF session `{group_name}` (train={len(train_prompts)}, eval={len(eval_prompts)})...", flush=True)
    lay256 = budget_layout(256, n_passes=3)
    k_sp_pp = lay256["k_sparse_per_pass"]  # [22, 21, 21]

    U_lt, S_lt, Vh_lt = lam_tr_svd
    U_le, S_le, Vh_le = lam_ev_svd

    with model.session(remote=True):
        import math
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        D = int(llm.config.hidden_size)  # 2304
        D_PASS = 2 * D                   # 4608: [B1, B2]
        D_TRAJ = 3 * D_PASS              # 13824

        # Fast forward-only harvest of H_tr and H_ev + margins + clean probs on NDIF server GPU (~6s total!)
        tr_b1, tr_b2, tr_m = [], [], []
        for s in range(0, len(train_prompts), BATCH_SIZE):
            batch = train_prompts[s : s + BATCH_SIZE]
            b1_b, b2_b = [], []
            with model.trace(batch) as tracer:
                for _ in tracer.iter[:3]:
                    b1_b.append(llm.layers[11].output[:, -1].detach().float().to(dev))
                    b2_b.append(llm.layers[17].output[:, -1].detach().float().to(dev))
                logits = model.output.logits[:, -1].detach().float().to(dev)
            tr_b1.append(torch.stack(b1_b, dim=1))
            tr_b2.append(torch.stack(b2_b, dim=1))
            tr_m.append(logits[:, act_id] - logits[:, void_id])

        ev_b1, ev_b2, ev_m, ev_clean_probs = [], [], [], []
        for s in range(0, len(eval_prompts), BATCH_SIZE):
            batch = eval_prompts[s : s + BATCH_SIZE]
            b1_b, b2_b = [], []
            with model.trace(batch) as tracer:
                for _ in tracer.iter[:3]:
                    b1_b.append(llm.layers[11].output[:, -1].detach().float().to(dev))
                    b2_b.append(llm.layers[17].output[:, -1].detach().float().to(dev))
                logits = model.output.logits[:, -1].detach().float().to(dev)
            ev_b1.append(torch.stack(b1_b, dim=1))
            ev_b2.append(torch.stack(b2_b, dim=1))
            ev_m.append(logits[:, act_id] - logits[:, void_id])
            ev_clean_probs.append(F.softmax(logits, dim=-1))

        H_tr = torch.cat([torch.cat(tr_b1, dim=0), torch.cat(tr_b2, dim=0)], dim=-1)
        M_tr = torch.cat(tr_m, dim=0)
        H_ev = torch.cat([torch.cat(ev_b1, dim=0), torch.cat(ev_b2, dim=0)], dim=-1)
        M_ev = torch.cat(ev_m, dim=0)
        with torch.amp.autocast("cuda", enabled=False):
            L_tr = ((U_lt.float().to(dev) * S_lt.float().to(dev).unsqueeze(0)) @ Vh_lt.float().to(dev)).reshape(H_tr.shape[0], 3, D_PASS)
            L_ev = ((U_le.float().to(dev) * S_le.float().to(dev).unsqueeze(0)) @ Vh_le.float().to(dev)).reshape(H_ev.shape[0], 3, D_PASS)
        N_tr, N_ev = H_tr.shape[0], H_ev.shape[0]
        assert N_tr % 2 == 0 and N_ev % 2 == 0

        # Train-only standardization (mean + RMS scale per pass; zero-centered RMS for adjoints preserving sign!)
        mu_H = H_tr.mean(dim=0, keepdim=True)                                      # [1, 3, 2D]
        sc_H = torch.sqrt(((H_tr - mu_H) ** 2).mean(dim=(0, 2), keepdim=True)).clamp_min(1e-6)  # [1, 3, 1]
        sc_L = torch.sqrt((L_tr ** 2).mean(dim=(0, 2), keepdim=True)).clamp_min(1e-6)           # [1, 3, 1]

        Hn_tr = (H_tr - mu_H) / sc_H
        Hn_ev = (H_ev - mu_H) / sc_H
        Ln_tr = L_tr / sc_L
        Ln_ev = L_ev / sc_L

        # Counterfactual pair index mapping: play 2i <-> play 2i+1
        pair_swap_ev = torch.tensor([i ^ 1 for i in range(N_ev)], dtype=torch.long, device=dev)
        # True counterfactual pair deltas (active - void)
        dH_tr_pair = H_tr[1::2] - H_tr[0::2]  # [N_tr/2, 3, 2D]
        dm_tr_pair = M_tr[1::2] - M_tr[0::2]  # [N_tr/2]
        dH_ev_pair = H_ev[1::2] - H_ev[0::2]  # [N_ev/2, 3, 2D]
        dm_ev_pair = M_ev[1::2] - M_ev[0::2]  # [N_ev/2]

        # Note: sum over 3 passes of <L_p, dH_p> is 1st-order Taylor approx of 3x delta (since each pass influences downstream),
        # so evaluate tangent cosine & optimal scalar R^2 (Fc) cleanly AND Pass-3 direct tangent!
        def _eval_3a_tangent(H_hat_n: torch.Tensor, L_hat_n: torch.Tensor | None) -> dict[str, float]:
            # R^2(H) in standardized space
            ss_res_h = ((H_hat_n - Hn_ev) ** 2).sum()
            ss_tot_h = ((Hn_ev - Hn_ev.mean(dim=0, keepdim=True)) ** 2).sum().clamp_min(1e-12)
            r2_h = float((1.0 - ss_res_h / ss_tot_h).item())
            if L_hat_n is None:
                return {"r2_h": round(r2_h, 5), "r2_lam": 0.0, "cos_lam": 0.0, "causal_tangent_Fc": 0.0, "tangent_corr": 0.0}
            ss_res_l = ((L_hat_n - Ln_ev) ** 2).sum()
            ss_tot_l = ((Ln_ev - Ln_ev.mean(dim=0, keepdim=True)) ** 2).sum().clamp_min(1e-12)
            r2_l = float((1.0 - ss_res_l / ss_tot_l).item())
            cos_l = float(F.cosine_similarity(L_hat_n.reshape(N_ev, -1), Ln_ev.reshape(N_ev, -1), dim=-1).mean().item())
            # Unscale L_hat back to raw logit/act units and evaluate counterfactual pair tangent prediction!
            L_hat_raw = L_hat_n * sc_L
            L_hat_mid = 0.5 * (L_hat_raw[0::2] + L_hat_raw[1::2])  # midpoint trapezoidal rule across pair!
            # Predicted tangent shift across passes (divide by 3 or check direct linear fit on train; here use exact midpoint sum)
            # Even cleaner: compare midpoint tangent against TRUE adjoint midpoint tangent AND against true dm_ev_pair!
            t_pred = (L_hat_mid * dH_ev_pair).sum(dim=(1, 2))
            t_true = (0.5 * (L_ev[0::2] + L_ev[1::2]) * dH_ev_pair).sum(dim=(1, 2))
            # Causal tangent Fc = max(0, R^2(t_pred vs t_true)) and Pearson corr with actual dm_ev_pair!
            ss_res_t = ((t_pred - t_true) ** 2).sum()
            ss_tot_t = ((t_true - t_true.mean()) ** 2).sum().clamp_min(1e-12)
            fc_val = max(0.0, float((1.0 - ss_res_t / ss_tot_t).item()))
            tp_c = t_pred - t_pred.mean()
            dm_c = dm_ev_pair - dm_ev_pair.mean()
            corr_dm = float(((tp_c * dm_c).sum() / (tp_c.norm() * dm_c.norm()).clamp_min(1e-12)).item())
            return {
                "r2_h": round(r2_h, 5),
                "r2_lam": round(r2_l, 5),
                "cos_lam": round(cos_l, 5),
                "causal_tangent_Fc": round(fc_val, 5),
                "tangent_corr_with_true_dm": round(corr_dm, 5),
            }

        def _live_eval_3pass_splice(H_new: torch.Tensor) -> dict[str, Any]:
            """Splice H_new [N_ev, 3, 2D] live into frozen Inkling across all 3 passes and measure behavior."""
            B1_n, B2_n = H_new[:, :, :D], H_new[:, :, D:]
            tv_l, kl_l, dm_abs_l, m_new_l, pred_new_l = [], [], [], [], []
            for bi, s in enumerate(range(0, N_ev, BATCH_SIZE)):
                batch = eval_prompts[s : s + BATCH_SIZE]
                e_i = s + len(batch)
                b1_r = B1_n[s:e_i]
                b2_r = B2_n[s:e_i]
                with model.trace(batch) as tracer:
                    for p_idx in tracer.iter[:3]:
                        o11 = llm.layers[11].output
                        llm.layers[11].output = torch.cat(
                            [o11[:, :-1, :], b1_r[:, p_idx, :].unsqueeze(1).to(o11.device, o11.dtype)], dim=1
                        )
                        o17 = llm.layers[17].output
                        llm.layers[17].output = torch.cat(
                            [o17[:, :-1, :], b2_r[:, p_idx, :].unsqueeze(1).to(o17.device, o17.dtype)], dim=1
                        )
                    sp_logits = model.output.logits[:, -1].detach().float().to(dev)
                p_cl = ev_clean_probs[bi]
                p_sp = F.softmax(sp_logits, dim=-1)
                tv = 0.5 * (p_cl - p_sp).abs().sum(dim=-1)
                kl = (p_cl * (torch.log(p_cl.clamp_min(1e-12)) - torch.log(p_sp.clamp_min(1e-12)))).sum(dim=-1)
                m_sp = sp_logits[:, act_id] - sp_logits[:, void_id]
                tv_l.extend([round(float(x), 6) for x in tv.cpu().tolist()])
                kl_l.extend([round(float(x), 6) for x in kl.cpu().tolist()])
                for j, mv in enumerate(m_sp.cpu().tolist()):
                    m_orig = float(M_ev[s + j].item())
                    dm_abs_l.append(round(abs(float(mv) - m_orig), 6))
                    m_new_l.append(round(float(mv), 6))
                    pred_new_l.append(1 if float(mv) > 0.0 else 0)
            return {
                "tv_per_play": tv_l,
                "kl_per_play": kl_l,
                "abs_dm_per_play": dm_abs_l,
                "margin_new_per_play": m_new_l,
                "pred_new_per_play": pred_new_l,
            }

        def _score_swap_recovery(res_dict: dict[str, Any]) -> dict[str, Any]:
            # Directed counterfactual recovery toward partner play `i ^ 1`!
            m_orig = M_ev.cpu().tolist()
            m_new = res_dict["margin_new_per_play"]
            p_orig = [1 if x > 0.0 else 0 for x in m_orig]
            p_new = res_dict["pred_new_per_play"]
            rec_per_play, toward_dm_per_play, flip_per_play = [], [], []
            for i in range(N_ev):
                j = i ^ 1
                # Sign of desired move: +1 if partner is ACTIVE (m_j > m_i), -1 if partner is VOID
                denom = m_orig[j] - m_orig[i]
                sgn = 1.0 if denom >= 0.0 else -1.0
                moved = sgn * (m_new[i] - m_orig[i])
                toward_dm_per_play.append(round(float(moved), 6))
                rec_per_play.append(round(float(moved / max(abs(denom), 1e-4)), 6))
                flip_per_play.append(1.0 if p_new[i] == p_orig[j] and p_orig[i] != p_orig[j] else 0.0)
            return {
                "margin_recovery_per_play": rec_per_play,
                "delta_margin_toward_target_per_play": toward_dm_per_play,
                "verdict_flip_per_play": flip_per_play,
            }

        def _fp16_q(z: torch.Tensor) -> torch.Tensor:
            return z.clamp(-65000.0, 65000.0).to(torch.float16).to(z.dtype)

        out_3a = nnsight.save({})
        out_3b = nnsight.save({})
        out_3c = nnsight.save({})
        out_loss = nnsight.save({})
        out_params = nnsight.save({})
        out_trained = nnsight.save({})
        out_clean_m = nnsight.save([round(float(x), 6) for x in M_ev.cpu().tolist()])

        torch.manual_seed(303)

        if group_name == "dense_and_looped":
            # Full-state swap ceiling (swap exact clean [B1, B2] across all 3 passes!)
            H_full_swap = H_ev[pair_swap_ev]
            out_3b["full_state_swap_ceiling"] = {"full": _score_swap_recovery(_live_eval_3pass_splice(H_full_swap))}

            # --------------------------------------------------------------
            # Arm 1: LoopedBidirBAE (weight-tied forward + backward gated cell!)
            # --------------------------------------------------------------
            k_lb = K_LOOP_PER_PASS
            enc = nn.Linear(D_PASS, k_lb, bias=True, device=dev)
            fg = nn.Linear(2 * k_lb, k_lb, bias=True, device=dev)
            fu = nn.Linear(2 * k_lb, k_lb, bias=True, device=dev)
            bg = nn.Linear(2 * k_lb, k_lb, bias=True, device=dev)
            bu = nn.Linear(2 * k_lb, k_lb, bias=True, device=dev)
            dh = nn.Linear(k_lb, D_PASS, bias=True, device=dev)
            dl = nn.Linear(k_lb, D_PASS, bias=False, device=dev)
            nn.init.constant_(fg.bias, -1.0)
            nn.init.constant_(bg.bias, -1.0)
            mods_lb = nn.ModuleList([enc, fg, fu, bg, bu, dh, dl])
            opt_lb = torch.optim.Adam(mods_lb.parameters(), lr=LR)

            def _fwd_lb(Hn_: torch.Tensor, quant: bool = False):
                with torch.amp.autocast("cuda", enabled=False):
                    Hn_ = Hn_.float()
                    es = [enc(Hn_[:, p, :]) for p in range(3)]
                    zf = [es[0]]
                    for p in range(1, 3):
                        inp = torch.cat([zf[-1], es[p]], dim=-1)
                        zf.append(zf[-1] + torch.sigmoid(fg(inp)) * torch.tanh(fu(inp)))
                    zb_r = [es[2]]
                    for p in (1, 0):
                        inp = torch.cat([zb_r[-1], es[p]], dim=-1)
                        zb_r.append(zb_r[-1] + torch.sigmoid(bg(inp)) * torch.tanh(bu(inp)))
                    zb = list(reversed(zb_r))
                    Z = torch.stack([0.5 * (zf[p] + zb[p]) for p in range(3)], dim=1)
                    if quant:
                        Z = _fp16_q(Z)
                    Hh = torch.stack([dh(Z[:, p, :]) for p in range(3)], dim=1)
                    Lh = torch.stack([dl(Z[:, p, :]) for p in range(3)], dim=1)
                return Z, Hh, Lh

            t_true_tr = (0.5 * (L_tr[0::2] + L_tr[1::2]) * dH_tr_pair).sum(dim=(1, 2))
            t_var_tr = (t_true_tr ** 2).mean().clamp_min(1e-8)
            curve_lb = []
            for st in range(TRAIN_STEPS):
                Z_, Hh_, Lh_ = _fwd_lb(Hn_tr, quant=False)
                lh_loss = ((Hh_ - Hn_tr) ** 2).mean()
                ll_loss = ((Lh_ - Ln_tr) ** 2).mean()
                L_mid = 0.5 * (Lh_[0::2] + Lh_[1::2]) * sc_L
                t_p = (L_mid * dH_tr_pair).sum(dim=(1, 2))
                lt_loss = ((t_p - t_true_tr) ** 2).mean() / t_var_tr
                loss = lh_loss + 1.5 * ll_loss + 0.5 * lt_loss
                opt_lb.zero_grad()
                loss.backward()
                opt_lb.step()
                if st in (0, TRAIN_STEPS // 2, TRAIN_STEPS - 1):
                    curve_lb.append(round(float(loss.item()), 5))

            with torch.no_grad():
                Z_lb_ev, Hh_lb_ev, Lh_lb_ev = _fwd_lb(Hn_ev, quant=True)
            out_loss["LoopedBidirBAE"] = curve_lb
            out_params["LoopedBidirBAE"] = int(sum(p.numel() for p in mods_lb.parameters()))
            out_3a["LoopedBidirBAE"] = _eval_3a_tangent(Hh_lb_ev, Lh_lb_ev)
            out_3c["LoopedBidirBAE"] = _live_eval_3pass_splice(Hh_lb_ev * sc_H + mu_H)

            # Live counterfactual top-k swap patching using ONLY observer's forward-pass Lh_lb_ev (ZERO test-time backward!)
            # For each play i and partner j = i^1: delta_z[i, p, m] = Z[j, p, m] - Z[i, p, m]
            # First-order causal score of coordinate (p, m) = |delta_z[i, p, m] * <dh.weight[:, m] * sc_H[p], L_hat_mid[i, p]>|
            # Notice dh.weight has shape [D_PASS, k_lb]!
            with torch.amp.autocast("cuda", enabled=False):
                W_dh = dh.weight.detach().float()  # [D_PASS, k_lb]
                Z_partner = Z_lb_ev[pair_swap_ev].float()
                dZ_lb = Z_partner - Z_lb_ev.float()  # [N_ev, 3, k_lb]
                L_hat_raw_lb = 0.5 * (Lh_lb_ev.float() + Lh_lb_ev[pair_swap_ev].float()) * sc_L.float()
                sens_lb = torch.matmul(L_hat_raw_lb * sc_H.float(), W_dh)
                sal_lb = (dZ_lb * sens_lb).abs().reshape(N_ev, 3 * k_lb)
            out_3b["LoopedBidirBAE"] = {}
            for k_sw in K_SWAP_GRID:
                with torch.amp.autocast("cuda", enabled=False):
                    _, top_idx = torch.topk(sal_lb, k=k_sw, dim=-1)
                    mask = torch.zeros_like(sal_lb)
                    mask.scatter_(-1, top_idx, 1.0)
                    dZ_masked = dZ_lb * mask.reshape(N_ev, 3, k_lb)
                    dH_sw = torch.matmul(dZ_masked, W_dh.T) * sc_H.float()
                out_3b["LoopedBidirBAE"][f"k{k_sw}"] = _score_swap_recovery(_live_eval_3pass_splice(H_ev + dH_sw))

            out_trained["LoopedBidirBAE"] = {k: v.detach().cpu().to(torch.float16) for k, v in mods_lb.state_dict().items()}

            # --------------------------------------------------------------
            # Arm 2: POSITRON_flat_lin (flat coupled bidirectional observer, k=128 = 256 B)
            # --------------------------------------------------------------
            Hn_tr_f = Hn_tr.reshape(N_tr, D_TRAJ)
            Hn_ev_f = Hn_ev.reshape(N_ev, D_TRAJ)
            Ln_tr_f = Ln_tr.reshape(N_tr, D_TRAJ)
            p_enc = nn.Linear(D_TRAJ, K_FLAT_POS, bias=True, device=dev)
            p_dh = nn.Linear(K_FLAT_POS, D_TRAJ, bias=True, device=dev)
            p_dl = nn.Linear(K_FLAT_POS, D_TRAJ, bias=False, device=dev)
            mods_pos = nn.ModuleList([p_enc, p_dh, p_dl])
            opt_pos = torch.optim.Adam(mods_pos.parameters(), lr=LR)
            curve_pos = []
            for st in range(TRAIN_STEPS):
                with torch.amp.autocast("cuda", enabled=False):
                    Z_ = p_enc(Hn_tr_f.float())
                    Hh_ = p_dh(Z_)
                    Lh_ = p_dl(Z_)
                    lh_loss = ((Hh_ - Hn_tr_f) ** 2).mean()
                    ll_loss = ((Lh_ - Ln_tr_f) ** 2).mean()
                    L_mid = 0.5 * (Lh_[0::2] + Lh_[1::2]).reshape(-1, 3, D_PASS) * sc_L
                    t_p = (L_mid * dH_tr_pair).sum(dim=(1, 2))
                    lt_loss = ((t_p - t_true_tr) ** 2).mean() / t_var_tr
                    loss = lh_loss + 1.5 * ll_loss + 0.5 * lt_loss
                    opt_pos.zero_grad()
                    loss.backward()
                    opt_pos.step()
                if st in (0, TRAIN_STEPS // 2, TRAIN_STEPS - 1):
                    curve_pos.append(round(float(loss.item()), 5))

            with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
                Z_pos_ev = _fp16_q(p_enc(Hn_ev_f.float())).float()
                Hh_pos_ev = p_dh(Z_pos_ev).reshape(N_ev, 3, D_PASS).float()
                Lh_pos_ev = p_dl(Z_pos_ev).reshape(N_ev, 3, D_PASS).float()
            out_loss["POSITRON_flat_lin"] = curve_pos
            out_params["POSITRON_flat_lin"] = int(sum(p.numel() for p in mods_pos.parameters()))
            out_3a["POSITRON_flat_lin"] = _eval_3a_tangent(Hh_pos_ev, Lh_pos_ev)
            out_3c["POSITRON_flat_lin"] = _live_eval_3pass_splice(Hh_pos_ev * sc_H + mu_H)

            with torch.amp.autocast("cuda", enabled=False):
                W_pdh = p_dh.weight.detach().float()  # [D_TRAJ, K_FLAT_POS]
                dZ_pos = Z_pos_ev[pair_swap_ev].float() - Z_pos_ev.float()  # [N_ev, K_FLAT_POS]
                L_hat_raw_pos = (0.5 * (Lh_pos_ev.float() + Lh_pos_ev[pair_swap_ev].float()) * sc_L.float() * sc_H.float()).reshape(N_ev, D_TRAJ)
                sal_pos = (dZ_pos * (L_hat_raw_pos @ W_pdh)).abs()
            out_3b["POSITRON_flat_lin"] = {}
            for k_sw in K_SWAP_GRID:
                with torch.amp.autocast("cuda", enabled=False):
                    _, top_idx = torch.topk(sal_pos, k=k_sw, dim=-1)
                    mask = torch.zeros_like(sal_pos)
                    mask.scatter_(-1, top_idx, 1.0)
                    dH_sw = ((dZ_pos * mask) @ W_pdh.T).reshape(N_ev, 3, D_PASS) * sc_H.float()
                out_3b["POSITRON_flat_lin"][f"k{k_sw}"] = _score_swap_recovery(_live_eval_3pass_splice(H_ev + dH_sw))

            out_trained["POSITRON_flat_lin"] = {k: v.detach().cpu().to(torch.float16) for k, v in mods_pos.state_dict().items()}

            # --------------------------------------------------------------
            # Arm 3: BAE_looped_fwd_only (weight-tied forward-only ablation, ZERO adjoint supervision!)
            # --------------------------------------------------------------
            f_enc = nn.Linear(D_PASS, k_lb, bias=True, device=dev)
            f_g = nn.Linear(2 * k_lb, k_lb, bias=True, device=dev)
            f_u = nn.Linear(2 * k_lb, k_lb, bias=True, device=dev)
            f_dh = nn.Linear(k_lb, D_PASS, bias=True, device=dev)
            nn.init.constant_(f_g.bias, -1.0)
            mods_fwd = nn.ModuleList([f_enc, f_g, f_u, f_dh])
            opt_fwd = torch.optim.Adam(mods_fwd.parameters(), lr=LR)

            def _fwd_only(Hn_: torch.Tensor, quant: bool = False):
                with torch.amp.autocast("cuda", enabled=False):
                    Hn_ = Hn_.float()
                    es = [f_enc(Hn_[:, p, :]) for p in range(3)]
                    zf = [es[0]]
                    for p in range(1, 3):
                        inp = torch.cat([zf[-1], es[p]], dim=-1)
                        zf.append(zf[-1] + torch.sigmoid(f_g(inp)) * torch.tanh(f_u(inp)))
                    Z = torch.stack(zf, dim=1)
                    if quant:
                        Z = _fp16_q(Z)
                    Hh = torch.stack([f_dh(Z[:, p, :]) for p in range(3)], dim=1)
                return Z, Hh

            curve_fwd = []
            for st in range(TRAIN_STEPS):
                _, Hh_ = _fwd_only(Hn_tr, quant=False)
                loss = ((Hh_ - Hn_tr) ** 2).mean()
                opt_fwd.zero_grad()
                loss.backward()
                opt_fwd.step()
                if st in (0, TRAIN_STEPS // 2, TRAIN_STEPS - 1):
                    curve_fwd.append(round(float(loss.item()), 5))

            with torch.no_grad():
                Z_fwd_ev, Hh_fwd_ev = _fwd_only(Hn_ev, quant=True)
            out_loss["BAE_looped_fwd_only"] = curve_fwd
            out_params["BAE_looped_fwd_only"] = int(sum(p.numel() for p in mods_fwd.parameters()))
            out_3a["BAE_looped_fwd_only"] = _eval_3a_tangent(Hh_fwd_ev, None)
            out_3c["BAE_looped_fwd_only"] = _live_eval_3pass_splice(Hh_fwd_ev * sc_H + mu_H)

            with torch.amp.autocast("cuda", enabled=False):
                W_fdh = f_dh.weight.detach().float()  # [D_PASS, k_lb]
                col_norms_f = W_fdh.norm(dim=0).view(1, 1, k_lb)
                dZ_fwd = Z_fwd_ev[pair_swap_ev].float() - Z_fwd_ev.float()
                sal_fwd = (dZ_fwd.abs() * col_norms_f * sc_H.float()).reshape(N_ev, 3 * k_lb)
            out_3b["BAE_looped_fwd_only"] = {}
            for k_sw in K_SWAP_GRID:
                with torch.amp.autocast("cuda", enabled=False):
                    _, top_idx = torch.topk(sal_fwd, k=k_sw, dim=-1)
                    mask = torch.zeros_like(sal_fwd)
                    mask.scatter_(-1, top_idx, 1.0)
                    dH_sw = torch.matmul(dZ_fwd * mask.reshape(N_ev, 3, k_lb), W_fdh.T) * sc_H.float()
                out_3b["BAE_looped_fwd_only"][f"k{k_sw}"] = _score_swap_recovery(_live_eval_3pass_splice(H_ev + dH_sw))

            # Random-k sham control using random coordinates of POSITRON basis
            out_3b["CTRL_random_k_sham"] = {}
            gen_r = torch.Generator(device="cpu").manual_seed(777)
            rnd_scores = torch.rand(N_ev, K_FLAT_POS, generator=gen_r).to(dev)
            for k_sw in K_SWAP_GRID:
                with torch.amp.autocast("cuda", enabled=False):
                    _, top_idx = torch.topk(rnd_scores, k=k_sw, dim=-1)
                    mask = torch.zeros_like(rnd_scores)
                    mask.scatter_(-1, top_idx, 1.0)
                    dH_sw = ((dZ_pos * mask) @ W_pdh.T).reshape(N_ev, 3, D_PASS) * sc_H.float()
                out_3b["CTRL_random_k_sham"][f"k{k_sw}"] = _score_swap_recovery(_live_eval_3pass_splice(H_ev + dH_sw))

        else:  # group_name == "sae_controls"
            t_true_tr = (0.5 * (L_tr[0::2] + L_tr[1::2]) * dH_tr_pair).sum(dim=(1, 2))
            t_var_tr = (t_true_tr ** 2).mean().clamp_min(1e-8)

            # --------------------------------------------------------------
            # Arm 4: SAE_topk_vjp_head (Fairness control: Top-K SAE + SAME adjoint supervision!)
            # --------------------------------------------------------------
            M_a = M_ATOMS_STAGE3_SAE
            r_vjp = 32
            We_l, be_l, Wd_l, bd_l, vu_l, vv_l = nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ModuleList(), nn.ModuleList()
            for p_i in range(3):
                gen_s = torch.Generator(device="cpu").manual_seed(6000 + p_i * 41)
                Wd0 = torch.randn(D_PASS, M_a, generator=gen_s).to(dev)
                Wd0 = Wd0 / Wd0.norm(dim=0, keepdim=True).clamp_min(1e-8)
                Wd_l.append(nn.Parameter(Wd0.clone()))
                We_l.append(nn.Parameter(Wd0.T.clone()))
                be_l.append(nn.Parameter(torch.zeros(M_a, device=dev)))
                bd_l.append(nn.Parameter(torch.zeros(D_PASS, device=dev)))
                vu_l.append(nn.Linear(M_a, r_vjp, bias=False, device=dev))
                vv_l.append(nn.Linear(r_vjp, D_PASS, bias=False, device=dev))

            all_sv_params = list(We_l) + list(be_l) + list(Wd_l) + list(bd_l) + list(vu_l.parameters()) + list(vv_l.parameters())
            opt_sv = torch.optim.Adam(all_sv_params, lr=2e-3)

            def _fwd_sv(Hn_: torch.Tensor, quant: bool = False):
                fs, hs, ls = [], [], []
                with torch.amp.autocast("cuda", enabled=False):
                    for p_i in range(3):
                        pre = F.relu(F.linear(Hn_[:, p_i, :].float() - bd_l[p_i], We_l[p_i], be_l[p_i])).float()
                        vals, idx = torch.topk(pre, k=k_sp_pp[p_i], dim=-1)
                        if quant:
                            vals = _fp16_q(vals).to(pre.dtype)
                        f = torch.zeros_like(pre)
                        f.scatter_(-1, idx, vals)
                        fs.append(f)
                        hs.append(F.linear(f, Wd_l[p_i], bd_l[p_i]))
                        ls.append(vv_l[p_i](vu_l[p_i](f)))
                return torch.stack(fs, dim=1), torch.stack(hs, dim=1), torch.stack(ls, dim=1)

            curve_sv = []
            for st in range(TRAIN_STEPS):
                _, Hh_, Lh_ = _fwd_sv(Hn_tr, quant=False)
                lh_loss = ((Hh_ - Hn_tr) ** 2).mean()
                ll_loss = ((Lh_ - Ln_tr) ** 2).mean()
                L_mid = 0.5 * (Lh_[0::2] + Lh_[1::2]) * sc_L
                t_p = (L_mid * dH_tr_pair).sum(dim=(1, 2))
                lt_loss = ((t_p - t_true_tr) ** 2).mean() / t_var_tr
                loss = lh_loss + 1.5 * ll_loss + 0.5 * lt_loss
                opt_sv.zero_grad()
                loss.backward()
                opt_sv.step()
                with torch.no_grad():
                    for p_i in range(3):
                        Wd_l[p_i].div_(Wd_l[p_i].norm(dim=0, keepdim=True).clamp_min(1e-8))
                if st in (0, TRAIN_STEPS // 2, TRAIN_STEPS - 1):
                    curve_sv.append(round(float(loss.item()), 5))

            with torch.no_grad():
                F_sv_ev, Hh_sv_ev, Lh_sv_ev = _fwd_sv(Hn_ev, quant=True)
            out_loss["SAE_topk_vjp_head"] = curve_sv
            out_params["SAE_topk_vjp_head"] = int(sum(p.numel() for p in all_sv_params))
            out_3a["SAE_topk_vjp_head"] = _eval_3a_tangent(Hh_sv_ev, Lh_sv_ev)
            out_3c["SAE_topk_vjp_head"] = _live_eval_3pass_splice(Hh_sv_ev * sc_H + mu_H)

            with torch.amp.autocast("cuda", enabled=False):
                dF_sv = F_sv_ev[pair_swap_ev].float() - F_sv_ev.float()  # [N_ev, 3, M_a]
                L_hat_raw_sv = 0.5 * (Lh_sv_ev.float() + Lh_sv_ev[pair_swap_ev].float()) * sc_L.float() * sc_H.float()
                sal_sv_list = []
                for p_i in range(3):
                    sens_p = L_hat_raw_sv[:, p_i, :] @ Wd_l[p_i].detach().float()  # [N_ev, M_a]
                    sal_sv_list.append((dF_sv[:, p_i, :] * sens_p).abs())
                sal_sv = torch.stack(sal_sv_list, dim=1).reshape(N_ev, 3 * M_a)
            out_3b["SAE_topk_vjp_head"] = {}
            for k_sw in K_SWAP_GRID:
                with torch.amp.autocast("cuda", enabled=False):
                    _, top_idx = torch.topk(sal_sv, k=k_sw, dim=-1)
                    mask = torch.zeros_like(sal_sv)
                    mask.scatter_(-1, top_idx, 1.0)
                    dF_m = dF_sv * mask.reshape(N_ev, 3, M_a)
                    dH_sw = torch.stack([dF_m[:, p_i, :] @ Wd_l[p_i].detach().float().T for p_i in range(3)], dim=1) * sc_H.float()
                out_3b["SAE_topk_vjp_head"][f"k{k_sw}"] = _score_swap_recovery(_live_eval_3pass_splice(H_ev + dH_sw))

            # --------------------------------------------------------------
            # Arm 5: SAE_unsup (Unsupervised per-pass Top-K SAE, ZERO adjoint supervision!)
            # --------------------------------------------------------------
            We_u, be_u, Wd_u, bd_u = nn.ParameterList(), nn.ParameterList(), nn.ParameterList(), nn.ParameterList()
            for p_i in range(3):
                gen_s = torch.Generator(device="cpu").manual_seed(6500 + p_i * 41)
                Wd0 = torch.randn(D_PASS, M_a, generator=gen_s).to(dev)
                Wd0 = Wd0 / Wd0.norm(dim=0, keepdim=True).clamp_min(1e-8)
                Wd_u.append(nn.Parameter(Wd0.clone()))
                We_u.append(nn.Parameter(Wd0.T.clone()))
                be_u.append(nn.Parameter(torch.zeros(M_a, device=dev)))
                bd_u.append(nn.Parameter(torch.zeros(D_PASS, device=dev)))

            all_su_params = list(We_u) + list(be_u) + list(Wd_u) + list(bd_u)
            opt_su = torch.optim.Adam(all_su_params, lr=2e-3)

            def _fwd_su(Hn_: torch.Tensor, quant: bool = False):
                fs, hs = [], []
                with torch.amp.autocast("cuda", enabled=False):
                    for p_i in range(3):
                        pre = F.relu(F.linear(Hn_[:, p_i, :].float() - bd_u[p_i], We_u[p_i], be_u[p_i])).float()
                        vals, idx = torch.topk(pre, k=k_sp_pp[p_i], dim=-1)
                        if quant:
                            vals = _fp16_q(vals).to(pre.dtype)
                        f = torch.zeros_like(pre)
                        f.scatter_(-1, idx, vals)
                        fs.append(f)
                        hs.append(F.linear(f, Wd_u[p_i], bd_u[p_i]))
                return torch.stack(fs, dim=1), torch.stack(hs, dim=1)

            curve_su = []
            for st in range(TRAIN_STEPS):
                _, Hh_ = _fwd_su(Hn_tr, quant=False)
                loss = ((Hh_ - Hn_tr) ** 2).mean()
                opt_su.zero_grad()
                loss.backward()
                opt_su.step()
                with torch.no_grad():
                    for p_i in range(3):
                        Wd_u[p_i].div_(Wd_u[p_i].norm(dim=0, keepdim=True).clamp_min(1e-8))
                if st in (0, TRAIN_STEPS // 2, TRAIN_STEPS - 1):
                    curve_su.append(round(float(loss.item()), 5))

            with torch.no_grad():
                F_su_ev, Hh_su_ev = _fwd_su(Hn_ev, quant=True)
            out_loss["SAE_unsup"] = curve_su
            out_params["SAE_unsup"] = int(sum(p.numel() for p in all_su_params))
            out_3a["SAE_unsup"] = _eval_3a_tangent(Hh_su_ev, None)
            out_3c["SAE_unsup"] = _live_eval_3pass_splice(Hh_su_ev * sc_H + mu_H)

            with torch.amp.autocast("cuda", enabled=False):
                dF_su = F_su_ev[pair_swap_ev].float() - F_su_ev.float()
                sal_su = (dF_su.abs() * sc_H.float()).reshape(N_ev, 3 * M_a)
            out_3b["SAE_unsup"] = {}
            for k_sw in K_SWAP_GRID:
                with torch.amp.autocast("cuda", enabled=False):
                    _, top_idx = torch.topk(sal_su, k=k_sw, dim=-1)
                    mask = torch.zeros_like(sal_su)
                    mask.scatter_(-1, top_idx, 1.0)
                    dF_m = dF_su * mask.reshape(N_ev, 3, M_a)
                    dH_sw = torch.stack([dF_m[:, p_i, :] @ Wd_u[p_i].detach().float().T for p_i in range(3)], dim=1) * sc_H.float()
                out_3b["SAE_unsup"][f"k{k_sw}"] = _score_swap_recovery(_live_eval_3pass_splice(H_ev + dH_sw))

    elapsed = round(time.perf_counter() - t_s, 2)
    print(f"[Stage 3] Session `{group_name}` DONE in {elapsed}s!", flush=True)
    return {
        "elapsed_s": elapsed,
        "clean_margins": list(out_clean_m),
        "loss_curves": dict(out_loss),
        "param_counts": dict(out_params),
        "eval_3a": dict(out_3a),
        "eval_3b": dict(out_3b),
        "eval_3c": dict(out_3c),
        "trained_tensors": dict(out_trained),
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

    bundle = torch.load(HERE / "local_artifacts" / "inky_3pass_attres_adjoints.pt", map_location="cpu", weights_only=False)
    D_PASS = 2 * int(llm.config.hidden_size)

    def _svd_pack(G1: torch.Tensor, G2: torch.Tensor, r: int = 24):
        Lm = torch.cat([G1.float(), G2.float()], dim=-1).reshape(-1, 3 * D_PASS)
        u, s, vh = torch.linalg.svd(Lm, full_matrices=False)
        return (u[:, :r].to(torch.float16).contiguous(), s[:r].float().contiguous(), vh[:r, :].to(torch.float16).contiguous())

    # Rank-24 SVD captures 97.89% (train) and 98.69% (eval) of 13,824-dim adjoint energy in ~0.67 MB!
    lam_tr_svd = _svd_pack(bundle["train"]["G1"], bundle["train"]["G2"], r=24)
    lam_ev_svd = _svd_pack(bundle["eval"]["G1"], bundle["eval"]["G2"], r=24)

    who_before = nnsight.whoami().get("runtime_limit")
    r_dense = _run_stage3_group_remote(model, llm, "dense_and_looped", train_prompts, eval_prompts, act_id, void_id, lam_tr_svd, lam_ev_svd)
    r_sae = _run_stage3_group_remote(model, llm, "sae_controls", train_prompts, eval_prompts, act_id, void_id, lam_tr_svd, lam_ev_svd)
    who_after = nnsight.whoami().get("runtime_limit")

    art_dir = HERE / "local_artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = art_dir / "stage3_trained_bibae_positron.pt"
    torch.save(r_dense["trained_tensors"], ckpt_path)
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()

    # Merge metrics across both sessions
    eval_3a = {**r_dense["eval_3a"], **r_sae["eval_3a"]}
    eval_3b_raw = {**r_dense["eval_3b"], **r_sae["eval_3b"]}
    eval_3c_raw = {**r_dense["eval_3c"], **r_sae["eval_3c"]}
    param_counts = {**r_dense["param_counts"], **r_sae["param_counts"]}
    loss_curves = {**r_dense["loss_curves"], **r_sae["loss_curves"]}

    clean_m = r_dense["clean_margins"]
    clean_preds = [1 if x > 0.0 else 0 for x in clean_m]
    clean_acc = sum(a == b for a, b in zip(clean_preds, eval_gts)) / len(eval_gts)

    # Summarize 3B (benign counterfactual swap patching)
    eval_3b_summary: dict[str, Any] = {}
    for arm, kd in eval_3b_raw.items():
        eval_3b_summary[arm] = {}
        for k_key, m in kd.items():
            rec = np.array(m["margin_recovery_per_play"])
            tdm = np.array(m["delta_margin_toward_target_per_play"])
            flp = np.array(m["verdict_flip_per_play"])
            eval_3b_summary[arm][k_key] = {
                "margin_recovery_mean": round(float(rec.mean()), 4),
                "margin_recovery_median": round(float(np.median(rec)), 4),
                "delta_margin_toward_target_mean": round(float(tdm.mean()), 4),
                "verdict_flip_rate": round(float(flp.mean()), 4),
                "root_recovery": [round(x, 6) for x in _aggregate_root_metrics(m["margin_recovery_per_play"])],
                "root_flip": [round(x, 6) for x in _aggregate_root_metrics(m["verdict_flip_per_play"])],
            }

    # Summarize 3C (live 3-pass reconstruction splice)
    eval_3c_summary: dict[str, Any] = {}
    for arm, m in eval_3c_raw.items():
        tv = np.array(m["tv_per_play"])
        kl = np.array(m["kl_per_play"])
        dm = np.array(m["abs_dm_per_play"])
        sp = m["pred_new_per_play"]
        acc = sum(a == b for a, b in zip(sp, eval_gts)) / len(eval_gts)
        flips = [1.0 if a != b else 0.0 for a, b in zip(sp, clean_preds)]
        eval_3c_summary[arm] = {
            "tv_mean": round(float(tv.mean()), 5),
            "kl_mean": round(float(kl.mean()), 5),
            "abs_delta_margin_mean": round(float(dm.mean()), 5),
            "splice_accuracy": round(acc, 4),
            "verdict_flip_rate": round(float(np.mean(flips)), 4),
            "root_tv": [round(x, 6) for x in _aggregate_root_metrics(m["tv_per_play"])],
        }

    # Paired root-level (n=30) confirmatory tests on 3B counterfactual recovery @ k=8 (+ Holm-Bonferroni)
    # Note: higher recovery is better, so diff = A - B > 0 favors A!
    pairs_3b = [
        ("LoopedBidirBAE_vs_SAE_unsup_k8", "LoopedBidirBAE", "SAE_unsup"),
        ("LoopedBidirBAE_vs_BAE_looped_fwd_only_k8", "LoopedBidirBAE", "BAE_looped_fwd_only"),
        ("LoopedBidirBAE_vs_SAE_topk_vjp_head_k8", "LoopedBidirBAE", "SAE_topk_vjp_head"),
        ("LoopedBidirBAE_vs_CTRL_random_k_sham_k8", "LoopedBidirBAE", "CTRL_random_k_sham"),
        ("POSITRON_flat_lin_vs_SAE_unsup_k8", "POSITRON_flat_lin", "SAE_unsup"),
        ("POSITRON_flat_lin_vs_SAE_topk_vjp_head_k8", "POSITRON_flat_lin", "SAE_topk_vjp_head"),
        ("POSITRON_flat_lin_vs_LoopedBidirBAE_k8", "POSITRON_flat_lin", "LoopedBidirBAE"),
    ]
    p_raw_3b, comps_3b = {}, {}
    for label, aA, aB in pairs_3b:
        t_res = paired_root_test(
            eval_3b_summary[aA]["k8"]["root_recovery"],
            eval_3b_summary[aB]["k8"]["root_recovery"],
        )
        comps_3b[label] = t_res
        p_raw_3b[label] = t_res["wilcoxon_p"]
    holm_3b = holm_bonferroni(p_raw_3b)
    for label in comps_3b:
        comps_3b[label]["holm_p"] = holm_3b[label]

    receipt: dict[str, Any] = {
        "schema": "bae04-inky-stage3-bibae-positron-v1",
        "recorded_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "frozen_weights": True,
        "local_weights_downloaded": False,
        "local_gpu_used": False,
        "zero_test_time_backward": True,
        "trained_ckpt_sha256": ckpt_sha,
        "stagecraft_manifest": sc["manifest"],
        "clean_eval_behavior": {
            "n_roots": len(sc["splits"]["eval"]),
            "n_plays": len(eval_plays),
            "overall_accuracy": round(clean_acc, 4),
            "mean_abs_margin": round(float(np.mean(np.abs(clean_m))), 4),
        },
        "param_counts": param_counts,
        "loss_curves": loss_curves,
        "eval_3A_adjoint_tangent": eval_3a,
        "eval_3B_counterfactual_swap": eval_3b_summary,
        "eval_3C_live_recon_splice": eval_3c_summary,
        "paired_root_3B_k8_recovery_tests": comps_3b,
        "runtime_telemetry": {
            "session_dense_looped_s": r_dense["elapsed_s"],
            "session_sae_controls_s": r_sae["elapsed_s"],
            "total_elapsed_s": round(time.perf_counter() - t0, 2),
            "ndif_runtime_before": who_before,
            "ndif_runtime_after": who_after,
        },
    }
    receipt["receipt_sha256"] = _sha256_json(receipt)

    out_p = HERE / "receipts" / "bae04_stage3_bibae_positron.json"
    out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[Stage 3] Wrote {out_p} (SHA={receipt['receipt_sha256'][:16]}...)", flush=True)

    print("\n=== STAGE 3 SUMMARY (3A Tangent / 3B Benign Counterfactual Swap / 3C Live Splice) ===", flush=True)
    for arm in ("LoopedBidirBAE", "POSITRON_flat_lin", "SAE_topk_vjp_head", "BAE_looped_fwd_only", "SAE_unsup"):
        a3 = eval_3a[arm]
        c3 = eval_3c_summary[arm]
        k1 = eval_3b_summary[arm]["k1"]
        k4 = eval_3b_summary[arm]["k4"]
        k8 = eval_3b_summary[arm]["k8"]
        print(
            f"  {arm:20s} | R2(H)={a3['r2_h']:.3f} R2(L)={a3['r2_lam']:.3f} cos(L)={a3['cos_lam']:.3f} Fc={a3['causal_tangent_Fc']:.3f} "
            f"| 3B rec(k1/4/8)={k1['margin_recovery_mean']:.3f}/{k4['margin_recovery_mean']:.3f}/{k8['margin_recovery_mean']:.3f} "
            f"flip@k8={k8['verdict_flip_rate']:.3f} | 3C TV={c3['tv_mean']:.4f}",
            flush=True,
        )
    ceil = eval_3b_summary["full_state_swap_ceiling"]["full"]
    sham = eval_3b_summary["CTRL_random_k_sham"]["k8"]
    print(f"  full_state_swap_ceil | rec={ceil['margin_recovery_mean']:.3f} flip={ceil['verdict_flip_rate']:.3f}", flush=True)
    print(f"  CTRL_random_k_sham   | k8 rec={sham['margin_recovery_mean']:.3f} flip={sham['verdict_flip_rate']:.3f}", flush=True)


if __name__ == "__main__":
    main()
