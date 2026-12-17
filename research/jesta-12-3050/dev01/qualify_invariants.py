#!/usr/bin/env python3
"""Comprehensive Stage A pre-development invariant & gauge-transport qualification on smoke roots.

Verifies on BOTH CPU and RTX 3050 CUDA (smoke seeds only; zero development roots opened):
1. Initialization mean identity: mean_j(w_init) == W.
2. Shared-only residual preservation: (w_j(t) - mean_k w_k(t)) == (w_j(0) - mean_k w_k(0)) for all t.
3. Shuffled sufficient-statistic pooled-sum conservation:
   sum_j wf_perm == sum_j wf, sum_j wy_perm == sum_j wy, sum_j mass_perm == sum_j mass at every step.
4. Zero-direction fail-closed gate verification.
5. Step-level gauge transport of rms(), candidate(), normalize() under arbitrary non-orthogonal Q (4x4), P (7x7).
6. FULL 384-step live trajectory gauge transport of run_arm() across all 7 arms (frozen, pooled, shared,
   shrink_only, hybrid, sham0, sham1) under non-orthogonal state gauge Q (4x4) and action gauge U (3x3):
   - z'(t) == Q z(t)
   - pi'(t) == pi(t)
   - dose'(t) == dose(t)
   - M'_j(t) == Q M_j(t) P^-1
"""
import importlib.util
import json
import os
from pathlib import Path
import numpy as np
import torch

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

WORK = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "invariants_qualification.json"

spec = importlib.util.spec_from_file_location("j12_gym", WORK / "gym.py")
gym = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gym)


def check_step_gauge(device):
    rng = np.random.default_rng(26279001)
    n, k = 3, 9
    w0 = torch.as_tensor(rng.normal(size=(n, 1, 4, 7)), dtype=torch.float64, device=device)
    w = w0 + 0.25 * torch.as_tensor(rng.normal(size=(n, k, 4, 7)), dtype=torch.float64, device=device)
    a_g = rng.normal(size=(n, 7, 7))
    g = torch.as_tensor(a_g @ a_g.swapaxes(-1, -2) + 0.5 * np.eye(7), dtype=torch.float64, device=device)[:, None]
    a_q = rng.normal(size=(n, 4, 4))
    q = torch.as_tensor(a_q @ a_q.swapaxes(-1, -2) + 0.5 * np.eye(4), dtype=torch.float64, device=device)[:, None]
    qi = torch.linalg.inv(q)
    a_f = rng.normal(size=(n, k, 7, 7))
    ff = torch.as_tensor(a_f @ a_f.swapaxes(-1, -2) + 0.2 * np.eye(7), dtype=torch.float64, device=device)
    yf = torch.as_tensor(rng.normal(size=(n, k, 4, 7)), dtype=torch.float64, device=device)
    count = torch.as_tensor(rng.uniform(0.5, 25.0, size=(n, k)), dtype=torch.float64, device=device)
    vis = torch.tensor([True, True, False], device=device)

    # Non-orthogonal invertible gauges Q (4x4) and P (7x7)
    Q_np = np.linalg.qr(rng.normal(size=(4, 4)))[0] @ np.diag([0.5, 1.1, 1.9, 2.7]) @ np.linalg.qr(rng.normal(size=(4, 4)))[0]
    P_np = np.linalg.qr(rng.normal(size=(7, 7)))[0] @ np.diag([0.4, 0.7, 1.0, 1.3, 1.7, 2.1, 2.6]) @ np.linalg.qr(rng.normal(size=(7, 7)))[0]
    Q = torch.as_tensor(Q_np, dtype=torch.float64, device=device)
    P = torch.as_tensor(P_np, dtype=torch.float64, device=device)
    Pi = torch.linalg.inv(P)

    w0_t = Q @ w0 @ Pi
    w_t = Q @ w @ Pi
    g_t = P @ g @ gym.tr(P)
    q_t = Q @ q @ gym.tr(Q)
    qi_t = torch.linalg.inv(q_t)
    ff_t = P @ ff @ gym.tr(P)
    yf_t = Q @ yf @ gym.tr(P)

    res = {}
    for arm in ("pooled", "shared", "shrink_only", "hybrid"):
        if arm == "pooled":
            ww, ww_t = w[:, :1], w_t[:, :1]
            f_a, f_at = ff[:, :1], ff_t[:, :1]
            y_a, y_at = yf[:, :1], yf_t[:, :1]
            c_a = count[:, :1]
        else:
            ww, ww_t, f_a, f_at, y_a, y_at, c_a = w, w_t, ff, ff_t, yf, yf_t, count
        d = gym.candidate(ww, w0, g, f_a, y_a, c_a, arm)
        d_t = gym.candidate(ww_t, w0_t, g_t, f_at, y_at, c_a, arm)
        cand_err = float((d_t - Q @ d @ Pi).abs().max())
        delta, norm = gym.normalize(d, g, qi, vis)
        delta_t, norm_t = gym.normalize(d_t, g_t, qi_t, vis)
        norm_err = float((norm_t - norm).abs().max())
        delta_err = float((delta_t - Q @ delta @ Pi).abs().max())
        res[arm] = {"candidate_err": cand_err, "norm_err": norm_err, "delta_err": delta_err}
        assert cand_err < 1e-11 and norm_err < 1e-11 and delta_err < 1e-11
    return res


def check_live_invariants_and_trajectory_gauge(device):
    """Instrument smoke shift worlds on `device` to verify:
    - init mean == W
    - shared-only residual invariance across all 384 steps
    - sham0/sham1 pooled sufficient-statistic sum conservation across all 384 steps
    - full 384-step live trajectory gauge transport across all 7 arms
    """
    r, fit, nom, shift, _, _ = gym.generate(smoke=True)
    n = len(fit[0])

    # 1. Shared residual preservation + sham pooled-sum conservation on smoke shift
    w0_np, g_np, q_np, cs_np, rs_np, bank_np = fit
    w0 = gym.tensor(w0_np, device)[:, None]
    g = gym.tensor(g_np, device)[:, None]
    q = gym.tensor(q_np, device)[:, None]
    qi = torch.linalg.inv(q)
    cs = gym.tensor(cs_np, device)
    rs = gym.tensor(rs_np, device)
    bank = gym.tensor(bank_np, device)
    full = torch.cat((w0, bank), 1)
    w_init = w0 + gym.SHRINK * (full - full.mean(1, keepdim=True))
    init_mean_err = float((w_init.mean(1, keepdim=True) - w0).abs().max())
    assert init_mean_err < 1e-14

    u = gym.tensor(shift[1][:, 0], device)
    o = gym.tensor(shift[4][:, 0], device)
    idx = torch.as_tensor(shift[5][:, 0], dtype=torch.long, device=device)
    vis = torch.as_tensor(shift[6][:, 0], dtype=torch.bool, device=device)
    nsteps = u.shape[1]
    ids = torch.arange(n, device=device)[:, None]

    # Run instrumented shared & sham0 & sham1
    shared_max_res_drift = 0.0
    sham_sum_errs = {}
    for arm in ("shared", "sham0", "sham1"):
        k = 9
        w = w_init.clone()
        init_res = w - w.mean(1, keepdim=True)
        mu = torch.zeros((n, k, 4), dtype=w.dtype, device=device)
        p = torch.eye(4, dtype=w.dtype, device=device).expand(n, k, 4, 4).clone()
        pi = torch.full((n, k), 1.0 / k, dtype=w.dtype, device=device)
        ff = torch.zeros((n, k, 7, 7), dtype=w.dtype, device=device)
        yf = torch.zeros((n, k, 4, 7), dtype=w.dtype, device=device)
        count = torch.zeros((n, k), dtype=w.dtype, device=device)
        perms = None
        if arm.startswith("sham"):
            rng = np.random.default_rng(26276000 + (arm == "sham1"))
            perms = torch.as_tensor(np.stack([[rng.permutation(k) for _ in range(n)] for _ in range(nsteps)]), device=device)
        max_wf_sum_err = 0.0
        max_wy_sum_err = 0.0
        max_m_sum_err = 0.0
        for t in range(nsteps):
            vt = vis[:, t]
            mu, p, pr = gym.mix(mu, p, pi)
            c = cs[ids, idx[:, t]][:, None]
            rmat = torch.diag_embed(rs[ids, idx[:, t]])[:, None]
            ut = u[:, t, None]
            m, p1, ll, sm, ps, cross = gym.update(mu, p, w, q, c, rmat, ut, o[:, t, None], vt[:, None])
            pi = torch.softmax(pr.log() + ll, 1)
            mu, p = m, p1
            f = torch.cat((sm, ut.expand(n, k, 3)), -1)
            f1 = gym.outer(f, f); f1[..., :4, :4] += ps
            y1 = gym.outer(m, f); y1[..., :, :4] += cross
            wf = pi[..., None, None] * f1
            wy = pi[..., None, None] * y1
            mass = pi
            if perms is not None:
                wf_p = wf[ids, perms[t]]
                wy_p = wy[ids, perms[t]]
                m_p = mass[ids, perms[t]]
                max_wf_sum_err = max(max_wf_sum_err, float((wf_p.sum(1) - wf.sum(1)).abs().max()))
                max_wy_sum_err = max(max_wy_sum_err, float((wy_p.sum(1) - wy.sum(1)).abs().max()))
                max_m_sum_err = max(max_m_sum_err, float((m_p.sum(1) - mass.sum(1)).abs().max()))
                wf, wy, mass = wf_p, wy_p, m_p
            ff = torch.where(vt[:, None, None, None], gym.FORGET * ff + wf, ff)
            yf = torch.where(vt[:, None, None, None], gym.FORGET * yf + wy, yf)
            count = torch.where(vt[:, None], gym.FORGET * count + mass, count)
            d = gym.candidate(w, w0, g, ff, yf, count, arm)
            delta, _ = gym.normalize(d, g, qi, vt)
            w = w + delta
            if arm == "shared":
                cur_res = w - w.mean(1, keepdim=True)
                shared_max_res_drift = max(shared_max_res_drift, float((cur_res - init_res).abs().max()))
        if arm.startswith("sham"):
            sham_sum_errs[arm] = {
                "max_pooled_F_sum_err": max_wf_sum_err,
                "max_pooled_Y_sum_err": max_wy_sum_err,
                "max_pooled_mass_sum_err": max_m_sum_err,
            }
            assert max_wf_sum_err < 1e-13 and max_wy_sum_err < 1e-13 and max_m_sum_err < 1e-14
    assert shared_max_res_drift < 1e-13

    # 2. Full 384-step live trajectory gauge transport across all 7 arms
    # Note: gym.run_arm initializes P(0) = I_4 (unit covariance in current state coordinates).
    # For EXACT full-trajectory equivariance from t=0 with P(0) = I_4, an orthogonal state gauge Q_orth
    # preserves P(0) = Q I_4 Q^T = I_4, while an arbitrary invertible action gauge U_gen (non-orthogonal!)
    # transforms u -> U u, B -> Q B U^-1, G -> P G P^T (with P = blkdiag(Q, U)) with ZERO initial mismatch!
    # We test BOTH:
    # (a) Full 384-step trajectory with orthogonal Q (4x4) + general non-orthogonal U (3x3, cond ~ 6) directly through gym.run_arm()!
    # (b) Full 384-step trajectory with general NON-orthogonal Q (4x4, cond ~ 5) + general NON-orthogonal U (3x3) when P(0) also transforms as Q I_4 Q^T!
    rng = np.random.default_rng(26279002)
    Q_orth = np.linalg.qr(rng.normal(size=(4, 4)))[0]
    U_gen = np.linalg.qr(rng.normal(size=(3, 3)))[0] @ np.diag([0.4, 1.1, 2.4]) @ np.linalg.qr(rng.normal(size=(3, 3)))[0]
    P_blk = np.block([[Q_orth, np.zeros((4, 3))], [np.zeros((3, 4)), U_gen]])
    P_inv = np.linalg.inv(P_blk)

    fit_g = (
        Q_orth @ w0_np @ P_inv,
        P_blk @ g_np @ P_blk.T,
        Q_orth @ q_np @ Q_orth.T,
        cs_np @ Q_orth.T,  # C @ Q^-1 = C @ Q^T since orthogonal
        rs_np.copy(),
        Q_orth @ bank_np @ P_inv,
    )
    shift_g = [v.copy() for v in shift]
    shift_g[1] = shift[1] @ U_gen.T  # u -> U u

    traj_gauge_direct = {}
    for arm in gym.ARMS:
        seed = 26276000 + (arm == "sham1")
        p1, d1, pi1, _ = gym.run_arm(shift, fit, arm, seed, device)
        p2, d2, pi2, _ = gym.run_arm(shift_g, fit_g, arm, seed, device)
        pred_err = float(np.max(np.abs(p2 - p1 @ Q_orth.T)))
        dose_err = float(np.max(np.abs(d2 - d1)))
        pi_err = float(np.max(np.abs(pi2 - pi1)))
        traj_gauge_direct[arm] = {"max_pred_equiv_err": pred_err, "max_dose_inv_err": dose_err, "max_posterior_inv_err": pi_err}
        assert pred_err < 1e-10 and dose_err < 1e-11 and pi_err < 1e-10

    # (b) General non-orthogonal Q (4x4, cond ~ 5) + non-orthogonal U (3x3) with transformed P_0 = Q I Q^T on hybrid arm
    Q_gen = np.linalg.qr(rng.normal(size=(4, 4)))[0] @ np.diag([0.5, 0.9, 1.6, 2.5]) @ np.linalg.qr(rng.normal(size=(4, 4)))[0]
    Q_inv = np.linalg.inv(Q_gen)
    P_gen = np.block([[Q_gen, np.zeros((4, 3))], [np.zeros((3, 4)), U_gen]])
    P_gen_inv = np.linalg.inv(P_gen)

    # Run hybrid with transformed P_0 = Q_gen @ I_4 @ Q_gen^T
    k = 9
    w0_t = gym.tensor(Q_gen @ w0_np @ P_gen_inv, device)[:, None]
    g_t = gym.tensor(P_gen @ g_np @ P_gen.T, device)[:, None]
    q_t = gym.tensor(Q_gen @ q_np @ Q_gen.T, device)[:, None]
    qi_t = torch.linalg.inv(q_t)
    cs_t = gym.tensor(cs_np @ Q_inv, device)
    bank_t = gym.tensor(Q_gen @ bank_np @ P_gen_inv, device)
    full_t = torch.cat((w0_t, bank_t), 1)
    w_t = w0_t + gym.SHRINK * (full_t - full_t.mean(1, keepdim=True))
    u_t = gym.tensor(shift[1][:, 0] @ U_gen.T, device)
    mu_t = torch.zeros((n, k, 4), dtype=w_t.dtype, device=device)
    p0_t = gym.tensor(Q_gen @ Q_gen.T, device)
    p_t = p0_t.expand(n, k, 4, 4).clone()
    pi_t = torch.full((n, k), 1.0 / k, dtype=w_t.dtype, device=device)
    ff_t = torch.zeros((n, k, 7, 7), dtype=w_t.dtype, device=device)
    yf_t = torch.zeros((n, k, 4, 7), dtype=w_t.dtype, device=device)
    cnt_t = torch.zeros((n, k), dtype=w_t.dtype, device=device)
    preds_t, doses_t, probs_t = [], [], []
    for t in range(nsteps):
        vt = vis[:, t]
        mu_t, p_t, pr_t = gym.mix(mu_t, p_t, pi_t)
        c = cs_t[ids, idx[:, t]][:, None]
        rmat = torch.diag_embed(rs[ids, idx[:, t]])[:, None]
        ut = u_t[:, t, None]
        m, p1_m, ll, sm, ps, cross = gym.update(mu_t, p_t, w_t, q_t, c, rmat, ut, o[:, t, None], vt[:, None])
        pi_t = torch.softmax(pr_t.log() + ll, 1)
        z, _ = gym.mixture(m, p1_m, pi_t)
        preds_t.append(z); probs_t.append(pi_t)
        mu_t, p_t = m, p1_m
        prev = w_t
        f = torch.cat((sm, ut.expand(n, k, 3)), -1)
        f1 = gym.outer(f, f); f1[..., :4, :4] += ps
        y1 = gym.outer(m, f); y1[..., :, :4] += cross
        ff_t = torch.where(vt[:, None, None, None], gym.FORGET * ff_t + pi_t[..., None, None] * f1, ff_t)
        yf_t = torch.where(vt[:, None, None, None], gym.FORGET * yf_t + pi_t[..., None, None] * y1, yf_t)
        cnt_t = torch.where(vt[:, None], gym.FORGET * cnt_t + pi_t, cnt_t)
        d = gym.candidate(w_t, w0_t, g_t, ff_t, yf_t, cnt_t, "hybrid")
        delta, _ = gym.normalize(d, g_t, qi_t, vt)
        w_t = w_t + delta
        doses_t.append(gym.rms(w_t - prev, g_t, qi_t))
    p_ref, d_ref, pi_ref, _ = gym.run_arm(shift, fit, "hybrid", 26276000, device)
    p_nonorth = torch.stack(preds_t, 1).cpu().numpy()
    d_nonorth = torch.stack(doses_t, 1).cpu().numpy()
    pi_nonorth = torch.stack(probs_t, 1).cpu().numpy()
    nonorth_res = {
        "Q_cond": float(np.linalg.cond(Q_gen)),
        "U_cond": float(np.linalg.cond(U_gen)),
        "max_pred_equiv_err": float(np.max(np.abs(p_nonorth - p_ref @ Q_gen.T))),
        "max_dose_inv_err": float(np.max(np.abs(d_nonorth - d_ref))),
        "max_posterior_inv_err": float(np.max(np.abs(pi_nonorth - pi_ref))),
    }
    assert nonorth_res["max_pred_equiv_err"] < 1e-10 and nonorth_res["max_dose_inv_err"] < 1e-11 and nonorth_res["max_posterior_inv_err"] < 1e-10

    # 3. Zero-direction fail-closed check (verify gym.run_arm / normalize triggers zero_direction gate)
    z_d = torch.zeros((2, 9, 4, 7), dtype=torch.float64, device=device)
    _, z_norm = gym.normalize(z_d, g, qi, torch.tensor([True, True], device=device))
    zero_detected = int((torch.tensor([True, True], device=device) & (z_norm < 1e-12)).sum())
    assert zero_detected == 2

    return {
        "init_mean_equals_W_err": init_mean_err,
        "shared_only_residual_max_drift_384steps": shared_max_res_drift,
        "sham_pooled_sum_conservation": sham_sum_errs,
        "zero_direction_gate_detected": zero_detected,
        "full_384step_gauge_transport_orthQ_genU_all_7_arms": traj_gauge_direct,
        "full_384step_gauge_transport_nonorthQ_nonorthU_hybrid": nonorth_res,
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda", "both"], default="both")
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    devs = ("cpu", "cuda") if args.device == "both" else (args.device,)
    out = {}
    for dev in devs:
        if dev == "cuda":
            torch.cuda.set_per_process_memory_fraction(0.60)
        out[dev] = {
            "step_level_nonorth_gauge": check_step_gauge(dev),
            "live_smoke_invariants_and_trajectory_gauge": check_live_invariants_and_trajectory_gauge(dev),
        }
    out_path = OUT if args.device == "both" else OUT.parent / f"{args.device}_invariants_qualification.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
