"""Exploratory post-hoc mechanistic dissection of JESTA-11-DEV01.

Strictly exploratory diagnostic analysis on the already-scored 64 development roots.
Does NOT modify gym.py, PROTOCOL.md, MANIFEST.json, or any registered outcome.

Investigates:
1. Primary contrast decomposition (prior vs posterior vs parameter-info weighting).
2. Ground-truth operator tracking error of global, frozen_bank, 9-slot adaptive, pooled_dose, and rls.
3. Exact mechanism ladder explaining why pooled RLS (and pooled_dose and global) outperform the 9-slot bank:
   - fit-world-0 bank initialization mismatch & IMM prior drag
   - single-step unnormalized vs fixed-0.02-norm dose (amplification/under-dosing)
   - cumulative discounted sufficient statistics & prior anchoring
   - blackout updates/decay in RLS vs visible-only RLS
   - multi-slot per-component RLS vs single-slot pooled RLS
"""
import importlib.util
import json
from pathlib import Path
import numpy as np

DEV01 = Path(__file__).resolve().parent
HERE = DEV01.parent
OUT_PATH = DEV01 / "audit_rls_mechanism_replay.json"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def summarize_scores(sc):
    # sc shape (n, 5): early_b, all_b, early_raw, all_raw, black_raw
    return {
        "early_b": float(sc[:, 0].mean()),
        "all_b": float(sc[:, 1].mean()),
        "early_raw": float(sc[:, 2].mean()),
        "all_raw": float(sc[:, 3].mean()),
        "black_raw": float(sc[:, 4].mean()),
    }


def compare_to(sc_arm, sc_ref):
    diff = sc_ref[:, 0] - sc_arm[:, 0]  # positive means sc_arm has LOWER loss than sc_ref
    boot = np.random.default_rng(26185000).integers(0, len(diff), (2000, len(diff)))
    return {
        "ref_minus_arm_early_b": float(diff.mean()),
        "arm_wins": int((diff > 0).sum()),
        "arm_losses": int((diff < 0).sum()),
        "ci95": np.quantile(diff[boot].mean(1), [0.025, 0.975]).tolist(),
    }


def run_reference_extra(gym, r, data, fit, seeds):
    _, u, _, _, o, idx, vis, *_ = [v[:, 0] for v in data]
    w, g, q, _, _, bank = fit
    n, B, D, F, T = len(w), gym.B, gym.D, gym.F, gym.T
    models = np.concatenate((w[:, None], bank), 1)
    mu = np.zeros((n, B, D))
    p = np.broadcast_to(np.eye(D), (n, B, D, D)).copy()
    prior = np.full((n, B), 0.85 / (B - 1))
    prior[:, 0] = 0.15
    pi = prior.copy()
    lam = np.repeat(np.stack([0.2 * np.kron(qi, np.linalg.inv(gi)) for qi, gi in zip(q, g)])[:, None], B, axis=1)
    slots = {k: [] for k in ("parameter", "posterior", "state_kl", "prior_only", "info_only", "post_info")}
    for t in range(T):
        mu, p, pr = r.mix(mu, p, pi, prior)
        c, rn = r.sensor(fit, idx, t)
        a = models[..., :D]
        v = gym.sym(a @ p @ gym.tr(a) + q[:, None])
        mean = gym.mv(a, mu) + gym.mv(models[..., D:], u[:, t, None])
        f = np.concatenate((mu, np.broadcast_to(u[:, t, None], (n, B, F - D))), -1)
        h = gym.design(c, f)
        noise = gym.sym(c @ v @ gym.tr(c) + rn)
        info, lam = gym.parameter_step(lam, h, noise, vis[:, t, None])
        slots["parameter"].append(np.argmax(pr * info, axis=1))
        slots["prior_only"].append(np.argmax(pr, axis=1))
        slots["info_only"].append(np.argmax(info, axis=1))
        m, p1, ll, *_ = r.update(mu, p, models, q[:, None], c, rn, u[:, t, None], o[:, t, None], vis[:, t, None])
        pi = r.softmax(np.log(pr) + ll)
        d = m - mean
        kl = 0.5 * (
            np.trace(np.linalg.solve(v, p1), axis1=-2, axis2=-1)
            + np.sum(d * gym.mv(np.linalg.inv(v), d), -1)
            - D
            + np.linalg.slogdet(v)[1]
            - np.linalg.slogdet(p1)[1]
        )
        slots["posterior"].append(pi.argmax(1))
        slots["state_kl"].append((pi * np.maximum(0.0, kl)).argmax(1))
        slots["post_info"].append((pi * info).argmax(1))
        mu, p = m, p1
    return {k: np.where(vis, np.stack(v, 1), -1) for k, v in slots.items()}


def run_bank_variant(gym, r, data, fit, schedule=None, init_all_W=False, dose=0.02, normalize=True, haz_override=None, split_all_slots_by_pi=False, anchor_W=False):
    x, u, _, _, o, idx, vis, _, early, mode, truew, *_ = [v[:, 0] for v in data]
    w, g, q, _, _, bank = fit
    n, B, D, F, T = len(w), gym.B, gym.D, gym.F, gym.T
    hi = np.linalg.inv(q)
    if init_all_W:
        models = np.repeat(w[:, None], B, axis=1).copy()
    else:
        models = np.concatenate((w[:, None], bank), 1).copy()
    mu = np.zeros((n, B, D))
    p = np.broadcast_to(np.eye(D), (n, B, D, D)).copy()
    prior = np.full((n, B), 0.85 / (B - 1))
    prior[:, 0] = 0.15
    pi = prior.copy()
    old_haz = r.HAZ
    if haz_override is not None:
        r.HAZ = haz_override
    out = []
    op_err_eff = []
    op_err_min = []
    cum_metric = np.zeros(n)
    try:
        for t in range(T):
            mu, p, pr = r.mix(mu, p, pi, prior)
            c, rn = r.sensor(fit, idx, t)
            m, p1, ll, sm, ps, cross, _ = r.update(mu, p, models, q[:, None], c, rn, u[:, t, None], o[:, t, None], vis[:, t, None])
            pi = r.softmax(np.log(pr) + ll)
            z, _ = r.mixture(m, p1, pi)
            out.append(z)
            # Audit ground-truth operator tracking error
            wt = truew[np.arange(n), mode[:, t]]  # (n, D, F)
            meff = np.sum(pi[..., None, None] * models, axis=1)
            op_err_eff.append(np.linalg.norm(meff - wt, axis=(-1, -2)))
            op_err_min.append(np.linalg.norm(models - wt[:, None], axis=(-1, -2)).min(axis=1))

            f = np.concatenate((sm, np.broadcast_to(u[:, t, None], (n, B, F - D))), -1)
            ff = gym.outer(f, f)
            yf = gym.outer(m, f)
            ff[..., :D, :D] += ps
            yf[..., :, :D] += cross
            if schedule is not None or split_all_slots_by_pi:
                d_raw = gym.tr(np.linalg.solve(gym.tr(ff + gym.REG * g[:, None]), gym.tr(yf - models @ ff)))
                if split_all_slots_by_pi:
                    # Update all slots weighted by pi, total metric norm across slots = dose on visible
                    d_w = pi[..., None, None] * d_raw
                    tot_norm = gym.metric_norm(d_w, g[:, None], hi[:, None]).sum(axis=1)
                    scale = np.where(vis[:, t] & (tot_norm > 1e-12), dose / np.maximum(tot_norm, 1e-30), 0.0) if normalize else vis[:, t].astype(float)
                    d = d_w * scale[:, None, None, None]
                else:
                    active = np.zeros((n, B), bool)
                    ids = np.flatnonzero(vis[:, t])
                    active[ids, schedule[ids, t]] = True
                    if normalize:
                        n_raw = gym.metric_norm(d_raw, g[:, None], hi[:, None])
                        d = d_raw * np.where(active, dose / np.maximum(n_raw, 1e-30), 0.0)[..., None, None]
                    else:
                        d = d_raw * active[..., None, None]
                cum_metric += gym.metric_norm(d, g[:, None], hi[:, None]).sum(axis=1)
                models = models + d
            mu, p = m, p1
    finally:
        r.HAZ = old_haz
    preds = np.stack(out, 1)
    return r.score(preds, data), {
        "op_err_eff_post96": float(np.stack(op_err_eff, 1)[:, 96:].mean()),
        "op_err_eff_early": float((np.stack(op_err_eff, 1)[:, 96:] * early[:, 96:]).sum() / early[:, 96:].sum()),
        "op_err_min_post96": float(np.stack(op_err_min, 1)[:, 96:].mean()),
        "cum_metric_per_root_mean": float(cum_metric.mean()),
    }


def run_single_slot_variant(gym, r, data, fit, mode_name, dose=0.02, gamma=0.98, reg=6.0):
    x, u, _, _, o, idx, vis, _, early, mode, truew, *_ = [v[:, 0] for v in data]
    w, g, q, _, _, _ = fit
    n, D, F, T = len(w), gym.D, gym.F, gym.T
    hi = np.linalg.inv(q)
    current = w.copy()
    mu = np.zeros((n, 1, D))
    P = np.broadcast_to(np.eye(D), (n, 1, D, D)).copy()
    pi = np.ones((n, 1))
    ff = np.zeros((n, F, F))
    yf = np.zeros((n, D, F))
    out = []
    op_err = []
    cum_metric = np.zeros(n)
    vis_step_norms = []
    blk_step_norms = []

    for t in range(T):
        c, rn = r.sensor(fit, idx, t)
        m, P1, ll, sm, Ps, cross, _ = r.update(mu, P, current[:, None], q[:, None], c, rn, u[:, t, None], o[:, t, None], vis[:, t, None])
        z, _ = r.mixture(m, P1, pi)
        out.append(z)
        wt = truew[np.arange(n), mode[:, t]]
        op_err.append(np.linalg.norm(current - wt, axis=(-1, -2)))

        a_mom, b_mom = r.moments(m, P1, sm, Ps, cross, u[:, t, None], pi)
        v_t = vis[:, t]
        new_current = current.copy()

        if mode_name == "global":
            pass
        elif mode_name == "pooled_dose":
            d_raw = gym.tr(np.linalg.solve(gym.tr(a_mom + reg * g), gym.tr(b_mom - current @ a_mom)))
            n_raw = gym.metric_norm(d_raw, g, hi)
            d = d_raw * np.where(v_t, dose / np.maximum(n_raw, 1e-30), 0.0)[:, None, None]
            new_current = current + d
        elif mode_name == "pooled_unnorm_vis":
            d_raw = gym.tr(np.linalg.solve(gym.tr(a_mom + reg * g), gym.tr(b_mom - current @ a_mom)))
            d = d_raw * v_t[:, None, None]
            new_current = current + d
        elif mode_name == "pooled_unnorm_vis_anchored":
            # Same single-step ridge update, but anchored to W instead of current:
            # Wait: single-step (b_mom + 6 W G)(a_mom + 6 G)^-1 shrinks strongly to W.
            # Compare instead leaky anchor toward W: M_t = M_{t-1} + D_t - 0.02*(M_{t-1} - W)
            d_raw = gym.tr(np.linalg.solve(gym.tr(a_mom + reg * g), gym.tr(b_mom - current @ a_mom)))
            new_current = current + d_raw * v_t[:, None, None] - 0.02 * (current - w)
        elif mode_name == "rls_full":
            ff = gamma * ff + a_mom
            yf = gamma * yf + b_mom
            new_current = (yf + reg * w @ g) @ np.linalg.inv(ff + reg * g)
        elif mode_name == "rls_vis_only":
            ff = np.where(v_t[:, None, None], gamma * ff + a_mom, ff)
            yf = np.where(v_t[:, None, None], gamma * yf + b_mom, yf)
            cand = (yf + reg * w @ g) @ np.linalg.inv(ff + reg * g)
            new_current = np.where(v_t[:, None, None], cand, current)
        elif mode_name == "rls_vis_plus_blackout_decay":
            ff = gamma * ff + np.where(v_t[:, None, None], a_mom, 0.0)
            yf = gamma * yf + np.where(v_t[:, None, None], b_mom, 0.0)
            new_current = (yf + reg * w @ g) @ np.linalg.inv(ff + reg * g)
        elif mode_name == "rls_full_no_prior_anchor":
            # Discounted cumulative stats anchored to INITIAL W only via tiny ridge 1e-2*G (tests prior anchoring!)
            ff = gamma * ff + a_mom
            yf = gamma * yf + b_mom
            new_current = (yf + 0.1 * w @ g) @ np.linalg.inv(ff + 0.1 * g)
        elif mode_name == "rls_dir_norm_dose_vis":
            # Keep exact RLS sufficient-stat target direction, but normalize step to exact metric norm `dose` on visible steps!
            ff = np.where(v_t[:, None, None], gamma * ff + a_mom, ff)
            yf = np.where(v_t[:, None, None], gamma * yf + b_mom, yf)
            target = (yf + reg * w @ g) @ np.linalg.inv(ff + reg * g)
            d_raw = target - current
            n_raw = gym.metric_norm(d_raw, g, hi)
            d = d_raw * np.where(v_t & (n_raw > 1e-12), dose / np.maximum(n_raw, 1e-30), 0.0)[:, None, None]
            new_current = current + d
        elif mode_name == "rls_full_dir_norm_dose_vis":
            # Full RLS target (with blackout decay/moments), moved by exact fixed dose on visible steps only
            ff = gamma * ff + a_mom
            yf = gamma * yf + b_mom
            target = (yf + reg * w @ g) @ np.linalg.inv(ff + reg * g)
            d_raw = target - current
            n_raw = gym.metric_norm(d_raw, g, hi)
            d = d_raw * np.where(v_t & (n_raw > 1e-12), dose / np.maximum(n_raw, 1e-30), 0.0)[:, None, None]
            new_current = current + d
        elif mode_name == "rls_capped_at_dose_vis":
            # Visible-only RLS, capped (not amplified!) at max metric norm `dose`
            ff = np.where(v_t[:, None, None], gamma * ff + a_mom, ff)
            yf = np.where(v_t[:, None, None], gamma * yf + b_mom, yf)
            target = (yf + reg * w @ g) @ np.linalg.inv(ff + reg * g)
            d_raw = target - current
            n_raw = gym.metric_norm(d_raw, g, hi)
            scale = np.where(v_t, np.minimum(1.0, dose / np.maximum(n_raw, 1e-30)), 0.0)
            new_current = current + d_raw * scale[:, None, None]
        elif mode_name == "pooled_capped_at_dose_vis":
            # Single-step direction D, capped (NOT amplified!) at max metric norm `dose`
            d_raw = gym.tr(np.linalg.solve(gym.tr(a_mom + reg * g), gym.tr(b_mom - current @ a_mom)))
            n_raw = gym.metric_norm(d_raw, g, hi)
            scale = np.where(v_t, np.minimum(1.0, dose / np.maximum(n_raw, 1e-30)), 0.0)
            new_current = current + d_raw * scale[:, None, None]
        else:
            raise ValueError(mode_name)

        dm = new_current - current
        mn = gym.metric_norm(dm, g, hi)
        cum_metric += mn
        if v_t.any():
            vis_step_norms.append(mn[v_t])
        if (~v_t).any():
            blk_step_norms.append(mn[~v_t])
        current = new_current
        mu, P = m, P1

    preds = np.stack(out, 1)
    v_all = np.concatenate(vis_step_norms)
    b_all = np.concatenate(blk_step_norms)
    return r.score(preds, data), {
        "op_err_post96": float(np.stack(op_err, 1)[:, 96:].mean()),
        "op_err_early": float((np.stack(op_err, 1)[:, 96:] * early[:, 96:]).sum() / early[:, 96:].sum()),
        "cum_metric_per_root_mean": float(cum_metric.mean()),
        "vis_step_metric_mean": float(v_all.mean()),
        "vis_step_metric_median": float(np.median(v_all)),
        "blk_step_metric_mean": float(b_all.mean()),
    }


def run_bank9_per_slot_rls(gym, r, data, fit, init_all_W=False, vis_only=False, gamma=0.98):
    x, u, _, _, o, idx, vis, _, early, mode, truew, *_ = [v[:, 0] for v in data]
    w, g, q, _, _, bank = fit
    n, B, D, F, T = len(w), gym.B, gym.D, gym.F, gym.T
    hi = np.linalg.inv(q)
    init_ops = np.repeat(w[:, None], B, axis=1).copy() if init_all_W else np.concatenate((w[:, None], bank), 1).copy()
    models = init_ops.copy()
    mu = np.zeros((n, B, D))
    p = np.broadcast_to(np.eye(D), (n, B, D, D)).copy()
    prior = np.full((n, B), 0.85 / (B - 1))
    prior[:, 0] = 0.15
    pi = prior.copy()
    ff = np.zeros((n, B, F, F))
    yf = np.zeros((n, B, D, F))
    out = []
    op_err_eff = []
    cum_metric = np.zeros(n)

    for t in range(T):
        mu, p, pr = r.mix(mu, p, pi, prior)
        c, rn = r.sensor(fit, idx, t)
        m, p1, ll, sm, ps, cross, _ = r.update(mu, p, models, q[:, None], c, rn, u[:, t, None], o[:, t, None], vis[:, t, None])
        pi = r.softmax(np.log(pr) + ll)
        z, _ = r.mixture(m, p1, pi)
        out.append(z)
        wt = truew[np.arange(n), mode[:, t]]
        meff = np.sum(pi[..., None, None] * models, axis=1)
        op_err_eff.append(np.linalg.norm(meff - wt, axis=(-1, -2)))

        f = np.concatenate((sm, np.broadcast_to(u[:, t, None], (n, B, F - D))), -1)
        ff_s = gym.outer(f, f)
        yf_s = gym.outer(m, f)
        ff_s[..., :D, :D] += ps
        yf_s[..., :, :D] += cross
        # Responsibility-weighted per-slot RLS anchored at each slot's initial operator
        v_t = vis[:, t]
        if vis_only:
            upd = v_t[:, None, None, None]
            ff = np.where(upd, gamma * ff + pi[..., None, None] * ff_s, ff)
            yf = np.where(upd, gamma * yf + pi[..., None, None] * yf_s, yf)
            cand = (yf + 6.0 * init_ops @ g[:, None]) @ np.linalg.inv(ff + 6.0 * g[:, None])
            new_models = np.where(upd, cand, models)
        else:
            ff = gamma * ff + pi[..., None, None] * ff_s
            yf = gamma * yf + pi[..., None, None] * yf_s
            new_models = (yf + 6.0 * init_ops @ g[:, None]) @ np.linalg.inv(ff + 6.0 * g[:, None])
        cum_metric += gym.metric_norm(new_models - models, g[:, None], hi[:, None]).sum(axis=1)
        models = new_models
        mu, p = m, p1

    preds = np.stack(out, 1)
    return r.score(preds, data), {
        "op_err_eff_post96": float(np.stack(op_err_eff, 1)[:, 96:].mean()),
        "op_err_eff_early": float((np.stack(op_err_eff, 1)[:, 96:] * early[:, 96:]).sum() / early[:, 96:].sum()),
        "cum_metric_per_root_mean": float(cum_metric.mean()),
    }


def main():
    gym = load_module("jesta11_gym", HERE / "gym.py")
    r = gym.dependency()
    n = 64
    r.R = n
    old_t = r.template
    r.template = lambda i: old_t(i + 20000)

    trseeds = np.arange(n * 4).reshape(n, 4) + 26182000
    no = np.arange(n).reshape(n, 1) + 26183000
    sh = np.arange(n).reshape(n, 1) + 26184000
    td, _ = r.dataset(trseeds, False)
    nd, _ = r.dataset(no, False)
    sd, _ = r.dataset(sh, True)
    fit = r.fitbank(td)
    w, g, q, _, _, bank = fit
    hi = np.linalg.inv(q)

    results = {"exploratory_notice": "Post-hoc mechanistic dissection on already-scored 64 development roots; not part of registered inference."}

    # 1. Ground-truth initial operator quality: W vs fit-world-0 bank against dev-world true modes
    init_audit = {}
    for cond_name, data in (("nominal", nd), ("shift", sd)):
        truew = data[10][:, 0]  # (n, K=4, D, F)
        # Distance of W to each of the 4 dev modes
        dW_frob = np.linalg.norm(w[:, None] - truew, axis=(-1, -2))  # (n, 4)
        dW_met = gym.metric_norm(w[:, None] - truew, g[:, None], hi[:, None])
        # Distance of each of the 8 bank slots to each of the 4 dev modes: (n, 8, 4)
        dB_frob = np.linalg.norm(bank[:, :, None] - truew[:, None, :], axis=(-1, -2))
        dB_met = gym.metric_norm(bank[:, :, None] - truew[:, None, :], g[:, None, None], hi[:, None, None])
        # Distance of bank slots from W itself
        dBW_frob = np.linalg.norm(bank - w[:, None], axis=(-1, -2))
        # How often is W closer to a dev mode than the MEAN bank slot, or closer than ALL 8 bank slots?
        W_beats_mean_bank = float(np.mean(dW_frob < dB_frob.mean(axis=1)))
        W_beats_best_bank = float(np.mean(dW_frob < dB_frob.min(axis=1)))
        init_audit[cond_name] = {
            "W_to_true_modes_frob_mean": float(dW_frob.mean()),
            "bank_to_true_modes_frob_mean": float(dB_frob.mean()),
            "bank_best_slot_to_true_mode_frob_mean": float(dB_frob.min(axis=1).mean()),
            "W_to_true_modes_metric_mean": float(dW_met.mean()),
            "bank_to_true_modes_metric_mean": float(dB_met.mean()),
            "bank_best_slot_to_true_mode_metric_mean": float(dB_met.min(axis=1).mean()),
            "bank_spread_from_W_frob_mean": float(dBW_frob.mean()),
            "frac_dev_modes_W_closer_than_mean_bank": W_beats_mean_bank,
            "frac_dev_modes_W_closer_than_best_bank": W_beats_best_bank,
        }
    results["initial_bank_vs_global_ground_truth"] = init_audit

    # Run mechanistic ablations on shift (and key ones on nominal)
    for cond_name, data, seeds in (("shift", sd, sh[:, 0]), ("nominal", nd, no[:, 0])):
        sched = run_reference_extra(gym, r, data, fit, seeds)
        cond_res = {"primary_schedule_decomposition": {}, "bank_vs_single_slot": {}, "rls_mechanism_ladder": {}}

        # Primary decomposition (9-slot matched 0.02 dose)
        sc_param, m_param = run_bank_variant(gym, r, data, fit, schedule=sched["parameter"])
        for name in ("parameter", "prior_only", "posterior", "post_info", "info_only", "state_kl"):
            sc, meta = run_bank_variant(gym, r, data, fit, schedule=sched[name])
            cond_res["primary_schedule_decomposition"][name] = {
                "metrics": summarize_scores(sc),
                "vs_parameter": compare_to(sc, sc_param),
                "meta": meta,
            }

        # Bank vs single-slot decomposition
        sc_frozen, m_frozen = run_bank_variant(gym, r, data, fit, schedule=None)
        sc_b_initW, m_b_initW = run_bank_variant(gym, r, data, fit, schedule=sched["parameter"], init_all_W=True)
        sc_b_initW_post, m_b_initW_post = run_bank_variant(gym, r, data, fit, schedule=sched["posterior"], init_all_W=True)
        sc_b_nohaz, m_b_nohaz = run_bank_variant(gym, r, data, fit, schedule=sched["parameter"], haz_override=0.0)
        sc_b_unnorm, m_b_unnorm = run_bank_variant(gym, r, data, fit, schedule=sched["parameter"], normalize=False)
        sc_b_splitpi, m_b_splitpi = run_bank_variant(gym, r, data, fit, schedule=None, split_all_slots_by_pi=True, dose=0.02)
        sc_b_rls, m_b_rls = run_bank9_per_slot_rls(gym, r, data, fit, init_all_W=False, vis_only=False)
        sc_b_rls_vis, m_b_rls_vis = run_bank9_per_slot_rls(gym, r, data, fit, init_all_W=False, vis_only=True)
        sc_b_rls_initW, m_b_rls_initW = run_bank9_per_slot_rls(gym, r, data, fit, init_all_W=True, vis_only=False)

        for lbl, sc, meta in [
            ("frozen_bank", sc_frozen, m_frozen),
            ("bank9_parameter_002", sc_param, m_param),
            ("bank9_initW_parameter_002", sc_b_initW, m_b_initW),
            ("bank9_initW_posterior_002", sc_b_initW_post, m_b_initW_post),
            ("bank9_haz0_parameter_002", sc_b_nohaz, m_b_nohaz),
            ("bank9_unnorm_raw_D_parameter", sc_b_unnorm, m_b_unnorm),
            ("bank9_split_all_slots_by_pi_002", sc_b_splitpi, m_b_splitpi),
            ("bank9_per_slot_rls_full", sc_b_rls, m_b_rls),
            ("bank9_per_slot_rls_vis_only", sc_b_rls_vis, m_b_rls_vis),
            ("bank9_initW_per_slot_rls_full", sc_b_rls_initW, m_b_rls_initW),
        ]:
            cond_res["bank_vs_single_slot"][lbl] = {
                "metrics": summarize_scores(sc),
                "vs_parameter": compare_to(sc, sc_param),
                "meta": meta,
            }

        # Single-slot RLS mechanism ladder
        ladder_specs = [
            ("M0_global", "global", 0.0, 0.98),
            ("M1_pooled_dose_002", "pooled_dose", 0.02, 0.98),
            ("M1b_pooled_dose_005", "pooled_dose", 0.05, 0.98),
            ("M1c_pooled_dose_010", "pooled_dose", 0.10, 0.98),
            ("M1d_pooled_dose_015", "pooled_dose", 0.15, 0.98),
            ("M2_pooled_unnorm_vis", "pooled_unnorm_vis", 0.0, 0.98),
            ("M2b_pooled_capped_002_vis", "pooled_capped_at_dose_vis", 0.02, 0.98),
            ("M2c_pooled_unnorm_vis_leaky_anchor", "pooled_unnorm_vis_anchored", 0.0, 0.98),
            ("M3_rls_dir_norm_002_vis", "rls_dir_norm_dose_vis", 0.02, 0.98),
            ("M3b_rls_full_dir_norm_002_vis", "rls_full_dir_norm_dose_vis", 0.02, 0.98),
            ("M3c_rls_capped_002_vis", "rls_capped_at_dose_vis", 0.02, 0.98),
            ("M4_rls_vis_only", "rls_vis_only", 0.0, 0.98),
            ("M5_rls_vis_plus_blackout_decay", "rls_vis_plus_blackout_decay", 0.0, 0.98),
            ("M6_rls_full_no_prior_anchor", "rls_full_no_prior_anchor", 0.0, 0.98),
            ("M7_rls_full", "rls_full", 0.0, 0.98),
        ]
        sc_rls_full = None
        ladder_scores = {}
        for lbl, mname, ds, gm in ladder_specs:
            sc, meta = run_single_slot_variant(gym, r, data, fit, mname, dose=ds, gamma=gm)
            ladder_scores[lbl] = (sc, meta)
            if lbl == "M7_rls_full":
                sc_rls_full = sc
        for lbl, (sc, meta) in ladder_scores.items():
            cond_res["rls_mechanism_ladder"][lbl] = {
                "metrics": summarize_scores(sc),
                "vs_parameter": compare_to(sc, sc_param),
                "vs_rls_full": compare_to(sc, sc_rls_full),
                "meta": meta,
            }

        results[cond_name] = cond_res

    OUT_PATH.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")

    print("\n=== INITIAL BANK VS GLOBAL GROUND TRUTH ===")
    print(json.dumps(results["initial_bank_vs_global_ground_truth"], indent=2))

    for cond_name in ("shift", "nominal"):
        print(f"\n================ {cond_name.upper()} ================")
        print("--- Primary Schedule Decomposition (9-slot, dose=0.02) ---")
        for k, v in results[cond_name]["primary_schedule_decomposition"].items():
            m = v["metrics"]
            d = v["vs_parameter"]["ref_minus_arm_early_b"]
            print(f"  {k:14s}: early_b={m['early_b']:.6f} all_b={m['all_b']:.6f} all_raw={m['all_raw']:.6f}  gain_vs_param={d:+.6f} (wins={v['vs_parameter']['arm_wins']}/64)")
        print("--- Bank vs Single-Slot Ablations ---")
        for k, v in results[cond_name]["bank_vs_single_slot"].items():
            m = v["metrics"]
            d = v["vs_parameter"]["ref_minus_arm_early_b"]
            print(f"  {k:34s}: early_b={m['early_b']:.6f} all_raw={m['all_raw']:.6f} gain_vs_param={d:+.6f} op_err={v['meta']['op_err_eff_post96']:.4f} cum_met={v['meta']['cum_metric_per_root_mean']:.2f}")
        print("--- Single-Slot RLS Mechanism Ladder ---")
        for k, v in results[cond_name]["rls_mechanism_ladder"].items():
            m = v["metrics"]
            dp = v["vs_parameter"]["ref_minus_arm_early_b"]
            dr = v["vs_rls_full"]["ref_minus_arm_early_b"]
            print(f"  {k:34s}: early_b={m['early_b']:.6f} all_raw={m['all_raw']:.6f} vs_param={dp:+.6f} vs_rls={dr:+.6f} op_err={v['meta']['op_err_post96']:.4f} vis_step={v['meta']['vis_step_metric_mean']:.4f} cum_met={v['meta']['cum_metric_per_root_mean']:.2f}")


if __name__ == "__main__":
    main()
