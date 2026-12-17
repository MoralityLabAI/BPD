"""Read-only telemetry & mechanistic audit for JESTA-11-DEV01.

Does not modify gym.py or any registered protocol parameters.
Audits:
- All 11 arms and 10 registered contrasts (plus descriptive sign-test / Holm p-values)
- Parameter covariance spectrum, contraction, blackout invariance
- Prospective parameter information scores (by visibility, quantiles, temporal profile, sensor conditioning, correlation with subsequent error)
- Component selection entropy, concentration, switch rate, prior/posterior/info agreement
- Actual per-step metric displacement, raw direction norm & amplification factor, raw Frobenius displacement
- Blackout fixed points, posterior normalization, covariance PSD, operator spectral radius & 2-norm stability
"""
import importlib.util
import json
import math
from pathlib import Path
import numpy as np

DEV01 = Path(__file__).resolve().parent
HERE = DEV01.parent
RECEIPT_PATH = HERE / "runs" / "dev01" / "receipt.json"
RECEIPT_XZ_PATH = DEV01 / "receipt.json.xz"
OUT_PATH = DEV01 / "audit_telemetry_replay.json"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def quantiles(arr, qs=(0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0)):
    a = np.asarray(arr, dtype=np.float64).ravel()
    if a.size == 0:
        return {}
    vals = np.quantile(a, qs)
    out = {"count": int(a.size), "mean": float(a.mean()), "std": float(a.std(ddof=0))}
    for q, v in zip(qs, vals):
        label = {0.0: "min", 1.0: "max", 0.5: "median"}.get(q, f"p{int(round(q*100)):02d}")
        out[label] = float(v)
    return out


def exact_two_sided_sign_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def holm_adjust(pvals_dict):
    items = sorted(pvals_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * p)
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def spearman_corr(x, y):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt(np.sum(rx * rx) * np.sum(ry * ry))
    return float(np.sum(rx * ry) / denom) if denom > 0 else 0.0


def pearson_corr(x, y):
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    x = x - x.mean()
    y = y - y.mean()
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
    return float(np.sum(x * y) / denom) if denom > 0 else 0.0


def shannon_entropy_bits(counts):
    c = np.asarray(counts, dtype=np.float64)
    tot = c.sum()
    if tot <= 0:
        return 0.0
    p = c / tot
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def audit_condition(gym, r, data, fit, seeds, cond_name):
    x_true, u, _, _, o, idx, vis, end, early, mode, truew, truec, sd = [v[:, 0] for v in data]
    w, g, q, c_fit, rn_fit, bank = fit
    n, B, D, F, T = len(w), gym.B, gym.D, gym.F, gym.T
    hi = np.linalg.inv(q)

    # 1. Instrumented reference pass (identical arithmetic to gym.reference)
    models_ref = np.concatenate((w[:, None], bank), 1)
    mu = np.zeros((n, B, D))
    p = np.broadcast_to(np.eye(D), (n, B, D, D)).copy()
    prior = np.full((n, B), 0.85 / (B - 1))
    prior[:, 0] = 0.15
    pi = prior.copy()
    lam = np.repeat(np.stack([0.2 * np.kron(qi, np.linalg.inv(gi)) for qi, gi in zip(q, g)])[:, None], B, axis=1)
    lam_init = lam.copy()

    rng0 = [np.random.default_rng(int(s) + 900001) for s in seeds]
    rng1 = [np.random.default_rng(int(s) + 900002) for s in seeds]
    age = np.zeros(n, int)

    slots = {k: [] for k in ("parameter", "posterior", "state_kl", "roundrobin", "random0", "random1", "prior_only", "info_only", "post_info")}
    scores = []
    priors_hist = []
    posts_hist = []
    kl_hist = []
    ref_preds = []
    sensor_noise_trace = []
    sensor_c_cond = []
    lam_min_eig_t = []
    lam_trace_t = []
    lam_logdet_t = []
    lam_blackout_max = 0.0

    for t in range(T):
        mu, p, pr = r.mix(mu, p, pi, prior)
        c, rn = r.sensor(fit, idx, t)
        a = models_ref[..., :D]
        v = gym.sym(a @ p @ gym.tr(a) + q[:, None])
        mean = gym.mv(a, mu) + gym.mv(models_ref[..., D:], u[:, t, None])
        f = np.concatenate((mu, np.broadcast_to(u[:, t, None], (n, B, F - D))), -1)
        h = gym.design(c, f)
        noise = gym.sym(c @ v @ gym.tr(c) + rn)
        info, next_lam = gym.parameter_step(lam, h, noise, vis[:, t, None])
        if (~vis[:, t]).any():
            lam_blackout_max = max(lam_blackout_max, float(np.max(np.abs((next_lam - lam)[~vis[:, t]]))))
        lam = next_lam
        eigs = np.linalg.eigvalsh(lam)
        lam_min_eig_t.append(float(eigs.min()))
        lam_trace_t.append(np.trace(lam, axis1=-2, axis2=-1).copy())
        _, ld = np.linalg.slogdet(lam)
        lam_logdet_t.append(ld.copy())

        scores.append(info)
        priors_hist.append(pr.copy())
        sensor_noise_trace.append(np.trace(rn[:, 0], axis1=-2, axis2=-1).copy())
        sv = np.linalg.svd(c[:, 0], compute_uv=False)
        sensor_c_cond.append((sv[:, 0] / np.maximum(sv[:, -1], 1e-30)).copy())

        slots["parameter"].append(np.argmax(pr * info, axis=1))
        slots["prior_only"].append(np.argmax(pr, axis=1))
        slots["info_only"].append(np.argmax(info, axis=1))

        m, p1, ll, *_ = r.update(mu, p, models_ref, q[:, None], c, rn, u[:, t, None], o[:, t, None], vis[:, t, None])
        pi = r.softmax(np.log(pr) + ll)
        d = m - mean
        kl = 0.5 * (
            np.trace(np.linalg.solve(v, p1), axis1=-2, axis2=-1)
            + np.sum(d * gym.mv(np.linalg.inv(v), d), -1)
            - D
            + np.linalg.slogdet(v)[1]
            - np.linalg.slogdet(p1)[1]
        )
        kl = np.maximum(0.0, kl)
        kl_hist.append(kl)
        posts_hist.append(pi.copy())
        slots["posterior"].append(pi.argmax(1))
        slots["state_kl"].append((pi * kl).argmax(1))
        slots["post_info"].append((pi * info).argmax(1))
        slots["roundrobin"].append(age % B)
        age += vis[:, t]
        slots["random0"].append(np.array([s.integers(B) for s in rng0]))
        slots["random1"].append(np.array([s.integers(B) for s in rng1]))
        ref_preds.append(r.mixture(m, p1, pi)[0])
        mu, p = m, p1

    sched = {k: np.where(vis, np.stack(v, 1), -1) for k, v in slots.items()}
    scores_arr = np.stack(scores, 1)  # (n, T, B)
    priors_arr = np.stack(priors_hist, 1)  # (n, T, B)
    posts_arr = np.stack(posts_hist, 1)  # (n, T, B)
    kl_arr = np.stack(kl_hist, 1)  # (n, T, B)
    ref_preds_arr = np.stack(ref_preds, 1)  # (n, T, D)
    lam_trace_arr = np.stack(lam_trace_t, 1)  # (n, T, B)
    lam_logdet_arr = np.stack(lam_logdet_t, 1)  # (n, T, B)
    rn_tr_arr = np.stack(sensor_noise_trace, 1)  # (n, T)
    c_cond_arr = np.stack(sensor_c_cond, 1)  # (n, T)

    # Covariance audit
    init_eigs = np.linalg.eigvalsh(lam_init)
    final_eigs = np.linalg.eigvalsh(lam)
    init_tr = np.trace(lam_init, axis1=-2, axis2=-1)
    final_tr = np.trace(lam, axis1=-2, axis2=-1)
    _, init_ld = np.linalg.slogdet(lam_init)
    _, final_ld = np.linalg.slogdet(lam)
    # Cross-slot variation of final covariance trace within each root
    final_tr_cv = final_tr.std(axis=1) / final_tr.mean(axis=1)
    final_tr_ratio = final_tr.max(axis=1) / final_tr.min(axis=1)

    cov_audit = {
        "init_min_eig": float(init_eigs.min()),
        "init_max_eig": float(init_eigs.max()),
        "init_trace_mean": float(init_tr.mean()),
        "final_min_eig": float(final_eigs.min()),
        "final_max_eig": float(final_eigs.max()),
        "global_min_eig_all_steps": float(min(lam_min_eig_t)),
        "blackout_max_abs_change": float(lam_blackout_max),
        "final_trace_mean": float(final_tr.mean()),
        "trace_retention_ratio": quantiles(final_tr / init_tr),
        "half_logdet_reduction_nats": quantiles(0.5 * (init_ld - final_ld)),
        "slot0_vs_bank_final_trace_ratio": float(final_tr[:, 0].mean() / final_tr[:, 1:].mean()),
        "within_root_final_trace_cv": quantiles(final_tr_cv),
        "within_root_final_trace_max_over_min": quantiles(final_tr_ratio),
    }

    # Information score audit
    vis_mask = vis  # (n, T)
    post_warm = np.zeros((n, T), bool)
    post_warm[:, 96:] = True
    vis_post = vis_mask & post_warm
    vis_early = vis_post & early
    vis_steady = vis_post & (~early)

    vis_scores = scores_arr[vis_mask]  # (N_vis, B)
    black_scores = scores_arr[~vis_mask]
    weighted_vis = (priors_arr * scores_arr)[vis_mask]
    chosen_slot_vis = sched["parameter"][vis_mask]
    chosen_info_vis = vis_scores[np.arange(len(chosen_slot_vis)), chosen_slot_vis]
    chosen_w_vis = weighted_vis[np.arange(len(chosen_slot_vis)), chosen_slot_vis]
    # Within-step dispersion across components
    step_info_ratio = vis_scores.max(axis=1) / np.maximum(vis_scores.min(axis=1), 1e-30)
    step_info_cv = vis_scores.std(axis=1) / np.maximum(vis_scores.mean(axis=1), 1e-30)
    step_pr_ratio = priors_arr[vis_mask].max(axis=1) / np.maximum(priors_arr[vis_mask].min(axis=1), 1e-30)
    step_pr_cv = priors_arr[vis_mask].std(axis=1) / np.maximum(priors_arr[vis_mask].mean(axis=1), 1e-30)
    step_pi_max = posts_arr[vis_mask].max(axis=1)
    step_pr_max = priors_arr[vis_mask].max(axis=1)

    # Quartile temporal evolution of mean raw info
    quartiles = {}
    for q_idx, (a0, a1) in enumerate([(0, 96), (96, 192), (192, 288), (288, 384)]):
        m_q = vis[:, a0:a1]
        s_q = scores_arr[:, a0:a1][m_q]
        quartiles[f"t_{a0:03d}_{a1-1:03d}"] = {
            "n_vis": int(m_q.sum()),
            "mean_info": float(s_q.mean()),
            "median_info": float(np.median(s_q)),
            "p90_info": float(np.quantile(s_q, 0.90)),
        }

    # Sensor conditioning correlation with mean info on visible steps
    mean_info_per_step = scores_arr.mean(axis=-1)  # (n, T)
    info_audit = {
        "n_total_root_steps": int(n * T),
        "n_visible_all": int(vis_mask.sum()),
        "n_blackout_all": int((~vis_mask).sum()),
        "visible_rate_all": float(vis_mask.mean()),
        "n_visible_post_warmup": int(vis_post.sum()),
        "n_early_post_warmup": int((early & post_warm).sum()),
        "n_visible_early_post_warmup": int(vis_early.sum()),
        "blackout_max_score": float(np.max(np.abs(black_scores))) if black_scores.size else 0.0,
        "raw_info_visible_all_slots": quantiles(vis_scores),
        "raw_info_slot0_visible": quantiles(vis_scores[:, 0]),
        "raw_info_bank_visible": quantiles(vis_scores[:, 1:]),
        "chosen_slot_info_visible": quantiles(chosen_info_vis),
        "weighted_pr_info_chosen_visible": quantiles(chosen_w_vis),
        "raw_info_early_vs_steady": {
            "early_mean": float(scores_arr[vis_early].mean()),
            "steady_mean": float(scores_arr[vis_steady].mean()),
            "early_median": float(np.median(scores_arr[vis_early])),
            "steady_median": float(np.median(scores_arr[vis_steady])),
        },
        "within_step_info_max_over_min": quantiles(step_info_ratio),
        "within_step_info_cv": quantiles(step_info_cv),
        "within_step_prior_max_over_min": quantiles(step_pr_ratio),
        "within_step_prior_cv": quantiles(step_pr_cv),
        "prior_max_prob_visible": quantiles(step_pr_max),
        "posterior_max_prob_visible": quantiles(step_pi_max),
        "temporal_quartiles": quartiles,
        "corr_mean_info_vs_sensor_noise_trace": {
            "pearson": pearson_corr(mean_info_per_step[vis_mask], rn_tr_arr[vis_mask]),
            "spearman": spearman_corr(mean_info_per_step[vis_mask], rn_tr_arr[vis_mask]),
        },
        "corr_mean_info_vs_sensor_C_cond": {
            "pearson": pearson_corr(mean_info_per_step[vis_mask], c_cond_arr[vis_mask]),
            "spearman": spearman_corr(mean_info_per_step[vis_mask], c_cond_arr[vis_mask]),
        },
    }

    # Component selection entropy, concentration, switch rate, and pairwise agreement
    sel_audit = {}
    for k in ("parameter", "posterior", "state_kl", "prior_only", "info_only", "post_info", "roundrobin", "random0", "random1"):
        s = sched[k]
        s_vis = s[vis_mask]
        counts = np.bincount(s_vis, minlength=B)
        probs = counts / counts.sum()
        root_ent = []
        root_top1 = []
        root_slot0 = []
        switch_counts = 0
        switch_tot = 0
        for i in range(n):
            sv = s[i, vis_mask[i]]
            rc = np.bincount(sv, minlength=B)
            root_ent.append(shannon_entropy_bits(rc))
            root_top1.append(float(rc.max() / rc.sum()))
            root_slot0.append(float(rc[0] / rc.sum()))
            if len(sv) > 1:
                switch_counts += int(np.sum(sv[1:] != sv[:-1]))
                switch_tot += len(sv) - 1
        sel_audit[k] = {
            "overall_slot_shares": [float(x) for x in probs],
            "slot0_share": float(probs[0]),
            "overall_entropy_bits": shannon_entropy_bits(counts),
            "max_possible_entropy_bits": float(math.log2(B)),
            "effective_slots_2powH": float(2.0 ** shannon_entropy_bits(counts)),
            "herfindahl_index": float(np.sum(probs ** 2)),
            "per_root_entropy_bits": quantiles(root_ent),
            "per_root_top1_share": quantiles(root_top1),
            "per_root_slot0_share": quantiles(root_slot0),
            "consecutive_visible_switch_rate": float(switch_counts / max(switch_tot, 1)),
        }

    pairs = [
        ("parameter", "posterior"),
        ("parameter", "state_kl"),
        ("parameter", "prior_only"),
        ("parameter", "info_only"),
        ("parameter", "post_info"),
        ("prior_only", "posterior"),
        ("posterior", "state_kl"),
        ("posterior", "post_info"),
        ("parameter", "random0"),
        ("random0", "random1"),
    ]
    agreement = {}
    for a1, a2 in pairs:
        eq_all = float(np.mean(sched[a1][vis_mask] == sched[a2][vis_mask]))
        eq_post = float(np.mean(sched[a1][vis_post] == sched[a2][vis_post]))
        eq_early = float(np.mean(sched[a1][vis_early] == sched[a2][vis_early]))
        agreement[f"{a1}_vs_{a2}"] = {
            "visible_all": eq_all,
            "visible_post_warmup": eq_post,
            "visible_early_return": eq_early,
        }

    # 2. Instrumented adaptive learners + RLS for displacement, amplification, and stability
    arm_telemetry = {}
    arm_preds = {}
    for arm in gym.ARMS:
        if arm in ("global", "rls", "oracle_mode"):
            # Instrument rls/global/oracle_mode step-by-step to track operator drift & stability
            x0, u0, cue0, cv0, o0, idx0, vis0, end0, early0, mode0, truew0, truec0, sd0 = [v[:, 0] for v in data]
            mu_a = np.zeros((n, 1, D))
            P_a = np.broadcast_to(np.eye(D), (n, 1, D, D)).copy()
            pi_a = np.ones((n, 1))
            ff = np.zeros((n, F, F))
            yf = np.zeros((n, D, F))
            current = w.copy()
            init_m = w.copy()
            preds_a = []
            step_metric_vis = []
            step_metric_black = []
            step_frob_vis = []
            step_frob_black = []
            max_rho = 0.0
            max_s2 = 0.0
            n_rho_ge1 = 0
            max_metric_norm = 0.0
            min_cov = np.inf
            for t in range(T):
                if arm == "oracle_mode":
                    mods = truew0[np.arange(n), mode0[:, t]][:, None]
                else:
                    mods = current[:, None]
                c, rn = r.sensor(fit, idx0, t)
                qa = q[:, None]
                if arm == "oracle_mode":
                    c = truec0[np.arange(n)[:, None], idx0[:, t]][:, None]
                    rn = np.eye(2) * sd0[:, None, None, None] ** 2
                    qa = 0.06 ** 2 * np.eye(D)
                m, P1, ll, sm, Ps, cross, _ = r.update(mu_a, P_a, mods, qa, c, rn, u0[:, t, None], o0[:, t, None], vis0[:, t, None])
                z, V = r.mixture(m, P1, pi_a)
                preds_a.append(z)
                mu_a, P_a = m, P1
                min_cov = min(min_cov, float(np.linalg.eigvalsh(V).min()))
                if arm == "rls":
                    a_mom, b_mom = r.moments(m, P1, sm, Ps, cross, u0[:, t, None], pi_a)
                    ff = 0.98 * ff + a_mom
                    yf = 0.98 * yf + b_mom
                    new_current = (yf + 6.0 * w @ g) @ np.linalg.inv(ff + 6.0 * g)
                    dm = new_current - current
                    mn = gym.metric_norm(dm, g, hi)
                    fn = np.linalg.norm(dm, axis=(-1, -2))
                    if vis0[:, t].any():
                        step_metric_vis.append(mn[vis0[:, t]])
                        step_frob_vis.append(fn[vis0[:, t]])
                    if (~vis0[:, t]).any():
                        step_metric_black.append(mn[~vis0[:, t]])
                        step_frob_black.append(fn[~vis0[:, t]])
                    current = new_current
                A_blk = mods[:, 0, :, :D]
                rho = np.abs(np.linalg.eigvals(A_blk)).max(axis=-1)
                s2 = np.linalg.norm(A_blk, ord=2, axis=(-2, -1))
                max_rho = max(max_rho, float(rho.max()))
                max_s2 = max(max_s2, float(s2.max()))
                n_rho_ge1 += int((rho >= 1.0).sum())
                max_metric_norm = max(max_metric_norm, float(gym.metric_norm(mods[:, 0], g, hi).max()))
            preds_a = np.stack(preds_a, 1)
            arm_preds[arm] = preds_a
            net_frob = np.linalg.norm(current - init_m, axis=(-1, -2))
            net_metric = gym.metric_norm(current - init_m, g, hi)
            entry = {
                "min_state_eigenvalue": float(min_cov),
                "max_model_metric_norm": float(max_metric_norm),
                "max_spectral_radius": float(max_rho),
                "max_op2_norm": float(max_s2),
                "frac_root_steps_rho_ge_1": float(n_rho_ge1 / (n * T)),
                "net_drift_frob_mean": float(net_frob.mean()),
                "net_drift_metric_mean": float(net_metric.mean()),
            }
            if arm == "rls":
                mv_all = np.concatenate(step_metric_vis)
                mb_all = np.concatenate(step_metric_black)
                fv_all = np.concatenate(step_frob_vis)
                fb_all = np.concatenate(step_frob_black)
                entry["rls_step_metric_visible"] = quantiles(mv_all)
                entry["rls_step_metric_blackout"] = quantiles(mb_all)
                entry["rls_step_frob_visible"] = quantiles(fv_all)
                entry["rls_step_frob_blackout"] = quantiles(fb_all)
                entry["rls_cum_metric_per_root_mean"] = float((mv_all.sum() + mb_all.sum()) / n)
                entry["rls_cum_metric_visible_per_root_mean"] = float(mv_all.sum() / n)
                entry["rls_cum_metric_blackout_per_root_mean"] = float(mb_all.sum() / n)
                entry["rls_cum_frob_per_root_mean"] = float((fv_all.sum() + fb_all.sum()) / n)
            arm_telemetry[arm] = entry
        else:
            pooled = arm == "pooled_dose"
            k_slots = 1 if pooled else B
            models = w[:, None].copy() if pooled else np.concatenate((w[:, None], bank), 1)
            init_models = models.copy()
            mu_a = np.zeros((n, k_slots, D))
            P_a = np.broadcast_to(np.eye(D), (n, k_slots, D, D)).copy()
            pr0 = np.ones((n, 1)) if pooled else np.full((n, B), 0.85 / (B - 1))
            if not pooled:
                pr0[:, 0] = 0.15
            pi_a = pr0.copy()
            preds_a = []
            raw_dir_norms = []
            amp_factors = []
            frob_steps = []
            metric_steps = []
            max_black = 0.0
            max_norm_err = 0.0
            max_dose_err = 0.0
            max_model_m = 0.0
            min_cov = np.inf
            max_rho = 0.0
            max_s2 = 0.0
            n_rho_ge1 = 0
            total_slot_steps = 0
            for t in range(T):
                if not pooled:
                    mu_a, P_a, pr = r.mix(mu_a, P_a, pi_a, pr0)
                else:
                    pr = pi_a
                c, rn = r.sensor(fit, idx, t)
                m, P1, ll, sm, Ps, cross, _ = r.update(mu_a, P_a, models, q[:, None], c, rn, u[:, t, None], o[:, t, None], vis[:, t, None])
                pi_a = r.softmax(np.log(pr) + ll)
                max_norm_err = max(max_norm_err, float(np.max(np.abs(pi_a.sum(-1) - 1.0))))
                z, V = r.mixture(m, P1, pi_a)
                preds_a.append(z)
                min_cov = min(min_cov, float(np.linalg.eigvalsh(V).min()))
                f_vec = np.concatenate((sm, np.broadcast_to(u[:, t, None], (n, k_slots, F - D))), -1)
                ff_s = gym.outer(f_vec, f_vec)
                yf_s = gym.outer(m, f_vec)
                ff_s[..., :D, :D] += Ps
                yf_s[..., :, :D] += cross
                missing = ~vis[:, t]
                if missing.any():
                    max_black = max(max_black, float(np.max(np.abs((yf_s - models @ ff_s)[missing]))))
                active = np.zeros((n, k_slots), bool)
                if arm != "frozen_bank":
                    ids = np.flatnonzero(vis[:, t])
                    chosen = np.zeros(len(ids), int) if pooled else sched[arm][ids, t]
                    active[ids, chosen] = True
                # Inspect raw direction norm BEFORE scaling
                d_raw = gym.tr(np.linalg.solve(gym.tr(ff_s + gym.REG * g[:, None]), gym.tr(yf_s - models @ ff_s)))
                n_raw = gym.metric_norm(d_raw, g[:, None], hi[:, None])
                d, delivered = gym.dose_step(models, ff_s, yf_s, g[:, None], hi[:, None], active)
                new_models = models + d
                actual = gym.metric_norm(new_models - models, g[:, None], hi[:, None])
                max_dose_err = max(max_dose_err, float(np.max(np.abs(actual - gym.DOSE * active))))
                if active.any():
                    rn_act = n_raw[active]
                    raw_dir_norms.append(rn_act)
                    amp_factors.append(gym.DOSE / rn_act)
                    frob_steps.append(np.linalg.norm(d[active], axis=(-1, -2)))
                    metric_steps.append(actual[active])
                models = new_models
                mu_a, P_a = m, P1
                max_model_m = max(max_model_m, float(gym.metric_norm(models, g[:, None], hi[:, None]).max()))
                A_blk = models[..., :D]
                rho = np.abs(np.linalg.eigvals(A_blk)).max(axis=-1)
                s2 = np.linalg.norm(A_blk, ord=2, axis=(-2, -1))
                max_rho = max(max_rho, float(rho.max()))
                max_s2 = max(max_s2, float(s2.max()))
                n_rho_ge1 += int((rho >= 1.0).sum())
                total_slot_steps += rho.size
            preds_a = np.stack(preds_a, 1)
            arm_preds[arm] = preds_a
            net_frob = np.linalg.norm(models - init_models, axis=(-1, -2))
            net_metric = gym.metric_norm(models - init_models, g[:, None], hi[:, None])
            entry = {
                "min_state_eigenvalue": float(min_cov),
                "max_posterior_norm_error": float(max_norm_err),
                "max_blackout_residual": float(max_black),
                "max_dose_delivery_error": float(max_dose_err),
                "max_model_metric_norm": float(max_model_m),
                "max_spectral_radius": float(max_rho),
                "max_op2_norm": float(max_s2),
                "frac_slot_steps_rho_ge_1": float(n_rho_ge1 / total_slot_steps),
                "net_drift_frob_mean_over_slots": float(net_frob.mean()),
                "net_drift_frob_max": float(net_frob.max()),
                "net_drift_metric_mean_over_slots": float(net_metric.mean()),
                "net_drift_metric_max": float(net_metric.max()),
            }
            if raw_dir_norms:
                rdn = np.concatenate(raw_dir_norms)
                af = np.concatenate(amp_factors)
                fs = np.concatenate(frob_steps)
                ms = np.concatenate(metric_steps)
                entry["raw_dir_metric_norm"] = quantiles(rdn)
                entry["amplification_factor_dose_over_raw"] = quantiles(af)
                entry["frac_steps_amplified_raw_lt_dose"] = float(np.mean(rdn < gym.DOSE))
                entry["delivered_frob_per_write"] = quantiles(fs)
                entry["cum_delivered_frob_per_root_mean"] = float(fs.sum() / n)
                entry["cum_delivered_metric_per_root_mean"] = float(ms.sum() / n)
            arm_telemetry[arm] = entry

    # 3. Relationship of prospective info score to subsequent prediction error
    # Compute step-wise MSE for parameter, posterior, frozen_bank, rls
    mse_param = np.mean((arm_preds["parameter"] - x_true[:, 1:]) ** 2, axis=-1)  # (n, T)
    mse_post = np.mean((arm_preds["posterior"] - x_true[:, 1:]) ** 2, axis=-1)
    mse_frozen = np.mean((arm_preds["frozen_bank"] - x_true[:, 1:]) ** 2, axis=-1)
    # Next-step MSE (t+1) and next-8-step mean MSE after visible step t (for t in 96..T-9)
    next1_mse_param = mse_param[:, 97:T]
    next1_mse_post = mse_post[:, 97:T]
    next1_mse_frozen = mse_frozen[:, 97:T]
    vis_96_Tm1 = vis[:, 96:T - 1]
    chosen_s_96 = sched["parameter"][:, 96:T - 1]
    # Gather chosen info & weighted info at t in 96..T-2
    rr_idx, tt_idx = np.nonzero(vis_96_Tm1)
    t_abs = tt_idx + 96
    c_slot = sched["parameter"][rr_idx, t_abs]
    c_info = scores_arr[rr_idx, t_abs, c_slot]
    max_w_info = (priors_arr[rr_idx, t_abs] * scores_arr[rr_idx, t_abs]).max(axis=-1)
    mean_info = scores_arr[rr_idx, t_abs].mean(axis=-1)
    cur_mse_p = mse_param[rr_idx, t_abs]
    nxt_mse_p = mse_param[rr_idx, t_abs + 1]
    nxt_adv_over_post = mse_post[rr_idx, t_abs + 1] - mse_param[rr_idx, t_abs + 1]
    nxt_adv_over_frozen = mse_frozen[rr_idx, t_abs + 1] - mse_param[rr_idx, t_abs + 1]
    # Next-8-step window
    vis_w8 = vis[:, 96:T - 8]
    r8, t8 = np.nonzero(vis_w8)
    t8_abs = t8 + 96
    c_info_8 = scores_arr[r8, t8_abs, sched["parameter"][r8, t8_abs]]
    max_w_8 = (priors_arr[r8, t8_abs] * scores_arr[r8, t8_abs]).max(axis=-1)
    fut8_param = np.array([mse_param[i, t + 1 : t + 9].mean() for i, t in zip(r8, t8_abs)])
    fut8_post = np.array([mse_post[i, t + 1 : t + 9].mean() for i, t in zip(r8, t8_abs)])
    fut8_frozen = np.array([mse_frozen[i, t + 1 : t + 9].mean() for i, t in zip(r8, t8_abs)])

    # Stratified quartiles of chosen_info vs subsequent MSE
    q_edges = np.quantile(c_info_8, [0.0, 0.25, 0.5, 0.75, 1.0])
    strat_info = []
    for qi in range(4):
        lo, hi_e = q_edges[qi], q_edges[qi + 1]
        msk = (c_info_8 >= lo) & (c_info_8 <= hi_e if qi == 3 else c_info_8 < hi_e)
        strat_info.append({
            "quartile": qi + 1,
            "info_range": [float(lo), float(hi_e)],
            "n": int(msk.sum()),
            "fut8_mse_parameter": float(fut8_param[msk].mean()),
            "fut8_mse_posterior": float(fut8_post[msk].mean()),
            "fut8_mse_frozen": float(fut8_frozen[msk].mean()),
            "fut8_gain_vs_frozen": float((fut8_frozen[msk] - fut8_param[msk]).mean()),
            "fut8_gain_vs_posterior": float((fut8_post[msk] - fut8_param[msk]).mean()),
        })

    score_error_rel = {
        "chosen_info_vs_current_mse_param": {
            "pearson": pearson_corr(c_info, cur_mse_p),
            "spearman": spearman_corr(c_info, cur_mse_p),
        },
        "chosen_info_vs_next1_mse_param": {
            "pearson": pearson_corr(c_info, nxt_mse_p),
            "spearman": spearman_corr(c_info, nxt_mse_p),
        },
        "chosen_info_vs_next1_gain_over_frozen": {
            "pearson": pearson_corr(c_info, nxt_adv_over_frozen),
            "spearman": spearman_corr(c_info, nxt_adv_over_frozen),
        },
        "chosen_info_vs_next1_gain_over_post": {
            "pearson": pearson_corr(c_info, nxt_adv_over_post),
            "spearman": spearman_corr(c_info, nxt_adv_over_post),
        },
        "max_pr_info_vs_next8_mse_param": {
            "pearson": pearson_corr(max_w_8, fut8_param),
            "spearman": spearman_corr(max_w_8, fut8_param),
        },
        "chosen_info_vs_next8_mse_param": {
            "pearson": pearson_corr(c_info_8, fut8_param),
            "spearman": spearman_corr(c_info_8, fut8_param),
        },
        "chosen_info_vs_next8_gain_over_frozen": {
            "pearson": pearson_corr(c_info_8, fut8_frozen - fut8_param),
            "spearman": spearman_corr(c_info_8, fut8_frozen - fut8_param),
        },
        "chosen_info_quartile_stratification_next8": strat_info,
    }

    return {
        "condition": cond_name,
        "covariance_audit": cov_audit,
        "info_score_audit": info_audit,
        "selection_entropy_audit": sel_audit,
        "schedule_agreement": agreement,
        "arm_telemetry": arm_telemetry,
        "score_error_relationship": score_error_rel,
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

    import lzma
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8") if RECEIPT_PATH.is_file() else lzma.decompress(RECEIPT_XZ_PATH.read_bytes()).decode("utf-8"))
    # Supplemental descriptive sign-test p-values & Holm adjustment across the 10 planned contrasts
    raw_p = {}
    contrast_ext = {}
    for k, v in receipt["contrasts"].items():
        w, l = v["wins"], v["losses"]
        ties = n - w - l
        p2 = exact_two_sided_sign_p(w, l)
        raw_p[k] = p2
        contrast_ext[k] = {
            **v,
            "ties": ties,
            "exact_two_sided_sign_p_descriptive": p2,
        }
    holm_p = holm_adjust(raw_p)
    for k in contrast_ext:
        contrast_ext[k]["holm_adjusted_sign_p_descriptive"] = holm_p[k]

    nom_audit = audit_condition(gym, r, nd, fit, no[:, 0], "nominal")
    sh_audit = audit_condition(gym, r, sd, fit, sh[:, 0], "shift")

    out = {
        "scored_estimates_total": int(n * 2 * len(gym.ARMS) * (gym.T - 96)),
        "independent_units": n,
        "contrasts_with_descriptive_sign_tests": contrast_ext,
        "nominal": nom_audit,
        "shift": sh_audit,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")

    # Print crisp highlights
    print("\n=== SHIFT COVARIANCE AUDIT ===")
    print(json.dumps(sh_audit["covariance_audit"], indent=2))
    print("\n=== SHIFT INFO SCORE & DISPERSION ===")
    print(json.dumps({
        k: sh_audit["info_score_audit"][k]
        for k in (
            "n_visible_all", "n_blackout_all", "visible_rate_all", "n_visible_post_warmup",
            "n_visible_early_post_warmup", "blackout_max_score",
            "raw_info_visible_all_slots", "raw_info_early_vs_steady",
            "within_step_info_max_over_min", "within_step_info_cv",
            "within_step_prior_max_over_min", "within_step_prior_cv",
            "prior_max_prob_visible", "posterior_max_prob_visible",
            "temporal_quartiles",
        )
    }, indent=2))
    print("\n=== SHIFT SCHEDULE AGREEMENT ===")
    print(json.dumps(sh_audit["schedule_agreement"], indent=2))
    print("\n=== SHIFT SELECTION ENTROPY SUMMARY ===")
    for k, v in sh_audit["selection_entropy_audit"].items():
        print(f"  {k:12s}: H={v['overall_entropy_bits']:.4f} bits (eff={v['effective_slots_2powH']:.2f}/9), slot0={v['slot0_share']:.4f}, switch={v['consecutive_visible_switch_rate']:.4f}, root_H_med={v['per_root_entropy_bits']['median']:.4f}")
    print("\n=== SHIFT DISPLACEMENT, AMPLIFICATION & STABILITY ===")
    for a in gym.ARMS:
        t = sh_audit["arm_telemetry"][a]
        extra = ""
        if "amplification_factor_dose_over_raw" in t:
            af = t["amplification_factor_dose_over_raw"]
            rd = t["raw_dir_metric_norm"]
            extra = (
                f" raw||D|| med={rd['median']:.5f} p95={rd['p95']:.5f}"
                f" amp_frac={t['frac_steps_amplified_raw_lt_dose']:.3f}"
                f" amp_med={af['median']:.2f}x p95={af['p95']:.2f}x max={af['max']:.1f}x"
                f" cum_frob={t['cum_delivered_frob_per_root_mean']:.3f}"
                f" cum_metric={t['cum_delivered_metric_per_root_mean']:.3f}"
            )
        elif "rls_step_metric_visible" in t:
            mv = t["rls_step_metric_visible"]
            mb = t["rls_step_metric_blackout"]
            extra = (
                f" rls_vis_metric med={mv['median']:.5f} mean={mv['mean']:.5f} p95={mv['p95']:.5f} max={mv['max']:.4f}"
                f" rls_black_metric med={mb['median']:.5f} mean={mb['mean']:.5f}"
                f" cum_metric={t['rls_cum_metric_per_root_mean']:.3f} (vis={t['rls_cum_metric_visible_per_root_mean']:.3f}, blk={t['rls_cum_metric_blackout_per_root_mean']:.3f})"
                f" cum_frob={t['rls_cum_frob_per_root_mean']:.3f}"
            )
        print(f"  {a:12s}: max_rho={t['max_spectral_radius']:.4f} max_s2={t['max_op2_norm']:.4f} max_M_norm={t['max_model_metric_norm']:.4f} min_cov={t['min_state_eigenvalue']:.4e}{extra}")
    print("\n=== SHIFT SCORE-ERROR RELATIONSHIP ===")
    print(json.dumps(sh_audit["score_error_relationship"], indent=2))


if __name__ == "__main__":
    main()
