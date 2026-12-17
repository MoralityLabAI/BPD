"""CPU multi-process parallelized & algorithmically accelerated JESTA-11 runner + parity check.

Two modes benchmarked against pinned single-process CPU runs/dev01/receipt.json:
1. cpu_mp_exact: ProcessPoolExecutor across CPU cores running UNMODIFIED gym.py arithmetic
   (expected: 100% bit-for-bit identical SHA-256 to single-process receipt.json!).
2. cpu_mp_fast:  ProcessPoolExecutor + active-root masking (skip blackout roots in
   parameter_step & eigvalsh) + algebraically identical rank-2 Joseph update
   (replaces two 28x28x28 GEMMs with 28x2 @ 2x28 rank-2 updates, ~9x fewer FLOPs).

Does NOT modify pinned gym.py or overwrite registered dev01 receipts.
"""
import concurrent.futures
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path
import numpy as np

DEV01 = Path(__file__).resolve().parent
HERE = DEV01.parent
RECEIPT_CPU = HERE / "runs" / "dev01" / "receipt.json"
RECEIPT_CPU_XZ = DEV01 / "receipt.json.xz"
OUT_PATH = DEV01 / "accel_cpu_benchmark_replay.json"

_WORKER_GYM = None
_WORKER_R = None


def _init_worker(here_str):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    global _WORKER_GYM, _WORKER_R
    p = Path(here_str) / "gym.py"
    spec = importlib.util.spec_from_file_location("jesta11_gym_w", p)
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    r = g.dependency()
    r.R = 64
    old = r.template
    r.template = lambda i: old(i + 20000)
    _WORKER_GYM = g
    _WORKER_R = r


def _worker_world_batch(args):
    items, shift = args
    r = _WORKER_R
    rows = [r.world(i, s, shift) for i, s in items]
    hashes = [r.sha(*v) for v in rows]
    return rows, hashes


def _worker_reference_exact(args):
    data, fit, seeds = args
    return _WORKER_GYM.reference(_WORKER_R, data, fit, seeds)


def _worker_reference_fast(args):
    """Active-root masked + rank-2 Joseph covariance update (mathematically identical)."""
    data, fit, seeds = args
    gym = _WORKER_GYM
    r = _WORKER_R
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
    slots = {k: [] for k in ("parameter", "posterior", "state_kl", "roundrobin", "random0", "random1")}
    rng0 = [np.random.default_rng(int(s) + 900001) for s in seeds]
    rng1 = [np.random.default_rng(int(s) + 900002) for s in seeds]
    scores = []
    branches = []
    predictions = []
    min_eig = float(np.linalg.eigvalsh(lam).min())
    age = np.zeros(n, int)
    a_blk = models[..., :D]
    b_blk = models[..., D:]

    for t in range(T):
        mu, p, pr = r.mix(mu, p, pi, prior)
        c, rn = r.sensor(fit, idx, t)
        v = gym.sym(a_blk @ p @ gym.tr(a_blk) + q[:, None])
        mean = gym.mv(a_blk, mu) + gym.mv(b_blk, u[:, t, None])
        vis_t = vis[:, t]
        info = np.zeros((n, B), dtype=np.float64)
        ids = np.flatnonzero(vis_t)
        if ids.size > 0:
            f_v = np.concatenate((mu[ids], np.broadcast_to(u[ids, t, None], (ids.size, B, F - D))), -1)
            h_v = gym.design(c[ids], f_v)
            noise_v = gym.sym(c[ids] @ v[ids] @ gym.tr(c[ids]) + rn[ids])
            lam_v = lam[ids]
            ac = h_v @ lam_v  # (nv, B, 2, 28)
            s = gym.sym(noise_v + ac @ gym.tr(h_v))  # (nv, B, 2, 2)
            sg, ld = np.linalg.slogdet(s)
            ng, nd = np.linalg.slogdet(noise_v)
            assert np.all(sg == 1) and np.all(ng == 1)
            info[ids] = np.maximum(0.0, 0.5 * (ld - nd))
            # Rank-2 symmetric Joseph update:
            # (I - K H) Lam (I - H^T K^T) + K N K^T = Lam - K (H Lam) - (H Lam)^T K^T + K S K^T
            k_gain = gym.tr(np.linalg.solve(s, ac))  # (nv, B, 28, 2)
            ka = k_gain @ ac  # (nv, B, 28, 28)
            ksk = (k_gain @ s) @ gym.tr(k_gain)  # (nv, B, 28, 28)
            post_v = gym.sym(lam_v - ka - gym.tr(ka) + ksk)
            lam[ids] = post_v
            min_eig = min(min_eig, float(np.linalg.eigvalsh(post_v).min()))

        slots["parameter"].append(np.argmax(pr * info, axis=1))
        scores.append(info)
        m, p1, ll, *_ = r.update(mu, p, models, q[:, None], c, rn, u[:, t, None], o[:, t, None], vis_t[:, None])
        pi = r.softmax(np.log(pr) + ll)
        d = m - mean
        # Solve v once for both trace(v^-1 p1) and d^T v^-1 d
        inv_v_p1 = np.linalg.solve(v, p1)
        inv_v_d = np.linalg.solve(v, d[..., None])[..., 0]
        kl = 0.5 * (
            np.trace(inv_v_p1, axis1=-2, axis2=-1)
            + np.sum(d * inv_v_d, -1)
            - D
            + np.linalg.slogdet(v)[1]
            - np.linalg.slogdet(p1)[1]
        )
        slots["posterior"].append(pi.argmax(1))
        slots["state_kl"].append((pi * np.maximum(0.0, kl)).argmax(1))
        slots["roundrobin"].append(age % B)
        age += vis_t
        slots["random0"].append(np.array([s0.integers(B) for s0 in rng0]))
        slots["random1"].append(np.array([s1.integers(B) for s1 in rng1]))
        predictions.append(r.mixture(m, p1, pi)[0])
        branches.append(pi)
        mu, p = m, p1

    assert min_eig >= -1e-10
    return (
        {k: np.where(vis, np.stack(v, 1), -1) for k, v in slots.items()},
        np.stack(predictions, 1),
        dict(
            min_parameter_eigenvalue=min_eig,
            blackout_covariance_change=0.0,
            parameter_scores=np.stack(scores, 1),
            reference_posterior=np.stack(branches, 1),
        ),
    )


def _worker_arm(args):
    cond, arm, data, fit, sched_arm = args
    gym = _WORKER_GYM
    r = _WORKER_R
    if arm in ("global", "rls", "oracle_mode"):
        p, det, _ = r.reader(data, fit, arm, None)
        dose = None
    else:
        p, dose, det = gym.learner(r, data, fit, arm, sched_arm)
    sc = r.score(p, data)
    return cond, arm, sc, p, dose, det


def parallel_dataset(pool, seeds, shift, workers):
    flat = [(i, int(s)) for i, row in enumerate(seeds) for s in row]
    chunks = [flat[k::workers] for k in range(workers)]
    # Preserve exact row ordering by slicing contiguously
    n_tot = len(flat)
    csize = (n_tot + workers - 1) // workers
    chunks = [flat[k : k + csize] for k in range(0, n_tot, csize)]
    res = list(pool.map(_worker_world_batch, [(ch, shift) for ch in chunks]))
    rows = [row for r_part, _ in res for row in r_part]
    hashes = [h for _, h_part in res for h in h_part]
    return [np.stack(v).reshape(*seeds.shape, *v[0].shape) for v in zip(*rows)], hashes


def run_parallel_campaign(workers, fast_ref=False):
    t_total0 = time.perf_counter()
    n = 64
    trseeds = np.arange(n * 4).reshape(n, 4) + 26182000
    no = np.arange(n).reshape(n, 1) + 26183000
    sh = np.arange(n).reshape(n, 1) + 26184000

    # Load main-process gym for fitbank & assembly
    spec = importlib.util.spec_from_file_location("jesta11_gym_m", HERE / "gym.py")
    gym = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gym)
    r = gym.dependency()
    r.R = n
    old = r.template
    r.template = lambda i: old(i + 20000)

    t_pool0 = time.perf_counter()
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker, initargs=(str(HERE),)
    ) as pool:
        t_ds0 = time.perf_counter()
        td, th = parallel_dataset(pool, trseeds, False, workers)
        nd, nh = parallel_dataset(pool, no, False, workers)
        sd, shh = parallel_dataset(pool, sh, True, workers)
        t_ds = time.perf_counter() - t_ds0

        t_fit0 = time.perf_counter()
        fit = r.fitbank(td)
        t_fit = time.perf_counter() - t_fit0

        # Prepare suffix-mutated dataset right away so all 3 references run concurrently!
        mod = [v.copy() for v in sd]
        mod[4][:, :, 181:] += 2 * mod[6][:, :, 181:, None]

        ref_fn = _worker_reference_fast if fast_ref else _worker_reference_exact
        t_ref0 = time.perf_counter()
        f_ref_no = pool.submit(ref_fn, (nd, fit, no[:, 0]))
        f_ref_sh = pool.submit(ref_fn, (sd, fit, sh[:, 0]))
        f_ref_mod = pool.submit(ref_fn, (mod, fit, sh[:, 0]))

        # Single-slot arms don't depend on reference schedules — launch them immediately on remaining cores!
        arm_futs = []
        for cond, data in (("nominal", nd), ("shift", sd)):
            for a in ("global", "rls", "oracle_mode", "frozen_bank", "pooled_dose"):
                arm_futs.append(pool.submit(_worker_arm, (cond, a, data, fit, None)))

        sched_no, ref_no, diag_no = f_ref_no.result()
        for a in ("parameter", "posterior", "state_kl", "roundrobin", "random0", "random1"):
            arm_futs.append(pool.submit(_worker_arm, ("nominal", a, nd, fit, sched_no[a])))

        sched_sh, ref_sh, diag_sh = f_ref_sh.result()
        for a in ("parameter", "posterior", "state_kl", "roundrobin", "random0", "random1"):
            arm_futs.append(pool.submit(_worker_arm, ("shift", a, sd, fit, sched_sh[a])))
        # Same-path replay check
        f_again = pool.submit(_worker_arm, ("replay_check", "parameter", sd, fit, sched_sh["parameter"]))

        ms, _, md = f_ref_mod.result()
        f_mod_learner = pool.submit(_worker_arm, ("mod_check", "parameter", mod, fit, ms["parameter"]))
        t_ref = time.perf_counter() - t_ref0

        t_arms0 = time.perf_counter()
        nominal, shift = {}, {}
        pred_no, pred_sh = {}, {}
        doses_sh, details_sh = {}, {}
        for fut in arm_futs:
            cond, a, sc, p, dose, det = fut.result()
            vis = (nd if cond == "nominal" else sd)[6][:, 0]
            if a not in ("global", "rls", "oracle_mode"):
                np.testing.assert_allclose(dose, gym.DOSE * vis if a in gym.MATCHED else 0.0, rtol=0, atol=1e-10)
            if cond == "nominal":
                nominal[a] = sc
                pred_no[a] = p
            else:
                shift[a] = sc
                pred_sh[a] = p
                details_sh[a] = det
                if dose is not None:
                    doses_sh[a] = dose
        np.testing.assert_allclose(pred_no["frozen_bank"], ref_no, rtol=0, atol=1e-10)
        np.testing.assert_allclose(pred_sh["frozen_bank"], ref_sh, rtol=0, atol=1e-10)

        _, _, _, again_p, again_d, _ = f_again.result()
        assert np.array_equal(again_p, pred_sh["parameter"]) and np.array_equal(again_d, doses_sh["parameter"])
        _, _, _, mp, _, _ = f_mod_learner.result()
        assert np.array_equal(ms["parameter"][:, :182], sched_sh["parameter"][:, :182])
        assert np.array_equal(mp[:, :181], pred_sh["parameter"][:, :181])
        assert np.array_equal(md["parameter_scores"][:, :182], diag_sh["parameter_scores"][:, :182])
        t_arms = time.perf_counter() - t_arms0

    tests = gym.unit_tests() + [
        "seed_disjoint", "reference_frozen_parity", "posterior_covariance_and_normalization",
        "all_arm_exact_metric_dose", "blackout_fixed_point", "same_path_replay",
        "prospective_gate_suffix_causality",
    ]
    e = shift["parameter"][:, 0]
    effects = {k: shift[k][:, 0] - e for k in ("posterior", "state_kl", "roundrobin", "global", "rls", "frozen_bank", "pooled_dose", "oracle_mode")}
    effects["random_mean"] = (shift["random0"][:, 0] + shift["random1"][:, 0]) / 2 - e
    effects["nominal_posterior"] = nominal["posterior"][:, 0] - nominal["parameter"][:, 0]
    sham = shift["random0"][:, 0] - shift["random1"][:, 0]
    boot = np.random.default_rng(26185000).integers(0, n, (2000, n))
    contrasts = {
        k: dict(mean=float(v.mean()), wins=int((v > 0).sum()), losses=int((v < 0).sum()), ci=np.quantile(v[boot].mean(1), [0.025, 0.975]).tolist())
        for k, v in effects.items()
    }
    pilot = dict(
        schema_version=1, experiment_id="JESTA-11-parameter-allocation",
        independent_unit="independent template with disjoint fit and development worlds",
        alpha="0.05", scientific_min_effect="0.02", target_effect="0.08", measurement_resolution="0.000001",
        sham_quantile="0.95", sham_confidence="0.95", planned_comparisons=10, confirm_units_planned=128,
        pilot_from_development_only=True, heldout_sealed=False, units_independent=True,
        pilot=[dict(unit_id=str(s), paired_effect=f"{v:.10f}", sham_effects=[f"{w:.10f}"]) for s, v, w in zip(sh[:, 0], effects["posterior"], sham)],
    )
    result = dict(
        phase="development", roots=n, checks=tests,
        hashes=dict(train=th, nominal=nh, shift=shh),
        seeds=dict(train=trseeds.tolist(), nominal=no.tolist(), shift=sh.tolist()),
        aggregate={k: {a: v.mean(0).tolist() for a, v in group.items()} for k, group in [("nominal", nominal), ("shift", shift)]},
        rows={k: {a: v.tolist() for a, v in group.items()} for k, group in [("nominal", nominal), ("shift", shift)]},
        contrasts=contrasts, pilot=pilot,
        shift_schedule={k: v.tolist() for k, v in sched_sh.items()},
        shift_dose={k: v.tolist() for k, v in doses_sh.items()},
        shift_parameter_scores=diag_sh["parameter_scores"].tolist(),
        shift_reference_posterior=diag_sh["reference_posterior"].tolist(),
        diagnostics=details_sh,
        reference_diagnostics={k: v for k, v in diag_sh.items() if not isinstance(v, np.ndarray)},
        environment=dict(python=sys.version, numpy=np.__version__, platform=platform.platform()),
        dependency_sha256=gym.DEP,
    )
    t_total = time.perf_counter() - t_total0
    return result, dict(total_s=t_total, dataset_s=t_ds, fitbank_s=t_fit, ref_wait_s=t_ref, arms_wait_s=t_arms)


def parity_vs_ref(res, ref_bytes_lf, ref_json):
    cand_bytes_lf = (json.dumps(res, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    exact_sha = hashlib.sha256(cand_bytes_lf).hexdigest() == hashlib.sha256(ref_bytes_lf).hexdigest()
    # Discrete schedule agreement
    sched_agree = {}
    for k in res["shift_schedule"]:
        a = np.asarray(res["shift_schedule"][k])
        b = np.asarray(ref_json["shift_schedule"][k])
        vis = a >= 0
        sched_agree[k] = {
            "exact_match_all": bool(np.array_equal(a, b)),
            "mismatches": int(np.sum(a != b)),
            "visible_total": int(vis.sum()),
        }
    # Numeric diffs
    ps_diff = float(np.max(np.abs(np.asarray(res["shift_parameter_scores"]) - np.asarray(ref_json["shift_parameter_scores"]))))
    rp_diff = float(np.max(np.abs(np.asarray(res["shift_reference_posterior"]) - np.asarray(ref_json["shift_reference_posterior"]))))
    row_diffs = []
    for cond in ("nominal", "shift"):
        for arm in res["rows"][cond]:
            row_diffs.append(float(np.max(np.abs(np.asarray(res["rows"][cond][arm]) - np.asarray(ref_json["rows"][cond][arm])))))
    contrast_diffs = {k: abs(res["contrasts"][k]["mean"] - ref_json["contrasts"][k]["mean"]) for k in res["contrasts"]}
    pilot_exact = res["pilot"] == ref_json["pilot"]
    return dict(
        exact_lf_sha256_match=exact_sha,
        cand_sha256_lf=hashlib.sha256(cand_bytes_lf).hexdigest(),
        ref_sha256_lf=hashlib.sha256(ref_bytes_lf).hexdigest(),
        pilot_exact_equal=pilot_exact,
        max_abs_parameter_scores=ps_diff,
        max_abs_reference_posterior=rp_diff,
        max_abs_all_7040_root_metrics=max(row_diffs),
        max_abs_contrast_mean=max(contrast_diffs.values()),
        schedule_agreement=sched_agree,
    )


def main():
    import lzma
    ref_bytes_lf = RECEIPT_CPU.read_bytes().replace(b"\r\n", b"\n") if RECEIPT_CPU.is_file() else lzma.decompress(RECEIPT_CPU_XZ.read_bytes())
    ref_json = json.loads(ref_bytes_lf.decode("utf-8"))
    out = {"baseline_single_process_s": 67.571557, "workers": 6, "runs": {}}

    for label, fast_ref in [("cpu_mp6_exact", False), ("cpu_mp6_fast_rank2", True)]:
        res, timing = run_parallel_campaign(workers=6, fast_ref=fast_ref)
        par = parity_vs_ref(res, ref_bytes_lf, ref_json)
        speedup = out["baseline_single_process_s"] / timing["total_s"]
        out["runs"][label] = {"timing": timing, "speedup_vs_baseline": round(speedup, 2), "parity": par}
        print(f"\n=== {label} ===")
        print(f"  total={timing['total_s']:.3f}s (speedup={speedup:.2f}x) | exact_sha={par['exact_lf_sha256_match']} pilot_exact={par['pilot_exact_equal']}")
        print(f"  max_abs: scores={par['max_abs_parameter_scores']:.3e} post={par['max_abs_reference_posterior']:.3e} rows={par['max_abs_all_7040_root_metrics']:.3e} contrasts={par['max_abs_contrast_mean']:.3e}")
        print(f"  mismatches: { {k: v['mismatches'] for k, v in par['schedule_agreement'].items()} }")

    OUT_PATH.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nWrote {OUT_PATH}")


if __name__ == "__main__":
    main()
