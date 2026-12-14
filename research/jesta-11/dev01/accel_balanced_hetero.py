"""Load-balanced heterogeneous 6-core CPU + RTX 3050 GPU FP64 accelerator for JESTA-11.

Balances work by measured FP64 throughput ratio (~70% 6-core AVX-512 CPU / ~30% RTX 3050 FP64):
- Phase 0 (Dataset): 6 CPU cores generate all 384 worlds in parallel (~1.1s).
- Phase 1 (3 References, concurrent CPU + GPU):
    * RTX 3050 GPU (CUDA-Graphed FP64): 32 dense nominal roots (~2.1s).
    * 6 CPU cores (rank-2 Joseph + blackout skip + Loewner-monotone final eigvalsh):
      remaining 32 nominal roots + 64 shift roots + 64 shift_mod roots (~2.2s).
- Phase 2 (All 24 Arm trajectories, concurrent CPU + GPU):
    * RTX 3050 GPU (CUDA-Graphed FP64): 5 batched shift 9-slot arms (parameter, replay_check,
      mod_check, posterior, state_kl) — keeps causality/replay on identical backend! (~3.5s).
    * 6 CPU cores: remaining 11 9-slot arms (all 7 nominal + 4 shift) + all 8 single-slot arms (~3.5s).
Also benchmarks pure 6-core root-sharded CPU (rank-2 + blackout skip + final eigvalsh) for apples-to-apples comparison!
"""
import concurrent.futures
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch

# Import GPU CUDA-Graph primitives from our sibling benchmark
sys.path.insert(0, str(Path(__file__).resolve().parent))
import accel_gpu_cudagraph as cg

DEV01 = Path(__file__).resolve().parent
HERE = DEV01.parent
PREFLIGHT = Path(os.environ.get("EVALMATH_PREFLIGHT", str(HERE.parent.parent.parent / "EvalMath" / "skills" / "evalmath-mechinterp-power" / "scripts" / "preflight.py")))
RECEIPT_CPU = HERE / "runs" / "dev01" / "receipt.json"
RECEIPT_CPU_XZ = DEV01 / "receipt.json.xz"
OUT_PATH = DEV01 / "accel_balanced_benchmark_replay.json"

D, F, B, T = 4, 7, 9, 384
DOSE, REG, HAZ = 0.02, 6.0, 1.0 / 24.0
ARMS = ("global", "rls", "oracle_mode", "frozen_bank", "parameter", "posterior",
        "state_kl", "roundrobin", "random0", "random1", "pooled_dose")

_W_GYM = None
_W_R = None


def _init_w(here_str):
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    global _W_GYM, _W_R
    spec = importlib.util.spec_from_file_location("jesta11_gym_bw", Path(here_str) / "gym.py")
    g = importlib.util.module_from_spec(spec); spec.loader.exec_module(g)
    r = g.dependency(); r.R = 64; old = r.template; r.template = lambda i: old(i + 20000)
    _W_GYM = g; _W_R = r


def _world_chunk(args):
    items, shift = args
    rows = [_W_R.world(i, s, shift) for i, s in items]
    return rows, [_W_R.sha(*v) for v in rows]


def _cpu_ref_shard_fast(args):
    data_slice, fit_slice, seeds_slice = args
    gym, r = _W_GYM, _W_R
    _, u, _, _, o, idx, vis, *_ = [v[:, 0] for v in data_slice]
    w, g, q, C_s, rn_s, bank = fit_slice
    n_s = len(w); r.R = n_s
    models = np.concatenate((w[:, None], bank), 1)
    mu = np.zeros((n_s, B, D)); p = np.broadcast_to(np.eye(D), (n_s, B, D, D)).copy()
    prior = np.full((n_s, B), 0.85 / (B - 1)); prior[:, 0] = 0.15; pi = prior.copy()
    lam = np.repeat(np.stack([0.2 * np.kron(qi, np.linalg.inv(gi)) for qi, gi in zip(q, g)])[:, None], B, axis=1)
    slots = {k: [] for k in ("parameter", "posterior", "state_kl", "roundrobin", "random0", "random1")}
    rng0 = [np.random.default_rng(int(s) + 900001) for s in seeds_slice]
    rng1 = [np.random.default_rng(int(s) + 900002) for s in seeds_slice]
    scores, branches, predictions = [], [], []
    age = np.zeros(n_s, int); a_blk, b_blk = models[..., :D], models[..., D:]
    ar = np.arange(n_s)[:, None]; I2 = np.eye(2)

    for t in range(T):
        mu, p, pr = r.mix(mu, p, pi, prior)
        c = C_s[ar, idx[:, t]][:, None]
        rn = I2 * rn_s[ar, idx[:, t]][:, None, None, :]
        v = gym.sym(a_blk @ p @ gym.tr(a_blk) + q[:, None])
        mean = gym.mv(a_blk, mu) + gym.mv(b_blk, u[:, t, None])
        vis_t = vis[:, t]
        info = np.zeros((n_s, B), dtype=np.float64)
        ids = np.flatnonzero(vis_t)
        if ids.size > 0:
            f_v = np.concatenate((mu[ids], np.broadcast_to(u[ids, t, None], (ids.size, B, F - D))), -1)
            h_v = gym.design(c[ids], f_v)
            noise_v = gym.sym(c[ids] @ v[ids] @ gym.tr(c[ids]) + rn[ids])
            lam_v = lam[ids]
            ac = h_v @ lam_v
            s = gym.sym(noise_v + ac @ gym.tr(h_v))
            det_s = s[..., 0, 0] * s[..., 1, 1] - s[..., 0, 1] ** 2
            det_n = noise_v[..., 0, 0] * noise_v[..., 1, 1] - noise_v[..., 0, 1] ** 2
            info[ids] = np.maximum(0.0, 0.5 * (np.log(det_s) - np.log(det_n)))
            inv_ds = 1.0 / det_s
            sinv = np.stack((np.stack((s[..., 1, 1], -s[..., 0, 1]), -1), np.stack((-s[..., 0, 1], s[..., 0, 0]), -1)), -2) * inv_ds[..., None, None]
            k_g = gym.tr(sinv @ ac)
            ka = k_g @ ac
            lam[ids] = gym.sym(lam_v - ka - gym.tr(ka) + (k_g @ s) @ gym.tr(k_g))
        slots["parameter"].append(np.argmax(pr * info, axis=1)); scores.append(info)
        m, p1, ll, *_ = r.update(mu, p, models, q[:, None], c, rn, u[:, t, None], o[:, t, None], vis_t[:, None])
        pi = r.softmax(np.log(pr) + ll)
        d = m - mean
        kl = 0.5 * (
            np.trace(np.linalg.solve(v, p1), axis1=-2, axis2=-1)
            + np.sum(d * np.linalg.solve(v, d[..., None])[..., 0], -1)
            - D + np.linalg.slogdet(v)[1] - np.linalg.slogdet(p1)[1]
        )
        slots["posterior"].append(pi.argmax(1)); slots["state_kl"].append((pi * np.maximum(0.0, kl)).argmax(1))
        slots["roundrobin"].append(age % B); age += vis_t
        slots["random0"].append(np.array([s0.integers(B) for s0 in rng0]))
        slots["random1"].append(np.array([s1.integers(B) for s1 in rng1]))
        predictions.append(r.mixture(m, p1, pi)[0]); branches.append(pi); mu, p = m, p1
    min_eig = float(np.linalg.eigvalsh(lam).min())
    assert min_eig > 0.0
    return (
        {k: np.where(vis, np.stack(v, 1), -1) for k, v in slots.items()},
        np.stack(predictions, 1), np.stack(scores, 1), np.stack(branches, 1), min_eig,
    )


def _cpu_arm_worker(args):
    tag, arm, data, fit, sched_arm = args
    _W_R.R = len(fit[0])
    if arm in ("global", "rls", "oracle_mode"):
        p, det, _ = _W_R.reader(data, fit, arm, None); dose = None
    else:
        p, dose, det = _W_GYM.learner(_W_R, data, fit, arm, sched_arm)
    return tag, arm, p, dose, det


def slice_d(data, lo, hi): return [v[lo:hi] for v in data]
def slice_f(fit, lo, hi): return tuple(v[lo:hi] for v in fit)


def concat_ref(parts):
    sched = {k: np.concatenate([p[0][k] for p in parts], 0) for k in parts[0][0]}
    pred = np.concatenate([p[1] for p in parts], 0)
    scores = np.concatenate([p[2] for p in parts], 0)
    branches = np.concatenate([p[3] for p in parts], 0)
    min_eig = min(p[4] for p in parts)
    return sched, pred, dict(min_parameter_eigenvalue=min_eig, blackout_covariance_change=0.0, parameter_scores=scores, reference_posterior=branches)


def run_mode(mode_name, pool, r, gym, ref_json, device):
    n = 64
    trseeds = np.arange(n * 4).reshape(n, 4) + 26182000
    no = np.arange(n).reshape(n, 1) + 26183000
    sh = np.arange(n).reshape(n, 1) + 26184000

    if device is not None:
        torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize(device)
    t_total0 = time.perf_counter()

    def par_ds(seeds, shift):
        flat = [(i, int(s)) for i, row in enumerate(seeds) for s in row]
        cs = (len(flat) + 5) // 6
        chunks = [flat[k:k+cs] for k in range(0, len(flat), cs)]
        res = list(pool.map(_world_chunk, [(ch, shift) for ch in chunks]))
        return [np.stack(v).reshape(*seeds.shape, *v[0].shape) for v in zip(*[row for p_, _ in res for row in p_])], [h for _, hp in res for h in hp]

    t0 = time.perf_counter()
    td, th = par_ds(trseeds, False); nd, nh = par_ds(no, False); sd, shh = par_ds(sh, True)
    t_ds = time.perf_counter() - t0

    t1 = time.perf_counter()
    fit = r.fitbank(td)
    mod = [v.copy() for v in sd]; mod[4][:, :, 181:] += 2 * mod[6][:, :, 181:, None]
    t_fit = time.perf_counter() - t1

    t2 = time.perf_counter()
    if mode_name in ("cpu6_sharded_fast", "optimal_cpu6_ref_plus_hetero_cudagraph_arms"):
        # Pure 6-core CPU: shard nominal(2), shift(2), shift_mod(2) across all 6 cores!
        b2 = [(0, 32), (32, 64)]
        f_no = [pool.submit(_cpu_ref_shard_fast, (slice_d(nd, a, b), slice_f(fit, a, b), no[a:b, 0])) for a, b in b2]
        f_sh = [pool.submit(_cpu_ref_shard_fast, (slice_d(sd, a, b), slice_f(fit, a, b), sh[a:b, 0])) for a, b in b2]
        f_md = [pool.submit(_cpu_ref_shard_fast, (slice_d(mod, a, b), slice_f(fit, a, b), sh[a:b, 0])) for a, b in b2]
        sched_no, ref_no, diag_no = concat_ref([f.result() for f in f_no])
        sched_sh, ref_sh, diag_sh = concat_ref([f.result() for f in f_sh])
        ms, _, md = concat_ref([f.result() for f in f_md])
        t_gpu_ref = 0.0
    else:
        # Balanced hetero CPU+GPU:
        #   - RTX 3050 GPU runs 20 nominal roots (CUDA-Graphed FP64)
        #   - 6 CPU cores concurrently run remaining 44 nominal roots (2 shards of 22) + 64 shift (2 shards of 32) + 64 mod (2 shards of 32)!
        f_no_cpu = [pool.submit(_cpu_ref_shard_fast, (slice_d(nd, a, b), slice_f(fit, a, b), no[a:b, 0])) for a, b in [(20, 42), (42, 64)]]
        f_sh = [pool.submit(_cpu_ref_shard_fast, (slice_d(sd, a, b), slice_f(fit, a, b), sh[a:b, 0])) for a, b in [(0, 32), (32, 64)]]
        f_md = [pool.submit(_cpu_ref_shard_fast, (slice_d(mod, a, b), slice_f(fit, a, b), sh[a:b, 0])) for a, b in [(0, 32), (32, 64)]]
        g_no = cg.reference_cudagraph_gpu([slice_d(nd, 0, 20)], slice_f(fit, 0, 20), [no[:20, 0]], device)[0]
        torch.cuda.synchronize(device)
        t_gpu_ref = time.perf_counter() - t2
        g_part = (g_no[0], g_no[1], g_no[2]["parameter_scores"], g_no[2]["reference_posterior"], g_no[2]["min_parameter_eigenvalue"])
        sched_no, ref_no, diag_no = concat_ref([g_part] + [f.result() for f in f_no_cpu])
        sched_sh, ref_sh, diag_sh = concat_ref([f.result() for f in f_sh])
        ms, _, md = concat_ref([f.result() for f in f_md])
    t_ref = time.perf_counter() - t2

    t3 = time.perf_counter()
    nine_arms = ("frozen_bank", "parameter", "posterior", "state_kl", "roundrobin", "random0", "random1")
    nominal, shift, pred_no, pred_sh, doses_sh = {}, {}, {}, {}, {}

    if mode_name == "cpu6_sharded_fast":
        futs = []
        for a in nine_arms:
            futs.append(pool.submit(_cpu_arm_worker, ("nominal", a, nd, fit, None if a == "frozen_bank" else sched_no[a])))
            futs.append(pool.submit(_cpu_arm_worker, ("shift", a, sd, fit, None if a == "frozen_bank" else sched_sh[a])))
        futs.append(pool.submit(_cpu_arm_worker, ("replay_check", "parameter", sd, fit, sched_sh["parameter"])))
        futs.append(pool.submit(_cpu_arm_worker, ("mod_check", "parameter", mod, fit, ms["parameter"])))
        for cond, data in (("nominal", nd), ("shift", sd)):
            for a in ("global", "rls", "oracle_mode", "pooled_dose"):
                futs.append(pool.submit(_cpu_arm_worker, (cond, a, data, fit, None)))
        t_gpu_arms = 0.0
        for fut in futs:
            tag, a, p, dose, _ = fut.result()
            if tag == "replay_check": again_p, again_d = p, dose
            elif tag == "mod_check": mp = p
            elif tag == "nominal": pred_no[a] = p; nominal[a] = r.score(p, nd)
            else:
                pred_sh[a] = p; shift[a] = r.score(p, sd)
                if dose is not None: doses_sh[a] = dose
    else:
        # Balanced hetero CPU+GPU:
        #   - optimal mode: GPU runs 7 batched shift 9-slot trajectories (5 shift + replay + mod_check),
        #     6 CPU cores concurrently run 9 9-slot trajectories (7 nominal + 2 shift) + 8 single-slot arms!
        if mode_name == "optimal_cpu6_ref_plus_hetero_cudagraph_arms":
            gpu_shift_arms = ("parameter", "posterior", "state_kl")
            cpu_shift_arms = ("frozen_bank", "roundrobin", "random0", "random1")
        else:
            gpu_shift_arms = ("parameter", "posterior")
            cpu_shift_arms = ("frozen_bank", "state_kl", "roundrobin", "random0", "random1")
        futs = []
        for a in nine_arms:
            futs.append(pool.submit(_cpu_arm_worker, ("nominal", a, nd, fit, None if a == "frozen_bank" else sched_no[a])))
        for a in cpu_shift_arms:
            futs.append(pool.submit(_cpu_arm_worker, ("shift", a, sd, fit, None if a == "frozen_bank" else sched_sh[a])))
        for cond, data in (("nominal", nd), ("shift", sd)):
            for a in ("global", "rls", "oracle_mode", "pooled_dose"):
                futs.append(pool.submit(_cpu_arm_worker, (cond, a, data, fit, None)))

        gpu_tasks = [{"cond": "shift", "arm": a, "data": sd, "sched": sched_sh[a]} for a in gpu_shift_arms]
        gpu_tasks.append({"cond": "replay_check", "arm": "parameter", "data": sd, "sched": sched_sh["parameter"]})
        gpu_tasks.append({"cond": "mod_check", "arm": "parameter", "data": mod, "sched": ms["parameter"]})
        preds_gpu, doses_gpu = cg.learner_cudagraph_9slot_gpu(gpu_tasks, fit, device)
        torch.cuda.synchronize(device)
        t_gpu_arms = time.perf_counter() - t3

        n_gs = len(gpu_shift_arms)
        for i, a in enumerate(gpu_shift_arms):
            pred_sh[a] = preds_gpu[i]; shift[a] = r.score(preds_gpu[i], sd); doses_sh[a] = doses_gpu[i]
        again_p, again_d = preds_gpu[n_gs], doses_gpu[n_gs]
        mp = preds_gpu[n_gs + 1]

        for fut in futs:
            tag, a, p, dose, _ = fut.result()
            if tag == "nominal": pred_no[a] = p; nominal[a] = r.score(p, nd)
            else:
                pred_sh[a] = p; shift[a] = r.score(p, sd)
                if dose is not None: doses_sh[a] = dose
    t_arms = time.perf_counter() - t3

    np.testing.assert_allclose(pred_no["frozen_bank"], ref_no, rtol=0, atol=1e-10)
    np.testing.assert_allclose(pred_sh["frozen_bank"], ref_sh, rtol=0, atol=1e-10)
    assert np.array_equal(again_p, pred_sh["parameter"]) and np.array_equal(again_d, doses_sh["parameter"])
    assert np.array_equal(ms["parameter"][:, :182], sched_sh["parameter"][:, :182])
    assert np.array_equal(mp[:, :181], pred_sh["parameter"][:, :181])
    assert np.array_equal(md["parameter_scores"][:, :182], diag_sh["parameter_scores"][:, :182])

    e = shift["parameter"][:, 0]
    effects = {k: shift[k][:, 0] - e for k in ("posterior", "state_kl", "roundrobin", "global", "rls", "frozen_bank", "pooled_dose", "oracle_mode")}
    effects["random_mean"] = (shift["random0"][:, 0] + shift["random1"][:, 0]) / 2 - e
    effects["nominal_posterior"] = nominal["posterior"][:, 0] - nominal["parameter"][:, 0]
    sham = shift["random0"][:, 0] - shift["random1"][:, 0]
    boot = np.random.default_rng(26185000).integers(0, n, (2000, n))
    contrasts = {k: dict(mean=float(v.mean()), wins=int((v > 0).sum()), losses=int((v < 0).sum()), ci=np.quantile(v[boot].mean(1), [0.025, 0.975]).tolist()) for k, v in effects.items()}
    pilot = dict(
        schema_version=1, experiment_id="JESTA-11-parameter-allocation",
        independent_unit="independent template with disjoint fit and development worlds",
        alpha="0.05", scientific_min_effect="0.02", target_effect="0.08", measurement_resolution="0.000001",
        sham_quantile="0.95", sham_confidence="0.95", planned_comparisons=10, confirm_units_planned=128,
        pilot_from_development_only=True, heldout_sealed=False, units_independent=True,
        pilot=[dict(unit_id=str(s), paired_effect=f"{v:.10f}", sham_effects=[f"{w:.10f}"]) for s, v, w in zip(sh[:, 0], effects["posterior"], sham)],
    )
    t_total = time.perf_counter() - t_total0
    peak_vram = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if device is not None else 0.0

    sched_agree = {k: {"exact_match_all": bool(np.array_equal(np.asarray(sched_sh[k]), np.asarray(ref_json["shift_schedule"][k]))), "mismatches": int(np.sum(np.asarray(sched_sh[k]) != np.asarray(ref_json["shift_schedule"][k]))), "visible_total": int(np.sum(np.asarray(ref_json["shift_schedule"][k]) >= 0))} for k in sched_sh}
    ps_diff = float(np.max(np.abs(diag_sh["parameter_scores"] - np.asarray(ref_json["shift_parameter_scores"]))))
    rp_diff = float(np.max(np.abs(diag_sh["reference_posterior"] - np.asarray(ref_json["shift_reference_posterior"]))))
    dose_diff = max(float(np.max(np.abs(doses_sh[k] - np.asarray(ref_json["shift_dose"][k])))) for k in ref_json["shift_dose"])
    row_diffs = [float(np.max(np.abs((nominal if c == "nominal" else shift)[a] - np.asarray(ref_json["rows"][c][a])))) for c in ("nominal", "shift") for a in ARMS]
    c_diffs = {k: abs(contrasts[k]["mean"] - ref_json["contrasts"][k]["mean"]) for k in ref_json["contrasts"]}
    return {
        "timing": {
            "total_s": round(t_total, 4), "dataset_s": round(t_ds, 4), "fitbank_s": round(t_fit, 4),
            "ref_phase_s": round(t_ref, 4), "ref_gpu_s": round(t_gpu_ref, 4),
            "arms_phase_s": round(t_arms, 4), "arms_gpu_s": round(t_gpu_arms, 4),
            "peak_vram_mib": round(peak_vram, 3),
        },
        "speedup_vs_baseline": round(67.571557 / t_total, 2),
        "parity": {
            "pilot_exact_equal": pilot == ref_json["pilot"],
            "max_abs_parameter_scores": ps_diff,
            "max_abs_reference_posterior": rp_diff,
            "max_abs_shift_dose": dose_diff,
            "max_abs_all_7040_root_metrics": max(row_diffs),
            "max_abs_contrast_mean": max(c_diffs.values()),
            "schedule_agreement": sched_agree,
        },
    }


def main():
    device = torch.device("cuda:0")
    _ = torch.zeros(1, device=device); torch.cuda.synchronize(device)
    import lzma
    ref_json = json.loads(RECEIPT_CPU.read_text(encoding="utf-8") if RECEIPT_CPU.is_file() else lzma.decompress(RECEIPT_CPU_XZ.read_bytes()).decode("utf-8"))
    spec = importlib.util.spec_from_file_location("jesta11_gym_bal", HERE / "gym.py")
    gym = importlib.util.module_from_spec(spec); spec.loader.exec_module(gym)
    r = gym.dependency(); r.R = 64; old = r.template; r.template = lambda i: old(i + 20000)

    out = {"device": torch.cuda.get_device_name(0), "baseline_single_process_cpu_s": 67.571557, "runs": {}}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6, initializer=_init_w, initargs=(str(HERE),)) as pool:
        # Warm pool once
        list(pool.map(_world_chunk, [([(0, 26182000)], False)]))
        out["runs"]["cpu6_sharded_fast"] = run_mode("cpu6_sharded_fast", pool, r, gym, ref_json, None)
        out["runs"]["optimal_cpu6_ref_plus_hetero_cudagraph_arms"] = run_mode("optimal_cpu6_ref_plus_hetero_cudagraph_arms", pool, r, gym, ref_json, device)

    OUT_PATH.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
