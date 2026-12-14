"""JESTA-12-3050 Stage A Post-Run Audit, Exact Sign/Holm Statistics, Replay & Manifest Builder.

Usage:
  python analyze_j12_dev01.py --run-dir <runs/dev01-3050> --replay-dir <runs/dev01-3050-replay> \
      [--cpu-replay-dir <runs/dev01-cpu-replay>] --out-dir <research/jesta-12-3050/dev01>
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

METRIC_NAMES = (
    "early_return_bounded_mse",
    "overall_bounded_mse",
    "early_return_raw_mse",
    "overall_raw_mse",
    "blackout_raw_mse",
)
ALL_ARMS = (
    "frozen",
    "pooled",
    "shared",
    "shrink_only",
    "hybrid",
    "sham0",
    "sham1",
    "legacy_rls",
    "oracle_mode",
)
TORCH_ARMS = ("frozen", "pooled", "shared", "shrink_only", "hybrid", "sham0", "sham1")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def exact_two_sided_sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * p)
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def compare_run_dirs(dir_a: Path, dir_b: Path) -> dict:
    """Compare all 18 per-arm NPZ files between two run directories."""
    out = {}
    max_pred = 0.0
    max_dose = 0.0
    max_post = 0.0
    max_score = 0.0
    bit_identical_count = 0
    total_npz = 0
    for cond in ("nominal", "shift"):
        for arm in ALL_ARMS:
            fn = f"{cond}-{arm}.npz"
            pa, pb = dir_a / fn, dir_b / fn
            if not pa.exists() or not pb.exists():
                out[fn] = {"missing": True}
                continue
            total_npz += 1
            exact_bytes = sha256_file(pa) == sha256_file(pb)
            if exact_bytes:
                bit_identical_count += 1
            za = np.load(pa)
            zb = np.load(pb)
            entry = {"bit_identical": exact_bytes, "sha_a": sha256_file(pa), "sha_b": sha256_file(pb)}
            for k in sorted(za.files):
                diff = float(np.max(np.abs(za[k] - zb[k])))
                entry[f"max_abs_{k}"] = diff
                if k == "pred":
                    max_pred = max(max_pred, diff)
                elif k == "dose":
                    max_dose = max(max_dose, diff)
                elif k == "posterior":
                    max_post = max(max_post, diff)
                elif k == "score":
                    max_score = max(max_score, diff)
            out[fn] = entry
    return {
        "total_npz": total_npz,
        "bit_identical_npz": bit_identical_count,
        "max_abs_pred": max_pred,
        "max_abs_dose": max_dose,
        "max_abs_posterior": max_post,
        "max_abs_score": max_score,
        "files": out,
    }


def posterior_entropy_stats(run_dir: Path) -> dict:
    """Compute effective branch count exp(H(pi)) and max posterior weight across all 9-slot arms."""
    stats = {}
    for cond in ("nominal", "shift"):
        stats[cond] = {}
        for arm in TORCH_ARMS:
            z = np.load(run_dir / f"{cond}-{arm}.npz")
            pi = z["posterior"]  # (R, T, K)
            eps = 1e-30
            ent = -np.sum(pi * np.log(np.maximum(pi, eps)), axis=-1)  # (R, T)
            eff_k = np.exp(ent)
            top1 = np.max(pi, axis=-1)
            # Post-warmup t >= 96
            stats[cond][arm] = {
                "K": int(pi.shape[-1]),
                "mean_entropy_post_warmup": float(ent[:, 96:].mean()),
                "mean_eff_slots_post_warmup": float(eff_k[:, 96:].mean()),
                "min_eff_slots_post_warmup": float(eff_k[:, 96:].min()),
                "mean_top1_prob_post_warmup": float(top1[:, 96:].mean()),
                "final_step_eff_slots_mean": float(eff_k[:, -1].mean()),
            }
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--replay-dir", type=Path, required=True)
    ap.add_argument("--cpu-replay-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rec = json.loads((args.run_dir / "receipt.json").read_text(encoding="utf-8"))
    preflight = json.loads((args.run_dir / "preflight.json").read_text(encoding="utf-8"))
    status = json.loads((args.run_dir / "status.json").read_text(encoding="utf-8"))
    roots = rec["roots"]
    n_roots = len(roots)
    rows = rec["rows"]

    # 1. Aggregate metrics table across all 9 arms x 5 metrics x 2 conditions
    agg = {}
    for cond in ("nominal", "shift"):
        agg[cond] = {}
        for arm in ALL_ARMS:
            arr = np.asarray(rows[cond][arm], dtype=np.float64)  # (R, 5)
            agg[cond][arm] = {
                METRIC_NAMES[j]: {
                    "mean": float(arr[:, j].mean()),
                    "std": float(arr[:, j].std(ddof=1)),
                    "median": float(np.median(arr[:, j])),
                    "min": float(arr[:, j].min()),
                    "max": float(arr[:, j].max()),
                }
                for j in range(5)
            }

    # 2. All 9 registered contrasts + descriptive bootstrap + exact two-sided root sign + Holm-Bonferroni
    shift_rows = {a: np.asarray(rows["shift"][a], dtype=np.float64)[:, 0] for a in ALL_ARMS}
    nom_rows = {a: np.asarray(rows["nominal"][a], dtype=np.float64)[:, 0] for a in ALL_ARMS}
    contrasts_vec = {a: shift_rows[a] - shift_rows["hybrid"] for a in ALL_ARMS if a != "hybrid"}
    contrasts_vec["nominal_shared"] = nom_rows["shared"] - nom_rows["hybrid"]

    # Also compute helpful diagnostic contrasts (not part of the 9 registered family, clearly labeled secondary)
    secondary_vec = {
        "pooled_minus_shared": shift_rows["pooled"] - shift_rows["shared"],
        "pooled_minus_shrink_only": shift_rows["pooled"] - shift_rows["shrink_only"],
        "shared_minus_shrink_only": shift_rows["shared"] - shift_rows["shrink_only"],
        "sham0_minus_sham1": shift_rows["sham0"] - shift_rows["sham1"],
        "legacy_rls_minus_pooled": shift_rows["legacy_rls"] - shift_rows["pooled"],
        "legacy_rls_minus_shared": shift_rows["legacy_rls"] - shift_rows["shared"],
        "frozen_minus_pooled": shift_rows["frozen"] - shift_rows["pooled"],
    }

    rng = np.random.default_rng(26275000)
    boot = rng.integers(0, n_roots, (2000, n_roots))

    raw_p = {}
    reg_contrasts = {}
    for name, v in contrasts_vec.items():
        wins = int((v > 0).sum())
        losses = int((v < 0).sum())
        ties = int((v == 0).sum())
        p_sign = exact_two_sided_sign_p(wins, losses)
        raw_p[name] = p_sign
        reg_contrasts[name] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)),
            "median": float(np.median(v)),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "boot_ci95": np.quantile(v[boot].mean(1), [0.025, 0.975]).tolist(),
            "exact_two_sided_sign_p": p_sign,
        }
    holm_p = holm_bonferroni(raw_p)
    for name in reg_contrasts:
        reg_contrasts[name]["holm_adjusted_p"] = holm_p[name]

    sec_contrasts = {}
    for name, v in secondary_vec.items():
        wins = int((v > 0).sum())
        losses = int((v < 0).sum())
        ties = int((v == 0).sum())
        sec_contrasts[name] = {
            "mean": float(v.mean()),
            "std": float(v.std(ddof=1)),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "boot_ci95": np.quantile(v[boot].mean(1), [0.025, 0.975]).tolist(),
            "exact_two_sided_sign_p": exact_two_sided_sign_p(wins, losses),
            "note": "descriptive_diagnostic_not_in_registered_9_family",
        }

    # 3. Preregistered Stage A Promotion Gate Audit
    best_shared_or_shrink = min(agg["shift"]["shared"]["early_return_bounded_mse"]["mean"],
                                agg["shift"]["shrink_only"]["early_return_bounded_mse"]["mean"])
    hybrid_mean = agg["shift"]["hybrid"]["early_return_bounded_mse"]["mean"]
    pooled_mean = agg["shift"]["pooled"]["early_return_bounded_mse"]["mean"]
    sham0_mean = agg["shift"]["sham0"]["early_return_bounded_mse"]["mean"]
    sham1_mean = agg["shift"]["sham1"]["early_return_bounded_mse"]["mean"]
    gain_over_best_shared_shrink = best_shared_or_shrink - hybrid_mean
    gain_over_pooled = pooled_mean - hybrid_mean
    gain_over_sham0 = sham0_mean - hybrid_mean
    gain_over_sham1 = sham1_mean - hybrid_mean

    gate_audit = {
        "hybrid_mean_shift_early_bmse": hybrid_mean,
        "best_of_shared_shrink_mean": best_shared_or_shrink,
        "gain_over_best_shared_or_shrink": gain_over_best_shared_shrink,
        "passes_best_shared_or_shrink_by_0_02": gain_over_best_shared_shrink >= 0.02,
        "gain_over_pooled": gain_over_pooled,
        "passes_pooled_by_0_02": gain_over_pooled >= 0.02,
        "gain_over_sham0": gain_over_sham0,
        "gain_over_sham1": gain_over_sham1,
        "beats_both_shams": (gain_over_sham0 > 0.0) and (gain_over_sham1 > 0.0),
        "evalmath_verdict": preflight.get("verdict"),
        "evalmath_exit": status.get("preflight_exit"),
        "evalmath_floor": preflight.get("mechanistic_variation_floor"),
        "evalmath_observed_worst_sham": preflight.get("observed_worst_sham"),
        "evalmath_approx_resolvable_effect": preflight.get("approx_resolvable_effect"),
        "evalmath_reasons": preflight.get("reasons"),
        "residual_specialization_claim_authorized": (
            gain_over_best_shared_shrink >= 0.02
            and gain_over_pooled >= 0.02
            and gain_over_sham0 > 0.0
            and gain_over_sham1 > 0.0
            and preflight.get("verdict") == "READY_FOR_CONFIRMATION"
        ),
    }

    # 4. Replay parity checks
    same_dev_replay = compare_run_dirs(args.run_dir, args.replay_dir)
    cpu_replay = compare_run_dirs(args.run_dir, args.cpu_replay_dir) if args.cpu_replay_dir else None

    # 5. Posterior entropy stats
    post_stats = posterior_entropy_stats(args.run_dir)

    # 6. Export raw paired CSV for all 64 roots x all 9 arms (shift col 0 + nominal col 0)
    csv_path = args.out_dir / "per_root_primary_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        header = ["root_id"] + [f"shift_{a}" for a in ALL_ARMS] + [f"nominal_{a}" for a in ALL_ARMS] + ["primary_shared_minus_hybrid", "sham0_minus_sham1"]
        w.writerow(header)
        for i, rid in enumerate(roots):
            row = [rid]
            row += [f"{shift_rows[a][i]:.12f}" for a in ALL_ARMS]
            row += [f"{nom_rows[a][i]:.12f}" for a in ALL_ARMS]
            row += [f"{(shift_rows['shared'][i] - shift_rows['hybrid'][i]):.12f}",
                    f"{(shift_rows['sham0'][i] - shift_rows['sham1'][i]):.12f}"]
            w.writerow(row)

    # 7. Export compact receipt (without ~95MB float traces) + full NPZ SHA-256 manifest
    npz_manifest = {}
    for p in sorted(args.run_dir.glob("*.npz")):
        npz_manifest[p.name] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    for fn in ("receipt.json", "pilot.json", "preflight.json", "status.json"):
        p = args.run_dir / fn
        if p.exists():
            npz_manifest[fn] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}

    # Copy small canonical receipts into out_dir
    for fn in ("pilot.json", "preflight.json", "status.json"):
        (args.out_dir / fn).write_text((args.run_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")

    analysis = {
        "n_roots": n_roots,
        "hashes": rec["hashes"],
        "checks": rec["checks"],
        "environment": rec["environment"],
        "diagnostics": rec["diagnostics"],
        "aggregate_metrics": agg,
        "registered_contrasts_9": reg_contrasts,
        "secondary_diagnostic_contrasts": sec_contrasts,
        "stage_a_gate_audit": gate_audit,
        "posterior_entropy_stats": post_stats,
        "same_device_replay_audit": same_dev_replay,
        "cpu_replay_audit": cpu_replay,
        "run_artifacts_manifest": npz_manifest,
    }
    (args.out_dir / "ANALYSIS.json").write_text(json.dumps(analysis, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "gate_audit": gate_audit,
        "registered_contrasts_9": reg_contrasts,
        "same_device_replay_summary": {k: same_dev_replay[k] for k in ("total_npz", "bit_identical_npz", "max_abs_pred", "max_abs_dose", "max_abs_posterior", "max_abs_score")},
        "cpu_replay_summary": ({k: cpu_replay[k] for k in ("total_npz", "bit_identical_npz", "max_abs_pred", "max_abs_dose", "max_abs_posterior", "max_abs_score")} if cpu_replay else None),
    }, indent=2))


if __name__ == "__main__":
    main()
