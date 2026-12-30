"""Fit gold-free off-manifold violation thresholds strictly on LVMI-02 transport_fit seeds [10..17].

Strict non-leakage rule:
  - Loads ONLY research/lean_mechinterp/lvmi02/results/transport_fit/tied/seed_{10..17}.
  - Never reads any development/ or confirmation checkpoint.
  - Computes root-local unlabeled 24D calibration prototypes (P_v1, P_v2) from CAL_PREFIXES_16
    (TRANSPORT_FIT_OPS only, zero DEV_OPS, zero oracle labels, zero readout-head queries).
  - Freezes scalar Visit-2 and Visit-3 thresholds tau_v2, tau_v3 as the exact 95th percentile
    of clean excess off-manifold distance v_exc(h) = max(0, d1_24d(h) - cal_max(r)) / sep_24d(r)
    across the 8 fit roots x 32 clean prefixes (256 clean states per visit).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
CYBORG01_DIR = REPO_ROOT / "research" / "bpd-cyborg-01"
CYBORG02_DIR = REPO_ROOT / "research" / "bpd-cyborg-02"
CYBORG03_DIR = REPO_ROOT / "research" / "bpd-cyborg-03"
for p in (str(LVMI02_DIR), str(CYBORG01_DIR), str(CYBORG02_DIR), str(CYBORG03_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import interface_24d as io24  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402

FIT_SEEDS: tuple[int, ...] = tuple(range(10, 18))
DEV_SEEDS: tuple[int, ...] = tuple(range(101, 113))
assert set(FIT_SEEDS).isdisjoint(set(DEV_SEEDS))

PRIMARY_PREFIXES_32: tuple[tuple[int, int, str, str], ...] = tuple(
    (s0, nu, op1, op2)
    for (s0, nu, op1) in lvmi_task.V1_PREFIXES
    for op2 in lvmi_task.DEV_REVERSIBLE_OPS
)


def round_half_away(x: float) -> int:
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return -int(math.floor(-x + 0.5))


def dist24_sq(a: list[int], b: list[int]) -> int:
    return sum((a[i] - b[i]) * (a[i] - b[i]) for i in range(lvmi_transport.PERSISTENT_DIM))


def dist24(a: list[int], b: list[int]) -> float:
    return math.sqrt(dist24_sq(a, b))


def mean_pairwise_sep(protos: list[list[int]]) -> float:
    ds = [dist24(protos[i], protos[j]) for i in range(4) for j in range(i + 1, 4)]
    return sum(ds) / len(ds)


def calibrate_unlabeled_manifold_and_io(
    mdl: dict[str, Any],
    base_fsm: programs.BoundedFSMProgram,
    prefixes: tuple[tuple[int, int, str, str], ...] = io24.CAL_PREFIXES_16,
    op3: str = "REF0",
) -> tuple[io24.Calibrated24DIOFSM, dict[str, Any]]:
    """Unlabeled per-root 24D I/O + gold-free Visit-1/Visit-2 prototype manifold summary.

    Reuses the exact same 16 unlabeled TRANSPORT_FIT_OPS prefixes as BPD-CYBORG-03 (#431)
    with ZERO extra native block calls, ZERO DEV_OPS, ZERO oracle labels, and ZERO head queries.
    """
    io24.assert_disjoint_calibration_prefixes(prefixes)
    cal_fsm, meta = io24.calibrate_24d_io(mdl, base_fsm, prefixes=prefixes, op3=op3)

    b_v1: list[list[list[int]]] = [[] for _ in range(4)]
    cal_v1_vecs: list[list[int]] = []
    cal_v2_vecs: list[list[int]] = []
    for s0, nu, op1, op2 in prefixes:
        h1 = lvmi_model.visit1_state(mdl, (s0, nu, op1))
        f1 = lvmi_transport.flatten_persistent(h1)
        q1 = base_fsm.encode([h1[3][0], h1[3][1]])
        b_v1[q1].append(f1)
        cal_v1_vecs.append(f1)
        h2 = lvmi_model.step_visit(mdl, h1, op2, 1)
        cal_v2_vecs.append(lvmi_transport.flatten_persistent(h2))

    p_v1: list[list[int]] = []
    empty_v1: list[int] = []
    for q in range(4):
        if b_v1[q]:
            nb = float(len(b_v1[q]))
            p_v1.append([round_half_away(sum(v[c] for v in b_v1[q]) / nb) for c in range(lvmi_transport.PERSISTENT_DIM)])
        else:
            empty_v1.append(q)
            p_v1.append(base_fsm.prototypes_24d[q][:])

    sep_v1 = mean_pairwise_sep(p_v1)
    sep_v2 = mean_pairwise_sep(cal_fsm.prototypes_v2_24d)
    cal_d1_v1 = [min(dist24(v, p_v1[q]) for q in range(4)) for v in cal_v1_vecs]
    cal_d1_v2 = [min(dist24(v, cal_fsm.prototypes_v2_24d[q]) for q in range(4)) for v in cal_v2_vecs]

    manifold = {
        "prototypes_v1_24d_int": p_v1,
        "prototypes_v2_24d_int": cal_fsm.prototypes_v2_24d,
        "prototypes_v3_24d_int": cal_fsm.prototypes_v3_24d,
        "empty_buckets_v1": empty_v1,
        "sep_v1": sep_v1,
        "sep_v2": sep_v2,
        "cal_max_d1_v1": max(cal_d1_v1),
        "cal_rms_d1_v1": math.sqrt(sum(d * d for d in cal_d1_v1) / len(cal_d1_v1)),
        "cal_max_d1_v2": max(cal_d1_v2),
        "cal_rms_d1_v2": math.sqrt(sum(d * d for d in cal_d1_v2) / len(cal_d1_v2)),
        "cal_meta": meta,
        "oracle_labels_used": False,
        "readout_head_queried": False,
    }
    return cal_fsm, manifold


def compute_v_exc(vec24: list[int], protos: list[list[int]], cal_max: float, sep: float) -> tuple[float, float, int]:
    """Gold-free excess off-manifold violation score v_exc(h) = max(0, d1(h) - cal_max) / sep.

    Returns (v_exc, v_raw, nearest_q). Uses ONLY incoming 24D state + unlabeled prototypes.
    """
    best_q = 0
    best_d2 = dist24_sq(vec24, protos[0])
    for q in range(1, 4):
        d2 = dist24_sq(vec24, protos[q])
        if d2 < best_d2:
            best_d2 = d2
            best_q = q
    d1 = math.sqrt(best_d2)
    denom = sep if sep > 1e-9 else 1.0
    v_raw = d1 / denom
    v_exc = max(0.0, d1 - cal_max) / denom
    return v_exc, v_raw, best_q


def fit_thresholds() -> dict[str, Any]:
    bundle = io24.load_frozen_cyborg01_tied_bundle()
    frozen_fsm = programs.BoundedFSMProgram(bundle["bounded_fsm"])

    v2_clean_v_exc: list[float] = []
    v3_clean_v_exc: list[float] = []
    fit_roots_meta: list[dict[str, Any]] = []

    for seed in FIT_SEEDS:
        mp = LVMI02_DIR / "results" / "transport_fit" / "tied" / f"seed_{seed}" / "final" / "model.json"
        raw_bytes = mp.read_bytes()
        mdl = json.loads(raw_bytes.decode("utf-8"))
        lvmi_model.validate_model(mdl)
        cal_fsm, man = calibrate_unlabeled_manifold_and_io(mdl, frozen_fsm)
        p_v1 = man["prototypes_v1_24d_int"]
        p_v2 = cal_fsm.prototypes_v2_24d

        r_v2: list[float] = []
        r_v3: list[float] = []
        for p2 in PRIMARY_PREFIXES_32:
            h1 = lvmi_model.visit1_state(mdl, p2[:3])
            h2 = lvmi_model.step_visit(mdl, h1, p2[3], 1)
            ve2, _, _ = compute_v_exc(lvmi_transport.flatten_persistent(h1), p_v1, man["cal_max_d1_v1"], man["sep_v1"])
            ve3, _, _ = compute_v_exc(lvmi_transport.flatten_persistent(h2), p_v2, man["cal_max_d1_v2"], man["sep_v2"])
            r_v2.append(ve2)
            r_v3.append(ve3)
            v2_clean_v_exc.append(ve2)
            v3_clean_v_exc.append(ve3)
        fit_roots_meta.append({
            "seed": seed,
            "model_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "sep_v1": round(man["sep_v1"], 6),
            "sep_v2": round(man["sep_v2"], 6),
            "cal_max_d1_v1": round(man["cal_max_d1_v1"], 6),
            "cal_max_d1_v2": round(man["cal_max_d1_v2"], 6),
            "clean_v_exc_v2_mean": round(sum(r_v2) / len(r_v2), 6),
            "clean_v_exc_v2_max": round(max(r_v2), 6),
            "clean_v_exc_v3_mean": round(sum(r_v3) / len(r_v3), 6),
            "clean_v_exc_v3_max": round(max(r_v3), 6),
        })

    s2 = sorted(v2_clean_v_exc)
    s3 = sorted(v3_clean_v_exc)
    idx95 = int(0.95 * len(s2))
    tau_v2 = round(s2[idx95], 6)
    tau_v3 = round(s3[idx95], 6)
    return {
        "schema": "RAM-CYBORG-BLC-01/fit-gate-calibration/v1",
        "fit_seeds": list(FIT_SEEDS),
        "dev_roots_touched": False,
        "oracle_labels_used": False,
        "readout_head_queried": False,
        "n_clean_states_per_visit": len(s2),
        "quantile_rule": "exact_index_floor_0.95_of_sorted_clean_fit_v_exc",
        "tau_v2": tau_v2,
        "tau_v3": tau_v3,
        "v2_clean_summary": {
            "mean": round(sum(s2) / len(s2), 6),
            "p90": round(s2[int(0.90 * len(s2))], 6),
            "p95_frozen_tau": tau_v2,
            "max": round(s2[-1], 6),
        },
        "v3_clean_summary": {
            "mean": round(sum(s3) / len(s3), 6),
            "p90": round(s3[int(0.90 * len(s3))], 6),
            "p95_frozen_tau": tau_v3,
            "max": round(s3[-1], 6),
        },
        "fit_roots": fit_roots_meta,
    }


def main() -> int:
    res = fit_thresholds()
    out_path = HERE / "results" / "fit_gate_calibration.json"
    io24.write_json_lf(out_path, res)
    print(json.dumps({k: res[k] for k in ("schema", "fit_seeds", "tau_v2", "tau_v3", "v2_clean_summary", "v3_clean_summary")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
