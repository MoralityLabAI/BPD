"""CPU unit and synthetic end-to-end verification tests for NIETZSCHE-KEY-01."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

from src.analysis import (
    CORE_INDICES,
    DIFF_STEPS,
    compute_stability_atlas,
    evaluate_leave_one_domain_out,
    evaluate_phase_suite,
    linear_cka,
    run_evalmath_preflight,
)
from src.workload import (
    ALL_FAMILIES,
    SEEN_FAMILIES,
    UNSEEN_FAMILIES,
    generate_all_splits,
    verify_generation,
)

_EVALMATH_ENV = os.environ.get("EVALMATH_PREFLIGHT_PY", "").strip()
EVALMATH_PREFLIGHT = Path(_EVALMATH_ENV) if _EVALMATH_ENV else None


def test_workload_exactness_and_disjointness() -> None:
    splits = generate_all_splits()
    assert set(splits.keys()) == {
        "qualify_12", "cal_96", "dev_seen_72", "dev_unseen_72", "confirm_seen_72", "confirm_unseen_72"
    }
    assert len(splits["cal_96"]) == 96
    assert len(splits["dev_seen_72"]) == 72
    assert len(splits["dev_unseen_72"]) == 72
    assert len(splits["confirm_seen_72"]) == 72
    assert len(splits["confirm_unseen_72"]) == 72

    seen_sigs = set()
    for sname, rows in splits.items():
        if sname != "qualify_12":
            # Verify exact (z1, z2) balance per family
            fams = sorted({r.family for r in rows})
            for f in fams:
                sub = [r for r in rows if r.family == f]
                counts = [sum(1 for r in sub if r.y_quad == q) for q in range(4)]
                assert len(set(counts)) == 1, f"Unbalanced y_quad in {sname}/{f}: {counts}"
        for r in rows:
            assert r.spec_signature not in seen_sigs
            seen_sigs.add(r.spec_signature)
            assert r.z_xor_bit == (r.z1_bit ^ r.z2_bit)
            assert r.y_quad == (2 * r.z1_bit + r.z2_bit)
            # Self-verify exact oracle answer formatting
            v_ok = verify_generation(f"Step 1 done.\nFinal: \\boxed{{{r.gold_answer}}}", r)
            assert v_ok["correct"] and v_ok["boxed_exact_correct"] and not v_ok["degenerate_loop"]
            v_bad = verify_generation("Final: \\boxed{WRONG_TOKEN_99999}", r)
            assert not v_bad["correct"] and v_bad["behavioral_error"] == 1


def test_synthetic_stability_and_separation_pipeline() -> None:
    """Synthetic positive-control + null-control end-to-end test of analysis.py + EvalMath preflight."""
    splits = generate_all_splits()
    cal_rows = [r.to_dict() for r in splits["cal_96"]]
    ds_rows = [r.to_dict() for r in splits["dev_seen_72"]]
    du_rows = [r.to_dict() for r in splits["dev_unseen_72"]]

    rng = np.random.default_rng(12345)
    d = 256
    w_z1 = rng.standard_normal(d); w_z1 /= np.linalg.norm(w_z1)
    w_z2 = rng.standard_normal(d); w_z2 /= np.linalg.norm(w_z2)
    w_zx = rng.standard_normal(d); w_zx /= np.linalg.norm(w_zx)

    def make_synth_split(rows, is_unseen=False):
        n = len(rows)
        pl = np.zeros((n, 6, d), dtype=np.float64)
        pm = np.zeros((n, 6, d), dtype=np.float64)
        db = np.zeros((n, len(DIFF_STEPS), 6, d), dtype=np.float64)
        recs = []
        for i, r in enumerate(rows):
            base = rng.standard_normal(d) * 0.5
            sig = (2 * r["z1_bit"] - 1) * 1.4 * w_z1 + (2 * r["z2_bit"] - 1) * 1.4 * w_z2 + (2 * r["z_xor_bit"] - 1) * 1.2 * w_zx
            if is_unseen:
                sig = sig * 0.8  # partial unseen transfer
            for s in range(6):
                pl[i, s] = base + (0.6 if s >= 1 else 0.2) * sig + rng.standard_normal(d) * 0.25
                pm[i, s] = pl[i, s] + rng.standard_normal(d) * 0.1
            for ti in range(len(DIFF_STEPS)):
                for s in range(6):
                    db[i, ti, s] = base + (0.2 + 0.15 * ti) * sig + rng.standard_normal(d) * 0.3
            # Make behavioral error purely independent of internal activations (tests separation!)
            err = int(rng.random() < 0.35)
            p1 = 0.85 - 0.35 * err + rng.uniform(-0.08, 0.08)
            recs.append({
                "root_id": r["root_id"],
                "generated_tokens": 32,
                "verification": {"correct": bool(1 - err), "behavioral_error": err, "boxed_present": True},
                "output_confidence": {
                    "mean_top1_prob": float(np.clip(p1, 0.05, 0.99)),
                    "min_top1_prob": float(np.clip(p1 - 0.15, 0.01, 0.95)),
                    "p10_top1_prob": float(np.clip(p1 - 0.10, 0.02, 0.96)),
                    "mean_logit_margin": float(2.5 - 1.5 * err),
                    "min_logit_margin": float(0.8 - 0.5 * err),
                    "mean_entropy": float(0.4 + 0.8 * err),
                    "max_entropy": float(1.0 + 1.0 * err),
                },
            })
        return {"prefill_last": pl, "prefill_mean": pm, "diff_block_mean": db}, recs

    c_act, c_rec = make_synth_split(cal_rows, False)
    s_act, s_rec = make_synth_split(ds_rows, False)
    u_act, u_rec = make_synth_split(du_rows, True)

    atlas = compute_stability_atlas(c_act, s_act, u_act)
    assert 0.0 <= atlas["axes_disentanglement_summary"]["mean_within_pass_recurrent_cka_across_diffusion_steps"] <= 1.0
    assert linear_cka(c_act["prefill_last"][:, 1, :], c_act["prefill_last"][:, 1, :]) > 0.999999

    res = evaluate_phase_suite(
        phase_name="diff_t16",
        x_cal_4=[c_act["diff_block_mean"][:, 3, si, :] for si in CORE_INDICES],
        x_ev_seen_4=[s_act["diff_block_mean"][:, 3, si, :] for si in CORE_INDICES],
        x_ev_unseen_4=[u_act["diff_block_mean"][:, 3, si, :] for si in CORE_INDICES],
        cal_rows=cal_rows, ev_seen_rows=ds_rows, ev_unseen_rows=du_rows,
        cal_recs=c_rec, ev_seen_recs=s_rec, ev_unseen_recs=u_rec,
        ranks=(4, 8), primary_rank=8, n_random_draws=4, n_label_shams=4,
    )
    # In this synthetic world: BAE recovers oracle strongly (>0.85), beats random subspace,
    # YET output confidence beats BAE on behavioral error Brier (demonstrating reconstruction != behavioral sufficiency!)
    bae = res["rank_sweep"]["k8"]["bae_shared_lin"]
    rnd = res["rank_sweep"]["k8"]["ctrl_random_subspace"]
    oc = res["methods"]["ctrl_output_confidence"]
    assert bae["oracle_seen"]["mean_bit_bal_acc"] > 0.80
    assert bae["oracle_unseen"]["mean_bit_bal_acc"] > 0.72
    assert bae["oracle_seen"]["mean_bit_bal_acc"] > rnd["oracle_seen"]["mean_bit_bal_acc"] + 0.15
    assert oc["behavioral_seen"]["brier"] < bae["behavioral_seen"]["brier"]

    lodo = evaluate_leave_one_domain_out(
        [c_act["diff_block_mean"][:, 3, si, :] for si in CORE_INDICES],
        [s_act["diff_block_mean"][:, 3, si, :] for si in CORE_INDICES],
        cal_rows, ds_rows, rank=16,
    )
    assert set(lodo.keys()) == {"holdout_logic", "holdout_arithmetic", "holdout_storyworld"}

    # Verify exact upstream EvalMath preflight.py integration on 72 independent synthetic roots
    if EVALMATH_PREFLIGHT is not None and EVALMATH_PREFLIGHT.is_file():
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            bae_os = np.asarray(bae["oracle_seen"]["per_root_oracle_acc"])
            rnd_os = np.asarray(rnd["oracle_seen"]["per_root_oracle_acc_mean"])
            sham_draws = [
                (np.asarray(draw) - rnd_os).tolist()
                for draw in rnd["oracle_seen"]["per_draw_per_root_oracle_acc"]
            ]
            rep = run_evalmath_preflight(
                evalmath_preflight_py=EVALMATH_PREFLIGHT,
                experiment_id="SYNTH-TEST",
                unit_ids=[r["root_id"] for r in ds_rows],
                paired_effects=(bae_os - rnd_os).tolist(),
                sham_matrix_draws_by_root=sham_draws,
                scientific_min_effect="0.05",
                target_effect="0.10",
                measurement_resolution="1/216",
                planned_comparisons=4,
                confirm_units_planned=72,
                out_input_json=td_p / "in.json",
                out_report_json=td_p / "out.json",
            )
            assert rep["schema"] == "EvalMath/mechinterp-power-report/v2"
            assert rep["pilot_worlds"] == 72


if __name__ == "__main__":
    test_workload_exactness_and_disjointness()
    test_synthetic_stability_and_separation_pipeline()
    print("ALL CPU UNIT & SYNTHETIC END-TO-END TESTS PASSED!")
