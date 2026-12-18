"""Independent NumPy score audit of a completed BPD-ROT-JEPA-01 run (zero PyTorch/model imports)."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np

MAIN_ARMS = (
    "clean",
    "raw",
    "rot",
    "real",
    "wrong_clock",
    "shuffled",
    "sham0",
    "sham1",
    "sham2",
    "sham3",
    "samebit_clean_ctrl",
    "oracle_delta_L",
    "l_only_swap",
    "h_only_swap",
    "full_upstream_swap",
    "clean_opp_donor_HL",
)
CROSS_ARMS = (
    "cross_raw_rot",
    "cross_raw_real",
    "cross_raw_wrong_clock",
    "cross_equiv_rot",
    "cross_equiv_real",
    "cross_equiv_wrong_clock",
)
L_ONLY_EXACT_ARMS = {
    "raw",
    "rot",
    "real",
    "wrong_clock",
    "shuffled",
    "sham0",
    "sham1",
    "sham2",
    "sham3",
    "samebit_clean_ctrl",
    "oracle_delta_L",
    "cross_raw_rot",
    "cross_raw_real",
    "cross_raw_wrong_clock",
    "cross_equiv_rot",
    "cross_equiv_real",
    "cross_equiv_wrong_clock",
}
EVALMATH_BLOB_EXPECTED = "bc45006d675378ab963aae42dd3270939e25e150"


def apply_unary_op(state: np.ndarray, op: int) -> np.ndarray:
    if op == 0:
        return state.copy()
    if op == 1:
        return 1 - state
    if op == 2:
        return np.zeros_like(state)
    if op == 3:
        return np.ones_like(state)
    raise ValueError(op)


def independent_audit(run_dir: Path) -> dict[str, Any]:
    receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    smoke = "smoke" in receipt["scope"].lower()
    expected_budgets = (
        {"teacher_steps": 8, "fit_steps": 20, "bpd_steps": 4}
        if smoke
        else {"teacher_steps": 128, "fit_steps": 240, "bpd_steps": 32}
    )
    assert receipt["budgets"] == expected_budgets, (receipt["budgets"], expected_budgets)

    expected_dev = [1261399] if smoke else list(range(1261321, 1261333))
    roots = receipt["primary_lane"]["roots"]
    assert [r["seed"] for r in roots] == expected_dev, ([r["seed"] for r in roots], expected_dev)

    # Verify disjointness of train / tune / dev seeds on full run
    if not smoke:
        inv = receipt["root_inventory"]
        tr_s = {x["seed"] for x in inv["train_roots"]}
        tu_s = {x["seed"] for x in inv["tune_roots"]}
        dv_s = {x["seed"] for x in inv["dev_roots"]}
        assert tr_s.isdisjoint(tu_s) and tr_s.isdisjoint(dv_s) and tu_s.isdisjoint(dv_s)
        assert 1261399 not in (tr_s | tu_s | dv_s)

    words = [(i,) for i in range(4)] + list(itertools.product(range(4), repeat=2))
    rev = [i for i, w in enumerate(words) if all(o < 2 for o in w)]
    reset = [i for i in range(len(words)) if i not in rev]
    all_arms = set(MAIN_ARMS) | set(CROSS_ARMS)

    base_states = []
    for start in range(2):
        for word in itertools.product(range(4), repeat=3):
            b = start
            for op in word:
                b = (b, 1 - b, 0, 1)[op]
            base_states.append(b)
    base_states_arr = np.asarray(base_states, dtype=np.int64)

    def make_labels(start: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        cols = []
        for word in words:
            b = start.copy()
            for op in word:
                b = apply_unary_op(b, op)
            cols.append(tokens[b])
        return np.stack(cols, axis=1)

    endpoints = 0
    max_cert_err = 0.0
    max_h_diff = 0.0
    total_infeasible = 0

    for root in roots:
        sd = root["seed"]
        raw_path = run_dir / "raw" / f"raw-{sd}.npz"
        raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        assert raw_hash == receipt["raw_sha256"][raw_path.name], (raw_path.name, raw_hash)

        with np.load(raw_path, allow_pickle=False) as z:
            tokens = z["tokens"]
            assert tokens.tolist() == root["tokens"] and len(set(tokens.tolist())) == 6
            derang = z["derangement"].tolist()
            assert len(derang) == 64 and sorted(derang) == list(range(64)) and all(derang[i] != i for i in range(64))

            for k_str in ("1", "3"):
                k = int(k_str)
                g_rec = root["gaps"][k_str]
                # Under X clock (op=1), state after k steps flips k times
                expected_s = base_states_arr if (k % 2 == 0) else (1 - base_states_arr)
                s = z[f"k{k}_state"]
                assert np.array_equal(s, expected_s), (sd, k)
                gold = make_labels(s, tokens)
                cf = make_labels(1 - s, tokens)
                assert np.array_equal(gold, z[f"k{k}_gold"])
                assert np.array_equal(cf, z[f"k{k}_counterfactual"])
                assert np.array_equal(gold[:, reset], cf[:, reset])
                assert set(g_rec["arms"].keys()) == all_arms

                hits: dict[str, np.ndarray] = {}
                for arm in all_arms:
                    m = g_rec["arms"][arm]
                    logits = z[f"k{k}_{arm}_logits"]
                    feas = z[f"k{k}_{arm}_feasible"].astype(bool)
                    assert logits.shape == (128, 20, 11) and np.isfinite(logits).all()
                    assert feas.shape == (128,)
                    hit = (logits.argmax(-1) == cf) & feas[:, None]
                    hits[arm] = hit
                    endpoints += hit.size
                    total_infeasible += int((~feas).sum())
                    expected = {
                        "ix": int(hit[:, :2].sum()),
                        "both": int(hit[:, :2].all(1).sum()),
                        "rev": int(hit[:, rev].sum()),
                        "rev_all": int(hit[:, rev].all(1).sum()),
                        "reset": int(hit[:, reset].sum()),
                        "reset_all": int(hit[:, reset].all(1).sum()),
                        "full": int(hit.all(1).sum()),
                        "per_word": hit.sum(0).tolist(),
                        "feasible_count": int(feas.sum()),
                        "infeasible_count": int((~feas).sum()),
                    }
                    for key, val in expected.items():
                        assert m[key] == val, (sd, k, arm, key, m[key], val)
                    if arm in L_ONLY_EXACT_ARMS or arm == "clean":
                        cert = m["certificate"]
                        assert cert["h_diff"] == 0.0, (sd, k, arm, cert)
                        err = max(cert["head"], cert["l_radius"], cert["l_chord"])
                        assert err <= 1e-4, (sd, k, arm, cert)
                        max_cert_err = max(max_cert_err, err)
                        max_h_diff = max(max_h_diff, cert["h_diff"])

                clean_rst = hits["clean"][:, reset]
                for arm in all_arms:
                    m = g_rec["arms"][arm]
                    arm_rst = hits[arm][:, reset]
                    assert m["reset_recovered"] == int((arm_rst & ~clean_rst).sum())
                    assert m["reset_corrupted"] == int((~arm_rst & clean_rst).sum())

                a = hits["rot"][:, rev].all(1)
                b = hits["real"][:, rev].all(1)
                assert g_rec["rot_minus_real"] == (int(a.sum()) - int(b.sum())) / 128.0
                assert g_rec["paired_gain_rot_over_real"] == int((a & ~b).sum())
                assert g_rec["paired_loss_rot_vs_real"] == int((~a & b).sum())

                def rev_cnt(name: str) -> int:
                    return int(hits[name][:, rev].all(1).sum())

                expected_shams = [
                    (rev_cnt(f"sham{j}") - rev_cnt("clean")) / 128.0 for j in range(4)
                ] + [
                    (rev_cnt(f"sham{j}") - rev_cnt(f"sham{j + 1}")) / 128.0 for j in (0, 2)
                ]
                assert g_rec["shams"] == expected_shams, (sd, k, g_rec["shams"], expected_shams)

    # Cross-check pilot.json on non-smoke run
    pilot_checked = False
    if not smoke:
        pilot = json.loads((run_dir / "pilot.json").read_text(encoding="utf-8"))
        assert pilot["experiment_id"] == "BPD-ROT-JEPA-01"
        assert pilot["planned_comparisons"] == 1
        assert pilot["heldout_sealed"] is False
        assert len(pilot["pilot"]) == 12
        for row, root in zip(pilot["pilot"], roots, strict=True):
            assert row["unit_id"] == str(root["seed"])
            assert float(row["paired_effect"]) == root["gaps"]["1"]["rot_minus_real"]
            assert [float(x) for x in row["sham_effects"]] == root["gaps"]["1"]["shams"]
        pilot_checked = True

    # Verify vendored EvalMath preflight Git blob hash
    vendor_path = Path(__file__).resolve().parent / "vendor" / "evalmath_preflight.py"
    raw_em = vendor_path.read_bytes()
    em_blob = hashlib.sha1(f"blob {len(raw_em)}\0".encode() + raw_em).hexdigest()
    assert em_blob == EVALMATH_BLOB_EXPECTED, (em_blob, EVALMATH_BLOB_EXPECTED)

    return {
        "status": "AUDIT_PASS",
        "scope": receipt["scope"],
        "dev_roots": len(roots),
        "audited_endpoints": endpoints,
        "total_infeasible_proposals": total_infeasible,
        "max_l_only_certificate_error": max_cert_err,
        "max_l_only_h_diff": max_h_diff,
        "pilot_reconciled": pilot_checked,
        "evalmath_preflight_git_blob": em_blob,
        "receipt_sha256": hashlib.sha256((run_dir / "receipt.json").read_bytes()).hexdigest(),
        "geometry_note": "raw logits, labels, feasibility-as-failure, shams, primary paired contrasts, and recorded certificates independently verified in pure NumPy",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = independent_audit(args.run_dir)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
