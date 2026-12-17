"""Verify the native intervention ledger and summarize dose-matched effects."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

from forward import VISITS, write_json


def softmax(x):
    z = x.astype(np.float64)
    z -= z.max()
    ez = np.exp(z)
    return ez / ez.sum()


def run(workspace):
    base = workspace / "outputs/swl01/local/causal-native"
    path = base / "ledger.jsonl"
    launch = json.loads((base / "launch-plan.json").read_bytes())
    all_rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    grouped = defaultdict(dict)
    for row in all_rows:
        assert row["arm"] not in grouped[row["id"]]
        grouped[row["id"]][row["arm"]] = row
    pairs, failures = [], []
    for root in launch["ids"]:
        data = grouped[root]
        if "clean" not in data:
            failures.append({"id": root, "reason": "no completed clean forward"})
            continue
        loaded = {}
        for arm, row in data.items():
            source = base / row["npz"]
            assert hashlib.sha256(source.read_bytes()).hexdigest() == row["npz_sha256"]
            with np.load(source, allow_pickle=False) as arrays:
                assert arrays["id"].item() == root and arrays["arm"].item() == arm
                assert arrays["visits"].tolist() == list(VISITS)
                assert arrays["activations"].shape == (8,2304)
                assert arrays["native_final_logits"].shape == (200058,)
                assert all(np.isfinite(arrays[key]).all() for key in
                           ("activations", "native_final_logits", "native_final_logprobs", "state_delta_l2"))
                loaded[arm] = (arrays["activations"], arrays["native_final_logits"], arrays["native_final_logprobs"])
        clean_h, clean, clean_lp = loaded["clean"]
        probs = softmax(clean)
        token = int(clean.argmax())
        if "identity" in loaded:
            sham_h, sham, _ = loaded["identity"]
            sham_exact = clean.tobytes() == sham.tobytes() and clean_h.tobytes() == sham_h.tobytes()
        else:
            sham_exact = False
            failures.append({"id": root, "reason": "no completed identity forward"})
        planned = launch["arms_execution_order"]
        target, random = planned[2:4]
        control_dose = data[random]["delivered"]["delivered_l2"] if random in data else None
        target_dose = data[target]["delivered"]["delivered_l2"] if target in data else None
        panel = {"id": root, "clean_token": token, "native_identical_zero_write": sham_exact,
                 "complete": set(data) == set(planned), "arms": {}}
        for arm in planned:
            if arm not in loaded:
                failures.append({"id": root, "arm": arm, "reason": "forward not completed before stopping"})
                continue
            row = data[arm]
            h, logits, lp = loaded[arm]
            norms = np.linalg.norm(h-clean_h, axis=-1)
            assert np.allclose(norms, row["state_delta_l2"], rtol=1e-6, atol=1e-6)
            assert np.isclose(float(lp[token] - clean_lp[token]), row["clean_top_token_logprob_delta"])
            delivered = row["delivered"]
            dose_error = None
            if delivered and delivered["requested_l2"] > 0:
                dose_error = abs(delivered["requested_l2"] - delivered["delivered_l2"]) / delivered["requested_l2"]
            pred = softmax(logits)
            panel["arms"][arm] = {"greedy_token": int(logits.argmax()), "top1_flip": int(logits.argmax()) != token,
                                  "clean_token_logprob_delta": row["clean_top_token_logprob_delta"],
                                  "final_probability_tv": float(np.abs(probs-pred).sum()/2),
                                  "early_to_late_state_l2": norms.tolist(),
                                  "delivered": delivered, "relative_dose_error": dose_error,
                                  "within_registered_dose_tolerance": dose_error <= 0.10 if dose_error is not None else None,
                                  "eligible_native_edit": sham_exact and dose_error <= 0.10 if dose_error is not None else None}
        if target_dose and control_dose:
            panel["sae_vs_isotropic_delivered_relative_mismatch"] = abs(target_dose-control_dose)/target_dose
            sa = panel["arms"][target]
            ra = panel["arms"][random]
            panel["sae_minus_isotropic_clean_token_logprob_delta"] = sa["clean_token_logprob_delta"] - ra["clean_token_logprob_delta"]
            panel["sae_minus_isotropic_final_probability_tv"] = sa["final_probability_tv"] - ra["final_probability_tv"]
            panel["sae_minus_isotropic_residual_delta_at_visit36"] = sa["early_to_late_state_l2"][4] - ra["early_to_late_state_l2"][4]
        pairs.append(panel)
    summary = {"source_plan_sha256": launch["input_plan_sha256"],
               "ledger_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "visits": list(VISITS), "complete_panels": sum(p["complete"] for p in pairs),
               "received_arms": len(all_rows), "paired": pairs, "failures": failures,
               "elapsed_seconds_through_last_saved_arm": max((row["seconds_from_launch"] for row in all_rows), default=0.0),
               "stop_start_utc": launch["stop_start_utc"],
               "scope": "two fixed E1 evaluation recipients; cross-backend direction transfer; observed first native token only"}
    write_json(base / "effects.json", summary)
    print(summary["complete_panels"], "complete paired panels", summary["received_arms"], "arms", flush=True)


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[2])
