"""Verify checkpoint replay while preserving the registered failed gate."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parity_gate(parity):
    """Reconstruct the frozen full-head cache gate independently of replay drift."""
    return (parity["saved_cache_hashes_unchanged"] is True
            and parity["donor_argmax_disagreements"] == 0
            and parity["recipient_argmax_disagreements"] == 0
            and parity["donor_max_abs_logit_error"] <= 2e-5
            and parity["recipient_max_abs_logit_error"] <= 2e-5
            and parity["identity_max_abs_logit_error"] == 0
            and parity["full_donor_max_abs_logit_error"] == 0)


def audit(results):
    registration = json.loads((HERE / "REGISTRATION.json").read_text())
    rows = []
    for arm in registration["architectures"]:
        for seed in registration["training"]["seeds"]:
            folder = results / f"{arm}_seed{seed}"
            original = json.loads((folder / "result.json").read_text())
            replay = json.loads((folder / "replay_receipt.json").read_text())
            fields = ("source_and_artifact_hashes_verified", "other_arrays_exact", "condition_metrics_exact")
            reproduced = (all(replay[k] is True for k in fields)
                          and replay["argmax_disagreements"] == 0
                          and replay["max_abs_logit_error"] <= 1e-6)
            expected_gate = bool(original["structural_checks_passed"])
            original_parity = parity_gate(original["parity"])
            replayed_parity = parity_gate(replay["parity"])
            parity_outcome_preserved = original_parity == replayed_parity
            row = {"arm": arm, "seed": seed, "output_reproduced": reproduced,
                   "max_abs_logit_error": replay["max_abs_logit_error"],
                   "original_structural_gate_passed": expected_gate,
                   "original_parity_gate_passed": original_parity,
                   "replayed_parity_gate_passed": replayed_parity,
                   "original_parity_gate_outcome_preserved": parity_outcome_preserved,
                   "passed": reproduced and parity_outcome_preserved
                             and replay["passed"] == expected_gate}
            rows.append(row)
    receipt = {"schema": "MLT01/checkpoint-replay-audit/v2", "models": rows,
               "outputs_reproduced": sum(r["output_reproduced"] for r in rows),
               "original_structural_failures": sum(not r["original_structural_gate_passed"] for r in rows),
               "passed": all(r["passed"] for r in rows),
               "scope": "engineering reproduction of the recorded outputs and gate outcomes; original scientific failures remain failed"}
    (results / "REPLAY_AUDIT.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    raise SystemExit(audit(parser.parse_args().results))
