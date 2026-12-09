"""Verify checkpoint replay while preserving the registered failed gate."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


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
            original_failure_preserved = replay["passed"] == expected_gate
            row = {"arm": arm, "seed": seed, "output_reproduced": reproduced,
                   "max_abs_logit_error": replay["max_abs_logit_error"],
                   "original_structural_gate_passed": expected_gate,
                   "original_gate_outcome_preserved": original_failure_preserved,
                   "passed": reproduced and original_failure_preserved}
            rows.append(row)
    receipt = {"schema": "MLT01/checkpoint-replay-audit/v1", "models": rows,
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
