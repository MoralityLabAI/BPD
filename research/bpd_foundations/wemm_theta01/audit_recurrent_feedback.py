"""Recompute archived feedback outcomes from raw logits and physical writes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def softmax(logits):
    x = logits.astype(np.float64)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def audit(folder):
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    n_updates = 0
    seen = set()
    final = {}
    paired = []
    max_dose_error = 0.0
    max_dose_roundoff = 0.0
    for root in report["roots"]:
        path = folder / f"root_{root['root']}.npz"
        with path.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == root["raw_sha256"], "Raw hash mismatch")
        with np.load(path, allow_pickle=False) as raw:
            ids = set(raw["source_id"])
            require(len(ids) == root["development_cases"] and not (seen & ids), "Development IDs overlap")
            seen.update(ids)
            target = raw["target"]
            initial = raw["target_initial"]
            baseline = softmax(raw["frozen_logits"][:, 17:24]).argmax(-1) == target.argmax(-1)[:, None]
            require(np.array_equal(raw["wemm_logits"][0], raw["wemm_stale_logits"][0]),
                    "Fresh and stale gradients must be identical in the first round")
            root_scores = {}
            for name, steps in root["arms"].items():
                logits = raw[f"{name}_logits"]
                if name == "frozen":
                    logits = logits[None]
                else:
                    deltas = raw[f"{name}_step_delta"]
                    actual = np.linalg.norm(deltas.reshape(3, -1), axis=1)
                    # The worker differences FP32 matrices before computing its FP64 norms.
                    logged_actual = np.linalg.norm(deltas.astype(np.float32).astype(np.float64).reshape(3, -1), axis=1)
                    logged_net = np.linalg.norm(
                        deltas.cumsum(0).astype(np.float32).astype(np.float64).reshape(3, -1), axis=1,
                    )
                    np.testing.assert_allclose(logged_actual, [step["delivered_frobenius"] for step in steps],
                                               atol=1e-12, rtol=0)
                    np.testing.assert_allclose(logged_net, [step["net_frobenius"] for step in steps],
                                               atol=1e-12, rtol=0)
                    max_dose_roundoff = max(max_dose_roundoff, float(np.max(abs(actual - logged_actual))))
                    max_dose_error = max(max_dose_error, float(np.max(abs(
                        actual / [step["requested_frobenius"] for step in steps] - 1
                    ))))
                    n_updates += len(actual)
                stage = softmax(logits[..., 17:24, :])
                probability = raw[f"{name}_prob"].reshape(stage.shape)
                np.testing.assert_allclose(stage, probability, atol=1e-14, rtol=0)
                losses = np.square(stage - target[:, None, :]).sum(-1).mean(1)
                initial_loss = np.square(softmax(logits[..., 11, :]) - initial).sum(-1).mean(1)
                np.testing.assert_allclose(losses, [s["stage_brier"] for s in steps], atol=1e-12, rtol=0)
                np.testing.assert_allclose(initial_loss, [s["initial_brier"] for s in steps], atol=1e-12, rtol=0)
                correct = stage.argmax(-1) == target.argmax(-1)[:, None]
                np.testing.assert_array_equal((correct & ~baseline).sum(1), [s["recoveries_by_stage"] for s in steps])
                np.testing.assert_array_equal((~correct & baseline).sum(1), [s["corruptions_by_stage"] for s in steps])
                np.testing.assert_array_equal(correct.sum(1), [s["correct_by_stage"] for s in steps])
                radius = raw[f"{name}_hidden_radius"].reshape(len(steps), -1)
                np.testing.assert_allclose(radius.mean(-1), [s["final_hidden_radius_mean"] for s in steps],
                                           atol=1e-12, rtol=0)
                if name != "frozen":
                    shifts = np.linalg.norm((raw[f"{name}_hidden"] - raw["frozen_hidden"]).astype(np.float64), axis=-1)
                    np.testing.assert_allclose(shifts.mean(-1), [s["final_hidden_displacement_mean"] for s in steps],
                                               atol=1e-12, rtol=0)
                    np.testing.assert_allclose(shifts.max(-1), [s["final_hidden_displacement_max"] for s in steps],
                                               atol=1e-12, rtol=0)
                root_scores[name] = float(losses[-1, -1])
                final.setdefault(name, []).append(root_scores[name])
            paired.append(root_scores["qwen"] - root_scores["wemm"])
    require(n_updates == 84 and len(seen) == 2048, "Audit did not cover every registered update and case")
    require(max_dose_error < 0.00002, "Dose tolerance breached")
    for name, scores in final.items():
        np.testing.assert_allclose(np.mean(scores), report["stage6_equal_root_mean_brier"][name], atol=1e-12, rtol=0)
    return {"passed": True, "updates_checked": n_updates, "development_cases": len(seen),
            "max_relative_dose_error": max_dose_error, "root_qwen_minus_wemm": paired,
            "max_absolute_dose_difference_from_fp32_subtraction": max_dose_roundoff,
            "first_round_fresh_stale_logits_bitwise": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit(args.directory)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
