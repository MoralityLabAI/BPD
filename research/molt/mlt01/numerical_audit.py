"""Diagnose the preserved MLT-01 FP32 full-prefix/cache parity gate failure.

This exposed-result engineering audit evaluates only the saved clean donor and
recipient continuations. It performs no training, graft selection, or tolerance
amendment. The original failed structural gate remains failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch

from .adapter import continue_fixed, make_model, prefill_fixed
from .experiment import configure_cpu, load_roster, map_cache
from .tasks import CONTINUATIONS, evaluation_arrays


HERE = Path(__file__).resolve().parent
FROZEN_TOLERANCE = 2e-5


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(json.dumps([list(value.shape), str(value.dtype)]).encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def compare(a, b):
    difference = np.abs(a.astype(np.float64) - b.astype(np.float64))
    index = np.unravel_index(int(difference.argmax()), difference.shape)
    return {
        "shape": list(difference.shape),
        "max_abs_logit_error": float(difference.max()),
        "rms_logit_error": float(np.sqrt(np.square(difference).mean())),
        "mean_abs_logit_error": float(difference.mean()),
        "logits_above_frozen_tolerance": int((difference > FROZEN_TOLERANCE).sum()),
        "argmax_disagreements": int((a.argmax(-1) != b.argmax(-1)).sum()),
        "max_error_index_pair_word_vocab": list(map(int, index)),
        "max_error_word": CONTINUATIONS[index[1]],
        "values_at_max_error": [float(a[index]), float(b[index])],
        "per_word_max_abs_logit_error": difference.max(axis=(0, 2)).tolist(),
        "a_sha256": array_sha(a), "b_sha256": array_sha(b),
    }


@torch.no_grad()
def clean_execution(model, prefix, suffix, read_positions, continuations,
                    expanded_prefill=False):
    """Compute chunked and full outputs, observing raw readout before .float()."""
    n, c = len(prefix), continuations
    captures = []
    hook = model.lm_head.register_forward_hook(
        lambda _module, _args, output: captures.append(output.detach().clone()))
    try:
        input_prefix = prefix.repeat_interleave(c, 0) if expanded_prefill else prefix
        _, state = prefill_fixed(model, input_prefix)
        captures.clear()
        if not expanded_prefill:
            state = map_cache(state, lambda x: x.repeat_interleave(c, 0))
        cached, _ = continue_fixed(model, suffix, state)
        if len(captures) != 1:
            raise AssertionError("Unexpected number of cached readout calls")
        raw_cached = captures.pop()
        full_input = torch.cat((prefix.repeat_interleave(c, 0), suffix), dim=1)
        full = model.forward_fixed_loop(full_input).logits
        if len(captures) != 1:
            raise AssertionError("Unexpected number of full-prefix readout calls")
        raw_full = captures.pop()
    finally:
        hook.remove()
    indices = torch.arange(n * c)
    return {
        "cached": cached[indices, read_positions].cpu().numpy().reshape(n, c, -1),
        "full": full[indices, prefix.shape[1] + read_positions].cpu().numpy().reshape(n, c, -1),
        "raw_cached": raw_cached[indices, read_positions].cpu().numpy().reshape(n, c, -1),
        "raw_full": raw_full[indices, prefix.shape[1] + read_positions].cpu().numpy().reshape(n, c, -1),
    }


def audit(folder: Path):
    started = time.perf_counter()
    metadata = json.loads((folder / "metadata.json").read_text())
    original = json.loads((folder / "result.json").read_text())
    original_result_hash = sha(folder / "result.json")
    original_files = json.loads((folder / "files.json").read_text())
    verified_files = {}
    for name, expected in original_files.items():
        actual = sha(folder / name)
        if actual != expected:
            raise ValueError(f"Original artifact hash changed: {name}")
        verified_files[name] = actual
    for name, expected in metadata["source_sha256"].items():
        if sha(HERE / name) != expected:
            raise ValueError(f"Registered source changed: {name}")
    if sha(HERE / "TASK_ROSTER.json") != metadata["task_roster_sha256"]:
        raise ValueError("Frozen task roster changed")
    roster = load_roster()
    arr = evaluation_arrays(roster)
    n, c = len(arr["recipient"]), len(CONTINUATIONS)
    suffix = torch.from_numpy(np.tile(arr["suffixes"], (n, 1))).long()
    reads = torch.from_numpy(np.tile(arr["read_positions"], n)).long()
    prefixes = {role: torch.from_numpy(arr[role]).long() for role in ("recipient", "donor")}
    result = {
        "schema": "MLT01/numerical-parity-audit/v1",
        "scope": "post-result numerical audit of one preserved failed structural gate",
        "arm": metadata["arm"], "seed": metadata["seed"],
        "pairs": n, "continuations": c, "clean_cases_per_role": n * c,
        "loops": metadata["loops"], "new_training_runs": 0,
        "original_gate": {
            "frozen_fp32_max_abs_tolerance": FROZEN_TOLERANCE,
            "structural_checks_passed": original["structural_checks_passed"],
            "structural_errors": original["structural_errors"],
            "parity": original["parity"],
            "retained_failed": not original["structural_checks_passed"],
            "tolerance_amended": False,
        },
        "original_files_sha256": verified_files,
        "original_source_sha256": metadata["source_sha256"],
        "task_roster_sha256": metadata["task_roster_sha256"],
        "audit_source_sha256": sha(Path(__file__)),
        "upstream_commit": metadata["upstream_commit"],
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "device": "cpu",
                        "torch_threads": torch.get_num_threads(),
                        "torch_interop_threads": torch.get_num_interop_threads()},
        "dtype_notes": {
            "original": "FP32 weights, operations and returned logits",
            "promoted": "Identical FP32 weight values promoted to FP64 for every model parameter",
            "returned_logits": "Upstream unconditionally casts public logits to FP32 in both cases",
            "raw_readout": "A read-only lm_head forward hook captures FP64 before the public cast",
            "expanded_prefill": "Repeat each prefix20times before prefill; then evaluate the same clean continuations",
        },
        "comparisons": {},
    }
    executions = {}
    with np.load(folder / "checkpoint.npz", allow_pickle=False) as saved:
        weights = {key: torch.from_numpy(saved[key].copy()) for key in saved.files}
    for dtype_name, dtype in (("fp32", torch.float32), ("fp64", torch.float64)):
        model = make_model(metadata["arm"], metadata["seed"], hidden=metadata["hidden"],
                           layers=metadata["layers"], loops=metadata["loops"])
        model.load_state_dict(weights)
        model.to(dtype=dtype).eval()
        if any(not torch.equal(value.float(), weights[name]) for name, value in model.state_dict().items()):
            raise AssertionError("Promotion changed a checkpoint weight value")
        result["comparisons"][dtype_name] = {}
        for role, prefix in prefixes.items():
            output = clean_execution(model, prefix, suffix, reads, c)
            executions[(dtype_name, role)] = output
            result["comparisons"][dtype_name][role] = {
                "returned_full_vs_cached": compare(output["full"], output["cached"]),
                "raw_full_vs_cached": compare(output["raw_full"], output["raw_cached"]),
                "raw_dtype": str(output["raw_cached"].dtype),
            }
            if dtype_name == "fp32":
                expanded = clean_execution(model, prefix, suffix, reads, c, expanded_prefill=True)
                result["comparisons"][dtype_name][role]["expanded_prefill_full_vs_cached"] = compare(
                    expanded["full"], expanded["cached"])
                result["comparisons"][dtype_name][role]["ordinary_vs_expanded_cached"] = compare(
                    output["cached"], expanded["cached"])
    with np.load(folder / "outputs.npz", allow_pickle=False) as saved:
        names = list(saved["conditions"])
        for role in prefixes:
            stored = saved["logits"][names.index(f"clean_{role}")]
            result["comparisons"]["fp32"][role]["saved_clean_vs_replayed"] = compare(
                stored, executions[("fp32", role)]["cached"])
    result["fp32_vs_fp64"] = {
        role: {
            "cached_returned": compare(executions[("fp32", role)]["cached"],
                                       executions[("fp64", role)]["cached"]),
            "full_returned": compare(executions[("fp32", role)]["full"],
                                     executions[("fp64", role)]["full"]),
        } for role in prefixes
    }
    replay_exact = all(result["comparisons"]["fp32"][role]["saved_clean_vs_replayed"]["max_abs_logit_error"] == 0
                       for role in prefixes)
    parity_matches = all(result["comparisons"]["fp32"][role]["returned_full_vs_cached"]["max_abs_logit_error"]
                         == original["parity"][role + "_max_abs_logit_error"] for role in prefixes)
    high_precision_max = max(result["comparisons"]["fp64"][role]["raw_full_vs_cached"]["max_abs_logit_error"]
                             for role in prefixes)
    high_precision_diagnosis = high_precision_max < 1e-10
    untouched = sha(folder / "result.json") == original_result_hash
    result["audit_checks"] = {
        "original_clean_logits_bitwise_reproduced": replay_exact,
        "original_parity_error_reproduced_exactly": parity_matches,
        "original_result_file_unchanged": untouched,
        "same_checkpoint_weights_after_promotion": True,
        "fp64_raw_max_abs_error": high_precision_max,
        "fp64_raw_error_below_diagnostic_1e_minus10": high_precision_diagnosis,
    }
    result["diagnosis"] = (
        "Clean full-prefix/cache differences collapse under FP64 arithmetic on the same checkpoint. "
        "This supports FP32 accumulation as the cause of the observed tolerance failure on these cases. "
        "The registered FP32 gate remains failed; this audit does not certify other inputs or schedules."
        if high_precision_diagnosis else
        "The clean full-prefix/cache discrepancy persists above the diagnostic FP64 threshold. "
        "Investigate cache semantics before interpreting partial grafts. The original FP32 gate remains failed."
    )
    result["audit_completed"] = replay_exact and parity_matches and untouched and not original["structural_checks_passed"]
    result["seconds"] = time.perf_counter() - started
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=HERE / "results/pilot/molt_kv_seed11")
    parser.add_argument("--output", type=Path, default=HERE / "results/numerical_audit.json")
    args = parser.parse_args()
    configure_cpu()
    receipt = audit(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"audit_checks": receipt["audit_checks"], "diagnosis": receipt["diagnosis"],
                      "audit_completed": receipt["audit_completed"], "output": str(args.output)}))
    if not receipt["audit_completed"]:
        raise SystemExit("Numerical audit did not reproduce the original artifact exactly")
