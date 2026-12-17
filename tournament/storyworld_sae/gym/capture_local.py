"""Source-locked local bridge for native interventions and genuine BPD factors.

The callback owns loading its checkpoint and installing native hooks. This module
validates the callback's evidence and writes paired receipts. It never fabricates
weights, activations, or model scores. Dependencies are imported only at use time.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

from .capture_ndif import file_sha256, read_public_rows, sha256_bytes


def load_adapter(path, expected_sha256):
    path = Path(path).resolve()
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError("local adapter source hash mismatch")
    spec = importlib.util.spec_from_file_location("swl01_native_adapter_" + actual[:16], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "run_case", None)) or not callable(getattr(module, "describe", None)):
        raise ValueError("adapter must export describe() and run_case()")
    return module


def validate_identity(identity):
    import re
    for key in ("model_id", "hook_convention", "implementation"):
        if not isinstance(identity.get(key), str) or not identity[key]:
            raise ValueError(f"adapter needs {key}")
    for key in ("checkpoint_sha256", "tokenizer_sha256", "model_source_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(identity.get(key, ""))):
            raise ValueError(f"local adapter needs verifiable {key}")
    if identity["hook_convention"] != "layer_input":
        raise ValueError("this gym compares layer-input interventions")
    if "activation_at_invocation" not in identity.get("capabilities", []):
        raise ValueError("adapter must support invocation-scoped activation edits")
    return identity


def validate_edit(edit, *, hidden_size=None):
    import numpy as np
    required = {"edit_id", "case_id", "prompt_sha256", "visit", "physical_layer", "pass", "hook", "kind", "delta"}
    if required - set(edit):
        raise ValueError(f"edit misses {sorted(required-set(edit))}")
    if edit["kind"] != "activation_at_invocation":
        raise ValueError("paired runner accepts activation_at_invocation; persistent weights require a separate full-model protocol")
    for key in ("visit", "physical_layer", "pass"):
        if type(edit[key]) is not int or edit[key] < 0:
            raise ValueError(f"invalid {key}")
    if edit["hook"] != "layer_input":
        raise ValueError("unsupported hook")
    delta = np.asarray(edit["delta"], dtype=np.float32)
    if delta.ndim != 1 or not delta.size or not np.isfinite(delta).all():
        raise ValueError("delta must be a finite hidden-width vector")
    if hidden_size is not None and delta.size != hidden_size:
        raise ValueError("delta width differs from model hidden size")
    return delta


def validate_result(result, *, intervention, expected_delta=None):
    import numpy as np
    probabilities = np.asarray(result.get("probabilities"), dtype=np.float64)
    if probabilities.ndim != 1 or probabilities.size < 2 or not np.isfinite(probabilities).all() or np.any(probabilities < 0) or abs(probabilities.sum() - 1) > 1e-5:
        raise ValueError("callback must return finite normalized full-vocabulary probabilities")
    if result.get("probability_scope") != "full_vocabulary":
        raise ValueError("full-head parity requires full_vocabulary scope")
    if type(result.get("read_position")) is not int or result["read_position"] < 0:
        raise ValueError("callback must report prompt read position")
    if not result.get("native_dtype"):
        raise ValueError("callback must report native activation dtype")
    events = result.get("hook_events", [])
    if intervention is not None:
        matching = [e for e in events if e.get("physical_layer") == intervention["physical_layer"] and e.get("pass") == intervention["pass"] and e.get("hook") == intervention["hook"] and e.get("edited") is True]
        if len(matching) != 1 or sum(e.get("edited") is True for e in events) != 1:
            raise ValueError("one invocation edit must deliver exactly one hook write")
        before = np.asarray(result.get("activation_before"), dtype=np.float64)
        after = np.asarray(result.get("activation_after"), dtype=np.float64)
        if before.ndim != 1 or before.shape != after.shape or before.shape != np.asarray(expected_delta).shape or not np.isfinite(before).all() or not np.isfinite(after).all():
            raise ValueError("callback must return finite before/after activation vectors")
        return probabilities, before, after
    if any(e.get("edited") is True for e in events):
        raise ValueError("clean run reported an edit")
    return probabilities, None, None


def run_paired(adapter, public_row, edit, *, sham_atol=1e-6, dose_tolerance=0.01):
    """Call native clean/sham/edit runs and audit the delivered residual delta."""
    import numpy as np
    identity = validate_identity(adapter.describe())
    delta = validate_edit(edit, hidden_size=identity.get("hidden_size"))
    if edit["case_id"] != public_row["case_id"] or edit["prompt_sha256"] != sha256_bytes(public_row["model_input"].encode()):
        raise ValueError("edit is bound to another case or prompt")
    # Only model_input reaches the adapter. IDs, stage and oracle remain local.
    clean = adapter.run_case(public_row["model_input"], intervention=None)
    sham_edit = dict(edit, delta=np.zeros_like(delta).tolist())
    sham = adapter.run_case(public_row["model_input"], intervention=sham_edit)
    edited = adapter.run_case(public_row["model_input"], intervention=edit)
    cp, _, _ = validate_result(clean, intervention=None)
    sp, sb, sa = validate_result(sham, intervention=sham_edit, expected_delta=delta)
    ep, eb, ea = validate_result(edited, intervention=edit, expected_delta=delta)
    if cp.shape != sp.shape or cp.shape != ep.shape:
        raise ValueError("full-head widths disagree")
    if len({r["read_position"] for r in (clean, sham, edited)}) != 1:
        raise ValueError("paired read positions differ")
    delivered = ea - eb
    requested_l2, delivered_l2 = float(np.linalg.norm(delta)), float(np.linalg.norm(delivered))
    parity_error = float(np.max(np.abs(cp - sp)))
    sham_write = float(np.linalg.norm(sa - sb))
    baseline_drift = float(np.max(np.abs(sb - eb)))
    dose_error = abs(delivered_l2 - requested_l2)
    dose_pass = dose_error <= dose_tolerance * max(requested_l2, 1e-12)
    parity_pass = parity_error <= sham_atol and sham_write <= sham_atol and baseline_drift <= sham_atol
    receipt = {"schema": "swl01/native-edit-receipt/v1", "execution": "native_local_callback",
               "edit_id": edit["edit_id"], "case_id": edit["case_id"], "root_id": public_row["root_id"],
               "split": public_row["split"], "prompt_sha256": edit["prompt_sha256"],
               "visit": edit["visit"], "physical_layer": edit["physical_layer"], "pass": edit["pass"],
               "hook": edit["hook"], "intervention_kind": edit["kind"], "identity": identity,
               "read_position": edited["read_position"], "native_dtype": edited["native_dtype"],
               "requested_l2": requested_l2, "delivered_l2": delivered_l2,
               "delivered_rms": float(np.sqrt(np.mean(delivered**2))), "dose_pass": dose_pass,
               "sham_full_head_max_abs": parity_error, "sham_write_l2": sham_write,
               "baseline_activation_max_abs": baseline_drift, "sham_parity_pass": parity_pass,
               "full_head_width": int(cp.size), "final_probability_l1": float(np.abs(cp-ep).sum()),
               "final_probability_max_abs": float(np.max(np.abs(cp-ep))),
               "eligible": bool(dose_pass and parity_pass), "hook_events": edited["hook_events"]}
    return receipt, {"clean_probabilities": cp, "sham_probabilities": sp, "edited_probabilities": ep,
                     "activation_before": eb, "activation_after": ea, "delivered_delta": delivered}


def validate_bpd_factors(weight, left, right, residual, provenance, *, atol=1e-6, rtol=1e-5):
    """Audit genuine source-provided W = left @ right + residual factors."""
    import numpy as np
    import re
    for field in ("factor_source_sha256", "checkpoint_sha256", "weight_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(provenance.get(field, ""))):
            raise ValueError(f"BPD factors need {field}")
    if provenance.get("method") not in {"bpd_v1", "bpd_v2", "bpd_v2b", "bpd_v2c"}:
        raise ValueError("declare the actual BPD implementation family")
    weight, left, right, residual = [np.ascontiguousarray(x) for x in (weight, left, right, residual)]
    if weight.ndim != 2 or left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0] or left.shape[0] != weight.shape[0] or right.shape[1] != weight.shape[1] or residual.shape != weight.shape:
        raise ValueError("BPD physical factor dimensions disagree")
    if any(not np.isfinite(x).all() for x in (weight, left, right, residual)):
        raise ValueError("BPD factors must be finite")
    if hashlib.sha256(weight.tobytes(order="C")).hexdigest() != provenance["weight_sha256"]:
        raise ValueError("physical weight bytes differ from provenance")
    reconstructed = left.astype(np.float64) @ right.astype(np.float64) + residual.astype(np.float64)
    if not np.allclose(reconstructed, weight, atol=atol, rtol=rtol):
        raise ValueError("BPD reconstruction fails")
    return {"reconstruction_max_abs": float(np.max(np.abs(reconstructed - weight))),
            "weight_dtype": str(weight.dtype), "weight_shape": list(weight.shape), **provenance}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--questions", required=True)
    parser.add_argument("--edits", required=True, help="JSONL with per-case finite residual delta")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    rows = {r["case_id"]: r for r in read_public_rows(args.questions)}
    edits = [json.loads(line) for line in Path(args.edits).read_text().splitlines() if line.strip()]
    if len({e.get("edit_id") for e in edits}) != len(edits) or not edits:
        raise ValueError("edit IDs must be unique and plan nonempty")
    for edit in edits:
        validate_edit(edit)
        row = rows[edit["case_id"]]
        if edit["prompt_sha256"] != sha256_bytes(row["model_input"].encode()):
            raise ValueError("edit prompt digest mismatch")
    if file_sha256(args.adapter) != args.adapter_sha256:
        raise ValueError("adapter source hash mismatch")
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        plan = {"schema": "swl01/local-edit-plan/v1", "status": "validated_inputs_only", "native_execution": False,
                "edits": len(edits), "adapter_sha256": args.adapter_sha256}
        (output / "edit-plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        print(json.dumps(plan))
        return
    import numpy as np
    adapter = load_adapter(args.adapter, args.adapter_sha256)
    receipt_path = output / "edit-receipts.jsonl"
    if receipt_path.exists():
        raise ValueError("output already contains edit receipts; choose a new run directory")
    with receipt_path.open("x") as stream:
        for index, edit in enumerate(edits):
            receipt, arrays = run_paired(adapter, rows[edit["case_id"]], edit)
            array_path = output / f"edit-{index:06d}.npz"
            np.savez_compressed(array_path, **arrays)
            receipt.update(adapter_source_sha256=args.adapter_sha256, arrays_file=array_path.name,
                           arrays_sha256=file_sha256(array_path))
            stream.write(json.dumps(receipt) + "\n")
            stream.flush()
            print(f"Measured edit {index+1}/{len(edits)}; eligible={receipt['eligible']}", flush=True)


if __name__ == "__main__":
    main()
