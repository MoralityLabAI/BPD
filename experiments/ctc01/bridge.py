"""Callback bridge from a tied block to CTC-01 traces and BPD receipts."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .implicit import WorkLedger, matrix_free_norm_probe, solve_adjoint


RESOURCE_FIELDS = (
    "training_examples", "external_labels", "forward_calls", "backward_calls",
    "optimizer_updates", "intervention_candidates", "dose_search_rollouts",
    "hyperparameter_trials", "wall_seconds", "peak_memory_bytes",
    "model_parameters", "adapter_parameters",
)
EVIDENCE_FIELDS = (
    "manifest_sha256", "controls_sha256", "full_head_parity_sha256",
    "physical_dose_audit_sha256", "prediction_commitment_sha256",
)


def canonical_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def file_hash(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest(value, field: str) -> None:
    if not isinstance(value, str) or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError(f"{field} requires a lowercase SHA-256 digest")


def validate_provenance(provenance: dict) -> None:
    required = ("model_id", "checkpoint_sha256", "block_source_sha256",
                "readout_verifier_sha256", "evidence_class", "stochastic_policy")
    missing = [name for name in required if not provenance.get(name)]
    if missing:
        raise ValueError(f"missing callback provenance: {', '.join(missing)}")
    for name in ("checkpoint_sha256", "block_source_sha256", "readout_verifier_sha256"):
        _digest(provenance[name], name)
    if provenance["evidence_class"] not in {"synthetic_callback", "native_development_trace"}:
        raise ValueError("evidence_class must be synthetic_callback or native_development_trace")
    if provenance["stochastic_policy"] not in {"deterministic", "frozen_masks"}:
        raise ValueError("the callback requires deterministic execution or frozen masks")
    if provenance["evidence_class"] == "native_development_trace":
        # Native identity is backed by readable local checkpoint and source bytes.
        for path_key, hash_key in (
            ("checkpoint_path", "checkpoint_sha256"),
            ("block_source_path", "block_source_sha256"),
            ("readout_verifier_path", "readout_verifier_sha256"),
        ):
            if not provenance.get(path_key):
                raise ValueError(f"native provenance requires {path_key}")
            if file_hash(provenance[path_key]) != provenance[hash_key]:
                raise ValueError(f"native provenance digest mismatch: {path_key}")


def _probabilities(value) -> np.ndarray:
    vector = np.asarray(value, dtype=float)
    if vector.ndim != 1 or not len(vector) or not np.all(np.isfinite(vector)):
        raise ValueError("readout probabilities must be a finite nonempty vector")
    if np.min(vector) < 0 or np.max(vector) > 1 or abs(float(vector.sum()) - 1) > 1e-9:
        raise ValueError("readout probabilities must be normalized and lie in [0,1]")
    return vector


@dataclass
class LoopAdapter:
    """The caller supplies its actual block, derivatives, and task verifier."""
    block: Callable[[np.ndarray, np.ndarray], np.ndarray]
    readout: Callable[[np.ndarray, np.ndarray], dict]
    provenance: dict
    jvp: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None
    vjp: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray] | None = None

    def trace(self, x: np.ndarray, initial: np.ndarray, *, root_id: str,
              case_id: str, max_steps: int = 128, tolerance: float = 1e-10,
              z: float = 0.0, loss_state_gradient: Callable | None = None,
              norm_probe_steps: int = 0, early_stop: bool = True) -> dict:
        validate_provenance(self.provenance)
        if max_steps < 1 or tolerance <= 0 or not 0 <= z < 1:
            raise ValueError("invalid trace budget, tolerance, or restart probability")
        if not root_id or not case_id:
            raise ValueError("root_id and case_id are required")
        if loss_state_gradient is not None and self.vjp is None:
            raise ValueError("an adjoint request requires the actual block VJP")
        if norm_probe_steps and (self.jvp is None or self.vjp is None):
            raise ValueError("a singular-value probe requires both JVP and VJP")
        h0 = np.asarray(initial, dtype=np.float64).copy()
        x = np.asarray(x, dtype=np.float64)
        h = h0.copy()
        ledger = {"forward_calls": 0, "jvp_calls": 0, "vjp_calls": 0, "readout_calls": 0}
        history = []
        start = time.perf_counter()

        def checked_block(state):
            ledger["forward_calls"] += 1
            value = np.asarray(self.block(state, x), dtype=np.float64)
            if value.shape != h0.shape or not np.all(np.isfinite(value)):
                raise ValueError("block returned an invalid state")
            return value

        for step in range(max_steps):
            raw = checked_block(h)
            nxt = z * h0 + (1.0 - z) * raw
            delta = float(np.linalg.norm((nxt - h).ravel()))
            row = {"step": step + 1, "displacement_l2": delta,
                   "state_radius_l2": float(np.linalg.norm(nxt.ravel())),
                   "state_sha256": hashlib.sha256(nxt.astype("<f8").tobytes()).hexdigest()}
            if nxt.size <= 64:
                row["state"] = nxt.tolist()
            history.append(row)
            h = nxt
            if early_stop and delta <= tolerance:
                break
        raw_final = checked_block(h)
        recurrence_residual = float(np.linalg.norm((raw_final - h).ravel()))
        restart_residual = float(np.linalg.norm((z * h0 + (1.0 - z) * raw_final - h).ravel()))
        ledger["readout_calls"] += 1
        readout = self.readout(h.copy(), x.copy())
        if not isinstance(readout, dict) or type(readout.get("task_correct")) is not bool:
            raise ValueError("task verifier must return a Boolean task_correct")
        probabilities = _probabilities(readout.get("probabilities"))
        if not readout.get("verifier_id"):
            raise ValueError("task readout requires verifier_id")

        def apply_vjp(vector):
            ledger["vjp_calls"] += 1
            value = np.asarray(self.vjp(h, x, vector.reshape(h.shape)), dtype=float)
            if value.shape != h.shape or not np.all(np.isfinite(value)):
                raise ValueError("VJP returned an invalid state-shaped cotangent")
            return value

        def apply_jvp(vector):
            ledger["jvp_calls"] += 1
            value = np.asarray(self.jvp(h, x, vector.reshape(h.shape)), dtype=float)
            if value.shape != h.shape or not np.all(np.isfinite(value)):
                raise ValueError("JVP returned an invalid state-shaped tangent")
            return value

        adjoint = None
        if loss_state_gradient is not None:
            gradient = np.asarray(loss_state_gradient(h, x), dtype=float)
            if gradient.shape != h.shape or not np.all(np.isfinite(gradient)):
                raise ValueError("loss gradient must be finite and state-shaped")
            work = WorkLedger()
            vector, solve_info = solve_adjoint(apply_vjp, gradient, z=z, ledger=work)
            adjoint = {"vector": vector.tolist(), "solver": solve_info,
                       "ledger": work.to_dict(),
                       "parameter_gradient_status": "caller must apply parameter VJP and restart-initializer derivative"}
        norm_probe = None
        if norm_probe_steps:
            norm_probe = matrix_free_norm_probe(
                lambda vector: apply_jvp(vector).ravel(),
                lambda vector: apply_vjp(vector).ravel(), h.size, iterations=norm_probe_steps)
        return {"schema": "CTC-01/LoopScope-bridge/v1", "root_id": root_id,
                "case_id": case_id, "provenance": dict(self.provenance),
                "input_sha256": hashlib.sha256(x.astype("<f8").tobytes()).hexdigest(),
                "initial_state_sha256": hashlib.sha256(h0.astype("<f8").tobytes()).hexdigest(),
                "initial_state": h0.tolist(),
                "state_shape": list(h.shape), "state_dtype": str(h.dtype),
                "z": z, "max_steps": max_steps, "tolerance": tolerance,
                "early_stop": early_stop,
                "trace": history, "final_state": h.tolist(),
                "recurrence_residual_l2": recurrence_residual,
                "restart_residual_l2": restart_residual,
                "converged": restart_residual <= tolerance,
                "task_correct": readout["task_correct"],
                "low_residual_wrong_answer": restart_residual <= tolerance and not readout["task_correct"],
                "readout": {**readout, "probabilities": probabilities.tolist()},
                "adjoint": adjoint, "norm_probe": norm_probe, "ledger": ledger,
                "wall_seconds": time.perf_counter() - start,
                "state_storage_bytes_estimate": h.nbytes * (4 + len(history)),
                "counter_unit": "one supplied callback execution; shape and batch remain explicit"}


def commit_predictions(rows: list[dict]) -> dict:
    """Freeze explicit predictions before evaluating clean/edited targets."""
    normalized = []
    seen = set()
    for row in rows:
        key = (row["root_id"], row["case_id"])
        if key in seen:
            raise ValueError("duplicate prediction case")
        seen.add(key)
        effect = np.asarray(row["predicted_effect"], dtype=float)
        if effect.ndim != 1 or not len(effect) or not np.all(np.isfinite(effect)) or np.max(np.abs(effect)) > 1:
            raise ValueError("predictions must be finite vectors in [-1,1]")
        normalized.append({"root_id": key[0], "case_id": key[1], "predicted_effect": effect.tolist()})
    return {"rows": normalized, "sha256": canonical_hash(normalized)}


def effect_row(clean: dict, edited: dict, commitment: dict) -> dict:
    """Convert a complete readout pair to the tournament's bounded effect."""
    if commitment["sha256"] != canonical_hash(commitment["rows"]):
        raise ValueError("prediction commitment has changed")
    if clean["root_id"] != edited["root_id"]:
        raise ValueError("clean and edited traces must share a model root")
    if clean["provenance"]["checkpoint_sha256"] != edited["provenance"]["checkpoint_sha256"]:
        raise ValueError("a boundary-state patch requires the same checkpoint")
    for name in ("input_sha256", "z", "max_steps", "early_stop", "state_shape"):
        if clean[name] != edited[name]:
            raise ValueError(f"boundary-state patch changed {name}")
    for name in ("block_source_sha256", "readout_verifier_sha256"):
        if clean["provenance"][name] != edited["provenance"][name]:
            raise ValueError(f"boundary-state patch changed {name}")
    predictions = [row for row in commitment["rows"]
                   if row["root_id"] == clean["root_id"] and row["case_id"] == clean["case_id"]]
    if len(predictions) != 1:
        raise ValueError("case lacks one committed prediction")
    target = _probabilities(edited["readout"]["probabilities"]) - _probabilities(clean["readout"]["probabilities"])
    predicted = np.asarray(predictions[0]["predicted_effect"], dtype=float)
    if target.shape != predicted.shape:
        raise ValueError("readout and prediction dimensions differ")
    return {"root_id": clean["root_id"], "case_id": clean["case_id"],
            "status": "ok", "target_effect": target.tolist(),
            "predicted_effect": predicted.tolist(),
            "loss": float(np.mean((target - predicted) ** 2)),
            "ctc_diagnostics": {"initial_patch_l2": float(np.linalg.norm(
                np.asarray(edited["initial_state"]) - np.asarray(clean["initial_state"]))),
                "clean_task_correct": clean["task_correct"],
                "edited_task_correct": edited["task_correct"]}}


def export_tournament_receipt(*, plan: dict, family: str, implementation: str,
                              rows: list[dict], commitment: dict, resources: dict,
                              source_commit: str, source_hashes: dict,
                              traces: list[dict], exposure_case_ids: list[str],
                              exposure_root_ids: list[str], native_evidence: dict | None = None,
                              model_checkpoints: dict | None = None) -> dict:
    """Assemble a schema-compatible receipt; tournament admission stays external.

    This accepts the caller's complete registered plan and audited resource
    vector. It never assigns a new scientific evidence class to a trace.
    """
    if family not in {"v1", "v2", "v2b", "v2c"} or family not in plan["entrants"]:
        raise ValueError("family is absent from the tournament plan")
    if family == "v2c" and plan["lane"] != "training":
        raise ValueError("v2c requires the training lane")
    if commitment["sha256"] != canonical_hash(commitment["rows"]):
        raise ValueError("prediction commitment digest mismatch")
    committed = {(r["root_id"], r["case_id"]): r["predicted_effect"] for r in commitment["rows"]}
    for row in rows:
        key = (row["root_id"], row["case_id"])
        if key not in committed or (row["status"] == "ok" and row["predicted_effect"] != committed[key]):
            raise ValueError("receipt row differs from its committed prediction")
    if set(resources) != set(RESOURCE_FIELDS):
        raise ValueError("resources must contain the complete tournament resource vector")
    actual_forward = sum(trace["ledger"]["forward_calls"] for trace in traces)
    actual_backward = sum(trace["ledger"]["jvp_calls"] + trace["ledger"]["vjp_calls"] for trace in traces)
    if resources["forward_calls"] < actual_forward or resources["backward_calls"] < actual_backward:
        raise ValueError("resource vector omits callback executions")
    for trace in traces:
        validate_provenance(trace["provenance"])
    kind = plan["evidence_class"]
    if kind not in {"source_fixture", "native_development"}:
        raise ValueError("unsupported tournament evidence class")
    if kind == "native_development":
        if not traces or any(t["provenance"]["evidence_class"] != "native_development_trace" for t in traces):
            raise ValueError("native tournament export requires native trace provenance")
        if not isinstance(native_evidence, dict) or set(native_evidence) != set(EVIDENCE_FIELDS):
            raise ValueError("native export requires complete independently audited evidence hashes")
        for key, digest in native_evidence.items():
            _digest(digest, key)
        if native_evidence["prediction_commitment_sha256"] != commitment["sha256"]:
            raise ValueError("native evidence references a different prediction commitment")
        if not model_checkpoints:
            raise ValueError("native export requires the checkpoint digest for every model root")
    receipt = {"schema_version": 1, "tournament_id": plan["tournament_id"],
               "family": family, "implementation": implementation, "lane": plan["lane"],
               "evidence_class": kind, "identity": plan["identity"],
               "plan_sha256": canonical_hash(plan), "source_commit": source_commit,
               "source_hashes": source_hashes, "resources": resources,
               "exposure_case_ids": exposure_case_ids, "exposure_root_ids": exposure_root_ids,
               "rows": rows, "ctc_bridge": {"schema": "CTC-01/tournament-export/v1",
                   "prediction_commitment_sha256": commitment["sha256"],
                   "traces_sha256": canonical_hash(traces),
                   "admission_status": "requires tournament harness validation",
                   "family_semantics": {
                       "v1": "shared-parameter decomposition or adjoint credits",
                       "v2": "finite observable quotient of transitions",
                       "v2b": "fitted prediction of finite edit responses",
                       "v2c": "mechanisms or transition constraints learned during training"}[family]}}
    if plan["lane"] == "training":
        receipt["training_allocation"] = plan["training_allocation"]
    if kind == "native_development":
        receipt["evidence"] = native_evidence
        receipt["model_checkpoints"] = model_checkpoints
    return receipt


def demo() -> dict:
    source_digest = file_hash(__file__)
    target = np.array([0.2, -0.3])
    W = np.eye(2) * 0.25
    forcing = np.arctanh(target) - W @ target
    model_hash = hashlib.sha256(np.concatenate([W.ravel(), forcing]).astype("<f8").tobytes()).hexdigest()
    provenance = {"model_id": "ctc01-analytic-tanh-fixture", "checkpoint_sha256": model_hash,
                  "block_source_sha256": source_digest, "readout_verifier_sha256": source_digest,
                  "evidence_class": "synthetic_callback", "stochastic_policy": "deterministic"}

    def block(h, x):
        return np.tanh(W @ h + forcing + x)

    def readout(h, _):
        p = float((h[0] + 1) / 2)
        return {"probabilities": [p, 1-p], "task_correct": bool(np.max(np.abs(h - target)) < 1e-8),
                "verifier_id": "analytic-tanh-fixed-state"}

    adapter = LoopAdapter(block, readout, provenance,
                          jvp=lambda h, x, v: (1-block(h, x)**2) * (W @ v),
                          vjp=lambda h, x, v: W.T @ ((1-block(h, x)**2) * v))
    # This explicit zero-effect prediction is frozen before either trace.
    commitment = commit_predictions([{"root_id": "bridge-tanh-root", "case_id": "bridge-tanh-case",
                                      "predicted_effect": [0.0, 0.0]}])
    clean = adapter.trace(np.zeros(2), np.zeros(2), root_id="bridge-tanh-root", case_id="bridge-tanh-case",
                          loss_state_gradient=lambda h, x: h - target, norm_probe_steps=12,
                          max_steps=32, early_stop=False)
    edited = adapter.trace(np.zeros(2), np.array([0.1, 0.0]), root_id="bridge-tanh-root",
                           case_id="bridge-tanh-case-edited", max_steps=32, early_stop=False)
    wrong = LoopAdapter(lambda h, x: np.zeros_like(h),
                         lambda h, x: {"probabilities": [1.0, 0.0], "task_correct": bool(h[0] == 1),
                                       "verifier_id": "required-state-one"},
                         {**provenance, "model_id": "wrong-fixed-point",
                          "checkpoint_sha256": canonical_hash({"operator": "zero", "dimension": 1})}).trace(
                             np.zeros(1), np.zeros(1), root_id="bridge-wrong-root", case_id="bridge-wrong-case")
    cycle = LoopAdapter(lambda h, x: 1.0 - h,
                         lambda h, x: {"probabilities": [float(h[0]), 1-float(h[0])],
                                       "task_correct": bool(abs(h[0]-.5) < 1e-8),
                                       "verifier_id": "consistent-state-one-half"},
                         {**provenance, "model_id": "period-two-state",
                          "checkpoint_sha256": canonical_hash({"operator": "one-minus-state", "dimension": 1})}).trace(
                             np.zeros(1), np.zeros(1), root_id="bridge-cycle-root", case_id="bridge-cycle-case", max_steps=8)
    traces = [clean, edited]
    resources = dict.fromkeys(RESOURCE_FIELDS, 0)
    resources.update({"forward_calls": sum(t["ledger"]["forward_calls"] for t in traces),
                      "backward_calls": sum(t["ledger"]["vjp_calls"] + t["ledger"]["jvp_calls"] for t in traces),
                      "intervention_candidates": 1,
                      "wall_seconds": sum(t["wall_seconds"] for t in traces),
                      "peak_memory_bytes": max(t["state_storage_bytes_estimate"] for t in traces),
                      "model_parameters": W.size + forcing.size})
    identity = {"checkpoint_manifest_sha256": canonical_hash({"bridge-tanh-root": model_hash}),
                "dataset_manifest_sha256": canonical_hash(["bridge-tanh-case"]),
                "action_set_sha256": canonical_hash({"initial_patch": [0.1, 0.0]}),
                "dose_spec_sha256": canonical_hash({"norm": "l2", "dose": 0.1}),
                "training_data_manifest_sha256": canonical_hash([]),
                "metric_id": "bounded_probability_effect_mse", "target_reference": "fixed_teacher_probability_effect",
                "intervention_family": "boundary_state_patch", "prediction_horizons": [32],
                "independent_unit": "independently_trained_model_root",
                "generalization_scope": "within_checkpoint_new_cases"}
    plan = {"schema_version": 1, "tournament_id": "BPD-T01-CTC-BRIDGE-FIXTURE", "phase": "development",
            "status": "fixture_only", "lane": "frozen_model", "evidence_class": "source_fixture",
            "entrants": ["v1", "v2"], "identity": identity, "failure_loss": 4.0,
            "budgets": resources, "cases": [{"root_id": "bridge-tanh-root", "case_id": "bridge-tanh-case"}]}
    root = Path(__file__).resolve().parents[2]
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    export = export_tournament_receipt(plan=plan, family="v1", implementation="ctc01.callback_bridge.zero_effect_fixture",
                                       rows=[effect_row(clean, edited, commitment)], commitment=commitment,
                                       resources=resources, source_commit=source_commit,
                                       source_hashes={"experiments/ctc01/bridge.py": source_digest,
                                                      "experiments/ctc01/implicit.py": file_hash(Path(__file__).with_name("implicit.py"))},
                                       traces=traces, exposure_case_ids=[], exposure_root_ids=[])
    return {"schema": "CTC-01/bridge-demo/v1", "evidence_class": "synthetic_callback",
            "traces": [clean, edited, wrong, cycle], "prediction_commitment": commitment,
            "tournament_plan_fixture": plan, "tournament_receipt_fixture": export,
            "fixture_limits": "one analytically constructed root exercises the schema; family labels supply slots only; no trained-mechanism comparison",
            "memory_measurement": "fixture state-storage estimate; native export requires caller's complete measured resource ledger"}


if __name__ == "__main__":
    output = Path("experiments/ctc01/results/bridge_demo.json")
    if output.exists():
        raise FileExistsError("preserve existing demo receipt")
    output.parent.mkdir(parents=True, exist_ok=True)
    result = demo()
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "cases": [
        {"id": r["case_id"], "converged": r["converged"], "correct": r["task_correct"],
         "residual": r["recurrence_residual_l2"], "ledger": r["ledger"]} for r in result["traces"]]}, indent=2))
