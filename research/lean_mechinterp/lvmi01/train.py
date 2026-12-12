"""Train matched LVMI01 development roots and preserve exact exported models.

The CEGIS arm requires an external Lean-certificate callback. Its counterexamples
are rechecked against the exact evaluator before they may change training weights.
No theorem-search API or GPU call is made by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import sys
import time
from typing import Callable

from model import (ARCHITECTURES, ARMS, BITS, audit_torch_parity, build_torch_model,
                   canonical_bytes, encode, evaluate_exact, sha256, write_json)


def _source_hashes() -> dict:
    here = Path(__file__).resolve().parent
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest()
            for name in ("model.py", "train.py")}


def _save_stage(model, path: Path, step: int) -> tuple[Path, Path, dict]:
    exported = model.export()
    evaluation = evaluate_exact(exported)
    parity = audit_torch_parity(model)
    if not parity["exact_logit_equality"]:
        write_json(path / "parity_failure.json", parity)
        raise RuntimeError("float64 training forward diverged from exported integer model")
    model_path = path / "model.json"
    evaluation_path = path / "evaluation.json"
    write_json(model_path, exported)
    write_json(evaluation_path, evaluation)
    write_json(path / "execution_parity.json", parity)
    write_json(path / "continuous_parameters.json", {
        "schema": "LVMI01/continuous-training-parameters/v1", "step": step,
        "note": "Optimizer parameters before quantization; the deployable artifact is model.json.",
        "parameters": model.continuous_state(),
    })
    return model_path, evaluation_path, evaluation


def validate_feedback(feedback: dict, model_path: Path, evaluation: dict) -> dict:
    """Bind counterexample feedback to current model, semantics and proof files.

    The factory callback performs the Lean invocation. This validation catches
    stale receipts and changed artifacts before their cases affect optimization.
    Replaying Lean remains available through the independent artifact verifier.
    """
    from certify import audit_axioms, exact_tables, render_certificate

    if feedback.get("verified") is not True:
        raise ValueError("Lean feedback was not verified")
    certificate_path_value = feedback.get("certificate_path")
    if not isinstance(certificate_path_value, str) or not certificate_path_value:
        raise ValueError("feedback requires certificate_path")
    certificate_path = Path(certificate_path_value).resolve()
    if not certificate_path.is_file():
        raise ValueError("feedback certificate_path does not exist")
    digest = hashlib.sha256(certificate_path.read_bytes()).hexdigest()
    if feedback.get("certificate_sha256") != digest:
        raise ValueError("feedback certificate digest mismatch")
    receipt = json.loads(certificate_path.read_text())
    if receipt.get("schema") != "LVMI01/certificate/v1":
        raise ValueError("unsupported feedback certificate schema")
    if receipt.get("kernel_checked") is not True or receipt.get("lean_returncode") != 0:
        raise ValueError("feedback requires successful kernel checking")
    model_digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if receipt.get("model_sha256") != model_digest:
        raise ValueError("feedback certificate belongs to a different model")
    semantics_path = Path(__file__).resolve().parent / "formal" / "Factory.lean"
    semantics_digest = hashlib.sha256(semantics_path.read_bytes()).hexdigest()
    if receipt.get("semantics_sha256") != semantics_digest:
        raise ValueError("feedback certificate uses different semantics")
    version_match = re.search(r"\bversion\s+(\d+\.\d+\.\d+)\b", str(receipt.get("lean_version", "")))
    if (receipt.get("required_lean_version") != "4.19.0" or
            receipt.get("version_returncode") != 0 or not version_match or
            version_match.group(1) != "4.19.0"):
        raise ValueError("feedback requires the pinned Lean 4.19.0 toolchain")
    executable_digest = receipt.get("executable_sha256")
    if not isinstance(executable_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", executable_digest):
        raise ValueError("feedback requires a Lean executable SHA256")
    if receipt.get("provenance_stable") is not True:
        raise ValueError("feedback provenance changed during checking")
    snapshot_path = certificate_path.parent / "model.snapshot.json"
    if not snapshot_path.is_file() or hashlib.sha256(snapshot_path.read_bytes()).hexdigest() != model_digest:
        raise ValueError("feedback model snapshot missing or changed")
    olean_path = certificate_path.parent / "Checked.olean"
    if (receipt.get("olean_exists") is not True or not olean_path.is_file() or
            olean_path.stat().st_size == 0 or
            hashlib.sha256(olean_path.read_bytes()).hexdigest() != receipt.get("olean_sha256")):
        raise ValueError("feedback requires the current checked Lean object; replay the archived source")
    wrong_keys = ("task_wrong_indices", "interchange_wrong_indices")
    for key in wrong_keys:
        if feedback.get(key) != evaluation[key] or receipt.get(key) != evaluation[key]:
            raise ValueError(f"certified {key} differs from exhaustive exact replay")
    expected_status = ("CERTIFIED_COUNTEREXAMPLES" if any(evaluation[key] for key in wrong_keys)
                       else "EXACT_FINITE_DOMAIN")
    if receipt.get("status") != expected_status:
        raise ValueError("feedback certificate status disagrees with its exact wrong sets")
    model_json = json.loads(model_path.read_text())
    tables = exact_tables(model_json)
    expected_source, required = render_certificate(model_json, tables, model_digest)
    source_path = certificate_path.parent / "Certificate.lean"
    if not source_path.is_file():
        raise ValueError("feedback proof source missing")
    source_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()
    if receipt.get("source_sha256") != source_digest:
        raise ValueError("feedback proof source digest mismatch")
    if source_path.read_text() != expected_source:
        raise ValueError("feedback proof source does not encode the current model and semantics")
    if receipt.get("required_theorems") != required:
        raise ValueError("feedback theorem obligations differ from current exporter")
    log_path = certificate_path.parent / "lean.log"
    if not log_path.is_file() or receipt.get("log_sha256") != hashlib.sha256(log_path.read_bytes()).hexdigest():
        raise ValueError("feedback Lean log missing or changed")
    valid_axioms, axioms, errors = audit_axioms(log_path.read_text(), required)
    if not valid_axioms or receipt.get("axioms") != axioms or receipt.get("axiom_audit_errors") != errors:
        raise ValueError("feedback axiom audit failed")
    return receipt


def train_root(
    architecture: str,
    arm: str,
    seed: int,
    output_dir: str | Path,
    *,
    steps: int = 400,
    learning_rate: float = 0.02,
    scale: int = 64,
    aux_weight: float = 0.1,
    iit_weight: float = 1.0,
    feedback_weight: float = 4.0,
    feedback_hook: Callable[[Path, Path, int], dict] | None = None,
) -> dict:
    import torch
    import torch.nn.functional as F

    if architecture not in ARCHITECTURES or arm not in ARMS:
        raise ValueError("unsupported architecture or arm")
    if type(seed) is not int or type(steps) is not int or steps < 2:
        raise ValueError("integer seed and at least two optimizer steps required")
    if arm == "cegis_iit" and feedback_hook is None:
        raise ValueError("cegis_iit requires a Lean-certificate feedback_hook")
    if min(learning_rate, aux_weight, iit_weight, feedback_weight) <= 0:
        raise ValueError("training weights and learning rate must be positive")
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite a nonempty training root: {out}")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model = build_torch_model(architecture, seed, scale)
    initial = model.export()
    init_shared = {"block": initial["blocks"][0], "head_weight": initial["head_weight"],
                   "head_bias": initial["head_bias"], "scale": scale}
    config = {
        "schema": "LVMI01/training-root/v1", "architecture": architecture,
        "arm": arm, "seed": seed, "steps": steps, "learning_rate": learning_rate,
        "optimizer": "AdamW", "weight_decay": 0.0, "scale": scale,
        "aux_weight": aux_weight if arm != "task_only" else 0.0,
        "iit_weight": iit_weight if arm in ("causal_iit", "shuffled_iit", "cegis_iit") else 0.0,
        "feedback_weight": feedback_weight if arm == "cegis_iit" else 1.0,
        "feedback_step": steps // 2 if arm == "cegis_iit" else None,
        "gradient_clip_norm": 5.0, "device": "cpu", "dtype": "float64",
        "torch_threads": 1, "deterministic_algorithms": True,
        "forward_arithmetic": "rounded integer-valued float64; exact exported semantics checked on all72 registered cases",
        "backward_arithmetic": "straight-through surrogate gradients for rounding and floor",
        "finite_training_domain": "all8 Boolean triples and all64 ordered base/donor pairs",
        "readout_selection_exposure": "entire finite domain is exposed to training and checkpoint evaluation",
        "generalization_claim": "none; development engineering pilot",
        "independent_unit": "training seed, paired across architecture and treatment",
        "initialization_shared_sha256": sha256(init_shared),
        "initial_model_sha256": sha256(initial),
        "initial_continuous_parameters_sha256": sha256(model.continuous_state()),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "source_sha256": _source_hashes(),
    }
    write_json(out / "config.json", config)
    write_json(out / "initial_model.json", initial)
    x = torch.tensor([encode(bits, scale) for bits in BITS], dtype=torch.float64)
    targets = torch.tensor([a ^ b for a, b, _ in BITS], dtype=torch.float64)
    aux_targets = torch.tensor([2*a - 1 for a, _, _ in BITS], dtype=torch.float64)
    base_index = torch.arange(8).repeat_interleave(8)
    donor_index = torch.arange(8).repeat(8)
    patch_targets = torch.tensor([donor[0] ^ base[1] for base in BITS for donor in BITS], dtype=torch.float64)
    shuffle_generator = torch.Generator().manual_seed(seed + 900001)
    permutation = torch.randperm(64, generator=shuffle_generator)
    shuffled_targets = patch_targets[permutation]
    write_json(out / "shuffled_correspondence.json", {
        "used_for_training": arm == "shuffled_iit",
        "permutation_seed": seed + 900001,
        "permutation": permutation.tolist(),
        "target_labels": shuffled_targets.to(torch.int64).tolist(),
        "preserves_label_counts": True,
    })
    task_weights = torch.ones(8, dtype=torch.float64)
    patch_weights = torch.ones(64, dtype=torch.float64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    history = []
    feedback_receipt = None
    feedback_elapsed = 0.0
    start = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)
        states = model.first_state(x)
        logits = model.resume(states) / scale
        patched = states[base_index].clone()
        patched[:, -1, 0] = states[donor_index, -1, 0]
        patch_logits = model.resume(patched) / scale
        selected_labels = shuffled_targets if arm == "shuffled_iit" else patch_targets
        per_task = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        per_patch = F.binary_cross_entropy_with_logits(patch_logits, selected_labels, reduction="none")
        task_loss = (per_task * task_weights).sum() / task_weights.sum()
        patch_loss = (per_patch * patch_weights).sum() / patch_weights.sum()
        aux_loss = F.mse_loss(states[:, -1, 0] / scale, aux_targets)
        loss = task_loss + config["aux_weight"] * aux_loss + config["iit_weight"] * patch_loss
        if not torch.isfinite(loss):
            write_json(out / "failure.json", {"step": step, "reason": "nonfinite training loss"})
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == steps:
            history.append({
                "step": step, "loss": float(loss.detach()),
                "task_loss": float(task_loss.detach()), "aux_loss": float(aux_loss.detach()),
                "interchange_loss": float(patch_loss.detach()),
                "gradient_norm_before_clip": float(gradient_norm),
                "task_correct_before_step": int(((logits > 0) == targets.bool()).sum()),
                "interchange_correct_before_step": int(((patch_logits > 0) == patch_targets.bool()).sum()),
            })
        if step == steps // 2:
            stage_path = out / f"stage_{step:04d}"
            model_path, evaluation_path, evaluation = _save_stage(model, stage_path, step)
            if arm == "cegis_iit":
                feedback_start = time.perf_counter()
                feedback = feedback_hook(model_path, evaluation_path, step)
                feedback_elapsed += time.perf_counter() - feedback_start
                try:
                    validate_feedback(feedback, model_path, evaluation)
                except (ValueError, OSError, KeyError, TypeError) as exc:
                    write_json(out / "feedback_rejected.json", feedback)
                    raise RuntimeError(f"Lean feedback rejected: {exc}") from exc
                task_weights[feedback["task_wrong_indices"]] = feedback_weight
                patch_weights[feedback["interchange_wrong_indices"]] = feedback_weight
                feedback_receipt = {
                    "step": step, "certificate": feedback,
                    "input_model_sha256": sha256(model.export()),
                    "task_case_weights": task_weights.tolist(),
                    "interchange_case_weights": patch_weights.tolist(),
                    "exposure": "Lean-certified finite counterexamples adapt training; entire domain already exposed",
                }
                write_json(out / "feedback.json", feedback_receipt)
        if step % 100 == 0:
            print(json.dumps({"architecture": architecture, "arm": arm, "seed": seed,
                              "step": step, "loss": float(loss.detach())}), flush=True)
    train_elapsed = time.perf_counter() - start
    _, _, final_evaluation = _save_stage(model, out / "final", steps)
    write_json(out / "history.json", history)
    summary = {
        "schema": "LVMI01/training-summary/v1", "architecture": architecture,
        "arm": arm, "seed": seed, "steps": steps,
        "task_correct": final_evaluation["task_correct"],
        "interchange_correct": final_evaluation["interchange_correct"],
        "task_total": 8, "interchange_total": 64,
        "causal_label_change_correct": final_evaluation["causal_label_change_correct"],
        "sham_label_change_correct": final_evaluation["sham_label_change_correct"],
        "causal_minus_strongest_sham": final_evaluation["causal_minus_strongest_sham"],
        "model_sha256": final_evaluation["model_sha256"],
        "initialization_shared_sha256": config["initialization_shared_sha256"],
        "parameter_count": config["parameter_count"],
        "elapsed_seconds_including_feedback": train_elapsed,
        "feedback_elapsed_seconds": feedback_elapsed,
        "training_elapsed_seconds_excluding_feedback": train_elapsed - feedback_elapsed,
        "python": sys.version.split()[0], "torch": torch.__version__,
        "platform": platform.platform(), "device": "cpu", "cuda_used": False,
        "optimizer_steps": steps, "clean_forward_examples": 8*steps,
        "interchange_forward_examples": 64*steps,
        "feedback_applied": feedback_receipt is not None,
        "final_certificate_status": "pending separate Lean issuance",
        "source_sha256": _source_hashes(),
    }
    write_json(out / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--arm", choices=[x for x in ARMS if x != "cegis_iit"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument("--scale", type=int, default=64)
    args = parser.parse_args()
    result = train_root(args.architecture, args.arm, args.seed, args.out,
                        steps=args.steps, learning_rate=args.learning_rate, scale=args.scale)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
