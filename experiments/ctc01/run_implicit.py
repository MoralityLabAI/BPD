"""Run the registered CTC-01 synthetic implicit-gradient development study."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import scipy

from .implicit import (TanhModel, WorkLedger, equilibrium_diagnostics,
                       finite_difference_gradient, initial_state,
                       scale_operator_norm, solve_adjoint, solve_fixed_point,
                       tanh_loss_gradient, transition, unrolled_loss_gradient)


CONFIG = {
    "experiment": "CTC-01-G", "schema_version": 1,
    "evidence_class": "synthetic_development_diagnostic",
    "independent_unit": "teacher_student_initialization_root",
    "root_seeds": list(range(62000, 62008)),
    "input_dimension": 4, "hidden_dimension": 6,
    "train_examples_per_root": 64, "evaluation_examples_per_root": 96,
    "ood_examples_per_root": 96, "batch_size": 16, "training_updates": 48,
    "update_norm": 0.05, "maximum_W_operator_norm": 0.85,
    "unroll_steps": 8, "restart_z": 0.1,
    "forward_tolerance": 1e-11, "forward_max_iterations": 512,
    "gmres_relative_tolerance": 1e-10, "gmres_max_iterations": 128,
    "gmres_restart": 24,
    "methods": ["unroll", "implicit", "restart_implicit",
                "regularized_surrogate", "matched_random_direction"],
    "planned_comparisons": 4, "scientific_minimum": 0.01,
    "primary_outcome": "heldout original-equilibrium half mean squared error",
    "primary_contrast": "regularized_surrogate versus implicit",
    "selection_exposure": "fixed recipe; synthetic development inputs held out from training",
    "confirmation_population": None,
    "budget_policy": "equal examples, updates and requested parameter displacement; actual computation reported",
}


def json_hash(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _model(seed: int, hidden: int, inputs: int, radius: float,
           input_scale: float) -> TanhModel:
    rng = np.random.default_rng(seed)
    return TanhModel(scale_operator_norm(rng.normal(size=(hidden, hidden)), radius),
                     rng.normal(scale=input_scale / np.sqrt(inputs), size=(hidden, inputs)),
                     rng.normal(scale=0.08, size=hidden),
                     rng.normal(scale=0.2 / np.sqrt(inputs), size=(hidden, inputs)))


def _state(model: TanhModel, x: np.ndarray, z: float,
           ledger: WorkLedger) -> tuple[np.ndarray, dict]:
    return solve_fixed_point(lambda h: transition(model, x, h, ledger),
                             initial_state(model, x), z=z)


def _loss_only(model: TanhModel, x: np.ndarray, y: np.ndarray, z: float) -> float:
    h, info = _state(model, x, z, WorkLedger())
    if not info["converged"]:
        raise ArithmeticError("finite-difference objective failed to converge")
    return float(0.5 * np.mean((h - y) ** 2))


def gradient_checks() -> dict:
    """Independent central differences and explicit BPTT validate the kernels."""
    rng = np.random.default_rng(61001)
    model = _model(61002, 3, 2, 0.72, 0.4)
    x, y = rng.normal(size=(4, 2)), rng.normal(scale=0.4, size=(4, 3))
    nonlinear = []
    for method, z in [("implicit", 0.0), ("restart_implicit", 0.1)]:
        ledger = WorkLedger()
        _, grad, info = tanh_loss_gradient(model, x, y, method=method, z=z, ledger=ledger)
        numerical = finite_difference_gradient(lambda m: _loss_only(m, x, y, z), model)
        _, bptt, _ = unrolled_loss_gradient(model, x, y, steps=256, z=z)
        denominator = max(float(np.linalg.norm(numerical)), 1e-14)
        row = {"method": method, "z": z,
               "finite_difference_relative_error": float(np.linalg.norm(grad.flatten() - numerical) / denominator),
               "finite_difference_max_absolute_error": float(np.max(np.abs(grad.flatten() - numerical))),
               "long_unroll_relative_error": float(np.linalg.norm(grad.flatten() - bptt.flatten()) / denominator),
               "parameter_dependent_initial_gradient_norm": float(np.linalg.norm(grad.H)),
               "forward_residual": info["restart_residual_linf"],
               "adjoint_relative_residual": info["adjoint"]["relative_residual"],
               "ledger": ledger.to_dict()}
        if z:
            naive = grad.copy()
            naive.W /= 1 - z
            naive.B /= 1 - z
            naive.b /= 1 - z
            naive.H *= 0
            row["missing_restart_factors_relative_error"] = float(
                np.linalg.norm(naive.flatten() - numerical) / denominator)
        row["passed"] = row["finite_difference_relative_error"] < 1e-6 and row["long_unroll_relative_error"] < 1e-6
        nonlinear.append(row)

    _, true_gradient, _ = tanh_loss_gradient(model, x, y, "implicit")
    _, surrogate, _ = tanh_loss_gradient(model, x, y, "regularized_surrogate", z=0.1)
    surrogate_error = float(np.linalg.norm(surrogate.flatten() - true_gradient.flatten()) /
                            np.linalg.norm(true_gradient.flatten()))

    orthogonal, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    cases = {
        "normal": orthogonal @ np.diag([0.8, 0.4, -0.65]) @ orthogonal.T,
        "nonnormal": np.array([[0.65, 1.6, 0.0], [0.0, 0.65, 1.6], [0.0, 0.0, 0.65]]),
        "marginal": np.diag([0.9999, 0.2, -0.95]),
    }
    linear = []
    for name, J in cases.items():
        b = np.array([0.13, -0.2, 0.1])
        h0 = np.array([-0.1, 0.04, 0.2])
        target = np.array([0.1, 0.2, -0.1])
        for z in [0.0, 0.1]:
            alpha = 1.0 - z
            matrix = np.eye(3) - alpha * J
            h = np.linalg.solve(matrix, z * h0 + alpha * b)
            g = (h - target) / 3
            ledger = WorkLedger()

            def vjp(v):
                ledger.vector_jacobian_products += 1
                ledger.multiply_add_estimate += 9
                return J.T @ v

            v, info = solve_adjoint(vjp, g, z=z, ledger=ledger)
            exact = alpha * np.linalg.solve(matrix.T, g)
            numerical = np.empty(3)
            for i in range(3):
                delta = np.eye(3)[i] * 1e-6
                plus = np.linalg.solve(matrix, z * h0 + alpha * (b + delta))
                minus = np.linalg.solve(matrix, z * h0 + alpha * (b - delta))
                numerical[i] = (np.mean((plus - target) ** 2) -
                                np.mean((minus - target) ** 2)) / 4e-6
            denominator = max(float(np.linalg.norm(exact)), 1e-14)
            error = float(np.linalg.norm(alpha * v - numerical) / denominator)
            # A fixed 512-step BPTT control exposes the cost of marginal modes.
            state = h0.copy()
            tangent = np.zeros((3, 3))
            for _ in range(512):
                state = z * h0 + alpha * (J @ state + b)
                tangent = alpha * (J @ tangent + np.eye(3))
            truncated = tangent.T @ ((state - target) / 3)
            linear.append({"case": name, "z": z,
                           "finite_difference_relative_error": error,
                           "dense_reference_relative_error": float(np.linalg.norm(alpha * v - exact) / denominator),
                           "unroll_512_relative_error": float(np.linalg.norm(truncated - exact) / denominator),
                           "unroll_512_forward_calls": 512,
                           "adjoint": info, "ledger": ledger.to_dict(),
                           "diagnostics": equilibrium_diagnostics(J, z=0.1),
                           "passed": bool(info["converged"] and error < 1e-6)})
    return {"schema_version": 1, "evidence_class": "numerical_derivative_validation",
            "nonlinear": nonlinear, "linear": linear,
            "regularized_surrogate_relative_bias": surrogate_error,
            "all_exact_derivative_checks_passed": all(r["passed"] for r in nonlinear + linear),
            "diagnostic_reference_cost": "dense factorizations and 512-step controls are audit work, excluded from training totals"}


def _evaluation(model: TanhModel, x: np.ndarray, y: np.ndarray,
                method: str, config: dict) -> dict:
    ledger = WorkLedger()
    original, original_info = _state(model, x, 0.0, ledger)
    if method == "unroll":
        native = initial_state(model, x)
        for _ in range(config["unroll_steps"]):
            native = transition(model, x, native, ledger)
        native_info = {"iterations": config["unroll_steps"], "converged": None}
    elif method == "restart_implicit":
        native, native_info = _state(model, x, config["restart_z"], ledger)
    else:
        native, native_info = original, original_info
    return {"original_equilibrium_loss": float(0.5 * np.mean((original - y) ** 2)),
            "native_loss": float(0.5 * np.mean((native - y) ** 2)),
            "rmse": float(np.sqrt(np.mean((original - y) ** 2))),
            "maximum_error": float(np.max(np.abs(original - y))),
            "original_forward": original_info, "native_forward": native_info,
            "ledger": ledger.to_dict()}


def train_root(seed: int, config: dict) -> list[dict]:
    hidden, inputs = config["hidden_dimension"], config["input_dimension"]
    teacher = _model(seed + 100000, hidden, inputs, 0.75, 0.85)
    initial = _model(seed + 200000, hidden, inputs, 0.65, 0.25)
    train_rng = np.random.default_rng(seed + 300000)
    train_x = train_rng.normal(size=(config["train_examples_per_root"], inputs))
    eval_x = np.random.default_rng(seed + 400000).normal(size=(config["evaluation_examples_per_root"], inputs))
    ood_x = np.random.default_rng(seed + 500000).normal(scale=2.0, size=(config["ood_examples_per_root"], inputs))
    teacher_ledger = WorkLedger()
    train_y, _ = _state(teacher, train_x, 0.0, teacher_ledger)
    eval_y, _ = _state(teacher, eval_x, 0.0, teacher_ledger)
    ood_y, _ = _state(teacher, ood_x, 0.0, teacher_ledger)
    batch_rng = np.random.default_rng(seed + 600000)
    batches = [batch_rng.choice(len(train_x), config["batch_size"], replace=False)
               for _ in range(config["training_updates"])]
    initial_eval = _evaluation(initial, eval_x, eval_y, "implicit", config)
    initial_ood = _evaluation(initial, ood_x, ood_y, "implicit", config)
    rows = []
    for method in config["methods"]:
        model = initial.copy()
        ledger = WorkLedger()
        random_rng = np.random.default_rng(seed + 700000)
        trace = []
        start = time.perf_counter()
        try:
            for update, indices in enumerate(batches):
                computational_method = "implicit" if method == "matched_random_direction" else method
                loss, grad, info = tanh_loss_gradient(
                    model, train_x[indices], train_y[indices], method=computational_method,
                    z=config["restart_z"], unroll_steps=config["unroll_steps"], ledger=ledger,
                    tolerance=config["forward_tolerance"])
                direction = grad.flatten()
                gradient_norm = float(np.linalg.norm(direction))
                if method == "matched_random_direction":
                    random_vector = random_rng.normal(size=direction.size)
                    direction = random_vector * gradient_norm / np.linalg.norm(random_vector)
                before = model.flatten()
                requested = config["update_norm"] if gradient_norm > 1e-14 else 0.0
                step = requested * direction / max(gradient_norm, 1e-14)
                model = model.with_flat(before - step)
                spectral_norm = float(np.linalg.norm(model.W, ord=2))
                ledger.spectral_norm_evaluations += 1
                ledger.dense_factorizations += 1
                if spectral_norm > config["maximum_W_operator_norm"]:
                    model.W *= config["maximum_W_operator_norm"] / spectral_norm
                ledger.parameter_updates += 1
                actual = float(np.linalg.norm(model.flatten() - before))
                trace.append({"update": update, "loss": loss, "gradient_norm": gradient_norm,
                              "requested_displacement": requested, "actual_displacement": actual,
                              "forward_iterations": info["forward_iterations"],
                              "stationary_residual": info["stationary_residual_linf"],
                              "restart_residual": info["restart_residual_linf"]})
            training_seconds = time.perf_counter() - start
            final_eval = _evaluation(model, eval_x, eval_y, method, config)
            final_ood = _evaluation(model, ood_x, ood_y, method, config)
            audit_h, _ = _state(model, eval_x[:1], 0.0, WorkLedger())
            J = np.diag(1.0 - audit_h[0] ** 2) @ model.W
            diagnostics = equilibrium_diagnostics(J, config["restart_z"])
            rows.append({"root_id": f"implicit-root-{seed}", "seed": seed, "method": method,
                         "status": "completed", "training_seconds": training_seconds,
                         "initial_evaluation": initial_eval, "initial_ood": initial_ood,
                         "evaluation": final_eval, "ood": final_ood,
                         "training_ledger": ledger.to_dict(), "trace": trace,
                         "model_sha256": hashlib.sha256(model.flatten().astype("<f8").tobytes()).hexdigest(),
                         "diagnostics": diagnostics,
                         "peak_estimated_solver_workspace_bytes": 8 * (
                             max(ledger.peak_tape_values, ledger.peak_krylov_values) +
                             8 * config["batch_size"] * hidden),
                         "teacher_generation_ledger_shared_per_root": teacher_ledger.to_dict(),
                         "input_sha256": {"train": hashlib.sha256(train_x.astype("<f8").tobytes()).hexdigest(),
                                          "evaluation": hashlib.sha256(eval_x.astype("<f8").tobytes()).hexdigest(),
                                          "ood": hashlib.sha256(ood_x.astype("<f8").tobytes()).hexdigest()}})
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as error:
            rows.append({"root_id": f"implicit-root-{seed}", "seed": seed, "method": method,
                         "status": "failed", "error": str(error), "trace": trace,
                         "training_ledger": ledger.to_dict(),
                         "training_seconds": time.perf_counter() - start})
    return rows


def summarize(rows: list[dict], config: dict) -> dict:
    summaries = {}
    for method in config["methods"]:
        selected = [row for row in rows if row["method"] == method]
        complete = [row for row in selected if row["status"] == "completed"]
        summary = {"attempted_roots": len(selected), "completed_roots": len(complete),
                   "failed_roots": len(selected) - len(complete)}
        if complete:
            for name, getter in {
                "mean_original_equilibrium_loss": lambda r: r["evaluation"]["original_equilibrium_loss"],
                "mean_native_loss": lambda r: r["evaluation"]["native_loss"],
                "mean_ood_original_equilibrium_loss": lambda r: r["ood"]["original_equilibrium_loss"],
                "mean_initial_loss": lambda r: r["initial_evaluation"]["original_equilibrium_loss"],
                "mean_training_seconds": lambda r: r["training_seconds"],
                "mean_forward_calls": lambda r: r["training_ledger"]["forward_operator_evaluations"],
                "mean_vjp_calls": lambda r: r["training_ledger"]["vector_jacobian_products"],
                "mean_multiply_add_estimate": lambda r: r["training_ledger"]["multiply_add_estimate"],
                "mean_solver_workspace_bytes": lambda r: r["peak_estimated_solver_workspace_bytes"],
            }.items():
                summary[name] = float(np.mean([getter(r) for r in complete]))
        summaries[method] = summary
    paired = []
    for seed in config["root_seeds"]:
        by_method = {r["method"]: r for r in rows if r["seed"] == seed and r["status"] == "completed"}
        if "implicit" in by_method and "regularized_surrogate" in by_method:
            paired.append({"root_id": f"implicit-root-{seed}",
                           "implicit_minus_surrogate_loss": by_method["implicit"]["evaluation"]["original_equilibrium_loss"] -
                           by_method["regularized_surrogate"]["evaluation"]["original_equilibrium_loss"]})
    return {"methods": summaries, "primary_paired_effects": paired,
            "mean_primary_effect": float(np.mean([r["implicit_minus_surrogate_loss"] for r in paired])) if paired else None,
            "inference": "descriptive synthetic development only; eight model roots, repeated examples within each root",
            "equivalence_claim": False, "neural_transformer_claim": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/ctc01/results/implicit.json"))
    args = parser.parse_args()
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    registration_path = output.with_name(output.stem + "_registration.json")
    checks_path = output.with_name(output.stem + "_gradchecks.json")
    if any(p.exists() for p in (output, registration_path, checks_path)):
        raise FileExistsError("use a fresh output name to preserve prior runs")
    source_dir = Path(__file__).parent
    source_hashes = {name: hashlib.sha256((source_dir / name).read_bytes()).hexdigest()
                     for name in ("implicit.py", "run_implicit.py", "test_implicit.py")}
    registration = {"config": CONFIG, "config_sha256": json_hash(CONFIG),
                    "source_sha256": source_hashes,
                    "preflight": "results/preflight.json; REDESIGN_OR_PILOT_ONLY; no confirmation release",
                    "native_transfer_scope": "generic VJP kernel available; native checkpoint validation pending"}
    registration_path.write_text(json.dumps(registration, indent=2, sort_keys=True) + "\n")
    checks = gradient_checks()
    checks_path.write_text(json.dumps(checks, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not checks["all_exact_derivative_checks_passed"]:
        raise ArithmeticError("derivative checks failed; preserving receipt")
    start = time.perf_counter()
    rows = []
    for seed in CONFIG["root_seeds"]:
        rows.extend(train_root(seed, CONFIG))
    receipt = {"schema": "CTC-01/implicit/v1", "config": CONFIG,
               "config_sha256": registration["config_sha256"], "source_sha256": source_hashes,
               "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
               "runtime_seconds": time.perf_counter() - start, "rows": rows,
               "summary": summarize(rows, CONFIG),
               "cost_notes": [
                   "Operator counts are batched calls; sample-equivalent counts are also recorded.",
                   "Multiply-add estimates include recurrent and parameter products; nonlinear scalar functions, GMRES orthogonalization, and SVDs are reported separately or captured in wall time.",
                   "All arms receive 48 updates and identical batches. Their compute use differs and is reported.",
                   "The random control computes an exact gradient then replaces its direction at the same norm, charging the full gradient cost.",
                   "Workspace bytes are algorithmic estimates for tape or Krylov arrays, excluding model, dataset, Python, and BLAS allocations.",
                   "Teacher generation is common per root; inference and diagnostic costs are recorded separately from training."]}
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({"output": str(output), "rows": len(rows),
                      "runtime_seconds": receipt["runtime_seconds"], "summary": receipt["summary"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
