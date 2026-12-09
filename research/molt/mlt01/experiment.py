"""Train and replay the registered MLT-01 development pilot on CPU."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np
import torch

if __package__:
    from .adapter import (ARMS, UPSTREAM_COMMIT, cache_components, clone_state,
                          continue_fixed, graft_state, make_model, prefill_fixed, state_digest)
    from .tasks import CONTINUATIONS, dataset, evaluation_arrays, execute, training_arrays
else:
    from adapter import (ARMS, UPSTREAM_COMMIT, cache_components, clone_state,
                         continue_fixed, graft_state, make_model, prefill_fixed, state_digest)
    from tasks import CONTINUATIONS, dataset, evaluation_arrays, execute, training_arrays

HERE = Path(__file__).resolve().parent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def map_cache(value, transform):
    if isinstance(value, torch.Tensor):
        return transform(value)
    if isinstance(value, dict):
        return {k: map_cache(v, transform) for k, v in value.items()}
    if isinstance(value, list):
        return [map_cache(v, transform) for v in value]
    if isinstance(value, tuple):
        return tuple(map_cache(v, transform) for v in value)
    return value


def configure_cpu():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def load_roster():
    saved = json.loads((HERE / "TASK_ROSTER.json").read_text())
    if saved != dataset():
        raise ValueError("Frozen task roster differs from the current generator")
    return saved


def score(logits, rec_truth, donor_truth, reset, clean_rec, clean_donor):
    pred = logits.argmax(-1)
    rec_ok, donor_ok = pred == rec_truth, pred == donor_truth
    clean_rec_ok = clean_rec == rec_truth
    clean_donor_target_ok = clean_rec == donor_truth
    classes = [(execute(0, w), execute(1, w)) for w in CONTINUATIONS]
    disagreement = np.zeros(len(pred), dtype=bool)
    for cls in sorted(set(classes)):
        members = np.asarray([i for i, value in enumerate(classes) if value == cls])
        disagreement |= np.any(pred[:, members] != pred[:, members[:1]], axis=1)
    reversible = ~reset
    return {
        "cases": int(pred.size), "pairs": len(pred),
        "donor_exact_signatures": int(donor_ok.all(axis=1).sum()),
        "recipient_exact_signatures": int(rec_ok.all(axis=1).sum()),
        "donor_prediction_exact_signatures": int((pred == clean_donor).all(axis=1).sum()),
        "donor_correct_cases": int(donor_ok.sum()),
        "recipient_correct_cases": int(rec_ok.sum()),
        "donor_correct_reversible": int(donor_ok[:, reversible].sum()),
        "donor_exact_reversible_signatures": int(donor_ok[:, reversible].all(axis=1).sum()),
        "recipient_exact_reversible_signatures": int(rec_ok[:, reversible].all(axis=1).sum()),
        "reversible_cases": int(pred[:, reversible].size),
        "reset_correct_cases": int(rec_ok[:, reset].sum()),
        "reset_cases": int(pred[:, reset].size),
        "reset_corruption": int((clean_rec_ok[:, reset] & ~rec_ok[:, reset]).sum()),
        "reset_recovery": int((~clean_rec_ok[:, reset] & rec_ok[:, reset]).sum()),
        "donor_target_recovery_reversible": int((~clean_donor_target_ok[:, reversible]
                                                   & donor_ok[:, reversible]).sum()),
        "donor_target_corruption_reversible": int((clean_donor_target_ok[:, reversible]
                                                     & ~donor_ok[:, reversible]).sum()),
        "recipient_correct_to_wrong": int((clean_rec_ok & ~rec_ok).sum()),
        "recipient_wrong_to_correct": int((~clean_rec_ok & rec_ok).sum()),
        "donor_wrong_bit_outputs": int((((pred == 1) | (pred == 2)) & ~donor_ok).sum()),
        "recipient_wrong_bit_outputs": int((((pred == 1) | (pred == 2)) & ~rec_ok).sum()),
        "non_bit_outputs": int(((pred != 1) & (pred != 2)).sum()),
        "donor_per_word_correct": donor_ok.sum(axis=0).astype(int).tolist(),
        "recipient_per_word_correct": rec_ok.sum(axis=0).astype(int).tolist(),
        "equivalent_word_disagreement_pairs": int(disagreement.sum()),
        "pair_donor_exact": donor_ok.all(axis=1).astype(int).tolist(),
    }


@torch.no_grad()
def evaluate(model, roster, seed):
    model.eval()
    arr = evaluation_arrays(roster)
    n, c = len(arr["recipient"]), len(CONTINUATIONS)
    recipient = torch.from_numpy(arr["recipient"]).long()
    donor = torch.from_numpy(arr["donor"]).long()
    suffix = torch.from_numpy(np.tile(arr["suffixes"], (n, 1))).long()
    read_positions = torch.from_numpy(np.tile(arr["read_positions"], n)).long()
    _, rec_state = prefill_fixed(model, recipient)
    _, donor_state = prefill_fixed(model, donor)
    hashes_before = [state_digest(rec_state), state_digest(donor_state)]
    tensors = dict(cache_components(rec_state))
    cache_bytes = sum(t.numel() * t.element_size() for t in tensors.values()) // n

    def run(state):
        expanded = map_cache(state, lambda x: x.repeat_interleave(c, dim=0))
        logits, _ = continue_fixed(model, suffix, expanded)
        selected = logits[torch.arange(n * c), read_positions]
        return selected.cpu().numpy().reshape(n, c, -1)

    outputs = {"clean_recipient": run(rec_state), "clean_donor": run(donor_state)}
    receipts = {}
    specifications = [
        ("identity", rec_state, dict(positions="last")),
        ("full_donor", donor_state, dict(positions="all")),
        ("last_kv", donor_state, dict(positions="last")),
        ("last_k", donor_state, dict(positions="last", channels="k")),
        ("last_v", donor_state, dict(positions="last", channels="v")),
    ]
    same_state = map_cache(rec_state, lambda x: x.roll(2, dims=0))
    specifications.append(("same_state_last_kv", same_state, dict(positions="last")))
    for i in range(4):
        specifications.append((f"sham_{i}", donor_state,
                               dict(positions="last", sham_seed=seed * 10000 + i)))
    if model._mlt01_arm == "umolt":
        specifications.extend([
            ("last_encoder_kv", donor_state, dict(positions="last", selector="encoder")),
            ("last_decoder_kv", donor_state, dict(positions="last", selector="decoder")),
        ])
    for name, target, kwargs in specifications:
        state, receipts[name] = graft_state(rec_state, target, **kwargs)
        outputs[name] = run(state)
    hashes_after = [state_digest(rec_state), state_digest(donor_state)]
    structural_errors = []
    if hashes_before != hashes_after:
        structural_errors.append("Evaluation mutated a saved prefix cache")

    # Check all output logits against ordinary full-prefix execution in both directions.
    parity = {}
    for name, prefix in (("recipient", recipient), ("donor", donor)):
        full_input = torch.cat((prefix.repeat_interleave(c, 0), suffix), dim=1)
        full = model.forward_fixed_loop(full_input).logits
        selected = full[torch.arange(n * c), prefix.shape[1] + read_positions]
        selected = selected.cpu().numpy().reshape(n, c, -1)
        cached = outputs[f"clean_{name}"]
        parity[name + "_max_abs_logit_error"] = float(np.max(np.abs(selected - cached)))
        parity[name + "_argmax_disagreements"] = int((selected.argmax(-1) != cached.argmax(-1)).sum())
    parity["identity_max_abs_logit_error"] = float(np.max(np.abs(outputs["identity"] - outputs["clean_recipient"])))
    parity["full_donor_max_abs_logit_error"] = float(np.max(np.abs(outputs["full_donor"] - outputs["clean_donor"])))
    parity["saved_cache_hashes_unchanged"] = hashes_before == hashes_after
    if any(v != 0 for k, v in parity.items() if "argmax" in k):
        structural_errors.append("Full-head parity changed predictions")
    if max(v for k, v in parity.items() if "max_abs" in k) > 2e-5:
        structural_errors.append("Full-head parity exceeded FP32 tolerance 2e-5")
    if parity["identity_max_abs_logit_error"] != 0 or parity["full_donor_max_abs_logit_error"] != 0:
        structural_errors.append("Exact identity/full-cache replay failed")
    for name, receipt in receipts.items():
        if max(receipt["max_component_relative_radius_error"],
               receipt["max_component_relative_displacement_error"]) > 2e-6:
            structural_errors.append(f"Geometry mismatch exceeded relative tolerance 2e-6: {name}")
    clean_rec, clean_donor = (outputs[f"clean_{x}"].argmax(-1) for x in ("recipient", "donor"))
    summary = {name: score(value, arr["recipient_truth"], arr["donor_truth"], arr["reset_mask"],
                           clean_rec, clean_donor) for name, value in outputs.items()}
    full = summary["last_kv"]["donor_exact_signatures"]
    shams = [summary[f"sham_{i}"]["donor_exact_signatures"] for i in range(4)]
    fidelity = (summary["clean_recipient"]["recipient_exact_signatures"] >= .9 * n
                and summary["clean_donor"]["donor_exact_signatures"] >= .9 * n)
    result = {"conditions": summary, "parity": parity, "dose": receipts,
              "cache_bytes_per_prefix": cache_bytes, "prefix_cache_tensors": len(tensors),
              "primary_effect": (full - sum(shams) / 4) / n,
              "primary_effect_rational": f"{4 * full - sum(shams)}/{4 * n}",
              "base_fidelity_gate_passed": fidelity,
              "structural_checks_passed": not structural_errors,
              "structural_errors": structural_errors,
              "selection_exposure": "registered development roster; all fits retained"}
    arrays = {"conditions": np.asarray(list(outputs)),
              "logits": np.stack(list(outputs.values())),
              "recipient_truth": arr["recipient_truth"], "donor_truth": arr["donor_truth"],
              "reset_mask": arr["reset_mask"]}
    return result, arrays


def run(args):
    out = args.output / f"{args.arm}_seed{args.seed}"
    out.mkdir(parents=True, exist_ok=False)
    roster = load_roster()
    model = make_model(args.arm, args.seed, hidden=args.hidden, layers=args.layers, loops=2)
    xs, ys = map(torch.from_numpy, training_arrays(roster))
    generator = torch.Generator().manual_seed(args.seed + 1000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, betas=(.9, .95),
                                 eps=1e-8, weight_decay=.01)
    metadata = {
        "schema": "MLT01/development-run/v1", "arm": args.arm, "seed": args.seed,
        "hidden": args.hidden, "layers": args.layers, "loops": 2, "steps": args.steps,
        "batch_size": 64, "lr": .003, "weight_decay": .01, "gradient_clip_norm": 1.,
        "optimizer_betas": [.9, .95], "parameter_count": sum(p.numel() for p in model.parameters()),
        "upstream_commit": UPSTREAM_COMMIT, "task_roster_sha256": sha(HERE / "TASK_ROSTER.json"),
        "source_sha256": {name: sha(HERE / name) for name in
                          ("experiment.py", "adapter.py", "tasks.py", "REGISTRATION.json", "PROTOCOL.md")},
        "git_commit_at_start": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "numpy": np.__version__, "device": "cpu", "dtype": "float32",
                        "torch_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available(),
                        "platform": platform.platform(), "logical_cpus": os.cpu_count()},
        "training_examples_available": len(xs), "training_examples_presented": args.steps * 64,
        "scientific_confirmation_models": 0,
    }
    write_json(out / "metadata.json", metadata)
    losses = []
    start = time.perf_counter()
    model.train()
    for step in range(1, args.steps + 1):
        indices = torch.randint(len(xs), (64,), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        prediction = model.forward_fixed_loop(xs[indices], ys[indices])
        loss = prediction.loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite training loss at step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step == 1 or step % 32 == 0 or step == args.steps:
            losses.append({"step": step, "loss": float(loss.detach()),
                           "unclipped_gradient_norm": float(grad_norm),
                           "loop_losses": [float(x.detach()) for x in prediction.loop_losses]})
            print(json.dumps({"arm": args.arm, "seed": args.seed, **losses[-1]}), flush=True)
    training_seconds = time.perf_counter() - start
    np.savez_compressed(out / "checkpoint.npz", **{key: value.detach().cpu().numpy()
                                                  for key, value in model.state_dict().items()})
    write_json(out / "training.json", {"losses": losses, "training_seconds": training_seconds})
    eval_start = time.perf_counter()
    result, arrays = evaluate(model, roster, args.seed)
    result.update(arm=args.arm, seed=args.seed, evaluation_seconds=time.perf_counter() - eval_start,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    np.savez_compressed(out / "outputs.npz", **arrays)
    write_json(out / "result.json", result)
    write_json(out / "files.json", {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps({"finished": str(out), "primary_effect": result["primary_effect"],
                      "fidelity_passed": result["base_fidelity_gate_passed"],
                      "train_seconds": training_seconds, "eval_seconds": result["evaluation_seconds"]}), flush=True)
    if not result["structural_checks_passed"]:
        raise AssertionError("Structural checks failed; complete evaluation artifacts were preserved")


def replay(args):
    folder = args.run
    metadata = json.loads((folder / "metadata.json").read_text())
    files = json.loads((folder / "files.json").read_text())
    for filename, expected in files.items():
        if sha(folder / filename) != expected:
            raise ValueError(f"Artifact hash mismatch: {filename}")
    for name, expected in metadata["source_sha256"].items():
        if sha(HERE / name) != expected:
            raise ValueError(f"Run source differs: {name}")
    model = make_model(metadata["arm"], metadata["seed"], hidden=metadata["hidden"],
                       layers=metadata["layers"], loops=metadata["loops"])
    with np.load(folder / "checkpoint.npz", allow_pickle=False) as weights:
        model.load_state_dict({k: torch.from_numpy(weights[k].copy()) for k in weights.files})
    result, arrays = evaluate(model, load_roster(), metadata["seed"])
    with np.load(folder / "outputs.npz", allow_pickle=False) as original:
        max_error = float(np.max(np.abs(arrays["logits"] - original["logits"])))
        disagreements = int((arrays["logits"].argmax(-1) != original["logits"].argmax(-1)).sum())
        fields_equal = all(np.array_equal(arrays[k], original[k]) for k in arrays if k != "logits")
    previous = json.loads((folder / "result.json").read_text())
    metrics_equal = result["conditions"] == previous["conditions"]
    receipt = {"source_and_artifact_hashes_verified": True,
               "max_abs_logit_error": max_error, "argmax_disagreements": disagreements,
               "other_arrays_exact": fields_equal, "condition_metrics_exact": metrics_equal,
               "parity": result["parity"], "checkpoint_sha256": sha(folder / "checkpoint.npz"),
               "passed": max_error <= 1e-6 and disagreements == 0 and fields_equal and metrics_equal
                         and result["structural_checks_passed"]}
    write_json(folder / "replay_receipt.json", receipt)
    print(json.dumps(receipt), flush=True)
    if not receipt["passed"]:
        raise AssertionError("Checkpoint replay failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser("run")
    fit.add_argument("--arm", choices=ARMS, required=True)
    fit.add_argument("--seed", type=int, required=True)
    fit.add_argument("--hidden", type=int, default=32)
    fit.add_argument("--layers", type=int, default=2)
    fit.add_argument("--steps", type=int, default=512)
    fit.add_argument("--output", type=Path, required=True)
    replay_parser = commands.add_parser("replay")
    replay_parser.add_argument("--run", type=Path, required=True)
    arguments = parser.parse_args()
    configure_cpu()
    run(arguments) if arguments.command == "run" else replay(arguments)
