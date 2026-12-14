"""Run dose-matched Theta feedback on four archived recurrent revision models."""

import argparse
import ast
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import torch
from torch import nn
from torch.func import functional_call

from research.bpd_foundations.nan_theta01.native_parity import HostBudget
from research.bpd_foundations.nan_theta01.theta_anchor import THETA_FILES
from research.bpd_foundations.overnight3050.collect_pairs import PROMPT
from research.bpd_foundations.theta01.probe import configure, theta_config_compat
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import KEYS, SHAPE, WEIGHT, write_json
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import (
    ALPHA, read_wemm, registered_inputs, sha256_file,
)
from research.bpd_foundations.wemm_theta01.run_theta_baseline import ridge_description


ARCHIVE_SOURCE = "b44734d40b5f1b7009ccc7e07105531f0aefbfa3"
ARCHIVE_PUBLICATION_COMMIT = "f932520ef9d88ef0fd5b3334e37a3fcd97bddd6e"
ARCHIVE_SHA256 = "a4c40a7dfa1ac68d7fc1da70dba9fb60a665ad139fca2a7ac27ef00864e004c8"
ARCHIVE_PATH = "mechinterp/revision_memory_gym"
THETA_SOURCE = "4c77ccff3332889664bd60f9fd81ff9ac7562998"
ARMS = ("qwen", "wemm", "wemm_wrong", "wemm_stale", "random_a", "random_b", "physical")
THETA_ARMS = {"qwen": "qwen", "wemm": "wemm", "wemm_wrong": "wemm_wrong", "wemm_stale": "wemm"}
RANK = 8
ROUNDS = 3
EPSILON = 0.02
DOSE_FRACTION = 0.01
DOSE_TOLERANCE = 0.00002
FIT_COUNT = 256
DEV_COUNT = 512


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_source(repo, summary, name):
    path = f"{ARCHIVE_PATH}/{name}"
    data = subprocess.check_output(["git", "-C", str(repo), "show", f"{ARCHIVE_SOURCE}:{path}"])
    if hashlib.sha256(data).hexdigest() != summary["source_hashes"][path]:
        raise ValueError(f"Source hash mismatch for {name}")
    return data


def read_archive(repo):
    archive = repo / ARCHIVE_PATH / "results/lrm_rev02_v1"
    summary_bytes = subprocess.check_output([
        "git", "-C", str(repo), "show", f"{ARCHIVE_PUBLICATION_COMMIT}:{ARCHIVE_PATH}/results/lrm_rev02_v1/summary.json",
    ])
    if hashlib.sha256(summary_bytes).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("The source archive summary differs from the publication pin")
    summary = json.loads(summary_bytes)
    if summary["source_commit"] != ARCHIVE_SOURCE or summary["completed_roots"] != list(range(4)):
        raise ValueError("The source archive must contain all four completed roots")
    for name in ("gym", "lrm_rev02_fixture"):
        module = types.ModuleType(name)
        sys.modules[name] = module
        exec(compile(checked_source(repo, summary, f"{name}.py"), f"{name}.py", "exec"), module.__dict__)
    fixture = sys.modules["lrm_rev02_fixture"]
    # Use the historical model definition without importing its Linux-only CLI.
    tree = ast.parse(checked_source(repo, summary, "run_lrm_rev02.py"))
    definition, = (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RevisionGRU")
    definitions = {"nn": nn, "torch": torch, "INPUT_DIM": fixture.INPUT_DIM}
    exec(compile(ast.Module(body=[definition], type_ignores=[]), "RevisionGRU", "exec"), definitions)
    return archive, summary, fixture, definitions["RevisionGRU"]


def archive_root(archive, summary, fixture, model_class, root):
    info = summary["roots"][root]
    paths = {}
    for kind in ("checkpoint_file", "development_outcomes_file"):
        path = archive / info[kind]
        expected = summary["artifact_sha256"][info[kind]]
        if sha256_file(path) != expected:
            raise ValueError(f"Root {root} {kind} differs from source receipt")
        paths[kind] = path
    payload = torch.load(paths["checkpoint_file"], map_location="cpu", weights_only=True)
    if (payload["root"] != root or payload["source_commit"] != ARCHIVE_SOURCE or payload["steps"] != 800
            or payload["source_hashes"] != summary["source_hashes"]):
        raise ValueError("Checkpoint provenance mismatch")
    model = model_class().eval().requires_grad_(False)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    with gzip.open(paths["development_outcomes_file"], "rt", encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != DEV_COUNT or any(row["root"] != root for row in rows):
        raise ValueError("Original development roster is incomplete")
    fit = episodes(fixture, root, "train", FIT_COUNT)
    dev = episodes(fixture, root, "development", DEV_COUNT)
    if dev["ids"] != [row["source_id"] for row in rows] or set(dev["ids"]) & set(fit["ids"]):
        raise ValueError("Source IDs do not replay or feedback and readout overlap")
    for name in ("initial", "full"):
        torch.testing.assert_close(dev[name], torch.tensor([row[f"target_{name}"] for row in rows],
                                                           dtype=torch.float64), atol=1e-15, rtol=0)
    return model, fit, dev, rows, {k: summary["artifact_sha256"][info[k]] for k in paths}


def episodes(fixture, root, phase, count):
    data = [fixture.make_pilot_episode(root, index, phase) for index in range(count)]
    return {
        "ids": [row.source_id for row in data],
        "inputs": torch.tensor([fixture.encode_stream(row, row.correction_slots) for row in data], dtype=torch.float32),
        "initial": torch.tensor([tuple(map(float, fixture.initial_posterior(sum(row.old)))) for row in data],
                                dtype=torch.float64),
        "full": torch.tensor([tuple(map(float, row.full_reference())) for row in data], dtype=torch.float64),
    }


def conditioning(qwen_path, wemm_path, fit_wemm_path, keys=KEYS):
    texts = {name: PROMPT + key for name, key in keys.items()}
    matched_name, wrong_name = keys
    qwen = read_json(qwen_path / "metrics.json")
    qwen_vectors = qwen_path / "vectors.npz"
    if qwen["texts"] != texts or qwen["vectors_sha256"] != sha256_file(qwen_vectors):
        raise ValueError("Native Qwen metadata receipt mismatch")
    with np.load(qwen_vectors, allow_pickle=False) as cache:
        native = cache[matched_name].copy()
        native_wrong = cache[wrong_name].copy()
    if any(value.shape != (512,) or not np.isfinite(value).all() for value in (native, native_wrong)):
        raise ValueError("Unexpected native Qwen metadata vector")
    _, _, fit_rows, fit_targets, previous_texts = registered_inputs()
    if set(texts.values()) & set(previous_texts.values()):
        raise ValueError("New metadata prompt overlaps bridge calibration")
    known, fit_meta = read_wemm(fit_wemm_path, previous_texts)
    new, new_meta = read_wemm(wemm_path, texts)
    fit = np.stack([known[row["case"]] for row in fit_rows])
    aligned, wrong = ridge_description(fit, fit_targets, np.stack(list(new.values())), alpha=ALPHA)
    values = {"qwen": native, "wemm": aligned, "wemm_wrong": wrong}
    return {key: torch.from_numpy(row) for key, row in values.items()}, {
        "keys": keys, "qwen": qwen, "wemm": new_meta, "bridge_fit_rows": fit_rows,
        "bridge_wemm_input_hashes": {row["case"]: fit_meta["fp32_vector_sha256"][row["case"]] for row in fit_rows},
        "ridge_alpha": ALPHA, "aligned_to_native": float(aligned @ native),
        "wrong_aligned_to_native": float(wrong @ native), "wrong_to_its_native": float(wrong @ native_wrong),
    }


def load_theta(checkpoint, source):
    git = ["git", "-C", str(source)]
    if (subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip() != THETA_SOURCE
            or subprocess.check_output(git + ["status", "--porcelain", "--untracked-files=no"])):
        raise ValueError("Theta source differs from the clean pin")
    for name, expected in THETA_FILES.items():
        if sha256_file(checkpoint / name) != expected:
            raise ValueError(f"Theta checkpoint hash mismatch for {name}")
    sys.path.insert(0, str(source / "src"))
    import theta
    from theta.pipeline_weight_space import PIPELINE_CONFIG, WeightSpacePipeline

    if Path(theta.__file__).resolve() != (source / "src/theta/__init__.py").resolve():
        raise ValueError("Theta import came from another source")
    theta_config_compat(theta)
    model = theta.ThetaModel.from_pretrained(str(checkpoint), local_files_only=True).cpu().float().eval()
    model.requires_grad_(False)
    if type(model.autoencoder.sampler).__name__ != "NormalGaussianSampler":
        raise ValueError("Expected posterior mean encoding")
    return WeightSpacePipeline(model=model, **PIPELINE_CONFIG)


def seeded_basis(length, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.linalg.qr(torch.randn(length, RANK, generator=generator), mode="reduced").Q


@torch.no_grad()
def theta_basis(pipeline, weight, native, decoder, seed, key=WEIGHT, epsilon=EPSILON, *, native_positions=None):
    def packed(vector):
        row, = pipeline.prepare_state({key: weight}, {key: vector})
        real_tokens = row.mask.any(-1)
        tokens = row.tokens[real_tokens]
        mask = row.mask[real_tokens]
        if not torch.equal(tokens[mask], weight.flatten()):
            raise ValueError("Theta packing does not recover the full physical tensor")
        return tokens, mask, row.pos[real_tokens], {key: value[real_tokens] for key, value in row.signals.items()}

    tokens, mask, pos, signals = packed(native)
    _, decoder_mask, pos_dec, signals_dec = packed(decoder)
    if not torch.equal(pos, pos_dec) or not torch.equal(mask, decoder_mask):
        raise ValueError("Decoder-only replacement changed weight positions or padding")
    if native_positions is not None:
        if native_positions.shape != pos.shape or native_positions.dtype != pos.dtype:
            raise ValueError("Native tensor-window positions are incompatible with the packed Theta rows")
        pos = native_positions.to(pos.device)
    z, = pipeline.model.encode([tokens], [pos], signals=[signals])

    def decode(latent):
        count = latent.shape[0]
        signals = {key: value[None].expand(count, *value.shape) for key, value in signals_dec.items()}
        return pipeline.model.decode(latent, pos[None].expand(count, *pos.shape), signals=signals)[:, mask]

    decoded = decode(z[None])
    if not torch.equal(tokens[mask] + (decode(z[None]) - decoded)[0], tokens[mask]):
        raise ValueError("Theta residual anchor fails at zero latent displacement")
    directions = seeded_basis(z.numel(), seed).T.reshape(RANK, *z.shape)
    derivatives = torch.cat([
        (decode(z + epsilon * chunk) - decode(z - epsilon * chunk)) / (2 * epsilon)
        for chunk in directions.split(2)
    ]).T
    singular = torch.linalg.svdvals(derivatives)
    if not torch.isfinite(singular).all() or singular[-1] <= 0.00001 * singular[0]:
        raise ValueError("Theta finite differences did not span the registered rank")
    return torch.linalg.qr(derivatives, mode="reduced").Q, singular.tolist()


def update(weight, gradient, basis, dose):
    direction = gradient.flatten()
    if basis is not None:
        direction = basis @ (basis.T @ direction)
    direction_norm = float(direction.norm())
    if not np.isfinite(direction_norm) or direction_norm < 1e-12:
        raise ValueError("Feedback gradient has no finite component in the delivered subspace")
    stepped = weight - (direction * (dose / direction_norm)).reshape_as(weight)
    actual = float((stepped - weight).double().norm())
    if abs(actual / dose - 1) > DOSE_TOLERANCE:
        raise ValueError("FP32 writeback differs from the registered physical dose")
    return stepped, actual, direction_norm


def feedback(model, weight, batch):
    variable = weight.detach().requires_grad_(True)
    logits, _ = functional_call(model, {WEIGHT: variable}, (batch["inputs"],))
    probabilities = logits[:, [11, 17, 23]].softmax(-1)
    targets = torch.stack((batch["initial"], batch["full"], batch["full"]), dim=1).float()
    errors = (probabilities - targets).square().sum(-1).mean(0)
    loss = errors @ torch.tensor([0.25, 0.25, 0.50])
    grad, = torch.autograd.grad(loss, variable)
    return grad, float(loss.detach())


@torch.no_grad()
def readout(model, weight, batch):
    logits, reached = functional_call(model, {WEIGHT: weight}, (batch["inputs"],))
    prob = logits.double().softmax(-1)
    radius = reached[0].double().norm(dim=-1)
    return {"logits": logits, "prob": prob[:, 17:24], "initial_prob": prob[:, 11],
            "hidden_radius": radius, "hidden": reached[0],
            "initial_loss": (prob[:, 11] - batch["initial"]).square().sum(-1),
            "brier": (prob[:, 17:24] - batch["full"][:, None]).square().sum(-1)}


@torch.no_grad()
def check_baseline(model, baseline, dev, rows):
    logits, state = model(dev["inputs"])
    torch.testing.assert_close(logits, baseline["logits"], rtol=0, atol=0)
    torch.testing.assert_close(state[0], baseline["hidden"], rtol=0, atol=0)
    reference = torch.tensor([[point["probability"] for point in row["arms"]["corrected"]["curve"]]
                              for row in rows], dtype=torch.float64)
    reference_initial = torch.tensor([row["initial_probability"] for row in rows], dtype=torch.float64)
    torch.testing.assert_close(baseline["prob"], reference, rtol=0, atol=1e-6)
    torch.testing.assert_close(baseline["initial_prob"], reference_initial, rtol=0, atol=1e-6)
    return float((baseline["prob"] - reference).abs().max())


def readout_metrics(current, baseline, targets):
    base_correct = baseline["prob"].argmax(-1) == targets
    current_correct = current["prob"].argmax(-1) == targets
    hidden_shift = (current["hidden"] - baseline["hidden"]).double().norm(dim=-1)
    return {"stage_brier": current["brier"].mean(0).tolist(),
            "initial_brier": float(current["initial_loss"].mean()),
            "recoveries_by_stage": (current_correct & ~base_correct).sum(0).tolist(),
            "corruptions_by_stage": (~current_correct & base_correct).sum(0).tolist(),
            "correct_by_stage": current_correct.sum(0).tolist(),
            "final_hidden_radius_mean": float(current["hidden_radius"].mean()),
            "final_hidden_displacement_mean": float(hidden_shift.mean()),
            "final_hidden_displacement_max": float(hidden_shift.max())}


def run_root(root, model, fit, dev, history, pipeline, vectors, budget, out):
    start = time.monotonic()
    original = dict(model.named_parameters())[WEIGHT].detach().clone()
    if tuple(original.shape) != SHAPE:
        raise ValueError("Recurrent architecture differs from registration")
    dose = DOSE_FRACTION * float(original.double().norm())
    baseline = readout(model, original, dev)
    parity = check_baseline(model, baseline, dev, history)
    targets = dev["full"].argmax(-1)[:, None]
    raw = {"source_id": np.array(dev["ids"]), "target": dev["full"].numpy(),
           "target_initial": dev["initial"].numpy(),
           "frozen_prob": baseline["prob"].numpy(), "frozen_logits": baseline["logits"].numpy(),
           "frozen_initial_prob": baseline["initial_prob"].numpy(),
           "frozen_hidden_radius": baseline["hidden_radius"].numpy(),
           "frozen_hidden": baseline["hidden"].numpy()}
    arm_metrics = {"frozen": [readout_metrics(baseline, baseline, targets)]}
    for arm in ARMS:
        weight = original
        steps, trajectory = [], []
        initial_gradient, _ = feedback(model, original, fit)
        for step in range(ROUNDS):
            budget.check()
            current_gradient, train_loss = feedback(model, weight, fit)
            chosen = initial_gradient if arm == "wemm_stale" else current_gradient
            seed = 67213 + 17 * root + step
            basis, singular = None, None
            if arm in THETA_ARMS:
                basis, singular = theta_basis(pipeline, weight, vectors["qwen"], vectors[THETA_ARMS[arm]], seed)
            elif arm in ("random_a", "random_b"):
                basis = seeded_basis(weight.numel(), seed + (1000 if arm == "random_a" else 2000))
            weight, actual, projected_norm = update(weight, chosen, basis, dose)
            trajectory.append(weight)
            steps.append({"round": step + 1, "train_loss_before": train_loss, "requested_frobenius": dose,
                          "delivered_frobenius": actual, "net_frobenius": float((weight - original).double().norm()),
                          "projected_gradient_norm": projected_norm, "decoder_singular_values": singular})
        previous_weight = torch.stack([original, *trajectory[:-1]]).double()
        raw[f"{arm}_step_delta"] = (torch.stack(trajectory).double() - previous_weight).numpy()
        # Development outputs are computed only after all three proposals for this arm are fixed.
        trajectory = [readout(model, candidate, dev) for candidate in trajectory]
        for name in ("prob", "initial_prob", "hidden_radius", "hidden", "logits"):
            raw[f"{arm}_{name}"] = torch.stack([item[name] for item in trajectory]).numpy()
        arm_metrics[arm] = [
            {**step, **readout_metrics(item, baseline, targets)}
            for step, item in zip(steps, trajectory, strict=True)
        ]
        print(f"root {root} {arm}: final Brier={arm_metrics[arm][-1]['stage_brier'][-1]:.8f}", flush=True)
    if not torch.equal(dict(model.named_parameters())[WEIGHT], original):
        raise ValueError("Frozen recurrent checkpoint was mutated")
    raw_path = out / f"root_{root}.npz"
    np.savez_compressed(raw_path, **raw)
    report = {"root": root, "native_logits_and_final_state_bitwise": True,
              "archive_probability_max_abs": parity, "fit_cases": FIT_COUNT, "development_cases": DEV_COUNT,
              "raw_sha256": sha256_file(raw_path), "arms": arm_metrics, "seconds": time.monotonic() - start}
    write_json(out / f"root_{root}.json", report)
    return report


def planning_receipt(root_reports):
    pilot, effects = [], defaultdict(list)
    for row in root_reports:
        index = row["root"]
        losses = {arm: steps[-1]["stage_brier"][-1] for arm, steps in row["arms"].items()}
        effect = losses["qwen"] - losses["wemm"]
        sham = losses["random_a"] - losses["random_b"]
        pilot.append({"unit_id": f"lrm-rev02-root-{index}", "paired_effect": format(effect, ".12f"),
                      "sham_effects": [format(sham, ".12f")]})
        for arm, value in losses.items():
            effects[arm].append(value)
    return {"schema_version": 1, "experiment_id": "WEMM-LRM-Theta-feedback-development",
            "independent_unit": "separately initialized and trained archived LRM-REV-02 model root",
            "alpha": "0.05", "scientific_min_effect": "0.01", "target_effect": "0.02",
            "measurement_resolution": "0.000001", "sham_quantile": "0.95", "sham_confidence": "0.95",
            "planned_comparisons": 1, "confirm_units_planned": 59,
            "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
            "pilot": pilot}, {arm: float(np.mean(vals)) for arm, vals in effects.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("looped-repo", "theta-source", "theta-checkpoint", "wemm", "wemm-fit", "qwen", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    configure()
    torch.set_num_interop_threads(1)
    budget = HostBudget()
    budget.check()
    started = time.monotonic()
    args.out.mkdir()
    vectors, vector_meta = conditioning(args.qwen, args.wemm, args.wemm_fit)
    archive, summary, fixture, model_class = read_archive(args.looped_repo)
    pipeline = load_theta(args.theta_checkpoint.resolve(), args.theta_source.resolve())
    report = []
    archive_hashes = []
    for root in range(4):
        model, fit, dev, history, hashes = archive_root(archive, summary, fixture, model_class, root)
        report.append(run_root(root, model, fit, dev, history, pipeline, vectors, budget, args.out))
        archive_hashes.append(hashes)
    preflight, means = planning_receipt(report)
    write_json(args.out / "preflight_input.json", preflight)
    write_json(args.out / "metrics.json", {"evidence": "engineering development on exposed LRM-REV-02",
               "model_roots": len(report), "original_archive_sha256": ARCHIVE_SHA256,
               "original_source_commit": ARCHIVE_SOURCE, "theta_source_commit": THETA_SOURCE,
               "theta_weights": THETA_FILES, "archive_root_files": archive_hashes, "conditioning": vector_meta,
               "stage6_equal_root_mean_brier": means, "roots": report,
               "peak_sampled_host_rss_bytes": budget.peak_rss,
               "minimum_sampled_available_memory_bytes": budget.min_available,
               "torch": str(torch.__version__), "seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
