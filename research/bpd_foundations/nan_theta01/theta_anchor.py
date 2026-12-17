"""Check a frozen Theta decoder anchor in a bounded Nanbeige weight window."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from mechinterp.bpd.experiments.collatz_3050.streaming import sha256_file
from research.bpd_foundations.theta01.probe import configure, theta_config_compat
from .audit_metadata import audit_header, read_json
from .native_lape import THETA_STORE_SHA256, registered_keys, registration_hash
from .native_parity import HostBudget, LOCK

THETA_FILES = {
    "model/config.json": "3414d57c9febcd84e1485aa9ef6be6df58cd1f34dc2bc3bf9462e55c7a5ca39d",
    "model/model.safetensors": "b0cf54a408762e83673edb3308c3c2f752a840911eecf8090d5d78cdd1c12bbc",
}


def read_weight(nanbeige, key):
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    index_name = "model.safetensors.index.json"
    index = read_json(nanbeige / index_name, lock["files"][index_name]["sha256"])["weight_map"]
    shard = index[key]
    record = lock["weights"][shard]
    path = nanbeige / shard
    if sha256_file(path) != record["sha256"]:
        raise ValueError("Nanbeige weight shard hash mismatch")
    schema, _ = audit_header(path, record, {k for k, v in index.items() if v == shard})
    start, stop = schema[key]["data_offsets"]
    buffer = bytearray(stop - start)
    with path.open("rb") as f:
        f.seek(8 + record["header_json_bytes"] + start)
        if f.readinto(buffer) != len(buffer):
            raise OSError("Short Nanbeige tensor read")
    return torch.frombuffer(buffer, dtype=torch.bfloat16).reshape(schema[key]["shape"])


def score_arm(pipeline, base, key, conditioning, spec, budget, decoder_conditioning=None):
    windows = pipeline.prepare_state({key: base.float()}, {key: conditioning})
    source = windows[spec["window_index"]]
    count = spec["decoder_tokens"]
    tokens = source.tokens[:count]
    physical = base.float().flatten()
    prefix = physical[:tokens.numel()].reshape_as(tokens)
    if not source.mask[:count].all() or not torch.equal(tokens, prefix):
        raise ValueError("Decoder window does not map exactly to the declared Nanbeige prefix")
    positions = source.pos[:count]
    signals = {name: value[:count].clone() for name, value in source.signals.items()}
    with torch.no_grad():
        z0 = pipeline.model.encode([tokens], [positions], signals=[signals])[0].clone()
    if decoder_conditioning is not None:
        decoder_window = pipeline.prepare_state({key: base.float()}, {key: decoder_conditioning})[spec["window_index"]]
        if not torch.equal(decoder_window.pos[:count], positions) or not torch.equal(decoder_window.tokens[:count], tokens):
            raise ValueError("Changing decoder conditioning changed the registered weight window")
        signals = {name: value[:count].clone() for name, value in decoder_window.signals.items()}

    def decode(z):
        return pipeline.model.decode(z[None], positions[None], signals={k: v[None] for k, v in signals.items()})[0]

    with torch.no_grad():
        d0 = decode(z0)
        anchor = prefix + (decode(z0) - d0)
        anchor_native = torch.cat((anchor.flatten().bfloat16(), base.flatten()[anchor.numel():])).reshape_as(base)
        exact_anchor = torch.equal(anchor.contiguous().view(torch.int32), prefix.contiguous().view(torch.int32))
        exact_native_anchor = torch.equal(anchor_native.contiguous().view(torch.int16), base.contiguous().view(torch.int16))
    if not exact_anchor or not exact_native_anchor:
        raise ValueError("Theta residual anchor changed the pinned weight at zero displacement")

    rng = torch.Generator().manual_seed(spec["seed"])
    directions = torch.randn((z0.numel(), spec["directions"]), generator=rng)
    directions = torch.linalg.qr(directions, mode="reduced").Q.T.reshape(-1, *z0.shape)
    target = torch.randn(prefix.shape, generator=rng)
    target = target / target.norm()
    z = z0.detach().clone().requires_grad_(True)
    gradient, = torch.autograd.grad((decode(z) * target).sum(), z)
    analytic = directions.flatten(1) @ gradient.flatten()
    denominator = analytic.norm().item()
    if denominator < 1e-8 or not torch.isfinite(analytic).all():
        raise ValueError("Degenerate projected Theta derivative")
    with torch.no_grad():
        fd = torch.stack([torch.stack([(decode(z0 + eps * d) - decode(z0 - eps * d)) / (2 * eps)
                                      for d in directions]) for eps in spec["epsilons"]])
        estimates = fd.flatten(2) @ target.flatten()
        errors = (estimates - analytic).norm(dim=1) / denominator
        actual = prefix + (decode(z0 + spec["epsilons"][1] * directions[0]) - d0)
        float_dose = (actual - prefix).norm().item()
        bf16_dose = (actual.bfloat16().float() - prefix).norm().item()
        convergence = ((fd[:-1] - fd[1:]).flatten(1).norm(dim=1)
                       / fd[1:].flatten(1).norm(dim=1).clamp_min(1e-12))
    budget.check()
    passed = bool(torch.isfinite(fd).all() and torch.isfinite(errors).all() and errors[1] < spec["relative_tolerance"]
                  and convergence[0] < spec["relative_tolerance"] and convergence[1] < spec["relative_tolerance"])
    report = {"window_index": spec["window_index"], "original_windows": len(windows), "latent_shape": list(z0.shape),
              "weights_at_window": tokens.numel(), "exact_fp32_anchor": exact_anchor,
              "exact_bf16_full_tensor_anchor": exact_native_anchor, "epsilons": spec["epsilons"],
              "vjp": analytic.tolist(), "projected_finite_differences": estimates.tolist(),
              "projected_relative_errors": errors.tolist(), "vector_step_change_relative": convergence.tolist(),
              "weight_frobenius_fp32": float_dose, "weight_frobenius_after_bf16": bf16_dose, "pass": passed}
    witness = {"vjp": analytic.numpy(), "projected_fd": estimates.numpy(), "fd": fd.numpy(),
               "anchored_change": (actual - prefix).numpy(), "latent0": z0.numpy()}
    return report, witness


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--theta", type=Path, required=True)
    p.add_argument("--theta-source", type=Path, required=True)
    p.add_argument("--nanbeige", type=Path, required=True)
    p.add_argument("--lape-run", type=Path, required=True)
    p.add_argument("--bridge-run", type=Path)
    p.add_argument("--crossed", action="store_true", help="Exploratory encoder/decoder conditioning swaps")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    if args.crossed and not args.bridge_run:
        p.error("The crossed runs require the frozen bridge comparator")
    started = time.monotonic()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    configure()
    budget = HostBudget()
    budget.check()
    reg, keys = registered_keys(args.nanbeige)
    source = args.theta_source.resolve()
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True)
    if head != reg["theta_source"] or changed:
        raise ValueError("Unverified Theta source checkout")
    for file, sha in THETA_FILES.items():
        if sha256_file(args.theta / file) != sha:
            raise ValueError(f"Wrong frozen Theta checkpoint file: {file}")
    spec = reg["anchor_probe"]
    selected = spec["key_index"]
    key = reg["keys"][selected]["key"]
    lape_path = args.lape_run / "parity.json"
    lape = json.loads(lape_path.read_text(encoding="utf-8"))
    vectors_path = args.lape_run / "vectors.npz"
    if (not lape["passed"] or lape["registration_sha256"] != registration_hash(reg)
            or lape["theta_store_sha256"] != THETA_STORE_SHA256 or lape["vectors_sha256"] != sha256_file(vectors_path)):
        raise ValueError("Theta anchor requires the passed immutable Qwen LAPE calibration")
    with np.load(vectors_path, allow_pickle=False) as vectors:
        if vectors["keys"].tolist() != keys:
            raise ValueError("Qwen vectors do not match the registered tensor keys")
        native = torch.from_numpy(vectors["native"][selected].copy())
        published = torch.from_numpy(vectors["reference"][selected].copy())
        wrong = torch.from_numpy(vectors["native"][spec["wrong_key_index"]].copy())
    conditions = {"native_qwen8": native, "published_lape": published, "wrong_lape": wrong}
    bridge_receipt_sha = None
    if args.bridge_run:
        bridge_receipt_path = args.bridge_run / "bridge.json"
        bridge_receipt = json.loads(bridge_receipt_path.read_text(encoding="utf-8"))
        bridge_vectors = args.bridge_run / "bridge_vectors.npz"
        if (bridge_receipt["native_lape_receipt_sha256"] != sha256_file(lape_path)
                or bridge_receipt["bridge_sha256"] != reg["bridge"]["coefficients_sha256"]
                or bridge_receipt["output_sha256"] != sha256_file(bridge_vectors)):
            raise ValueError("Translated LAPE comparator differs from its frozen receipt")
        bridge_receipt_sha = sha256_file(bridge_receipt_path)
        with np.load(bridge_vectors, allow_pickle=False) as data:
            if data["keys"].tolist() != keys:
                raise ValueError("Translated LAPE lookup keys differ from the registered keys")
            conditions["translated_qwen06"] = torch.from_numpy(data["translated"][selected].astype(np.float32))
    base = read_weight(args.nanbeige, key)
    import theta
    from theta.pipeline_weight_space import PIPELINE_CONFIG, WeightSpacePipeline

    if Path(theta.__file__).resolve() != (source / "src/theta/__init__.py").resolve():
        raise ValueError("Theta import did not use the pinned source checkout")
    compatibility = theta_config_compat(theta)
    model = theta.ThetaModel.from_pretrained(str(args.theta.resolve()), local_files_only=True).cpu().float().eval()
    model.requires_grad_(False)
    if type(model.autoencoder.sampler).__name__ != "NormalGaussianSampler":
        raise ValueError("Expected frozen Theta's posterior-mean sampler")
    pipeline = WeightSpacePipeline(model=model, **PIPELINE_CONFIG)
    args.out_dir.mkdir(exist_ok=False)
    arms, witnesses = {}, {}
    arm_inputs = [(name, vector, None) for name, vector in conditions.items()]
    if args.crossed:
        for label in ("published_lape", "translated_qwen06"):
            other = conditions[label]
            arm_inputs.extend(((f"native_encode__{label}_decode", native, other),
                               (f"{label}_encode__native_decode", other, native)))
    for name, vector, decoder_vector in arm_inputs:
        arms[name], raw = score_arm(pipeline, base, key, vector, spec, budget, decoder_vector)
        witnesses.update({f"{name}_{field}": data for field, data in raw.items()})
        print(f"{name}: derivative audit passed={arms[name]['pass']}", flush=True)
    raw_path = args.out_dir / "derivatives.npz"
    np.savez_compressed(raw_path, **witnesses)
    primary = torch.from_numpy(witnesses["native_qwen8_fd"][1]).flatten(1)
    cosine = {}
    for name in arms:
        if name == "native_qwen8":
            continue
        other = torch.from_numpy(witnesses[f"{name}_fd"][1]).flatten(1)
        cosine[name] = torch.nn.functional.cosine_similarity(primary, other).tolist()
    receipt = {"scope": "bounded pretrained Theta decoder arithmetic on one weight window", "key": key,
               "shape": list(base.shape), "theta_revision": reg["theta_revision"], "theta_source": head,
               "theta_parameter_count": sum(p.numel() for p in model.parameters()), "compatibility": compatibility,
               "lape_receipt_sha256": sha256_file(lape_path), "bridge_receipt_sha256": bridge_receipt_sha,
               "derivatives_sha256": sha256_file(raw_path),
               "arms": arms, "native_direction_cosines_at_middle_epsilon": cosine, "crossed_exploratory": args.crossed,
               "elapsed_seconds": time.monotonic() - started, "torch": str(torch.__version__),
               "sampled_peak_rss_bytes": budget.peak_rss, "minimum_sampled_available_memory_bytes": budget.min_available}
    (args.out_dir / "anchor.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    if not all(arm["pass"] for arm in arms.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
