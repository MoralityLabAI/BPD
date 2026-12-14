"""Extend the frozen NAN-THETA-01 crossed LAPE replay with WeMM."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from research.bpd_foundations.overnight3050.collect_pairs import PROMPT


ROOT = Path(__file__).resolve().parent.parent
ORIGINAL = ROOT / "nan_theta01"
ARCHIVE = ORIGINAL / "receipts/native-lape"
PAIRS = ROOT / "overnight3050/receipts/family_translation_output/family-pairs-cpu/pairs.npz"
REGISTRATION = ORIGINAL / "native_lape_registration.json"
ALPHA = 0.1


def sha256_file(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def registered_inputs():
    registration = json.loads(REGISTRATION.read_text(encoding="utf-8"))
    rows = registration["keys"]
    keys = [f"name: {row['key']}, shape: {tuple(row['shape'])}" for row in rows]
    if sha256_file(PAIRS) != registration["bridge"]["historical_pairs_sha256"]:
        raise ValueError("Historical LAPE pair archive differs from its pin")
    with np.load(PAIRS, allow_pickle=False) as archived:
        fit = [
            (family, key, index)
            for index, (family, key, split) in enumerate(
                zip(archived["family"].tolist(), archived["keys"].tolist(), archived["split"].tolist(),
                    strict=True)
            )
            if split == "fit"
        ]
        if set(keys) & {key for _, key, _ in fit}:
            raise ValueError("Nanbeige evaluation keys overlap the historical fit split")
        selected = []
        for family in sorted({family for family, _, _ in fit}):
            items = sorted(
                [(key, index) for group, key, index in fit if group == family],
                key=lambda row: hashlib.sha256(row[0].encode()).hexdigest(),
            )[:2]
            selected.extend((family, key, index) for key, index in items)
        if len(selected) != 16 or len({key for _, key, _ in selected}) != 16:
            raise ValueError("Expected sixteen distinct rows across the eight frozen fit families")
        targets = archived["target"][[index for _, _, index in selected]].copy()
    fit_rows = [
        {"case": f"fit_{i:02d}", "family": f, "key": k, "archive_index": idx}
        for i, (f, k, idx) in enumerate(selected)
    ]
    texts = {
        **{f"eval_{i:02d}": PROMPT + key for i, key in enumerate(keys)},
        **{row["case"]: PROMPT + row["key"] for row in fit_rows},
    }
    return registration, keys, fit_rows, targets, texts


def prepare(output):
    _, _, _, _, texts = registered_inputs()
    with output.open("x", encoding="utf-8") as stream:
        json.dump(texts, stream, indent=2)


def read_wemm(output, texts):
    receipt = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    request = json.loads((output / "request.json").read_text(encoding="utf-8"))
    expected = {
        name: f"\n<|im_start|>user\n{text}<|im_end|>\n<embedding>"
        for name, text in texts.items()
    }
    if {r["name"]: r["prompt"] for r in request["cases"]} != expected:
        raise ValueError("WeMM text or placement differs from the registered input")
    if receipt["exit_code"] or receipt["dimensions"] != 2048 or set(receipt["cases"]) != set(texts):
        raise ValueError("Incomplete WeMM output")
    if receipt["thermal_stop_c"] != 83 or receipt["peak_sampled_device_temperature_c"] >= 83:
        raise ValueError("Missing or breached thermal stop")
    vectors = {}
    hashes = {}
    for name in texts:
        file = output / f"{name}.f32"
        vector = np.fromfile(file, dtype="<f4")
        if vector.shape != (2048,) or not np.isfinite(vector).all():
            raise ValueError(f"Invalid WeMM vector for {name}")
        vectors[name] = vector
        hashes[name] = sha256_file(file)
    receipt.pop("resource_samples", None)
    receipt["request_sha256"] = sha256_file(output / "request.json")
    receipt["fp32_vector_sha256"] = hashes
    return vectors, receipt


def checked_controls(registration, keys, replay):
    from research.bpd_foundations.nan_theta01.native_lape import registration_hash

    parity = json.loads((ARCHIVE / "parity.json").read_text(encoding="utf-8"))
    archived_vectors = ARCHIVE / "vectors.npz"
    if (not parity["passed"] or parity["registration_sha256"] != registration_hash(registration)
            or parity["vectors_sha256"] != sha256_file(archived_vectors)):
        raise ValueError("The historical native Qwen reference failed its receipt check")
    old = json.loads((ARCHIVE / "crossed/anchor.json").read_text(encoding="utf-8"))
    history = ARCHIVE / "crossed/derivatives.npz"
    replay_result = json.loads((replay / "anchor.json").read_text(encoding="utf-8"))
    replay_witnesses = replay / "derivatives.npz"
    if old["derivatives_sha256"] != sha256_file(history):
        raise ValueError("The historical crossed witness differs from its receipt")
    if replay_result["derivatives_sha256"] != sha256_file(replay_witnesses):
        raise ValueError("The fresh control witness differs from its receipt")
    with np.load(history, allow_pickle=False) as archived, np.load(replay_witnesses, allow_pickle=False) as actual:
        if set(archived.files) != set(actual.files):
            raise ValueError("The fresh control replay omitted historical witness arrays")
        equal = {name: np.array_equal(archived[name], actual[name]) for name in archived.files}
        if not all(equal.values()) or not all(arm["pass"] for arm in replay_result["arms"].values()):
            raise ValueError("The fresh Qwen controls did not reproduce the original numerical witness")
        witness = {name: actual[name].copy() for name in actual.files}
    with np.load(archived_vectors, allow_pickle=False) as archive:
        if archive["keys"].tolist() != keys:
            raise ValueError("Historical vectors do not match the registered Nanbeige keys")
        return archive["native"].copy(), archive["reference"].copy(), witness, replay_result, len(equal)


def score(theta_checkpoint, theta_source, nanbeige, wemm_output, replay, output):
    from research.bpd_foundations.nan_theta01.native_lape import registered_keys
    from research.bpd_foundations.nan_theta01.native_parity import HostBudget
    from research.bpd_foundations.nan_theta01.theta_anchor import THETA_FILES, read_weight, score_arm
    from research.bpd_foundations.theta01.probe import configure, theta_config_compat
    from research.bpd_foundations.wemm_theta01.run_theta_baseline import ridge_description, unit_rows
    import torch

    configure()
    budget = HostBudget()
    budget.check()
    start = time.monotonic()
    registered, keys, fit_rows, targets, texts = registered_inputs()
    runtime_registration, runtime_keys = registered_keys(nanbeige)
    if registered != runtime_registration or keys != runtime_keys:
        raise ValueError("Nanbeige tensor metadata differs from the frozen registration")
    reference, published, control, control_receipt, exact_arrays = checked_controls(registered, keys, replay)
    vectors, wemm_receipt = read_wemm(wemm_output, texts)
    fit = np.stack([vectors[row["case"]] for row in fit_rows])
    evaluation = np.stack([vectors[f"eval_{i:02d}"] for i in range(len(keys))])
    direct = unit_rows(evaluation[:, :512]).astype(np.float32)
    aligned = ridge_description(fit, targets, evaluation, alpha=ALPHA)
    mean = unit_rows(unit_rows(targets).mean(axis=0, keepdims=True)).astype(np.float32)[0]
    embeddings = []
    for item, key, raw, projected, native, bundled in zip(
        registered["keys"], keys, direct, aligned, reference, published, strict=True,
    ):
        row = {
            "key": key,
            "direct_to_native": float(raw @ native),
            "ridge_to_native": float(projected @ native),
            "fit_mean_to_native": float(mean @ native),
        }
        if item["published_row"] is not None:
            normalized = unit_rows(bundled[None])[0]
            row.update(direct_to_bundled=float(raw @ normalized), ridge_to_bundled=float(projected @ normalized),
                       fit_mean_to_bundled=float(mean @ normalized))
        embeddings.append(row)

    source = theta_source.resolve()
    head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(
        ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=no"], text=True,
    )
    if head != registered["theta_source"] or changed:
        raise ValueError("Unverified Theta source checkout")
    for name, expected in THETA_FILES.items():
        if sha256_file(theta_checkpoint / name) != expected:
            raise ValueError(f"Wrong frozen Theta checkpoint file: {name}")
    sys.path.insert(0, str(source / "src"))
    import theta
    from theta.pipeline_weight_space import PIPELINE_CONFIG, WeightSpacePipeline

    if Path(theta.__file__).resolve() != (source / "src/theta/__init__.py").resolve():
        raise ValueError("Theta import differs from the pinned source")
    compatibility = theta_config_compat(theta)
    model = theta.ThetaModel.from_pretrained(str(theta_checkpoint), local_files_only=True).cpu().float().eval()
    model.requires_grad_(False)
    if type(model.autoencoder.sampler).__name__ != "NormalGaussianSampler":
        raise ValueError("Expected the original posterior-mean sampler")
    pipeline = WeightSpacePipeline(model=model, **PIPELINE_CONFIG)
    spec = registered["anchor_probe"]
    selected = spec["key_index"]
    key = registered["keys"][selected]["key"]
    base = read_weight(nanbeige, key)
    native = torch.from_numpy(reference[selected].copy())
    native_fd = torch.from_numpy(control["native_qwen8_fd"][1]).flatten(1)
    native_z = control["native_qwen8_latent0"]
    arms, witnesses = {}, {}
    inputs = []
    for label, value in (("wemm_direct", direct[selected]), ("wemm_ridge", aligned[selected])):
        other = torch.from_numpy(value.copy())
        inputs.extend(((label, other, None), (f"{label}_encode__native_decode", other, native),
                       (f"native_encode__{label}_decode", native, other)))
    inputs.append(("fit_mean", torch.from_numpy(mean.copy()), None))
    inputs.append(("wemm_ridge_wrong_key", torch.from_numpy(aligned[spec["wrong_key_index"]].copy()), None))
    for label, encoder, decoder in inputs:
        result, raw = score_arm(pipeline, base, key, encoder, spec, budget, decoder)
        current_fd = torch.from_numpy(raw["fd"][1]).flatten(1)
        result["native_direction_cosines"] = torch.nn.functional.cosine_similarity(native_fd, current_fd).tolist()
        result["native_posterior_relative_l2"] = float(
            np.linalg.norm(raw["latent0"] - native_z) / np.linalg.norm(native_z)
        )
        arms[label] = result
        witnesses.update({f"{label}_{field}": value for field, value in raw.items()})
        print(f"{label}: derivative pass={result['pass']} cosine={result['native_direction_cosines']}", flush=True)

    output.mkdir(exist_ok=False)
    raw_file = output / "derivatives.npz"
    np.savez_compressed(raw_file, **witnesses)
    report = {
        "scope": "one public trained weight matrix and one registered decoder prefix, zero task roots",
        "theta_revision": registered["theta_revision"], "theta_source": head, "torch": str(torch.__version__),
        "compatibility": compatibility, "key": key, "spec": spec,
        "registered_inputs_sha256": sha256_file(REGISTRATION),
        "fit_archive_sha256": sha256_file(PAIRS), "fit_rows": fit_rows, "ridge_alpha": ALPHA,
        "embedding_comparison": embeddings, "wemm_resources": wemm_receipt,
        "historical_control_derivative_arrays_exact": exact_arrays,
        "replayed_historical_controls": control_receipt["native_direction_cosines_at_middle_epsilon"],
        "replayed_control_resources": {
            name: control_receipt[name] for name in (
                "elapsed_seconds", "sampled_peak_rss_bytes", "minimum_sampled_available_memory_bytes",
            )
        },
        "arms": arms, "derivatives_sha256": sha256_file(raw_file),
        "sampled_peak_rss_bytes": budget.peak_rss, "elapsed_seconds": time.monotonic() - start,
        "minimum_sampled_available_memory_bytes": budget.min_available,
    }
    (output / "nan_theta_wemm_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    if not all(arm["pass"] for arm in arms.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    prompts = sub.add_parser("prompts")
    prompts.add_argument("output", type=Path)
    evaluate = sub.add_parser("score")
    for name in ("theta_checkpoint", "theta_source", "nanbeige", "wemm_output", "replay", "output"):
        evaluate.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.phase == "prompts":
        prepare(args.output)
    else:
        score(args.theta_checkpoint, args.theta_source, args.nanbeige, args.wemm_output, args.replay, args.output)
