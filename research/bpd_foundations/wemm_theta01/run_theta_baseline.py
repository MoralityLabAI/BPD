"""Replay Theta-1B reconstruction and refinement on one transparent fixture."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


THETA_REVISION = "c9470aa79ac184383f16e84f5997c61d884c8668"
QWEN_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
SEEDS = {"teacher": 3817, "fixture_init": 7311, "training_inputs": 971, "evaluation_inputs": 993}
DESCRIPTIONS = {
    "matched": "A fully connected classification head maps 512 real-valued features to ten class logits. "
               "Its weights were optimized with multiclass cross-entropy on labeled feature vectors.",
    "mismatched": "A two-dimensional convolutional layer detects local image edges using a shared "
                  "spatial kernel and returns a feature map with the original spatial resolution.",
}
GIB = 1024**3


class ClassificationHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(512, 10)

    def forward(self, inputs):
        return self.fc(inputs)


def normal(shape, seed):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def make_fixture():
    torch.manual_seed(SEEDS["fixture_init"])
    teacher = normal((512, 10), SEEDS["teacher"]) / 512**0.5
    model = ClassificationHead()
    inputs = normal((256, 512), SEEDS["training_inputs"])
    labels = (inputs @ teacher).argmax(dim=1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
    for _ in range(24):
        optimizer.zero_grad(set_to_none=True)
        F.cross_entropy(model(inputs), labels).backward()
        optimizer.step()
    heldout = normal((64, 512), SEEDS["evaluation_inputs"])
    return model.eval(), heldout, (heldout @ teacher).argmax(dim=1)


def qualify_cuda():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA and native BF16 support are required")
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    if free < 12 * GIB or "RTX 5080" not in props.name:
        raise RuntimeError("Expected the RTX 5080 with at least 12 GiB free")
    torch.cuda.set_per_process_memory_fraction(11 * GIB / total, device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    return device


def fit_texts(manifest):
    if manifest is None:
        return {}
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    texts = {row["id"]: row["text"] for row in rows}
    if (len(texts) != len(rows) or set(texts) & DESCRIPTIONS.keys()
            or any(not key.startswith("fit_") or not key.replace("_", "").isalnum() for key in texts)
            or "linear_classifier_head" in {row["family"] for row in rows}
            or len(set(texts.values())) != len(texts)
            or set(texts.values()) & set(DESCRIPTIONS.values())):
        raise ValueError("Duplicate fit data or fixture-family leakage")
    return texts


def qwen_descriptions(snapshot, output, verify, manifest):
    import transformers
    from transformers import AutoTokenizer
    from research.bpd_foundations.nan_theta01.native_lape import (
        QWEN_LOCK, HostBudget, load_encoder, stream_module_weights, verify_qwen,
    )
    from research.bpd_foundations.overnight3050.collect_pairs import (
        validate_qwen_tokenizer, validate_tokens,
    )

    lock = verify_qwen(snapshot) if verify else json.loads(QWEN_LOCK.read_text(encoding="utf-8"))
    if lock["revision"] != QWEN_REVISION:
        raise ValueError("Unexpected Qwen revision")
    if not verify:
        cached_verification = json.loads((snapshot / "campaign-verification.json").read_text(encoding="utf-8"))
        if cached_verification != lock:
            raise ValueError("Qwen verification receipt differs from the campaign lock")
    device = qualify_cuda()
    budget = HostBudget()
    budget.check()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, padding_side="left",
    )
    terminal = validate_qwen_tokenizer(tokenizer)
    texts = DESCRIPTIONS | fit_texts(manifest)
    inputs = tokenizer(list(texts.values()), padding=True, return_tensors="pt", truncation=False)
    validate_tokens(inputs, terminal)
    start = time.monotonic()
    model, groups, tensors = load_encoder(snapshot, device, lock)
    with torch.inference_mode(), ExitStack() as stack:
        read = stream_module_weights(groups, stack, budget, device=device, dtype=torch.bfloat16,
                                     root=snapshot, tensors=tensors)
        vectors = model(**inputs.to(device), use_cache=False).last_hidden_state[:, -1].float().cpu()
        torch.cuda.synchronize()
    if vectors.shape != (len(texts), 4096) or not torch.isfinite(vectors).all():
        raise ValueError("Malformed Qwen embedding output")
    np.savez(output / "qwen_descriptions.npz", **dict(zip(texts, vectors.numpy(), strict=True)))
    report = {
        "revision": QWEN_REVISION, "dtype": "BF16 with FP32 output storage",
        "transformers": transformers.__version__, "torch": torch.__version__,
        "texts": texts, "input_tokens": dict(zip(texts, inputs.attention_mask.sum(dim=1).tolist(), strict=True)),
        "terminal_token": terminal, "checkpoint_bytes_read": read[0],
        "whole_files_rehashed_by_worker": verify,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_host_rss_bytes": budget.peak_rss, "seconds": time.monotonic() - start,
    }
    write_report(output / "qwen_metrics.json", report)


def score(model, reference, reconstructed, inputs, labels, target_logits):
    model.load_state_dict(reconstructed)
    with torch.inference_mode():
        logits = model(inputs).float()
    originals = torch.cat([w.flatten().float() for w in reference.values()])
    estimates = torch.cat([reconstructed[k].flatten().float() for k in reference])
    rel_weight_error = ((originals - estimates).square().sum() / originals.square().sum()).item()
    function_error = ((logits - target_logits).square().sum() / target_logits.square().sum()).item()
    if not np.isfinite(rel_weight_error) or not np.isfinite(function_error):
        raise ValueError("Nonfinite reconstruction score")
    return {
        "weight_relative_squared_error": rel_weight_error,
        "functional_relative_squared_error": function_error,
        "argmax_agreement": (logits.argmax(1) == target_logits.argmax(1)).float().mean().item(),
        "teacher_top1": (logits.argmax(1) == labels).float().mean().item(),
    }


def latent_refinement(pipeline, encoded, device, steps):
    from theta.pipeline_weight_space import EncodedModel

    refined, traces = [], []
    for window, latent in zip(pipeline.prepare_state(encoded.state_dict), encoded.latents, strict=True):
        tokens, mask, positions = window.tokens.float()[None], window.mask[None], window.pos[None]
        signals = {name: signal[None] for name, signal in window.signals.items()}
        z = latent.float().detach().clone()[None].to(device).requires_grad_()
        optimizer = torch.optim.Adam([z], lr=0.05)
        trace = []
        for step in range(steps + 1):
            with torch.set_grad_enabled(step < steps):
                decoded = pipeline.model.decode(z, positions, batch_size=1, signals=signals).float()
                error = ((decoded - tokens).square() * mask).sum() / (
                    (tokens.square() * mask).sum().clamp_min(1e-12)
                )
            if not torch.isfinite(error):
                raise ValueError("Nonfinite refinement loss")
            trace.append(error.item())
            if step < steps:
                optimizer.zero_grad(set_to_none=True)
                error.backward()
                if z.grad is None or not torch.isfinite(z.grad).all():
                    raise ValueError("Invalid latent gradient")
                optimizer.step()
        refined.append(z.detach().cpu()[0])
        traces.append(trace)
    return EncodedModel(latents=refined, state_dict=encoded.state_dict), traces


def wemm_embedding(path):
    vector = np.fromfile(path, dtype="<f4")
    if vector.shape != (2048,) or not np.isfinite(vector).all() or np.linalg.norm(vector[:512]) == 0:
        raise ValueError(f"Invalid WeMM description vector: {path.name}")
    return vector


def unit_rows(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite embedding")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero norm embedding")
    return values / norms


def ridge_description(fit_wemm, fit_qwen, evaluation_wemm, alpha=0.1):
    """Fit a centered ridge map using the dual system, entirely on supplied fit rows."""
    source = unit_rows(np.asarray(fit_wemm, dtype=np.float64))
    target = unit_rows(np.asarray(fit_qwen, dtype=np.float64))
    query = unit_rows(np.asarray(evaluation_wemm, dtype=np.float64))
    if source.shape[0] != target.shape[0] or source.shape[0] < 2 or alpha <= 0:
        raise ValueError("Invalid fit set or ridge coefficient")
    source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
    centered = source - source_mean
    dual = np.linalg.solve(centered @ centered.T + alpha * np.eye(len(source)), target - target_mean)
    return unit_rows((query - source_mean) @ centered.T @ dual + target_mean).astype(np.float32)


def theta_reconstruct(checkpoint, source, descriptions, wemm_vector, manifest, output, refine_steps):
    from research.bpd_foundations.nan_theta01.native_parity import HostBudget

    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != THETA_REVISION:
        raise ValueError("Unexpected Theta source revision")
    sys.path.insert(0, str(source / "src"))
    from theta import WeightSpacePipeline

    device = qualify_cuda()
    budget = HostBudget()
    budget.check()
    pipeline = WeightSpacePipeline.from_pretrained(checkpoint, local_files_only=True, dtype=torch.bfloat16)
    pipeline.model.to(device).eval().requires_grad_(False)
    if not all(p.dtype == torch.bfloat16 for p in pipeline.model.parameters()):
        raise ValueError("Theta model was not fully converted to BF16")
    model, inputs, labels = make_fixture()
    target_logits = model(inputs).detach()
    reconstructed_model = ClassificationHead().eval()
    start = time.monotonic()
    encoded = pipeline.encode(model, batch_size=1)
    lape_rows = pipeline.lape_resolver.resolve(encoded.state_dict)
    lape_hashes = {
        key: hashlib.sha256(row.float().contiguous().numpy().tobytes()).hexdigest()
        for key, row in lape_rows.items()
    }
    latents = torch.stack(encoded.latents).float().cpu().numpy()
    if not np.isfinite(latents).all():
        raise ValueError("Nonfinite Theta posterior latents")
    np.save(output / "theta_latents.npy", latents, allow_pickle=False)
    arms = {"T0_native_lape_null_description": None}
    if descriptions:
        with np.load(descriptions, allow_pickle=False) as arrays:
            arms.update({
                "T1_native_lape_qwen_description": torch.from_numpy(arrays["matched"]),
                "mismatched_qwen_description_control": torch.from_numpy(arrays["mismatched"]),
            })
    if wemm_vector:
        vector = wemm_embedding(wemm_vector)
        arms["T2_native_lape_direct_wemm_description"] = torch.from_numpy(vector[:512].copy())
    bridge = None
    if manifest:
        if not wemm_vector or not descriptions:
            raise ValueError("Ridge comparison needs both native encoder caches")
        training = fit_texts(manifest)
        keys = list(training)
        qwen_receipt = json.loads((descriptions.parent / "qwen_metrics.json").read_text(encoding="utf-8"))
        if qwen_receipt["texts"] != DESCRIPTIONS | training:
            raise ValueError("Qwen description inputs differ from the frozen manifest")
        wemm_receipt = json.loads((wemm_vector.parent / "request.json").read_text(encoding="utf-8"))
        rendered = {case["name"]: case["prompt"] for case in wemm_receipt["cases"]}
        expected = {
            key: f"\n<|im_start|>user\n{text}<|im_end|>\n<embedding>"
            for key, text in ({"matched": DESCRIPTIONS["matched"]} | training).items()
        }
        if wemm_vector.stem != "matched" or rendered != expected:
            raise ValueError("WeMM description inputs differ from the frozen manifest")
        fit_wemm = np.stack([wemm_embedding(wemm_vector.parent / f"{key}.f32") for key in keys])
        with np.load(descriptions, allow_pickle=False) as arrays:
            fit_qwen = np.stack([arrays[key][:512] for key in keys])
            evaluation_qwen = unit_rows(arrays["matched"][None, :512])[0]
        aligned = ridge_description(fit_wemm, fit_qwen, vector[None])[0]
        arms["T3_native_lape_ridge_wemm_description"] = torch.from_numpy(aligned)
        np.save(output / "aligned_wemm_description.npy", aligned, allow_pickle=False)
        bridge = {
            "method": "centered ridge", "alpha": 0.1, "fit_rows": len(keys),
            "fit_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            "direct_to_qwen_cosine": float(unit_rows(vector[None, :512])[0] @ evaluation_qwen),
            "aligned_to_qwen_cosine": float(aligned @ evaluation_qwen),
        }
    scores = {}
    for name, description in arms.items():
        decoded = pipeline.decode(encoded, batch_size=1, description=description).state_dict
        scores[name] = score(reconstructed_model, encoded.state_dict, decoded, inputs, labels, target_logits)
        budget.check()
    traces = None
    if refine_steps:
        refined, traces = latent_refinement(pipeline, encoded, device, refine_steps)
        decoded = pipeline.decode(refined, batch_size=1).state_dict
        scores["T0_after_latent_refinement"] = score(
            reconstructed_model, encoded.state_dict, decoded, inputs, labels, target_logits,
        )
        budget.check()
    torch.cuda.synchronize()
    report = {
        "evidence": "single-root engineering development smoke", "source_revision": revision,
        "independent_fixture_roots": 1, "heldout_input_vectors": inputs.shape[0], "seeds": SEEDS,
        "source_teacher_top1": (target_logits.argmax(1) == labels).float().mean().item(),
        "lape": "official bundled native Qwen3-Embedding-8B rows for fc.weight and fc.bias",
        "lape_fp32_sha256": lape_hashes,
        "execution_dtype": "BF16", "saved_latent_dtype": str(latents.dtype),
        "latent_shape": list(latents.shape), "microbatch": 1,
        "scores": scores, "refinement_window_token_loss": traces, "bridge": bridge,
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "peak_host_rss_bytes": budget.peak_rss, "seconds_after_load": time.monotonic() - start,
    }
    if bridge:
        baseline = scores["T1_native_lape_qwen_description"]["functional_relative_squared_error"]
        for arm in ("T2_native_lape_direct_wemm_description", "T3_native_lape_ridge_wemm_description"):
            candidate = scores[arm]["functional_relative_squared_error"]
            scores[arm]["relative_functional_error_reduction_vs_T1"] = (
                (baseline - candidate) / baseline if baseline else None
            )
    write_report(output / "theta_metrics.json", report)


def write_report(path, report):
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.write_text(serialized, encoding="utf-8")
    print(serialized, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="phase", required=True)
    qwen = sub.add_parser("qwen")
    qwen.add_argument("snapshot", type=Path)
    qwen.add_argument("output", type=Path)
    qwen.add_argument("--verify", action="store_true")
    qwen.add_argument("--fit-manifest", type=Path)
    prompts = sub.add_parser("prompts")
    prompts.add_argument("output", type=Path)
    prompts.add_argument("--fit-manifest", type=Path)
    theta = sub.add_parser("theta")
    theta.add_argument("checkpoint", type=Path)
    theta.add_argument("source", type=Path)
    theta.add_argument("output", type=Path)
    theta.add_argument("--qwen-descriptions", type=Path)
    theta.add_argument("--wemm-vector", type=Path)
    theta.add_argument("--fit-manifest", type=Path)
    theta.add_argument("--refine-steps", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "prompts":
        with args.output.open("x", encoding="utf-8") as file:
            json.dump({"matched": DESCRIPTIONS["matched"]} | fit_texts(args.fit_manifest), file)
    elif args.phase == "qwen":
        args.output.mkdir(parents=True, exist_ok=False)
        qwen_descriptions(args.snapshot, args.output, args.verify, args.fit_manifest)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        theta_reconstruct(args.checkpoint, args.source, args.qwen_descriptions, args.wemm_vector,
                          args.fit_manifest, args.output, args.refine_steps)
