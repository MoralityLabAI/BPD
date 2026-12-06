"""Supervise the Stage 0 native Inkling derivative qualification."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

TARGET = "model.layers.17.self_attn.q_proj.linear"
VISITS = (17, 29, 41)
CHECKPOINT_CODE_SHA1 = "1d3757cbc2f837fa8462f9c31137e9679c4d7cb7"
SHARD = "model-00001-of-00001.safetensors"
DENSE_SHA256 = "efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5"
GIB = 1024**3


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, row):
    with path.open("x") as handle:
        json.dump(row, handle, indent=2, allow_nan=False)
        handle.write("\n")


def checkpoint_module(source):
    content = source.read_bytes()
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    if blob != CHECKPOINT_CODE_SHA1:
        raise ValueError("LoopedTransformers checkpoint loader source differs from the registered blob")
    spec = importlib.util.spec_from_file_location("lens_pinned_checkpoint", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def availability(args):
    missing = []
    facts = {"nvidia_smi": shutil.which("nvidia-smi"), "cuda_visible_devices": 0, "torch_version": None}
    try:
        import torch

        facts["torch_version"] = torch.__version__
        facts["cuda_visible_devices"] = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if facts["cuda_visible_devices"]:
            facts["device_free_bytes"], facts["device_total_bytes"] = torch.cuda.mem_get_info()
    except ImportError:
        missing.append("torch")
    try:
        import psutil

        facts["host_available_bytes"] = psutil.virtual_memory().available
    except ImportError:
        missing.append("psutil")
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            available = next((row for row in meminfo.read_text().splitlines() if row.startswith("MemAvailable:")), None)
            if available is not None:
                facts["host_available_bytes"] = int(available.split()[1]) * 1024
    scope = Path("/sys/fs/cgroup")
    if (scope / "memory.max").is_file() and (scope / "memory.current").is_file():
        ceiling = (scope / "memory.max").read_text().strip()
        if ceiling.isdecimal():
            headroom = max(0, int(ceiling) - int((scope / "memory.current").read_text()))
            facts["cgroup_memory_headroom_bytes"] = headroom
            facts["host_available_bytes"] = min(facts.get("host_available_bytes", headroom), headroom)
    try:
        facts["transformers_version"] = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        facts["transformers_version"] = None
    if facts["transformers_version"] != "5.24.0":
        missing.append("Transformers 5.24.0")
    if not facts["nvidia_smi"]:
        missing.append("nvidia-smi")
    if not facts["cuda_visible_devices"] or facts.get("device_free_bytes", 0) < 14 * GIB:
        missing.append("CUDA with at least 14 GiB free under the TRN08 starting threshold")
    if facts.get("host_available_bytes", 0) < 8 * GIB:
        missing.append("at least 8 GiB starting host RAM under the TRN08 threshold")
    if facts.get("host_available_bytes", 0) == 0:
        facts["host_ram_measurement_available"] = False
    for package in ("safetensors", "tokenizers", "accelerate"):
        if importlib.util.find_spec(package) is None:
            missing.append(package)
    metadata = args.metadata or args.snapshot
    paths = {"checkpoint_loader": args.checkpoint_source, "packed_shard": args.weights,
             "dense_snapshot_weights": args.snapshot / "model.safetensors" if args.snapshot else None,
             "tokenizer": metadata / "tokenizer.json" if metadata else None,
             "dense_config": args.snapshot / "config.json" if args.snapshot else None}
    for name, path in paths.items():
        if path is None or not path.is_file():
            missing.append(name)
    facts["local_files_present"] = {k: bool(v and v.is_file()) for k, v in paths.items()}
    return facts, missing


def worker(args, receipt):
    import torch
    import torch.nn.functional as F
    from tokenizers import Tokenizer
    from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop

    from phase2.trn08_direct_weights import DirectWeights

    ck = checkpoint_module(args.checkpoint_source)
    metadata = args.metadata or args.snapshot
    receipt["checkpoint"] = ck.verify_metadata(metadata)
    if (digest(args.weights) != ck.FILE_HASHES[ck.WEIGHTS]
            or digest(args.snapshot / "model.safetensors") != DENSE_SHA256):
        raise ValueError("native shard or lifted dense snapshot has an unexpected digest")
    receipt["packed_sha256"] = ck.FILE_HASHES[ck.WEIGHTS]
    receipt["dense_sha256"] = DENSE_SHA256
    torch.set_num_threads(4)
    torch.manual_seed(170941)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    free, total = torch.cuda.mem_get_info()
    if free < 14 * GIB:
        raise RuntimeError("native worker no longer has the registered GPU headroom")
    torch.cuda.set_per_process_memory_fraction(12 * GIB / total)
    torch.cuda.reset_peak_memory_stats()
    receipt["cuda_allocator_cap_bytes"] = 12 * GIB
    receipt["rng_seed"] = 170941
    heartbeat = args.out / "heartbeat.json"

    def beat(stage):
        tmp = heartbeat.with_suffix(".tmp")
        tmp.write_text(json.dumps({"stage": stage, "cuda_allocated": torch.cuda.memory_allocated(),
                                   "cuda_reserved": torch.cuda.memory_reserved()}))
        tmp.replace(heartbeat)

    def state_hash(value):
        if isinstance(value, torch.Tensor):
            x = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu()
            return (str(value.dtype), tuple(value.shape), hashlib.sha256(x.numpy().tobytes()).hexdigest())
        if isinstance(value, (tuple, list)):
            return tuple(map(state_hash, value))
        if isinstance(value, dict):
            return {k: state_hash(v) for k, v in value.items()}
        if value is None or isinstance(value, (int, bool, str, float)):
            return value
        raise ValueError(f"unrecognized native replay state {type(value).__name__}")

    tok = Tokenizer.from_file(str(metadata / "tokenizer.json"))
    question = "The letter after A is"
    input_ids = tok.encode(question, add_special_tokens=False).ids
    complete = tok.encode(question + " B", add_special_tokens=False).ids
    if complete[:-1] != input_ids or len(input_ids) > 16:
        raise ValueError("engineering target is not one in-context token")
    ids = torch.tensor([input_ids], device="cuda")
    gold = torch.tensor([complete[-1]], device="cuda")
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}
    vocab = receipt["checkpoint"]["unpadded_vocab_size"]
    beat("loading_native_checkpoint")
    with DirectWeights(args.weights) as weights:
        model, packed = ck.load_model(args.snapshot, weights, "cuda")
        if packed != 176:
            raise ValueError("packed expert key count mismatch")
        model.requires_grad_(False)
        projection = model.get_submodule(TARGET)
        physical_layer = model.model.layers[17]
        a = torch.nn.Parameter(torch.randn((4, projection.in_features), device="cuda") * 0.01)
        b = torch.nn.Parameter(torch.zeros((projection.out_features, 4), device="cuda"))
        leaves = (a, b)
        receipt["target"] = TARGET
        receipt["visits"] = VISITS
        receipt["rank"] = 4
        receipt["forwards"] = []
        receipt["backward_calls"] = 0
        deltas, packed_pair, boundaries = [], [], []
        capture_expert = False

        def add_adapter(_module, inp, out):
            delta = F.linear(F.linear(inp[0].float(), a), b).to(out.dtype)
            deltas.append(delta)
            return out + delta

        def observe_expert(_module, inp, out):
            if capture_expert and not packed_pair:
                packed_pair.extend((inp[0], out))

        def observe_boundary(_module, inp, kw):
            if kw.get("cache") is not None:
                raise ValueError("qualification requires cache-free native boundaries")
            boundaries.append(state_hash((inp, kw)))

        def forward(label):
            beat(label)
            deltas.clear()
            packed_pair.clear()
            boundaries.clear()
            logits = model(**batch).logits[:, -1, :vocab].float()
            receipt["forwards"].append(label)
            return logits

        def backward(loss, inputs, **kwargs):
            receipt["backward_calls"] += 1
            return torch.autograd.grad(loss, inputs, **kwargs)

        def compare(left, right, atol, rtol, label):
            error = float((left.detach() - right.detach()).abs().max())
            receipt[label] = error
            torch.testing.assert_close(left, right, atol=atol, rtol=rtol)

        with torch.no_grad():
            base = forward("reference_full_head")
            trunk = model.model(**batch).last_hidden_state[:, -1]
            direct = model.logit_softcap(model.lm_head(trunk).float())[:, :vocab]
            receipt["forwards"].append("reference_direct_head")
            compare(base, direct, 1e-5, 0, "full_head_max_error")
        hooks = [projection.register_forward_hook(add_adapter),
                 physical_layer.mlp.experts.register_forward_hook(observe_expert),
                 physical_layer.register_forward_pre_hook(observe_boundary, with_kwargs=True)]
        originals = []
        try:
            capture_expert = True
            full = forward("full_tape")
            compare(base, full, 1e-5, 0, "zero_adapter_head_max_error")
            if len(deltas) != len(boundaries) or len(boundaries) != len(VISITS) or len(packed_pair) != 2:
                raise ValueError("unexpected shared projection visit geometry")
            reference_states = list(boundaries)
            term = F.cross_entropy(full, gold)
            inp, out = packed_pair
            (cotangent,) = backward(term, out, retain_graph=True)
            (expert_grad,) = backward(out, inp, grad_outputs=cotangent, retain_graph=True)
            receipt["packed_input_vjp_norm"] = float(expert_grad.float().norm())
            if not 0 < receipt["packed_input_vjp_norm"] < float("inf"):
                raise ValueError("frozen packed expert has no finite input VJP")
            grad_a, grad_b, *visit_grads = backward(term, (*leaves, *deltas))
            receipt["full_tape_grad_norms"] = [float(x.norm()) for x in (grad_a, grad_b)]
            receipt["visit_output_cotangent_norms"] = [float(x.float().norm()) for x in visit_grads]
            if (not 0 < receipt["full_tape_grad_norms"][1] < float("inf")
                    or not all(0 < x < float("inf") for x in receipt["visit_output_cotangent_norms"])):
                raise ValueError("shared adapter or a native visit lacks finite gradient support")
            capture_expert = False
            del inp, out, cotangent, expert_grad, visit_grads, term
            replay_checks = []

            def wrap(original, observed):
                def wrapped(*pos, **kw):
                    saved = []

                    def primal(*pos, **kw):
                        state = state_hash((pos, kw)) if observed else None
                        result = original(*pos, **kw)
                        if observed:
                            phase = (state, state_hash(result))
                            if saved and saved[0] != phase:
                                raise ValueError("native boundary or replay output changed")
                            if saved:
                                replay_checks.append(True)
                            else:
                                saved.append(phase)
                        return result

                    with set_checkpoint_early_stop(False):
                        return checkpoint(primal, *pos, use_reentrant=False, preserve_rng_state=True, **kw)

                return wrapped

            for layer in model.model.layers:
                original = layer.forward
                originals.append((layer, original))
                layer.forward = wrap(original, layer is physical_layer)
            ck_logits = forward("checkpointed_tape")
            if boundaries != reference_states:
                raise ValueError("full-sequence native boundaries differ on checkpointed forward")
            compare(full, ck_logits, 1e-5, 0, "checkpoint_full_head_max_error")
            ck_grads = backward(F.cross_entropy(ck_logits, gold), leaves)
            for index, (exact, replay) in enumerate(zip((grad_a, grad_b), ck_grads, strict=True)):
                compare(exact, replay, 2e-5, 0.02, f"checkpoint_grad_{index}_max_error")
            receipt["confirmed_visit_replays"] = len(replay_checks)
            if len(replay_checks) != len(VISITS):
                raise ValueError("missing addressed replay at a shared visit")
            for layer, original in originals:
                layer.forward = original
            originals.clear()

            baseline_a, baseline = a.detach().clone(), b.detach().clone()
            direction = grad_b / grad_b.norm()
            analytical = float((direction * grad_b).sum())
            rng_cpu, rng_gpu = torch.get_rng_state(), torch.cuda.get_rng_state_all()
            receipt["finite_differences"] = []
            for radius in (0.03125, 0.0625, 0.125):
                try:
                    with torch.no_grad():
                        b.copy_(baseline + radius * direction)
                        up = float(F.cross_entropy(forward("finite_plus"), gold))
                        b.copy_(baseline - radius * direction)
                        down = float(F.cross_entropy(forward("finite_minus"), gold))
                    estimate = (up - down) / (2 * radius)
                    receipt["finite_differences"].append({"leaf_radius": radius,
                        "physical_delta_norm": radius * float((direction @ a.detach()).norm()),
                        "central_difference": estimate, "analytic": analytical,
                        "resolved": abs(up - down) > 2e-5,
                        "within_tolerance": abs(estimate - analytical) <= 0.25 * analytical})
                finally:
                    with torch.no_grad():
                        b.copy_(baseline)
                    torch.set_rng_state(rng_cpu)
                    torch.cuda.set_rng_state_all(rng_gpu)
                    if (not torch.equal(a, baseline_a) or not torch.equal(b, baseline)
                            or not torch.equal(torch.get_rng_state(), rng_cpu) or not all(
                                torch.equal(x, y) for x, y in zip(torch.cuda.get_rng_state_all(), rng_gpu, strict=True)
                            )):
                        raise ValueError("finite-difference rollback failed")
            receipt["rollback"] = "adapter and CPU/CUDA RNG restored exactly; cache disabled; no optimizer used"
            if sum(x["resolved"] and x["within_tolerance"] for x in receipt["finite_differences"]) < 2:
                raise ValueError("finite-difference ladder did not resolve two agreeing native points")
        finally:
            for hook in hooks:
                hook.remove()
            for layer, original in originals:
                layer.forward = original
            receipt["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
            receipt["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint-source", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--metadata", type=Path, help="official metadata and tokenizer directory if separate")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    args.out = args.out.resolve()
    receipt_file = args.out / "qualification.json"
    if args.worker:
        if os.environ.get("LENS_CAT_NATIVE_SUPERVISED") != str(args.out):
            parser.error("the qualification worker requires the TRN08 supervisor")
        started = time.monotonic()
        receipt = {"status": "failed", "phase": "native_backward"}
        try:
            worker(args, receipt)
        except (RuntimeError, OSError, ValueError, TypeError, AssertionError) as exc:
            receipt.update(error_type=type(exc).__name__, error=str(exc))
        else:
            receipt["status"] = "qualified"
        receipt["runtime_seconds"] = time.monotonic() - started
        write(receipt_file, receipt)
        return 0 if receipt["status"] == "qualified" else 2
    args.out.mkdir(parents=True, exist_ok=False)
    facts, missing = availability(args)
    if missing:
        write(receipt_file, {"status": "blocked", "phase": "native_backward", "resources": facts, "missing": missing,
                             "native_forwards": 0, "native_backwards": 0, "native_peak_memory": None})
        print("Native qualification blocked: " + ", ".join(missing))
        return 2
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               LENS_CAT_NATIVE_SUPERVISED=str(args.out))
    command = [sys.executable, str(Path(__file__).with_name("trn08_supervisor.py")),
               "--out", str(args.out / "supervisor.jsonl"), "--heartbeat", str(args.out / "heartbeat.json"), "--",
               sys.executable, "-m", "phase2.lens_native_qualify", "--worker", "--out", str(args.out),
               "--checkpoint-source", str(args.checkpoint_source.resolve()), "--weights", str(args.weights.resolve()),
               "--snapshot", str(args.snapshot.resolve())]
    if args.metadata:
        command.extend(("--metadata", str(args.metadata.resolve())))
    result = subprocess.run(command, env=env, check=False)
    if not receipt_file.exists():
        write(receipt_file, {"phase": "native_backward", "status": "failed", "supervisor_exit": result.returncode})
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
