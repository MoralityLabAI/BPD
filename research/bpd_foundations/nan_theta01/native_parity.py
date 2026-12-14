"""Offline, CPU-only native Nanbeige4.3 recurrence and identity audit."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

import psutil
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from mechinterp.bpd.experiments.collatz_3050.streaming import sha256_file
from .audit_metadata import audit_header
from .cuda_guard import GPU_CAP_MIB, MAX_PROCESS_RSS_BYTES, MIN_AVAILABLE_BYTES


LOCK = Path(__file__).with_name("nanbeige43_lock.json")
SOURCE_CODE = {"configuration_nanbeige.py", "modeling_nanbeige.py"}
PROMPT = [{"role": "user", "content": "Reply with the word violet."}]


class HostBudget:
    def __init__(self, *, min_available_bytes=MIN_AVAILABLE_BYTES, max_rss_bytes=MAX_PROCESS_RSS_BYTES):
        self.process = psutil.Process()
        self.min_available = None
        self.peak_rss = 0
        self.min_available_bytes = min_available_bytes
        self.max_rss_bytes = max_rss_bytes

    def check(self):
        available = psutil.virtual_memory().available
        self.min_available = available if self.min_available is None else min(self.min_available, available)
        self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)
        if available < self.min_available_bytes or self.peak_rss > self.max_rss_bytes:
            raise RuntimeError("CPU parity audit exceeded its sampled host memory budget")


def verify_snapshot(root, lock, *, with_weights):
    for section in ("files", "weights") if with_weights else ("files",):
        for name, record in lock[section].items():
            path = root / name
            if path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
                raise ValueError(f"Pinned file mismatch: {name}")
    # Auto classes only need the two reviewed Python files in the local snapshot.
    if {p.name for p in root.glob("*.py")} != SOURCE_CODE:
        raise ValueError("Unexpected Python files in local model snapshot")


def tokenizer_inputs(tokenizer):
    inputs = {}
    for mode, enabled in (("thinking", True), ("non_thinking", False)):
        options = {"enable_thinking": enabled, "add_generation_prompt": True}
        text = tokenizer.apply_chat_template(PROMPT, tokenize=False, **options)
        ids = tokenizer.apply_chat_template(PROMPT, tokenize=True, **options)
        if ids != tokenizer(text, add_special_tokens=False).input_ids or not 2 <= len(ids) <= 128:
            raise RuntimeError("Chat template token boundary mismatch")
        inputs[mode] = {"ids": ids, "rendered": text}
    if inputs["thinking"]["ids"] == inputs["non_thinking"]["ids"]:
        raise RuntimeError("Chat template did not distinguish thinking modes")
    return inputs


def load_model(root, lock, *, fixture):
    config = AutoConfig.from_pretrained(root, trust_remote_code=True, local_files_only=True)
    if config.num_loops != 2 or config.skip_loop_final_norm or config.tie_word_embeddings:
        raise ValueError("Unexpected recurrence or tied-embedding configuration")
    config.use_cache = False
    if fixture:
        config.hidden_size = 16
        config.intermediate_size = 32
        config.num_hidden_layers = 2
        config.num_attention_heads = 4
        config.num_key_value_heads = 2
        config.head_dim = 4
        config.vocab_size = 64
        config.max_position_embeddings = 128
        config.bos_token_id, config.eos_token_id = 1, 2
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=True, attn_implementation="eager")
        return model.eval(), None

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(
            config, trust_remote_code=True, attn_implementation="eager", torch_dtype=torch.bfloat16
        ).eval()
    index = json.loads((root / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    parameters = dict(model.named_parameters())
    if set(index) != set(parameters) or set(index.values()) != set(lock["weights"]):
        raise ValueError("Native parameter inventory differs from the pinned index")
    tensors = {}
    for shard, record in lock["weights"].items():
        keys = {name for name, path in index.items() if path == shard}
        entries, _ = audit_header(root / shard, record, keys)
        for name, spec in entries.items():
            shape = tuple(spec["shape"])
            if shape != parameters[name].shape:
                raise ValueError(f"Unexpected checkpoint tensor shape: {name}")
            start, stop = spec["data_offsets"]
            tensors[name] = (shard, 8 + record["header_json_bytes"] + start, stop - start, shape)
    return model, tensors


def materialize_rotary_frequency(model, device):
    for layer in model.model.layers:
        rotary = layer.self_attn.rotary_emb
        # Match the pinned constructor's FP32 inverse frequencies. Eager forward
        # recomputes RoPE for the supplied positions, so legacy 524,288-position
        # cosine/sine grids can remain on meta in the streamed model.
        inv_freq = 1.0 / (rotary.base ** (torch.arange(0, rotary.dim, 2, dtype=torch.int64).float() / rotary.dim))
        if rotary.inv_freq.device.type != "meta" and not torch.equal(rotary.inv_freq, inv_freq):
            raise RuntimeError("Native rotary frequency differs from the bounded setup")
        rotary.inv_freq = inv_freq.to(device=device)


def stream_module_weights(groups, stack, budget, *, device, dtype, root, tensors):
    """Temporarily materialize each native module, preserving parameter identity."""
    # Bounded reads avoid materializing an entire multi-GiB mapping on Windows.
    shards = {} if tensors is None else {name: stack.enter_context((root / name).open("rb"))
                                         for name in sorted({item[0] for item in tensors.values()})}
    read_bytes = [0]

    def attach(prefix, module):
        originals = []

        def materialize(_module, _args):
            for name, parameter in module.named_parameters():
                if tensors is None:
                    source = parameter.detach()
                else:
                    shard, offset, size, shape = tensors[f"{prefix}.{name}"]
                    raw = bytearray(size)
                    handle = shards[shard]
                    handle.seek(offset)
                    if handle.readinto(raw) != size:
                        raise OSError(f"Short checkpoint tensor read: {prefix}.{name}")
                    source = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shape)
                    del raw
                    read_bytes[0] += size
                replacement = torch.nn.Parameter(source.to(device=device, dtype=dtype), requires_grad=False)
                del source
                torch.utils.swap_tensors(parameter, replacement)
                originals.append((parameter, replacement))
            budget.check()

        def restore():
            for parameter, original in originals:
                torch.utils.swap_tensors(parameter, original)
            originals.clear()

        stack.callback(restore)
        stack.callback(module.register_forward_pre_hook(materialize).remove)
        stack.callback(module.register_forward_hook(lambda *_: restore(), always_call=True).remove)

    for name, module in groups:
        attach(name, module)
    return read_bytes


def stream_modules(model, stack, budget, *, device, dtype, root, tensors):
    groups = [("model.embed_tokens", model.model.embed_tokens)]
    groups.extend((f"model.layers.{i}", layer) for i, layer in enumerate(model.model.layers))
    groups.extend((("model.norm", model.model.norm), ("lm_head", model.lm_head)))
    return stream_module_weights(groups, stack, budget, device=device, dtype=dtype, root=root, tensors=tensors)


def metrics(a, b):
    if a.shape != b.shape or not (torch.isfinite(a).all() and torch.isfinite(b).all()):
        raise ValueError("Incompatible or nonfinite complete logits")
    return {
        "shape": list(a.shape),
        "bit_exact": torch.equal(a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)),
        "max_abs": (a - b).abs().max().item(),
        "argmax_equal": torch.equal(a.argmax(-1), b.argmax(-1)),
    }


def boundary_run(model, ids, budget, patch):
    """Apply one prefix patch at the first native post-norm boundary."""
    visited = []
    positions = []
    norm_outputs = []
    delivered = []

    def layer_hook(index):
        def trace(module, args, kwargs):
            visited.append((index, id(module), id(module.self_attn.q_proj.weight)))
            budget.check()
            if index == 0:
                if norm_outputs and args[0] is not norm_outputs[0]:
                    raise RuntimeError("Pass two did not receive the patched post-norm state")
                positions.append(kwargs["position_ids"].tolist())
                mask = kwargs["attention_mask"][0, 0, :, : ids.shape[1]]
                if not torch.equal(mask < 0, torch.ones_like(mask, dtype=torch.bool).triu(1)):
                    raise RuntimeError("Unexpected eager causal mask")
                if kwargs["past_key_value"] is not None or kwargs["use_cache"]:
                    raise RuntimeError("Cache was active in the parity run")
        return trace

    def at_boundary(_module, _args, state):
        output = state
        if not norm_outputs:
            output = patch(state.clone(), 0)
            if (not isinstance(output, torch.Tensor) or output.shape != state.shape
                    or output.dtype != state.dtype or output.device != state.device
                    or not torch.isfinite(output).all()):
                raise ValueError("Patch did not preserve the native boundary tensor contract")
            last_before = state[:, -1].contiguous().view(torch.uint8)
            last_after = output[:, -1].contiguous().view(torch.uint8)
            if not torch.equal(last_before, last_after):
                raise ValueError("Patch modified the protected final position")
            delivered.append(torch.linalg.vector_norm(output[:, :-1].float() - state[:, :-1].float()).item())
        norm_outputs.append(output)
        return output

    with ExitStack() as hooks:
        for index, layer in enumerate(model.model.layers):
            hooks.callback(layer.register_forward_pre_hook(layer_hook(index), with_kwargs=True).remove)
        hooks.callback(model.model.norm.register_forward_hook(at_boundary).remove)
        logits = model(ids, use_cache=False).logits
    expected = list(range(len(model.model.layers)))
    if [event[0] for event in visited] != expected * 2 or len(norm_outputs) != 2:
        raise RuntimeError("Native model did not visit exactly two complete passes and two norms")
    if visited[:len(expected)] != visited[len(expected):] or positions != [[list(range(ids.shape[1]))]] * 2:
        raise RuntimeError("Parameter identity or token positions changed between passes")
    return logits, {"physical_layers": len(expected), "layer_visits": len(visited), "norm_visits": len(norm_outputs),
                    "same_layer_and_parameter_objects": True, "causal_mask_checked": True,
                    "position_ids_by_pass": positions, "cache_disabled": True, "delivered_prefix_l2": delivered[0],
                    "protected_final_position_bit_exact": True}


def cache_fixture(model):
    ids = torch.tensor([[1, 5, 4, 7]])
    try:
        cached = model(ids[:, :-1], use_cache=True)
        sizes = [entry[0].shape[-2] for entry in cached.past_key_values]
        next_logits = model(ids[:, -1:], past_key_values=cached.past_key_values, use_cache=True).logits
        full_logits = model(ids, use_cache=False).logits[:, -1:]
        return {"prefix_tokens": ids.shape[1] - 1, "cache_lengths_by_layer": sizes,
                "cached_vs_uncached": metrics(next_logits, full_logits)}
    except (AttributeError, IndexError, RuntimeError, TypeError, ValueError) as exc:
        return {"error": type(exc).__name__, "message": str(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--fixture", action="store_true", help="Random reduced model using the pinned upstream code")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--collatz-smoke", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--comparator", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--cuda-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (args.comparator and args.collatz_smoke is None) or (args.collatz_smoke and args.fixture):
        parser.error("Comparator requires the matched completion smoke, which uses the pretrained checkpoints")
    if args.collatz_smoke and not args.cuda_worker:
        parser.error("The matched completion smoke uses supervised CUDA BF16")
    if sys.byteorder != "little":
        raise RuntimeError("The BF16 checkpoint reader requires a little-endian host")
    started = time.monotonic()
    budget = HostBudget()
    budget.check()
    torch.set_num_threads(2)
    torch.manual_seed(18431)
    lock_file = LOCK.with_name("nanbeige42_lock.json") if args.comparator else LOCK
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    root = args.snapshot.resolve()
    verify_snapshot(root, lock, with_weights=not args.fixture)
    device = torch.device("cpu")
    if args.cuda_worker:
        import os

        if not os.environ.get("NAN_THETA01_GUARDED_GPU") or not torch.cuda.is_available():
            raise RuntimeError("CUDA requires the NAN-THETA-01 supervisor and a CUDA Torch runtime")
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(device)
        if "RTX 5080" not in props.name or not torch.cuda.is_bf16_supported():
            raise RuntimeError("CUDA device is not the expected BF16-capable RTX 5080")
        torch.cuda.set_per_process_memory_fraction(GPU_CAP_MIB * 1024**2 / props.total_memory, device)
        torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    real_inputs = None if args.collatz_smoke else tokenizer_inputs(tokenizer)
    model, tensors = load_model(root, lock, fixture=args.fixture)
    model.requires_grad_(False)
    materialize_rotary_frequency(model, device if not args.fixture else torch.device("cpu"))
    parameters = sum(p.numel() for p in model.parameters())
    if (not args.fixture and parameters != lock["parameter_count"]) or model.lm_head.weight is model.model.embed_tokens.weight:
        raise RuntimeError("Unexpected parameter count or tied input/output weights")
    rows = {"model": lock["model"], "revision": lock["revision"], "device": str(device), "fixture": args.fixture,
            "python": sys.version.split()[0], "torch": torch.__version__, "transformers": transformers.__version__,
            "parameter_count": parameters, "tokenizer_inputs": real_inputs, "checks": {}}
    with torch.inference_mode():
        dtypes = (torch.bfloat16,) if args.cuda_worker else (torch.float32, torch.bfloat16)
        for dtype in dtypes:
            with ExitStack() as stack:
                if args.fixture:
                    model.to(dtype=dtype)
                    for layer in model.model.layers:
                        layer.self_attn._init_rope()
                    materialize_rotary_frequency(model, device)
                streamed = None
                if args.cuda_worker or tensors is not None:
                    streamed = stream_modules(model, stack, budget, device=device, dtype=dtype, root=root, tensors=tensors)
                if args.collatz_smoke:
                    from .collatz_smoke import run
                    rows["collatz_smoke"] = run(model, tokenizer, device, args.collatz_smoke, budget)
                    if streamed is not None:
                        rows["streamed_checkpoint_bytes"] = {str(dtype): streamed[0]}
                    continue
                inputs = {"fixture": {"ids": [1, 5, 4, 7]}} if args.fixture else real_inputs
                result = rows["checks"][str(dtype)] = {}
                for mode, case in inputs.items():
                    ids = torch.tensor([case["ids"]], device=device)
                    baseline = model(ids, use_cache=False).logits
                    patched, trace = boundary_run(model, ids, budget, lambda state, _visit: state)
                    difference = metrics(baseline, patched)
                    if not difference["bit_exact"] or baseline.shape[-1] != model.config.vocab_size:
                        raise RuntimeError(f"Full-vocabulary identity failed for {dtype}, {mode}: {difference}")
                    result[mode] = {"identity": difference, "trace": trace}
                if args.fixture and dtype == torch.float32:
                    rows["cache_fixture"] = cache_fixture(model)
                    def perturb_prefix(state, _visit):
                        state[:, 0, 0] += 0.125
                        return state

                    changed, trace = boundary_run(model, ids, budget, perturb_prefix)
                    difference = metrics(baseline[:, -1:], changed[:, -1:])
                    if difference["bit_exact"] or not trace["delivered_prefix_l2"] > 0:
                        raise RuntimeError("Fixture prefix write did not reach the final-position output")
                    rows["delivery_fixture"] = {"final_position_logits": difference, "trace": trace}
                if streamed is not None:
                    rows.setdefault("streamed_checkpoint_bytes", {})[str(dtype)] = streamed[0]
    budget.check()
    rows["resources"] = {"elapsed_seconds": time.monotonic() - started, "sampled_peak_rss_bytes": budget.peak_rss,
                         "minimum_sampled_available_memory_bytes": budget.min_available,
                         "process_rss_cap_bytes": MAX_PROCESS_RSS_BYTES, "host_available_floor_bytes": MIN_AVAILABLE_BYTES,
                         "torch_threads": torch.get_num_threads()}
    if args.cuda_worker:
        rows["resources"].update({"gpu": props.name, "cuda_capability": list(torch.cuda.get_device_capability(device)),
                                  "cuda_runtime": torch.version.cuda, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
