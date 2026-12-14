"""Measure fit-only headroom at the pretrained Nanbeige recurrent boundary."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from research.bpd_foundations.nan_theta01.cuda_guard import GPU_CAP_MIB
from research.bpd_foundations.nan_theta01.native_parity import (
    HostBudget, LOCK, load_model, materialize_rotary_frequency, stream_modules, verify_snapshot,
)
from research.bpd_foundations.wemm_theta01.prepare_nan_native_feedback import LAYER, WINDOW_ROWS, prompts
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_gsf_feedback import spherical_write
from research.bpd_foundations.wemm_theta01.run_nan_native_feedback import capture_native, load_preparation, native_inputs
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file


FRACTIONS = (0.03, 0.12, 0.24, 0.36)
RADIUS_TOLERANCE = 0.005
CHORD_TOLERANCE = 0.03
NAMESPACE = "BPD/nan43/native-first-boundary-fit/v1"


def format_chat_roster(snapshot, rows):
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    for row in rows:
        message = "Reply with exactly one letter. A means yes and B means no. " + row["question"]
        row["prompt"] = tokenizer.apply_chat_template(
            [{"role": "user", "content": message}], add_generation_prompt=True, tokenize=False, enable_thinking=False,
        )
    return rows


def calibration_roster(snapshot):
    earlier = [row["question"] for group in prompts().values() for row in group]
    rows = prompts(NAMESPACE, {"calibration": 24}, earlier)["calibration"]
    return format_chat_roster(snapshot, rows)


def measure_logits(logits, labels, choices, initial_correct):
    choice_logits = logits[:, choices]
    correct = choice_logits.argmax(-1) == labels
    return {"correct_ab": int(correct.sum()), "clean_correct_broken": int((initial_correct & ~correct).sum()),
            "clean_wrong_improved": int((~initial_correct & correct).sum()),
            "full_head_exact_token_correct": int((logits.argmax(-1) == choices[labels]).sum())}


@torch.no_grad()
def assay(model, tensors, budget, snapshot, ids, attention, device, original_weights, rows, choices, out):
    visits, _, native, captured_bytes = capture_native(model, snapshot, tensors, budget, ids, attention, device)
    layer = model.model.layers[LAYER]
    hidden, kwargs, first_raw = visits[0]
    u, s, vt = torch.linalg.svd(original_weights.double(), full_matrices=False)
    damaged_w = (original_weights - 2 * ((u[:, :2] * s[:2]) @ vt[:2]).float()).to(device, dtype=torch.bfloat16)

    def replace_value_rows(_module, inp, result):
        return torch.cat((F.linear(inp[0], damaged_w), result[..., WINDOW_ROWS:]), dim=-1)

    with ExitStack() as stack:
        read = stream_modules(model, stack, budget, device=device, dtype=torch.bfloat16, root=snapshot, tensors=tensors)
        with layer.self_attn.v_proj.register_forward_hook(replace_value_rows):
            damaged = layer(hidden, **kwargs)[0]
        first = model.model.norm(first_raw)
        original = first[:, -1].float()
        direction = model.model.norm(damaged[:, -1]).float() - original
        labels = torch.tensor([row["target"] for row in rows], device=device)
        initial_correct = native[:, choices].argmax(-1) == labels

        def resume(state):
            out = model.model(inputs_embeds=state, attention_mask=attention, use_cache=False).last_hidden_state
            return model.lm_head(out[:, -1:]).float()[:, 0]

        loops = model.config.num_loops
        model.config.num_loops = 1
        try:
            resumed = resume(first)
            if not torch.equal(resumed, native):
                maximum = float((resumed - native).abs().max())
                raise ValueError(f"Unedited BF16 recurrent boundary replay differs by {maximum}")
            records = {"native": measure_logits(native, labels, choices, initial_correct)}
            values = {"labels": labels.cpu().numpy(), "native_ab": native[:, choices].cpu().numpy(),
                      "native_top": native.argmax(-1).cpu().numpy(), "original_boundary": original.cpu().numpy()}
            eligible = None
            radius = original.double().norm(dim=-1)
            for fraction in FRACTIONS:
                desired = radius * fraction
                site = spherical_write(original, direction, desired).bfloat16()
                altered = torch.cat((first[:, :-1], site[:, None]), 1)
                if not torch.equal(altered[:, :-1], first[:, :-1]):
                    raise ValueError("Boundary lesion modified an untouched input position")
                logits = resume(altered)
                actual = (site.double() - original.double()).norm(dim=-1)
                relative_chord = float((actual / desired - 1).abs().max())
                relative_radius = float((site.double().norm(dim=-1) / radius - 1).abs().max())
                key = str(fraction)
                metrics = measure_logits(logits, labels, choices, initial_correct)
                passes = (metrics["clean_correct_broken"] >= 3 and relative_chord <= CHORD_TOLERANCE
                          and relative_radius <= RADIUS_TOLERANCE)
                records[key] = {**metrics, "max_relative_chord_error": relative_chord,
                                "max_relative_radius_error": relative_radius, "eligible": passes}
                values[f"{key}_site"] = site.float().cpu().numpy()
                values[f"{key}_ab"] = logits[:, choices].cpu().numpy()
                values[f"{key}_top"] = logits.argmax(-1).cpu().numpy()
                if passes and eligible is None:
                    eligible = fraction
                print(f"Boundary chord fraction {fraction}: {records[key]}", flush=True)
        finally:
            model.config.num_loops = loops
    path = out / "boundary_calibration.npz"
    np.savez_compressed(path, **values)
    return records, eligible, captured_bytes + read[0], sha256_file(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "preparation", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("NAN_NATIVE_GUARDED_GPU") != "1":
        parser.error("Run using the native GPU supervisor")
    args.out.mkdir()
    budget = HostBudget()
    budget.check()
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    cap = GPU_CAP_MIB * 2**20 / torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(cap, device)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    verify_snapshot(args.snapshot, lock, with_weights=True)
    rows = calibration_roster(args.snapshot)
    ids, attention, choices = native_inputs(
        args.snapshot, rows, device, answers=("A", "B"), contextual_choices=True,
    )
    _, basis_path, preparation = load_preparation(args.preparation)
    with np.load(basis_path, allow_pickle=False) as raw:
        original_weights = torch.from_numpy(raw["clean"].copy())
    model, tensors = load_model(args.snapshot, lock, fixture=False)
    model.requires_grad_(False)
    materialize_rotary_frequency(model, device)
    records, selected, streamed, raw_sha = assay(
        model, tensors, budget, args.snapshot, ids, attention, device, original_weights, rows, choices, args.out,
    )
    write_json(args.out / "metrics.json", {
        "scope": "fit-only recurrent-boundary headroom", "preparation_sha256": preparation["bases_sha256"],
        "native_first_boundary_replay_full_logits_bitwise": True, "choice_ids": choices.cpu().tolist(),
        "roster": rows, "doses": records, "selected_chord_fraction": selected,
        "raw_sha256": raw_sha, "streamed_bytes": streamed,
        "max_torch_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "sampled_host_rss_bytes": budget.peak_rss, "torch": str(torch.__version__),
        "elapsed_seconds": time.monotonic() - started,
    })


if __name__ == "__main__":
    main()
