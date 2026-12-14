"""Replay the native Nanbeige tail and test matched last-position feedback."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F
from transformers import AutoTokenizer

from research.bpd_foundations.nan_theta01.cuda_guard import GPU_CAP_MIB
from research.bpd_foundations.nan_theta01.native_parity import (
    HostBudget, LOCK, load_model, materialize_rotary_frequency, stream_modules, verify_snapshot,
)
from research.bpd_foundations.wemm_theta01 import run_gsf_feedback as gsf
from research.bpd_foundations.wemm_theta01.prepare_nan_native_feedback import COUNTS, LAYER, WINDOW_ROWS, prompts
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_gsf_clean_feedback import kl_loss
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import update


ARMS = {
    "wemm_clean": ("wemm", "clean"), "wemm_task": ("wemm", None),
    "wemm_rotate_a": ("wemm", "rotate_a"), "wemm_rotate_b": ("wemm", "rotate_b"),
    "direct_clean": (None, "clean"), "direct_task": (None, None),
    "qwen_clean": ("qwen", "clean"), "wrong_clean": ("wrong", "clean"),
}
CHORD_FRACTION = 0.03
TAIL_ATOL = 2e-5
MIN_CHOICE_PARITY = 0.95


def load_preparation(path):
    receipt = json.loads((path / "preparation.json").read_text(encoding="utf-8"))
    prompt_file, basis_file = path / "prompts.json", path / "bases.npz"
    if (sha256_file(prompt_file) != receipt["prompts_sha256"]
            or sha256_file(basis_file) != receipt["bases_sha256"]
            or json.loads(prompt_file.read_text(encoding="utf-8")) != prompts()):
        raise ValueError("Prompt roster or Theta bases differ from the frozen preparation")
    return prompts(), basis_file, receipt


def native_inputs(snapshot, records, device, answers=(" A", " B"), *, contextual_choices=False):
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, padding_side="left",
    )
    choices = tuple(tuple(tokenizer.encode(x, add_special_tokens=False)) for x in answers)
    expected = None if contextual_choices else choices
    for row in records:
        prompt = row["prompt"]
        before = tokenizer.encode(prompt, add_special_tokens=False)
        suffixes = []
        for text in answers:
            after = tokenizer.encode(prompt + text, add_special_tokens=False)
            if after[:-1] != before or len(after) != len(before) + 1:
                raise ValueError("An answer retokenizes part of its prompt")
            if contextual_choices and tokenizer.decode(after) != tokenizer.decode(before) + text:
                raise ValueError("An answer token changes the decoded response text")
            suffixes.append((after[-1],))
        if expected is None:
            expected = tuple(suffixes)
        elif expected != tuple(suffixes):
            raise ValueError("Native answer token IDs differ across tokenization contexts")
    (a,), (b,) = expected
    if a == b:
        raise ValueError("Native answer choices share a token")
    batch = tokenizer([row["prompt"] for row in records], add_special_tokens=False, padding=True, return_tensors="pt")
    return batch["input_ids"].to(device), batch["attention_mask"].to(device), torch.tensor((a, b), device=device)


@torch.no_grad()
def trace_native(model, ids, mask, *, check_head=True):
    layer = model.model.layers[LAYER]
    visits = []

    def collect(_layer, args, kwargs, result):
        visits.append((args[0], kwargs.copy(), result[0]))

    if check_head:
        smoke = {"input_ids": ids[:2], "attention_mask": mask[:2], "use_cache": False}
        direct = model(**smoke).logits
        cut = model.model(**smoke).last_hidden_state
        replay = model.lm_head(cut).float()
        if not torch.equal(direct, replay):
            raise ValueError("Native model and explicitly sliced head differ on full BF16 smoke logits")
    with layer.register_forward_hook(collect, with_kwargs=True):
        output = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    if len(visits) != 2:
        raise ValueError("The shared native layer did not run once per visit")
    native_logits = model.lm_head(output[:, -1:]).float()[:, 0]
    return visits, output[:, -1:].contiguous(), native_logits


@torch.no_grad()
def capture_native(model, snapshot, tensors, budget, ids, mask, device):
    with ExitStack() as stack:
        read = stream_modules(model, stack, budget, device=device, dtype=torch.bfloat16, root=snapshot, tensors=tensors)
        visits, last_hidden, native_logits = trace_native(model, ids, mask)
    return visits, last_hidden, native_logits, read[0]


def materialize_weights(model, snapshot, tensors, budget, device, prefixes):
    with ExitStack() as stack:
        shards = {key: stack.enter_context((snapshot / key).open("rb"))
                  for key in {item[0] for item in tensors.values()}}
        for name, parameter in model.named_parameters():
            if not name.startswith(prefixes):
                continue
            file, offset, size, shape = tensors[name]
            shards[file].seek(offset)
            buffer = bytearray(size)
            if shards[file].readinto(buffer) != size:
                raise ValueError(f"Short bounded tail read for {name}")
            native = torch.frombuffer(buffer, dtype=torch.bfloat16).reshape(shape).to(device)
            torch.utils.swap_tensors(parameter, torch.nn.Parameter(native, requires_grad=False))
            budget.check()


def subset_trace(trace, indices):
    hidden, kwargs, clean_site = trace
    subset = {name: value[indices] if torch.is_tensor(value) and value.ndim > 1 and value.shape[0] == len(hidden)
              else value for name, value in kwargs.items()}
    return hidden[indices], subset, clean_site[indices]


def block(layer, trace, weight):
    hidden, kwargs, _ = trace
    fixed = layer.self_attn.v_proj.weight
    w = torch.cat((weight, fixed[WINDOW_ROWS:]), dim=0)
    return functional_call(layer, {"self_attn.v_proj.weight": w}, (hidden,), kwargs)[0][:, -1]


def damage_state(layer, trace, window):
    u, s, vt = torch.linalg.svd(window.double(), full_matrices=False)
    ill = window - 2 * ((u[:, :2] * s[:2]) @ vt[:2]).to(window.dtype)
    clean = trace[2]
    distorted = block(layer, trace, ill)
    dose = clean.double().norm(dim=-1) * CHORD_FRACTION
    state = gsf.spherical_write(clean, distorted - clean, dose)
    return ill, distorted, state, dose


def distance_report(reference, state, dose):
    actual = (state.double() - reference.double()).norm(dim=-1)
    norm = state.double().norm(dim=-1)
    error = float((actual / dose - 1).abs().max())
    radius = float((norm / reference.double().norm(dim=-1) - 1).abs().max())
    if max(error, radius) > gsf.PHYSICAL_TOLERANCE:
        raise ValueError("Native state write failed its matched chord or radius")
    return {"max_relative_chord_error": error, "max_relative_radius_error": radius}


def teachers(head, task):
    clean = head.log_softmax(-1).detach()
    result = {"clean": clean}
    for name, offset in (("rotate_a", 1), ("rotate_b", 5)):
        perm = torch.arange(len(task), device=head.device)
        for index in range(2):
            cases = torch.where(task == index)[0]
            perm[cases] = cases.roll(offset)
        if (perm == torch.arange(len(task), device=head.device)).any():
            raise ValueError("A rotated teacher kept its original prompt")
        result[name] = clean[perm]
    return result


def arm_feedback(layer, norm, answer_head, trace, distorted, damaged, chord, labels, teacher, variable):
    parameter = variable.detach().requires_grad_(True)
    delta = block(layer, trace, parameter) - distorted
    state = gsf.spherical_write(damaged, delta, chord)
    logits = F.linear(norm(state), answer_head)
    loss = (F.cross_entropy(logits, labels) if teacher is None
            else F.kl_div(logits.log_softmax(-1), teacher, log_target=True, reduction="batchmean"))
    gradient, = torch.autograd.grad(loss, parameter)
    return gradient, float(loss.detach())


def readout(head, norm, site, labels, choices, clean_choices, damaged_choices):
    full = head(norm(site)).float()
    logits = full[:, choices]
    clean = clean_choices.argmax(-1) == labels
    damaged = damaged_choices.argmax(-1) == labels
    current = logits.argmax(-1) == labels
    full_choice = full.gather(1, choices[labels, None]).squeeze(1)
    data = {"choices": logits.detach().cpu().numpy(),
            "native_top": full.argmax(-1).cpu().numpy(), "answer_rank": ((full > full_choice[:, None]).sum(1) + 1).cpu().numpy()}
    health = {"correct": int(current.sum()), "retained_initially_correct": int((clean & current).sum()),
              "recovered": int((clean & ~damaged & current).sum()),
              "corrupted": int((clean & damaged & ~current).sum()),
              "full_head_exact_token_correct": int((full.argmax(-1) == choices[labels]).sum()),
              "kl_to_clean_ab": float(F.kl_div(logits.double().log_softmax(-1), clean_choices.double().log_softmax(-1),
                                                 log_target=True, reduction="batchmean")),
              "full_head_sha256": hashlib.sha256(full.detach().cpu().contiguous().numpy().tobytes()).hexdigest()}
    return health, data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--preparation", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("NAN_NATIVE_GUARDED_GPU") != "1":
        parser.error("Run using the native GPU supervisor")
    args.out.mkdir()
    budget = HostBudget()
    budget.check()
    started = time.monotonic()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    cap = GPU_CAP_MIB * 2**20 / torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(cap, device)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    verify_snapshot(args.snapshot, lock, with_weights=True)
    roster, basis_file, preparation = load_preparation(args.preparation)
    ordered = [*roster["fit"], *roster["development"]]
    ids, attention, choices = native_inputs(args.snapshot, ordered, device)
    labels = torch.tensor([row["target"] for row in ordered], device=device)
    tasks = torch.tensor([0 if row["task"]=="compare" else 1 for row in ordered], device=device)
    model, tensors = load_model(args.snapshot, lock, fixture=False)
    model.requires_grad_(False)
    materialize_rotary_frequency(model, device)
    visits, final_state, native_logits, streamed = capture_native(model, args.snapshot, tensors, budget, ids, attention, device)
    materialize_weights(model, args.snapshot, tensors, budget, device,
                        (f"model.layers.{LAYER}.", "model.norm.", "lm_head."))
    layer, norm, head = model.model.layers[LAYER], model.model.norm, model.lm_head
    del model
    hidden, kwargs, native_layer = visits[-1]
    with torch.no_grad():
        staged = layer(hidden, **kwargs)[0]
        staged_norm = norm(staged)[:, -1:]
        if not (torch.equal(staged, native_layer) and torch.equal(staged_norm, final_state)
                and torch.equal(head(staged_norm).float()[:, 0], native_logits)):
            raise ValueError("BF16 staged tail differs from the complete model on full normalized states or heads")
    layer.float()
    norm.float()
    head.float()
    kwargs = {name: value.float() if torch.is_tensor(value) and torch.is_floating_point(value) else value
              for name, value in kwargs.items()}
    trace = (hidden.float(), kwargs, None)
    with torch.no_grad():
        clean = layer(trace[0], **kwargs)[0][:, -1]
        clean_full = head(norm(clean))
        clean_choices = clean_full[:, choices]
        native_choices = native_logits[:, choices]
        choice_parity = float((clean_choices.argmax(-1) == native_choices.argmax(-1)).float().mean())
        parity = {"choice_agreement": choice_parity, "full_logit_max_abs": float((native_logits-clean_full).abs().max()),
                  "ab_logit_max_abs": float((native_choices-clean_choices).abs().max())}
        if choice_parity < MIN_CHOICE_PARITY:
            raise ValueError(f"FP32 tail and native BF16 choices agree in only {choice_parity:.3f} of prompts")
        trace = (trace[0], kwargs, clean)
        del clean_full, native_logits
    with np.load(basis_file, allow_pickle=False) as archive:
        clean_weight = torch.from_numpy(archive["clean"].copy()).to(device)
        bases = {key: torch.from_numpy(archive[key].copy()).to(device) for key in ("qwen", "wemm", "wrong")}
    if not torch.equal(layer.self_attn.v_proj.weight[:WINDOW_ROWS], clean_weight):
        raise ValueError("Resident native tail weight does not equal the verified first V-projection rows")
    with torch.no_grad():
        bad, distorted, damaged, dose = damage_state(layer, trace, clean_weight)
        damaged_choices = F.linear(norm(damaged), head.weight[choices])
        known = gsf.spherical_write(damaged, clean-damaged, dose)
        inverse_error = float((head(norm(known)) - head(norm(clean))).abs().max())
        if inverse_error > TAIL_ATOL:
            raise ValueError(f"Known inverse violated full-head parity: {inverse_error}")

    fit = slice(0, COUNTS["fit"])
    dev = slice(COUNTS["fit"], None)
    answer_head = head.weight[choices]
    teacher_targets = teachers(clean_choices[fit], tasks[fit])
    fit_trace = subset_trace(trace, fit)
    actual_weight_dose = float(clean_weight.double().norm()) * 0.01
    start = torch.randn(clean_weight.shape, generator=torch.Generator().manual_seed(5297))
    initial = bad + start.to(device) * (actual_weight_dose / start.norm())
    proposals = {"initial": initial}
    steps = {}
    for arm, (basis, teacher) in ARMS.items():
        selected = bases[basis] if basis is not None else None
        fit_teacher = teacher_targets[teacher] if teacher is not None else None
        current = initial
        round_results = []
        for i in range(3):
            budget.check()
            gradient, loss = arm_feedback(layer, norm, answer_head, fit_trace, distorted[fit], damaged[fit],
                                          dose[fit], labels[fit], fit_teacher, current)
            stepped, actual, projected = update(current, gradient, selected, actual_weight_dose)
            round_results.append({"step": i+1, "loss_before": loss, "actual_weight_dose": actual,
                                  "gradient_in_subspace_norm": projected})
            current = stepped
        proposals[arm] = current
        steps[arm] = {"objective": "ab_kl" if fit_teacher is not None else "ab_nll", "steps": round_results}
        print(f"{arm} finished native feedback", flush=True)
    raw = {"labels": labels[dev].cpu().numpy(), "choice_token_ids": choices.cpu().numpy(),
           "dose": dose[dev].cpu().numpy(), "native_bf16_choices": native_choices[dev].cpu().numpy()}
    result = {}
    with torch.no_grad():
        dev_trace = subset_trace(trace, dev)
        states = {"clean": clean[dev], "lesion": damaged[dev], "known_inverse": known[dev]}
        for name, proposal in proposals.items():
            shift = block(layer, dev_trace, proposal) - distorted[dev]
            states[name] = gsf.spherical_write(damaged[dev], shift, dose[dev])
        for name, site in states.items():
            summary, arrays = readout(head, norm, site, labels[dev], choices, clean_choices[dev], damaged_choices[dev])
            if name != "clean":
                reference = clean[dev] if name == "lesion" else damaged[dev]
                summary.update(distance_report(reference, site, dose[dev]))
            result[name] = summary
            raw.update({f"{name}_{key}": array for key, array in arrays.items()})
            raw[f"{name}_site"] = site.cpu().numpy()
    raw_path = args.out / "readout.npz"
    np.savez_compressed(raw_path, **raw)
    write_json(args.out / "metrics.json", {"preparation": preparation, "native_bf16_full_head_bitwise": True,
               "choice_token_ids": choices.cpu().tolist(), "bf16_fp32_tail_parity": parity,
               "inverse_full_head_max_error": inverse_error, "streamed_bytes": streamed,
               "max_torch_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
               "sampled_host_rss_bytes": budget.peak_rss, "roster": roster, "steps": steps, "readout": result,
               "readout_sha256": sha256_file(raw_path), "torch": str(torch.__version__),
               "elapsed_seconds": time.monotonic() - started})


if __name__ == "__main__":
    main()
