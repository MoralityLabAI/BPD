"""Freeze the native tail probes and WeMM/Theta weight-window bases."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from research.bpd_foundations.nan_theta01.native_parity import HostBudget
from research.bpd_foundations.nan_theta01.theta_anchor import read_weight
from research.bpd_foundations.theta01.probe import configure
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import ARCHIVE, read_wemm, registered_inputs, sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import load_theta, theta_basis
from research.bpd_foundations.wemm_theta01.run_theta_baseline import ridge_description


LAYER = 21
KEY = f"model.layers.{LAYER}.self_attn.v_proj.weight"
WINDOW_ROWS = 4
TARGET_INDEX = 5
WRONG_INDEX = 0
NAMESPACE = "BPD/nan43/native-tail-first-choice/v1"
COUNTS = {"fit": 48, "development": 96}


def prompts(namespace=NAMESPACE, counts=COUNTS, excluded_questions=()):
    output = {}
    seen = set(excluded_questions)
    for split, count in counts.items():
        rows = []
        for i in range(count):
            task = "compare" if i % 2 == 0 else "parity"
            truth = (i // 2) % 2 == 0
            nonce = 0
            while True:
                key = hashlib.sha256(f"{namespace}/{split}/{i}/{nonce}".encode()).hexdigest()
                rng = random.Random(int(key, 16))
                if task == "compare":
                    left, right = sorted(rng.sample(range(11, 100), 2), reverse=truth)
                    question = f"Is {left} greater than {right}?"
                else:
                    value = 2 * rng.randrange(101, 991) + int(truth)
                    question = f"Is {value} odd?"
                if question not in seen:
                    break
                nonce += 1
            seen.add(question)
            rows.append({"id": key, "task": task, "target": 0 if truth else 1, "question": question,
                         "prompt": f"Choose one answer. A means yes. B means no.\n{question}\nAnswer:", "nonce": nonce})
        output[split] = rows
    return output


def native_conditioning(wemm):
    registered, keys, fit_rows, targets, texts = registered_inputs()
    if registered["keys"][TARGET_INDEX]["key"] != KEY:
        raise ValueError("The target does not match the archived native LAPE registration")
    meta = json.loads((ARCHIVE / "parity.json").read_text(encoding="utf-8"))
    vectors_path = ARCHIVE / "vectors.npz"
    if not meta["passed"] or meta["vectors_sha256"] != sha256_file(vectors_path):
        raise ValueError("Archived native Qwen vectors fail their parity hash")
    with np.load(vectors_path, allow_pickle=False) as raw:
        if raw["keys"].tolist() != keys:
            raise ValueError("Archived Qwen tensor metadata differs from the registration")
        native = raw["native"][TARGET_INDEX].copy()
    values, wemm_meta = read_wemm(wemm, texts)
    fit = np.stack([values[row["case"]] for row in fit_rows])
    heldout = np.stack([values[f"eval_{i:02d}"] for i in (TARGET_INDEX, WRONG_INDEX)])
    aligned, wrong = ridge_description(fit, targets, heldout, alpha=0.1)
    return keys, meta, wemm_meta, {"qwen": native, "wemm": aligned, "wrong": wrong}


def prepare(snapshot, theta_checkpoint, theta_source, wemm, output):
    configure()
    torch.set_num_interop_threads(1)
    budget = HostBudget(min_available_bytes=3 * 2**30, max_rss_bytes=3 * 2**30)
    budget.check()
    started = time.monotonic()
    keys, meta, wemm_meta, vectors_by_arm = native_conditioning(wemm)
    native = vectors_by_arm["qwen"]
    original = read_weight(snapshot, KEY).float()
    window = original[:WINDOW_ROWS].clone()
    pipeline = load_theta(theta_checkpoint.resolve(), theta_source.resolve())
    if pipeline.tokenizer.tokensize * 48 != window.numel():
        raise ValueError("Physical V rows differ from the registered 48 tokens")
    expected_tokens, expected_mask, expected_pos = pipeline.tokenizer.tokenize({KEY: original})
    actual_tokens, actual_mask, actual_pos = pipeline.tokenizer.tokenize({KEY: window})
    if not (torch.equal(expected_tokens[:48], actual_tokens) and torch.equal(expected_mask[:48], actual_mask)
            and torch.equal(expected_pos[:48], actual_pos)):
        raise ValueError("The slice does not occupy the native first 48 Theta tokens")
    basis, spectrum = {}, {}
    for name, decoder in vectors_by_arm.items():
        budget.check()
        data, singular = theta_basis(pipeline, window, torch.from_numpy(native), torch.from_numpy(decoder), 78259,
                                     key=KEY, epsilon=0.015)
        basis[name], spectrum[name] = data.numpy(), singular
    output.mkdir()
    write_json(output / "prompts.json", prompts())
    vectors = output / "bases.npz"
    np.savez_compressed(vectors, clean=window.numpy(), **basis)
    write_json(output / "preparation.json", {"key": KEY, "shape": list(original.shape), "window_shape": list(window.shape),
               "native_tensor_token_prefix_bitwise": True, "canonical": keys[TARGET_INDEX], "wrong_key": keys[WRONG_INDEX],
               "decoder_epsilon": 0.015, "spectrum": spectrum, "bases_sha256": sha256_file(vectors),
               "prompts_sha256": sha256_file(output / "prompts.json"), "native_qwen_sha256": meta["vectors_sha256"],
               "wemm_vector_sha256": wemm_meta["fp32_vector_sha256"],
               "cosine_we_mm_qwen": float(vectors_by_arm["wemm"] @ native),
               "cosine_wrong_qwen": float(vectors_by_arm["wrong"] @ native),
               "peak_sampled_rss_bytes": budget.peak_rss, "elapsed_seconds": time.monotonic() - started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "theta-checkpoint", "theta-source", "wemm", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.snapshot, args.theta_checkpoint, args.theta_source, args.wemm, args.out)


if __name__ == "__main__":
    main()
