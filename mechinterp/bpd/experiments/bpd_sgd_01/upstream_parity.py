"""Compare the intervention rollout and checkpoint source on fresh parity roots."""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.nn.attention import SDPBackend, sdpa_kernel

from .native import CHECKPOINT_SHA, PARITY_SEED, SITE, load, root, rollout, sha
from mechinterp.loopscope02.scripts.trm_sudoku import encode_questions

SOURCE_SHA = {
    "models/recursive_reasoning/trm.py": "05d37524062ac6b7d958dbd7a173f3f7c99eaaa0b60cf78c57638a82ad185b46",
    "models/layers.py": "3d3c635eae200854982bd13fd6998a28fa7a7a9987084f3e47586e73add98099",
    "models/sparse_embedding.py": "54aec93a6f4a296b6081314a62522ca9e8e3e4ba4e83c168bf64b22befd4949f",
}
CONFIG_SHA = "9e595c896d6484e9dbb3c3963d11bac224dd91d70eb040f11de04ac8303be6b3"


@torch.no_grad()
def compare(source, dependencies, checkpoint, factors):
    source_hashes = {key: sha(source / key) for key in SOURCE_SHA}
    config = checkpoint.with_name("all_config.yaml")
    if source_hashes != SOURCE_SHA or sha(config) != CONFIG_SHA:
        raise ValueError("upstream source or checkpoint config SHA mismatch")
    sys.path[:0] = [str(dependencies), str(source)]
    from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        model, _, raw = load(checkpoint, factors)
        upstream_config = yaml.safe_load(config.read_text())["arch"]
        upstream_config.update(batch_size=1, seq_len=81, vocab_size=11,
                               num_puzzle_identifiers=1, forward_dtype="float32")
        upstream = TinyRecursiveReasoningModel_ACTV1(upstream_config).eval()
        upstream.load_state_dict({k.removeprefix("_orig_mod.model."): v for k, v in raw.items()}, strict=True)
        w = model.get_submodule(SITE).weight
        receipts = []
        for index in range(2):
            record, q, _ = root(PARITY_SEED, index)
            tokens = encode_questions([q], "cpu")
            _, _, capture = rollout(model, tokens, w + torch.zeros_like(w), 42, range(1, 43))
            calls = []
            handle = upstream.inner.L_level.register_forward_hook(lambda _m, _a, out: calls.append(out))
            batch = {"inputs": tokens, "puzzle_identifiers": torch.zeros(1, dtype=torch.long)}
            carry = upstream.initial_carry(batch)
            steps = []
            try:
                for outer in (1, 2):
                    carry, out = upstream(carry, batch)
                    high, low, logits = capture[outer * 21]
                    q_logits = model.q_head(high[:, 0]).float()
                    if len(calls) != outer * 21:
                        raise ValueError("mismatched visit counts")
                    compared = [
                        (carry.inner_carry.z_H, high), (carry.inner_carry.z_L, low),
                        (out["logits"], logits), (out["q_halt_logits"], q_logits[:, 0]),
                        (out["q_continue_logits"], q_logits[:, 1]),
                    ]
                    steps.append({"outer_step": outer, "full_head_and_state_max_abs": max(
                        float((a - b).abs().max()) for a, b in compared
                    )})
            finally:
                handle.remove()
            visit_errors = [
                float((call - capture[v][0 if v % 7 == 0 else 1]).abs().max())
                for v, call in enumerate(calls, 1)
            ]
            receipts.append(record | {"visit_max_abs": visit_errors, "steps": steps})
    maximum = max(max(r["visit_max_abs"] + [s["full_head_and_state_max_abs"] for s in r["steps"]])
                  for r in receipts)
    return {"passed": maximum <= 1e-5, "max_abs": maximum, "tolerance": 1e-5,
            "checkpoint_sha256": CHECKPOINT_SHA, "source_hashes": source_hashes,
            "config_sha256": CONFIG_SHA, "worker_source_sha256": sha(__file__),
            "roots": receipts, "dtype": "float32"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "dependencies", "checkpoint", "factors", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    result = compare(args.source, args.dependencies, args.checkpoint, args.factors)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return int(not result["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
