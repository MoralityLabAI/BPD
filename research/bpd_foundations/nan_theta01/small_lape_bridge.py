"""Replay the frozen PR #326 0.6B translator on the registered Nanbeige keys."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from mechinterp.bpd.experiments.collatz_3050.streaming import sha256_file
from research.bpd_foundations.overnight3050.lape_bridge import unit
from .native_lape import ROOT, encode_lape, registered_keys, registration_hash, verify_qwen
from .native_parity import HostBudget


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--nanbeige", type=Path, required=True)
    p.add_argument("--lape-run", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": ""})
    started = time.monotonic()
    budget = HostBudget()
    budget.check()
    torch.set_num_threads(2)
    reg, keys = registered_keys(args.nanbeige)
    recipe = reg["bridge"]
    lock = verify_qwen(args.snapshot, ROOT / "qwen06b_lock.json")
    if lock["revision"] != recipe["revision"]:
        raise ValueError("Small-Qwen snapshot differs from PR #326's frozen translator input")
    old = ROOT.parent / "overnight3050/receipts/family_translation_output"
    bridge = old / "family-bridge/bridge.npz"
    pairs = old / "family-pairs-cpu/pairs.npz"
    if (sha256_file(bridge) != recipe["coefficients_sha256"]
            or sha256_file(pairs) != recipe["historical_pairs_sha256"]):
        raise ValueError("PR #326 frozen translator or pair inventory differs")
    with np.load(pairs, allow_pickle=False) as p:
        if set(keys).intersection(p["keys"].tolist()):
            raise ValueError("Registered exact strings overlap historical translator pairs")
    lape_receipt = args.lape_run / "parity.json"
    parity = json.loads(lape_receipt.read_text(encoding="utf-8"))
    lape_vectors = args.lape_run / "vectors.npz"
    if sha256_file(lape_vectors) != parity["vectors_sha256"] or parity["registration_sha256"] != registration_hash(reg):
        raise ValueError("Native Qwen LAPE vectors differ from their receipt")

    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True, trust_remote_code=False, padding_side="left")
    model = AutoModel.from_pretrained(args.snapshot, local_files_only=True, trust_remote_code=False,
                                      dtype=torch.float32, attn_implementation="eager").eval().requires_grad_(False)
    if model.config.model_type != "qwen3" or model.config.hidden_size != 1024:
        raise ValueError("Unexpected small-Qwen encoder")
    budget.check()
    with torch.inference_mode():
        raw, counts = encode_lape(model, tokenizer, keys, torch.device("cpu"))
    small = unit(raw.numpy())
    with np.load(bridge, allow_pickle=False) as frozen:
        translated = unit(small @ frozen["coef"] + frozen["bias"])
        mean = unit(frozen["mean"][None])[0]
    with np.load(lape_vectors, allow_pickle=False) as data:
        if data["keys"].tolist() != keys:
            raise ValueError("Native Qwen LAPE keys differ from the frozen registration")
        native, reference = data["native"], data["reference"]
    budget.check()
    rows = []
    for i, item in enumerate(reg["keys"]):
        result = {**item, "prompt_tokens": counts[i], "raw_small_vs_native": float(small[i] @ native[i]),
                  "translated_vs_native": float(translated[i] @ native[i]), "fit_mean_vs_native": float(mean @ native[i])}
        if item["published_row"] is not None:
            target = unit(reference[i:i + 1])[0]
            result.update({"raw_small_vs_published": float(small[i] @ target), "translated_vs_published": float(translated[i] @ target),
                           "fit_mean_vs_published": float(mean @ target)})
        rows.append(result)
    args.out_dir.mkdir(exist_ok=False)
    vector_path = args.out_dir / "bridge_vectors.npz"
    np.savez_compressed(vector_path, keys=np.array(keys), raw_small=small, translated=translated, fit_mean=mean)
    report = {"scope": "fixed metadata comparison with the previously fitted translator", "revision": lock["revision"],
              "prior_exact_key_overlap": 0, "bridge_sha256": recipe["coefficients_sha256"], "rows": rows,
              "native_lape_receipt_sha256": sha256_file(lape_receipt), "output_sha256": sha256_file(vector_path),
              "runtime": {"device": "cpu", "torch": str(torch.__version__), "time_seconds": time.monotonic() - started,
                          "peak_sampled_rss_bytes": budget.peak_rss, "minimum_sampled_host_available_bytes": budget.min_available}}
    (args.out_dir / "bridge.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
