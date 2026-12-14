"""Prepare matched Theta decoder subspaces on the fit-selected native V window."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from research.bpd_foundations.nan_theta01.native_parity import HostBudget
from research.bpd_foundations.nan_theta01.theta_anchor import read_weight
from research.bpd_foundations.theta01.probe import configure
from research.bpd_foundations.wemm_theta01.audit_nan_components import audit
from research.bpd_foundations.wemm_theta01.prepare_nan_native_feedback import KEY, native_conditioning
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import load_theta, theta_basis


def prepare(args):
    configure()
    torch.set_num_interop_threads(1)
    began = time.monotonic()
    budget = HostBudget(min_available_bytes=3 * 2**30, max_rss_bytes=3 * 2**30)
    budget.check()
    verification = audit(args.calibration)
    worker = args.calibration / "worker"
    fit = json.loads((worker / "metrics.json").read_text(encoding="utf-8"))["fit"]
    start, rows = fit["window_start"], fit["window_rows"]
    original = read_weight(args.snapshot, KEY).float()
    window = original[start:start + rows].clone()
    with np.load(worker / "readout.npz", allow_pickle=False) as raw:
        torch.testing.assert_close(window, torch.from_numpy(raw["native_weight"]), rtol=0, atol=0)
        components = torch.from_numpy(raw["basis"][:, fit["masks"]["selected"]].copy())
        gradient = torch.from_numpy(raw["local_gradient"].ravel().copy())

    _, qwen_receipt, wemm_receipt, lape = native_conditioning(args.wemm)
    pipeline = load_theta(args.theta_checkpoint.resolve(), args.theta_source.resolve())
    tokens, mask, positions = pipeline.tokenizer.tokenize({KEY: original})
    local, local_mask, local_positions = pipeline.tokenizer.tokenize({KEY: window})
    tokens_per_row = window.shape[1] // pipeline.tokenizer.tokensize
    begin, end = start * tokens_per_row, (start + rows) * tokens_per_row
    physical = positions[begin:end].contiguous()
    expected = local_positions.clone()
    expected[:, pipeline.tokenizer.position_column("row")] += start
    if not (torch.equal(tokens[begin:end], local) and torch.equal(mask[begin:end], local_mask)
            and torch.equal(physical, expected)):
        raise ValueError("Theta window does not retain the exact native V coordinates")
    data, arms = {"weight": window.numpy(), "positions": physical.numpy()}, {}
    gathered = components.T @ gradient
    for name, decoder in lape.items():
        budget.check()
        theta, spectrum = theta_basis(
            pipeline, window, torch.from_numpy(lape["qwen"]), torch.from_numpy(decoder),
            78259, key=KEY, epsilon=0.015, native_positions=physical,
        )
        cross = (components.T @ theta).double()
        fitted = cross @ (cross.T @ gathered.double())
        arms[name] = {
            "decoder_cosine_to_native_qwen": float(decoder @ lape["qwen"]),
            "theta_perturbation_spectrum": spectrum,
            "theta_bpd_principal_cosines": torch.linalg.svdvals(cross).tolist(),
            "fraction_fit_gradient_norm_delivered_after_bpd_theta_bpd": float(fitted.norm() / gathered.norm()),
            "cosine_delivered_with_fit_bpd_gradient": float(torch.cosine_similarity(fitted, gathered.double(), dim=0)),
        }
        data[name] = theta.numpy()
    args.out.mkdir()
    output = args.out / "component_theta.npz"
    np.savez_compressed(output, **data)
    write_json(args.out / "metrics.json", {
        "scope": "fit-only Theta and BPD geometry on exact native V coordinates",
        "window_start": start, "window_rows": rows, "native_positions_exact": True,
        "theta_token_start": begin, "theta_token_count": end - begin,
        "theta_positions_sha256": hashlib.sha256(physical.numpy().tobytes()).hexdigest(),
        "theta_basis_bundle_sha256": sha256_file(output),
        "native_readout_sha256": sha256_file(worker / "readout.npz"),
        "selected_lesion_chord_fraction": verification["selected_chord_fraction"],
        "native_qwen_witness_sha256": qwen_receipt["vectors_sha256"],
        "wemm_vector_sha256": wemm_receipt["fp32_vector_sha256"],
        "arms": arms, "elapsed_seconds": time.monotonic() - began, "sampled_host_rss_bytes": budget.peak_rss,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("calibration", "snapshot", "theta-checkpoint", "theta-source", "wemm", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    prepare(parser.parse_args())


if __name__ == "__main__":
    main()
