"""Bounded development probes for one physical, shared Sudoku TRM weight."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from mechinterp.bpd.adapters.trm import PureSudokuTRM
from mechinterp.dark_fiber_gyms.sudoku_roster import delete_clues, generate_diverse_solution
from mechinterp.loopscope02.scripts.trm_sudoku import encode_questions

CHECKPOINT_SHA = "932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3"
FACTORS_SHA = "65ecb2ab6c4a144b3563cecf49d6a55b157201fa98ef0b6dc652ff3effc33cbc"
SITE = "layers.0.o_proj"
VISITS = (2, 4, 6, 8, 12)
FIT_SEEDS = (269_101_007, 269_102_007)
DEVELOPMENT_SEED = 269_103_007
PARITY_SEED = 269_100_007
ROOTS_PER_FIT = 8
RANK = 4
DOSE_RATIO = 0.005


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def root(seed, index):
    rng = random.Random(f"BPD-SGD-01:{seed}:{index}")
    clues = (33, 29, 25)[index % 3]
    for _ in range(60):
        solution = generate_diverse_solution(rng)
        question = delete_clues(solution, clues, rng)
        if question is not None:
            receipt = {
                "id": f"sgd01-{seed}-{index:03}", "seed": seed, "index": index,
                "clues": clues, "family": f"clues-{clues}",
                "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
                "solution_sha256": hashlib.sha256(solution.encode()).hexdigest(),
            }
            return receipt, question, solution
    raise RuntimeError(f"Root generation failed for {seed}/{index}")


def load(checkpoint, factors):
    if sha(checkpoint) != CHECKPOINT_SHA or sha(factors) != FACTORS_SHA:
        raise ValueError("checkpoint or factors do not match the registered SHA-256")
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = PureSudokuTRM.from_state_dict(raw, dtype=torch.float32).requires_grad_(False)
    model.eval()
    factors = torch.load(factors, map_location="cpu", weights_only=True)["bpd_ref"]
    for name, factor in factors.items():
        rows, cols = model.get_submodule(name).weight.shape
        if factor["V"].shape != (cols, 512) or factor["U"].shape != (512, rows):
            raise ValueError(f"unexpected physical factor layout for {name}")
    return model, factors, raw


def rollout(model, tokens, weight, end, captures=()):
    """Visit means one application of the tied two-block L level."""
    embedded = model.encode_inputs(tokens)
    high, low = model.init_states(len(tokens))
    states = {}
    for visit in range(1, end + 1):
        update_high = visit % (model.l_cycles + 1) == 0
        x = high + low if update_high else low + (high + embedded)
        site_weight = weight(visit) if callable(weight) else weight
        x = functional_call(
            model.layers[0], {"o_proj.weight": site_weight}, (x, model.cos, model.sin),
        )
        for block in model.layers[1:]:
            x = block(x, model.cos, model.sin)
        if update_high:
            high = x
        else:
            low = x
        if visit in captures:
            states[visit] = (high, low, model.lm_head(high)[:, model.puzzle_emb_len:])
    return high, low, states


def zero_hook_parity(model, weight, rows):
    errors = []
    for record, q, _ in rows:
        tokens = encode_questions([q], "cpu")
        embedding = model.encode_inputs(tokens)
        high, low = model.init_states(1)
        visit_errors = []
        _, _, captured = rollout(model, tokens, weight + torch.zeros_like(weight), 42, range(1, 43))
        for visit in range(1, 43):
            if visit % (model.l_cycles + 1) == 0:
                high = model.run_l_level(high, low)
            else:
                low = model.run_l_level(low, high + embedding)
            h, l, logits = captured[visit]
            visit_errors.append(max(float((a - b).abs().max()) for a, b in (
                (h, high), (l, low), (logits, model.lm_head(high)[:, model.puzzle_emb_len:]),
                (model.q_head(h[:, 0]), model.q_head(high[:, 0])),
            )))
        errors.append(record | {"max_abs_by_visit": visit_errors, "pass": max(visit_errors) <= 1e-5})
    return errors


def bpd_basis(factor, rank, permute=None):
    """Use all 512 component outer products, truncated in the Frobenius metric."""
    read, write = factor["V"].double(), factor["U"].double().T
    if permute is not None:
        read = read[:, permute]
    gram = (read.T @ read) * (write.T @ write)
    eigenvalues, vectors = torch.linalg.eigh(gram)
    keep = eigenvalues > eigenvalues.max() * 1e-10
    if int(keep.sum()) < rank:
        raise ValueError("factor basis rank below requested truncation")
    coeff = vectors[:, -rank:] / eigenvalues[-rank:].sqrt()
    directions = torch.stack([(write * c) @ read.T for c in coeff.T])
    return directions.float(), {
        "intrinsic_rank": int(keep.sum()), "retained_rank": rank,
        "retained_energy_fraction": float(eigenvalues[-rank:].sum() / eigenvalues.sum()),
        "component_to_basis": coeff.T.tolist(),
    }


def bases(factor, weight, seed, rank):
    rng = torch.Generator().manual_seed(seed)
    bpd, bm = bpd_basis(factor, rank)
    permutation = torch.randperm(512, generator=rng)
    shuffled, sm = bpd_basis(factor, rank, permutation)
    iid = torch.randn(weight.numel(), rank, generator=rng)
    q, _ = torch.linalg.qr(iid)
    random_basis = q.T.reshape(rank, *weight.shape)
    return {"bpd": bpd, "shuffled": shuffled, "random": random_basis}, {
        "bpd": bm, "shuffled": sm | {"read_permutation": permutation.tolist()}, "random": {"seed": seed},
    }


class Moments:
    """Float64 vector Welford accumulator with unbiased sample covariance."""

    def __init__(self, rank):
        self.count = 0
        self.mean = np.zeros(rank)
        self.m2 = np.zeros((rank, rank))

    def update(self, row):
        self.count += 1
        delta = row - self.mean
        self.mean += delta / self.count
        self.m2 += np.outer(delta, row - self.mean)

    def covariance(self):
        if self.count < 2:
            raise ValueError("at least two independent roots required")
        return (self.m2 + self.m2.T) / (2 * (self.count - 1))


def fit(model, weight, factor, seed, rank, curvature):
    basis, metadata = bases(factor, weight, seed, rank)
    projected = {name: b.flatten(1).double() for name, b in basis.items()}
    stats = {name: Moments(rank) for name in basis}
    rows = []
    curvature_rows = []
    for index in (range(curvature, curvature + 1) if curvature is not None else range(ROOTS_PER_FIT)):
        record, q, answer = root(seed, index)
        tokens = encode_questions([q], "cpu")
        mask = tokens[0] == 1
        target = torch.tensor([int(c) - 1 for c in answer])[mask]
        w = weight.detach().requires_grad_()
        high, _, _ = rollout(model, tokens, w, 7)
        loss = F.cross_entropy(model.digit_logits(high)[0, mask], target)
        grad, = torch.autograd.grad(loss, w, create_graph=curvature is not None)
        record["blank_digit_cross_entropy"] = float(loss.detach())
        record["physical_gradient_norm"] = float(grad.detach().norm())
        record["projected"] = {}
        for name, p in projected.items():
            row = (p @ grad.detach().flatten().double()).numpy()
            stats[name].update(row)
            record["projected"][name] = row.tolist()
        rows.append(record)
        if curvature is not None:
            for name, p in projected.items():
                columns = torch.stack([
                    torch.autograd.grad(grad, w, d, retain_graph=True)[0].flatten()
                    for d in basis[name]
                ], dim=1).double()
                block = p @ columns
                leakage = columns - p.T @ block
                # Gram matrices let aggregation distinguish per-root leakage from pooled H leakage.
                curvature_rows.append({
                    "basis": name, "projected": block.tolist(),
                    "full_frobenius": float(columns.norm()),
                    "residual_frobenius": float(leakage.norm()),
                    "relative_leakage": float(leakage.norm() / columns.norm().clamp_min(1e-15)),
                    "relative_asymmetry": float((block - block.T).norm() / block.norm().clamp_min(1e-15)),
                })
    summaries = {}
    for name, stat in stats.items():
        info = {"orthogonality_max_abs": float((projected[name] @ projected[name].T - torch.eye(rank)).abs().max())}
        if curvature is None:
            cov = stat.covariance()
            info.update(mean=stat.mean.tolist(), covariance=cov.tolist(),
                        covariance_min_eigenvalue=float(np.linalg.eigvalsh(cov)[0]))
        summaries[name] = info
    return {
        "seed": seed, "rank": rank, "roots": rows, "summaries": summaries, "basis_map": metadata,
        "curvature": curvature_rows, "objective": "mean blank-digit cross entropy at physical visit 7",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("parity", "fit", "hvp", "jvp", "repair"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--factors", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=FIT_SEEDS, default=FIT_SEEDS[0])
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--rank", type=int, choices=(4, 8), default=RANK)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--noise-arm", choices=("shared", "resampled"))
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("launch through the bounded CPU supervisor")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        model, factors, raw = load(args.checkpoint, args.factors)
        weight = model.get_submodule(SITE).weight
        if args.stage == "parity":
            rows = zero_hook_parity(model, weight, [root(PARITY_SEED, i) for i in range(2)])
            result = {
                "roots": rows, "passed": all(r["pass"] for r in rows),
                "checkpoint_parameters": sum(x.numel() for x in model.parameters()),
                "optimizer_state_available": any("optim" in k.lower() for k in raw),
                "physical_sites": {k + ".weight": list(model.get_submodule(k).weight.shape) for k in factors},
                "scope": "native clean vs explicit zero weight edit; math SDPA; 42 visits, full heads",
            }
        elif args.stage in ("fit", "hvp"):
            result = fit(model, weight, factors[SITE], args.seed, args.rank,
                         args.index if args.stage == "hvp" else None)
        else:
            from .readouts import jvp_probe, repair

            calibration = json.loads(args.fit.read_text(encoding="utf-8"))
            if calibration["seed"] != args.seed or calibration["rank"] != args.rank:
                raise ValueError("fit was produced under a different seed or rank")
            if args.stage == "jvp":
                result = jvp_probe(model, weight, factors[SITE], calibration, args.index, args.noise_arm)
            else:
                result = repair(model, weight, factors[SITE], calibration, args.index, args.count)
    result.update(
        stage=args.stage, checkpoint_sha256=CHECKPOINT_SHA, factors_sha256=FACTORS_SHA,
        source_sha256=sha(__file__), torch=str(torch.__version__), site=SITE + ".weight",
        cpu=True, torch_threads=torch.get_num_threads(), evidence="NATIVE_DEVELOPMENT_ONLY",
    )
    args.out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return 1 if result.get("passed") is False else 0


if __name__ == "__main__":
    import sys
    import traceback

    try:
        raise SystemExit(main())
    except Exception:
        output = Path(sys.argv[sys.argv.index("--out") + 1])
        output.write_text(json.dumps({"error": traceback.format_exc()}, indent=2) + "\n", encoding="utf-8")
        raise
