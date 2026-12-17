"""CAPSPIKE-02B: Large-dimension (n=48..128) benchmark comparing:
1. Direct solver dispatch (optimized Lee-Brickell ISD, generous 1500 ms cap)
2. Bounded classical search (unguided ISD, zero-model column heuristic ISD, bounded search_cert DPLL)
3. Neural proposal-assisted search (PyTorch CUDA Column-Transformer trained strictly on train splits,
   charging full neural forward-pass wall-clock latency against the identical total budget!)
4. Controlled proposal-AUROC crossover diagnostic (exact threshold where neural proposals beat classical ISD)

Evaluates TWO clearly distinguished regimes:
- Regime U (`capspike02-large-v1`, uniform i.i.d. C over Z_p): unstructured average-case modular syndrome decoding
- Regime S (`capspike02-large-structured-v1`, exact same C m = b mod p & wt(m) <= k verifier, where active
  columns carry a noisy non-uniform residue signature in C, modeling structured fault localization)

Outputs scrubbed receipt JSON to `--receipt`.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import solver_large
import witness


def _reconstruct_uniform_witness(root: str, n: int, p: int) -> tuple[dict[str, Any], list[int]]:
    """Train-only / diagnostic witness reconstruction for capspike02-large-v1."""
    rng = random.Random(int(hashlib.sha256(root.encode()).hexdigest(), 16))
    k, r = max(1, n // 4), max(2, n // 2)
    while True:
        C = [[rng.randrange(p) for _ in range(n)] for _ in range(r)]
        chosen = rng.sample(range(n), k)
        b = [sum(row[j] for j in chosen) % p for row in C]
        if any(b):
            break
    task = {"C": C, "b": b, "p": p, "k": k}
    return {"root": root, "task_sha256": witness.digest(task), "task": task}, chosen


def make_structured_large_task(
    split: str, n: int, p: int, index: int, *, return_witness: bool = False
) -> dict[str, Any] | tuple[dict[str, Any], list[int]]:
    """Structured fault-signature modular system at n in {48,64,96,128}.

    Exact same modular feasibility problem C m = b mod p, wt(m) <= k. Active support columns
    have a modest noisy nonzero-density shift (p_nonzero = 0.88 vs 0.72 background for p=5,
    generalized across p=5 and p=7 via mild residue concentration), so any column alone is
    ambiguous (single-column accuracy ~65-75%) yet a neural scorer aggregating across r rows
    can rank candidate support columns far above chance.
    """
    root = f"capspike02-large-structured-v1/{split}/{n}/p{p}/{index}"
    rng = random.Random(int(hashlib.sha256(root.encode()).hexdigest(), 16))
    k, r = max(1, n // 4), max(2, n // 2)
    while True:
        chosen = sorted(rng.sample(range(n), k))
        chosen_set = set(chosen)
        C = [[0] * n for _ in range(r)]
        for j in range(n):
            if j in chosen_set:
                # Active fault columns: moderately elevated non-zero rate + mild residue bias
                for i in range(r):
                    if rng.random() < 0.88:
                        C[i][j] = 1 if rng.random() < 0.36 else rng.randrange(1, p)
                    else:
                        C[i][j] = 0
            else:
                for i in range(r):
                    if rng.random() < 0.72:
                        C[i][j] = rng.randrange(1, p)
                    else:
                        C[i][j] = 0
        b = [sum(row[j] for j in chosen) % p for row in C]
        if any(b):
            break
    task = {"C": C, "b": b, "p": p, "k": k}
    rec = {"root": root, "split": split, "task_sha256": witness.digest(task), "task": task}
    if return_witness:
        return rec, chosen
    return rec


def extract_column_features(task: dict[str, Any]) -> np.ndarray:
    """Dimension- and modulus-invariant per-column feature tensor of shape (n, 10)."""
    C = np.asarray(task["C"], dtype=np.int32)
    b = np.asarray(task["b"], dtype=np.int32)[:, None]  # (r, 1)
    p = float(task["p"])
    r, n = C.shape
    nz = (C != 0).astype(np.float32)
    eq_b = (C == b).astype(np.float32)
    eq_1 = (C == 1).astype(np.float32)
    eq_p1 = (C == int(p - 1)).astype(np.float32)
    c_norm = C.astype(np.float32) / max(1.0, p - 1.0)
    b_nz = (b != 0).astype(np.float32)
    cos_mod = np.cos(2.0 * math.pi * (C - b) / p).astype(np.float32)
    sin_mod = np.sin(2.0 * math.pi * (C - b) / p).astype(np.float32)

    feats = np.stack([
        nz.mean(axis=0),
        eq_b.mean(axis=0),
        eq_1.mean(axis=0),
        eq_p1.mean(axis=0),
        c_norm.mean(axis=0),
        c_norm.std(axis=0),
        (nz * b_nz).mean(axis=0),
        cos_mod.mean(axis=0),
        sin_mod.mean(axis=0),
        np.full(n, math.log2(n) / 8.0, dtype=np.float32),
    ], axis=1)  # (n, 10)
    # Also z-score features 0..8 within each instance so distribution shifts across p=5->7 stay calibrated!
    mu = feats[:, :9].mean(axis=0, keepdims=True)
    sd = feats[:, :9].std(axis=0, keepdims=True) + 1e-5
    feats[:, :9] = (feats[:, :9] - mu) / sd
    return feats.astype(np.float32)


class NeuralColumnProposer(nn.Module):
    """Lightweight permutation-equivariant Column-Transformer predicting P(m_j = 1 | C, b)."""

    def __init__(self, in_dim: int = 10, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(in_dim, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128, dropout=0.1,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, n, in_dim) -> logits: (B, n)
        h = self.proj(x)
        h = self.encoder(h)
        return self.head(h).squeeze(-1)


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    # Exact Mann-Whitney U statistic
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (pos.size * neg.size))


def train_proposer(
    train_items: list[tuple[dict[str, Any], list[int]]],
    device: torch.device,
    *,
    epochs: int = 25,
    lr: float = 2e-3,
    seed: int = 101,
) -> tuple[NeuralColumnProposer, dict[str, Any]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = NeuralColumnProposer().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    pos_weight = torch.tensor([3.0], device=device)  # k = n/4 => 1:3 positive ratio
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    # Precompute feature tensors grouped by n for fast batched training
    by_n: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    groups: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for rec, chosen in train_items:
        t = rec["task"]
        n = len(t["C"][0])
        x = extract_column_features(t)
        y = np.zeros(n, dtype=np.float32)
        y[chosen] = 1.0
        groups.setdefault(n, []).append((x, y))
    for n, pairs in groups.items():
        X = torch.tensor(np.stack([a for a, _ in pairs]), device=device)
        Y = torch.tensor(np.stack([b for _, b in pairs]), device=device)
        by_n[n] = (X, Y)

    t0 = time.perf_counter()
    model.train()
    final_loss = 0.0
    for _ep in range(epochs):
        ep_loss = 0.0
        steps = 0
        for n in sorted(by_n):
            X, Y = by_n[n]
            perm = torch.randperm(X.shape[0], device=device)
            for s in range(0, X.shape[0], 32):
                idx = perm[s : s + 32]
                opt.zero_grad(set_to_none=True)
                logits = model(X[idx])
                loss = loss_fn(logits, Y[idx])
                loss.backward()
                opt.step()
                ep_loss += float(loss.item())
                steps += 1
        final_loss = ep_loss / max(1, steps)
    train_s = round(time.perf_counter() - t0, 3)
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return model, {"train_seconds": train_s, "final_loss": round(final_loss, 5), "params": n_params, "train_examples": len(train_items)}


@torch.no_grad()
def predict_proposer_scores(model: NeuralColumnProposer, task: dict[str, Any], device: torch.device) -> tuple[np.ndarray, float]:
    """Run full feature extraction + GPU neural inference and measure exact wall time (ms)."""
    t0 = time.perf_counter()
    feats = extract_column_features(task)
    x = torch.from_numpy(feats[None, :, :]).to(device, non_blocking=False)
    logits = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    scores = logits[0].detach().cpu().numpy().astype(np.float64)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    return scores, infer_ms


def eval_regime(
    regime_name: str,
    model: NeuralColumnProposer,
    eval_items: list[tuple[str, int, int, dict[str, Any], list[int]]],
    device: torch.device,
    budgets_ms: list[float],
    direct_budget_ms: float,
) -> dict[str, Any]:
    """Evaluate all methods head-to-head on identical roots and identical total wall-clock budgets."""
    # Warm up CUDA kernel once before timing
    if eval_items:
        predict_proposer_scores(model, eval_items[0][3]["task"], device)

    results_by_group: dict[str, Any] = {}
    groups = sorted({(sp, n, p) for sp, n, p, _rec, _ch in eval_items})

    for split, n, p in groups:
        sub = [(rec, ch) for sp, nn_, pp, rec, ch in eval_items if sp == split and nn_ == n and pp == p]
        key = f"{split}/n{n}/p{p}"
        aurocs: list[float] = []
        top_r_recalls: list[float] = []
        neural_infer_ms_list: list[float] = []
        cached_scores: list[tuple[np.ndarray, float]] = []

        for rec, chosen in sub:
            scores, infer_ms = predict_proposer_scores(model, rec["task"], device)
            labels = np.zeros(n, dtype=np.int32)
            labels[chosen] = 1
            aurocs.append(compute_auroc(scores, labels))
            # Fraction of true k ones captured in top r = n//2 ranked columns (determines Prange/LB difficulty!)
            top_r = set(np.argsort(-scores)[: n // 2].tolist())
            top_r_recalls.append(len(top_r.intersection(chosen)) / max(1, len(chosen)))
            neural_infer_ms_list.append(infer_ms)
            cached_scores.append((scores, infer_ms))

        # 1. Direct solver dispatch (generous cap, adaptive Lee-Brickell w=3 for n<=64 else w=2)
        direct_w = 3 if n <= 64 else 2
        direct_rows = []
        for idx, (rec, _ch) in enumerate(sub):
            res = solver_large.solve_isd_bounded(
                rec["task"], time_budget_ms=direct_budget_ms, max_free_weight=direct_w, seed=1000 + idx
            )
            direct_rows.append(res)

        # 2. Bounded methods across each budget
        budget_tables: dict[str, Any] = {}
        for B in budgets_ms:
            b_key = f"{int(B)}ms"
            unguided_rows, heur_rows, dpll_rows, neural_rows = [], [], [], []
            for idx, ((rec, _ch), (scores, infer_ms)) in enumerate(zip(sub, cached_scores)):
                task = rec["task"]
                # Unguided classical ISD
                r_un = solver_large.solve_isd_bounded(
                    task, time_budget_ms=B, max_free_weight=2, seed=2000 + idx
                )
                unguided_rows.append(r_un)

                # Classical zero-model column heuristic ISD
                t_h0 = time.perf_counter()
                h_scores = solver_large.classical_column_heuristic(task)
                h_ms = (time.perf_counter() - t_h0) * 1000.0
                r_he = solver_large.solve_isd_bounded(
                    task, time_budget_ms=max(0.5, B - h_ms), max_free_weight=2, seed=2000 + idx,
                    col_scores=h_scores, proposal_temperature=0.5,
                )
                r_he["total_ms"] = round(h_ms + r_he["elapsed_ms"], 4)
                heur_rows.append(r_he)

                # Bounded propagated DPLL (with search_cert verification)
                if B <= 100.0:
                    r_dp = solver_large.solve_dpll_bounded(task, time_budget_ms=B, max_nodes=1200)
                    dpll_rows.append(r_dp)

                # Neural proposal-assisted ISD: subtract FULL neural forward-pass latency from remaining budget!
                rem_ms = max(0.0, B - infer_ms)
                if rem_ms <= 0.1:
                    r_ne = {"solved": False, "elapsed_ms": 0.0, "iters": 0, "candidates_checked": 0}
                else:
                    r_ne = solver_large.solve_isd_bounded(
                        task, time_budget_ms=rem_ms, max_free_weight=2, seed=2000 + idx,
                        col_scores=scores, proposal_temperature=0.35,
                    )
                r_ne["neural_infer_ms"] = round(infer_ms, 4)
                r_ne["total_ms"] = round(infer_ms + r_ne["elapsed_ms"], 4)
                neural_rows.append(r_ne)

            def _agg(rows: list[dict[str, Any]], ms_key: str = "elapsed_ms") -> dict[str, Any]:
                solved = sum(1 for r in rows if r["solved"])
                ms_vals = [float(r[ms_key]) for r in rows]
                solved_ms = [float(r[ms_key]) for r in rows if r["solved"]]
                return {
                    "n_roots": len(rows),
                    "solved": solved,
                    "solve_rate": round(solved / max(1, len(rows)), 4),
                    "median_total_ms": round(statistics.median(ms_vals), 3) if ms_vals else 0.0,
                    "median_solved_ms": round(statistics.median(solved_ms), 3) if solved_ms else None,
                    "median_iters": round(statistics.median([r.get("iters", r.get("nodes", 0)) for r in rows]), 1) if rows else 0.0,
                }

            entry = {
                "classical_isd_unguided": _agg(unguided_rows, "elapsed_ms"),
                "classical_isd_heuristic": _agg(heur_rows, "total_ms"),
                "neural_proposal_isd": _agg(neural_rows, "total_ms"),
            }
            if dpll_rows:
                entry["classical_dpll_search_cert"] = _agg(dpll_rows, "elapsed_ms")
            budget_tables[b_key] = entry

        results_by_group[key] = {
            "split": split,
            "n": n,
            "p": p,
            "count": len(sub),
            "proposer_mean_auroc": round(statistics.mean(aurocs), 4),
            "proposer_mean_top_r_recall": round(statistics.mean(top_r_recalls), 4),
            "neural_infer_median_ms": round(statistics.median(neural_infer_ms_list), 3),
            "direct_solver_dispatch": {
                "budget_ms": direct_budget_ms,
                "max_free_weight": direct_w,
                "solved": sum(1 for r in direct_rows if r["solved"]),
                "solve_rate": round(sum(1 for r in direct_rows if r["solved"]) / max(1, len(direct_rows)), 4),
                "median_ms": round(statistics.median([r["elapsed_ms"] for r in direct_rows]), 3),
            },
            "bounded": budget_tables,
        }
        print(
            f"[{regime_name} {key}] AUROC={results_by_group[key]['proposer_mean_auroc']:.3f} "
            f"topR={results_by_group[key]['proposer_mean_top_r_recall']:.3f} "
            f"infer={results_by_group[key]['neural_infer_median_ms']:.2f}ms | "
            f"100ms solve: unguided={budget_tables['100ms']['classical_isd_unguided']['solve_rate']:.2f} "
            f"neural={budget_tables['100ms']['neural_proposal_isd']['solve_rate']:.2f} "
            f"direct({int(direct_budget_ms)}ms)={results_by_group[key]['direct_solver_dispatch']['solve_rate']:.2f}",
            flush=True,
        )
    return results_by_group


def run_auroc_crossover_sweep(
    eval_items: list[tuple[str, int, int, dict[str, Any], list[int]]],
    neural_overhead_ms: float = 2.0,
    budget_ms: float = 100.0,
) -> dict[str, Any]:
    """Controlled diagnostic: exact proposal-SNR / AUROC threshold needed to beat classical ISD at 100 ms."""
    sigmas = [
        ("chance_0.50", 0.0),
        ("weak_snr_0.8", 0.8),
        ("med_snr_1.6", 1.6),
        ("strong_snr_2.5", 2.5),
        ("very_strong_3.5", 3.5),
    ]
    out: dict[str, Any] = {}
    for n in (48, 64, 96, 128):
        sub = [(rec, ch) for sp, nn_, pp, rec, ch in eval_items if sp == "large_dev" and nn_ == n and pp == 5][:12]
        n_res: dict[str, Any] = {}
        for label, signal in sigmas:
            rng = np.random.default_rng(777 + n)
            aurocs, solved_list, total_ms_list = [], [], []
            for idx, (rec, chosen) in enumerate(sub):
                labels = np.zeros(n, dtype=np.int32)
                labels[chosen] = 1
                scores = signal * labels.astype(np.float64) + rng.normal(0.0, 1.0, size=n)
                aurocs.append(compute_auroc(scores, labels))
                res = solver_large.solve_isd_bounded(
                    rec["task"],
                    time_budget_ms=max(1.0, budget_ms - neural_overhead_ms),
                    max_free_weight=2,
                    seed=3000 + idx,
                    col_scores=scores,
                    proposal_temperature=0.35,
                )
                solved_list.append(int(res["solved"]))
                total_ms_list.append(neural_overhead_ms + res["elapsed_ms"])
            n_res[label] = {
                "mean_auroc": round(statistics.mean(aurocs), 4),
                "solve_rate_100ms": round(sum(solved_list) / max(1, len(solved_list)), 4),
                "median_total_ms": round(statistics.median(total_ms_list), 3),
            }
        out[str(n)] = n_res
        print(
            f"[crossover n={n}] " + " | ".join(
                f"AUROC={v['mean_auroc']:.2f}->solve={v['solve_rate_100ms']:.2f}({v['median_total_ms']:.1f}ms)"
                for v in n_res.values()
            ),
            flush=True,
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--train-per-dim", type=int, default=64)
    ap.add_argument("--eval-per-dim", type=int, default=16)
    ap.add_argument("--direct-budget-ms", type=float, default=1500.0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[bench_large] device={device} manifest_sha256={solver_large.large_manifest_sha256()[:16]}...", flush=True)

    # Regime U: Unstructured uniform capspike02-large-v1
    u_train = [
        _reconstruct_uniform_witness(f"capspike02-large-v1/large_train/{n}/{i}", n, 5)
        for n in (48, 64, 96, 128)
        for i in range(args.train_per_dim)
    ]
    u_eval = []
    for sp, p in (("large_dev", 5), ("large_transfer_mod", 7)):
        for n in (48, 64, 96, 128):
            for i in range(args.eval_per_dim):
                rec, ch = _reconstruct_uniform_witness(f"capspike02-large-v1/{sp}/{n}/{i}", n, p)
                u_eval.append((sp, n, p, rec, ch))

    u_model, u_train_meta = train_proposer(u_train, device, epochs=25, seed=101)
    print(f"[Regime U trained] {u_train_meta}", flush=True)
    u_results = eval_regime(
        "uniform", u_model, u_eval, device, budgets_ms=[25.0, 100.0, 500.0], direct_budget_ms=args.direct_budget_ms
    )

    # Regime S: Structured fault-signature modular instances (identical verifier, non-uniform active column signature)
    s_train = [
        make_structured_large_task("large_train", n, 5, i, return_witness=True)
        for n in (48, 64, 96, 128)
        for i in range(args.train_per_dim)
    ]
    s_eval = []
    for sp, p in (("large_dev", 5), ("large_transfer_mod", 7)):
        for n in (48, 64, 96, 128):
            for i in range(args.eval_per_dim):
                rec, ch = make_structured_large_task(sp, n, p, i, return_witness=True)
                s_eval.append((sp, n, p, rec, ch))

    s_model, s_train_meta = train_proposer(s_train, device, epochs=25, seed=202)
    print(f"[Regime S trained] {s_train_meta}", flush=True)
    s_results = eval_regime(
        "structured", s_model, s_eval, device, budgets_ms=[25.0, 100.0, 500.0], direct_budget_ms=args.direct_budget_ms
    )

    # Controlled AUROC crossover diagnostic on uniform large_dev
    crossover = run_auroc_crossover_sweep(u_eval, neural_overhead_ms=2.0, budget_ms=100.0)

    out_path = Path(args.receipt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "schema": "capspike02b-large-solver-benchmark/v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": str(device),
        "capspike02_large_v1_manifest_sha256": solver_large.large_manifest_sha256(),
        "budgets_ms": [25.0, 100.0, 500.0],
        "direct_budget_ms": args.direct_budget_ms,
        "regime_uniform": {
            "description": "Unstructured uniform i.i.d. C over Z_p (capspike02-large-v1)",
            "proposer_training": u_train_meta,
            "groups": u_results,
        },
        "regime_structured": {
            "description": "Structured fault-signature modular systems (identical C m = b mod p, wt(m) <= k verifier)",
            "proposer_training": s_train_meta,
            "groups": s_results,
        },
        "proposal_auroc_crossover_100ms": crossover,
    }
    out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[bench_large] wrote receipt to {out_path}", flush=True)


if __name__ == "__main__":
    main()
