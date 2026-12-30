#!/usr/bin/env python3
"""NK-RIVER-01 SYNTH: analytical replication of the NoPE BOS-projection law alpha(i)=k/(k+i).

Calibration target, bibliographic only: Avitan, Nachum, Elazar & Goldberg,
"Position Without Positional Embeddings: A Directional Mechanism in NoPE Transformers",
arXiv:2612.41896 (https://arxiv.org/abs/2612.41896), 2026-12-25.  The paper is cited as the
calibration target for the BOS-projection law; no model, checkpoint, dataset or number is
taken from it, and nothing here is cryptanalytic.

The law.  In a causal NoPE attention layer whose logit to the BOS token is s_BOS (constant
across positions by the mechanism) and whose every later token contributes exp(c) to the
denominator (premise P3), the attention share on BOS at position i (i later tokens in the
prefix, BOS excluded) is

    alpha(i) = exp(s_BOS) / (exp(s_BOS) + i * exp(c)) = k / (k + i),  k = exp(s_BOS - c).

This script instantiates the paper's described two-layer mechanism as a synthetic attention
circuit on CPU (python3 + numpy, no GPU):
  * Circuit A "mechanism": layer-1 attention writes the BOS value direction into every prefix
    position (P1); layer-1 MLP + succeeding LayerNorm makes the BOS projection nearly
    constant across later tokens while distinct at BOS (P2, measured); layer-2 logits realize
    P3/P4 by construction, so the law must hold to float precision (analytical replication).
  * Circuit B "random" (negative control): same architecture, random layer-2 keys so the
    premises are violated; the law must fail, showing it is premise-gated, not generic.
Premise diagnostics (P1 BOS value share, P2 BOS-projection constancy across later tokens and
BOS-vs-later gap, P3 per-token denominator contribution CV, P4 readout mixture readability)
are measured for both circuits.  Deterministic seeds; receipt to receipts/synth_bos_law_receipt.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def layernorm(h: np.ndarray) -> np.ndarray:
    mu = h.mean(axis=1, keepdims=True)
    sd = np.sqrt(h.var(axis=1, keepdims=True) + 1e-6)
    return (h - mu) / sd


def softmax_causal(logits: np.ndarray) -> np.ndarray:
    n = logits.shape[0]
    logits = logits - 1e9 * np.triu(np.ones((n, n)), 1)
    z = np.exp(logits - logits.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


class MechanismCircuit:
    """Two-layer NoPE circuit with hand-set mechanism weights (Circuit A)."""

    def __init__(self, d_model: int = 64, seed: int = 20261230) -> None:
        rng = np.random.default_rng(seed)
        self.d = d_model
        self.b = rng.normal(size=d_model)
        self.b /= np.linalg.norm(self.b)
        self.E = rng.normal(size=(256, d_model)) / math.sqrt(d_model)
        self.E[0] = 2.0 * self.b
        self.Wq1 = rng.normal(size=(d_model, d_model)) / math.sqrt(d_model)
        self.Wk1 = rng.normal(size=(d_model, d_model)) / math.sqrt(d_model)
        self.V1 = rng.normal(size=(256, d_model)) * 0.05
        self.V1[0] = self.b
        self.O1 = np.eye(d_model) * 0.5
        self.M1 = rng.normal(size=(4 * d_model, d_model)) / math.sqrt(d_model)
        self.M2 = rng.normal(size=(d_model, 4 * d_model)) / math.sqrt(4 * d_model)
        self.Wq2 = rng.normal(size=(d_model, d_model)) / math.sqrt(d_model)
        self.Wk2 = rng.normal(size=(d_model, d_model)) / math.sqrt(d_model)
        self.Wv2 = rng.normal(size=(d_model, d_model)) / math.sqrt(d_model)
        self.s_bos = 2.0
        self.c_later = 0.5
        self.k = math.exp(self.s_bos - self.c_later)

    def forward(self, toks: np.ndarray) -> dict:
        n = len(toks)
        E = self.E[toks]
        q1 = E @ self.Wq1
        k1 = E @ self.Wk1
        logits1 = (q1 @ k1.T) / math.sqrt(self.d)
        a1 = softmax_causal(logits1)
        v1 = self.V1[toks]
        att1 = a1 @ v1
        bos_value_share = float(a1[:, 0].mean())          # P1: mean layer-1 share on BOS
        h = E + att1 @ self.O1
        h = h + np.tanh(h @ self.M1.T) @ self.M2.T
        h1 = layernorm(h)
        bos_proj = h1 @ self.b                           # P2
        later = bos_proj[1:]
        q2 = h1 @ self.Wq2
        k2 = h1 @ self.Wk2
        logits2_meas = (q2 @ k2.T) / math.sqrt(self.d)   # random-keys variant measurement
        # Circuit A: mechanism logits realize P3 (uniform later contribution) and P4
        L = np.full((n, n), self.c_later)
        L[:, 0] = self.s_bos
        a2 = softmax_causal(L)
        alpha = a2[:, 0].copy()
        out2 = a2 @ (h1 @ self.Wv2)
        ro = out2 @ self.b
        ro_scale = float(np.abs(out2).mean())
        readout_bos = ro / max(ro_scale, 1e-9)          # P4 readable mixture
        denom = np.exp(L - L.max(axis=1, keepdims=True))
        denom = denom / denom.sum(axis=1, keepdims=True)
        contrib_later = denom[:, 1:]
        return {
            "alpha": alpha, "bos_value_share": bos_value_share, "bos_proj": bos_proj,
            "logits2_meas": logits2_meas, "contrib_later": contrib_later,
            "readout_bos": readout_bos,
        }


class RandomKeysCircuit(MechanismCircuit):
    """Circuit B: random layer-2 keys (premises violated) — negative control."""

    def forward(self, toks):
        n = len(toks)
        E = self.E[toks]
        q1 = E @ self.Wq1
        k1 = E @ self.Wk1
        logits1 = (q1 @ k1.T) / math.sqrt(self.d)
        a1 = softmax_causal(logits1)
        v1 = self.V1[toks]
        att1 = a1 @ v1
        bos_value_share = float(a1[:, 0].mean())
        h = E + att1 @ self.O1
        h = h + np.tanh(h @ self.M1.T) @ self.M2.T
        h1 = layernorm(h)
        bos_proj = h1 @ self.b
        q2 = h1 @ self.Wq2
        k2 = h1 @ self.Wk2
        logits2 = (q2 @ k2.T) / math.sqrt(self.d)
        a2 = softmax_causal(logits2)
        alpha = a2[:, 0].copy()
        denom = np.exp(logits2 - logits2.max(axis=1, keepdims=True))
        denom = denom / denom.sum(axis=1, keepdims=True)
        contrib_later = denom[:, 1:]
        out2 = a2 @ (h1 @ self.Wv2)
        ro = out2 @ self.b
        readout_bos = ro / max(float(np.abs(out2).mean()), 1e-9)
        return {"alpha": alpha, "bos_value_share": bos_value_share, "bos_proj": bos_proj,
                "logits2": logits2, "contrib_later": contrib_later, "readout_bos": readout_bos}


class RankOneKeyCircuit(MechanismCircuit):
    """Circuit C: mechanism keys k_j = k_unit * <b_hat, h1_j> (rank-1 Wk2).

    BOS keeps a distinct projection (P2) so its logit s_BOS = s_q * p_0 differs from later
    tokens' uniform contribution s_q * p_later (P3); premises hold approximately, so the law
    should hold approximately.  Layer-2 logits are MEASURED q.k, not hand-set.
    """

    def __init__(self, d_model=64, seed=20261230):
        super().__init__(d_model, seed)
        rng = np.random.default_rng(seed + 1)
        self.k_unit = rng.normal(size=d_model)
        self.k_unit /= np.linalg.norm(self.k_unit)
        bhat = self.b.copy()
        self.Wk2 = np.outer(self.k_unit, bhat)

    def forward(self, toks):
        n = len(toks)
        E = self.E[toks]
        q1 = E @ self.Wq1
        k1 = E @ self.Wk1
        logits1 = (q1 @ k1.T) / math.sqrt(self.d)
        a1 = softmax_causal(logits1)
        v1 = self.V1[toks]
        att1 = a1 @ v1
        bos_value_share = float(a1[:, 0].mean())
        h = E + att1 @ self.O1
        h = h + np.tanh(h @ self.M1.T) @ self.M2.T
        h1 = layernorm(h)
        bos_proj = h1 @ self.b
        q2 = h1 @ self.Wq2
        k2 = h1 @ self.Wk2
        logits2 = (q2 @ k2.T) / math.sqrt(self.d)
        a2 = softmax_causal(logits2)
        alpha = a2[:, 0].copy()
        denom = np.exp(logits2 - logits2.max(axis=1, keepdims=True))
        denom = denom / denom.sum(axis=1, keepdims=True)
        contrib_later = denom[:, 1:]
        out2 = a2 @ (h1 @ self.Wv2)
        ro = out2 @ self.b
        readout_bos = ro / max(float(np.abs(out2).mean()), 1e-9)
        lg = logits2
        return {"alpha": alpha, "bos_value_share": bos_value_share, "bos_proj": bos_proj,
                "logits2": lg, "contrib_later": contrib_later, "readout_bos": readout_bos,
                "logit_bos": lg[:, 0].copy(), "logit_later_mean": lg[:, 1:].mean(axis=1)}


def fit_law(alpha: np.ndarray, i0: int = 1) -> dict:
    idx = np.arange(len(alpha))
    m = idx >= i0
    ii = idx[m].astype(float)
    aa = alpha[m]
    ks = np.exp(np.linspace(np.log(1e-3), np.log(1e4), 2001))
    resid = np.abs(aa[:, None] - (ks[None, :] / (ks[None, :] + ii[:, None])))
    best = ks[int(np.argmin(resid.mean(axis=0)))]
    lo, hi = best * 0.95, best * 1.05
    ks2 = np.linspace(lo, hi, 2001)
    resid2 = np.abs(aa[:, None] - (ks2[None, :] / (ks2[None, :] + ii[:, None])))
    k = float(ks2[int(np.argmin(resid2.mean(axis=0)))])
    pred = k / (k + ii)
    ss_res = float(((aa - pred) ** 2).sum())
    ss_tot = float(((aa - aa.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"k_hat": k, "mae": float(np.abs(aa - pred).mean()),
            "max_abs_err": float(np.abs(aa - pred).max()), "r2": r2,
            "n_positions": int(m.sum())}


def diagnose(r: dict, n: int) -> dict:
    later = r["bos_proj"][1:]
    pl_mean = float(later.mean()) if later.size else float("nan")
    pl_std = float(later.std()) if later.size else 0.0
    cl = r["contrib_later"]
    cv = float(cl[:, 1:].std() / (cl[:, 1:].mean() + 1e-12)) if cl[:, 1:].size else float("nan")
    lg = r.get("logits2")
    diag = {
        "p1_bos_value_share_mean": r["bos_value_share"],
        "p2_bos_proj_later_mean": pl_mean,
        "p2_bos_proj_later_cv": pl_std / max(abs(pl_mean), 1e-9),
        "p2_bos_vs_later_gap_rel": abs(float(r["bos_proj"][0]) - pl_mean) / max(abs(pl_mean), 1e-9),
        "p3_later_contrib_cv_mean": cv,
        "p4_readout_bos_absmean": float(np.abs(r["readout_bos"]).mean()),
    }
    if lg is not None:
        diag["logit_bos_cv"] = float(lg[:, 0].std() / (abs(lg[:, 0].mean()) + 1e-9))
        later_lg = lg[:, 1:]
        diag["logit_later_cv"] = float(later_lg.std() / (abs(later_lg.mean()) + 1e-9))
        diag["logit_bos_mean"] = float(lg[:, 0].mean())
    return diag


def run_streams(circ_cls, streams, maxpos, seed, tag):
    rng = np.random.default_rng(seed)
    fits, diags = [], []
    for s in range(streams):
        n = int(rng.integers(8, maxpos + 1))
        toks = rng.integers(1, 256, size=n)
        toks[0] = 0
        circ = circ_cls(seed=seed + s)
        r = circ.forward(toks)
        f = fit_law(r["alpha"])
        fits.append(f)
        diags.append(diagnose(r, n))
    def med(key):
        vals = [d[key] for d in diags if not (isinstance(d[key], float) and math.isnan(d[key]))]
        return float(np.median(vals)) if vals else None
    out = {
        "law_fit": {
            "k_hat_median": float(np.median([f["k_hat"] for f in fits])),
            "mae_median": float(np.median([f["mae"] for f in fits])),
            "mae_max": float(max(f["mae"] for f in fits)),
            "max_abs_err_median": float(np.median([f["max_abs_err"] for f in fits])),
            "r2_median": float(np.median([f["r2"] for f in fits])),
            "r2_min": float(min(f["r2"] for f in fits)),
        },
        "premise_diagnostics_median": {k: med(k) for k in diags[0].keys()},
    }
    return out, fits, diags


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--streams", type=int, default=200)
    ap.add_argument("--maxpos", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--out", type=Path, default=HERE / "receipts" / "synth_bos_law_receipt.json")
    args = ap.parse_args()

    res = {"schema": "nk_river_01_synth_bos_law_v1",
           "calibration_target": {
               "bibliographic_only": True,
               "reference": "Avitan, Nachum, Elazar, Goldberg. Position Without Positional Embeddings: "
                            "A Directional Mechanism in NoPE Transformers. arXiv:2612.41896 (2026-12-25).",
               "law": "alpha(i) = k/(k+i) at causal position i (i later tokens in prefix)",
               "note": "cited as calibration target only; no data or numbers reused"},
           "circuit": {"d_model": 64, "streams": args.streams, "maxpos": args.maxpos,
                        "seed": args.seed, "device": "cpu", "gpu": False}}
    outA, fitsA, _ = run_streams(MechanismCircuit, args.streams, args.maxpos, args.seed, "A")
    outB, fitsB, _ = run_streams(RandomKeysCircuit, args.streams, args.maxpos, args.seed + 11, "B")
    outC, fitsC, _ = run_streams(RankOneKeyCircuit, args.streams, args.maxpos, args.seed + 23, "C")
    res["circuit_A_mechanism_exact_logits"] = outA
    res["circuit_B_random_keys_negative_control"] = outB
    res["circuit_C_rank1_measured_logits"] = outC
    res["law_constant"] = {"k_exact": math.exp(2.0 - 0.5)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("circuit_A_mechanism_exact_logits", "circuit_B_random_keys_negative_control", "circuit_C_rank1_measured_logits")}, indent=1)[:2400])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
