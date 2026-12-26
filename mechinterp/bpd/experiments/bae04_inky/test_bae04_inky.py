#!/usr/bin/env python3
"""Offline unit tests for BAE-04-INKY (zero network, zero GPU required)."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.bae04_inky.codecs_and_observers import (
    RemoteDenseTrajBAE,
    RemoteFlatPositron,
    RemoteLoopedBidirBAE,
    RemoteLoopedGatedBAE,
    RemoteTopKSAE,
    RemoteTopKSAEVJPHead,
    budget_layout,
    geometry_stats_np,
    holm_bonferroni,
    pack_dense_fp16,
    pack_sparse_u16_fp16,
    paired_root_test,
    unpack_dense_fp16,
    unpack_sparse_u16_fp16,
)
from mechinterp.bpd.experiments.bae04_inky.stagecraft_roots import (
    REGIMES,
    flatten_plays,
    generate_bae04_stagecraft_splits,
)


def test_stagecraft_roots_disjoint_and_zero_leakage() -> None:
    data = generate_bae04_stagecraft_splits()
    man = data["manifest"]
    assert man["contest_independent"] is True
    assert man["seed_band"] == [980001, 980102]
    assert man["splits"]["train"]["n_roots"] == 72
    assert man["splits"]["eval"]["n_roots"] == 30

    tr_plays = flatten_plays(data["splits"]["train"])
    ev_plays = flatten_plays(data["splits"]["eval"])
    assert len(tr_plays) == 144 and len(ev_plays) == 60

    tr_h = {p["prompt_sha256"] for p in tr_plays}
    ev_h = {p["prompt_sha256"] for p in ev_plays}
    assert tr_h.isdisjoint(ev_h)
    assert len(tr_h) == 144 and len(ev_h) == 60

    # Minimal-edit counterfactual twin check + zero leakage
    for sp in ("train", "eval"):
        regs = {r["regime"] for r in data["splits"][sp]}
        assert regs == set(REGIMES)
        for r in data["splits"][sp]:
            p0 = r["plays"]["orig_sat_void"]
            p1 = r["plays"]["orig_unsat_active"]
            assert p0["gt_status"] == "VOID" and p0["gt_label"] == 0
            assert p1["gt_status"] == "ACTIVE" and p1["gt_label"] == 1
            assert p0["pivot_rule"] == p1["pivot_rule"]
            for txt in (p0["prompt"], p1["prompt"]):
                assert not re.search(r"\b(UNSAT|UNIQUE|ground_truth|x_star|planted)\b", txt, re.I)


def test_bit_exact_wire_byte_packing_256_and_512() -> None:
    rng = np.random.default_rng(7)
    for b in (256, 512):
        lay = budget_layout(b, n_passes=3)
        assert lay["dense_bytes_exact"] == b
        assert lay["sparse_bytes_exact"] == b
        z = rng.normal(size=(lay["k_dense_traj"],)).astype(np.float32)
        buf_d = pack_dense_fp16(z, b)
        assert len(buf_d) == b
        z_back = unpack_dense_fp16(buf_d, lay["k_dense_traj"])
        assert np.allclose(z_back, z.astype(np.float16).astype(np.float32))

        k_sp = lay["k_sparse_single"]
        atoms = rng.integers(0, 4096, size=(k_sp,))
        slots = np.repeat(np.arange(3), lay["k_sparse_per_pass"])
        vals = rng.uniform(0.01, 5.0, size=(k_sp,)).astype(np.float32)
        buf_s = pack_sparse_u16_fp16(atoms, vals, b, slot_ids=slots)
        assert len(buf_s) == b
        sl_b, at_b, vl_b = unpack_sparse_u16_fp16(buf_s)
        assert np.array_equal(sl_b, slots)
        assert np.array_equal(at_b, atoms)
        assert np.allclose(vl_b, vals.astype(np.float16).astype(np.float32))


def test_observers_forward_and_fp16_roundtrip() -> None:
    torch.manual_seed(0)
    N, P, D = 8, 3, 64
    H = torch.randn(N, P, D)
    X_flat = H.reshape(N, P * D)

    sae = RemoteTopKSAE(D, 256, k_active=16)
    x_hat, vals, idx = sae(H[:, 0], quantize_fp16=True)
    assert x_hat.shape == (N, D) and vals.shape == (N, 16) and idx.shape == (N, 16)

    bae = RemoteDenseTrajBAE(P * D, k_lat=32)
    xh, z = bae(X_flat, quantize_fp16=True)
    assert xh.shape == (N, P * D) and z.shape == (N, 32)

    fwd = RemoteLoopedGatedBAE(D, k_lat=24)
    zf, hf = fwd(H, quantize_fp16=True)
    assert zf.shape == (N, P, 24) and hf.shape == (N, P, D)

    bidir = RemoteLoopedBidirBAE(D, k_lat=24)
    zb, hb, lb, dis = bidir(H, quantize_fp16=True)
    assert zb.shape == (N, P, 24) and hb.shape == (N, P, D) and lb.shape == (N, P, D) and dis.shape == (N, P)

    pos = RemoteFlatPositron(P * D, k_lat=24)
    zp, hp, lp = pos(X_flat, quantize_fp16=True)
    assert zp.shape == (N, 24) and hp.shape == (N, P * D) and lp.shape == (N, P * D)

    sae_vjp = RemoteTopKSAEVJPHead(D, 256, k_active=16, r_vjp=8)
    f, hs, ls, _ = sae_vjp(H[:, 0], quantize_fp16=True)
    assert f.shape == (N, 256) and hs.shape == (N, D) and ls.shape == (N, D)


def test_geometry_and_paired_stats() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(size=(40, 64)) + np.linspace(-5, 5, 64)[None, :]
    g = geometry_stats_np(X)
    assert g["effective_rank"] > 10.0
    assert abs(g["kurt_ctrD"]) < 2.0

    a = np.linspace(0.05, 0.15, 24)
    b = a + 0.08
    res = paired_root_test(a, b, n_boot=500, seed=1)
    assert res["mean_diff_a_minus_b"] < 0 and res["ci95_hi"] < 0 and res["wilcoxon_p"] < 1e-4
    adj = holm_bonferroni({"h1": 0.001, "h2": 0.04, "h3": 0.2})
    assert adj["h1"] <= adj["h2"] <= adj["h3"]
