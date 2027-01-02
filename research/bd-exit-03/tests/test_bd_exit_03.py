#!/usr/bin/env python3
"""Unit tests for BD-EXIT-03: cohort firewall, entity disjointness, NumPy-vs-GPU head parity, gate logic."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_03.cohorts import (  # noqa: E402
    _FRESH_TEST_SC_POOL,
    _PRIOR_492_POOLS,
    SealedReserveFirewall,
    build_fresh_test_cohort,
)
from bd_exit_03.stopping_heads import (  # noqa: E402
    eval_jvp_surrogate,
    eval_linear_standardized,
    eval_mlp_stop_head,
    json_sha256,
)


def test_firewall_blocks_prior_492_and_sealed_bands():
    fw = SealedReserveFirewall()
    for bad in (64001, 2027800001, 2027910001, 2027960048):
        with pytest.raises(ValueError):
            fw.check_seed(bad)
    assert fw.sealed_reads == 4


def test_fresh_cohort_disjoint_and_zero_sealed():
    for kt in ("keys", "nodes", "auditors"):
        assert set(_FRESH_TEST_SC_POOL[kt]).isdisjoint(_PRIOR_492_POOLS[kt])
    out = build_fresh_test_cohort(tok=None, roots_per_family=20)
    m = out["manifest"]
    assert m["firewall"]["sealed_reads"] == 0
    assert m["n_roots"] == 120
    assert m["n_plays"] == 240
    assert len({p["prompt_sha256"] for p in out["plays"]}) == 240


def test_numpy_vs_torch_head_parity():
    rng = np.random.default_rng(7)
    D = 2052
    x = rng.normal(size=(5, D)).astype(np.float32)

    # Linear standardized parity
    mu = rng.normal(size=(D,)).astype(np.float32)
    sd = np.abs(rng.normal(size=(D,)).astype(np.float32)) + 0.5
    w = rng.normal(size=(D,)).astype(np.float32) * 0.05
    b = 0.23
    m_lin = {"mean": mu.tolist(), "std": sd.tolist(), "weights": w.tolist(), "bias": b}
    p_np = eval_linear_standardized(m_lin, x)
    xt = torch.tensor(x)
    p_th = torch.sigmoid(torch.clamp((xt - torch.tensor(mu)) / torch.tensor(sd), -8.0, 8.0) @ torch.tensor(w) + b).numpy()
    assert np.max(np.abs(p_np - p_th)) < 1e-5

    # Surrogate parity
    W_jvp = rng.normal(size=(D, 6)).astype(np.float32) * 0.02
    b_jvp = rng.normal(size=(6,)).astype(np.float32) * 0.1
    tw = rng.normal(size=(6,)).astype(np.float32)
    tb = -0.15
    m_sur = {"mean": mu.tolist(), "std": sd.tolist(), "W_jvp": W_jvp.tolist(), "b_jvp": b_jvp.tolist(), "teacher_w": tw.tolist(), "teacher_b": tb}
    p_np2 = eval_jvp_surrogate(m_sur, x)
    xs = torch.clamp((xt - torch.tensor(mu)) / torch.tensor(sd), -8.0, 8.0)
    jh = torch.clamp(xs @ torch.tensor(W_jvp) + torch.tensor(b_jvp), -8.0, 8.0)
    p_th2 = torch.sigmoid(jh @ torch.tensor(tw) + tb).numpy()
    assert np.max(np.abs(p_np2 - p_th2)) < 1e-5

    # MLP parity
    W1 = rng.normal(size=(32, D)).astype(np.float32) * 0.02
    b1 = rng.normal(size=(32,)).astype(np.float32) * 0.1
    w2 = rng.normal(size=(32,)).astype(np.float32) * 0.1
    b2 = 0.07
    m_mlp = {"mean": mu.tolist(), "std": sd.tolist(), "W1": W1.tolist(), "b1": b1.tolist(), "w2": w2.tolist(), "b2": b2}
    p_np3 = eval_mlp_stop_head(m_mlp, x)
    p_th3 = torch.sigmoid(torch.nn.functional.silu(xs @ torch.tensor(W1).T + torch.tensor(b1)) @ torch.tensor(w2) + b2).numpy()
    assert np.max(np.abs(p_np3 - p_th3)) < 1e-5


def test_online_state_vec_parity_with_offline():
    from bd_exit_03.stopping_heads import build_cheap_traj_features, build_step_state_matrix
    from scripts.run_online_test import _build_state_vec_gpu

    rng = np.random.default_rng(123)
    H = rng.normal(size=(2, 5, 1024)).astype(np.float32)
    traj = build_cheap_traj_features(H.astype(np.float64))
    for i in range(2):
        h_prev = None
        for s in range(5):
            off = build_step_state_matrix(H, traj, s)[i]
            h_cur = torch.tensor(H[i, s], dtype=torch.float32)
            on = _build_state_vec_gpu(h_cur, h_prev).numpy()
            h_prev = h_cur.clone()
            assert np.max(np.abs(off - on)) < 1e-4, f"Mismatch at play={i} step={s}"


def test_frozen_bundles_sha_integrity_if_present():
    fdir = ROOT / "frozen_heads"
    for arm in ("30m_q1_ord", "30m_q2_ord"):
        fp = fdir / f"frozen_{arm}_typed.json"
        if not fp.exists():
            continue
        b = json.loads(fp.read_text(encoding="utf-8"))
        sha = b.pop("bundle_sha256")
        assert json_sha256(b) == sha
        assert (fdir / b["weights_npz_file"]).exists()
