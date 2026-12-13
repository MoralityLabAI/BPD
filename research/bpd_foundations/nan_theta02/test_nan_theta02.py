"""Unit tests for NAN-THETA-02 logic evals, exact McNemar/Holm stats, cross-encoder bridge, and LoopedNanbeigeWrapper."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from types import SimpleNamespace

from .logic_evals import LOGIC_FAMILIES, build_logic_suite, check_answer, extract_answer
from .nanbeige_deep_mod import InterLoopBridge, LoopDecoupledLinear, LoopedNanbeigeWrapper
from .stats_evalmath import compare_arm_vs_base, exact_mcnemar_two_sided, holm_bonferroni
from .theta_embed_bootstrap import apply_bridge, fit_cross_encoder_bridge


def test_logic_suite_disjoint_and_exact():
    suite = build_logic_suite(n_train=16, n_val=8, n_heldout=8, n_retention=8)
    seen_fp = set()
    for sp, items in suite.items():
        for it in items:
            assert it.fingerprint not in seen_fp, f"Duplicate fingerprint across splits: {it.id}"
            seen_fp.add(it.fingerprint)
            pred = extract_answer(it.family, it.gold_trace)
            assert check_answer(it.family, pred, it.gold), f"Gold trace failed extraction: {it.id}"


def test_loop_decoupled_linear_zero_delta_and_loop_separation():
    base = nn.Linear(32, 16, bias=False)
    basis = torch.randn(4, 32)
    mod = LoopDecoupledLinear(base, rank=4, alpha=8.0, mode="loop_decoupled", num_loops=2, theta_basis_v=basis, seed=7)
    x = torch.randn(2, 5, 32)
    # Exact zero-delta identity at initialization (B == 0)
    mod.active_loop = 0
    assert torch.equal(mod(x), base(x))
    mod.active_loop = 1
    assert torch.equal(mod(x), base(x))

    # Modify Loop 1 only -> Loop 0 stays unchanged while Loop 1 diverges!
    with torch.no_grad():
        mod.lora_B[1].fill_(0.25)
    mod.active_loop = 0
    assert torch.equal(mod(x), base(x))
    mod.active_loop = 1
    assert not torch.allclose(mod(x), base(x))


def test_inter_loop_bridge_zero_delta_init():
    br = InterLoopBridge(hidden_size=32, bottleneck=8)
    h_raw = torch.randn(2, 5, 32)
    h_normed = torch.randn(2, 5, 32)
    assert torch.equal(br(h_raw, h_normed), h_normed)


def test_synthetic_looped_kv_cache_exact_parity():
    cfg = SimpleNamespace(
        num_hidden_layers=2,
        num_loops=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        skip_loop_final_norm=False,
        vocab_size=64,
        pad_token_id=0,
        eos_token_id=1,
        attention_bias=False,
    )
    from .nanbeige_deep_mod import _NativeNanbeigeForCausalLM

    torch.manual_seed(123)
    base = _NativeNanbeigeForCausalLM(cfg).eval()
    wrapper = LoopedNanbeigeWrapper(base)

    ids = torch.randint(2, 60, (2, 7))
    mask = torch.ones_like(ids)
    with torch.no_grad():
        full = wrapper.forward(ids, attention_mask=mask, kv_cache=None)
        kv = [None] * (cfg.num_hidden_layers * cfg.num_loops)
        _ = wrapper.forward(ids[:, :-1], attention_mask=mask[:, :-1], kv_cache=kv)
        step = wrapper.forward(ids[:, -1:], attention_mask=mask, kv_cache=kv)
        assert (full[:, -1, :] - step[:, 0, :]).abs().max().item() < 1e-5


def test_ridge_bridge_and_stats():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(120, 64)).astype(np.float32)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    true_W = rng.normal(size=(64, 16)).astype(np.float32)
    Y = X @ true_W
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    W, b, lam, cv = fit_cross_encoder_bridge(X[:100], Y[:100])
    pred = apply_bridge(X[100:], W, b)
    cos = float((pred * Y[100:]).sum(axis=1).mean())
    assert cos > 0.90, f"Expected high bridge alignment, got {cos}"

    # McNemar exact two-sided on (10, 0): 2 * 2^-10 = 1/512
    assert abs(exact_mcnemar_two_sided(10, 0) - (2.0 / 1024.0)) < 1e-12
    hb = holm_bonferroni({"a": 0.001, "b": 0.02, "c": 0.04})
    assert abs(hb["a"] - 0.003) < 1e-12
    assert abs(hb["b"] - 0.04) < 1e-12
    assert abs(hb["c"] - 0.04) < 1e-12


if __name__ == "__main__":
    test_logic_suite_disjoint_and_exact()
    test_loop_decoupled_linear_zero_delta_and_loop_separation()
    test_inter_loop_bridge_zero_delta_init()
    test_synthetic_looped_kv_cache_exact_parity()
    test_ridge_bridge_and_stats()
    print("ALL_NAN_THETA02_UNIT_TESTS_PASSED")
