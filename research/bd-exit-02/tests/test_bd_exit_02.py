#!/usr/bin/env python3
"""Unit tests for BD-EXIT-02 cohorts, schedules, MAC accounting, controllers, and NI stats."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_02.cohorts import ALL_FAMILIES, FORBIDDEN_SEED_RANGES, SealedReserveFirewall, build_reconciliation_cohorts  # noqa: E402
from bd_exit_02.controllers import (  # noqa: E402
    build_margin_features_sequence,
    eval_logistic_score,
    fit_standardized_logistic_cv,
    fit_tuned_lens_heads_per_step,
    paired_root_bootstrap_ni,
)
from bd_exit_02.flops import (  # noqa: E402
    block_macs_full_seq,
    block_macs_last_token_cached,
    macs_full_order,
    stage_macs_jvp_fd6,
)
from bd_exit_02.schedules import Q1_ORDER, Q2_ORDER, get_fixed_reference_schedules, get_ladder  # noqa: E402


def test_firewall_blocks_prior_and_sealed_bands():
    fw = SealedReserveFirewall()
    for lo, hi, tag in FORBIDDEN_SEED_RANGES:
        with pytest.raises(ValueError, match=tag):
            fw.check_seed(lo)
        with pytest.raises(ValueError, match=tag):
            fw.check_seed(hi)
    assert fw.sealed_reads == 2 * len(FORBIDDEN_SEED_RANGES)


def test_cohorts_six_families_disjoint_and_opposite_twins():
    out = build_reconciliation_cohorts(roots_per_family_split={"train": 4, "cal": 3, "test": 4})
    assert out["manifest"]["firewall"]["sealed_reads"] == 0
    seen_roots, seen_hashes = set(), set()
    for sp in ("train", "cal", "test"):
        plays = out["splits"][sp]
        by_r: dict[str, list[dict]] = {}
        for p in plays:
            assert p["prompt_sha256"] not in seen_hashes
            seen_hashes.add(p["prompt_sha256"])
            assert p["family"] in ALL_FAMILIES
            by_r.setdefault(p["root_id"], []).append(p)
        for rid, ps in by_r.items():
            assert rid not in seen_roots
            seen_roots.add(rid)
            assert len(ps) == 2
            assert ps[0]["gold_cand_idx"] != ps[1]["gold_cand_idx"]


def test_schedules_preserve_typed_order_and_match_44v():
    for arm in ("30m_q1_ord", "30m_q2_ord"):
        ord_full = Q1_ORDER if "q1" in arm else Q2_ORDER
        assert len(ord_full) == 44
        for stype in ("typed", "native_prefix"):
            lad = get_ladder(arm, stype)
            assert lad[-1]["total_visits"] == 44
            for d in lad:
                assert 4 + 4 * (d["stage_k"] + 1) + len(d["tail"]) == d["total_visits"]
                assert d["gross_saved"] == 44 - d["total_visits"]
                if stype == "typed":
                    seq = ord_full[: d["visit"] + 1] + d["tail"]
                    # Must always visit A(4..7) -> B(8..11) -> M(12..15) -> C(16..23) before exiting!
                    assert set(range(24)).issubset(set(seq))
        refs = get_fixed_reference_schedules(arm)
        for name, seq in refs.items():
            assert len(seq) == int(name.split("_")[-1].rstrip("v"))


def test_macs_scaling_and_jvp_cheaper_than_full_stage():
    S = 256
    st_full = sum(block_macs_full_seq(p, S) for p in (4, 5, 6, 7))
    st_jvp = stage_macs_jvp_fd6((4, 5, 6, 7), S)
    assert st_jvp < 0.08 * st_full
    assert macs_full_order(Q1_ORDER, S) == macs_full_order(Q2_ORDER, S)
    assert block_macs_last_token_cached(7, S, batch_p=1) < block_macs_full_seq(7, S)


def test_tuned_lens_heads_and_ni_bootstrap():
    rng = np.random.default_rng(42)
    h = rng.normal(size=(40, 3, 16))
    y = np.array([i % 2 for i in range(20)] + [i % 5 for i in range(20)])
    nc = np.array([2] * 20 + [5] * 20)
    # Inject linear signal
    for i in range(20):
        h[i, :, 0] += 3.0 * (1 if y[i] == 1 else -1)
    for i in range(20, 40):
        h[i, :, y[i]] += 3.0
    heads = fit_tuned_lens_heads_per_step(h, y, nc, reg_multiclass=5.0)
    m_bin = build_margin_features_sequence(heads, h[0], 2)
    m_mc = build_margin_features_sequence(heads, h[20], 5)
    assert m_bin.shape == (3, 5) and m_mc.shape == (3, 5)
    assert m_bin[0, 0] > 0.5 and m_mc[0, 0] > 0.5

    mdl = fit_standardized_logistic_cv(
        np.vstack([h[:20, 0, :4], h[20:, 0, :4]]),
        (y >= 1).astype(int),
        [f"R{i//2}" for i in range(40)],
        ["f0", "f1", "f2", "f3"],
    )
    sc = eval_logistic_score(mdl, h[:, 0, :4])
    assert sc.shape == (40,) and np.all((sc >= 0.0) & (sc <= 1.0))

    ni_eq = paired_root_bootstrap_ni([1] * 40, [1] * 40, [f"R{i//2}" for i in range(40)])
    assert ni_eq["ni_pass_2pp"] and ni_eq["delta"] == 0.0
    ni_bad = paired_root_bootstrap_ni([0] * 10 + [1] * 30, [1] * 40, [f"R{i//2}" for i in range(40)])
    assert not ni_bad["ni_pass_2pp"] and ni_bad["delta"] == pytest.approx(-0.25)
