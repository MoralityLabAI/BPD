#!/usr/bin/env python3
"""Unit tests for BD-EXIT-04: cohort firewall, entity disjointness, JSON scorer, reuse ladders, frozen bundle integrity."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_04.caterpillar_runner import Q1_ORDER, Q2_ORDER, get_mt_reuse_ladder, get_reuse_ladder  # noqa: E402
from bd_exit_04.cohorts import (  # noqa: E402
    _FRESH04_SC_POOL,
    _PRIOR_EXPOSED_SC_POOLS,
    _TRAIN_CAL_SC_POOLS,
    SealedReserveFirewall,
    build_fresh04_test_cohorts,
    score_multitoken_json,
)
from bd_exit_04.stopping_heads import json_sha256  # noqa: E402


def test_firewall_blocks_all_prior_and_sealed_bands():
    fw = SealedReserveFirewall(allow_train_cal_492=False)
    for bad in (64001, 2027800001, 2027910001, 2027960048, 2028010001, 2028060020):
        with pytest.raises(ValueError):
            fw.check_seed(bad)
    assert fw.sealed_reads == 6


def test_fresh04_cohorts_disjoint_and_zero_sealed():
    for kt in ("keys", "nodes", "auditors"):
        fset = set(_FRESH04_SC_POOL[kt])
        assert fset.isdisjoint(_PRIOR_EXPOSED_SC_POOLS[kt])
        assert fset.isdisjoint(set(_TRAIN_CAL_SC_POOLS["train"][kt]))
        assert fset.isdisjoint(set(_TRAIN_CAL_SC_POOLS["cal"][kt]))
    out = build_fresh04_test_cohorts(tok=None, st_roots_per_family=20, mt_roots_per_family=30)
    m = out["manifest"]
    assert m["firewall"]["sealed_reads"] == 0
    assert m["fresh04_st_test"]["n_roots"] == 120
    assert m["fresh04_st_test"]["n_plays"] == 240
    assert m["fresh04_mt_test"]["n_roots"] == 90
    assert m["fresh04_mt_test"]["n_plays"] == 180


def test_reuse_ladders_preserve_typed_first_passes():
    for arm, order in (("30m_q1_ord", Q1_ORDER), ("30m_q2_ord", Q2_ORDER)):
        first_seen = {}
        for v, phys in enumerate(order):
            first_seen.setdefault(phys, v)
        for lfn, protect_m41 in ((get_reuse_ladder, False), (get_mt_reuse_ladder, True)):
            ladder = lfn(arm)
            for step in ladder:
                bset = set(step["bypass_visits"])
                assert step["exact_visits"] + len(bset) == 44
                for phys, fv in first_seen.items():
                    assert fv not in bset, f"{arm} {step['name']} bypassed first pass v={fv} phys={phys}"
                for bv in bset:
                    assert bv > step["decision_visit"]
                if protect_m41:
                    assert bset.isdisjoint(set(range(32, 36))), f"{arm} {step['name']} bypassed M4_1!"


def test_multitoken_json_scorer():
    kv_play = {"style": "mt_kv_json", "gold_json": {"overridden": True, "resolved_key": "K01_22", "value": "V519"}}
    assert score_multitoken_json('{"overridden":true,"resolved_key":"K01_22","value":"V519"}', kv_play)["exact_match"] == 1
    assert score_multitoken_json('{"overridden":false,"resolved_key":"K01_22","value":"V519"}', kv_play)["exact_match"] == 0
    assert score_multitoken_json("not json", kv_play)["json_valid"] == 0

    lg_play = {"style": "mt_logic_json", "gold_json": {"next_module": "M3", "ready_count": 2}}
    assert score_multitoken_json('{"next_module":"M3","ready_count":2}', lg_play)["exact_match"] == 1
    assert score_multitoken_json('{"next_module":"M3","ready_count":3}', lg_play)["exact_match"] == 0


def test_frozen_bundles_integrity_if_present():
    fdir = ROOT / "frozen_heads"
    for arm in ("30m_q1_ord", "30m_q2_ord"):
        fp = fdir / f"frozen_{arm}.json"
        if not fp.exists():
            continue
        b = json.loads(fp.read_text(encoding="utf-8"))
        sha = b.pop("bundle_sha256")
        assert json_sha256(b) == sha
        assert (fdir / b["weights_npz_file"]).exists()
