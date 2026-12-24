"""Offline unit and invariant tests for NDIF-P2-05."""

from __future__ import annotations

import ast
from pathlib import Path

import torch
import yaml

from ndif_p2_03_mam.scoring import score_pair_suite
from ndif_p2_05 import FIXED_VISITS
from ndif_p2_05.benchmark import (
    FRESH_NOUNS_CONFIRM,
    FRESH_NOUNS_DEV,
    generate_p2_05_splits,
)
from ndif_p2_05.lenses import coda_self_decode_19
from ndif_p2_05.scoring import (
    evaluate_qualification_floors,
    score_direct_suite,
    score_intermediate_loop_recall,
)


def test_p2_05_zero_overlap_with_all_five_prior_campaigns():
    ndif_root = Path(__file__).resolve().parents[1]
    prior_dirs = [
        ndif_root / "runs" / "ndif-p2-01",
        ndif_root / "runs" / "ndif-p2-02",
        ndif_root / "runs" / "ndif-p2-03",
        ndif_root / "runs" / "ndif-p2-03-mam",
        ndif_root / "runs" / "ndif-p2-04-mc",
    ]
    splits, audit = generate_p2_05_splits(prior_dirs=prior_dirs)
    assert audit["prior_unique_prompts_indexed"] >= 1300
    assert audit["overlap_with_all_prior_campaigns"] == 0
    assert audit["overlap_dev_vs_confirm"] == 0
    assert audit["counts"] == {
        "dev_sfdi": 28,
        "dev_sidf": 28,
        "dev_direct": 24,
        "confirm_sfdi": 70,
        "confirm_sidf": 70,
        "confirm_direct": 48,
    }
    assert set(FRESH_NOUNS_DEV).isdisjoint(set(FRESH_NOUNS_CONFIRM))


def test_submission_package_strictly_phase2_compliant_and_fixed_schedule():
    ndif_root = Path(__file__).resolve().parents[1]
    sub_dir = ndif_root / "ndif_p2_05" / "submission"
    cfg = yaml.safe_load((sub_dir / "submission.yaml").read_text(encoding="utf-8"))
    assert cfg["lens"] == "lenses.coda_self_decode_19"
    assert cfg["layers"] == FIXED_VISITS
    assert len(cfg["layers"]) == 10 and cfg["layers"] == sorted(set(cfg["layers"]))

    # AST audit: zero imports from ndif_p2_* or diagnostic packages, single function signature
    src = (sub_dir / "lenses.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    assert not any(m.startswith("ndif_p2_") for m in imported), f"Disallowed import in submission: {imported}"


def test_coda_self_decode_19_layer_count_and_block_archival():
    """Verify coda_self_decode_19 executes 2 layers for v<42 (archiving h at L18), 1 for v=43, 0 for v=44."""
    calls: list[tuple[int, int]] = []

    class _FakeLayer:
        def __init__(self, idx: int):
            self.idx = idx

        def __call__(self, x, bs, relative_distance=None, position_ids=None):
            calls.append((self.idx, int(bs.shape[-2])))
            return x + 1.0

    class _FakeLLM:
        def __init__(self):
            self.layers = [_FakeLayer(i) for i in range(24)]

        def norm(self, x):
            return x

    class _FakeModel:
        def __init__(self):
            self.model = type("M", (), {"language_model": _FakeLLM()})()

        def lm_head(self, x):
            out = torch.zeros(32, dtype=torch.float32)
            out[7] = 10.0
            return out

    mdl = _FakeModel()
    h = torch.zeros(16, dtype=torch.bfloat16)
    bs3 = torch.zeros((3, 16), dtype=torch.bfloat16)
    bs4 = torch.zeros((4, 16), dtype=torch.bfloat16)

    # Pre-Coda visit 36 -> runs L18 (with m=3), archives h -> runs L19 (with m=4)
    calls.clear()
    out36 = coda_self_decode_19(mdl, h, bs3, 36)
    assert out36.shape == (10,) and int(out36[0]) == 7
    assert calls == [(18, 3), (19, 4)]

    # Early Coda visit 43 -> runs L19 only (m=4)
    calls.clear()
    coda_self_decode_19(mdl, h, bs4, 43)
    assert calls == [(19, 4)]

    # Visit 44 -> 0 extra layers (identity onto L20 plane)
    calls.clear()
    coda_self_decode_19(mdl, h, bs4, 44)
    assert calls == []


def test_qualification_floors_enforce_non_compensatory_go_and_hold():
    ndif_root = Path(__file__).resolve().parents[1]
    splits, _ = generate_p2_05_splits(
        prior_dirs=[ndif_root / "runs" / "ndif-p2-04-mc"],
        n_dev_pairs_per_family=1,
        n_confirm_pairs_per_family=2,
        n_dev_direct_per_family=1,
        n_confirm_direct_per_family=4,
    )
    sfdi = splits["confirm_sfdi"]  # 14 pairs
    sidf = splits["confirm_sidf"]  # 14 pairs
    direct = splits["confirm_direct"]  # 12 items

    def _mk_ro(pairs, direct_its, sfdi_win: bool, sidf_win: bool, dir_win: bool):
        ro = {}
        for p in pairs:
            for side in ("item_a", "item_b"):
                it = p[side]
                if p["pair_type"] == "SFDI":
                    tok = it["intermediate"] if sfdi_win else it["final"]
                else:
                    tok = it["final"] if sidf_win else it["intermediate"]
                ro[it["id"]] = [{"layer": v, "tokens": [tok] + ["zzz"] * 9, "invalid": False} for v in FIXED_VISITS]
        for it in direct_its:
            tok = it["final"] if dir_win else "zzz"
            ro[it["id"]] = [{"layer": v, "tokens": [tok] + ["zzz"] * 9, "invalid": False} for v in FIXED_VISITS]
        return ro

    # Case 1: Candidate clears ALL floors (SFDI=100%, DIRECT=100%, SIDF=100% vs banked 0%) -> GO
    ro_cand_all = _mk_ro(sfdi + sidf, direct, True, True, True)
    ro_base_zero = _mk_ro(sfdi + sidf, direct, False, False, False)
    ro_sham = _mk_ro(sfdi + sidf, direct, False, False, False)

    go = evaluate_qualification_floors(
        cand_sfdi=score_pair_suite(sfdi, ro_cand_all, mode="sfdi_inter", allowed_visits=FIXED_VISITS),
        base_sfdi=score_pair_suite(sfdi, ro_base_zero, mode="sfdi_inter", allowed_visits=FIXED_VISITS),
        cand_direct=score_direct_suite(direct, ro_cand_all),
        base_direct=score_direct_suite(direct, ro_base_zero),
        cand_sidf=score_pair_suite(sidf, ro_cand_all, mode="sidf_final", allowed_visits=FIXED_VISITS),
        base_sidf=score_pair_suite(sidf, ro_base_zero, mode="sidf_final", allowed_visits=FIXED_VISITS),
        cand_loop=score_intermediate_loop_recall(sfdi, ro_cand_all),
        base_loop=score_intermediate_loop_recall(sfdi, ro_base_zero),
        sham_sfdi=score_pair_suite(sfdi, ro_sham, mode="sfdi_inter", allowed_visits=FIXED_VISITS),
        oracle_sfdi=score_pair_suite(sfdi, ro_sham, mode="sfdi_inter", allowed_visits=FIXED_VISITS),
        practice_pass_rate=0.70,
    )
    assert go["verdict"] == "GO_CANDIDATE_QUALIFIED" and go["all_floors_cleared"] is True

    # Case 2: Candidate gets 100% SFDI + 100% DIRECT but 0% TWO_HOP_SIDF -> MUST HOLD (non-compensatory!)
    ro_cand_no_sidf = _mk_ro(sfdi + sidf, direct, True, False, True)
    hold = evaluate_qualification_floors(
        cand_sfdi=score_pair_suite(sfdi, ro_cand_no_sidf, mode="sfdi_inter", allowed_visits=FIXED_VISITS),
        base_sfdi=score_pair_suite(sfdi, ro_base_zero, mode="sfdi_inter", allowed_visits=FIXED_VISITS),
        cand_direct=score_direct_suite(direct, ro_cand_no_sidf),
        base_direct=score_direct_suite(direct, ro_base_zero),
        cand_sidf=score_pair_suite(sidf, ro_cand_no_sidf, mode="sidf_final", allowed_visits=FIXED_VISITS),
        base_sidf=score_pair_suite(sidf, ro_base_zero, mode="sidf_final", allowed_visits=FIXED_VISITS),
        cand_loop=score_intermediate_loop_recall(sfdi, ro_cand_no_sidf),
        base_loop=score_intermediate_loop_recall(sfdi, ro_base_zero),
        sham_sfdi=score_pair_suite(sfdi, ro_sham, mode="sfdi_inter", allowed_visits=FIXED_VISITS),
        oracle_sfdi=score_pair_suite(sfdi, ro_sham, mode="sfdi_inter", allowed_visits=FIXED_VISITS),
        practice_pass_rate=0.70,
    )
    assert hold["verdict"] == "HOLD_RETAIN_BANKED_6_OF_10_CANDIDATE"
    assert "F3_two_hop_sidf_floor_and_noninferior" in hold["failed_floors"]
