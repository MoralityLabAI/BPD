import importlib.util
from pathlib import Path
import sys
import pytest

path = Path(__file__).with_name("paired_analysis.py")
spec = importlib.util.spec_from_file_location("auth_bpd_analysis", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def rows():
    return [
        {"root": root, "arm": arm, "case_id": c, "correct": correct}
        for root in range(4)
        for c in ("risk-reduce", "withdraw")
        for arm, correct in (("frozen_policy", True), ("learned_policy", c == "withdraw"),
                             ("matched_sham", c == "withdraw"), ("analytic_rule", True))
    ]


def test_rootwise_effect_and_sham():
    report = module.analyze(rows())
    assert report["matched_sham"]["mean_delta"] == 0.5
    assert report["matched_sham"]["positive_roots"] == 4
    assert report["analytic_control"]["mean_delta"] == 0
    assert report["analytic_control"]["tied_roots"] == 4


def test_rejects_missing_arms_or_bad_pairing():
    with pytest.raises(ValueError, match="missing matched arm"):
        module.analyze([r for r in rows() if r["arm"] != "matched_sham"])
    bad = rows()
    bad[0]["case_id"] = "foreign-case"
    with pytest.raises(ValueError, match="unmatched"):
        module.analyze(bad)
    with pytest.raises(ValueError, match="duplicated"):
        module.analyze(rows() + [rows()[0]])
