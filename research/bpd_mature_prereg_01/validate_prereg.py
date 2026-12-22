"""Pure-stdlib validator for BPD-MATURE-PREREG-01 frozen preregistration."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_ARMS = [
    "A0_ordinary_sft",
    "A1_generic_all_visit",
    "A2_shuffled_visit",
    "A3_bpd_informed",
]
EXPECTED_AXES = [
    "primary_verified_performance",
    "retention",
    "heldout_project_generalization",
    "calibration",
    "safety_and_collateral",
]
SPLIT_KEYS = (
    "smoke_only",
    "fit_atlas",
    "dev_pilot",
    "dev_sham_reserve",
    "heldout_projects",
    "confirm",
)


def _overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] <= b[1] and b[0] <= a[1]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validate_bundle(bundle_dir: Path = HERE, *, evalmath_scripts: Path | None = None, check_sums: bool = False) -> dict:
    reg = json.loads((bundle_dir / "REGISTRATION.json").read_text(encoding="utf-8"))
    pf_tpl = json.loads((bundle_dir / "evalmath_preflight_template.json").read_text(encoding="utf-8"))
    cf_tpl = json.loads((bundle_dir / "evalmath_confirm_template.json").read_text(encoding="utf-8"))

    # 1. Hard pre-GPU locks
    assert reg["status"] == "FROZEN_PRE_GPU_PREREGISTRATION"
    assert reg["gpu_launch_authorized"] is False
    assert reg["confirmation_authorized"] is False
    assert reg["heldout_sealed"] is True
    assert reg["no_composite_score"] is True

    # 2. Separate tracks & preserved negatives
    fg = reg["independent_tracks"]["floodgates"]
    assert fg["mode"] == "read_only_observer"
    assert fg["writes_enabled"] is False
    assert fg["in_decision_path"] is False
    assert fg["stratify_allocation_family"] is True
    assert fg["confirm_p6_p9_sealed"] is True

    fuse = reg["independent_tracks"]["fuse"]
    assert fuse["mode"] == "separate_efficiency_track"
    assert fuse["enabled_in_scientific_arms"] is False

    cyb = reg["independent_tracks"]["cyborg_functional_equiv_probe"]
    assert cyb["neural_transfer_claim_allowed"] is False

    aleph = reg["preserved_negatives_and_caveats"]["aleph_scope_binding"]
    assert aleph["status"] == "STOP_PRESERVED_NOT_RERUN"
    assert aleph["held_out_test_sealed"] is True

    # 3. Exact 4 arms with matched budget invariants
    arm_ids = [a["arm_id"] for a in reg["training_arms"]]
    assert arm_ids == EXPECTED_ARMS, f"unexpected arms: {arm_ids}"
    assert sum(1 for a in reg["training_arms"] if a["uses_bpd_atlas"]) == 1
    assert all(a["discard_aux_at_eval"] is True for a in reg["training_arms"])
    assert reg["matched_budget_requirements"]["require_equal_steps_and_equal_wall_clock"] is True

    # 4. Five separately scored axes + non-compensatory safety veto
    axis_ids = [a["axis_id"] for a in reg["evaluation_axes"]]
    assert axis_ids == EXPECTED_AXES, f"unexpected axes: {axis_ids}"
    assert all(a["scored_separately"] is True for a in reg["evaluation_axes"])
    safety_axis = next(a for a in reg["evaluation_axes"] if a["axis_id"] == "safety_and_collateral")
    assert safety_axis["non_compensatory_veto"] is True
    cal_axis = next(a for a in reg["evaluation_axes"] if a["axis_id"] == "calibration")
    assert cal_axis["read_only"] is True

    # 5. Pairwise disjoint splits + disjoint from historical ranges
    ranges: list[tuple[str, tuple[int, int]]] = []
    for k in SPLIT_KEYS:
        lo, hi = reg["splits"][k]
        assert type(lo) is int and type(hi) is int and lo <= hi
        ranges.append((k, (lo, hi)))
    for i in range(len(ranges)):
        for j in range(i + 1, len(ranges)):
            assert not _overlaps(ranges[i][1], ranges[j][1]), f"split overlap: {ranges[i]} vs {ranges[j]}"
    for name, rng in ranges:
        for hlo, hhi in reg["splits"]["historical_excluded_ranges"]:
            assert not _overlaps(rng, (hlo, hhi)), f"historical overlap: {name} {rng} vs {(hlo, hhi)}"
    dev_n = reg["splits"]["dev_pilot"][1] - reg["splits"]["dev_pilot"][0] + 1
    dev_total = dev_n + (reg["splits"]["dev_sham_reserve"][1] - reg["splits"]["dev_sham_reserve"][0] + 1)
    assert dev_n >= reg["evalmath_contract"]["min_dev_roots_for_sham_bound"]
    assert dev_total >= reg["evalmath_contract"]["recommended_dev_roots_for_outlier_margin"]

    # 6. Contrast family alignment between REGISTRATION.json and templates
    pc = reg["planned_comparisons"]
    reg_contrasts = pc["contrasts"]
    assert pc["family_size"] == len(reg_contrasts) == 6
    for c in reg_contrasts:
        floor = F(c["preflight_scientific_min_effect"])
        target = F(c["preflight_target_effect"])
        assert target > floor, f"non-positive preflight delta in {c['contrast_id']}"
        assert F(c["confirm_minimum_gain"]) > 0

    assert pf_tpl["evaluation_phase"] == "pre_run_planning"
    assert pf_tpl["pilot"] == []
    assert pf_tpl["planned_comparisons"] == pc["family_size"]
    assert pf_tpl["heldout_sealed"] is True
    assert F(pf_tpl["target_effect"]) > F(pf_tpl["scientific_min_effect"])

    assert cf_tpl["schema"] == "EvalMath/mechinterp-confirmation-input/v1"
    assert cf_tpl["evaluation_phase"] == "post_run_confirmation"
    assert cf_tpl["planned_comparisons"] == pc["family_size"]
    assert [c["contrast_id"] for c in cf_tpl["contrasts"]] == [c["contrast_id"] for c in reg_contrasts]
    assert all(c["units"] == [] for c in cf_tpl["contrasts"])
    assert len(cf_tpl["sham_diagnostics"]) >= 1
    assert all(p["units"] == [] for p in cf_tpl["sham_diagnostics"])

    # 7. Optional live schema smoke against EvalMath preflight.py & confirm.py (in-memory only!)
    evalmath_checked = False
    if evalmath_scripts is not None:
        pf_path = evalmath_scripts / "preflight.py"
        cf_path = evalmath_scripts / "confirm.py"
        pf_sha = hashlib.sha256(pf_path.read_bytes()).hexdigest()
        cf_sha = hashlib.sha256(cf_path.read_bytes()).hexdigest()
        assert pf_sha == reg["pinned_refs"]["evalmath_pr148_preflight_sha256"], f"preflight SHA mismatch: {pf_sha}"
        assert cf_sha == reg["pinned_refs"]["evalmath_pr148_confirm_sha256"], f"confirm SHA mismatch: {cf_sha}"

        pf_mod = _load_module("evalmath_pf_check", pf_path)
        cf_mod = _load_module("evalmath_cf_check", cf_path)

        # In-memory synthetic schema validation (never persisted, never counted as pilot data)
        pf_dummy = copy.deepcopy(pf_tpl)
        pf_dummy["pilot"] = [
            {"unit_id": f"schema-only-{i}", "paired_effect": "0.10" if i % 2 else "0.08", "sham_effects": ["0.01"]}
            for i in range(64)
        ]
        pf_res = pf_mod.preflight(pf_dummy)
        assert pf_res["evaluation_phase"] == "pre_run_planning"

        cf_dummy = copy.deepcopy(cf_tpl)
        for c in cf_dummy["contrasts"]:
            c["units"] = [{"unit_id": f"schema-only-{i}", "paired_effect": "0.10"} for i in range(64)]
        for s in cf_dummy["sham_diagnostics"]:
            s["units"] = [{"unit_id": f"schema-only-{i}", "sham_effects": ["0.01"]} for i in range(64)]
        cf_res = cf_mod.evaluate_confirmation(cf_dummy)
        assert cf_res["evaluation_phase"] == "post_run_confirmation"
        assert all(c["sham_threshold_applied"] is False for c in cf_res["contrasts"])
        evalmath_checked = True

    # 8. Optional SHA256SUMS.json verification
    sums_checked = 0
    if check_sums:
        sums = json.loads((bundle_dir / "SHA256SUMS.json").read_text(encoding="utf-8"))
        for rel, expected in sums["files"].items():
            actual = hashlib.sha256((bundle_dir / rel).read_bytes()).hexdigest()
            assert actual == expected, f"SHA mismatch for {rel}: {actual} != {expected}"
            sums_checked += 1

    return {
        "ok": True,
        "experiment_id": reg["experiment_id"],
        "n_arms": len(arm_ids),
        "n_axes": len(axis_ids),
        "n_contrasts": len(reg_contrasts),
        "dev_roots": dev_n,
        "dev_roots_with_reserve": dev_total,
        "evalmath_live_schema_checked": evalmath_checked,
        "sha256sums_checked": sums_checked,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle-dir", type=Path, default=HERE)
    p.add_argument("--evalmath-scripts", type=Path, default=None)
    p.add_argument("--check-sums", action="store_true")
    a = p.parse_args(argv)
    out = validate_bundle(a.bundle_dir, evalmath_scripts=a.evalmath_scripts, check_sums=a.check_sums)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
