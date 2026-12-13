"""Phase E: Statistical Audit, Pinned EvalMath Strict Preflight, Manifests & Scrubbed Receipt Generation.

Pure CPU — consumes completed Phase A, B, C, D receipts from --out-dir and emits:
  - phase_e_stats.json (exact world-level sign tests, paired bootstrap 95% CIs, exact McNemar, Holm-Bonferroni)
  - EvalMath strict preflight pilots & verbatim reports (historical proxy replay, Phase A matched sham, Phase B A-E)
  - REGISTRATION.json, environment.json, COMPUTE_RECEIPT.json
  - Scrubbed GRADIENT_GEOMETRY.json, ROUTER_GENERALIZATION.json, and receipts/*.json staged into repo
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..nan_theta02.logic_evals import LOGIC_FAMILIES
from ..nan_theta02.stats_evalmath import exact_mcnemar_two_sided, holm_bonferroni
from .geometry import paired_score
from .harness import DEFAULT_EVALMATH_SCRIPT, DEFAULT_OUT_DIR, DEFAULT_RUN02_DIR, sha256_file

EXPECTED_EVALMATH_BLOB = "bc45006d675378ab963aae42dd3270939e25e150"
FORBIDDEN_SCRUB_PATTERNS = [
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\\\"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\(?![ntrfbv'\"\\])"),
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:/(?!/)"),
    re.compile(r"Users[\\/][A-Za-z0-9._-]+"),
    re.compile(r"hf_[A-Za-z0-9]{12,}"),
]


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def _scrub_obj(val: Any, key: str = "") -> Any:
    if isinstance(val, dict):
        return {k: _scrub_obj(v, k) for k, v in val.items()}
    if isinstance(val, list):
        return [_scrub_obj(v, key) for v in val]
    if isinstance(val, str):
        s = val
        if key in ("pilot_path", "out_path", "fresh_path"):
            return Path(s.replace("\\", "/")).name
        if re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]", s):
            s = re.sub(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/][^\s\"']+?[\\/]([^\\/\s\"']+)", r"\1", s)
        return s
    return val


def assert_scrubbed(text: str, label: str) -> None:
    for pat in FORBIDDEN_SCRUB_PATTERNS:
        m = pat.search(text)
        if m:
            raise ValueError(f"Scrub violation in {label}: matched {pat.pattern!r} -> {m.group(0)!r}")


def exact_world_sign_test(world_effects: Dict[str, float]) -> Dict[str, object]:
    """Exact two-sided binomial sign test over independent worlds (zeros excluded)."""
    vals = list(world_effects.values())
    n_pos = sum(1 for v in vals if v > 1e-12)
    n_neg = sum(1 for v in vals if v < -1e-12)
    n_tie = len(vals) - n_pos - n_neg
    p_two = exact_mcnemar_two_sided(n_pos, n_neg)
    return {"n_worlds": len(vals), "n_pos": n_pos, "n_neg": n_neg, "n_tie": n_tie, "sign_p_two_sided": p_two}


def world_bootstrap_ci(world_effects: Dict[str, float], n_boot: int = 10000, seed: int = 20261214) -> Dict[str, float]:
    vals = np.asarray([world_effects[k] for k in sorted(world_effects)], dtype=np.float64)
    mean_v = float(vals.mean()) if len(vals) else 0.0
    if len(vals) <= 1:
        return {"mean_pp": round(mean_v * 100.0, 3), "ci95_lo_pp": round(mean_v * 100.0, 3), "ci95_hi_pp": round(mean_v * 100.0, 3), "sd_pp": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean_pp": round(mean_v * 100.0, 3),
        "ci95_lo_pp": round(float(lo) * 100.0, 3),
        "ci95_hi_pp": round(float(hi) * 100.0, 3),
        "sd_pp": round(float(vals.std(ddof=1)) * 100.0, 3),
    }


def paired_contrast_report(ref_rows: List[Dict[str, object]], cand_rows: List[Dict[str, object]]) -> Dict[str, object]:
    """Full paired statistical comparison using committed geometry.py::paired_score."""
    ps = paired_score(ref_rows, cand_rows)
    w_sign = exact_world_sign_test(ps["world_effects"])
    w_ci = world_bootstrap_ci(ps["world_effects"])
    item_mcnemar = exact_mcnemar_two_sided(ps["recoveries"], ps["regressions"])
    ref_acc = float(np.mean([r["correct"] for r in ref_rows]))
    cand_acc = float(np.mean([r["correct"] for r in cand_rows]))
    return {
        "n_cases": ps["n_cases"],
        "n_worlds": ps["n_worlds"],
        "ref_acc": round(ref_acc, 5),
        "cand_acc": round(cand_acc, 5),
        "delta_pp": round(ps["item_delta"] * 100.0, 3),
        "world_bootstrap": w_ci,
        "world_sign_test": w_sign,
        "recoveries": ps["recoveries"],
        "regressions": ps["regressions"],
        "item_mcnemar_p": item_mcnemar,
        "world_effects": ps["world_effects"],
    }


def run_pinned_evalmath(pilot_payload: Dict[str, object], pilot_path: Path, report_path: Path, evalmath_script: Path) -> Dict[str, object]:
    _save_json(pilot_path, pilot_payload)
    # Verify exact git blob hash of preflight.py!
    blob_proc = subprocess.run(["git", "hash-object", str(evalmath_script)], capture_output=True, text=True)
    blob_sha = blob_proc.stdout.strip()
    assert blob_sha == EXPECTED_EVALMATH_BLOB, f"EvalMath blob mismatch: {blob_sha} != {EXPECTED_EVALMATH_BLOB}"

    out_json = report_path.with_suffix(".raw.json")
    cmd = [sys.executable, str(evalmath_script), "--pilot", str(pilot_path), "--strict", "--report", "--out", str(out_json)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    parsed = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else None
    out_json.unlink(missing_ok=True)
    result = {
        "evalmath_blob_sha1": blob_sha,
        "pilot_file": pilot_path.name,
        "exit_code": int(proc.returncode),
        "report": parsed,
        "stderr": proc.stderr.strip(),
    }
    _save_json(report_path, result)
    return result


def run_phase_e(
    out_dir: Path,
    repo_dir: Path,
    run02_dir: Path,
    evalmath_script: Path,
) -> Dict[str, object]:
    print("=== PHASE E: STATISTICAL AUDIT, EVALMATH PREFLIGHT & RECEIPT STAGING ===", flush=True)
    nan03_repo = repo_dir / "research" / "bpd_foundations" / "nan_theta03"
    receipts_repo = nan03_repo / "receipts"
    receipts_repo.mkdir(parents=True, exist_ok=True)

    smoke = json.loads((out_dir / "stage0_smoke_receipt.json").read_text(encoding="utf-8"))
    phase_a = json.loads((out_dir / "phase_a_summary.json").read_text(encoding="utf-8"))
    phase_b = json.loads((out_dir / "phase_b_summary.json").read_text(encoding="utf-8"))
    phase_c = json.loads((out_dir / "GRADIENT_GEOMETRY.json").read_text(encoding="utf-8"))
    phase_d = json.loads((out_dir / "ROUTER_GENERALIZATION.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 1. Phase A Paired Contrasts (160 independent fresh canonical worlds)
    # ------------------------------------------------------------------
    pa_rows = {}
    for cname in phase_a["conditions"]:
        p = out_dir / f"phase_a_cond_{cname}.json"
        if p.is_file():
            raw_rows = json.loads(p.read_text(encoding="utf-8"))["rows"]
            pa_rows[cname] = [r for r in raw_rows if r["family"] in LOGIC_FAMILIES]

    pa_vs_base: Dict[str, object] = {}
    pa_vs_full: Dict[str, object] = {}
    pa_vs_sham_both: Dict[str, object] = {}
    for cname, rows in pa_rows.items():
        if cname != "base_unmodified":
            r_b = paired_contrast_report(pa_rows["base_unmodified"], rows)
            pa_vs_base[cname] = {k: v for k, v in r_b.items() if k != "world_effects"}
        if cname != "full_v2_routed":
            r_f = paired_contrast_report(pa_rows["full_v2_routed"], rows)
            pa_vs_full[cname] = {k: v for k, v in r_f.items() if k != "world_effects"}
    if "calibrated_random_sham_both" in pa_rows:
        r_sb = paired_contrast_report(pa_rows["calibrated_random_sham_both"], pa_rows["full_v2_routed"])
        pa_vs_sham_both["full_v2_vs_sham_both"] = {k: v for k, v in r_sb.items() if k != "world_effects"}
    if "calibrated_random_sham_loop1" in pa_rows:
        r_s1 = paired_contrast_report(pa_rows["calibrated_random_sham_loop1"], pa_rows["no_loop0_adapters"])
        pa_vs_sham_both["loop1_only_vs_sham_loop1"] = {k: v for k, v in r_s1.items() if k != "world_effects"}
        r_s1f = paired_contrast_report(pa_rows["calibrated_random_sham_loop1"], pa_rows["full_v2_routed"])
        pa_vs_sham_both["full_v2_vs_sham_loop1"] = {k: v for k, v in r_s1f.items() if k != "world_effects"}

    # Holm-Bonferroni across Phase A core lesion contrasts (vs full_v2_routed)
    lesion_p = {
        k: pa_vs_full[k]["item_mcnemar_p"]
        for k in ("no_loop0_adapters", "no_loop1_adapters", "no_bridge_all", "no_loop1_gates", "mismatched_expert_derangement", "calibrated_random_sham_both")
        if k in pa_vs_full
    }
    lesion_holm = holm_bonferroni(lesion_p)
    for k, hp in lesion_holm.items():
        pa_vs_full[k]["holm_p_6lesions"] = hp

    # ------------------------------------------------------------------
    # 2. Phase B Matched Training Tournament Contrasts (64 independent primary worlds!)
    # ------------------------------------------------------------------
    base_ref = json.loads((out_dir / "phase_b_base_reference.json").read_text(encoding="utf-8"))
    base_b_all = base_ref["eval_rows"]["constraint_order"] + base_ref["eval_rows"]["syllogism_fol"]
    base_b_canon = [r for r in base_b_all if r["form"] == "canonical"]

    # Load all completed Phase B arm runs grouped by (arm, seed)
    pb_by_arm_seed: Dict[Tuple[str, int], Dict[str, List[Dict[str, object]]]] = defaultdict(dict)
    pb_itt_by_arm_seed: Dict[Tuple[str, int], Dict[str, List[Dict[str, object]]]] = defaultdict(dict)
    for rk in phase_b["runs"]:
        run_data = json.loads((out_dir / f"phase_b_run_{rk}.json").read_text(encoding="utf-8"))
        key = (run_data["arm"], int(run_data["seed"]))
        pb_by_arm_seed[key][run_data["family"]] = run_data["direct_rows"]
        pb_itt_by_arm_seed[key][run_data["family"]] = run_data["routed_itt_rows"]

    def _concat_two_fams(d: Dict[str, List[Dict[str, object]]]) -> Optional[List[Dict[str, object]]]:
        if "constraint_order" in d and "syllogism_fol" in d:
            return d["constraint_order"] + d["syllogism_fol"]
        return None

    pb_vs_base: Dict[str, object] = {}
    pb_contrasts: Dict[str, object] = {}

    for (arm, sd), fam_dict in sorted(pb_by_arm_seed.items()):
        both = _concat_two_fams(fam_dict)
        if both is None:
            continue
        tag = f"{arm}__s{sd}"
        rep_all = paired_contrast_report(base_b_all, both)
        rep_can = paired_contrast_report(base_b_canon, [r for r in both if r["form"] == "canonical"])
        rep_ord = paired_contrast_report(base_ref["eval_rows"]["constraint_order"], fam_dict["constraint_order"])
        rep_syl = paired_contrast_report(base_ref["eval_rows"]["syllogism_fol"], fam_dict["syllogism_fol"])
        itt_both = _concat_two_fams(pb_itt_by_arm_seed[(arm, sd)])
        rep_itt = paired_contrast_report(base_b_all, itt_both) if itt_both else None
        pb_vs_base[tag] = {
            "arm": arm,
            "seed": sd,
            "direct_both_forms_64worlds": {k: v for k, v in rep_all.items() if k != "world_effects"},
            "direct_canonical_64worlds": {k: v for k, v in rep_can.items() if k != "world_effects"},
            "constraint_order_32worlds": {k: v for k, v in rep_ord.items() if k != "world_effects"},
            "syllogism_fol_32worlds": {k: v for k, v in rep_syl.items() if k != "world_effects"},
            "routed_itt_both_forms_64worlds": {k: v for k, v in rep_itt.items() if k != "world_effects"} if rep_itt else None,
        }

    # Pre-registered contrasts (Seed 30391 primary + Seed 30491 sensitivity!)
    contrast_pairs = [
        ("PRIMARY_A_vs_E__s30391", ("E", 30391), ("A", 30391)),
        ("SECONDARY_A_vs_B__s30391", ("B", 30391), ("A", 30391)),
        ("SENSITIVITY_A_vs_E__s30491", ("E", 30491), ("A", 30491)),
        ("SENSITIVITY_A_vs_B__s30491", ("B", 30491), ("A", 30491)),
        ("B_vs_E__s30391", ("E", 30391), ("B", 30391)),
        ("B_vs_E__s30491", ("E", 30491), ("B", 30491)),
        ("A_vs_C_wsvd__s30391", ("C", 30391), ("A", 30391)),
        ("A_vs_D_randlayer__s30391", ("D", 30391), ("A", 30391)),
        ("G_loop1_vs_F_loop0__s30391", ("F", 30391), ("G", 30391)),
        ("A_vs_H_nobridge__s30391", ("H", 30391), ("A", 30391)),
        ("I_geom_vs_I_grad_fixed__s30391", ("I_grad_fixed", 30391), ("I_geom", 30391)),
        ("I_geom_vs_A_theta__s30391", ("A", 30391), ("I_geom", 30391)),
        ("I_geom_vs_E_tied__s30391", ("E", 30391), ("I_geom", 30391)),
        ("I_grad_fixed_vs_A_theta__s30391", ("A", 30391), ("I_grad_fixed", 30391)),
        ("I_grad_fixed_vs_E_tied__s30391", ("E", 30391), ("I_grad_fixed", 30391)),
        ("SENSITIVITY_A_vs_C_wsvd__s30491", ("C", 30491), ("A", 30491)),
        ("SENSITIVITY_I_geom_vs_I_grad_fixed__s30491", ("I_grad_fixed", 30491), ("I_geom", 30491)),
        ("SENSITIVITY_I_grad_fixed_vs_A_theta__s30491", ("A", 30491), ("I_grad_fixed", 30491)),
        ("SENSITIVITY_I_grad_fixed_vs_E_tied__s30491", ("E", 30491), ("I_grad_fixed", 30491)),
        ("SENSITIVITY_I_geom_vs_A_theta__s30491", ("A", 30491), ("I_geom", 30491)),
    ]
    raw_world_p: Dict[str, float] = {}
    for cname, k_ref, k_cand in contrast_pairs:
        r_rows = _concat_two_fams(pb_by_arm_seed.get(k_ref, {}))
        c_rows = _concat_two_fams(pb_by_arm_seed.get(k_cand, {}))
        if r_rows is None or c_rows is None:
            continue
        rep_all = paired_contrast_report(r_rows, c_rows)
        rep_ord = paired_contrast_report(pb_by_arm_seed[k_ref]["constraint_order"], pb_by_arm_seed[k_cand]["constraint_order"])
        rep_syl = paired_contrast_report(pb_by_arm_seed[k_ref]["syllogism_fol"], pb_by_arm_seed[k_cand]["syllogism_fol"])
        pb_contrasts[cname] = {
            "both_forms_64worlds": {k: v for k, v in rep_all.items() if k != "world_effects"},
            "constraint_order_32worlds": {k: v for k, v in rep_ord.items() if k != "world_effects"},
            "syllogism_fol_32worlds": {k: v for k, v in rep_syl.items() if k != "world_effects"},
        }
        raw_world_p[cname] = rep_all["world_sign_test"]["sign_p_two_sided"]

    # Separate Holm families: (a) Registered core {PRIMARY_A_vs_E, SECONDARY_A_vs_B}, (b) All exploratory seed-30391 contrasts
    core_p = {k: raw_world_p[k] for k in ("PRIMARY_A_vs_E__s30391", "SECONDARY_A_vs_B__s30391") if k in raw_world_p}
    core_holm = holm_bonferroni(core_p)
    all_holm = holm_bonferroni(raw_world_p)
    for k in pb_contrasts:
        pb_contrasts[k]["holm_p_all_contrasts"] = all_holm[k]
        if k in core_holm:
            pb_contrasts[k]["holm_p_core_2"] = core_holm[k]

    # ------------------------------------------------------------------
    # 3. Strict Pinned EvalMath Preflight Runs (verbatim JSON + exact exit codes!)
    # ------------------------------------------------------------------
    evalmath_results: Dict[str, object] = {}

    # 3a. Replay historical proxy (verify exact match to committed preflight_proxy.json)
    hist_proxy_pilot = json.loads((nan03_repo / "pilot_proxy.json").read_text(encoding="utf-8"))
    hist_proxy_ref = json.loads((nan03_repo / "preflight_proxy.json").read_text(encoding="utf-8"))
    em_proxy = run_pinned_evalmath(
        hist_proxy_pilot,
        out_dir / "evalmath_pilot_historical_proxy_replay.json",
        out_dir / "evalmath_report_historical_proxy_replay.json",
        evalmath_script,
    )
    em_proxy["exact_match_committed_preflight_proxy"] = bool(em_proxy["report"] == hist_proxy_ref)
    evalmath_results["historical_proxy_replay"] = em_proxy

    # 3b. Phase A Matched-Sham Causal Dissection on 32 stratified independent 5-family world blocks (160 worlds / 5 = 32 blocks)
    # AND on all 160 individual fresh canonical worlds (160 >= 59 for nonparametric 95/95 sham tolerance bound!)
    if "full_v2_routed" in pa_rows and "calibrated_random_sham_both" in pa_rows and "calibrated_random_sham_loop1" in pa_rows:
        b_map = {r["world"]: int(r["correct"]) for r in pa_rows["base_unmodified"]}
        f_map = {r["world"]: int(r["correct"]) for r in pa_rows["full_v2_routed"]}
        sb_map = {r["world"]: int(r["correct"]) for r in pa_rows["calibrated_random_sham_both"]}
        s1_map = {r["world"]: int(r["correct"]) for r in pa_rows["calibrated_random_sham_loop1"]}
        worlds_160 = sorted(b_map.keys())
        pilot_rows_160 = [
            {
                "unit_id": w,
                "paired_effect": f"{f_map[w] - b_map[w]:.6f}",
                "sham_effects": [f"{sb_map[w] - b_map[w]:.6f}", f"{s1_map[w] - b_map[w]:.6f}"],
            }
            for w in worlds_160
        ]
        # Also 32 stratified 5-family blocks (1 world per family per block) -> 32 independent multi-family blocks
        by_fam_w = {fam: sorted(r["world"] for r in pa_rows["base_unmodified"] if r["family"] == fam) for fam in LOGIC_FAMILIES}
        pilot_rows_32blk = []
        for blk_i in range(32):
            ws = [by_fam_w[fam][blk_i] for fam in LOGIC_FAMILIES]
            pe = sum(f_map[w] - b_map[w] for w in ws) / 5.0
            sh_b = sum(sb_map[w] - b_map[w] for w in ws) / 5.0
            sh_1 = sum(s1_map[w] - b_map[w] for w in ws) / 5.0
            pilot_rows_32blk.append(
                {"unit_id": f"fresh_strat_block_{blk_i:02d}", "paired_effect": f"{pe:.6f}", "sham_effects": [f"{sh_b:.6f}", f"{sh_1:.6f}"]}
            )

        pilot_pa_32 = {
            "schema_version": 1,
            "experiment_id": "nan-theta03-phase-a-full-v2-vs-matched-displacement-sham-32blocks",
            "independent_unit": "fresh_stratified_5family_task_world_block_single_checkpoint_root",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.15",
            "measurement_resolution": "0.20",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 6,
            "confirm_units_planned": 64,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": pilot_rows_32blk,
        }
        evalmath_results["phase_a_matched_sham_32blocks"] = run_pinned_evalmath(
            pilot_pa_32,
            out_dir / "evalmath_pilot_phase_a_32blocks.json",
            out_dir / "evalmath_report_phase_a_32blocks.json",
            evalmath_script,
        )

        # 64-unit (or 80-unit) paired world blocks (2 worlds per block -> 80 >= 59 independent worlds for 95/95 sham calibration!)
        pilot_rows_80 = []
        for blk_i in range(80):
            ws = worlds_160[2 * blk_i : 2 * blk_i + 2]
            pe = sum(f_map[w] - b_map[w] for w in ws) / 2.0
            sh_b = sum(sb_map[w] - b_map[w] for w in ws) / 2.0
            sh_1 = sum(s1_map[w] - b_map[w] for w in ws) / 2.0
            pilot_rows_80.append(
                {"unit_id": f"fresh_world_pair_{blk_i:02d}", "paired_effect": f"{pe:.6f}", "sham_effects": [f"{sh_b:.6f}", f"{sh_1:.6f}"]}
            )
        pilot_pa_80 = {
            "schema_version": 1,
            "experiment_id": "nan-theta03-phase-a-full-v2-vs-matched-displacement-sham-80worldpairs",
            "independent_unit": "fresh_disjoint_task_world_pairs_single_checkpoint_root",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.15",
            "measurement_resolution": "0.50",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 6,
            "confirm_units_planned": 80,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": pilot_rows_80,
        }
        evalmath_results["phase_a_matched_sham_80pairs"] = run_pinned_evalmath(
            pilot_pa_80,
            out_dir / "evalmath_pilot_phase_a_80pairs.json",
            out_dir / "evalmath_report_phase_a_80pairs.json",
            evalmath_script,
        )

    # 3c. Phase B Primary Matched Contrast A - E on 64 independent primary worlds (with units_independent=False for model-root architecture inference!)
    if ("A", 30391) in pb_by_arm_seed and ("E", 30391) in pb_by_arm_seed:
        a_rows = _concat_two_fams(pb_by_arm_seed[("A", 30391)])
        e_rows = _concat_two_fams(pb_by_arm_seed[("E", 30391)])
        if a_rows and e_rows:
            ps_ae = paired_score(e_rows, a_rows)
            # Use Seed 30491 vs Seed 30391 within-arm repeatability on Arm E as honest matched fit-seed noise sham if available!
            sham_seed_map: Dict[str, float] = {}
            if ("E", 30491) in pb_by_arm_seed:
                e2_rows = _concat_two_fams(pb_by_arm_seed[("E", 30491)])
                if e2_rows:
                    sham_seed_map = paired_score(e_rows, e2_rows)["world_effects"]
            pilot_rows_ae = []
            for w in sorted(ps_ae["world_effects"]):
                row_p = {"unit_id": w, "paired_effect": f"{ps_ae['world_effects'][w]:.6f}"}
                if w in sham_seed_map:
                    row_p["sham_effects"] = [f"{sham_seed_map[w]:.6f}"]
                pilot_rows_ae.append(row_p)
            pilot_pb_ae = {
                "schema_version": 1,
                "experiment_id": "nan-theta03-phase-b-primary-A-minus-E-64worlds",
                "independent_unit": "fresh_primary_task_world_single_checkpoint_root_NOT_independent_model_roots",
                "alpha": "0.05",
                "scientific_min_effect": "0.08",
                "target_effect": "0.15",
                "measurement_resolution": "0.50",
                "sham_quantile": "0.95",
                "sham_confidence": "0.95",
                "planned_comparisons": 2,
                "confirm_units_planned": 64,
                "pilot_from_development_only": True,
                "heldout_sealed": False,
                "units_independent": False,  # Architecture-level claim shares 1 base checkpoint root!
                "pilot": pilot_rows_ae,
            }
            evalmath_results["phase_b_primary_A_vs_E_64worlds"] = run_pinned_evalmath(
                pilot_pb_ae,
                out_dir / "evalmath_pilot_phase_b_A_vs_E.json",
                out_dir / "evalmath_report_phase_b_A_vs_E.json",
                evalmath_script,
            )

    # ------------------------------------------------------------------
    # 4. Build REGISTRATION.json, environment.json, COMPUTE_RECEIPT.json & phase_e_stats.json
    # ------------------------------------------------------------------
    git_head = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    registration = {
        "campaign_id": "NAN-THETA-03",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "sealed_cohorts_accessed": False,
        "parent_bpd_commit": "2f8ea2cc4f822cf4709b6d1a5c1efa2a2767e544",
        "starting_branch_commit": "e71f412076193f7b477e75f0ee85fd6279bdb27b",
        "current_base_commit": git_head,
        "base_model_repo": "Nanbeige/Nanbeige4.3-3B",
        "base_model_revision": "e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de",
        "prior_artifact_archive": "https://huggingface.co/datasets/AlephFunk/nan-theta02-bpd-logic-hillclimb/tree/1d40dff4740f310627b0ad6680e9ab8b32ad66ea",
        "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB,
        "fresh_worlds_namespace": "nan_theta03_dev_20261214_v1",
        "fresh_worlds_sha256": phase_a["fresh_worlds_sha256"],
        "published_v2_checkpoint_sha256": phase_a["published_checkpoint_sha256"],
        "primary_training_families": ["constraint_order", "syllogism_fol"],
        "primary_contrast": "A_minus_E",
        "secondary_contrast": "A_minus_B",
        "scientific_min_effect_pp": 8.0,
        "planning_target_effect_pp": 15.0,
        "matched_short_run_contract": {
            "n_updates": phase_b["n_updates"],
            "grad_accum": phase_b["grad_accum"],
            "batch_size": 1,
            "fixed_final_eval": True,
            "val_dependent_rollback": False,
            "arm_specific_star_traces": False,
        },
        "evalmath_verdicts": {k: v["report"]["verdict"] if v.get("report") else None for k, v in evalmath_results.items()},
    }

    environment_doc = {
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "hardware": smoke["environment"],
        "stage0_native_smoke": {k: v for k, v in smoke.items() if k != "environment"},
        "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB,
        "historical_proxy_replay_exact_match": evalmath_results["historical_proxy_replay"]["exact_match_committed_preflight_proxy"],
        "colab_cus_used": 0,
    }

    # Compute receipt aggregating all phases + every Phase B run's exact tokens/params/FLOPs/time!
    pb_total_ctx = sum(r["compute"]["total_context_tokens"] for r in phase_b["runs"].values())
    pb_total_sup = sum(r["compute"]["nonpadding_supervised_tokens"] for r in phase_b["runs"].values())
    pb_total_tflops = round(sum(r["compute"]["estimated_fwd_bwd_tflops"] for r in phase_b["runs"].values()), 3)
    pb_total_updates = sum(r["compute"]["n_updates"] for r in phase_b["runs"].values())
    pb_cum_run_s = round(sum(r["compute"]["total_elapsed_s"] for r in phase_b["runs"].values()), 2)
    pa_total_dec_toks = sum(c["total_decode_tokens"] for c in phase_a["conditions"].values())
    total_gpu_s = round(
        smoke["total_smoke_elapsed_s"]
        + phase_a["total_elapsed_s"]
        + phase_c["total_elapsed_s"]
        + pb_cum_run_s
        + phase_d["total_elapsed_s"],
        2,
    )
    compute_receipt = {
        "campaign_id": "NAN-THETA-03",
        "hardware": smoke["environment"]["gpu_name"],
        "colab_cus_used": 0,
        "phase_timings_s": {
            "stage0_smoke": smoke["total_smoke_elapsed_s"],
            "phase_a_dissect": phase_a["total_elapsed_s"],
            "phase_c_geometry": phase_c["total_elapsed_s"],
            "phase_b_tournament_cumulative_runs": pb_cum_run_s,
            "phase_d_router": phase_d["total_elapsed_s"],
            "total_gpu_wall_s": total_gpu_s,
            "total_gpu_wall_hours": round(total_gpu_s / 3600.0, 3),
        },
        "peak_vram_gib_by_phase": {
            "stage0_smoke": smoke["peak_vram_gib"],
            "phase_a_dissect": phase_a["peak_vram_gib"],
            "phase_c_geometry": phase_c["peak_vram_gib"],
            "phase_b_max_run": max((r["compute"]["peak_vram_gib"] for r in phase_b["runs"].values()), default=0.0),
            "phase_d_router": phase_d["peak_vram_gib"],
        },
        "phase_a_total_decode_tokens": pa_total_dec_toks,
        "phase_b_totals": {
            "completed_runs": len(phase_b["runs"]),
            "skipped_due_to_deadline": phase_b["skipped_due_to_deadline"],
            "total_optimizer_updates": pb_total_updates,
            "total_context_tokens": pb_total_ctx,
            "total_nonpadding_supervised_tokens": pb_total_sup,
            "total_estimated_fwd_bwd_tflops": pb_total_tflops,
        },
        "phase_b_per_run": {rk: r["compute"] for rk, r in phase_b["runs"].items()},
    }

    phase_e_stats = {
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "phase_a_paired_vs_base_160worlds": pa_vs_base,
        "phase_a_paired_vs_full_v2_160worlds": pa_vs_full,
        "phase_a_vs_calibrated_shams": pa_vs_sham_both,
        "phase_b_vs_base": pb_vs_base,
        "phase_b_registered_and_extension_contrasts": pb_contrasts,
        "evalmath_strict_preflights": evalmath_results,
    }

    # ------------------------------------------------------------------
    # 5. Scrub & stage ALL required JSON files cleanly into repo!
    # ------------------------------------------------------------------
    top_level_files = {
        "REGISTRATION.json": registration,
        "environment.json": environment_doc,
        "COMPUTE_RECEIPT.json": compute_receipt,
        "GRADIENT_GEOMETRY.json": phase_c,
        "ROUTER_GENERALIZATION.json": phase_d,
    }
    for fname, obj in top_level_files.items():
        clean_txt = json.dumps(_scrub_obj(obj), indent=2) + "\n"
        assert_scrubbed(clean_txt, fname)
        (nan03_repo / fname).write_text(clean_txt, encoding="utf-8")

    # Stage scrubbed receipts in receipts/
    receipt_map = {
        "stage0_smoke_receipt.json": smoke,
        "phase_a_summary.json": phase_a,
        "phase_b_summary.json": phase_b,
        "phase_e_stats.json": phase_e_stats,
    }
    # Add EvalMath pilots & reports + compact paired prediction outcomes (without verbose full generations >5MB if needed)
    for p in sorted(out_dir.glob("evalmath_*.json")):
        receipt_map[p.name] = json.loads(p.read_text(encoding="utf-8"))

    # Add compact paired prediction & intervention receipt (exact id, world, family, correct, proof_valid, routed_expert for every condition & arm!)
    paired_receipts = {
        "namespace": "nan_theta03_dev_20261214_v1",
        "phase_a_conditions": {
            cname: [
                {k: r[k] for k in ("id", "world", "family", "gold", "pred", "correct", "proof_valid", "routed_expert", "router_sim", "decode_tokens")}
                for r in json.loads((out_dir / f"phase_a_cond_{cname}.json").read_text(encoding="utf-8"))["rows"]
            ]
            for cname in phase_a["conditions"]
            if (out_dir / f"phase_a_cond_{cname}.json").is_file()
        },
        "phase_b_base": {
            fam: [{k: r[k] for k in ("id", "world", "family", "form", "gold", "pred", "correct", "proof_valid")} for r in rows]
            for fam, rows in base_ref["eval_rows"].items()
        },
        "phase_b_runs": {
            rk: {
                "direct": [{k: r[k] for k in ("id", "world", "family", "form", "gold", "pred", "correct", "proof_valid", "routed_to_expert")} for r in json.loads((out_dir / f"phase_b_run_{rk}.json").read_text(encoding="utf-8"))["direct_rows"]],
                "routed_itt": [{k: r[k] for k in ("id", "world", "family", "form", "gold", "pred", "correct", "proof_valid", "routed_to_expert")} for r in json.loads((out_dir / f"phase_b_run_{rk}.json").read_text(encoding="utf-8"))["routed_itt_rows"]],
            }
            for rk in phase_b["runs"]
        },
    }
    receipt_map["paired_prediction_and_intervention_receipts.json"] = paired_receipts

    # Stage fresh_worlds_frozen.json cleanly into receipts/ (~0.6 MB!)
    fw_path = out_dir / "fresh_worlds_frozen.json"
    if fw_path.is_file():
        receipt_map["fresh_worlds_frozen.json"] = json.loads(fw_path.read_text(encoding="utf-8"))

    for fname, obj in receipt_map.items():
        clean_txt = json.dumps(_scrub_obj(obj), indent=2) + "\n"
        assert_scrubbed(clean_txt, f"receipts/{fname}")
        (receipts_repo / fname).write_text(clean_txt, encoding="utf-8")

    _save_json(out_dir / "phase_e_stats.json", phase_e_stats)
    print(f"[phase_e] Staged {len(top_level_files)} top-level JSONs and {len(receipt_map)} scrubbed receipts cleanly.", flush=True)
    return phase_e_stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--run02-dir", type=Path, default=DEFAULT_RUN02_DIR)
    ap.add_argument("--evalmath-script", type=Path, default=DEFAULT_EVALMATH_SCRIPT)
    args = ap.parse_args()
    run_phase_e(args.out_dir, args.repo_dir, args.run02_dir, args.evalmath_script)
    print("PHASE_E_AUDIT_COMPLETE", flush=True)
