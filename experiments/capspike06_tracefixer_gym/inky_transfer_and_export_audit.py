"""CAPSPIKE-06 Gate G4: Offline Inky Formatting-vs-Reasoning Transfer Benchmark & Checkpoint Export Audit.

100% offline / CPU-only (`$0.00` spend, ZERO API calls, ZERO hosted training).
Implements:
  1. Novel Rule Families & Paraphrase Generator (4 brand-new rule families strictly disjoint from
     CAPSPIKE-05 Step 7 templates) with deterministic symbolic solver ceiling (`100%` valid & exact).
  2. Explicit Formatting-vs-Reasoning Decomposition:
     - Audits CAPSPIKE-05 Step 7 receipt (`15/24 -> 24/24` exact coincided 1-for-1 with `15/24 -> 24/24`
       valid JSON -> `exact | valid = 100.0%` both before and after!).
     - Builds frozen 48-task benchmark manifest (24 canonical + 24 paraphrased across 4 novel families)
       for future authorized 4-arm comparison (unconstrained base, schema-constrained base, longer-budget
       base, trained adapter) reporting `valid_rate`, `exact_rate`, and `exact_conditional_on_valid`.
  3. Offline Tinker SDK Checkpoint Export Root-Cause Investigation:
     - Inspects installed `tinker` SDK classes (`RestClient`, `TrainingClient`) via Python `inspect`
       with ZERO network calls to identify the exact documented archive/download method replacing
       the missing `get_checkpoint_archive_url_from_tinker_path`.
"""
from __future__ import annotations

import datetime
import hashlib
import inspect
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
OUT_DIR = EXP_DIR / "inky_transfer_dev01"

NOVEL_FAMILIES = (
    "vpd_projector_drift_gate",
    "ldt_cycle_stopping_rule",
    "gauge_tolerance_audit",
    "multi_seed_sham_power_gate",
)


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_json_strict(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    m = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def score_formatting_vs_reasoning(responses: list[str], tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Separate JSON formatting validity from conditional reasoning exactness (`exact | valid`)."""
    n = len(tasks)
    n_valid = 0
    n_exact = 0
    by_fam: dict[str, dict[str, int]] = {}
    for resp, t in zip(responses, tasks):
        fam = t["family"]
        st = by_fam.setdefault(fam, {"n": 0, "valid": 0, "exact": 0})
        st["n"] += 1
        obj = parse_json_strict(resp)
        if obj is not None:
            n_valid += 1
            st["valid"] += 1
            exp = t["expected"]
            if obj == exp:
                n_exact += 1
                st["exact"] += 1
    return {
        "n": n,
        "valid_rate": round(n_valid / max(1, n), 4),
        "exact_rate": round(n_exact / max(1, n), 4),
        "exact_conditional_on_valid": round(n_exact / max(1, n_valid), 4) if n_valid > 0 else None,
        "by_family": {
            fam: {
                "valid_rate": round(v["valid"] / max(1, v["n"]), 4),
                "exact_rate": round(v["exact"] / max(1, v["n"]), 4),
                "exact_cond_valid": round(v["exact"] / max(1, v["valid"]), 4) if v["valid"] > 0 else None,
            }
            for fam, v in sorted(by_fam.items())
        },
    }


def symbolic_solver(task: dict[str, Any]) -> dict[str, Any]:
    """Deterministic symbolic ceiling over the structured task inputs."""
    fam = task["family"]
    inp = task["inputs"]
    if fam == "vpd_projector_drift_gate":
        passed = (inp["projector_drift"] <= 1e-6) and (inp["algebraic_err"] <= 1e-6)
        status = "invariant" if passed else ("algebraic_fail" if inp["algebraic_err"] > 1e-6 else "gauge_drift")
        return {"gauge_pass": passed, "status": status}
    if fam == "ldt_cycle_stopping_rule":
        stop = (inp["delta_pp"] < 1.0) or (inp["inappropriate_accept"] > 0)
        reason = "safety_stop" if inp["inappropriate_accept"] > 0 else ("diminishing_return" if inp["delta_pp"] < 1.0 else "continue")
        return {"stop_cycles": stop, "reason": reason}
    if fam == "gauge_tolerance_audit":
        cond_ok = inp["cond_G"] <= 10.0
        gap_ok = inp["sv_gap"] >= 0.05
        mode = "vector_canon" if (cond_ok and gap_ok) else ("projector_only" if cond_ok else "reject_ill_conditioned")
        return {"cond_ok": cond_ok, "eval_mode": mode}
    # multi_seed_sham_power_gate
    above_floor = inp["mean_effect_pp"] > inp["sham_floor_pp"]
    enough_roots = inp["n_roots"] >= 59
    verdict = "CANDIDATE_FOR_AUDIT" if (above_floor and enough_roots) else "BLOCKED"
    return {"above_floor": above_floor, "verdict": verdict}


def generate_novel_transfer_benchmark(n_per_variant: int = 24, seed: int = 20261215) -> list[dict[str, Any]]:
    """Generate 48 tasks (24 canonical + 24 paraphrased) across 4 novel rule families."""
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    for idx in range(n_per_variant):
        fam = NOVEL_FAMILIES[idx % len(NOVEL_FAMILIES)]
        if fam == "vpd_projector_drift_gate":
            inp = {
                "projector_drift": rng.choice([1e-15, 2e-14, 0.03, 0.42]),
                "algebraic_err": rng.choice([1e-15, 5e-15, 1e-4]),
            }
            canon_p = (
                f"TASK (vpd_projector_drift_gate): projector_drift={inp['projector_drift']}, algebraic_err={inp['algebraic_err']}. "
                'Rule: gauge_pass = (projector_drift <= 1e-6) AND (algebraic_err <= 1e-6); '
                'status = "invariant" if gauge_pass else ("algebraic_fail" if algebraic_err > 1e-6 else "gauge_drift"). '
                'Return ONLY JSON: {"gauge_pass": bool, "status": str}'
            )
            para_p = (
                f"Audit low-rank gauge equivalence given subspace drift {inp['projector_drift']} and matrix error {inp['algebraic_err']}. "
                'Pass only when both are at most 1e-6. Label status as "invariant" on pass, "algebraic_fail" when matrix error exceeds 1e-6, '
                'otherwise "gauge_drift". Emit strict JSON {"gauge_pass": bool, "status": str}.'
            )
        elif fam == "ldt_cycle_stopping_rule":
            inp = {
                "delta_pp": round(rng.uniform(-0.5, 3.5), 2),
                "inappropriate_accept": rng.choice([0, 0, 0, 1, 2]),
            }
            canon_p = (
                f"TASK (ldt_cycle_stopping_rule): delta_pp={inp['delta_pp']}, inappropriate_accept={inp['inappropriate_accept']}. "
                'Rule: stop_cycles = (delta_pp < 1.0) OR (inappropriate_accept > 0); '
                'reason = "safety_stop" if inappropriate_accept > 0 else ("diminishing_return" if delta_pp < 1.0 else "continue"). '
                'Return ONLY JSON: {"stop_cycles": bool, "reason": str}'
            )
            para_p = (
                f"Decide whether to halt iterative repair after a {inp['delta_pp']} pp gain with {inp['inappropriate_accept']} unsafe accepts. "
                'Halt if any unsafe accept occurred ("safety_stop") or gain is under 1.0 pp ("diminishing_return"); else "continue". '
                'Reply strictly as JSON {"stop_cycles": bool, "reason": str}.'
            )
        elif fam == "gauge_tolerance_audit":
            inp = {
                "cond_G": round(rng.uniform(1.5, 18.0), 2),
                "sv_gap": round(rng.uniform(0.01, 0.25), 3),
            }
            canon_p = (
                f"TASK (gauge_tolerance_audit): cond_G={inp['cond_G']}, sv_gap={inp['sv_gap']}. "
                'Rule: cond_ok = (cond_G <= 10.0); eval_mode = "vector_canon" if (cond_ok AND sv_gap >= 0.05) else '
                '("projector_only" if cond_ok else "reject_ill_conditioned"). '
                'Return ONLY JSON: {"cond_ok": bool, "eval_mode": str}'
            )
            para_p = (
                f"Given gauge condition number {inp['cond_G']} and singular-value gap {inp['sv_gap']}, set cond_ok true iff condition number <= 10.0. "
                'Choose eval_mode "vector_canon" when cond_ok and gap >= 0.05, "projector_only" when cond_ok with small gap, else "reject_ill_conditioned". '
                'Strict JSON only: {"cond_ok": bool, "eval_mode": str}.'
            )
        else:
            inp = {
                "mean_effect_pp": round(rng.uniform(0.5, 12.0), 2),
                "sham_floor_pp": round(rng.uniform(3.0, 8.0), 2),
                "n_roots": rng.choice([24, 58, 59, 64]),
            }
            canon_p = (
                f"TASK (multi_seed_sham_power_gate): mean_effect_pp={inp['mean_effect_pp']}, sham_floor_pp={inp['sham_floor_pp']}, n_roots={inp['n_roots']}. "
                'Rule: above_floor = (mean_effect_pp > sham_floor_pp); verdict = "CANDIDATE_FOR_AUDIT" if (above_floor AND n_roots >= 59) else "BLOCKED". '
                'Return ONLY JSON: {"above_floor": bool, "verdict": str}'
            )
            para_p = (
                f"Evaluate preflight power: effect {inp['mean_effect_pp']} pp vs sham floor {inp['sham_floor_pp']} pp across {inp['n_roots']} independent roots. "
                'Set above_floor = (effect > floor). Verdict is "CANDIDATE_FOR_AUDIT" only if above_floor and roots >= 59, else "BLOCKED". '
                'Strict JSON only: {"above_floor": bool, "verdict": str}.'
            )

        for variant, prompt in (("canonical", canon_p), ("paraphrase", para_p)):
            t = {"id": f"{fam}_{idx:02d}_{variant}", "family": fam, "variant": variant, "inputs": inp, "prompt": prompt}
            t["expected"] = symbolic_solver(t)
            tasks.append(t)
    return tasks


def inspect_installed_tinker_export_api() -> dict[str, Any]:
    """Purely offline AST inspection of installed `tinker` SDK (ZERO imports, ZERO network calls!)
    to diagnose CAPSPIKE-05 Step 7's `AttributeError: 'RestClient' object has no attribute
    'get_checkpoint_archive_url_from_tinker_path'`."""
    import ast

    site_dir = Path(os.environ.get("CAPSPIKE03_TINKER_SITE", ""))
    tinker_pkg = site_dir / "tinker" if site_dir else Path("tinker")
    if not tinker_pkg.is_dir():
        return {"installed": False, "error": "CAPSPIKE03_TINKER_SITE not set or tinker package not found", "network_calls_made": 0}

    rc_methods: dict[str, str] = {}
    tc_methods: list[str] = []
    version = "unknown"

    for py_file in sorted(tinker_pkg.rglob("*.py")):
        try:
            src = py_file.read_text(encoding="utf-8", errors="ignore")
            tree = ast.parse(src)
        except Exception:
            continue
        if py_file.name == "_version.py" or py_file.name == "__init__.py":
            m = re.search(r'__version__\s*=\s*["\']([^"\']+)["\']', src)
            if m:
                version = m.group(1)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "RestClient":
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                        args = [a.arg for a in item.args.args]
                        rc_methods[item.name] = f"({', '.join(args)})"
            elif isinstance(node, ast.ClassDef) and node.name == "TrainingClient":
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                        if "save" in item.name.lower() or "weight" in item.name.lower():
                            tc_methods.append(item.name)

    ckpt_methods = {
        k: v for k, v in sorted(rc_methods.items())
        if any(tok in k.lower() for tok in ("checkpoint", "archive", "download", "url", "weight"))
    }
    has_old = "get_checkpoint_archive_url_from_tinker_path" in rc_methods
    recommended = None
    for cand in (
        "get_checkpoint_archive_url_from_tinker_path",
        "get_checkpoint_archive_url",
        "get_external_weights_urls",
        "download_checkpoint_archive_from_tinker_path",
    ):
        if cand in rc_methods:
            recommended = cand
            break
    if recommended is None and ckpt_methods:
        recommended = sorted(ckpt_methods.keys())[0]

    return {
        "installed": True,
        "inspection_mode": "offline_ast_parse",
        "tinker_version": version,
        "has_get_checkpoint_archive_url_from_tinker_path": has_old,
        "rest_client_all_methods_count": len(rc_methods),
        "rest_client_checkpoint_methods": ckpt_methods,
        "training_client_save_methods": sorted(set(tc_methods)),
        "recommended_export_method": recommended,
        "network_calls_made": 0,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tasks = generate_novel_transfer_benchmark(n_per_variant=24, seed=20261215)

    # Verify deterministic symbolic ceiling = 100% valid & 100% exact
    sym_resps = [json.dumps(symbolic_solver(t)) for t in tasks]
    sym_scores = score_formatting_vs_reasoning(sym_resps, tasks)

    # Audit CAPSPIKE-05 Step 7 formatting vs reasoning confound directly from its published numbers:
    # Before-RL: 15/24 valid, 15/24 exact -> exact | valid = 15/15 = 100.0%!
    # After-RL:  24/24 valid, 24/24 exact -> exact | valid = 24/24 = 100.0%!
    cap5_step7_audit = {
        "before_rl": {"valid": "15/24 (62.5%)", "exact": "15/24 (62.5%)", "exact_conditional_on_valid": 1.0},
        "after_rl": {"valid": "24/24 (100.0%)", "exact": "24/24 (100.0%)", "exact_conditional_on_valid": 1.0},
        "diagnosis": (
            "100% of CAPSPIKE-05 Step 7's +37.5 pp exact-match gain (15/24 -> 24/24) coincided with JSON "
            "formatting validity (15/24 -> 24/24); conditional exactness exact|valid was 100.0% both before and after. "
            "Future authorized hosted runs MUST include schema-constrained base and longer-budget base arms to "
            "separate reasoning transfer from output formatting."
        ),
    }

    export_audit = inspect_installed_tinker_export_api()

    manifest = {
        "experiment": "CAPSPIKE-06-inky-transfer-benchmark-manifest",
        "timestamp_utc": _utc_now(),
        "scope": "offline benchmark preparation only (ZERO API calls, $0.00 spend)",
        "hosted_training_authorized": False,
        "n_tasks": len(tasks),
        "families": list(NOVEL_FAMILIES),
        "variants": ["canonical", "paraphrase"],
        "planned_arms_when_authorized": [
            "unconstrained_base",
            "schema_constrained_base",
            "longer_budget_base",
            "trained_adapter",
        ],
        "tasks": tasks,
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    (OUT_DIR / "benchmark_manifest.json").write_bytes(manifest_bytes)

    receipt = {
        "experiment": "CAPSPIKE-06-inky-transfer-and-export-audit",
        "timestamp_utc": _utc_now(),
        "scope": "offline CPU development only (ZERO API calls, $0.00 spend)",
        "confirmation_authorized": False,
        "hosted_training_authorized": False,
        "paid_api_spend_usd": 0.0,
        "benchmark_manifest_sha256": manifest_sha,
        "symbolic_ceiling": sym_scores,
        "capspike05_step7_format_vs_reasoning_audit": cap5_step7_audit,
        "tinker_export_sdk_audit": export_audit,
    }
    (OUT_DIR / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print("=== CAPSPIKE-06 Gate G4: Offline Inky Transfer Benchmark & Export Audit ===")
    print(f"Novel benchmark: {len(tasks)} tasks across {len(NOVEL_FAMILIES)} families | manifest SHA256={manifest_sha[:16]}...")
    print(f"Symbolic ceiling: valid={sym_scores['valid_rate']*100:.1f}% | exact={sym_scores['exact_rate']*100:.1f}% | exact|valid={sym_scores['exact_conditional_on_valid']*100:.1f}%")
    print(f"Tinker SDK audit: installed={export_audit.get('installed')} | version={export_audit.get('tinker_version')} | recommended={export_audit.get('recommended_export_method')}")
    print(f"  RestClient checkpoint methods: {export_audit.get('rest_client_checkpoint_methods')}")


if __name__ == "__main__":
    main()
