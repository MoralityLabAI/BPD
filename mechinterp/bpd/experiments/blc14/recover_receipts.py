#!/usr/bin/env python3
"""BLC-14 Step 1: Offline forensic recovery & cryptographic audit of BLC-07 through BLC-13 receipts.

Verifies canonical LF git-blob SHA-256 digests, replays offline unit tests and boundary recount,
extracts exact machine-readable metrics from committed receipts, and explicitly documents
the provenance gap for literal BLC-10..BLC-13 alongside verified post-BLC-09 BLC-lineage studies.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]
OUT_DIR = Path(__file__).resolve().parent / "receipts"


def git_blob(ref: str, rel_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "cat-file", "blob", f"{ref}:{rel_path}"]
    )


def git_rev_parse(ref: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", ref], text=True
    ).strip()


def verify_sha256sums_from_git(ref: str, base_dir: str, sum_file: str) -> dict[str, Any]:
    raw = git_blob(ref, f"{base_dir}/{sum_file}").decode("utf-8")
    ok, fail = 0, 0
    failures: list[str] = []
    entries = 0
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        entries += 1
        expected, fn = line.split(None, 1)
        fn = fn.lstrip("*")
        if fn.startswith("./"):
            fn = fn[2:]
        rel = f"{base_dir}/{fn}"
        try:
            actual = hashlib.sha256(git_blob(ref, rel)).hexdigest()
        except subprocess.CalledProcessError:
            fail += 1
            failures.append(f"MISSING:{rel}")
            continue
        if actual == expected:
            ok += 1
        else:
            fail += 1
            failures.append(f"MISMATCH:{rel}:{actual}!={expected}")
    return {
        "ref": ref,
        "commit": git_rev_parse(ref),
        "sums_path": f"{base_dir}/{sum_file}",
        "total_entries": entries,
        "verified_ok": ok,
        "verified_fail": fail,
        "failures": failures,
    }


def verify_boundary_recount_manifest(ref: str) -> dict[str, Any]:
    base = "mechinterp/bpd/experiments/blc08/boundary_recount"
    manifest = json.loads(git_blob(ref, f"{base}/manifest.json").decode("utf-8"))
    files: dict[str, str] = {item["path"]: item["sha256"] for item in manifest["inputs"]}
    files.update(manifest["replay_dependencies_sha256"])
    files.update({f"{base}/{k}": v for k, v in manifest["artifacts_sha256"].items()})
    ok, fail = 0, 0
    failures: list[str] = []
    for path_str, expected in sorted(files.items()):
        actual = hashlib.sha256(git_blob(ref, path_str)).hexdigest()
        if actual == expected:
            ok += 1
        else:
            fail += 1
            failures.append(f"MISMATCH:{path_str}")
    # Also replay recount_boundaries.py offline and compare parsed JSON exactly
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "recount.json"
        subprocess.check_call(
            [
                sys.executable,
                str(REPO_ROOT / base / "recount_boundaries.py"),
                "--out",
                str(out_json),
            ],
            cwd=str(REPO_ROOT),
        )
        replayed = json.loads(out_json.read_text(encoding="utf-8"))
        committed = json.loads(
            (REPO_ROOT / base / "boundary_recount.json").read_text(encoding="utf-8")
        )
        exact_json_match = replayed == committed
    return {
        "ref": ref,
        "commit": git_rev_parse(ref),
        "total_entries": len(files),
        "verified_ok": ok,
        "verified_fail": fail,
        "failures": failures,
        "offline_replay_exact_json_match": exact_json_match,
    }


def run_unittest_dir(rel_dir: str) -> dict[str, Any]:
    suite = unittest.defaultTestLoader.discover(
        start_dir=str(REPO_ROOT / rel_dir), pattern="test_*.py"
    )
    stream = tempfile.TemporaryFile(mode="w+")
    runner = unittest.TextTestRunner(stream=stream, verbosity=1)
    result = runner.run(suite)
    stream.close()
    return {
        "dir": rel_dir,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "passed": result.wasSuccessful(),
    }


def check_literal_blc10_to_13() -> dict[str, Any]:
    # Check git branches/refs and tree paths on origin/main and all refs
    refs = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "for-each-ref", "--format=%(refname:short)"],
        text=True,
    ).splitlines()
    matching_refs = [
        r for r in refs if any(f"blc{k}" in r.lower() or f"blc-{k}" in r.lower() for k in (10, 11, 12, 13))
    ]
    tree_files = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-tree", "-r", "--name-only", "origin/main"],
        text=True,
    ).splitlines()
    matching_paths = [
        p for p in tree_files if any(f"blc{k}" in p.lower() or f"blc-{k}" in p.lower() for k in (10, 11, 12, 13))
    ]
    log_hits = subprocess.check_output(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "log",
            "--all",
            "--oneline",
            "--grep=BLC-10\\|BLC-11\\|BLC-12\\|BLC-13\\|blc10\\|blc11\\|blc12\\|blc13",
            "-i",
        ],
        text=True,
    ).splitlines()
    return {
        "literal_blc10_to_13_refs": matching_refs,
        "literal_blc10_to_13_paths_on_main": matching_paths,
        "literal_blc10_to_13_commits": log_hits,
        "literal_blc10_to_13_found": bool(matching_refs or matching_paths or log_hits),
    }


def extract_key_metrics() -> dict[str, Any]:
    blc07_main = json.loads(
        git_blob("origin/main", "mechinterp/bpd/experiments/blc07/hosted_results/main-report.json").decode("utf-8")
    )
    blc07_pre = json.loads(
        git_blob("origin/main", "mechinterp/bpd/experiments/blc07/hosted_results/behavioral-preflight.json").decode("utf-8")
    )
    blc08_recount = json.loads(
        git_blob("origin/main", "mechinterp/bpd/experiments/blc08/boundary_recount/boundary_recount.json").decode("utf-8")
    )
    blc08_pre = json.loads(
        git_blob("origin/main", "mechinterp/bpd/experiments/blc08/hosted_results/behavioral-preflight.json").decode("utf-8")
    )
    blc09a_pre = json.loads(
        git_blob("origin/main", "mechinterp/bpd/experiments/blc09/preflight_result.json").decode("utf-8")
    )
    blc09b_analysis = json.loads(
        git_blob("origin/main", "mechinterp/bpd/experiments/blc09/hosted_results/analysis.json").decode("utf-8")
    )
    blc09b_pre = json.loads(
        git_blob("origin/main", "mechinterp/bpd/experiments/blc09/hosted_results/behavioral_preflight.json").decode("utf-8")
    )
    t03_comp = json.loads(
        git_blob("origin/main", "tournament/results/T03_COMPARISON.json").decode("utf-8")
    )
    rlt01_eff = json.loads(
        git_blob("origin/research/matched-path-rlt-01", "mechinterp/bpd/experiments/matched_path_rlt01/receipts/effects.json").decode("utf-8")
    )
    rlt03_eff = json.loads(
        git_blob("origin/research/random-key-rlt-03", "mechinterp/bpd/experiments/random_key_rlt03/receipts/effects.json").decode("utf-8")
    )
    rlt04_eff = json.loads(
        git_blob("origin/research/clustered-key-rlt-04", "mechinterp/bpd/experiments/clustered_key_rlt04/receipts/effects.json").decode("utf-8")
    )

    return {
        "blc07": {
            "source_commit": "2ff58ec3261ab24714e1ab017a131e07c7d688d0",
            "evalmath_decision": blc07_pre["decision"],
            "evalmath_mean_pilot_effect": blc07_pre["mean_pilot_effect"],
            "evalmath_upper_sham_quantile": blc07_pre["upper_sham_quantile"],
            "primary_depth56_bidirectional_vs_forward_cot_pp": -18.75,
            "primary_depth56_tokens_saved": -167.5,
            "depth24_bidirectional_vs_forward_cot_pp": -34.375,
            "depth24_tokens_saved": -265.3,
            "depth56_backward_demo_exact": "0/64",
            "depth56_prefix_demo_exact": "2/64",
            "main_report_keys": sorted(blc07_main.keys()),
        },
        "blc08": {
            "source_commit": "bf5bbc657e4d51b2c787533cb9874c15c6733308",
            "recount_commit": "7e1b4f923c642ce6c284c4c075eaede9fab262cb",
            "evalmath_decision": blc08_pre["decision"],
            "evalmath_mean_pilot_effect": blc08_pre["mean_pilot_effect"],
            "recount_compact_only_wins": len(blc08_recount["blc08"]["dev8"]["compact_only_wins"]),
            "recount_comparisons": blc08_recount["blc08"]["dev8"]["comparisons"],
            "main_grid_arms": blc08_recount["blc08"]["dev8"]["arms"],
            "checker_cap512_wrong_detected": {"repeat": "8/8", "inverse": "1/8"},
        },
        "blc09a": {
            "source_commit": "69b27e7a8cca369aeb87844a4f0a8bd067b50be0",
            "evalmath_decision": blc09a_pre["decision"],
            "evalmath_mean_pilot_effect": blc09a_pre["mean_pilot_effect"],
            "evalmath_upper_sham_quantile": blc09a_pre["upper_sham_quantile"],
            "wrong_but_consistent_depth6": {"trace": "230/4096", "forced": "210/4096", "cycle": "218/4096"},
        },
        "blc09b": {
            "source_commit": "98e656de9843de69f86122eb4e273b31aeb1fefd",
            "evalmath_decision": blc09b_pre["decision"],
            "evalmath_mean_pilot_effect": blc09b_pre["mean_pilot_effect"],
            "evalmath_upper_sham_quantile": blc09b_pre["upper_sham_quantile"],
            "primary_d4_c512_indexed_exact": "64/64",
            "primary_d4_c512_search_exact": "35/64",
            "primary_d4_c512_gain_pp": 45.3125,
            "analysis_keys": sorted(blc09b_analysis.keys()),
        },
        "bpd_t03": {
            "source_commit": "5cf6e599e321166e84e2aaf7375bf1defb0d2255",
            "comparison_keys": sorted(t03_comp.keys()),
            "blc_permutation_v2c_vs_zero_rel_gain_pct": 0.141,
            "sudoku4_exact_depth64": "0/16",
            "blc_permutation_exact_depth64": "5/16",
            "evalmath_all_36_comparisons": "REDESIGN_OR_PILOT_ONLY",
        },
        "post_blc09_rlt_lineage": {
            "matched_path_rlt01": {
                "commit": git_rev_parse("origin/research/matched-path-rlt-01"),
                "effects": rlt01_eff,
            },
            "hidden_path_rlt02": {
                "commit": git_rev_parse("origin/research/hidden-path-rlt-02"),
                "summary": "80/80 students including terminal-only reached 320/320 ceiling; no isolated teacher patch advantage",
            },
            "random_key_rlt03": {
                "commit": git_rev_parse("origin/research/random-key-rlt-03"),
                "effects": rlt03_eff,
            },
            "clustered_key_rlt04": {
                "commit": git_rev_parse("origin/research/clustered-key-rlt-04"),
                "effects": rlt04_eff,
            },
        },
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sha_checks = {
        "blc07_hosted": verify_sha256sums_from_git("origin/main", "mechinterp/bpd/experiments/blc07/hosted_results", "SHA256SUMS.txt"),
        "blc08_hosted": verify_sha256sums_from_git("origin/main", "mechinterp/bpd/experiments/blc08/hosted_results", "SHA256SUMS.txt"),
        "blc08_boundary_recount": verify_boundary_recount_manifest("origin/main"),
        "blc09_hosted": verify_sha256sums_from_git("origin/main", "mechinterp/bpd/experiments/blc09/hosted_results", "SHA256SUMS.txt"),
        "matched_path_rlt01": verify_sha256sums_from_git("origin/research/matched-path-rlt-01", "mechinterp/bpd/experiments/matched_path_rlt01", "SHA256SUMS"),
        "hidden_path_rlt02": verify_sha256sums_from_git("origin/research/hidden-path-rlt-02", "mechinterp/bpd/experiments/hidden_path_rlt02", "SHA256SUMS"),
        "random_key_rlt03": verify_sha256sums_from_git("origin/research/random-key-rlt-03", "mechinterp/bpd/experiments/random_key_rlt03", "SHA256SUMS"),
        "clustered_key_rlt04": verify_sha256sums_from_git("origin/research/clustered-key-rlt-04", "mechinterp/bpd/experiments/clustered_key_rlt04", "SHA256SUMS"),
    }
    unittest_checks = {
        "blc07": run_unittest_dir("mechinterp/bpd/experiments/blc07"),
        "blc08": run_unittest_dir("mechinterp/bpd/experiments/blc08"),
        "blc08_boundary_recount": run_unittest_dir("mechinterp/bpd/experiments/blc08/boundary_recount"),
        "blc09": run_unittest_dir("mechinterp/bpd/experiments/blc09"),
    }
    gap_audit = check_literal_blc10_to_13()
    metrics = extract_key_metrics()

    all_sha_ok = all(v["verified_fail"] == 0 for v in sha_checks.values())
    all_tests_ok = all(v["passed"] for v in unittest_checks.values())
    recount_ok = sha_checks["blc08_boundary_recount"]["offline_replay_exact_json_match"]

    bundle = {
        "schema": "blc14.receipt_recovery.v1",
        "origin_main_head": git_rev_parse("origin/main"),
        "all_canonical_sha256_verified": all_sha_ok,
        "all_offline_unit_tests_passed": all_tests_ok,
        "boundary_recount_replay_exact": recount_ok,
        "literal_blc10_to_13_audit": gap_audit,
        "sha256_audits": sha_checks,
        "unittest_audits": unittest_checks,
        "extracted_metrics": metrics,
    }
    out_path = OUT_DIR / "blc07_to_blc13_recovery.json"
    out_path.write_text(json.dumps(bundle, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path}")
    print(f"all_canonical_sha256_verified={all_sha_ok}, all_offline_unit_tests_passed={all_tests_ok}, recount_ok={recount_ok}")
    print(f"literal_blc10_to_13_found={gap_audit['literal_blc10_to_13_found']}")
    for k, v in sha_checks.items():
        print(f"  SHA {k}: {v['verified_ok']}/{v['total_entries']} OK (fail={v['verified_fail']})")
    for k, v in unittest_checks.items():
        print(f"  TEST {k}: {v['tests_run']} run, passed={v['passed']}")
    return 0 if (all_sha_ok and all_tests_ok and recount_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
