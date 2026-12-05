"""Verify the completed tournament receipts and hash the files needed to audit them."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
OUT = PROJECT / "outputs/tournament"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reject_nonfinite(value):
    raise ValueError(f"Nonfinite JSON value {value}")


def read(path):
    return json.loads(path.read_bytes(), parse_constant=reject_nonfinite)


def read_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line, parse_constant=reject_nonfinite) for line in stream]


def check_rows(path, expected):
    rows = read_rows(path)
    assert len(rows) == expected["rows"] and sha256(path) == expected["sha256"], path
    return rows


def check_ram():
    ram = read(OUT / "ram/summary.json")
    timing = read(OUT / "pass-timing/summary.json")
    assert sha256(PROJECT / "work/ram-contenders/replay.py") == ram["scorer_sha256"]
    assert sha256(PROJECT / "work/ram-contenders/pass_timing.py") == timing["scorer_sha256"]
    for cohort, summary in timing["cohorts"].items():
        combined = ram["cohorts"][cohort.replace("-", "_")]
        for kind, evidence in summary["inputs"].items():
            input_file = OUT / "ram" / evidence["file"]
            rows = check_rows(input_file, evidence)
            key = {"roots": "cohort_file", "query": "query_file", "token": "token_file"}[kind]
            assert combined[key]["sha256"] == evidence["sha256"]
            assert len({row["root"] for row in rows}) == summary["roots"]
            if kind == "token":
                assert all(len(row["arms"]) == 23 for row in rows)
                assert len({(row["root"], row["visit"]) for row in rows}) == len(rows)
        check_rows(OUT / f"pass-timing/{cohort}-token-transitions.jsonl", summary["paired_token_rows"])
        check_rows(OUT / f"pass-timing/{cohort}-site17-query-timing.jsonl", summary["paired_site17_query_rows"])


def check_gpu():
    gpu = read(OUT / "gpu/summary.json")
    distributions = read(OUT / "gpu-distributions.json")
    rows = read_rows(OUT / "gpu/paired.jsonl")
    root_sets = defaultdict(set)
    for row in rows:
        root_sets[row["arm"]].add(row["root"])
    expected_roots = root_sets["dense"]
    assert len(expected_roots) == 8 and len(rows) == 8 * len(gpu["arm_stats"])
    assert set(root_sets) == set(gpu["arm_stats"])
    assert set(distributions["arms"]) == set(root_sets) - {"dense"}
    assert gpu["arm_stats"]["dense-repeat"]["trace_sha256"] == gpu["arm_stats"]["dense"]["trace_sha256"]
    for arm, stats in gpu["arm_stats"].items():
        assert root_sets[arm] == expected_roots
        assert sha256(OUT / f"gpu/{arm}.log") == stats["log_sha256"]
        assert sha256(OUT / f"gpu/{arm}-device.csv") == stats["telemetry_sha256"]
        if arm in distributions["arms"]:
            assert distributions["arms"][arm]["trace_sha256"] == stats["trace_sha256"]
            assert set(distributions["arms"][arm]["roots"]) == expected_roots
    return sorted(root_sets)


def check_interventions():
    visits = (17, 29, 41)
    controls = {"dense", "identity", "bpd_zero", "rotated_sham", "svd_dose_matched"}
    populations = []
    for visit in visits:
        prefix = f"native-visit{visit}"
        summary = read(OUT / "gpu" / f"{prefix}-summary.json")
        path = OUT / "gpu" / f"{prefix}-paired.jsonl"
        assert sha256(path) == summary["paired_sha256"] and summary["identity_logits_bitwise_equal"]
        rows = read_rows(path)
        pairs = {(row["root"], row["arm"]): row for row in rows}
        roots = {row["root"] for row in rows}
        assert len(rows) == len(pairs) == 40 and len(roots) == 8
        assert all(row["visit"] == visit for row in rows)
        assert set(pairs) == {(root, arm) for root in roots for arm in controls}
        for root in roots:
            assert pairs[root, "dense"]["clean_reference_logprob"] == pairs[root, "identity"]["clean_reference_logprob"]
        populations.append(roots)
    assert populations[0] == populations[1] == populations[2]
    contrasts = read_rows(OUT / "gpu/native-early-late-paired.jsonl")
    assert len(contrasts) == 24 and len({(row["root"], row["control"]) for row in contrasts}) == 24
    return len(visits) * 40


def main():
    t02 = read(OUT / "t02/replay.json")
    t03 = read(OUT / "t03/root-arm-replay.json")
    catloop = read(OUT / "slt/catloop-dev-replay.json")
    assert t02["all_recorded_mse_recomputed"] and t02["counts"]["family_predictions"] == 13824
    assert t03["totals"]["official_checks"] == 50526 and t03["totals"]["failed_rows"] == 0
    assert sum(gym["checks"] for gym in read(OUT / "t03/official-audit.json").values()) == 50526
    assert catloop["scored_arm_rows"] == 1000 and catloop["missing_arm_rows"] == 0
    check_ram()
    arms = check_gpu()
    intervention_rows = check_interventions()
    manifest_path = OUT / "manifest.json"
    files = sorted(path for path in OUT.rglob("*") if path.is_file() and path != manifest_path)
    for path in files:
        if path.suffix == ".json":
            read(path)
        elif path.suffix == ".jsonl":
            read_rows(path)
    work_sources = [
        "t02_compare.py", "t03-replay/audit_bpd_t03.py", "t03-replay/reconcile.py",
        "slt-replay/recount_catloop.py", "ram-contenders/replay.py", "ram-contenders/pass_timing.py",
        "distribution_replay.py", "tournament_manifest.py",
    ]
    sources = {f"work/{name}": sha256(PROJECT / "work" / name) for name in work_sources}
    gpu_sources = OUT / "gpu/reproduce"
    for name, expected in read(gpu_sources / "source-sha256.json").items():
        path = gpu_sources / name
        assert sha256(path) == expected
        sources[path.relative_to(PROJECT).as_posix()] = expected
    manifest = {
        "registered_bpd_families": ["v1", "v2", "v2b", "v2c"],
        "t02_archived_family_predictions": t02["counts"]["family_predictions"],
        "t03_archived_predictions": t03["totals"]["rows"],
        "native_squid_arms": arms,
        "native_offload_paired_intervention_rows": intervention_rows,
        "ram_vocabulary_readouts": 23,
        "tournament_files_sha256": {p.relative_to(OUT).as_posix(): sha256(p) for p in files},
        "reproduction_scripts_sha256": sources,
    }
    manifest_path.write_bytes((json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    print(f"Verified {len(files)} tournament files and {len(sources)} reproduction scripts.")


if __name__ == "__main__":
    main()
