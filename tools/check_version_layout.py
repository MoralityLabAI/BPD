"""Audit the four method families and the frozen v1 source boundary.

The audit reads code and metadata. Historical evaluation datasets are outside
its inputs. Use --test to run only the new reference and tournament suites.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = ("v1", "v2", "v2b", "v2c")


def checked_path(relative: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError("expected a relative repository path")
    candidate = ROOT / relative
    if Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError(f"invalid repository path: {relative}")
    if not candidate.resolve().is_relative_to(ROOT):
        raise ValueError(f"path leaves the repository: {relative}")
    return candidate


def audit() -> dict:
    registry = json.loads((ROOT / "versions.json").read_text())
    families = registry["families"]
    if registry["schema_version"] != 1 or [row["id"] for row in families] != list(FAMILIES):
        raise ValueError("registry must declare v1, v2, v2b and v2c once, in order")
    for row in families:
        directory = checked_path(row["path"])
        for name in ("README.md", "__init__.py"):
            if not (directory / name).is_file():
                raise ValueError(f"missing family entry point: {directory.name}/{name}")
        for relative in row["source_paths"] + row["foundation_paths"]:
            if not checked_path(relative).exists():
                raise ValueError(f"missing source or foundation path: {relative}")
        module_name, attribute = row["reference_api"].rsplit(".", 1)
        module = importlib.import_module(module_name)
        if not callable(getattr(module, attribute)):
            raise ValueError(f"reference API is not callable: {row['reference_api']}")
        if row["native_adapter_status"] not in ("pending", "implemented"):
            raise ValueError("unknown native adapter status")

    baseline = json.loads((ROOT / "v1/manifest.json").read_text())
    if baseline["base_commit"] != registry["base_commit"]:
        raise ValueError("registry and baseline disagree about the source snapshot")
    seen = set()
    for entry in baseline["engine_files"]:
        relative = entry["path"]
        if relative in seen or not relative.startswith("mechinterp/bpd/") or not relative.endswith(".py"):
            raise ValueError(f"invalid baseline code entry: {relative}")
        seen.add(relative)
        actual = hashlib.sha256(checked_path(relative).read_bytes()).hexdigest()
        if actual != entry["sha256"]:
            raise ValueError(f"v1 source differs from the baseline: {relative}")
    if not seen:
        raise ValueError("baseline engine manifest is empty")
    for row in baseline["study_directories"]:
        if not checked_path(row["path"]).is_dir():
            raise ValueError(f"missing historical directory: {row['path']}")
        if any(family not in FAMILIES for family in row["reuse_by"]):
            raise ValueError("unknown reuse family in historical index")

    from tournament.harness import validate_plan
    validate_plan(json.loads((ROOT / "tournament/plan.json").read_text()))
    return {
        "status": "PASS",
        "families": list(FAMILIES),
        "v1_engine_files_verified": len(seen),
        "historical_study_directories_indexed": len(baseline["study_directories"]),
        "native_adapter_status": {row["id"]: row["native_adapter_status"] for row in families},
        "base_commit": registry["base_commit"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="run the new source and receipt suites")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    try:
        result = audit()
        print(json.dumps(result, indent=2))
        if args.test:
            for family in (*FAMILIES, "tournament"):
                tests = ROOT / family / "tests"
                if tests.is_dir():
                    subprocess.run(
                        [sys.executable, "-m", "unittest", "discover", "-s", str(tests), "-v"],
                        cwd=ROOT, check=True,
                    )
    except (OSError, ValueError, KeyError, AttributeError, ImportError, subprocess.CalledProcessError) as exc:
        print(f"version audit failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
