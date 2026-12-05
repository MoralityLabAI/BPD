"""Command line entry point; no model training or protected-cohort loading."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest

from . import harness


def emit(value, output=None):
    text = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if output:
        path = Path(output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    else:
        print(text, end="")


def self_test():
    here = Path(__file__).resolve().parent
    suite = unittest.defaultTestLoader.discover(str(here / "tests"), top_level_dir=str(here.parent))
    captured = io.StringIO()
    result = unittest.TextTestRunner(stream=captured, verbosity=1).run(suite)
    paths = sorted(here.glob("*.py")) + sorted((here / "tests").glob("*.py"))
    paths += [here / "plan.json", here / "receipt.schema.json", here.parent / "versions.json"]
    hashes = {str(path.relative_to(here.parent)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in paths}
    receipt = {"schema_version": 1, "evidence_class": "source_fixture",
               "verdict": "PASS" if result.wasSuccessful() else "FAIL",
               "tests_run": result.testsRun, "failures": len(result.failures),
               "errors": len(result.errors), "native_model_runs": 0,
               "trained_model_scores": 0, "scientific_winner": None,
               "source_hashes": hashes, "test_output": captured.getvalue()}
    return receipt, 0 if result.wasSuccessful() else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the four registered families")
    plan = commands.add_parser("plan", help="print a pending development contract")
    plan.add_argument("--lane", choices=sorted(harness.LANES), default="frozen_model")
    plan.add_argument("--output")
    for command in ("validate", "score"):
        item = commands.add_parser(command)
        item.add_argument("--plan", default=str(Path(__file__).with_name("plan.json")))
        item.add_argument("--output")
        item.add_argument("receipts", nargs="+")
    smoke = commands.add_parser("self-test", help="exercise source-only admission/scoring fixtures")
    smoke.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            emit({"families": list(harness.registry().values()), "scientific_winner": None})
        elif args.command == "plan":
            emit(harness.planned(args.lane), args.output)
        elif args.command == "self-test":
            receipt, status = self_test()
            emit(receipt, args.output)
            return status
        else:
            declared = harness.load_json(args.plan)
            receipts = [harness.load_json(path) for path in args.receipts]
            if args.command == "score":
                result = harness.score_receipts(receipts, declared)
            else:
                validated = [harness.validate_receipt(item, declared) for item in receipts]
                names = [item["family"] for item in validated]
                harness.require(len(names) == len(set(names)), "duplicate family receipts")
                result = {"admitted_receipts": names, "scientific_winner": None,
                          "missing_entrants": sorted(set(declared["entrants"]) - set(names))}
            emit(result, args.output)
        return 0
    except (harness.AdmissionError, OSError, ValueError, TypeError, KeyError) as error:
        print(f"tournament: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
