"""Generate and run the registered Sudoku development roster with capped workers."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

from .parity_supervisor import run

HERE = Path(__file__).resolve().parent
REGISTRATION = HERE / "DEVELOPMENT_REGISTRATION.json"
PACKAGE = "mechinterp.bpd.experiments.probabilistic_recurrence"
PUBLIC_PUZZLES = Path("mechinterp/loopscope02/results/benchmark_bundle.json")
PUBLIC_HASHES = Path("supplements/loopscope04_arg03_receipts/loopscope04/rep_eval_strata.json")


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def matches_text_sha256(path, expected):
    """Accept the same frozen text with Git's LF or CRLF checkout."""
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return any(sha256(data).hexdigest() == expected
               for data in (raw, lf, lf.replace(b"\n", b"\r\n")))


def generate(output):
    from mechinterp.dark_fiber_gyms import sudoku_roster as sudoku

    parity = json.loads((HERE / "fresh_native_validation/SUMMARY.json").read_text())
    if (parity["status"] != "PASS" or not matches_text_sha256(
            HERE / "PARITY_NATIVE_FREEZE.json", parity["freeze_sha256"])):
        raise ValueError("fresh native parity admission is missing or stale")
    reg = json.loads(REGISTRATION.read_text())
    rng = random.Random(reg["generator_seed"])
    banned, signatures, archive_hashes = sudoku._build_exclusion_index([PUBLIC_PUZZLES])
    history = json.loads(PUBLIC_HASHES.read_text())
    old_ids = {row["case_id"] for row in history["rows"]}
    archive_hashes[PUBLIC_HASHES.as_posix()] = sha256(PUBLIC_HASHES.read_bytes()).hexdigest()
    rows = []
    for attempt in range(reg["attempt_cap"]):
        solution = sudoku.generate_diverse_solution(rng)
        question = sudoku.delete_clues(solution, rng.randint(25,30), rng)
        if question is None:
            continue
        root_id = sha256(question.encode()).hexdigest()
        if root_id in old_ids or not sudoku._is_novel_and_register(question, banned, signatures):
            continue
        if sudoku.count_solutions(question) != 1:
            raise RuntimeError("generator uniqueness check failed")
        rows.append({"id": root_id, "question": question, "answer": solution, "attempt": attempt})
        if len(rows) == reg["root_count"]:
            break
    if len(rows) != reg["root_count"]:
        raise RuntimeError(f"registered roster incomplete: {len(rows)}")
    write_json(output, {"source_hashes": archive_hashes,
                        "registration_sha256": sha256(REGISTRATION.read_bytes()).hexdigest(),
                        "scope": "fresh development only", "roots": rows})


def payload(result):
    if result["status"] != "completed":
        return None
    lines = result["stdout"].splitlines()
    if len(lines) != 2 or not lines[0].startswith("READY "):
        raise ValueError("malformed worker receipt")
    return json.loads(lines[1])


def execute(checkpoint, roster, receipts, scratch):
    document = json.loads(roster.read_text())
    reg = json.loads(REGISTRATION.read_text())
    if (document["scope"] != "fresh development only"
            or not matches_text_sha256(REGISTRATION, document["registration_sha256"])
            or len(document["roots"]) != reg["root_count"]
            or len({r["id"] for r in document["roots"]}) != reg["root_count"]):
        raise ValueError("roster or registration changed")
    receipts.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(document["roots"]):
        root = scratch / f"root_{index:03}.json"
        write_json(root, row)
        for rank in reg["ranks"]:
            base = [sys.executable, "-m", PACKAGE + ".native_development",
                    "--checkpoint", str(checkpoint.resolve()), "--root", str(root.resolve()),
                    "--rank", str(rank)]
            path = receipts / f"r{rank:02}_{index:03}.json"
            if not path.exists():
                result = run(base, ready=True)
                write_json(path, result)
            else:
                result = json.loads(path.read_text())
            data = payload(result)
            extra = receipts / f"extra_r{rank:02}_{index:03}.json"
            if not extra.exists():
                if data is None:
                    write_json(extra, {"status": "not_computable", "reason": "matched arm time unavailable"})
                else:
                    budget = min(24, data["selection_seconds"] + data["arms"]["credit"]["continuation_seconds"])
                    write_json(extra, run(base + ["--extra-budget", str(budget)], ready=True))
            print(index, rank, result["status"], round(result.get("arm_wall_seconds") or 0, 2), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    generate_args = commands.add_parser("generate")
    generate_args.add_argument("--roster", required=True, type=Path)
    run_args = commands.add_parser("run")
    for name in ("checkpoint", "roster", "receipts", "scratch"):
        run_args.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        if args.roster.exists():
            raise FileExistsError(args.roster)
        generate(args.roster)
    else:
        execute(args.checkpoint, args.roster, args.receipts, args.scratch)


if __name__ == "__main__":
    main()
