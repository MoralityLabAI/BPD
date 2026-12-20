"""TraceFixer bindings for the independent confirmation."""
from pathlib import Path
import sys

import binding as parent
from binding import BASE, PRIOR, FITS, ROOTS, PAIRS, get, check_old, sha256_file, write_receipt
from gate import pilot, plan

HERE = Path(__file__).resolve().parent
WORK = BASE/"multi"


def read(name):
    return get(name, HERE)


def emit(name, **fields):
    path = HERE/(name+".json")
    if path.exists():
        raise FileExistsError(path)
    print(name, write_receipt(path, fields))


def pins(*sources):
    return {key: sha256_file(HERE/key) for key in
            ("PLAN.md", "ledger.py", "../transfer/binding.py", *sources)}


def spec():
    return pilot(get("rx-dev")["rows"], [[-1, 1]]*ROOTS, "multidirection")


def preflight(planner):
    assert not (HERE/"freeze.json").exists() and not WORK.exists()
    assert sha256_file(planner) == get("gate")["planner"]
    parent.ready()
    payload = spec()
    report = plan(payload, planner)
    emit("gate", planner=sha256_file(planner), spec=payload, report=report,
         dev=get("rx-dev")["receipt_sha256"], source=pins("../gate.py"))
    print(report["verdict"], report["mean_pilot_effect"]*32, report["mechanistic_variation_floor"]*32)
    assert report["verdict"] == "READY_FOR_CONFIRMATION"


def check_freeze():
    frozen = read("freeze")
    gate = read("gate")
    assert gate["report"]["verdict"] == "READY_FOR_CONFIRMATION"
    assert gate["receipt_sha256"] == frozen["gate"]
    assert frozen["basis"] == check_old()["basis"]
    assert frozen["source"] == pins("design.py", "detector.py", "learn.py", "worlds.py",
                                     "../transfer/adapters.py", "../transfer/cases.py")
    assert sha256_file(HERE/"detector.npz") == frozen["detector"]
    return frozen["receipt_sha256"]


def ready():
    parent.ready()
    lock = check_freeze()
    WORK.mkdir(exist_ok=True)
    return lock


if __name__ == "__main__":
    preflight(Path(sys.argv[1]))
