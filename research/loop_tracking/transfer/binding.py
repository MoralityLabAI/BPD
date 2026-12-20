"""Transfer receipts. Keep the blind study's detector and physical bases immutable."""
from pathlib import Path
import json
import sys

from gate import plan, pilot
from study import BASE, HERE as BLIND, PRIOR, WORK as OLD, get, sha256_file, verify_receipt, write_receipt

HERE = Path(__file__).resolve().parent
WORK = BASE / "transfer"
FITS = 96
ROOTS = 64
PAIRS = 96
LOCK = "8f1f54da2e010ae18a8d1f1efc4a9916acf5d508182cb7bd34808f0e63faa936"
HASH = "6c97baea34f442f033914d4bdf273568395a5351b2709610f7bba5efab8c851d"
BASES = {"sender": BASE/"sender-basis.safetensors", "receiver": BASE/"receiver-basis.safetensors",
         "router": OLD/"router.safetensors"}


def read(name):
    return get(name, HERE)


def pins(*names):
    return {key: sha256_file(HERE / key) for key in ("binding.py", "PLAN.md", *names)}


def emit(name, **fields):
    path = HERE / (name+".json")
    if path.exists():
        raise FileExistsError(path)
    print(name, write_receipt(path, fields))


def check_old():
    lock = get("lock")
    assert lock["receipt_sha256"] == LOCK and lock["detector"] == HASH
    for source, digest in lock["source"].items():
        assert sha256_file(BLIND/source) == digest
    return lock


def ready():
    lock = check_old()
    assert sha256_file(OLD/"detector.npz") == HASH
    assert {k: sha256_file(f) for k, f in BASES.items()} == lock["basis"]
    assert sha256_file(BASE/"private-fit.safetensors") == get("sender-cal", PRIOR)["params"]
    gate = read("freeze")
    assert gate["report"]["verdict"] == "READY_FOR_CONFIRMATION"
    assert gate["source"] == pins("../gate.py", "../blind/monitor.py", "../blind/experiment.py")
    WORK.mkdir(exist_ok=True)
    return gate["receipt_sha256"]


def spec():
    return pilot(get("rx-dev")["rows"], [[-1, 1]]*ROOTS, "meter-transfer")


def freeze(planner):
    lock = check_old()
    assert {k: sha256_file(f) for k, f in BASES.items()} == lock["basis"]
    assert sha256_file(OLD/"detector.npz") == HASH
    assert sha256_file(planner) == get("gate")["planner"]
    p = spec()
    report = plan(p, planner)
    emit("freeze", detector=HASH, bases=lock["basis"], parent=LOCK, planner=sha256_file(planner),
         dev=get("rx-dev")["receipt_sha256"], spec=p, report=report,
         source=pins("../gate.py", "../blind/monitor.py", "../blind/experiment.py"))
    print(report["verdict"], report["mean_pilot_effect"]*32, report["mechanistic_variation_floor"]*32)
    ready()


if __name__ == "__main__":
    freeze(Path(sys.argv[1]))
