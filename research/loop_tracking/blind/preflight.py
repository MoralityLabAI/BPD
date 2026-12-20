"""Receiver instrument check, using new development units only."""
import sys
from pathlib import Path

from gate import pilot, plan
from study import COUNT, HERE, emit, get, pins, sha256_file


def spec():
    rows = get("rx-dev")["rows"]
    p = pilot(rows, [[-1, 1]]*len(rows), "blind-use")
    p["confirm_units_planned"] = COUNT["test"]
    return p


def main(planner):
    assert not list(HERE.glob("*-test.json"))
    p = spec()
    report = plan(p, planner)
    emit("gate", source=pins("preflight.py", "../gate.py"), planner=sha256_file(planner),
         receiver=get("rx-dev")["receipt_sha256"], spec=p, report=report)
    print(report["verdict"], report["mean_pilot_effect"]*32,
          report["mechanistic_variation_floor"]*32, report["reasons"])
    if report["verdict"] != "READY_FOR_CONFIRMATION":
        raise SystemExit(2)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
