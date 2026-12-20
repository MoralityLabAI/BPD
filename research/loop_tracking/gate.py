"""Use EvalMath twice. The first stage checks the instrument before fitting."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from records import HERE, N, emit, read, sha256_file, sources


def contrast(row, pair):
    a, b = (arm["margin"] for arm in row["arms"][0])
    return (a - b) * (int(pair[1] > 0) - int(pair[0] > 0))


def shams(row):
    return [a["margin"] - b["margin"] for a, b in row["arms"][1:]]


def pilot(rows, pairs, tag):
    assert len(rows) == len(pairs) == len({row["root"] for row in rows}) == N
    values = []
    for row, pair in zip(rows, pairs, strict=True):
        null = shams(row)
        assert len(null) == 6
        excess = contrast(row, pair) - max(map(abs, null))
        values.append(dict(unit_id=row["root"], paired_effect=str(excess/32),
                           sham_effects=[str(s/32) for s in null]))
    return dict(schema_version=1, experiment_id="bpd-loop-"+tag,
                independent_unit="synthetic starter world conditional on generator, checkpoints and fit",
                alpha="0.05", scientific_min_effect=str(.25/32), measurement_resolution=str(.25/32),
                target_effect=str(2/32), planned_comparisons=1, confirm_units_planned=N,
                sham_quantile="0.95", sham_confidence="0.95", heldout_sealed=True,
                units_independent=True, pilot_from_development_only=True, pilot=values)


def plan(payload, planner):
    with TemporaryDirectory() as tmp:
        spec = Path(tmp) / "pilot.json"
        spec.write_text(json.dumps(payload))
        run = subprocess.run([sys.executable, str(planner), "--pilot", str(spec), "--report", "--strict"],
                             capture_output=True, text=True)
        assert run.returncode in [0, 2] and run.stdout, run.stderr
        report = json.loads(run.stdout)
        assert (run.returncode == 0) == (report["verdict"] == "READY_FOR_CONFIRMATION")
        return report


def main(tag, planner):
    assert tag in ("instrument", "gate") and not list(HERE.glob("*-test.json"))
    rx = read("receiver-cal")
    tx = read("sender-cal") if tag == "gate" else {}
    payload = pilot(rx["rows"], tx.get("signal", [[-1, 1]]*N), tag)
    report = plan(payload, planner)
    emit(tag, report=report, spec=payload, sender=tx.get("receipt_sha256"),
         receiver=rx["receipt_sha256"], source=sources("gate.py"), planner=sha256_file(planner))
    print(report["verdict"], report["mean_pilot_effect"]*32, report["mechanistic_variation_floor"]*32,
          report["reasons"])
    return 0 if report["verdict"] == "READY_FOR_CONFIRMATION" else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2])))
