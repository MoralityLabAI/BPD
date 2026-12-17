"""Explicit importance inputs to upstream native BPD schedule extraction."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from mechinterp.bpd.analysis import extract_schedule
from mechinterp.bpd.ci import CIOutputs


def fixture():
    g = torch.tensor([[[[1., 1., 0.]], [[1., 0., 0.]],
                       [[1., 0., 1.]], [[1., 0., 1.]]]], device="cpu")
    data = {"core.shared": g}
    ci = CIOutputs(lower_leaky=data, upper_leaky=data,
                   pre_sigmoid={"core.shared": torch.zeros_like(g)})
    report = extract_schedule(ci, position_pool="mean", threshold=.5)
    torch.testing.assert_close(report.duty_cycle, torch.tensor([1., .25, .5]))
    torch.testing.assert_close(report.center_of_mass_pass, torch.tensor([1.5, 0., 2.5]))
    torch.testing.assert_close(report.switch_rate, torch.tensor([0., 1/3, 1/3]))
    assert report.is_stationary.tolist() == [True, False, False]
    return {"schema": "bpd.goose.schedule_fixture.v1", "passes": 4,
            "fixture_note": "Hand-assigned importance; native extract_schedule checks only.",
            "position_pool": "mean", "threshold": .5, "torch_version": str(torch.__version__),
            "keys": [{"module": k.module, "component": k.component} for k in report.keys],
            "mean_schedule": report.mean_schedule.tolist(),
            "duty_cycle": report.duty_cycle.tolist(),
            "center_of_mass_pass": report.center_of_mass_pass.tolist(),
            "temporal_entropy": report.temporal_entropy.tolist(),
            "switch_rate": report.switch_rate.tolist(),
            "is_stationary": report.is_stationary.tolist(),
            "training_updates": 0, "task_outcomes_scored": 0}


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x", encoding="utf-8") as fp:
        json.dump(fixture(), fp, allow_nan=False, sort_keys=True)
