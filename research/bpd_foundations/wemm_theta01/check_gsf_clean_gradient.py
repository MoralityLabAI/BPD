"""Check native clean-head feedback derivatives at the fixed first training root."""

import argparse
import json
from pathlib import Path

import torch

from research.bpd_foundations.theta01.probe import configure
from research.bpd_foundations.wemm_theta01 import run_gsf_clean_feedback as clean
from research.bpd_foundations.wemm_theta01 import run_gsf_components as components
from research.bpd_foundations.wemm_theta01 import run_gsf_feedback as gsf
from research.bpd_foundations.wemm_theta01 import run_gsf_lesion as lesion
from research.bpd_foundations.wemm_theta01.prepare_gsf_clean_feedback import SEEDS
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json


EPSILONS = (0.001, 0.0005, 0.0002, 0.0001)


def directional_check(model, damaged, weight, periods, directions):
    teachers = clean.teachers(damaged.clean.logits[:, -1, -1], periods)
    result = {}
    for name in ("clean", "rotate_a"):
        feedback = clean.teacher_feedback(model, damaged, teachers[name])
        gradient, _ = feedback(weight)
        slopes = [float((direction * gradient).sum()) for direction in directions]
        estimates = []
        for step in EPSILONS:
            row = []
            for direction in directions:
                _, plus = feedback(weight + step * direction)
                _, minus = feedback(weight - step * direction)
                row.append((plus - minus) / (2 * step))
            estimates.append(row)
        errors = [max(abs(a - b) for a, b in zip(row, slopes, strict=True)) for row in estimates]
        result[name] = {"grad": slopes, "central": estimates, "max_abs_errors": errors}
    return {"epsilons": EPSILONS, "checks": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "trained", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    configure()
    torch.set_num_interop_threads(1)
    gym, archive = gsf.target_model(args.source, args.checkpoint)
    seed = str(SEEDS[0])
    training = json.loads((args.trained / "training.json").read_text(encoding="utf-8"))
    roster = json.loads((args.trained / "rosters.json").read_text(encoding="utf-8"))["roots"][seed]
    support = json.loads((args.trained / "lesions.json").read_text(encoding="utf-8"))[seed]["components"]
    target = lesion.load_model(seed, args.trained, archive, gym, training)
    tokens, _ = gsf.inputs(roster["fit"])
    periods = torch.tensor([row["period"] for row in roster["fit"]])
    module = components.bpd_source()
    wrapper = module.TiedComponentLinear(target.block.o, c=32, max_passes=4).eval().requires_grad_(False)
    basis, scales = components.factor_basis(wrapper)
    original = wrapper.W_target.detach().clone()
    lesioned = original - 2 * (basis[:, support] @ scales[support]).reshape_as(original)
    step = torch.randn(original.shape, generator=torch.Generator().manual_seed(78120))
    initial = lesioned + step * (gsf.WEIGHT_DOSE * float(original.double().norm()) / step.norm())
    trace, _ = gsf.native_trace(target, tokens)
    damaged, _ = lesion.apply_lesion(target, trace, module, wrapper, lesioned, support)
    masks, _ = clean.select_paired_mask(target, damaged, initial, basis)
    selected = masks["paired"][:2].tolist()
    directions = [basis[:, index].reshape_as(initial) for index in selected]
    fp32 = directional_check(target, damaged, initial, periods, directions)

    trace64 = gsf.Trace(tuple(x.double() for x in trace.before), tuple(x.double() for x in trace.after),
                        tuple(tuple(value.double() for value in kv) for kv in trace.kv), trace.logits.double(),
                        trace.dose.double())
    damaged64 = lesion.DamagedTrace(trace64, damaged.raw_site.double(), damaged.site.double(), damaged.dose.double(),
                                    damaged.logits.double())
    fp64 = directional_check(target.double(), damaged64, initial.double(), periods, [d.double() for d in directions])
    gradient_gap = max(abs(a - b) for name in fp32["checks"]
                       for a, b in zip(fp32["checks"][name]["grad"], fp64["checks"][name]["grad"], strict=True))
    write_json(args.output, {"seed": seed, "fit_cases": len(tokens), "ranked_components": selected,
                            "initial_fp32_coarse_recipe_target": 0.002, "fp32": fp32, "fp64": fp64,
                            "max_abs_fp32_fp64_gradient_difference": gradient_gap})


if __name__ == "__main__":
    main()
