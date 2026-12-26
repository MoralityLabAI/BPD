#!/usr/bin/env python3
"""Verify exact 0.0 identity splice parity on Inkling-2-Mini Prelude, 3-Pass Core, and Coda (NDIF)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mechinterp.bpd.experiments.bae04_inky.ndif_auth import configure_ndif
from mechinterp.bpd.experiments.bae04_inky.stagecraft_roots import (
    flatten_plays,
    generate_bae04_stagecraft_splits,
)


def main() -> None:
    configure_ndif()
    from nnsight import TransformersModel

    model = TransformersModel("thinkingmachines/inkling-2-mini", task="image-text-to-text")
    llm = model.model.language_model
    prompts = [p["prompt"] for p in flatten_plays(generate_bae04_stagecraft_splits()["splits"]["train"][:1])]

    with model.session(remote=True):
        with model.trace(prompts) as tracer:
            pre5_t = llm.layers[5].output[:, -1].detach().float()
            for _ in tracer.iter[0]:
                in6_h, in6_b = llm.layers[6].inputs[0][:2]
                in6_pre_diff = (in6_h[:, -1].float() - pre5_t).abs().max().detach().cpu().save()
            coda23 = llm.layers[23].output[:, -1].detach().float().cpu().save()
            norm_in = llm.norm.input[:, -1].detach().float().cpu().save()
            logits_clean = model.output.logits[:, -1].detach().float().cpu().save()

        # Identity splices (last token out-of-place clone)
        with model.trace(prompts):
            o5 = llm.layers[5].output
            llm.layers[5].output = torch.cat([o5[:, :-1, :], o5[:, -1:, :].clone()], dim=1)
            l_pre = model.output.logits[:, -1].detach().float().cpu().save()

        with model.trace(prompts) as tracer:
            for _ in tracer.iter[:3]:
                o11 = llm.layers[11].output
                llm.layers[11].output = torch.cat([o11[:, :-1, :], o11[:, -1:, :].clone()], dim=1)
                o17 = llm.layers[17].output
                llm.layers[17].output = torch.cat([o17[:, :-1, :], o17[:, -1:, :].clone()], dim=1)
            l_core = model.output.logits[:, -1].detach().float().cpu().save()

        with model.trace(prompts):
            o23 = llm.layers[23].output
            llm.layers[23].output = torch.cat([o23[:, :-1, :], o23[:, -1:, :].clone()], dim=1)
            l_coda23 = model.output.logits[:, -1].detach().float().cpu().save()

        with model.trace(prompts):
            ni = llm.norm.input
            llm.norm.input = torch.cat([ni[:, :-1, :], ni[:, -1:, :].clone()], dim=1)
            l_normin = model.output.logits[:, -1].detach().float().cpu().save()

        # Also test non-trivial perturbation at each site to confirm hook actually affects logits!
        with model.trace(prompts):
            o5 = llm.layers[5].output
            llm.layers[5].output = torch.cat([o5[:, :-1, :], torch.zeros_like(o5[:, -1:, :])], dim=1)
            l_pre_zero = model.output.logits[:, -1].detach().float().cpu().save()

        with model.trace(prompts) as tracer:
            for _ in tracer.iter[:3]:
                o11 = llm.layers[11].output
                llm.layers[11].output = torch.cat([o11[:, :-1, :], torch.zeros_like(o11[:, -1:, :])], dim=1)
            l_b1_zero = model.output.logits[:, -1].detach().float().cpu().save()

        with model.trace(prompts):
            ni = llm.norm.input
            llm.norm.input = torch.cat([ni[:, :-1, :], torch.zeros_like(ni[:, -1:, :])], dim=1)
            l_normin_zero = model.output.logits[:, -1].detach().float().cpu().save()

    res = {
        "in6_vs_pre5_max_diff": round(float(in6_pre_diff.item()), 6),
        "norm_in_vs_coda23_max_diff": round(float((norm_in - coda23).abs().max().item()), 6),
        "identity_splice_max_logit_diff": {
            "prelude_layer5": round(float((logits_clean - l_pre).abs().max().item()), 6),
            "core_3pass_layers_11_17": round(float((logits_clean - l_core).abs().max().item()), 6),
            "coda_layer23": round(float((logits_clean - l_coda23).abs().max().item()), 6),
            "coda_norm_input_mixed": round(float((logits_clean - l_normin).abs().max().item()), 6),
        },
        "zero_ablation_max_logit_diff_hook_efficacy": {
            "prelude_layer5_zeroed": round(float((logits_clean - l_pre_zero).abs().max().item()), 4),
            "core_3pass_b1_layer11_zeroed": round(float((logits_clean - l_b1_zero).abs().max().item()), 4),
            "coda_norm_input_zeroed": round(float((logits_clean - l_normin_zero).abs().max().item()), 4),
        },
    }
    print(json.dumps(res, indent=2))
    # Merge into ndif_qualification.json
    qp = HERE / "receipts" / "ndif_qualification.json"
    qd = json.loads(qp.read_text(encoding="utf-8"))
    qd["q5_identity_splice_and_hook_efficacy"] = res
    qp.write_text(json.dumps(qd, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
