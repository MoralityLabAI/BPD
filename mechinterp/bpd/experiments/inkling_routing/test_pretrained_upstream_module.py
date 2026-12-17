"""Optional integration test against the *actual* pinned HF message operator.

Uses a 16D initialized reader and a small initialized text model.
Runs on CPU without checkpoint shards or hosted inference.
Run only in the CI job that installs the pinned Transformers source.
"""
from __future__ import annotations

import unittest
import importlib.util
import numpy as np
import torch

from causal_atlas_native import checked_clean, orthobasis, task_runner
from pretrained_message_hook import InklingMessageHook, PatchSpec, UPSTREAM_TRANSFORMERS_COMMIT
from run_pretrained_dev import verify_transformers_source


def capture_atlas_fixture_trace():
    from transformers import Inkling2LoopForCausalLM, Inkling2LoopTextConfig, __version__

    source_blob = verify_transformers_source()
    torch.set_num_threads(1)
    seed = 86040801
    torch.manual_seed(seed)
    config = Inkling2LoopTextConfig(
        vocab_size=64, unpadded_vocab_size=64, hidden_size=16,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8,
        swa_num_attention_heads=2, swa_num_key_value_heads=1, swa_head_dim=8,
        sliding_window_size=8, d_rel=4, rel_extent=8, moe_intermediate_size=16,
        n_routed_experts=4, num_experts_per_tok=2, loop_gate_rank=4, eos_token_id=0,
    )
    model = Inkling2LoopForCausalLM(config).eval()
    with torch.no_grad():
        model.model.message_input.query.normal_(std=.2)
    inputs = {"input_ids": torch.tensor([[5, 6, 7, 8]]), "attention_mask": torch.ones(1, 4, dtype=torch.long)}
    run = task_runner(model, model.model, inputs)
    observations = []

    def record(direction, sites, amount, matched, hooked):
        logits, hook = run(direction, sites, amount, matched, hooked)
        observations.append({"sites": list(sites), "relative_chord": amount, "hooked": hooked,
                             "final_logits": logits.tolist(), "hook": hook})
        return logits, hook

    clean, identity = checked_clean(record)
    basis = orthobasis(model.model.message_input.query[11].detach().numpy())
    changed, _ = record(basis[:, 0], (1, 2), .08, True, True)
    return {"schema": "bpd/ink-atlas01-initialized-fixture-trace/v1",
            "evidence_class": "engineering_fixture_replay", "training_eligible": False,
            "fixture": "random_initialized_native_24_layer_text_model",
            "checkpoint_manifest_sha256": None, "pretrained_forwards": 0, "seed": seed,
            "transformers_commit": UPSTREAM_TRANSFORMERS_COMMIT, "source_blob": source_blob,
            "software": {"transformers": __version__, "torch": str(torch.__version__), "numpy": np.__version__},
            "input_ids": inputs["input_ids"].tolist(), "attention_mask": inputs["attention_mask"].tolist(),
            "use_cache": False, "basis": "last reader Q/K/V/MoE span", "direction": basis[:, 0].tolist(),
            "arms": dict(zip(("clean", "zero_hook", "joint_edge"), observations, strict=True)),
            "zero_max_abs": identity["fullhead_zero_parity_max_abs"],
            "max_abs_logit_delta": float(np.max(np.abs(clean - changed)))}


class RealHfMessageOperatorTests(unittest.TestCase):
    def test_atlas_full_head_continuation_in_real_text_model(self):
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("requires the pinned Transformers source")
        trace = capture_atlas_fixture_trace()
        hook = trace["arms"]["joint_edge"]["hook"]
        self.assertEqual(len(trace["arms"]["clean"]["final_logits"]), 64)
        self.assertEqual(trace["zero_max_abs"], 0.)
        self.assertEqual(hook["calls"], 24)
        self.assertEqual(hook["physical_edits"], 2)
        self.assertGreater(trace["max_abs_logit_delta"], 0.)

    def test_pinned_hf_source_and_real_module_read_edge(self):
        if importlib.util.find_spec("transformers") is None:
            self.skipTest("actual upstream module is verified in the pinned Transformers CI job")
        # Deliberately import here so basic CPU fixture tests need no HF.
        from transformers.models.inkling2_loop.configuration_inkling2_loop import (
            Inkling2LoopTextConfig,
        )
        from transformers.models.inkling2_loop.modeling_inkling2_loop import (
            Inkling2LoopMessageAttentionResidual,
        )
        self.assertEqual(len(verify_transformers_source()), 40)
        torch.set_num_threads(2)
        torch.manual_seed(341)
        config = Inkling2LoopTextConfig(
            hidden_size=16, num_hidden_layers=24,
            loop_layer_index_start=6, loop_layer_index_end=18,
            loop_num_passes=3, n_layers_per_attn_res_block=6,
        )
        module = Inkling2LoopMessageAttentionResidual(config).eval()
        with torch.no_grad():
            module.query.normal_(mean=0, std=.2)
        block2 = torch.randn(1, 4, 1, 16)
        block3 = torch.randn(1, 4, 16)
        spec = PatchSpec(
            arm="candidate", coordinate=7, probe_layer=11,
            num_loop_layers=12, total_passes=3,
        )
        with torch.inference_mode(), InklingMessageHook(module, spec) as hooked:
            for _pass in (1, 2):
                previous_block3 = block3
                contributions = []
                for layer in range(12):
                    msg = module(block2, previous_block3, layer)
                    self.assertEqual(tuple(msg.shape), (1, 4, 4, 16))
                    contributions.append(msg[:, :, 3])
                block3 = block3 + .001 * torch.stack(contributions).sum(0)
        receipt = hooked.finish()
        self.assertEqual(receipt["call_count"], 24)
        self.assertEqual(receipt["physical_read_count"], 12)
        self.assertEqual(len(receipt["readers"]), 2)
        self.assertLess(receipt["max_message_parity_abs"], 1e-4)
        self.assertTrue(all(
            abs(x["delivered_l2_fraction"] - .08) < .001
            for x in receipt["delivered"]
        ))


if __name__ == "__main__":
    unittest.main()
