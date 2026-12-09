"""Causal and cache-interface tests for the MLT-01 external-source adapter.

Run: python -m unittest research.molt.mlt01.test_architecture -v
Requires MOLT_SOURCE at the pinned source revision and torch/coqpit installed.
"""

import json
import unittest

import torch

if __package__:
    from .adapter import (ARMS, cache_components, clone_state, continue_fixed,
                          graft_state, make_model, prefill_fixed, state_digest)
else:
    from adapter import (ARMS, cache_components, clone_state, continue_fixed,
                         graft_state, make_model, prefill_fixed, state_digest)


class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.ids = torch.tensor([[0, 2, 3, 4, 5, 6, 7], [1, 3, 2, 5, 4, 7, 6]])

    def assert_tensor_close(self, actual, expected, atol=2e-6, rtol=2e-5):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)

    def test_full_prefix_matches_cached_chunks_all_arms_loop_counts(self):
        for arm in ARMS:
            for loops in (1, 2, 4, 8):
                with self.subTest(arm=arm, loops=loops):
                    model = make_model(arm, 11).eval()
                    expected = model.forward_fixed_loop(self.ids, num_loops=loops).logits
                    first, state = prefill_fixed(model, self.ids[:, :2], loops)
                    middle, state = continue_fixed(model, self.ids[:, 2:5], state)
                    last, state = continue_fixed(model, self.ids[:, 5:], state)
                    self.assert_tensor_close(torch.cat((first, middle, last), 1), expected)
                    self.assertEqual(state["position"], self.ids.shape[1])

    def test_suffix_changes_preserve_prefix_logits(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = make_model(arm, 12).eval()
                changed = self.ids.clone()
                changed[:, 3:] = (changed[:, 3:] + 3) % 8
                first = model.forward_fixed_loop(self.ids).logits
                second = model.forward_fixed_loop(changed).logits
                self.assert_tensor_close(first[:, :3], second[:, :3], atol=0, rtol=0)

    def test_prefix_full_graft_reproduces_fresh_donor(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = make_model(arm, 13).eval()
                recipient_ids = self.ids[:, :4]
                donor_ids = (recipient_ids + 1) % 8
                continuation = self.ids[:, 4:]
                _, recipient = prefill_fixed(model, recipient_ids)
                _, donor = prefill_fixed(model, donor_ids)
                graft, receipt = graft_state(recipient, donor)
                self.assertEqual(state_digest(graft), state_digest(donor))
                actual, _ = continue_fixed(model, continuation, graft)
                expected = model.forward_fixed_loop(torch.cat((donor_ids, continuation), 1)).logits[:, 4:]
                self.assert_tensor_close(actual, expected)
                self.assertEqual(receipt["max_component_displacement_error"], 0.0)
                self.assertEqual(receipt["max_component_radius_error"], 0.0)

    def test_identity_graft_and_continuations_leave_saved_cache_intact(self):
        for arm in ARMS:
            with self.subTest(arm=arm):
                model = make_model(arm, 14).eval()
                _, recipient = prefill_fixed(model, self.ids[:, :4])
                initial_hash = state_digest(recipient)
                identity, receipt = graft_state(recipient, recipient)
                expected, _ = continue_fixed(model, self.ids[:, 4:], clone_state(recipient))
                actual, _ = continue_fixed(model, self.ids[:, 4:], identity)
                self.assert_tensor_close(actual, expected, atol=0, rtol=0)
                self.assertEqual(state_digest(recipient), initial_hash)
                self.assertEqual(receipt["recipient_sha256"], receipt["graft_sha256"])
                self.assertTrue(all(row["graft_displacement"] == 0 for row in receipt["per_case"]))

    def test_loop_kv_excludes_self_and_future_previous_loop_memory(self):
        for arm in ("molt_kv", "umolt"):
            with self.subTest(arm=arm):
                model = make_model(arm, 15).eval()
                embeddings = model.embed_tokens(self.ids)
                positions = torch.arange(self.ids.shape[1])
                generator = torch.Generator().manual_seed(77)
                previous = torch.randn(2, self.ids.shape[1], 32, generator=generator)
                altered = previous.clone()
                altered[:, 2:] += 10 * torch.randn(altered[:, 2:].shape, generator=generator)
                def run(memory):
                    if arm == "umolt":
                        return model.encoder(embeddings, positions, prev_loop_output=memory)[1]
                    return model._stack(embeddings, positions, prev_loop_output=memory)[0]
                baseline, changed = run(previous), run(altered)
                self.assert_tensor_close(baseline[:, :3], changed[:, :3], atol=0, rtol=0)
                earlier = previous.clone()
                earlier[:, 0] += 10 * torch.randn(earlier[:, 0].shape, generator=generator)
                self.assertGreater((run(earlier)[:, 2] - baseline[:, 2]).abs().max().item(), 1e-6)

    def test_embedding_restart_makes_single_token_loop_count_invariant(self):
        for arm in ("molt_kv", "umolt"):
            model = make_model(arm, 16).eval()
            baseline = model.forward_fixed_loop(self.ids[:, :1], num_loops=1).logits
            for loops in (2, 4, 8):
                with self.subTest(arm=arm, loops=loops):
                    actual = model.forward_fixed_loop(self.ids[:, :1], num_loops=loops).logits
                    self.assert_tensor_close(actual, baseline, atol=0, rtol=0)

    def test_hybrid_prefill_publishes_final_loop_memory(self):
        for arm in ("molt_kv", "umolt"):
            with self.subTest(arm=arm):
                model = make_model(arm, 17).eval()
                norm = model.encoder.loop_output_norm if arm == "umolt" else model.loop_output_norm
                saved = []
                hook = norm.register_forward_hook(lambda _module, _args, output: saved.append(output.detach().clone()))
                expected = model.forward_fixed_loop(self.ids, num_loops=2).logits[:, -1:]
                hook.remove()
                actual, state = model.prefill_mol_hybrid(self.ids, num_loops=2)
                self.assert_tensor_close(actual, expected)
                self.assertNotIn("num_loops", state)
                blocks = model.encoder.layers if arm == "umolt" else model.layers
                caches = state["encoder_kv"] if arm == "umolt" else state["sequence_kv"]
                positions = torch.arange(self.ids.shape[1])
                for layer, block in enumerate(blocks):
                    expected_kv = block.attn.project_memory_kv(saved[-1], positions)
                    for actual_tensor, expected_tensor in zip(caches[layer], expected_kv):
                        self.assert_tensor_close(actual_tensor, expected_tensor)
                if arm == "umolt":
                    for block, cache in zip(model.decoder.layers, state["decoder_kv"]):
                        for actual_tensor, expected_tensor in zip(cache, block.attn.project_decoder_kv(saved[-1], positions)):
                            self.assert_tensor_close(actual_tensor, expected_tensor)

    def test_partial_graft_preserves_untouched_entries(self):
        model = make_model("umolt", 18, layers=4).eval()
        _, recipient = prefill_fixed(model, self.ids[:, :4])
        _, donor = prefill_fixed(model, (self.ids[:, :4] + 1) % 8)
        graft, receipt = graft_state(recipient, donor, positions="last", channels="v",
                                      selector="encoder", layers=[1], loop_indices=[1])
        self.assertEqual(receipt["selected_components"], ["encoder.loop1.layer1.v"])
        target = dict(cache_components(donor))
        original = dict(cache_components(recipient))
        for name, tensor in cache_components(graft):
            if name == "encoder.loop1.layer1.v":
                self.assert_tensor_close(tensor[:, :-1], original[name][:, :-1], atol=0, rtol=0)
                self.assert_tensor_close(tensor[:, -1:], target[name][:, -1:], atol=0, rtol=0)
            else:
                self.assert_tensor_close(tensor, original[name], atol=0, rtol=0)

    def test_random_shams_match_per_case_radius_and_dose(self):
        for arm in ARMS:
            for positions in ("all", "last"):
                for channels in ("k", "v", "kv"):
                    with self.subTest(arm=arm, positions=positions, channels=channels):
                        model = make_model(arm, 19).eval()
                        _, recipient = prefill_fixed(model, self.ids[:, :4])
                        _, donor = prefill_fixed(model, (self.ids[:, :4] + 1) % 8)
                        before = state_digest(recipient)
                        graft, receipt = graft_state(recipient, donor, positions=positions,
                                                      channels=channels, sham_seed=20261209)
                        self.assertLess(receipt["max_component_relative_radius_error"], 2e-7)
                        self.assertLess(receipt["max_component_relative_displacement_error"], 2e-7)
                        self.assertEqual(state_digest(recipient), before)
                        self.assertNotEqual(state_digest(graft), state_digest(donor))
                        for row in receipt["per_case"]:
                            self.assertAlmostEqual(row["donor_radius"], row["graft_radius"], places=5)
                            self.assertAlmostEqual(row["donor_displacement"], row["graft_displacement"], places=5)
                        json.dumps(receipt, allow_nan=False)

    def test_sham_handles_zero_identity_and_radial_vectors(self):
        shape = (3, 1, 1, 4)
        x = torch.tensor([[0., 0., 0., 0.], [1., 2., 3., 4.], [1., 2., 3., 4.]]).reshape(shape)
        y = torch.tensor([[1., 0., 1., 0.], [1., 2., 3., 4.], [-2., -4., -6., -8.]]).reshape(shape)
        recipient = {"position": 1, "num_loops": 1, "sequence_kv": [[(x, x.clone())]]}
        donor = {"position": 1, "num_loops": 1, "sequence_kv": [[(y, y.clone())]]}
        _, receipt = graft_state(recipient, donor, sham_seed=9)
        self.assertEqual(receipt["degeneracies"]["zero_base"], 2)
        self.assertEqual(receipt["degeneracies"]["identical_endpoint"], 2)
        self.assertEqual(receipt["degeneracies"]["radial_endpoint"], 2)
        self.assertLess(receipt["max_component_relative_displacement_error"], 2e-7)

    def test_rejects_different_positions_and_empty_selections(self):
        model = make_model("residual", 20).eval()
        _, recipient = prefill_fixed(model, self.ids[:, :4])
        _, donor = prefill_fixed(model, self.ids[:, :5])
        with self.assertRaisesRegex(ValueError, "position"):
            graft_state(recipient, donor)
        with self.assertRaisesRegex(ValueError, "no cache entries"):
            graft_state(recipient, recipient, selector="decoder")

    def test_empty_attention_source_and_backward_remain_finite(self):
        for arm in ("molt_kv", "umolt"):
            with self.subTest(arm=arm):
                model = make_model(arm, 21, mola_layers=[])
                output = model.forward_fixed_loop(self.ids[:, :1], targets=self.ids[:, 1:2])
                self.assertTrue(torch.isfinite(output.logits).all().item())
                output.loss.backward()
                self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all().item()
                                    for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
