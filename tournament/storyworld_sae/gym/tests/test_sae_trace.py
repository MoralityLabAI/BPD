"""Synthetic contract checks. These fixtures provide no model evidence."""
import json
import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np

from gym.sae import TopKSAE, fit_sae
from gym.trace import (load_capture, sae_donor_delta, sae_ablation_delta,
                       matched_deltas, apply_and_measure, bpd_component_write_delta,
                       projection_donor_delta, select_sae_features, reconstruction_head_fidelity)
from gym.analyze import fit, evaluate, load_targets


class SAEContracts(unittest.TestCase):
    def test_trainable_sparse_reconstruction(self):
        rng = np.random.default_rng(33)
        x = rng.normal(size=(96, 3)) @ rng.normal(size=(3, 8))
        model, log = fit_sae(x, n_features=16, k=4, steps=100, seed=7)
        self.assertLess(log["final"]["normalized_mse"], log["initial"]["normalized_mse"] * .65)
        self.assertLessEqual(log["final"]["mean_l0"], 4)
        self.assertTrue(np.isfinite(model.reconstruct(x)).all())

    def test_residual_preserved_and_identity_exact(self):
        model = TopKSAE(np.zeros(3), 2., np.array([[1., 0.], [0., 1.], [0., 0.]]),
                        np.zeros(2), np.array([[1., 0., 0.], [0., 1., 0.]]), 2)
        h = np.array([2., 4., 7.])
        z = model.encode(h)
        np.testing.assert_array_equal(model.edit(h, z), h)
        changed = z + np.array([.5, -1.])
        np.testing.assert_allclose(model.edit(h, changed) - model.decode(changed),
                                   h - model.decode(z))
        donor = np.array([6., 8., 19.])
        np.testing.assert_allclose(sae_donor_delta(model, h, donor, [0]), [4., 0., 0.])
        np.testing.assert_allclose(sae_ablation_delta(model, h, [1]), [0., -4., 0.])
        with self.assertRaises(ValueError):
            sae_ablation_delta(model, h, [-1])

    def test_matched_common_dose_and_support_failure(self):
        deltas, audit = matched_deltas({"a": np.array([3., 4.]), "b": np.array([0., 2.])}, 3.)
        self.assertTrue(audit["eligible"])
        self.assertEqual(audit["common_l2"], 2.)
        for delta in deltas.values():
            self.assertAlmostEqual(np.linalg.norm(delta), 2.)
        _, failed = matched_deltas({"a": np.ones(2), "empty": np.zeros(2)}, 1.)
        self.assertFalse(failed["eligible"])
        self.assertEqual(failed["common_l2"], 0.)

    def test_actual_float32_dose(self):
        h = np.array([1e8, 1e8], dtype=np.float32)
        _, audit = apply_and_measure(h, np.array([.01, 0.]))
        self.assertEqual(audit["delivered_l2"], 0.)
        self.assertFalse(audit["dose_eligible"])

    def test_component_write_equals_weight_edit(self):
        rng = np.random.default_rng(41)
        x, left, right = rng.normal(size=4), rng.normal(size=(3, 5)), rng.normal(size=(5, 4))
        ids = [1, 3]
        edited_weight = left @ right - left[:, ids] @ right[ids]
        np.testing.assert_allclose(bpd_component_write_delta(x, left, right, ids),
                                   x @ edited_weight.T - x @ (left @ right).T)
        basis, _ = np.linalg.qr(rng.normal(size=(4, 2)))
        donor = x + np.arange(4)
        delta = projection_donor_delta(x, donor, basis)
        np.testing.assert_allclose(delta @ basis, (donor-x) @ basis)

    def test_feature_selection_rejects_evaluation(self):
        x = np.arange(20, dtype=float).reshape(5, 4)
        sae, _ = fit_sae(x, n_features=6, k=2, steps=3)
        rows = [{"root_id": str(i), "split": "evaluation"} for i in range(5)]
        with self.assertRaises(ValueError):
            select_sae_features(sae, x, np.arange(5), rows)

    def test_reconstruction_head_fidelity_is_separate_control(self):
        model = TopKSAE(np.zeros(3), 1., np.eye(3), np.zeros(3), np.eye(3), 3)
        h = np.array([[1., 2., 3.], [2., 1., 4.]])
        result = reconstruction_head_fidelity(model, h, lambda x: x)
        self.assertAlmostEqual(result["mean_kl_clean_to_reconstruction"], 0.)
        self.assertEqual(result["argmax_agreement"], 1.)


class AnalysisContracts(unittest.TestCase):
    def fixture(self, directory, name, splits, root_prefix):
        directory = Path(directory)
        rng = np.random.default_rng(120 + len(splits))
        h = rng.normal(size=(len(splits), 2, 6)).astype(np.float32)
        rows = [{"case_id": f"{name}-{i}", "root_id": f"{root_prefix}-{i}", "split": split,
                 "read_position": 9,
                 "prompt_sha256": hashlib.sha256(f"public-{root_prefix}-{i}".encode()).hexdigest(),
                 "token_ids_sha256": hashlib.sha256(f"tokens-{root_prefix}-{i}".encode()).hexdigest()}
                for i, split in enumerate(splits)]
        meta = {"schema": "swl01/activation-capture/v1", "model_id": "fixture-only",
                "checkpoint_sha256": None, "source_sha256": "a"*64, "tokenizer_sha256": "b"*64,
                "complete": True, "expected_cases": len(rows), "rows": rows,
                "visits": [{"visit": v, "physical_layer": 1, "pass": v, "hook": "residual"} for v in range(2)]}
        cap, manifest, target = [directory/f"{name}{suffix}" for suffix in (".npz", ".json", "-targets.npz")]
        np.savez_compressed(cap, activations=h)
        manifest.write_text(json.dumps(meta))
        np.savez_compressed(target, case_ids=np.array([r["case_id"] for r in rows]),
                            target_names=np.array(["belief_a", "utility"]),
                            targets=h[:, 0, :2] + .2*h[:, 1, :2])
        return cap, manifest, target, meta

    def test_capture_rejects_split_overlap_and_partial(self):
        with tempfile.TemporaryDirectory() as d:
            cap, manifest, _, meta = self.fixture(d, "bank", ["train", "calibration"], "r")
            meta["rows"][1]["root_id"] = meta["rows"][0]["root_id"]
            manifest.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "root crosses"):
                load_capture(cap, manifest)
            meta["complete"] = False
            manifest.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                load_capture(cap, manifest)

    def test_frozen_end_to_end_and_evaluation_root_gate(self):
        with tempfile.TemporaryDirectory() as d:
            cap, manifest, target, _ = self.fixture(d, "fit", ["train"]*12+["calibration"]*4, "seen")
            frozen_dir = Path(d)/"frozen"
            frozen = fit(cap, manifest, target, frozen_dir, n_features=8, k=3, steps=15, rank=3)
            self.assertIsNone(frozen["scientific_winner"])
            ecap, emanifest, etarget, emeta = self.fixture(d, "eval", ["evaluation"]*6, "fresh")
            result = evaluate(ecap, emanifest, etarget, frozen_dir, Path(d)/"result")
            self.assertEqual(result["n_roots"], 6)
            self.assertEqual(set(result["visits"][0]["methods"]), {"raw", "sae", "pca", "random"})
            self.assertIsNone(result["scientific_winner"])
            emeta["rows"][0]["root_id"] = "seen-0"
            emanifest.write_text(json.dumps(emeta))
            with self.assertRaisesRegex(ValueError, "exposed generator root"):
                evaluate(ecap, emanifest, etarget, frozen_dir, Path(d)/"leaky")
            emeta["rows"][0]["root_id"] = "fresh-0"
            emeta["rows"][0]["prompt_sha256"] = frozen["exposure_prompt_sha256"][0]
            emanifest.write_text(json.dumps(emeta))
            with self.assertRaisesRegex(ValueError, "exposed observable prompt_sha256"):
                evaluate(ecap, emanifest, etarget, frozen_dir, Path(d)/"repeated-prompt")
            with self.assertRaisesRegex(ValueError, "exactly train and calibration"):
                fit(ecap, emanifest, etarget, Path(d)/"leaky-fit", steps=2)

    def test_target_order_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, target, meta = self.fixture(d, "bank", ["train", "train"], "r")
            with self.assertRaisesRegex(ValueError, "ordering/shape"):
                load_targets(target, meta["rows"][::-1])


if __name__ == "__main__":
    unittest.main()
