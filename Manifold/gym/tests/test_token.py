"""Scientific and custody checks for the token track."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from algebra_gym.groups import make_group
from algebra_gym.splits import make_split
from algebra_gym.token_model import (
    TokenModel, auxiliary_loss, bank_diagnostics, compose_coordinates, linear_cka,
)
from algebra_gym.token_train import (
    evaluate_token, load_token, train_token, validate_training_batch,
)


class TokenTrackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_supplied_laws_match_all_exact_pairs(self):
        for family, size in (("cyclic", 23), ("xor", 4), ("dihedral", 11)):
            group = make_group(family, size)
            pairs = np.indices((group.order, group.order)).reshape(2, -1).T
            coords = torch.tensor(group.coords, dtype=torch.float64)
            got = compose_coordinates(family, coords[pairs[:, 0]], coords[pairs[:, 1]])
            expected = coords[group.table[pairs[:, 0], pairs[:, 1]]]
            torch.testing.assert_close(got, expected, rtol=0, atol=2e-14)

    def test_canonical_bank_hom_equals_regression(self):
        for family, size in (("cyclic", 23), ("xor", 4), ("dihedral", 11)):
            group = make_group(family, size)
            coords = torch.tensor(group.coords, dtype=torch.float64)
            model = TokenModel(group.order, group.dim).double()
            with torch.no_grad():
                model.geometry.weight.copy_(coords)
            ab = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]])
            y = torch.tensor(group.table[ab[:, 0], ab[:, 1]].copy())
            hidden = torch.randn(len(ab), model.width, dtype=torch.float64)
            hom, parts = auxiliary_loss(model, family, ab, y, hidden, coords, "hom")
            reg, _ = auxiliary_loss(model, family, ab, y, hidden, coords, "coord_regression")
            torch.testing.assert_close(hom, reg, rtol=0, atol=1e-12)
            self.assertLess(parts["bank_law"].item(), 1e-25)

    def test_constant_homomorphism_is_rejected_by_anchor_and_diagnostics(self):
        group = make_group("cyclic", 23)
        coords = torch.tensor(group.coords, dtype=torch.float32)
        model = TokenModel(group.order, group.dim)
        with torch.no_grad():
            model.geometry.weight.copy_(coords[0].expand_as(model.geometry.weight))
            model.coordinate_head.weight.zero_()
            model.coordinate_head.bias.copy_(coords[0])
        ab = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]])
        y = torch.tensor(group.table[ab[:, 0], ab[:, 1]].copy())
        total, parts = auxiliary_loss(model, group.family, ab, y, torch.randn(4, 32), coords, "hom")
        self.assertEqual(parts["bank_law"].item(), 0)
        self.assertEqual(parts["prediction"].item(), 0)
        self.assertGreater(total.item(), 0.1)
        diag = bank_diagnostics(model, coords)
        self.assertEqual(diag["rank"], 0)
        self.assertEqual(diag["distinct_decoded_symbols"], 1)

    def test_wrong_law_changes_identity(self):
        for family, size in (("cyclic", 23), ("xor", 4), ("dihedral", 11)):
            group = make_group(family, size)
            coords = torch.tensor(group.coords, dtype=torch.float64)
            got = compose_coordinates(family, coords[1], compose_coordinates(family, coords[0], coords[0]))
            torch.testing.assert_close(got, coords[1])
            self.assertGreater(torch.linalg.vector_norm(got - coords[0]).item(), 0)

    def test_forbidden_training_pair_fails_closed(self):
        group = make_group("cyclic", 23)
        manifest = make_split(group)
        validate_training_batch(manifest["train"], manifest["train"], group.order)
        with self.assertRaisesRegex(ValueError, "forbidden"):
            validate_training_batch([manifest["confirm"][0]], manifest["train"], group.order)

    def test_fit_receipts_pairing_and_reload(self):
        group = make_group("cyclic", 23)
        manifest = make_split(group)
        with tempfile.TemporaryDirectory() as temporary:
            ce = train_token(group, manifest, "ce", 19, {"steps": 3, "eval_every": 3}, Path(temporary) / "ce")
            hom = train_token(group, manifest, "hom", 19, {"steps": 3, "eval_every": 3}, Path(temporary) / "hom")
            self.assertEqual(ce["initial_state_sha256"], hom["initial_state_sha256"])
            self.assertEqual(ce["batch_ids_sha256"], hom["batch_ids_sha256"])
            self.assertEqual(hom["evaluated_partitions"], ["train", "dev"])
            self.assertEqual(hom["checkpoint_selection"], "fixed_final_update")
            self.assertTrue(set(hom["auxiliary_unique_pair_ids"]) <= set(manifest["train"]))
            self.assertTrue(set(hom["train_unique_pair_ids"]).isdisjoint(manifest["confirm"]))
            model, state = load_token(hom["checkpoint"])
            loaded = evaluate_token(model, group, manifest["dev"], state["config"]["depth"])
            self.assertEqual(loaded, hom["dev"])

    def test_zero_cka_is_finite_and_shared_depth_keeps_parameters(self):
        self.assertEqual(linear_cka(torch.ones(8, 4), torch.ones(8, 2)).item(), 0.0)
        model = TokenModel(23, 2)
        count = sum(p.numel() for p in model.parameters())
        for depth in (1, 2, 4, 8):
            logits, states = model(torch.tensor([[1, 2], [3, 4]]), depth)
            self.assertEqual(tuple(logits.shape), (2, 23))
            self.assertEqual(len(states), depth)
            self.assertEqual(sum(p.numel() for p in model.parameters()), count)


if __name__ == "__main__":
    unittest.main()
