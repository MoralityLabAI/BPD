"""Checks for the frozen token campaign and its discrete rollout cache."""
from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from algebra_gym.episodes import make_episode
from algebra_gym.groups import make_group
from algebra_gym.operators import digest_json
from algebra_gym.protocol import freeze_campaign, load_manifest, load_protocol
from algebra_gym.splits import make_split
from algebra_gym.token_campaign import evaluate_campaign, evaluate_discrete_table
from algebra_gym.token_model import TokenModel
from algebra_gym.token_train import DEFAULT_CONFIG, predict_pairs, rollout_token, train_token


class TestDiscreteCache(unittest.TestCase):
    def test_cached_table_replays_direct_shared_block_model(self):
        torch.set_num_threads(1)
        for family, parameter in (("cyclic", 23), ("xor", 4), ("dihedral", 11)):
            group = make_group(family, parameter)
            manifest = make_split(group)
            torch.manual_seed(717)
            model = TokenModel(group.order, group.dim, width=8)
            ids = np.arange(group.order ** 2)
            pairs = np.column_stack((ids // group.order, ids % group.order))
            for depth in (1, 4, 8):
                table = np.asarray(predict_pairs(model, pairs, depth)).reshape(group.order, group.order)
                for initial, sequence in ((0, [1, 2]), (3, [4, 5, 6, 7]), (7, [2] * 8)):
                    with self.subTest(group=group.name, depth=depth, initial=initial):
                        direct = rollout_token(model, sequence, initial, depth)
                        state, trace = initial, [initial]
                        for operand in sequence:
                            state = int(table[state, operand])
                            trace.append(state)
                        self.assertEqual(trace, direct["trace"])
                        episode = make_episode(group, manifest, initial, sequence)
                        replay = evaluate_discrete_table(table, group, [episode])
                        self.assertEqual(replay["count"], 1)
                        self.assertEqual(replay["by_length"][str(len(sequence))]["final_accuracy"],
                                         float(state == episode["target"]))

    def test_cache_rejects_invalid_predictions(self):
        group = make_group("cyclic", 23)
        for table in (np.zeros((23, 22), dtype=int), np.zeros((23, 23), dtype=float),
                      np.full((23, 23), 23, dtype=int), np.full((23, 23), -1, dtype=int)):
            with self.assertRaises(ValueError):
                evaluate_discrete_table(table, group, [])


class TestFrozenCampaignCustody(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "campaign"
        cfg = DEFAULT_CONFIG | {"steps": 2, "eval_every": 2, "width": 8}
        self.protocol = freeze_campaign(self.root, cfg, ["ce"], [771])
        rows = []
        for family, parameter in self.protocol["base_groups"]:
            group = make_group(family, parameter)
            manifest = load_manifest(self.root, family, parameter, self.protocol["primary_split_seed"])
            row = train_token(group, manifest, "ce", 771, cfg,
                              self.root / "tokens" / "fits" / group.name / "ce" / "seed-771")
            row["checkpoint"] = str(Path(row["checkpoint"]).relative_to(self.root))
            rows.append(row)
        self.index = {
            "schema": "md02.token-fit-index.v1", "protocol_sha256": self.protocol["sha256"],
            "status": "all_fits_frozen_before_confirmation", "count": len(rows),
            "workers": 1, "wall_seconds": 0.0, "rows": rows,
        }
        self._write_index()

    def tearDown(self):
        self.temp.cleanup()

    def _write_index(self):
        self.index.pop("sha256", None)
        self.index["sha256"] = digest_json(self.index)
        (self.root / "tokens" / "fit_index.json").write_text(json.dumps(self.index))

    def _assert_rejected_before_scoring(self):
        # Every row must pass custody checks before the first confirmation score.
        with patch("algebra_gym.token_train.evaluate_token",
                   side_effect=AssertionError("confirmation scoring began before preflight completed")):
            with self.assertRaises(ValueError):
                evaluate_campaign(self.root)
        self.assertFalse((self.root / "tokens" / "confirmation.json").exists())

    def test_altered_protocol_hash_rejected(self):
        altered = copy.deepcopy(self.protocol)
        altered["token_config"]["steps"] += 1
        (self.root / "protocol.json").write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "Protocol hash"):
            load_protocol(self.root)

    def test_valid_frozen_index_passes_preflight_without_scores(self):
        from algebra_gym.token_campaign import preflight_campaign
        resolved = preflight_campaign(self.root, self.protocol, self.index)
        self.assertEqual(len(resolved), len(self.protocol["base_groups"]))
        self.assertFalse((self.root / "tokens" / "confirmation.json").exists())

    def test_rehashed_empty_rows_cannot_claim_full_count(self):
        self.index["rows"] = []
        self._write_index()
        self._assert_rejected_before_scoring()

    def test_rehashed_missing_row_rejected(self):
        self.index["rows"].pop()
        self._write_index()
        self._assert_rejected_before_scoring()

    def test_rehashed_duplicate_row_rejected(self):
        self.index["rows"][-1] = copy.deepcopy(self.index["rows"][0])
        self._write_index()
        self._assert_rejected_before_scoring()

    def test_modified_checkpoint_bytes_rejected(self):
        path = self.root / self.index["rows"][-1]["checkpoint"]
        path.write_bytes(path.read_bytes() + b"changed")
        self._assert_rejected_before_scoring()

    def test_later_checkpoint_metadata_checked_before_first_score(self):
        row = self.index["rows"][-1]
        path = self.root / row["checkpoint"]
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        checkpoint["seed"] += 1
        torch.save(checkpoint, path)
        row["checkpoint_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self._write_index()
        self._assert_rejected_before_scoring()

    def test_later_forbidden_auxiliary_receipt_checked_before_first_score(self):
        row = self.index["rows"][-1]
        manifest = load_manifest(self.root, row["family"], row["parameter"], self.protocol["primary_split_seed"])
        row["auxiliary_unique_pair_ids"] = [manifest["confirm"][0]]
        self._write_index()
        self._assert_rejected_before_scoring()

    def test_rehashed_schedule_change_rejected(self):
        self.index["rows"][-1]["config"]["steps"] += 1
        self._write_index()
        self._assert_rejected_before_scoring()

    def test_checkpoint_path_cannot_escape_campaign(self):
        row = self.index["rows"][-1]
        source = self.root / row["checkpoint"]
        outside = self.root.parent / "outside.pt"
        outside.write_bytes(source.read_bytes())
        row["checkpoint"] = "../outside.pt"
        self._write_index()
        self._assert_rejected_before_scoring()

    def test_poisoned_heldout_targets_leave_token_weights_unchanged(self):
        group = make_group("cyclic", 23)
        manifest = make_split(group)
        table = group.table.copy()
        for name in ("dev", "confirm"):
            ids = np.asarray(manifest[name])
            a, b = ids // group.order, ids % group.order
            table[a, b] = np.roll(table[a, b], 1)
        self.assertGreater(np.count_nonzero(table != group.table), 0)
        cfg = {"steps": 3, "eval_every": 3, "width": 8}
        baseline = train_token(group, manifest, "cka_hom", 719, cfg, self.root / "poison_test" / "original")
        poisoned = train_token(replace(group, table=table), manifest, "cka_hom", 719, cfg,
                               self.root / "poison_test" / "poisoned")
        self.assertEqual(baseline["initial_state_sha256"], poisoned["initial_state_sha256"])
        self.assertEqual(baseline["batch_ids_sha256"], poisoned["batch_ids_sha256"])
        self.assertEqual(baseline["final_state_sha256"], poisoned["final_state_sha256"])


if __name__ == "__main__":
    unittest.main()
