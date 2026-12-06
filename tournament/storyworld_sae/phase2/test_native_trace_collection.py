import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch

from .native_trace_activations import VISITS, WIDTH, VisitCapture
from .native_trace_collection import TokenJournal, advance_trace, collate, register


class FixtureTokenizer:
    eos_token_id = 99

    def decode(self, tokens, **_):
        if tokens[-1] == self.eos_token_id:
            return "<|message_model|><|content_text|>ANSWER: A<|end_message|><|content_model_end_sampling|>"
        return "<|message_model|><|content_thinking|>partial"

    def encode(self, text, **_):
        return list(text.encode())

    def convert_ids_to_tokens(self, tokens):
        return [str(token) for token in tokens]

    def apply_chat_template(self, *_args, **_kwargs):
        return [10, 11]


class TraceCollectionTest(unittest.TestCase):
    def test_registration_keeps_the_three_gyms_and_groups_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp) / "plan"
            register(plan, [])
            rows = json.loads((plan / "cases.json").read_bytes())
            metadata = json.loads((plan / "plan.json").read_bytes())
        self.assertEqual(len(rows), 52)
        self.assertIsNone(metadata["dispatch"]["completion_token_limit"])
        self.assertEqual(len({case["id"] for case in rows}), len(rows))
        self.assertEqual(len({case["root_id"] for case in rows}), 12)
        for family in ("permutation", "boolean_affine", "relay_audit"):
            self.assertEqual(len({case["root_id"] for case in rows if case["family"] == family}), 4)

    def test_journal_reopens_and_collation_keeps_unfinished_tokens_unscored(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            database = out / "tokens.sqlite3"
            cases = [{"id": i, "family": "permutation", "prompt": "prompt", "answers": ["A"]} for i in ("done", "partial")]
            with closing(sqlite3.connect(database)) as db:
                journal = TokenJournal(db)
                histories = journal.existing(("done", "partial"))
                for case_id, ids in {"done": [12, 99], "partial": [13]}.items():
                    for token in ids:
                        journal.append(case_id, histories[case_id], token)
            with closing(sqlite3.connect(database)) as reopened:
                histories = TokenJournal(reopened).existing(("done", "partial"))
            collate(out, cases, histories, FixtureTokenizer(), status="test", forwards=3,
                    deadline=datetime.now(timezone.utc))
            done, partial = [json.loads(row) for row in (out / "traces.jsonl").read_bytes().splitlines()]
        self.assertEqual(done["trace_token_ids"], [12, 99])
        self.assertTrue(done["oracle_correct"])
        self.assertEqual(partial["trace_token_ids"], [13])
        self.assertIsNone(partial["oracle_correct"])
        self.assertEqual(partial["completion_status"], "unfinished")

    def test_actual_hook_preserves_visit_order_and_native_bits(self):
        layer = torch.nn.Identity()
        cfg = SimpleNamespace(loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3, hidden_size=WIDTH)
        model = SimpleNamespace(model=SimpleNamespace(config=cfg, layers=[layer] * 18))

        def call():
            for value in (1, 2, 3):
                original = torch.full((1, 2, WIDTH), value, dtype=torch.bfloat16)
                self.assertIs(layer(original), original)
            return 42

        with VisitCapture(model) as capture:
            token, (start, length, frames) = capture.advance(SimpleNamespace(prompt_ids=[10, 11], advance=call), 0)
        self.assertEqual((token, start, length), (42, 0, 2))
        self.assertEqual([float(torch.frombuffer(bytearray(b), dtype=torch.bfloat16)[0]) for b in frames], [1, 2, 3])
        self.assertFalse(layer._forward_pre_hooks)

    def test_replay_checks_tokens_and_new_frames_commit_atomically(self):
        valid = bytes(WIDTH * 2)
        frame = (0, 1, [valid] * 3)
        capture = SimpleNamespace(advance=lambda decoder, ordinal: (decoder.advance(), frame))
        with closing(sqlite3.connect(":memory:")) as db:
            journal = TokenJournal(db)
            journal.append("case", [], 11)
            journal = TokenJournal(db, capture=True)
            history = journal.existing(["case"])["case"]
            with self.assertRaisesRegex(ValueError, "differs from the committed"):
                advance_trace(SimpleNamespace(advance=lambda: 14), journal, "case", history, 0, capture)
            self.assertEqual(journal.coverage["case"], 0)
            advance_trace(SimpleNamespace(advance=lambda: 11), journal, "case", history, 0, capture)
            with self.assertRaisesRegex(ValueError, "incorrect BF16"):
                journal.append("case", history, 12, (1, 1, [b"invalid"] * 3))
            self.assertEqual(db.execute("SELECT token_id FROM tokens").fetchall(), [(11,)])
            journal.append("case", history, 12, (1, 1, [valid] * 3))
            self.assertEqual(journal.existing(["case"])["case"], [11, 12])
            self.assertEqual(journal.coverage["case"], 2)
            rows = db.execute("SELECT ordinal, visit, source FROM activations ORDER BY ordinal, visit").fetchall()
        self.assertEqual(rows, [(i, v, source) for i, source in enumerate(("replay", "live")) for v in VISITS])
