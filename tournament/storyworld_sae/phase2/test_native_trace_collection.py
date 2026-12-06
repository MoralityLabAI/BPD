import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .native_trace_collection import TokenJournal, collate, register, replay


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

    def test_resume_checks_the_committed_greedy_tokens(self):
        class FixtureDecoder:
            def __init__(self):
                self.tokens = iter((11, 12, 13))

            def advance(self):
                return next(self.tokens)

        deadline = datetime.now(timezone.utc) + timedelta(seconds=60)
        decoder = FixtureDecoder()
        self.assertEqual(replay(decoder, [11, 12], lambda count: None, deadline), 2)
        with self.assertRaisesRegex(ValueError, "differs from the committed"):
            replay(decoder, [14], lambda count: None, deadline)
