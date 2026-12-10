import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from .native_trace_activations import VISITS, WIDTH, VisitCapture
from .native_trace_collection import (
    TokenJournal, advance_trace, collate, dispatch, register, register_resume, resume_vram_requirement,
)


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
    def test_startup_vram_override_is_registered_only_for_selected_continuations(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp) / "capture.json"
            capture.write_text(json.dumps({"source_sha256": {"native_trace_collection.py": "original"}}))
            resume = Path(tmp) / "resume.json"
            with self.assertRaisesRegex(ValueError, "selected continuation roster"):
                register_resume(resume, capture, case_id="saved", min_free_vram_gib=12)
            with self.assertRaisesRegex(ValueError, "12–14 GiB"):
                register_resume(resume, capture, selected_cases=["saved"], min_free_vram_gib=11)
            register_resume(resume, capture, selected_cases=["saved"], min_free_vram_gib=12)
            manifest = json.loads(resume.read_bytes())
        self.assertEqual(manifest["min_free_vram_gib"], 12)
        self.assertEqual(manifest["previous_collector_sha256"], "original")
        self.assertRegex(manifest["resume_loader_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(resume_vram_requirement(None, None), 14)

    def test_low_vram_continuation_requires_a_bounded_single_trace(self):
        self.assertEqual(resume_vram_requirement(6, ["saved"], 5120), 6)
        with self.assertRaisesRegex(ValueError, "startup VRAM threshold"):
            resume_vram_requirement(6, ["saved"])
        with self.assertRaisesRegex(ValueError, "startup headroom"):
            resume_vram_requirement(6, ["saved"], 5121)
        with self.assertRaisesRegex(ValueError, "one selected trace"):
            resume_vram_requirement(6, ["first", "second"], 5120)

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

    def test_priority_finishes_saved_trace_before_new_generation(self):
        cases = [{"id": i, "family": family, "prompt": i, "answers": ["A"]}
                 for i, family in (("fresh", "permutation"), ("target", "relay_audit"))]
        valid = bytes(WIDTH * 2)
        capture = SimpleNamespace(advance=lambda decoder, ordinal: (decoder.advance(), (ordinal, 1, [valid] * 3)))
        opened = []

        def decoder(_model, _tokenizer, prompt, **_):
            opened.append(prompt)
            return SimpleNamespace(advance=iter((12, 99) if prompt == "target" else (99,)).__next__)

        with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(":memory:")) as db:
            journal = TokenJournal(db)
            history = []
            for token in (12, 99):
                journal.append("target", history, token)
            journal = TokenJournal(db, capture=True)
            histories = journal.existing(("fresh", "target"))
            a = SimpleNamespace(out=Path(tmp), monitor_dir=Path(tmp))
            with patch("phase2.native_trace_collection.NativeDecode", decoder):
                dispatch(None, FixtureTokenizer(), 100, a, cases, journal, histories,
                         datetime.now(timezone.utc) + timedelta(seconds=60), capture, "target")
            self.assertEqual(journal.coverage, {"fresh": 1, "target": 2})
        self.assertEqual(opened, ["target", "fresh"])

    def test_selected_continuation_finishes_only_registered_saved_prefixes(self):
        cases = [{"id": key, "family": "permutation", "prompt": key, "answers": ["A"]}
                 for key in ("first", "second", "other")]
        data = bytes(WIDTH * 2)
        capture = SimpleNamespace(advance=lambda decoder, ordinal: (decoder.advance(), (ordinal, 1, [data] * 3)))
        opened = []

        def decoder(_model, _tokenizer, prompt, **_):
            opened.append(prompt)
            return SimpleNamespace(advance=iter((12, 99)).__next__)

        with tempfile.TemporaryDirectory() as tmp, closing(sqlite3.connect(":memory:")) as db:
            journal = TokenJournal(db, capture=True)
            histories = journal.existing(case["id"] for case in cases)
            for case_id in ("first", "second"):
                journal.append(case_id, histories[case_id], 12, (0, 1, [data] * 3))
            a = SimpleNamespace(out=Path(tmp), monitor_dir=Path(tmp))
            with patch("phase2.native_trace_collection.NativeDecode", decoder):
                dispatch(None, FixtureTokenizer(), 100, a, cases, journal, histories,
                         None, capture, selected_cases=["first", "second"])
            self.assertEqual(journal.coverage, {"first": 2, "second": 2, "other": 0})
            self.assertEqual(json.loads((Path(tmp) / "status.json").read_bytes())["status"], "queue_completed")
        self.assertEqual(opened, ["first", "second"])
