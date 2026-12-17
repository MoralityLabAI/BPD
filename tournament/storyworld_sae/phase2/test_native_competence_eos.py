"""CPU source contracts; no native model, protected prompts, or downloads."""
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from .native_competence_eos import (
    ROLES, check_amendment, collect, frozen_cases, register, resource_contract, summary,
)
from .native_semantic_gate import dump, read, sha
from .native_trace_collection import TokenJournal


class Tokenizer:
    eos_token_id = 99

    def decode(self, tokens, **kwargs):
        answer = "A" if tokens[-2:-1] == [1] else "B"
        return f"<|message_model|><|content_text|>ANSWER: {answer}<|end_message|>"


class Decoder:
    def __init__(self, tokens):
        self.tokens = iter(tokens)

    def advance(self):
        return next(self.tokens)


def fixture():
    return [{"id": f"{family}/{role}", "root_id": family, "family": family,
             "variant": role, "answers": ["A"], "prompt": "synthetic"}
            for family, roles in ROLES.items() for role in sorted(roles)]


class CompetenceEOS(unittest.TestCase):
    def test_parent_lock_and_no_other_cohort_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan = Path(tmp)
            cases = fixture()
            case_path = plan / "native_engineering.json"
            dump(case_path, cases)
            manifest = {"schema": "lens-cat/native-semantic-competence/v2",
                        "engineering_effort": 0.2, "engineering_cap": 2048,
                        "engineering_cases": 6, "engineering_roots": 3,
                        "files": {"native_engineering": {"sha256": sha(case_path)},
                                  "retention_long_heldout": {"sha256": "unavailable"}}}
            dump(plan / "registration.json", manifest)
            amendment = plan / "amendment.json"
            register(plan, amendment)
            self.assertEqual(len(check_amendment(plan, amendment)[0]), 6)
            self.assertIsNone(read(amendment)["completion_token_limit"])
            with self.assertRaises(FileExistsError):
                register(plan, amendment)
            cases[0]["prompt"] = "changed"
            dump(case_path, cases)
            with self.assertRaisesRegex(ValueError, "registration"):
                check_amendment(plan, amendment)
            manifest["files"]["native_engineering"]["sha256"] = sha(case_path)
            dump(plan / "registration.json", manifest)
            with self.assertRaisesRegex(ValueError, "amendment"):
                check_amendment(plan, amendment)
            cases[0]["variant"] = cases[1]["variant"]
            dump(case_path, cases)
            manifest["files"]["native_engineering"]["sha256"] = sha(case_path)
            dump(plan / "registration.json", manifest)
            with self.assertRaisesRegex(ValueError, "roster"):
                frozen_cases(plan)

    def test_resource_contract(self):
        resource_contract(14, None)
        resource_contract(6, 5120)
        for minimum, cap in ((6, None), (6, 5121), (5, 4096), (14, 0)):
            with self.assertRaises(ValueError):
                resource_contract(minimum, cap)

    def test_resume_long_trace_and_count_all_six(self):
        cases = fixture()
        tokenizer = Tokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "journal.sqlite3"
            long = [5] * 4470 + [1, 99]
            def make(case):
                return Decoder(long if case["id"] == cases[0]["id"] else [1, 99])
            with closing(sqlite3.connect(path)) as conn:
                journal = TokenJournal(conn)
                histories = journal.existing(c["id"] for c in cases)
                remaining = iter([True] * 2750 + [False] * 8)
                first = collect(cases, journal, histories, tokenizer, decoder_factory=make,
                                remaining=lambda: next(remaining, False), tick=lambda *_: None)
                self.assertEqual(first["new_tokens_this_attempt"], 2749)
                self.assertFalse(summary(cases, histories, tokenizer)["qualified"])
                self.assertEqual(summary(cases, histories, tokenizer)["unresolved_cases"], 6)
            with closing(sqlite3.connect(path)) as conn:
                journal = TokenJournal(conn)
                histories = journal.existing(c["id"] for c in cases)
                second = collect(cases, journal, histories, tokenizer, decoder_factory=make,
                                 remaining=lambda: True, tick=lambda *_: None)
                self.assertEqual(second["replayed_tokens_this_attempt"], 2749)
                self.assertEqual(histories[cases[0]["id"]], long)
                self.assertEqual(second["new_tokens_this_attempt"], len(long)-2749+10)
                result = summary(cases, histories, tokenizer)
                self.assertTrue(result["qualified"])
                self.assertEqual(result["oracle_passes"], 6)
                third = collect(cases, journal, histories, tokenizer,
                                decoder_factory=lambda _: self.fail("completed case decoded again"),
                                remaining=lambda: True, tick=lambda *_: None)
                self.assertEqual(third["native_forwards_this_attempt"], 0)

    def test_replay_mismatch_preserves_committed_prefix(self):
        cases = fixture()
        with closing(sqlite3.connect(":memory:")) as conn:
            journal = TokenJournal(conn)
            histories = journal.existing(c["id"] for c in cases)
            history = histories[cases[0]["id"]]
            journal.append(cases[0]["id"], history, 5)
            with self.assertRaisesRegex(ValueError, "differs"):
                collect(cases, journal, histories, Tokenizer(),
                        decoder_factory=lambda _: Decoder([6, 99]),
                        remaining=lambda: True, tick=lambda *_: None)
            self.assertEqual(journal.existing(c["id"] for c in cases)[cases[0]["id"]], [5])

    def test_incomplete_and_wrong_eos_fail_closed(self):
        cases = fixture()
        histories = {case["id"]: [1, 99] for case in cases}
        histories[cases[0]["id"]] = [1]
        result = summary(cases, histories, Tokenizer())
        self.assertEqual((result["exit_code"], result["oracle_passes"], result["unresolved_cases"]), (3, 5, 1))
        histories[cases[0]["id"]] = [2, 99]
        result = summary(cases, histories, Tokenizer())
        self.assertEqual((result["exit_code"], result["oracle_passes"], result["oracle_misses"]), (2, 5, 1))
        histories[cases[0]["id"]] = [1, 99, 5]
        with self.assertRaisesRegex(ValueError, "after native EOS"):
            summary(cases, histories, Tokenizer())


if __name__ == "__main__":
    unittest.main()
