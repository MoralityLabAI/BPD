import json
from pathlib import Path
import tempfile
import types
import unittest

import gym
import run


class _DummyRenderer:
    def __init__(self, payload):
        self.payload = payload

    def parse_response(self, tokens):
        return self.payload


class _FakeFuture:
    def __init__(self, val):
        self._val = val

    def result(self):
        return self._val


class _FakeTinker:
    def __init__(self, rate=0.0, est_cost=0.0, trainable=True):
        self._rate = rate
        self._est_cost = est_cost
        self._trainable = trainable

    def RestClient(self):
        outer = self

        class _Rest:
            def get_server_capabilities(self):
                m = types.SimpleNamespace(
                    model_name=gym.FREE_MODEL,
                    max_context_length=65536,
                    trainable=outer._trainable,
                    sampleable=True,
                )
                return _FakeFuture(types.SimpleNamespace(supported_models=[m]))

        return _Rest()

    def AdminClient(self):
        outer = self

        class _Admin:
            def get_current_checkpoint_storage_usage(self):
                item = types.SimpleNamespace(
                    checkpoint_count=3,
                    size_bytes=1234,
                    estimated_monthly_cost_usd=outer._est_cost,
                )
                return _FakeFuture(types.SimpleNamespace(
                    effective_rate_usd_per_gigabyte_month=outer._rate,
                    data=[item],
                ))

            def get_billing_usage(self, start, end):
                ev = types.SimpleNamespace(estimated_cost_usd=0.0)
                return _FakeFuture(types.SimpleNamespace(data=[ev]))

        return _Admin()


class TestRun(unittest.TestCase):
    def test_extract_text_and_thinking(self):
        self.assertEqual(run.extract_text_and_thinking({"content": "Answer: 0101"}), ("Answer: 0101", 0))
        parts = [
            {"type": "thinking", "thinking": "Step 1: compute adjoint"},
            {"type": "text", "text": "Answer: 1010"},
        ]
        self.assertEqual(run.extract_text_and_thinking({"content": parts}), ("Answer: 1010", 23))
        self.assertEqual(run.extract_text_and_thinking({"content": None}), ("", 0))

    def test_parse_sequence_structured_parts(self):
        term = types.SimpleNamespace(value="stop_sequence")
        r = _DummyRenderer(({"role": "assistant", "content": [
            {"type": "thinking", "thinking": "abcd"},
            {"type": "text", "text": "Answer: 0011"},
        ]}, term))
        ans, tchars, tstr = run.parse_sequence(r, [1, 2, 3])
        self.assertEqual((ans, tchars, tstr), ("Answer: 0011", 4, "stop_sequence"))

    def test_retry_logic(self):
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("HTTP 429 rate limit exceeded")
            return "ok"

        self.assertEqual(run.call_with_retry(flaky, base_delay=0.001, max_delay=0.002), "ok")
        self.assertEqual(calls["n"], 3)
        self.assertFalse(run.is_retryable_error(ValueError("paid model prohibited")))

    def test_free_tier_and_storage_guard(self):
        info = run.check_free_tier_and_storage(_FakeTinker(0.0, 0.0, True), gym.FREE_MODEL)
        self.assertEqual(info["storage_rate_usd_per_gb_month"], 0.0)
        self.assertEqual(info["billing_window_cost_usd"], 0.0)
        with self.assertRaises(ValueError):
            run.check_free_tier_and_storage(_FakeTinker(0.0, 0.0, True), "thinkingmachines/Inkling-2-Mini")
        with self.assertRaises(RuntimeError):
            run.check_free_tier_and_storage(_FakeTinker(0.05, 1.0, True), gym.FREE_MODEL)
        with self.assertRaises(RuntimeError):
            run.check_free_tier_and_storage(_FakeTinker(0.0, 0.0, False), gym.FREE_MODEL)

    def test_existing_eval_roots(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "eval.jsonl"
            p.write_text(
                json.dumps({"stage": "base_api", "root": "capspike01-v1/dev/0"}) + "\n" +
                json.dumps({"stage": "tuned_api", "root": "capspike01-v1/dev/1"}) + "\n",
                encoding="utf-8",
            )
            self.assertEqual(run._existing_eval_roots(p, "base_api"), {"capspike01-v1/dev/0"})


if __name__ == "__main__":
    unittest.main()
