"""Comprehensive CPU + GPU unit tests for CAPSPIKE-01 Phases 1-5 modules."""
import json
from pathlib import Path
import tempfile
import unittest

import curriculum
import distill
import gym
import pocketgoblin_harness as pg
import research_gyms as rg


class _MockLlamaClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def count_messages_tokens(self, messages):
        return sum(max(1, len(m["content"]) // 4) for m in messages)

    def select_lora_adapter(self, adapter_id, scale=1.0):
        return {"switched": True, "switch_ms": 0.4}

    def chat_completion(self, messages, **kwargs):
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return dict(self._responses[idx])


class TestCurriculumAndPocketGoblin(unittest.TestCase):
    def test_v2_and_unconfounded_transfer_splits(self):
        c = curriculum.get_curriculum("v2")
        for sp in ("train", "dev", "transfer", "transfer_fmt", "transfer_mod", "transfer_dim", "transfer_steps"):
            r = c.make_task(sp, 0)
            ans = "Answer: " + gym.oracle(r["task"])[0]
            self.assertEqual(c.grade(r, ans, True), 1)
            self.assertEqual(c.grade(r, ans, False), 0)

    def test_adaptive_context_escalation_and_repair(self):
        c = curriculum.get_curriculum("v2")
        rec = c.make_task("train", 0)
        oracle = gym.oracle(rec["task"])[0]
        wrong = "0" * len(oracle)

        with tempfile.TemporaryDirectory() as td:
            ledger = pg.ExperienceLedger(Path(td))
            reg = pg.AdapterRegistry()
            mock = _MockLlamaClient([
                {
                    "ok": True, "status": 200, "answer": f"Answer: {wrong}", "reasoning_content": "",
                    "completed": True, "finish_reason": "stop", "prompt_tokens": 90,
                    "completion_tokens": 20, "elapsed_s": 0.2,
                },
                {
                    "ok": True, "status": 200, "answer": f"Answer: {oracle}", "reasoning_content": "ok",
                    "completed": True, "finish_reason": "stop", "prompt_tokens": 140,
                    "completion_tokens": 30, "elapsed_s": 0.3,
                },
            ])
            ep = pg.run_pocketgoblin_episode(
                mock, ledger, reg, rec,
                curriculum_name="v2", start_budget=512, max_repairs=2,
                use_retrieval=True, escalate_on_fail=True,
            )
            self.assertEqual(ep["reward"], 1)
            self.assertEqual(ep["solved_on_attempt"], 1)
            self.assertEqual(ep["final_budget"], 2048)
            # Train-split solved episode must be indexed in FTS for retrieval
            st = ledger.stats()
            self.assertEqual(st["total_attempts"], 2)
            self.assertEqual(st["repair_wins"], 1)
            self.assertEqual(st["indexed_train_evidence"], 1)

            # Dev-split solved episode must NEVER be indexed into retrieval FTS!
            dev_rec = c.make_task("dev", 0)
            dev_oracle = gym.oracle(dev_rec["task"])[0]
            mock2 = _MockLlamaClient([{
                "ok": True, "status": 200, "answer": f"Answer: {dev_oracle}", "reasoning_content": "",
                "completed": True, "finish_reason": "stop", "prompt_tokens": 110,
                "completion_tokens": 25, "elapsed_s": 0.2,
            }])
            ep_dev = pg.run_pocketgoblin_episode(
                mock2, ledger, reg, dev_rec,
                curriculum_name="v2", start_budget=2048, max_repairs=0, use_retrieval=True,
            )
            self.assertEqual(ep_dev["reward"], 1)
            self.assertEqual(ledger.stats()["indexed_train_evidence"], 1)

            # Export verified train traces for Phase 4 must exclude dev roots!
            export_path = Path(td) / "verified_train.jsonl"
            n_exp = ledger.export_verified_train_jsonl(export_path, curriculum_name="v2")
            self.assertEqual(n_exp, 1)
            exported_rows = [json.loads(ln) for ln in export_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(exported_rows[0]["split"], "train")
            self.assertEqual(exported_rows[0]["root"], rec["root"])

            # Adapter registry routes Phase 1 and Phase 5 task families to distinct LoRA adapters
            self.assertEqual(reg.select("v2")["lora_index"], 0)
            self.assertEqual(reg.select("bpd_state_repair")["lora_index"], 1)
            self.assertEqual(reg.select("triton_quant_opt")["adapter_id"], "capspike01-phase5-research")

    def test_context_budget_policy_calibration(self):
        pol = pg.ContextBudgetPolicy()
        c = curriculum.get_curriculum("v2")
        rec = c.make_task("train", 0)
        key = pol.task_key(rec)
        receipts = [
            {"split": "train", "task_key": key, "budget": 512, "reward": 0},
            {"split": "train", "task_key": key, "budget": 512, "reward": 0},
            {"split": "train", "task_key": key, "budget": 2048, "reward": 1},
            {"split": "train", "task_key": key, "budget": 2048, "reward": 1},
        ]
        pol.fit_from_receipts(receipts, min_success_rate=0.75)
        self.assertEqual(pol.recommend(rec), 2048)


class TestDistillationAndRouting(unittest.TestCase):
    def test_verified_computational_trace_and_corpus(self):
        c = curriculum.get_curriculum("v2")
        rec = c.make_task("train", 0)
        oracle = gym.oracle(rec["task"])[0]
        trace_txt = distill.verify_computational_trace(rec, f"Answer: {oracle}", True, task_mod=c)
        self.assertIsNotNone(trace_txt)
        self.assertEqual(c.grade(rec, trace_txt, True), 1)
        # Dev roots are strictly rejected from distillation traces
        dev_rec = c.make_task("dev", 0)
        self.assertIsNone(distill.verify_computational_trace(
            dev_rec, "Answer: " + gym.oracle(dev_rec["task"])[0], True, task_mod=c
        ))

    def test_escalation_routing_accounting(self):
        s_rows = [
            {"root": "r0", "reward": 1, "output_tokens": 40, "confidence": 0.95},
            {"root": "r1", "reward": 0, "output_tokens": 40, "confidence": 0.40},
            {"root": "r2", "reward": 1, "output_tokens": 40, "confidence": 0.92},
            {"root": "r3", "reward": 0, "output_tokens": 40, "confidence": 0.60},
        ]
        t_rows = [
            {"root": "r0", "reward": 1, "output_tokens": 500},
            {"root": "r1", "reward": 1, "output_tokens": 500},
            {"root": "r2", "reward": 1, "output_tokens": 500},
            {"root": "r3", "reward": 1, "output_tokens": 500},
        ]
        out = distill.evaluate_escalation_routing(s_rows, t_rows, confidence_threshold=0.85)
        self.assertEqual(out["student_only_accuracy"], 0.5)
        self.assertEqual(out["verifier_gated"]["accuracy"], 1.0)
        self.assertEqual(out["verifier_gated"]["escalation_rate"], 0.5)
        self.assertGreater(out["verifier_gated"]["compute_saved_pct"], 40.0)
        self.assertEqual(out["confidence_gated"]["accuracy"], 1.0)


class TestResearchGyms(unittest.TestCase):
    def test_all_six_research_gyms_exact_oracles(self):
        seen_shas = set()
        for fam in rg.GYM_FAMILIES:
            for sp in ("train", "dev", "transfer", "fresh_confirm"):
                for i in range(4):
                    rec = rg.make_research_task(fam, sp, i)
                    self.assertEqual(rec, rg.make_research_task(fam, sp, i))
                    self.assertNotIn(rec["task_sha256"], seen_shas)
                    seen_shas.add(rec["task_sha256"])
                    self.assertEqual(rg.grade_research_task(rec, "Answer: " + rec["oracle"], True), 1)
                    self.assertEqual(rg.grade_research_task(rec, "Answer: WRONG_VAL", True), 0)
                    self.assertEqual(rg.grade_research_task(rec, "Answer: " + rec["oracle"], False), 0)
        self.assertEqual(len(seen_shas), len(rg.GYM_FAMILIES) * 4 * 4)


if __name__ == "__main__":
    unittest.main()
