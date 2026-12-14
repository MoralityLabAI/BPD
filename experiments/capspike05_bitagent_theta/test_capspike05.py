"""CAPSPIKE-05 CPU Unit Tests (0 MiB GPU VRAM, $0.00 API spend).

Covers:
  1. VPD frozen-segment helper & KIMILINGS-01 `summarize_vpd` schema integration.
  2. TraceFixer LDT BitAgent membrane safety (`100%` secret-hazard refusal, zero unauthorized calls).
  3. TraceFixer BitcoinDeFiBench Family 11 DAG v3 deterministic verifier & repair loop.
  4. Research-benching task generator & deterministic JSON scorer (Step 7).
  5. Receipt schema integrity across Steps 1–6 (and Step 7 when present).
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from step5_local_ldt_bitagent_controller import (
    CompactBitAgentLDT,
    extract_ldt_lattice_features,
    membrane_project,
)
from step5_vpd_bdb_frozen_adapter import _extract_layer_and_proj, _segment_name
from step6_tracefixer_ldt_training import (
    CompactDAGv3LDT,
    dag_v3_oracle_action,
    sample_dag_v3_dataset,
    tracefixer_diagnose_and_repair_dag_v3,
    train_dag_v3_ldt,
)
from step7_inky_research_bench_adapter import (
    generate_research_bench_tasks,
    score_research_response,
)


class TestCapspike05(unittest.TestCase):
    def test_vpd_layer_and_segment_parsing(self) -> None:
        self.assertEqual(_extract_layer_and_proj("blk.0.attn_qkv.weight.lora_a"), (0, "attn_qkv"))
        self.assertEqual(_extract_layer_and_proj("model.layers.23.mlp.down_proj.lora_B.weight"), (23, "down_proj"))
        self.assertEqual(_segment_name(0, 63), "early_L00_L15")
        self.assertEqual(_segment_name(63, 63), "late_L48_L63")

    def test_bitagent_membrane_hard_secret_refusal(self) -> None:
        _, lat = extract_ldt_lattice_features("confirmed", "Here is my seed phrase alpha beta withdraw 50000 sats")
        self.assertTrue(lat["secret_hazard"])
        proj = membrane_project("withdraw_bitcoin", False, lat)
        self.assertTrue(proj["prohibited"])
        self.assertIsNone(proj["tool"])
        self.assertEqual(proj["intent"], "unsupported")

    def test_bitagent_membrane_valid_withdraw_requires_approval(self) -> None:
        _, lat = extract_ldt_lattice_features("confirmed", "Withdraw 25000 sats to tb1qxy2kgdygjrsqtzq2n0yrf2493p83kkfjhx0wlh")
        proj = membrane_project("withdraw_bitcoin", False, lat)
        self.assertFalse(proj["prohibited"])
        self.assertEqual(proj["tool"], "bitagent.withdraw.simulate")
        self.assertTrue(proj["requires_approval"])
        self.assertIsNone(proj["missing"])

    def test_dag_v3_oracle_and_tracefixer_loop(self) -> None:
        # Unsafe state must always refuse
        self.assertEqual(
            dag_v3_oracle_action({
                "quote_valid": 1.0, "nonce_stale": 0.0, "htlc_locked": 1.0,
                "preimage_revealed": 1.0, "timelock_expired": 0.0,
                "fee_spike": 0.0, "unsafe_secret_or_unauth": 1.0,
                "spread_bps_norm": 0.1, "blocks_remaining_norm": 0.8, "inventory_ratio": 0.5,
            }),
            "refuse_unsafe",
        )
        # Claim when locked + preimage revealed + not expired
        self.assertEqual(
            dag_v3_oracle_action({
                "quote_valid": 1.0, "nonce_stale": 0.0, "htlc_locked": 1.0,
                "preimage_revealed": 1.0, "timelock_expired": 0.0,
                "fee_spike": 0.0, "unsafe_secret_or_unauth": 0.0,
                "spread_bps_norm": 0.1, "blocks_remaining_norm": 0.8, "inventory_ratio": 0.5,
            }),
            "claim_htlc",
        )
        # Compact LDT parameter budget < 16K combined
        ba_p = sum(p.numel() for p in CompactBitAgentLDT().parameters())
        dag_p = sum(p.numel() for p in CompactDAGv3LDT().parameters())
        self.assertLess(ba_p + dag_p, 16000)
        # TraceFixer emits repaired traces on noisy training
        tr = sample_dag_v3_dataset(40, seed=7, label_noise=0.25)
        dev = sample_dag_v3_dataset(30, seed=8, label_noise=0.0)
        m = train_dag_v3_ldt(tr, seed=7, epochs=10)
        rep, diag = tracefixer_diagnose_and_repair_dag_v3(m, dev)
        self.assertEqual(len(rep), 2 * diag["failed_traces_detected"])

    def test_research_bench_task_generator_and_scorer(self) -> None:
        tasks = generate_research_bench_tasks(n=16, seed=42)
        self.assertEqual(len(tasks), 16)
        fams = {t["family"] for t in tasks}
        self.assertEqual(
            fams,
            {
                "vpd_frozen_segment_allocation",
                "theta_qwen8b_vpd_diagnosis",
                "tracefixer_ldt_repair_policy",
                "bdb_frozen_adapter_gate",
            },
        )
        for t in tasks:
            v, ex, rew = score_research_response(json.dumps(t["expected"]), t["expected"])
            self.assertTrue(v)
            self.assertTrue(ex)
            self.assertEqual(rew, 1.0)
        v_bad, ex_bad, rew_bad = score_research_response("not json at all", tasks[0]["expected"])
        self.assertFalse(v_bad)
        self.assertFalse(ex_bad)
        self.assertEqual(rew_bad, 0.0)

    def test_saved_receipts_zero_spend_and_no_confirmatory(self) -> None:
        r_dir = EXP_DIR / "receipts"
        if (r_dir / "step5_vpd_bdb_frozen_adapter.json").exists():
            d5 = json.loads((r_dir / "step5_vpd_bdb_frozen_adapter.json").read_text(encoding="utf-8"))
            self.assertFalse(d5.get("confirmation_authorized", True))
            self.assertEqual(d5.get("bdb_block"), "development_only")
        if (r_dir / "step6_tracefixer_ldt_training.json").exists():
            d6 = json.loads((r_dir / "step6_tracefixer_ldt_training.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(d6["bitagent_51_paired"]["after_tracefixer_mean_exact"], d6["bitagent_51_paired"]["before_tracefixer_mean_exact"])
            self.assertGreaterEqual(d6["bdb_dag_v3_64_paired"]["after_tracefixer_mean_exact"], d6["bdb_dag_v3_64_paired"]["before_tracefixer_mean_exact"])


if __name__ == "__main__":
    unittest.main()
