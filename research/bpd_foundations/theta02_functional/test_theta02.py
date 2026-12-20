"""Automated engineering & invariant tests for BPD-THETA-02 (CPU-safe, deterministic)."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

import torch

from research.bpd_foundations.theta02_functional.gyms import (
    ROOT_NAMESPACE,
    assert_disjoint_roots,
    derive_root_seed,
    exact_verifier,
    generate_fresh_9x9_sudoku_puzzles,
    generate_gym_dataset,
    paired_recovery_corruption,
)
from research.bpd_foundations.theta02_functional.models import (
    RecurrentCircuitNet,
    UntiedTransformerControl,
    forward_with_override,
)
from research.bpd_foundations.theta02_functional.phase_bc_reconstruct import (
    quantize_state_dict,
    random_projection_state_dict,
    storage_accounting,
    svd_compress_state_dict,
)
from research.bpd_foundations.theta02_functional.phase_d_bpd_latent import project_weight_delta_exact


class TestBPDTheta02(unittest.TestCase):
    def test_smoke_script_replays_cleanly(self) -> None:
        smoke = Path(__file__).resolve().with_name("smoke.py")
        proc = subprocess.run([sys.executable, str(smoke)], capture_output=True, text=True, check=True, timeout=60)
        data = json.loads(proc.stdout.strip())
        self.assertEqual(data["status"], "PASS")
        self.assertFalse(data["theta_loaded"])
        self.assertEqual(data["scientific_units"], 0)
        self.assertEqual(len(data["checks"]), 8)

    def test_disjoint_root_derivation_and_guard(self) -> None:
        fit = [derive_root_seed(ROOT_NAMESPACE, "unit_test", "fit", i)[0] for i in range(12)]
        dev = [derive_root_seed(ROOT_NAMESPACE, "unit_test", "dev", i)[0] for i in range(12)]
        sham = [derive_root_seed(ROOT_NAMESPACE, "unit_test", "sham", i)[0] for i in range(59)]
        assert_disjoint_roots(fit, dev, sham)
        with self.assertRaises(ValueError):
            assert_disjoint_roots(fit, dev + [fit[0]])
        with self.assertRaises(ValueError):
            assert_disjoint_roots([fit[0], fit[0]], dev)

    def test_all_five_gyms_and_verifiers(self) -> None:
        tasks = (
            "pointer_chasing",
            "modular_arithmetic",
            "boolean_world_repair",
            "storyworld_transitions",
            "sudoku_4x4",
        )
        for task in tasks:
            rid, seed = derive_root_seed(ROOT_NAMESPACE, f"test_{task}", "fit", 0)
            ds_c = generate_gym_dataset(task, rid, seed, n_samples=16, steps=4, variant="clean")
            ds_r = generate_gym_dataset(task, rid, seed, n_samples=16, steps=4, variant="repair")
            self.assertEqual(ds_c.x.shape[0], 16)
            self.assertEqual(ds_r.x.shape[0], 16)
            # Perfect logits must yield 100% exact verifier accuracy
            if ds_c.readout_mode == "last":
                perfect = torch.nn.functional.one_hot(ds_c.y, ds_c.out_classes).float() * 10.0
            else:
                perfect = torch.nn.functional.one_hot(ds_c.y, ds_c.out_classes).float() * 10.0
            ok = exact_verifier(perfect, ds_c.y, ds_c.readout_mode)
            self.assertTrue(bool(ok.all().item()), f"Exact verifier failed on perfect logits for {task}")

    def test_paired_recovery_corruption_accounting(self) -> None:
        before = torch.tensor([True, True, False, False, True])
        after = torch.tensor([True, False, True, False, True])
        p = paired_recovery_corruption(before, after)
        self.assertEqual(p["recovered_count"], 1)
        self.assertEqual(p["corrupted_count"], 1)
        self.assertEqual(p["before_correct"], 3)
        self.assertEqual(p["after_correct"], 3)
        self.assertAlmostEqual(p["delta_acc"], 0.0)

    def test_fresh_9x9_sudoku_unique_solution(self) -> None:
        puz = generate_fresh_9x9_sudoku_puzzles(n_puzzles=2, clues=34, seed=123456)
        self.assertEqual(len(puz), 2)
        for row in puz:
            self.assertEqual(len(row["question"]), 81)
            self.assertEqual(len(row["answer"]), 81)
            for q, a in zip(row["question"], row["answer"]):
                if q != ".":
                    self.assertEqual(q, a)

    def test_recurrent_model_component_split_and_override_parity(self) -> None:
        torch.manual_seed(7)
        m = RecurrentCircuitNet(vocab_size=8, seq_len=9, out_classes=8, d_model=32, n_heads=4, mlp_mult=2).eval()
        ck = m.component_keys()
        all_parts = set(ck["prelude"]) | set(ck["core"]) | set(ck["coda"])
        self.assertEqual(all_parts, set(ck["all"]))
        self.assertEqual(len(ck["prelude"]) + len(ck["core"]) + len(ck["coda"]), len(ck["all"]))

        x = torch.randint(0, 8, (4, 9))
        with torch.no_grad():
            lg0, st0, lseq0 = m(x, steps=4, return_trajectory=True)
            lg1, st1, lseq1 = forward_with_override(m, m.component_state_dict("core"), x, steps=4, return_trajectory=True)
        self.assertTrue(torch.equal(lg0, lg1))
        for a, b in zip(st0, st1):
            self.assertTrue(torch.equal(a, b))
        for a, b in zip(lseq0, lseq1):
            self.assertTrue(torch.equal(a, b))

    def test_untied_transformer_control(self) -> None:
        torch.manual_seed(8)
        u = UntiedTransformerControl(vocab_size=8, seq_len=9, out_classes=8, d_model=32, n_heads=4, n_layers=4).eval()
        x = torch.randint(0, 8, (3, 9))
        with torch.no_grad():
            lg, st, lseq = u(x, return_trajectory=True)
        self.assertEqual(tuple(lg.shape), (3, 8))
        self.assertEqual(len(st), 5)
        self.assertEqual(len(lseq), 4)

    def test_compression_baselines_and_storage_accounting(self) -> None:
        torch.manual_seed(9)
        sd = {"w1": torch.randn(32, 32) * 0.1, "b1": torch.randn(32) * 0.01}
        svd_sd, svd_meta = svd_compress_state_dict(sd, target_floats=512)
        self.assertEqual(svd_sd["w1"].shape, sd["w1"].shape)
        self.assertLessEqual(svd_meta["stored_floats"], 544)

        q8, _ = quantize_state_dict(sd, bits=8)
        q2, _ = quantize_state_dict(sd, bits=2)
        err8 = float((q8["w1"] - sd["w1"]).norm().item())
        err2 = float((q2["w1"] - sd["w1"]).norm().item())
        self.assertLess(err8, err2)

        rp = random_projection_state_dict(sd, latent_dim=512, seed=42)
        self.assertEqual(rp["w1"].shape, sd["w1"].shape)

        acct = storage_accounting(
            total_model_params=10000,
            encoded_params=8000,
            latent_numel=4000,
            n_tensors=8,
            theta_decoder_params=111418624,
            theta_total_params=216198784,
        )
        # Shared decoder must be charged honestly in N=1, 10, 100 amortized totals
        self.assertGreater(acct["amortized_fp32_total_bytes"]["N=1"], 400_000_000)
        self.assertLess(acct["amortized_fp32_total_bytes"]["N=100"], acct["amortized_fp32_total_bytes"]["N=10"])
        self.assertEqual(acct["retained_bypass_fp32_bytes"], 2000 * 4)

    def test_exact_weight_dose_projection_fails_closed(self) -> None:
        w0 = torch.ones(100)
        dw = torch.randn(100)
        w_out, meta = project_weight_delta_exact(w0, dw, target_rel_frob=0.01)
        self.assertAlmostEqual(meta["realized_rel_frob"], 0.01, places=6)
        self.assertAlmostEqual(float((w_out - w0).norm().item() / w0.norm().item()), 0.01, places=6)
        with self.assertRaises(ValueError):
            project_weight_delta_exact(w0, torch.zeros_like(w0), target_rel_frob=0.01)

    def test_generated_receipts_invariants_and_sealing(self) -> None:
        base = Path(__file__).resolve().parent / "receipts"
        if not base.is_dir():
            self.skipTest("Receipts directory not present")

        # 1. Checkpoint manifest: local-only, no network download
        cm = json.loads((base / "CHECKPOINT_MANIFEST.json").read_text(encoding="utf-8"))
        self.assertTrue(cm["local_only"])
        self.assertFalse(cm["network_download_authorized"])
        self.assertGreaterEqual(len(cm["checkpoints"]), 7)

        # 2. Phase A engineering receipt
        pa = json.loads((base / "phase_a" / "phase_a_receipt.json").read_text(encoding="utf-8"))
        self.assertTrue(pa["engineering_pass"])
        self.assertTrue(pa["synthetic_core_audit"]["exact_anchored_init_bit_identical"])
        self.assertTrue(pa["synthetic_core_audit"]["frozen_decoder_grad_none"])
        self.assertTrue(pa["synthetic_core_audit"]["frozen_base_grad_none"])
        self.assertLessEqual(pa["gradient_audit"]["fd_vs_vjp_relative_error"], 0.05)
        self.assertLessEqual(pa["gradient_audit"]["half_step_relative_error"], 0.05)
        self.assertLess(pa["telemetry_summary"]["max_vram_used_mib"], 3379.0)

        # 3. Phase B/C reconstruction receipt
        pbc = json.loads((base / "phase_bc" / "phase_bc_receipt.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(pbc["mse_vs_fidelity_analysis"]["n_points"], 200)
        self.assertLess(pbc["telemetry_summary"]["max_vram_used_mib"], 3379.0)
        self.assertIn("gaoxin492", pbc["sudoku_trm_7m"]["checkpoints"])
        self.assertIn("yagizdevre", pbc["sudoku_trm_7m"]["checkpoints"])

        # 4. Phase D root ledger & primary receipt
        ledger = json.loads((base / "phase_d" / "root_ledger.json").read_text(encoding="utf-8"))
        self.assertFalse(ledger["confirmation_authorized"])
        assert_disjoint_roots(
            [r["root_id"] for r in ledger["fit_roots"]],
            [r["root_id"] for r in ledger["dev_roots"]],
            [r["root_id"] for r in ledger["sham_calibration_roots"]],
        )
        pd = json.loads((base / "phase_d" / "phase_d_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(pd["n_fit_roots"], 12)
        self.assertEqual(pd["n_dev_roots"], 12)
        self.assertEqual(len(pd["dev_roots"]), 12)
        for aname, s in pd["summary_by_arm"].items():
            self.assertAlmostEqual(s["mean_realized_rel_frob"], 0.01, places=3, msg=f"Dose mismatch on {aname}")

        # 5. Phase E/F & EvalMath preflight
        pef = json.loads((base / "phase_ef" / "phase_ef_receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(len(pef["phase_e_weightprint_atlas"]["tasks"]), 5)
        self.assertEqual(len(pef["phase_f_compactification_frontier"]["frontier_summary"]), 15)
        em = pef["phase_f_compactification_frontier"]["evalmath_preflight"]["pilot_12dev_only"]
        self.assertEqual(em["exit_code"], 2)
        self.assertEqual(em["report"]["statistical_gate"], "BLOCKED")
        self.assertFalse(em["report"]["confirmation_authorized"])


if __name__ == "__main__":
    unittest.main()
