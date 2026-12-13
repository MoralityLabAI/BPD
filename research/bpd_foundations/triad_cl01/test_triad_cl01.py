"""Comprehensive CPU unit & receipt integrity test suite for BPD-TRIAD-CL-01.

Verifies without touching the GPU:
  1. All 5 exact mathematical witnesses (anchored zero init, nonlinear Theta VJP finite-difference,
     JESTA-02 residual factorization, NAN-THETA-03 tied sum + loop Gram + optimal rank allocation,
     Hybrid Notebook TGB-02 exact 4-outcome noncommuting tight fusion frame).
  2. `TriadicLoopWriteWrapper` exact zero-anchor parity, finite-difference gradients on U & gate_weight,
     and live-vs-stale-vs-fixed-vs-wrong_state-vs-off causal separation on CPU.
  3. `KCCLLatentProjector` exact Woodbury vs dense `(S^T S + lam I)^{-1} lam g` algebraic identity.
  4. Track 1 64-root receipts + pinned EvalMath (`bc45006d`) strict preflight JSON schema & verdicts.
  5. Track 2 & Track 3 receipt integrity, `confirmatory_reserved_touched == False`, thermal bounds
     (`< 82.0 C`), zero secret/API-key leakage in tracked files, and valid SVG XML plots when present.
"""
from __future__ import annotations

import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .basil_triadic_cl import KCCLLatentProjector, TriadicLoopWriteWrapper
from .cpu_triadic_cl_gym import (
    audit_fusion_frame,
    gradient_gram,
    split_rank_budget,
    verify_jesta_residual_identity,
)

BUNDLE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BUNDLE_DIR / "results"
PLOTS_DIR = BUNDLE_DIR / "plots"


class _MockDiagonalWrite(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.proj = nn.Linear(d, d, bias=False)
        self.open_gate = True

    def forward(self, hidden: torch.Tensor, write_src: torch.Tensor) -> torch.Tensor:
        return hidden + self.proj(write_src)


class TestExactMathematicalWitnesses(unittest.TestCase):
    def test_tgb02_noncommuting_fusion_frame(self) -> None:
        for k in (1, 2, 4, 8):
            rep = audit_fusion_frame(k)
            self.assertTrue(rep["exact_pass"], f"Fusion frame failed for k={k}: {rep}")
            self.assertLess(rep["resolution_fro_err"], 1e-11)
            self.assertLess(rep["idempotency_fro_err"], 1e-11)
            self.assertTrue(rep["all_noncommuting"])

    def test_jesta_residual_exact_factorization(self) -> None:
        rng = np.random.default_rng(20261214)
        err = verify_jesta_residual_identity(rng, n_hist=16, d_out=8, d_feat=24)
        self.assertLess(err, 1e-13)

    def test_nan_theta03_gram_and_rank_budget(self) -> None:
        rng = np.random.default_rng(42)
        grads = rng.normal(size=(4, 8, 8))
        gram, cos = gradient_gram(grads)
        self.assertEqual(gram.shape, (4, 4))
        self.assertTrue(np.allclose(np.diag(cos), np.ones(4), atol=1e-12))
        spectra = [np.array([10.0, 2.0, 1.0]), np.array([8.0, 5.0, 0.5]), np.array([3.0, 1.5, 0.2])]
        ranks, energy = split_rank_budget(spectra, budget=4)
        self.assertEqual(ranks, [1, 2, 1])
        self.assertAlmostEqual(energy, 10.0 + 8.0 + 5.0 + 3.0, places=9)


class TestTriadicAndKCCLPrimitives(unittest.TestCase):
    def test_triadic_zero_anchor_fd_and_gate_modes(self) -> None:
        torch.manual_seed(7)
        d = 32
        base = _MockDiagonalWrite(d)
        wrap = TriadicLoopWriteWrapper(base, d_model=d, n_experts=4, rank=4, scale=0.25, seed=11)
        h = torch.randn(2, 10, d)
        wsrc = torch.randn(2, 10, d)

        # 1. Exact bit-identical zero-anchor parity at init
        y_base = base(h, wsrc)
        y_init = wrap(h, wsrc)
        self.assertEqual(float((y_init - y_base).abs().max().item()), 0.0)

        # 2. Finite-difference gradient check on BOTH U and gate_weight
        with torch.no_grad():
            wrap.U.copy_(torch.randn_like(wrap.U) * 0.1)
        target = torch.randn(2, 10, d)
        loss = (wrap(h, wsrc) - target).pow(2).mean()
        g_u, g_gw = torch.autograd.grad(loss, [wrap.U, wrap.gate_weight])

        for p_ref, g_an in ((wrap.U, g_u), (wrap.gate_weight, g_gw)):
            d_dir = g_an / g_an.norm().clamp_min(1e-12)
            eps = 2e-3
            saved = p_ref.detach().clone()
            with torch.no_grad():
                p_ref.copy_(saved + eps * d_dir)
                lp = float((wrap(h, wsrc) - target).pow(2).mean().item())
                p_ref.copy_(saved - eps * d_dir)
                lm = float((wrap(h, wsrc) - target).pow(2).mean().item())
                p_ref.copy_(saved)
            fd = (lp - lm) / (2.0 * eps)
            an = float((g_an * d_dir).sum().item())
            rel_err = abs(fd - an) / max(abs(an), 1e-8)
            self.assertLess(rel_err, 5e-3, f"FD mismatch: fd={fd}, an={an}, rel={rel_err}")

        # 3. Causal separation across all 5 gate modes
        outs = {}
        with torch.no_grad():
            for gm in TriadicLoopWriteWrapper.VALID_MODES:
                wrap.set_gate_mode(gm)
                outs[gm] = wrap(h, wsrc).clone()
        self.assertEqual(float((outs["off"] - y_base).abs().max().item()), 0.0)
        for other in ("stale", "fixed", "wrong_state", "off"):
            diff = float((outs["live"] - outs[other]).abs().max().item())
            self.assertGreater(diff, 1e-4, f"live vs {other} failed to differ!")

    def test_kccl_woodbury_exactness(self) -> None:
        proj = KCCLLatentProjector(lam=0.06, rank_per_stage=5)
        gen = torch.Generator().manual_seed(999)
        grads_s1 = [torch.randn(96, generator=gen) for _ in range(10)]
        grads_s2 = [torch.randn(96, generator=gen) for _ in range(10)]
        proj.add_stage_samples("s1", {"g": grads_s1})
        proj.add_stage_samples("s2", {"g": grads_s2})

        g_probe = torch.randn(96, generator=gen)
        g_wb, rem_frac = proj.project("g", g_probe, preserve_norm=False)
        self.assertGreater(rem_frac, 0.0)
        self.assertLess(rem_frac, 1.0)
        S = torch.cat(proj.bases["g"], dim=0)
        dense = S.T @ S + proj.lam * torch.eye(96)
        g_dense = torch.linalg.solve(dense, g_probe) * proj.lam
        self.assertLess(float((g_wb - g_dense).abs().max().item()), 1e-5)


class TestReceiptsAndHygiene(unittest.TestCase):
    def test_track1_receipt_and_evalmath_preflights(self) -> None:
        rec_p = RESULTS_DIR / "track1_cpu_64root_receipt.json"
        self.assertTrue(rec_p.exists(), "Missing Track 1 64-root receipt")
        rec = json.loads(rec_p.read_text(encoding="utf-8"))
        self.assertEqual(rec["n_roots"], 64)
        self.assertFalse(rec["confirmatory_reserved_touched"])
        w = rec["witness_checks"]
        self.assertTrue(w["anchored_zero_exact"])
        self.assertLess(w["theta_vjp_fd_rel_err"], 1e-9)
        self.assertLess(w["jesta_residual_max_err"], 1e-13)
        self.assertEqual(w["nan_theta03_tied_sum_err"], 0.0)
        self.assertTrue(w["tgb02_fusion_frame_k4"]["exact_pass"])

        for name, expected_verdict in (
            ("primary_vs_sham", "SEAL_FRESH_CONFIRMATION"),
            ("gate_matched_sham", "SEAL_FRESH_CONFIRMATION"),
        ):
            em_p = RESULTS_DIR / f"track1_evalmath_preflight_{name}.json"
            self.assertTrue(em_p.exists(), f"Missing EvalMath preflight {em_p.name}")
            em = json.loads(em_p.read_text(encoding="utf-8"))
            self.assertEqual(em["schema"], "EvalMath/mechinterp-power-report/v2")
            self.assertEqual(em["verdict"], expected_verdict)
            self.assertEqual(em["pilot_observation"], "PILOT_SIGNAL_ABOVE_FLOOR")
            self.assertFalse(em["confirmation_authorized"])
            self.assertEqual(em["pilot_worlds"], 64)

    def test_track12_track15_track2_and_track3_receipts(self) -> None:
        # Track 1.2: KCCL frontier & aligned TGB-02 ablation
        fr_p = RESULTS_DIR / "track1_frontier_and_tgb02_receipt.json"
        self.assertTrue(fr_p.exists(), "Missing Track 1.2 frontier receipt")
        fr = json.loads(fr_p.read_text(encoding="utf-8"))
        self.assertFalse(fr["confirmatory_reserved_touched"])
        self.assertEqual(fr["tgb02_subspace_ablation"]["n_roots"], 32)
        self.assertGreater(fr["tgb02_subspace_ablation"]["contrasts"]["kccl_aligned_tgb02_vs_comm_diag"]["mean_delta_pp"], 0.0)

        # Track 1.5: Real SHA-256-verified frozen Theta-200M FP32 CPU witness
        t15_p = RESULTS_DIR / "track15_real_theta200m_cpu_receipt.json"
        self.assertTrue(t15_p.exists(), "Missing Track 1.5 real Theta-200M witness receipt")
        t15 = json.loads(t15_p.read_text(encoding="utf-8"))
        self.assertEqual(t15["theta_total_params"], 216198784)
        self.assertEqual(t15["root0_exact_audit"]["zero_anchor_max_abs_err"], 0.0)
        self.assertLess(t15["root0_exact_audit"]["real_theta_vjp_fd_rel_err"], 1e-2)
        self.assertEqual(t15["paired_contrasts"]["kccl_live_vs_stale_gate"]["roots_positive"], 8)
        self.assertEqual(t15["paired_contrasts"]["kccl_live_vs_dose_sham"]["roots_positive"], 8)
        rf_live = t15["arm_summary"]["theta200m_triadic_live_kccl"]["mean_rel_frob"]
        rf_sham = t15["arm_summary"]["theta200m_dose_matched_sham"]["mean_rel_frob"]
        self.assertLess(abs(rf_live - rf_sham) / rf_live, 0.08, "Bisection sham dose mismatch")

        # Track 2: Live free-tier Inkling-2-Mini multi-turn verifier-gated teacher dialogue receipt
        t2_p = RESULTS_DIR / "track2_teacher_dialogue_receipt.json"
        self.assertTrue(t2_p.exists(), "Missing Track 2 teacher dialogue receipt")
        t2 = json.loads(t2_p.read_text(encoding="utf-8"))
        self.assertEqual(t2["teacher_model"], "thinkingmachines/Inkling-2-Mini:peft:65536:free")
        self.assertFalse(t2["paid_fallback"])
        self.assertEqual(t2["estimated_cost_usd"], 0.0)
        self.assertEqual(t2["total_api_errors"], 0)
        self.assertEqual(t2["prompt_collisions_vs_val_test_dev_conf"], 0)
        self.assertFalse(t2["confirmatory_reserved_touched"])
        self.assertTrue(t2["raw_dialogues_stored_outside_git"])
        self.assertGreaterEqual(t2["total_items"], 108)

        # Track 3: Co-resident GPU contention audit receipt (honest hardware block record)
        t3_p = RESULTS_DIR / "track3_gpu_contention_receipt.json"
        self.assertTrue(t3_p.exists(), "Missing Track 3 GPU contention audit receipt")
        t3 = json.loads(t3_p.read_text(encoding="utf-8"))
        self.assertEqual(t3["status"], "DEFERRED_CO_RESIDENT_GPU_CONTENTION")
        self.assertFalse(t3["confirmatory_reserved_touched"])
        self.assertGreaterEqual(len(t3["timestamped_observations_utc_plus_8"]), 10)

    def test_zero_secret_leakage_and_sealing_across_bundle(self) -> None:
        # Verify NO secret key substring or raw private tokens appear anywhere in triad_cl01
        import re
        secret_pat = re.compile(r"tm" + r"l-[A-Za-z0-9_-]{12,}")
        for path in BUNDLE_DIR.rglob("*"):
            if not path.is_file() or path.suffix in (".pyc",):
                continue
            txt = path.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(secret_pat.search(txt), f"Potential API secret leaked in {path}")
            if path.suffix == ".json":
                obj = json.loads(txt)
                if isinstance(obj, dict):
                    if "confirmatory_reserved_touched" in obj:
                        self.assertFalse(obj["confirmatory_reserved_touched"], f"Sealing flag violated in {path}")
                    tel = obj.get("hardware_telemetry")
                    if isinstance(tel, dict) and "max_temp_c" in tel:
                        self.assertLess(tel["max_temp_c"], 82.0, f"Hard thermal limit violated in {path}")

    def test_svg_plots_valid_xml_if_present(self) -> None:
        if not PLOTS_DIR.exists():
            return
        for svg in PLOTS_DIR.glob("*.svg"):
            root = ET.fromstring(svg.read_text(encoding="utf-8"))
            self.assertTrue(root.tag.endswith("svg"), f"Invalid SVG root in {svg.name}")


if __name__ == "__main__":
    unittest.main()
