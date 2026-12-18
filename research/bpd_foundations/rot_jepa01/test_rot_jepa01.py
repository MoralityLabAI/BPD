"""Unit tests for BPD-ROT-JEPA-01 unary contract, damped rotation blocks, geometry, feasibility, and controls."""
from __future__ import annotations

import hashlib
import math
import unittest
from pathlib import Path

import torch

torch.set_num_threads(1)

from research.bpd_foundations.rot_jepa01.predictors import (
    DampedRotPredictor,
    RealLowRankPredictor,
    TokenEquivRealPredictor,
    TokenEquivRotPredictor,
    count_parameters,
    fit_predictor,
    make_derangement,
)
from research.bpd_foundations.rot_jepa01.unary_env import (
    RESET,
    REV,
    WORDS,
    apply_l_edit_strict,
    labels,
    outcome_counts,
    train_frozen_trm,
)


class RotJepa01Tests(unittest.TestCase):
    def test_fdn07_unary_contract(self):
        self.assertEqual(len(WORDS), 20)
        self.assertEqual(len(REV), 6)
        self.assertEqual(len(RESET), 14)
        tokens = torch.arange(6)
        a = labels(torch.tensor([0, 1]), tokens)
        b = labels(torch.tensor([1, 0]), tokens)
        self.assertTrue(torch.equal(a[:, RESET], b[:, RESET]))
        self.assertTrue((a[:, REV] != b[:, REV]).all())

    def test_damped_rotation_equals_complex_multiplication_and_semigroup(self):
        rot = DampedRotPredictor(dim=8, blocks=2, init_scale=0.8, seed=7)
        with torch.no_grad():
            rot.raw_gamma.copy_(torch.tensor([0.2, 0.7]))
            rot.freq.copy_(torch.tensor([0.125, 0.5]))
        # Semigroup property: core(k1) @ core(k2) == core(k1 + k2)
        c1 = rot.core_matrix(1)
        c2 = rot.core_matrix(2)
        c3 = rot.core_matrix(3)
        self.assertTrue(torch.allclose(c1 @ c2, c3, atol=1e-6))
        # Exact match with complex exp((-gamma + 2*pi*i*f)*k) * (z0 + i z1)
        gamma = torch.nn.functional.softplus(rot.raw_gamma)
        z = torch.tensor([[1.3, -0.7, 0.5, 2.1]])
        k = 3
        y_real = z @ rot.core_matrix(k).T
        z_c = torch.complex(z[:, 0::2], z[:, 1::2])
        mult = torch.exp((-gamma + 1j * 2.0 * math.pi * rot.freq) * k)
        y_c = z_c * mult
        y_from_c = torch.stack([y_c.real, y_c.imag], dim=-1).reshape_as(y_real)
        self.assertTrue(torch.allclose(y_real, y_from_c, atol=1e-6))
        # Non-expansive damping
        self.assertTrue((gamma > 0).all())
        self.assertLessEqual(float(torch.linalg.matrix_norm(c1.detach(), ord=2)), 1.0)

    def test_step0_equivalence_param_counts_and_nonzero_freq_grad(self):
        rot = DampedRotPredictor(dim=64, blocks=4, init_scale=0.8, seed=42)
        real = RealLowRankPredictor(dim=64, rank=8, init_scale=0.8, seed=42)
        self.assertEqual(count_parameters(rot), 1032)
        self.assertEqual(count_parameters(real), 1088)
        x = torch.randn(16, 64)
        for k in (1, 2, 3):
            self.assertTrue(torch.allclose(rot(x, k), real(x, k), atol=1e-6))
        # Ensure freq=0 still gets non-zero gradient!
        y = torch.randn(16, 64)
        loss = torch.nn.functional.mse_loss(rot(x, 1), y)
        loss.backward()
        self.assertGreater(float(rot.freq.grad.abs().sum()), 0.0)
        self.assertGreater(float(rot.raw_gamma.grad.abs().sum()), 0.0)

    def test_token_equivariant_channel_gauge_invariance(self):
        torch.manual_seed(11)
        # Random orthogonal matrix Q in O(32)
        q, _ = torch.linalg.qr(torch.randn(32, 32))
        x = torch.randn(5, 2, 32)
        qx = x @ q.T
        for mdl in (TokenEquivRotPredictor(0.8), TokenEquivRealPredictor(0.8)):
            with torch.no_grad():
                if isinstance(mdl, TokenEquivRotPredictor):
                    mdl.freq.fill_(0.23)
                else:
                    mdl.A.copy_(torch.tensor([[0.6, -0.5], [0.4, 0.7]]))
            y1 = mdl(x.reshape(5, 64), 3).reshape(5, 2, 32) @ q.T
            y2 = mdl(qx.reshape(5, 64), 3).reshape(5, 2, 32)
            self.assertTrue(torch.allclose(y1, y2, atol=1e-5))

    def test_strict_geometry_and_infeasible_proposals_counted_as_failures(self):
        torch.manual_seed(29)
        l = torch.randn(4, 2, 32, dtype=torch.float64)
        d = torch.randn(4, 2, 32, dtype=torch.float64)
        # Row 1: exact zero proposal; Row 2: collinear proposal; Row 3: NaN proposal
        d[1] = 0.0
        d[2] = 3.5 * l[2]
        d[3, 0, 0] = float("nan")
        el, feas = apply_l_edit_strict(l, d)
        self.assertEqual(feas.tolist(), [True, False, False, False])
        # Feasible row 0 must preserve radius and exact 90-deg chord sqrt(2)*||L||
        r0 = l[0].norm(dim=-1)
        self.assertTrue(torch.allclose(el[0].norm(dim=-1), r0, atol=1e-12))
        self.assertTrue(torch.allclose((el[0] - l[0]).norm(dim=-1), math.sqrt(2.0) * r0, atol=1e-12))
        self.assertTrue(torch.allclose((el[0] * l[0]).sum(dim=-1), torch.zeros_like(r0), atol=1e-12))
        # Infeasible rows must count as 0 hits even if logits match target!
        target = torch.zeros(4, 20, dtype=torch.long)
        perfect_logits = torch.nn.functional.one_hot(target, 11).float() * 10.0
        out = outcome_counts(perfect_logits, target, feas)
        self.assertEqual(out["feasible_count"], 1)
        self.assertEqual(out["infeasible_count"], 3)
        self.assertEqual(out["rev_all"], 1)
        self.assertEqual(out["full"], 1)

    def test_synthetic_rotation_extrapolation_and_wrong_clock_separation(self):
        torch.manual_seed(123)
        # Synthetic pure damped rotation at f=0.25 (90 deg/step), gamma=0.1, embedded in 64D
        q, _ = torch.linalg.qr(torch.randn(64, 4))
        theta_step = 2.0 * math.pi * 0.25
        c, s = math.cos(theta_step) * math.exp(-0.1), math.sin(theta_step) * math.exp(-0.1)
        r2 = torch.tensor([[c, -s], [s, c]])
        core = torch.block_diag(r2, r2)
        x = torch.randn(48, 64)
        z0 = x @ q
        y1 = (z0 @ core.T) @ q.T
        y2 = (z0 @ (core @ core).T) @ q.T
        y3 = (z0 @ (core @ core @ core).T) @ q.T

        p_rot = DampedRotPredictor(dim=64, blocks=2, init_scale=0.8, seed=1)
        p_wc = DampedRotPredictor(dim=64, blocks=2, init_scale=0.8, seed=1)
        fit_predictor(p_rot, {1: (x, y1), 2: (x, y2)}, steps=300, lr=0.03, weight_decay=1e-4)
        fit_predictor(p_wc, {1: (x, y2), 2: (x, y1)}, steps=300, lr=0.03, weight_decay=1e-4)
        with torch.no_grad():
            cos_rot_k3 = float(torch.nn.functional.cosine_similarity(p_rot(x, 3), y3, dim=-1).mean())
            cos_wc_k3 = float(torch.nn.functional.cosine_similarity(p_wc(x, 3), y3, dim=-1).mean())
        self.assertGreater(cos_rot_k3, 0.98)
        self.assertLess(cos_wc_k3, 0.5)

    def test_frozen_trm_receives_zero_gradients_and_derangement_valid(self):
        m, _, _, _ = train_frozen_trm(seed=1261399, teacher_steps=2, prefix_len=2)
        self.assertTrue(all(not p.requires_grad for p in m.parameters()))
        d = make_derangement(64, 70001)
        self.assertEqual(sorted(d), list(range(64)))
        self.assertTrue(all(d[i] != i for i in range(64)))

    def test_vendored_evalmath_exact_git_blob(self):
        p = Path(__file__).resolve().parent / "vendor" / "evalmath_preflight.py"
        raw = p.read_bytes()
        git_blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        self.assertEqual(git_blob, "bc45006d675378ab963aae42dd3270939e25e150")
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602",
        )


if __name__ == "__main__":
    unittest.main()
