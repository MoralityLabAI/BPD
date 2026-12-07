import unittest

import numpy as np
import torch

if __package__:
    from .endpoint import state_cycles
    from .protocol import ALLOCATIONS, ARMS, FITS, assess, audit_agrees, physical_edits
else:
    from endpoint import state_cycles
    from protocol import ALLOCATIONS, ARMS, FITS, assess, audit_agrees, physical_edits


class EndpointTests(unittest.TestCase):
    def test_full_and_checkpointed_tied_gradient_against_finite_difference(self):
        one = torch.tensor(1.0, dtype=torch.float64)

        def cycle(high, low, weight):
            for _ in range(6):
                low = 0.4 * low + weight * (high + 0.3)
            return 0.5 * high + weight * low, low

        def objective(w, remat=False):
            h, l = state_cycles(cycle, one, -one, w, 6, remat=remat)
            return (h + 0.2 * l).square()

        w = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
        grad = torch.autograd.grad(objective(w), w)[0]
        remat = torch.autograd.grad(objective(w, remat=True), w)[0]
        h, l = state_cycles(cycle, one, -one, w, 5)
        h, l = cycle(h.detach(), l.detach(), w)
        truncated = torch.autograd.grad((h + 0.2 * l).square(), w)[0]
        finite = (objective(w + 1e-6) - objective(w - 1e-6)) / 2e-6
        torch.testing.assert_close(grad, remat, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(grad, finite, rtol=1e-9, atol=1e-10)
        self.assertGreater(abs(float(grad - truncated)), 0.01)

    def test_projection_and_signed_fp32_delivery(self):
        p, g, dose = np.eye(4)[:, :2], np.array([4., 3., 2., 1.]), 0.01
        edits, norm, proj, angle = physical_edits(p, g, dose)
        self.assertEqual(proj, 5.0)
        self.assertGreater(angle, 0)
        w = np.array([.2, -.3, 1., -.2], dtype=np.float32)
        for arm, slope in (("full_site", -norm), ("enriched", -proj)):
            direction = edits[arm]
            self.assertAlmostEqual(g @ direction, dose * slope)
            for sign in (1, -1):
                delivered = (w + (sign * direction).astype(np.float32)).astype(float) - w
                self.assertLess(abs(np.linalg.norm(delivered) / dose - 1), 0.002)
        self.assertIsNone(physical_edits(p, np.eye(4)[3], dose)[0]["enriched"])
        self.assertIsNone(physical_edits(p, np.zeros(4), dose)[0]["full_site"])
        self.assertTrue(audit_agrees(0, 0.004))
        self.assertFalse(audit_agrees(1, 1.06))

    def test_repair_requires_two_shared_wins_and_no_harm(self):
        roots = [{"id": str(i), "baseline_correct": i >= 6, "baseline_prediction": str(i)} for i in range(14)]
        units = [
            {"fit_seed": seed, "arm": arm, "delivery_passed": True, "zero_parity_passed": True,
             "outcomes": [{"root": str(i), "correct": i >= 6 or (arm == "enriched" and i < 2),
                           "prediction": str(i)} for i in range(14)]}
            for seed in FITS for arm in ARMS
        ]
        audit = dict.fromkeys(FITS, True)
        self.assertTrue(assess(roots, units, audit)["advance_enrichment"])
        units[1]["outcomes"][6]["correct"] = False
        self.assertFalse(assess(roots, units, audit)["advance_enrichment"])
        units[1]["outcomes"][6]["correct"] = True
        units[4]["outcomes"][0]["correct"] = False
        self.assertFalse(assess(roots, units, audit)["advance_enrichment"])
        self.assertEqual(len(assess(roots, units[:-1], audit)["missing"]), 14)
        self.assertEqual(sum(ALLOCATIONS.values()), 32)


if __name__ == "__main__":
    unittest.main()
