"""Check the reversible state chord and the lesion-specific correction ledger."""

import unittest

import torch

from research.bpd_foundations.wemm_theta01 import run_gsf_lesion as m


class GsfLesionTests(unittest.TestCase):
    def test_positive_inverse_uses_the_same_state_chord(self):
        clean = torch.tensor([[3.0, 4.0, 0.0], [0.0, -4.0, 3.0]])
        direction = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
        dose = 0.25 * clean.double().norm(dim=-1)
        damaged = m.gsf.spherical_write(clean, direction, dose)
        restored = m.gsf.spherical_write(damaged, clean - damaged, dose)
        torch.testing.assert_close(restored, clean, atol=1e-6, rtol=0)
        m.site_checks(clean, damaged, dose)
        m.site_checks(damaged, restored, dose)

    def test_recovery_and_corruption_depend_on_lesioned_clean_cases(self):
        yes, no = [1.0, -1.0], [-1.0, 1.0]
        clean = torch.tensor([yes, yes, no])[:, None, None]
        damaged = torch.tensor([no, yes, no])[:, None, None]
        repaired = torch.tensor([yes, no, yes])[:, None, None]
        out = m.outcomes(repaired, clean, damaged, torch.zeros(3, dtype=torch.long))
        self.assertEqual(out["recovered_lesion_errors"], 1)
        self.assertEqual(out["corrupted_surviving_clean"], 1)
        self.assertEqual(out["improved_initially_wrong_vs_lesion"], 1)
        self.assertEqual(out["retained_initially_correct"], 1)


if __name__ == "__main__":
    unittest.main()
