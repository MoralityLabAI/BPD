import unittest
import torch
from .monitor_root import hadamard
from .monitor_analysis import wilson


class MonitorTest(unittest.TestCase):
    def test_hadamard_is_orthonormal_and_power_of_two(self):
        for n in (1,2,8,32):
            h=hadamard(n)
            torch.testing.assert_close(h.T@h,torch.eye(n),atol=1e-6,rtol=0)
        with self.assertRaises(ValueError):
            hadamard(3)

    def test_wilson_edge_cases(self):
        zero=wilson(0,8); all_hits=wilson(8,8)
        self.assertAlmostEqual(zero[0],0.)
        self.assertAlmostEqual(zero[1],1-all_hits[0])
        self.assertAlmostEqual(all_hits[1],1.)
        with self.assertRaises(ValueError):
            wilson(0,0)


if __name__=='__main__':unittest.main()
