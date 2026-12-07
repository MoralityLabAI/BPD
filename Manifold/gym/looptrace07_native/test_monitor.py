import unittest
import torch
from .monitor_root import hadamard


class MonitorTest(unittest.TestCase):
    def test_hadamard_is_orthonormal_and_power_of_two(self):
        for n in (1,2,8,32):
            h=hadamard(n)
            torch.testing.assert_close(h.T@h,torch.eye(n),atol=1e-6,rtol=0)
        with self.assertRaises(ValueError):
            hadamard(3)


if __name__=='__main__':unittest.main()
