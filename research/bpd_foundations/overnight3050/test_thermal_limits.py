import unittest
from research.bpd_foundations.overnight3050.thermal_limits import effective_limit

class ThermalLimitsTest(unittest.TestCase):
    def test_user_and_lower_hardware_limits(self):
        sample='GPU Shutdown Temp : 100 C\nGPU Slowdown Temp : 97 C\nGPU Target Temperature Specification : 87 C\n'
        self.assertEqual(effective_limit(87,sample)[0],87)
        self.assertEqual(effective_limit(82,sample)[0],82)
        self.assertEqual(effective_limit(87,'GPU Slowdown Temp : 84 C\n')[0],84)
    def test_missing_or_unsupported_requested_limit_fails(self):
        for value in (0,88,True):
            with self.assertRaises(ValueError):effective_limit(value,'GPU Shutdown Temp : 100 C\n')
        with self.assertRaises(ValueError):effective_limit(87,'GPU Slowdown Temp : N/A\n')
if __name__=='__main__':unittest.main()
