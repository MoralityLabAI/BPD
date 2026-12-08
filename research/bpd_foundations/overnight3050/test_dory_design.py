import unittest
from research.bpd_foundations.fdn03.causal import roster
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.overnight3050.dory_design import FIT_ROOTS,DEV_ROOTS,FIT_INDICES,DEV_INDICES,opposite

class DoryDesignTest(unittest.TestCase):
    def test_opposite_initial_bit_preserves_prefix(self):
        fit=roster(1)+roster(2); dev=roster(3)
        for group,rows,indices in [('fit',fit,FIT_INDICES),('dev',dev,DEV_INDICES)]:
            self.assertEqual(len(indices),16)
            for i in indices:
                j=opposite(i,group)
                self.assertEqual(opposite(j,group),i)
                self.assertEqual(rows[i][1],rows[j][1])
                self.assertNotEqual(rows[i][0],rows[j][0])
    def test_root_separation_and_capacity(self):
        self.assertEqual(len(FIT_ROOTS),4);self.assertEqual(len(DEV_ROOTS),12)
        self.assertFalse(set(FIT_ROOTS)&set(DEV_ROOTS))
        self.assertEqual(sum(p.numel() for p in Lens().parameters()),532)
if __name__=='__main__': unittest.main()
