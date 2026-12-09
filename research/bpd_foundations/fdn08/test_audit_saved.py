"""Synthetic metric tests. No historical raw inputs or native model execution."""
import unittest
import numpy as np
from research.bpd_foundations.fdn08.audit_saved import (
    GROUPS, RESET, REV, first_break, labels, roster, score)

class AuditTests(unittest.TestCase):
    def test_algebra(self):
        self.assertEqual(sorted(map(len,GROUPS.values())),[3,3,7,7])
        self.assertEqual((len(REV),len(RESET),len(roster(3))),(6,14,128))

    def test_fidelity_distinct_from_task(self):
        t=np.array([1,2,3,4,5,6])
        target=labels(np.array([0,1]),t)
        donor=target.copy()
        donor[0,0]=8
        logits=np.eye(11)[donor]
        a=score(logits,target,donor,target,t)
        self.assertEqual((a["fidelity_full"],a["full"],a["competent_pairs"]),(2,1,1))
        self.assertEqual(a["nonbit"][0],1)
        self.assertEqual(a["first_algebra_break"][0],1)
        self.assertEqual(a["first_fidelity_break"][20],2)
        self.assertEqual(sum(a["equivalent_group_disagreement"].values()),1)

    def test_wrong_bit_reset_corruption(self):
        t=np.array([1,2,3,4,5,6])
        target=labels(np.array([0,1]),t)
        pred=target.copy()
        j=RESET[0]
        pred[0,j]=3-target[0,j]
        a=score(np.eye(11)[pred],target,target,target,t)
        self.assertEqual(a["wrong_bit"][j],1)
        self.assertEqual(a["reset_corrupted"],1)
        self.assertEqual(a["fidelity_full"],1)
        self.assertEqual(sum(a["first_fidelity_break"]),2)

    def test_invalid_logits(self):
        t=np.array([1,2,3,4,5,6])
        target=labels(np.array([0]),t)
        bad=np.eye(11)[target]; bad[0,0,0]=np.nan
        with self.assertRaises(ValueError):
            score(bad,target,target,target,t)

if __name__=="__main__":
    unittest.main()
