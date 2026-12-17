import unittest
import numpy as np
from contract import Registry


class ContractTests(unittest.TestCase):
    def setUp(self):
        # 0 resets to state 0; 1 unverified; 2 resets to state 1.
        self.reg=Registry('v1',[[1,3,2],[1,3,2]],[0,1],0)

    def test_recovery_and_conflict(self):
        called=[]
        def fallback(x):
            called.extend(x.tolist());return [1]*len(x),[.95]*len(x)
        a=self.reg.route([[1,0],[1],[1,2],[]],'v1',fallback)
        self.assertEqual([x.status for x in a],['certified','neural','certified','certified'])
        self.assertEqual([x.value for x in a],[0,1,1,0]);self.assertEqual(called,[[1]])

    def test_stale_version_never_calls_fallback(self):
        def forbidden(x):raise AssertionError('fallback called')
        self.assertEqual(self.reg.route([[0]],'v2',forbidden)[0].status,'version_mismatch')

    def test_unregistered_symbol(self):
        self.assertEqual(self.reg.route([[3],[-1]],'v1')[0].status,'unregistered_symbol')

    def test_abstention(self):
        self.assertEqual(self.reg.route([[1]],'v1')[0].status,'abstained')
        x=self.reg.route([[1]],'v1',lambda _:([0],[.8]))[0]
        self.assertEqual(x.status,'abstained');self.assertIsNone(x.value)

    def test_bad_fallback(self):
        with self.assertRaises(ValueError):self.reg.route([[1]],'v1',lambda _:([0],[float('nan')]))

    def test_digest_tracks_contract(self):
        other=Registry('v1',[[1,3,2],[1,3,2]],[1,0],0)
        self.assertNotEqual(self.reg.route([[0]],'v1')[0].registry_sha256,other.route([[0]],'v1')[0].registry_sha256)

    def test_defensive_copy(self):
        allowed=np.array([[1,3,2],[1,3,2]]);r=Registry('v1',allowed,[0,1],0);allowed[:]=2
        self.assertEqual(r.route([[0]],'v1')[0].value,0)

if __name__=='__main__':unittest.main()
