"""Small structural tests. No previous experiment files or GPU required."""
from itertools import combinations, product
from math import comb
import unittest

import numpy as np

from agreement import FIELDS, N, audit, plan, upper
from alignment import alignment
from bpd_gym import pair_rows
from engine import BUDGETS, EDGES, binary_words, decisions, evaluate, ideal_rate


def example():
    # Every event changes the sign, and a positive pair has equal discrepancies.
    r = np.broadcast_to([0,1], (1,1,8,2)).copy()
    scores = [[1 if e^p in (0,3) else -1 for p in range(4)] for e in range(4)]
    return np.broadcast_to(scores,(1,1,28,4,4)).copy(), r


class Controls(unittest.TestCase):
    def test_known_rule_and_fair_coins(self):
        scores, routes = example()
        rates, plan = evaluate(scores,routes)
        for k, expected in zip(BUDGETS,[.5,.125,18/256],strict=True):
            np.testing.assert_array_equal(rates[k][0,0], [1-expected/2,1,expected])
        np.testing.assert_array_equal(plan[0,0],[1,1,0,0,0,0,0,1,1])
        self.assertEqual(sum(comb(8,d)*ideal_rate(d) for d in range(9)), 18)

    def test_changes_are_events_not_enforced_sign_flips(self):
        h, routes = example()
        routes.fill(1)
        rates, plan = evaluate(h,routes)
        np.testing.assert_array_equal(plan[0,0],np.repeat(rates[8][0,0,1],9))

    def test_direct_lookup_for_two_switches(self):
        # Slow reference from first principles with a mixture of colliding,
        # reversing and preserved signs, unrelated to the ideal rule.
        gen = np.random.default_rng(470)
        scores = gen.standard_normal((1,1,28,4,4))
        routes = gen.integers(0,2,(1,1,8,2))
        _, plan = evaluate(scores,routes)
        total = 0
        for p in product((0,1), repeat=8):
            y = [routes[0,0,i,e] for i,e in enumerate(p)]
            for switches in combinations(range(8), 2):
                e = [v ^ int(i in switches) for i,v in enumerate(p)]
                count = sum(scores[0,0,t,2*e[i]+e[j],2*y[i]+y[j]]>0 for t,(i,j) in enumerate(EDGES))
                total += count >= 21
        self.assertAlmostEqual(total/(256*28), plan[0,0,2])

    def test_thresholds_and_ties(self):
        np.testing.assert_array_equal(decisions(np.array([0,1,2]),2),[0,.5,1])
        np.testing.assert_array_equal(decisions(np.array([8,9,10]),4),[0,1,1])
        np.testing.assert_array_equal(decisions(np.array([41,42]),8),[0,1])
        for k in BUDGETS:
            self.assertEqual(len(set(map(tuple,binary_words(k)))),2**k)

    def test_indexing_and_feature_contract(self):
        a = np.arange(2*64*2*32).reshape(2,64,2,32)
        b = (-1-np.arange(64*2*32)).reshape(64,2,32)
        cases = [(0,1,0,1,0),(1,7,27,3,1),(1,5,21,2,3),(0,3,9,0,2)]
        p = np.ravel_multi_index(np.array(cases).T,(2,8,28,4,4))
        x = pair_rows(a,b,p)
        self.assertEqual(x.shape,(4,2,2,32))
        for row,(f,g,t,e,q) in zip(x,cases,strict=True):
            i,j = [g*8+u for u in EDGES[t]]
            np.testing.assert_array_equal(row,[[a[f,i,e//2],b[i,q//2]],[a[f,j,e%2],b[j,q%2]]])

    def test_alignment_is_all_ones_matrix(self):
        x = np.random.default_rng(38).standard_normal((20,2,2,32))
        u = x[:,0]*x[:,1]
        direct = ((u[:,0] @ np.ones((32,32)))*u[:,1]).sum(axis=-1)
        np.testing.assert_allclose(direct,alignment(x,np.zeros((2,32)),np.ones((2,32))),atol=1e-12)

    def test_all_zero_monitor_does_not_pass_long_windows(self):
        scores,r = example()
        rates,curve = evaluate(scores*0,r)
        np.testing.assert_array_equal(rates[2][0,0],[.5,.5,.5])
        np.testing.assert_array_equal(rates[8][0,0],[.5,0,0])
        self.assertTrue((curve==0).all())

    def test_reject_invalid_rows(self):
        h,r = example()
        with self.assertRaises(ValueError):
            evaluate(h,r+2)
        with self.assertRaises(ValueError):
            evaluate(np.full_like(h,np.nan,dtype=float),r)


class ProposedReplication(unittest.TestCase):
    def test_bound(self):
        self.assertEqual(plan()["maximum_disagreements"],1)
        self.assertAlmostEqual(upper(0),1-.05**(1/N))
        self.assertLess(upper(1),.01)
        self.assertGreater(upper(2),.01)
        self.assertEqual(upper(N),1)

    def test_count_fit_once_even_if_both_arms_change(self):
        rows = [dict(zip(FIELDS,(str(i),"public window","1","1","0","0"),strict=True))
                for i in range(N)]
        rows[0].update(simple_live="0",simple_fair="1")
        self.assertEqual(audit(rows)["disagreements"],1)
        rows[1]["fit"]="0"
        with self.assertRaises(ValueError):
            audit(rows)


if __name__=="__main__":
    unittest.main()
