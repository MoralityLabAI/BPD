"""Structural regression tests, runnable with stdlib unittest."""
import unittest
from gym import N, graph_hash, gold, inverse_trace, sample, score, split_ok, trace


class GymTests(unittest.TestCase):
    def test_exact_and_disjoint(self):
        seen=set()
        for split in ('train','dev','depth_dev'):
            cases=sample(21,split,12,seen)
            for c in cases:
                g=c['graph']; y=gold(c)
                self.assertEqual(inverse_trace(g,y['answer']),trace(g,c['start']))
                self.assertEqual(y['causal_answer'],y['patched_answer'])
                self.assertEqual(y['answer'],y['nuisance_answer'])
                self.assertNotEqual(y['answer'],y['causal_answer'])
                for field in ('graph','causal','nuisance'):
                    self.assertTrue(split_ok(c[field],split))
                    self.assertTrue(all(sorted(p)==list(range(N)) for p in c[field]))
                for field in ('causal','nuisance'):
                    self.assertEqual(sum(a!=b for p,q in zip(g,c[field]) for a,b in zip(p,q)),2)
            result=score(cases,{c['id']:gold(c) for c in cases})
            for key in ('exact','trace_exact','causal_both','nuisance_both','causal_change','patch_exact'):
                self.assertEqual(result[key],12)
            for key in ('nuisance_change','recovery','corruption'):
                self.assertEqual(result[key],0)
        self.assertEqual(len(seen),108)
    def test_reject_invalid(self):
        c=sample(1,'train',1); p={c[0]['id']:gold(c[0])}
        with self.assertRaises(ValueError): score(c,{})
        p[c[0]['id']]['answer']=True
        with self.assertRaises(ValueError): score(c,p)
        with self.assertRaises(ValueError): sample(1,'confirmation',1)
    def test_determinism(self):
        self.assertEqual(sample(91,'dev',4),sample(91,'dev',4))
        self.assertEqual(graph_hash([[0,1]]),graph_hash(((0,1),)))


if __name__=='__main__': unittest.main()
