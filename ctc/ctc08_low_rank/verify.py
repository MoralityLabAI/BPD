"""Audit development receipts; run after generating the three paired replays."""
import hashlib
import json
from pathlib import Path
import unittest
import numpy as np
import experiment
import amortized
import stress

HERE = Path(__file__).parent


def scrub(x):
    if isinstance(x, dict):
        return {k: scrub(v) for k, v in x.items() if k not in ('ns', 'setup_ns')}
    if isinstance(x, list):
        return [scrub(v) for v in x]
    return x


def load(name):
    return json.loads((HERE / name).read_text())


def digest(x):
    return hashlib.sha256(json.dumps(scrub(x), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class Audit(unittest.TestCase):
    def test_replay(self):
        for prefix in ('', 'amortized_', 'stress_'):
            with self.subTest(prefix=prefix):
                self.assertEqual(digest(load(prefix+'results.json')), digest(load(prefix+'replay.json')))

    def test_single_query(self):
        rows = load('results.json')
        self.assertEqual(len(rows), 36)
        self.assertEqual(len({r['seed'] for r in rows}), 36)
        for r in rows:
            self.assertEqual(len(r['arms']), 6)
            self.assertEqual(r['arms']['learned']['recovered'], r['rank'])
            for arm in r['arms'].values():
                self.assertTrue(arm['covered'])
                self.assertLessEqual(arm['forward']+arm['jvp'], experiment.BUDGET)
                if arm['certified']:
                    self.assertTrue(arm['accurate'])

    def test_amortized_budgets_and_bounds(self):
        for file in ('amortized_results.json', 'stress_results.json'):
            rows = load(file)
            self.assertEqual(len(rows), 36)
            self.assertEqual(len({r['seed'] for r in rows}), 36)
            for r in rows:
                self.assertEqual(len(r['arms']), 6)
                for arm in r['arms'].values():
                    self.assertLessEqual(arm['setup_forward']+arm['setup_jvp'], experiment.BUDGET)
                    self.assertEqual(len(arm['tasks']), amortized.TASKS)
                    for t in arm['tasks']:
                        self.assertTrue(t['covered'])
                        self.assertLessEqual(t['calls'], experiment.BUDGET)
                        if t['certified']:
                            self.assertTrue(t['accurate'])

    def test_contraction_contract(self):
        for gap in (.1, .01, .001):
            for rank in (1, 3, 6):
                A,b,U,gamma,w,J,L=experiment.world(gap,rank,'diffuse',0)
                self.assertLessEqual(np.linalg.norm(A,2)+max(gamma),L+1e-12)
                self.assertLess(L,1)
                A,U,B,w,gamma,L,J,bs=amortized.world(gap,rank,'diffuse',0)
                self.assertLessEqual(np.linalg.norm(A,2)+max(gamma),L+1e-12)
                self.assertLess(L,1)
                A,U,B,w,gamma,L,J,bs=stress.world(gap,rank,6.,0)
                self.assertGreater(np.linalg.eigvalsh(A)[0],0)
                self.assertLessEqual(np.linalg.eigvalsh(J)[-1],L+1e-12)
                self.assertLess(L,1)
                self.assertLess(np.linalg.norm(J@B-B@(B.T@J@B),2),1e-12)

    def test_hidden_curvature(self):
        A,U,B,w,gamma,L,J,bs=stress.world(.01,3,6.,0)
        x=6*B[:,0]
        N=U@(gamma*(np.tanh(U.T@x)-U.T@x))
        self.assertGreater(np.linalg.norm(N-B@(B.T@N)),1e-5)
        api=experiment.Access(A,np.zeros(len(A)),U,gamma,J)
        Q=experiment.discover(api,api.f(np.zeros(len(A))),123)
        self.assertEqual(Q.shape[1],3)
        self.assertLess(np.linalg.norm(U-Q@(Q.T@U),2),1e-6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
