import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


class Tests(unittest.TestCase):
    def setUp(self):
        self.case = next(run.cases(1, (32,)))

    def test_graph_registry(self):
        cases = list(run.cases(64, run.DEPTHS))
        self.assertEqual(len(cases), 256)
        self.assertEqual(len({c['graph_hash'] for c in cases}), 256)
        for c in cases:
            self.assertGreaterEqual(int(c['graph_hash'], 16) % 10, 8)
            t = dict(direction='forward', rows=c['graph'], node=c['start'])
            self.assertEqual(run.solve(dict(t, direction='inverse', node=run.solve(t))), c['start'])

    def test_strict_answer(self):
        self.assertEqual(run.strict_answer('{"answer": 7}'), 7)
        for s in ('{"answer": true}', '{"answer": 8}', '{"answer": 2, "answer": 3}', '{}', '```json\n{"answer":0}\n```'):
            with self.assertRaises(ValueError):
                run.strict_answer(s)

    def test_reference_and_caps(self):
        for arm in run.ARMS:
            for cap in run.CAPS:
                row = run.evaluate(self.case, arm, cap, lambda task, n, i: run.reference(task, n))
                self.assertTrue(row['exact'])
                self.assertEqual(row['assigned_cap'], cap)
                self.assertEqual(row['calls'], run.planned_calls(32, arm))
                self.assertIsNone(row['usage']['total_tokens'])
                self.assertTrue(all(set(r['task']) == {'rows', 'node', 'direction'} for r in row['receipts']))

    def test_wrong_forward_and_inverse_checker(self):
        def call(task, cap, i):
            r = run.reference(task, cap)
            if i == 0:
                r['answer'] = (r['answer'] + 1) % 8
            return r
        row = run.evaluate(self.case, 'chunk_inverse', 512, call)
        self.assertEqual(row['failure'], 'check_failure')
        self.assertFalse(row['accepted'])
        self.assertEqual(row['calls'], 2)

    def test_wrong_answer_self_consistency(self):
        # Consistent wrong model outputs can pass a model-only reverse check.
        def call(task, cap, i):
            r = run.reference(task, cap)
            if i == 0:
                r['answer'] = (r['answer'] + 1) % 8
            elif i == 1:
                r['answer'] = self.case['start']
            return r
        row = run.evaluate(self.case, 'chunk_inverse', 512, call)
        self.assertTrue(row['accepted'])
        self.assertFalse(row['exact'])

    def test_cost_counts_failures(self):
        def call(task, cap, i):
            return dict(status='error', answer=None, usage=dict(prompt_tokens=10, completion_tokens=cap, total_tokens=10+cap), latency_s=1., finish='length', stop=False)
        failure = run.evaluate(self.case, 'full', 512, call)
        self.assertEqual(failure['capped'], 1)
        def success(task, cap, i):
            return dict(run.reference(task, cap), usage=dict(prompt_tokens=10, completion_tokens=2, total_tokens=12))
        ok = run.evaluate(self.case, 'full', 512, success)
        group = run.summarize([failure, ok], 2)['groups'][0]
        self.assertEqual(group['tokens_per_exact'], 534)
        self.assertEqual(group['exact'], 1)

    def test_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            args = ['run.py', '--out', folder, '--roots', '1', '--depths', '8', '--caps', '512']
            with patch('sys.argv', args):
                self.assertEqual(run.main(), 0)
            journal = Path(folder)/'calls.jsonl'
            before = journal.read_bytes()
            with patch('sys.argv', args):
                self.assertEqual(run.main(), 0)
            self.assertEqual(before, journal.read_bytes())

    def test_interrupted_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            args = ['run.py', '--out', folder, '--roots', '1', '--depths', '8', '--caps', '512']
            with patch('sys.argv', args), patch.object(run, 'reference', side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    run.main()
            with patch('sys.argv', args):
                self.assertEqual(run.main(), 0)
            rows = [json.loads(s) for s in (Path(folder)/'cells.jsonl').read_text().splitlines()]
            self.assertEqual(sum(r['exact'] for r in rows), 3)
            self.assertEqual(sum(r.get('error') == 'unknown_interrupted_attempt' for row in rows for r in row['receipts']), 1)


if __name__ == '__main__':
    unittest.main()
