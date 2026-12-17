"""BLC-07 regression tests; uses only an in-process loopback HTTP fixture."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import unittest

import runner as r


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.cases = r.gym.sample(202612050799, 'dev', 8)
        self.rows = list(r.requests(self.cases))

    def test_exact_and_prompt_boundary(self):
        for q in self.rows:
            task = q['task']
            self.assertNotIn('id', task)
            self.assertNotIn('expected', task)
            self.assertNotIn('arm', task)
            if q['arm'] == 'reverse':
                self.assertNotIn('start', task)
            if task['task'] == 'forward':
                self.assertEqual(set(task), {'task', 'graph', 'start'})
            self.assertEqual(r.reference(task), q['expected'])
        receipts = r.evaluate(self.rows, lambda task: (json.dumps(r.reference(task)), {}))
        summary = r.summarize(self.rows, receipts)
        self.assertEqual(summary['requests'], 56)
        self.assertTrue(all(v['exact'] == 8 for v in summary['arms'].values()))
        self.assertEqual(summary['pairs']['meet_both'], 8)
        self.assertEqual(summary['pairs']['forward_reverse_both'], 8)
        self.assertEqual(summary['pairs']['nuisance_change'], 0)

    def test_failures_stay_in_denominator(self):
        receipts = r.evaluate(self.rows, lambda task: ('not JSON', {}))
        summary = r.summarize(self.rows, receipts)
        self.assertTrue(all(v['n'] == 8 and v['valid'] == v['exact'] == 0 for v in summary['arms'].values()))
        self.assertEqual(summary['pairs']['unavailable_pairs'], 16)
        self.assertEqual(summary['pairs']['recovery'], 0)
        with self.assertRaises(ValueError):
            r.summarize(self.rows, receipts[:-1])
        with self.assertRaises(ValueError):
            r.summarize(self.rows, receipts + receipts[:1])

    def test_response_types(self):
        for raw in ('{"answer":true}', '{"answer":1,"answer":2}', '{"answer":8}', '{"answer":1,"x":0}', '```json\n{"answer":1}\n```'):
            with self.assertRaises(ValueError):
                r.parse(raw, {'answer': 1})
        self.assertEqual(r.parse('{"answer":2}', {'answer': 1}), {'answer': 2})

    def test_wrong_meet_and_false_consistency(self):
        receipts = r.evaluate(self.rows, lambda task: (json.dumps(r.reference(task)), {}))
        for x in receipts:
            if x['arm'] == 'meet_no':
                x['output']['match'] = True
            if x['arm'] == 'forward':
                x['output']['answer'] = (x['output']['answer'] + 1) % r.gym.N
        summary = r.summarize(self.rows, receipts)
        self.assertEqual(summary['pairs']['meet_both'], 0)
        self.assertEqual(summary['pairs']['forward_reverse_agree_wrong'], 8)
        self.assertEqual(summary['pairs']['forward_reverse_both'], 0)

    def test_network_fixture_and_budget(self):
        received = []
        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                received.append(body)
                task = json.loads(body['messages'][0]['content'].split('\n')[-1])
                result = dict(choices=[dict(message=dict(content=json.dumps(r.reference(task))))],
                              usage=dict(prompt_tokens=99, completion_tokens=20, total_tokens=119))
                data = json.dumps(result).encode()
                self.send_response(200); self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(data))); self.end_headers(); self.wfile.write(data)
            def log_message(self, *args):
                pass
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True); worker.start()
        try:
            call = r.local_client(f'http://127.0.0.1:{server.server_port}/v1/chat/completions', 'test-reference', 5, 128)
            receipts = r.evaluate(self.rows, call); summary = r.summarize(self.rows, receipts)
            self.assertEqual(len(received), 56)
            self.assertEqual(summary['usage']['total_tokens'], 56*119)
            self.assertTrue(all(v['exact'] == 8 for v in summary['arms'].values()))
            self.assertTrue(all(x['max_tokens'] == 128 and len(x['messages']) == 1 and not x['stream'] for x in received))
        finally:
            server.shutdown(); server.server_close(); worker.join()
        for url in ('https://example.com/v1/chat/completions', 'http://127.0.0.1:8000/other', 'http://user:pass@localhost/v1/chat/completions'):
            with self.assertRaises(ValueError):
                r.local_client(url, 'test', 5, 128)

    def test_graph_partitions(self):
        sets = []
        for split in ('train', 'dev', 'depth_dev'):
            cases = r.gym.sample(1234, split, 16)
            sets.append({r.gym.graph_hash(c[k]) for c in cases for k in ('graph', 'causal', 'nuisance')})
        self.assertTrue(all(len(x) == 48 for x in sets))
        self.assertFalse(sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


if __name__ == '__main__':
    unittest.main()
