import copy
import json
import math
import unittest
import importlib.util
from pathlib import Path

import torch

from pretrained_message_hook import AdditivePatchSpec, InklingAdditiveHook, _adapter_digest
from test_pretrained_message_hook import FakeInklingMessage, synthetic_forward


class AdditiveTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        self.m = FakeInklingMessage()
        self.b2 = torch.randn(1, 3, 1, 12)
        self.b3 = torch.randn(1, 3, 12)
        self.site = 'a' * 64

    def request(self, delta, kind='component', sign=1):
        return dict(component=0, kind=kind, sign=sign, delta=delta,
                    delta_sha256=_adapter_digest(delta))

    def spec(self, delta, **kw):
        return AdditivePatchSpec(site_id=self.site, request=self.request(delta),
                                 expected_block3=tuple(self.b3[0, -1].tolist()), **kw)

    def run_hook(self, spec, block2=None, block3=None):
        b2 = self.b2 if block2 is None else block2
        state = self.b3 if block3 is None else block3
        state = state.clone()
        with torch.no_grad(), InklingAdditiveHook(self.m, spec) as hook:
            for p in (1, 2):
                previous = state
                messages = [self.m(b2, previous, layer)[:, :, 3] for layer in range(12)]
                state = state + .001 * torch.stack(messages).sum(0)
        return state, hook

    def test_zero_parity_and_all_readers(self):
        plain, _ = synthetic_forward(self.m, self.b2, self.b3)
        actual, hook = self.run_hook(self.spec([0.] * 12))
        self.assertTrue(torch.equal(plain, actual))
        receipt = hook.finish()
        self.assertEqual(receipt['target_reader_count'], 12)
        self.assertEqual([(x['pass'], x['layer']) for x in receipt['readers']],
                         [(p, i) for p in (1, 2) for i in range(12)])
        self.assertEqual(receipt['delivered']['delivered_delta'], [0.] * 12)

    def test_signed_edits_and_natural_subsequent_pass(self):
        delta = [.125] + [0.] * 11
        plus, hp = self.run_hook(self.spec(delta))
        minus, hm = self.run_hook(self.spec([-x for x in delta]))
        self.assertFalse(torch.equal(plus, minus))
        self.assertEqual(hp.delivered['delivered_delta'], delta)
        self.assertEqual(hm.delivered['delivered_delta'], [-x for x in delta])
        self.assertFalse(torch.equal(hp._pass_inputs[1][1], hp._pass_inputs[2][1]))
        self.assertTrue(torch.equal(hp._pass_inputs[1][0], self.b2))
        self.assertTrue(torch.equal(hp._pass_inputs[2][0], self.b2))

    def test_cast_delivery_failure_and_success(self):
        b3 = torch.ones_like(self.b3, dtype=torch.bfloat16)
        spec = AdditivePatchSpec(self.site, self.request([.001] * 12), tuple(b3[0, -1].tolist()))
        with self.assertRaisesRegex(RuntimeError, '1%'):
            self.run_hook(spec, block3=b3)
        spec = AdditivePatchSpec(self.site, self.request([.125] * 12), tuple(b3[0, -1].tolist()))
        _, hook = self.run_hook(spec, block3=b3)
        self.assertEqual(hook.delivered['delivered_delta'], [.125] * 12)

    def test_wrong_site_and_incomplete_rejected(self):
        wrong = list(self.b3[0, -1].tolist()); wrong[0] += 1
        spec = AdditivePatchSpec(self.site, self.request([.125] * 12), tuple(wrong))
        with self.assertRaisesRegex(RuntimeError, 'wrong captured'):
            self.run_hook(spec)
        bfloat = torch.ones_like(self.b3, dtype=torch.bfloat16)
        almost = [1.001] + [1.] * 11
        with self.assertRaisesRegex(RuntimeError, 'wrong captured'):
            self.run_hook(AdditivePatchSpec(self.site, self.request([.125] * 12), tuple(almost)), block3=bfloat)
        with self.assertRaisesRegex(RuntimeError, 'incomplete'):
            with InklingAdditiveHook(self.m, self.spec([.125] * 12)):
                self.m(self.b2, self.b3, 0)
        self.assertEqual(len(self.m._forward_pre_hooks), 0)

    def test_same_source_and_block2_required_for_all_readers(self):
        spec = self.spec([.125] * 12)
        with self.assertRaisesRegex(RuntimeError, 'block 2'):
            with InklingAdditiveHook(self.m, spec):
                self.m(self.b2, self.b3, 0)
                self.m(self.b2 + 1, self.b3, 1)
        with self.assertRaisesRegex(RuntimeError, 'sequence'):
            with InklingAdditiveHook(self.m, spec):
                self.m(self.b2, self.b3, 2)

    def test_radial_matched_vectors_are_unmodified(self):
        b = self.b3[0, -1].double()
        e = b / b.norm()
        t = torch.randn(12, dtype=torch.float64); t -= (t @ e) * e; t /= t.norm()
        s = torch.randn(12, dtype=torch.float64); s -= (s @ e) * e; s -= (s @ t) * t; s /= s.norm()
        a, z = (.3 * e + math.sqrt(.91) * t) * .5, (.3 * e + math.sqrt(.91) * s) * .5
        self.assertAlmostEqual((a @ e).item(), (z @ e).item(), places=12)
        self.assertAlmostEqual((b+a).norm().item(), (b+z).norm().item(), places=12)
        for v in (a, z):
            _, hook = self.run_hook(self.spec(v.tolist()))
            delivered = torch.tensor(hook.delivered['delivered_delta'], dtype=torch.float64)
            self.assertLess((delivered-v).norm().item(), .01*v.norm().item())

    def test_adapter_outcome_row_and_hash_guard(self):
        req = self.request([.125] * 12)
        spec = AdditivePatchSpec(self.site, req, tuple(self.b3[0, -1].tolist()))
        _, hook = self.run_hook(spec)
        row = hook.outcome_row(contrasts=[1., -2.], task_correct=True)
        self.assertEqual(json.loads(json.dumps(row))['requested_delta_sha256'], req['delta_sha256'])
        self.assertEqual(set(row), {'site_id', 'component', 'kind', 'sign', 'requested_delta_sha256', 'delivered_delta', 'contrasts', 'task_correct'})
        bad = copy.deepcopy(req); bad['delta'][0] = .25
        with self.assertRaisesRegex(ValueError, 'hash'):
            AdditivePatchSpec(self.site, bad, tuple(self.b3[0, -1].tolist()))

    def test_rows_pass_pinned_adapter_evaluator(self):
        path = Path(__file__).resolve().parent.parent / 'godel_globes/gg_bpd08/adapter.py'
        spec = importlib.util.spec_from_file_location('gg08_adapter', path)
        adapter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(adapter)
        requests, rows = [], []
        for kind in ('component', 'radial_sham'):
            for sign in (-1, 1):
                delta = [0.] * 12
                delta[0 if kind == 'component' else 1] = sign * .125
                req = self.request(delta, kind=kind, sign=sign)
                requests.append(req)
                patch = AdditivePatchSpec(self.site, req, tuple(self.b3[0, -1].tolist()))
                _, hook = self.run_hook(patch)
                rows.append(hook.outcome_row(contrasts=[float(sign)], task_correct=True))
        endpoint = {'type': 'frozen_logit_contrasts', 'dimension': 1, 'definition': 'fixture'}
        plan = {'schema': 'gg-bpd08/plan/v1', 'endpoint_spec': endpoint,
                'endpoint_sha256': adapter.digest(endpoint), 'delivery_relative_l2_tolerance': .01,
                'sites': [{'site_id': self.site, 'root': 'fixture', 'requests': requests,
                           'selected': {'matched': [0]}}]}
        plan['plan_sha256'] = adapter.digest(plan)
        outcomes = {'schema': 'gg-bpd08/native-outcomes/v1', 'plan_sha256': plan['plan_sha256'],
                    'endpoint_sha256': plan['endpoint_sha256'], 'clean_task_correct': {self.site: True},
                    'rows': rows}
        self.assertEqual(adapter.evaluate(plan, outcomes)['root_count'], 1)


if __name__ == '__main__':
    unittest.main()
