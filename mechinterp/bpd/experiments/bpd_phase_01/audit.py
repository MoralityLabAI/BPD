"""Offline consistency checks and exact certificate replay. No model refit required."""
import json, hashlib, unittest
from pathlib import Path
from fractions import Fraction as F
from exact_bound import verify,positive_pivots
HERE=Path(__file__).resolve().parent
class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=json.loads((HERE/'protocol.json').read_text()); cls.r=json.loads((HERE/'receipts.json').read_text()); cls.ex=json.loads((HERE/'exact_certificates.json').read_text())
    def test_protocol(self):
        self.assertEqual(self.r['protocol_sha256'],hashlib.sha256((HERE/'protocol.json').read_bytes()).hexdigest()); self.assertEqual(self.ex['protocol_sha256'],self.r['protocol_sha256']); self.assertEqual([a['seed'] for a in self.r['physical']],self.cfg['seeds'])
    def test_exact_certificates(self):
        self.assertEqual(len(self.ex['rows']),9)
        for row in self.ex['rows']:
            new=verify(row['P'],row['Q'],row['degree'],row['numeric_gamma']); self.assertEqual(row,new); self.assertTrue(new['strictly_positive_definite'])
    def test_indefinite_rejected(self):
        self.assertFalse(positive_pivots([[F(1),F(2)],[F(2),F(1)]])[0])
    def test_polynomial_coverage(self):
        upper=self.ex['rows'][0]['integer_upper']
        for root in self.r['physical']:
            p=root['models'][0]; self.assertTrue(p['residual_exact_class']); self.assertLessEqual(p['mse_q'],upper*p['mse_p']); self.assertAlmostEqual(p['transfer'],p['mse_q']/p['mse_p'])
    def test_rff_miss_is_retained(self):
        a=[m for r in self.r['physical'] for m in r['models'] if m['name']=='rff']; self.assertEqual(sum(not m['below_gamma'] for m in a),1); self.assertTrue(all(not m['residual_exact_class'] for m in a))
    def test_paired_worlds(self):
        for row in self.r['reasoning']:
            self.assertTrue(row['shallow_identical']); self.assertEqual(row['open_accuracy'],1); self.assertAlmostEqual(row['blocked_false_positive'],2/3); self.assertAlmostEqual(row['paired_bayes_error'],1/3)
if __name__=='__main__':unittest.main(verbosity=2)
