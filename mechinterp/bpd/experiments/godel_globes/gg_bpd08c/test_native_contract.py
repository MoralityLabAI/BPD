import tempfile,unittest
from pathlib import Path
import numpy as np
from native_pilot import evalmath_spec,verify_gate,save_logits


class NativeContractTests(unittest.TestCase):
    def test_no_imputation_and_real_effects(self):
        r=[{'root':'a','clean_correct':True,'primary':{'component_correct':.5,'sham_correct':1.}},
           {'root':'b','primary':None}]
        s=evalmath_spec(r)
        self.assertEqual(len(s['pilot']),1)
        self.assertEqual(s['pilot'][0]['paired_effect'],'-0.5')
        self.assertEqual(s['pilot'][0]['sham_effects'],['0.0'])
        self.assertFalse(s['heldout_sealed']);self.assertFalse(s['units_independent'])

    def test_wrong_frozen_gate_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x';p.write_bytes(b'not a plan')
            with self.assertRaisesRegex(ValueError,'hash mismatch'):verify_gate(p,p)

    def test_full_logits_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'head.npz';z=np.array([.5,-1.,3.],dtype=np.float32)
            save_logits(p,z)
            with np.load(p,allow_pickle=False) as f:self.assertTrue(np.array_equal(f['logits'],z))
            with self.assertRaises(ValueError):save_logits(p,np.array([np.nan]))


if __name__=='__main__':unittest.main()
