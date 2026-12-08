import unittest
import torch
from research.bpd_foundations.overnight3050.collect_pairs import validate_tokens,calibration_keys,keys_hash

class TokenGuardTest(unittest.TestCase):
    def test_left_padding_and_eos_are_required(self):
        good={'input_ids':torch.tensor([[0,4,9],[3,4,9]]),
              'attention_mask':torch.tensor([[0,1,1],[1,1,1]])}
        validate_tokens(good,9)
        with self.assertRaises(ValueError): validate_tokens(good,8)
        bad={'input_ids':torch.tensor([[4,9,0]]),'attention_mask':torch.tensor([[1,1,0]])}
        with self.assertRaises(ValueError): validate_tokens(bad,9)
    def test_calibration_uses_only_fixed_fit_keys(self):
        keys=[f'k{i:02d}' for i in range(20)]
        selected=calibration_keys(keys,['fit']*18+['dev']*2)
        self.assertEqual(selected,keys[:16])
        self.assertEqual(keys_hash(selected),keys_hash(list(selected)))
        with self.assertRaises(ValueError): calibration_keys(keys,['fit']*15+['dev']*5)
if __name__=='__main__': unittest.main()
