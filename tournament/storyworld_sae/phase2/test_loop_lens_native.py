import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .loop_lens_native import head_digest,save_clean,load_clean,verify_head,exposure,guard
class NativeContracts(unittest.TestCase):
    def test_head_binding_and_exposure(self):
        head=nn.Linear(4,7).eval();h=np.ones((2,3,4),dtype=np.float32)
        rows=[{"case_id":str(i),"root_id":str(i),"split":"lens_train","read_position":2,
               "prompt_sha256":str(i)*64,"token_ids_sha256":str(i+2)*64} for i in range(2)]
        with torch.no_grad():r=head(torch.tensor(h[:1])).numpy()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bank";save_clean(p,{"target_calls":[1,2,3]},rows,h,r,head_digest(head),split="lens_train")
            m,a=load_clean(p/"manifest.json","lens_train")
            self.assertLess(verify_head(head,m,a,device="cpu",head_dtype=torch.float32),1e-6)
            with self.assertRaisesRegex(ValueError,"exposed"):guard(rows,exposure(rows))
            with torch.no_grad():head.bias.add_(1.)
            with self.assertRaisesRegex(ValueError,"digest"):verify_head(head,m,a,device="cpu",head_dtype=torch.float32)
if __name__=="__main__":unittest.main()
