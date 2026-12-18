import unittest
import torch
from live_dory_model import LiveDoryComponent,LiveDoryTRM


class FakeBackend:
    def __init__(self):self.calls=[]
    def infer(self,prompt):
        self.calls.append(prompt)
        v=torch.arange(2560,dtype=torch.float32)
        v=torch.sin(v*(.01 if prompt=='first' else .013))+torch.cos(v*.007)
        return {'states':{'l_out-95':v.tolist()}}


class FakeTRM(torch.nn.Module):
    def encode_inputs(self,token):return torch.arange(64,dtype=torch.float32).reshape(1,2,32)/10+1
    def act_step(self,h,l,x):return h+x,l+x


class LiveDoryTests(unittest.TestCase):
    def test_live_calls_and_matched_norms(self):
        backend=FakeBackend(); model=LiveDoryTRM(FakeTRM(),LiveDoryComponent(backend,71301),.1)
        h=torch.zeros(1,2,32);l=h.clone(); token=torch.tensor([[1]])
        baseline=model(h,l,token,'baseline')
        live=model(h,l,token,'dory','first')
        repeat=model(h,l,token,'dory','first')
        wrong=model(h,l,token,'wrong_history','second')
        random=model(h,l,token,'random',generator=torch.Generator().manual_seed(71302))
        self.assertEqual(backend.calls,['first','first','second'])
        self.assertTrue(torch.equal(live[0],repeat[0]))
        self.assertFalse(torch.equal(live[0],baseline[0]))
        self.assertFalse(torch.equal(live[0],wrong[0]))
        for row in (live,wrong,random):
            self.assertAlmostEqual(row[2]['actual_norm'],row[2]['requested_norm'],places=5)
        self.assertEqual(baseline[2]['actual_norm'],0.)


if __name__=='__main__':unittest.main()
