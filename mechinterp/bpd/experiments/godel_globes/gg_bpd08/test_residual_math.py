import unittest
import torch
from residual_math import windows, fit_factors, replay_conv, account


class ResidualMathTests(unittest.TestCase):
    def test_native_rounding_and_closure(self):
        torch.manual_seed(7)
        x=torch.randn(1,9,6).bfloat16(); w=torch.randn(6,1,4)
        observed=replay_conv(x,w,torch.bfloat16)
        incoming=torch.randn_like(x); attention=torch.randn_like(x)
        boundary=(incoming.float()+attention.float()+observed.float()).bfloat16()
        xx=windows(x[0].float(),4); y=observed[0,3:].float()
        v,u,_=fit_factors(xx,y,rank=3)
        result=account(x,w,observed,incoming,attention,boundary,v,u)
        self.assertLess(result['writer_error'],1e-10)
        self.assertLess(result['boundary_error'],1e-10)
        with self.assertRaisesRegex(ValueError,'convolution replay'):
            account(x,w,observed+1,incoming,attention,boundary,v,u)
        with self.assertRaisesRegex(ValueError,'boundary replay'):
            account(x,w,observed,incoming,attention,boundary+1,v,u)

    def test_invalid_windows_and_fits(self):
        with self.assertRaises(ValueError): windows(torch.zeros(2,3),4)
        with self.assertRaises(ValueError): fit_factors(torch.zeros(2,3),torch.zeros(2,4),rank=3)
        with self.assertRaises(ValueError): fit_factors(torch.zeros(4,3),torch.zeros(4,4),rank=2)


if __name__=='__main__': unittest.main()
