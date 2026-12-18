"""A frozen native Dory forward as a component of a TRM inference step."""
import math
import torch
from torch import nn


class LiveDoryComponent(nn.Module):
    """Call the external Dory runtime on every forward; it is not differentiable."""
    def __init__(self,backend,projection_seed):
        super().__init__()
        self.backend=backend
        generator=torch.Generator().manual_seed(projection_seed)
        projection,_=torch.linalg.qr(torch.randn((2560,32),generator=generator))
        self.register_buffer('projection',projection)

    def forward(self,prompt):
        row=self.backend.infer(prompt)
        x=torch.tensor(row['states']['l_out-95'],dtype=self.projection.dtype)
        if x.shape!=(2560,) or not torch.isfinite(x).all():raise ValueError('invalid live Dory state')
        y=x@self.projection
        y=y-y.mean()
        n=y.norm()
        if not torch.isfinite(n) or float(n)<1e-8:raise ValueError('degenerate projected Dory direction')
        return y/n


class LiveDoryTRM(nn.Module):
    """Use the native Dory output as a bounded input residual within TRM forward."""
    def __init__(self,trm,component,fraction):
        super().__init__()
        self.trm=trm
        self.component=component
        if not 0<=fraction<=1:raise ValueError('invalid residual fraction')
        self.fraction=fraction

    def forward(self,h,l,token,arm,prompt=None,generator=None):
        encoded=self.trm.encode_inputs(token)
        if encoded.shape!=(1,2,32):raise ValueError('unexpected TRM input shape')
        native=encoded[0,-1]
        if arm=='baseline':
            delta=torch.zeros_like(native)
        elif arm in ('dory','wrong_history'):
            direction=self.component(prompt).to(native)
            delta=direction*(native.norm()*self.fraction)
        elif arm=='random':
            if generator is None:raise ValueError('random generator missing')
            direction=torch.randn(native.shape,generator=generator,dtype=native.dtype)
            direction=direction/direction.norm().clamp_min(1e-30)
            delta=direction*(native.norm()*self.fraction)
        else:raise ValueError('unknown arm')
        edited=encoded.clone()
        edited[0,-1]=native+delta
        delivered=edited[0,-1]-native
        requested=float(native.norm()*self.fraction) if arm!='baseline' else 0.
        if abs(float(delivered.norm())-requested)>1e-5:raise ValueError('input residual norm mismatch')
        h1,l1=self.trm.act_step(h,l,edited)
        return h1,l1,{'requested_norm':requested,'actual_norm':float(delivered.norm()),'input_norm':float(native.norm())}
