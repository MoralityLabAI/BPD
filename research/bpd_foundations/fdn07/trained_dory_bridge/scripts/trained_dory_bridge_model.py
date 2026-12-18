"""Fixed native state injection and trainable Dory-to-TRM return bridge."""
import torch
from torch import nn


def orthonormal_projection(input_dim,output_dim,seed):
    if input_dim>output_dim:raise ValueError('expected embedding into a larger space')
    q,_=torch.linalg.qr(torch.randn((output_dim,input_dim),generator=torch.Generator().manual_seed(seed)))
    return q.T.contiguous()


def state_write(site,hidden,projection,fraction):
    site=torch.as_tensor(site,dtype=torch.float32)
    hidden=torch.as_tensor(hidden,dtype=torch.float32).reshape(-1)
    if site.shape!=(2560,) or hidden.shape!=(128,) or projection.shape!=(128,2560):raise ValueError('invalid state shape')
    vector=hidden@projection; norm=vector.norm()
    if not torch.isfinite(norm) or float(norm)<1e-8:raise ValueError('degenerate hidden state')
    requested=site.norm()*fraction
    written=site+(vector/norm)*requested
    actual=(written-site).norm()
    if abs(float(actual-requested))>1e-5:raise ValueError('Dory write norm mismatch')
    return written,{'requested_norm':float(requested),'actual_norm':float(actual)}


class ReturnBridge(nn.Module):
    """Trainable fixed-dose return direction; native Dory remains outside autograd."""
    def __init__(self,input_dim=32,output_dim=32):
        super().__init__();self.linear=nn.Linear(input_dim,output_dim)
    def forward(self,features,input_norm,fraction):
        direction=self.linear(features)
        direction=direction/direction.norm(dim=-1,keepdim=True).clamp_min(1e-8)
        return direction*(input_norm*fraction)
