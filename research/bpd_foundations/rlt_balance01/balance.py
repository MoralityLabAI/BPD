"""Function-preserving RLT coordinates; synthetic smoke needs only PyTorch."""
import torch
from torch import nn
from torch.nn import functional as F

KEYS = ('D.weight', 'E.weight', 'R.weight')
SHAPES = ((64, 4), (4, 64), (4, 5))
DIM = 532
STATE = tuple(512 + 5*i+j for i in range(4) for j in range(4))
TARGET = tuple(512 + 5*i+4 for i in range(4))


def pack(module):
    p = dict(module.named_parameters())
    assert tuple(sorted(p)) == KEYS
    assert tuple(tuple(p[k].shape) for k in KEYS) == SHAPES
    return torch.cat([p[k].detach().reshape(-1) for k in KEYS])


def unpack(w):
    assert w.shape == (DIM,)
    return dict(zip(KEYS, (v.reshape(s) for v,s in zip(w.split([256,256,20]), SHAPES))))


def forward(w, l, target):
    p = unpack(w)
    z = F.linear(l.flatten(1)/8, p['E.weight'])
    dz = torch.tanh(F.linear(torch.cat((z, (2*target-1).to(z.dtype)[:,None]),1), p['R.weight']))
    return z, F.linear(z,p['D.weight']), F.linear(z+dz,p['D.weight']), F.linear(dz,p['D.weight']).reshape_as(l)


class Full(nn.Module):
    """Canonical w_z = scale*q_z; baseline and scaled maps share the same function."""
    def __init__(self, w, scale=1., compensate=False):
        super().__init__()
        assert scale > 0
        self.scale = float(scale)
        self.compensate = compensate
        self.other = nn.Parameter(w[:512].clone())
        r = w[512:].reshape(4,5)
        self.rz = nn.Parameter(r[:,:4].clone()/self.scale)
        self.rt = nn.Parameter(r[:,4:].clone())

    def weights(self):
        return torch.cat((self.other, torch.cat((self.scale*self.rz,self.rt),1).flatten()))

    def optimizer(self, lr=.004, eps=1e-8, canonical_boost=1.):
        s = self.scale if self.compensate else 1.
        return torch.optim.AdamW([{'params':[self.other,self.rt]}, {'params':[self.rz], 'lr':lr*canonical_boost/s, 'eps':eps*s/canonical_boost}], lr=lr, eps=eps, weight_decay=0., foreach=False)

    def forward(self,l,t):
        return forward(self.weights(),l,t)


class Subspace(nn.Module):
    def __init__(self,w,q):
        super().__init__()
        assert q.ndim == 2 and q.shape[0] == DIM
        torch.testing.assert_close(q.T@q,torch.eye(q.shape[1],device=q.device,dtype=q.dtype),rtol=1e-4,atol=1e-4)
        self.register_buffer('base',w.clone())
        self.register_buffer('q',q.clone())
        self.delta = nn.Parameter(w.new_zeros(q.shape[1]))

    def weights(self):
        return self.base + self.q@self.delta

    def optimizer(self,lr=.004,eps=1e-8):
        return torch.optim.AdamW([self.delta],lr=lr,eps=eps,weight_decay=0.,foreach=False)

    def forward(self,l,t):
        return forward(self.weights(),l,t)


def coordinate(w,indices):
    return torch.eye(DIM,device=w.device,dtype=w.dtype)[:,list(indices)]


def random_basis(w,rank,seed):
    q = torch.linalg.qr(torch.randn(DIM,rank,generator=torch.Generator().manual_seed(seed),dtype=torch.float64),mode='reduced').Q
    return q.to(w)


def pca_basis(gradients,roots,rank=16):
    g = gradients.detach().cpu().double()
    roots = roots.detach().cpu()
    assert g.ndim == 2 and g.shape[1] == DIM and len(roots)==len(g)
    assert torch.isfinite(g).all() and (g.norm(dim=1)>0).all()
    g = g/g.norm(dim=1,keepdim=True)
    x = torch.cat([g[roots==r]/(roots==r).sum().double().sqrt() for r in torch.unique(roots)])
    _,s,v = torch.linalg.svd(x,full_matrices=False)
    assert len(s)>=rank and s[rank-1]>1e-10*s[0]
    return v[:rank].T.contiguous(),s


def selftest():
    torch.manual_seed(71)
    w=torch.randn(DIM,dtype=torch.float64)*.1
    l=torch.randn(9,2,32,dtype=w.dtype); t=torch.arange(9)%2
    a,b,c,d=Full(w),Full(w,8),Full(w,8,True),Full(w)
    assert torch.equal(a.weights(),b.weights()) and torch.equal(a.weights(),c.weights())
    for x,y in zip(a(l,t),b(l,t)): assert torch.equal(x,y)
    def loss(m): return sum(x.square().mean() for x in m(l,t))
    for m in (a,b,c): loss(m).backward()
    torch.testing.assert_close(b.rz.grad,8*a.rz.grad,rtol=1e-12,atol=1e-12)
    torch.testing.assert_close(b.rt.grad,a.rt.grad,rtol=1e-12,atol=1e-12)
    oa,ob,oc=(m.optimizer() for m in (a,b,c))
    od=d.optimizer(canonical_boost=8.)
    for _ in range(12):
        for m,o in ((a,oa),(b,ob),(c,oc),(d,od)):
            o.zero_grad(); loss(m).backward(); o.step()
        torch.testing.assert_close(a.weights(),c.weights(),rtol=1e-12,atol=1e-12)
        torch.testing.assert_close(b.weights(),d.weights(),rtol=1e-12,atol=1e-12)
    assert (a.weights()-b.weights()).abs().max()>1e-4
    for inds in (TARGET,STATE):
        m=Subspace(w,coordinate(w,inds)); o=m.optimizer(); loss(m).backward(); o.step()
        fixed=[i for i in range(DIM) if i not in inds]
        assert torch.equal(m.weights()[fixed],w[fixed])
    g=torch.randn(24,DIM,dtype=w.dtype); q,s=pca_basis(g,torch.arange(24)//4)
    for basis in (q,random_basis(w,16,72)):
        m=Subspace(w,basis); assert torch.equal(m.weights(),w)
    print('PASS: exact initialization, gradient chain rule, 12-step compensated AdamW, canonical LR8 equivalence, uncompensated divergence, coordinate support, PCA/random orthogonality')


if __name__=='__main__':
    selftest()
