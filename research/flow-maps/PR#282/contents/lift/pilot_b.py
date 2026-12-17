"""NFM-01B: exact quotient/stash and learned bidirectional shortcuts; CPU dev."""
import sys, json, hashlib, platform
from pathlib import Path
from fractions import Fraction
import torch
from torch import nn
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P.parent))
from pilot import teacher, timing, unit
from preflight import preflight
N,R,C,S,K=1024,64,16,4,8

def draw(shape,seed):
    return torch.randn(*shape,generator=torch.Generator().manual_seed(seed))

def quotient(q,k=K,inverse=False):
    a,b=q.split((3,4),-1)
    for _ in range(k):
        if inverse: a=a-.25*torch.tanh(b.roll(-1,-1)-.2*b)[...,1:]
        z=torch.cat((torch.zeros_like(a[...,:1]),a),-1)
        if inverse: b=b-.25*torch.tanh(z.roll(1,-1)+.3*z)
        else:
            b=b+.25*torch.tanh(z.roll(1,-1)+.3*z)
            a=a+.25*torch.tanh(b.roll(-1,-1)-.2*b)[...,1:]
    return torch.cat((a,b),-1)

def decode(q):
    b=q[...,3:]; return torch.cat((.25*torch.tanh(b[...,1:2]-.2*b[...,0:1]),q),-1)

class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.nets=nn.ModuleList(nn.Sequential(nn.Linear(a,32),nn.Tanh(),nn.Linear(32,2*b)) for a,b in [(3,4),(4,3)]*2)
        for net in self.nets: nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
    def forward(self,x,inverse=False):
        for i in (reversed(range(4)) if inverse else range(4)):
            a,b=x.split((3,4),-1)
            if i%2: a,b=b,a
            s,t=self.nets[i](a).chunk(2,-1); s=.8*s.tanh()
            b=(b-t)*(-s).exp() if inverse else b*s.exp()+t
            x=torch.cat((b,a) if i%2 else (a,b),-1)
        return x

class Pair(nn.Module):
    def __init__(self):
        super().__init__(); self.nets=nn.ModuleList(nn.Sequential(nn.Linear(7,48),nn.Tanh(),nn.Linear(48,7)) for _ in range(2))
        for net in self.nets: nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
    def forward(self,x,inverse=False): return x+self.nets[int(inverse)](x)

def fit(m,x,y):
    opt=torch.optim.Adam(m.parameters(),lr=.003); g=torch.Generator().manual_seed(261022723)
    for _ in range(800):
        i=torch.randint(N,(128,),generator=g); a,b=x[i],y[i]
        loss=(m(a)-b).square().mean()+(m(b,True)-a).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

def main():
    x=draw((N,8),261022721); roots=draw((R,8),261022722)
    d=roots[:,None,:]+.2*draw((R,C,8),261022724)
    train_y=teacher(x,K,True); y=teacher(d,K,True)
    q=d[...,1:]; end=y[...,1:]
    exact=quotient(end,inverse=True); p=decode(quotient(q))
    assert torch.allclose(p,y,atol=2e-6,rtol=0)
    assert torch.allclose(exact,q,atol=2e-6,rtol=0)
    alt=d.clone(); alt[...,0]+=1
    assert torch.equal(teacher(alt,K,True),y)
    torch.manual_seed(261022725); f=fit(Flow(),x[:,1:],train_y[:,1:])
    torch.manual_seed(261022726); m=fit(Pair(),x[:,1:],train_y[:,1:])
    bias=lambda z:torch.cat((z,torch.ones_like(z[...,:1])),-1)
    wf=torch.linalg.lstsq(bias(x[:,1:]),train_y[:,1:],driver='gelsd').solution
    wi=torch.linalg.lstsq(bias(train_y[:,1:]),x[:,1:],driver='gelsd').solution
    linear=lambda z,inv=False:bias(z)@(wi if inv else wf)
    with torch.no_grad():
        result={'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'teacher_sha256':hashlib.sha256((P.parent/'pilot.py').read_bytes()).hexdigest(),'train_sha256':hashlib.sha256(x.numpy().tobytes()).hexdigest(),'dev_sha256':hashlib.sha256(d.numpy().tobytes()).hexdigest(),'torch':torch.__version__,'python':platform.python_version(),'arms':{}}
        truth=teacher(y,1,True)[...,:4].argmax(-1)
        good=lambda z:((z>0)==(q>0)).all(-1)
        for name,fn in [('flow',f),('pair',m),('linear',linear),('native',quotient)]:
            v=fn(q); r=fn(end,True) if name!='native' else fn(end,inverse=True)
            # native signature takes k before inverse
            result['arms'][name]={'forward_mse':float((decode(v)-y).square().mean()),'inverse_mse':float((r-q).square().mean()),'all_signs':int(good(r).sum()),'readout':int((teacher(decode(v),1,True)[...,:4].argmax(-1)==truth).sum()),'us_forward':timing(lambda t:decode(fn(t)),q[0,:1]),'us_inverse':timing(lambda t:fn(t,inverse=True) if name=='native' else fn(t,True),end[0,:1])}
        result['params']={'flow':sum(p.numel() for p in f.parameters()),'pair':sum(p.numel() for p in m.parameters())}
        result['roundtrip_max']=float((f(f(q),True)-q).abs().max()); assert result['roundtrip_max']<1e-4
        result['exact_lift_max']=float((torch.cat((d[...,:1],exact),-1)-d).abs().max())
        base=linear(end,True); delta=f(end,True)-base; dose=delta.norm(dim=-1,keepdim=True)
        mv=unit(m(end,True)-base)*dose; sh=unit(draw((S,R,C,7),261022727))*dose
        assert (mv.norm(dim=-1,keepdim=True)-dose).abs().max()<1e-5
        assert (sh.norm(dim=-1,keepdim=True)-dose).abs().max()<1e-5
        b,a,c,h=good(base),good(base+delta),good(base+mv),good(base+sh)
        rows=[dict(unit_id=f'b-{i:03}',paired_effect=str(Fraction(int(a[i].sum())-int(c[i].sum()),C)),sham_effects=[str(Fraction(int(t[i].sum())-int(b[i].sum()),C)) for t in h]) for i in range(R)]
        pack=lambda z:''.join(f'{sum(int(v)<<j for j,v in enumerate(row)):04x}' for row in z.tolist())
        result['matched']={'baseline':pack(b),'flow':pack(a),'pair':pack(c),'shams':[pack(t) for t in h],'dose_mean':float(dose.mean()),'dose_max':float(dose.max())}
        result['stash']={'with':int(((d[...,0]>0)==(d[...,0]>0)).sum()),'zero':int((d[...,0]<=0).sum()),'cyclic_root_swap':int(((d[...,0]>0)==(d[...,0].roll(1,0)>0)).sum())}
        spec=dict(schema_version=1,experiment_id='NFM-01B',independent_unit='fresh Gaussian root conditional on one teacher and fit per arm',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.0625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
        result['preflight']=preflight(spec); spec.pop('pilot'); result['spec']=spec
        (P/'receipt.json').write_text(json.dumps(result,sort_keys=True,separators=(',',':'))+'\n')
        print(json.dumps({k:v for k,v in result.items() if k not in ('matched','spec')},indent=2))
        print('matched totals',int(b.sum()),int(a.sum()),int(c.sum()),[int(t.sum()) for t in h])
if __name__=='__main__': main()
