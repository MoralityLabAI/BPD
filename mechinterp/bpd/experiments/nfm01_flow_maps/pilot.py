"""NFM-01A synthetic development only. Python 3 + PyTorch; CPU, one thread."""
import json, time, platform, hashlib, statistics
from pathlib import Path
import torch
from torch import nn
from fractions import Fraction

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
JUMPS = (1, 2, 4, 8)
N, R, C, S = 512, 64, 8, 4
OUT = Path(__file__).resolve().parent

def teacher(x, k, erase=False):
    for _ in range(k):
        a, b = x.chunk(2, -1)
        if erase:
            a = torch.cat((torch.zeros_like(a[..., :1]), a[..., 1:]), -1)
        b = b + .25 * torch.tanh(a.roll(1, -1) + .3 * a)
        a = a + .25 * torch.tanh(b.roll(-1, -1) - .2 * b)
        x = torch.cat((a, b), -1)
    return x

class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 8)) for _ in range(2))
        for net in self.blocks:
            nn.init.zeros_(net[-1].weight); nn.init.zeros_(net[-1].bias)
    def forward(self, x, inverse=False):
        logdet = torch.zeros_like(x[..., 0])
        for i in (reversed(range(2)) if inverse else range(2)):
            a, b = x.chunk(2, -1)
            if i: a, b = b, a
            s, t = self.blocks[i](a).chunk(2, -1)
            s = .8 * torch.tanh(s)
            b = (b - t) * torch.exp(-s) if inverse else b * torch.exp(s) + t
            logdet = logdet + (-s if inverse else s).sum(-1)
            x = torch.cat((b, a) if i else (a, b), -1)
        return x, logdet

class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.net = nn.Sequential(nn.Linear(8, 24), nn.Tanh(), nn.Linear(24, 8))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self, x): return x + self.net(x)

def fit(model, x, y, seed):
    rng = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    for _ in range(400):
        ix = torch.randint(len(x), (128,), generator=rng)
        p = model(x[ix]); p = p[0] if isinstance(p, tuple) else p
        loss = (p-y[ix]).square().mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()

def pred(m, x):
    y = m(x); return y[0] if isinstance(y, tuple) else y

def label(x, erase): return teacher(x, 1, erase)[..., :4].argmax(-1)

def metrics(p, y, erase):
    q = teacher(y, 1, erase)[..., :4]; z = teacher(p, 1, erase)[..., :4]
    return dict(mse=float((p-y).square().mean()), agreement=float((q.argmax(-1)==z.argmax(-1)).float().mean()), kl=float((q.softmax(-1)*(q.log_softmax(-1)-z.log_softmax(-1))).sum(-1).mean()))

def timing(fn, x):
    for _ in range(10): fn(x)
    vals=[]
    for _ in range(5):
        t=time.perf_counter_ns()
        for _ in range(100): fn(x)
        vals.append((time.perf_counter_ns()-t)/100/1000)
    return statistics.median(vals)

def unit(v): return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)

def main():
    x=torch.randn(N,8,generator=torch.Generator().manual_seed(261022711))
    d=torch.randn(R,8,generator=torch.Generator().manual_seed(261022712))
    rng=torch.Generator().manual_seed(261022713)
    corrupt=d[:,None,:]+.55*torch.randn(R,C,8,generator=rng)
    sham=torch.randn(S,R,C,8,generator=rng)
    result={"scope":"synthetic development; fixed teacher; input roots, not model roots", "torch":torch.__version__, "python":platform.python_version(),"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"train_sha256":hashlib.sha256(x.numpy().tobytes()).hexdigest(),"dev_sha256":hashlib.sha256(d.numpy().tobytes()).hexdigest(),"arms":[],"composition":[],"causal":{}}
    rows=[]
    for erase in (False, True):
        flows={}
        for k in JUMPS:
            y=teacher(x,k,erase)
            torch.manual_seed(1000+int(erase)*100+k); f=fit(Flow(),x,y,k); flows[k]=f
            torch.manual_seed(2000+int(erase)*100+k); m=fit(MLP(),x,y,k)
            w=torch.linalg.lstsq(torch.cat((x,torch.ones(N,1)),-1),y,driver='gelsd').solution
            lin=lambda t: torch.cat((t,torch.ones_like(t[...,:1])),-1)@w
            with torch.no_grad():
                target=teacher(d,k,erase); p,ld=f(d); inv,ild=f(p,True)
                arm=dict(erase=erase,jump=k,flow=metrics(p,target,erase),mlp=metrics(m(d),target,erase),linear=metrics(lin(d),target,erase),roundtrip_max=float((inv-d).abs().max()),logdet_cancel_max=float((ld+ild).abs().max()),us_b1={"flow":timing(lambda t: pred(f,t),d[:1]),"mlp":timing(m,d[:1]),"native":timing(lambda t:teacher(t,k,erase),d[:1])})
                assert arm['roundtrip_max']<1e-4 and arm['logdet_cancel_max']<1e-4
                result['arms'].append(arm)
                if k>1:
                    pp=pred(flows[k//2],pred(flows[k//2],d)); result['composition'].append(dict(erase=erase,jump=k,mse=float((p-pp).square().mean())))
                if k==8:
                    clean=label(target,erase)[:,None]; base=teacher(corrupt,k,erase)
                    fv=pred(f,corrupt)-base; mv=m(corrupt)-base; dose=fv.norm(dim=-1,keepdim=True)
                    mm=unit(mv)*dose; ss=unit(sham)*dose
                    assert (mm.norm(dim=-1,keepdim=True)-dose).abs().max()<1e-5
                    assert (ss.norm(dim=-1,keepdim=True)-dose).abs().max()<1e-5
                    ok=lambda v: label(v,erase)==clean
                    b=ok(base); a=ok(base+fv); c=ok(base+mm); h=ok(base+ss)
                    record={"baseline":int(b.sum()),"flow":int(a.sum()),"mlp_matched":int(c.sum()),"sham":[int(t.sum()) for t in h],"flow_recovery":int((a&~b).sum()),"flow_corruption":int((~a&b).sum()),"mlp_recovery":int((c&~b).sum()),"mlp_corruption":int((~c&b).sum()),"dose_mean":float(dose.mean()),"dose_max":float(dose.max()),"root_bits":{"baseline":b.int().tolist(),"flow":a.int().tolist(),"mlp":c.int().tolist(),"shams":h.int().tolist()}}
                    result['causal'][str(erase)]=record
                    if not erase:
                        for i in range(R):
                            rows.append(dict(unit_id=f'dev-{i:03}',paired_effect=str(Fraction(int(a[i].sum())-int(c[i].sum()),C)),sham_effects=[str(Fraction(int(z[i].sum())-int(b[i].sum()),C)) for z in h]))
    a=d.clone(); b=d.clone(); b[:,0]+=1
    assert torch.equal(teacher(a,8,True),teacher(b,8,True))
    result['exact_erasure_collision_roots']=R
    spec=dict(schema_version=1,experiment_id='NFM-01A',independent_unit='fresh Gaussian source state conditional on fixed synthetic teacher',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.125',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=rows)
    for name,obj in [('results.json',result),('pilot.json',spec)]: (OUT/name).write_text(json.dumps(obj,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('causal','arms')},indent=2))
    for a in result['arms']: print(a)
    for k,v in result['causal'].items(): print(k,{a:b for a,b in v.items() if a!='root_bits'})

if __name__=='__main__': main()
