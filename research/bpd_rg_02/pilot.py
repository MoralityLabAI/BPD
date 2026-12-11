"""BPD-RG-02: controlled CPU proxy, development only. No native model evidence.
Run: OMP_NUM_THREADS=1 python pilot.py --out results.json
"""
import argparse, hashlib, json, math, platform, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

T, D, LOOPS, K, DOSE, NROOT = 32, 16, 4, 4, .1, 64
FIT_SEEDS = (701, 702, 703)
ROOT_SEED = 26121102
PHASE = torch.tensor([(-1.)**i for i in range(T)])


def dct(n=T):
    k = torch.arange(n, dtype=torch.float64)[:, None]
    t = torch.arange(n, dtype=torch.float64)[None, :]
    q = math.sqrt(2/n)*torch.cos(math.pi*k*(t+.5)/n)
    q[0] /= math.sqrt(2)
    return q.float()


def project(h, basis):
    return basis.T @ (basis @ h)


def patch(h, direction, fraction):
    norm = direction.flatten(1).norm(dim=1)
    target = fraction*h.flatten(1).norm(dim=1)
    delivered = (norm > 1e-9) | (target == 0)
    delta = direction * (target/norm.clamp_min(1e-9))[:,None,None]
    hp = h+delta
    actual = (hp-h).flatten(1).norm(dim=1)
    if delivered.any():
        torch.testing.assert_close(actual[delivered], target[delivered], rtol=2e-5, atol=2e-6)
    return hp, delivered, actual


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(2,D)
        self.norm = nn.LayerNorm(D)
        self.update = nn.Sequential(nn.Linear(2*D,32),nn.GELU(),nn.Linear(32,D))
        self.head = nn.Linear(D,2)

    def step(self,h):
        z = self.norm(h)
        return h+.4*self.update(torch.cat((z,z.mean(1,keepdim=True).expand_as(z)),dim=-1))

    def states(self,x):
        hs=[self.embed(x)]
        for _ in range(LOOPS): hs.append(self.step(hs[-1]))
        return hs

    def resume(self,h,loop):
        for _ in range(loop,LOOPS): h=self.step(h)
        return self.head(h.mean(1))

    def forward(self,x): return self.resume(self.embed(x),0)


def make_x(signs, noise):
    g,b=signs[:,0,None],signs[:,1,None]
    x=.6*g+.6*b*PHASE+noise
    return torch.stack((x,PHASE.expand_as(x)),dim=-1)


def fit(seed):
    torch.manual_seed(seed)
    m=Core(); opt=torch.optim.AdamW(m.parameters(),lr=.003)
    gen=torch.Generator().manual_seed(seed+10000)
    for _ in range(240):
        signs=torch.randint(0,2,(64,2),generator=gen).float()*2-1
        x=make_x(signs,.35*torch.randn((64,T),generator=gen))
        loss=nn.functional.binary_cross_entropy_with_logits(m(x),(signs+1)/2)
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval(),float(loss.detach())


def exact(logit,y): return ((logit>0)==y.bool()).all(-1)


def groups(v): return v.float().reshape(NROOT,4).mean(1)


def slope(x,y):
    keep=(y>0)&np.isfinite(y)
    if keep.sum()<3: return None
    xx,yy=np.log(x[keep]),np.log(y[keep]); p=np.polyfit(xx,yy,1)
    res=((yy-np.polyval(p,xx))**2).sum(); tot=((yy-yy.mean())**2).sum()
    return dict(exponent=float(-p[0]),r2=float(1-res/tot) if tot>0 else None,n=int(keep.sum()))


@torch.no_grad()
def evaluate(m):
    gen=torch.Generator().manual_seed(ROOT_SEED)
    signs=torch.tensor([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]]).repeat(NROOT,1)
    noise=.35*torch.randn((NROOT,T),generator=gen).repeat_interleave(4,dim=0)
    donor=signs.clone();donor[:,1]*=-1
    x=make_x(signs,noise);xd=make_x(donor,noise)
    y=(signs+1)/2; yd=(donor+1)/2
    states=m.states(x); donors=m.states(xd)
    base=m(x); clean=exact(base,y); eligible=~exact(base,yd)
    q=dct(); torch.testing.assert_close(q@q.T,torch.eye(T),atol=1e-6,rtol=1e-6)
    # Fixed random rank-four subspaces, independent of states and labels.
    random=[torch.linalg.qr(torch.randn(T,K,generator=gen)).Q.T for _ in range(3)]
    summary=[]; primary=None
    for r,(h,hd) in enumerate(zip(states,donors)):
        torch.testing.assert_close(m.resume(h,r),base,atol=1e-6,rtol=1e-6)
        zero,ok,actual=patch(h,hd-h,0.)
        assert ok.all() and (actual==0).all()
        torch.testing.assert_close(m.resume(zero,r),base,atol=1e-6,rtol=1e-6)
        z=q@h
        energy=z.square().sum((0,2)); total=energy.sum()
        # Lag covariance after subtracting token mean; fit only positive lags.
        centered=h-h.mean(1,keepdim=True)
        cov=torch.stack([(centered[:,:-l]*centered[:,l:]).mean() for l in range(1,9)]).numpy()
        spec=energy[1:17].numpy()
        rows={}; bits={}
        bases={'low':q[:K],'high':q[-K:],'random0':random[0],'random1':random[1],'random2':random[2]}
        for name,basis in bases.items():
            projected=project(h,basis)
            hp,ok,actual=patch(h,project(hd-h,basis),DOSE)
            pred=m.resume(hp,r)
            recovered=eligible & exact(pred,yd) & ok
            corrupt=clean & ~exact(pred,y)
            rows[name]=dict(energy=float(projected.square().sum()/h.square().sum()),projection_accuracy=float(exact(m.resume(projected,r),y).float().mean()),donor_success=float(recovered.float().mean()),clean_corruption=float(corrupt.float().mean()),delivery_failures=int((~ok).sum()),dose_mean=float((actual/h.flatten(1).norm(dim=1)).mean()))
            bits[name]=recovered
        for k in (1,8,16):
            rows[f'low{k}']=dict(energy=float(energy[:k].sum()/total),projection_accuracy=float(exact(m.resume(project(h,q[:k]),r),y).float().mean()))
        effects=groups(bits['high'])-groups(bits['random0'])
        shams=[groups(bits['random1'])-groups(bits['random0']),groups(bits['random2'])-groups(bits['random0'])]
        summary.append(dict(loop=r,bands=rows,alpha_fit=slope(np.arange(1,9),cov),gamma_fit=slope(np.arange(1,17),spec),covariance=cov.tolist(),spectrum=energy.tolist(),primary_contrast=float(effects.mean())))
        if r==2:
            primary=[dict(unit_id=f'rg02-{i:03}',paired_effect=str(float(effects[i])),sham_effects=[str(float(s[i])) for s in shams],eligible=[int(v) for v in eligible.reshape(NROOT,4)[i]],clean=[int(v) for v in clean.reshape(NROOT,4)[i]],arm_bits={k:[int(v) for v in a.reshape(NROOT,4)[i]] for k,a in bits.items()}) for i in range(NROOT)]
    return dict(clean_accuracy=float(clean.float().mean()),donor_full_accuracy=float(exact(m(xd),yd).float().mean()),eligible=int(eligible.sum()),loops=summary,primary_roots=primary)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='results.json');a=p.parse_args()
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    fits=[]; start=time.monotonic()
    for seed in FIT_SEEDS:
        m,loss=fit(seed); result=evaluate(m); result.update(seed=seed,train_last_loss=loss,parameters=sum(p.numel() for p in m.parameters()))
        fits.append(result)
    pilot=dict(schema_version=1,experiment_id='BPD-RG-02-CPU-proxy',independent_unit='independent synthetic nuisance root conditional on fixed fit 701',alpha='0.05',scientific_min_effect='0.08',target_effect='0.16',measurement_resolution='0.00390625',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=fits[0]['primary_roots'])
    result=dict(evidence='trained synthetic proxy development only',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),environment=dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__),elapsed_seconds=time.monotonic()-start,root_seed=ROOT_SEED,fit_seeds=FIT_SEEDS,dose=DOSE,primary_loop=2,primary_rank=K,fits=fits)
    Path(a.out).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');Path(a.out).with_name('pilot.json').write_text(json.dumps(pilot,indent=2,sort_keys=True)+'\n')
    for f in fits:
        print('seed',f['seed'],'clean',f['clean_accuracy'],'donor',f['donor_full_accuracy'],'eligible',f['eligible'])
        for l in f['loops']:
            b=l['bands']; print(l['loop'], 'low4 energy/acc',round(b['low']['energy'],4),round(b['low']['projection_accuracy'],4),'high/random recover',round(b['high']['donor_success'],4),round(b['random0']['donor_success'],4),'contrast',round(l['primary_contrast'],4))
    print('elapsed',result['elapsed_seconds'])


if __name__=='__main__':main()
