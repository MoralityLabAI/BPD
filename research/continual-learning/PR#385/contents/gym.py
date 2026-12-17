"""KCCL-07: CPU recurrent feature-transfer development only."""
import argparse, copy, hashlib, json, math, platform
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

D, H, PRE, STEPS, BATCH = 12, 12, 8, 256, 64
BUDGETS = (4, 8, 16, 32, 64, 128, 256)
ARMS = ('warm', 'cold', 'sham0', 'sham1', 'sham2', 'sham3', 'raw_bilinear', 'structured_bank', 'retrieval', 'oracle')

def gen(seed):
    return torch.Generator().manual_seed(seed)

def randn(g, *shape):
    return torch.randn(shape, generator=g, dtype=torch.float64)

def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)

class Core(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(2 * D, width)
        self.rec = nn.Linear(width, width)
        self.out = nn.Linear(width, H)
    def forward(self, x, adapter=None):
        h = self.inp(x)
        z = h
        for _ in range(2):
            a = self.rec(z)
            if adapter is not None:
                a = a + (z @ adapter[0]) @ adapter[1]
            z = h + F.gelu(a)
        return self.out(z)

def digest(m):
    h = hashlib.sha256()
    for name, p in m.state_dict().items():
        h.update(name.encode()); h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()

def features(x):
    return torch.einsum('bi,bj->bij', x[:, :D], x[:, D:]).flatten(1)

def ridge(x, y, q, lam=.01):
    # Fit support-only intercept; use dual when cheaper.
    mu, ym = x.mean(0), y.mean(0)
    a, b, t = x - mu, y - ym, q - mu
    n, d = a.shape
    if n < d:
        w = a.T @ torch.linalg.solve(a @ a.T + lam * torch.eye(n, dtype=a.dtype), b)
    else:
        w = torch.linalg.solve(a.T @ a + lam * torch.eye(d, dtype=a.dtype), a.T @ b)
    return t @ w + ym, w, mu, ym

def score(pred, y):
    return {'correct': int(((pred >= 0) == (y >= 0)).sum()), 'den': y.numel(), 'sse': float((pred-y).square().sum())}

def fit_adapter(core, x, y, q, seed):
    # Per-rule rank-2 recurrent adapter, initialized at exact zero delta.
    w = core.rec.in_features
    a = nn.Parameter((randn(gen(seed), w, 2)*.02).float())
    b = nn.Parameter(torch.zeros(2, w))
    with torch.no_grad():
        h = core(x).double()
        _, coef, mu, ym = ridge(h, y, h)
    c = nn.Parameter(coef.float()); bias = nn.Parameter((ym-mu@coef).float())
    opt = torch.optim.Adam([a,b,c,bias], lr=.01)
    for _ in range(24):
        opt.zero_grad(set_to_none=True)
        loss = (core(x,(a,b))@c+bias-y.float()).square().mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        return (core(q,(a,b))@c+bias).double(), float((a@b).norm())

def run(root, width):
    seed = 27007000 + root*1009
    g, tr, ev, sham = [gen(seed+i) for i in (0,1,2,3)]
    torch.manual_seed(seed+4)
    mix = [torch.linalg.qr(randn(g,D,D))[0] for _ in range(2)]
    pools = [[randn(g,256,D) for _ in range(3)] for _ in range(2)]
    def sample(split,n,rng):
        # Unique pairs; entity pools disjoint by construction.
        ids = torch.randperm(256*256,generator=rng)[:n]
        a,b = pools[0][split][ids//256],pools[1][split][ids%256]
        x = torch.cat((a@mix[0],b@mix[1]),dim=1)
        return x, a[:,:6]*b[:,:6]
    px,pz = sample(0,512,tr)
    coef = torch.cat((unit(randn(g,PRE,4)),torch.zeros(PRE,2,dtype=torch.float64)),1)
    py = pz@coef.T
    base = Core(width); warm = copy.deepcopy(base); head = nn.Linear(H,PRE)
    opt = torch.optim.AdamW(list(warm.parameters())+list(head.parameters()),lr=.003,weight_decay=.0001)
    for _ in range(STEPS):
        ids = torch.randint(512,(BATCH,),generator=tr)
        opt.zero_grad(set_to_none=True)
        loss = (head(warm(px[ids].float()))-py[ids].float()).square().mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        fit_mse = float((head(warm(px.float())).double()-py).square().mean())
    models = [warm,base]
    delta = [p.detach()-q.detach() for p,q in zip(warm.parameters(),base.parameters())]
    norm = math.sqrt(sum(float(v.double().square().sum()) for v in delta))
    max_dose_error = 0.
    for _ in range(4):
        m = copy.deepcopy(base)
        with torch.no_grad():
            for p,q,v in zip(m.parameters(),base.parameters(),delta):
                p.copy_(q+v.flatten()[torch.randperm(v.numel(),generator=sham)].reshape_as(v))
        delivered = math.sqrt(sum(float((p.double()-q.double()).square().sum()) for p,q in zip(m.parameters(),base.parameters())))
        max_dose_error = max(max_dose_error,abs(delivered-norm))
        models.append(m)
    assert max_dose_error <= 1e-5 * max(1.,norm)
    for m in models:
        m.eval().requires_grad_(False)
    # Strong structured comparator: infer a basis from prior labels using observed outer products.
    pf = features(px)
    weights = torch.linalg.lstsq(pf,py,driver='gelsd').solution
    u,s,_ = torch.linalg.svd(weights,full_matrices=False)
    bank = u[:,s > s[0]*1e-8]
    assert bank.shape[1] == 4
    tasks=[]
    for phase in range(3):
        for j in range(4):
            c = unit(randn(g,6 if phase==1 else 4))
            if phase!=1: c = torch.cat((c,torch.zeros(2,dtype=torch.float64)))
            x,z = sample(1,256,ev); q,v = sample(2,128,ev)
            y,t = z@c,v@c
            with torch.no_grad():
                pairs = [(m(x.float()).double(),m(q.float()).double()) for m in models]
            fx,fq = features(x),features(q)
            pairs += [(fx,fq),(fx@bank,fq@bank)]
            rec={'phase':phase,'task':j,'scores':{},'adapter':{}}
            for n in BUDGETS:
                preds=[ridge(a[:n],y[:n],b)[0] for a,b in pairs]
                preds.append(y[:n][torch.cdist(q,x[:n]).argmin(1)])
                preds.append(torch.linalg.lstsq(z[:n],y[:n],driver='gelsd').solution@v.T)
                rec['scores'][str(n)]={name:score(pred,t) for name,pred in zip(ARMS,preds)}
            if j==0:
                for name,m in zip(('warm','cold'),models[:2]):
                    p,dose=fit_adapter(m,x[:32].float(),y[:32],q.float(),seed+phase+5)
                    rec['adapter'][name]={**score(p,t),'delta_norm':dose}
            tasks.append(rec)
    primary=[sum(t['scores']['16'][name]['correct'] for t in tasks if t['phase']==0) for name in ('warm','sham0','sham1','sham2','sham3')]
    assert len(tasks)==12 and all(0<=v<=512 for v in primary)
    return {'root':root,'seed':seed,'parameters':sum(p.numel() for p in warm.parameters()),'prior_head_parameters':sum(p.numel() for p in head.parameters()),'prior_unique_labels':512*PRE,'prior_label_presentations':STEPS*BATCH*PRE,'prior_mse':fit_mse,'bank_rank':int(bank.shape[1]),'warm_sha256':digest(warm),'base_sha256':digest(base),'dose':norm,'max_dose_error':max_dose_error,'primary':primary,'tasks':tasks}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--start',type=int,default=0); p.add_argument('--end',type=int,default=64); p.add_argument('--width',type=int,default=48); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    assert 0<=a.start<a.end<=64 and a.width>0
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    rows=[]
    for r in range(a.start,a.end):
        rows.append(run(r,a.width))
        a.out.write_text(json.dumps({'schema':'KCCL-07/development-v1','width':a.width,'torch':torch.__version__,'python':platform.python_version(),'rows':rows},indent=2)+'\n')
        print('root',r,'primary',rows[-1]['primary'],flush=True)
if __name__=='__main__': main()
