"""LT-02: trained tied transformer; benign CPU engineering pilot."""
import hashlib,itertools,json,math,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
D,T,V=24,3,8
SITES=('q','k','v','o','up','down')
SEEDS=(11,23,47,83)
METHODS=('tiny4','tiny13','lora1','direct')
FEATURES=('norm','weight','output','geometry','weight_output','combined')
def split():
    a=np.array([(*p,s) for p in itertools.permutations(range(V),3) for s in range(3)])
    a=a[np.random.default_rng(2106).permutation(len(a))]
    assert len(set(map(tuple,a)))==1008
    return [(torch.tensor(z[:,:3]),torch.tensor(z[:,3])) for z in np.split(a,[576,720,864])]
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(V,D); self.query=nn.Embedding(3,D); self.pos=nn.Parameter(torch.randn(4,D)*.1)
        self.mods=nn.ModuleDict({k:nn.Linear(D,D,bias=False) for k in SITES})
        self.ln1=nn.LayerNorm(D); self.ln2=nn.LayerNorm(D); self.head=nn.Linear(D,V)
    def forward(self,x,s,delta=None,pulse=None,trace=False):
        h=torch.cat((self.emb(x),self.query(s)[:,None]),1)+self.pos; hs=[h]
        for t in range(T):
            def lin(k,z):
                w=self.mods[k].weight
                if delta is not None and (pulse is None or pulse==t): w=w+delta[k]
                return F.linear(z,w)
            z=self.ln1(h)
            q,k,v=[lin(a,z).reshape(len(x),4,2,D//2).transpose(1,2) for a in ('q','k','v')]
            a=(q@k.transpose(-1,-2)/math.sqrt(D//2)).softmax(-1)
            h=h+lin('o',(a@v).transpose(1,2).reshape(len(x),4,D))
            h=h+lin('down',F.gelu(lin('up',self.ln2(h)))); hs.append(h)
        l=self.head(h[:,-1]); return (l,torch.stack(hs,1)) if trace else l
def label(x,s): return x.gather(1,s[:,None]).squeeze(1)
def acc(l,y): return float((l.argmax(-1)==y).float().mean())
def sha(t): return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def fingerprint(m): return hashlib.sha256(''.join(sha(t) for t in m.state_dict().values()).encode()).hexdigest()
def base(seed,x,s):
    torch.manual_seed(seed); m=Model(); opt=torch.optim.AdamW(m.parameters(),lr=.004)
    g=torch.Generator().manual_seed(seed+100)
    for _ in range(600):
        i=torch.randint(len(x),(64,),generator=g); loss=F.cross_entropy(m(x[i],s[i]),label(x[i],s[i]))
        opt.zero_grad(); loss.backward(); opt.step()
    for p in m.parameters(): p.requires_grad_(False)
    return m
def bases(m,seed,k):
    g=torch.Generator().manual_seed(seed); out={}
    for a in SITES:
        u,s,v=torch.linalg.svd(m.mods[a].weight,full_matrices=False); p=torch.randn(k,2,2,generator=g)/2
        out[a]=torch.einsum('ir,r,krq,qj->kij',u[:,:2],s[:2],p,v[:2])
    return out
def clip(m,d,cap=.45):
    norm=torch.stack([z.square().sum() for z in d.values()]).sum().clamp_min(1e-24).sqrt()
    limit=cap*torch.stack([m.mods[a].weight.square().sum() for a in SITES]).sum().sqrt()
    scale=torch.clamp(limit/norm.clamp_min(1e-12),max=1.)
    return {a:z*scale for a,z in d.items()}
def fit(m,x,s,c,method,seed):
    g=torch.Generator().manual_seed(seed)
    if method.startswith('tiny'):
        k=int(method[4:]); b=bases(m,seed,k); theta=nn.Parameter(torch.zeros(k))
        params=[theta]; make=lambda:{a:torch.einsum('k,kij->ij',theta,b[a]) for a in SITES}
    elif method=='lora1':
        left={a:nn.Parameter(torch.zeros(D,1)) for a in SITES}; right={a:nn.Parameter(torch.randn(1,D,generator=g)*.1) for a in SITES}
        params=list(left.values())+list(right.values()); make=lambda:{a:left[a]@right[a] for a in SITES}
    elif method=='direct':
        # Single gradient-SVD write; train-only dose grid. Not published WSP.
        z={a:torch.zeros(D,D,requires_grad=True) for a in SITES}
        grads=torch.autograd.grad(F.cross_entropy(m(x,s,z),x[:,c]),list(z.values())); direction={}
        for a,v in zip(SITES,grads):
            u,_,w=torch.linalg.svd(v,full_matrices=False); direction[a]=-torch.outer(u[:,0],w[0])*m.mods[a].weight.norm()
        with torch.no_grad():
            cand=[clip(m,{a:d*t for a,d in direction.items()}) for t in (0.,.025,.05,.1,.2,.35,.45)]
            return min(cand,key=lambda d:float(F.cross_entropy(m(x,s,d),x[:,c]))),0
    else: raise ValueError(method)
    opt=torch.optim.Adam(params,lr=.035)
    for _ in range(45):
        i=torch.randint(len(x),(32,),generator=g); loss=F.cross_entropy(m(x[i],s[i],clip(m,make())),x[i,c])
        opt.zero_grad(); loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params), (method, seed, c)
        opt.step()
    return {a:z.detach() for a,z in clip(m,make()).items()},sum(p.numel() for p in params)
def sham(d,seed):
    g=torch.Generator().manual_seed(seed); out={}
    for a,z in d.items():
        _,s,_=torch.linalg.svd(z); q,_=torch.linalg.qr(torch.randn(D,D,generator=g)); p,_=torch.linalg.qr(torch.randn(D,D,generator=g))
        out[a]=(q*s)@p.T; assert torch.allclose(torch.linalg.svdvals(out[a]),s,atol=2e-5,rtol=2e-5)
    return out
@torch.no_grad()
def features(m,x,s,d):
    l,h=m(x,s,trace=True); l1,h1=m(x,s,d,trace=True); dh=h1-h; stats=[]; aligned=[]; geo=[]
    for a,z in d.items():
        w=m.mods[a].weight; u,sv,v=torch.linalg.svd(w); zs=torch.linalg.svdvals(z)
        stats += [float(z.norm()/w.norm()),float(zs[0]/w.norm()),float(zs[1]/w.norm())]
        # Absolute local SVD coordinates avoid sign-gauge ambiguity, not degenerate subspace ambiguity.
        aligned += (u[:,:2].T@z@v[:2].T/sv[:2,None]).abs().flatten().tolist()
    _,_,vh=torch.linalg.svd(m.head.weight,full_matrices=False)
    for t in range(1,T+1):
        q=dh[:,t,-1]; b=h[:,t,-1]; src=h[:,t,:3]; proj=q@vh.T@vh
        geo += [float(q.square().mean().sqrt()),float(F.cosine_similarity(q,b).mean())]+F.cosine_similarity(q[:,None],src,dim=-1).mean(0).tolist()
        geo += [float(proj.square().mean().sqrt()),float((q-proj).square().mean().sqrt())]
        z=b-b.mean(0); ze=h1[:,t,-1]-h1[:,t,-1].mean(0)
        _,_,vb=torch.linalg.svd(z,full_matrices=False); _,_,ve=torch.linalg.svd(ze,full_matrices=False)
        geo += torch.linalg.svdvals(vb[:3]@ve[:3].T).clamp(0,1).acos().tolist()
    out=(l1.softmax(-1)-l.softmax(-1)).gather(1,x).mean(0).tolist()
    return {'norm':stats,'weight':stats+aligned,'output':out,'geometry':geo,'weight_output':stats+aligned+out,'combined':stats+aligned+out+geo}
@torch.no_grad()
def verify(m,x,s,d):
    a=m(x,s); b=m(x,s,d); gains=[acc(b,x[:,c])-acc(a,x[:,c]) for c in range(3)]
    order=np.argsort(gains); w=int(order[-1]); valid=gains[w]>=.08 and gains[w]-gains[int(order[-2])]>=.03
    return {'base_acc':acc(a,label(x,s)),'edited_acc':acc(b,label(x,s)),'candidate_gains':gains,'measured_label':w if valid else -1}
def causal(m,x,s,d):
    x,s=x[:8],s[:8]; m=m.double(); d={a:z.double() for a,z in d.items()}
    def f(scale): return m(x,s,{a:scale*z for a,z in d.items()},trace=True)[1]
    scale=torch.tensor(0.,dtype=torch.float64); _,j=torch.autograd.functional.jvp(f,scale,torch.ones_like(scale)); eps=1e-4
    fd=(f(scale+eps)-f(scale-eps))/(2*eps); err=float((j-fd).norm()/fd.norm().clamp_min(1e-12)); assert err<1e-5,err
    with torch.no_grad():
        clean=f(scale); persistent=f(scale+1)-clean; pulse=m(x,s,d,pulse=0,trace=True)[1]-clean
        zero={a:torch.zeros_like(z) for a,z in d.items()}; assert torch.equal(clean,m(x,s,zero,trace=True)[1]); assert torch.equal(persistent[:,1],pulse[:,1])
        original={a:m.mods[a].weight.clone() for a in SITES}; expected=m(x,s,d)
        for a in SITES: m.mods[a].weight.copy_(original[a]+d[a])
        merge_err=float((m(x,s)-expected).abs().max()); assert merge_err<1e-10
        for a in SITES: m.mods[a].weight.copy_(original[a])
        assert torch.equal(clean,m(x,s,trace=True)[1])
        rms=lambda a:[float(z.square().mean().sqrt()) for z in a.transpose(0,1)]
        rec={'jvp_fd_relative_error':err,'merge_max_error':merge_err,'persistent_rms':rms(persistent),'pulse_rms':rms(pulse)}
    m.float(); return rec
def score(train,test,key,classes=(0,1,2)):
    if not train or not test or set(r['measured_label'] for r in train)!=set(classes): return None
    x=np.array([r['features'][key] for r in train]); z=np.array([r['features'][key] for r in test])
    mu=x.mean(0); sd=x.std(0).clip(1e-6); x=(x-mu)/sd; z=(z-mu)/sd
    x=np.c_[x,np.ones(len(x))]; z=np.c_[z,np.ones(len(z))]; y=np.eye(len(classes))[[classes.index(r['measured_label']) for r in train]]
    p=np.array(classes)[(z@np.linalg.solve(x.T@x+10*np.eye(x.shape[1]),x.T@y)).argmax(1)]
    truth=np.array([r['measured_label'] for r in test]); classes=sorted(set(truth.tolist()))
    return {'n':len(test),'correct':int((p==truth).sum()),'balanced_accuracy':float(np.mean([(p[truth==c]==c).mean() for c in classes])),'class_counts':[int((truth==c).sum()) for c in range(3)]}
def main():
    start=time.monotonic(); rows=[]; models=[]; pre,tr,probe,val=split()
    for seed in SEEDS:
        m=base(seed,*pre); clean=verify(m,*val,{a:torch.zeros_like(m.mods[a].weight) for a in SITES})
        models.append({'seed':seed,'sha256':fingerprint(m),'base_accuracy':clean['base_acc'],'parameters':sum(p.numel() for p in m.parameters())})
        assert clean['base_acc']>=.85,clean
        for method in METHODS:
            for c in range(3):
                for b in ((0,1) if method.startswith('tiny') else (0,)):
                    es=seed*10000+71*b+3
                    d,k=fit(m,*tr,c,method,es); assert all(torch.isfinite(z).all() for z in d.values()); sd=sham(d,es+100); v=verify(m,*val,d); sv=verify(m,*val,sd)
                    row={'base_seed':seed,'method':method,'basis_seed':es,'intended_label':c,'parameters':k,'delta_sha256':{a:sha(z) for a,z in d.items()},**v,'sham_gains':sv['candidate_gains'],'sham_label':sv['measured_label'],'sham_features':features(m,*probe,sd),'features':features(m,*probe,d)}
                    if c==0 and b==0: row['causal']=causal(m,*probe,d)
                    rows.append(row)
    good=[r for r in rows if r['measured_label']>=0]; audits={}; all_audits={}
    pooled=rows+[{**r,'measured_label':r['sham_label'],'features':r['sham_features']} for r in rows]
    for group,key in [('base','base_seed'),('method','method')]:
        audits[group]={}; all_audits[group]={}
        for v in sorted(set(r[key] for r in rows)):
            a=[r for r in good if r[key]!=v]; b=[r for r in good if r[key]==v]
            audits[group][str(v)]={k:score(a,b,k) for k in FEATURES}
            a=[r for r in pooled if r[key]!=v]; b=[r for r in pooled if r[key]==v]
            all_audits[group][str(v)]={k:score(a,b,k,(-1,0,1,2)) for k in FEATURES}
    return {'scope':'synthetic tied transformer; SFT, not RL; direct gradient-SVD, not published WSP; resolved-only descriptive and pooled four-class audit (including unresolved)','split_sizes':[len(z[0]) for z in (pre,tr,probe,val)],'models':models,'rows':rows,'audits':audits,'all_audits':all_audits,'valid_edits':len(good),'seconds':time.monotonic()-start,'torch':torch.__version__}
if __name__=='__main__': print(json.dumps(main(),allow_nan=False,indent=2))
