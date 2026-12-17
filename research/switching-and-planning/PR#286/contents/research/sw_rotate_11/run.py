"""SW-ROTATE-11: fourth-order parity code and learned cavity corrections."""
import itertools as it, json, hashlib, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
OUT=Path(sys.argv[1] if len(sys.argv)>1 else 'results'); OUT.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
N=8; X=256; E=10; SEEDS=(1101,1102,1103)
STATES=np.arange(X); Z=1.-2.*((STATES[:,None]>>np.arange(N))&1)
BASE=[240,204,170,15,240<<8,204<<8,170<<8,15<<8]
LOW=[sum(1<<j for j in c) for k in (1,2,3) for c in it.combinations(range(16),k)]
assert len(LOW)==696

def code(basis):
    cs=[0]
    for b in basis: cs += [v^b for v in cs]
    return cs

def law(edges,t):
    u,v=edges.T; p=np.prod(1+Z[:,u]*Z[:,v]*t,axis=1);return p/p.sum()

def fourier(edges,t,extra=None):
    w=np.zeros(X);w[0]=1
    es=[((1<<int(a))^(1<<int(b)),float(c)) for (a,b),c in zip(edges,t)]
    if extra is not None:es.append(extra)
    for m,c in es:w=w+c*w[STATES^m]
    return w/w[0]

def family(seed):
    r=np.random.default_rng(seed); perm=r.permutation(16); order=r.permutation(N); basis=[sum(1<<int(perm[i]) for i in range(16) if b>>i&1) for b in BASE];cs=code(basis)
    assert len(set(cs))==X and min(x.bit_count() for x in cs[1:])==4 and all(x.bit_count()==4 for x in basis)
    assert not set(cs)&set(LOW)
    edges=[]; qr=np.empty(N)
    for g in order.reshape(2,4):
        edges.extend([(g[i],g[(i+1)%4]) for i in range(4)]); k=int(r.integers(2));edges.append((g[k],g[k+2]));qr[g]=r.choice([18,20,22,24,26],4)/32;qr[g[int(r.integers(4))]]=31/32
    edges=np.array(edges,dtype=int); rel=r.choice([.625,.75,.875,.9375],E);hidden=r.choice([-1,1],N);report=hidden[edges[:,0]]*hidden[edges[:,1]]*np.where(r.random(E)<rel,1,-1); t=report*(2*rel-1)
    p=law(edges,t); C=Z.T@(p[:,None]*Z);assert np.max(abs(p@Z))<1e-12
    conn=np.equal.outer(np.argsort(order)//4,np.argsort(order)//4);assert np.max(abs(C[~conn]))<1e-12
    return dict(seed=seed,basis=basis,code=cs,edges=edges,t=t,qr=qr,C=C,p=p,conn=conn,rel=rel,report=report)

def fwht(a):
    a=a.copy();h=1
    while h<len(a):
        x=a.reshape(-1,2*h);u=x[:,:h].copy();v=x[:,h:].copy();x[:,:h]=u+v;x[:,h:]=u-v;h*=2
    return a

def audit(fs):
    checks=low=high=dose=0
    for i,f in enumerate(fs):
        p=f['p'];edges=f['edges'];t=f['t'];qr=f['qr'];scenarios=[(p,None)]
        for j in range(N):
            for y in (-1,1):
                a=y*(2*qr[j]-1);q=p*(1+a*Z[:,j]);assert abs(q.sum()-1)<1e-12;scenarios.append((q,((1<<j),a)))
        for q,e in scenarios:
            v=fourier(edges,t,e);assert np.max(abs(v[(1<<np.arange(N))]-q@Z))<1e-10;checks+=N
            for a,b in it.combinations(range(N),2):assert abs(v[(1<<a)^(1<<b)]-sum(q*Z[:,a]*Z[:,b]))<1e-10;checks+=1
        if i==0:
            phys=np.arange(65536,dtype=np.int64);idx=np.zeros(len(phys),dtype=int)
            for j,m in enumerate(f['basis']):idx|=(np.fromiter(((int(x)&m).bit_count()%2 for x in phys),dtype=int,count=len(phys))<<j)
            assert np.all(np.bincount(idx,minlength=X)==256)
            for q,e in scenarios:
                pp=q[idx]/256;co=fwht(pp);assert abs(co[0]-1)<1e-12
                assert np.max(abs(co[LOW]))<1e-10;low+=len(LOW)
                assert np.max(abs(co[f['basis']]-q@Z))<1e-10;high+=N
            B=next(m for m in sorted(sum(1<<j for j in c) for c in it.combinations(range(16),4)) if m not in f['code']);U=np.full(len(phys),1/len(phys))
            char=lambda m:np.fromiter((1-2*((int(x)&m).bit_count()%2) for x in phys),dtype=float,count=len(phys))
            b=char(B)
            for A in f['basis']:
                a=char(A);assert np.dot(a,b)==0
                for theta in [-1,-.75,-.5,-.25,.25,.5,.75,1]:
                    P=U*(1+theta*a);S=U*(1+theta*b);d=P-U;e=S-U
                    assert min(P.min(),S.min())>=0 and abs(P.sum()-1)<1e-12 and abs(S.sum()-1)<1e-12
                    assert abs(np.linalg.norm(d)-np.linalg.norm(e))<1e-12 and abs(d@e)<1e-12
                    assert abs(a@P-theta)<1e-12 and abs(a@S)<1e-12
                    assert np.max(abs(fwht(P)[LOW]))<1e-12 and np.max(abs(fwht(S)[LOW]))<1e-12;dose+=1
    return dict(moment_checks=checks,physical_low_order_checks=low,physical_target_checks=high,full_dose_witness_checks=dose,physical_assignments=65536,quotient_states=256,preimages=256)

def path(f):
    parent=list(range(N));adj=[[] for _ in range(N)]
    def find(i):
        while i!=parent[i]:i=parent[i]
        return i
    for j in sorted(range(E),key=lambda k:(-abs(f['t'][k]),k)):
        u,v=map(int,f['edges'][j]);a,b=find(u),find(v)
        if a!=b:parent[a]=b;adj[u].append((v,f['t'][j]));adj[v].append((u,f['t'][j]))
    C=np.zeros((N,N))
    for i in range(N):
        def walk(u,prev,p):
            C[i,u]=p
            for v,t in adj[u]:
                if v!=prev:walk(v,u,p*t)
        walk(i,-1,1.)
    return C

def pack(fs):
    T=lambda a,d:torch.tensor(np.array(a),dtype=d)
    uv=np.array([f['edges'] for f in fs]);src=np.stack([uv[:,:,0],uv[:,:,1]],-1).reshape(-1,2*E);dst=np.stack([uv[:,:,1],uv[:,:,0]],-1).reshape(-1,2*E)
    inc=(dst[:,None,:]==np.arange(N)[None,:,None]).astype(float); degree=inc.sum(-1)/4
    return dict(src=T(src,torch.long),inc=T(inc,torch.float32),deg=T(np.take_along_axis(degree,src,1),torch.float32),t=T([np.repeat(f['t'],2) for f in fs],torch.float32),C=T([f['C'] for f in fs],torch.float32),conn=T([f['conn'] for f in fs],torch.bool))

def subset(d,idx):return {k:v[idx] for k,v in d.items()}

class Student(nn.Module):
    def __init__(self,name):
        super().__init__();w=4 if name=='P' else 16;self.blocks=nn.ModuleList(nn.Sequential(nn.Linear(4,w),nn.Tanh(),nn.Linear(w,1)) for _ in range(1 if name=='R' else 4));self.macs=5*w
        for b in self.blocks:nn.init.zeros_(b[-1].weight);nn.init.zeros_(b[-1].bias)
    def forward(self,d):return propagate(d,4,self.blocks)

def propagate(d,depth,blocks=None):
    t=d['t'][:,None,:].expand(-1,N,-1);src=d['src'][:,None,:].expand(-1,N,-1);inc=d['inc'];clamp=(src==torch.arange(N)[None,:,None]);reach=d['conn'].gather(2,src);m=clamp.float();rev=torch.arange(2*E)^1;diag=torch.eye(N,dtype=torch.bool)[None];out=[]
    for k in range(depth):
        incoming=torch.atanh((t*m).clamp(-.999999,.999999));total=torch.bmm(incoming,inc.transpose(1,2));b=torch.tanh(total.gather(2,src)-incoming[:,:,rev]);
        if blocks is not None:
            x=torch.stack((b,m,t,d['deg'][:,None,:].expand_as(t)),-1);b=(b+.25*torch.tanh(blocks[min(k,len(blocks)-1)](x).squeeze(-1))).clamp(-.999,.999)
        m=torch.where(clamp,torch.ones_like(b),torch.where(reach,b,torch.zeros_like(b)));c=torch.tanh(torch.bmm(torch.atanh((t*m).clamp(-.999999,.999999)),inc.transpose(1,2)));out.append(torch.where(diag,torch.ones_like(c),torch.where(d['conn'],c,torch.zeros_like(c))))
    return out

def policy(C,truth,qr,force=None):
    a=2*qr-1;est=C*a[None,:];j=np.argmax(abs(est),axis=1) if force is None else np.full(N,force,dtype=int);idx=np.arange(N);s=np.where(abs(est[idx,j])<1e-10,0,np.sign(est[idx,j])).astype(int);v=.5+.5*a[j]*s*truth[idx,j];q=.5+.5*a[j]*abs(truth[idx,j]);return dict(query=j.tolist(),sign=s.tolist(),reward=v.tolist(),query_only=q.tolist(),mean=float(v.mean()),qmean=float(q.mean()),mae=float(abs(C-truth).mean()))

def report_family(f):
    C=f['C'];qr=f['qr'];oracle=policy(C,C,qr);best=max((policy(C,C,qr,j) for j in range(N)),key=lambda x:x['mean']);direct=policy(np.eye(N),C,qr);m=policy(np.zeros_like(C),C,qr);return dict(seed=f['seed'],basis=f['basis'],edges=f['edges'].tolist(),couplings=f['t'].tolist(),rel=f['rel'].tolist(),reports=f['report'].tolist(),qr=qr.tolist(),truth=C.tolist(),arms=dict(J=oracle,M=m,fixed=best,direct=direct,path=policy(path(f),C,qr)))

train=[family(i) for i in range(112001,112193)];dev=[family(i) for i in range(113001,113065)];cal=[family(i) for i in range(114001,114065)];audit_result=audit([family(i) for i in range(111001,111009)])
tr,dd,cc=map(pack,(train,dev,cal));rows={'dev':[report_family(f) for f in dev],'cal':[report_family(f) for f in cal]}
@torch.no_grad()
def add_arms(fs,d,rs,key,model=None):
    pred=propagate(d,8) if model is None else model(d)
    for k,v in enumerate(pred):
        if model is None and k+1 not in (1,2,4,8):continue
        for f,r,C in zip(fs,rs,v.numpy()):r['arms'][key+str(k+1)]=policy(C,f['C'],f['qr'])
    return [float((v-d['C']).abs().mean()) for v in pred]
for fs,d,rs in [(dev,dd,rows['dev']),(cal,cc,rows['cal'])]:add_arms(fs,d,rs,'BP')
print('AUDIT',audit_result,flush=True)
fits=[]
for seed in SEEDS:
    g=torch.Generator().manual_seed(seed+10000);batches=torch.randint(len(train),(256,16),generator=g)
    for name in ('R','U','P'):
        torch.manual_seed(seed);m=Student(name);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001)
        for idx in batches:
            d=subset(tr,idx);loss=(torch.stack(m(d))-d['C'][None]).square().mean();opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():errs=[float((v-tr['C']).abs().mean()) for v in m(tr)]
        key=f'{name}{seed}_';f=dict(key=key,params=sum(p.numel() for p in m.parameters()),macs_per_arc=m.macs,train_mae=errs,loss=float(loss.detach()),weight_sha256=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in m.state_dict().values())).hexdigest(),weights={k:v.tolist() for k,v in m.state_dict().items()});fits.append(f)
        for fs,d,rs in [(dev,dd,rows['dev']),(cal,cc,rows['cal'])]:add_arms(fs,d,rs,key,m)
        print('FIT',key,errs,flush=True)

def avg(a):return float(np.mean(a))
def val(r,k,field='mean'):
    if k[0] in 'RUP' and len(k)==2:return avg([r['arms'][f'{k[0]}{s}_{k[1]}'][field] for s in SEEDS])
    return r['arms'][k][field]
D=rows['dev'];C=rows['cal'];names=['J','M','fixed','direct','path','BP1','BP2','BP4','BP8']+[m+str(i) for m in ('R','U','P') for i in range(1,5)]
summary={k:{f:avg([val(r,k,f) for r in D]) for f in ('mean','qmean','mae')} for k in names}
contrasts=[('R4','BP4'),('R4','R2'),('R4','U4'),('R4','P4'),('J','M'),('J','fixed'),('J','BP4'),('J','path')];effects={}
for a,b in contrasts:
    d=np.array([val(r,a)-val(r,b) for r in D]);effects[a+'-'+b]=dict(mean=avg(d),win=int(sum(d>1e-10)),tie=int(sum(abs(d)<=1e-10)),loss=int(sum(d< -1e-10)))
def sh(r):return [r['arms'][f'R{s}_4']['mean']-r['arms']['R1101_4']['mean'] for s in SEEDS[1:]]
external=max(abs(x) for r in C for x in sh(r));frac=lambda x:f'{round(x*1e6)}/1000000'
pilot=dict(schema_version=1,experiment_id='SW-ROTATE-11',independent_unit='procedural coded graph family; shared fits and generator independence unaudited',alpha='0.05',scientific_min_effect='0.08',target_effect='0.15',measurement_resolution='1/1000000',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=8,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,external_sham_floor=frac(external),external_sham_source='64 disjoint calibration families; maximum absolute R4 seed-swap variation; shared fits and independence unaudited',pilot=[dict(unit_id=str(r['seed']),paired_effect=frac(val(r,'R4')-val(r,'BP4')),sham_effects=[frac(x) for x in sh(r)]) for r in D])
route={k:dict(recovery=0,corruption=0,optimal0=0,optimal1=0) for k in ('R4-BP4','R4-R2')}
for r in D:
    j=np.array(r['arms']['J']['reward'])
    for s in SEEDS:
        a=np.array(r['arms'][f'R{s}_4']['reward']);post=abs(a-j)<1e-10
        for key,pre0 in [('R4-BP4',r['arms']['BP4']['reward']),('R4-R2',r['arms'][f'R{s}_2']['reward'])]:
            pre=abs(np.array(pre0)-j)<1e-10;z=route[key];z['recovery']+=int(sum(~pre&post));z['corruption']+=int(sum(pre&~post));z['optimal0']+=int(sum(pre));z['optimal1']+=int(sum(post))
headroom=summary['J']['mean']-max(summary['BP'+str(d)]['mean'] for d in (1,2,4,8));fixedgap=summary['J']['mean']-summary['fixed']['mean'];fit_gate=all(f['train_mae'][-1]<=.04 for f in fits)
meta=dict(python=sys.version.split()[0],torch=torch.__version__,numpy=np.__version__,audit=audit_result,train_families=len(train),dev_families=len(dev),cal_families=len(cal),fits=[{k:v for k,v in f.items() if k!='weights'} for f in fits],summary=summary,effects=effects,routing=route,external_sham=external,analytic_headroom=headroom,fixed_gap=fixedgap,fit_gate=fit_gate,advancement_gate=bool(headroom>=.08 and fixedgap>=.08 and fit_gate and effects['R4-BP4']['mean']>=.08 and effects['R4-BP4']['mean']>max(external,max(abs(x) for r in D for x in sh(r)))))
for name,obj in [('summary',meta),('pilot',pilot),('rows',rows),('weights',fits)]: (OUT/(name+'.json')).write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
print(json.dumps(meta,sort_keys=True,indent=2),flush=True)
