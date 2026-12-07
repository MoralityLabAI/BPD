"""SW-ROTATE-07: structured routing, fidelity-gated length transfer."""
import hashlib, json, random, sys, zlib, base64
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(sys.argv[1] if len(sys.argv)>1 else 'results')
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
N=8
SEEDS=[711,712,713]
KINDS={'R':(48,1),'U':(48,3),'P':(16,3)}

def family(seed):
    r=random.Random(seed); edges=[]
    for _ in range(6):
        a=list(range(N)); r.shuffle(a); edges.append(a)
    cq=r.choice([18,25,32]); deadline=r.randint(1,3); quality=[]; debt=[]
    for _ in range(N):
        q=r.randint(11,14); quality.extend([q,r.randint(max(13,q),15)]); debt.extend([0,r.randint(1,2)])
    return dict(seed=seed,edges=edges,cq=cq,deadline=deadline,quality=quality,debt=debt)

def tensors(fs, depth):
    es=torch.tensor([f['edges'][:depth] for f in fs]).repeat_interleave(N,0)
    y=torch.arange(N).repeat(len(fs)); routes=[]; z=y
    for t in range(depth):
        z=es[:,t].gather(1,z[:,None]).squeeze(1); routes.append(z)
    route=torch.stack(routes,1)
    q=torch.tensor([f['quality'] for f in fs]).repeat_interleave(N,0)-8
    mask=torch.tensor([[d<f['deadline'] for d in f['debt']] for f in fs]).repeat_interleave(N,0)
    c=torch.tensor([f['cq'] for f in fs]).repeat_interleave(N); wrong=(32-c)//7
    return es,y,route,q,mask,c,wrong

def scores(p,q,c,w):
    return (w[:,None]+(c-w)[:,None]*p.repeat_interleave(2,1))*q

def true_scores(z,q,c,w):
    return scores(F.one_hot(z,N).long(),q,c,w)

class Student(nn.Module):
    def __init__(self,width,blocks):
        super().__init__(); self.blocks=nn.ModuleList(nn.Sequential(nn.Linear(24,width),nn.ReLU(),nn.Linear(width,1)) for _ in range(blocks))
    def forward(self,es,y):
        p=F.one_hot(y,N).float(); out=[]; src=torch.eye(N).expand(len(y),N,N)
        for t in range(es.shape[1]):
            d=es[:,t]; x=torch.cat([p[:,None,:].expand(-1,N,-1),src,F.one_hot(d,N).float()],2)
            edge=self.blocks[min(t,len(self.blocks)-1)](x).squeeze(-1)
            p=torch.zeros_like(edge).scatter(1,d,edge).softmax(1); out.append(p)
        return out

def gather(data,ix): return tuple(a[ix] for a in data)
def predict(p,data,t):
    _,_,route,q,m,c,w=data
    j=scores(p,q,c,w).masked_fill(~m,-1e9).argmax(1)
    assert m.gather(1,j[:,None]).all()
    reward=true_scores(route[:,t],q,c,w).gather(1,j[:,None]).squeeze(1)
    ok=p.argmax(1)==route[:,t]
    return j,reward,ok

def evaluate(model,data):
    with torch.no_grad():
        ps=model(data[0],data[1]); ans=[predict(p,data,t) for t,p in enumerate(ps)]
    return ps,ans

def family_rows(ans):
    return [[int(x) for x in r] for r in torch.stack([2048+ans[1].reshape(-1,N).sum(1),ans[2].reshape(-1,N).sum(1)],1).tolist()]

def baseline(data,t,p=None):
    route=data[2]; q,m,c,w=data[3:]; n=len(route)//N
    if p is None:p=F.one_hot(route[:,t],N).float()
    _,r,ok=predict(p,data,t)
    best=q.masked_fill(~m,-100).reshape(-1,N,2).amax(2).topk(2,dim=1).values
    fixed=2048+32*best[::N].sum(1)
    entropy=q.masked_fill(~m,-100).argmax(1)
    e=true_scores(route[:,t],q,c,w).gather(1,entropy[:,None]).squeeze(1)
    return dict(teacher=[a[0] for a in family_rows((None,r,ok))],fixed=fixed.tolist(),entropy=(2048+e.reshape(n,N).sum(1)).tolist())

def relabel(fs,salt):
    out=[]; maps=[]
    for f in fs:
        p=list(range(N)); random.Random(f['seed']+salt).shuffle(p); inv=[p.index(i) for i in range(N)]
        g=dict(f); g['edges']=[[p[a[inv[i]]] for i in range(N)] for a in f['edges']]
        for key in ['quality','debt']:g[key]=[f[key][2*inv[i]+s] for i in range(N) for s in range(2)]
        out.append(g); maps.append(p)
    return out,maps

def stats(xs,den):
    return dict(mean=sum(xs)/len(xs)/den,win=sum(x>0 for x in xs),tie=sum(x==0 for x in xs),loss=sum(x<0 for x in xs))

def save(name,obj): (OUT/name).write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')

train=[family(i) for i in range(71001,71257)]; dev=[family(i) for i in range(72001,72065)]; cal=[family(i) for i in range(73001,73065)]
assert len({tuple(tuple(x) for x in f['edges'][:3]) for f in train+dev+cal})==384
tr=tensors(train,3); dv=tensors(dev,3)
# Verify hop labels and the reward formula by independent hidden-context enumeration.
checks=0
for fs,dt in [(train,tr),(dev,dv)]:
    for i,f in enumerate(fs):
        for y in range(N):
            z=y
            for t in range(3):
                z=f['edges'][t][z]; assert z==int(dt[2][i*N+y,t]); checks+=1
for f in train[:8]:
    for y in range(N):
        z=y
        for a in f['edges'][:3]:z=a[z]
        for j,q in enumerate(f['quality']):
            if f['debt'][j]>=f['deadline']:continue
            mass=0
            for c in range(N):
                t=c
                for a in f['edges'][:3]:t=a[t]
                cy=f['cq'] if c==y else (32-f['cq'])//7
                for bit in [0,1]:
                    for obs in [0,1]:
                        wt=cy*(q if obs==bit else 16-q)
                        mass+=wt*(2*int(obs==bit) if t==j//2 else 1)
            assert mass//4==256+(f['cq'] if j//2==z else (32-f['cq'])//7)*(q-8) and mass%4==0
            checks+=1

fits=[]; models={}; short={}
for seed in SEEDS:
    gen=torch.Generator().manual_seed(seed+10000); batches=torch.randint(len(tr[1]),(600,128),generator=gen)
    for name,(width,blocks) in KINDS.items():
        torch.manual_seed(seed); model=Student(width,blocks); opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.0001)
        for ix in batches:
            dt=gather(tr,ix); es,y,route,q,m,c,w=dt; ps=model(es,y); loss=0.
            for t,p in enumerate(ps):
                ce=F.nll_loss(p.clamp_min(1e-12).log(),route[:,t]); target=true_scores(route[:,t],q,c,w).float()
                mse=((scores(p,q,c,w)-target)[m]/224).square().mean(); loss=loss+(ce+.5*mse)/3
            opt.zero_grad(); loss.backward(); opt.step()
        _,ta=evaluate(model,tr); _,da=evaluate(model,dv)
        acc=lambda aa:[float(a[2].float().mean()) for a in aa]
        digest=hashlib.sha256()
        for n,v in model.state_dict().items():digest.update(n.encode());digest.update(v.detach().numpy().tobytes())
        key=name+str(seed); row=dict(key=key,parameters=sum(p.numel() for p in model.parameters()),mac_per_hop=N*25*width,train=acc(ta),dev=acc(da),weight_sha256=digest.hexdigest())
        fits.append(row); models[key]=model; short[key]=[family_rows(a) for a in da]
        print(key,row['train'],row['dev'],flush=True)

fid=all(min(f['train']+f['dev'])>=.95 for f in fits)
# Analytic gate before opening learned long-route outputs.
d6=tensors(dev,6); b6=baseline(d6,5); trunc=baseline(d6,5,F.one_hot(d6[2][:,2],N).float())['teacher']
gap=sum(a-b for a,b in zip(b6['teacher'],trunc))/64/4096
passed=fid and gap>=.08
meta=dict(python=sys.version.split()[0],torch=torch.__version__,checks=checks,fits=fits,fidelity_gate=fid,analytic_gap=gap,long_gate=passed)
short_rows=[dict(seed=f['seed'],arms={k:[a[i] for a in v] for k,v in short.items()}) for i,f in enumerate(dev)]
if passed:
    def long_rows(fs):
        dt=tensors(fs,6); b=baseline(dt,5); rr=[dict(seed=f['seed'],teacher=b['teacher'][i],fixed=b['fixed'][i],entropy=b['entropy'][i],arms={}) for i,f in enumerate(fs)]
        for key,model in models.items():
            ps,ans=evaluate(model,dt); vals=[family_rows(a) for a in ans]
            t3=predict(ps[2],dt,5); vt=family_rows(t3)
            es=dt[0].clone(); es[:,3:]=torch.arange(N); ident=model(es,dt[1])[-1].detach(); vi=family_rows(predict(ident,dt,5))
            rot=family_rows(predict(ps[-1].roll(1,1),dt,5))
            sh=[]
            if key.startswith('R'):
                for salt in [110000,220000]:
                    ff,_=relabel(fs,salt); sd=tensors(ff,6); _,aa=evaluate(model,sd); sh.append(family_rows(aa[-1]))
            for i,r in enumerate(rr):
                before=t3[2].reshape(-1,N)[i]; after=ans[-1][2].reshape(-1,N)[i]
                r['arms'][key]=dict(depth=[v[i] for v in vals],trunc=vt[i],identity=vi[i],rotated=rot[i],shams=[x[i] for x in sh],recovery=int((~before&after).sum()),corruption=int((before&~after).sum()))
        return rr
    rows=long_rows(dev); calrows=long_rows(cal)
    def v(r,k,d=6,field='depth',idx=0):
        return sum((r['arms'][k+str(s)][field][d-1 if field=='depth' else idx][0] if field in ['depth','shams'] else r['arms'][k+str(s)][field][0]) for s in SEEDS)
    fun={'R6-R3trunc':lambda r:v(r,'R')-v(r,'R',field='trunc'),'R6-U6':lambda r:v(r,'R')-v(r,'U'),'R6-P6':lambda r:v(r,'R')-v(r,'P'),'R6-identity6':lambda r:v(r,'R')-v(r,'R',field='identity'),'R3-U3':lambda r:v(r,'R',3)-v(r,'U',3),'R3-P3':lambda r:v(r,'R',3)-v(r,'P',3),'R6-fixed':lambda r:v(r,'R')-3*r['fixed'],'R6-entropy':lambda r:v(r,'R')-3*r['entropy']}
    sham=lambda r:[v(r,'R',field='shams',idx=i)-v(r,'R') for i in range(2)]
    summary={}
    for k in KINDS:
        summary[k]=[dict(reward=sum(v(r,k,d) for r in rows)/64/12288,accuracy=sum(r['arms'][k+str(s)]['depth'][d-1][1] for r in rows for s in SEEDS)/(64*3*N)) for d in range(1,7)]
    for k in ['teacher','fixed','entropy']:summary[k]=sum(r[k] for r in rows)/64/4096
    for field in ['trunc','identity','rotated']:summary[field]=sum(v(r,'R',field=field) for r in rows)/64/12288
    summary['recovery']=sum(r['arms']['R'+str(s)]['recovery'] for r in rows for s in SEEDS); summary['corruption']=sum(r['arms']['R'+str(s)]['corruption'] for r in rows for s in SEEDS)
    effects={k:stats([f(r) for r in rows],12288) for k,f in fun.items()}
    external=max(abs(x) for r in calrows for x in sham(r))
    pilot=dict(schema_version=1,experiment_id='SW-ROTATE-07',independent_unit='permutation family; shared fitted models, independence unaudited',alpha='0.05',scientific_min_effect='0.08',target_effect='0.15',measurement_resolution='1/12288',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=8,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,external_sham_floor=f'{external}/12288',external_sham_source='64 disjoint calibration families; two semantic-preserving global relabelings; independence unaudited',pilot=[dict(unit_id=str(r['seed']),paired_effect=f'{fun["R6-R3trunc"](r)}/12288',sham_effects=[f'{x}/12288' for x in sham(r)]) for r in rows])
    meta.update(summary=summary,effects=effects,external_sham=external/12288)
    save('pilot.json',pilot); save('rows.json',dict(dev=rows,calibration=calrows))
else:
    save('rows.json',dict(dev_short=short_rows)); meta['stop']='fidelity or analytic headroom gate failed; no learned long readout'
    # Exploratory short contrast; fit-seed swaps as limited shams.
    def shortv(r,k):return sum(r['arms'][k+str(s)][2][0] for s in SEEDS)
    vals=[shortv(r,'R')-shortv(r,'U') for r in short_rows]
    meta['exploratory_R3-U3']=stats(vals,12288)
    pilot=dict(schema_version=1,experiment_id='SW-ROTATE-07-short-exploratory',independent_unit='permutation family; shared fitted models, independence unaudited',alpha='0.05',scientific_min_effect='0.08',target_effect='0.15',measurement_resolution='1/12288',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=8,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,pilot=[dict(unit_id=str(r['seed']),paired_effect=f'{d}/12288',sham_effects=[f'{3*(r["arms"]["R"+str(s)][2][0]-r["arms"]["R711"][2][0])}/12288' for s in SEEDS[1:]]) for r,d in zip(short_rows,vals)])
    save('pilot.json',pilot)
save('summary.json',meta)
raw=(OUT/'rows.json').read_bytes(); (OUT/'rows.zlib.b64').write_text(base64.b64encode(zlib.compress(raw,9)).decode()+'\n')
print(json.dumps(meta,indent=2,sort_keys=True))
