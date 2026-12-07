"""SW-ROTATE-08: uncertain graph, constant public evidence, learned belief updates."""
import json, math, random, itertools, hashlib, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
L,N,K=6,8,13
SEEDS=(801,802,803)
OUT=Path(sys.argv[1] if len(sys.argv)>1 else 'results'); OUT.mkdir(parents=True,exist_ok=True)

def family(seed):
    rng=random.Random(seed); perms=[]
    for l in range(L):
        a=list(range(N)); b=a.copy();rng.shuffle(a);rng.shuffle(b);perms.append([a,b])
    prior=[rng.choice((2,4,6))/8 for _ in range(L)]
    report=[rng.randrange(2) for _ in range(L)]
    rel=[rng.choice((5,6,7))/8 for _ in range(L)]
    qr=[rng.choice((6,7))/8 for _ in range(L)]
    features=[]; probs=[]; likelihood=[]
    for k in range(K):
        q,o=divmod(k,2); f=[]; ps=[]
        for l in range(L):
            p,b,r=prior[l],report[l],rel[l]
            a=p*(r if b else 1-r); c=(1-p)*(1-r if b else r)
            z=a/(a+c); flag=int(q==l); obs=o if flag else 0
            if flag:
                u=z*(qr[l] if obs else 1-qr[l]);v=(1-z)*(1-qr[l] if obs else qr[l]);likelihood.append(u+v);z=u/(u+v)
            f.append([p,b,r,flag,obs,qr[l]]);ps.append(z)
        features.append(f);probs.append(ps)
    assert len(likelihood)==12 and np.allclose(np.array(likelihood).reshape(6,2).sum(1),1)
    warm=[]
    for s in range(N):
        path=[s]
        for l in range(L):path.append(perms[l][report[l]][path[-1]])
        warm.append(np.eye(N)[path].tolist())
    return dict(seed=seed,perms=perms,features=features,probs=probs,likelihood=likelihood,warm=warm)

def pack(fs):
    T=lambda x,d:torch.tensor(x,dtype=d)
    return dict(f=T([x['features'] for x in fs],torch.float32),p=T([x['probs'] for x in fs],torch.float64),inv=T([np.argsort(x['perms'],axis=-1) for x in fs],torch.long),warm=T([x['warm'] for x in fs],torch.float64),lik=T([x['likelihood'] for x in fs],torch.float64))

def step(h,p,inv):
    prev=h[:,:L]; a=prev.gather(2,inv[:,:,0]); b=prev.gather(2,inv[:,:,1]);return torch.cat([h[:,:1],a*(1-p[:,:,None])+b*p[:,:,None]],1)

def exact(h,p,inv):
    states=[]
    for _ in range(L):h=step(h,p,inv);states.append(h)
    return states

def batch(d,idx):
    f=idx//(N*K);s=idx//K%N;k=idx%K
    return d['f'][f,k],d['p'][f,k],d['inv'][f],d['warm'][f,s]

def full(d,i):return batch(d,torch.arange(i*N*K,(i+1)*N*K))

def brute(f,s,k):
    p=f['probs'][k];out=np.zeros(N)
    for bits in itertools.product(range(2),repeat=L):
        n=s;w=1.
        for l,b in enumerate(bits):n=f['perms'][l][b][n];w*=p[l] if b else 1-p[l]
        out[n]+=w
    return out

train=[family(i) for i in range(81001,81193)]
dev=[family(i) for i in range(82001,82065)]
cal=[family(i) for i in range(83001,83065)]
tr,dd,cc=map(pack,(train,dev,cal))
checks=0
for i in range(8):
    x,p,inv,h=full(tr,i);z=exact(h,p,inv)[-1][:,-1].numpy().reshape(N,K,N)
    for s,k in itertools.product(range(N),range(K)):
        assert np.max(np.abs(z[s,k]-brute(train[i],s,k)))<1e-12;checks+=1

class Net(nn.Module):
    def __init__(self,name):
        super().__init__();width=2 if name=='P' else 16
        self.blocks=nn.ModuleList(nn.Sequential(nn.Linear(6,width),nn.Tanh(),nn.Linear(width,1),nn.Sigmoid()) for _ in range(1 if name=='R' else L))
    def forward(self,x,h,inv):
        hs=[];ps=[]
        for t in range(L):
            p=self.blocks[min(t,len(self.blocks)-1)](x).squeeze(-1);h=step(h,p,inv);hs.append(h);ps.append(p)
        return hs,ps

# Decision and exact common query probabilities: no hidden evidence in selection.
def choose(z,lik):
    z=z[:,:12].reshape(N,L,2,N);lik=lik.reshape(L,2)
    score=(z.max(-1).values*lik[None]).sum(-1);q=score.argmax(-1);b=z[torch.arange(N),q].argmax(-1)
    return torch.cat([q[:,None],b],1)

def score(act,truth,lik):
    q=act[:,0];a=act[:,1:];z=truth[:,:12].reshape(N,L,2,N)[torch.arange(N),q];w=lik.reshape(L,2)[q]
    return (z.gather(-1,a[:,:,None]).squeeze(-1)*w).sum(-1)

def exact_decode(act,truth):
    q=act[:,0];a=truth[:,:12].reshape(N,L,2,N)[torch.arange(N),q].argmax(-1)
    return torch.cat([q[:,None],a],1)

def hbin(p):return -(p*torch.log2(p)+(1-p)*torch.log2(1-p))

def entropy_act(f,z):
    p=torch.tensor(f['probs'],dtype=torch.float64);w=torch.tensor(f['likelihood']).reshape(L,2)
    after=p[:12].reshape(L,2,L)[torch.arange(L),:,torch.arange(L)]
    gain=hbin(p[12])-(hbin(after)*w).sum(1);q=int(gain.argmax());return exact_decode(torch.tensor([[q,0,0]]*N),z)

@torch.no_grad()
def structural(fs,d,fixedq=None):
    rows=[]
    for i,f in enumerate(fs):
        _,p,inv,h=full(d,i);hs=exact(h,p,inv);z=hs[-1][:,-1].reshape(N,K,N);w=d['lik'][i]
        teacher=choose(z,w);trunc=choose(hs[2][:,-1].reshape(N,K,N),w)
        qs=[float(score(exact_decode(torch.tensor([[q,0,0]]*N),z),z,w).mean()) for q in range(L)]
        row=dict(seed=f['seed'],teacher=float(score(teacher,z,w).mean()),trunc=float(score(trunc,z,w).mean()),entropy=float(score(entropy_act(f,z),z,w).mean()),no_query=float(z[:,12].max(-1).values.mean()),query_values=qs)
        if fixedq is not None:row['fixed']=qs[fixedq]
        rows.append(row)
    return rows
st=structural(train,tr);fixedq=int(np.argmax(np.mean([r['query_values'] for r in st],0)))
sd=structural(dev,dd,fixedq);sc=structural(cal,cc,fixedq)
headroom=float(np.mean([r['teacher']-r['trunc'] for r in sd]));print('structural',checks,'fixed',fixedq,'headroom',headroom,flush=True)

@torch.no_grad()
def fidelity(m):
    err=[];tv=[]
    for idx in torch.arange(len(train)*N*K).split(512):
        x,p,inv,h=batch(tr,idx);hs,ps=m(x,h.float(),inv);z=exact(h,p,inv)[-1][:,-1]
        err.append((torch.stack(ps).double()-p[None]).abs().mean((0,2)))
        tv.append((hs[-1][:,-1].double()-z).abs().sum(-1)/2)
    return float(torch.cat(err).mean()),float(torch.cat(tv).mean())

models={};fits=[]
for seed in SEEDS:
    g=torch.Generator().manual_seed(seed+17000);indices=torch.randint(len(train)*N*K,(512,64),generator=g)
    for name in ('R','U','P'):
        torch.manual_seed(seed);m=Net(name);opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.0001)
        for idx in indices:
            x,p,inv,h=batch(tr,idx);p=p.float();h=h.float();target=exact(h,p,inv);hs,ps=m(x,h,inv)
            loss=(torch.stack(hs)-torch.stack(target)).square().mean()+.5*(torch.stack(ps)-p[None]).square().mean()
            opt.zero_grad();loss.backward();opt.step()
        e,t=fidelity(m);digest=hashlib.sha256(b''.join(v.detach().numpy().tobytes() for v in m.state_dict().values())).hexdigest()
        r=dict(name=name,seed=seed,params=sum(v.numel() for v in m.parameters()),macs_per_layer=7*(2 if name=='P' else 16),local_mae=e,terminal_tv=t,weight_sha256=digest,loss=float(loss.detach()));fits.append(r);models[name+str(seed)]=m;print('fit',r,flush=True)

def sham(m,x,inv,hs,perm):
    h=hs[1];disp=hs[2]-h;delta=disp[:,:,perm];new=(h+delta).clamp_min(0);norm=new.sum(-1,keepdim=True);new=torch.where(norm>0,new/norm.clamp_min(1e-20),h);new[:,0]=h[:,0]
    measured=(new-h); stats=[float(v) for v in [disp.square().sum(-1).sqrt().mean(),measured.square().sum(-1).sqrt().mean(),(measured-disp).square().sum(-1).sqrt().mean(),(measured.square().sum(-1)==0).float().mean()]]
    for t in range(3,6):new=step(new,m.blocks[min(t,len(m.blocks)-1)](x).squeeze(-1),inv)
    return new,stats

@torch.no_grad()
def evaluate(fs,d,struct):
    rows=[]
    for i,f in enumerate(fs):
        x,p,inv,h=full(d,i);truth=exact(h,p,inv)[-1][:,-1].reshape(N,K,N);w=d['lik'][i];teacher=choose(truth,w);oracle=score(teacher,truth,w)
        row=dict(struct[i],models={});rng=random.Random(f['seed']+810000);perms=[rng.sample(range(N),N) for _ in range(2)]
        for key,m in models.items():
            hs,ps=m(x,h.float(),inv);acts=[choose(z[:,-1].reshape(N,K,N).double(),w) for z in hs];rw=[score(a,truth,w) for a in acts];query=[score(exact_decode(a,truth),truth,w) for a in acts];good3=(oracle-rw[2]).abs()<1e-12;good6=(oracle-rw[5]).abs()<1e-12
            rec=dict(actions=[a.tolist() for a in acts],reward=[float(v.mean()) for v in rw],query_only=[float(v.mean()) for v in query],tv=[float((z[:,-1].double().reshape(N,K,N)-truth).abs().sum(-1).mean()/2) for z in hs],local_mae=[float((v.double()-p).abs().mean()) for v in ps],recovery=int((~good3&good6).sum()),corruption=int((good3&~good6).sum()),optimal3=int(good3.sum()),optimal6=int(good6.sum()),changed_branches=int((acts[2][:,1:]!=acts[5][:,1:]).sum()),reward_delta=(rw[5]-rw[2]).tolist())
            if key.startswith('R'):
                # Same nominal forward pass count; freeze discards last three outputs.
                rec['freeze']=rec['reward'][2];rec['shams']=[]
                for perm in perms:
                    y,st=sham(m,x,inv,hs,perm);a=choose(y[:,-1].reshape(N,K,N).double(),w);rec['shams'].append(dict(perm=perm,actions=a.tolist(),reward=float(score(a,truth,w).mean()),dose=st))
            row['models'][key]=rec
        rows.append(row)
    return rows
rows=evaluate(dev,dd,sd);crows=evaluate(cal,cc,sc)

def mean(xs):return float(np.mean(xs))
def val(r,a,d,k='reward'):return mean([r['models'][a+str(s)][k][d-1] for s in SEEDS])
def sh(r,j):return mean([r['models']['R'+str(s)]['shams'][j]['reward'] for s in SEEDS])
contrasts={'R6-R3':lambda r:val(r,'R',6)-val(r,'R',3),'R6-U6':lambda r:val(r,'R',6)-val(r,'U',6),'R6-P6':lambda r:val(r,'R',6)-val(r,'P',6),'R6-fixed':lambda r:val(r,'R',6)-r['fixed'],'R6-entropy':lambda r:val(r,'R',6)-r['entropy'],'R6-R3-query':lambda r:val(r,'R',6,'query_only')-val(r,'R',3,'query_only'),'R6-freeze':lambda r:val(r,'R',6)-val(r,'R',3),'R6-shams':lambda r:val(r,'R',6)-(sh(r,0)+sh(r,1))/2}
summary={a:{k:[mean([val(r,a,d,k) for r in rows]) for d in range(1,7)] for k in ('reward','query_only','tv','local_mae')} for a in ('R','U','P')}
for k in ('teacher','trunc','entropy','no_query','fixed'):summary[k]=mean([r[k] for r in rows])
summary['shams']=[mean([sh(r,j) for r in rows]) for j in range(2)]
summary['dose']=[mean([r['models']['R'+str(s)]['shams'][j]['dose'][k] for r in rows for s in SEEDS for j in range(2)]) for k in range(4)]
summary['routing']={a:{k:sum(r['models'][a+str(s)][k] for r in rows for s in SEEDS) for k in ('recovery','corruption','optimal3','optimal6','changed_branches')} for a in ('R','U','P')}
effects={}
for k,fn in contrasts.items():
    x=[fn(r) for r in rows];effects[k]=dict(mean=mean(x),win=sum(v>1e-12 for v in x),tie=sum(abs(v)<=1e-12 for v in x),loss=sum(v< -1e-12 for v in x))
external=max(abs(sh(r,0)-sh(r,1)) for r in crows);q=lambda x:str(round(x*1e6))+'/1000000'
pilot=dict(schema_version=1,experiment_id='SW-ROTATE-08',independent_unit='procedural graph family; shared fits, independence unaudited',alpha='0.05',scientific_min_effect='0.08',target_effect='0.15',measurement_resolution='1/1000000',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=8,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,external_sham_floor=q(external),external_sham_source='64 disjoint calibration graph families, maximum absolute paired projected-direction sham contrast; independence unaudited',pilot=[dict(unit_id=str(r['seed']),paired_effect=q(contrasts['R6-R3'](r)),sham_effects=[q(sh(r,0)-sh(r,1)),q(sh(r,1)-sh(r,0))]) for r in rows])
meta=dict(python=sys.version.split()[0],torch=torch.__version__,checks=checks,headroom=headroom,fixedq=fixedq,fidelity_gate=all(r['local_mae']<=.04 and r['terminal_tv']<=.08 for r in fits),headroom_gate=headroom>=.08,fits=fits,summary=summary,effects=effects,external_sham=external)
for n,obj in [('summary',meta),('pilot',pilot),('rows',dict(dev=rows,calibration=crows))]:
    (OUT/(n+'.json')).write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
print(json.dumps(meta,indent=2,sort_keys=True),flush=True)
