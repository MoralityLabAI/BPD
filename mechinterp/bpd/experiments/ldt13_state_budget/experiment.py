"""LDT13: observation-dependent compute scheduling. Development-only CPU pilot."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

H = (1,2,4,8,16)
HEAD = .5
ROOTS = {'train':list(range(4101,4173)), 'dev':list(range(5101,5125)), 'pilot':list(range(6101,6165))}

def world(root, split):
    r=np.random.default_rng(root+20261129); pilot=split=='pilot'
    g=int(r.integers(2,5 if pilot else 4)); tail=int(r.integers(6,9) if pilot else r.integers(4,7)); k=g+tail;n=1<<k
    c=int(r.integers(1,4)); frac=[.25,.5,.75][root%3]; off=int(r.integers(0,1<<g)); family=(root//3)%(3 if pilot else 2); easy=1 if (root//9)%2 else -1
    a=max(1,round([1.4,2.2,3.2,4.8][(root//18)%4]*tail*c));b=max(1,round(a*[.8,1,1.2][(root//72)%3]));s=max(a,b)
    gate=((np.arange(1<<g)+off)%(1<<g))<frac*(1<<g); ids=np.arange(n);low=ids&((1<<tail)-1); counts=np.array([int(z).bit_count() for z in low]);top=low>>(tail-1)
    hard=[counts%2==1,counts>tail//2,np.where(top, (counts-top)%2==1,counts-top>(tail-1)//2)][family]
    good=np.where(gate[ids>>tail],hard,easy>0); gain=np.where(good,a,-b).astype(float)
    prob=[good.reshape(1<<t,-1).mean(1) for t in range(k+1)];mean=[gain.reshape(1<<t,-1).mean(1) for t in range(k+1)];stop=[np.maximum(0,m) for m in mean];V=[None]*(k+1);Q=[None]*(k+1)
    for t in range(k,-1,-1):
        q=np.stack([(V[t+d].reshape(1<<t,-1).mean(1)-d*c-stop[t]) if (d:=min(h,k-t)) else np.full(1<<t,-s) for h in H],1);Q[t]=q;V[t]=stop[t]+np.maximum(0,q.max(1))-HEAD
    fixed=np.array([z.mean()-t*c-HEAD for t,z in enumerate(stop)])
    gp=[gate.reshape(1<<t,-1).mean(1) for t in range(g+1)];desc=np.array([g/4,tail/8,c/s,a/s,b/s,easy,frac,off/(1<<g),family==0,family==1,family==2],np.float32)
    return dict(root=root,split=split,g=g,tail=tail,k=k,n=n,c=c,a=a,b=b,s=s,family=family,gain=gain,prob=prob,mean=mean,stop=stop,V=V,Q=Q,fixed=fixed,gp=gp,desc=desc)

def data(w,ids):
    k,g,tail=w['k'],w['g'],w['tail'];n=len(ids);raw=np.zeros((n,13,14),np.float32);state=np.zeros((n,13,21),np.float32);y=np.zeros((n,13,6),np.float32);mask=np.zeros((n,13),bool)
    raw[:,:,:11]=w['desc'];state[:,:,:11]=w['desc']
    for t in range(k+1):
        p=ids>>(k-t);u=max(0,t-g);low=p&((1<<u)-1);counts=np.array([int(z).bit_count() for z in low]);gp=w['gp'][t][p] if t<g else w['gp'][g][p>>u]
        raw[:,t,11]=t/12;raw[:,t,12]=t>0;raw[:,t,13]=p&1 if t else 0
        state[:,t,11:]=np.stack([np.full(n,t/12),np.full(n,max(g-t,0)/4),np.full(n,u/8),np.full(n,(tail-u)/8),gp,np.full(n,t>=g),counts/8,counts%2,(low>>(u-1))&1 if u else np.zeros(n),np.full(n,t==k)],1)
        y[:,t,0]=w['prob'][t][p];y[:,t,1:]=w['Q'][t][p]/w['s'];mask[:,t]=True
    return raw,state,y,mask

class GRU(nn.Module):
    def __init__(self):
        super().__init__();self.core=nn.GRU(14,32,batch_first=True);self.head=nn.Sequential(nn.Linear(32,32),nn.Tanh(),nn.Linear(32,6))
    def forward(self,x):return self.head(self.core(x)[0])
class Structured(nn.Module):
    def __init__(self):
        super().__init__();self.head=nn.Sequential(nn.Linear(21,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,6))
    def forward(self,x):return self.head(x)
class Initial(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.Sequential(nn.Linear(11,32),nn.SiLU(),nn.Linear(32,13))
    def forward(self,x):return self.net(x)

def fit(worlds,seed,epochs):
    torch.manual_seed(seed);models={'raw':GRU(),'structured':Structured()};opts={k:torch.optim.AdamW(v.parameters(),lr=.003) for k,v in models.items()};losses={}
    chunks=[data(w,np.random.default_rng(w['root']+seed*1907).integers(w['n'],size=64)) for w in worlds];raw,state,y,mask=[torch.from_numpy(np.concatenate([x[j] for x in chunks])) for j in range(4)];gen=torch.Generator().manual_seed(seed+9401)
    for _ in range(epochs):
        for ix in torch.randperm(len(raw),generator=gen).split(128):
            q=y[ix][mask[ix]]
            for name,x in [('raw',raw),('structured',state)]:
                p=models[name](x[ix])[mask[ix]];loss=nn.functional.binary_cross_entropy_with_logits(p[:,0],q[:,0])+8*nn.functional.smooth_l1_loss(p[:,1:],q[:,1:]);opts[name].zero_grad();loss.backward();opts[name].step();losses[name]=float(loss.detach())
    m=Initial();opt=torch.optim.AdamW(m.parameters(),lr=.005);x=torch.from_numpy(np.stack([w['desc'] for w in worlds]));tar=np.zeros((len(worlds),13),np.float32);legal=np.zeros_like(tar,dtype=bool)
    for i,w in enumerate(worlds):tar[i,:w['k']+1]=w['fixed']/w['s'];legal[i,:w['k']+1]=True
    yy,ll=torch.from_numpy(tar),torch.from_numpy(legal)
    for _ in range(600):
        loss=nn.functional.mse_loss(m(x)[ll],yy[ll]);opt.zero_grad();loss.backward();opt.step()
    losses['initial']=float(loss.detach());models['initial']=m;return {k:v.eval() for k,v in models.items()},losses

@torch.no_grad()
def evaluate(models,w,seed):
    k,n,c,s=w['k'],w['n'],w['c'],w['s'];ids=np.arange(n);raw,state,_,_=data(w,ids);pred={a:models[a](torch.from_numpy(x)).numpy() for a,x in [('raw',raw),('structured',state)]};root_pred=models['initial'](torch.from_numpy(w['desc'][None,:]))[0,:k+1].numpy();out={};schedules={};gate=w['gp'][w['g']][ids>>w['tail']].astype(bool)
    def score(name,t,calls,readout='oracle'):
        p=ids>>(k-t)
        if readout=='oracle':act=np.array([w['mean'][tt][pp]>0 for tt,pp in zip(t,p)])
        else:
            prob=1/(1+np.exp(-np.clip(pred[readout][ids,t,0],-35,35)));act=prob*w['a']>(1-prob)*w['b']
        out[name]={'net':float((w['gain']*act-t*c-calls*HEAD).mean()),'loops':float(t.mean()),'heads':float(calls.mean()),'accuracy':float((act==(w['gain']>0)).mean()),'easy_loops':float(t[~gate].mean()),'hard_loops':float(t[gate].mean())};schedules[name]=(t.copy(),calls.copy())
    for name,depth in [('fixed0',0),('fixed_gate',w['g']),('fixed_all',k),('root_learned',int(root_pred.argmax())),('root_oracle',int(w['fixed'].argmax()))]:score(name,np.full(n,depth),np.ones(n,int))
    assert abs(out['root_oracle']['net']-w['fixed'].max())<1e-8
    for name in ['oracle_adaptive','oracle_1','raw','structured','raw_1','structured_1']:
        t=np.zeros(n,int);calls=np.zeros(n,int);active=np.ones(n,bool)
        while active.any():
            j=ids[active];z=t[j];calls[j]+=1
            q=np.array([w['Q'][tt][jj>>(k-tt)] for tt,jj in zip(z,j)]) if name.startswith('oracle') else pred[name.split('_')[0]][j,z,1:]*s
            if name.endswith('_1'):q=q[:,:1]
            h=q.argmax(1);d=np.minimum(np.array(H)[h],k-z);cont=(q[np.arange(len(j)),h]>0)&(d>0);active[j[~cont]]=False;t[j[cont]]+=d[cont]
        score(name,t,calls)
        if name in ('raw','structured'):score(name+'_learned_readout',t,calls,name)
    assert abs(out['oracle_adaptive']['net']-w['V'][0][0])<1e-8
    for name in ['raw','structured']:
        t,calls=schedules[name]
        for i in range(4):
            p=np.random.default_rng(7013+seed*1907+w['root']*31+i).permutation(n);z=f'{name}_sham{i}';score(z,t[p],calls[p]);assert out[z]['loops']==out[name]['loops'] and out[z]['heads']==out[name]['heads']
    return dict(root=w['root'],seed=seed,k=k,g=w['g'],family=w['family'],scale=s,cost=c,arms=out)

def agg(rows):return {a:{k:float(np.mean([r['arms'][a][k] for r in rows])) for k in rows[0]['arms'][a]} for a in rows[0]['arms']}

def check_oracle():
    for root in range(10):
        rng=np.random.default_rng(root+13);k=3;g=rng.integers(-7,10,size=1<<k);c=1+root%2
        def rec(t,p):
            vals=[max(0,float(g[p*(1<<(k-t)):(p+1)*(1<<(k-t))].mean()))]
            for h in H:
                d=min(h,k-t)
                if d:vals.append(sum(rec(t+d,p*(1<<d)+j) for j in range(1<<d))/(1<<d)-c*d)
            return max(vals)-HEAD
        V=[None]*(k+1)
        for t in range(k,-1,-1):
            vals=[np.maximum(0,g.reshape(1<<t,-1).mean(1))]
            for h in H:
                d=min(h,k-t)
                if d:vals.append(V[t+d].reshape(1<<t,-1).mean(1)-c*d)
            V[t]=np.maximum.reduce(vals)-HEAD
        assert rec(0,0)==V[0][0]
    return 10

def run(epochs,seeds):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);worlds={s:[world(r,s) for r in roots] for s,roots in ROOTS.items()};checks=check_oracle();runs=[]
    for seed in seeds:
        t=time.perf_counter();models,loss=fit(worlds['train'],seed,epochs);print('trained',seed,loss,'sec',round(time.perf_counter()-t,2),flush=True)
        dev=[evaluate(models,w,seed) for w in worlds['dev']];pilot=[evaluate(models,w,seed) for w in worlds['pilot']];runs.append(dict(seed=seed,loss=loss,dev=dev,pilot=pilot));print('scored',seed,flush=True)
    return dict(evidence='development-only synthetic neural scheduling; no native BPD causal intervention',epochs=epochs,seeds=seeds,roots=ROOTS,head_cost=HEAD,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),independent_checks=checks,parameters={n:sum(p.numel() for p in m.parameters()) for n,m in models.items()},dev=agg([r for run in runs for r in run['dev']]),pilot=agg([r for run in runs for r in run['pilot']]),runs=runs,limitations='oracle terminal readout in primary arms; structured state uses known gate predicate; declared loop/head costs, no latency; offline schedule shams; roots repeated across seeds; family 2 unseen; no sealed confirmation')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=10);p.add_argument('--seeds',type=int,nargs='+',default=[41,42]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(a.epochs,a.seeds);a.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'pilot':r['pilot'],'parameters':r['parameters']},indent=2))
