"""LDT12: CPU-trained recurrent surrogate, development only."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn

H=(1,2,4,8)


def world(root,deep=False):
    r=np.random.default_rng(root+20261129); f=root%3;k=int(r.integers(8,10) if deep else r.integers(4,8));c=int(r.integers(1,3))
    ratio=[.35,.7,1.,1.4,2.1,3.][(root//3)%6]; n=2**k
    counts=np.array([i.bit_count() for i in range(n)]);good=[counts%2==1,counts==k,counts>k/2][f];p=good.mean()
    a=max(1,round(c*k*ratio/p));b=max(1,round(c*k*ratio/(1-p)*[.6,1,1.4][root%3]));s=max(a,b);g=np.where(good,a,-b)
    probs=[good.reshape(2**t,-1).mean(1) for t in range(k+1)];stop=[np.maximum(0,g.reshape(2**t,-1).mean(1)) for t in range(k+1)]
    targets=[np.stack([(stop[t+min(h,k-t)].reshape(2**t,-1).mean(1)-stop[t]-min(h,k-t)*c)/s for h in H],1) for t in range(k+1)]
    return root,f,k,c,a,b,s,g,probs,targets


def data(w,limit=None):
    root,f,k,c,a,b,s,g,probs,targets=w;n=2**k;ids=np.arange(n) if limit is None else np.random.default_rng(root+91833).integers(n,size=limit)
    x=np.zeros((len(ids),10,10),np.float32);y=np.zeros((len(ids),10,5),np.float32);mask=np.zeros((len(ids),10),bool)
    x[:,:,f]=1;x[:,:,3]=k/9;x[:,:,4]=a/s;x[:,:,5]=b/s;x[:,:,6]=c/s
    for t in range(k+1):
        prefix=ids>>(k-t);x[:,t,7]=t/9
        if t:x[:,t,8]=1;x[:,t,9]=prefix&1
        y[:,t,0]=probs[t][prefix];y[:,t,1:]=targets[t][prefix];mask[:,t]=True
    return x,y,mask


class Model(nn.Module):
    def __init__(self):
        super().__init__();self.core=nn.GRU(10,32,batch_first=True);self.head=nn.Sequential(nn.Linear(32,32),nn.Tanh(),nn.Linear(32,5))
    def forward(self,x):
        h,_=self.core(x);z=self.head(h);return torch.cat((z[:,:,:1].sigmoid(),z[:,:,1:]),2)


def train(seed,worlds,epochs):
    torch.manual_seed(seed);m=Model();opt=torch.optim.AdamW(m.parameters(),lr=.004)
    chunks=[data(w,64) for w in worlds];x,y,mask=[torch.from_numpy(np.concatenate([c[j] for c in chunks])) for j in range(3)]
    gen=torch.Generator().manual_seed(seed+9000)
    for ep in range(epochs):
        for ix in torch.randperm(len(x),generator=gen).split(128):
            p=m(x[ix])[mask[ix]];q=y[ix][mask[ix]];loss=nn.functional.binary_cross_entropy(p[:,0],q[:,0])+4*nn.functional.smooth_l1_loss(p[:,1:],q[:,1:]);opt.zero_grad();loss.backward();opt.step()
    return m.eval(),float(loss.detach())


@torch.no_grad()
def timing(m):
    x=torch.zeros(1,1,10);h=torch.zeros(1,1,32);v=torch.zeros(1,32)
    def measure(f):
        for _ in range(50):f()
        vals=[]
        for _ in range(3):
            t=time.perf_counter_ns()
            for _ in range(500):f()
            vals.append((time.perf_counter_ns()-t)/500/1000)
        return float(np.median(vals))
    c=measure(lambda:m.core(x,h));d=measure(lambda:m.head(v));return {'core_us':c,'head_us':d,'ratio':d/c}


@torch.no_grad()
def evaluate(m,w,head_cost=.5):
    root,f,k,c,a,b,s,g,probs,targets=w;x,_,_=data(w);pred=m(torch.from_numpy(x)).numpy();n=len(g);ids=np.arange(n);out={};schedules={}
    for arm in ['fixed0','fixed1','fixed2','fixed4','fixed8','fixed9','learned1','learnedmacro','exact1','exactmacro','sham1','shamhalf']:
        t=np.zeros(n,dtype=int);calls=np.zeros(n,dtype=int);active=np.ones(n,dtype=bool);history=np.full((n,k+1),-1,dtype=int)
        if arm.startswith('fixed'):
            t[:]=min(k,int(arm[5:]));calls[:]=1
        elif arm.startswith('sham'):
            shift=1 if arm=='sham1' else n//2;src=schedules['learnedmacro'];t=np.roll(src[0],shift);calls=np.roll(src[1],shift)
        else:
            while active.any():
                j=ids[active];z=t[j];calls[j]+=1
                if arm.startswith('learned'):v=pred[j,z,1:]*s-head_cost
                else:v=np.array([targets[tt][jj>>(k-tt)] for jj,tt in zip(j,z)])*s-head_cost
                if arm.endswith('1'):v=v[:,:1]
                best=v.argmax(1);d=np.minimum(np.array(H)[best],k-z);cont=(v[np.arange(len(j)),best]>0)&(d>0);active[j[~cont]]=False;t[j[cont]]+=d[cont]
        pp=pred[ids,t,0];take=pp*a>(1-pp)*b;net=g*take-t*c-calls*head_cost
        out[arm]={'net':float(net.mean()),'loops':float(t.mean()),'heads':float(calls.mean()),'accuracy':float((take==(g>0)).mean())};schedules[arm]=(t.copy(),calls.copy())
        if arm.startswith('sham'):assert out[arm]['loops']==out['learnedmacro']['loops'] and out[arm]['heads']==out['learnedmacro']['heads']
    return {'root':root,'family':f,'depth':k,'scale':s,'arms':out}


def mean(rows):
    return {a:{k:float(np.mean([r['arms'][a][k] for r in rows])) for k in rows[0]['arms'][a]} for a in rows[0]['arms']}


def run(epochs,seeds):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    train_w=[world(r) for r in range(1001,1049)];dev=[world(r) for r in range(2001,2019)];pilot=[world(r,True) for r in range(3001,3025)]
    runs=[]
    for seed in seeds:
        m,loss=train(seed,train_w,epochs);tm=timing(m);d=[evaluate(m,w) for w in dev];p=[evaluate(m,w) for w in pilot];runs.append({'seed':seed,'loss':loss,'timing':tm,'dev':d,'pilot':p});print('seed',seed,'loss',loss,flush=True)
    return {'evidence':'development-only trained GRU surrogate; no pretrained transformer or causal mechanistic claim','epochs':epochs,'seeds':seeds,'train_roots':len(train_w),'dev_roots':len(dev),'pilot_roots':len(pilot),'head_cost':.5,'parameters':sum(p.numel() for p in Model().parameters()),'dev_means':mean([r for s in runs for r in s['dev']]),'pilot_means':mean([r for s in runs for r in s['pilot']]),'runs':runs,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'limits':'offline cached readouts; fixed head cost proxy plus measured isolated timings; not end-to-end latency. All arms use same learned terminal action. Roots repeated across seeds; pilot only, no sealed confirmation.'}


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=12);p.add_argument('--seeds',type=int,nargs='+',default=[31,32]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();r=run(a.epochs,a.seeds);a.out.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'pilot':r['pilot_means'],'timing':[s['timing'] for s in r['runs']],'parameters':r['parameters']}))
