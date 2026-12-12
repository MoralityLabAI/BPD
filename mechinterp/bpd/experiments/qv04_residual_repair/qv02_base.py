"""Synthetic development roots; CPU, simulated rowwise QV."""
import argparse,json,math,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
torch.set_num_threads(1)
N,D=23,8
DEPTHS=(1,2,4,8,16)
NAMES=('E','Q','K','V','O')
def gen(s):return torch.Generator().manual_seed(s)
def quant(w,b):
    m=2**(b-1)-1;s=w.abs().amax(-1,keepdim=True).clamp_min(1e-9)/m
    return (w/s).round().clamp(-m,m)*s
def model(p,x,t,steps,b=0,ste=False,record=False):
    z={k:(w+(quant(w,b)-w).detach() if ste else quant(w,b)) if b else w for k,w in p.items()}
    e=z['E'];h=e[x];keys=e@z['K'].T;vals=e[t];outputs=[];states=[];cov={k:[] for k in NAMES[1:]}
    for _ in range(steps):
        a=((h@z['Q'].T)@keys.T/math.sqrt(D)).softmax(-1);v=torch.bmm(a[:,None,:],vals).squeeze(1)
        if record:cov['Q'].append(h.detach());cov['K'].append(e.detach());cov['V'].append(v.detach())
        h=v@z['V'].T
        if record:cov['O'].append(h.detach())
        outputs.append(h@z['O'].T);states.append(h)
    return torch.stack(outputs,1),torch.stack(states,1),cov
def examples(g,perm,fam,n,steps):
    x0=torch.randint(N,(n,),generator=g);x=x0.clone();i=torch.arange(N)[None,:].expand(n,-1)
    if fam==0:t=torch.randint(N,(n,N),generator=g)
    elif fam==1:t=torch.rand((n,N),generator=g).argsort(-1)
    elif fam==2:t=(i+torch.randint(N,(n,1),generator=g))%N
    elif fam==3:t=(i*torch.randint(2,N,(n,1),generator=g)+torch.randint(N,(n,1),generator=g))%N
    else:raise ValueError(fam)
    y=[]
    for _ in range(steps):x=t[torch.arange(n),x];y.append(perm[x])
    return perm[x0],perm[t[:,perm.argsort()]],torch.stack(y,1)
def train(p,perm,fams,seed,it,b=0):
    p=nn.ParameterDict({k:nn.Parameter(w.clone()) for k,w in p.items()});opt=torch.optim.AdamW(p.parameters(),lr=.012,weight_decay=.01);g=gen(seed)
    for j in range(it):
        x,t,y=examples(g,perm,fams[j%len(fams)],48,4);l,_,_=model(p,x,t,4,b,True);loss=F.cross_entropy(l.flatten(0,1),y.flatten());opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(p.parameters(),2);opt.step()
    return {k:w.detach().clone() for k,w in p.items()}
def diff(a,b):return {k:a[k]-b[k] for k in a}
def add(a,b):return {k:a[k]+b[k] for k in a}
def norm(a):return torch.sqrt(sum(w.square().sum() for w in a.values())).item()
def scale(a,c):return {k:v*c for k,v in a.items()}
def avg(xs):return {k:sum(x[k] for x in xs)/len(xs) for k in xs[0]}
def trunc(w,r):
    u,s,v=torch.linalg.svd(w,full_matrices=False);return (u[:,:r]*s[:r])@v[:r]
def project(v,cov,r):
    out={}
    for k,w in v.items():
        g=cov.get(k,torch.eye(w.shape[1]));eig,U=torch.linalg.eigh(g);eig=eig.clamp_min(.001);root=(U*eig.sqrt())@U.T;inv=(U*eig.rsqrt())@U.T;out[k]=trunc(w@root,r)@inv
    return out
@torch.no_grad()
def metric(p,perm,seed):
    buckets={k:[] for k in NAMES[1:]}
    for f in (0,1,2):
        x,t,_=examples(gen(seed+f),perm,f,128,4);_,_,c=model(p,x,t,4,record=True)
        for k in buckets:buckets[k].extend(c[k])
    out={}
    for k,rows in buckets.items():
        a=torch.cat(rows);G=a.T@a/a.shape[0];out[k]=G/(G.trace()/D).clamp_min(1e-8)+.05*torch.eye(D)
    return out
@torch.no_grad()
def evaluate(p,ref,data,b):
    x,t,y=data;l,h,_=model(p,x,t,16,b);good=l.argmax(-1)==y;_,hf,_=model(ref,x,t,16);q={k:quant(w,b) if b else w for k,w in p.items()};q0={k:quant(w,b) if b else w for k,w in ref.items()};base=model(ref,x,t,16,b)[0].argmax(-1)==y
    return {'acc':[good[:,i-1].float().mean().item() for i in DEPTHS],'recovery':[int((good[:,i-1]&~base[:,i-1]).sum()) for i in DEPTHS],'corruption':[int((~good[:,i-1]&base[:,i-1]).sum()) for i in DEPTHS],'drift':[float((h[:,i-1]-hf[:,i-1]).square().mean().sqrt()) for i in DEPTHS],'delivered_norm':norm(diff(q,q0)),'pre_norm':norm(diff(p,ref))}
def root(seed,it):
    g=gen(seed);perm=torch.randperm(N,generator=g);p={k:torch.randn((N,D) if k in ('E','O') else (D,D),generator=g)*(.5 if k=='E' else .3) for k in NAMES};p=train(p,perm,[0,1,2],seed+10,it*2)
    donors=[];q4=[]
    for f in (0,1,2):
        fp=train(p,perm,[f],seed+20+f,it);qat=train(p,perm,[f],seed+20+f,it,3);donors.append(diff(qat,fp));q4.append(diff(train(p,perm,[f],seed+20+f,it,4),fp))
    rec=train(p,perm,[3],seed+30,it);oracle=train(p,perm,[3],seed+30,it,3);v=avg(donors);w4=avg(q4);G=metric(p,perm,seed+40);r=2
    svd={k:trunc(w,r) for k,w in v.items()};weighted=project(v,G,r);weighted=scale(weighted,norm(svd)/max(norm(weighted),1e-12));shams=[]
    for j in range(4):
        a={k:trunc(torch.randn(w.shape,generator=gen(seed+100+17*j+i)),r) for i,(k,w) in enumerate(v.items())};a=scale(a,norm(svd)/norm(a));shams.append(a)
    data=examples(gen(seed+500),perm,3,512,16);arms={'fp':(rec,0),'ptq3':(rec,3),'qat3':(oracle,3),'mean3':(add(rec,v),3),'svd3':(add(rec,svd),3),'weighted3':(add(rec,weighted),3),'ptq2':(rec,2),'ptq4':(rec,4),'qv3_to2':(add(rec,v),2),'qv3_to4':(add(rec,v),4),'qv4_to4':(add(rec,w4),4),'qv4_to3':(add(rec,w4),3),'core3':(add(rec,{k:w if k in ('Q','K','V') else torch.zeros_like(w) for k,w in v.items()}),3)}
    arms.update({f'sham{j}':(add(rec,a),3) for j,a in enumerate(shams)})
    return {'seed':seed,'world':perm.tolist(),'arms':{k:evaluate(a,rec,data,b) for k,(a,b) in arms.items()}}
def main():
    a=argparse.ArgumentParser();a.add_argument('--roots',type=int,default=8);a.add_argument('--steps',type=int,default=100);a.add_argument('--out',type=Path,default=Path('results.json'));z=a.parse_args();rows=[];t=time.time()
    for i in range(z.roots):
        rows.append(root(271828+10000*i,z.steps));z.out.write_text(json.dumps({'torch':torch.__version__,'steps':z.steps,'elapsed_s':time.time()-t,'roots':rows},indent=2)+'\n');print(i+1,{k:round(sum(v['acc'])/5*100,1) for k,v in rows[-1]['arms'].items()},flush=True)
if __name__=='__main__':main()
