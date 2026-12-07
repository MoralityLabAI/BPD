"""TRMP-GYM-08: verified XOR factor graphs and source-gradient priors, CPU only."""
import argparse, copy, json, math, platform, random, resource, time
import torch
from torch import nn
from torch.nn import functional as F
W,B,T,R,EVAL=12,12,4,6,10
DOSES=(.025,.10,.20,.40)
MODES=('target','full','source','shuffled','random','source_atoms','momentum')
FAMILIES=('mixed','ternary')
FIT=8

def rng(seed): return random.Random(seed)
def torch_rng(seed): return torch.Generator().manual_seed(seed)

def verify(n,anchors,rels):
    # Independent integer GF(2) elimination, with augmented RHS in bit n.
    rows=[(1<<j)|(v<<n) for j,v in anchors]
    rows += [sum(1<<j for j in ids)|(v<<n) for ids,v in rels]
    pivot=0
    for j in range(n):
        k=next((k for k in range(pivot,len(rows)) if (rows[k]>>j)&1),None)
        assert k is not None,'underdetermined'; rows[pivot],rows[k]=rows[k],rows[pivot]
        for k in range(len(rows)):
            if k!=pivot and (rows[k]>>j)&1: rows[k]^=rows[pivot]
        pivot+=1
    assert all(row==0 for row in rows[n:]),'inconsistent'
    return [(row>>n)&1 for row in rows[:n]]

def batch(r,b,n,family):
    IX=[];SG=[];KN=[];Y=[]
    for _ in range(b):
        bits=[r.randrange(2) for _ in range(n)]; perm=list(range(n));r.shuffle(perm)
        a=[(perm[j],bits[j]) for j in range(2)]; rel=[]
        for j in range(2,n):
            ar=3 if family=='ternary' or (family=='mixed' and r.random()<.6) else 2
            parent=j-1 if r.random()<.65 else r.randrange(j)
            parents=[parent]
            if ar==3: parents.append(r.choice([k for k in range(j) if k!=parent]))
            ids=[j]+parents;rel.append(([perm[k] for k in ids],sum(bits[k] for k in ids)%2))
        # Extra redundant constraints make the factor graph loopy without changing uniqueness.
        for _ in range(n//3):
            ar=3 if family=='ternary' or (family=='mixed' and r.random()<.6) else 2
            ids=r.sample(range(n),ar);rel.append(([perm[k] for k in ids],sum(bits[k] for k in ids)%2))
        y=verify(n,a,rel); assert all(y[perm[j]]==bits[j] for j in range(n))
        kn=[0.]*n
        for j,v in a:kn[j]=1.-2*v
        IX.append([ids+[n]*(3-len(ids)) for ids,v in rel]); SG.append([1.-2*v for ids,v in rel]);KN.append(kn);Y.append([1.-2*v for v in y])
    return torch.tensor(IX),torch.tensor(SG),torch.tensor(KN),torch.tensor(Y)

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.selfmap=nn.Linear(W,W,bias=False); self.msg=nn.Linear(W,W,bias=False);self.head=nn.Linear(W,1,bias=False);self.anchor=nn.Parameter(torch.randn(W)*.15)
        with torch.no_grad():self.selfmap.weight.mul_(.2); self.msg.weight.mul_(.5)
    def forward(self,data,t,window=None,weight=None):
        ix,sg,kn,y=data;b,n=kn.shape;h=kn[...,None]*self.anchor;out=[];flat=ix.reshape(b,-1);valid=flat!=n
        deg=torch.zeros(b,n+1).scatter_add_(1,flat,valid.float())[:,:n].clamp_min(1)
        for i in range(t):
            if window is not None and i==t-window:h=h.detach()
            z=self.head(h).squeeze(-1); p=torch.where(kn!=0,kn,z.tanh());p=torch.cat((p,torch.ones(b,1)),1)
            v=p.gather(1,flat).reshape_as(ix); a,c,d=v.unbind(-1)
            vals=(sg[...,None]*torch.stack((c*d,a*d,a*c),-1)).reshape(b,-1)*valid
            sums=torch.zeros(b,n+1).scatter_add_(1,flat,vals)[:,:n]; ab=torch.zeros(b,n+1).scatter_add_(1,flat,vals.abs())[:,:n]
            mean=sums/deg; confidence=ab/deg; odd=[mean,mean*confidence,mean.pow(3),sums/(1+deg),mean*deg.sqrt(),mean*mean.abs()]
            features=torch.stack(odd+[confidence,mean.abs(),deg.log1p()/3,kn,kn.abs(),torch.ones_like(kn)],-1)
            h=(self.selfmap(h)+(self.msg(features) if weight is None else F.linear(features,weight))+kn[...,None]*self.anchor).tanh()
            out.append(self.head(h).squeeze(-1))
        return torch.stack(out,1)

def obj(m,data,t=R,window=4,weight=None,deep=False,shuffle=None):
    z=m(data,t,window,weight);kn,y=data[2:]; mask=kn==0
    if shuffle is not None:y=y[:,shuffle]
    return F.softplus(-y[:,None,:]*z)[mask[:,None,:].expand_as(z)].mean() if deep else F.softplus(-y*z[:,-1])[mask].mean()

def grad(m,data,w,shuffle=None):
    w=w.detach().requires_grad_(True);return torch.autograd.grad(obj(m,data,weight=w,shuffle=shuffle),w)[0].detach()

def norm(g):return g/g.norm().clamp_min(1e-12)
def rankdir(g,k=2):
    if k==W:return norm(g)
    u,s,v=torch.linalg.svd(g,full_matrices=False);return norm((u[:,:k]*s[:k])@v[:k])

@torch.no_grad()
def score(m,data,w):
    ix,sg,kn,y=data;z=m(data,EVAL,weight=w)[:,-1];pred=torch.where(kn!=0,kn,torch.where(z>=0,1.,-1.));hit=pred==y
    # A certificate is checked by every original constraint and every anchor.
    p=torch.cat((pred,torch.ones(len(y),1)),1); sat=(p.gather(1,ix.flatten(1)).reshape_as(ix).prod(-1)==sg).all(1)
    assert torch.equal(sat,hit.all(1))  # uniqueness established independently by elimination
    mask=kn==0;return dict(acc=float(hit[mask].float().mean()),exact=float(sat.float().mean()),loss=float(F.softplus(-y*z)[mask].mean()),correct=int(hit[mask].sum()),unknown=int(mask.sum()),solved=int(sat.sum()),graphs=len(y))

def setup(seed,stream=48):
    torch.manual_seed(seed);m=Net();opt=torch.optim.Adam(m.parameters(),lr=.008);g=rng(seed+1000)
    for _ in range(8):
        data=batch(g,B,12,'pair');l=obj(m,data,T,None,deep=True);opt.zero_grad();l.backward();opt.step()
    m.requires_grad_(False);w=m.msg.weight.detach();g=rng(seed+2000); gs=[];ss=[];source_batches=[];start=time.process_time()
    for _ in range(FIT):
        data=batch(g,B,18,'pair');source_batches.append(data);gs.append(grad(m,data,w));
    source_cpu=time.process_time()-start;start=time.process_time();prior=torch.stack(gs).mean(0);source_cpu+=time.process_time()-start;start=time.process_time();atoms=[]
    for gg in gs:
        u,s,v=torch.linalg.svd(gg,full_matrices=False);atoms.extend([torch.outer(u[:,i],v[i]) for i in range(2)])
    atoms=torch.stack(atoms);source_atom_cpu=source_cpu+time.process_time()-start
    start=time.process_time();g=rng(seed+2500)
    for data in source_batches:
        order=torch.randperm(18,generator=torch_rng(g.randrange(1<<30)));ss.append(grad(m,data,w,order))
    shuffled=torch.stack(ss).mean(0);shuffled_cpu=time.process_time()-start
    # A fixed random direction has equal source mixing strength; no source access.
    randomprior=torch.randn(w.shape,generator=torch_rng(seed+3000))
    targets=[]
    for i,f in enumerate(FAMILIES):
        r=rng(seed+4000+i);train=[batch(r,B,18,f) for _ in range(stream)];test=batch(r,96,26,f);targets.append((f,train,test))
    return m,dict(source=prior,shuffled=shuffled,random=randomprior,source_atoms=atoms),dict(source=source_cpu,shuffled=shuffled_cpu,random=0.,source_atoms=source_atom_cpu),targets

def choose(g,mode,priors,alpha,prev):
    if mode=='full':return rankdir(g,W)
    if mode in ('source','shuffled','random'):
        return rankdir((1-alpha)*norm(g)+alpha*norm(priors[mode]))
    if mode=='momentum':return rankdir(norm(g) if prev is None else (1-alpha)*norm(g)+alpha*prev)
    if mode=='source_atoms':
        a=priors[mode].flatten(1);b=g.flatten();i=int((a@b).abs().argmax());q=a[i];res=b-(b@q)*q;ar=a-(a@q)[:,None]*q;nn=ar.norm(dim=1);v=(ar@res).abs()/nn.clamp_min(1e-10);v[nn<1e-5]=-1;j=int(v.argmax());q2=ar[j]/nn[j].clamp_min(1e-10);d=(b@q)*q+(b@q2)*q2;return norm(d.reshape(W,W))
    return rankdir(g)

def run(m,priors,train,test,mode,dose,alpha,k=4,budget=None,overhead=0.):
    w=m.msg.weight.detach().clone();start=time.process_time();count=0;prev=None;norms=[];calls=0
    # Treat each gradient as a single block trust-region update, avoiding 4 identical edits.
    for j in range(len(train) if budget is not None else k):
        if mode=='noop':break
        if budget is not None and overhead+time.process_time()-start>=budget:break
        g=grad(m,train[j],w);calls+=1;d=choose(g,mode,priors,alpha,prev);prev=norm(g);delta=dose*d
        if d.norm()>1e-10: assert abs(float(delta.norm())-dose)<2e-6
        assert int(torch.linalg.matrix_rank(delta,atol=1e-6,rtol=0)) <= (W if mode=='full' else 2)
        w=w-delta;count+=1;norms.append(float(delta.norm()))
    elapsed=time.process_time()-start
    return dict(mode=mode,dose=dose,alpha=alpha,k=k,gradient_calls=calls,updates=count,repair_cpu=elapsed,charged_cpu=elapsed+overhead,overhead=overhead,net_edit=float((w-m.msg.weight).norm()),dose_sum=sum(norms),exhausted=count==len(train),test=score(m,test,w))

def aggregate(rows):
    return {key:sum(q['test'][key] for q in rows)/len(rows) for key in ('acc','exact','loss')}|{key:sum(q[key] for q in rows)/len(rows) for key in ('gradient_calls','repair_cpu','charged_cpu','overhead','dose_sum','net_edit')}

def main(args):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.process_time();tune=[];fresh=[];timed=[];chosen={}
    modes=MODES; alphas=(.25,.5);ks=(1,4); fit_roots=3 if not args.smoke else 1; eval_roots=8 if not args.smoke else 1
    for i in range(fit_roots):
        seed=2800000+i if not args.smoke else 2799000;m,p,c,tar=setup(seed,stream=16)
        for f,tr,te in tar:
            for mode in modes:
                for k in ks:
                    for dose in DOSES:
                        for alpha in (alphas if mode in ('source','shuffled','random','momentum') else (0.,)):
                            q=run(m,p,tr,te,mode,dose,alpha,k,overhead=c.get(mode,0.)/2);tune.append(dict(seed=seed,family=f,**q))
    for mode in modes:
        for k in ks:
            keys=sorted({(q['dose'],q['alpha']) for q in tune if q['mode']==mode and q['k']==k});scores=[(aggregate([q for q in tune if q['mode']==mode and q['k']==k and (q['dose'],q['alpha'])==key])['loss'],key) for key in keys];chosen[f'{k}:{mode}']=min(scores)[1]
    for i in range(eval_roots):
        seed=2810000+i if not args.smoke else 2799001;m,p,c,tar=setup(seed,stream=96)
        for f,tr,te in tar:
            jobs=[(mode,k) for mode in modes for k in ks]+[('noop',0)];rng(seed).shuffle(jobs)
            for mode,k in jobs:
                dose,alpha=chosen.get(f'{k}:{mode}',(0.,0.));q=run(m,p,tr,te,mode,dose,alpha,k,overhead=c.get(mode,0.)/2);fresh.append(dict(seed=seed,family=f,**q))
            if not args.smoke:
                timing_order=list(modes);rng(seed+9000+(f=='ternary')).shuffle(timing_order)
                for mode in timing_order:
                    dose,alpha=chosen[f'4:{mode}'];q=run(m,p,tr,te,mode,dose,alpha,4,budget=args.budget,overhead=c.get(mode,0.)/args.reuse);timed.append(dict(seed=seed,family=f,**q))
    means={};pairs={}
    for rows,name in ((fresh,'access'),(timed,'timed')):
        keys=sorted({(q['mode'],q['k']) for q in rows});means[name]={};pairs[name]={}
        for mode,k in keys:
            key=f'{k}:{mode}';r=[q for q in rows if q['mode']==mode and q['k']==k];means[name][key]=aggregate(r)
            if mode in ('target','noop'):continue
            ds={}
            for metric in ('acc','exact'):
                v=[]
                for seed in sorted({q['seed'] for q in r}):
                    a=[q['test'][metric] for q in r if q['seed']==seed];b=[q['test'][metric] for q in rows if q['seed']==seed and q['mode']=='target' and q['k']==k];v.append(sum(a)/len(a)-sum(b)/len(b))
                ds[metric]=dict(deltas=v,mean=sum(v)/len(v),wins=sum(x>0 for x in v),ties=sum(x==0 for x in v))
            pairs[name][key]=ds
    return dict(schema='TRMP-GYM-08/v1',scope='exploratory independent XOR factor-graph fixture; engineered parity messages; no native TRMP/BPD',config=dict(W=W,B=B,T=T,R=R,eval_depth=EVAL,fit_source=FIT,doses=DOSES,alphas=alphas,tune_roots=fit_roots,eval_roots=eval_roots,timed_budget=args.budget,assumed_reuse=args.reuse,reserved=[610000,610063]),env=dict(torch=torch.__version__,python=platform.python_version(),threads=1,cpu=time.process_time()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),chosen=chosen,means=means,paired=pairs,tune=tune,fresh=fresh,timed=timed)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--budget',type=float,default=.06);p.add_argument('--reuse',type=int,default=2);args=p.parse_args();print(json.dumps(main(args),indent=2))
