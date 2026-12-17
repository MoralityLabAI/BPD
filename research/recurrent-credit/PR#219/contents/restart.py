"""TRMP-GYM-12: CPU XOR restart scheduling with exact certificates."""
import json, math, random, time, resource, sys
import numpy as np
DEV=((18,2.,3),(26,2.,3),(26,1.7,4))
TEST=((26,2.,3),(40,1.7,3),(40,2.,4),(64,2.,4))
B=48; C=4; MODES=('uniform','parallel','random','greedy','ucb','learned')

def eliminate(rows,n):
    rows=list(rows); k=0
    for j in range(n):
        p=next((i for i in range(k,len(rows)) if rows[i]>>j&1),None)
        if p is None: continue
        rows[k],rows[p]=rows[p],rows[k]; r=rows[k]
        for i in range(len(rows)):
            if i!=k and rows[i]>>j&1: rows[i]^=r
        k+=1
    assert not any(r==1<<n for r in rows),'inconsistent'
    if k!=n:return k,None
    return k,sum(((r>>n)&1)<<j for j,r in enumerate(rows[:n]))

def make(seed,spec):
    n,density,arity=spec;m=math.ceil(n*density);r=random.Random(seed);ix=[];sg=[];kn=[];truth=[];attempts=0
    for _ in range(B):
        for _retry in range(500):
            attempts+=1;y=[r.randrange(2) for _ in range(n)];a=r.sample(range(n),2);u=[j for j in range(n) if j not in a];rel=[]
            for _ in range(m):
                k=3 if arity==3 else r.choice((3,4));row=r.sample(u,k) if r.random()<.5 else r.sample(u,k-1)+[r.choice(a)];rel.append(row)
            bits=[sum(y[j] for j in row)%2 for row in rel];rows=[(1<<j)|(y[j]<<n) for j in a]+[sum(1<<j for j in row)|(v<<n) for row,v in zip(rel,bits)]
            rank,sol=eliminate(rows,n)
            if rank!=n:continue
            assert sol==sum(v<<j for j,v in enumerate(y)) and all(sum(j in a for j in row)<=1 for row in rel);break
        else:raise RuntimeError('rank rejection cap')
        ix.append([row+[n]*(4-len(row)) for row in rel]);sg.append([1-2*v for v in bits]);kn.append([1-2*y[j] if j in a else 0 for j in range(n)]);truth.append([1-2*v for v in y])
    return dict(ix=np.array(ix),sg=np.array(sg),kn=np.array(kn),truth=np.array(truth),attempts=attempts,spec=spec)

class Env:
    def __init__(self,ix,sg,kn):
        self.ix=ix;self.sg=sg;self.kn=kn;self.b,self.n=kn.shape;self.m=ix.shape[1];self.rr=np.arange(self.b);self.mask=kn==0
        flat=ix.reshape(self.b,-1);self.idx=flat+self.rr[:,None]*(self.n+1);self.valid=flat!=self.n
        self.deg=np.maximum(1,np.bincount(self.idx.ravel(),weights=self.valid.ravel(),minlength=self.b*(self.n+1)).reshape(self.b,-1)[:,:self.n])
    def read(self,z):return np.concatenate([np.where(self.mask,np.where(z>=0,1,-1),self.kn),np.ones((self.b,1))],1)
    def count(self,z):return (np.prod(self.read(z)[self.rr[:,None,None],self.ix],axis=-1)==self.sg).sum(1)
    def step(self,z,gain):
        p=np.concatenate([np.where(self.mask,np.tanh(z),self.kn),np.ones((self.b,1))],1);a,b,c,d=np.moveaxis(p[self.rr[:,None,None],self.ix],-1,0)
        v=(np.stack((b*c*d,a*c*d,a*b*d,a*b*c),-1)*self.sg[...,None]).reshape(self.b,-1)*self.valid
        return gain*np.bincount(self.idx.ravel(),weights=v.ravel(),minlength=self.b*(self.n+1)).reshape(self.b,-1)[:,:self.n]/self.deg

def features(cur,best,old,age,stale,conf,flip,m):
    return np.stack([np.ones_like(cur),cur/m,best/m,(cur-old)/m,age/40,stale/10,conf,flip,(cur/m)**2],-1)

def train_controller(dev):
    X=[];Y=[];start=time.process_time();calls=0
    for seed,data in dev:
        e=Env(data['ix'],data['sg'],data['kn']);r=np.random.default_rng(seed+771);z=.05*r.choice([-1.,1.],size=(e.b,e.n));cur=e.count(z);best=cur.copy();old=cur.copy();stale=np.zeros(e.b);flip=np.zeros(e.b);rows=[];bests=[best.copy()]
        for age in range(0,40,2):
            rows.append(features(cur,best,old,np.full(e.b,age),stale,np.abs(np.tanh(z)).mean(1),flip,e.m));before=z;old=cur.copy();prior=best.copy()
            for _ in range(2):z=e.step(z,4.8);cur=e.count(z);best=np.maximum(best,cur);calls+=e.b
            flip=(np.signbit(z)!=np.signbit(before)).mean(1);stale=np.where(best>prior,0,stale+1);bests.append(best.copy())
        for j,x in enumerate(rows):
            now=bests[j];future=bests[min(j+3,len(rows))];X.append(x);Y.append((future-now)/e.m+.25*((future==e.m)&(now<e.m)))
    X=np.concatenate(X);Y=np.concatenate(Y);w=np.linalg.solve(X.T@X+.5*np.eye(X.shape[1]),X.T@Y)
    return w,dict(rows=len(Y),candidate_passes=calls,cpu=time.process_time()-start,weights=w.tolist())

def run(data,mode,gain,amp,seed,w,limit=40,seconds=None):
    start=time.process_time();e=Env(data['ix'],data['sg'],data['kn']);b=e.b;m=e.m;r=np.random.default_rng(seed);z=amp*r.choice([-1.,1.],size=(C,b,e.n));idx=np.arange(b);cur=np.stack([e.count(q) for q in z]);best=cur.copy();old=cur.copy();age=np.zeros((C,b),dtype=int);stale=age.copy();flip=np.zeros_like(cur,dtype=float);conf=np.abs(np.tanh(z)).mean(2);winner=z[cur.argmax(0),idx].copy();value=cur.max(0);first=np.where(value==m,0,-1);total=0;history=[]
    if mode=='parallel':
        ee=Env(np.tile(e.ix,(C,1,1)),np.tile(e.sg,(C,1)),np.tile(e.kn,(C,1)));zz=z.reshape(C*b,e.n)
        while total+C<=limit and (seconds is None or time.process_time()-start<seconds):
            zz=ee.step(zz,gain);cc=ee.count(zz).reshape(C,b);i=cc.argmax(0);cv=cc.max(0);take=cv>value;winner[take]=zz.reshape(C,b,e.n)[i,idx][take];value=np.maximum(value,cv);total+=C;first=np.where((first<0)&(value==m),total,first)
        age[:]=total//C
    else:
        while total<limit and (seconds is None or time.process_time()-start<seconds):
            if total<16:ids=np.full(b,total//4,dtype=int)
            elif mode=='uniform':ids=np.full(b,(total-16)//2%C,dtype=int)
            elif mode=='random':ids=r.integers(C,size=b)
            else:
                if mode=='greedy':s=best/m+.5*(cur-old)/m-.012*stale
                elif mode=='ucb':s=best/m+.18*np.sqrt(np.log(total+1)/(age+1))-.01*stale
                elif mode=='learned':s=features(cur,best,old,age,stale,conf,flip,m)@w+.08*np.sqrt(np.log(total+1)/(age+1))
                else:raise ValueError(mode)
                ids=s.argmax(0)
            zz=z[ids,idx];before=zz.copy();prior=best[ids,idx].copy();old[ids,idx]=cur[ids,idx]
            for _ in range(min(2,limit-total)):
                zz=e.step(zz,gain);cc=e.count(zz);total+=1;new=cc>value;winner[new]=zz[new];value=np.maximum(value,cc);first=np.where((first<0)&(value==m),total,first);cur[ids,idx]=cc;best[ids,idx]=np.maximum(best[ids,idx],cc);age[ids,idx]+=1
                if seconds is not None and time.process_time()-start>=seconds:break
            z[ids,idx]=zz;flip[ids,idx]=(np.signbit(zz)!=np.signbit(before)).mean(1);conf[ids,idx]=np.abs(np.tanh(zz)).mean(1);stale[ids,idx]=np.where(best[ids,idx]>prior,0,stale[ids,idx]+1);history.append(ids.tolist())
    pred=e.read(winner)[:,:e.n].astype(int);verified=e.count(winner)==m;elapsed=time.process_time()-start
    assert np.array_equal(verified,(pred==data['truth']).all(1)) and np.all(age.sum(0)==total) and total<=limit
    return dict(solved=int(verified.sum()),graphs=b,passes=total,cpu=elapsed,score_mean=float((value/m).mean()),first_certificate_pass=first.tolist(),age=age.T.tolist(),allocation=history,success=verified.astype(int).tolist())

def exact_baseline(data):
    t=time.process_time();n=data['kn'].shape[1];pred=[]
    for ix,sg,kn in zip(data['ix'].tolist(),data['sg'].tolist(),data['kn'].tolist()):
        rows=[(1<<j)|(int(v<0)<<n) for j,v in enumerate(kn) if v];rows += [sum(1<<j for j in row if j<n)|(int(v<0)<<n) for row,v in zip(ix,sg)]
        k,sol=eliminate(rows,n);assert k==n;pred.append([1-2*(sol>>j&1) for j in range(n)])
    e=Env(data['ix'],data['sg'],data['kn']);p=np.array(pred);solved=e.count(p)==e.m;elapsed=time.process_time()-t;assert solved.all() and np.array_equal(p,data['truth'])
    return dict(solved=len(p),graphs=len(p),cpu=elapsed)

def main():
    t=time.process_time();dev=[(3900000+i*100+j,make(3900000+i*100+j,s)) for i in range(4) for j,s in enumerate(DEV)];w,fit=train_controller(dev);tune=[]
    for seed,d in dev:
        for mode in MODES:
            for gain in (2.4,4.8,9.6):
                for amp in (.05,.2):tune.append(dict(seed=seed,mode=mode,gain=gain,amp=amp,**run(d,mode,gain,amp,seed+400,w)))
    chosen={}
    for mode in MODES:chosen[mode]=max([(g,a) for g in (2.4,4.8,9.6) for a in (.05,.2)],key=lambda p:(sum(q['solved'] for q in tune if q['mode']==mode and (q['gain'],q['amp'])==p),-p[0],-p[1]))
    base=float(np.median([q['cpu'] for q in tune if q['mode']=='parallel' and (q['gain'],q['amp'])==chosen['parallel'] and q['seed']%100==1]));rows=[];timed=[];exact=[]
    for i in range(8):
        for j,spec in enumerate(TEST):
            seed=3920000+i*100+j;d=make(seed,spec);exact.append(dict(root=i,stratum=j,seed=seed,attempts=d['attempts'],**exact_baseline(d)));order=list(MODES);random.Random(seed).shuffle(order);secs=base*(spec[0]*spec[1]/52)
            for mode in order:
                g,a=chosen[mode];rows.append(dict(root=i,stratum=j,seed=seed,mode=mode,**run(d,mode,g,a,seed+400,w)));timed.append(dict(root=i,stratum=j,seed=seed,mode=mode,budget=secs,**run(d,mode,g,a,seed+400,w,limit=80,seconds=secs)))
            print('root',i,'stratum',j,file=sys.stderr,flush=True)
    def summarize(rs):
        out={}
        for m in MODES:
            a=[q for q in rs if q['mode']==m];root=[sum(q['solved'] for q in a if q['root']==i) for i in range(8)];by=[sum(q['solved'] for q in a if q['stratum']==j)/384 for j in range(4)];out[m]=dict(exact=sum(root)/(8*4*B),root_counts=root,strata=by,mean_ms=1000*np.mean([q['cpu'] for q in a]),mean_passes=np.mean([q['passes'] for q in a]))
        return out
    return dict(schema='TRMP-GYM-12/v1',scope='exploratory independent XOR search scheduling; fixed candidate-round and approximate CPU budgets',dev=DEV,test=TEST,root_seeds=[3920000+i*100 for i in range(8)],graphs_per_stratum=B,fit=fit,chosen=chosen,base_budget_seconds=base,fixed=summarize(rows),timed=summarize(timed),rows=rows,timed_rows=timed,exact=exact,tuning=tune,cpu=time.process_time()-t,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,numpy=np.__version__,reserved=[610000,610063])
if __name__=='__main__':print(json.dumps(main(),indent=2))
