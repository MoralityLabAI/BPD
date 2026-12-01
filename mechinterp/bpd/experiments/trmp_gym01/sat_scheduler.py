"""TRMP-GYM-13: CPU stochastic local search on SAT-conditioned random 3-CNF."""
import ctypes as ct, ctypes.util, itertools, json, random, re, resource, time, platform, argparse
import numpy as np
from numba import njit, __version__ as numba_version
MODES=('static1','static2','static4','static8','random4','greedy4','ucb4','learned4')
DEV=((24,4.0),(40,4.15),(60,4.2)); TEST=((48,4.1),(80,4.2),(120,4.25))
CAP=512; CHUNK=8; WARM=16
class Z3:
    def __init__(self):
        self.z=ct.CDLL(ctypes.util.find_library('z3') or 'libz3.so.4')
        for name,args,ret in [('Z3_mk_config',[],ct.c_void_p),('Z3_mk_context',[ct.c_void_p],ct.c_void_p),('Z3_del_config',[ct.c_void_p],None),('Z3_del_context',[ct.c_void_p],None),('Z3_eval_smtlib2_string',[ct.c_void_p,ct.c_char_p],ct.c_char_p),('Z3_get_full_version',[],ct.c_char_p)]:
            f=getattr(self.z,name);f.argtypes=args;f.restype=ret
    def solve(self,n,c):
        t=time.process_time();cfg=self.z.Z3_mk_config();ctx=self.z.Z3_mk_context(cfg);self.z.Z3_del_config(cfg)
        try:
            decl=''.join(f'(declare-const x{i} Bool)' for i in range(n))
            lit=lambda x:f'x{abs(int(x))-1}' if x>0 else f'(not x{abs(int(x))-1})'
            assertions=''.join('(assert (or '+' '.join(map(lit,row))+'))' for row in c)
            out=self.z.Z3_eval_smtlib2_string(ctx,(decl+assertions+'(check-sat)').encode()).decode().strip()
            if out=='unsat':return None,time.process_time()-t
            assert out=='sat',out
            out=self.z.Z3_eval_smtlib2_string(ctx,('(get-value ('+' '.join(f'x{i}' for i in range(n))+'))').encode()).decode()
            values={int(i):v=='true' for i,v in re.findall(r'\(x(\d+) (true|false)\)',out)}
            assert len(values)==n,out
            a=np.array([values[i] for i in range(n)],dtype=np.int8);assert check(c,a)
            return a,time.process_time()-t
        finally:self.z.Z3_del_context(ctx)
def check(c,a):return bool(np.all(np.any(a[np.abs(c)-1]==(c>0),axis=1)))
def make(z,n,density,seed,count):
    r=random.Random(seed);out=[];reject=0;seen=set();attempts=0
    while len(out)<count:
        attempts+=1;assert attempts<100*count
        rows=[];rs=set();m=round(n*density)
        while len(rows)<m:
            row=tuple(j if r.getrandbits(1) else -j for j in sorted(r.sample(range(1,n+1),3)))
            if row not in rs:rows.append(row);rs.add(row)
        key=tuple(sorted(rows))
        if key in seen:continue
        seen.add(key);c=np.array(rows,np.int32);a,t=z.solve(n,c)
        if a is None:reject+=1;continue
        out.append((c,t))
    return out,dict(attempts=attempts,unsat_rejections=reject)
def encode(n,c):
    v=np.abs(c).astype(np.int32)-1;sign=(c>0).astype(np.int8);occ=[[] for _ in range(n)]
    for j,row in enumerate(v):
        for k,x in enumerate(row):occ[x].append((j,k))
    width=max(map(len,occ));idx=np.full((n,width),-1,np.int32);slot=idx.copy();degree=np.zeros(n,np.int32)
    for i,items in enumerate(occ):
        degree[i]=len(items)
        for j,(cl,k) in enumerate(items):idx[i,j]=cl;slot[i,j]=k
    return v,sign,idx,slot,degree
@njit
def counts(a,v,sign):
    out=np.zeros(len(v),np.int32)
    for i in range(len(v)):
        for j in range(3):out[i]+=int(a[v[i,j]]==sign[i,j])
    return out
@njit
def delta(a,c,x,sign,idx,slot,degree):
    d=0
    for i in range(degree[x]):
        j=idx[x,i];k=slot[x,i];lit=a[x]==sign[j,k]
        if lit and c[j]==1:d+=1
        if not lit and c[j]==0:d-=1
    return d
@njit
def flip(a,c,x,sign,idx,slot,degree):
    for i in range(degree[x]):
        j=idx[x,i];k=slot[x,i];c[j]+=1 if a[x]!=sign[j,k] else -1
    a[x]=1-a[x]
@njit
def move(a,c,v,sign,idx,slot,degree,u,noise):
    bad=0
    for j in range(len(c)):bad+=int(c[j]==0)
    if bad==0:return 0
    pick=min(int(u[0]*bad),bad-1);cl=0
    for j in range(len(c)):
        if c[j]==0:
            if pick==0:cl=j;break
            pick-=1
    if u[1]<noise:x=v[cl,min(int(3*u[2]),2)]
    else:
        best=1000000;ids=np.empty(3,np.int32);k=0
        for j in range(3):
            x0=v[cl,j];d=delta(a,c,x0,sign,idx,slot,degree)
            if d<best:best=d;k=0
            if d==best:ids[k]=x0;k+=1
        x=ids[min(int(u[2]*k),k-1)]
    d=delta(a,c,x,sign,idx,slot,degree);flip(a,c,x,sign,idx,slot,degree);return bad+d
@njit
def feat(cur,best,old,age,stale,m,n,cap):
    return np.array([1.,cur/m,best/m,(old-cur)/m,age/cap,stale/8.,(cur/m)**2,(best/m)**2,m/n])
@njit
def fit_trace(v,sign,idx,slot,degree,initial,u,noise,cap):
    a=initial.copy();c=counts(a,v,sign);cur=np.sum(c==0);best=cur;old=cur;stale=0;rows=[];vals=[];m=len(v);n=len(a)
    for j in range(0,cap,CHUNK):
        rows.append(feat(cur,best,old,j,stale,m,n,cap));vals.append(best);old=cur;before=best
        for k in range(j,min(j+CHUNK,cap)):
            if cur>0:cur=move(a,c,v,sign,idx,slot,degree,u[k],noise)
            best=min(best,cur)
        stale=0 if best<before else stale+1
    vals.append(best);return rows,vals
@njit
def solve(v,sign,idx,slot,degree,initial,u,allocation,noise,cap,mode,weights):
    n=initial.shape[1];m=len(v);k=2**mode if mode<4 else 4
    a=initial[:k].copy();c=np.empty((k,m),np.int32);cur=np.empty(k,np.int32);best=cur.copy();old=cur.copy();age=np.zeros(k,np.int32);stale=age.copy();winner=a[0].copy();value=m+1;total=0
    for i in range(k):
        c[i]=counts(a[i],v,sign);cur[i]=np.sum(c[i]==0);best[i]=cur[i];old[i]=cur[i]
        if cur[i]<value:value=cur[i];winner=a[i].copy()
    while total<cap and value>0:
        if mode<4:
            i=min(total//(cap//k),k-1);steps=min(CHUNK,cap-total,cap//k-age[i])
        elif total<k*WARM:
            i=total//WARM;steps=min(CHUNK,cap-total,WARM-age[i])
        else:
            steps=min(CHUNK,cap-total)
            if mode==4:i=min(int(allocation[total//CHUNK]*k),k-1)
            else:
                val=-1e30;i=0
                for j in range(k):
                    if mode==5:s=-best[j]/m+.5*(old[j]-cur[j])/m-.008*stale[j]
                    elif mode==6:s=-best[j]/m+.15*np.sqrt(np.log(total+1)/(age[j]+1))-.006*stale[j]
                    else:s=np.dot(feat(cur[j],best[j],old[j],age[j],stale[j],m,n,cap),weights)+.03*np.sqrt(np.log(total+1)/(age[j]+1))
                    if s>val:val=s;i=j
        assert steps>0;old[i]=cur[i];before=best[i]
        for _ in range(steps):
            cur[i]=move(a[i],c[i],v,sign,idx,slot,degree,u[i,age[i]],noise);age[i]+=1;total+=1
            if cur[i]<best[i]:best[i]=cur[i]
            if cur[i]<value:value=cur[i];winner=a[i].copy()
            if value==0:break
        stale[i]=0 if best[i]<before else stale[i]+1
    for j in range(k):assert np.array_equal(counts(a[j],v,sign),c[j])
    assert value==np.sum(counts(winner,v,sign)==0) and np.sum(age)==total and total<=cap
    return winner,value,total,age
def seeds(n,seed,cap):
    r=np.random.default_rng(seed);return r.integers(0,2,size=(8,n),dtype=np.int8),r.random((8,cap,3)),r.random(cap//CHUNK+1)
def controller(dev):
    start=time.process_time();X=[];Y=[]
    for seed,n,c,_ in dev:
        enc=encode(n,c);a,u,_=seeds(n,seed+911,CAP)
        for i in range(2):
            x,b=fit_trace(*enc,a[i],u[i],.35,CAP)
            for j,row in enumerate(x):
                X.append(row);f=b[min(j+3,len(b)-1)];Y.append((b[j]-f)/len(c)+.25*int(f==0 and b[j]>0))
    X=np.array(X);Y=np.array(Y);w=np.linalg.solve(X.T@X+.5*np.eye(X.shape[1]),X.T@Y)
    return w,dict(rows=len(Y),weights=w.tolist(),cpu=time.process_time()-start)
def run(n,c,seed,mode,noise,cap,w):
    t=time.process_time();enc=encode(n,c);a,u,q=seeds(n,seed,cap);pred,unsat,used,age=solve(*enc,a,u,q,noise,cap,MODES.index(mode),w);valid=check(c,pred);cpu=time.process_time()-t
    assert valid==(unsat==0)
    return dict(mode=mode,noise=noise,cap=cap,used=int(used),solved=int(valid),unsat=int(unsat),cpu=cpu,age=age.tolist(),assignment=''.join(map(str,pred.tolist())) if valid else None)
def smoke(z):
    rng=np.random.default_rng(3980000);cases=0
    for n in (4,6,9):
        for j in range(12):
            c=np.array([rng.choice(np.arange(1,n+1),3,replace=False)*rng.choice([-1,1],3) for _ in range(3*n)],np.int32)
            a,_=z.solve(n,c);truth=any(check(c,np.array(x,np.int8)) for x in itertools.product((0,1),repeat=n));assert truth==(a is not None)
            v,s,idx,slot,deg=encode(n,c);a=rng.integers(0,2,size=n,dtype=np.int8);cc=counts(a,v,s)
            for _ in range(24):
                x=int(rng.integers(n));old=int(np.sum(cc==0));d=delta(a,cc,x,s,idx,slot,deg);flip(a,cc,x,s,idx,slot,deg);assert np.array_equal(cc,counts(a,v,s)) and int(np.sum(cc==0))==old+d;cases+=1
    assert z.solve(3,np.array(list(itertools.product((-1,1),repeat=3)))*np.arange(1,4))[0] is None
    c=np.array([[1,2,3],[-1,-2,3]],np.int32);enc=encode(3,c);a,u,q=seeds(3,3980001,CAP);w=np.zeros(9);fit_trace(*enc,a[0],u[0],.35,CAP)
    for i in range(len(MODES)):solve(*enc,a,u,q,.35,CAP,i,w)
    return dict(z3_vs_exhaustive=36,incremental_flip_cases=cases,explicit_unsat=True)
def main(args):
    z=Z3();checks=smoke(z);start=time.process_time();dev=[];gen=[]
    for i in range(args.dev_roots):
        for j,(n,d) in enumerate(DEV):
            seed=3990000+i*1000+j*100;rows,g=make(z,n,d,seed,args.dev_count);gen.append(dict(split='dev',root=i,stratum=j,**g));dev.extend((seed+l,n,c,t) for l,(c,t) in enumerate(rows))
    w,fit=controller(dev);tune=[]
    for seed,n,c,_ in dev:
        for mode in MODES:
            for noise in (.15,.35,.55):tune.append(dict(seed=seed,n=n,**run(n,c,seed+50000,mode,noise,CAP,w)))
    chosen={mode:max((.15,.35,.55),key=lambda p:(sum(q['solved'] for q in tune if q['mode']==mode and q['noise']==p),-sum(q['unsat'] for q in tune if q['mode']==mode and q['noise']==p),-p)) for mode in MODES};print('tuned',chosen,flush=True)
    rows=[];common=[];baseline=[];formulas=[]
    for i in range(args.roots):
        for j,(n,d) in enumerate(TEST):
            seed=4010000+i*1000+j*100;ff,g=make(z,n,d,seed,args.count);gen.append(dict(split='test',root=i,stratum=j,**g))
            for l,(c,t) in enumerate(ff):
                s=seed+l;formulas.append(dict(seed=s,root=i,stratum=j,n=n,clauses=c.tolist()));baseline.append(dict(seed=s,root=i,stratum=j,solved=1,cpu=t));order=list(MODES);random.Random(s).shuffle(order)
                for mode in order:
                    rows.append(dict(seed=s,root=i,stratum=j,**run(n,c,s+50000,mode,chosen[mode],CAP,w)))
                    r=rows[-1].copy() if chosen[mode]==.35 else dict(seed=s,root=i,stratum=j,**run(n,c,s+50000,mode,.35,CAP,w));common.append(r)
        print('eval root',i+1,flush=True)
    def summarize(rs):
        out={}
        for mode in MODES:
            a=[r for r in rs if r['mode']==mode];cs=[sum(q['solved'] for q in a if q['root']==i) for i in range(args.roots)];out[mode]=dict(exact=sum(cs)/len(a),root_counts=cs,strata=[sum(q['solved'] for q in a if q['stratum']==j)/(args.roots*args.count) for j in range(len(TEST))],mean_ms=1000*sum(q['cpu'] for q in a)/len(a),mean_flips=sum(q['used'] for q in a)/len(a),mean_residual=sum(q['unsat'] for q in a)/len(a))
        return out
    return dict(schema='TRMP-GYM-13A/v1',scope='random SAT-conditioned 3-CNF; incremental stochastic local search; exploratory, not native TRMP/BPD',env=dict(python=platform.python_version(),numpy=np.__version__,numba=numba_version,z3=z.z.Z3_get_full_version().decode(),cpu=time.process_time()-start,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),config=dict(dev=DEV,test=TEST,roots=args.roots,dev_roots=args.dev_roots,count=args.count,dev_count=args.dev_count,cap=CAP,chunk=CHUNK,warm=WARM,reserved=[610000,610063]),checks=checks,fit=fit,chosen=chosen,tuned=summarize(rows),common=summarize(common),z3=dict(solved=len(baseline),mean_ms=1000*sum(q['cpu'] for q in baseline)/len(baseline),strata_ms=[1000*sum(q['cpu'] for q in baseline if q['stratum']==j)/(args.roots*args.count) for j in range(len(TEST))]),generator=gen,rows=rows,common_rows=common,tuning=tune,baseline=baseline,formulas=formulas)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=8);p.add_argument('--count',type=int,default=16);p.add_argument('--dev-roots',type=int,default=3);p.add_argument('--dev-count',type=int,default=8);p.add_argument('--out',default='receipt_sat.json');a=p.parse_args();r=main(a);open(a.out,'w').write(json.dumps(r,indent=2)+'\n');print(json.dumps({k:r[k] for k in ('env','checks','fit','chosen','tuned','common','z3')},indent=2),flush=True)
