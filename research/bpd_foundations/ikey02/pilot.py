"""IKEY-02 development only. Independent ICA proxy, not upstream iKey."""
import argparse, hashlib, itertools, json, platform, warnings
from pathlib import Path
from math import comb
import numpy as np
import sklearn
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
D,N,CAL,ROOTS,DIAG,SEED=4,4096,256,64,16,410902
P=np.array(list(itertools.permutations(range(D))))
PI={tuple(p):i for i,p in enumerate(P)}
REL=np.array([[PI[tuple(q[np.argsort(p)])] for q in P] for p in P])
ST=np.array(list(itertools.product([-1.,1.],repeat=D)))/2
MASK=np.array([[-1. if i in c else 1. for i in range(D)] for c in itertools.combinations(range(D),2)])
DON=np.repeat(ST,len(MASK),axis=0); REC=DON*np.tile(MASK,(len(ST),1)); CASES=len(DON)
ARMS=('noop','oracle','direct','via','joint','anchored','anchor_only','shuffle','sham0','sham1','sham2','sham3','sham4')
CONTRASTS=(('anchored','joint'),('joint','direct'),('joint','via'),('anchored','anchor_only'),('anchored','shuffle'),('joint','sham0'),('anchored','sham0'),('oracle','anchored'))

def orth(r):
    q,s=np.linalg.qr(r.normal(size=(D,D))); return q*np.sign(np.diag(s))
def draw(r,n,p):
    return ((r.random((n,D))<p)-p)/np.sqrt(p*(1-p))*r.choice([.7,1.3],size=(n,1))
def fit(x,cal,y,seed):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always',ConvergenceWarning)
        f=FastICA(n_components=D,whiten='unit-variance',random_state=seed,max_iter=1000,tol=1e-5).fit(x)
    z=f.transform(x); skew=np.mean(z**3,axis=0); sign=np.where(skew>=0,1.,-1.); z*=sign
    u,_,v=np.linalg.svd(f.components_.T*sign,full_matrices=False); b=u@v
    corr=np.corrcoef((cal@b).T,y)[-1,:D]; a=int(np.argmax(np.abs(corr)))
    return dict(b=b,c=np.corrcoef((z*z).T),s=np.abs(skew),k=np.mean(z**4,axis=0)-3,a=a,sgn=float(np.sign(corr[a])),warn=len(w),it=int(f.n_iter_))
def cost(a,b):
    return np.array([np.mean((a['c']-b['c'][np.ix_(p,p)])**2)+np.mean(((a['s']-b['s'][p])/5)**2)+np.mean(((a['k']-b['k'][p])/25)**2) for p in P])
def joint(a,b,c,ab,bc,ac,anchor=False):
    loss=ab[:,None]+ac[None,:]+bc[REL]
    if anchor:
        loss=np.where((P[:,a['a']]==b['a'])[:,None]&(P[:,a['a']]==c['a'])[None,:],loss,np.inf)
    i,j=np.unravel_index(np.argmin(loss),loss.shape); return P[i],P[j]
def mapping(a,b,p,anchor=False):
    s=np.ones(D)
    if anchor: s[a['a']]=a['sgn']*b['sgn']
    return (a['b']*s)@b['b'][:,p].T
def signature(bits):
    # 4 identity, 4 NOT, 6 XOR, 4 reset/read, 2 sequential XOR then NOT.
    return np.column_stack([bits,~bits,*[bits[:,i]^bits[:,j] for i,j in itertools.combinations(range(D),2)],np.zeros((len(bits),4),bool),~(bits[:,0]^bits[:,1]),~(bits[:,2]^bits[:,3])])
def deliver(r,x):
    t=x-np.sum(r*x,axis=1,keepdims=True)*r; n=np.linalg.norm(t,axis=1,keepdims=True)
    if np.min(n)<1e-12: raise ValueError('degenerate tangent')
    v=t/n; err=max(np.max(np.abs(np.linalg.norm(v,axis=1)-1)),np.max(np.abs(np.linalg.norm(v-r,axis=1)-np.sqrt(2))))
    if err>1e-10: raise ValueError('dose mismatch')
    return v,float(err)
def pack(x): return np.packbits(x).tobytes().hex()
def counts(bits):
    truth=DON>0; initial=REC>0; good=bits==truth; old=initial==truth
    full=np.all(signature(bits)==signature(truth),axis=1)
    assert np.array_equal(full,good.all(axis=1))
    return [int(full.sum()),int(good[:,0].sum()),int((good[:,0]&~old[:,0]).sum()),int((~good[:,0]&old[:,0]).sum()),pack(full),pack(good[:,0])]
def world(seq,idx):
    r=np.random.default_rng(seq); regime=('exchange' if r.integers(2)==0 else 'sign') if idx<ROOTS else 'distinct'
    p={'exchange':[.09,.09,.16,.24],'sign':[.5,.08,.14,.22],'distinct':[.045,.075,.12,.18]}[regime]; p=np.array(p)
    q=[orth(r) for _ in range(3)]; fs=[]
    for i in range(3):
        cal=ST[r.permutation(np.tile(np.arange(16),CAL//16))]; fs.append(fit(draw(r,N,p)@q[i],cal@q[i],cal[:,0],idx*3+i))
    a,b,c=fs; ab,bc,ac=cost(a,b),cost(b,c),cost(a,c)
    rab=mapping(a,b,P[ab.argmin()]); rbc=mapping(b,c,P[bc.argmin()]); rac=mapping(a,c,P[ac.argmin()])
    pb,pc=joint(a,b,c,ab,bc,ac); jb=mapping(a,b,pb); jc=mapping(a,c,pc); jbc=mapping(b,c,pc[np.argsort(pb)])
    pb,pc=joint(a,b,c,ab,bc,ac,True); anchored=mapping(a,c,pc,True)
    x=DON@q[0]; base=REC@q[2]; dest=DON@q[2]; ar=(x@a['b'][:,a['a']])*a['sgn']; axis=c['b'][:,c['a']]*c['sgn']
    shuffle=np.empty(CASES,int)
    for state in ST:
        ix=np.flatnonzero((REC==state).all(axis=1)); shuffle[ix]=r.permutation(ix)
    proposals=[dest,x@rac,x@rab@rbc,x@jc,x@anchored,ar[:,None]*axis,x[shuffle]@anchored,*[r.normal(size=base.shape) for _ in range(5)]]
    vals={'noop':counts(base@q[2].T>0)}; dose=0.
    for name,z in zip(ARMS[1:],proposals):
        out,err=deliver(base,z); dose=max(dose,err); vals[name]=counts(out@q[2].T>0)
    assert vals['oracle'][:4]==[96,96,48,0]
    return dict(i=idx,regime=regime,arms=vals,dose=dose,cycle=float(np.linalg.norm(rac-rab@rbc)/2),joint_cycle=float(np.linalg.norm(jc-jb@jbc)/2),gap=float(min(np.diff(np.sort(z)[:2])[0] for z in (ab,bc,ac))),near_tie=bool(min(np.diff(np.sort(z)[:2])[0] for z in (ab,bc,ac))<.002),weak_sign=bool(min(np.min(f['s']) for f in fs)<.1),anchor_axis_correct=[bool(abs(f['b'][:,f['a']]@qq.T[:,0])>.9 and f['sgn']*(f['b'][:,f['a']]@qq.T[:,0])>0) for f,qq in zip(fs,q)],warnings=sum(f['warn'] for f in fs),iterations=max(f['it'] for f in fs))
def run():
    rows=[world(s,i) for i,s in enumerate(np.random.SeedSequence(SEED).spawn(ROOTS+DIAG))]
    return dict(seed=SEED,python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),cases_per_root=CASES,rows=rows)
def planner(r):
    return dict(schema_version=1,experiment_id='BPD-IKEY-02-SYNTHETIC',independent_unit='independent mixture world and three coordinate frames',alpha='0.05',scientific_min_effect='0.08',target_effect='0.25',measurement_resolution='1/96',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=len(CONTRASTS),confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(z['i']),paired_effect=f"{z['arms']['anchored'][0]-z['arms']['joint'][0]}/{CASES}",sham_effects=[f"{z['arms'][f'sham{k}'][0]-z['arms']['sham0'][0]}/{CASES}" for k in range(1,5)]) for z in r['rows'][:ROOTS]])
def summary(r):
    out={}
    for tag,rows in [('primary',r['rows'][:ROOTS]),*[(t,[z for z in r['rows'] if z['regime']==t]) for t in ('exchange','sign','distinct')]]:
        n=len(rows); counts_={a:[sum(z['arms'][a][k] for z in rows) for k in range(4)] for a in ARMS}
        ds=np.array([z['arms']['anchored'][0]-z['arms']['joint'][0] for z in rows])/CASES
        sign=[]
        for a,b in CONTRASTS:
            v=np.array([z['arms'][a][0]-z['arms'][b][0] for z in rows]); pos=int((v>0).sum()); neg=int((v<0).sum()); m=pos+neg; p=min(1.,2*sum(comb(m,k) for k in range(min(pos,neg)+1))/2**m) if m else 1.
            sign.append([a,b,float(v.mean()/CASES),pos,neg,n-m,min(1.,p*len(CONTRASTS))])
        rng=np.random.default_rng(1009); boots=ds[rng.integers(n,size=(10000,n))].mean(axis=1)
        out[tag]=dict(n=n,cases=n*CASES,counts=counts_,effect=float(ds.mean()),ci=np.quantile(boots,[.025,.975]).tolist(),contrasts=sign,cycle_mean=float(np.mean([z['cycle'] for z in rows])),cycle_max=max(z['cycle'] for z in rows),joint_cycle_max=max(z['joint_cycle'] for z in rows),dose_max=max(z['dose'] for z in rows),near_tie=sum(z['near_tie'] for z in rows),weak_sign=sum(z['weak_sign'] for z in rows),anchors=sum(sum(z['anchor_axis_correct']) for z in rows),warnings=sum(z['warnings'] for z in rows))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); a=p.parse_args(); o=Path(a.out); o.mkdir(parents=True,exist_ok=True); r=run()
    for name,obj in [('receipt',r),('planner_input',planner(r)),('summary',summary(r))]: (o/(name+'.json')).write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
