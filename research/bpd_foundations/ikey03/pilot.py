"""IKEY-03: development-only synthetic noisy semantic anchors."""
import itertools as it, json, hashlib, platform, sys, warnings
from pathlib import Path
from math import comb
import numpy as np
import sklearn
from sklearn.decomposition import FastICA
from sklearn.exceptions import ConvergenceWarning
D=4; N=4096; R=64; SEED=410903; K=96
P=np.array(list(it.permutations(range(D)))); PI={tuple(p):i for i,p in enumerate(P)}
REL=np.array([[PI[tuple(q[np.argsort(p)])] for q in P] for p in P])
ST=np.array(list(it.product([-1.,1.],repeat=D))); MASK=np.array([[-1 if j in c else 1 for j in range(D)] for c in it.combinations(range(D),2)])
DS=np.repeat(ST,6,axis=0); RS=DS*np.tile(MASK,(16,1)); TR=DS>0; OLD=RS>0
GEO=('orth','shear','wide'); BUD=(8,32,128); NOISE=(0,.2,.4)
def norm(x): return x/np.linalg.norm(x,axis=1,keepdims=True)
def frame(r,w,shear):
    q=np.linalg.qr(r.normal(size=(w,D)))[0].T
    if not shear:return q
    a=np.linalg.qr(r.normal(size=(D,D)))[0]; b=np.linalg.qr(r.normal(size=(D,D)))[0]
    return a@np.diag([.65,.9,1.15,1.5])@b@q
def fit(x,seed):
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter('always',ConvergenceWarning)
        f=FastICA(n_components=D,whiten='unit-variance',random_state=seed,max_iter=1000,tol=1e-5).fit(x)
    z=f.transform(x); sk=np.mean(z**3,axis=0); s=np.where(sk>=0,1.,-1.); z*=s
    return dict(w=f.components_.T*s,v=f.mixing_.T*s[:,None],c=np.corrcoef((z*z).T),s=np.abs(sk),k=np.mean(z**4,axis=0)-3,warn=len(ws))
def cost(a,b):return np.array([np.mean((a['c']-b['c'][np.ix_(p,p)])**2)+np.mean(((a['s']-b['s'][p])/5)**2)+np.mean(((a['k']-b['k'][p])/25)**2) for p in P])
def anchor(f,x,y):
    z=x@f['w']; z-=z.mean(0); y=y-y.mean(); den=np.linalg.norm(z,axis=0)*np.linalg.norm(y)
    c=np.divide(y@z,den,out=np.zeros(D),where=den>1e-15); order=np.argsort(-np.abs(c)); i=int(order[0]); mag=abs(c[i]); margin=mag-abs(c[order[1]])
    return i,1 if c[i]>=0 else -1,bool(mag>=.45 and margin>=.15)
def atlas(fs,loss,anchors=None):
    if anchors is not None:
        a,b,c=anchors; loss=np.where((P[:,a[0]]==b[0])[:,None]&(P[:,a[0]]==c[0])[None,:],loss,np.inf)
    i,j=np.unravel_index(np.argmin(loss),loss.shape); p=P[j]; s=np.ones(D)
    if anchors is not None:s[a[0]]=a[1]*c[1]
    return (fs[0]['w']*s)@fs[2]['v'][p]
def signatures(bits):
    # 20 actual recurrent Boolean programs; first four are invertible update/read.
    out=[]
    for j in range(20):
        b=bits.copy(); i=j%4; k=(i+1)%4
        b[:,i]^=b[:,k]; b[:,k]^=b[:,i]; b[:,i]^=b[:,k] # swap via XOR recurrence
        if j>=4:
            b[:,(i+2)%4]^=b[:,i]; b[:,k]=~b[:,k]
            if j%3==0:b[:,(i+3)%4]=False
            if j%5==0:b[:,i]^=b[:,(i+2)%4]
        out.append(b[:,k if j<4 else (i+j//4)%4])
    return np.array(out).T
def evaluate(base,z,decoder):
    t=z-(z*base).sum(1,keepdims=True)*base
    if np.min(np.linalg.norm(t,axis=1))<1e-12:return None,1.
    v=norm(t); err=max(abs(np.linalg.norm(v,axis=1)-1).max(),abs(np.linalg.norm(v-base,axis=1)-np.sqrt(2)).max())
    assert err<1e-10
    return v@decoder>0,float(err)
def score(b):
    if b is None: return [-1,-1,-1,-1,'','']
    hit=b[:,0]==TR[:,0]; old=OLD[:,0]==TR[:,0]; full=(signatures(b)==signatures(TR)).all(1)
    assert np.array_equal(full,(b==TR).all(1))
    return [int(full.sum()),int(hit.sum()),int((hit&~old).sum()),int((~hit&old).sum()),np.packbits(full).tobytes().hex(),np.packbits(hit).tobytes().hex()]
def one(r,regime,geo,idx):
    p=np.array([.09,.09,.16,.24] if regime=='exchange' else [.5,.08,.14,.22]); w=[4,6,8] if geo=='wide' else [4]*3
    m=[frame(r,j,geo!='orth') for j in w]; f=[]; cal=[]; labels=[]; noise=[]
    for i,M in enumerate(m):
        z=((r.random((N,D))<p)-p)/np.sqrt(p*(1-p))*r.choice([.7,1.3],(N,1)); f.append(fit(z@M,idx*3+i))
        # Balanced in every nested prefix (8,32,128), other signs independent.
        s=r.choice([-1.,1.],(128,D)); s[:,0]=np.tile([-1.,1.],64); x=s*r.uniform(.4,.8,(128,D)); cal.append(norm(x@M)); labels.append(s[:,0]); noise.append(r.random(128))
    ab,bc,ac=cost(f[0],f[1]),cost(f[1],f[2]),cost(f[0],f[2]); loss=ab[:,None]+ac[None,:]+bc[REL]; g=atlas(f,loss)
    amp=r.uniform(.85,1.15,(K,D)); amp[:,0]=r.uniform(1.1,1.4,K); x=norm((DS*amp)@m[0]); base=norm((RS*amp)@m[2]); true=norm((DS*amp)@m[2]); dec=np.linalg.pinv(m[2]); outcomes={'noop':score(base@dec>0)}; gate={}; dose=0; failed=[]
    def add(name,z):
        nonlocal dose
        b,e=evaluate(base,z,dec); outcomes[name]=score(b); dose=max(dose,e)
        if b is None:failed.append(name)
    add('geometry',x@g); add('oracle',true); add('random',r.normal(size=base.shape))
    for n,q in it.product(BUD,NOISE):
        key=f'{n}_{int(q*100)}'; y=[a[:n]*np.where(b[:n]<q,-1,1) for a,b in zip(labels,noise)]; a=[anchor(ff,xx[:n],yy) for ff,xx,yy in zip(f,cal,y)]
        use=all(z[2] for z in a); gate[key]=use; hard=atlas(f,loss,a); add('hard_'+key,x@hard); add('gate_'+key,x@(hard if use else g))
        # Same local label budget; direct physical cross-covariance vectors.
        vec=[(yy-yy.mean())@xx[:n] for xx,yy in zip(cal,y)]; v0,v2=vec[0],vec[2]
        if min(np.linalg.norm(v0),np.linalg.norm(v2))<1e-12: outcomes['rank_'+key]=[-1,-1,-1,-1,'','']; failed.append('rank_'+key)
        else:add('rank_'+key,(x@v0)[:,None]*v2)
        if (n,q)==(32,.2):
            for j in range(4):
                a=[anchor(ff,xx[:n],r.permutation(yy)) for ff,xx,yy in zip(f,cal,y)]; add('sham'+str(j),x@(atlas(f,loss,a) if all(z[2] for z in a) else g))
    return dict(geo=geo,regime=regime,arms=outcomes,gate=gate,dose=dose,failed=failed,warnings=sum(z['warn'] for z in f))
def run():
    rows=[]
    for i,seed in enumerate(np.random.SeedSequence(SEED).spawn(R)):
        r=np.random.default_rng(seed); regime='exchange' if r.integers(2)==0 else 'sign'; rows.append([one(np.random.default_rng(s),regime,g,i) for s,g in zip(seed.spawn(3),GEO)])
    return dict(seed=SEED,python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows)
def count(z,a,k=0): return max(0,z['arms'][a][k]) # delivery failure retained as zero recovery

def summarize(r):
    result={}
    for j,g in enumerate(GEO):
        rows=[z[j] for z in r['rows']]; arms=rows[0]['arms']; table={a:[sum(count(z,a,k) for z in rows) for k in range(4)] for a in arms}; result[g]=dict(counts=table,accepted={a:sum(z['gate'][a] for z in rows) for a in rows[0]['gate']},warnings=sum(z['warnings'] for z in rows),failures={a:sum(a in z['failed'] for z in rows) for a in arms if any(a in z['failed'] for z in rows)},max_delivered_dose_error=max(z['dose'] for z in rows if not z['failed']))
    z=[v[2] for v in r['rows']]; d=np.array([count(v,'gate_32_20')-count(v,'geometry') for v in z])/K; pos=int((d>0).sum()); neg=int((d<0).sum()); n=pos+neg; p=min(1,81*2*sum(comb(n,k) for k in range(min(pos,neg)+1))/2**n) if n else 1
    boot=d[np.random.default_rng(99).integers(R,size=(10000,R))].mean(1)
    result['primary']=dict(effect=float(d.mean()),ci=np.quantile(boot,[.025,.975]).tolist(),positive=pos,negative=neg,tied=R-n,adjusted_sign_p=p,regimes={a:sum(v['regime']==a for v in z) for a in ('exchange','sign')})
    return result
def planner(r):
    return dict(schema_version=1,experiment_id='BPD-IKEY-03-SYNTHETIC',independent_unit='synthetic mixture world, repeated geometries within root',alpha='0.05',scientific_min_effect='0.08',target_effect='0.25',measurement_resolution='1/96',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=81,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(i),paired_effect=f"{count(z,'gate_32_20')-count(z,'geometry')}/96",sham_effects=[f"{count(z,'sham'+str(k))-count(z,'geometry')}/96" for k in range(4)]) for i,(_,_,z) in enumerate(r['rows'])])
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);r=run()
    for name,obj in [('receipt',r),('summary',summarize(r)),('planner_input',planner(r))]: (out/(name+'.json')).write_text(json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n')
