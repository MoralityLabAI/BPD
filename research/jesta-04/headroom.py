"""Fixed episodic recall and oracle headroom, CPU-only development."""
import hashlib, json
import numpy as np

K, L, C, Q, D, A = 8, 24, 24, 4, 4, 3
ARMS = ("ttt","soft","nearest","shuffle0","shuffle1","privileged",
        "periodic","random0","random1","always","oracle")

def digest(*arrays):
    h=hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()

def world(seed, modes=K, length=L, cycles=4):
    rng=np.random.default_rng(seed)
    mat=rng.normal(size=(modes,D,D))
    mat*=.55/np.linalg.norm(mat,ord=2,axis=(1,2))[:,None,None]
    drive=rng.normal(0,.55,size=(modes,A,D))
    keys=rng.normal(size=(modes,8))
    keys/=np.linalg.norm(keys,axis=1,keepdims=True)
    order=np.concatenate([rng.permutation(modes) for _ in range(cycles)])
    n=len(order)*length
    x=np.zeros((n+1,D)); x[0]=rng.normal(0,.3,D)
    u=rng.normal(0,.7,(n,A))
    cue=np.zeros((n+1,8))
    noise=.12 if seed%2==0 else .32
    for j,m in enumerate(order):
        key=keys[m]+rng.normal(0,noise,8)
        cue[j*length]=key/np.linalg.norm(key)
        for t in range(j*length,(j+1)*length):
            x[t+1]=x[t]@mat[m]+u[t]@drive[m]+rng.normal(0,.025,D)
    return x,u,cue,order

def loss(mse):
    return mse/(mse+.05)

def evaluate(seed, mutate=-1, trace=False):
    x,u,cue,order=world(seed)
    f=np.concatenate([x[:-1],u],axis=1)
    y=x[1:].copy()
    if mutate>=0: y[mutate]+=3
    w=np.zeros((D+A,D)); cache=[]; rng=np.random.default_rng(seed+900000)
    results={a:[] for a in ARMS}; raws={a:[] for a in ARMS}
    preds=[]; visits=0; max_update=0.; calls={a:0 for a in ARMS}
    for j,m in enumerate(order):
        start=j*L
        if j>=K:
            assert cache
            keys,values,ids=zip(*cache)
            keys=np.stack(keys); values=np.stack(values); ids=np.array(ids)
            logits=12*(keys@cue[start]); alpha=np.exp(logits-logits.max())
            alpha/=alpha.sum()
            one=np.eye(len(alpha))[np.argmax(logits)]
            soft=np.einsum("n,nij->ij",alpha,values)
            near=np.einsum("n,nij->ij",one,values)
            sh0=np.einsum("n,nij->ij",alpha,values[rng.permutation(len(alpha))])
            sh1=np.einsum("n,nij->ij",alpha,values[rng.permutation(len(alpha))])
            hits=np.flatnonzero(ids==m)
            assert len(hits)
            priv=values[hits[-1]]
            visits+=len(cache)
            gates={"soft":np.arange(L)<Q,"nearest":np.arange(L)<Q,
                   "shuffle0":np.arange(L)<Q,"shuffle1":np.arange(L)<Q,
                   "privileged":np.arange(L)<Q,"periodic":np.arange(L)%6==0,
                   "always":np.ones(L,bool)}
            for a in ("random0","random1"):
                gates[a]=np.zeros(L,bool); gates[a][rng.choice(L,Q,replace=False)]=True
            variants={a:soft for a in gates}
            variants.update(nearest=near,shuffle0=sh0,shuffle1=sh1,privileged=priv)
            ep={a:[] for a in ARMS if a!="oracle"}; all_soft=[]
        for off in range(L):
            t=start+off
            base=f[t]@w
            if j>=K:
                ep["ttt"].append(float(np.mean((y[t]-base)**2)))
                corr=base+.85*(f[t]@(soft-w))
                all_soft.append(float(np.mean((y[t]-corr)**2)))
                p=[base.tolist()]
                for a,v in variants.items():
                    route=gates[a][off]
                    out=base+.85*(f[t]@(v-w)) if route else base
                    ep[a].append(float(np.mean((y[t]-out)**2)))
                    calls[a]+=int(route)
                    p.append(out.tolist())
                if trace: preds.append(p)
            delta=.6*np.outer(f[t],y[t]-base)/(.1+f[t]@f[t])
            delta*=min(1.,.25/max(1e-12,np.linalg.norm(delta)))
            old=w.copy();w+=delta;w*=min(1.,5/max(1e-12,np.linalg.norm(w)))
            max_update=max(max_update,float(np.linalg.norm(w-old)))
        if j>=K:
            base=np.array(ep["ttt"]); all_soft=np.array(all_soft)
            order2=np.argsort(-(loss(base)-loss(all_soft)),kind="stable")[:Q]
            ep["oracle"]=base.copy();ep["oracle"][order2]=all_soft[order2]
            calls["oracle"]+=Q
            for a,v in ep.items():
                v=np.asarray(v); raws[a].append(v.tolist()); results[a].append(loss(v).tolist())
        F=f[start:start+L];Y=y[start:start+L]
        ridge=np.linalg.solve(F.T@F+.1*np.eye(D+A),F.T@Y)
        cache=(cache+[(cue[start].copy(),ridge,int(m))])[-C:]
    assert max_update<=.250000001
    for a in ARMS:
        expected=0 if a=="ttt" else 24*L if a=="always" else 24*Q
        assert calls[a]==expected,(a,calls[a])
    out={}
    for a in ARMS:
        v=np.array(results[a]);r=np.array(raws[a])
        out[a]=dict(early=float(v[:,:Q].mean()),all=float(v.mean()),
                    early_mse=float(r[:,:Q].mean()),mse=float(r.mean()),calls=calls[a])
    return dict(seed=seed,stream_sha256=digest(x,u,cue,order),visits=visits,
                max_update=max_update,arms=out,trace=preds)

def run():
    a=evaluate(26121700,trace=True); b=evaluate(26121700,trace=True)
    assert a==b
    at=K*L+7
    c=evaluate(26121700,mutate=at,trace=True)
    assert a["trace"][:8]==c["trace"][:8]
    rows=[evaluate(26121700+i) for i in range(64)]
    for r in rows: del r["trace"]
    def v(arm,k):return np.array([r["arms"][arm][k] for r in rows])
    aggregate={a:{k:float(v(a,k).mean()) for k in rows[0]["arms"][a]} for a in ARMS}
    primary=(v("shuffle0","early")+v("shuffle1","early"))/2-v("soft","early")
    effects=dict(primary=primary,ttt_early=v("ttt","early")-v("soft","early"),
        nearest_early=v("nearest","early")-v("soft","early"),
        privileged_early=v("privileged","early")-v("soft","early"),
        periodic_cue=v("periodic","all")-v("soft","all"),
        periodic_oracle=v("periodic","all")-v("oracle","all"),
        random_cue=(v("random0","all")+v("random1","all"))/2-v("soft","all"),
        ttt_always=v("ttt","all")-v("always","all"))
    ids=np.random.default_rng(90124).integers(0,64,(2000,64))
    contrasts={k:dict(mean=float(e.mean()),wins=int((e>0).sum()),
                      losses=int((e<0).sum()),ci=np.quantile(e[ids].mean(1),[.025,.975]).tolist())
               for k,e in effects.items()}
    sh=v("shuffle0","early")-v("shuffle1","early")
    pilot=dict(schema_version=1,experiment_id="JESTA-04-recall",
       independent_unit="independent recurring dynamics world",alpha="0.05",
       scientific_min_effect="0.02",target_effect="0.05",measurement_resolution="0.000001",
       sham_quantile="0.95",sham_confidence="0.95",planned_comparisons=8,
       confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,
       units_independent=True,pilot=[dict(unit_id=str(r["seed"]),paired_effect=f"{e:.10f}",
       sham_effects=[f"{s:.10f}"]) for r,e,s in zip(rows,primary,sh)])
    return dict(roots=64,scored_steps=24*L,checks=["exact_root_replay","target_mutation_prefix"],
                aggregate=aggregate,contrasts=contrasts,rows=rows,pilot=pilot,
                costs=dict(key_visits=rows[0]["visits"],key_dim=8,value_floats=28,
                           max_cache_floats=C*(8+28),projection_multiplies=28),
                numpy=np.__version__)

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
