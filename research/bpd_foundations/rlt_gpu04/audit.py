"""Independent NumPy audit of frozen allocation choice, scores and geometry."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.bpd_foundations.rlt01.audit import expected

GRID=(0.,.25,.5,.75,1.)
FIXED=tuple(f"grid{i}" for i in range(5))
CANDIDATES=(*FIXED,"constant")
ARMS=set((*CANDIDATES,"adaptive","shuffle","wrong_target","clean","sham0","sham1","sham2","sham3"))


def joint(p,y,rev2,reset2):
    x=p.astype(np.float64)-p.max(-1,keepdims=True)
    ce=np.log(np.exp(x).sum(-1))-np.take_along_axis(x,y[...,None],-1)[...,0]
    return int((p.argmax(-1)==y)[:,rev2].all(1).sum()),float(((ce[:,rev2].max(1)+ce[:,reset2].mean(1))/2).mean())


def advancement(smoke, partial, effects, means):
    """Return the registered advancement gate as a JSON-compatible bool."""
    return bool(not smoke and not partial and np.mean(effects)>=.10
                and min(means["shuffle"],means["wrong"],means["sham"])>0
                and means["full2"]>=0 and means["corruption"]<=.05)


def audit(path,partial=False):
    if partial:
        rows=[json.loads(f.read_text()) for f in sorted(path.glob("root-*.json"))]
        rec=dict(scope="partial",roots=[x["root"] for x in rows],raw_sha256={f"raw-{x['root']['seed']}.npz":x["raw_sha256"] for x in rows})
    else:
        rec=json.loads((path/"receipt.json").read_text())
    smoke=rec["scope"]=="engineering smoke"
    seeds=[1262499] if smoke else list(range(1262401,1262401+(len(rec["roots"]) if partial else 12)))
    assert 0<len(seeds)<=12 and [r["seed"] for r in rec["roots"]]==seeds
    effects=[]; endpoints=0; worst=0.; vetoes=[]
    for r in rec["roots"]:
        f=path/f"raw-{r['seed']}.npz"
        assert hashlib.sha256(f.read_bytes()).hexdigest()==rec["raw_sha256"][f.name]
        with np.load(f,allow_pickle=False) as a:
            state,t=a["state"],a["tokens"]
            gold,cf=expected(state,t),expected(state,t,True)
            assert np.array_equal(gold,a["gold"]) and np.array_equal(cf,a["counterfactual"])
            train_cf=expected(a["train_state"],t,True)
            assert np.array_equal(train_cf,a["train_cf"])
            assert a["train_ids"].shape==(40,4) and a["held_ids"].shape==(128,4)
            assert not set(map(tuple,a["train_ids"]))&set(map(tuple,a["held_ids"]))
            reset=(gold==cf).all(0); rev=~reset; rev2=rev.copy(); rev2[:4]=False
            reset2=reset.copy(); reset2[:4]=False
            assert reset.sum()==14 and rev2.sum()==4 and set(r["arms"])==ARMS
            assert set(r["train_selection"])==set((*CANDIDATES,"adaptive"))
            assert a["teacher_loss_history"].shape==(8 if smoke else 128,)
            assert a["direction_loss"].shape==(5 if smoke else 96,2)
            for name in ("constant","adaptive"):
                assert a[name+"_loss"].shape==(5 if smoke else 96,) and np.isfinite(a[name+"_loss"]).all()
                assert a[name+"_params"].shape==((1,) if name=="constant" else (6,))
            for prefix,state_vec in (("train",a["train_state"]),("held",state)):
                z=a[prefix+"_z"]
                assert z.shape==(len(state_vec),4) and np.isfinite(z).all()
                target=1-state_vec
                features=np.concatenate((z,(2*target-1)[:,None]),axis=1)
                params=a["adaptive_params"]
                const=a["constant_params"]
                expected_alpha=.05+.9/(1+np.exp(-(params[0]+features@params[1:])))
                expected_constant=.05+.9/(1+np.exp(-const[0]))
                suffix="_train_alpha" if prefix=="train" else "_alpha"
                assert np.allclose(a["adaptive"+suffix],expected_alpha,atol=2e-6,rtol=2e-6)
                assert np.allclose(a["constant"+suffix],expected_constant,atol=2e-6,rtol=2e-6)
                if prefix=="held":
                    features[:,-1]=2*state_vec-1
                    wrong=.05+.9/(1+np.exp(-(params[0]+features@params[1:])))
                    assert np.allclose(a["wrong_target_alpha"],wrong,atol=2e-6,rtol=2e-6)
            for name,v in r["train_selection"].items():
                logits=a[name+"_train_logits"]
                assert logits.shape==(40,20,11) and np.isfinite(logits).all()
                count,ce=joint(logits,train_cf,rev2,reset2)
                assert count==v["joint"] and abs(ce-v["ce"])<2e-5
            selected=min(CANDIDATES,key=lambda n:(-r["train_selection"][n]["joint"],r["train_selection"][n]["ce"],CANDIDATES.index(n)))
            assert selected==r["selected_fixed"]
            ix=a["shuffle_index"]
            assert np.array_equal(np.sort(ix),np.arange(128)) and np.all(ix!=np.arange(128))
            assert np.array_equal(state[ix],state)
            assert np.array_equal(a["shuffle_alpha"],a["adaptive_alpha"][ix])
            for name,v in zip(FIXED,GRID):
                assert np.all(a[name+"_alpha"]==v) and np.all(a[name+"_train_alpha"]==v)
            assert np.all(a["constant_alpha"]==a["constant_alpha"][0])
            assert np.all(a["constant_alpha"]==a["constant_train_alpha"][0])
            assert np.all((a["adaptive_alpha"]>=.05)&(a["adaptive_alpha"]<=.95))
            for j in range(4):
                assert np.array_equal(a[f"sham{j}_alpha"],a["adaptive_alpha"])
            base=a["clean_logits"].argmax(-1)==gold
            rad=np.linalg.norm(a["L"],axis=-1); rad4=np.tile(rad,(4,1))
            hits={}
            for name,v in r["arms"].items():
                p=a[name+"_logits"]
                assert p.shape==(128,20,11) and np.isfinite(p).all()
                hit=p.argmax(-1)==cf; correct=p.argmax(-1)==gold; hits[name]=hit[:,rev2].all(1)
                checks=dict(ix=hit[:,:2].sum(),rev2=hits[name].sum(),rev_all=hit[:,rev].all(1).sum(),
                            full2=hit[:,4:].all(1).sum(),full=hit.all(1).sum(),reset=correct[:,reset].sum(),
                            reset_corrupted=(base[:,reset]&~correct[:,reset]).sum(),
                            reset_recovered=(~base[:,reset]&correct[:,reset]).sum(),per_word=hit.sum(0).tolist())
                assert all(v[k]==x for k,x in checks.items())
                alpha=a[name+"_alpha"]
                assert alpha.shape==(128,) and np.isfinite(alpha).all() and np.all((alpha>=0)&(alpha<=1))
                l0,l1,e1=a[name+"_L0"],a[name+"_L1"],a[name+"_L1_edit"]
                d0=np.linalg.norm(l0-a["L"],axis=-1); d1=np.linalg.norm(e1-l1,axis=-1)
                want0=rad*alpha[:,None] if name!="clean" else np.zeros_like(rad)
                want1=np.tile(rad*(1-alpha[:,None]),(4,1)) if name!="clean" else np.zeros_like(rad4)
                e=max(float(x.max()) for x in (
                    np.abs(np.linalg.norm(l0,axis=-1)-rad),
                    np.abs(np.linalg.norm(e1,axis=-1)-np.linalg.norm(l1,axis=-1)),
                    np.abs(d0-want0),np.abs(d1-want1),
                    np.abs(np.tile(d0,(4,1))+d1-(rad4 if name!="clean" else 0))))
                assert e<=1e-4 and v["certificate"]["h_equal"] and v["certificate"]["head"]==0
                worst=max(worst,e); endpoints+=128*20
            x,y=hits["adaptive"],hits[selected]
            delta=float(x.mean()-y.mean()); assert delta==r["primary"]; effects.append(delta)
            assert (x&~y).sum()==r["paired_gain"]
            assert (y&~x).sum()==r["paired_loss"]
            assert r["shams"]==[float(hits[f"sham{j}"].mean()-hits[f"sham{j+1}"].mean()) for j in (0,2)]
            vetoes.append(dict(shuffle=float(x.mean()-hits["shuffle"].mean()),
                               wrong=float(x.mean()-hits["wrong_target"].mean()),
                               sham=float(x.mean()-np.mean([hits[f"sham{j}"].mean() for j in range(4)])),
                               full2=(r["arms"]["adaptive"]["full2"]-r["arms"][selected]["full2"])/128,
                               corruption=r["arms"]["adaptive"]["reset_corrupted"]/(128*14)))
    means={k:float(np.mean([v[k] for v in vetoes])) for k in vetoes[0]}
    rng=np.random.default_rng(1262498); x=np.array(effects)
    interval=np.quantile(x[rng.integers(0,len(x),(10000,len(x)))].mean(1),[.025,.975]).tolist()
    return dict(scope=rec["scope"],roots=len(seeds),endpoints=endpoints,max_path_geometry_error=worst,
                primary_mean=float(x.mean()),root_bootstrap95=interval,root_effects=effects,
                veto_means=means,advancement=advancement(smoke,partial,x,means),confirmation_authorized=False,
                limitation="H/head certificates from runner; independent score and chord audit")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("path",type=Path);p.add_argument("--partial",action="store_true")
    a=p.parse_args();print(json.dumps(audit(a.path,a.partial),indent=2))
