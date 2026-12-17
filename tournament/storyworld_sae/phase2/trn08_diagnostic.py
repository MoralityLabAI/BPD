"""TRN08 retrospective diagnosis on archived native states, no GPU.

All roots are exposed development data. Fixed ridge=1 diagnostic, no
hyperparameter selection. Restricted-vocabulary semantic scores are not
native full-head translator scores. No model weights or checkpoints loaded.
"""
from __future__ import annotations
import argparse,hashlib,json,zipfile
from pathlib import Path
from collections import Counter
import numpy as np

SHA="66c982bfe814a7b26b70005ad3dfbd1b62b442e2"
ARMS=("joint_bpd","joint_random_source","clean_supervised","sae")
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(Path(p).read_text())
def checked(p,digest,keys):
    if sha(p)!=digest:raise ValueError("array digest mismatch: "+str(p))
    with zipfile.ZipFile(p) as z:
        if sum(i.file_size for i in z.infolist())>256*1024**2:raise ValueError("array memory bound")
    with np.load(p,allow_pickle=False) as z:
        a={k:z[k] for k in keys}
    if any(not np.isfinite(v).all() for v in a.values()):raise ValueError("nonfinite archive")
    return a
def wroot(rows):
    n=Counter(r["root_id"] for r in rows)
    w=np.array([1/n[r["root_id"]] for r in rows],float);return w/w.sum()
def ridge(X,Y,Z,w,intercept=False):
    """Ridge on a unit weighted mean row energy; equal fixed ridge for all."""
    X,Y,Z=map(lambda a:np.asarray(a,dtype=float),(X,Y,Z));w=np.asarray(w,dtype=float);w=w/w.sum()
    xm=np.average(X,axis=0,weights=w) if intercept else np.zeros(X.shape[1])
    ym=np.average(Y,axis=0,weights=w) if intercept else np.zeros(Y.shape[1])
    x=X-xm;z=Z-xm
    scale=max(float(np.sqrt(np.average(np.sum(x*x,axis=1),weights=w))),1e-12)
    x=x/scale;z=z/scale
    # Root weights normalized to mean one, so lambda=1 has explicit scale.
    s=np.sqrt(w*len(w));v=s[:,None]*x
    coef=np.linalg.solve(v@v.T+np.eye(len(v)),s[:,None]*(Y-ym))
    return ym+(z@v.T)@coef
def span_energy(R,Q,w):
    return float(np.average(np.sum((R@Q)**2,axis=-1),weights=w)/max(np.average(np.sum(R*R,axis=-1),weights=w),1e-30))
def check_rows(rows,plan,split):
    for r in rows:
        p=plan[r["case_id"]]
        if p["split"]!=split or any(p[k]!=r[k] for k in ("root_id","prompt_sha256","token_ids_sha256")):raise ValueError("case identity mismatch")
def disjoint(*groups):
    for i,g in enumerate(groups):
        for h in groups[i+1:]:
            for k in ("root_id","prompt_sha256","token_ids_sha256"):
                if {r[k] for r in g}&{r[k] for r in h}:raise ValueError("split overlap "+k)
def bank(path,raw,monitors,identity):
    m=read(path/"manifest.json");rows=m["rows"]
    for k,v in identity.items():
        if k=="adapter_source_sha256":continue # separately attested effect orchestrator
        if m.get(k)!=v:raise ValueError("native bank identity mismatch "+k)
    if not m["complete"]:raise ValueError("incomplete bank")
    a=checked(path/m["arrays_file"],m["arrays_sha256"],("clean","response","delta"))
    if sha(path/"panels.json")!=m["panels_sha256"]:raise ValueError("panel ledger digest mismatch")
    E=[];roots=[];direction={"component":[],"random":[]}
    for p in read(path/"panels.json"):
        if not p["eligible"] or not p["complete"]:raise ValueError("ineligible panel")
        keys=["clean__logits"]
        for arm in direction:
            for sign in ("plus","minus"):
                keys.extend([arm+"_"+sign+"__"+k for k in ("logits","delivered_delta","response")])
        z=checked(raw/p["raw_file"],p["raw_sha256"],keys)
        for arm in direction:
            for sign in ("plus","minus"):
                k=arm+"_"+sign;r=rows[len(E)]
                if (r["case_id"],r["arm"],r["sign"])!=(p["case_id"],arm,sign):raise ValueError("signed roster mismatch")
                if not np.array_equal(a["response"][len(E)],z[k+"__response"]) or not np.array_equal(a["delta"][len(E)],z[k+"__delivered_delta"]):raise ValueError("raw response mismatch")
                e=(z[k+"__logits"].astype(float)-z["clean__logits"])[monitors];E.append(e-e.mean())
            u=z[arm+"_plus__delivered_delta"].astype(float)-z[arm+"_minus__delivered_delta"]
            direction[arm].append(u/max(np.linalg.norm(u),1e-30))
        roots.append(p["root_id"])
    if len(E)!=len(rows):raise ValueError("incomplete effect roster")
    stats={}
    for arm,ds in direction.items():
        ds=np.stack(ds);C=np.abs(ds@ds.T);s=np.linalg.svd(ds,compute_uv=False);v=s*s
        stats[arm]={"roots":len(roots),"mean_abs_pair_cosine":float(C[np.triu_indices(len(ds),1)].mean()),"first_direction_energy_fraction":float(v[0]/v.sum()),"effective_rank":float(v.sum()**2/np.sum(v*v))}
    return m,a,np.stack(E),stats
def sae_codes(H,sp,t):
    pre=np.maximum(((H-sp["sae_mean"])/float(sp["sae_scale"]))@sp["sae_encoder"]+sp["sae_bias"],0)
    keep=np.argpartition(pre,-int(sp["sae_k"]),axis=1)[:,-int(sp["sae_k"]):]
    z=np.zeros_like(pre);np.put_along_axis(z,keep,np.take_along_axis(pre,keep,axis=1),axis=1)
    return z[:,sp["sae_ids"][t]]
def main(root,out):
    root=Path(root);n=root/"native-tournament";eff=root/"effect-evaluation"
    f=read(n/"frozen/fit.json");identity=f["identity"]
    if not f["complete"] or identity["evidence_class"]!="local_native_source_attested":raise ValueError("native frozen identity required")
    plan={r["case_id"]:r for r in read(n/"case_plan.json")}
    m,a,E,dm=bank(n/"map",n/"raw",f["monitor_ids"],identity)
    em,ea,EE,de=bank(eff/"bank",eff/"raw",f["monitor_ids"],identity)
    tm=read(n/"lens_train/manifest.json");vm=read(n/"evaluation/manifest.json")
    for v in (tm,vm):
        if v["identity"]!=identity or v["head_sha256"]!=f["head_sha256"]:raise ValueError("clean bank identity mismatch")
    for path,k in ((n/"map/manifest.json","map_manifest_sha256"),(n/"lens_train/manifest.json","train_manifest_sha256")):
        if sha(path)!=f["provenance"][k]:raise ValueError("frozen source changed")
    tr=checked(n/"lens_train/clean.npz",tm["arrays_sha256"],("states",))["states"]
    ev=checked(n/"evaluation/clean.npz",vm["arrays_sha256"],("states",))["states"]
    for rows,split in ((m["rows"],"train"),(tm["rows"],"lens_train"),(vm["rows"],"evaluation"),(em["rows"],"effect_evaluation")):check_rows(rows,plan,split)
    disjoint(m["rows"],tm["rows"],vm["rows"],em["rows"])
    maps={arm:checked(n/"frozen/maps"/(arm+"__learned.npz"),f["maps"][arm+"__learned.npz"],("Q","mean","sae_mean","sae_scale","sae_encoder","sae_bias","sae_k","sae_ids")) for arm in ARMS}
    # Orthonormalize the SAE decoder columns for physical retention. SAE
    # semantic features below are actual sparse codes, not decoder projection.
    bases={k:np.stack([np.linalg.qr(q)[0] for q in sp["Q"]]) for k,sp in maps.items()}
    # The finite-response instrument and its prediction target are distinct
    # from the clean intermediate-token readout problem.
    w=wroot(m["rows"]);we=wroot(em["rows"]);den=float(np.average(np.mean(EE*EE,axis=1),weights=we))
    result={"schema":"TRN08-retrospective-diagnostic/v1","source_commit":SHA,"scope":"exposed development, fixed retrospective readout; no confirmation or selection",
      "independent_roots":{"map":len(set(r["root_id"] for r in m["rows"])),"effect":len(set(r["root_id"] for r in em["rows"])),"evaluation":len(vm["rows"])},
      "source_direction_geometry":{"discovery":dm,"effect_evaluation":de},"effect_relative_mse":{},"heldout_response_energy":{},"restricted_semantic":{},"label_structure":{}}
    for t in range(tr.shape[1]):
        X=a["response"][:,t].astype(float);Z=ea["response"][:,t].astype(float);key=str(t)
        result["effect_relative_mse"][key]={}
        result["heldout_response_energy"][key]={}
        for name,Q in [("raw",None),*[(k,v[t]) for k,v in bases.items()]]:
            pred=ridge(X if Q is None else X@Q,E,Z if Q is None else Z@Q,w)
            result["effect_relative_mse"][key][name]=float(np.average(np.mean((pred-EE)**2,axis=1),weights=we)/den)
            if Q is not None:
                result["heldout_response_energy"][key][name]={}
                for arm in ("component","random"):
                    ix=np.array([r["arm"]==arm for r in em["rows"]]);result["heldout_response_energy"][key][name][arm]=span_energy(Z[ix],Q,we[ix])
    # Use one clean state per discovery root and the same labeled budget for
    # all entrants. The label vocabulary is fixed by TRAIN data only.
    seen={};ix=[]
    for j,r in enumerate(m["rows"]):
        if r["case_id"] not in seen:seen[r["case_id"]]=j;ix.append(j)
        elif not np.array_equal(a["clean"][j],a["clean"][seen[r["case_id"]]]):raise ValueError("clean row changed")
    mr=[m["rows"][j] for j in ix];mapH=a["clean"][ix]
    vids=f["label_ids"];V={i:j for j,i in enumerate(vids)};gold=np.array([plan[r["case_id"]]["label_id"] for r in vm["rows"]])
    if not set(gold)<=set(vids):raise ValueError("diagnostic roster lacks evaluation target")
    # The original fixed label roster includes some labels from the larger
    # budget. Scores are a restricted-roster diagnostic, not few-shot claims.
    for b in f["budgets"]:
        selected=set(f["fits"][f"{b}-111-raw__dense"]["root_ids"])
        keep=np.array([r["root_id"] in selected for r in tm["rows"]])
        rr=mr+[r for r,k in zip(tm["rows"],keep) if k];H=np.concatenate([mapH,tr[keep]],axis=0)
        y=np.array([plan[r["case_id"]]["label_id"] for r in rr]);Y=np.eye(len(vids))[[V[i] for i in y]]
        wr=wroot(rr);bkey=str(b);scores={}
        for t in range(H.shape[1]):
            h=H[:,t].astype(float);z=ev[:,t].astype(float)
            features={"raw":(h,z)}
            for name,sp in maps.items():
                if name=="sae":u=sae_codes(h,sp,t);v=sae_codes(z,sp,t)
                else:u=(h-sp["mean"][t])@sp["Q"][t];v=(z-sp["mean"][t])@sp["Q"][t]
                features[name]=(u,v)
            for name,(u,v) in features.items():
                pred=ridge(u,Y,v,wr,intercept=True);answer=np.asarray(vids)[pred.argmax(1)]
                scores.setdefault(name,[]).append(float((answer==gold).mean()))
        result["restricted_semantic"][bkey]=scores
        famprior={}
        for r in rr:famprior.setdefault(plan[r["case_id"]]["family"],[]).append(plan[r["case_id"]]["label_id"])
        mode={k:min(Counter(v),key=lambda j:(-v.count(j),j)) for k,v in famprior.items()}
        correct=sum(mode[plan[r["case_id"]]["family"]]==g for r,g in zip(vm["rows"],gold))
        result["label_structure"][bkey]={"train_roots_including_map":len(set(r["root_id"] for r in rr)),"distinct_train_labels":len(set(y)),"eval_labels_seen":int(np.isin(gold,y).sum()),"family_modal_correct":int(correct),"n_eval":len(gold)}
    def signature(p):
        if p["family"]=="arithmetic_add_double":return tuple(p["oracle"]["first_addends"])
        if p["family"]=="boolean_relay":return tuple(p["oracle"]["compatible"][0])
        return None
    mapplan=[plan[r["case_id"]] for r in mr];repeats={}
    for fam in ("arithmetic_add_double","boolean_relay"):
        sv={signature(p) for p in mapplan if p["family"]==fam}
        p=[plan[r["case_id"]] for r in vm["rows"] if r["family"]==fam]
        repeats[fam]={"n":len(p),"repeat_map_signature":sum(signature(x) in sv for x in p)}
    result["repeated_semantics"]=repeats
    result["scientific_winner"]=None
    Path(out).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print("TRN08_DIAGNOSTIC "+json.dumps(result,sort_keys=True),flush=True)
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--evidence",required=True);p.add_argument("--out",required=True);a=p.parse_args();main(a.evidence,a.out)
