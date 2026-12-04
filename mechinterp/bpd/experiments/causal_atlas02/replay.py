"""Frozen-checkpoint calibration-to-replay test of recurrent spectral modes."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.nn import functional as F

from mechinterp.bpd.components import BPDModel
from mechinterp.bpd.adapters.looped_chase import LoopedChaseBPDAdapter
from mechinterp.loopscope01.scripts.loopscope_toy import LoopedChase
from mechinterp.bpd.experiments.causal_atlas01.native import collect, looped_chase_readouts
from mechinterp.bpd.experiments.causal_atlas01.atlas import physical_gram, write_receipt, sha256

ROOTS, STEPS, T, C = 8, 400, 3, 4
DOSE, SOURCE_DOSE, SHAMS = .04, .01, 5
torch.set_num_threads(1)


def tensor_hash(x):
    a=x.detach().contiguous().cpu().numpy()
    h=hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(str(a.dtype).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def state_hash(model):
    h=hashlib.sha256()
    for name,t in sorted(model.state_dict().items()):
        h.update(name.encode())
        h.update(tensor_hash(t).encode())
    return h.hexdigest()


def physical_basis(gram):
    val,vec=np.linalg.eigh(gram)
    keep=val>1e-8*val[-1]
    return vec[:,keep]/np.sqrt(val[keep])


def choose_mode(full,local,gram):
    """Minimum regularized full/local Rayleigh quotient in physical span.

    Exclude directions with local energy below 10% of the mean physical
    local eigenvalue. Selection uses only calibration data.
    """
    w=physical_basis(gram)
    a,b=w.T@full@w,w.T@local@w
    scale=float(np.trace(b)/len(b))
    e,v=np.linalg.eigh(b+max(1e-12,.01*scale)*np.eye(len(b)))
    z=v/np.sqrt(e)
    vals,vec=np.linalg.eigh(z.T@a@z)
    candidates=w@z@vec
    candidates/=np.sqrt(np.einsum("ik,ij,jk->k",candidates,gram,candidates))
    energies=np.einsum("ik,ij,jk->k",candidates,local,candidates)
    valid=np.flatnonzero(energies>=max(1e-12,.1*scale))
    k=int(valid[0]) if len(valid) else int(np.argmax(energies))
    d=candidates[:,k]
    # Deterministic sign convention; finite replay uses both signs.
    if d[np.argmax(abs(d))]<0:
        d=-d
    return d,{"source_energy_gate":bool(len(valid)),"eigenvalues":vals.tolist(),
              "local_energy":float(d@local@d),"full_energy":float(d@full@d),
              "mean_physical_local_energy":scale}


@torch.no_grad()
def replay(bpd,module,ids,coeff,gram,norms,adapter,tokens,hops,depth,dose):
    w=bpd.wrappers[module]
    physical=float(np.sqrt(coeff@gram@coeff))
    if abs(physical-1)>1e-7:
        raise ValueError("direction must have unit physical norm")
    v=w.V[:,ids].detach().double()
    u=w.U[ids,:].detach().double()
    matrix=(u.T@torch.diag(torch.tensor(coeff/norms,dtype=torch.float64))@v.T)
    if abs(float(matrix.norm())-1)>1e-7:
        raise RuntimeError("physical Gram does not match dense fixture norm")
    def run(scale,visits):
        writes=[]
        def patch(mod,args,out):
            visit=mod.calls-1
            if visit in visits:
                delta=F.linear(args[0].double(),matrix)*scale
                changed=(out.double()+delta).to(out.dtype)
            else:
                changed=out
            writes.append(float((changed.float()-out.float()).norm()))
            return changed
        handle=w.register_forward_hook(patch)
        try:
            with bpd.target_capture():
                ro,_,_,_=adapter.rollout(tokens,depth)
                logits=torch.stack([ro[r][:,0,:] for r in range(depth)])
                if w.calls!=depth or len(writes)!=depth:
                    raise RuntimeError("unexpected module invocation count")
        finally:
            handle.remove()
        return logits.double().cpu(),writes
    base,_=run(0.,set())
    zero,_=run(0.,set(range(depth)))
    if not torch.equal(base,zero):
        raise RuntimeError("zero patch parity")
    centered=lambda z:z-z.mean(-1,keepdim=True)
    rows=[]
    for visit in list(range(depth))+[None]:
        active=set(range(depth)) if visit is None else {visit}
        plus,pw=run(dose,active)
        minus,mw=run(-dose,active)
        ep,em=centered(plus-base),centered(minus-base)
        energy=float((ep[-1].square().mean()+em[-1].square().mean())/2)
        derivative=(ep[-1]-em[-1])/(2*dose)
        even=(ep[-1]+em[-1])/2
        old=base.argmax(-1)==hops.T
        new=plus.argmax(-1)==hops.T
        other=minus.argmax(-1)==hops.T
        rows.append({"visit":visit,"energy":energy,
            "derivative_energy":float(derivative.square().mean()),
            "even_energy":float(even.square().mean()),
            "plus_write_l2":pw,"minus_write_l2":mw,
            "plus_recovered":(~old&new).sum(1).tolist(),
            "plus_corrupted":(old&~new).sum(1).tolist(),
            "minus_recovered":(~old&other).sum(1).tolist(),
            "minus_corrupted":(old&~other).sum(1).tolist(),
            "plus_final_delta":ep[-1].tolist(),"minus_final_delta":em[-1].tolist()})
    local=sum(r["energy"] for r in rows[:-1])
    total=rows[-1]["energy"]
    # Bounded descriptive finite cancellation score. Guard zero signal.
    score=local/(local+total) if local>1e-12 else 0.
    return {"coefficients":coeff.tolist(),"actual_parameter_norm":float(matrix.norm())*dose,
            "local_energy":local,"tied_energy":total,"score":score,
            "full_over_local":total/local if local>1e-12 else None,"arms":rows}


def audit_frozen(model,module,tokens_cal,tokens_eval,hops_eval,*,root_id,seed,factors=None,depth=T):
    """Existing native BPD rollout, with caller-supplied independent inputs."""
    model.eval()
    checkpoint=state_hash(model)
    adapter=LoopedChaseBPDAdapter(model)
    with torch.no_grad():
        source=model.readout(model(tokens_eval,depth))
        clean_accuracy=(source.argmax(-1)==hops_eval.T).double().mean(1).tolist()
    n= C if factors is None else int(factors["V"].shape[1])
    bpd=BPDModel(model,{module:n},max_passes=depth)
    w=bpd.wrappers[module]
    if factors is not None:
        with torch.no_grad():
            w.V.copy_(factors["V"])
            w.U.copy_(factors["U"])
    ids=list(range(n))
    if n>32:
        raise ValueError("limit factor set to 32 components")
    factor_hash=hashlib.sha256((tensor_hash(w.V)+tensor_hash(w.U)).encode()).hexdigest()
    identity={"root_id":root_id,"checkpoint_sha256":checkpoint,
              "factor_sha256":factor_hash,"example_id":tensor_hash(tokens_cal),
              "module_name":module,"visit_ids":[f"depth-{r}" for r in range(depth)],
              "step_kind":"depth","readout_definition":"centered cursor logits at each visit",
              "capture_source":"LoopedChaseBPDAdapter; canonical state tensor hashes"}
    atlas=collect(bpd,module,ids,depth,looped_chase_readouts(adapter,tokens_cal,depth),
                  identity=identity,dose=SOURCE_DOSE)
    a=atlas["atlases"][f"logits_visit_{depth-1}"]
    gram=np.asarray(a["physical_gram"])
    norms=np.asarray(atlas["physical_component_norms"])
    chosen,selection=choose_mode(np.asarray(a["full_matrix"]),np.asarray(a["local_matrix"]),gram)
    rng=np.random.default_rng(seed)
    basis=physical_basis(gram)
    directions={"spectral":chosen}
    for i in range(SHAMS):
        d=basis@rng.normal(size=basis.shape[1])
        directions[f"sham_{i}"]=d/np.sqrt(d@gram@d)
    arms={k:replay(bpd,module,ids,d,gram,norms,adapter,tokens_eval,hops_eval,depth,DOSE)
          for k,d in directions.items()}
    return {"root_id":root_id,"source_fit":bool(clean_accuracy[0]>=.75 and
               clean_accuracy[1]>=.60 and clean_accuracy[2]>=.50),
            "clean_accuracy":clean_accuracy,"factor_type":"SVD initialized" if factors is None else "supplied frozen",
            "eval_tokens_sha256":tensor_hash(tokens_eval),"selection":selection,
            "atlas":atlas,"eval":arms}


def graph_batch(graphs,rng,n):
    p=graphs
    order=np.stack([rng.permutation(n) for _ in p])
    dst=np.take_along_axis(p,order,axis=1)
    start=rng.integers(0,n,len(p))
    tokens=np.concatenate([np.stack([order,dst],axis=2).reshape(len(p),2*n),
                           start[:,None]],axis=1)
    y=[]
    cur=start
    for _ in range(T):
        cur=p[np.arange(len(p)),cur]
        y.append(cur.copy())
    return torch.tensor(tokens,dtype=torch.long),torch.tensor(np.stack(y,axis=1),dtype=torch.long)


def demo_root(seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    n=6
    graphs=np.array(list(itertools.permutations(range(n))))
    graphs=graphs[rng.permutation(len(graphs))]
    train,cal,ev=graphs[:480],graphs[480:600],graphs[600:]
    m=LoopedChase(n_nodes=n,d=32,layers=1,heads=4)
    opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for _ in range(STEPS):
        x,y=graph_batch(train[rng.choice(len(train),32,replace=False)],rng,n)
        z=m.readout(m(x,T))
        loss=F.cross_entropy(z.reshape(-1,n),y.T.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
    c,_=graph_batch(cal[rng.choice(len(cal),32,replace=False)],rng,n)
    e,h=graph_batch(ev[rng.choice(len(ev),32,replace=False)],rng,n)
    return audit_frozen(m,"core.0.proj",c,e,h,root_id=f"CA02-dev-{seed}",seed=seed)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    torch.use_deterministic_algorithms(True)
    seeds=[86040690] if a.smoke else list(range(86040600,86040600+ROOTS))
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in seeds:
        r=demo_root(seed)
        rows.append(r)
        write_receipt(a.out/f"root-{seed}.json",r)
        print("root",seed,"fit",r["clean_accuracy"],"score",r["eval"]["spectral"]["score"],flush=True)
    pilot=[]
    for r in rows:
        a0=r["eval"]
        scores=[a0[f"sham_{i}"]["score"] for i in range(SHAMS)]
        pilot.append({"unit_id":r["root_id"],"paired_effect":str(a0["spectral"]["score"]-scores[0]),
                      "sham_effects":[str(scores[1]-scores[2]),str(scores[3]-scores[4])]})
    summary={"roots":len(rows),"source_fit_count":sum(r["source_fit"] for r in rows),
       "source_energy_gate_count":sum(r["selection"]["source_energy_gate"] for r in rows),
       "atlas_numerically_resolved":sum(r["atlas"]["atlases"]["logits_visit_2"]["status"]=="numerical_diagnostic_pass" for r in rows),
       "mean_clean_accuracy":np.mean([r["clean_accuracy"] for r in rows],axis=0).tolist(),
       "primary_mean":float(np.mean([float(p["paired_effect"]) for p in pilot])),
       "arms":{k:{f:float(np.mean([r["eval"][k][f] for r in rows]))
                  for f in ("score","local_energy","tied_energy")} for k in rows[0]["eval"]},
       "source_sha256":sha256(__file__),"torch_version":torch.__version__,"smoke":a.smoke}
    spec={"schema_version":1,"experiment_id":"CA-02",
       "independent_unit":"independently trained LoopedChase checkpoint and graph partition",
       "alpha":"0.05","scientific_min_effect":"0.05","target_effect":"0.10",
       "measurement_resolution":"0.000001","sham_quantile":"0.95","sham_confidence":"0.95",
       "planned_comparisons":1,"confirm_units_planned":128,"pilot_from_development_only":True,
       "heldout_sealed":False,"units_independent":True,"pilot":pilot}
    write_receipt(a.out/"summary.json",summary)
    write_receipt(a.out/"pilot.json",spec)
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
