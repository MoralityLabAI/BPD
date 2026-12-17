"""Fresh constructed attention fixture, matched random-response basis and analytic readout."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from gym.atlas_native import snapshot_bpd
from gym.atlas import component_write
from .transport_fixture import Fixture,hashtext
from .transport_native import capture,collect_panel,rows_from_panel
from .transport import save_bank,sha,dump
from .response_controls import archive_raw,fit_control,evaluate_control,query_effect

def run(out):
    torch.set_num_threads(1)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    model=Fixture();bank,fd=snapshot_bpd(model.q)
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    ident={"model_id":"constructed-tied-attention-fixture","checkpoint_sha256":h.hexdigest(),
        "tokenizer_sha256":hashtext("fixture vectors, no tokenizer"),"factor_digest":fd,
        "factor_source_sha256":sha(Path(__file__).resolve().parents[3]/"mechinterp/bpd/components.py"),
        "adapter_source_sha256":sha(__file__),"source_module":"q","source_call":0,
        "target_module":"read","target_calls":[1,2,3],"evidence_class":"constructed_attention_fixture"}
    work={}
    # Independent contexts from a new namespace. Calibrate, freeze, then
    # generate evaluation; never select ridge from prior evaluation outcomes.
    for split,start,n,doses in (("train",1000,24,(.04,.12)),("calibration",1024,8,(.06,.18)),("evaluation",1032,16,(.09,.24))):
        rows=[];data=[];panels=[];analytic=[];local_tangent=[];truth=[]
        for root in range(start,start+n):
            rng=np.random.default_rng(510000+root)
            x=torch.tensor(rng.normal(size=(1,5,8))*1.4,dtype=torch.float32)
            forward=lambda:model(x)
            clean=capture(model.q,model.read,forward,position=4,source_call=0,target_calls=[1,2,3])
            c=max(range(bank["V"].shape[1]),key=lambda i:np.linalg.norm(component_write(clean["input"],bank,i)))
            with torch.no_grad():
                keys=model.k(x)[0].numpy();vals=model.v(x)[0].numpy();W=model.o.weight.detach().numpy()
            for dose in doses:
                p,tr=collect_panel(model.q,model.read,forward,position=4,source_call=0,target_calls=[1,2,3],component=c,dose=dose,seed=root,bank=bank,tangent_fraction=.1)
                meta={"root_id":f"response-fixture/{root}","case_id":f"response-fixture/{root}","split":split,
                    "component":c,"dose":dose,"prompt_sha256":hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                    "token_ids_sha256":hashtext(f"response-fixture/{root}/vector-sequence")}
                p.update(meta);p.update(archive_raw(out/"raw",f"{split}-{root}-{len(panels)}.npz",tr));panels.append(p)
                if p["eligible"]:
                    rr,aa=rows_from_panel(p,tr,meta);rows.extend(rr);data.extend(aa)
                    for a in aa:
                        e,t=query_effect(tr["clean"]["before"],keys,vals,a["delta"],W,gain=.8)
                        analytic.append(e);local_tangent.append(t);truth.append(a["response"][0])
        dump(out/f"{split}-attempts.json",panels)
        save_bank(out/split,ident,rows,data,panels)
        A,T,Y=map(np.asarray,(analytic,local_tangent,truth))
        np.savez_compressed(out/split/"analytic.npz",exact=A,tangent=T,target=Y)
        work[split]={"roots":n,"panels":len(panels),"rows":len(rows),"forwards":n+sum(p["native_forwards"] for p in panels),
            "analytic_exact_max_abs":float(np.max(abs(A-Y))),"analytic_exact_relative_squared_error":float(np.sum((A-Y)**2)/np.sum(Y*Y)),
            "analytic_tangent_relative_squared_error":float(np.sum((T-Y)**2)/np.sum(Y*Y))}
        if split=="calibration":fit_control(out/"train/manifest.json",out/"calibration/manifest.json",out/"frozen",rank=4)
    r=evaluate_control(out/"evaluation/manifest.json",out/"frozen",out/"evaluated")
    r["fixture_work"]=work;r["torch"]=torch.__version__;r["scope"]="constructed fixture only"
    dump(out/"summary.json",r);print("RESPONSE_CONTROL_FIXTURE "+json.dumps(r,sort_keys=True),flush=True)
    return r
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);a=p.parse_args();run(a.out)
if __name__=="__main__":main()
