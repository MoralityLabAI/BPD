"""CPU regression fixture: actual weight-tied attention, not pretrained evidence."""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from mechinterp.bpd.components import TiedComponentLinear
from gym.atlas_native import snapshot_bpd
from .transport_native import collect_panel, rows_from_panel, capture
from .transport import save_bank,fit,evaluate,sha,dump

class Fixture(nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(20261205)
        self.q=TiedComponentLinear(nn.Linear(8,8,bias=False),8).eval()
        self.k=nn.Linear(8,8,bias=False)
        self.v=nn.Linear(8,8,bias=False)
        self.o=nn.Linear(8,8,bias=False)
        self.read=nn.Identity()
        self.head=nn.Linear(8,13,bias=False)
        self.eval()
    def forward(self,x):
        self.q.reset_pass_state()
        for _ in range(3):
            h=self.read(x)
            q=self.q(h);k=self.k(h);v=self.v(h)
            scores=(q@k.transpose(-1,-2))/math.sqrt(q.shape[-1])
            # Causal mask and nonlinear attention routing.
            scores=scores.masked_fill(torch.ones(scores.shape[-2:],dtype=torch.bool).triu(1),float("-inf"))
            x=h+.8*self.o(scores.softmax(-1)@v)
        return self.head(self.read(x))[0,-1]

def hashtext(s):return hashlib.sha256(s.encode()).hexdigest()
def make(out):
    torch.set_num_threads(1)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    model=Fixture();bank,fd=snapshot_bpd(model.q)
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    identity={"model_id":"constructed-tied-attention-fixture","checkpoint_sha256":h.hexdigest(),
        "tokenizer_sha256":hashtext("fixture vectors, no tokenizer"),"factor_digest":fd,
        "factor_source_sha256":sha(Path(__file__).resolve().parents[3]/"mechinterp/bpd/components.py"),
        "adapter_source_sha256":sha(__file__),"source_module":"q","source_call":0,
        "target_module":"read","target_calls":[1,2,3],"evidence_class":"constructed_attention_fixture"}
    records={}
    # One fixed source model; roots are independently drawn continuous contexts.
    # Different nominal doses between fit and eval, support failures retained.
    for split,start,n,doses in (("train",0,24,(.02,.04)),("evaluation",24,16,(.03,.06))):
        rows=[];data=[];panels=[]
        for root in range(start,start+n):
            rng=np.random.default_rng(400000+root)
            x=torch.tensor(rng.normal(size=(1,5,8))*1.4,dtype=torch.float32)
            forward=lambda:model(x)
            # Declare one supported component per context using only the clean
            # source input. This is an exposed structural fixture, not a
            # claim that magnitude is a good scientific selector.
            clean=capture(model.q,model.read,forward,position=4,source_call=0,target_calls=[1,2,3])
            from gym.atlas import component_write
            c=max(range(bank["V"].shape[1]),key=lambda i:np.linalg.norm(component_write(clean["input"],bank,i)))
            for dose in doses:
                report,traces=collect_panel(model.q,model.read,forward,position=4,source_call=0,target_calls=[1,2,3],component=c,dose=dose,seed=root,bank=bank,tangent_fraction=.1)
                meta={"root_id":f"fixture/{root}","case_id":f"fixture/{root}","split":split,
                    "component":c,"dose":dose,"prompt_sha256":hashlib.sha256(x.numpy().tobytes()).hexdigest(),
                    "token_ids_sha256":hashtext(f"fixture/{root}/vector-sequence")}
                report.update(meta);panels.append(report)
                if report["eligible"]:
                    r,a=rows_from_panel(report,traces,meta);rows.extend(r);data.extend(a)
        dump(out/f"{split}-attempts.json",panels)
        save_bank(out/split,identity,rows,data,panels)
        records[split]={"roots":n,"panels":len(panels),"rows":len(rows),"forwards":n+sum(p["native_forwards"] for p in panels),
                        "max_sham_target":max(p["arms"]["sham"]["sham_target_max_abs"] for p in panels),
                        "max_vector_error":max(v["vector_error_l2"] for p in panels for v in p["arms"].values())}
        if split=="train":fit(out/split/"manifest.json",out/"frozen",rank=4,ridge=.01)
    result=evaluate(out/"evaluation/manifest.json",out/"frozen",out/"evaluated")
    result["fixture_work"]=records;result["torch"]=torch.__version__
    dump(out/"summary.json",result)
    print("TRANSPORT_FIXTURE "+json.dumps(result,sort_keys=True),flush=True)
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",required=True);a=p.parse_args();make(a.out)
if __name__=="__main__":main()
