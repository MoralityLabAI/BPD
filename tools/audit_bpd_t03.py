"""Replay BPD-T03 native development ZIPs without training or inference."""
import argparse, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
import torch

def audit_file(path):
    with zipfile.ZipFile(path) as z:
        s=json.loads(z.read("comparison.json"))
        roots=[]; checks=0; failed=0
        for i in range(4):
            p=f"root-{i}/"
            a=json.loads(z.read(p+"summary.json"))
            b=json.loads(z.read(p+"predictions.json"))
            t=json.loads(z.read(p+"targets.json"))
            assert b["keys"]==t["keys"]
            assert hashlib.sha256(z.read(p+"predictions.json")).hexdigest()==a["prediction_commitment_sha256"]
            assert hashlib.sha256(z.read(p+"teacher.pt")).hexdigest()==a["teacher_sha256"]
            checks+=3
            assert len(b["keys"])==160
            assert len({tuple(k) for k in b["keys"]})==160
            checks+=2
            assert a["dose_audit"]["all_passed"] and a["discovery_dose_audit"]["all_passed"]
            checks+=2
            for arm,pred in b["predictions"].items():
                failed+=sum(x is None for x in pred)
                q=np.asarray([4 if x is None else np.mean((np.asarray(x)-y)**2)
                              for x,y in zip(pred,t["target_effect"])])
                assert np.allclose(q,t["losses"][arm],rtol=0,atol=1e-15)
                assert abs(q.mean()-a["mean_loss"][arm])<1e-15
                checks+=len(q)+1
            with np.load(io.BytesIO(z.read(p+"v2.npz")),allow_pickle=False) as arrays:
                E,A,C=(arrays[k] for k in ("E","A","C"))
            spec=float(max(abs(np.linalg.eigvals(A))))
            norm=float(np.linalg.norm(A,2))
            assert np.isclose(spec,a["fit_summaries"]["v2"]["spectral_radius"])
            assert np.isclose(norm,a["fit_summaries"]["v2"]["operator_norm"])
            checks+=2
            target=np.array(t["target_effect"]); keys=b["keys"]
            ev=torch.load(io.BytesIO(z.read(p+"evaluation.pt")),map_location="cpu",weights_only=True)
            deltas={name:np.concatenate([part.double().numpy().ravel() for part in pair])
                    for name,pair in ev["deltas"].items()}
            guards={}
            for name,A2 in (("nominal_original",A),("spectral_098",A/max(1,spec/.98)),("norm_098",A/max(1,norm/.98))):
                pred=np.stack([np.clip(deltas[key[2]]@E@np.linalg.matrix_power(A2,key[3])@C,-1,1) for key in keys])
                guards[name]=float(np.mean((pred-target)**2))
            roots.append({"root":a["root"],"phase":a["phase"],"spectral_radius":spec,"operator_norm":norm,
                          "max_62_step_gain":float(np.linalg.norm(np.linalg.matrix_power(A,62),2)),
                          "nominal_guard_diagnostic":guards,"v2":a["mean_loss"]["v2"],"zero":a["mean_loss"]["zero"]})
        for arm,v in s["mean_loss"].items():
            mean=np.mean([json.loads(z.read(f"root-{i}/summary.json"))["mean_loss"][arm] for i in (2,3)])
            assert abs(v-mean)<1e-15
            checks+=1
    return {"sha256":hashlib.sha256(Path(path).read_bytes()).hexdigest(),"checks":checks,
            "failed_rows":failed,"summary":s,"roots":roots,
            "posthoc_mean":{k:float(np.mean([x["nominal_guard_diagnostic"][k] for x in roots[2:]]))
                            for k in roots[0]["nominal_guard_diagnostic"]},
            "scope":"Retrospective exposed targets; nominal rather than delivered FP32 action; no registered ranking."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archives",nargs="+");p.add_argument("--output",required=True)
    a=p.parse_args(); results={}
    for path in a.archives:
        r=audit_file(path);task=r["summary"]["task"]
        if task in results: raise ValueError("duplicate task")
        results[task]=r
    Path(a.output).write_text(json.dumps(results,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("checks",sum(r["checks"] for r in results.values()),"failed rows",sum(r["failed_rows"] for r in results.values()))
if __name__=="__main__":
    main()
