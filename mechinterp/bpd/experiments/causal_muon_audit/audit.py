"""Read-only source-bound CM-04 trajectory audit. No training or confirmation."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOTS=64
SEEDS=list(range(86040400,86040464))
ARMS=("gradient_momentum","muon_momentum","adam_direction","visit_local","transport",
      *(f"rotated_{kind}_{i}" for i in range(4) for kind in ("local","transport")))
SOURCE=Path(__file__).resolve().parent.parent/"causal_muon04"/"pilot.py"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(folder):
    if (folder/"cm04").is_dir():
        folder=folder/"cm04"
    files={k:folder/k for k in ("receipt.json","pilot.json","roots.jsonl")}
    receipt=json.loads(files["receipt.json"].read_text())
    pilot=json.loads(files["pilot.json"].read_text())
    rows=[json.loads(line) for line in files["roots.jsonl"].read_text().splitlines()]
    assert not receipt["smoke"] and receipt["roots"]==ROOTS
    assert receipt["source_sha256"]==sha(SOURCE)
    assert [r["seed"] for r in rows]==SEEDS
    assert [r["unit_id"] for r in rows]==[f"CM04-dev-{s}" for s in SEEDS]
    assert [r["unit_id"] for r in pilot["pilot"]]==[r["unit_id"] for r in rows]
    assert pilot["experiment_id"]=="CM-04" and pilot["heldout_sealed"] is False
    for row,p in zip(rows,pilot["pilot"]):
        assert set(row["arms"])==set(ARMS)
        budget=row["budget"]
        assert math.isfinite(budget) and budget>0
        a=row["arms"]
        assert abs(float(p["paired_effect"])-(a["transport"]["new_probability"]-
                   a["visit_local"]["new_probability"]))<1e-12
        assert np.allclose([float(z) for z in p["sham_effects"]],
            [a[f"rotated_transport_{i}"]["new_probability"]-
             a[f"rotated_local_{i}"]["new_probability"] for i in range(4)],atol=1e-12,rtol=0)
        for name in ARMS:
            arm=a[name]
            for k,v in arm.items():
                if isinstance(v,(int,float)):
                    assert math.isfinite(v),(row["unit_id"],name,k)
            t=arm["trajectory"]
            assert [z["step"] for z in t]==list(range(1,9))
            assert all(z["old_cal_drift"]<=budget+1e-10 and
                       z["total_dose"]<=.36+1e-10 and 0<=z["grid_index"]<17 for z in t)
            assert all(t[i+1]["cal_ce"]<=t[i]["cal_ce"]+1e-9 for i in range(7))
            assert arm["nonzero_steps"]==sum(z["grid_index"]!=0 for z in t)
            assert abs(arm["old_cal_drift"]-t[-1]["old_cal_drift"])<1e-10
            assert abs(arm["total_dose"]-t[-1]["total_dose"])<1e-10
            assert len(arm["final_factor"])==9
            assert abs(np.linalg.norm(arm["final_factor"])-arm["total_dose"])<1e-10
            assert 0<=arm["new_probability"]<=1
            assert abs(arm["prob_gain"]-(arm["new_probability"]-
                         row["baseline_new_probability"]))<1e-12
            assert arm["max_tied_jacobian_parity"]<2e-6
    assert receipt["source_fit_count"]==sum(r["source_fit"] for r in rows)
    for name,metrics in receipt["means"].items():
        for k,v in metrics.items():
            actual=np.mean([r["arms"][name][k] for r in rows])
            assert abs(actual-v)<1e-12,(name,k)
    primary=np.mean([float(p["paired_effect"]) for p in pilot["pilot"]])
    assert abs(primary-receipt["primary_mean"])<1e-12
    return rows,receipt,{k:sha(v) for k,v in files.items()}


def summarize(rows):
    rng=np.random.default_rng(860404777)
    draws=rng.integers(0,len(rows),size=(20000,len(rows)))
    def paired(v):
        v=np.asarray(v)
        return {"mean":float(v.mean()),"descriptive_95_bootstrap":
                np.quantile(v[draws].mean(axis=1),[.025,.975]).tolist(),
                "positive":int((v>0).sum()),"zero":int((v==0).sum()),
                "negative":int((v<0).sum())}
    results={}
    for name in ARMS:
        a=[r["arms"][name] for r in rows]
        results[name]={"mean_probability_gain":float(np.mean([z["prob_gain"] for z in a])),
            "mean_old_eval_drift":float(np.mean([z["old_eval_drift"] for z in a])),
            "old_eval_budget_exceedances":sum(z["old_eval_budget_ratio"]>1 for z in a),
            "old_recovered":sum(z["old_recovered"] for z in a),
            "old_corrupted":sum(z["old_corrupted"] for z in a),
            "mean_nonzero_steps":float(np.mean([z["nonzero_steps"] for z in a])),
            "no_update_roots":sum(z["nonzero_steps"]==0 for z in a),
            "stalled_roots":sum(z["trajectory"][-1]["grid_index"]==0 for z in a),
            "mean_dose":float(np.mean([z["total_dose"] for z in a])),
            "cal_ce_curve":[float(np.mean([z["trajectory"][t]["cal_ce"] for z in a]))
                            for t in range(8)],
            "cal_budget_curve":[float(np.mean([z["trajectory"][t]["old_cal_drift"]/r["budget"]
                               for r,z in zip(rows,a)])) for t in range(8)]}
    contrasts={}
    for name in ("visit_local","muon_momentum","gradient_momentum","adam_direction"):
        a=[r["arms"]["transport"] for r in rows]
        b=[r["arms"][name] for r in rows]
        gain=np.array([x["new_probability"]-y["new_probability"] for x,y in zip(a,b)])
        drift=np.array([y["old_eval_drift"]-x["old_eval_drift"] for x,y in zip(a,b)])
        contrasts[name]={"transport_probability_advantage":paired(gain),
            "transport_old_drift_reduction":paired(drift),
            "joint_nonworse_roots":int(((gain>=0)&(drift>=0)).sum()),
            "strictly_dominant_roots":int(((gain>0)&(drift>0)).sum()),
            "strictly_dominated_roots":int(((gain<0)&(drift<0)).sum())}
    return {"evidence_class":"descriptive_development_audit",
        "independent_unit":"checkpoint and graph partition","n_roots":len(rows),
        "bootstrap_resamples":len(draws),"arms":results,"contrasts":contrasts,
        "limitations":"Marginal descriptive intervals, no adjusted inference or promotion. Shared finite graph universe. Endpoint grid feasibility does not prove path feasibility. Old-evaluation budget exceedances are descriptive out-of-sample diagnostics. No new experiment."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifact",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows,receipt,hashes=read(a.artifact)
    result={**summarize(rows),"artifact_sha256":hashes,
            "source_sha256":receipt["source_sha256"]}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(json.dumps(result["contrasts"],indent=2))


if __name__=="__main__":
    main()
