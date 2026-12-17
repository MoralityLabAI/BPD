"""MRD-01 v3: paired digit relabeling and two-sided causal diagnostic.

Frozen native Sudoku TRM. Development only; no confirmation generation,
reward optimization, external-action experiments, or deployment claim.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import traceback
from pathlib import Path

import torch

from Manifold.gym.mrd01_v2 import native_ci as v2

VISITS = v2.VISITS
SCALE = 10.0
MIN_RAW = 0.5
TARGET_RAW = 1.0
READOUT_GATE = 0.70
RIDGE_FRACTION = 0.10
KEY = "legal_logit_margin"
DIRECTIONS = ("support", "sham", "unrelated")


def swapped(root):
    other = dict(root)
    renaming = str.maketrans("12", "21")
    other["question"] = root["question"].translate(renaming)
    other["answer"] = root["answer"].translate(renaming)
    other["label"] = 3 - root["label"]
    other["id"] = root["id"] + "-swap"
    i = root["cell"]
    legal = other["question"][:i] + str(other["label"]) + other["question"][i+1:]
    rival = other["question"][:i] + str(3-other["label"]) + other["question"][i+1:]
    assert other["answer"][i] == str(other["label"])
    assert v2.verify_sudoku(other["question"], other["answer"])
    assert v2.count_solutions(other["question"]) == 1
    assert v2.count_solutions(legal) == 1 and v2.count_solutions(rival) == 0
    assert other["question"] != root["question"]
    return other


def pair(root):
    return sorted([root, swapped(root)], key=lambda x: x["label"])


def manifest(nfit, ndev):
    # Deterministically reconstruct v2's mask exclusions without using outcomes.
    # Distinct invariants certify separation under the stated Sudoku symmetries.
    seen = set()
    prior = [v2.root(s, i, seen) for s, n in (("fit",192),("dev",96)) for i in range(n)]
    assert len(seen) == 288
    groups = {s: [pair(v2.root("v3-"+s, i, seen)) for i in range(n)]
              for s,n in (("fit",nfit),("dev",ndev))}
    assert len(seen) == 288+nfit+ndev
    return groups, [r["orbit_invariant_sha256"] for r in prior]


def fit_directions(rows):
    fitted = {}
    for visit in VISITS:
        k = str(visit)
        A = torch.tensor([p[0]["captures"][k] for p in rows], dtype=torch.float64)
        B = torch.tensor([p[1]["captures"][k] for p in rows], dtype=torch.float64)
        D = (A-B)/2
        mid = (A+B)/2
        gram = D@D.T
        lam = RIDGE_FRACTION * float(gram.diag().mean())
        if not math.isfinite(lam) or lam <= 0:
            raise RuntimeError("degenerate pair kernel")
        w = v2.unit((D.T @ torch.linalg.solve(gram+lam*torch.eye(len(D),dtype=D.dtype),
                                              torch.ones(len(D),dtype=D.dtype))).float())
        threshold = float(mid.mean(0).float()@w)
        gen = torch.Generator().manual_seed(9030+visit)
        x = torch.randn(w.shape,generator=gen)
        sham = v2.unit(x-(x@w)*w)
        u = (mid[0]-mid[1]).float()
        unrelated = v2.unit(u-(u@w)*w-(u@sham)*sham)
        assert max(abs(float(w@sham)),abs(float(w@unrelated)),abs(float(sham@unrelated))) < 1e-5
        fitted[k] = (w, threshold, sham, unrelated)
    return fitted


def effects(arms, baseline):
    ans = {}
    for d in DIRECTIONS:
        plus, minus = arms[d+"_plus"][KEY], arms[d+"_minus"][KEY]
        ans[d] = {"odd":(plus-minus)/2, "even":(plus+minus)/2-baseline}
    return ans


def run_variant(model, root, fitted):
    base = v2.bounded(model,root,"capture")
    sign = 1 if root["label"] == 1 else -1
    result = {}
    for visit in VISITS:
        k = str(visit)
        w,t,s,u = fitted[k]
        z = torch.tensor(base["captures"][k])
        score = float(z@w)-t
        zero = v2.bounded(model,root,"zero",visit)
        assert zero["logits_sha256"] == base["logits_sha256"]
        arms = {"zero":zero}
        for name,direction in (("support",w),("sham",s),("unrelated",u)):
            for pol,mult in (("plus",1),("minus",-1)):
                arms[name+"_"+pol] = v2.bounded(model,root,name,visit,sign*mult*direction)
            a = arms[name+"_plus"]["delivery"]["requested_l2"]
            b = arms[name+"_minus"]["delivery"]["requested_l2"]
            assert math.isclose(a,b,rel_tol=1e-6,abs_tol=1e-7)
        result[k] = {"score":score,"correct":(score>0)==(sign==1),
                     "native_head_correct":base["early_head_margin"][k]>0,
                     "arms":arms,"effects":effects(arms,base[KEY])}
    return {"id":root["id"],"label":root["label"],"baseline":base,"visits":result}


def summarize(rows):
    report = {}
    root_stats = []
    for variants in rows:
        root_id = variants[0]["id"].removesuffix("-swap")
        out = {"root_id":root_id}
        for visit in VISITS:
            k = str(visit)
            a,b = [x["visits"][k] for x in variants]
            assert variants[0]["label"] == 1 and variants[1]["label"] == 2
            e = {d:{part:(a["effects"][d][part]+b["effects"][d][part])/2
                    for part in ("odd","even")} for d in DIRECTIONS}
            out[k] = {"pair_order_correct":a["score"]>b["score"],
                      "readout_correct_count":int(a["correct"])+int(b["correct"]),
                      "native_head_correct_count":int(a["native_head_correct"])+int(b["native_head_correct"]),
                      "effects":e,"odd_support_minus_sham":e["support"]["odd"]-e["sham"]["odd"]}
        root_stats.append(out)
    for visit in VISITS:
        k = str(visit); data=[r[k] for r in root_stats]
        report[k] = {"pair_order_accuracy":sum(d["pair_order_correct"] for d in data)/len(data),
                     "variant_readout_accuracy":sum(d["readout_correct_count"] for d in data)/(2*len(data)),
                     "native_head_accuracy":sum(d["native_head_correct_count"] for d in data)/(2*len(data)),
                     "odd_support_minus_sham":v2.bootstrap_mean([d["odd_support_minus_sham"] for d in data],500+visit),
                     "components":{d:{p:v2.bootstrap_mean([x["effects"][d][p] for x in data],510+visit)
                                      for p in ("odd","even")} for d in DIRECTIONS}}
    pilot=[]; raw=[]
    for row in root_stats:
        a,b=row["1"],row["2"]
        eff=a["odd_support_minus_sham"]-b["odd_support_minus_sham"]
        raw.append(eff)
        # Odd sham controls on the same scale as the primary contrast.
        shams=[r["effects"][d]["odd"] for r in (a,b) for d in ("sham","unrelated")]
        shams += [a["effects"][d]["odd"]-b["effects"][d]["odd"] for d in ("sham","unrelated")]
        shams += [(a["effects"]["sham"]["odd"]-a["effects"]["unrelated"]["odd"])-
                  (b["effects"]["sham"]["odd"]-b["effects"]["unrelated"]["odd"])]
        pilot.append({"unit_id":row["root_id"],"paired_effect":str(math.tanh(eff/SCALE)),
                      "sham_effects":[str(math.tanh(s/SCALE)) for s in shams]})
    summary={"scope":"development diagnostic on paired Sudoku digit renamings; frozen TRM",
             "roots":len(rows),"variants":2*len(rows),"visits":report,
             "baseline_cell_accuracy":sum(x["baseline"]["cell_correct"] for row in rows for x in row)/(2*len(rows)),
             "primary_odd_early_minus_late_logits":v2.bootstrap_mean(raw,531),
             "readout_gate":READOUT_GATE,
             "readout_gate_pass":all(v["pair_order_accuracy"]>=READOUT_GATE for v in report.values()),
             "minimum_raw_logits":MIN_RAW,"target_raw_logits":TARGET_RAW,
             "dose":v2.DOSE,"effect_scale_logits":SCALE,
             "interpretation":"Odd components cancel even-order perturbation effects, not odd nuisance effects. Pair variants are one root. Development only."}
    preflight={"schema_version":1,"experiment_id":"MRD01-native-dev-v3",
               "independent_unit":"base Sudoku root (paired 1/2 renamings)",
               "alpha":"0.05","scientific_min_effect":str(math.tanh(MIN_RAW/SCALE)),
               "target_effect":str(math.tanh(TARGET_RAW/SCALE)),"measurement_resolution":"0.000001",
               "sham_quantile":"0.95","sham_confidence":"0.95","planned_comparisons":1,
               "confirm_units_planned":192,"pilot":pilot,"pilot_from_development_only":True,
               "heldout_sealed":True,"units_independent":False}
    return summary,preflight,root_stats


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--fit",type=int,default=96)
    parser.add_argument("--dev",type=int,default=96)
    a=parser.parse_args()
    if a.fit<2 or a.dev<2: parser.error("minimum 2 base roots per split")
    a.out.mkdir(parents=True,exist_ok=True)
    status={"protocol":"MRD01-native-dev-v3","stage":"started","confirmation_generated":False,
            "confirmation_scored":False}
    v2.save(a.out/"status.json",status)
    try:
        status["hard_memory_cap_bytes"]=v2.hard_cap()
        torch.set_num_threads(1); torch.set_num_interop_threads(1)
        model,digest=v2.trm.load_trm_checkpoint("gaoxin492","cpu",dtype=torch.float32)
        status["checkpoint_sha256"]=digest
        status["code_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        status["v2_helper_sha256"]=hashlib.sha256(Path(v2.__file__).read_bytes()).hexdigest()
        status["torch_version"]=torch.__version__
        roots,prior=manifest(a.fit,a.dev)
        v2.save(a.out/"root_manifest.json",{"pairs":roots,"excluded_v2_orbit_hashes":prior})
        r=roots["fit"][0][0]
        native=v2.bounded(model,r,"native")
        clean=v2.bounded(model,r,"capture")
        assert native["logits_sha256"]==clean["logits_sha256"]
        for v in VISITS:
            assert v2.bounded(model,r,"zero",v)["logits_sha256"]==native["logits_sha256"]
        v2.save(a.out/"parity.json",{"native":native,"capture":clean,"passed":True})
        status["stage"]="fit"; v2.save(a.out/"status.json",status)
        fitrows=[]
        for p in roots["fit"]:
            fitrows.append([v2.bounded(model,r,"capture") for r in p])
            v2.save(a.out/"fit_receipts.json",fitrows)
        fitted=fit_directions(fitrows)
        v2.save(a.out/"directions.json",{k:{"w":w.tolist(),"threshold":t,"sham":s.tolist(),
                                          "unrelated":u.tolist()} for k,(w,t,s,u) in fitted.items()})
        status["stage"]="development"; v2.save(a.out/"status.json",status)
        rows=[]
        for p in roots["dev"]:
            rows.append([run_variant(model,r,fitted) for r in p])
            v2.save(a.out/"development_receipts.json",rows)
        summary,preflight,root_stats=summarize(rows)
        v2.save(a.out/"summary.json",summary)
        v2.save(a.out/"evalmath_input.json",preflight)
        v2.save(a.out/"root_effects.json",root_stats)
        status["stage"]="development_complete"
        v2.save(a.out/"status.json",status)
    except BaseException:
        status["stage"]="blocked"; status["error"]=traceback.format_exc()
        v2.save(a.out/"status.json",status)
        raise

if __name__=="__main__":
    main()
