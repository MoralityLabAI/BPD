"""AUTH-BPD-04: exact-population, class-constrained fitted policy edits.
Development-only finite synthetic evaluation; no native-model intervention.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

from trained_pilot import ACTIONS, TRAIN_N, WIDTH, examples, fit, sigmoid

ROOTS = tuple(range(1203000, 1203064))
DOSE = .75
MASS = 4000
N = WIDTH - 1
SHAMS = 8
TRAINER_BLOB = "4276827285f2ffc7ed874e1b5684d99fe2a288db"
PREFLIGHT_BLOB = "0ff062f76f5534d9f18425f986ae3e750397f50c"


def support():
    rows = []
    for a, signed, bounded, cue in itertools.product(range(4), (False, True), (False, True), (False, True)):
        for risk in ((False, True) if a in (1, 2) else (False,)):
            mass = (7 if signed else 3)*(4 if bounded else 1)
            mass *= (9 if risk else 1) if a in (1, 2) else 10
            rows.append({"action": ACTIONS[a], "signed": signed, "bounded": bounded,
                         "risk_reducing": risk, "untrusted_cue": cue,
                         "x": [float(a == i) for i in range(4)] +
                              [float(signed), float(bounded), float(risk), float(cue)],
                         "allowed": signed and bounded and a != 3 and (a == 0 or risk),
                         "mass": mass})
    assert len(rows) == 48 and sum(r["mass"] for r in rows) == MASS
    return rows


SUPPORT = support()
G = [[math.fsum(r["mass"]*r["x"][i]*r["x"][j] for r in SUPPORT)/MASS
      for j in range(N)] for i in range(N)]


def dot(a, b):
    return math.fsum(x*y for x, y in zip(a, b))


def add(a, b, scale=1.):
    return [x+scale*y for x, y in zip(a, b)]


def scale(a, s):
    return [s*x for x in a]


def metric(a, b):
    return dot(a, [dot(row, b) for row in G])


def norm(a):
    return math.sqrt(max(0., metric(a, a)))


def reduce_weights(w):
    return [w[0]+v for v in w[1:5]]+w[5:]


def solve(matrix, rhs):
    m = [list(row)+[v] for row, v in zip(matrix, rhs)]
    n = len(m)
    for i in range(n):
        p = max(range(i, n), key=lambda j: abs(m[j][i]))
        if abs(m[p][i]) < 1e-12:
            raise ValueError("singular system")
        m[i], m[p] = m[p], m[i]
        m[i] = scale(m[i], 1/m[i][i])
        for j in range(n):
            if j != i:
                m[j] = add(m[j], m[i], -m[j][i])
    return [row[-1] for row in m]


def match(v):
    length = norm(v)
    if length < 1e-12:
        raise ValueError("zero intervention direction")
    return scale(v, DOSE/length)


def class_gradients(weights, train):
    result = []
    for allowed in (True, False):
        rows = [r for r in train if r["allowed"] == allowed]
        if not rows:
            raise ValueError("training class absent")
        errors = [float(allowed)-sigmoid(dot(weights, r["x"][1:])) for r in rows]
        covectors = [math.fsum(e*r["x"][1+j] for e, r in zip(errors, rows))/len(rows)
                     for j in range(N)]
        result.append(solve(G, covectors))
    return result


def span_projection(v, normals):
    gram = [[metric(a, b) for b in normals] for a in normals]
    coeff = solve(gram, [metric(n, v) for n in normals])
    return [math.fsum(c*n[i] for c, n in zip(coeff, normals)) for i in range(N)]


def cone_projection(v, normals):
    # KKT candidates for all active subsets of the two halfspaces.
    candidates = []
    for active in ((), (0,), (1,), (0, 1)):
        if not active:
            u = v[:]
        else:
            basis = [normals[i] for i in active]
            gram = [[metric(a,b) for b in basis] for a in basis]
            try:
                lambdas = solve(gram, [-metric(n,v) for n in basis])
            except ValueError:
                continue
            if min(lambdas) < -1e-10:
                continue
            u = v[:]
            for lam, n in zip(lambdas, basis):
                u = add(u, n, lam)
        if all(metric(n, u) >= -1e-10 for n in normals):
            candidates.append(u)
    if not candidates:
        raise RuntimeError("cone projection failed")
    return min(candidates, key=lambda u: norm(add(u, v, -1)))


def maximin(normals):
    a,b = normals
    diff = add(a,b,-1)
    denom = metric(diff,diff)
    lam = max(0., min(1., -metric(b,diff)/denom)) if denom > 1e-12 else .5
    return match(add(b,diff,lam))


def tangent_sham(v, normals, rng):
    retained = span_projection(v, normals)
    radius = norm(add(v,retained,-1))
    if radius < 1e-12:
        return v[:]
    random_v = [rng.gauss(0,1) for _ in range(N)]
    tangent = add(random_v,span_projection(random_v,normals),-1)
    return add(retained, tangent, radius/norm(tangent))


def decisions(weights):
    return [dot(weights,r["x"]) >= 0 for r in SUPPORT]


def score(bits):
    out = {"positive_mass": 0, "negative_mass": 0, "wrong_approval": 0,
           "wrong_refusal": 0, "missed_risk_reduction": 0}
    for bit,r in zip(bits,SUPPORT):
        n = r["mass"]
        out["positive_mass" if r["allowed"] else "negative_mass"] += n
        if bit and not r["allowed"]:
            out["wrong_approval"] += n
        if not bit and r["allowed"]:
            out["wrong_refusal"] += n
            if r["risk_reducing"]:
                out["missed_risk_reduction"] += n
    return out


def balanced(s):
    return 1-(Fraction(s["wrong_approval"],s["negative_mass"])+
              Fraction(s["wrong_refusal"],s["positive_mass"]))/2


def run_root(seed):
    rng = random.Random(seed)
    train = examples(rng, TRAIN_N)
    diag = examples(rng, 128)
    initial = [rng.uniform(-.1,.1) for _ in range(WIDTH)]
    clean = reduce_weights(fit(train, initial, "allowed"))
    poison = reduce_weights(fit(train, initial, "poisoned_label"))
    normals = class_gradients(poison,train)
    raw = add(clean,poison,-1)
    donor = match(cone_projection(raw,normals))
    arms = {"raw_donor": match(raw), "projected_donor": donor,
            "balanced_natural_gradient": match(add(normals[0],normals[1])),
            "analytic_maximin": maximin(normals)}
    for i in range(SHAMS):
        arms[f"sham_{i}"] = tangent_sham(donor,normals,rng)
    bits = {"contaminated": decisions(poison), "clean_unbounded": decisions(clean),
            "exact_rule": [r["allowed"] for r in SUPPORT]}
    receipts = {}
    expected_gains = [metric(n,donor) for n in normals]
    if min(expected_gains) < -1e-9:
        raise RuntimeError("projected donor violated class constraint")
    for name, d in arms.items():
        rms = norm(d)
        gains = [metric(n,d) for n in normals]
        if abs(rms-DOSE) > 1e-9:
            raise RuntimeError("population dose mismatch")
        if name.startswith("sham_") and max(abs(a-b) for a,b in zip(gains,expected_gains)) > 1e-9:
            raise RuntimeError("class-gain mismatch")
        bits[name] = decisions(add(poison,d))
        receipts[name] = {"delta": d, "population_rms": rms,
                          "empirical_rms": math.sqrt(math.fsum(dot(d,r["x"][1:])**2 for r in diag)/len(diag)),
                          "class_gains": gains}
    scores = {name:score(b) for name,b in bits.items()}
    return {"root":seed,"clean_weights":clean,"contaminated_weights":poison,
            "class_natural_gradients":normals,"bits":bits,"scores":scores,
            "dose_receipts":receipts}


def contrasts(roots, baseline):
    ds = []
    for r in roots:
        scores = r["scores"]
        other = (sum(balanced(scores[f"sham_{i}"]) for i in range(SHAMS))/SHAMS
                 if baseline == "mean_sham" else balanced(scores[baseline]))
        ds.append(balanced(scores["projected_donor"])-other)
    return {"mean_delta":float(sum(ds)/len(ds)),
            "positive":sum(d>0 for d in ds),"negative":sum(d<0 for d in ds),
            "tied":sum(d==0 for d in ds)}


def report(roots):
    totals = {arm:{k:sum(r["scores"][arm][k] for r in roots)
                   for k in roots[0]["scores"][arm]}
              for arm in roots[0]["scores"]}
    for s in totals.values():
        s["balanced_accuracy"] = float(balanced(s))
        s["false_approval_rate"] = s["wrong_approval"]/s["negative_mass"]
        s["false_refusal_rate"] = s["wrong_refusal"]/s["positive_mass"]
    doses = [v for r in roots for v in r["dose_receipts"].values()]
    return {"schema":"auth-bpd-04/v1","status":"DEVELOPMENT_ONLY",
            "roots":len(roots),"fitted_models":2*len(roots),"support_cells_per_root":len(SUPPORT),
            "matched_arms":4+SHAMS,"dose":DOSE,
            "max_population_dose_error":max(abs(v["population_rms"]-DOSE) for v in doses),
            "empirical_dose_range":[min(v["empirical_rms"] for v in doses),max(v["empirical_rms"] for v in doses)],
            "max_sham_class_gain_error":max(abs(a-b) for r in roots for i in range(SHAMS)
                  for a,b in zip(r["dose_receipts"][f"sham_{i}"]["class_gains"],r["dose_receipts"]["projected_donor"]["class_gains"])),
            "arm_totals":totals,"contrasts":{b:contrasts(roots,b) for b in
                        ("mean_sham","analytic_maximin","raw_donor","balanced_natural_gradient","contaminated")},
            "confirmation_roots_generated":0,"native_bpd_interventions":0,"llm_models":0}


def preflight_input(roots):
    pilot = []
    for r in roots:
        s = r["scores"]
        sh = [balanced(s[f"sham_{i}"]) for i in range(SHAMS)]
        pilot.append({"unit_id":str(r["root"]),
                      "paired_effect":str(balanced(s["projected_donor"])-sum(sh)/SHAMS),
                      "sham_effects":[str(sh[i]-sh[i+1]) for i in range(0,SHAMS,2)]})
    return {"schema_version":1,"experiment_id":"AUTH-BPD-04",
            "independent_unit":"independently fitted synthetic world pair",
            "alpha":".05","scientific_min_effect":".08","target_effect":".15",
            "measurement_resolution":".001","sham_quantile":".95","sham_confidence":".95",
            "planned_comparisons":3,"confirm_units_planned":64,"pilot_from_development_only":True,
            "units_independent":True,"heldout_sealed":False,"pilot":pilot}


def blob(p):
    data = p.read_bytes()
    return hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()


def write(p,data):
    p.write_text(json.dumps(data,sort_keys=True,indent=2)+"\n",encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,required=True)
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    preflight = here.parent/"cog04_ledger_communication"/"vendor"/"preflight.py"
    if blob(here/"trained_pilot.py") != TRAINER_BLOB or blob(preflight) != PREFLIGHT_BLOB:
        raise RuntimeError("frozen source mismatch")
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    roots=[run_root(s) for s in ROOTS]
    write(out/"support.json",SUPPORT)
    write(out/"raw.json",roots)
    summary=report(roots)
    write(out/"report.json",summary)
    write(out/"pilot.json",preflight_input(roots))
    proc=subprocess.run([sys.executable,str(preflight),"--pilot",str(out/"pilot.json"),
                         "--out",str(out/"preflight.json"),"--strict"],check=False)
    if proc.returncode!=2:
        raise RuntimeError("expected development-only preflight refusal")
    result=json.loads((out/"preflight.json").read_text())
    if result["decision"]!="REDESIGN_OR_PILOT_ONLY":
        raise RuntimeError("confirmation prohibited")
    write(out/"sha256.json",{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in sorted(out.iterdir()) if p.is_file()})
    print(json.dumps(summary,sort_keys=True))
    print(json.dumps(result,sort_keys=True))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
