"""Replay paired development outcomes; compare BPD against the plain blend.

Normalized input JSONL is evaluator-owned, never a submitted lens dependency.
Every registered arm must have an explicit Boolean pass or null failure.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path

ARMS=("coda","coda_logit","bpd_coda_logit")
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def exact_p(wins,losses):
    n=wins+losses
    return min(1.,2*sum(math.comb(n,j) for j in range(min(wins,losses)+1))/2**n) if n else 1.
def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]
def evaluate(rows,expected_ids,*,scope,source_capture_sha256):
    if scope not in ("exposed_development","fresh_development"):raise ValueError("unsupported scope")
    if not isinstance(source_capture_sha256,str) or len(source_capture_sha256)!=64 or any(x not in "0123456789abcdef" for x in source_capture_sha256):raise ValueError("capture hash required")
    if len(set(expected_ids))!=len(expected_ids) or not expected_ids:raise ValueError("invalid expected roster")
    if len(rows)!=len(expected_ids) or {r["id"] for r in rows}!=set(expected_ids):raise ValueError("incomplete or duplicate roster")
    rows=sorted(rows,key=lambda r:r["id"])
    for r in rows:
        if r.get("capture_sha256")!=source_capture_sha256:raise ValueError("mixed capture identities")
        if not isinstance(r.get("family"),str) or not r["family"]:raise ValueError("family required")
        if set(r["passes"])!=set(ARMS):raise ValueError("incomplete arm roster")
        if any(v is not None and type(v) is not bool for v in r["passes"].values()):raise ValueError("strict boolean/null outcomes only")
    def group(rs):
        n=len(rs)
        result={"n":n,"scores":{a:sum(r["passes"][a] is True for r in rs) for a in ARMS},
                "failures":{a:sum(r["passes"][a] is None for r in rs) for a in ARMS},"contrasts":{}}
        for a,b in (("coda_logit","coda"),("bpd_coda_logit","coda"),("bpd_coda_logit","coda_logit")):
            wins=[];losses=[];ties=[]
            for r in rs:
                aa=r["passes"][a] is True;bb=r["passes"][b] is True
                (wins if aa and not bb else losses if bb and not aa else ties).append(r["id"])
            result["contrasts"][a+"_vs_"+b]={"wins":wins,"losses":losses,"ties":len(ties),
                "delta_pp":100*(len(wins)-len(losses))/n,"unadjusted_exact_case_p":exact_p(len(wins),len(losses))}
        return result
    result=group(rows)
    result.update(schema="bpd-sae/paired-lens-replay/v1",scope=scope,capture_sha256=source_capture_sha256,
                  by_family={f:group([r for r in rows if r["family"]==f]) for f in sorted({r["family"] for r in rows})},
                  scientific_winner=None,primary_contrast="bpd_coda_logit_vs_coda_logit",
                  inference_limit="Case-level descriptive replay; exact p only has independent-pair interpretation. Clustered worlds require EvalMath independent units. Nulls count as failed passes.")
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--rows",required=True);p.add_argument("--roster",required=True);p.add_argument("--capture-sha256",required=True);p.add_argument("--scope",choices=("exposed_development","fresh_development"),required=True);p.add_argument("--out",required=True);a=p.parse_args()
    r=evaluate(read_rows(a.rows),json.loads(Path(a.roster).read_text()),scope=a.scope,source_capture_sha256=a.capture_sha256)
    r["rows_sha256"]=sha(a.rows);r["roster_sha256"]=sha(a.roster)
    with Path(a.out).open("x") as f:json.dump(r,f,indent=2,sort_keys=True,allow_nan=False)
    print(json.dumps({"scores":r["scores"],"primary":r["contrasts"][r["primary_contrast"]]},sort_keys=True))
if __name__=="__main__":main()
