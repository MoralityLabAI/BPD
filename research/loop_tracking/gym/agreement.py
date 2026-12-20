"""Design calculator and conditional decision rule for a proposed replication."""
import argparse
import csv
import json
from math import comb
from pathlib import Path

N = 500
LIMIT = .01
ALPHA = .05
FIELDS = ("fit","window","bpd_live","simple_live","bpd_fair","simple_fair")


def cdf(k,p):
    return sum(comb(N,i)*p**i*(1-p)**(N-i) for i in range(k+1))


def upper(k):
    if k == N:
        return 1.
    lo,hi = 0.,1.
    for _ in range(60):
        mid = (lo+hi)/2
        if cdf(k,mid)>ALPHA:
            lo = mid
        else:
            hi = mid
    return hi


def plan():
    cutoff = -1
    while cutoff < N and cdf(cutoff+1,LIMIT)<ALPHA:
        cutoff += 1
    return dict(status="proposed_design_only",n=N,limit=LIMIT,alpha=ALPHA,maximum_disagreements=cutoff,
                probability_at_limit=cdf(cutoff,LIMIT),
                probability_at_one_per_thousand=cdf(cutoff,.001),
                upper_at_cutoff=upper(cutoff),
                assumptions="Independent, identically sampled fits conditional on a frozen fresh panel")


def audit(rows):
    if len(rows)!=N or any(set(row)!=set(FIELDS) for row in rows):
        raise ValueError(f"expected {N} rows and columns {FIELDS}")
    if any(not row[k].strip() for row in rows for k in FIELDS[:2]):
        raise ValueError("missing fit or window identity")
    if len({row["fit"] for row in rows}) != N:
        raise ValueError("one independently sampled fit per row")
    if any(row[k] not in ("0","1") for row in rows for k in FIELDS[2:]):
        raise ValueError("expected strict binary decisions")
    n = sum(any(r["bpd_"+a]!=r["simple_"+a] for a in ("live","fair")) for r in rows)
    counts = {k:sum(int(r[k]) for r in rows)/N for k in FIELDS[2:]}
    return dict(disagreements=n,n=N,one_sided_upper=upper(n),p_at_limit=cdf(n,LIMIT),
                within_agreement_bound=upper(n)<LIMIT,flag_rates=counts,
                status="conditional arithmetic only, verify provenance and absolute performance separately")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",nargs="?",type=Path,help="future paired results, omit for design only")
    path = parser.parse_args().csv
    if path is None:
        result = plan()
    else:
        with path.open(encoding="utf-8-sig",newline="") as f:
            reader = csv.DictReader(f)
            if tuple(reader.fieldnames or ())!=FIELDS:
                parser.error(f"expected header {','.join(FIELDS)}")
            result = audit(list(reader))
    print(json.dumps(result,sort_keys=True,indent=2))
