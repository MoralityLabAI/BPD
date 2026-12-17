"""Active verification of withheld deterministic transition cells. CPU, exact certificates."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from router import Router, allowed_table, decode


def choose(allowed, words, m, mode, rng):
    n,k=allowed.shape
    missing=[(s,a) for s in range(n) for a in range(k) if int(allowed[s,a]).bit_count()>1]
    if not missing:return None
    if mode=='random':return missing[int(rng.integers(len(missing)))]
    # Rank each possible query by certificate coverage, never hidden truth.
    candidates=[]
    for s,a in missing:
        count=[]
        for q in range(n):
            if not int(allowed[s,a])&(1<<q):continue
            test=allowed.copy();test[s,a]=1<<q
            count.append(int((Router(test,m.Y,m.start).route(words)>=0).sum()))
        # Equal outcome weights are a query-selection heuristic, not a probability guarantee.
        key=(sum(count)/len(count),min(count)) if mode=='mean' else (min(count),sum(count)/len(count))
        candidates.append((key,(s,a)))
    return max(candidates,key=lambda x:x[0])[1]


def campaign(m):
    T=np.array(m.T);rows=[];modes=('random','mean','worst')
    for root in range(500000,500064):
        rng=np.random.default_rng(root);L=int(rng.integers(20,49));v=np.ones_like(T,dtype=bool);v.flat[rng.choice(T.size,12,replace=False)]=False
        start=allowed_table(T,v);plan=rng.integers(0,8,(64,L));test=rng.integers(0,8,(128,L));y=decode(T,test,m.Y,m.start)
        assert not set(map(tuple,plan))&set(map(tuple,test))
        for arm in modes:
            a=start.copy();history=[];queries=[];local=np.random.default_rng(root+10000)
            for budget in range(9):
                cert=Router(a,m.Y,m.start).route(test);assert np.all((cert<0)|(cert==y));cover=int((cert>=0).sum());assert not history or cover>=history[-1];history.append(cover)
                if budget==8:break
                s,x=choose(a,plan,m,arm,local)
                # Only this query reveals the otherwise hidden transition.
                reply=int(T[s,x]);a[s,x]=1<<reply;queries.append([s,x,reply])
            rows.append(dict(root=root,arm=arm,n=len(test),coverage_counts=history,queries=queries,initial_allowed=start.tolist()))
    means={a:[sum(r['coverage_counts'][b] for r in rows if r['arm']==a)/sum(r['n'] for r in rows if r['arm']==a) for b in range(9)] for a in modes}
    return dict(evidence='exact output certificates under synthetic verification oracle; fresh planning and test words; no native model claim',root_count=64,queries_per_arm=8,mean_coverage=means,rows=rows,limitations='verification oracle replies exact; no charge for ranking or verifier access; uniform weights over possible replies only a heuristic')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();sys.path.insert(0,str(a.prior/'prior/ldt15'));from exact import Machine,gate_machine,separating_word
    r=json.loads((a.prior/'run/receipt.json').read_text());m=Machine(**r['rows'][0]['machine']);assert separating_word(m,gate_machine(0)) is None
    out=campaign(m);out['source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest();a.out.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['mean_coverage'],indent=2))
