"""CAPSPIKE-02C: CPU proposal-floor pilot; public synthetic roots only."""
import hashlib
import itertools
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path
import numpy as np

DIMS = (48, 64, 96, 128)
REGIMES = ("uniform", "strong", "weak", "paired")
ARMS = ("constant", "old_heuristic", "ones", "known_llr", "linear_counts", "linear_pairs")
BUDGET_NS = 100_000_000


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def generate(root, n, p, regime):
    rng = random.Random(int(hashlib.sha256(root.encode()).hexdigest(), 16))
    k, r = n // 4, n // 2
    while True:
        if regime == "uniform":
            C = [[rng.randrange(p) for _ in range(n)] for _ in range(r)]
            chosen = sorted(rng.sample(range(n), k))
        else:
            chosen = sorted(rng.sample(range(n), k))
            support = set(chosen)
            C = [[0] * n for _ in range(r)]
            for j in range(n):
                active = j in support
                if regime == "paired":
                    for i in range(0, r, 2):
                        a = rng.randrange(p)
                        C[i][j] = a
                        C[i+1][j] = a if active and rng.random() < .4 else rng.randrange(p)
                else:
                    q, bias = ((.88, .36) if regime == "strong" else (.76, .09)) if active else (.72, 0.)
                    for i in range(r):
                        if rng.random() < q:
                            C[i][j] = 1 if active and rng.random() < bias else rng.randrange(1, p)
        b = [sum(row[j] for j in chosen) % p for row in C]
        if any(b):
            break
    t = {"C": C, "b": b, "p": p, "k": k}
    y = np.zeros(n, dtype=bool)
    y[chosen] = True
    return t, y


def fresh_root(regime, split, n, p, i):
    return f"capspike02c-v1/{regime}/{split}/{n}/p{p}/{i}"


def verify(t, chosen):
    n = len(t["C"][0])
    cols = [int(j) for j in chosen]
    return (len(cols) == len(set(cols)) and len(cols) <= t["k"] and all(0 <= j < n for j in cols)
            and all(sum(row[j] for j in cols) % t["p"] == b for row, b in zip(t["C"], t["b"], strict=True)))


def features(C):
    return np.stack([(C == 0).mean(0), (C == 1).mean(0), (C[::2] == C[1::2]).mean(0)], axis=1)


def standardize(X):
    return (X-X.mean(0))/(X.std(0)+1e-6)


def known_llr(C, p, regime):
    if regime == "uniform":
        return np.zeros(C.shape[1])
    if regime == "paired":
        eq = (C[::2] == C[1::2]).sum(0)
        return eq*math.log(.6+.4*p)+(C.shape[0]//2-eq)*math.log(.6)
    q, h = (.88, .36) if regime == "strong" else (.76, .09)
    a = np.array([1-q, q*(h+(1-h)/(p-1)), q*(1-h)*(p-2)/(p-1)])
    b = np.array([.28, .72/(p-1), .72*(p-2)/(p-1)])
    z, o = (C==0).sum(0), (C==1).sum(0)
    return np.stack([z, o, C.shape[0]-z-o], 1) @ np.log(a/b)


def fit(regime, count=64):
    xs, ys = [], []
    for n in DIMS[:2]:
        for i in range(count):
            t, y = generate(fresh_root(regime, "train", n, 5, i), n, 5, regime)
            xs.append(standardize(features(np.array(t["C"]))))
            ys.append(y.astype(float))
    X, y = np.concatenate(xs), np.concatenate(ys)
    out = {}
    for arm, d in (("linear_counts", 2), ("linear_pairs", 3)):
        xx = np.column_stack([X[:, :d], np.ones(len(X))])
        w = np.zeros(d+1)
        for _ in range(200):
            pred = 1/(1+np.exp(-np.clip(xx@w, -30, 30)))
            w -= .3*(xx.T@(pred-y)/len(y)+.002*w)
        out[arm] = w
    return out


def score(t, regime, arm, fitted):
    C = np.asarray(t["C"], dtype=np.int64)
    b = np.asarray(t["b"])[:, None]
    if arm == "constant":
        return np.zeros(C.shape[1])
    if arm == "old_heuristic":
        return (C==b).mean(0)+.25*((C!=0)&(b!=0)).mean(0)
    if arm == "ones":
        return (C==1).mean(0)
    if arm == "known_llr":
        return known_llr(C, t["p"], regime)
    d = 2 if arm == "linear_counts" else 3
    w = fitted[arm]
    return standardize(features(C))[:, :d]@w[:-1]+w[-1]


def auc(s, y):
    delta = s[y, None]-s[~y][None, :]
    return float(((delta>0)+.5*(delta==0)).mean())


def ranked_solve(t, order, deadline):
    """One ordered information set; free weights 0,1,2; verified output only."""
    p, k = t["p"], t["k"]
    n = len(order)
    A = np.column_stack([np.asarray(t["C"], dtype=np.int64)[:, order], t["b"]])
    r = len(A)
    piv, q = [], 0
    for j in range(n):
        if q == r or time.perf_counter_ns() >= deadline:
            break
        ix = np.flatnonzero(A[q:, j])
        if not len(ix):
            continue
        z = q+int(ix[0]); A[[q,z]] = A[[z,q]]
        A[q] = A[q]*pow(int(A[q,j]), -1, p)%p
        f = A[:, j].copy(); f[q] = 0
        A = (A-f[:, None]*A[q])%p
        piv.append(j); q += 1
    if time.perf_counter_ns() >= deadline:
        return False
    free = [j for j in range(n) if j not in piv]
    for w in range(3):
        for combo in itertools.combinations(free, w):
            if time.perf_counter_ns() >= deadline:
                return False
            v = (A[:, -1]-A[:, combo].sum(1))%p
            if np.any(v[q:]) or np.any(v[:q]>1) or int(v[:q].sum())+w>k:
                continue
            chosen = list(order[np.asarray(piv,dtype=int)[v[:q]==1]])+list(order[list(combo)])
            if verify(t, chosen):
                return True
    return False


def self_test():
    for n in DIMS:
        for p in (5,7):
            for regime in REGIMES:
                root = fresh_root(regime,"test",n,p,0)
                t,y = generate(root,n,p,regime)
                t2,y2 = generate(root,n,p,regime)
                assert t==t2 and np.array_equal(y,y2) and verify(t,np.flatnonzero(y))
                assert not verify(t,[]) and not verify(t,[n])
                s = known_llr(np.array(t["C"]),p,regime)
                assert s.shape==(n,) and np.isfinite(s).all()
                order = np.argsort(~y,kind="stable")
                assert ranked_solve(t,order,time.perf_counter_ns()+1_000_000_000)
    assert auc(np.zeros(4),np.array([True,False,True,False]))==.5
    assert auc(np.arange(4),np.array([False,False,True,True]))==1.
    assert not verify({"C":[[1,1]],"b":[2],"p":5,"k":2},[0,0])
    print("self-test PASS: 32 deterministic planted fixtures, ordered solves, malformed and AUC controls", file=sys.stderr)


def run():
    fits = {regime:fit(regime) for regime in REGIMES}
    rows=[]; manifest=[]; summary=[]
    for family in ("legacy_strong",)+REGIMES:
        regime = "strong" if family=="legacy_strong" else family
        for n in DIMS:
            for p in (5,7):
                group=[]
                for i in range(12):
                    split = "large_dev" if p==5 else "large_transfer_mod"
                    root = (f"capspike02-large-structured-v1/{split}/{n}/p{p}/{i}" if family=="legacy_strong" else fresh_root(regime,"dev",n,p,i))
                    t,y = generate(root,n,p,regime)
                    manifest.append([root,digest(t)])
                    row={"root":root,"family":family,"n":n,"p":p,"arms":{}}
                    for arm in ARMS:
                        start=time.perf_counter_ns()
                        s=score(t,regime,arm,fits[regime]); order=np.argsort(-s,kind="stable")
                        top=verify(t,order[:t["k"]]); top_ns=time.perf_counter_ns()-start
                        solved=top or ranked_solve(t,order,start+BUDGET_NS)
                        ns=time.perf_counter_ns()-start
                        row["arms"][arm]=[round(auc(s,y),6),int(top),int(solved and ns<=BUDGET_NS),top_ns,ns,int(solved)]
                    rows.append(row);group.append(row)
                for arm in ARMS:
                    vals=[r["arms"][arm] for r in group]
                    summary.append([family,n,p,arm,round(statistics.mean(v[0] for v in vals),6),sum(v[1] for v in vals),sum(v[2] for v in vals),round(statistics.median(v[3] for v in vals)/1e6,6),round(statistics.median(v[4] for v in vals)/1e6,6),sum(v[5] for v in vals)])
    return {"schema":"capspike02c-v1", "environment":{"python":sys.version,"numpy":np.__version__,"platform":platform.platform()},"source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"manifest_sha256":digest(manifest),"train_roots_per_regime":128,"budget_ns":BUDGET_NS,"fits":{k:{a:w.tolist() for a,w in v.items()} for k,v in fits.items()},"row_fields":["auc","top_k_valid","within_budget_valid","top_ns","total_ns","valid_even_if_late"],"summary_fields":["family","n","p","arm","mean_auc","top_k_count","within_budget_count","median_top_ms","median_total_ms","valid_even_if_late_count"],"rows":rows,"summary":summary}


if __name__=="__main__":
    self_test()
    if "--test" not in sys.argv:
        print(json.dumps(run(),separators=(",",":")))
