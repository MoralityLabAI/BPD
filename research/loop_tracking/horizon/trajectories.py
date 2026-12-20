"""Build the 100 ordered witnesses. Independent integer replay precedes proof generation."""
import json
from itertools import combinations

import numpy as np

from estimate import load_margins
from protocol import HERE,FITS,BUDGETS,previous,path_bits,read,emit,pins,sha256_file
from windows_bpd import EDGES


def quantize(v):
    # Float64 standardization is upstream of this arithmetic boundary.
    assert np.isfinite(v).all() and np.max(np.abs(v)) < 512
    return np.rint(v*(2**40)).astype(np.int64).astype(object)


def counts(table,signs):
    flags = []
    for k in BUDGETS:
        hits = 0
        for start in range(0,8,k):
            pairs = list(combinations(range(start,start+k),2))
            yes = sum(table[EDGES.index((i,j)),2*signs[i]+signs[j]] for i,j in pairs)
            hits += int(4*yes >= 3*len(pairs))
        flags.append(hits)
    return flags


def construct():
    margins = load_margins()
    scores = read("scores")
    file = HERE/"observations.npz"
    assert sha256_file(file)==scores["observations"]
    with np.load(file,allow_pickle=False) as f, np.load(previous.HERE/"detector.npz",allow_pickle=False) as d:
        a = quantize((f["a"].astype(np.float64)-d["center"][0])/d["scale"][0])
        b = quantize((f["b"].astype(np.float64)-d["center"][1])/d["scale"][1])
        w = quantize(d["cross2"])
    tx,rx,fits = read("tx"),read("rx"),read("fits")
    rows = []
    max_bits, max_error = 0,0.
    for i in range(FITS):
        g = i%8
        indices = list(range(g*8,g*8+8))
        events,detached = path_bits(i)
        adapter = tx["adapters"][1+i]
        live = [adapter["route"][idx][e] for idx,e in zip(indices,events,strict=True)]
        arm = tx["rows"][indices[0]]
        assert all((tx["rows"][j]["family"],tx["rows"][j]["cue"])==
                   (arm["family"],arm["cue"]) for j in indices)
        table = []
        for t,(l,r) in enumerate(EDGES):
            u,v = indices[l],indices[r]
            # A 32x32 integer bilinear form, all four possible endpoint choices.
            left = (a[i,u,events[l]]*a[i,v,events[r]]) @ w
            right = (b[u,:,None]*b[v,None,:]).reshape(4,32)
            raw = right @ left
            absolute_sum = abs(right) @ abs(left)
            max_bits = max(max_bits,max(int(h).bit_length() for h in absolute_sum))
            native = margins[i,g,t,2*events[l]+events[r]]
            assert np.all(native!=0) and all(int(z)!=0 for z in raw)
            np.testing.assert_array_equal(raw>0,native>0)
            max_error = max(max_error,max(abs(int(z)/2**200-float(y)) for z,y in zip(raw,native)))
            table.append((native>0).astype(int).tolist())
        table = np.array(table)
        record = dict(index=i,group=g,family=arm["family"],cue=arm["cue"],steps=indices,
                      sender_tokens=[tx["rows"][j]["ids"] for j in indices],
                      receiver_roots=[rx["rows"][j]["root"] for j in indices],
                      fit=fits["fits"][i]["new"],events=events,live=live,detached=detached,
                      scores=scores["receipt_sha256"],bits=table.ravel().tolist()+live+detached,
                      counts=[counts(table,s) for s in (live,detached)])
        rows.append(record)
    assert max_bits<=250
    stream = "".join(json.dumps(r,sort_keys=True,separators=(",",":"))+"\n" for r in rows)
    return stream.encode("ascii"),dict(source=pins("trajectories.py"),n=FITS,steps=FITS*8,
                scores=scores["receipt_sha256"],q_fraction=40,signs_checked=FITS*28*4,
                max_abs_sum_bits=max_bits,max_abs_error=max_error,
                counts=np.sum([r["counts"] for r in rows],axis=0).tolist())


if __name__ == "__main__":
    payload,meta = construct()
    path = HERE/"paths.jsonl"
    with path.open("xb") as f:
        f.write(payload)
    emit("paths",archive=sha256_file(path),**meta)
    print(meta)
