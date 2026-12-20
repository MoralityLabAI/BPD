"""All endpoint cells are scored before routing is joined."""
from itertools import combinations, product
import numpy as np

from design import detector, shuffle
from protocol import BUDGETS, previous

EDGES = list(combinations(range(8), 2))


def classify(votes, k):
    # Edges give 0, 1 or 2 half-votes. Length two matches the frozen rule.
    assert k in BUDGETS
    if k==2:
        return votes/2.
    return (4*votes >= 3*k*(k-1)).astype(float)


def infer(a, b, seed):
    assert a.shape[1:] == (64,2,32) and b.shape==(64,2,32)
    with np.load(previous.HERE/"detector.npz", allow_pickle=False) as f:
        params = dict(f)
    batch = []
    for start in range(0,len(a),10):
        v = a[start:start+10]
        cells = np.stack(np.broadcast_arrays(v[:,:,:,None],b[None,:,None]),axis=-2)
        c = cells.reshape(len(v),8,8,2,2,2,32)
        i,j = np.array(EDGES).T
        # Shape batch, stratum, edge, event1, event2, end1, end2, side, component
        x = c[:,:,i,:,None,:,None]
        y = c[:,:,j,None,:,None,:]
        table = np.stack(np.broadcast_arrays(x,y),axis=-3).reshape(-1,28,4,4,2,2,32)
        rows,p = shuffle(table, seed+start)
        m = detector(x=rows,**params)["margin"]
        assert np.isfinite(m).all()
        batch.append(m[np.argsort(p)].reshape(len(v),8,28,4,4))
    return np.concatenate(batch)


def enumerate_window(margins, route, start, k):
    # All 2^k live events and all 4^k detached event/endpoint strings.
    n = len(margins)
    ev = np.array(list(product(range(2),repeat=k)),dtype=np.int64).T
    cells = np.array(list(product(range(4),repeat=k)),dtype=np.int64).T
    live = np.zeros((n,2**k),np.uint8)
    off = np.zeros((n,4**k),np.uint8)
    for i,j in combinations(range(k),2):
        u,v = start+i,start+j
        edge = EDGES.index((u,v))
        mass = (1+np.sign(margins[:,edge])).astype(np.uint8)
        ends = 2*route[:,u,ev[i]]+route[:,v,ev[j]]
        live += mass[np.arange(n)[:,None],2*ev[i]+ev[j],ends]
        e = 2*(cells[i]//2)+(cells[j]//2)
        r = 2*(cells[i]%2)+(cells[j]%2)
        off += mass[:,e,r]
    return np.stack([classify(x,k).mean(1) for x in (live,off)],axis=-1)


def evaluate(margins, signs):
    n = len(margins)
    assert margins.shape==(n,8,28,4,4) and np.isfinite(margins).all()
    assert signs.shape==(n,64,2) and np.isin(signs,[0,1]).all()
    r = signs.reshape(n,8,8,2)
    result = {}
    for k in BUDGETS:
        by_group = []
        for j in range(8):
            windows = [enumerate_window(margins[:,j],r[:,j],s,k) for s in range(0,8,k)]
            by_group.append(np.mean(windows,axis=0))
        t,f = np.stack(by_group,axis=1).transpose(2,0,1)
        result[k] = np.stack(((1+t-f)/2,t,f),axis=-1)
    return result
