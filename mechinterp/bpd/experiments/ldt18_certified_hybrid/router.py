"""Conservative finite-state output certification; no neural dependency."""
from itertools import product
import numpy as np


def output_mask(mask, y):
    return sum(1 << bit for bit in set(y[s] for s in range(len(y)) if mask & (1 << s)))


def allowed_table(table, verified, extra=0):
    """table[s,a] known only where verified; extras arbitrary per occurrence."""
    table=np.asarray(table); n,k=table.shape
    result=np.full((n,k+extra),(1<<n)-1,dtype=np.int64)
    result[:,:k]=np.where(verified,1<<table,(1<<n)-1)
    return result


class Router:
    def __init__(self, allowed, y, start):
        self.allowed=np.asarray(allowed); self.y=tuple(map(int,y)); self.start=int(start)
        self.n,k=self.allowed.shape; self.lut=np.zeros((1<<self.n,k),dtype=np.int64)
        if not np.all((self.allowed>0)&(self.allowed<(1<<self.n))):raise ValueError('invalid transition masks')
        for m in range(1,1<<self.n):
            bit=m&-m; s=bit.bit_length()-1;self.lut[m]=self.lut[m^bit]|self.allowed[s]
        self.out=np.array([output_mask(m,self.y) for m in range(1<<self.n)],dtype=np.int64)

    def supports(self,words):
        words=np.asarray(words,dtype=np.int64)
        if words.ndim!=2 or np.any((words<0)|(words>=self.allowed.shape[1])):raise ValueError('unregistered operation')
        state=np.full(len(words),1<<self.start,dtype=np.int64);lost=np.zeros(len(words),bool)
        for a in words.T:
            state=self.lut[state,a];lost|=(state&(state-1))!=0
        return state,lost

    def route(self,words,mode='unanimous'):
        state,lost=self.supports(words);out=self.out[state];p=np.where(out==1,0,np.where(out==2,1,-1))
        if mode=='strict':p=np.where(lost,-1,p)
        elif mode!='unanimous':raise ValueError(mode)
        return p


def completions(allowed,limit=4096):
    """Enumerate static deterministic tables consistent with cell constraints."""
    n,k=allowed.shape; cells=[];total=1
    for m in allowed.ravel():
        xs=[i for i in range(n) if int(m)&(1<<i)];total*=len(xs)
        if total>limit:return None
        cells.append(xs)
    return np.array(list(product(*cells)),dtype=np.int64).reshape(total,n,k)


def stationary_route(tables,words,y,start):
    if tables is None:raise ValueError('completion budget exceeded')
    n=len(words);c=len(tables);i=np.arange(c)[None,:];states=np.full((n,c),start,dtype=np.int64)
    for a in words.T:states=tables[i,states,a[:,None]]
    out=np.asarray(y)[states];lo=out.min(1);hi=out.max(1)
    return np.where(lo==hi,lo,-1)


def guessed_table(allowed):
    # No use of the hidden true cell. Prefer a self-loop where allowed.
    n,k=allowed.shape;t=np.empty_like(allowed)
    for s in range(n):
        for a in range(k):
            v=int(allowed[s,a]);t[s,a]=s if v&(1<<s) else (v&-v).bit_length()-1
    return t


def decode(t,words,y,start):
    s=np.full(len(words),start,dtype=np.int64)
    for a in words.T:s=t[s,a]
    return np.asarray(y)[s]


def independent_census():
    """All two-state/two-symbol partial tables, all binary outputs, words <=6.
    Independent brute-force path enumeration for nondeterministic semantics;
    static completions checked by explicit enumeration. A static completion is
    never assumed for masked symbols whose semantics may vary by occurrence.
    """
    words=[w for l in range(7) for w in product(range(2),repeat=l)]
    rows=0;strict_n=support_n=exact_n=0;witness=None
    for cell in product((1,2,3),repeat=4):
        allowed=np.array(cell).reshape(2,2);tables=completions(allowed)
        for y in product(range(2),repeat=2):
            r=Router(allowed,y,0)
            for l in range(7):
                ws=np.array([w for w in words if len(w)==l],dtype=np.int64).reshape(-1,l) if l else np.empty((1,0),dtype=np.int64)
                p=r.route(ws);s=r.route(ws,'strict');e=stationary_route(tables,ws,y,0)
                for w,a,b,d in zip(ws,p,s,e):
                    paths=[0]
                    for symbol in w:paths=[j for i in paths for j in range(2) if allowed[i,symbol]&(1<<j)]
                    outs={y[j] for j in paths};expected=next(iter(outs)) if len(outs)==1 else -1
                    assert a==expected
                    actual=set()
                    for t in tables:
                        q=0
                        for symbol in w:q=t[q,symbol]
                        actual.add(y[q])
                    assert d==(next(iter(actual)) if len(actual)==1 else -1)
                    assert b<0 or b==a;assert a<0 or a==d
                    if d>=0 and a<0 and witness is None:witness=dict(allowed=allowed.tolist(),output=list(y),word=w.tolist(),stationary=int(d))
                    rows+=1;strict_n+=b>=0;support_n+=a>=0;exact_n+=d>=0
    return dict(cases=rows,strict=int(strict_n),support=int(support_n),stationary=int(exact_n),stationary_only_witness=witness)

if __name__=='__main__':
    import json
    print(json.dumps(independent_census(),indent=2))
