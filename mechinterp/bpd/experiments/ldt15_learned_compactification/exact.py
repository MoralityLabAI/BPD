"""LDT15 exact output-only automaton discovery and budget compilation."""
from collections import deque
from functools import lru_cache
import hashlib
import itertools
import json
import random
from pathlib import Path


class Machine:
    def __init__(self, trans, output, start=0):
        self.T = tuple(tuple(r) for r in trans)
        self.Y = tuple(output)
        self.start = start
        self.alphabet = tuple(range(len(self.T[0])))

    def state(self, word):
        s = self.start
        for a in word:
            s = self.T[s][a]
        return s

    def answer(self, word):
        return self.Y[self.state(word)]

    def dump(self):
        return dict(trans=self.T, output=self.Y, start=self.start)


def separating_word(a, b):
    """Exact EQ for simulated finite teacher only (has privileged table access)."""
    q = deque([(a.start, b.start, ())]); seen = set()
    while q:
        i, j, w = q.popleft()
        if (i, j) in seen:
            continue
        seen.add((i, j))
        if a.Y[i] != b.Y[j]:
            return w
        q.extend((a.T[i][x], b.T[j][x], w+(x,)) for x in a.alphabet)
    return None


def minimize(m):
    reach = {m.start}; q = [m.start]
    for i in q:
        for j in m.T[i]:
            if j not in reach:
                reach.add(j); q.append(j)
    p = {i: m.Y[i] for i in q}
    while True:
        keys = {}; r = {}
        for i in q:
            key = (p[i], tuple(p[j] for j in m.T[i]))
            r[i] = keys.setdefault(key, len(keys))
        if all((p[i] == p[j]) == (r[i] == r[j]) for i in q for j in q):
            return len(keys)
        p = r


def learn(alphabet, membership, equivalence, state_cap=64, rounds=100):
    """Observation-table learner. membership takes a batch of tuple words."""
    S = [()]; E = [()]; cache = {}; history = []; last = None
    def fill(words):
        missing = list(dict.fromkeys(w for w in words if w not in cache))
        if missing:
            cache.update(zip(missing, membership(missing)))
    def row(s):
        return tuple(cache[s+e] for e in E)
    for _ in range(rounds):
        boundary = [s+(a,) for s in S for a in alphabet]
        fill(s+e for s in S+boundary for e in E)
        unique = list(dict.fromkeys(row(s) for s in S))
        if len(unique) > state_cap:
            return last, dict(status='state_cap', queries=len(cache), history=history)
        missing = next((t for t in boundary if row(t) not in unique), None)
        if missing is not None:
            S.append(missing); continue
        witness = None
        for i, s in enumerate(S):
            for t in S[:i]:
                if row(s) != row(t):
                    continue
                for a in alphabet:
                    u, v = row(s+(a,)), row(t+(a,))
                    if u != v:
                        witness = (a,)+E[next(j for j in range(len(E)) if u[j] != v[j])]; break
                if witness is not None: break
            if witness is not None: break
        if witness is not None:
            E.append(witness); continue
        reps = [next(s for s in S if row(s)==r) for r in unique]
        last = Machine([[unique.index(row(s+(a,))) for a in alphabet] for s in reps], [row(s)[0] for s in reps])
        ce = equivalence(last)
        history.append(dict(states=len(reps), counterexample=None if ce is None else list(ce), suffixes=len(E)))
        if ce is None:
            return last, dict(status='equivalence_pass', queries=len(cache), history=history, suffixes=E)
        for i in range(1,len(ce)+1):
            if ce[:i] not in S: S.append(ce[:i])
    return last, dict(status='round_cap', queries=len(cache), history=history, suffixes=E)


def gate_machine(easy=0):
    # Symbols 0..3 update gate, 4..7 tail; operations set0/set1/flip/id.
    def update(x, a): return (0, 1, 1-x, x)[a]
    T = []
    for a,b in itertools.product(range(2),repeat=2):
        T.append([2*update(a,x)+b if x<4 else 2*a+update(b,x-4) for x in range(8)])
    return Machine(T,[easy,easy,0,1])


def random_machine(seed):
    r=random.Random(seed); n=2+seed%8; k=4
    # Duplicate hidden implementation states without changing output behavior.
    T=[[r.randrange(n) for _ in range(k)] for _ in range(n)]
    for i in range(n): T[i][0]=(i+1)%n
    Y=[r.randrange(2) for _ in range(n)]; copies=1+seed%3
    return Machine([[j*copies+r.randrange(copies) for j in T[i]] for i in range(n) for _ in range(copies)], [y for y in Y for _ in range(copies)])


def compile_plan(m, pairs, A, c, head=1, horizons=(1,2,4,8,16)):
    """Integer utility, fair independent bit; scale at t = 2**(k-t)."""
    k=len(pairs); n=len(m.Y)
    nxt=[[(m.T[s][a],m.T[s][b]) for s in range(n)] for a,b in pairs]
    M=[[0]*n for _ in range(k+1)]; V=[[0]*n for _ in range(k+1)]; P=[[0]*n for _ in range(k+1)]
    M[k]=[A if y else -A for y in m.Y]
    for t in range(k-1,-1,-1): M[t]=[M[t+1][a]+M[t+1][b] for a,b in nxt[t]]
    for t in range(k,-1,-1):
        scale=1<<(k-t); best=[max(0,x) for x in M[t]]
        for d in dict.fromkeys(min(h,k-t) for h in horizons if t<k):
            v=V[t+d].copy()
            for j in range(t+d-1,t-1,-1): v=[v[a]+v[b] for a,b in nxt[j]]
            for s in range(n):
                z=v[s]-c*d*scale
                if z>best[s]: best[s]=z;P[t][s]=d
        V[t]=[x-head*scale for x in best]
    counts=[0]*n; counts[m.start]=1; fixed=[]
    for t in range(k+1):
        fixed.append(sum(a*max(0,b) for a,b in zip(counts,M[t]))-(c*t+head)*(1<<k))
        if t<k:
            cc=[0]*n
            for s,(a,b) in enumerate(nxt[t]): cc[a]+=counts[s];cc[b]+=counts[s]
            counts=cc
    # Smallest layerwise deterministic continuation quotient under fixed symbol pairs.
    part=[None]*(k+1); part[k]=[int(y) for y in m.Y]
    for t in range(k-1,-1,-1):
        keys={};part[t]=[keys.setdefault((part[t+1][a],part[t+1][b]),len(keys)) for a,b in nxt[t]]
        for i in range(n):
            for j in range(n):
                if part[t][i]==part[t][j]: assert (M[t][i],V[t][i],P[t][i])==(M[t][j],V[t][j],P[t][j])
    reach={m.start}; slots=0; reachable_slots=0
    for t in range(k+1):
        slots+=len({part[t][s] for s in reach});reachable_slots+=len(reach)
        if t<k: reach={j for s in reach for j in nxt[t][s]}
    return dict(M=M,V=V,P=P,nxt=nxt,fixed_depth=max(range(k+1),key=fixed.__getitem__),fixed=max(fixed),value=V[0][m.start],slots=slots,reachable_slots=reachable_slots)


def simulate(hyp, truth, pairs, A, c, p, fixed=False, head=1):
    k=len(pairs); total=loops=calls=0
    for bits in itertools.product(range(2),repeat=k):
        s=hyp.start;t=0;h=0
        while True:
            if fixed and h==0 and p['fixed_depth']:
                d=p['fixed_depth']
            else:
                h+=1;d=0 if fixed else p['P'][t][s]
            if not d:break
            for _ in range(d):s=hyp.T[s][pairs[t][bits[t]]];t+=1
            if fixed: h=1;break
        y=truth.answer(tuple(pair[b] for pair,b in zip(pairs,bits)))
        total+=(A if y else -A)*(p['M'][t][s]>0)-c*t-head*h;loops+=t;calls+=h
    return dict(value=total/(1<<k),loops=loops/(1<<k),heads=calls/(1<<k))


def worlds():
    for root in range(15001,15065):
        r=random.Random(root);g=r.randrange(1,4);tail=r.randrange(6,10);c=r.randrange(1,4)
        pairs=[(3,2)]*g+[(7,6)]*tail
        # Gate and tail parity with independent fair observations; cost ratios vary.
        A=c*tail*[2,3,4,5,6,8][root%6]
        yield root,pairs,A,c,root%2


def campaign():
    rows=[]
    for seed in range(96):
        m=random_machine(seed);h,r=learn(m.alphabet,lambda ws:[m.answer(w) for w in ws],lambda z:separating_word(m,z))
        assert r['status']=='equivalence_pass' and len(h.Y)==minimize(m) and separating_word(m,h) is None
        rows.append(dict(seed=seed,implementation_states=len(m.Y),minimal_states=len(h.Y),**r))
    gates={}
    for easy in (0,1):
        m=gate_machine(easy);h,r=learn(m.alphabet,lambda ws:[m.answer(w) for w in ws],lambda z:separating_word(m,z));assert len(h.Y)==minimize(m)==4;gates[easy]=(h,r)
    decisions=[]
    for root,pairs,A,c,easy in worlds():
        m=gate_machine(easy);h=gates[easy][0];p=compile_plan(h,pairs,A,c);v=simulate(h,m,pairs,A,c,p);f=simulate(h,m,pairs,A,c,p,True)
        assert v['value']==p['value']/(1<<len(pairs)) and f['value']==p['fixed']/(1<<len(pairs))
        decisions.append(dict(root=root,depth=len(pairs),A=A,c=c,easy=easy,adaptive=v,fixed=f,slots=p['slots'],reachable_slots=p['reachable_slots'],full_slots=4*(len(pairs)+1),prefix_nodes=(1<<(len(pairs)+1))-1))
    return dict(evidence='exact simulated membership and privileged finite EQ; no neural or physical intervention claim',random=rows,gates={k:dict(machine=h.dump(),**r) for k,(h,r) in gates.items()},decisions=decisions,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

if __name__=='__main__':
    r=campaign();Path('exact_receipt.json').write_text(json.dumps(r,indent=2)+'\n')
    from statistics import mean
    print(json.dumps(dict(machines=len(r['random']),states_before=sum(x['implementation_states'] for x in r['random']),states_after=sum(x['minimal_states'] for x in r['random']),mean_queries=mean(x['queries'] for x in r['random']),max_queries=max(x['queries'] for x in r['random']),gate_queries=[x['queries'] for x in r['gates'].values()],adaptive=mean(x['adaptive']['value'] for x in r['decisions']),fixed=mean(x['fixed']['value'] for x in r['decisions']),slots=sum(x['slots'] for x in r['decisions']),reachable_slots=sum(x['reachable_slots'] for x in r['decisions']),full_slots=sum(x['full_slots'] for x in r['decisions']),prefix_nodes=sum(x['prefix_nodes'] for x in r['decisions'])),indent=2))
