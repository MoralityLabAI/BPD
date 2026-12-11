"""CAPSPIKE-03: public developmental worlds for feature-program discovery."""
import argparse
import hashlib
import itertools
import json
import math
import platform
import random
import statistics
import time
from pathlib import Path
import numpy as np

ROWS = 12
FAMILIES = ('null', 'marginal', 'pair', 'triple', 'weak_pair', 'mixed')
SPLITS = {'train': (48, 5, 24, 24), 'dev': (24, 5, 24, 24),
          'transfer_mod': (24, 7, 24, 24), 'transfer_size': (24, 5, 24, 48),
          'transfer_mix': (24, 7, 24, 48)}
MAX_TERMS = 12
BUDGET_NS = 100_000_000


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def rng_for(s):
    return random.Random(int(hashlib.sha256(s.encode()).hexdigest(), 16))


def world(split, index):
    count, p, support_n, query_n = SPLITS[split]
    if type(index) is not int or not 0 <= index < count:
        raise ValueError('unregistered world')
    root = f'capspike03-v1/{split}/{index}'
    rng = rng_for(root)
    family = 'mixed' if split == 'transfer_mix' else FAMILIES[index % 5]
    perm = list(range(ROWS)); rng.shuffle(perm)
    size = 3 if family == 'triple' else 2
    groups = [perm[i:i+size] for i in range(0, ROWS, size)]
    if family == 'mixed':
        groups = [perm[:3], perm[3:6], perm[6:8], perm[8:10], perm[10:12]]
    offsets = [rng.randrange(p) for _ in groups]
    residue = rng.randrange(p)

    def sample(part, j, n):
        s = rng_for(f'{root}/{part}/{j}')
        k = n // 4
        chosen = sorted(s.sample(range(n), k)); active = set(chosen)
        C = [[s.randrange(p) for _ in range(n)] for _ in range(ROWS)]
        for col in active:
            if family == 'marginal':
                for row in range(ROWS):
                    if s.random() < .50:
                        C[row][col] = residue
            elif family != 'null':
                rate = .22 if family == 'weak_pair' else .85
                for g, off in zip(groups, offsets, strict=True):
                    if s.random() < rate:
                        C[g[-1]][col] = (sum(C[i][col] for i in g[:-1]) + off) % p
        b = [sum(row[j] for j in chosen) % p for row in C]
        task = {'C': C, 'b': b, 'p': p, 'k': k}
        mask = ''.join('1' if j in active else '0' for j in range(n))
        return {'task': task, 'mask': mask}
    return {'root': root, 'family': family,
            'support': [sample('support', j, support_n) for j in range(6)],
            'calibration': [sample('calibration', j, support_n) for j in range(2)],
            'query': [sample('query', j, query_n) for j in range(4)]}


def packet(w):
    # No root, family, seed, hidden groups, query matrices, or query labels.
    return {'schema': 'capspike03-discovery-v1', 'rows': ROWS,
            'support': w['support'], 'calibration': w['calibration'],
            'limits': {'max_terms': MAX_TERMS, 'ops': ['freq', 'pair_diff', 'triple_sum'],
                       'max_abs_weight': 16, 'ranking': 'descending; ties by column index'}}


def parse_program(obj, p):
    if not isinstance(obj, dict) or set(obj) != {'terms'} or not isinstance(obj['terms'], list) or len(obj['terms']) > MAX_TERMS:
        raise ValueError('program schema or term budget')
    seen = set(); out = []
    for x in obj['terms']:
        if not isinstance(x, dict) or set(x) != {'op', 'rows', 'value', 'weight'}:
            raise ValueError('term schema')
        op, rows, v, weight = x['op'], x['rows'], x['value'], x['weight']
        lengths = {'freq': 0, 'pair_diff': 2, 'triple_sum': 3}
        if not isinstance(op, str) or op not in lengths or not isinstance(rows, list) or len(rows) != lengths[op]:
            raise ValueError('unknown op or arity')
        if any(type(i) is not int or not 0 <= i < ROWS for i in rows) or len(set(rows)) != len(rows):
            raise ValueError('invalid row index')
        if type(v) is not int or not 0 <= v < p or type(weight) not in (int, float) or not -16 <= weight <= 16 or not math.isfinite(weight):
            raise ValueError('invalid residue or weight')
        if op == 'triple_sum' and rows[0] > rows[1]:
            raise ValueError('first two triple rows must be sorted')
        if op == 'pair_diff' and rows[0] > rows[1]:
            raise ValueError('pair rows must be sorted')
        key = (op, tuple(rows), v)
        if key in seen:
            raise ValueError('duplicate feature')
        seen.add(key); out.append((key, float(weight)))
    return out


def feature(C, p, key):
    op, rows, v = key
    if op == 'freq':
        return (C == v).mean(axis=0)
    if op == 'pair_diff':
        return ((C[rows[1]]-C[rows[0]]) % p == v).astype(float)
    return ((C[rows[2]]-C[rows[0]]-C[rows[1]]) % p == v).astype(float)


def catalog(p):
    keys = [('freq', (), v) for v in range(p)]
    keys += [('pair_diff', ij, v) for ij in itertools.combinations(range(ROWS), 2) for v in range(p)]
    for i, j, k in itertools.combinations(range(ROWS), 3):
        for a, b, c in ((i,j,k),(i,k,j),(j,k,i)):
            keys.extend(('triple_sum', (a,b,c), v) for v in range(p))
    return keys


def scores(task, program):
    C = np.array(task['C'], dtype=np.int64)
    s = np.zeros(C.shape[1]); p = task['p']
    for key, weight in parse_program(program, p):
        s += weight * feature(C, p, key)
    return s


def labels(mask):
    return np.array([x == '1' for x in mask])


def auc(s, y):
    d = s[y,None] - s[~y][None,:]
    return float(((d>0)+.5*(d==0)).mean())


def build_program(keys, weights):
    w = np.asarray(weights, dtype=float)
    w = w * min(1., 16./max(1., float(np.max(np.abs(w))))) if len(w) else w
    return {'terms': [{'op': op, 'rows': list(rows), 'value': v, 'weight': float(a)}
                      for (op,rows,v),a in zip(keys,w,strict=True)]}


def discover(public, mode='sparse'):
    """Same public packet as teacher. Fit on support; select widths on calibration."""
    p = public['support'][0]['task']['p']; keys = catalog(p)
    if mode == 'marginal':
        keys = keys[:p]
    rng = rng_for(digest(public)+'sham')
    matrices, ys = [], []
    for ex in public['support']:
        C = np.array(ex['task']['C'], dtype=np.int64)
        y = labels(ex['mask'])
        if mode == 'shuffled':
            perm = list(range(len(y))); rng.shuffle(perm); y = y[perm]
        matrices.append(np.stack([feature(C,p,key) for key in keys],1))
        ys.append(y)
    X,y = np.concatenate(matrices),np.concatenate(ys)
    mean = X.mean(0); sd = X.std(0)+1e-5; Z=(X-mean)/sd
    effect=Z[y].mean(0)-Z[~y].mean(0)
    order=np.argsort(-np.abs(effect),kind='stable')
    # Fit ridge to the binary labels, retaining a small bounded program.
    options=[]
    for width in (0,1,4,8,12):
        inds=order[:min(width,len(keys))]
        A=Z[:,inds]; target=y.astype(float)-y.mean()
        weights=np.linalg.solve(A.T@A+np.eye(len(inds))*4, A.T@target)/sd[inds] if len(inds) else []
        program=build_program([keys[i] for i in inds],weights)
        cal=statistics.mean(auc(scores(ex['task'],program),labels(ex['mask'])) for ex in public['calibration'])
        options.append((cal,-len(inds),program))
    return max(options,key=lambda x:x[:2])[2]


def verify(task, chosen):
    n = len(task['C'][0]); p=task['p']
    if any(type(i) not in (int,np.int64,np.int32) for i in chosen): return False
    chosen = [int(i) for i in chosen]
    return (len(chosen)==len(set(chosen)) and len(chosen)<=task['k'] and all(0<=i<n for i in chosen)
            and all(sum(row[i] for i in chosen)%p==v for row,v in zip(task['C'],task['b'],strict=True)))


def ordered_search(task, order, deadline):
    """Direct top-k then one ordered modular information set, free weights <=2."""
    k=task['k']; p=task['p']; n=len(order)
    top=verify(task,order[:k])
    if top: return True,True
    A=np.column_stack([np.asarray(task['C'],dtype=np.int64)[:,order],task['b']]); r=len(A)
    piv=[]; q=0
    for j in range(n):
        if time.perf_counter_ns()>=deadline: return top,False
        if q==r: break
        ix=np.flatnonzero(A[q:,j])
        if not len(ix): continue
        z=q+int(ix[0]); A[[q,z]]=A[[z,q]]; A[q]=A[q]*pow(int(A[q,j]),-1,p)%p
        f=A[:,j].copy(); f[q]=0; A=(A-f[:,None]*A[q])%p; piv.append(j); q+=1
    free=[j for j in range(n) if j not in piv]
    for w in range(3):
        for combo in itertools.combinations(free,w):
            if time.perf_counter_ns()>=deadline: return top,False
            v=(A[:,-1]-A[:,combo].sum(1))%p
            if np.any(v[q:]) or np.any(v[:q]>1) or int(v[:q].sum())+w>k: continue
            chosen=list(order[np.asarray(piv,dtype=int)[v[:q]==1]])+list(order[list(combo)])
            if verify(task,chosen): return top,True
    return top,False


def evaluate(w, program):
    p=w['support'][0]['task']['p']; terms=parse_program(program,p)
    rows=[]
    for ex in w['query']:
        t=ex['task']; start=time.perf_counter_ns()
        s=scores(t,program); order=np.argsort(-s,kind='stable')
        top,solved=ordered_search(t,order,start+BUDGET_NS); elapsed=time.perf_counter_ns()-start
        rows.append({'task_sha256':digest(t),'top':int(top and elapsed<=BUDGET_NS),
                     'solved':int(solved and elapsed<=BUDGET_NS),'late_valid':int(solved and elapsed>BUDGET_NS),
                     'elapsed_ns':elapsed,'auc':auc(s,labels(ex['mask']))})
    return {'program_sha256':digest(program),'terms':len(terms),'query':rows}


def pilot():
    rows=[]
    for split in ('dev','transfer_mod','transfer_size','transfer_mix'):
        for i in range(10):
            w=world(split,i); public=packet(w); arms={}
            # Fixed arm order; descriptive timing only.
            for mode in ('constant','marginal','sparse','shuffled'):
                start=time.perf_counter_ns()
                prog={'terms':[]} if mode=='constant' else discover(public,mode)
                discovery_ns=time.perf_counter_ns()-start
                arms[mode]={'program':prog,'discovery_ns':discovery_ns,**evaluate(w,prog)}
            rows.append({'root':w['root'],'family':w['family'],'packet_sha256':digest(public),'arms':arms})
    return {'schema':'capspike03-pilot-v1','python':platform.python_version(),'numpy':np.__version__,
            'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rows':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('packet','score','baseline'):
        a=sub.add_parser(cmd); a.add_argument('--split',choices=tuple(SPLITS),required=True); a.add_argument('--world',type=int,required=True)
        if cmd=='score': a.add_argument('--program',required=True)
    sub.add_parser('pilot'); a=p.parse_args()
    if a.cmd=='pilot': result=pilot()
    else:
        w=world(a.split,a.world)
        if a.cmd=='packet': result=packet(w)
        else:
            program=json.loads(Path(a.program).read_text()) if a.cmd=='score' else discover(packet(w))
            result=evaluate(w,program)
            if a.cmd=='baseline': result['program']=program
    print(canonical(result))

if __name__=='__main__': main()
