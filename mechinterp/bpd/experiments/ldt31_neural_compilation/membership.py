"""LDT31B: output-only task verification inside explicit proposal neighborhoods."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import itertools,json,hashlib,time,sys
from pathlib import Path
from collections import deque
import numpy as np
HERE=Path(__file__).resolve().parent
from experiment import panels, exact_words, words, sha, PANELS
from exact import Machine,separating_word
BUDGETS=(0,2,4,8,16,32)

def candidates(T,radius):
    t=np.asarray(T,dtype=np.uint8).reshape(-1);out=[t.copy()]
    for k in range(1,radius+1):
        for ix in itertools.combinations(range(32),k):
            for vals in itertools.product(*[[x for x in range(4) if x!=t[i]] for i in ix]):
                z=t.copy();z[list(ix)]=vals;out.append(z)
    return np.array(out,dtype=np.uint8).reshape(-1,4,8)

def outputs(T,Y,start,x):
    if len(x)==0:return np.empty((len(T),0),dtype=np.uint8)
    ids=np.arange(len(T))[:,None];s=np.full((len(T),len(x)),start,dtype=np.uint8)
    for a in x.T:s=T[ids,s,a]
    return np.asarray(Y,dtype=np.uint8)[s]

def pool(T,Y,start):
    ws=[];ys=[]
    for L in range(5):
        w=list(itertools.product(range(8),repeat=L));x=np.asarray(w,dtype=np.int64).reshape(len(w),L)
        ws.extend(w);ys.append(outputs(T,Y,start,x))
    return ws,np.concatenate(ys,axis=1)

def equivalence_witness(T,Y,start,H):
    if len(H)<2:return None
    a=Machine(T[H[0]],Y,start)
    for h in H[1:]:
        b=Machine(T[h],Y,start);w=separating_word(a,b)
        if w is not None:return tuple(w)
    return None

def one(T,Y,start,w):return int(exact_words(T,np.asarray(Y),start,np.asarray([w],dtype=np.int64).reshape(1,len(w)))[0])

def acquisition(T,Y,start,ws,pred,truth,kind,seed,budget=32):
    H=np.arange(len(T));asked=set();trace=[];snap={0:H.copy()};r=np.random.default_rng(seed);t0=time.perf_counter();select_sec=oracle_sec=0.;symbols=0;equivalent=False
    for i in range(1,budget+1):
        if len(H)==0:break
        t=time.perf_counter()
        if kind=='uniform':
            avail=[j for j in range(len(ws)) if j not in asked];j=int(r.choice(avail));w=ws[j];col=pred[H,j];asked.add(j)
        else:
            counts=pred[H].sum(axis=0,dtype=np.int32);gain=np.minimum(counts,len(H)-counts);gain[list(asked)]=0
            if gain.max()>0:
                choices=np.flatnonzero(gain>0)
                j=int(np.argmax(gain)) if kind=='balanced' else int(r.choice(choices));w=ws[j];col=pred[H,j];asked.add(j)
            else:
                w=equivalence_witness(T,Y,start,H)
                if w is None:equivalent=True;select_sec+=time.perf_counter()-t;break
                col=outputs(T[H],Y,start,np.asarray([w],dtype=np.int64))[...,0]
        select_sec+=time.perf_counter()-t;t=time.perf_counter();y=one(truth,Y,start,w);oracle_sec+=time.perf_counter()-t;symbols+=len(w)
        before=len(H);H=H[col==y];trace.append(dict(query=i,word=list(map(int,w)),reply=y,before=before,after=len(H)));snap[i]=H.copy()
        if kind!='uniform' and len(H)<=1:equivalent=bool(len(H));break
    if len(H) and not equivalent and kind!='uniform':equivalent=equivalence_witness(T,Y,start,H) is None
    return snap,dict(kind=kind,queries=len(trace),symbols=symbols,remaining=len(H),equivalent=equivalent,exhausted=len(H)==0,selection_seconds=select_sec,oracle_seconds=oracle_sec,total_seconds=time.perf_counter()-t0,trace=trace)

def snap_at(snap,b):return snap[max(k for k in snap if k<=b)]

def main():
    r=json.loads((HERE/'receipt.json').read_text());P=panels(4,32);rows=[];outside=[];exact_checks=0
    for a in [x for x in r['rows'] if x['arm']=='none']:
        seed=a['seed'];p=a['proposals'][1];Y=p['Y'];start=p['start'];truth=np.asarray(a['truth']['trans'],dtype=np.int64)
        assert p['Y']==a['truth']['output'] and start==a['truth']['start']
        for rad in (1,2):
            t=time.perf_counter();T=candidates(p['T'],rad);enumerate_sec=time.perf_counter()-t
            assert len(T)==(97 if rad==1 else 4561)
            gold_ids=np.flatnonzero((T==truth).all(axis=(1,2)));assert len(gold_ids)==1
            t=time.perf_counter();ws,pred=pool(T,Y,start);pool_sec=time.perf_counter()-t
            # Exact candidate outputs on a separate, fresh finite panel. No
            # evaluation word used for acquisition selection (pool <=4 or
            # exact candidate-separating witnesses).
            test=[];gold=[];roots=[]
            for fam,rr in P.items():
                for root,x in rr:
                    test.append(outputs(T,Y,start,x));gold.append(exact_words(truth,np.array(Y),start,x));roots.append((fam,root,len(x)))
            test=np.concatenate(test,axis=1);gold=np.concatenate(gold);assert np.array_equal(test[gold_ids[0]],gold);exact_checks+=len(gold)
            arms={}
            for kind in ('uniform','split_random','balanced'):
                snap,receipt=acquisition(T,Y,start,ws,pred,truth,kind,335000+seed+rad)
                panel={}
                for budget in BUDGETS:
                    H=snap_at(snap,budget);assert gold_ids[0] in H
                    a=test[H];lo=a.min(0);hi=a.max(0);cert=lo==hi;assert np.all(lo[cert]==gold[cert]);exact_checks+=int(cert.sum())
                    panel[str(budget)]=dict(remaining=len(H),certified=int(cert.sum()),n=len(gold),queries=min(budget,receipt['queries']))
                receipt['budgets']=panel;arms[kind]=receipt
            rows.append(dict(seed=seed,radius=rad,candidates=len(T),truth_in_family=True,enumeration_seconds=enumerate_sec,pool_seconds=pool_sec,pool_words=len(ws),arms=arms))
            print('membership',seed,rad,{k:(v['queries'],v['remaining'],v['equivalent'],v['budgets']['8']) for k,v in arms.items()},flush=True)
            if rad==1:
                # Fault injection: true machine outside proposal ball (two edits).
                # An empty family forces abstention, but a surviving wrong family
                # can issue incorrect certificates. This is a deliberate
                # contract-violation audit, not evidence for in-contract errors.
                rng=np.random.default_rng(336000+seed)
                for i in range(32):
                    z=np.asarray(p['T'],np.int64).copy().reshape(-1)
                    ix=rng.choice(32,2,replace=False)
                    for j in ix:z[j]=(z[j]+int(rng.integers(1,4)))%4
                    z=z.reshape(4,8);assert not (T==z).all(axis=(1,2)).any()
                    snap,rec=acquisition(T,Y,start,ws,pred,z,'balanced',336900+i)
                    H=snap_at(snap,32);y=np.concatenate([exact_words(z,np.array(Y),start,x) for rr in P.values() for _,x in rr]);ncert=wrong=0
                    if len(H):
                        v=test[H];lo=v.min(0);hi=v.max(0);cert=lo==hi;ncert=int(cert.sum());wrong=int((lo[cert]!=y[cert]).sum())
                    outside.append(dict(seed=seed,case=i,changed_cells=ix.tolist(),truth=z.tolist(),remaining=len(H),queries=rec['queries'],exhausted=rec['exhausted'],certified=ncert,wrong=wrong,n=len(y)))
    out=dict(schema='ldt31-membership/v1',source_sha256=sha(__file__),base_receipt_sha256=sha(HERE/'receipt.json'),pool='all words length 0 through 4, then candidate-vs-candidate exact product BFS if no available split',hypothesis_contract='verified fixed start/output map and true task transition table within declared Hamming ball; membership oracle returns exact reference output, not state or neural label',rows=rows,outside_family=outside,checks=exact_checks,limits='same two checkpoint proposal families, finite synthetic task oracle; no proof that arbitrary neural computation belongs to either ball; no native model causal claim. Query count and token count separate. Outside-family cases deliberately violate the guarantee. Timing excludes evaluation panel construction and independent audits; direct state oracle in A is stronger and cheaper here.')
    (HERE/'membership_receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print('outside',len(outside),sum(q['exhausted'] for q in outside),sum(q['wrong'] for q in outside),sum(q['certified'] for q in outside),flush=True)
if __name__=='__main__':main()
