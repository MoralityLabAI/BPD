"""LDT14B: exact four-state model-based planner from recovered transitions.
No learned head, no oracle truth table in compilation. Dyadic integer arithmetic.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from experiment import H, HEAD, TABLE, SPLITS, world, Automaton, planning


def compile_plan(table, ops, g, A, c, adaptive=True):
    # State = 2*gate + tail. All value numerators at depth t use denominator
    # 2**(k-t+1); one half-unit head charge is exact at every depth.
    k=len(ops);nxt=[]
    for t,o in enumerate(ops):
        row=[]
        for z in range(4):
            a,b=divmod(z,2)
            row.append(tuple(2*int(table[o,a,x])+b if t<g else 2*a+int(table[o,b,x]) for x in (0,1)))
        nxt.append(row)
    return nxt


def plan(table, ops, g, A, c, easy, adaptive=True):
    k=len(ops);nxt=compile_plan(table,ops,g,A,c,adaptive)
    terminal=[A if (b if a else easy) else -A for a in range(2) for b in range(2)]
    M=[[0]*4 for _ in range(k+1)];M[k]=[2*u for u in terminal]
    for t in range(k-1,-1,-1):
        M[t]=[M[t+1][i]+M[t+1][j] for i,j in nxt[t]]
    S=[[max(0,x) for x in row] for row in M]
    # Fixed-depth oracle computed on the same learned model, no full state enumeration.
    counts=[1,0,0,0];fixed=[]
    for t in range(k+1):
        fixed.append(sum(a*b for a,b in zip(counts,S[t]))-(2*c*t+1)*(1<<k))
        if t<k:
            q=[0]*4
            for z,(i,j) in enumerate(nxt[t]):q[i]+=counts[z];q[j]+=counts[z]
            counts=q
    fixed_depth=max(range(k+1),key=fixed.__getitem__)
    if not adaptive:return dict(nxt=nxt,M=M,depth=fixed_depth,value=fixed[fixed_depth]/(1<<(k+1)))
    V=[[0]*4 for _ in range(k+1)];policy=[[0]*4 for _ in range(k+1)]
    V[k]=[x-1 for x in S[k]]
    for t in range(k-1,-1,-1):
        scale=1<<(k-t+1);best=S[t].copy();choices=[0]*4
        # Unique clipped horizons; tie order matches full oracle.
        for d in dict.fromkeys(min(h,k-t) for h in H):
            val=V[t+d].copy()
            for j in range(t+d-1,t-1,-1):val=[val[a]+val[b] for a,b in nxt[j]]
            for z in range(4):
                cand=val[z]-d*c*scale
                if cand>best[z]:best[z]=cand;choices[z]=d
        V[t]=[x-scale//2 for x in best];policy[t]=choices
    return dict(nxt=nxt,M=M,V=V,policy=policy,depth=fixed_depth,value=V[0][0]/(1<<(k+1)))


def rollout(p,ids,k,c,gain,adaptive):
    nxt,M=p['nxt'],p['M'];steps=calls=reward=0
    for id in ids:
        z=t=0
        if not adaptive:
            for t in range(p['depth']):z=nxt[t][z][(int(id)>>(k-t-1))&1]
            t=p['depth'];calls+=1
        else:
            while True:
                calls+=1;d=p['policy'][t][z]
                if not d:break
                for _ in range(d):z=nxt[t][z][(int(id)>>(k-t-1))&1];t+=1
        reward+=int(gain[id])*(M[t][z]>0);steps+=t
    n=len(ids)
    return dict(net=(reward-c*steps-HEAD*calls)/n,loops=steps/n,heads=calls/n)


def verify(w,table,p):
    # Independent reference: full prefix-tree Bellman from experiment.py.
    k=w['k'];count=0
    for t in range(k+1):
        states=2*w['gs'][t]+w['ts'][t];scale=1<<(k-t+1)
        assert np.array_equal(np.array(p['M'][t])[states],w['means'][t]*scale)
        assert np.array_equal(np.array(p['V'][t])[states],w['V'][t]*scale)
        count+=len(states)
    assert p['depth']==int(w['fixed'].argmax())
    z=rollout(p,np.arange(w['n']),k,w['c'],w['gain'],True)
    assert z['net']==w['V'][0][0]==p['value']
    f=rollout(p,np.arange(w['n']),k,w['c'],w['gain'],False)
    assert f['net']==w['fixed'].max()
    return z,f,count


def timing(w,table,adaptive,rng):
    ids=rng.integers(w['n'],size=128);times=[];build=[];r=None
    for _ in range(5):
        t=time.perf_counter_ns();p=plan(table,w['ops'],w['g'],w['A'],w['c'],w['easy'],adaptive);build.append((time.perf_counter_ns()-t)/1e3)
        t=time.perf_counter_ns();r=rollout(p,ids,w['k'],w['c'],w['gain'],adaptive);times.append((time.perf_counter_ns()-t)/1e3/len(ids))
    return dict(compile_us=float(np.median(build)),rollout_us=float(np.median(times)),**r)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True);a=ap.parse_args();torch.set_num_threads(1)
    base=json.loads((a.run/'receipt.json').read_text());rows=[];timings=[]
    for seed in base['seeds']:
        model=Automaton();model.load_state_dict(torch.load(a.run/f'models-{seed}.pt',map_location='cpu',weights_only=True)['automaton']);table=model.hard_table()
        assert np.array_equal(table,TABLE)
        for s in ('dev','depth','grammar'):
            for j,root in enumerate(SPLITS[s]):
                w=world(root,s);p=plan(table,w['ops'],w['g'],w['A'],w['c'],w['easy']);z,f,count=verify(w,table,p)
                rows.append(dict(seed=seed,split=s,root=root,scale=w['A'],checks=count,adaptive=z,fixed=f,compiled_state_slots=4*(w['k']+1),prefix_nodes=2*w['n']-1))
                if s=='grammar' and j<16:
                    timings.append(dict(seed=seed,root=root,adaptive=timing(w,table,True,np.random.default_rng(root+seed)),fixed=timing(w,table,False,np.random.default_rng(root+seed))))
            print('verified',seed,s,flush=True)
    def avg(group):return {key:float(np.mean([r[key] for r in group])) for key in group[0]}
    summary={s:{'adaptive':avg([r['adaptive'] for r in rows if r['split']==s]),'fixed':avg([r['fixed'] for r in rows if r['split']==s]),'checks':sum(r['checks'] for r in rows if r['split']==s),'max_compression':max(r['prefix_nodes']/r['compiled_state_slots'] for r in rows if r['split']==s),'mean_slots':float(np.mean([r['compiled_state_slots'] for r in rows if r['split']==s])),'mean_prefix_nodes':float(np.mean([r['prefix_nodes'] for r in rows if r['split']==s]))} for s in ('dev','depth','grammar')}
    result=dict(evidence='exact finite verification on learned transition tables; no native BPD checkpoint',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),base_source_sha256=base['source_sha256'],summary=summary,timing={a:avg([r[a] for r in timings]) for a in ('adaptive','fixed')},rows=rows,timing_rows=timings)
    (a.run/'planner_receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k] for k in ('summary','timing')},indent=2))

if __name__=='__main__':main()
