"""LDT15B: select output-only candidates by description length; audit policy regret."""
import hashlib
import itertools
import json
import math
import random
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch
from neural import Net, Query, TEACHER, random_words, accuracy
from exact import Machine, learn, compile_plan, simulate, separating_word, worlds


def code_bits(n,e,k,a=8):
    # Unary state count, fixed-width start/transitions, binary outputs, mismatch count and positions.
    width=(k-1).bit_length()
    return k+1+(a*k+1)*width+k+math.ceil(math.log2(n+1))+(math.lgamma(n+1)-math.lgamma(e+1)-math.lgamma(n-e+1))/math.log(2)


def disagreement(h,m,pairs):
    counts={(h.start,m.start):1}
    for pair in pairs:
        nxt={}
        for (i,j),v in counts.items():
            for a in pair:
                z=(h.T[i][a],m.T[j][a]);nxt[z]=nxt.get(z,0)+v
        counts=nxt
    return sum(v for (i,j),v in counts.items() if h.Y[i]!=m.Y[j])


def schedules(h,m,pairs,A,c,p,root):
    k=len(pairs);words=[tuple(pair[b] for pair,b in zip(pairs,bits)) for bits in itertools.product(range(2),repeat=k)]
    reward=np.array([A if m.answer(w) else -A for w in words]);depth=[];calls=[];acts=[]
    for w in words:
        t=0;s=h.start;n=0
        while True:
            n+=1;d=p['P'][t][s]
            if not d:break
            for a in w[t:t+d]:s=h.T[s][a]
            t+=d
        depth.append(t);calls.append(n);acts.append(p['M'][t][s]>0)
    depth=np.array(depth);calls=np.array(calls);acts=np.array(acts);base=int((reward*acts-c*depth-calls).sum());shams=[]
    for j in range(4):
        ix=np.random.default_rng(root*13+j).permutation(len(words));d=depth[ix];n=calls[ix]
        a=np.array([p['M'][t][h.state(w[:t])]>0 for w,t in zip(words,d)])
        shams.append(int((reward*a-c*d-n).sum()))
        assert d.sum()==depth.sum() and n.sum()==calls.sum()
    return base,shams


def audit(kind,seed):
    m=Net(kind);m.load_state_dict(torch.load(f'{kind}-{seed}.pt',map_location='cpu',weights_only=True));m.eval();q=Query(m)
    search=[w for L in range(4) for w in itertools.product(range(8),repeat=L)]+random_words(7100,1024,4,12)+random_words(7101,512,13,24)
    sy=q(search);candidates=[]
    def eq(h):
        pred=[h.answer(w) for w in search];candidates.append(h);bad=[w for w,a,b in zip(search,pred,sy) if a!=b]
        return min(bad,key=len) if bad else None
    _,trace=learn(tuple(range(8)),q,eq,state_cap=24,rounds=48)
    # Fresh selection words, no true labels; use only neural model's responses.
    select=random_words(7401,2048,4,12)+random_words(7402,2048,13,24);y=q(select)
    rows=[]
    for h in candidates:
        errors=sum(h.answer(w)!=a for w,a in zip(select,y));rows.append(dict(states=len(h.Y),errors=errors,bits=code_bits(len(y),errors,len(h.Y)),machine=h.dump()))
    if not rows:raise RuntimeError('no closed candidate')
    j=min(range(len(rows)),key=lambda i:rows[i]['bits']);h=candidates[j]
    test=random_words(7501,4096,25,48);test_neural=q(test);pred=[h.answer(w) for w in test];gold=[TEACHER.answer(w) for w in test]
    wr=[]
    for root,pairs,A,c,easy in worlds():
        if easy:continue
        p=compile_plan(h,pairs,A,c);o=compile_plan(TEACHER,pairs,A,c);n=1<<len(pairs)
        v,shams=schedules(h,TEACHER,pairs,A,c,p,root);err=disagreement(h,TEACHER,pairs)
        assert v==round(simulate(h,TEACHER,pairs,A,c,p)['value']*n)
        regret=o['value']-v;bound=2*A*err
        assert 0<=regret<=bound
        wr.append(dict(root=root,n=n,A=A,adaptive=v,fixed=o['fixed'],oracle=o['value'],error=err,regret=regret,bound=bound,shams=shams))
    return dict(kind=kind,seed=seed,candidates=rows,selected=j,states=len(h.Y),equivalent_to_truth=separating_word(TEACHER,h) is None,deep_truth=accuracy(pred,gold),deep_neural=accuracy(pred,test_neural),teacher_deep_truth=accuracy(test_neural,gold),worlds=wr,mean_value=float(np.mean([r['adaptive']/r['n'] for r in wr])),mean_regret=float(np.mean([r['regret']/r['n'] for r in wr])),mean_bound=float(np.mean([r['bound']/r['n'] for r in wr])),mean_task_error=float(np.mean([r['error']/r['n'] for r in wr])))


def preflight(rows):
    # Unit is generator root; 2 seeds shared across roots and not independent units.
    data=[]
    for root in sorted(set(x['root'] for r in rows for x in r['worlds'])):
        w=[x for r in rows for x in r['worlds'] if x['root']==root];effects=[Fraction(x['adaptive']-max(x['fixed'],*x['shams']),x['n']*x['A']) for x in w]
        shams=[Fraction(a-b,x['n']*x['A']) for x in w for a in x['shams'] for b in x['shams']]
        data.append(dict(unit_id=str(root),paired_effect=str(sum(effects)/len(effects)),sham_effects=list(map(str,shams))))
    return dict(schema_version=1,experiment_id='LDT15-MDL-transformer-exploratory',independent_unit='generator root; shared model seeds and offline schedule shams',alpha='1/20',scientific_min_effect='1/20',target_effect='1/10',measurement_resolution='1/10000',sham_quantile='19/20',sham_confidence='19/20',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,pilot=data)


if __name__=='__main__':
    torch.set_num_threads(1);rows=[audit(kind,seed) for kind in ('gru','looped_transformer') for seed in (81,82)];result=dict(evidence='output-only candidate selection with finite noisy equivalence sample; exact regret-bound audit, development only',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows)
    Path('regularize_receipt.json').write_text(json.dumps(result,indent=2)+'\n');Path('preflight_input.json').write_text(json.dumps(preflight([r for r in rows if r['kind']=='looped_transformer']),indent=2)+'\n')
    for r in rows:print({k:r[k] for k in ('kind','seed','states','equivalent_to_truth','deep_truth','deep_neural','teacher_deep_truth','mean_value','mean_regret','mean_bound','mean_task_error')},[(x['states'],round(x['bits'],2)) for x in r['candidates']])
