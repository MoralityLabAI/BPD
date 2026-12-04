"""Versioned finite-state certificates with frozen LDT17 neural fallback."""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from router import Router, allowed_table, completions, stationary_route, guessed_table, decode, independent_census

PANELS = ('full', 'partial4', 'partial12', 'blocked12', 'masked', 'masked_reset', 'silent_drift', 'versioned_drift')
DEV = ('partial4', 'partial12', 'blocked12', 'masked')
THRESHOLDS = (.5, .55, .6, .65, .7, .75, .8, .85, .9, .95, .975, .99, 1.01)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def generate(panel, root, table, m):
    r = np.random.default_rng(root)
    n, L = 32, int(r.integers(33, 49))
    a = r.integers(0, 8, (n, L))
    if panel == 'blocked12':
        g = L // 4
        a = np.c_[r.integers(0, 4, (n, g)), r.choice([6, 7], (n, L-g))]
    verified = np.ones_like(table, dtype=bool)
    missing = 4 if panel == 'partial4' else 12 if panel in ('partial12', 'blocked12') else 0
    verified.flat[r.choice(table.size, missing, replace=False)] = False
    true, seen, truth_table = a.copy(), a.copy(), table.copy()
    if panel.startswith('masked'):
        for i in range(n):
            ix = r.choice(L-3 if panel == 'masked_reset' else L, size=int(r.integers(1, 5)), replace=False)
            seen[i, ix] = 8
        if panel == 'masked_reset':
            true[:, -3:] = seen[:, -3:] = np.c_[np.zeros(n, int), np.ones(n, int), r.choice([4, 5], n)]
    if panel.endswith('drift'):
        truth_table[:, [0, 1]] = truth_table[:, [1, 0]]
        truth_table[:, [4, 5]] = truth_table[:, [5, 4]]
    y = decode(truth_table, true, m.Y, m.start)
    allowed = allowed_table(table, verified, extra=1)
    router = Router(allowed, m.Y, m.start)
    p, strict = router.route(seen), router.route(seen, 'strict')
    guess = decode(guessed_table(allowed), seen, m.Y, m.start)
    ex = None
    if panel == 'partial4':
        ts = completions(allowed[:, :8]); assert len(ts) == 256
        ex = stationary_route(ts, seen, m.Y, m.start)
        assert np.all((p < 0) | (ex == p))
    if not panel.endswith('drift'):
        assert np.all((p < 0) | (p == y))
        assert np.all((strict < 0) | (strict == p))
        if ex is not None:
            assert np.all((ex < 0) | (ex == y))
    # No native embedding for masked symbol: identity proxy for neural fallback only.
    return dict(root=root, panel=panel, seen=seen, proxy=np.where(seen == 8, 3, seen), gold=y,
                p=p, strict=strict, exact=ex, guess=guess, router=router,
                version_ok=panel != 'versioned_drift', verified=verified.tolist(), true_words=true.tolist())


@torch.inference_mode()
def neural(model, table, start, x):
    if not len(x):
        return np.empty(0, int), np.empty(0)
    z = model(torch.from_numpy(x), 'none', table, start)[0][:, -1].sigmoid().numpy()
    return (z > .5).astype(int), np.maximum(z, 1-z)


def metric(pred, y):
    keep = pred >= 0
    return dict(n=len(y), answered=int(keep.sum()), correct=int(((pred == y) & keep).sum()), errors=int(((pred != y) & keep).sum()))


def hybrid(p, n):
    return np.where(p >= 0, p, n)


def calibrate(rows):
    c = np.concatenate([r['confidence'][r['p'] < 0] for r in rows])
    y = np.concatenate([(r['neural'] == r['gold'])[r['p'] < 0] for r in rows])
    candidates = []
    for t in THRESHOLDS:
        a = c >= t; n = int(a.sum()); e = int((a & ~y).sum())
        candidates.append(dict(threshold=t, n=n, errors=e, risk=e/n if n else None))
    eligible = [x for x in candidates if x['n'] >= 100 and x['risk'] <= .15]
    best = max(eligible, key=lambda x: (x['n'], -x['threshold'])) if eligible else candidates[-1]
    return dict(threshold=best['threshold'], unresolved=len(c), candidates=candidates, target_empirical_risk=.15, minimum_accepted=100)


def evaluate(r, threshold):
    y,p,n,c = (r[k] for k in ('gold','p','neural','confidence'))
    strict, ex, guess, valid = (r[k] for k in ('strict','exact','guess','version_ok'))
    fallback = np.where(c >= threshold, n, -1)
    quarantine = np.full_like(p, -1)
    arms = dict(neural=n, guess=guess, strict=strict, support=p, strict_hybrid=hybrid(strict,n),
                hybrid=hybrid(p,n) if valid else quarantine, selective=hybrid(p,fallback) if valid else quarantine,
                certified_versioned=p if valid else quarantine, stale_hybrid=hybrid(p,n))
    if ex is not None:
        arms.update(stationary=ex, stationary_hybrid=hybrid(ex,n))
    for j in (1,7,13):
        arms[f'route_sham{j}'] = np.where(np.roll(p >= 0,j),guess,n)
    return dict(root=r['root'], panel=r['panel'], n=len(y), version_ok=valid,
                recovered_certainty=int(((p>=0)&(strict<0)).sum()),
                recovered=int(((p>=0)&(p==y)&(n!=y)).sum()), corrupted=int(((p>=0)&(p!=y)&(n==y)).sum()),
                fallback_requests=int((p<0).sum()) if valid else 0,
                arms={k:metric(v,y) for k,v in arms.items()},
                fallback=metric(np.where(p<0,n,-1),y), accepted_fallback=metric(np.where(p<0,fallback,-1),y),
                words=r['seen'].tolist(),true_words=r['true_words'],verified=r['verified'],gold=y.tolist(),
                predictions={k:v.tolist() for k,v in arms.items()},confidence=c.tolist())


def aggregate(rows):
    out = {}
    for a in rows[0]['arms']:
        m = {k:sum(r['arms'][a][k] for r in rows) for k in ('n','answered','correct','errors')}
        out[a] = {**m,'coverage':m['answered']/m['n'],'accuracy_among_answered':m['correct']/m['answered'] if m['answered'] else None,'correct_per_input':m['correct']/m['n']}
    return dict(arms=out, **{k:sum(r[k] for r in rows) for k in ('recovered_certainty','recovered','corrupted','fallback_requests')},
                fallback={k:sum(r['fallback'][k] for r in rows) for k in ('answered','correct','errors')},
                accepted_fallback={k:sum(r['accepted_fallback'][k] for r in rows) for k in ('answered','correct','errors')})


@torch.inference_mode()
def timing(model,table,start,rs):
    rows=[]
    for r in rs:
        for bs in (1,32):
            for mode in ('neural','hybrid'):
                def run():
                    pred=[];calls=0
                    for i in range(0,len(r['seen']),bs):
                        x,proxy=r['seen'][i:i+bs],r['proxy'][i:i+bs]
                        if mode=='neural':p=neural(model,table,start,proxy)[0];calls+=len(x)
                        else:
                            p=r['router'].route(x);u=p<0;calls+=int(u.sum());p[u]=neural(model,table,start,proxy[u])[0]
                        pred.extend(p.tolist())
                    return np.array(pred),calls
                want=r['neural'] if mode=='neural' else hybrid(r['p'],r['neural'])
                p,c=run();assert np.array_equal(p,want)
                ts=[]
                for _ in range(3):
                    t=time.perf_counter_ns();p,c=run();ts.append((time.perf_counter_ns()-t)/1000/len(p))
                rows.append(dict(root=r['root'],panel=r['panel'],batch=bs,mode=mode,us_per_word=float(np.median(ts)),neural_words=c,n=len(p)))
    return rows


def preflight(rows):
    pilot=[]
    for root in sorted({r['root'] for r in rows}):
        q=[r for r in rows if r['root']==root];effects=[];shams=[]
        for r in q:
            a=r['arms'];n=r['n'];s=[a[f'route_sham{j}']['correct'] for j in (1,7,13)]
            effects.append(Fraction(a['hybrid']['correct']-max(a['neural']['correct'],*s),n))
            shams.extend(Fraction(x-y,n) for i,x in enumerate(s) for y in s[:i])
        pilot.append(dict(unit_id=str(root),paired_effect=str(sum(effects)/len(effects)),sham_effects=list(map(str,shams))))
    return dict(schema_version=1,experiment_id='LDT18-routing-development-only',independent_unit='synthetic generated root; shared task and checkpoints; model independence not established',alpha='1/20',scientific_min_effect='1/20',target_effect='1/10',measurement_resolution='1/32',sham_quantile='19/20',sham_confidence='19/20',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,pilot=pilot)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--prior',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    prior=a.prior.resolve();sys.path.insert(0,str(prior/'prior/ldt15'));from neural import Net,TEACHER;from exact import Machine,separating_word
    spec=importlib.util.spec_from_file_location('ldt17_experiment',prior/'experiment.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);Feedback=module.Feedback
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rec=json.loads((prior/'run/receipt.json').read_text());runs=[];census=independent_census()
    for seed in (81,82):
        row=next(r for r in rec['rows'] if r['seed']==seed);m=Machine(**row['machine']);assert separating_word(m,TEACHER) is None
        base=torch.load(prior/f'prior/ldt16/state/{seed}-state.pt',map_location='cpu',weights_only=True);ckpath=prior/f'run/{seed}-none.pt';ck=torch.load(ckpath,map_location='cpu',weights_only=True)
        model=Feedback(Net,base);model.load_state_dict(ck['model']);model.eval();table=ck['table'];T=table.numpy().T;assert np.array_equal(T,np.array(m.T))
        def build(panel,root):
            r=generate(panel,root,T,m);r['neural'],r['confidence']=neural(model,table,m.start,r['proxy']);return r
        dev=[build(panel,300000+1000*i+j) for i,panel in enumerate(DEV) for j in range(64)];cal=calibrate(dev);print('calibration',seed,cal['threshold'],flush=True)
        dev_scored=[evaluate(r,cal['threshold']) for r in dev];panels={};times=[]
        for i,panel in enumerate(PANELS):
            rs=[build(panel,400000+1000*i+j) for j in range(64)];p=[evaluate(r,cal['threshold']) for r in rs];panels[panel]=p
            if panel in ('full','partial4','partial12','masked_reset'):times+=timing(model,table,m.start,rs[:4])
            print(seed,panel,{k:round(v['correct_per_input'],4) for k,v in aggregate(p)['arms'].items() if k in ('neural','strict','support','stationary','hybrid','selective','guess')},flush=True)
        runs.append(dict(seed=seed,checkpoint_sha256=sha(ckpath),machine=m.dump(),calibration=cal,dev=dev_scored,panels=panels,timing=times))
    summary={p:aggregate([r for run in runs for r in run['panels'][p]]) for p in PANELS};timing_summary=[]
    for p in ('full','partial4','partial12','masked_reset'):
        for bs in (1,32):
            v={arm:[r['us_per_word'] for run in runs for r in run['timing'] if r['panel']==p and r['batch']==bs and r['mode']==arm] for arm in ('neural','hybrid')}
            timing_summary.append(dict(panel=p,batch=bs,neural_us=float(np.mean(v['neural'])),hybrid_us=float(np.mean(v['hybrid'])),speedup=float(np.mean(v['neural'])/np.mean(v['hybrid']))))
    result=dict(evidence='exact finite certification + frozen synthetic neural fallback pilot; no native BPD mechanism claim',census=census,source_sha256={x:sha(Path(__file__).with_name(x)) for x in ('experiment.py','router.py')},prior_receipt_sha256=sha(prior/'run/receipt.json'),summary=summary,timing=timing_summary,runs=runs,limitations='trusted cells verified against finite reference; masks synthetic; version metadata external; unknown symbols map to identity proxy for fallback only; calibration empirical; shared model roots; timing excludes loading and compilation')
    (a.out/'receipt.json').write_text(json.dumps(result,separators=(',',':'))+'\n');(a.out/'summary.json').write_text(json.dumps({k:v for k,v in result.items() if k!='runs'},indent=2)+'\n');(a.out/'preflight_input.json').write_text(json.dumps(preflight([r for run in runs for r in run['dev'] if r['panel']=='partial12']),indent=2)+'\n')

if __name__=='__main__':main()
