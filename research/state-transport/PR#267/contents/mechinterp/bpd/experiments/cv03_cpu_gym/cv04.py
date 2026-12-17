"""CV-04: frozen, root-prior shrinkage allocation on fresh procedural panels.
Uses unchanged CV-03 gym; no model checkpoint or confirmation evidence.
"""
import gym as g  # enforces CPU, 2 GiB RLIMIT_AS, single BLAS thread
import argparse, hashlib, json, math, time, resource
from pathlib import Path
from collections import Counter
import numpy as np
from spiral_ln.evaluation_cv02 import Planner, coefficients

ROOT='ADD_FRESH_ROOTS'
STOP='PILOT_ONLY'
GRID=(0., .25, .5, .75, .9, 1.)
# Independent generator namespaces; not used by CV-03.
SEEDS={'standard':20261209, 'fit_stress':20261210}
DEV_SHA='1292a1b6b304b28daf179cf3d44fa7ef1b77d92ffd76f4ebd77b640406d5715d'
ORIGINAL_FIT=g.fit


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def choose(decision, base, diffs, shrink):
    """Preserve prior evidence gate; shrink total baseline variance toward root-only.
    This is a design prior, not a fitted significance test.
    """
    if not 0<=shrink<=1: raise ValueError('invalid shrinkage')
    if decision['decision'] not in g.ACTIONS: return STOP, {}
    v=np.asarray(decision['components'],float); base=np.asarray(base,float)
    if v.shape!=(6,) or not np.isfinite(v).all() or (v<0).any() or base[0]<=0: raise ValueError('invalid variance')
    prior=np.zeros(6); prior[0]=float(base@v)/base[0]
    reg=(1-shrink)*v+shrink*prior
    gains={a:float(np.asarray(d)@reg) for a,d in diffs.items()}
    if set(gains)!=set(g.ACTIONS) or not all(math.isfinite(x) for x in gains.values()): raise ValueError('invalid candidates')
    if max(gains.values())<=0: return STOP,gains
    # Conservative tie-break toward independent roots.
    best=max(gains,key=lambda a:(gains[a],a==ROOT,a))
    return best,gains


def from_record(record):
    train=record['pilot_train']; manifests=record['candidate_manifests']
    keysets={a:set(map(tuple,m['keys'])) for a,m in manifests.items()}
    base=sorted(set.intersection(*keysets.values()))
    b=np.array(coefficients(base,train,'root'),float)
    d={a:(b-np.array(coefficients(sorted(keysets[a]),m['train'],'root'),float))/140 for a,m in manifests.items()}
    return b,d


def bootstrap_difference(x, seed=20261211, replicates=20000):
    x=np.asarray(x,float); i=np.random.default_rng(seed).integers(len(x),size=(replicates,len(x)))
    return [float(z) for z in np.quantile(x[i].mean(axis=1),[.025,.975])]


def calibrate(path):
    if sha(path)!=DEV_SHA: raise ValueError('CV-03 receipt hash mismatch')
    records=json.loads(Path(path).read_text())['records']
    if [r['panel'] for r in records]!=list(range(64)): raise ValueError('wrong development panels')
    designs=[from_record(r) for r in records]; fixed=np.array([r['policies'][ROOT]['delta']**2 for r in records]); grid=[]
    # Require at least 8 overrides and an upper paired bootstrap bound <= 0.
    # These are conservative engineering heuristics selected on development,
    # not simultaneous inferential guarantees; evaluate once on new panels.
    for lam in GRID:
        actions=[choose(r['decision'],*design,lam)[0] for r,design in zip(records,designs)]
        values=np.array([r['policies'][a]['delta']**2 for r,a in zip(records,actions)])
        diff=values-fixed; ci=bootstrap_difference(diff)
        overrides=sum(a in g.ACTIONS and a!=ROOT for a in actions)
        grid.append({'shrink':lam,'mse':float(values.mean()),'difference_vs_fresh':float(diff.mean()),'ci':ci,'overrides':overrides,'counts':dict(Counter(actions)),'eligible':overrides>=8 and ci[1]<=0})
    eligible=[r for r in grid if r['eligible']]
    selected=min(eligible,key=lambda r:(r['mse'],-r['shrink']))['shrink'] if eligible else 1.
    return {'schema':'BPD/CV-04/frozen/v1','development_sha256':DEV_SHA,'development_panels':64,'grid':grid,'selected_shrink':selected,'secondary_shrink':.5,'seeds':SEEDS,'standard_panels':48,'stress_panels':16,'reference_roots':512,'budget_units':140,'selection_rule':'minimum MSE among candidates with >=8 overrides and paired bootstrap upper bound <=0 vs fresh; otherwise pure root prior','stress':'one update; matched initialization sd 0.8 instead of 0.12; paired intervention/sham; same dose','gate':'original CV-02 pilot gate, no confirmation'}


def stress_fit(worlds,seed):
    # Deliberate fit-instability stress: both matched arms use same weaker budget.
    rng=np.random.default_rng(seed); n=len(worlds)
    target=np.array([((r['clean']-r['corrupt'])*r['cue'][:,None]).mean(axis=0) for r in worlds])
    signs=np.ones(n); signs[:n//2]=-1; rng.shuffle(signs)
    a,b=rng.normal(0,.8,(2,g.D)); ix=rng.integers(n,size=4)
    a+=.35*(target[ix].mean(axis=0)-a); b+=.35*((target[ix]*signs[ix,None]).mean(axis=0)-b)
    return g.unit(a),g.unit(b)


class FrozenPlanner(Planner):
    frozen=None
    def decide(self,y,floor=0.):
        baseline=super().decide(y,floor)
        selected,gains=choose(baseline,self.base,self.diffs,self.frozen['selected_shrink'])
        secondary,secondary_gains=choose(baseline,self.base,self.diffs,self.frozen['secondary_shrink'])
        # Keep raw decision and all choices before any extension/reference score.
        return {**baseline,'decision':selected,'cv02_decision':baseline['decision'],'cv04_gains':gains,'secondary_decision':secondary,'secondary_gains':secondary_gains}


def analyze(records, seed):
    # Fixed comparators observe the same initial gate; spending zero on a failed
    # pilot is common to all policies. Report allocation-only conditional results too.
    def action(r,a): return a if r['decision']['cv02_decision'] in g.ACTIONS else STOP
    def fixed(r,a): return r['policies'][action(r,a)]['delta']**2
    def chosen(r,k): return r['policies'].get(r['decision'][k],r['policies'][STOP])['delta']**2
    cols={STOP:[r['policies'][STOP]['delta']**2 for r in records],**{a:[fixed(r,a) for r in records] for a in g.ACTIONS},'CV02':[chosen(r,'cv02_decision') for r in records],'CV04':[chosen(r,'decision') for r in records],'SHRINK_0.5':[chosen(r,'secondary_decision') for r in records]}
    fresh=np.array(cols[ROOT]); pilot=np.array(cols[STOP]); counts={k:dict(Counter(r['decision'][k] for r in records)) for k in ('cv02_decision','decision','secondary_decision')}
    idx=np.random.default_rng(seed).integers(len(records),size=(20000,len(records)))
    bp=pilot[idx].mean(axis=1); bf=fresh[idx].mean(axis=1)
    metrics={}
    for k,values in cols.items():
        x=np.asarray(values); b=x[idx].mean(axis=1)
        metrics[k]={'mse':float(x.mean()),'reduction_vs_pilot':float(1-x.mean()/pilot.mean()),'difference_vs_fresh':float((x-fresh).mean()),'difference_vs_fresh_ci':np.quantile(b-bf,[.025,.975]).tolist(),'reduction_ci':np.quantile(1-b/bp,[.025,.975]).tolist()}
    return {'panels':len(records),'gate_pass':sum(r['decision']['cv02_decision'] in g.ACTIONS for r in records),'counts':counts,'metrics':metrics}


def run(frozen_path,out):
    frozen=json.loads(Path(frozen_path).read_text()); assert frozen['schema']=='BPD/CV-04/frozen/v1' and frozen['seeds']==SEEDS
    FrozenPlanner.frozen=frozen; g.Planner=FrozenPlanner
    start=time.process_time(); records={}
    for regime,seed in SEEDS.items():
        g.SEED=seed; g.fit=ORIGINAL_FIT if regime=='standard' else stress_fit
        rows=[]; n=frozen['standard_panels'] if regime=='standard' else frozen['stress_panels']
        for i in range(n):
            r=g.panel_run(i,frozen['reference_roots']); rows.append(r)
            if (i+1)%8==0: print(regime,i+1,'/',n,flush=True)
        records[regime]=rows
    summary={regime:analyze(rows,20261212+i) for i,(regime,rows) in enumerate(records.items())}
    data={'schema':'BPD/CV-04/v1','evidence':'procedural_development_only','frozen_sha256':sha(frozen_path),'source_sha256':{p:sha(Path(__file__).parent/p) for p in ['cv04.py','gym.py','spiral_ln/evaluation_cv.py','spiral_ln/evaluation_cv02.py']},'summary':summary,'resource':{'cpu_seconds':time.process_time()-start,'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'address_space_cap_bytes':g.CAP},'records':records}
    Path(out).write_text(json.dumps(data,sort_keys=True,indent=2)+'\n'); print(json.dumps({k:v for k,v in data.items() if k!='records'},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    c=sub.add_parser('freeze'); c.add_argument('--dev',required=True);c.add_argument('--out',required=True)
    r=sub.add_parser('run'); r.add_argument('--frozen',required=True);r.add_argument('--out',required=True)
    args=p.parse_args()
    if args.cmd=='freeze': Path(args.out).write_text(json.dumps(calibrate(args.dev),indent=2,sort_keys=True)+'\n')
    else: run(args.frozen,args.out)
if __name__=='__main__':main()
