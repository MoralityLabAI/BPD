"""Audit complete root receipts; create a blocked-or-development-only EvalMath input."""
import argparse, hashlib, json, math, statistics, subprocess, sys
from pathlib import Path
import numpy as np

ARMS=('pca','tinylora','random','direct','bpd_sparse','linear','uniform','gradient','bpd','shuffled','wrong_task','dense')

def read(p): return json.loads(p.read_text())
def verify(folder):
    cfg=read(folder/'config.json'); roster=read(folder/'roster.json'); lock=read(folder/'fit_lock.json'); summary=read(folder/'summary.json'); roots={}
    assert not summary['confirmation_authorized']
    assert len(set(roster['fit']+roster['dev']))==sum(map(len,roster.values()))
    for split in ('fit','dev'):
        roots[split]=[]
        for rid in roster[split]:
            path=folder/(rid.replace(':','_')+'.json')
            if not path.exists(): continue
            r=read(path); assert r['rid']==rid and set(r['arms'])==set(ARMS)
            for arm,v in r['arms'].items():
                assert abs(v['dose']-.01)<=1e-5 if v['status']=='ok' else v['dose']==0
                for s in ('clean','repair'):
                    a=v[s]; b,c=a['base'],a['after']; assert len(b)==len(c)==a['n']
                    assert a['recovery']==sum(not x and y for x,y in zip(b,c)) and a['corruption']==sum(x and not y for x,y in zip(b,c))
                    assert abs(a['acc']-sum(c)/len(c))<1e-6 and len(a['drift'])==5
            roots[split].append(r)
    for split,rs in roots.items(): assert summary['counts'].get(split,0)==len(rs)
    assert lock['roots']==roster['fit'] and summary['comparator']==lock['comparator']
    assert lock['source_sha256']==hashlib.sha256(Path(__file__).with_name('gym.py').read_bytes()).hexdigest()
    return cfg,roots,summary

def analyze(folder,preflight=None):
    cfg,roots,summary=verify(folder); dev=roots['dev']; comp=summary['comparator']; report={'verified_roots':{k:len(v) for k,v in roots.items()},'verified_arm_rows':sum(len(r['arms']) for rs in roots.values() for r in rs),'engineering_only':cfg['smoke'],'confirmation_authorized':False,'comparison':comp,'sham_95_95':'not calibrated'}
    if not dev or cfg['smoke']:
        report['evalmath']='not run: no scientific development roots'; return report
    comparisons={a:np.array([r['arms']['bpd']['repair']['acc']-r['arms'][a]['repair']['acc'] for r in dev]) for a in dict.fromkeys((comp,'pca','uniform','shuffled'))}; rng=np.random.default_rng(630302); n=len(dev); out={}
    for a,x in comparisons.items():
        pos=int((x>0).sum()); neg=int((x<0).sum()); nonzero=pos+neg; p=min(1.,2*sum(math.comb(nonzero,i) for i in range(min(pos,neg)+1))/2**nonzero); boot=x[rng.integers(0,n,(10000,n))].mean(1)
        out[a]={'mean_pp':100*float(x.mean()),'ci95_pp':(100*np.quantile(boot,[.025,.975])).tolist(),'wins':pos,'losses':neg,'ties':n-nonzero,'p_sign':p}
    running=0.
    for i,a in enumerate(sorted(out,key=lambda a:out[a]['p_sign'])):
        running=max(running,min(1.,(len(out)-i)*out[a]['p_sign'])); out[a]['p_holm']=running
    report['contrasts']=out; report['mean_clean_corruption_pp']=100*statistics.mean(r['arms']['bpd']['clean']['corruption']/r['arms']['bpd']['clean']['n'] for r in dev)
    report['primary_gate']=bool(n==12 and out[comp]['mean_pp']>10 and report['mean_clean_corruption_pp']<=5)
    report['decision']='CALIBRATE_SHAMS' if report['primary_gate'] else 'REDESIGN_OR_PARTIAL'
    spec={'schema_version':1,'experiment_id':'BPD-THETA-03','independent_unit':'independently trained model root, conditional on finite Sudoku family','alpha':'0.05','scientific_min_effect':'0.10','target_effect':'0.15','measurement_resolution':'0.025','sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':len(out),'confirm_units_planned':64,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':False,'pilot':[{'unit_id':r['rid'],'paired_effect':str(float(r['arms']['bpd']['repair']['acc']-r['arms'][comp]['repair']['acc'])),'sham_effects':[str(float(r['arms']['shuffled']['repair']['acc']-r['arms']['uniform']['repair']['acc']))]} for r in dev]}
    # Model roots share a finite board universe; no independent-world or sealed-readout claim.
    path=folder/'evalmath_input.json'; path.write_text(json.dumps(spec,indent=2)+'\n')
    if preflight:
        p=subprocess.run([sys.executable,str(preflight),'--pilot',str(path),'--out',str(folder/'evalmath.json'),'--report','--strict'],check=False); report['evalmath_exit']=p.returncode
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('run',type=Path); ap.add_argument('--preflight',type=Path); args=ap.parse_args(); result=analyze(args.run,args.preflight); print(json.dumps(result,indent=2)); (args.run/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
