"""Second, adaptive development cohort; select operation directions inside CCA16."""
import pilot as p
import numpy as np
import json
from pathlib import Path
SEED=2026121300
base_frames=p.frames

def frames(a,b,l,shams):
    ma,mb,fs=base_frames(a,b,l,shams)
    pa,pb=fs['cca16'];x=(a-ma)@pa;y=(b-mb)@pb
    def project(labels):
        # Common CCA coordinates, train-only pooled operation centroids.
        z=(p.meanops(p.delta(x),labels)+p.meanops(p.delta(y),labels))/2
        _,_,vt=np.linalg.svd(z,full_matrices=False);u=vt.T[:,:p.R]
        return pa@u,pb@u
    fs.update({'shared_op8':project(l),'shared_sham8a':project(shams[0]),'shared_sham8b':project(shams[1])})
    return ma,mb,fs

def main():
    p.frames=frames
    rows=[p.world(SEED+i) for i in range(p.W)]
    assert all(np.isfinite(v).all() for w in rows for reg in w.values() for v in reg.values())
    assert SEED>=p.SEED+p.W
    rng=np.random.default_rng(43);idx=rng.integers(p.W,size=(4000,p.W))
    def stats(x):
        x=np.asarray(x);return {'mean':x.mean(0).tolist(),'ci95':np.quantile(x[idx].mean(1),[.025,.975],axis=0).tolist()}
    summary={reg:{arm:stats([w[reg][arm] for w in rows]) for arm in rows[0][reg]} for reg in p.REGIMES}
    effects=[w['mixed']['shared_op8'][1]-w['mixed']['cca8'][1] for w in rows]
    effects16=[w['mixed']['shared_op8'][1]-w['mixed']['cca16'][1] for w in rows]
    spec={'schema_version':1,'experiment_id':'BPD-REL-02-refinement','independent_unit':'fresh generator world','alpha':'0.05','scientific_min_effect':'0.08','target_effect':'0.20','measurement_resolution':str(1/(p.M*(p.T-1))),'sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':2,'confirm_units_planned':64,'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':[{'unit_id':str(SEED+i),'paired_effect':str(e),'sham_effects':[str(w['mixed']['shared_sham8a'][1]-w['mixed']['shared_sham8b'][1])]} for i,(w,e) in enumerate(zip(rows,effects))]}
    result={'evidence':'adaptive second synthetic development cohort, no confirmation','seed':SEED,'worlds':p.W,'test_roots':p.M,'metric_order':['terminal_retrieval','completed_operation_accuracy','shared_state_relative_l2'],'primary':stats(effects),'vs_cca16':stats(effects16),'summary':summary,'world_results':rows,'assertions':2}
    d=Path(__file__).parent;(d/'refine_results.json').write_text(json.dumps(result,indent=2)+'\n');(d/'refine_preflight_input.json').write_text(json.dumps(spec,indent=2)+'\n')
    for reg,s in summary.items():
        print(reg);print('\n'.join(f'{k:15s} '+ ' '.join(f'{v:.5f}' for v in a['mean']) for k,a in s.items()))
    print('PRIMARY',result['primary'],'VS16',result['vs_cca16'])
if __name__=='__main__':main()
