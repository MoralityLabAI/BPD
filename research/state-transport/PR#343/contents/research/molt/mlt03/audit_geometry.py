"""Recompute guided geometry error from saved norm/displacement receipts."""
import argparse, json, zipfile
from pathlib import Path
import numpy as np

def audit(paths):
    maxr=maxd=maxgr=maxgd=0.;n_blocks=fallback=0;totals={}
    for p in paths:
        with zipfile.ZipFile(p) as z:
            prefix=next(n.removesuffix('MANIFEST.json') for n in z.namelist() if n.endswith('MANIFEST.json'))
            s=json.loads(z.read(prefix+'SUMMARY.json'));arm=s['arm'];counts={}
            for row in s['roots']:
                d=json.loads(z.read(prefix+f"seed{row['seed']}/details.json"))
                for name,g in d['geometry'].items():
                    maxr=max(maxr,g['max_component_relative_radius_error']);maxd=max(maxd,g['max_component_relative_displacement_error'])
                    if not name.endswith('_guided'):continue
                    counts={k:counts.get(k,0)+v for k,v in g['counts'].items()}
                    n_blocks+=sum(g['counts'].values())-g['counts']['zero_base']
                    fallback+=g['counts']['coherent_fallback']
                    for x in g['geometry']:
                        rn=np.array(x['donor_radius']);ra=np.array(x['graft_radius']);dn=np.array(x['donor_displacement']);da=np.array(x['graft_displacement'])
                        maxgr=max(maxgr,float(np.max(np.abs(ra-rn)/np.maximum(rn,1e-30))))
                        maxgd=max(maxgd,float(np.max(np.abs(da-dn)/np.maximum(dn,1e-30))))
            totals[arm]=counts
    assert max(maxr,maxd,maxgr,maxgd)<=2e-6
    return dict(scope='recomputed from serialized per-component norm and displacement receipts, not independently rerun cache tensors',
        max_recorded_radius_error=maxr,max_recorded_displacement_error=maxd,max_recomputed_guided_radius_error=maxgr,max_recomputed_guided_displacement_error=maxgd,
        guided_blocks=n_blocks,guided_fallback=fallback,guided_counts=totals)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archives',nargs='+',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    s=json.dumps(audit(a.archives),indent=2)+'\n';print(s,end='')
    if a.out:a.out.write_text(s)
