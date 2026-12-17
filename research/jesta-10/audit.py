"""Post-pilot audit: saturation, dose, and component fixed point evidence."""
import json
import numpy as np
import run as j
r=j.r

def main():
    tr=np.arange(j.R*4).reshape(j.R,4)+26172000
    td,_=r.dataset(tr,False);fit=r.fitbank(td);out={}
    for name,start,shift in [('nominal',26173000,False),('shift',26174000,True)]:
        data,_=r.dataset(np.arange(j.R).reshape(j.R,1)+start,shift)
        ref=j.reference(data,fit);vis=data[6][:,0];kl=ref['kl'];mass=ref['mass']
        weights=ref['info'];post=ref['posterior'];delta=np.abs(weights-post).sum(-1)
        out[name]=dict(visible=int(vis.sum()),blackout=int((~vis).sum()),
            min_visible_kl=float(kl[vis].min()),max_visible_kl=float(kl[vis].max()),
            saturated_visible=int((mass[vis]==1).sum()),max_blackout_kl=float(kl[~vis].max()),
            sum_mass=float(mass.sum()),mean_visible_allocation_l1_difference=float(delta[vis].mean()),
            max_sham_mass_error=max(float(np.abs(ref[a].sum(-1)-mass).max()) for a in ['shuffle0','shuffle1']))
    receipt=json.load(open('receipt.json'));out['delivered']={}
    for group,diag in receipt['diagnostics'].items():
        arms=['always','observed','info','posterior','shuffle0','shuffle1','pooled_gate']
        out['delivered'][group]=dict(max_blackout_residual=max(diag[a]['max_blackout_residual'] for a in arms),
          always_observed_max=diag['audit']['always_observed_max'],mean_cumulative_frobenius={a:float(np.mean(diag[a]['displacement'])) for a in arms})
    print(json.dumps(out,sort_keys=True,separators=(',',':')))
if __name__=='__main__':main()
