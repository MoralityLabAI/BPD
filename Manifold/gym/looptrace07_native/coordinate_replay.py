"""LT-07N checkpoint-free replay of local-write-normalized response spectra."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def tensor_sha(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def norm(a): return float(np.linalg.norm(a.ravel()))
def gram(a):
    z=a.reshape(len(a),-1)
    return z@z.T
def participation(e):
    e=np.maximum(e,0); return float(e.sum()**2/(e@e)) if e@e>0 else 0.
def spectrum(local,state,logits):
    l,g,h=gram(local),gram(state),gram(logits)
    e,v=np.linalg.eigh(l)
    keep=e>max(float(e[-1])*1e-12,1e-24)
    null=v[:,~keep]; retained=v[:,keep]
    leak=float(np.trace(null.T@g@null)/np.trace(g)) if np.trace(g)>0 else 0.
    def eig(a): return np.linalg.eigvalsh((a+a.T)/2).clip(0)[::-1]
    result={'local_rank':int(keep.sum()),'local_singular_values':np.sqrt(e.clip(0))[::-1].tolist(),
      'state_singular_values':np.sqrt(eig(g)).tolist(),'logit_singular_values':np.sqrt(eig(h)).tolist(),
      'state_participation_rank':participation(eig(g)),'logit_participation_rank':participation(eig(h)),
      'discarded_local_direction_state_energy_fraction':max(0.,leak),
      'local_gram':l.tolist(),'state_gram':g.tolist(),'centered_logit_gram':h.tolist(),
      'state_gain_singular_values':[],'centered_logit_gain_singular_values':[]}
    if keep.any():
        whitener=retained/np.sqrt(e[keep])[None,:]
        result['state_gain_singular_values']=np.sqrt(eig(whitener.T@g@whitener)).tolist()
        result['centered_logit_gain_singular_values']=np.sqrt(eig(whitener.T@h@whitener)).tolist()
    return result

def selftest():
    local=np.array([[1.,0.,0.],[0.,2.,0.],[0.,0.,3.]])
    state=np.array([[2.,0.,0.],[0.,6.,0.],[0.,0.,12.]])
    logits=state[:,:2]
    q=spectrum(local,state,logits)
    np.testing.assert_allclose(q['state_gain_singular_values'],[4,3,2])
    mix=np.array([[2.,1.,0.],[0.,1.,-1.],[1.,0.,1.]])
    q2=spectrum(mix@local,mix@state,mix@logits)
    np.testing.assert_allclose(q2['state_gain_singular_values'],[4,3,2],rtol=1e-12)
    local[2]=0
    q3=spectrum(local,state,logits)
    assert q3['local_rank']==2 and q3['discarded_local_direction_state_energy_fraction']>.7
    return True

def closure(persistent,pulses):
    total=sum(norm(z) for z in pulses); err=norm(persistent-pulses.sum(0))
    return {'absolute_error':err,'relative_to_sum_norms':err/max(total,1e-30),
      'relative_to_persistent':err/max(norm(persistent),1e-30),'sum_pulse_norms':total}

def main():
    p=argparse.ArgumentParser();p.add_argument('--atlas',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--require-complete',action='store_true');a=p.parse_args()
    assert selftest()
    frame_path=a.atlas/'frame.npz'; f=json.loads((a.atlas/'frame.json').read_text())
    assert sha(frame_path)==f['arrays_sha256']
    identity=f['identity']; roles=identity['roles']; n=f['frame']['effective_weight_dimension']
    with np.load(frame_path,allow_pickle=False) as z:
        basis=z['basis']; reference=z['reference']; coeff=z['coefficients']
    assert n==len(basis)==len(coeff) and tensor_sha(basis)==identity['frame_tensor_sha256']
    assert tensor_sha(reference)==identity['delta_sha256']
    b=basis.astype(np.float64).reshape(n,-1)
    scale=f['frame']['physical_norm_per_direction']
    np.testing.assert_allclose(b@b.T/scale**2,np.eye(n),rtol=2e-6,atol=2e-6)
    reconstruction=coeff@b
    assert norm(reconstruction-reference.ravel())/norm(reference)<2e-6
    dirs=list(range(n)); visits=list(range(len(roles)))+['persistent']
    expected={f'c{k:02d}_'+('persistent' if v=='persistent' else f'v{v:02d}'):(k,v) for k in dirs for v in visits}
    expected['fitted_persistent']=('fitted','persistent')
    rows={}; arrays={}
    for path in sorted(a.atlas.glob('*/receipt.json')):
        r=json.loads(path.read_text()); name=r['arm']; k,v=expected[name]
        assert name==path.parent.name and name not in rows
        assert r['identity']==identity and r['frame_sha256']==f['arrays_sha256']
        assert r['direction']==k and r['visit']==v
        assert r['direction_sha256']==tensor_sha(reference if k=='fitted' else basis[k])
        assert r['report']['active_visits']==(list(range(len(roles))) if v=='persistent' else [v])
        z=path.parent/'responses.npz'; assert sha(z)==r['arrays_sha256']
        with np.load(z,allow_pickle=False) as d:
            assert set(d.files)=={'local','jvp','fd','logit_jvp'}
            assert all(np.isfinite(d[x]).all() for x in d.files)
            arrays[name]={x:d[x].astype(np.float64) for x in d.files}
        x=arrays[name]; rec=r['report']
        for field,key in [('local_clean_write_l2','local'),('terminal_jvp_l2','jvp'),('centered_logit_jvp_l2','logit_jvp'),('fd_l2','fd')]:
            assert np.isclose(rec[field],norm(x[key]),rtol=2e-6,atol=1e-8)
        assert np.isclose(rec['fd_abs_error'],norm(x['fd']-x['jvp']),rtol=2e-6,atol=1e-8)
        assert rec['zero_terminal_exact']
        assert rec['delivery_pass']==all(c['pass'] for c in rec['plus_calls']+rec['minus_calls'])
        rows[name]=rec
    missing=sorted(set(expected)-set(rows)); failed=sorted(k for k,r in rows.items() if not r['delivery_pass'])
    result={'identity':identity,'frame':f['frame'],'expected_arms':len(expected),'received_arms':len(rows),
      'missing_arms':missing,'failed_delivery_arms':failed,'spectra':{},'closure':{},'reports':rows}
    if not missing and not failed:
        for v in visits:
            tag='persistent' if v=='persistent' else f'v{v:02d}'
            z=[arrays[f'c{k:02d}_{tag}'] for k in dirs]
            result['spectra'][tag]=spectrum(*[np.stack([r[key] for r in z]) for key in ('local','jvp','logit_jvp')])
        for k in dirs:
            pers=arrays[f'c{k:02d}_persistent']
            pulse=[arrays[f'c{k:02d}_v{v:02d}'] for v in range(len(roles))]
            result['closure'][str(k)]={key:closure(pers[key],np.stack([z[key] for z in pulse])) for key in ('jvp','logit_jvp','fd')}
            np.testing.assert_allclose(pers['local'],np.concatenate([z['local'] for z in pulse],axis=0),rtol=1e-6,atol=1e-8)
        fitted=arrays['fitted_persistent']; recon={}
        for key in ('local','jvp','logit_jvp'):
            predicted=np.tensordot(coeff,np.stack([arrays[f'c{k:02d}_persistent'][key] for k in dirs]),axes=1)
            recon[key]={'absolute_error':norm(predicted-fitted[key]),
                        'relative_error':norm(predicted-fitted[key])/max(norm(fitted[key]),1e-30)}
        result['fitted_reconstruction']=recon
        result['engineering_pass']=all(z['jvp']['relative_to_sum_norms']<=1e-4 and z['jvp']['sum_pulse_norms']>1e-7 for z in result['closure'].values()) and all(r['relative_error']<=1e-4 for r in recon.values())
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'received':len(rows),'missing':missing,'failed':failed,'dimension':n,
       'engineering_pass':result.get('engineering_pass'),
       'max_basis_closure_error':max((v['jvp']['relative_to_sum_norms'] for v in result['closure'].values()),default=None),
       'fitted_reconstruction':result.get('fitted_reconstruction'),
       'spectra':{k:{x:v[x] for x in ('local_rank','state_participation_rank','logit_participation_rank','state_gain_singular_values','centered_logit_gain_singular_values')} for k,v in result['spectra'].items()},
       'max_fd_relative_error':max((r['fd_relative_error'] for r in rows.values() if r['fd_relative_error'] is not None),default=None)},allow_nan=False))
    if a.require_complete and not result.get('engineering_pass',False): raise SystemExit(2)

if __name__=='__main__': main()
