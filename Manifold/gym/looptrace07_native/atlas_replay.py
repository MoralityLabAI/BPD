"""Replay LT-07M atlas receipts; no model execution."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(z): return float(np.linalg.norm(z.ravel()))
def compare(persistent,pulses):
    s=pulses.sum(0); e=norm(persistent-s)
    total=sum(norm(p) for p in pulses)
    flat=pulses.reshape(len(pulses),-1)
    gram=flat@flat.T
    sv2=np.linalg.eigvalsh(gram).clip(0)
    den=np.sqrt(np.diag(gram))
    corr=gram/np.maximum(den[:,None]*den[None,:],1e-30)
    return {'absolute_superposition_error':e,'relative_to_persistent':e/max(norm(persistent),1e-30),
        'relative_to_sum_pulse_norms':e/max(total,1e-30),
        'persistent_l2':norm(persistent),'sum_pulse_l2':norm(s),'sum_individual_pulse_l2':total,
        'cancellation_ratio':norm(s)/max(total,1e-30),
        'participation_rank':float(sv2.sum()**2/max(float(sv2@sv2),1e-30)),
        'gram_eigenvalues':sv2[::-1].tolist(),'pulse_cosines':corr.clip(-1,1).tolist()}
def selftest():
    a=np.array([[1.,0.],[-1.,0.],[0.,2.]])
    r=compare(a.sum(0),a)
    assert r['absolute_superposition_error']==0 and r['cancellation_ratio']==.5
    assert abs(r['participation_rank']-1.8)<1e-12
def main():
    p=argparse.ArgumentParser();p.add_argument('--atlas',type=Path,required=True)
    p.add_argument('--require-complete',action='store_true');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    selftest()
    rows={}; arrays={}; identity=None
    fields=('checkpoint_sha256','root_sha256','adapter_sha256','delta_sha256','source_sha256','torch_version','attention_backend','site','roles','clean_terminal_sha256','scope')
    for f in sorted(a.atlas.glob('*/receipt.json')):
        r=json.loads(f.read_text()); name=r['arm']; assert name not in rows and f.parent.name==name
        key={k:r[k] for k in fields}
        if identity is None: identity=key
        assert identity==key,'mixed provenance'
        z=f.parent/'states.npz';assert sha(z)==r['arrays_sha256']
        with np.load(z,allow_pickle=False) as d:
            assert all(np.isfinite(d[k]).all() for k in d.files)
            assert hashlib.sha256(d['clean_terminal'].tobytes()).hexdigest()==r['clean_terminal_sha256']
            arrays[name]={k:d[k].astype(np.float64) for k in d.files if k=='jvp' or k.startswith('fd_')}
        rows[name]=r['report']
    assert rows,'no receipts'
    names=[f'pulse_{i:02d}' for i in range(len(identity['roles']))]
    expected=names+['persistent']
    assert set(rows)<=set(expected)
    missing=sorted(set(expected)-set(rows))
    failed=[k for k,r in rows.items() if not r['delivery_pass']]
    for name,r in rows.items():
        assert r['active_visits']==(list(range(len(names))) if name=='persistent' else [int(name.split('_')[1])])
    result={'scope':identity['scope'],'identity':identity,'expected_arms':len(expected),
      'received_arms':len(rows),'missing_arms':missing,'failed_delivery_arms':failed,'reports':rows,'comparisons':{}}
    if not missing and not failed:
        for key in ('jvp','fd_0p1','fd_0p5'):
            if not all(key in arrays[n] for n in expected): continue
            pulse=np.stack([arrays[n][key] for n in names])
            pers=arrays['persistent'][key]
            result['comparisons'][key]={'coupled':compare(pers,pulse),
                 'H':compare(pers[0],pulse[:,0]),'L':compare(pers[1],pulse[:,1])}
        if 'jvp' in result['comparisons']:
            q=result['comparisons']['jvp']['coupled']
            result['jvp_superposition_pass']=q['relative_to_sum_pulse_norms']<=1e-4 and q['sum_individual_pulse_l2']>1e-7
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'received':len(rows),'missing':missing,'failed':failed,'jvp_superposition_pass':result.get('jvp_superposition_pass'),
          'comparisons':{k:{s:{n:v[n] for n in ('relative_to_sum_pulse_norms','relative_to_persistent','cancellation_ratio','participation_rank')} for s,v in value.items()} for k,value in result['comparisons'].items()}},allow_nan=False))
    if a.require_complete and (missing or failed or not result.get('jvp_superposition_pass',False)): raise SystemExit(2)
if __name__=='__main__': main()
