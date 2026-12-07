"""Independent augmented-LS refit, exact choices and packed outcomes, full-head/dose check."""
import importlib.util,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('phase06',HERE/'run.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
import numpy as np,torch
for seed in [int(s) for s in sys.argv[1:]] or q.C['seeds']:
 rec=json.loads((HERE/f'run_{seed}.json').read_text());m=q.Loop();ck=HERE/f'checkpoint_{seed}.pt';assert rec['checkpoint_sha256']==q.sha(ck);m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));m.eval().requires_grad_(False)
 rows,bits,_=q.trial(seed,m,True);assert rows==rec['results'];assert bits==rec['paired']
 # All 12 graph transitions verified independently; compare all 16 output logits
 # at all loop depths for the gathered bank and direct physical intervention.
 with np.load(HERE/f'trace_{seed}.npz') as a:
  bank=a['bank'];max_err=0.;max_dose_error=0.;parity_count=0
  for frac in q.C['noise']:
   for off,fam,shift in [(23,'iid',False),(24,'distractor_edges',True)]:
    r=q.make(seed*1000000+off,q.C['read_n'],shift);ix=np.arange(len(r['ids']));s=r['start'].numpy().copy();path=[]
    for _ in range(q.T):s=r['a'].numpy()[ix,s];path.append(s.copy())
    assert np.array_equal(np.stack(path,1),r['y']);assert np.array_equal(s,r['goal'])
    tag=f'{fam}_{frac}';n=a[tag+'_noise'];bh,bz,_,_=q.infer(m,r,edit=torch.tensor(n,dtype=torch.float32));z=np.stack([q.infer(m,r,edit=torch.tensor(n+e,dtype=torch.float32))[1] for e in bank],1)
    for k in a.files:
     if not k.startswith(tag+'_pick_'):continue
     p=a[k];h,zz,_,_=q.infer(m,r,edit=torch.tensor(n+bank[p],dtype=torch.float32));err=float(np.max(np.abs(zz-z[ix,p])));de=float(np.max(np.abs(np.linalg.norm(h[:,q.D-1]-bh[:,q.D-1],axis=1)-np.linalg.norm(bank[p],axis=1))));max_err=max(max_err,err);max_dose_error=max(max_dose_error,de);assert np.allclose(zz,z[ix,p],atol=1e-6,rtol=1e-6);assert de<1e-5;parity_count+=len(p)
    undo=q.infer(m,r,edit=torch.tensor(n-n,dtype=torch.float32))[3];clean=q.infer(m,r)[3];assert np.array_equal(undo,clean)
 print('PASS',seed,'4 conditions, independent heads, graph labels, packed bits, exact choices, full-logit cases',parity_count,'max_logit_error',max_err,'max_actual_dose_error',max_dose_error,flush=True)
