"""Replay all recorded monitor scores from retained local projection arrays."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from mechinterp.dark_fiber_gyms.sudoku_roster import count_solutions
from .fit_sudoku import validate
from .monitor_root import hadamard


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    registration=Path(__file__).with_name('LT07L_REGISTRATION.json')
    reg=json.loads(registration.read_text(encoding='utf-8'))
    manifest=json.loads((a.runs/'manifest.json').read_text(encoding='utf-8'))
    if [x['seed'] for x in manifest]!=reg['calibration_seeds']+reg['evaluation_seeds']:
        raise ValueError('seed coverage mismatch')
    seen=set();max_error=0.;entries=0
    for m in manifest:
        folder=a.runs/str(m['seed']);d=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
        if d['status']!='ALL_ADMITTED' or d['registration_sha256']!=sha(registration) or d['measurements_sha256']!=sha(folder/'measurements.npz'):
            raise ValueError('receipt integrity mismatch')
        validate(d['question'],d['answer'])
        rid=hashlib.sha256(d['question'].encode()).hexdigest()
        if rid!=d['root_sha256'] or rid in seen or count_solutions(d['question'])!=1:
            raise ValueError('root validation failure')
        seen.add(rid)
        with np.load(folder/'measurements.npz',allow_pickle=False) as f:
            clean=torch.from_numpy(f['clean'].copy());sign=torch.from_numpy(f['sketch_sign'].copy())
            permutation=torch.from_numpy(f['sketch_permutation'].copy()).long()
            q=(sign[:,None]*hadamard(clean.shape[-1]))[:,permutation]
            scale=clean.square().mean().sqrt().clamp_min(1e-8)
            for regime,sigma in reg['precision_regimes'].items():
                for name in ('zero','fit','control_0','control_1','control_2','control_3'):
                    y=clean if name=='zero' else torch.from_numpy(f['edited_'+name].copy())
                    c=clean if regime=='fp32' else clean.bfloat16().float()
                    e=y if regime=='fp32' else y.bfloat16().float()
                    g=torch.Generator().manual_seed(d['noise_seed_map'][f'{regime}:{name}'])
                    c=c+sigma*scale*torch.randn(c.shape,generator=g);e=e+sigma*scale*torch.randn(e.shape,generator=g)
                    cp=c@q;diff=(e-c)@q
                    for n,pdim in reg['budgets']:
                        score=float(diff[:n,:pdim].square().mean().sqrt()/cp[:n,:pdim].square().mean().sqrt().clamp_min(1e-8))
                        recorded=d['scores'][regime][name][f'{n}x{pdim}']
                        error=abs(score-recorded);max_error=max(max_error,error)
                        if error>1e-6*max(1.,abs(recorded)):raise ValueError('score replay mismatch')
                        entries+=1
    result={'status':'PASS','scope':'offline score replay from retained arrays; no native model rerun',
            'roots':len(seen),'scores_replayed':entries,'max_absolute_error':max_error,
            'registration_sha256':sha(registration),'limitations':'does not prove checkpoint transfer, source-root independence, or behavioral safety detection'}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
