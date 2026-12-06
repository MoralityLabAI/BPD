"""Post-fit scalar directional derivative for native multi-site pulse or persistence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .fit_sudoku import before_final, validate


def main():
    p=argparse.ArgumentParser()
    for flag in ('checkpoint','bundle','fit-dir','out'):
        p.add_argument('--'+flag,type=Path,required=True)
    a=p.parse_args()
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    fit=json.loads((a.fit_dir/'receipt.json').read_text(encoding='utf-8'))
    if fit['status']!='DELIVERY_PASSED' or sha(a.checkpoint)!=fit['checkpoint_sha256'] or sha(a.bundle)!=fit['fixture_sha256'] or sha(a.fit_dir/'adapter.npz')!=fit['adapter_sha256']:
        raise ValueError('delivery or provenance gate failed')
    torch.set_num_threads(1)
    row=json.loads(a.bundle.read_bytes())['shots'][0]
    validate(row['question'],row['answer'])
    m=trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),dtype=torch.float32).eval()
    m.requires_grad_(False)
    modules={'attention':m.layers[0].o_proj,'mlp':m.layers[0].down_proj}
    with np.load(a.fit_dir/'adapter.npz',allow_pickle=False) as f:
        deltas={n:torch.from_numpy(f[n+'_delta'].copy()) for n in fit['sites']}
    state=before_final(m,row['question']) if fit['mode']=='pulse' else None
    mask=torch.tensor([c=='.' for c in row['question']])
    labels=torch.tensor([int(c)-1 for c in row['answer']])
    def loss(alpha):
        def make_hook(name):
            def hook(_module,inputs,output):
                return output+alpha*F.linear(inputs[0],deltas[name])
            return hook
        handles=[modules[n].register_forward_hook(make_hook(n)) for n in fit['sites']]
        try:
            if state is not None:
                h=m.run_l_level(*state)
            else:
                x=m.encode_inputs(trm.encode_questions([row['question']],'cpu'))
                h,l=m.init_states(1)
                h,l=m.act_step(h,l,x)
            return F.cross_entropy(m.digit_logits(h)[0,mask],labels[mask])
        finally:
            for handle in handles: handle.remove()
    with sdpa_kernel(SDPBackend.MATH):
        alpha=torch.tensor(0.,requires_grad=True)
        ad=torch.autograd.grad(loss(alpha),alpha)[0].item()
        checks=[]
        with torch.no_grad():
            for eps in (.1,.03,.01):
                fd=(loss(torch.tensor(eps)).item()-loss(torch.tensor(-eps)).item())/(2*eps)
                checks.append({'eps':eps,'fd':fd,'absolute_error':abs(fd-ad)})
    resolved=abs(ad)>1e-4 and any(abs(x['fd'])>1e-4 for x in checks)
    passed=resolved and sum(x['absolute_error']<=max(1e-4,.03*abs(ad)) for x in checks)>=2
    result={'scope':'post-fit exposed-root loss directional check','adapter_sha256':fit['adapter_sha256'],
            'support':fit['support'],'mode':fit['mode'],'autograd':ad,'checks':checks,'resolved_signal':resolved,'pass':passed}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))
    if not passed: raise SystemExit(2)


if __name__=='__main__':
    main()
