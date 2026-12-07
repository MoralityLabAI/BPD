"""LT-07N: coordinate-resolved clean-write and terminal tangent atlas.

Engineering only: fixed benign directions, no optimizer or new roots.
Native runs require explicitly supplied, SHA-locked cached weights.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import visit_atlas as va
from .tinylora import TinyLoRA

ROOT=Path(__file__).resolve().parent
RADIUS=.5
GRAM_RTOL=1e-6

def frame(raw,reference,weight_norm):
    # Map the original coordinate basis into orthogonal physical matrices.
    flat=raw.detach().double().flatten(1)
    eig,u=torch.linalg.eigh(flat@flat.T)
    keep=eig>eig[-1]*GRAM_RTOL**2
    assert int(keep.sum())>0
    basis=(u[:,keep].T@flat)/eig[keep].sqrt()[:,None]
    basis=basis.flip(0)
    pivot=basis.abs().argmax(1)
    signs=basis[torch.arange(len(basis)),pivot].sign()
    basis=basis*signs[:,None]
    scale=.01*weight_norm
    basis=(basis*scale).reshape(-1,*reference.shape).float()
    b=basis.double().flatten(1)
    gram=b@b.T
    assert torch.allclose(gram/scale**2,torch.eye(len(b),dtype=b.dtype),atol=2e-6,rtol=2e-6)
    coeff=torch.linalg.solve(gram,b@reference.double().flatten())
    reconstruction=(coeff@b).reshape_as(reference)
    err=va.norm(reconstruction-reference.double())/va.norm(reference)
    assert err<2e-6,err
    return basis,coeff,{'coordinate_count':len(raw),'effective_weight_dimension':len(basis),
      'raw_coordinate_singular_values':eig.clamp_min(0).sqrt().flip(0).tolist(),
      'physical_norm_per_direction':scale,'reference_reconstruction_error':err,
      'reference_coefficients':coeff.tolist(),'weight_gram':gram.tolist()}

def make_frame(m,d,a):
    if a.fixture:
        adapter=TinyLoRA(m.layers[0].o_proj.weight,torch.nn.Parameter(torch.zeros(4)),rank=2,seed=77003)
        us,vh,proj=adapter.u_sigma,adapter.vh,adapter.projection
    else:
        with np.load(ROOT/'fit_receipts/adapter.npz',allow_pickle=False) as f:
            us,vh,proj=[torch.from_numpy(f[k].copy()) for k in ('u_sigma','vh','projection')]
    raw=torch.einsum('or,krq,qi->koi',us,proj,vh)
    return frame(raw,d,va.norm(m.layers[0].o_proj.weight))

@torch.no_grad()
def clean_inputs(m,x,states,roles):
    inputs=[]; state=states[0]
    def capture(_m,inp,out): inputs.append(inp[0].detach().clone())
    with m.layers[0].o_proj.register_forward_hook(capture):
        for i,role in enumerate(roles):
            state=va.step(m,x,state,role)
            assert torch.equal(va.stack(state),va.stack(states[i+1]))
    assert len(inputs)==len(roles)
    return inputs

def persist_frame(out,basis,coeff,reference,info,identity):
    out.mkdir(parents=True,exist_ok=True); path=out/'frame.npz'; receipt=out/'frame.json'
    arr={'basis':basis.numpy(),'reference':reference.numpy(),'coefficients':coeff.numpy()}
    if path.exists() or receipt.exists():
        assert path.exists() and receipt.exists()
        old=json.loads(receipt.read_text())
        assert old['identity']==identity and old['arrays_sha256']==va.sha(path)
        with np.load(path,allow_pickle=False) as f:
            assert set(f.files)==set(arr)
            assert all(np.array_equal(f[k],v) for k,v in arr.items()),'physical frame differs'
    else:
        np.savez_compressed(path,**arr)
        receipt.write_text(json.dumps({'identity':identity,'frame':info,'arrays_sha256':va.sha(path)},
                          indent=2,allow_nan=False)+'\n')
    return va.sha(path)

def measure(m,x,states,roles,inputs,delta,active,head):
    start=time.monotonic()
    clean=va.stack(states[-1]); zero=torch.tensor(0.)
    with torch.no_grad():
        check,calls=va.run(m,x,states,roles,delta,zero,active,True)
        assert torch.equal(check,clean) and all(c['pass'] for c in calls)
    def fn(a): return va.run(m,x,states,roles,delta,a,active)[0]
    primal,jvp=torch.autograd.functional.jvp(fn,zero,torch.ones_like(zero))
    assert torch.equal(primal,clean) and torch.isfinite(jvp).all()
    with torch.no_grad():
        p,pc=va.run(m,x,states,roles,delta,torch.tensor(RADIUS),active,True)
        q,qc=va.run(m,x,states,roles,delta,torch.tensor(-RADIUS),active,True)
        fd=((p-clean).double()-(q-clean).double())/(2*RADIUS)
        # At alpha=0 only the clean-input write enters the first-order response.
        local=torch.stack([F.linear(inputs[i],delta) for i in active])
        logit=jvp[0,:,m.puzzle_emb_len:].double()@head.double().T
    assert torch.isfinite(fd).all() and torch.isfinite(local).all() and torch.isfinite(logit).all()
    jnorm=va.norm(jvp); lnorm=va.norm(local)
    abs_error=va.norm(fd-jvp.double())
    result={'active_visits':list(active),'zero_terminal_exact':True,
      'delivery_pass':all(c['pass'] for c in pc+qc),'plus_calls':pc,'minus_calls':qc,
      'local_clean_write_l2':lnorm,'terminal_jvp_l2':jnorm,'centered_logit_jvp_l2':va.norm(logit),
      'fd_l2':va.norm(fd),'fd_radius':RADIUS,'fd_abs_error':abs_error,
      'fd_relative_error':abs_error/jnorm if jnorm>1e-7 else None,
      'seconds':time.monotonic()-start}
    arrays={'local':local.numpy(),'jvp':jvp.detach().numpy(),
            'fd':fd.numpy(),'logit_jvp':logit.numpy()}
    return result,arrays

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--checkpoint',type=Path); p.add_argument('--root-receipt',type=Path)
    p.add_argument('--direction',default='all',help='all (fixture), integer basis index, or fitted')
    p.add_argument('--visit',default='all',help='all (fixture), integer visit, or persistent')
    p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    if not a.fixture and ('all' in (a.direction,a.visit)):
        p.error('native execution requires one direction and one visit per process')
    torch.set_num_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        m,x,d,prov=va.load(a); roles=va.schedule(m); states=va.clean_prefix(m,x,roles)
        inputs=clean_inputs(m,x,states,roles)
        basis,coeff,info=make_frame(m,d,a)
        head=m.lm_head.weight.detach()[2:11].float()
        head=head-head.mean(0)
        identity={**prov,'coordinate_source_sha256':va.sha(Path(__file__)),
          'roles':list(roles),'frame_tensor_sha256':va.tensor_sha(basis),
          'clean_terminal_sha256':va.tensor_sha(va.stack(states[-1])),
          'clean_inputs_sha256':va.tensor_sha(torch.stack(inputs)),
          'centered_head_sha256':va.tensor_sha(head)}
        frame_sha=persist_frame(a.out,basis,coeff,d,info,identity)
        n=len(basis); t=len(roles)
        directions=list(range(n))+['fitted'] if a.direction=='all' else ['fitted' if a.direction=='fitted' else int(a.direction)]
        visits=list(range(t))+['persistent'] if a.visit=='all' else ['persistent' if a.visit=='persistent' else int(a.visit)]
        for k in directions:
            if k!='fitted' and not 0<=k<n: p.error('invalid coordinate')
            delta=d if k=='fitted' else basis[k]
            for v in visits:
                if v!='persistent' and not 0<=v<t: p.error('invalid visit')
                if k=='fitted' and v!='persistent':
                    if a.direction!='all': p.error('fitted direction only uses persistent arm')
                    continue
                active=tuple(range(t)) if v=='persistent' else (v,)
                name=('fitted' if k=='fitted' else f'c{k:02d}')+'_'+('persistent' if v=='persistent' else f'v{v:02d}')
                folder=a.out/name; folder.mkdir(parents=True,exist_ok=True)
                report,arrays=measure(m,x,states,roles,inputs,delta,active,head)
                path=folder/'responses.npz';np.savez_compressed(path,**arrays)
                receipt={'identity':identity,'frame_sha256':frame_sha,'arm':name,
                  'direction':k,'visit':v,'direction_sha256':va.tensor_sha(delta),
                  'report':report,'arrays_sha256':va.sha(path)}
                (folder/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
                print(json.dumps({'arm':name,**{z:report[z] for z in ('delivery_pass','terminal_jvp_l2','local_clean_write_l2','fd_relative_error','seconds')}},allow_nan=False),flush=True)
                if not report['delivery_pass']: raise SystemExit(2)
if __name__=='__main__': main()
