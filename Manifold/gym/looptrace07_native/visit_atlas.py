"""LT-07M: coupled-state tangent atlas for a fixed benign Sudoku weight edit.

CI uses a small random-weight instance of the repository TRM architecture.
Local native execution requires explicit, hash-locked cached inputs. One arm
per native process. No optimizer, no new roots, no checkpoint downloads.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from mechinterp.loopscope02.scripts import trm_sudoku as trm
from mechinterp.dark_fiber_gyms.core import row_basis
from .fit_sudoku import validate
from .tinylora import TinyLoRA, normalize_delta

ROOT=Path(__file__).resolve().parent
RADII=(.1,.5)
SITE='layers.0.o_proj'

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def schedule(m):
    return tuple('L' if j<m.l_cycles else 'H'
                 for _ in range(m.h_cycles) for j in range(m.l_cycles+1))

def step(m,x,state,role):
    h,l=state
    if role=='L': return h,m.run_l_level(l,h+x)
    if role=='H': return m.run_l_level(h,l),l
    raise ValueError(role)

def stack(state): return torch.stack(state)

def norm(z): return float(z.detach().double().norm())

def clean_prefix(m,x,roles):
    states=[m.init_states(x.shape[0])]
    with torch.no_grad():
        for role in roles: states.append(step(m,x,states[-1],role))
        base=m.act_step(*m.init_states(x.shape[0]),x)
    assert torch.equal(stack(states[-1]),stack(base))
    assert torch.equal(m.digit_logits(states[-1][0]),m.digit_logits(base[0]))
    return states

def run(m,x,states,roles,delta,alpha,active,record=False):
    """Cache only the unedited prefix. All later states are recomputed."""
    active=frozenset(active)
    assert active and all(0<=i<len(roles) for i in active)
    first=min(active); state=states[first]
    calls=[]; seen=[]; current=first
    def hook(_m,inp,out):
        if current not in active: return out
        seen.append(current)
        requested=F.linear(inp[0],delta)*alpha
        edited=out+requested
        if record:
            actual=edited-out
            n=norm(requested); err=norm(actual-requested)
            calls.append({'visit':current,'role':roles[current],
                          'requested_l2':n,'actual_l2':norm(actual),
                          'relative_delivery_error':err/n if n else None,
                          'pass':bool(err/n<=.01) if n else bool(torch.equal(edited,out))})
        return edited
    with m.layers[0].o_proj.register_forward_hook(hook):
        for current in range(first,len(roles)):
            state=step(m,x,state,roles[current])
    assert seen==sorted(active),(seen,sorted(active))
    return stack(state),calls

def geometry(t,basis,head,prefix):
    # All state geometry is at the terminal ACT boundary. Only H feeds the
    # digit head; L projection onto the same row space is descriptive.
    z=t.detach().double()
    b=basis.double(); w=head.double()
    result={}
    for i,name in enumerate(('H','L')):
        state=z[i,:,prefix:]
        v=(state@b)@b.T
        n=norm(state); vn=norm(v)
        result[name]={'board_l2':n,'prefix_l2':norm(z[i,:,:prefix]),
                      'digit_head_rowspace_energy_fraction':(vn/n)**2 if n else None,
                      'orthogonal_board_l2':norm(state-v)}
    result['centered_digit_logit_l2']=norm(z[0,:,prefix:]@w.T)
    return result

def arm(m,x,states,roles,delta,basis,head,active,with_jvp):
    started=time.monotonic()
    base=stack(states[-1]); alpha=torch.tensor(0.,dtype=torch.float32)
    with torch.no_grad():
        z,c=run(m,x,states,roles,delta,alpha,active,True)
        assert torch.equal(z,base) and all(v['pass'] for v in c)
    arrays={'clean_terminal':base.numpy()}
    report={'active_visits':list(active),'zero_hook_terminal_exact':True,
            'radii':[],'jvp':None}
    tangent=None
    if with_jvp:
        def fn(a): return run(m,x,states,roles,delta,a,active)[0]
        primal,tangent=torch.autograd.functional.jvp(fn,alpha,torch.ones_like(alpha))
        assert torch.equal(primal,base)
        assert torch.isfinite(tangent).all()
        arrays['jvp']=tangent.detach().numpy()
        report['jvp']={'l2':norm(tangent),'geometry':geometry(tangent,basis,head,m.puzzle_emb_len)}
    for radius in RADII:
        with torch.no_grad():
            p,pc=run(m,x,states,roles,delta,torch.tensor(radius),active,True)
            q,qc=run(m,x,states,roles,delta,torch.tensor(-radius),active,True)
        plus=(p-base).double(); minus=(q-base).double()
        fd=(plus-minus)/(2*radius); even=(plus+minus)/2
        assert torch.isfinite(fd).all()
        key=str(radius).replace('.','p')
        arrays['fd_'+key]=fd.numpy(); arrays['plus_'+key]=plus.numpy(); arrays['minus_'+key]=minus.numpy()
        denom=norm(tangent) if tangent is not None else 0.
        # Resolve nonzero response before reporting a relative derivative error.
        resolved=denom>1e-7 and norm(fd)>1e-7
        dose=sum(v['requested_l2'] for v in pc+qc)/(2*radius)
        report['radii'].append({'radius':radius,'delivery_pass':all(v['pass'] for v in pc+qc),
            'plus_calls':pc,'minus_calls':qc,'signed_local_norm_sum_per_unit':dose,
            'first_secant_l2':norm(fd),'even_l2':norm(even),
            'relative_secant_jvp_error':norm(fd-tangent.double())/denom if resolved else None,
            'response_resolved':bool(norm(fd)>1e-7),
            'geometry':geometry(fd,basis,head,m.puzzle_emb_len)})
    report['delivery_pass']=all(r['delivery_pass'] for r in report['radii'])
    report['seconds']=time.monotonic()-started
    return report,arrays

def load(a):
    torch.manual_seed(77001)
    if a.fixture:
        m=trm.PureSudokuTRM(hidden_size=24,num_heads=4,l_layers=2,h_cycles=3,l_cycles=6).eval()
        tokens=torch.randint(1,11,(1,81),generator=torch.Generator().manual_seed(77002))
        w=m.layers[0].o_proj.weight
        c=torch.nn.Parameter(torch.tensor([.3,-.2,.1,.4]))
        d=normalize_delta(TinyLoRA(w,c,rank=2,seed=77003).delta().detach(),w,.01)
        prov={'scope':'random-weight native architecture fixture; no behavioral evidence',
              'checkpoint_sha256':None,'root_sha256':tensor_sha(tokens),
              'adapter_sha256':None}
    else:
        if not a.checkpoint or not a.root_receipt:
            raise ValueError('native run requires explicit cached checkpoint and historical root receipt')
        cp=sha(a.checkpoint); adapter=ROOT/'fit_receipts/adapter.npz'
        ar=sha(adapter)
        fit=json.loads((ROOT/'fit_receipts/receipt.json').read_text())
        row=json.loads(a.root_receipt.read_text())
        assert cp==fit['checkpoint_sha256']==row['checkpoint_sha256']==trm.TRM_CHECKPOINTS['gaoxin492']['sha256']
        assert ar==fit['adapter_sha256']==row['adapter_sha256']
        assert row['status']=='ALL_ADMITTED'
        validate(row['question'],row['answer'])
        rh=hashlib.sha256(row['question'].encode()).hexdigest()
        assert rh==row['root_sha256']
        m=trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),dtype=torch.float32).eval()
        tokens=trm.encode_questions([row['question']],'cpu')
        with np.load(adapter,allow_pickle=False) as z: d=torch.from_numpy(z['delta'].copy())
        prov={'scope':'native exposed historical root; tangent engineering, no behavioral inference',
              'checkpoint_sha256':cp,'root_sha256':rh,'adapter_sha256':ar,
              'root_receipt_sha256':sha(a.root_receipt),'root_seed':row['seed']}
    m.requires_grad_(False)
    assert d.shape==m.layers[0].o_proj.weight.shape and d.dtype==torch.float32
    assert torch.isfinite(d).all() and norm(d)>0
    with torch.no_grad(): x=m.encode_inputs(tokens)
    prov.update(delta_sha256=tensor_sha(d),relative_weight_norm=norm(d)/norm(m.layers[0].o_proj.weight),
                source_sha256=sha(Path(__file__)),torch_version=str(torch.__version__),
                attention_backend='math',site=SITE)
    return m,x,d,prov

def write_arm(folder,report,arrays,prov,roles,name):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'states.npz'
    np.savez_compressed(path,**arrays)
    receipt={**prov,'arm':name,'roles':list(roles),'report':report,
             'arrays_sha256':sha(path),'clean_terminal_sha256':hashlib.sha256(arrays['clean_terminal'].tobytes()).hexdigest()}
    (folder/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    return receipt

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fixture',action='store_true')
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--root-receipt',type=Path)
    p.add_argument('--arm',default='all')
    p.add_argument('--secants-only',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    if not a.fixture and a.arm=='all': p.error('native runs must specify one pulse or persistent arm')
    if a.fixture and a.secants_only: p.error('fixture must exercise JVP')
    with sdpa_kernel(SDPBackend.MATH):
        m,x,delta,prov=load(a); roles=schedule(m)
        states=clean_prefix(m,x,roles)
        head=m.lm_head.weight.detach()[2:11].float()
        head=head-head.mean(0)
        basis=row_basis(head)
        assert torch.isfinite(basis).all() and basis.shape[1]>0
        names=[f'pulse_{i:02d}' for i in range(len(roles))]+['persistent']
        if a.arm!='all':
            if a.arm not in names: p.error('invalid arm')
            names=[a.arm]
        for name in names:
            active=tuple(range(len(roles))) if name=='persistent' else (int(name.split('_')[1]),)
            report,arrays=arm(m,x,states,roles,delta,basis,head,active,not a.secants_only)
            rec=write_arm(a.out/name,report,arrays,prov,roles,name)
            print(json.dumps({'arm':name,'seconds':report['seconds'],'delivery_pass':report['delivery_pass'],
                  'jvp_l2':None if report['jvp'] is None else report['jvp']['l2'],
                  'fd_errors':[r['relative_secant_jvp_error'] for r in report['radii']]},allow_nan=False),flush=True)
            if not report['delivery_pass']: raise SystemExit(2)
if __name__=='__main__': main()
