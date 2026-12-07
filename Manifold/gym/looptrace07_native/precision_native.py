"""LT-07U local-only BF16-storage versus promoted-compute parity audit.

Same BF16-represented base weights in both paths. Fixed benign delta,
no optimizer, no change to dose, no claim of BF16 equivalence.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend,sdpa_kernel
from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .checkpoint_monitor import ROOT,REG,sha,native_family,model_fingerprint
from .precision_budget import LOCK,budget,norm

def forward(m,tokens,delta=None,mode=None):
    calls=[];visit=0;module=m.layers[0].o_proj
    def hook(_m,inp,out):
        nonlocal visit
        index=visit;visit+=1
        active=delta is not None and (mode=='persistent' or index==20)
        request=F.linear(inp[0].float(),delta) if active else torch.zeros_like(out,dtype=torch.float32)
        edit=out+F.linear(inp[0],delta.to(out.dtype)) if active else out
        actual=edit.float()-out.float()
        n=norm(request)
        calls.append({'visit':index,'active':active,'requested_l2':n,
            'actual_l2':norm(actual),'relative_error':norm(actual-request)/n if n else None,
            'zero_exact':bool(torch.equal(out,edit)) if not active else None})
        return edit
    with module.register_forward_hook(hook):
        h,l=m.act_step(*m.init_states(1),m.encode_inputs(tokens))
    assert len(calls)==21
    assert all(c['zero_exact'] for c in calls if not c['active'])
    return torch.stack([h.float(),l.float()]),m.lm_head(h).float(),calls

def compare(a,b):
    return {'relative_l2':norm(a-b)/max(norm(b),1e-30),'max_absolute':float((a-b).abs().max())}

def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--mode',choices=['pulse','persistent'],required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    start=time.monotonic();torch.set_num_threads(1)
    reg=json.loads(REG.read_text());lock=json.loads(LOCK.read_text())
    assert a.model in lock['native_models'] and a.seed in lock['native_seeds']
    cp=sha(a.checkpoint);assert cp==reg['native_models'][a.model]==trm.TRM_CHECKPOINTS[a.model]['sha256']
    rp=ROOT/'lt07k_development'/str(a.seed)/'receipt.json';row=json.loads(rp.read_text())
    assert row['status']=='ALL_ADMITTED'
    import hashlib
    assert hashlib.sha256(row['question'].encode()).hexdigest()==row['root_sha256']
    sd=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    m=trm.PureSudokuTRM.from_state_dict(sd,dtype=torch.bfloat16).eval();del sd
    m.requires_grad_(False)
    raw,source=native_family(reg);delta=raw['fit']
    delta=delta*(reg['relative_weight_norm']*norm(m.layers[0].o_proj.weight)/norm(delta))
    tokens=trm.encode_questions([row['question']],'cpu')
    a.out.mkdir(parents=True,exist_ok=False)
    arrays={};rows={}
    with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
        for precision in ('bf16','promoted_fp32'):
            if precision=='promoted_fp32':m.float()
            h,y,c=forward(m,tokens)
            h0,y0,zero=forward(m,tokens,torch.zeros_like(delta),a.mode)
            parity=torch.equal(h,h0) and torch.equal(y,y0)
            assert parity
            he,ye,calls=forward(m,tokens,delta,a.mode)
            active=[v for v in calls if v['active']]
            assert len(active)==(1 if a.mode=='pulse' else 21)
            admitted=all(v['relative_error'] is not None and v['relative_error']<=lock['gate'] for v in active)
            rows[precision]={'zero_full_head_coupled_parity':bool(parity),'delivery_pass':admitted,
                'calls':calls,'clean_state_l2':norm(h),'clean_full_head_l2':norm(y)}
            arrays.update({precision+'_clean_state':h.numpy(),precision+'_clean_full_head':y.numpy(),
                           precision+'_edited_state':he.numpy(),precision+'_edited_full_head':ye.numpy()})
    pth=a.out/'responses.npz';np.savez(pth,**arrays)
    b=torch.from_numpy(arrays['bf16_clean_full_head']);f=torch.from_numpy(arrays['promoted_fp32_clean_full_head'])
    bh=torch.from_numpy(arrays['bf16_clean_state']);fh=torch.from_numpy(arrays['promoted_fp32_clean_state'])
    result={'scope':'exposed native precision engineering; no task outcome claim','checkpoint_sha256':cp,
        'model':a.model,'root_sha256':row['root_sha256'],'root_receipt_sha256':sha(rp),
        'registration_sha256':sha(LOCK),'source_delta_archive_sha256':source,
        'seed':a.seed,'mode':a.mode,'responses_sha256':sha(pth),'precision_rows':rows,
        'clean_full_head_precision_gap':compare(f,b),'clean_coupled_precision_gap':compare(fh,bh),
        'clean_digit_argmax_disagreements':int((b[:,16:,2:11].argmax(-1)!=f[:,16:,2:11].argmax(-1)).sum()),
        'seconds':time.monotonic()-start}
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:result[k] for k in ('model','seed','mode','clean_full_head_precision_gap','clean_digit_argmax_disagreements','seconds')}))
    if not rows['promoted_fp32']['delivery_pass']:raise SystemExit(2)
if __name__=='__main__':main()
