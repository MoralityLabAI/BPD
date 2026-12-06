"""LT-07C exposed-root engineering with right-Gram matched local controls.
Requires explicitly supplied cached checkpoint and historical fixture bundle.
No checkpoint download, no confirmation, no fit or tuning.
"""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from mechinterp.loopscope02.scripts import trm_sudoku as trm
from mechinterp.dark_fiber_gyms.core import row_basis
from .fit_sudoku import before_final,validate
from .matched_controls import matched_output_controls

ROOT=Path(__file__).resolve().parent
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--root',type=int,choices=(0,1),default=1)
    p.add_argument('--fit-dir',type=Path,default=ROOT/'fit_receipts')
    a=p.parse_args()
    start=time.monotonic(); torch.set_num_threads(1)
    fit=json.loads((a.fit_dir/'receipt.json').read_text())
    adapter=a.fit_dir/'adapter.npz'
    assert digest(adapter)==fit['adapter_sha256']
    assert digest(a.checkpoint)==fit['checkpoint_sha256']==trm.TRM_CHECKPOINTS['gaoxin492']['sha256']
    assert digest(a.bundle)==fit['fixture_sha256']
    row=json.loads(a.bundle.read_bytes())['shots'][a.root]
    validate(row['question'],row['answer'])
    root_hash=hashlib.sha256(row['question'].encode()).hexdigest()
    assert root_hash==fit['train' if a.root==0 else 'dev']['question_sha256']
    m=trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),dtype=torch.float32).eval()
    m.requires_grad_(False)
    with np.load(adapter,allow_pickle=False) as z:
        delta=torch.from_numpy(z['delta'].copy())
    assert delta.shape==m.layers[0].o_proj.weight.shape
    ctrls=list(matched_output_controls(delta))
    state=before_final(m,row['question'])
    module=m.layers[0].o_proj
    mask=torch.tensor([q=='.' for q in row['question']])
    labels=torch.tensor([int(c)-1 for c in row['answer']])
    basis=row_basis(m.lm_head.weight[2:11]-m.lm_head.weight[2:11].mean(0))
    def forward(d=None):
        calls=[]
        def hook(mod,inp,out):
            if d is None:
                calls.append({'input':inp[0].clone(),'out':out.clone()})
                return out
            request=F.linear(inp[0],d); edited=out+request; delivered=edited-out
            calls.append({'input':inp[0].clone(),'request':request.clone(),'delivered':delivered.clone()})
            return edited
        with module.register_forward_hook(hook):
            h=m.run_l_level(*state)
        assert len(calls)==1
        return h,m.digit_logits(h)[0],calls[0]
    with torch.inference_mode():
        h0,l0,c0=forward()
        x=m.encode_inputs(trm.encode_questions([row['question']],'cpu'))
        h,l=m.init_states(1); h,l=m.act_step(h,l,x)
        assert torch.equal(l0,m.digit_logits(h)[0])
        base=l0.argmax(-1)==labels
        nll0=float(F.cross_entropy(l0[mask],labels[mask]))
        rows=[]; arrays={}
        base_dose=F.linear(c0['input'],delta).norm(dim=-1)
        for name,d,info in [('fit',delta,{})]+[(f'control_{i}',z,rec) for i,(z,rec) in enumerate(ctrls)]:
            h,logits,c=forward(d)
            assert torch.equal(c['input'],c0['input'])
            ref=c['request']; delivered=c['delivered']
            error=float((ref-delivered).norm()/ref.norm())
            dose_error=float((ref.norm(dim=-1)-base_dose).norm()/base_dose.norm())
            admitted=error<=.01 and dose_error<=2e-6
            pred=logits.argmax(-1)==labels
            dh=h-h0; v=(dh@basis)@basis.T
            n=float(dh.square().sum()); nll=float(F.cross_entropy(logits[mask],labels[mask]))
            rows.append({'arm':name,**info,'delivery_relative_error':error,'local_dose_l2':float(ref.norm()),
              'per_token_dose_relative_error':dose_error,'admitted':admitted,
              'blank_nll':nll if admitted else None,'blank_nll_gain':nll0-nll if admitted else None,
              'correct_blanks':int(pred[mask].sum()) if admitted else None,
              'recovered_blanks':int((~base&pred&mask).sum()) if admitted else None,
              'corrupted_blanks':int((base&~pred&mask).sum()) if admitted else None,
              'exact_board':bool(pred.all()) if admitted else None,
              'state_displacement_l2':n**.5,'visible_energy_fraction':float(v.square().sum())/n if n else None})
            arrays[name+'_delta']=d.numpy(); arrays[name+'_displacement']=dh.numpy()
            arrays[name+'_digit_logits']=logits.numpy()
        arrays['clean_digit_logits']=l0.numpy()
    a.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out/'matched_responses.npz',**arrays)
    receipt={'scope':'historical exposed-root engineering only','checkpoint_sha256':digest(a.checkpoint),
      'fixture_sha256':digest(a.bundle),'adapter_sha256':digest(adapter),'root_sha256':root_hash,
      'root_role':'fit' if a.root==0 else 'exposed_dev','independent_units_in_run':1,
      'physical_dose':'common-input per-token local projection norm and weight spectrum; input orientation retained',
      'clean':{'blank_nll':nll0,'correct_blanks':int(base[mask].sum()),'blank_count':int(mask.sum())},
      'rows':rows,'responses_sha256':digest(a.out/'matched_responses.npz'),
      'elapsed_seconds':time.monotonic()-start,'verdict':'ENGINEERING_ONLY; independent effects and EvalMath preflight outstanding'}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps(receipt,indent=2,allow_nan=False))
    if not all(r['admitted'] for r in rows): raise SystemExit(2)
if __name__=='__main__': main()
