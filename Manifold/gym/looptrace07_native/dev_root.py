"""Run one prospectively registered LT-07J development root, never confirmation."""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mechinterp.dark_fiber_gyms.core import row_basis
from mechinterp.dark_fiber_gyms.sudoku_roster import generate_diverse_solution, delete_clues, count_solutions
from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .fit_sudoku import before_final, validate
from .matched_controls import matched_output_controls


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--registration',type=Path,default=Path(__file__).with_name('LT07J_REGISTRATION.json'))
    a=p.parse_args()
    start=time.perf_counter()
    torch.set_num_threads(1)
    root=Path(__file__).resolve().parent
    registration=a.registration
    reg=json.loads(registration.read_text(encoding='utf-8'))
    adapter=root/'fit_receipts/adapter.npz'
    if a.seed not in reg['seeds'] or sha(a.checkpoint)!=reg['checkpoint_sha256'] or sha(adapter)!=reg['adapter_sha256']:
        raise ValueError('unregistered seed or input hash')
    a.out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(a.seed)
    answer=generate_diverse_solution(rng)
    question=delete_clues(answer,reg.get('clues',40),rng)
    if question is None:
        (a.out/'receipt.json').write_text(json.dumps({'status':'GENERATION_FAILED','seed':a.seed})+'\n')
        raise SystemExit(2)
    validate(question,answer)
    if count_solutions(question)!=1:
        raise ValueError('unique solution check failed')
    model=trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),dtype=torch.float32).eval()
    model.requires_grad_(False)
    with np.load(adapter,allow_pickle=False) as z: delta=torch.from_numpy(z['delta'].copy())
    controls=list(matched_output_controls(delta))
    state=before_final(model,question)
    module=model.layers[0].o_proj
    labels=torch.tensor([int(c)-1 for c in answer])
    mask=torch.tensor([c=='.' for c in question])
    basis=row_basis(model.lm_head.weight[2:11]-model.lm_head.weight[2:11].mean(0))
    def forward(d=None):
        calls=[]
        def hook(_m,inputs,out):
            item={'input':inputs[0].clone()}
            if d is None:
                calls.append(item)
                return out
            requested=F.linear(inputs[0],d)
            result=out+requested
            item.update(requested=requested.clone(),delivered=(result-out).clone())
            calls.append(item)
            return result
        with module.register_forward_hook(hook):
            h=model.run_l_level(*state)
        if len(calls)!=1: raise ValueError('unexpected visit count')
        return h,model.digit_logits(h)[0],calls[0]
    with torch.inference_mode():
        h0,l0,c0=forward()
        fullx=model.encode_inputs(trm.encode_questions([question],'cpu'))
        h,l=model.init_states(1)
        h,l=model.act_step(h,l,fullx)
        if not torch.equal(l0,model.digit_logits(h)[0]): raise ValueError('clean parity failed')
        clean=(l0.argmax(-1)==labels)
        clean_correct=int(clean[mask].sum())
        clean_nll=float(F.cross_entropy(l0[mask],labels[mask]))
        base_dose=F.linear(c0['input'],delta).norm(dim=-1)
        rows=[]; arrays={'clean_digit_logits':l0.numpy()}
        for name,d,info in [('fit',delta,{})]+[(f'control_{i}',z,rec) for i,(z,rec) in enumerate(controls)]:
            h,logits,call=forward(d)
            if not torch.equal(call['input'],c0['input']): raise ValueError('local input changed')
            req=call['requested']; n=req.norm().item()
            error=float((req-call['delivered']).norm())/n if n else float('inf')
            dose=float((req.norm(dim=-1)-base_dose).norm()/base_dose.norm())
            admitted=error<=.01 and dose<=2e-6
            pred=logits.argmax(-1)==labels
            diff=h-h0; visible=(diff@basis)@basis.T
            energy=float(diff.square().sum())
            rows.append({'arm':name,**info,'admitted':admitted,'delivery_relative_error':error,
                         'local_dose_relative_error':dose,'correct_blanks':int(pred[mask].sum()) if admitted else None,
                         'recovered_blanks':int((~clean&pred&mask).sum()) if admitted else None,
                         'corrupted_blanks':int((clean&~pred&mask).sum()) if admitted else None,
                         'blank_nll':float(F.cross_entropy(logits[mask],labels[mask])) if admitted else None,
                         'visible_energy_fraction':float(visible.square().sum())/energy if energy else None})
            arrays[name+'_delta']=d.numpy(); arrays[name+'_displacement']=diff.numpy(); arrays[name+'_logits']=logits.numpy()
    np.savez_compressed(a.out/'responses.npz',**arrays)
    receipt={'status':'ALL_ADMITTED' if all(r['admitted'] for r in rows) else 'DELIVERY_FAILED',
             'scope':'registered development root, not confirmation', 'seed':a.seed,
             'registration_sha256':sha(registration),'checkpoint_sha256':sha(a.checkpoint),'adapter_sha256':sha(adapter),
             'root_sha256':hashlib.sha256(question.encode()).hexdigest(),'question':question,'answer':answer,
             'clean':{'correct_blanks':clean_correct,'blank_count':int(mask.sum()),'blank_nll':clean_nll},
             'rows':rows,'responses_sha256':sha(a.out/'responses.npz'),'elapsed_seconds':time.perf_counter()-start}
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'seed':a.seed,'status':receipt['status'],'clean':receipt['clean']}))
    if receipt['status']!='ALL_ADMITTED': raise SystemExit(2)


if __name__=='__main__': main()
