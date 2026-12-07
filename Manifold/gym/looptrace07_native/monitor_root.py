"""One native local-projection monitoring engineering root; no safety classifier."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mechinterp.dark_fiber_gyms.sudoku_roster import generate_diverse_solution, delete_clues, count_solutions
from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .fit_sudoku import before_final, validate
from .matched_controls import matched_output_controls


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def hadamard(dim):
    if dim<1 or dim & (dim-1): raise ValueError('Hadamard dimension must be a power of two')
    h=torch.ones((1,1),dtype=torch.float32)
    while h.shape[0]<dim:
        h=torch.cat((torch.cat((h,h),dim=1),torch.cat((h,-h),dim=1)),dim=0)
    return h/math.sqrt(dim)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    start=time.perf_counter();torch.set_num_threads(1)
    root=Path(__file__).resolve().parent
    registration=root/'LT07L_REGISTRATION.json'
    reg=json.loads(registration.read_text(encoding='utf-8'))
    adapter=root/'fit_receipts/adapter.npz'
    if a.seed not in reg['calibration_seeds']+reg['evaluation_seeds'] or sha(a.checkpoint)!=reg['checkpoint_sha256'] or sha(adapter)!=reg['adapter_sha256']:
        raise ValueError('unregistered input')
    a.out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(a.seed);answer=generate_diverse_solution(rng);question=delete_clues(answer,30,rng)
    if question is None:
        (a.out/'receipt.json').write_text(json.dumps({'status':'GENERATION_FAILED','seed':a.seed})+'\n')
        raise SystemExit(2)
    validate(question,answer)
    if count_solutions(question)!=1: raise ValueError('solver uniqueness failure')
    model=trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),dtype=torch.float32).eval()
    model.requires_grad_(False)
    with np.load(adapter,allow_pickle=False) as z: delta=torch.from_numpy(z['delta'].copy())
    edits=[('fit',delta)]+[(f'control_{i}',d) for i,(d,_) in enumerate(matched_output_controls(delta))]
    state=before_final(model,question);module=model.layers[0].o_proj;capture=[]
    def hook(_m,inputs,out):
        capture.append((inputs[0].detach().clone(),out.detach().clone()))
        return out
    with torch.inference_mode():
        with module.register_forward_hook(hook): h=model.run_l_level(*state)
        logits=model.digit_logits(h)
        xfull=model.encode_inputs(trm.encode_questions([question],'cpu')); hh,ll=model.init_states(1);hh,ll=model.act_step(hh,ll,xfull)
        if len(capture)!=1 or not torch.equal(logits,model.digit_logits(hh)):
            raise ValueError('capture or clean ACT parity failure')
        inputs,output=capture[0]
        if not torch.equal(F.linear(inputs,module.weight),output): raise ValueError('clean projection parity failure')
        gen=torch.Generator().manual_seed(761390)
        selected=torch.randperm(inputs.shape[1],generator=gen)[:96]
        x=inputs[0,selected].float();clean=output[0,selected].float()
        transform=hadamard(clean.shape[-1]);sign=torch.randint(0,2,(clean.shape[-1],),generator=gen).float().mul_(2).sub_(1)
        permutation=torch.randperm(clean.shape[-1],generator=gen)
        q=(sign[:,None]*transform)[:,permutation]
        if not torch.allclose(q.T@q,torch.eye(q.shape[1]),atol=2e-6,rtol=0): raise ValueError('nonorthogonal sketch')
        edited=[];delivery=[]
        for name,d in edits:
            y=F.linear(x,module.weight.float()+d)
            direct=F.linear(x,d);actual=y-clean;n=direct.norm().item()
            error=(actual-direct).norm().item()/n if n else float('inf')
            edited.append(y);delivery.append({'arm':name,'relative_l2':error,'admitted':error<=.01})
        if not all(z['admitted'] for z in delivery):
            (a.out/'receipt.json').write_text(json.dumps({'status':'DELIVERY_FAILED','seed':a.seed,'delivery':delivery},indent=2)+'\n')
            raise SystemExit(2)
        scores={};seed_map={};scale=clean.square().mean().sqrt().clamp_min(1e-8)
        for ri,(regime,sigma) in enumerate(reg['precision_regimes'].items()):
            scores[regime]={}
            for ai,(name,y) in enumerate([('zero',clean),*zip((z[0] for z in edits),edited)]):
                noise_seed=a.seed*100+ri*10+ai;g=torch.Generator().manual_seed(noise_seed)
                c=clean if regime=='fp32' else clean.bfloat16().float()
                e=y if regime=='fp32' else y.bfloat16().float()
                c=c+sigma*scale*torch.randn(c.shape,generator=g)
                e=e+sigma*scale*torch.randn(e.shape,generator=g)
                cp=c@q;diff=(e-c)@q
                scores[regime][name]={}
                for n,pdim in reg['budgets']:
                    score=diff[:n,:pdim].square().mean().sqrt()/cp[:n,:pdim].square().mean().sqrt().clamp_min(1e-8)
                    scores[regime][name][f'{n}x{pdim}']=float(score)
                seed_map[f'{regime}:{name}']=noise_seed
    arrays={'input':x.numpy(),'clean':clean.numpy(),'selected':selected.numpy(),'sketch_sign':sign.numpy(),'sketch_permutation':permutation.numpy()}
    for (name,_),y in zip(edits,edited): arrays['edited_'+name]=y.numpy()
    np.savez_compressed(a.out/'measurements.npz',**arrays)
    result={'status':'ALL_ADMITTED','scope':reg['scope'],'seed':a.seed,
            'split':'calibration' if a.seed in reg['calibration_seeds'] else 'evaluation',
            'registration_sha256':sha(registration),'checkpoint_sha256':sha(a.checkpoint),'adapter_sha256':sha(adapter),
            'root_sha256':hashlib.sha256(question.encode()).hexdigest(),'question':question,'answer':answer,
            'delivery':delivery,'noise_seed_map':seed_map,'scores':scores,
            'measurements_sha256':sha(a.out/'measurements.npz'),'elapsed_seconds':time.perf_counter()-start}
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'seed':a.seed,'status':result['status'],'split':result['split']}))


if __name__=='__main__':main()
