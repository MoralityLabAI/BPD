"""Compare BF16 inference to a BF16-weight/FP32-compute delivery alternative."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from mechinterp.loopscope02.scripts import trm_sudoku as trm
from .tinylora import TinyLoRA, normalize_delta


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    start=time.perf_counter()
    torch.set_num_threads(1)
    digest=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    if digest!=trm.TRM_CHECKPOINTS['gaoxin492']['sha256']:
        raise ValueError('checkpoint mismatch')
    model=trm.PureSudokuTRM.from_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=True),dtype=torch.bfloat16).eval()
    model.requires_grad_(False)
    question='53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79'
    def run(delta=None):
        calls=[]
        def hook(_module,inputs,output):
            request=F.linear(inputs[0],delta)
            edited=output+request
            actual=edited-output
            n=request.norm().item()
            calls.append({'visit':len(calls),'relative_l2':(actual-request).norm().item()/n if n else None})
            return edited
        handle=model.layers[0].o_proj.register_forward_hook(hook) if delta is not None else None
        try:
            x=model.encode_inputs(trm.encode_questions([question],'cpu'))
            h,l=model.init_states(1)
            h,l=model.act_step(h,l,x)
            return model.digit_logits(h),calls
        finally:
            if handle is not None: handle.remove()
    with torch.inference_mode():
        bf16,_=run()
        # BF16-represented parameters promoted to FP32; this changes compute semantics.
        model.float()
        master,_=run()
        coords=torch.nn.Parameter(torch.tensor([.3,-.2,.1,.4]))
        adapter=TinyLoRA(model.layers[0].o_proj.weight,coords,rank=2,seed=7002)
        delta=normalize_delta(adapter.delta(),model.layers[0].o_proj.weight,.01)
        edited,calls=run(delta)
    gap=(master-bf16).abs()
    result={'scope':'one exposed-board precision engineering diagnostic, no task effect',
            'checkpoint_sha256':digest,'precision':'BF16-represented weights promoted to FP32 compute',
            'site':'layers.0.o_proj.weight','mode':'persistent','relative_weight_frobenius':float(delta.norm()/model.layers[0].o_proj.weight.norm()),
            'clean_bf16_vs_promoted_max_abs_digit_logit':float(gap.max()),
            'clean_bf16_vs_promoted_relative_l2':float(gap.norm()/bf16.norm()),
            'clean_argmax_disagreements':int((bf16.argmax(-1)!=master.argmax(-1)).sum()),
            'delivery_pass':len(calls)==21 and all(c['relative_l2'] is not None and c['relative_l2']<=.01 for c in calls),
            'calls':calls,'edited_logits_finite':bool(torch.isfinite(edited).all()),
            'elapsed_seconds':time.perf_counter()-start}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))
    if not result['delivery_pass']: raise SystemExit(2)


if __name__=='__main__':
    main()
