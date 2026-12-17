"""Development interventions on the native first attention output projection."""
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from mechinterp.bpd.components import TiedComponentLinear
from mechinterp.loopscope02.scripts import trm_sudoku as native
from research_gym.nocot_recurrence_02.sudoku import DEPTHS, bank


def model_for(tag, path):
    digest = hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
    assert digest == native.TRM_CHECKPOINTS[tag]['sha256']
    return native.PureSudokuTRM.from_state_dict(torch.load(path, weights_only=True, map_location='cpu'), dtype=torch.float32)


def fit(model, tag, out):
    linear = model.layers[0].o_proj
    samples = []
    hook = linear.register_forward_pre_hook(lambda _, args: samples.append(args[0][0, ::12].detach().clone()))
    roots = bank(8109000, 8)
    with torch.no_grad():
        for question, _ in roots:
            emb = model.encode_inputs(native.encode_questions([question], 'cpu'))
            h,l = model.init_states(1)
            for _ in range(2):
                h,l = model.act_step(h,l,emb)
    hook.remove()
    x = torch.cat(samples)
    native_factors = TiedComponentLinear(linear, c=64)
    rng = torch.Generator().manual_seed(81100)
    opt = torch.optim.AdamW([native_factors.V, native_factors.U], lr=.0002, weight_decay=0.)
    v0 = native_factors.V.detach().clone()
    for _ in range(128):
        a = x[torch.randint(len(x),(128,),generator=rng)]
        loss = F.mse_loss(a @ native_factors.V @ native_factors.U, F.linear(a,linear.weight.detach()))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    v,u = native_factors.V.detach(),native_factors.U.detach()
    displacement=float((v-v0).norm())
    assert displacement>0
    torch.save(dict(V=v,U=u),out/'factors.pt')
    meta={'checkpoint_sha256':native.TRM_CHECKPOINTS[tag]['sha256'], 'source': 'native TiedComponentLinear; activation-weighted reconstruction only',
          'site':'layers.0.o_proj','training_steps':128,'calibration_questions':[q for q,_ in roots],
          'relative_weight_residual':float(((v@u).T-linear.weight.detach()).norm()/linear.weight.detach().norm()),
          'fit_relative_output_residual':float((x@v@u-linear(x).detach()).norm()/linear(x).detach().norm()),
          'v_displacement':displacement, 'components':64,'rank':8,
          'factor_file_sha256':hashlib.file_digest((out/'factors.pt').open('rb'),'sha256').hexdigest()}
    (out/'fit.json').write_text(json.dumps(meta))


GROUPS = {'selection':['bpd_keep','rand_keep','svd_keep','shuffled_keep'],
          'structure':['reconstruction','sham','rotated_keep','rescaled_keep'],
          'ablation':['ablate','random_ablate','early_ablate','late_ablate'],
          'state':['reset_high','reset_low']}


def replacement(model,v,u,arm):
    w = model.layers[0].o_proj.weight.detach()
    rank=8
    idx=(v.norm(dim=0)*u.norm(dim=1)).argsort(descending=True,stable=True)
    rand=torch.randperm(v.shape[1],generator=torch.Generator().manual_seed(6043))[:rank]
    keep=idx[:rank]
    if arm in ('rand_keep','random_ablate'):
        keep=rand
    elif arm=='shuffled_keep':
        keep=idx.roll(32)[:rank]
    elif arm=='rotated_keep':
        q=torch.linalg.qr(torch.randn(64,64,generator=torch.Generator().manual_seed(51819))).Q
        v,u=v@q,q.T@u
        keep=(v.norm(dim=0)*u.norm(dim=1)).argsort(descending=True)[:rank]
    elif arm=='rescaled_keep':
        scale=torch.linspace(.5,2.,64)
        v,u=v*scale,u/scale[:,None]
    if arm=='svd_keep':
        a,s,b=torch.linalg.svd(w,full_matrices=False)
        v,u=b[:rank].T,s[:rank,None]*a[:,:rank].T
    elif arm!='reconstruction':
        if arm=='sham':
            full=(v@u).T
            altered=full+(w-full)
        elif 'ablate' in arm:
            altered=w-(v[:,keep]@u[keep]).T
        elif arm.startswith('reset'):
            altered=w
        else:
            altered=None
        if altered is not None:
            linear=nn.Linear(512,512,bias=False)
            linear.weight.copy_(altered)
            return linear, 512
        v,u=v[:,keep],u[keep]
    return product(v,u), v.shape[1]


def product(v,u):
    layers=nn.Sequential(nn.Linear(512,v.shape[1],bias=False),nn.Linear(v.shape[1],512,bias=False))
    layers[0].weight.copy_(v.T)
    layers[1].weight.copy_(u.T)
    return layers


@torch.no_grad()
def capture(model, tag, group, out):
    meta=json.loads((out/'fit.json').read_text())
    assert meta['checkpoint_sha256']==native.TRM_CHECKPOINTS[tag]['sha256']
    assert meta['factor_file_sha256']==hashlib.file_digest((out/'factors.pt').open('rb'),'sha256').hexdigest()
    factors=torch.load(out/'factors.pt',weights_only=True)
    dense=model.layers[0].o_proj
    visits=[]
    hooks=[layer.register_forward_hook(lambda *_:visits.append(1)) for layer in model.layers]
    roots=bank(8107000,16)
    with (out/(group+'.jsonl')).open('x') as dst:
        for arm in GROUPS[group]:
            model.layers[0].o_proj=dense
            module, rank=replacement(model,factors['V'],factors['U'],arm)
            for question, gold in roots:
                emb=model.encode_inputs(native.encode_questions([question],'cpu'))
                h,l=model.init_states(1)
                visits.clear()
                start=time.perf_counter()
                altered_calls=0
                for d in range(1,17):
                    live=(arm!='early_ablate' or d==1) and (arm!='late_ablate' or d==2)
                    model.layers[0].o_proj=module if live else dense
                    if d>1 and arm.startswith('reset'):
                        h0,l0=model.init_states(1)
                        if arm=='reset_high':
                            h=h0
                        else:
                            l=l0
                    h,l=model.act_step(h,l,emb)
                    if live:
                        altered_calls+=21
                    if d in DEPTHS:
                        pred=''.join(map(str,(model.digit_logits(h).argmax(-1)[0]+1).tolist()))
                        assert len(visits)==42*d
                        t,hs,m=model.total_len,512,1536
                        flops=len(visits)*(8*t*hs**2+6*t*hs*m+4*t*t*hs)
                        if rank!=512:
                            flops+=altered_calls*2*t*(2*hs*rank-hs**2)
                        dst.write(json.dumps(dict(root=question,target=gold,prediction=pred,arm=arm,depth=d,
                            correct=pred==gold,visits=len(visits),source_components=64,executed_rank=rank,
                            generated_tokens=0,core_matmul_flops=flops,latency_ms=(time.perf_counter()-start)*1000,
                            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))+'\n')
                dst.flush()
    for hook in hooks:
        hook.remove()
    model.layers[0].o_proj=dense


if __name__=='__main__':
    tag,path,mode,directory=sys.argv[1:]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out=Path(directory)
    out.mkdir(exist_ok=True)
    model=model_for(tag,Path(path))
    if mode=='fit':
        fit(model,tag,out)
    else:
        capture(model,tag,mode,out)
