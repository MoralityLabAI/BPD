"""Export one-block teachers sharing two-block initial parameters and symbols."""
import argparse,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from research.bpd_foundations.fdn03.causal import PureSudokuTRM,roster,roll,head
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import digest,rollout,labels,losses
from research.bpd_foundations.overnight3050.export_depth_transfer import configure,sha,DEV,SMOKE
def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def teacher(seed):
    torch.manual_seed(seed);tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    kwargs=dict(hidden_size=32,num_heads=4,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1)
    ref=PureSudokuTRM(l_layers=2,**kwargs).cpu().float();reference={k:v.detach().clone() for k,v in ref.state_dict().items()};del ref
    m=PureSudokuTRM(l_layers=1,**kwargs).cpu().float();subset={k:reference[k] for k in m.state_dict()}
    m.load_state_dict(subset,strict=True);shared_hash=state_digest(subset)
    if digest(m)!=shared_hash:raise ValueError('shared initialization mismatch')
    del reference,subset
    opt=torch.optim.AdamW(m.parameters(),lr=.004);history=[]
    for _ in range(128):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        history.append(float(loss.detach()));opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
    m.eval().requires_grad_(False)
    with torch.no_grad():
        rows=roll(m,roster(3),tokens)[-1];h,l,s=rows
        fidelity=float((head(m,h)[:,-1].argmax(dim=-1)==tokens[s]).float().mean())
    return m,tokens,rows,history,fidelity,shared_hash
def main():
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--paired-two-block',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();configure()
    orig=json.loads((a.original/'export.json').read_text(encoding='utf8'));other=json.loads((a.paired_two_block/'export.json').read_text(encoding='utf8'))
    roots=SMOKE if a.smoke else DEV
    if other['smoke']!=a.smoke or [r['seed'] for r in other['roots']]!=list(roots) or sha(a.paired_two_block/'gradients.npz')!=other['gradients_sha256']:raise ValueError('paired source mismatch')
    if sha(a.original/'base.pt')!=orig['base_sha256'] or sha(a.original/'gradients.npz')!=orig['gradients_sha256']:raise ValueError('frozen base mismatch')
    lens=Lens().float().eval();state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');lens.load_state_dict(state)
    keys=sorted(dict(lens.named_parameters()));params=tuple(dict(lens.named_parameters())[k] for k in keys)
    if keys!=orig['keys'] or sum(v.numel() for v in params)!=532:raise ValueError('lens schema mismatch')
    gradients=[];ids=[];records=[];start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    for item in other['roots']:
        seed=item['seed'];model,tokens,(h,l,s),history,fidelity,shared=teacher(seed)
        if tokens.tolist()!=item['tokens'] or len(s)!=128:raise ValueError('paired symbol roster mismatch')
        before=digest(model)
        for i in range(0,128,8):
            sl=slice(i,i+8);target=1-s[sl]
            logits=rollout(model,h[sl],l[sl],tokens,target,lambda x,y,j:lens(x,y)[-1],False)
            loss=losses(logits,labels(target,tokens)).mean();g=torch.cat([v.detach().flatten() for v in torch.autograd.grad(loss,params)])
            if not torch.isfinite(g).all() or g.norm()==0:raise ValueError(f'bad gradient for root {seed}')
            gradients.append(g.numpy());ids.append(seed)
        if digest(model)!=before or not all(torch.equal(lens.state_dict()[k],v) for k,v in state.items()):raise ValueError('frozen state changed')
        records.append({'seed':seed,'teacher_sha256':before,'tokens':tokens.tolist(),'shared_initial_sha256':shared,
                        'teacher_initial_loss':history[0],'teacher_final_loss':history[-1],'held_prefix_classifier_accuracy':fidelity})
        print(json.dumps({'paired_root_completed':seed,'count':len(records),'of':len(roots)}),flush=True)
    np.savez(a.out/'gradients.npz',dev_gradients=np.stack(gradients),dev_roots=np.asarray(ids))
    receipt={'scope':'paired one-block control, same roots and shared initial parameters; no intervention or gate',
             'smoke':a.smoke,'roots':records,'teacher_steps':128,'teacher_layers':1,'chunks_per_root':16,
             'base_sha256':orig['base_sha256'],'paired_two_block_export_sha256':sha(a.paired_two_block/'export.json'),
             'paired_two_block_gradients_sha256':other['gradients_sha256'],'gradients_sha256':sha(a.out/'gradients.npz'),
             'source_sha256':sha(Path(__file__)),'torch':str(torch.__version__),'wall_seconds':time.monotonic()-start}
    (a.out/'export.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
