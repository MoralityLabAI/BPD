"""Export fixed two-block native teacher gradients for observational transfer."""
import argparse,hashlib,json,os,random,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from research.bpd_foundations.fdn03.causal import PureSudokuTRM,roster,roll,head
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import digest,rollout,labels,losses

DEV=tuple(range(2273001,2273013));SMOKE=(2273091,2273092)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def configure():
    os.environ['CUDA_VISIBLE_DEVICES']='-1';torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
def teacher(seed):
    torch.manual_seed(seed);tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=2,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004);history=[]
    for _ in range(128):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        history.append(float(loss.detach()));opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True);opt.step()
    m.eval().requires_grad_(False)
    with torch.no_grad():
        rows=roll(m,roster(3),tokens)[-1];h,l,s=rows
        fidelity=float((head(m,h)[:,-1].argmax(dim=-1)==tokens[s]).float().mean())
    return m,tokens,rows,history,fidelity
def main():
    p=argparse.ArgumentParser();p.add_argument('--original',type=Path,required=True);p.add_argument('--seed-scan',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();configure()
    scan=json.loads(a.seed_scan.read_text(encoding='utf8'))
    if scan['rg_exit_code']!=1 or scan['stdout'] or scan['dev_roots']!=list(DEV) or scan['smoke_roots']!=list(SMOKE):raise ValueError('scoped seed scan mismatch')
    orig=json.loads((a.original/'export.json').read_text(encoding='utf8'))
    if sha(a.original/'base.pt')!=orig['base_sha256'] or sha(a.original/'gradients.npz')!=orig['gradients_sha256']:raise ValueError('original export mismatch')
    lens=Lens().float().eval();state=torch.load(a.original/'base.pt',weights_only=True,map_location='cpu');lens.load_state_dict(state)
    keys=sorted(dict(lens.named_parameters()));params=tuple(dict(lens.named_parameters())[k] for k in keys)
    if keys!=orig['keys'] or sum(v.numel() for v in params)!=532:raise ValueError('lens schema mismatch')
    roots=SMOKE if a.smoke else DEV;gradients=[];ids=[];records=[];start=time.monotonic();a.out.mkdir(parents=True,exist_ok=False)
    for seed in roots:
        model,tokens,(h,l,s),history,fidelity=teacher(seed)
        if len(s)!=128:raise ValueError('held-prefix roster mismatch')
        before=digest(model)
        for i in range(0,128,8):
            sl=slice(i,i+8);target=1-s[sl]
            logits=rollout(model,h[sl],l[sl],tokens,target,lambda x,y,j:lens(x,y)[-1],False)
            loss=losses(logits,labels(target,tokens)).mean();g=torch.cat([v.detach().flatten() for v in torch.autograd.grad(loss,params)])
            if not torch.isfinite(g).all() or g.norm()==0:raise ValueError(f'bad gradient for root {seed}')
            gradients.append(g.numpy());ids.append(seed)
        if digest(model)!=before or not all(torch.equal(lens.state_dict()[k],v) for k,v in state.items()):raise ValueError('frozen state changed')
        records.append({'seed':seed,'teacher_sha256':before,'tokens':tokens.tolist(),'teacher_final_loss':history[-1],
                        'teacher_initial_loss':history[0],'held_prefix_classifier_accuracy':fidelity})
        print(json.dumps({'root_completed':seed,'count':len(records),'of':len(roots)}),flush=True)
    np.savez(a.out/'gradients.npz',dev_gradients=np.stack(gradients),dev_roots=np.asarray(ids))
    receipt={'scope':'fresh exploratory two-block teacher geometry; no intervention or gate',
             'smoke':a.smoke,'roots':records,'chunks_per_root':16,'teacher_steps':128,'teacher_layers':2,
             'base_sha256':orig['base_sha256'],'original_gradients_sha256':orig['gradients_sha256'],
             'seed_scan_sha256':sha(a.seed_scan),'gradients_sha256':sha(a.out/'gradients.npz'),
             'source_sha256':sha(Path(__file__)),'torch':str(torch.__version__),'wall_seconds':time.monotonic()-start}
    (a.out/'export.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
