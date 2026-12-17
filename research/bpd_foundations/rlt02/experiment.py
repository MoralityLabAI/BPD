"""RLT02: train-only per-matrix update matching, bounded joint continuation loss."""
import argparse, copy, hashlib, json, platform, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.bpd_foundations.fdn03.causal import PureSudokuTRM, roster, roll, head
from research.bpd_foundations.rlt01.lens import Lens, rotate, labels, future, digest, WORDS, REV, RESET

SEEDS=tuple(range(1261401,1261413)); SMOKE=1261499


def batch_future(m,h,l,tokens,two=True):
    n=len(h); op=tokens[2:6].repeat_interleave(n).reshape(-1,1)
    a,b=m.act_step(h.repeat(4,1,1),l.repeat(4,1,1),m.encode_inputs(op))
    one=head(m,a)[:,-1].reshape(4,n,-1).transpose(0,1)
    if not two: return one
    # Each first-operation block is repeated four times for its second operations.
    a=a.reshape(4,n,*h.shape[1:]).repeat_interleave(4,dim=0).flatten(0,1)
    b=b.reshape(4,n,*l.shape[1:]).repeat_interleave(4,dim=0).flatten(0,1)
    op=op.repeat(4,1)
    a,b=m.act_step(a,b,m.encode_inputs(op))
    two=head(m,a)[:,-1].reshape(16,n,-1).transpose(0,1)
    return torch.cat((one,two),dim=1)


def joint_ce(p,y,joint):
    ce=F.cross_entropy(p.transpose(1,2),y,reduction='none')
    return (ce[:,REV].max(1).values.mean()+ce[:,RESET].mean())/2 if joint else ce.mean()


def objective(m,a,h,l,s,tokens,centers,joint):
    z,recon,next_,d=a(l,1-s)
    obs=F.mse_loss(recon,l.flatten(1)/8)+F.mse_loss(z[:,0],(2*s-1).float())+F.mse_loss(next_,centers[1-s].flatten(1)/8)
    p=batch_future(m,h,rotate(l,d),tokens,joint)
    return obs+2*joint_ce(p,labels(1-s,tokens,WORDS if joint else WORDS[:4]),joint)


def rms(x): return float(x.square().mean().sqrt())


def step(opt,params,reference=None):
    before=[p.detach().clone() for p in params]; opt.step()
    proposed=[rms(p.detach()-b) for p,b in zip(params,before)]; scales=[1.]*len(params)
    if reference is not None:
        with torch.no_grad():
            for i,(p,b,target,v) in enumerate(zip(params,before,reference,proposed)):
                if v==0 and target>0: raise ValueError('zero Muon proposal')
                scales[i]=target/v if v else 1.
                p.copy_(b+(p-b)*scales[i])
    actual=[rms(p.detach()-b) for p,b in zip(params,before)]
    if reference is not None: assert max(abs(x-y) for x,y in zip(actual,reference))<1e-7
    return proposed,actual,scales


def scores(p,gold,cf,base):
    pred=p.argmax(-1); hit=pred==cf; correct=pred==gold
    return dict(ix=int(hit[:,:2].sum()),both=int(hit[:,:2].all(1).sum()),rev_all=int(hit[:,REV].all(1).sum()),full=int(hit.all(1).sum()),reset=int(correct[:,RESET].sum()),clean_ix=int(correct[:,:2].sum()),reset_corrupted=int((base[:,RESET]&~correct[:,RESET]).sum()),reset_recovered=int((~base[:,RESET]&correct[:,RESET]).sum()),per_word=hit.sum(0).tolist())


def run(seed,teacher_steps,lens_steps):
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for _ in range(teacher_steps):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step()
    m.eval().requires_grad_(False); teacher_hash=digest(m)
    with torch.no_grad():
        th,tl,ts=(torch.cat(x) for x in zip(*(roll(m,roster(k),tokens)[-1] for k in (1,2))))
        centers=torch.stack([tl[ts==i].mean(0) for i in range(2)])
        tg,tc=labels(ts,tokens),labels(1-ts,tokens); tb=batch_future(m,th,tl,tokens).argmax(-1)==tg
    base=Lens(); fitted={}; train_dirs={}; fits={}; traces={}; ref=None
    for name,joint,muon in [('A1',False,False),('A2',True,False),('M0',True,True),('MC',True,True)]:
        a=copy.deepcopy(base); params=list(a.parameters()); trace=[]
        opt=torch.optim.Muon(params,lr=.004,weight_decay=.01,adjust_lr_fn='match_rms_adamw') if muon else torch.optim.AdamW(params,lr=.004,weight_decay=.01)
        start=time.monotonic()
        for i in range(lens_steps):
            cost=objective(m,a,th,tl,ts,tokens,centers,joint)
            assert torch.isfinite(cost); opt.zero_grad(set_to_none=True); cost.backward()
            proposed,actual,scales=step(opt,params,ref[i] if name=='MC' else None)
            trace.append([proposed,actual,scales])
        if name=='A2': ref=[t[1] for t in trace]
        traces[name]=np.asarray(trace); fitted[name]=a
        with torch.no_grad():
            d=a(tl,1-ts)[-1]; train_dirs[name]=d
            fits[name]=dict(loss=float(objective(m,a,th,tl,ts,tokens,centers,joint)),joint_loss=float(objective(m,a,th,tl,ts,tokens,centers,True)),weight_sha256=digest(a),seconds=time.monotonic()-start)
    g=torch.Generator().manual_seed(seed+50000)
    v=nn.Parameter(torch.randn((2,32),generator=g)); opt=torch.optim.AdamW([v],lr=.004,weight_decay=.01)
    train_sign=(1-2*ts).float()[:,None,None]; start=time.monotonic()
    for _ in range(lens_steps):
        cost=joint_ce(batch_future(m,th,rotate(tl,train_sign*v),tokens),tc,True)
        opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
    fits['fixed']=dict(loss=float(cost.detach()),seconds=time.monotonic()-start,weight_sha256=hashlib.sha256(v.detach().numpy().tobytes()).hexdigest())
    with torch.no_grad():
        train_dirs['scalar']=train_sign*(centers[1]-centers[0]); train_dirs['fixed']=train_sign*v.detach()
        for name,d in train_dirs.items(): fits.setdefault(name,{})['train']=scores(batch_future(m,th,rotate(tl,d),tokens),tg,tc,tb)
        # Development recipients only constructed after fitting.
        h,l,s=roll(m,roster(3),tokens)[-1]; sign=(1-2*s).float()[:,None,None]
        directions={name:a(l,1-s)[-1] for name,a in fitted.items()}
        directions['wrong_MC']=fitted['MC'](l,s)[-1]; directions['scalar']=sign*(centers[1]-centers[0]); directions['fixed']=sign*v.detach()
        for j in range(4): directions[f'sham{j}']=torch.randn(l.shape,generator=g)
        truth,cf=labels(s,tokens),labels(1-s,tokens); h0=h.clone(); head0=head(m,h0).detach(); base_correct=batch_future(m,h,l,tokens).argmax(-1)==truth
        raw=dict(state=s.numpy(),tokens=tokens.numpy(),gold=truth.numpy(),counterfactual=cf.numpy(),H=h.numpy(),L=l.numpy(),**{k+'_trace':v for k,v in traces.items()})
        arms={}; hits={}
        for name in ['clean',*directions]:
            ll=l if name=='clean' else rotate(l,directions[name]); p=batch_future(m,h,ll,tokens)
            cert=dict(h_equal=bool(torch.equal(h,h0)),head=float((head(m,h)-head0).abs().max()),radius=float((ll.norm(dim=-1)-l.norm(dim=-1)).abs().max()),chord=float(((ll-l).norm(dim=-1)-(0 if name=='clean' else l.norm(dim=-1))).abs().max()))
            assert cert['h_equal'] and max(cert['head'],cert['radius'],cert['chord'])<=1e-4 and digest(m)==teacher_hash
            assert torch.isfinite(p).all(); arms[name]=dict(scores(p,truth,cf,base_correct),certificate=cert); hits[name]=(p.argmax(-1)==cf)[:,REV].all(1)
            raw[name+'_logits']=p.numpy(); raw[name+'_L']=ll.numpy()
    primary=(arms['MC']['rev_all']-arms['M0']['rev_all'])/128
    shams=[(arms[f'sham{j}']['rev_all']-arms['clean']['rev_all'])/128 for j in range(4)]+[(arms[f'sham{j}']['rev_all']-arms[f'sham{j+1}']['rev_all'])/128 for j in (0,2)]
    return dict(seed=seed,teacher_sha256=teacher_hash,teacher_loss=float(loss.detach()),fits=fits,arms=arms,primary=primary,shams=shams,paired_gain=int((hits['MC']&~hits['M0']).sum()),paired_loss=int((~hits['MC']&hits['M0']).sum())),raw


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}; start=time.monotonic()
    for seed in ((SMOKE,) if a.smoke else SEEDS):
        try: r,raw=run(seed,8 if a.smoke else 128,2 if a.smoke else 96)
        except Exception as e:
            (a.out/'failure.json').write_text(json.dumps(dict(seed=seed,error=repr(e),completed=roots),indent=2)+'\n'); raise
        f=a.out/f'raw-{seed}.npz'; np.savez(f,**raw); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); roots.append(r)
        print(seed,r['primary'],{k:v['rev_all'] for k,v in r['arms'].items()},flush=True)
    receipt=dict(scope='engineering smoke' if a.smoke else 'development only',python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,threads=1,wall_seconds=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),raw_sha256=hashes,roots=roots)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if not a.smoke:
        spec=dict(schema_version=1,experiment_id='BPD-RLT-02',independent_unit='independently fitted model and symbol mapping in fixed unary algebra',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/128',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['primary']),sham_effects=list(map(str,r['shams']))) for r in roots])
        (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')

if __name__=='__main__': main()
