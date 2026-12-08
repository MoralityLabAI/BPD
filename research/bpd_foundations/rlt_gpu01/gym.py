"""Dory RLT-GPU-01. Native CUDA lens fits, matched two-visit path budget."""
import argparse, copy, hashlib, json, math, platform, random, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.bpd_foundations.fdn03.causal import PureSudokuTRM, roster, roll, head
from research.bpd_foundations.rlt01.lens import Lens, WORDS, REV, RESET
from .thermal import cooldown

SEEDS=tuple(range(1261501,1261513)); SMOKE=1261599
REV2=[i for i,w in enumerate(WORDS) if len(w)==2 and max(w)<2]
RESET2=[i for i,w in enumerate(WORDS) if len(w)==2 and max(w)>=2]


def transition(s,op):
    return s if op==0 else 1-s if op==1 else torch.full_like(s,op-2)


def labels(s,tokens):
    return torch.stack([tokens[transition(s,w[0]) if len(w)==1 else transition(transition(s,w[0]),w[1])] for w in WORDS],1)


def steer(x,d,chord):
    r=x.norm(dim=-1,keepdim=True); u=x/r
    t=d-(d*u).sum(-1,keepdim=True)*u
    c=1-chord.square()/(2*r.square())
    return r*(c*u+(1-c.square()).sqrt()*t/t.norm(dim=-1,keepdim=True))


def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def digest(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rollout(m,h,l,tokens,target,direction,repeat=False,record=False):
    """Vectorize four first and sixteen second operations. direction(l,target,visit)."""
    n=len(h); dose=l.norm(dim=-1,keepdim=True); first=dose/2 if repeat else dose
    h0=h.clone() if record else None
    ll=l if direction is None else steer(l,direction(l,target,0),first)
    op=tokens[2:6].repeat_interleave(n).reshape(-1,1)
    a,b=m.act_step(h.repeat(4,1,1),ll.repeat(4,1,1),m.encode_inputs(op))
    one=head(m,a)[:,-1].reshape(4,n,-1).transpose(0,1)
    a0=a.clone() if record else None
    t=torch.cat([transition(target,i) for i in range(4)])
    bb=steer(b,direction(b,t,1),first.repeat(4,1,1)) if repeat else b
    aa=a.reshape(4,n,*h.shape[1:]).repeat_interleave(4,0).flatten(0,1)
    b2=bb.reshape(4,n,*l.shape[1:]).repeat_interleave(4,0).flatten(0,1)
    a2,_=m.act_step(aa,b2,m.encode_inputs(op.repeat(4,1)))
    two=head(m,a2)[:,-1].reshape(16,n,-1).transpose(0,1)
    p=torch.cat((one,two),1)
    if not record: return p
    actual1=(ll-l).norm(dim=-1,keepdim=True); actual2=(bb-b).norm(dim=-1,keepdim=True)
    err=max(float((ll.norm(dim=-1)-l.norm(dim=-1)).abs().max()),float((bb.norm(dim=-1)-b.norm(dim=-1)).abs().max()),float((actual1-(0 if direction is None else first)).abs().max()),float((actual2-(first.repeat(4,1,1) if repeat else 0)).abs().max()),float((actual1.repeat(4,1,1)+actual2-(0 if direction is None else dose.repeat(4,1,1))).abs().max()))
    cert=dict(geometry=err,h_equal=bool(torch.equal(h,h0) and torch.equal(a,a0)),head=float(max((head(m,h)-head(m,h0)).abs().max(),(head(m,a)-head(m,a0)).abs().max())))
    assert cert['h_equal'] and cert['head']==0 and err<=1e-4 and torch.isfinite(p).all(),cert
    return p,cert,dict(L0=ll,L1=b,L1_edit=bb)


def losses(p,y):
    ce=F.cross_entropy(p.transpose(1,2),y,reduction='none')
    return (ce[:,REV2].max(1).values+ce[:,RESET2].mean(1))/2


def score(p,gold,cf,base):
    pred=p.argmax(-1); hit=pred==cf; correct=pred==gold
    return dict(ix=int(hit[:,:2].sum()),rev2=int(hit[:,REV2].all(1).sum()),rev_all=int(hit[:,REV].all(1).sum()),full2=int(hit[:,4:].all(1).sum()),full=int(hit.all(1).sum()),reset=int(correct[:,RESET].sum()),reset_corrupted=int((base[:,RESET]&~correct[:,RESET]).sum()),reset_recovered=int((~base[:,RESET]&correct[:,RESET]).sum()),per_word=hit.sum(0).tolist())


def teacher(seed,steps):
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004); history=[]
    for _ in range(steps):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        history.append(float(loss.detach()))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step()
    m.eval().requires_grad_(False)
    with torch.no_grad():
        tr=tuple(torch.cat(x) for x in zip(*(roll(m,roster(k),tokens)[-1] for k in (1,2))))
        dev=roll(m,roster(3),tokens)[-1]
    return m,tokens,tr,dev,Lens(),float(loss.detach()),history


def parity(m,tokens,rows,lens,device):
    """Compare CPU and requested device with identical initial values, no fitting."""
    def measure(dev):
        model=copy.deepcopy(m).to(dev); a=copy.deepcopy(lens).to(dev); h,l,s=(x.to(dev) for x in rows); t=tokens.to(dev)
        def call():
            a.zero_grad(set_to_none=True)
            p=rollout(model,h,l,t,1-s,lambda x,y,j:a(x,y)[-1],True)
            loss=losses(p,labels(1-s,t)).mean(); loss.backward(); return p,loss
        sync(dev); start=time.perf_counter(); call(); sync(dev); warm=time.perf_counter()-start
        sync(dev); start=time.perf_counter()
        for _ in range(5): p,c=call()
        sync(dev); elapsed=(time.perf_counter()-start)/5
        return p.detach().cpu(),[x.grad.detach().cpu() for x in a.parameters()],warm,elapsed
    cpu=measure(torch.device('cpu')); other=measure(device)
    torch.testing.assert_close(cpu[0],other[0],rtol=2e-4,atol=2e-4)
    assert torch.equal(cpu[0].argmax(-1),other[0].argmax(-1))
    for x,y in zip(cpu[1],other[1]): torch.testing.assert_close(x,y,rtol=2e-4,atol=2e-4)
    return dict(cpu_warm=cpu[2],device_warm=other[2],cpu_seconds=cpu[3],device_seconds=other[3],max_logit_error=float((cpu[0]-other[0]).abs().max()),max_grad_error=max(float((x-y).abs().max()) for x,y in zip(cpu[1],other[1])),argmax_equal=True)


def run(seed,device,smoke=False):
    m,tokens,tr,dev,base,teacher_loss,teacher_history=teacher(seed,8 if smoke else 128); thash=digest(m)
    check=parity(m,tokens,dev,base,device) if smoke else None
    m=m.to(device); tokens=tokens.to(device); th,tl,ts=(x.to(device) for x in tr); h,l,s=(x.to(device) for x in dev); base=base.to(device)
    centers=torch.stack([tl[ts==i].mean(0) for i in range(2)]); steps=2 if smoke else 96
    tg,tc=labels(ts,tokens),labels(1-ts,tokens); gold,cf=labels(s,tokens),labels(1-s,tokens)
    with torch.no_grad(): tb=rollout(m,th,tl,tokens,1-ts,None).argmax(-1)==tg; clean=rollout(m,h,l,tokens,1-s,None).argmax(-1)==gold
    fits={}; fitted={}; raw={'teacher_loss_history':np.asarray(teacher_history)}; arms={}; hits={}
    def lensdir(a): return lambda x,y,j:a(x,y)[-1]
    for name,repeat in [('once',False),('repeat',True)]:
        a=copy.deepcopy(base); opt=torch.optim.AdamW(a.parameters(),lr=.004,weight_decay=.01); trace=[]; sync(device); start=time.perf_counter()
        for _ in range(steps):
            z,r,n,_=a(tl,1-ts); obs=F.mse_loss(r,tl.flatten(1)/8)+F.mse_loss(z[:,0],(2*ts-1).float())+F.mse_loss(n,centers[1-ts].flatten(1)/8)
            p=rollout(m,th,tl,tokens,1-ts,lensdir(a),repeat); cost=obs+2*losses(p,tc).mean()
            trace.append(torch.stack((cost.detach(), obs.detach())))
            opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
        sync(device); elapsed=time.perf_counter()-start; fitted[name]=a
        with torch.no_grad():
            p=rollout(m,th,tl,tokens,1-ts,lensdir(a),repeat); fits[name]=dict(train=score(p,tg,tc,tb),joint_loss=float(losses(p,tc).mean()),weight_sha256=digest(a),seconds=elapsed)
            raw[name+'_train_loss']=torch.stack(trace).cpu().numpy()
    g=torch.Generator().manual_seed(seed+50000)
    def noise(shape): return torch.randn(shape,generator=g).to(device)
    v=nn.Parameter(noise((2,32))); opt=torch.optim.AdamW([v],lr=.004,weight_decay=.01)
    def fixed(x,y,j): return (2*y-1).float()[:,None,None]*v
    trace=[]; sync(device); start=time.perf_counter()
    for _ in range(steps):
        cost=losses(rollout(m,th,tl,tokens,1-ts,fixed),tc).mean(); trace.append(cost.detach()); opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
    sync(device); elapsed=time.perf_counter()-start
    with torch.no_grad():
        p=rollout(m,th,tl,tokens,1-ts,fixed); fits['fixed']=dict(train=score(p,tg,tc,tb),joint_loss=float(losses(p,tc).mean()),weight_sha256=hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest(),seconds=elapsed)
        raw['fixed_train_loss']=torch.stack(trace).cpu().numpy()
    def scalar(x,y,j): return (2*y-1).float()[:,None,None]*(centers[1]-centers[0])
    def evaluate(name,d,repeat=False,target=None):
        with torch.no_grad():
            p,cert,states=rollout(m,h,l,tokens,1-s if target is None else target,d,repeat,True)
            arms[name]=dict(score(p,gold,cf,clean),certificate=cert); hits[name]=(p.argmax(-1)==cf)[:,REV2].all(1).cpu().numpy()
            raw[name+'_logits']=p.cpu().numpy()
            for k,x in states.items(): raw[name+'_'+k]=x.cpu().numpy()
    evaluate('clean',None); evaluate('once',lensdir(fitted['once'])); evaluate('repeat',lensdir(fitted['repeat']),True)
    evaluate('once_reused',lensdir(fitted['once']),True); evaluate('repeat_once',lensdir(fitted['repeat'])); evaluate('wrong_repeat',lensdir(fitted['repeat']),True,s); evaluate('scalar',scalar); evaluate('fixed',fixed)
    for j in range(4):
        d0=noise(l.shape); d1=noise((4*len(l),*l.shape[1:])); evaluate(f'sham{j}',lambda x,y,k:d0 if k==0 else d1,True)
    # Separate privileged diagnostic: per-recipient directions, no selection of ordinary policies.
    best=torch.full((len(l),),torch.inf,device=device); selected=torch.zeros_like(l); index=torch.full((len(l),),-1,device=device,dtype=torch.long); all_losses=[]; restart_traces=[]
    for j in range(1 if smoke else 4):
        d=nn.Parameter(noise(l.shape)); opt=torch.optim.AdamW([d],lr=.03); trace=[]
        for _ in range(steps):
            recipient_cost=losses(rollout(m,h,l,tokens,1-s,lambda x,y,k:d),cf)
            trace.append(recipient_cost.detach())
            cost=recipient_cost.sum(); opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
        restart_traces.append(torch.stack(trace).cpu().numpy())
        with torch.no_grad():
            p=rollout(m,h,l,tokens,1-s,lambda x,y,k:d); c=losses(p,cf); assert torch.isfinite(c).all(); take=c<best
            best=torch.minimum(best,c); selected=torch.where(take[:,None,None],d,selected); index=torch.where(take,j,index); all_losses.append(c.cpu().numpy())
    evaluate('privileged',lambda x,y,j:selected); raw['privileged_losses']=np.stack(all_losses); raw['privileged_index']=index.cpu().numpy()
    raw['privileged_train_loss']=np.stack(restart_traces)
    assert digest(m)==thash
    raw.update({k:x.cpu().numpy() for k,x in dict(H=h,L=l,state=s,tokens=tokens,gold=gold,counterfactual=cf).items()})
    primary=float(hits['repeat'].mean()-hits['once'].mean()); shams=[float(hits[f'sham{j}'].mean()-hits['clean'].mean()) for j in range(4)]+[float(hits[f'sham{j}'].mean()-hits[f'sham{j+1}'].mean()) for j in (0,2)]
    return dict(seed=seed,teacher_sha256=thash,teacher_loss=teacher_loss,initial_lens_sha256=digest(base),parity=check,fits=fits,arms=arms,primary=primary,shams=shams,paired_gain=int((hits['repeat']&~hits['once']).sum()),paired_loss=int((~hits['repeat']&hits['once']).sum())),raw


def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',choices=['cpu','cuda'],required=True); p.add_argument('--lease-id'); p.add_argument('--smoke',action='store_true'); p.add_argument('--smoke-receipt',type=Path); p.add_argument('--out',type=Path,required=True); p.add_argument('--resume-from',type=Path); a=p.parse_args()
    if a.resume_from and (a.smoke or a.device!='cuda'):
        p.error('resume is available only for CUDA development')
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); d=torch.device(a.device)
    if d.type=='cuda':
        if not a.lease_id or not torch.cuda.is_available(): p.error('CUDA and externally verified lease ID required')
        if not a.smoke:
            if not a.smoke_receipt: p.error('CUDA smoke receipt required before development')
            r=json.loads(a.smoke_receipt.read_text())
            assert r['scope']=='engineering smoke' and r['device']=='cuda' and r['gpu']==torch.cuda.get_device_name() and r['torch']==str(torch.__version__) and r['cuda']==torch.version.cuda and r['source_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest() and r['roots'][0]['seed']==SMOKE and r['roots'][0]['parity']['argmax_equal'], 'invalid smoke receipt'
        torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False); torch.backends.cuda.enable_math_sdp(True); torch.backends.cuda.enable_cudnn_sdp(False)
        free,total=torch.cuda.mem_get_info(); assert free>=3*2**30,'less than 3 GiB free'; torch.cuda.set_per_process_memory_fraction(min(1.,2*2**30/total)); torch.cuda.reset_peak_memory_stats()
    elif not a.smoke: p.error('CPU limited to engineering smoke; development requires CUDA')
    a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}; start=time.monotonic()
    if a.resume_from:
        for i, saved in enumerate(sorted(a.resume_from.glob('root-*.json'))):
            record=json.loads(saved.read_text()); root=record['root']; seed=SEEDS[i]
            f=a.resume_from/f'raw-{seed}.npz'
            assert root['seed']==seed and hashlib.sha256(f.read_bytes()).hexdigest()==record['raw_sha256'], saved
            shutil.copyfile(f,a.out/f.name); shutil.copyfile(saved,a.out/saved.name)
            roots.append(root); hashes[f.name]=record['raw_sha256']
        if not 0<len(roots)<len(SEEDS):
            p.error('resume requires a nonempty, incomplete prefix of finished registered roots')
        print(f'Resuming after verifying {len(roots)} archived roots',flush=True)
    carried=len(roots)
    for seed in ((SMOKE,) if a.smoke else SEEDS[carried:]):
        if d.type=='cuda': cooldown()
        try: r,raw=run(seed,d,a.smoke)
        except Exception as e:
            (a.out/'failure.json').write_text(json.dumps(dict(seed=seed,error=repr(e),completed=roots),indent=2)+'\n'); raise
        f=a.out/f'raw-{seed}.npz'; np.savez(f,**raw); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); roots.append(r)
        marker=a.out/f'root-{seed}.json'
        temporary=marker.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(root=r,raw_sha256=hashes[f.name]),indent=2)+'\n')
        temporary.replace(marker)
        partial=a.out/'partial.tmp'
        partial.write_text(json.dumps(dict(roots=roots,raw_sha256=hashes),indent=2)+'\n')
        partial.replace(a.out/'partial.json')
        print(seed,r['primary'],{k:v['rev2'] for k,v in r['arms'].items()},flush=True)
    receipt=dict(scope='engineering smoke' if a.smoke else 'fresh development',device=str(d),gpu=torch.cuda.get_device_name() if d.type=='cuda' else None,lease_id=a.lease_id,python=platform.python_version(),torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,wall_seconds=time.monotonic()-start,peak_allocated=torch.cuda.max_memory_allocated() if d.type=='cuda' else None,peak_reserved=torch.cuda.max_memory_reserved() if d.type=='cuda' else None,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),carried_roots=carried,raw_sha256=hashes,roots=roots)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if not a.smoke:
        spec=dict(schema_version=1,experiment_id='BPD-RLT-GPU-01',independent_unit='independently fitted model/symbol root in one unary algebra',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/128',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['primary']),sham_effects=list(map(str,r['shams']))) for r in roots])
        (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')

if __name__=='__main__': main()
