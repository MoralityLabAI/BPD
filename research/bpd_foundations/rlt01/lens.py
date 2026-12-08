"""BPD-RLT-01: frozen TRM, equal-dose causal writeback, CPU only."""
import argparse, copy, hashlib, itertools, json, math, platform, random, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from research.bpd_foundations.fdn03.causal import TABLE, PureSudokuTRM, roster, roll, head

SEEDS = tuple(range(1261301, 1261313))
SMOKE = 1261399
WORDS = tuple((i,) for i in range(4)) + tuple(itertools.product(range(4), repeat=2))
REV = [i for i,w in enumerate(WORDS) if max(w)<2]
RESET = [i for i,w in enumerate(WORDS) if max(w)>=2]
ANGLE = math.pi/3


def rotate(x, d):
    r=x.norm(dim=-1,keepdim=True); u=x/r
    t=d-(d*u).sum(-1,keepdim=True)*u
    n=t.norm(dim=-1,keepdim=True)
    if not bool((n>1e-9).all()): raise ValueError('degenerate tangent')
    return math.cos(ANGLE)*x+math.sin(ANGLE)*r*t/n


def labels(s,tokens,words=WORDS):
    out=[]
    for w in words:
        b=s
        for op in w: b=TABLE[op,b]
        out.append(tokens[b])
    return torch.stack(out,1)


def future(m,h,l,tokens,words=WORDS):
    cache={(): (h,l)}; out=[]
    for w in words:
        if w not in cache:
            a,b=cache[w[:-1]]
            cache[w]=m.act_step(a,b,m.encode_inputs(tokens[w[-1]+2].expand(len(h),1)))
        out.append(head(m,cache[w][0])[:,-1])
    return torch.stack(out,1)


class Lens(nn.Module):
    def __init__(self):
        super().__init__()
        self.E=nn.Linear(64,4,bias=False)
        self.D=nn.Linear(4,64,bias=False)
        self.R=nn.Linear(5,4,bias=False)
    def forward(self,l,target):
        z=self.E(l.flatten(1)/8)
        dz=torch.tanh(self.R(torch.cat((z,(2*target-1).float()[:,None]),1)))
        return z,self.D(z),self.D(z+dz),self.D(dz).reshape_as(l)


def causal_loss(m,h,l,tokens,target):
    p=future(m,h,l,tokens,WORDS[:4]); y=labels(target,tokens,WORDS[:4])
    return F.cross_entropy(p.flatten(0,1),y.flatten())


def digest(m):
    h=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()):
        h.update(k.encode()); h.update(v.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(seed,teacher_steps,lens_steps):
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for _ in range(teacher_steps):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step()
    m.eval().requires_grad_(False); teacher_hash=digest(m)
    with torch.no_grad():
        th,tl,ts=(torch.cat(x) for x in zip(*(roll(m,roster(k),tokens)[-1] for k in (1,2))))
        h,l,s=roll(m,roster(3),tokens)[-1]
        centers=torch.stack([tl[ts==i].mean(0) for i in range(2)])
    base=Lens(); directions={}; fits={}; raw={}
    for name,causal,muon in [('A',False,False),('B',False,True),('C',True,False),('D',True,True)]:
        a=copy.deepcopy(base)
        opt=(torch.optim.Muon(a.parameters(),lr=.004,weight_decay=.01,adjust_lr_fn='match_rms_adamw') if muon else torch.optim.AdamW(a.parameters(),lr=.004,weight_decay=.01))
        start=time.monotonic()
        for _ in range(lens_steps):
            z,recon,next_,d=a(tl,1-ts)
            obs=F.mse_loss(recon,tl.flatten(1)/8)+F.mse_loss(z[:,0],(2*ts-1).float())+F.mse_loss(next_,centers[1-ts].flatten(1)/8)
            cost=obs+2*causal_loss(m,th,rotate(tl,d),tokens,1-ts) if causal else obs
            opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
        with torch.no_grad():
            z,_,_,directions[name]=a(l,1-s)
            fits[name]=dict(loss=float(cost),state_readout=int(((z[:,0]>0).long()==s).sum()),weight_sha256=digest(a),seconds=time.monotonic()-start)
            if name=='D': directions['shuffled_D']=a(l,s)[-1]
    sign=(1-2*s).float()[:,None,None]; train_sign=(1-2*ts).float()[:,None,None]
    directions['scalar']=sign*(centers[1]-centers[0])
    g=torch.Generator().manual_seed(seed+50000)
    v=nn.Parameter(torch.randn((2,32),generator=g)); opt=torch.optim.AdamW([v],lr=.004,weight_decay=.01)
    start=time.monotonic()
    for _ in range(lens_steps):
        cost=causal_loss(m,th,rotate(tl,train_sign*v),tokens,1-ts)
        opt.zero_grad(set_to_none=True); cost.backward(); opt.step()
    fits['fixed']=dict(loss=float(cost.detach()),seconds=time.monotonic()-start)
    directions['fixed']=sign*v.detach()
    for j in range(4): directions[f'sham{j}']=torch.randn(l.shape,generator=g)
    truth,cf=labels(s,tokens),labels(1-s,tokens); raw.update(state=s.numpy(),tokens=tokens.numpy(),gold=truth.numpy(),counterfactual=cf.numpy())
    scores={}; hits={}; clean_correct=None; h0=h.clone(); head0=head(m,h0).detach()
    with torch.no_grad():
        for name in ['clean',*directions]:
            ll=l if name=='clean' else rotate(l,directions[name])
            cert=dict(h_equal=bool(torch.equal(h,h0)),head=float((head(m,h)-head0).abs().max()),radius=float((ll.norm(dim=-1)-l.norm(dim=-1)).abs().max()),chord=float(((ll-l).norm(dim=-1)-(0 if name=='clean' else l.norm(dim=-1))).abs().max()))
            assert cert['h_equal'] and max(cert['head'],cert['radius'],cert['chord'])<=1e-4,cert
            assert digest(m)==teacher_hash
            p=future(m,h,ll,tokens); assert torch.isfinite(p).all(); pred=p.argmax(-1)
            hit=pred==cf; correct=pred==truth
            if name=='clean': clean_correct=correct
            hits[name]=hit[:,:2].all(1)
            scores[name]=dict(ix=int(hit[:,:2].sum()),both=int(hits[name].sum()),rev_all=int(hit[:,REV].all(1).sum()),full=int(hit.all(1).sum()),reset=int(correct[:,RESET].sum()),clean_ix=int(correct[:,:2].sum()),reset_corrupted=int((clean_correct[:,RESET]&~correct[:,RESET]).sum()),reset_recovered=int((~clean_correct[:,RESET]&correct[:,RESET]).sum()),certificate=cert)
            raw[name+'_logits']=p.numpy(); raw[name+'_L']=ll.numpy()
    assert torch.equal(h,h0)
    raw['H']=h.numpy(); raw['L']=l.numpy()
    primary=(scores['D']['both']-scores['B']['both'])/128
    shams=[(scores[f'sham{j}']['both']-scores['clean']['both'])/128 for j in range(4)]+[(scores[f'sham{j}']['both']-scores[f'sham{j+1}']['both'])/128 for j in (0,2)]
    return dict(seed=seed,teacher_sha256=teacher_hash,teacher_loss=float(loss.detach()),fits=fits,arms=scores,primary=primary,shams=shams,paired_gain=int((hits['D']&~hits['B']).sum()),paired_loss=int((~hits['D']&hits['B']).sum())),raw


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}; start=time.monotonic()
    for seed in ((SMOKE,) if a.smoke else SEEDS):
        try: r,raw=run(seed,8 if a.smoke else 128,2 if a.smoke else 96)
        except Exception as e:
            (a.out/'failure.json').write_text(json.dumps(dict(seed=seed,error=repr(e),completed=roots),indent=2)+'\n'); raise
        f=a.out/f'raw-{seed}.npz'; np.savez(f,**raw); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); roots.append(r)
        print(seed,r['primary'],{k:v['both'] for k,v in r['arms'].items()},flush=True)
    receipt=dict(scope='engineering smoke' if a.smoke else 'development only',python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,threads=1,wall_seconds=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),raw_sha256=hashes,roots=roots)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if not a.smoke:
        spec=dict(schema_version=1,experiment_id='BPD-RLT-01',independent_unit='independently fitted native TRM and randomized symbol environment in fixed unary algebra',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/128',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['primary']),sham_effects=list(map(str,r['shams']))) for r in roots])
        (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')

if __name__=='__main__': main()
