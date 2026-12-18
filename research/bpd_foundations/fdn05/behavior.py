"""FDN-05: train-only future-response steering, CPU development."""
import argparse, hashlib, itertools, json, math, platform, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.bpd_foundations.fdn03.causal import (
    TABLE, PureSudokuTRM, roster, roll, flat, head, norm, rotate, maximum,
)

SEEDS=range(1261001,1261013)
FIT_WORDS=((0,),(1,),(0,0),(1,1))
WORDS=tuple((i,) for i in range(4))+tuple(itertools.product(range(4),repeat=2))
REV=[i for i,w in enumerate(WORDS) if max(w)<2]
RESET=[i for i in range(len(WORDS)) if i not in REV]
FIT_IDX=[WORDS.index(w) for w in FIT_WORDS]


def future(m,h,l,tokens,words):
    cache={(): (h,l)}
    for w in words:
        for k in range(1,len(w)+1):
            p=w[:k]
            if p not in cache:
                a,b=cache[p[:-1]]
                cache[p]=m.act_step(a,b,m.encode_inputs(tokens[p[-1]+2].expand(len(h),1)))
    return torch.stack([head(m,cache[w][0])[:,-1] for w in words],1)


def margins(logits,tokens):
    parity=logits.new_tensor([(-1)**sum(w) for w in FIT_WORDS])
    return (logits[...,tokens[1]]-logits[...,tokens[0]])*parity


def ridge(x,y,intercept=False):
    x,y=x.double(),y.double()
    a=x.mean(0) if intercept else torch.zeros_like(x[0]); b=y.mean(0) if intercept else torch.zeros_like(y[0])
    X=x-a; G=X.T@X; lam=max(1e-8,.01*float(G.diag().mean()))
    W=torch.linalg.solve(G+lam*torch.eye(len(G),dtype=G.dtype),X.T@(y-b))
    return W,b-a@W


def run(seed):
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for _ in range(128):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step()
    m.eval(); m.requires_grad_(False)
    weights=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()): weights.update(k.encode()); weights.update(v.contiguous().numpy().tobytes())
    with torch.no_grad():
        train=[roll(m,roster(k),tokens)[-1] for k in range(3)]
        th,tl,ts=(torch.cat(a) for a in zip(*train)); z=flat(th,tl); a,b=[z[ts==i].mean(0) for i in (0,1)]; center=(a+b)/2; scalar=2*(b-a)/(b-a).square().sum()
        _,sv,vh=torch.linalg.svd(m.lm_head.weight.double(),full_matrices=False); basis=vh[sv>1e-8*sv[0]].float()
        def null(x): return x-(x@basis.T)@basis
        def edit(h,l,dh,dl):
            n=null(h); return h-n+rotate(n,null(dh),torch.zeros_like(norm(n))),rotate(l,dl,torch.zeros_like(norm(l)))
        def split(q,h): return q.float().reshape(len(h),2,*h.shape[1:]).unbind(1)
        train_raw=margins(future(m,th,tl,tokens,FIT_WORDS),tokens); c0,c1=[train_raw[ts==i].mean(0) for i in (0,1)]; mid=(c0+c1)/2; scale=((c1-c0).abs()/2).clamp_min(.1)
        y=(train_raw-mid)/scale; cleanW,bias=ridge(z,y,True)
        dx,dy=[],[]; gen=torch.Generator().manual_seed(seed+30000)
        for _ in range(8):
            eh,el=edit(th,tl,torch.randn(th.shape,generator=gen),torch.randn(tl.shape,generator=gen))
            dx.append(flat(eh,el)-z); dy.append((margins(future(m,eh,el,tokens,FIT_WORDS),tokens)-train_raw)/scale)
        dx,dy=torch.cat(dx),torch.cat(dy); W,_=ridge(dx,dy); Ws,_=ridge(dx,dy[torch.randperm(len(dy),generator=gen)])
        train_mae=float((z.double()@cleanW+bias-y).abs().mean()); delta_mae=float((dx.double()@W-dy).abs().mean())
        h,l,s=roll(m,roster(3),tokens)[-1]; v=flat(h,l); sign=(1-2*s).double()[:,None]; predicted=v.double()@cleanW+bias
        deficit=(1-sign*predicted).clamp_min(.05); deficit=deficit/deficit.sum(1,keepdim=True)
        q=(deficit@W.T)*sign; avg=sign*W.mean(1)[None,:]; shuffled=(deficit@Ws.T)*sign
        arms={'clean':(h,l)}
        for name,d in [('scalar',sign*scalar),('adaptive',q),('mean',avg),('shuffled',shuffled)]: arms[name]=edit(h,l,*split(d,h))
        dist=torch.cdist(v,z); idx=dist.masked_fill(ts[None,:]==s[:,None],torch.inf).argmin(1)
        arms['donor_null']=edit(h,l,th[idx],tl[idx]); arms['donor_full']=(th[idx],tl[idx])
        g=torch.Generator().manual_seed(seed+40000)
        for j in range(4): arms[f'sham{j}']=edit(h,l,torch.randn(h.shape,generator=g),torch.randn(l.shape,generator=g))
        ah,al=arms['adaptive']; sh,sl=arms['sham0']; arms.update(H_only=(ah,l),L_only=(h,al),H_sham=(sh,l),L_sham=(h,sl))
    with torch.enable_grad():
        H=h.detach().requires_grad_(); L=l.detach().requires_grad_(); f=margins(future(m,H,L,tokens,FIT_WORDS),tokens)/scale
        gh,gl=torch.autograd.grad((f*sign.float()*deficit.float()).sum(),(H,L))
    with torch.no_grad():
        arms['jacobian']=edit(h,l,gh,gl); dh=norm(arms['scalar'][0]-h); dl=norm(arms['scalar'][1]-l)
        def gold(start):
            out=[]
            for w in WORDS:
                t=start
                for op in w: t=TABLE[op,t]
                out.append(tokens[t])
            return torch.stack(out,1)
        true,cf=gold(s),gold(1-s); assert torch.equal(true[:,RESET],cf[:,RESET])
        raw={'state':s.numpy(),'gold':true.numpy(),'counterfactual':cf.numpy(),'tokens':tokens.numpy(),'W':W.numpy(),'cleanW':cleanW.numpy(),'bias':bias.numpy(),'dx':dx.numpy(),'dy':dy.numpy(),'deficit':deficit.numpy(),'q':q.numpy()}; metrics={}
        for name,(hh,ll) in arms.items():
            eh=dh if name not in ('clean','L_only','L_sham') else torch.zeros_like(dh); el=dl if name not in ('clean','H_only','H_sham') else torch.zeros_like(dl)
            cert=dict(head=maximum(head(m,hh)-head(m,h)),H_radius=maximum(norm(hh)-norm(h)),L_radius=maximum(norm(ll)-norm(l)),H_chord=maximum(norm(hh-h)-eh),L_chord=maximum(norm(ll-l)-el))
            if name!='donor_full': assert max(cert.values())<=1e-4,(name,cert)
            logit=future(m,hh,ll,tokens,WORDS); assert torch.isfinite(logit).all(); pred=logit.argmax(-1); hit=pred==cf; correct=pred==true
            actual=(margins(logit[:,FIT_IDX],tokens)-mid)/scale
            if name=='clean': clean_hit=hit; clean_correct=correct; clean_actual=actual
            change=(flat(hh,ll)-v).double()@W; scalar_code=((flat(hh,ll)-center)@scalar)*sign[:,0]
            metrics[name]=dict(ix=int(hit[:,:2].sum()),ix_by=hit[:,:2].sum(0).tolist(),both=int(hit[:,:2].all(1).sum()),rev=int(hit[:,REV].sum()),rev_all=int(hit[:,REV].all(1).sum()),reset=int(correct[:,RESET].sum()),reset_all=int(correct[:,RESET].all(1).sum()),full=int(hit.all(1).sum()),gain=int((hit[:,:2]&~clean_hit[:,:2]).sum()),loss=int((~hit[:,:2]&clean_hit[:,:2]).sum()),reset_gain=int((correct[:,RESET]&~clean_correct[:,RESET]).sum()),reset_loss=int((~correct[:,RESET]&clean_correct[:,RESET]).sum()),sign=int((scalar_code>0).sum()),margin=int((scalar_code>=.25).sum()),delta_mae=float((change-(actual-clean_actual)).abs().mean()),certificate=cert,dose=[float(norm(hh-h).mean()),float(norm(ll-l).mean())])
            raw[name+'_logits']=logit.numpy(); raw[name+'_scalar']=scalar_code.numpy(); raw[name+'_signature']=actual.numpy()
        primary=(metrics['adaptive']['ix']-metrics['scalar']['ix'])/256
        shams=[(metrics[f'sham{j}']['ix']-metrics['clean']['ix'])/256 for j in range(4)]
        pair=torch.tensor(raw['adaptive_logits']).argmax(-1)==cf; ref=torch.tensor(raw['scalar_logits']).argmax(-1)==cf
        return dict(seed=seed,tokens=tokens.tolist(),parameters=sum(p.numel() for p in m.parameters()),weight_sha256=weights.hexdigest(),loss=float(loss),singular_values=torch.linalg.svdvals(W).tolist(),train_clean_mae=train_mae,train_delta_mae=delta_mae,dev_clean_mae=float((predicted-clean_actual).abs().mean()),primary=primary,paired_gain=int((pair[:,:2]&~ref[:,:2]).sum()),paired_loss=int((~pair[:,:2]&ref[:,:2]).sum()),shams=shams,arms=metrics),raw


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    assert len(REV)==6 and len(RESET)==14 and len(roster(3))==128
    a.out.mkdir(parents=True,exist_ok=False); start=time.monotonic(); roots=[]; hashes={}
    for seed in SEEDS:
        r,raw=run(seed); roots.append(r); f=a.out/f'raw-{seed}.npz'; np.savez(f,**raw); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); print(seed,r['primary'],r['arms']['adaptive']['ix'],r['arms']['scalar']['ix'],flush=True)
    receipt=dict(scope='fresh development only, fixed unary algebra',python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,threads=1,wall_seconds=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),raw_sha256=hashes,roots=roots)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    spec=dict(schema_version=1,experiment_id='BPD-FDN-05',independent_unit='independently fitted model and random symbol mapping within fixed unary algebra',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/256',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['primary']),sham_effects=list(map(str,r['shams']))) for r in roots])
    (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')
if __name__=='__main__': main()
