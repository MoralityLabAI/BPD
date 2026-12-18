"""FDN-04: spherical-cap support and replay of exposed unary TRM roots."""
import argparse, hashlib, json, math, platform, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
from research.bpd_foundations.fdn03.causal import (
    SEEDS, TABLE, roster, roll, flat, head, norm, maximum, PureSudokuTRM,
)

MARGIN = .25
TARGET = MARGIN + 1e-5


def cap_geometry(x, q, project):
    """x and q lie in the allowed subspace; shape [batch, blocks, d]."""
    r, n = norm(x), norm(q)
    u = x / r.clamp_min(1e-30)
    v = q / n.clamp_min(1e-30)
    dot = (u*v).sum(-1, keepdim=True).clamp(-1, 1)
    t = v-dot*u
    tn = norm(t)
    # Deterministic tangent for the antipodal or parallel case.
    eye = project(torch.eye(x.shape[-1], dtype=x.dtype))
    candidates = eye[None,None,:,:] - (eye[None,None,:,:]*u[:,:,None,:]).sum(-1,keepdim=True)*u[:,:,None,:]
    idx = candidates.square().sum(-1).argmax(-1)
    fallback = candidates.gather(2,idx[:,:,None,None].expand(-1,-1,1,x.shape[-1])).squeeze(2)
    t = torch.where(tn>1e-12,t/tn.clamp_min(1e-30),fallback/norm(fallback).clamp_min(1e-30))
    active = (r>1e-12)&(n>1e-12)
    phi = torch.where(active,torch.acos(dot),0.)
    return x,u,t,r,phi,r*n


def support(g, cap):
    return (g[5]*torch.cos((g[4]-cap).clamp_min(0))).sum((1,2))


def edit(g, cap):
    x,u,t,r,phi,_ = g
    a = torch.minimum(phi,cap)
    return torch.where(a>0,r*(torch.cos(a)*u+torch.sin(a)*t),x),a


def sham(g, angles, project, gen):
    x,u,_,r,_,_=g
    d=project(torch.randn(x.shape,dtype=x.dtype,generator=gen))
    d=d-(d*u).sum(-1,keepdim=True)*u
    assert (norm(d)[angles>0]>1e-12).all()
    return torch.where(angles>0,r*(torch.cos(angles)*u+torch.sin(angles)*d/norm(d).clamp_min(1e-30)),x)


def minimum_cap(gs, const, target=TARGET):
    def f(a): return const+sum(support(g,a) for g in gs)
    lo=torch.zeros_like(const)[:,None,None]; hi=torch.full_like(lo,math.pi)
    feasible=f(hi)>=target
    already=f(lo)>=target
    for _ in range(40):
        mid=(lo+hi)/2; ok=f(mid)>=target
        hi=torch.where(ok[:,None,None],mid,hi); lo=torch.where(ok[:,None,None],lo,mid)
    chosen=torch.where((feasible&~already)[:,None,None],hi,0.)
    active=feasible&~already
    assert (f(hi)[active]>=target-1e-10).all() and (f(lo)[active]<=target+1e-10).all()
    return chosen,feasible,f


def run(seed,parent):
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for _ in range(128):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step()
    digest=hashlib.sha256()
    for k,v in sorted(m.state_dict().items()): digest.update(k.encode()); digest.update(v.contiguous().numpy().tobytes())
    assert digest.hexdigest()==parent['weight_sha256'] and tokens.tolist()==parent['tokens']
    m.eval()
    with torch.no_grad():
        train=[roll(m,roster(k),tokens)[-1] for k in range(3)]
        z=torch.cat([flat(h,l) for h,l,s in train]); y=torch.cat([s for h,l,s in train]); a,b=[z[y==i].mean(0) for i in (0,1)]
        axis=(2*(b-a)/(b-a).square().sum()).double(); center=((a+b)/2).double()
        h,l,s=roll(m,roster(3),tokens)[-1]; h,l=h.double(),l.double(); sign=(1-2*s).double(); sh=sign[:,None,None]
        _,sv,vh=torch.linalg.svd(m.lm_head.weight.double(),full_matrices=False); basis=vh[sv>1e-8*sv[0]]
        null=lambda x:x-(x@basis.T)@basis; identity=lambda x:x
        hn=null(h); vis=h-hn; wh,wl=axis.reshape(2,*h.shape[1:]); qh=null(sh*wh); ql=sh*wl
        const=(vis*sh*wh).sum((1,2))-sign*(center@axis)
        gh=cap_geometry(hn,qh,null); gl=cap_geometry(l,ql,identity)
        cap,feasible,f=minimum_cap((gh,gl),const)
        lower=const-support(cap_geometry(hn,-qh,null),math.pi)-support(cap_geometry(l,-ql,identity),math.pi)
        upper=f(math.pi); initial=sign*((flat(h,l)-center)@axis)
        assert maximum(f(0.)-initial)<1e-7 and (lower<=initial+1e-9).all() and (upper>=initial-1e-9).all()
        ehn,ah=edit(gh,cap); el,al=edit(gl,cap); eh=vis+ehn
        actual=sign*((flat(eh,el)-center)@axis)
        assert maximum(actual-f(cap))<1e-7 and (actual[feasible]>=TARGET-1e-9).all()
        arms={'clean':(h,l),'certified':(eh,el)}; gen=torch.Generator().manual_seed(seed+20000)
        for j in range(4): arms[f'sham{j}']=(vis+sham(gh,ah,null,gen),sham(gl,al,identity,gen))
        doseh,dosel=norm(eh-h),norm(el-l)
        hw=m.lm_head.weight.double(); direct=sh*(hw[tokens[1]]-hw[tokens[0]])[None,None,:].expand_as(h)
        hg=cap_geometry(h,direct,identity); ha=2*torch.asin((doseh/(2*norm(h))).clamp(0,1)); u,t,r=hg[1:4]
        arms['head_axis']=(r*(ha.cos()*u+ha.sin()*t),sham(gl,al,identity,gen))
        th,tl,ts=train[-1]; idx=torch.stack([(ts==1-int(v)).nonzero()[0,0] for v in s]); arms['donor']=(th[idx].double(),tl[idx].double())
        bounds={str(k):f(math.radians(k)).tolist() for k in (60,90,120,180)}
        raw={'state':s.tolist(),'initial_signed':initial.tolist(),'lower':lower.tolist(),'upper_by_cap':bounds,'cap_deg':(cap.flatten()*180/math.pi).tolist(),'feasible':feasible.tolist(),'arms':{}}
        metrics={}; gold=TABLE[:,s].T; cf=TABLE[:,1-s].T; cleanpred=None
        for name,(hh,ll) in arms.items():
            hh,ll=hh.float(),ll.float(); h0,l0=h.float(),l.float()
            cert=dict(head=maximum(head(m,hh)-head(m,h0)),h_radius=maximum(norm(hh)-norm(h0)),l_radius=maximum(norm(ll)-norm(l0)),h_chord=maximum(norm(hh-h0)-doseh),l_chord=maximum(norm(ll-l0)-dosel))
            if name=='certified' or name.startswith('sham'): assert max(cert.values())<1e-4,cert
            if name=='head_axis': assert max(v for k,v in cert.items() if k!='head')<1e-4,cert
            logits=[]
            for op in range(4):
                H,L=m.act_step(hh,ll,m.encode_inputs(tokens[op+2].expand(len(s),1))); logits.append(head(m,H)[:,-1])
            logit=torch.stack(logits,1); assert torch.isfinite(logit).all(); pred=logit.argmax(-1)
            if name=='clean': cleanpred=pred
            score=sign*((flat(hh.double(),ll.double())-center)@axis); correct=pred==tokens[gold]; target=pred==tokens[cf]; c0=cleanpred==tokens[gold]; t0=cleanpred==tokens[cf]
            metrics[name]=dict(ix_target=int(target[:,:2].sum()),ix_by_op=target[:,:2].sum(0).tolist(),ix_gain=int((target[:,:2]&~t0[:,:2]).sum()),ix_loss=int((~target[:,:2]&t0[:,:2]).sum()),reset_correct=int(correct[:,2:].sum()),reset_recovered=int((correct[:,2:]&~c0[:,2:]).sum()),reset_corrupted=int((~correct[:,2:]&c0[:,2:]).sum()),target_positive=int((score>0).sum()),margin_delivery=int((score>=MARGIN).sum()),crossings=int(((score>0)&(initial<0)).sum()),certificate=cert)
            raw['arms'][name]=dict(signed_code=score.tolist(),pred=pred.tolist(),logits=logit.tolist())
        assert metrics['clean']['ix_target']==parent['arms']['clean']['target_ix']
        assert metrics['clean']['reset_correct']==parent['arms']['clean']['reset_correct']
        assert metrics['certified']['margin_delivery']==int(feasible.sum())
        effect=(metrics['certified']['ix_target']-sum(metrics[f'sham{j}']['ix_target'] for j in range(4))/4)/256
        shams=[(metrics[f'sham{j}']['ix_target']-metrics['clean']['ix_target'])/256 for j in range(4)]
        caps=cap.flatten()*180/math.pi
        return dict(seed=seed,weight_sha256=digest.hexdigest(),tokens=tokens.tolist(),feasible=int(feasible.sum()),feasible_caps={k:sum(v>=TARGET for v in vs) for k,vs in bounds.items()},sign_feasible=int((upper>0).sum()),infeasible=int((~feasible).sum()),initial_positive=int((initial>0).sum()),cap_mean=float(caps[feasible].mean()) if feasible.any() else None,cap_max=float(caps.max()),mean_dose_h=float(doseh.mean()),mean_dose_l=float(dosel.mean()),effect=effect,shams=shams,arms=metrics),raw


def main():
    p=argparse.ArgumentParser(); p.add_argument('--parent',required=True,type=Path); p.add_argument('--out',required=True,type=Path); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); parent={r['seed']:r for r in json.loads(a.parent.read_text())['roots']}; a.out.mkdir(parents=True,exist_ok=False)
    roots=[]; hashes={}; start=time.monotonic()
    for seed in SEEDS:
        r,raw=run(seed,parent[seed]); roots.append(r); f=a.out/f'raw-{seed}.json'; f.write_text(json.dumps(raw,separators=(',',':'))+'\n'); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); print(seed,r['feasible'],r['arms']['certified']['ix_target'],r['effect'],flush=True)
    receipt=dict(scope='exposed development replay only',python=platform.python_version(),torch=str(torch.__version__),threads=1,wall_seconds=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),parent_sha256=hashlib.sha256(a.parent.read_bytes()).hexdigest(),raw_sha256=hashes,roots=roots)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    spec=dict(schema_version=1,experiment_id='BPD-FDN-04',independent_unit='reused independently fitted model/symbol environment within fixed unary algebra',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/256',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['effect']),sham_effects=list(map(str,r['shams']))) for r in roots])
    if sum(r['arms']['certified']['margin_delivery'] for r in roots)<.9*128*len(roots): spec['allocation_diagnostics']=dict(delivery_failed=True,evidence_ref='receipt.json:certified.margin_delivery')
    (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')

if __name__=='__main__': main()
