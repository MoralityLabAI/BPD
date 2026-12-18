"""FDN-03 bounded CPU causal pilot; run from BPD checkout."""
import argparse, hashlib, itertools, json, math, platform, random, time
from pathlib import Path
import torch
import torch.nn.functional as F
from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM

SEEDS=range(1260901,1260913)
TABLE=torch.tensor([[0,1],[1,0],[0,0],[1,1]])
ANGLE=math.pi/3

def roster(k):
    return [(s,w) for s in range(2) for w in itertools.product(range(4),repeat=k)]

def roll(m, rows, tokens):
    s=torch.tensor([a for a,_ in rows]); h,l=m.init_states(len(rows)); out=[]
    for j in range(len(rows[0][1])+1):
        if j==0: x=tokens[s]
        else:
            op=torch.tensor([w[j-1] for _,w in rows]); s=TABLE[op,s]; x=tokens[op+2]
        h,l=m.act_step(h,l,m.encode_inputs(x[:,None]))
        out.append((h,l,s))
    return out

def flat(h,l): return torch.cat((h.flatten(1),l.flatten(1)),1)
def head(m,h): return m.lm_head(h)
def norm(x): return x.norm(dim=-1,keepdim=True)
def tangent(x,d):
    u=x/norm(x).clamp_min(1e-12); t=d-(d*u).sum(-1,keepdim=True)*u
    assert (norm(t)>1e-8).all(), 'degenerate tangent'
    return t/norm(t)
def rotate(x,d,cos):
    return cos*x+(1-cos.square()).clamp_min(0).sqrt()*norm(x)*tangent(x,d)
def maximum(x): return float(x.abs().max())

def run(seed,steps):
    torch.manual_seed(seed); rng=random.Random(seed); tokens=torch.tensor(rng.sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for _ in range(steps):
        o=roll(m,roster(2),tokens); loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in o)/3
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step()
    m.eval()
    with torch.no_grad():
        train=[roll(m,roster(k),tokens)[-1] for k in range(3)]
        z=torch.cat([flat(h,l) for h,l,s in train]); y=torch.cat([s for h,l,s in train]); a,b=[z[y==i].mean(0) for i in (0,1)]; d=b-a; center=(a+b)/2; axis=2*d/d.square().sum()
        h,l,s=roll(m,roster(3),tokens)[-1]; clean_z=flat(h,l); code=lambda hh,ll:(flat(hh,ll)-center)@axis
        sign=(1-2*s).float()[:,None,None]; dh,dl=d.reshape(2,*h.shape[1:]); dh=dh[None]*sign; dl=dl[None]*sign
        _,sing,vh=torch.linalg.svd(m.lm_head.weight.double(),full_matrices=False); basis=vh[sing>1e-8*sing[0]].float(); null=lambda x:x-(x@basis.T)@basis
        hn=null(h); vis=h-hn; cos=torch.full_like(norm(hn),math.cos(ANGLE)); cl=torch.full_like(norm(l),math.cos(ANGLE))
        eh=vis+rotate(hn,null(dh),cos); el=rotate(l,dl,cl); doseh=norm(eh-h); dosel=norm(el-l)
        assert torch.isfinite(eh).all() and torch.isfinite(el).all()
        arms={'clean':(h,l),'axis':(eh,el)}
        g=torch.Generator().manual_seed(seed+10000)
        for j in range(4):
            arms[f'sham{j}']=(vis+rotate(hn,null(torch.randn(h.shape,generator=g)),cos),rotate(l,torch.randn(l.shape,generator=g),cl))
        # Same chord on entire H sphere along the physical bit head direction.
        w=m.lm_head.weight; direction=(w[tokens[1]]-w[tokens[0]])[None,None,:]*sign
        ch=(1-doseh.square()/(2*norm(h).square())).clamp(-1,1)
        arms['head_axis']=(rotate(h,direction.expand_as(h),ch),rotate(l,torch.randn(l.shape,generator=g),cl))
        th,tl,ts=train[-1]; idx=torch.stack([(ts==1-int(v)).nonzero()[0,0] for v in s]); arms['donor']=(th[idx],tl[idx])
        results={}; raw={}; gold=TABLE[:,s].T; cf=TABLE[:,1-s].T
        for name,(hh,ll) in arms.items():
            cert=dict(head=maximum(head(m,hh)-head(m,h)),h_radius=maximum(norm(hh)-norm(h)),l_radius=maximum(norm(ll)-norm(l)),h_chord=maximum(norm(hh-h)-doseh),l_chord=maximum(norm(ll-l)-dosel))
            if name=='axis' or name.startswith('sham'): assert max(cert.values())<=1e-4,cert
            if name=='head_axis': assert max(v for k,v in cert.items() if k!='head')<=1e-4,cert
            preds=[]; probs=[]
            for op in range(4):
                a1,b1=m.act_step(hh,ll,m.encode_inputs(tokens[op+2].expand(len(s),1))); logits=head(m,a1)[:,-1]; assert torch.isfinite(logits).all(); preds.append(logits.argmax(-1)); probs.append(logits.tolist())
            pred=torch.stack(preds,1); correct=pred==tokens[gold]; target=pred==tokens[cf]; encoded=code(hh,ll)
            results[name]=dict(target_ix=int(target[:,:2].sum()),clean_ix=int(correct[:,:2].sum()),reset_correct=int(correct[:,2:].sum()),bit_delivery=int(((encoded>0).long()==1-s).sum()),certificate=cert)
            raw[name]=dict(pred=pred.tolist(),encoded=encoded.tolist(),full_logits=probs)
        cp=torch.tensor(raw['clean']['pred']);
        for name in arms:
            p=torch.tensor(raw[name]['pred']); c0=cp==tokens[gold]; c1=p==tokens[gold]; t0=cp==tokens[cf]; t1=p==tokens[cf]
            results[name].update(ix_target_gain=int((~t0[:,:2]&t1[:,:2]).sum()),ix_target_loss=int((t0[:,:2]&~t1[:,:2]).sum()),reset_recovered=int((~c0[:,2:]&c1[:,2:]).sum()),reset_corrupted=int((c0[:,2:]&~c1[:,2:]).sum()),reset_changed=int((p[:,2:]!=cp[:,2:]).sum()))
        assert len(s)==128; assert len(roster(2))==32
        effect=(results['axis']['target_ix']-sum(results[f'sham{j}']['target_ix'] for j in range(4))/4)/256
        shams=[(results[f'sham{j}']['target_ix']-results['clean']['target_ix'])/256 for j in range(4)]
        weights=hashlib.sha256()
        for name,value in sorted(m.state_dict().items()): weights.update(name.encode()); weights.update(value.contiguous().numpy().tobytes())
        return dict(seed=seed,tokens=tokens.tolist(),parameters=sum(p.numel() for p in m.parameters()),loss=float(loss),weight_sha256=weights.hexdigest(),clean_axis_correct=int(((code(h,l)>0).long()==s).sum()),effect=effect,shams=shams,arms=results,mean_dose_h=float(doseh.mean()),mean_dose_l=float(dosel.mean())),dict(seed=seed,tokens=tokens.tolist(),states=s.tolist(),arms=raw)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--steps',type=int,default=128,choices=range(1,129)); a=p.parse_args(); torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False); start=time.monotonic(); roots=[]; hashes={}
    for seed in SEEDS:
        r,raw=run(seed,a.steps); roots.append(r); f=a.out/f'raw-{seed}.json'; f.write_text(json.dumps(raw,separators=(',',':'))+'\n'); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); print(seed,r['effect'],r['arms']['axis']['bit_delivery'],flush=True)
    result=dict(scope='development only',python=platform.python_version(),torch=str(torch.__version__),steps=a.steps,threads=1,wall_seconds=time.monotonic()-start,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),raw_sha256=hashes,roots=roots)
    (a.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    spec=dict(schema_version=1,experiment_id='BPD-FDN-03',independent_unit='independently fitted model and randomized symbol mapping within one fixed algebra',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/256',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['effect']),sham_effects=list(map(str,r['shams']))) for r in roots]);
    if sum(r['arms']['axis']['bit_delivery'] for r in roots)/(128*len(roots))<.9: spec['allocation_diagnostics']=dict(delivery_failed=True,evidence_ref='receipt.json:axis.bit_delivery')
    (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')
if __name__=='__main__':main()
