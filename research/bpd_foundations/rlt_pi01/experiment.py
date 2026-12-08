"""Paired optimizer-only extension of RLT02; previously exposed roots."""
import argparse, copy, hashlib, json, platform, random, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from research.bpd_foundations.fdn03.causal import PureSudokuTRM, roster, roll, head
from research.bpd_foundations.rlt01.lens import Lens, rotate, labels, digest, REV
from research.bpd_foundations.rlt02.experiment import batch_future, objective, step, scores, SEEDS
from research.bpd_foundations.rlt_pi01.prime_cpu import PrimeCPU


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def run(seed, prior, rec, steps=96):
    file=prior/f'raw-{seed}.npz'; assert sha(file)==rec['raw_sha256'][file.name]
    ref=next(r for r in rec['roots'] if r['seed']==seed)
    with np.load(file,allow_pickle=False) as a: old={k:a[k] for k in a.files}
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6))
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    for _ in range(128):
        loss=sum(F.cross_entropy(head(m,h)[:,-1],tokens[s]) for h,l,s in roll(m,roster(2),tokens))/3
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True); opt.step()
    m.eval().requires_grad_(False); teacher_hash=digest(m); assert teacher_hash==ref['teacher_sha256']
    with torch.no_grad():
        th,tl,ts=(torch.cat(x) for x in zip(*(roll(m,roster(k),tokens)[-1] for k in (1,2))))
        centers=torch.stack([tl[ts==i].mean(0) for i in range(2)])
        tg,tc=labels(ts,tokens),labels(1-ts,tokens); tb=batch_future(m,th,tl,tokens).argmax(-1)==tg
    base=Lens(); fits={}; fitted={}; raw={}
    for name in ('PI','PIMC'):
        lens=copy.deepcopy(base); params=list(lens.parameters()); opt=PrimeCPU(params); trace=[]; start=time.monotonic()
        for i in range(steps):
            cost=objective(m,lens,th,tl,ts,tokens,centers,True)
            assert torch.isfinite(cost); opt.zero_grad(set_to_none=True); cost.backward()
            trace.append(step(opt,params,old['A2_trace'][i,1,:].tolist() if name=='PIMC' else None))
        fitted[name]=lens; raw[name+'_trace']=np.asarray(trace)
        with torch.no_grad():
            p=batch_future(m,th,rotate(tl,lens(tl,1-ts)[-1]),tokens)
            fits[name]=dict(joint_loss=float(objective(m,lens,th,tl,ts,tokens,centers,True)),weight_sha256=digest(lens),train=scores(p,tg,tc,tb),seconds=time.monotonic()-start)
    with torch.no_grad():
        h,l,s=roll(m,roster(3),tokens)[-1]; h0=h.clone(); head0=head(m,h).clone()
        truth,cf=labels(s,tokens),labels(1-s,tokens)
        for k,v in dict(H=h,L=l,state=s,tokens=tokens,gold=truth,counterfactual=cf).items():
            assert np.array_equal(v.numpy(),old[k]); raw[k]=v.numpy()
        clean=batch_future(m,h,l,tokens); assert np.array_equal(clean.numpy(),old['clean_logits'])
        base_correct=clean.argmax(-1)==truth; arms={}; hits={}
        directions={k:a(l,1-s)[-1] for k,a in fitted.items()}; directions['wrong_PI']=fitted['PI'](l,s)[-1]; directions['wrong_PIMC']=fitted['PIMC'](l,s)[-1]
        for k,d in directions.items():
            ll=rotate(l,d); p=batch_future(m,h,ll,tokens)
            cert=dict(h_equal=bool(torch.equal(h,h0)),head=float((head(m,h)-head0).abs().max()),radius=float((ll.norm(dim=-1)-l.norm(dim=-1)).abs().max()),chord=float(((ll-l).norm(dim=-1)-l.norm(dim=-1)).abs().max()))
            assert cert['h_equal'] and max(cert['head'],cert['radius'],cert['chord'])<=1e-4 and digest(m)==teacher_hash and torch.isfinite(p).all()
            arms[k]=dict(scores(p,truth,cf,base_correct),certificate=cert); hits[k]=(p.argmax(-1)==cf)[:,REV].all(1).numpy(); raw[k+'_logits']=p.numpy(); raw[k+'_L']=ll.numpy()
    for k in ('A1','A2','M0','MC','scalar','fixed','clean','sham0','sham1','sham2','sham3'):
        hits[k]=(old[k+'_logits'].argmax(-1)==old['counterfactual'])[:,REV].all(1)
        assert int(hits[k].sum())==ref['arms'][k]['rev_all']
    r=dict(seed=seed,teacher_sha256=teacher_hash,prior_raw_sha256=sha(file),fits=fits,arms=arms,prior_arms=ref['arms'],primary=float(hits['PI'].mean()-hits['M0'].mean()),shams=ref['shams'],paired_gain=int((hits['PI']&~hits['M0']).sum()),paired_loss=int((~hits['PI']&hits['M0']).sum()),matched_gain=int((hits['PIMC']&~hits['MC']).sum()),matched_loss=int((~hits['PIMC']&hits['MC']).sum()))
    return r,raw


def main():
    p=argparse.ArgumentParser(); p.add_argument('--prior',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--smoke',action='store_true'); p.add_argument('--seed',type=int,choices=SEEDS); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    a.out.mkdir(parents=True,exist_ok=False); rec=json.loads((a.prior/'receipt.json').read_text()); roots=[]; hashes={}; start=time.monotonic()
    for seed in ([SEEDS[0]] if a.smoke else [a.seed] if a.seed else SEEDS):
        try: r,raw=run(seed,a.prior,rec,2 if a.smoke else 96)
        except Exception as e:
            (a.out/'failure.json').write_text(json.dumps(dict(seed=seed,error=repr(e),completed=roots),indent=2)+'\n'); raise
        f=a.out/f'raw-{seed}.npz'; np.savez(f,**raw); hashes[f.name]=sha(f); roots.append(r)
        print(seed,r['primary'],{k:v['rev_all'] for k,v in r['arms'].items()},flush=True)
    receipt=dict(scope='engineering smoke' if a.smoke else 'exposed development extension',python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,threads=1,wall_seconds=time.monotonic()-start,source_sha256=sha(Path(__file__)),adapter_sha256=sha(Path(__file__).with_name('prime_cpu.py')),prior_receipt_sha256=sha(a.prior/'receipt.json'),raw_sha256=hashes,roots=roots)
    (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if not a.smoke and a.seed is None:
        spec=dict(schema_version=1,experiment_id='BPD-RLT-PI-01',independent_unit='independently fitted model/symbol roots, previously exposed RLT02 development',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/128',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[dict(unit_id=str(r['seed']),paired_effect=str(r['primary']),sham_effects=list(map(str,r['shams']))) for r in roots])
        (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')
if __name__=='__main__': main()
