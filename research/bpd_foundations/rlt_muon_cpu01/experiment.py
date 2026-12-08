"""RLT-inspired feedback x optimizer factorial on a streaming unary TRM."""
import argparse, hashlib, itertools, json, math, platform, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.bpd_foundations.fdn03.causal import PureSudokuTRM, TABLE, roster

SEEDS = tuple(range(1261601, 1261609))
ARMS = ('direct_adamw', 'direct_muon', 'rectified_adamw', 'rectified_muon')
WORDS = tuple((o,) for o in range(4)) + tuple(itertools.product(range(4), repeat=2))
REV = [i for i,w in enumerate(WORDS) if max(w)<2]
RESET = [i for i in range(len(WORDS)) if i not in REV]


def step(m,h,l,x,k,rectified):
    emb=m.encode_inputs(x[:,None]); outputs=[]
    for j in range(k):
        a,b=m.act_step(h,l,emb)
        outputs.append(m.lm_head(a[:,-1]))
        eta=1/(k-j) if rectified else 1.
        h,l=h+(a-h)*eta,l+(b-l)*eta
    return h,l,outputs


def roll(m,rows,tokens,k,rectified):
    s=torch.tensor([a for a,_ in rows]); h,l=m.init_states(len(rows)); loss=[]
    for j in range(len(rows[0][1])+1):
        if j==0: x=tokens[s]
        else:
            op=torch.tensor([w[j-1] for _,w in rows]); s=TABLE[op,s]; x=tokens[op+2]
        h,l,logits=step(m,h,l,x,k,rectified)
        loss.extend(F.cross_entropy(z,tokens[s]) for z in logits)
    return h,l,s,torch.stack(loss).mean()


def digest(m):
    h=hashlib.sha256()
    for n,p in sorted(m.state_dict().items()): h.update(n.encode()); h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def optimizers(m,muon):
    matrix=[p for p in m.layers.parameters() if p.ndim==2]
    ids={id(p) for p in matrix}; rest=[p for p in m.parameters() if id(p) not in ids]
    kw=dict(lr=.004,betas=(.9,.95),weight_decay=.01)
    if not muon: return [torch.optim.AdamW(m.parameters(),**kw)]
    assert matrix and all(p.ndim==2 for p in matrix)
    return [torch.optim.Muon(matrix,lr=.004,weight_decay=.01,momentum=.95,adjust_lr_fn='match_rms_adamw'),torch.optim.AdamW(rest,**kw)]


def future(m,h,l,s,tokens,k,rectified):
    cache={(): (h,l,s)}; logits=[]; gold=[]; states=[]
    for w in WORDS:
        a,b,t=cache[w[:-1]]; o=w[-1]
        a,b,z=step(m,a,b,tokens[o+2].expand(len(s)),k,rectified)
        t=TABLE[o,t]; cache[w]=(a,b,t); logits.append(z[-1]); gold.append(tokens[t]); states.append(torch.cat((a.flatten(1),b.flatten(1)),1))
    return torch.stack(logits,1),torch.stack(gold,1),torch.stack(states,1)


def summarize(z,y):
    hit=z.argmax(-1)==y
    mar=z.gather(-1,y[...,None]).squeeze(-1)-z.masked_fill(F.one_hot(y,11).bool(),-torch.inf).amax(-1)
    return dict(all6=int(hit[:,REV].all(1).sum()),all20=int(hit.all(1).sum()),reset=int(hit[:,RESET].sum()),correct=int(hit.sum()),nll=float(F.cross_entropy(z.flatten(0,1),y.flatten())),mean_worst_margin=float(mar[:,REV].amin(1).mean()))


def run(seed,arm,steps):
    torch.manual_seed(seed); tokens=torch.tensor(random.Random(seed).sample(range(1,11),6)); rectified=arm.startswith('rectified')
    m=PureSudokuTRM(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1).cpu().float()
    initial=digest(m); opts=optimizers(m,arm.endswith('_muon')); losses=[]; start=time.monotonic()
    for _ in range(steps):
        for opt in opts: opt.zero_grad(set_to_none=True)
        _,_,_,loss=roll(m,roster(2),tokens,4,rectified)
        assert torch.isfinite(loss); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(),2.,error_if_nonfinite=True)
        for opt in opts: opt.step()
        losses.append(float(loss.detach()))
    fit_seconds=time.monotonic()-start; m.eval(); result={}; raw={}; noise_gen=torch.Generator().manual_seed(seed+70000)
    with torch.no_grad():
        for k in (4,2,8):
            h,l,s,_=roll(m,roster(3),tokens,k,rectified)
            z,y,c= future(m,h,l,s,tokens,k,rectified)
            assert torch.isfinite(z).all(); result[f'clean{k}']=summarize(z,y); raw[f'clean{k}']=z.numpy(); raw['gold']=y.numpy()
            if k!=4: continue
            for j in range(2):
                def perturb(x):
                    d=torch.randn(x.shape,generator=noise_gen); return x+4*d/d.norm(dim=-1,keepdim=True)
                hh,ll=perturb(h),perturb(l); d=torch.cat(((hh-h).flatten(1),(ll-l).flatten(1)),1).norm(dim=1)
                assert float((d-8).abs().max())<1e-4
                z1,y1,c1=future(m,hh,ll,s,tokens,k,rectified); assert torch.equal(y1,y) and torch.isfinite(z1).all()
                key=f'noise{j}'; result[key]=summarize(z1,y); result[key]['state_amplification']=float(((c1-c).norm(dim=-1)/d[:,None]).mean()); result[key]['dose_error']=float((d-8).abs().max()); raw[key]=z1.numpy()
    return dict(seed=seed,arm=arm,tokens=tokens.tolist(),initial=initial,weights=digest(m),losses=losses,fit_seconds=fit_seconds,metrics=result),raw


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',type=Path,required=True); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); a.out.mkdir(parents=True,exist_ok=False); roots=[]; hashes={}
    for seed in ((1261699,) if a.smoke else SEEDS):
        root={}
        for arm in ARMS:
            m,z=run(seed,arm,2 if a.smoke else 64); root[arm]=m; f=a.out/f'{seed}-{arm}.npz'; np.savez(f,**z); hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest(); print(seed,arm,m['metrics']['clean4']['all6'],m['metrics']['noise0']['all6'],flush=True)
        assert len({v['initial'] for v in root.values()})==1
        roots.append(root)
    out=dict(scope='smoke' if a.smoke else 'development only',torch=str(torch.__version__),python=platform.python_version(),numpy=np.__version__,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),roots=roots,raw_sha256=hashes)
    (a.out/'receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    if not a.smoke:
        def robust(m): return sum(m['metrics'][f'noise{j}']['all6'] for j in range(2))/256
        spec=dict(schema_version=1,experiment_id='RLT-MUON-CPU01',independent_unit='paired independent model initialization and symbol mapping within fixed unary algebra',alpha='0.05',scientific_min_effect='0.10',target_effect='0.20',measurement_resolution='1/256',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=[])
        for root in roots:
            spec['pilot'].append(dict(unit_id=str(root[ARMS[0]]['seed']),paired_effect=str(robust(root['rectified_muon'])-robust(root['rectified_adamw'])),sham_effects=[str((m['metrics']['noise0']['all6']-m['metrics']['noise1']['all6'])/128) for m in root.values()]))
        (a.out/'pilot.json').write_text(json.dumps(spec,indent=2)+'\n')

if __name__=='__main__': main()
