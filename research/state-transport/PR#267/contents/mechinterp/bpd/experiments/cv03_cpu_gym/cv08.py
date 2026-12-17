"""CV-08: privileged coupled-state/input transplant; CPU development only."""
import cv06 as c
import argparse, itertools, json, random, resource, time
from pathlib import Path
import numpy as np
import torch

SEED=2026120708
N=24
PRIOR_HASHES=('1fb6c504712b9b59f7ec4821fc909228450ed0fc660f5c54a5e38c201b5d6a96',
              '072f54db6ffb82acc16d4f4d5b866944477172f3ce533e4776b463e3ae03bd6b')
BITS=tuple(''.join(map(str,t)) for t in itertools.product((0,1),repeat=3))
NAMES=('H','L','X')


def load_priors(paths):
    prior=[]
    for path,expected in zip(paths,PRIOR_HASHES,strict=True):
        if c.sha(path)!=expected: raise ValueError('prior receipt SHA mismatch')
        d=json.loads(Path(path).read_text())
        if d['checkpoint_sha256']!=c.SHA or len(d['roster'])!=16: raise ValueError('wrong prior roster')
        prior.extend(d['roster'].values())
    return prior


def generate_roster(prior):
    from mechinterp.dark_fiber_gyms.sudoku_roster import generate_diverse_solution,delete_clues,count_solutions,_is_novel_and_register
    rng=random.Random(SEED); used=set(); wl={}; rows={}
    for row in prior:
        for q in (row['question'],row['corrupt']): _is_novel_and_register(q,used,wl)
    for i in range(N):
        start=time.process_time()
        with c.arm():
            for attempt in range(100):
                answer=generate_diverse_solution(rng); q=delete_clues(answer,32,rng)
                if q is None: continue
                cor=list(q); clues=[j for j,ch in enumerate(q) if ch!='.']; rng.shuffle(clues)
                for j in clues:
                    v=cor[j]; cor[j]='.'
                    if count_solutions(''.join(cor))!=1: cor[j]=v
                    if sum(ch!='.' for ch in cor)==29: break
                cor=''.join(cor)
                if sum(ch!='.' for ch in cor)!=29: continue
                if count_solutions(q)!=1 or count_solutions(cor)!=1: raise ValueError('uniqueness failed')
                if not _is_novel_and_register(q,used,wl) or not _is_novel_and_register(cor,used,wl): continue
                rows[f'd{i:02}']={'question':q,'corrupt':cor,'answer':answer,'attempt':attempt+1,'generation_cpu_seconds':time.process_time()-start}
                break
            else: raise RuntimeError('roster exhausted')
    return rows


def select_cell(model,row,cache):
    with torch.no_grad():
        top=torch.topk(model.digit_logits(cache[0])[0],2,dim=-1).values
        gaps=(top[:,0]-top[:,1]).tolist()
    if not all(np.isfinite(gaps)): raise ValueError('nonfinite logits')
    return min((i for i,ch in enumerate(row['question']) if ch=='.'),key=lambda i:(gaps[i],i))


def hybrid(clean,corrupt,bits):
    if bits not in BITS or len(clean)!=3 or len(corrupt)!=3: raise ValueError('invalid factorial arm')
    out=[]; receipts={}
    for name,a,b,flag in zip(NAMES,clean,corrupt,bits):
        if a.shape!=b.shape or a.dtype!=b.dtype or a.device!=b.device: raise ValueError('tensor mismatch')
        z=(a if flag=='1' else b).clone()
        expected=a if flag=='1' else b
        if not torch.equal(z,expected): raise ValueError('transplant failed')
        delta=(z-b).float(); clean_delta=(a-b).float()
        if not torch.isfinite(delta).all(): raise ValueError('nonfinite transplant')
        receipts[name]={'source':'clean' if flag=='1' else 'corrupt','selected_sha256':c.tensor_sha(z),'expected_sha256':c.tensor_sha(expected),'edit_l2':float(delta.norm()),'full_clean_difference_l2':float(clean_delta.norm()),'exact_delivery':True}
        out.append(z)
    return tuple(out),receipts


def run_root(model,rid,row):
    start=time.process_time()
    with c.arm(): clean=c.prefix(model,row['question'])
    with c.arm(): corrupt=c.prefix(model,row['corrupt'])
    originals={'clean':[c.tensor_sha(x) for x in clean],'corrupt':[c.tensor_sha(x) for x in corrupt]}
    cell=select_cell(model,row,corrupt); row={**row,'cell':cell}
    with c.arm(): ref0=c.native_logits(model,row['corrupt'])
    with c.arm(): ref1=c.native_logits(model,row['question'])
    out={}
    for bits in BITS:
        t=time.process_time()
        with c.arm():
            cache,rec=hybrid(clean,corrupt,bits)
            z,_=c.resume(model,cache,cell)
        if not torch.isfinite(z).all(): raise ValueError('nonfinite continuation')
        parity=None
        if bits in ('000','111'):
            parity=float((z-(ref0 if bits=='000' else ref1)).abs().max())
            if parity!=0.: raise ValueError('native endpoint parity failure')
        out[bits]={**c.metrics(z,row),'source_receipt':rec,'logit_sha256':c.tensor_sha(z),'native_endpoint_max_error':parity,'cpu_seconds':time.process_time()-t}
    if originals!={'clean':[c.tensor_sha(x) for x in clean],'corrupt':[c.tensor_sha(x) for x in corrupt]}: raise ValueError('cache mutated')
    return {'root':rid,'cell':cell,'prefix_sha256':originals,'arms':out,'cpu_seconds':time.process_time()-start}


def summarize(rows):
    if not rows or len({r['root'] for r in rows})!=len(rows) or any(set(r['arms'])!=set(BITS) for r in rows): raise ValueError('invalid root panel')
    n=len(rows); vals={b:np.array([r['arms'][b]['blank_accuracy'] for r in rows],float) for b in BITS}
    a=np.column_stack([vals[b] for b in BITS]); idx=np.random.default_rng(SEED+1).integers(n,size=(10000,n))
    def stat(v):
        return {'mean':float(v.mean()),'ci95':np.quantile(v[idx].mean(1),[.025,.975]).tolist(),'wins_ties_losses':[int((v>1e-7).sum()),int((np.abs(v)<=1e-7).sum()),int((v< -1e-7).sum())]}
    arms={b:{'blank_accuracy':float(vals[b].mean()),'whole_exact':sum(r['arms'][b]['whole_exact'] for r in rows),'target_correct':sum(r['arms'][b]['target_correct'] for r in rows),'gain_vs_000':stat(vals[b]-vals['000'])} for b in BITS}
    # Standard factorial contrasts: difference of means with products of +/-1 signs.
    contrasts={}
    for size in (1,2,3):
        for subset in itertools.combinations(range(3),size):
            sign=np.array([np.prod([1 if b[i]=='1' else -1 for i in subset]) for b in BITS])
            contrasts[''.join(NAMES[i] for i in subset)]=stat(a@sign/4)
    failures=n-arms['000']['whole_exact']; degraded=int((vals['111']>vals['000']+1e-7).sum())
    ceiling=float((vals['111']-vals['000']).mean()); state_gains={b:arms[b]['gain_vs_000']['mean'] for b in ('100','010','110')}
    eligible=[b for b,v in state_gains.items() if v>=.02]
    gate={'verdict':'STATE_REPAIR_DEVELOPMENT_CANDIDATE' if failures>=6 and degraded>=3 and eligible else 'REDESIGN_OR_PILOT_ONLY', 'failures':failures,'clean_better_roots':degraded,'eligible_state_arms':eligible,'threshold':.02,'selected_state_arm':max(eligible,key=lambda b:(state_gains[b],b)) if eligible and failures>=6 and degraded>=3 else None}
    return {'roots':n,'arms':arms,'factorial_effects':contrasts,'clean_corrupt_gap':ceiling,'state_only_recovery_fraction':{b:(v/ceiling if ceiling>0 else None) for b,v in state_gains.items()},'HL_synergy_at_corrupt_X':stat(vals['110']-vals['100']-vals['010']+vals['000']),'X_gain_at_clean_HL':stat(vals['111']-vals['110']),'gate':gate}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','prior06','prior07','out'): p.add_argument('--'+name,type=Path,required=True)
    args=p.parse_args(); start=time.process_time()
    if c.sha(args.checkpoint)!=c.SHA: raise ValueError('checkpoint mismatch')
    prior=load_priors((args.prior06,args.prior07))
    from mechinterp.loopscope02.scripts import trm_sudoku
    from mechinterp.dark_fiber_gyms import sudoku_roster
    sd=torch.load(args.checkpoint,map_location='cpu',weights_only=True)
    model=trm_sudoku.PureSudokuTRM.from_state_dict(sd,dtype=torch.float32).eval(); del sd
    roster=generate_roster(prior); rows=[run_root(model,rid,row) for rid,row in roster.items()]
    result={'schema':'BPD/CV-08/factorial-development/v1','evidence':'privileged_development_diagnostic','checkpoint_sha256':c.SHA,'prior_sha256':PRIOR_HASHES,'seed':SEED,'roster':roster,'rows':rows,'summary':summarize(rows),'source_sha256':{name:c.sha(path) for name,path in [('cv08.py',__file__),('cv06.py',c.__file__),('trm_sudoku.py',trm_sudoku.__file__),('sudoku_roster.py',sudoku_roster.__file__)]},'cpu_seconds_total':time.process_time()-start,'resource':{'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'address_space_cap_bytes':c.CAP},'limits':'Whole tensors transplanted from paired clean input, privileged access; not a learned or dose-matched intervention. 111 reproduces clean continuation by construction. Effects conditional on the frozen checkpoint, generator and H1 site. Descriptive unadjusted root bootstrap, no confirmation or prior training-corpus audit. No learned fits.'}
    args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('summary','cpu_seconds_total','resource')},indent=2))

if __name__=='__main__': main()
