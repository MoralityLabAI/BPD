"""CV-07: independent native development opportunity / oracle gate.

No confirmation data. Uses CV-06's exact CPU checkpoint, cache, delivery and
rank-one fitting. Hardness and dose fixed before scoring. The oracle can see
clean-input states and is diagnostic only. The learned map uses training
roots only; at evaluation it sees the corrupted state.
"""
import cv06 as c
import argparse, json, random, time, resource
from pathlib import Path
import numpy as np
import torch

SEED = 2026120707
PRIOR_SHA = '1fb6c504712b9b59f7ec4821fc909228450ed0fc660f5c54a5e38c201b5d6a96'
CLEAN_CLUES, CORRUPT_CLUES = 32, 29
DOSE = .5
MIN_FAILURES, MIN_CORRUPTION_LOSSES = 6, 3
MIN_EFFECT = .02


def valid_prior(path):
    if c.sha(path) != PRIOR_SHA:
        raise ValueError('CV-06 native receipt hash mismatch')
    d = json.loads(Path(path).read_text())
    if d['checkpoint_sha256'] != c.SHA or len(d['roster']) != 16:
        raise ValueError('wrong prior roster')
    return d


def generate_roots(ids, prior):
    from mechinterp.dark_fiber_gyms.sudoku_roster import (
        generate_diverse_solution, delete_clues, count_solutions,
        _is_novel_and_register)
    rng = random.Random(SEED)
    used, wl = set(), {}
    for row in prior['roster'].values():
        for q in (row['question'], row['corrupt']):
            _is_novel_and_register(q, used, wl)
    rows = {}
    for rid in ids:
        start = time.process_time()
        with c.arm():
            for attempt in range(100):
                answer = generate_diverse_solution(rng)
                q = delete_clues(answer, CLEAN_CLUES, rng)
                if q is None: continue
                cor = list(q); clues = [i for i,ch in enumerate(q) if ch != '.']
                rng.shuffle(clues)
                for i in clues:
                    old = cor[i]; cor[i] = '.'
                    if count_solutions(''.join(cor)) != 1: cor[i] = old
                    if sum(x != '.' for x in cor) == CORRUPT_CLUES: break
                cor = ''.join(cor)
                if sum(x != '.' for x in cor) != CORRUPT_CLUES: continue
                if count_solutions(q) != 1 or count_solutions(cor) != 1: raise AssertionError('uniqueness')
                if not _is_novel_and_register(q, used, wl) or not _is_novel_and_register(cor, used, wl): continue
                rows[rid] = {'question':q,'corrupt':cor,'answer':answer,'attempt':attempt+1,
                             'generation_cpu_seconds':time.process_time()-start}
                break
            else: raise RuntimeError('hard roster generation exhausted')
    return rows


def select_cell(model, row, cache):
    """Smallest corrupted-prefix top-two gap among ORIGINAL blank cells."""
    with torch.no_grad():
        logits = model.digit_logits(cache[0])[0]
        top = torch.topk(logits, 2, dim=-1).values
        gaps = (top[:,0] - top[:,1]).cpu().tolist()
    eligible = [i for i,ch in enumerate(row['question']) if ch == '.']
    if not eligible or not all(np.isfinite(gaps)): raise ValueError('invalid prefix gaps')
    return min(eligible,key=lambda i:(gaps[i],i))


def root_oracle(model, rid, row):
    with c.arm(): clean = c.prefix(model, row['question'])
    with c.arm(): corrupt = c.prefix(model, row['corrupt'])
    cell = select_cell(model, row, corrupt); row['cell'] = cell
    pos = model.puzzle_emb_len + cell
    oracle = (clean[0][0,pos] - corrupt[0][0,pos]).numpy().copy()
    if not np.isfinite(oracle).all() or np.linalg.norm(oracle) < 1e-12:
        raise ValueError('degenerate oracle')
    rng = np.random.default_rng([SEED, int(rid[1:]), int(rid.startswith('f'))])
    sham = rng.normal(size=model.hidden_size)
    result = {'root':rid,'cell':cell,'prefix_sha256':{
        'clean':[c.tensor_sha(x) for x in clean],
        'corrupt':[c.tensor_sha(x) for x in corrupt]},
        'oracle_residual_norm':float(np.linalg.norm(oracle))}
    with c.arm(): z, _ = c.resume(model, clean, cell)
    result['clean_input'] = c.metrics(z, row)
    with c.arm(): z, rec = c.resume(model, corrupt, cell)
    result['zero'] = {**c.metrics(z,row),'delivery':rec}
    with c.arm(): native = c.native_logits(model,row['corrupt'])
    parity = float((native-z).abs().max())
    if parity != 0: raise ValueError('cache parity failure')
    result['zero_edit_parity'] = parity
    for name, direction in [('oracle',oracle),('random_sham',sham),('reverse',-oracle)]:
        with c.arm(): z, rec = c.resume(model, corrupt, cell, direction)
        result[name] = {**c.metrics(z,row),'delivery':rec}
    norms = [result[k]['delivery']['actual_norm'] for k in ('oracle','random_sham','reverse')]
    if (max(norms)-min(norms))/max(norms)>1e-5: raise ValueError('dose mismatch')
    return result


def opportunity(rows):
    if len(rows)!=16 or len({r['root'] for r in rows})!=16: raise ValueError('16 distinct roots required')
    avg=lambda a,b: float(np.mean([r[a]['blank_accuracy']-r[b]['blank_accuracy'] for r in rows]))
    fails=sum(not r['zero']['whole_exact'] for r in rows)
    loss=sum(r['clean_input']['blank_accuracy']>r['zero']['blank_accuracy'] for r in rows)
    delta=avg('oracle','random_sham'); gain=avg('oracle','zero')
    reasons=[]
    if fails<MIN_FAILURES: reasons.append('insufficient_corrupted_zero_edit_failures')
    if loss<MIN_CORRUPTION_LOSSES: reasons.append('insufficient_clean_to_corrupt_degradation')
    if delta<MIN_EFFECT: reasons.append('oracle_vs_sham_below_floor')
    if gain<MIN_EFFECT: reasons.append('oracle_vs_zero_below_floor')
    return {'verdict':'DEVELOPMENT_FIT_PILOT' if not reasons else 'REDESIGN_OR_PILOT_ONLY',
            'reasons':reasons,'zero_whole_failures':fails,'clean_better_roots':loss,
            'oracle_minus_sham_blank_accuracy':delta,'oracle_minus_zero_blank_accuracy':gain,
            'whole_exact':{a:sum(r[a]['whole_exact'] for r in rows) for a in ('clean_input','zero','oracle','random_sham','reverse')},
            'mean_blank_accuracy':{a:float(np.mean([r[a]['blank_accuracy'] for r in rows])) for a in ('clean_input','zero','oracle','random_sham','reverse')}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if c.sha(a.checkpoint)!=c.SHA: raise ValueError('checkpoint mismatch')
    prior=valid_prior(a.prior)
    from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM
    from mechinterp.dark_fiber_gyms import sudoku_roster
    from mechinterp.loopscope02.scripts import trm_sudoku
    import spiral_ln.evaluation_cv as cv, spiral_ln.evaluation_cv02 as cv02
    start=time.process_time()
    sd=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    model=PureSudokuTRM.from_state_dict(sd,dtype=torch.float32).eval(); del sd
    c.SEED=SEED; c.DOSE=DOSE
    _,_,_,dev,fresh=c.schedule()
    roster=generate_roots(dev+fresh,prior)
    rows=[root_oracle(model,r,roster[r]) for r in dev+fresh]
    gate=opportunity(rows)
    result={'schema':'BPD/CV-07/oracle-development/v1','evidence':'development_only',
            'checkpoint_sha256':c.SHA,'prior_receipt_sha256':PRIOR_SHA,'seed':SEED,
            'clean_clues':CLEAN_CLUES,'corrupt_clues':CORRUPT_CLUES,'dose':DOSE,
            'gate':gate,'roster':roster,'oracle_rows':rows,'learned_pilot':None,
            'source_sha256':{name:c.sha(path) for name,path in [('cv07.py',__file__),('cv06.py',c.__file__),('trm_sudoku.py',trm_sudoku.__file__),('sudoku_roster.py',sudoku_roster.__file__),('evaluation_cv.py',cv.__file__),('evaluation_cv02.py',cv02.__file__)]},
            'limits':'Development signal gate only; oracle uses unavailable clean-input information. No confirmation, no matched-budget allocation, no historical training-corpus audit. All roots are reported; gate and site chosen without final labels, except the declared outcome-based oracle gate. Learned pilot conditional on development gate.'}
    a.out.parent.mkdir(parents=True,exist_ok=True)
    def save():
        result['cpu_seconds_total']=time.process_time()-start
        result['resource']={'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'address_space_cap_bytes':c.CAP}
        a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    save()
    # Do not buy more split/seed/root extensions with a weak oracle. Even
    # when it passes, acquire only the 40-row learned engineering pilot.
    if gate['verdict']=='DEVELOPMENT_FIT_PILOT':
        result['learned_pilot']=c.run(model,roster,'gaoxin492/step_21700',c.SHA,False)
        save()
    print(json.dumps({k:result[k] for k in ('schema','gate','cpu_seconds_total','resource')},indent=2))
    if result['learned_pilot'] is not None:
        print(json.dumps({'learned_pilot_advice':result['learned_pilot']['advice']},indent=2))


if __name__=='__main__': main()
