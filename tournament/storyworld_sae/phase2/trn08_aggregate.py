"""Aggregate frozen native scores by root, reasoning family and visit."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    f=json.loads((a.run/'frozen/fit.json').read_text());evaluation=json.loads((a.run/'evaluation-results/results.json').read_text());v=json.loads((a.run/'evaluation/manifest.json').read_text());gold=json.loads((a.run/'evaluation-labels.json').read_text());rows=v['rows'];y=np.array([gold[r['case_id']] for r in rows]);results={};accuracy={}
    for key,receipt in f['fits'].items():
        scorefile=a.run/'evaluation-results'/(key+'.npz')
        with scorefile.open('rb') as source:digest=hashlib.file_digest(source,'sha256').hexdigest()
        if digest!=evaluation['scores'][key]['arrays_sha256']:raise ValueError('score archive digest mismatch')
        with np.load(scorefile,allow_pickle=False) as z:ids=z['top_ids'];nll=z['nll'];radius=z['radius']
        if ids.shape[:2]!=nll.shape or nll.shape!=radius.shape or len(ids)!=len(rows):raise ValueError('score geometry mismatch')
        hit1=ids[:,:,0]==y[:,None];hit10=(ids==y[:,None,None]).any(-1);roots=sorted({r['root_id'] for r in rows});scores={r:float(hit1[[i for i,x in enumerate(rows) if x['root_id']==r]].mean()) for r in roots};accuracy[key]=scores
        families={}
        for family in sorted({r['family'] for r in rows}):
            ix=[i for i,r in enumerate(rows) if r['family']==family];families[family]={'cases':len(ix),'top1':float(hit1[ix].mean()),'top10':float(hit10[ix].mean()),'nll':float(nll[ix].mean())}
        results[key]={'root_top1':float(np.mean(list(scores.values()))),'root_scores':scores,'top10':float(hit10.mean()),'nll':float(nll.mean()),'top1_by_visit':hit1.mean(0).tolist(),'top10_by_visit':hit10.mean(0).tolist(),'nll_by_visit':nll.mean(0).tolist(),'max_relative_radius':float(radius.max()),'families':families,'parameters':receipt['trainable_parameters'],'orthogonality_max_abs':receipt['orthogonality_max_abs'],'output_subspace_drift':receipt['output_subspace_drift']}
    pairs={}
    for budget in f['budgets']:
        b=f'{budget}-111-joint_bpd__learned';r=f'{budget}-111-joint_random_source__learned';raw=f'{budget}-111-raw__learned'
        for comparator in (r,raw):
            dif={k:accuracy[b][k]-accuracy[comparator][k] for k in accuracy[b]}
            pairs[f'{b} minus {comparator}']={'mean_difference':float(np.mean(list(dif.values()))),'wins':sum(x>0 for x in dif.values()),'losses':sum(x<0 for x in dif.values()),'ties':sum(x==0 for x in dif.values()),'root_differences':dif}
    for key,score in accuracy.items():
        budget=key.split('-',1)[0];baseline=f'{budget}-111-raw__learned';other=accuracy[baseline];d={k:score[k]-other[k] for k in score}
        pairs[f'{key} minus {baseline}']={'mean_difference':float(np.mean(list(d.values()))),'wins':sum(x>0 for x in d.values()),'losses':sum(x<0 for x in d.values()),'ties':sum(x==0 for x in d.values()),'root_differences':d}
    report={'scope':'development-only; no independent confirmation','visits':[29,41],'n_roots':len({r['root_id'] for r in rows}),'n_cases':len(rows),'results':results,'paired':pairs}
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
