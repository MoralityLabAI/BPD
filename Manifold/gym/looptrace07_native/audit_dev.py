"""Independently audit LT-07J retained roots, logits, scores, and hash chain."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mechinterp.dark_fiber_gyms.sudoku_roster import count_solutions
from .fit_sudoku import validate


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--runs',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--registration',type=Path,default=Path(__file__).with_name('LT07J_REGISTRATION.json'))
    a=p.parse_args()
    torch.set_num_threads(1)
    registration=a.registration
    reg=json.loads(registration.read_text(encoding='utf-8'))
    manifest=json.loads((a.runs/'manifest.json').read_text(encoding='utf-8'))
    if [x['seed'] for x in manifest]!=reg['seeds']: raise ValueError('manifest seeds differ')
    seen=set(); arms=0
    for m in manifest:
        folder=a.runs/str(m['seed'])
        d=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
        if d['status']!='ALL_ADMITTED' or d['registration_sha256']!=sha(registration) or d['responses_sha256']!=sha(folder/'responses.npz'):
            raise ValueError('receipt or hash mismatch')
        q=d['question']; ans=d['answer']; validate(q,ans)
        rid=hashlib.sha256(q.encode()).hexdigest()
        if rid!=d['root_sha256'] or rid in seen or count_solutions(q)!=1: raise ValueError('root identity or uniqueness')
        seen.add(rid)
        labels=torch.tensor([int(c)-1 for c in ans]); mask=torch.tensor([c=='.' for c in q])
        with np.load(folder/'responses.npz',allow_pickle=False) as f:
            clean=torch.from_numpy(f['clean_digit_logits'].copy())
            base=clean.argmax(-1)==labels
            if int(base[mask].sum())!=d['clean']['correct_blanks'] or abs(float(F.cross_entropy(clean[mask],labels[mask]))-d['clean']['blank_nll'])>1e-6:
                raise ValueError('clean endpoint mismatch')
            for row in d['rows']:
                name=row['arm']; logits=torch.from_numpy(f[name+'_logits'].copy())
                hit=logits.argmax(-1)==labels
                if (not row['admitted'] or row['delivery_relative_error']>.01 or row['local_dose_relative_error']>2e-6
                    or int(hit[mask].sum())!=row['correct_blanks']
                    or int((~base&hit&mask).sum())!=row['recovered_blanks']
                    or int((base&~hit&mask).sum())!=row['corrupted_blanks']
                    or abs(float(F.cross_entropy(logits[mask],labels[mask]))-row['blank_nll'])>1e-6):
                    raise ValueError('arm endpoint or recorded gate mismatch')
                arms+=1
    result={'status':'PASS','scope':'offline replay of saved logits and recorded delivery metrics; not a new native delivery check',
            'registration_sha256':sha(registration),'unique_roots':len(seen),'arms':arms,
            'limitations':'does not establish training-data independence or independently replay the native hook'}
    a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__': main()
