"""Verify and summarize all bounded LT-07F native coordinate/rank arms."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--grid', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    manifest = json.loads((a.grid/'manifest.json').read_text(encoding='utf-8'))
    expected = {(k,r) for k in (1,2,4,8,13,32,64) for r in (1,2,4,8)}
    if {(x['coordinates'],x['svd_rank']) for x in manifest} != expected or len(manifest)!=28:
        raise ValueError('incomplete or duplicate grid')
    rows = []
    for entry in manifest:
        k,r = entry['coordinates'],entry['svd_rank']
        path = a.grid/f'k{k}_r{r}'
        row = dict(entry)
        if (path/'receipt.json').exists():
            d = json.loads((path/'receipt.json').read_text(encoding='utf-8'))
            if d['status']=='DELIVERY_PASSED':
                data=(path/'adapter.npz').read_bytes()
                if hashlib.sha256(data).hexdigest()!=d['adapter_sha256']:
                    raise ValueError('adapter hash mismatch')
                with np.load(path/'adapter.npz',allow_pickle=False) as z:
                    reconstructed=z['u_sigma']@np.einsum('i,ijk->jk',z['coordinates'],z['projection'])@z['vh']
                    delta=z['delta']
                    error=float(np.linalg.norm(reconstructed-delta)/max(np.linalg.norm(delta),1e-30))
                if error>1e-5:
                    raise ValueError('adapter reconstruction mismatch')
                row.update({'reconstruction_relative_error':error,
                            'max_pretrain_delivery_relative_error':max(x['relative_l2'] for x in d['pretraining_delivery']),
                            'max_trained_delivery_relative_error':max(x['relative_l2'] for x in d['delivery']),
                            'relative_weight_frobenius':d['relative_weight_frobenius'],
                            'trainable_coordinates':k, 'maximum_core_dimension':min(k,r*r),
                            'first_loss':d['losses'][0], 'last_preupdate_loss':d['losses'][-1],
                            'train':d['train'], 'dev':d['dev']})
        rows.append(row)
    result={'scope':'exposed one-checkpoint engineering grid; not independent evaluation',
            'expected_arms':28,'passed_arms':sum(x['status']=='DELIVERY_PASSED' for x in rows),
            'failed_or_missing_arms':sum(x['status']!='DELIVERY_PASSED' for x in rows),'rows':rows}
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps({'passed_arms':result['passed_arms'],'failed_or_missing_arms':result['failed_or_missing_arms']}))


if __name__=='__main__':
    main()
