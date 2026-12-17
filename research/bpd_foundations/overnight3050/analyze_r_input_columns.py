"""Describe fixed rank-4 coordinate bases for R's five input columns."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    old=json.loads((a.original/'export.json').read_text(encoding='utf8'));fresh=a.base/'paired-one-block-dev';fr=json.loads((fresh/'export.json').read_text(encoding='utf8'));fa=json.loads((fresh/'audit.json').read_text(encoding='utf8'))
    spectrum=a.base/'r-block-rank-spectrum.json';audit=json.loads((a.base/'r-block-rank-spectrum-audit.json').read_text(encoding='utf8'))
    if not audit['passed'] or sha(spectrum)!=audit['report_sha256'] or sha(a.original/'gradients.npz')!=old['gradients_sha256'] or not fa['passed'] or sha(fresh/'gradients.npz')!=fr['gradients_sha256'] or old['keys']!=['D.weight','E.weight','R.weight'] or old['shapes']!=[[64,4],[4,64],[4,5]]:raise ValueError('source mismatch')
    spec=json.loads(spectrum.read_text(encoding='utf8'))
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:dev=z['dev_gradients'].astype(np.float64);dr=z['dev_roots'].copy()
    with np.load(fresh/'gradients.npz',allow_pickle=False) as z:new=z['dev_gradients'].astype(np.float64);nr=z['dev_roots'].copy()
    cohorts={}
    for name,g,roots in [('original_dev',dev,dr),('fresh_one_block',new,nr)]:
        if g.shape!=(192,532) or len(set(roots))!=12:raise ValueError('cohort mismatch')
        squared=g[:,512:532].reshape(-1,4,5)**2;column=squared.sum(axis=1);rnorm=column.sum(axis=1);total=(g*g).sum(axis=1)
        if np.any(rnorm<=1e-20):raise ValueError('zero R gradient')
        prior={r['root']:r for r in spec['cohorts'][name]['4']['roots']};rows=[]
        for root in np.unique(roots):
            ix=roots==root;ref=prior[int(root)]
            cols=[{'input_column':j,'role':'target_bit' if j==4 else f'latent_{j}',
                   'global':float((column[ix,j]/total[ix]).mean()),'within_R':float((column[ix,j]/rnorm[ix]).mean())} for j in range(5)]
            if abs(sum(x['within_R'] for x in cols)-1)>1e-10:raise ValueError('column fractions do not sum')
            rows.append({'root':int(root),'n_chunks':int(ix.sum()),'columns':cols,
                         'latent_columns_global':sum(x['global'] for x in cols[:4]),'target_global':cols[4]['global'],
                         'pca4':ref['capture']['pca'],'random4':{f'random_{s}':ref['capture'][f'random_{s}'] for s in (801,802,803,804)}})
        mean_cols=[{'input_column':j,'role':'target_bit' if j==4 else f'latent_{j}',
                    'global':float(np.mean([r['columns'][j]['global'] for r in rows])),
                    'within_R':float(np.mean([r['columns'][j]['within_R'] for r in rows]))} for j in range(5)]
        cohorts[name]={'roots':rows,'equal_root_mean':{'columns':mean_cols,'latent_columns_global':float(np.mean([r['latent_columns_global'] for r in rows])),
            'pca4':{m:float(np.mean([r['pca4'][m] for r in rows])) for m in ('global','within_R')},
            'random4':{m:float(np.mean([r['random4'][f'random_{s}'][m] for r in rows for s in (801,802,803,804)])) for m in ('global','within_R')}}}
    out={'scope':'post-result rank-4 R input-coordinate energy; not causal or a Theta tangent',
         'base_sha256':old['base_sha256'],'original_gradients_sha256':old['gradients_sha256'],'fresh_gradients_sha256':fr['gradients_sha256'],
         'rank_spectrum_sha256':sha(spectrum),'lens_source_sha256':sha(Path('research/bpd_foundations/rlt01/lens.py')),
         'cohorts':cohorts,'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({k:v['equal_root_mean'] for k,v in cohorts.items()}))
if __name__=='__main__':main()
