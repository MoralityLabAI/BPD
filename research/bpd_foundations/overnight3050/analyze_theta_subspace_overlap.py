"""Compare fixed sampled Theta, fit-PCA and random weight-space subspaces."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
ARMS={'translated':'theta-family-translated','direct':'theta-family-direct-cpu',
      'shuffled_correspondence':'theta-family-shuffled-correspondence-cpu','shuffled_key':'theta-family-shuffled-key-cpu'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rec=json.loads((a.original/'export.json').read_text(encoding='utf8'))
    if sha(a.original/'gradients.npz')!=rec['gradients_sha256'] or sha(a.original/'base.pt')!=rec['base_sha256']:raise ValueError('original fit mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=z['fit_gradients'].astype(np.float64);roots=z['fit_roots'].copy()
    if fit.shape!=(192,532) or len(set(roots))!=12:raise ValueError('unexpected fit roots')
    bases={};jacs={};lineage={};directions=None
    for name,folder in ARMS.items():
        path=a.base/folder;probe=json.loads((path/'probe.json').read_text(encoding='utf8'));witness=path/'jacobian_raw.npz'
        if not probe['engineering_pass'] or sha(witness)!=probe['jacobian_sha256'] or probe['base_sha256']!=rec['base_sha256']:raise ValueError('probe mismatch')
        with np.load(witness,allow_pickle=False) as z:j=z['jacobian'].astype(np.float64);d=z['directions'].copy()
        if j.shape!=(532,16) or not np.isfinite(j).all():raise ValueError('invalid sampled Jacobian')
        if directions is None:directions=d
        elif not np.array_equal(d,directions):raise ValueError('latent directions differ')
        q,s,_=np.linalg.svd(j,full_matrices=False)
        if len(s)!=16 or np.min(s)<=max(j.shape)*np.finfo(float).eps*s[0]:raise ValueError('sampled rank mismatch')
        bases[name]=q[:,:16];jacs[name]=j
        lineage[name]={'probe_sha256':sha(path/'probe.json'),'jacobian_sha256':sha(witness),'lape_sha256':probe['lape_sha256'],
                       'device':probe['device'],'singular_values':s.tolist()}
    fit=unit=fit/np.linalg.norm(fit,axis=1,keepdims=True)
    weighted=np.vstack([unit[roots==r]/np.sqrt(np.sum(roots==r)) for r in np.unique(roots)])
    u,s,_=np.linalg.svd(weighted.T,full_matrices=False);bases['pca']=u[:,:16]
    for seed in (801,802,803,804):bases[f'random_{seed}']=np.linalg.qr(np.random.default_rng(seed).normal(size=(532,16)),mode='reduced')[0]
    overlaps={}
    for name,q in bases.items():
        overlaps[name]={}
        for other,v in bases.items():
            principal=np.linalg.svd(q.T@v,compute_uv=False);overlaps[name][other]={'normalized_projection_overlap':float(np.sum(principal**2)/16),'principal_cosines':principal.tolist()}
    columns={}
    for name,j in jacs.items():
        columns[name]={}
        for other,k in jacs.items():
            cos=np.sum(j*k,axis=0)/(np.linalg.norm(j,axis=0)*np.linalg.norm(k,axis=0))
            columns[name][other]={'mean':float(cos.mean()),'values':cos.tolist()}
    out={'scope':'sampled rank-16 weight-space geometry at one fixed lens base; not causal evidence',
         'dimension':532,'rank':16,'random_expected_overlap':16/532,'base_sha256':rec['base_sha256'],
         'original_gradients_sha256':rec['gradients_sha256'],'fit_pca_singular_values':s[:16].tolist(),
         'directions_sha256':hashlib.sha256(directions.tobytes()).hexdigest(),'lineage':lineage,'overlaps':overlaps,'corresponding_columns':columns,
         'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8');print(json.dumps({'overlap':{k:{j:v['normalized_projection_overlap'] for j,v in row.items()} for k,row in overlaps.items()},'column_means':{k:{j:v['mean'] for j,v in row.items()} for k,row in columns.items()}}))
if __name__=='__main__':main()
