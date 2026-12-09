"""Replay overlap spectra with Gram eigendecomposition and alternate bases."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.overnight3050.analyze_theta_subspace_overlap import ARMS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    report=json.loads(a.report.read_text(encoding='utf8'));old=json.loads((a.original/'export.json').read_text(encoding='utf8'))
    if sha(a.original/'gradients.npz')!=report['original_gradients_sha256'] or old['base_sha256']!=report['base_sha256']:raise ValueError('fit input mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=z['fit_gradients'].astype(np.float64);roots=z['fit_roots'].copy()
    bases={};jacs={};errors=[]
    for name,folder in ARMS.items():
        path=a.base/folder;witness=path/'jacobian_raw.npz';line=report['lineage'][name]
        if sha(witness)!=line['jacobian_sha256'] or sha(path/'probe.json')!=line['probe_sha256']:raise ValueError('probe lineage mismatch')
        with np.load(witness,allow_pickle=False) as z:j=z['jacobian'].astype(np.float64);directions=z['directions'].copy()
        if hashlib.sha256(directions.tobytes()).hexdigest()!=report['directions_sha256']:raise ValueError('latent direction mismatch')
        eig,vec=np.linalg.eigh(j.T@j);order=np.argsort(eig)[::-1];eig=eig[order];vec=vec[:,order]
        if np.min(eig)<=0:raise ValueError('nonpositive eigenvalue')
        bases[name]=(j@vec)/np.sqrt(eig)[None,:];jacs[name]=torch.tensor(j,dtype=torch.float64)
        errors.extend(abs(np.sqrt(eig)-np.asarray(line['singular_values'])))
    unit=fit/np.linalg.norm(fit,axis=1,keepdims=True)
    w=np.vstack([unit[roots==r]/np.sqrt(np.sum(roots==r)) for r in np.unique(roots)])
    eig,vec=np.linalg.eigh(w@w.T);order=np.argsort(eig)[::-1][:16];eig=eig[order];vec=vec[:,order]
    bases['pca']=(w.T@vec)/np.sqrt(eig)[None,:]
    errors.extend(abs(np.sqrt(eig)-np.asarray(report['fit_pca_singular_values'])))
    for seed in (801,802,803,804):bases[f'random_{seed}']=np.linalg.svd(np.random.default_rng(seed).normal(size=(532,16)),full_matrices=False)[0]
    for name,q in bases.items():
        for other,v in bases.items():
            eig=np.linalg.eigvalsh((q.T@v)@(q.T@v).T);principal=np.sqrt(np.clip(eig,0,None))[::-1]
            prior=report['overlaps'][name][other]
            errors.append(abs(float((principal**2).sum()/16)-prior['normalized_projection_overlap']))
            errors.extend(abs(principal-np.asarray(prior['principal_cosines'])))
    for name,j in jacs.items():
        for other,k in jacs.items():
            cos=torch.nn.functional.cosine_similarity(j.T,k.T,dim=1).numpy();errors.extend(abs(cos-np.asarray(report['corresponding_columns'][name][other]['values'])))
    maximum=float(max(errors));assert maximum<1e-8
    out={'passed':True,'maximum_spectral_or_overlap_error':maximum,'report_sha256':sha(a.report),
         'method':'Gram eigendecomposition, alternate random SVD bases, and torch FP64 column cosines',
         'scope':'independent arithmetic replay at one fixed lens base; no causal claim'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
