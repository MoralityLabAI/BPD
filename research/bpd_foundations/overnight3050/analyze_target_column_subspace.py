"""Compare fixed target-bit coordinate subspace with exposed fit/Theta bases."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from research.bpd_foundations.overnight3050.analyze_theta_subspace_overlap import ARMS
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--original',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    old=json.loads((a.original/'export.json').read_text(encoding='utf8'));rank=a.base/'r-block-rank-spectrum.json';rank_audit=json.loads((a.base/'r-block-rank-spectrum-audit.json').read_text(encoding='utf8'))
    overlap=a.base/'theta-subspace-overlap.json';overlap_audit=json.loads((a.base/'theta-subspace-overlap-audit.json').read_text(encoding='utf8'))
    if sha(a.original/'gradients.npz')!=old['gradients_sha256'] or not rank_audit['passed'] or sha(rank)!=rank_audit['report_sha256'] or not overlap_audit['passed'] or sha(overlap)!=overlap_audit['report_sha256']:raise ValueError('input audit mismatch')
    with np.load(a.original/'gradients.npz',allow_pickle=False) as z:fit=z['fit_gradients'].astype(np.float64);roots=z['fit_roots'].copy()
    unit=fit/np.linalg.norm(fit,axis=1,keepdims=True);w=np.vstack([unit[roots==r]/np.sqrt(np.sum(roots==r)) for r in np.unique(roots)])
    target=np.zeros((532,4));target[[516,521,526,531],np.arange(4)]=1
    bases={};q=np.zeros((532,4));q[512:532]=np.linalg.svd(w[:,512:532].T,full_matrices=False)[0][:,:4];bases['R_pca4']=q
    bases['whole_pca16']=np.linalg.svd(w.T,full_matrices=False)[0][:,:16]
    for seed in (801,802,803,804):
        q=np.zeros((532,4));q[512:532]=np.linalg.qr(np.random.default_rng(seed).normal(size=(20,16)),mode='reduced')[0][:,:4];bases[f'R_random4_{seed}']=q
        bases[f'whole_random16_{seed}']=np.linalg.qr(np.random.default_rng(seed).normal(size=(532,16)),mode='reduced')[0]
    lineage={}
    for name,folder in ARMS.items():
        path=a.base/folder/'jacobian_raw.npz';probe=json.loads((path.parent/'probe.json').read_text(encoding='utf8'))
        if sha(path)!=probe['jacobian_sha256'] or probe['base_sha256']!=old['base_sha256']:raise ValueError('Theta witness mismatch')
        with np.load(path,allow_pickle=False) as z:j=z['jacobian'].astype(np.float64)
        bases[f'theta_{name}']=np.linalg.svd(j,full_matrices=False)[0][:,:16];lineage[name]={'jacobian_sha256':sha(path),'probe_sha256':sha(path.parent/'probe.json'),'device':probe['device']}
    rows={}
    for name,q in bases.items():
        cos=np.linalg.svd(target.T@q,compute_uv=False);rows[name]={'target_fraction_captured':float(np.sum(cos*cos)/4),'principal_cosines':cos.tolist(),'comparator_rank':q.shape[1]}
    out={'scope':'post-result fixed target-coordinate subspace overlap, not behavioral or causal',
         'target_flat_indices':[516,521,526,531],'target_rank':4,'R_random_reference':.2,'whole_random_reference':16/532,
         'base_sha256':old['base_sha256'],'original_gradients_sha256':old['gradients_sha256'],'rank_report_sha256':sha(rank),
         'theta_overlap_sha256':sha(overlap),'theta_lineage':lineage,'results':rows,'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(rows))
if __name__=='__main__':main()
