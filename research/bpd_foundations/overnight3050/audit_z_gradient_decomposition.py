"""Replay frozen-upstream gradient comparisons using explicit torch indexing."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    r=json.loads(a.report.read_text(encoding='utf8'));exp=a.base/'z-scale-dev'
    if sha(exp/'gradients.npz')!=r['gradient_sha256'] or sha(exp/'scores.json')!=r['scores_sha256'] or sha(a.base/'z-scale-mechanism.json')!=r['mechanism_sha256']:raise ValueError('input mismatch')
    with np.load(exp/'gradients.npz',allow_pickle=False) as z:g=torch.tensor(z['gradients'],dtype=torch.float64);roots=z['roots'].copy();coh=z['cohort'].copy()
    target=[516,521,526,531];latent=[512+5*i+j for i in range(4) for j in range(4)];errors=[]
    for row in r['roots']:
        ix=np.flatnonzero((roots==row['root'])&(coh=='fresh_one_block'));assert len(ix)==row['n_chunks']==16
        one=g[ix,0];eight=g[ix,1];reference=one[:,512:532].clone().reshape(-1,4,5);reference[:,:,:4]*=8
        pairs={'full_R':(eight[:,512:532],reference.reshape(-1,20)),
               'target_column':(eight[:,target],one[:,target]),'latent_columns':(eight[:,latent],one[:,latent]*8)}
        for name,(actual,ref) in pairs.items():
            an=torch.linalg.vector_norm(actual,dim=1);rn=torch.linalg.vector_norm(ref,dim=1)
            values={'cosine':float(torch.nn.functional.cosine_similarity(actual,ref,dim=1).mean()),
                    'actual_to_reference_norm_ratio':float((an/rn).mean()),
                    'relative_l2_error_to_actual':float((torch.linalg.vector_norm(actual-ref,dim=1)/an).mean())}
            errors.extend(abs(v-row['comparisons'][name][k]) for k,v in values.items())
    maximum=float(max(errors));assert maximum<1e-8
    out={'passed':True,'maximum_root_metric_error':maximum,'report_sha256':sha(a.report),
         'method':'explicit coordinate indexing and torch FP64 vector replay','scope':'fresh cohort numerical replay only'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
