"""Replay exact target rows and descriptive metrics with torch FP64."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    pairs=a.base/'additional-family-pairs/pairs.npz';report=a.base/'additional-family-scores.json';bridge=a.base/'family-bridge/bridge.npz'
    with np.load(pairs,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(bridge,allow_pickle=False) as z:b={k:z[k].copy() for k in z.files}
    r=json.loads(report.read_text(encoding='utf8'));assert r['pairs_sha256']==sha(pairs) and r['bridge_sha256']==sha(bridge)
    index_path=a.base/'inputs/theta/preprocessing/lape_index.json';index={k:i for i,k in enumerate(json.loads(index_path.read_text(encoding='utf8')))}
    with safe_open(str(a.base/'inputs/theta/preprocessing/lape.safetensors'),framework='np',device='cpu') as f:
        target=f.get_slice('embeddings');error=max(float(np.max(np.abs(target[index[key]:index[key]+1][0,:512]-d['target'][i]))) for i,key in enumerate(d['keys']))
    assert error==0.
    norm=lambda x:torch.nn.functional.normalize(x,dim=1)
    x=norm(torch.tensor(d['small'],dtype=torch.float64));y=norm(torch.tensor(d['target'],dtype=torch.float64));m=norm(torch.tensor(b['mean'][None],dtype=torch.float64))[0]
    pred={'raw':x,'mean':m.expand(len(x),-1),'ridge':norm(x@torch.tensor(b['coef'])+torch.tensor(b['bias'])),
          'shuffled':norm(x@torch.tensor(b['coef_shuffled'])+torch.tensor(b['bias_shuffled']))}
    errors=[]
    for name,prediction in pred.items():
        for row in r['results'][name]['families']:
            ids=np.flatnonzero(d['family']==row['family']);pp=prediction[ids];yy=y[ids];matrix=pp@yy.T
            ties=torch.abs(matrix-matrix.max(dim=1,keepdim=True).values)<=1e-12
            top=float((ties.diag().double()/ties.sum(dim=1)).mean());cos=float((pp*yy).sum(1).mean())
            errors.extend((abs(top-row['top1_fractional']),abs(cos-row['cosine'])))
            if name!='mean':
                centered=float(torch.nn.functional.cosine_similarity(pp-m,yy-m,dim=1).mean());errors.append(abs(centered-row['residual_cosine']))
            else:assert row['residual_cosine'] is None
    maximum=max(errors);assert maximum<1e-10
    out={'passed':True,'target_store_max_abs_error':error,'maximum_family_metric_error':maximum,
         'report_sha256':sha(report),'pairs_sha256':sha(pairs),'method':'exact store row check and torch FP64 metric replay',
         'scope':'two extra development classes; no confirmation or behavioral result'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
