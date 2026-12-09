"""Replay exploratory LAPE metrics in torch FP64."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def main():
    p=argparse.ArgumentParser();p.add_argument('--pairs',type=Path,required=True);p.add_argument('--bridge',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2)
    with np.load(a.pairs,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(a.bridge,allow_pickle=False) as z:b={k:z[k].copy() for k in z.files}
    report=json.loads(a.report.read_text(encoding='utf8'));dev=d['split']=='dev';families=d['family'][dev]
    norm=lambda x:torch.nn.functional.normalize(x,dim=1)
    x=norm(torch.tensor(d['small'][dev],dtype=torch.float64));y=norm(torch.tensor(d['target'][dev],dtype=torch.float64));m=norm(torch.tensor(b['mean'][None],dtype=torch.float64))[0]
    predictions={'raw':x,'mean':m.expand(len(x),-1),'ridge':norm(x@torch.tensor(b['coef'])+torch.tensor(b['bias'])),
                 'shuffled':norm(x@torch.tensor(b['coef_shuffled'])+torch.tensor(b['bias_shuffled']))}
    errors=[]
    for name,pred in predictions.items():
        for saved in report['results'][name]['families']:
            ids=np.flatnonzero(families==saved['family']);pp=pred[ids];yy=y[ids];matrix=pp@yy.T
            ties=(torch.abs(matrix-matrix.max(dim=1,keepdim=True).values)<=1e-12)
            top=float((ties.diag().double()/ties.sum(dim=1)).mean())
            loss=float(((pp-yy)**2).mean());errors.extend([abs(top-saved['top1_fractional']),abs(loss-saved['mse_per_coordinate'])])
            if name!='mean':
                res_p=pp-m;res_y=yy-m;cos=float(torch.nn.functional.cosine_similarity(res_p,res_y,dim=1).mean());errors.append(abs(cos-saved['residual_cosine']))
            else:assert saved['residual_cosine'] is None
    maximum=max(errors);assert maximum<1e-10
    out={'passed':True,'arithmetic':'independent torch FP64 replay','maximum_metric_error':maximum,
         'report_sha256':hashlib.sha256(a.report.read_bytes()).hexdigest(),'scope':'descriptive metric replay; no causal claim'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
