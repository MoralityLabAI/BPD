"""Replay per-root upstream-gradient comparisons using torch FP64."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    report=json.loads(a.report.read_text(encoding='utf8'))
    if sha(a.capture/'upstream.npz')!=report['capture_sha256'] or sha(a.capture/'audit.json')!=report['audit_sha256']:raise ValueError('source mismatch')
    with np.load(a.capture/'upstream.npz',allow_pickle=False) as z:u=torch.tensor(z['upstream'],dtype=torch.float64);roots=z['roots'].copy()
    errors=[]
    for row in report['roots']:
        ix=np.flatnonzero(roots==row['root']);assert len(ix)==row['n_chunks']==16
        x=u[ix,0].reshape(16,-1);y=u[ix,1].reshape(16,-1);xn=torch.linalg.vector_norm(x,dim=1);yn=torch.linalg.vector_norm(y,dim=1)
        vals={'cosine':float(torch.nn.functional.cosine_similarity(x,y,dim=1).mean()),
              'multiplier8_to_1_norm_ratio':float((yn/xn).mean()),
              'relative_l2_change_to_multiplier8':float((torch.linalg.vector_norm(y-x,dim=1)/yn).mean())}
        errors.extend(abs(value-row[key]) for key,value in vals.items())
    maximum=float(max(errors));assert maximum<1e-8
    out={'passed':True,'maximum_root_metric_error':maximum,'report_sha256':sha(a.report),
         'method':'torch FP64 upstream-vector replay','scope':'fresh exposed roots; numerical replay only'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
