"""Summarize fixed-cohort per-example R preactivation gradient changes."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rec=json.loads((a.capture/'report.json').read_text(encoding='utf8'));audit=json.loads((a.capture/'audit.json').read_text(encoding='utf8'))
    if rec['smoke'] or not rec['passed'] or not audit['passed'] or audit['n_roots']!=12 or sha(a.capture/'report.json')!=audit['capture_report_sha256'] or sha(a.capture/'upstream.npz')!=rec['upstream_sha256']:raise ValueError('audit mismatch')
    with np.load(a.capture/'upstream.npz',allow_pickle=False) as z:u=z['upstream'].astype(np.float64);roots=z['roots'].copy()
    if u.shape!=(192,2,8,4) or len(set(roots))!=12:raise ValueError('roster mismatch')
    rows=[]
    for root in np.unique(roots):
        ix=roots==root;x=u[ix,0].reshape(16,-1);y=u[ix,1].reshape(16,-1)
        xn=np.linalg.norm(x,axis=1);yn=np.linalg.norm(y,axis=1)
        if np.any(xn<=1e-12) or np.any(yn<=1e-12):raise ValueError('zero upstream gradient')
        cos=np.sum(x*y,axis=1)/(xn*yn);ratio=yn/xn;error=np.linalg.norm(y-x,axis=1)/yn
        rows.append({'root':int(root),'n_chunks':16,'cosine':float(cos.mean()),'multiplier8_to_1_norm_ratio':float(ratio.mean()),
                     'relative_l2_change_to_multiplier8':float(error.mean())})
    out={'scope':'post-result per-example upstream-gradient comparison; not behavioral or causal evidence',
         'capture_sha256':sha(a.capture/'upstream.npz'),'capture_report_sha256':sha(a.capture/'report.json'),'audit_sha256':sha(a.capture/'audit.json'),
         'roots':rows,'equal_root_mean':{k:float(np.mean([r[k] for r in rows])) for k in ('cosine','multiplier8_to_1_norm_ratio','relative_l2_change_to_multiplier8')},
         'source_sha256':sha(Path(__file__))}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out['equal_root_mean']))
if __name__=='__main__':main()
