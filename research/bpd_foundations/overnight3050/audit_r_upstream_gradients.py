"""Replay saved R inputs and chain-rule products against source gradients."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--capture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rec=json.loads((a.capture/'report.json').read_text(encoding='utf8'));source=a.base/('z-scale-smoke' if rec['smoke'] else 'z-scale-dev');src=json.loads((source/'export.json').read_text(encoding='utf8'))
    if not rec['passed'] or sha(a.capture/'upstream.npz')!=rec['upstream_sha256'] or sha(source/'gradients.npz')!=rec['source_gradients_sha256'] or sha(source/'export.json')!=rec['source_export_sha256']:raise ValueError('source mismatch')
    with np.load(a.capture/'upstream.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(source/'gradients.npz',allow_pickle=False) as z:g=z['gradients'].copy();roots=z['roots'].copy();coh=z['cohort'].copy()
    expected=2 if rec['smoke'] else 12
    if d['inputs'].shape!=(expected*16,2,8,5) or d['upstream'].shape!=(expected*16,2,8,4) or d['multipliers'].tolist()!=[1,8]:raise ValueError('capture schema mismatch')
    maximum=0.;input_error=0.;results=[]
    for item in rec['roots']:
        root=item['seed'];ix=np.flatnonzero(d['roots']==root);gi=np.flatnonzero((roots==root)&(coh=='fresh_one_block'))
        source_item=next(x for x in src['roots'] if x['cohort']=='fresh_one_block' and x['seed']==root)
        if len(ix)!=len(gi) or len(ix)!=16 or source_item['teacher_sha256']!=item['teacher_sha256']:raise ValueError('root lineage mismatch')
        err=0.
        for n,k in enumerate(ix):
            for arm in (0,1):
                product=d['upstream'][k,arm].astype(np.float64).T@d['inputs'][k,arm].astype(np.float64)
                err=max(err,float(np.max(np.abs(product-g[gi[n],arm,512:532].reshape(4,5)))))
            input_error=max(input_error,float(np.max(np.abs(d['inputs'][k,1,:,:4]-8*d['inputs'][k,0,:,:4]))),float(np.max(np.abs(d['inputs'][k,1,:,4]-d['inputs'][k,0,:,4]))))
        maximum=max(maximum,err);results.append({'root':int(root),'max_R_product_error':err})
    passed=maximum<=1e-5 and input_error<=1e-6
    out={'passed':passed,'n_roots':len(results),'max_R_product_error':maximum,'max_scaled_input_error':input_error,'roots':results,
         'capture_report_sha256':sha(a.capture/'report.json'),'upstream_sha256':sha(a.capture/'upstream.npz'),
         'method':'independent FP64 matrix products and saved-input comparison; no teacher rerun'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps({'passed':passed,'max_R_product_error':maximum,'max_scaled_input_error':input_error}))
    if not passed:raise ValueError('chain-rule audit failed; witness retained')
if __name__=='__main__':main()
