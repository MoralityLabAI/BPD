"""Replay branch choices and upstream association from saved raw logits."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--capture',type=Path,required=True);p.add_argument('--scores',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    r=json.loads((a.scores/'report.json').read_text(encoding='utf8'));up=a.base/'r-upstream-dev'
    if sha(a.capture/'branch_logits.npz')!=r['logits_sha256'] or sha(up/'upstream.npz')!=r['upstream_sha256'] or sha(a.scores/'witness.npz')!=r['witness_sha256']:raise ValueError('input mismatch')
    with np.load(a.capture/'branch_logits.npz',allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(up/'upstream.npz',allow_pickle=False) as z:u=torch.tensor(z['upstream'],dtype=torch.float64);ur=z['roots'].copy()
    with np.load(a.scores/'witness.npz',allow_pickle=False) as z:w={k:z[k].copy() for k in z.files}
    if not np.array_equal(d['roots'],ur) or not np.array_equal(d['roots'],w['roots']):raise ValueError('root mismatch')
    logits=d['logits'].astype(np.float64);labels=np.broadcast_to(d['labels'][:,None],logits.shape[:-1]);shift=logits-logits.max(axis=-1,keepdims=True)
    logsum=np.log(np.exp(shift).sum(axis=-1));chosen=np.take_along_axis(shift,labels[...,None],axis=-1)[...,0]
    ce=(logsum-chosen)[:,:,:,r['REV2']];branches=np.argmax(ce,axis=3);ordered=np.sort(ce,axis=3);margin=ordered[:,:,:,-1]-ordered[:,:,:,-2]
    if not np.array_equal(branches,w['branches']):raise ValueError('FP64 branch mismatch; preserve witness')
    switch=branches[:,0]!=branches[:,1];x=u[:,0];y=u[:,1];xn=torch.linalg.vector_norm(x,dim=2);yn=torch.linalg.vector_norm(y,dim=2)
    cosine=torch.nn.functional.cosine_similarity(x,y,dim=2).numpy();ratio=(yn/xn).numpy()
    errors=[float(np.max(np.abs(ce-w['ce']))),float(np.max(np.abs(margin-w['margin']))),float(np.max(np.abs(cosine-w['upstream_cosine']))),float(np.max(np.abs(ratio-w['upstream_norm_ratio'])))]
    for row in r['roots']:
        ix=d['roots']==row['root'];mask=switch[ix].reshape(-1);c=cosine[ix].reshape(-1);q=ratio[ix].reshape(-1)
        errors.extend([abs(float(mask.mean())-row['switch_fraction']),abs(float(margin[ix,0].mean())-row['mean_margin_1']),abs(float(margin[ix,1].mean())-row['mean_margin_8'])])
        for name,sel in [('switched',mask),('unchanged',~mask)]:
            entry=row['categories'][name];assert int(sel.sum())==entry['count']
            if sel.any():errors.extend([abs(float(c[sel].mean())-entry['upstream_cosine']),abs(float(q[sel].mean())-entry['upstream_norm_ratio'])])
            else:assert entry['upstream_cosine'] is None and entry['upstream_norm_ratio'] is None
    maximum=float(max(errors));passed=maximum<1e-5
    out={'passed':passed,'maximum_logit_or_metric_error':maximum,'scores_sha256':sha(a.scores/'report.json'),
         'method':'NumPy FP64 log-sum-exp branch replay and torch FP64 upstream comparisons',
         'scope':'saved exposed fresh-root logits and upstream vectors; no teacher rerun or causal claim'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
    if not passed:raise ValueError('branch audit failed; witness retained')
if __name__=='__main__':main()
