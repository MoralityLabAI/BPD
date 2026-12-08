"""Descriptive geometry of the stopped, incomplete fit-root capture."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import torch

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    files=['baseline.json','projections.npz','root-1261901.npz','root-1261901-raw.jsonl.gz']
    inventory={str(Path(x['local_path']).resolve()).casefold():x for x in json.loads(a.manifest.read_text())['files']}
    hashes={}
    for name in files:
        path=a.capture/name;entry=inventory.get(str(path.resolve()).casefold())
        if not entry or path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:
            raise ValueError('input inventory mismatch: '+name)
        hashes[name]=sha(path)
    meta=json.loads((a.capture/'root-1261901.json').read_text())
    audit=json.loads((a.capture/'root-1261901-audit.json').read_text())
    if meta['seed']!=1261901 or meta['group']!='fit' or meta['completed']!=13 or meta['n']!=16:
        raise ValueError('unexpected capture roster')
    if audit['status']!='PASS' or audit['completed_pairs']!=13 or audit['raw_sha256']!=hashes[files[3]]:
        raise ValueError('capture audit mismatch')
    with np.load(a.capture/files[2],allow_pickle=False) as z:
        if int(z['completed'])!=13 or z['true'].shape!=(16,32) or z['wrong'].shape!=(16,32):
            raise ValueError('unexpected saved features')
        true=z['true'][:13].astype(np.float64);wrong=z['wrong'][:13].astype(np.float64)
    with np.load(a.capture/'projections.npz',allow_pickle=False) as z:
        projection=torch.tensor(z['output'])
    base=json.loads((a.capture/'baseline.json').read_text())
    baseline=(projection@torch.tensor(base['states']['l_out-95'])).numpy().astype(np.float64)
    if baseline.shape!=(32,) or not all(np.isfinite(v).all() for v in (true,wrong,baseline)):
        raise ValueError('nonfinite vectors or unexpected baseline')
    ta=true-baseline;wa=wrong-baseline;delta=true-wrong
    tn=np.linalg.norm(ta,axis=1);wn=np.linalg.norm(wa,axis=1);dn=np.linalg.norm(delta,axis=1)
    pairs=[]
    for i in range(13):
        cos=float(ta[i]@wa[i]/(tn[i]*wn[i])) if tn[i]>0 and wn[i]>0 else None
        pairs.append(dict(index=i,original_prefix_index=meta['indices'][i],distance=float(dn[i]),
                          true_baseline_distance=float(tn[i]),wrong_baseline_distance=float(wn[i]),cosine=cos))
    response_rms=float(np.sqrt(np.mean(np.concatenate((tn**2,wn**2)))))
    diff_rms=float(np.sqrt(np.mean(dn**2)))
    summaries={}
    for key in ('distance','true_baseline_distance','wrong_baseline_distance','cosine'):
        values=[row[key] for row in pairs if row[key] is not None]
        summaries[key]={'median':float(np.median(values)),'min':float(min(values)),
                        'max':float(max(values))} if values else None
    report={'scope':'exploratory descriptive fit-root geometry; no behavioral or independent-root inference',
            'source_plan_commit':'efe930d','seed':1261901,'n_pairs':13,'calculation_dtype':'float64',
            'baseline_projection_dtype':'float32','input_sha256':hashes,'capture_metadata_sha256':sha(a.capture/'root-1261901.json'),
            'capture_audit_sha256':sha(a.capture/'root-1261901-audit.json'),'manifest_sha256':sha(a.manifest),
            'source_sha256':sha(Path(__file__)),'pairs':pairs,
            'summary':{'pair_statistics':summaries,'mean_difference_norm':float(np.linalg.norm(delta.mean(axis=0))),
                       'difference_total_energy':float(np.sum(delta**2)),'difference_rms':diff_rms,
                       'pooled_centered_response_rms':response_rms,
                       'difference_to_response_rms':diff_rms/response_rms if response_rms>0 else None}}
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'pairs':len(pairs),'summary':report['summary']}))
if __name__=='__main__':main()
