"""Replay prompt-name transformations and scores independently in torch FP64."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
from theta.lape import layer_string
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    pairs=a.base/'additional-family-pairs/pairs.npz';variant=a.base/'lape-prompt-variants/variants.npz';bridge=a.base/'family-bridge/bridge.npz'
    report=json.loads(a.report.read_text(encoding='utf8'))
    if report['original_pairs_sha256']!=sha(pairs) or report['variants_sha256']!=sha(variant) or report['bridge_sha256']!=sha(bridge):raise ValueError('lineage mismatch')
    with np.load(pairs,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(variant,allow_pickle=False) as z:v={k:z[k].copy() for k in z.files}
    with np.load(bridge,allow_pickle=False) as z:b={k:z[k].copy() for k in z.files}
    metadata=json.loads((a.base/'additional-family-frozen/layers.json').read_text(encoding='utf8'))
    for i,row in enumerate(metadata):
        parts=row['key'].split('.');numeric='.'.join('0' if p.isdigit() else p for p in parts)
        assert v['wrapper_keys'][i]==layer_string('wrapper.'+row['key'],tuple(row['shape']))
        assert v['numeric_keys'][i]==layer_string(numeric,tuple(row['shape'])) and bool(v['changed'][i])==(numeric!=row['key'])
        if not v['changed'][i]:assert np.array_equal(v['numeric_zero'][i],d['small'][i])
    norm=lambda x:torch.nn.functional.normalize(x,dim=1)
    original=norm(torch.tensor(d['small'],dtype=torch.float64));target=norm(torch.tensor(d['target'],dtype=torch.float64));mean=norm(torch.tensor(b['mean'][None]))[0]
    coef=torch.tensor(b['coef']);bias=torch.tensor(b['bias']);scoef=torch.tensor(b['coef_shuffled']);sbias=torch.tensor(b['bias_shuffled'])
    orig_r=norm(original@coef+bias);orig_s=norm(original@scoef+sbias)
    dot=lambda x,y:(x*y).sum(1);errors=[]
    for name in ('wrapper','numeric_zero'):
        x=norm(torch.tensor(v[name],dtype=torch.float64));r=norm(x@coef+bias);s=norm(x@scoef+sbias)
        changed=np.ones(len(x),dtype=bool) if name=='wrapper' else v['changed'].astype(bool)
        metrics={'small_original_cosine':dot(x,original),'translated_original_cosine':dot(r,orig_r),
                 'small_target_cosine_change':dot(x,target)-dot(original,target),
                 'translated_target_cosine_change':dot(r,target)-dot(orig_r,target),
                 'shuffled_target_cosine_change':dot(s,target)-dot(orig_s,target),
                 'original_translated_target_cosine':dot(orig_r,target),'variant_translated_target_cosine':dot(r,target),
                 'mean_control_target_cosine':target@mean,'original_shuffled_target_cosine':dot(orig_s,target),
                 'variant_shuffled_target_cosine':dot(s,target)}
        for row in report['results'][name]['families']:
            mask=d['family']==row['family'];idx=np.flatnonzero(mask);changed_ix=np.flatnonzero(mask&changed)
            assert len(idx)==row['n'] and len(changed_ix)==row['n_changed']
            for key,values in metrics.items():
                errors.append(abs(float(values[idx].mean())-row['all'][key]))
                if len(changed_ix):errors.append(abs(float(values[changed_ix].mean())-row['changed_only'][key]))
                else:assert row['changed_only'] is None
    maximum=max(errors);assert maximum<1e-10
    out={'passed':True,'maximum_family_metric_error':maximum,'report_sha256':sha(a.report),'variants_sha256':sha(variant),
         'method':'independent exact name transformation and torch FP64 score replay',
         'scope':'two exposed classes and original 8B targets; no teacher-invariance claim'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
