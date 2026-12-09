"""Score fixed prompt perturbations against original development targets."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(x):
    x=np.asarray(x,dtype=np.float64);n=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(x).all() or np.any(n<=1e-12):raise ValueError('invalid vectors')
    return x/n
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    pairs=a.base/'additional-family-pairs/pairs.npz';variants=a.base/'lape-prompt-variants/variants.npz';bridge=a.base/'family-bridge/bridge.npz'
    receipt=json.loads((variants.parent/'receipt.json').read_text(encoding='utf8'));br=json.loads((bridge.parent/'report.json').read_text(encoding='utf8'))
    if sha(pairs)!=receipt['original_pairs_sha256'] or sha(variants)!=receipt['variants_sha256'] or sha(bridge)!=br['bridge_sha256']:raise ValueError('lineage mismatch')
    with np.load(pairs,allow_pickle=False) as z:d={k:z[k].copy() for k in z.files}
    with np.load(variants,allow_pickle=False) as z:v={k:z[k].copy() for k in z.files}
    with np.load(bridge,allow_pickle=False) as z:b={k:z[k].copy() for k in z.files}
    if not np.array_equal(d['keys'],v['keys']) or not np.array_equal(d['family'],v['family']):raise ValueError('roster mismatch')
    original=unit(d['small']);target=unit(d['target']);mean=unit(b['mean'][None])[0]
    orig_ridge=unit(original@b['coef']+b['bias']);orig_shuffle=unit(original@b['coef_shuffled']+b['bias_shuffled'])
    original_raw=np.sum(original*target,axis=1);original_ridge=np.sum(orig_ridge*target,axis=1);original_shuffle=np.sum(orig_shuffle*target,axis=1)
    mean_target=target@mean;results={};rows=[]
    for name in ('wrapper','numeric_zero'):
        x=unit(v[name]);ridge=unit(x@b['coef']+b['bias']);shuffle=unit(x@b['coef_shuffled']+b['bias_shuffled'])
        changed=np.ones(len(x),dtype=bool) if name=='wrapper' else v['changed'].astype(bool)
        metrics={'small_original_cosine':np.sum(x*original,axis=1),'translated_original_cosine':np.sum(ridge*orig_ridge,axis=1),
                 'small_target_cosine_change':np.sum(x*target,axis=1)-original_raw,
                 'translated_target_cosine_change':np.sum(ridge*target,axis=1)-original_ridge,
                 'shuffled_target_cosine_change':np.sum(shuffle*target,axis=1)-original_shuffle,
                 'original_translated_target_cosine':original_ridge,'variant_translated_target_cosine':np.sum(ridge*target,axis=1),
                 'mean_control_target_cosine':mean_target,'original_shuffled_target_cosine':original_shuffle,
                 'variant_shuffled_target_cosine':np.sum(shuffle*target,axis=1)}
        families=[]
        for family in sorted(set(d['family'].tolist())):
            mask=d['family']==family;subset=mask&changed
            families.append({'family':family,'n':int(mask.sum()),'n_changed':int(subset.sum()),
                'all':{k:float(vals[mask].mean()) for k,vals in metrics.items()},
                'changed_only':{k:float(vals[subset].mean()) for k,vals in metrics.items()} if subset.any() else None})
        results[name]={'families':families,'equal_family_all':{k:float(np.mean([r['all'][k] for r in families])) for k in metrics},
                       'equal_family_changed_only':{k:float(np.mean([r['changed_only'][k] for r in families if r['changed_only'] is not None])) for k in metrics} if any(r['changed_only'] is not None for r in families) else None}
        for i,key in enumerate(d['keys']):rows.append({'key':str(key),'family':str(d['family'][i]),'variant':name,'changed':bool(changed[i]),**{k:float(vals[i]) for k,vals in metrics.items()}})
    out={'scope':'post-result small-Qwen perturbation against original 8B targets; no teacher invariance or behavioral claim',
         'original_pairs_sha256':sha(pairs),'variants_sha256':sha(variants),'collector_receipt_sha256':sha(variants.parent/'receipt.json'),
         'bridge_sha256':sha(bridge),'source_sha256':sha(Path(__file__)),'results':results,'rows':rows}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8');print(json.dumps(results),flush=True)
if __name__=='__main__':main()
