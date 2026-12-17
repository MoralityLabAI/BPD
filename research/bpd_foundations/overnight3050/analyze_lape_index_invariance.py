"""Describe index invariance on six already-exposed development classes."""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(x):
    x=np.asarray(x,dtype=np.float64);n=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(x).all() or np.any(n<=1e-12):raise ValueError('invalid vectors')
    return x/n
def role(canonical):
    name,shape=canonical.removeprefix('name: ').rsplit(', shape: ',1)
    return re.sub(r'(?<=\.)\d+(?=\.)','#',name)+'|'+shape,shape
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    old=a.base/'family-pairs-cpu/pairs.npz';new=a.base/'additional-family-pairs/pairs.npz';bridge=a.base/'family-bridge/bridge.npz'
    old_report=json.loads((bridge.parent/'report.json').read_text(encoding='utf8'));new_rec=json.loads((new.parent/'receipt.json').read_text(encoding='utf8'))
    if sha(old)!=old_report['input_sha256'] or sha(new)!=new_rec['pairs_sha256'] or sha(bridge)!=old_report['bridge_sha256'] or sha(bridge)!=new_rec['bridge_sha256']:raise ValueError('lineage mismatch')
    with np.load(old,allow_pickle=False) as z:olddata={k:z[k].copy() for k in z.files}
    with np.load(new,allow_pickle=False) as z:newdata={k:z[k].copy() for k in z.files}
    with np.load(bridge,allow_pickle=False) as z:b={k:z[k].copy() for k in z.files}
    keep=olddata['split']=='dev';small=np.concatenate((olddata['small'][keep],newdata['small']));target=np.concatenate((olddata['target'][keep],newdata['target']))
    keys=np.concatenate((olddata['keys'][keep],newdata['keys']));families=np.concatenate((olddata['family'][keep],newdata['family']))
    if len(keys)!=192 or len(set(keys))!=192 or len(set(families))!=6:raise ValueError('unexpected development roster')
    x=unit(small);y=unit(target);mean=unit(b['mean'][None])[0]
    predictions={'raw':x,'ridge':unit(x@b['coef']+b['bias']),'shuffled':unit(x@b['coef_shuffled']+b['bias_shuffled']),
                 'mean':np.repeat(mean[None],len(x),axis=0)}
    spaces={'small':x,'target':y,'ridge':predictions['ridge'],'shuffled':predictions['shuffled']}
    rows=[]
    for family in sorted(set(families.tolist())):
        ix=np.flatnonzero(families==family);roles=[role(str(keys[i])) for i in ix]
        same=[(i,j) for i in range(len(ix)) for j in range(i+1,len(ix)) if roles[i][0]==roles[j][0]]
        different=[(i,j) for i in range(len(ix)) for j in range(i+1,len(ix)) if roles[i][1]==roles[j][1] and roles[i][0]!=roles[j][0]]
        pair_metrics={}
        for name,space in spaces.items():
            vectors=space[ix];cos=vectors@vectors.T
            pair_metrics[name]={'same_role_mean':float(np.mean([cos[i,j] for i,j in same])) if same else None,
                                'different_role_same_shape_mean':float(np.mean([cos[i,j] for i,j in different])) if different else None}
        retrieval={}
        for name,pred in predictions.items():
            sim=pred[ix]@y[ix].T;exact=[];group=[]
            for i in range(len(ix)):
                ties=np.flatnonzero(np.abs(sim[i]-sim[i].max())<=1e-12)
                exact.append(float(i in ties)/len(ties));group.append(sum(roles[j][0]==roles[i][0] for j in ties)/len(ties))
            retrieval[name]={'exact_top1':float(np.mean(exact)),'same_role_top1':float(np.mean(group))}
        rows.append({'family':family,'n':len(ix),'same_role_pair_count':len(same),'different_role_same_shape_pair_count':len(different),
                     'pair_cosines':pair_metrics,'retrieval':retrieval})
    averages={name:{metric:float(np.mean([r['retrieval'][name][metric] for r in rows])) for metric in ('exact_top1','same_role_top1')} for name in predictions}
    out={'scope':'post-result descriptive metadata-index sensitivity; not a gate or behavioral evidence',
         'old_pairs_sha256':sha(old),'additional_pairs_sha256':sha(new),'bridge_sha256':sha(bridge),
         'source_sha256':sha(Path(__file__)),'families':rows,'retrieval_equal_family_means':averages}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n',encoding='utf8');print(json.dumps({'families':rows,'retrieval_equal_family_means':averages}),flush=True)
if __name__=='__main__':main()
