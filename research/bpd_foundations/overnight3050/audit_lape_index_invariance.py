"""Independent torch replay of index-invariance pair and retrieval metrics."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import torch
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def classify(key):
    name,shape=key[len('name: '):].rsplit(', shape: ',1)
    return '.'.join('#' if part.isdigit() else part for part in name.split('.'))+'|'+shape,shape
def main():
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--report',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2)
    old=a.base/'family-pairs-cpu/pairs.npz';new=a.base/'additional-family-pairs/pairs.npz';bridge=a.base/'family-bridge/bridge.npz'
    r=json.loads(a.report.read_text(encoding='utf8'))
    if r['old_pairs_sha256']!=sha(old) or r['additional_pairs_sha256']!=sha(new) or r['bridge_sha256']!=sha(bridge):raise ValueError('input mismatch')
    with np.load(old,allow_pickle=False) as z:o={k:z[k].copy() for k in z.files}
    with np.load(new,allow_pickle=False) as z:n={k:z[k].copy() for k in z.files}
    with np.load(bridge,allow_pickle=False) as z:b={k:z[k].copy() for k in z.files}
    keep=o['split']=='dev';x=torch.tensor(np.concatenate((o['small'][keep],n['small'])),dtype=torch.float64)
    y=torch.tensor(np.concatenate((o['target'][keep],n['target'])),dtype=torch.float64)
    families=np.concatenate((o['family'][keep],n['family']));keys=np.concatenate((o['keys'][keep],n['keys']))
    norm=lambda t:torch.nn.functional.normalize(t,dim=1);x=norm(x);y=norm(y);m=norm(torch.tensor(b['mean'][None]))[0]
    predictions={'raw':x,'ridge':norm(x@torch.tensor(b['coef'])+torch.tensor(b['bias'])),
                 'shuffled':norm(x@torch.tensor(b['coef_shuffled'])+torch.tensor(b['bias_shuffled'])),'mean':m.expand(len(x),-1)}
    spaces={'small':x,'target':y,'ridge':predictions['ridge'],'shuffled':predictions['shuffled']};errors=[]
    for row in r['families']:
        ix=np.flatnonzero(families==row['family']);roles=[classify(str(keys[i])) for i in ix]
        same=[];different=[]
        for i in range(len(ix)):
            for j in range(i+1,len(ix)):
                if roles[i][0]==roles[j][0]:same.append((i,j))
                elif roles[i][1]==roles[j][1]:different.append((i,j))
        assert len(same)==row['same_role_pair_count'] and len(different)==row['different_role_same_shape_pair_count']
        for name,space in spaces.items():
            matrix=space[ix]@space[ix].T
            for label,pairs in [('same_role_mean',same),('different_role_same_shape_mean',different)]:
                val=float(torch.stack([matrix[i,j] for i,j in pairs]).mean()) if pairs else None;saved=row['pair_cosines'][name][label]
                if val is None:assert saved is None
                else:errors.append(abs(val-saved))
        for name,pred in predictions.items():
            matrix=pred[ix]@y[ix].T;exact=[];group=[]
            for i in range(len(ix)):
                tied=torch.nonzero(torch.abs(matrix[i]-matrix[i].max())<=1e-12).flatten().tolist()
                exact.append(float(i in tied)/len(tied));group.append(sum(roles[j][0]==roles[i][0] for j in tied)/len(tied))
            errors.extend([abs(float(np.mean(exact))-row['retrieval'][name]['exact_top1']),abs(float(np.mean(group))-row['retrieval'][name]['same_role_top1'])])
    maximum=max(errors);assert maximum<1e-10
    out={'passed':True,'maximum_family_metric_error':maximum,'report_sha256':sha(a.report),'method':'independent key parsing and torch FP64 replay',
         'scope':'same exposed architecture data; no behavioral or gate claim'}
    a.out.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
