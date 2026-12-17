"""Audit retained pre-intervention features without rerunning Dory."""
import gzip,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from research.bpd_foundations.rlt_gpu01.gym import teacher,digest
from research.bpd_foundations.overnight3050.dory_design import opposite

root=Path(sys.argv[1]);seed=int(sys.argv[2]);meta=json.loads((root/('root-%d.json'%seed)).read_text())
with np.load(root/('root-%d.npz'%seed),allow_pickle=False) as z: data={k:z[k].copy() for k in z.files}
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
m,tokens,tr,dev,_,_,_=teacher(seed,128)
assert digest(m)==meta['teacher_sha256']
h,l,s=tr if meta['group']=='fit' else dev
indices=meta['indices'];assert np.array_equal(h[indices].numpy(),data['H'])
assert np.array_equal(l[indices].numpy(),data['L']) and np.array_equal(s[indices].numpy(),data['state'])
with np.load(root/'projections.npz',allow_pickle=False) as z:
    pin=torch.tensor(z['input']);pout=torch.tensor(z['output'])
base=json.loads((root/'baseline.json').read_text());site=torch.tensor(base['states']['l_out-55'])
count=0;per_type={'true':0,'wrong':0};max_feature_error=0.
with gzip.open(root/('root-%d-raw.jsonl.gz'%seed),'rt',encoding='utf8') as f:
    for line in f:
        row=json.loads(line);request=row['request'];response=row['response']
        group,number,idx,name=request['id'].split('-')
        assert group==meta['group'] and int(number)==seed and response['id']==request['id']
        idx=int(idx);original=indices[idx]
        k=original if name=='true' else opposite(original,group)
        v=torch.cat((h[k].flatten(),l[k].flatten()))@pin
        patch=site+v/v.norm()*site.norm()*.05
        actual=torch.tensor(response['states']['l_out-55'])
        assert torch.equal(actual,patch) and torch.equal(torch.tensor(request['writes']['l_out-55']),patch)
        feature=(pout@torch.tensor(response['states']['l_out-95'])).numpy()
        stored=data[name][idx]
        error=float(np.max(np.abs(feature-stored)))
        assert error<=1e-6
        max_feature_error=max(max_feature_error,error);count+=1;per_type[name]+=1
assert per_type['wrong']==int(data['completed']) and per_type['true'] in (per_type['wrong'],per_type['wrong']+1)
result={'status':'PASS','scope':'saved native states and Dory responses; no Dory rerun or behavioral scoring',
        'seed':seed,'completed_pairs':int(data['completed']),'saved_responses':count,'per_type':per_type,
        'maximum_feature_abs_error':max_feature_error,'raw_sha256':hashlib.sha256((root/('root-%d-raw.jsonl.gz'%seed)).read_bytes()).hexdigest()}
(root/('root-%d-audit.json'%seed)).write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(result))
