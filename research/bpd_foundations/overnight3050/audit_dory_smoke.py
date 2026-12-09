"""Reconstruct delivery from saved native smoke states and Dory outputs."""
import json,sys
from pathlib import Path
import torch
from research.bpd_foundations.rlt_gpu01.gym import teacher,digest

out=Path(sys.argv[1]);report=json.loads((out/'report.json').read_text())
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
m,_,_,(h,l,s),_,_,_=teacher(1261891,8)
assert digest(m)==report['teacher_sha256']
i,j=report['state_indices']; assert int(s[i])!=int(s[j])
projection=torch.linalg.qr(torch.randn((2560,128),generator=torch.Generator().manual_seed(71401))).Q.T.contiguous()
baseline=json.loads((out/'baseline.json').read_text())
site=torch.tensor(baseline['states']['l_out-55']);before=torch.tensor(baseline['states']['l_out-95'])
checks={}
for name,k in [('true',i),('wrong',j)]:
    state=torch.cat((h[k].flatten(),l[k].flatten()))
    vector=state@projection;requested=site+vector/vector.norm()*site.norm()*.05
    response=json.loads((out/(name+'.json')).read_text())
    actual=torch.tensor(response['states']['l_out-55']);after=torch.tensor(response['states']['l_out-95'])
    assert torch.equal(requested,actual)
    change=float((after-before).abs().max())
    assert abs(change-report['results'][name]['downstream_max_abs_change'])<1e-9
    assert change>1e-7
    checks[name]={'exact_reconstructed_write':True,'downstream_max_abs_change':change}
result={'status':'PASS','scope':'reconstruction from saved Dory responses; Dory was not rerun','checks':checks}
(out/'independent-audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(result))
