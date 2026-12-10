"""Fit one fresh frozen native FDN-07 model and retain its ordinary direction."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import torch

root=Path(__file__).resolve().parent.parent
checkout=root/'work/fdn07-checkout';sys.path.insert(0,str(checkout))
import research.bpd_foundations.fdn07.consistency as gym

out=Path('D:/Codex/fdn07-live-dory-20261208');spec=json.loads((out/'registration.json').read_text())
assert not (out/'native-model.pt').exists() and not (out/'native-training.json').exists()
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
Base=gym.PureSudokuTRM; last=[]
class Tracked(Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);last.append(self)
gym.PureSudokuTRM=Tracked
try:result,raw=gym.run(spec['seed'],*spec['native_optim_steps'])
except Exception as e:
    (out/'native-training-failure.json').write_text(json.dumps({'error':repr(e)})+'\n');raise
finally:gym.PureSudokuTRM=Base
assert len(last)==1
model=last[0];digest=hashlib.sha256()
for name,value in sorted(model.state_dict().items()):digest.update(name.encode());digest.update(value.contiguous().numpy().tobytes())
assert digest.hexdigest()==result['weight_sha256']
checkpoint={'state_dict':model.state_dict(),'tokens':result['tokens'],'maximin6_policy':raw['maximin6_policy'],
            'weight_sha256':result['weight_sha256'],'seed':spec['seed']}
torch.save(checkpoint,out/'native-model.pt')
np.savez(out/'native-training-raw.npz',**raw)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt={'scope':'training and development diagnostics for one exploratory model; selection not based on outcomes',
         'result':result,'model_sha256':sha(out/'native-model.pt'),'raw_sha256':sha(out/'native-training-raw.npz'),
         'runner_sha256':sha(Path(__file__)),'source_sha256':sha(checkout/'research/bpd_foundations/fdn07/consistency.py')}
(out/'native-training.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({'status':'complete','seed':spec['seed'],'weight_sha256':result['weight_sha256']}))
