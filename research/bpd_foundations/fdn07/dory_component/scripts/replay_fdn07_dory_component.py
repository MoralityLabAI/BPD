"""Run the frozen-role-feature and matched controls around unmodified FDN-07."""
from pathlib import Path
import hashlib,json,math,random,sys,time
import numpy as np
import torch

root=Path(__file__).resolve().parent.parent
checkout=root/'work/fdn07-checkout'; sys.path.insert(0,str(checkout))
import research.bpd_foundations.fdn07.consistency as gym

out=Path('D:/Codex/fdn07-dory-component-20261208')
spec=json.loads((out/'registration.json').read_text())
capture=json.loads((out/'capture-result.json').read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert capture['status']=='passed' and sha(out/'native.jsonl')==capture['native_sha256']
log=(out/'native.log').read_text(errors='replace').lower()
assert 'offloaded' in log and ('cuda0' in log or 'cuda:' in log), 'GPU offload not verified in native log'
rows=[json.loads(s) for s in (out/'native.jsonl').read_text().splitlines()]
expected=['initial_zero','initial_one','identity','flip','reset_zero','reset_one','repeat-initial_zero']
assert [r['id'] for r in rows]==expected
torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
features=torch.tensor(np.array([r['states']['l_out-95'] for r in rows[:6]],dtype=np.float32))
gen=torch.Generator().manual_seed(spec['projection_seed'])
projector,_=torch.linalg.qr(torch.randn((2560,32),generator=gen))
def normalized(x):
    x=x-x.mean(0,keepdim=True); rms=x.square().mean().sqrt(); assert float(rms)>1e-8
    return (x/rms).float()
dory=normalized(features@projector)
random_features=normalized(torch.randn((6,32),generator=torch.Generator().manual_seed(spec['control_seed'])))
assert torch.isfinite(dory).all() and torch.isfinite(random_features).all()
features_file=out/'features.npz'
if not features_file.exists():
    np.savez(features_file,dory=dory.numpy(),random=random_features.numpy(),projection=projector.numpy())
else:
    with np.load(features_file,allow_pickle=False) as z:
        assert np.array_equal(z['dory'],dory.numpy()) and np.array_equal(z['random'],random_features.numpy()) and np.array_equal(z['projection'],projector.numpy())

Base=gym.PureSudokuTRM
role_features=None
role_seed=None
class WithRoleFeatures(Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        ids=random.Random(role_seed).sample(range(1,11),6)
        matrix=torch.zeros(11,32); matrix[ids]=role_features
        self.register_buffer('fdn07_role_features',matrix)
    def encode_inputs(self,inputs):
        encoded=super().encode_inputs(inputs)
        x=self.fdn07_role_features[inputs]
        zeros=x.new_zeros((x.shape[0],self.puzzle_emb_len,x.shape[-1]))
        return encoded+spec['feature_scale']*math.sqrt(32.)*torch.cat((zeros,x),dim=1)

# The added table is a fixed buffer and must not change trainable initialization.
role_seed=1261399; role_features=dory
kwargs=dict(hidden_size=32,num_heads=4,l_layers=1,h_cycles=1,l_cycles=1,puzzle_emb_len=1,seq_len=1)
torch.manual_seed(role_seed); base_model=Base(**kwargs)
torch.manual_seed(role_seed); feature_model=WithRoleFeatures(**kwargs)
assert all(torch.equal(v,dict(feature_model.named_parameters())[k]) for k,v in base_model.named_parameters())
del base_model,feature_model

stage=sys.argv[1]; assert stage in ('smoke','main','replay')
seeds=[spec['smoke_seed']] if stage=='smoke' else spec['development_seeds']
budgets=(8,2,2) if stage=='smoke' else (128,32,32)
target=out/f'hybrid-{stage}.json'; failure=out/f'hybrid-{stage}-failure.json'
assert not target.exists() and not failure.exists()
records=[]; started=time.monotonic()
try:
    for seed in seeds:
        for mode in ('baseline','random','dory'):
            role_seed=seed; role_features={'random':random_features,'dory':dory}.get(mode)
            gym.PureSudokuTRM=Base if mode=='baseline' else WithRoleFeatures
            result,raw=gym.run(seed,*budgets)
            raw['role_features']=(torch.zeros((6,32)) if role_features is None else role_features).numpy()
            path=out/f'hybrid-{stage}-{seed}-{mode}.npz'; assert not path.exists()
            np.savez(path,**raw)
            records.append({'mode':mode,'root':result,'raw_file':path.name,'raw_sha256':sha(path)})
            print(json.dumps({'stage':stage,'seed':seed,'mode':mode,'completed':len(records),'of':len(seeds)*3}),flush=True)
except Exception as exc:
    failure.write_text(json.dumps({'error':repr(exc),'completed':records},indent=2)+'\n')
    raise
finally:
    gym.PureSudokuTRM=Base
receipt={'scope':'non-scoring smoke' if stage=='smoke' else 'exploratory hybrid development',
         'source_commit':spec['registered_source_commit'],'runner_sha256':sha(Path(__file__)),
         'native_source_sha256':sha(checkout/'research/bpd_foundations/fdn07/consistency.py'),
         'registration_sha256':sha(out/'registration.json'),'feature_sha256':sha(features_file),
         'torch':str(torch.__version__),'numpy':np.__version__,'budgets':budgets,
         'wall_seconds':time.monotonic()-started,'records':records}
target.write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps({'status':'complete','stage':stage,'records':len(records)}),flush=True)
