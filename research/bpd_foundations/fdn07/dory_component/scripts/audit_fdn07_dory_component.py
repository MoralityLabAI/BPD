"""Independently audit hybrid raw logits and transformation labels."""
from pathlib import Path
import hashlib,itertools,json,sys
import numpy as np

out=Path('D:/Codex/fdn07-dory-component-20261208'); stage=sys.argv[1]
r=json.loads((out/f'hybrid-{stage}.json').read_text()); spec=json.loads((out/'registration.json').read_text())
seeds=[spec['smoke_seed']] if stage=='smoke' else spec['development_seeds']
assert [(x['root']['seed'],x['mode']) for x in r['records']]==[(s,m) for s in seeds for m in ('baseline','random','dory')]
assert r['budgets']==([8,2,2] if stage=='smoke' else [128,32,32])
words=[(i,) for i in range(4)]+list(itertools.product(range(4),repeat=2))
rev=[i for i,w in enumerate(words) if all(k<2 for k in w)]; reset=[i for i in range(20) if i not in rev]
arms={'clean','scalar','mean6','maximin6','meanIX','shuffled6','sham0','sham1','sham2','sham3','full_donor','privileged6'}
with np.load(out/'features.npz',allow_pickle=False) as f:
    role_vectors={'baseline':np.zeros((6,32),dtype=np.float32),'random':f['random'].copy(),'dory':f['dory'].copy()}
for mode in ('random','dory'):
    assert np.isfinite(role_vectors[mode]).all() and np.max(np.abs(role_vectors[mode].mean(0)))<1e-5
    assert abs(np.sqrt(np.mean(role_vectors[mode]**2))-1)<1e-5
count=0; max_cert=0.
for record in r['records']:
    root=record['root']; path=out/record['raw_file']; assert hashlib.sha256(path.read_bytes()).hexdigest()==record['raw_sha256']
    with np.load(path,allow_pickle=False) as z:
        assert np.array_equal(z['role_features'],role_vectors[record['mode']])
        tokens=z['tokens']; state=z['state']; assert tokens.tolist()==root['tokens'] and len(set(tokens.tolist()))==6
        expected=[]
        for start in range(2):
            for word in itertools.product(range(4),repeat=3):
                b=start
                for op in word:b=(b,1-b,0,1)[op]
                expected.append(b)
        assert state.tolist()==expected
        def labels(start):
            result=[]
            for word in words:
                b=start.copy()
                for op in word:
                    if op==1:b=1-b
                    elif op==2:b=np.zeros_like(b)
                    elif op==3:b=np.ones_like(b)
                result.append(tokens[b])
            return np.stack(result,axis=1)
        gold,cf=labels(state),labels(1-state)
        assert np.array_equal(gold,z['gold']) and np.array_equal(cf,z['counterfactual'])
        assert set(root['arms'])==arms
        hit={}
        for name in arms:
            logits=z[name+'_logits']; assert logits.shape==(128,20,11) and np.isfinite(logits).all()
            a=logits.argmax(-1)==cf; hit[name]=a; count+=a.size
            expected={'ix':int(a[:,:2].sum()),'both':int(a[:,:2].all(1).sum()),'rev':int(a[:,rev].sum()),
                'rev_all':int(a[:,rev].all(1).sum()),'reset':int(a[:,reset].sum()),
                'reset_all':int(a[:,reset].all(1).sum()),'full':int(a.all(1).sum()),'per_word':a.sum(0).tolist()}
            assert all(root['arms'][name][k]==v for k,v in expected.items()),(root['seed'],record['mode'],name)
            if name!='full_donor':
                cert=max(root['arms'][name]['certificate'].values()); assert cert<=1e-4; max_cert=max(max_cert,cert)
        for name in arms:
            a=hit[name][:,reset]; b=hit['clean'][:,reset]; item=root['arms'][name]
            assert item['reset_recovered']==int((a&~b).sum()) and item['reset_corrupted']==int((~a&b).sum())
        a=hit['maximin6'][:,rev].all(1);b=hit['mean6'][:,rev].all(1)
        assert root['primary']==(int(a.sum())-int(b.sum()))/128
        assert root['paired_gain']==int((a&~b).sum()) and root['paired_loss']==int((~a&b).sum())
result={'status':'passed','stage':stage,'root_arm_runs':len(r['records']),'scored_endpoints':count,
        'max_recorded_certificate_error':max_cert,'receipt_sha256':hashlib.sha256((out/f'hybrid-{stage}.json').read_bytes()).hexdigest(),
        'scope':'Raw logits and independently generated labels reconciled; native states and training-fit metrics not recomputed.'}
dest=out/f'hybrid-{stage}-audit.json'; assert not dest.exists(); dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
