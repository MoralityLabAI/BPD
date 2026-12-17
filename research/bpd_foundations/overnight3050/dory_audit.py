"""Independently recompute outcomes and L-state dose from saved pilot arrays."""
import hashlib,itertools,json,sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1]); rec=json.loads((root/'summary.json').read_text())
arms=rec['arms'];words=[(i,) for i in range(4)]+list(itertools.product(range(4),repeat=2))
rev2=[i for i,w in enumerate(words) if len(w)==2 and max(w)<2]
reset=[i for i,w in enumerate(words) if max(w)>=2]
def label(states,tokens):
    all_values=[]
    for word in words:
        bit=states.copy()
        for op in word:
            if op==1: bit=1-bit
            elif op>=2: bit=np.full_like(bit,op-2)
        all_values.append(tokens[bit])
    return np.stack(all_values,axis=1)
report=[]
for r in rec['roots']:
    path=root/('root-%d.npz'%r['seed'])
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['raw_sha256']
    with np.load(path,allow_pickle=False) as z:
        a={k:z[k].copy() for k in z.files}
    gold=label(a['state'],a['tokens']);cf=label(1-a['state'],a['tokens'])
    assert np.array_equal(gold,a['gold']) and np.array_equal(cf,a['cf'])
    clean=a['clean_logits'].argmax(-1)==gold
    rootresult={'seed':r['seed'],'arms':{}}
    for name in arms:
        pred=a[name+'_logits'].argmax(-1);hit=pred==cf;correct=pred==gold
        metrics={'rev2':int(hit[:,rev2].all(1).sum()),'full2':int(hit[:,4:].all(1).sum()),
                 'reset_corrupted':int((clean[:,reset]&~correct[:,reset]).sum()),
                 'reset_recovered':int((~clean[:,reset]&correct[:,reset]).sum())}
        for k,v in metrics.items(): assert r['metrics'][name][k]==v,(r['seed'],name,k)
        original=a['L'];edited=a[name+'_L0']
        radius=np.linalg.norm(original,axis=-1);after=np.linalg.norm(edited,axis=-1)
        chord=np.linalg.norm(edited-original,axis=-1)
        err=float(max(np.abs(after-radius).max(),np.abs(chord-radius).max()))
        assert err<=1e-4,(r['seed'],name,err)
        assert r['certificates'][name]['h_equal'] and r['certificates'][name]['head']==0
        rootresult['arms'][name]=dict(metrics=metrics,max_radius_or_chord_error=err)
    report.append(rootresult)
result={'status':'PASS','scope':'saved labels, logits and L geometry; H/head parity relies on runner certificate',
        'roots':report}
(root/'audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps({'status':'PASS','roots':len(report),'arms':len(arms)}))
