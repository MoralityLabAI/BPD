"""Independent audit of MLT03 hosted archives (no project model imports)."""
import argparse, hashlib, itertools, json, zipfile, io
from pathlib import Path
import numpy as np

WORDS=list('IXZO')+[''.join(t) for t in itertools.product('IXZO',repeat=2)]

def execute(b,w):
    table={'I':(0,1),'X':(1,0),'Z':(0,0),'O':(1,1)}
    for op in w:b=table[op][b]
    return b

def digest(data):return hashlib.sha256(data).hexdigest()

def audit_zip(path,expected=None):
    blob=path.read_bytes(); actual=digest(blob)
    if expected is not None:assert actual==expected.removeprefix('sha256:'),(path,actual,expected)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        members={n for n in z.namelist() if not n.endswith('/')}
        prefix=next(n.removesuffix('MANIFEST.json') for n in members if n.endswith('MANIFEST.json'))
        def raw(name):return z.read(prefix+name)
        def read(name):return json.loads(raw(name))
        m=read('MANIFEST.json')['files']
        assert members=={prefix+n for n in m}|{prefix+'MANIFEST.json'}
        for n,entry in m.items():
            data=raw(n);assert len(data)==entry['bytes'] and digest(data)==entry['sha256'],n
        roster=read('ROSTER.json');summary=read('SUMMARY.json');pairs=roster['development_pairs'];reset=np.array([any(op in 'ZO' for op in w) for w in WORDS]);truth={}
        for role in ('recipient','donor','same','alternate'):
            states=[execute(p[role]['initial'],p[role]['word']) for p in pairs]
            assert states==[p[role]['state'] for p in pairs]
            truth[role]=np.array([[1+execute(b,w) for w in WORDS] for b in states])
        assert np.array_equal(truth['recipient'],truth['same']) and np.array_equal(truth['donor'],truth['alternate'])
        assert np.all(truth['recipient'][:,~reset]!=truth['donor'][:,~reset]);assert np.all(truth['recipient'][:,reset]==truth['donor'][:,reset]);
        results=[]
        for row in summary['roots']:
            name='seed'+str(row['seed'])+'/'
            if 'error' in row:
                results.append(dict(seed=row['seed'],error=row['error']));continue
            with np.load(io.BytesIO(raw(name+'outputs.npz')),allow_pickle=False) as d:
                logits=d['logits'];names=d['conditions'].tolist();assert np.isfinite(logits).all();assert logits.shape==(len(names),64,20,8)
                assert np.array_equal(d['recipient_truth'],truth['recipient']);assert np.array_equal(d['donor_truth'],truth['donor']);assert np.array_equal(d['reset_mask'],reset)
                pred=dict(zip(names,logits.argmax(-1)))
                assert np.array_equal(logits[names.index('identity')],logits[names.index('clean_recipient')]);assert np.array_equal(logits[names.index('full_donor')],logits[names.index('clean_donor')]);
                def exact(k,target):return int((pred[k]==truth[target]).all(axis=1).sum())
                details=read(name+'details.json');counts={k:exact('clean_'+k,k) for k in truth};assert counts==row['fidelity']['counts']
                for k in names:
                    s=details['conditions'][k];assert s['donor_exact_signatures']==exact(k,'donor');assert s['recipient_exact_signatures']==exact(k,'recipient');
                    baseline=pred['clean_recipient']==truth['recipient'];ok=pred[k]==truth['recipient'];assert s['reset_corruption']==int((baseline[:,reset]&~ok[:,reset]).sum());assert s['reset_recovery']==int((~baseline[:,reset]&ok[:,reset]).sum())
                for cut in (1,2,4):
                    base=f'suffix{cut}'; donor=exact(base,'donor'); guided=exact(base+'_guided','donor'); shams=[exact(base+f'_sham{i}','donor') for i in range(4)]
                    for kind,num,den in [('guided',donor-guided,64),('random',4*donor-sum(shams),256)]:
                        e=row['effects'][base+'_'+kind];assert (e['donor'],e['guided'],e['shams'])==(donor,guided,shams);assert e['paired_effect']==f'{num}/{den}'
                results.append(dict(seed=row['seed'],conditions=len(names),predictions=int(logits.size//8),logits=int(logits.size),fidelity=counts,structural_errors=row['structural_errors']))
        return dict(arm=summary['arm'],archive_sha256=actual,manifest_files=len(m),roots=results)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archives',nargs='+',type=Path);p.add_argument('--expected',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();m=json.loads(a.expected.read_text()) if a.expected else {};result=[audit_zip(z,m.get(z.name)) for z in a.archives];text=json.dumps(result,indent=2);print(text)
    if a.out:a.out.write_text(text+'\n')
