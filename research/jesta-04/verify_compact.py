"""Decode remote compact root receipts; audit regenerated raw outputs if present."""
import base64, json, zlib, hashlib
from pathlib import Path
import numpy as np

ARMS = ['always','nearest','oracle','periodic','privileged','random0','random1',
        'shuffle0','shuffle1','soft','ttt']
HEAD_FIELDS = ['early','all','early_mse','mse']
NATIVE_FIELDS = [(k,a,None) for k,arms in [('physical',['bypass','full','persistence','shuffled']),
    ('early',['bypass','full','persistence','shuffled']),('latent',['bypass','full'])] for a in arms]
NATIVE_FIELDS += [('horizon',a,i) for a in ['direct_plan','persistence','speculative'] for i in range(3)]

def read(name,shape):
    b=Path(name+'.b64').read_text()
    return np.frombuffer(zlib.decompress(base64.b64decode(b)),dtype='<i4').reshape(shape)

def quantize(x):
    return np.rint(np.asarray(x)*1e6).astype('<i4')

def main():
    head=read('headroom_roots',(64,44)); native=read('native_roots',(2,32,19))
    hist=read('native_history',(64,2)); checked=[]
    if Path('headroom.json').exists():
        raw=json.loads(Path('headroom.json').read_text())
        v=[[r['arms'][a][k] for a in ARMS for k in HEAD_FIELDS] for r in raw['rows']]
        assert np.array_equal(head,quantize(v));checked.append('headroom_all_root_fields')
        assert json.loads(Path('pilot.json').read_text())==raw['pilot'];checked.append('exact_pilot')
    if Path('structured.json').exists():
        raw=json.loads(Path('structured.json').read_text())
        v=[[[r[k][a] if i is None else r[k][a][i] for k,a,i in NATIVE_FIELDS]
              for r in raw[name]['rows']] for name in ['trained','untrained']]
        assert np.array_equal(native,quantize(v));checked.append('native_all_root_fields')
        assert np.array_equal(hist,quantize([[r['objective'],r['latent_std']] for r in raw['history']]))
        checked.append('native_all_history_fields')
    print(json.dumps(dict(checked=checked,headroom_shape=list(head.shape),native_shape=list(native.shape),
        history_shape=list(hist.shape),headroom_means=(head.mean(0)/1e6).reshape(11,4).tolist(),
        native_means=(native.mean(1)/1e6).tolist()),sort_keys=True))

if __name__=='__main__':main()
