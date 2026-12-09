"""Recompute cached native vectors and check bundled references by exact key."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def unit(v):return v/np.linalg.norm(v)
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    receipt=json.loads((a.base/'family-cache/receipt.json').read_text(encoding='utf8'))
    custom=np.load(a.base/'family-pairs-cpu/custom.npz',allow_pickle=False)
    bridge=np.load(a.base/'family-bridge/bridge.npz',allow_pickle=False)
    idx={key:i for i,key in enumerate(json.loads((a.base/'inputs/theta/preprocessing/lape_index.json').read_text(encoding='utf8')))}
    result={};maximum=0.;a.out.mkdir(parents=True,exist_ok=False)
    with safe_open(str(a.base/'inputs/theta/preprocessing/lape.safetensors'),framework='np',device='cpu') as f:
        store=f.get_slice('embeddings')
        for family,record in receipt['families'].items():
            selection=np.flatnonzero(custom['family']==family);expected={};refs={};availability={}
            for i in selection:
                key=str(custom['tensor_keys'][i]);canonical=str(custom['keys'][i]);x=unit(custom['small'][i].astype(np.float64))
                expected[key]={'direct':x,'translated':unit(x@bridge['coef']+bridge['bias']),
                    'shuffled_correspondence':unit(x@bridge['coef_shuffled']+bridge['bias_shuffled']),
                    'mean':unit(bridge['mean'])}
                availability[key]=canonical in idx
                if canonical in idx:refs[key]=torch.from_numpy(unit(store[idx[canonical]:idx[canonical]+1][0,:512].astype(np.float64)).astype(np.float32))
            files={}
            for arm,meta in record['files'].items():
                if meta is None:continue
                file=a.base/'family-cache'/meta['path'];assert sha(file)==meta['sha256']
                actual=torch.load(file,weights_only=True,map_location='cpu');assert set(actual)==set(expected)
                for key,value in actual.items():
                    wanted=expected[record['shuffled_key_sources'][key]]['translated'] if arm=='shuffled_key' else expected[key][arm]
                    difference=float(np.max(np.abs(value.numpy().astype(np.float64)-wanted)))
                    maximum=max(maximum,difference);assert value.dtype==torch.float32 and value.numel()==512 and difference<1e-7
                files[arm]=sha(file)
            ref_file=None
            if len(refs)==len(expected):
                ref_file=a.out/(family+'-bundled-reference.pt');torch.save(refs,ref_file)
            result[family]={'n_tensors':len(expected),'cache_hashes':files,'bundled_reference_available':availability,
                            'complete_bundled_reference_sha256':sha(ref_file) if ref_file else None}
    payload={'passed':True,'max_abs_reconstruction_error':maximum,'families':result,
             'scope':'exact prompt-key store lookup and conditioning arithmetic; no behavioral or Theta evidence'}
    (a.out/'audit.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf8');print(json.dumps(payload),flush=True)
if __name__=='__main__':main()
