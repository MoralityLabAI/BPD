"""Compare direct packed expert reads byte-for-byte with safetensors."""
import argparse,hashlib,json
from pathlib import Path
from safetensors import safe_open
import torch
from .trn08_direct_weights import DirectWeights

def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoint',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    rows=[]
    with DirectWeights(a.checkpoint) as direct,safe_open(str(a.checkpoint),framework='pt',device='cpu') as standard:
        for typ in ('F32','U8','F8_E4M3'):
            key=next(k for k,v in direct.header.items() if '.mlp.experts.' in k and v['dtype']==typ and v['shape'][0]==128)
            for idx in (0,65,127):
                x=direct.get_slice(key)[idx:idx+1];y=standard.get_slice(key)[idx:idx+1]
                if x.dtype!=y.dtype or x.shape!=y.shape or not torch.equal(x.view(torch.uint8),y.view(torch.uint8)):raise ValueError('direct reader mismatch')
                rows.append({'key':key,'index':idx,'dtype':typ,'shape':list(x.shape),'sha256':hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()})
    a.out.write_text(json.dumps({'scope':'nine selected expert slices; not exhaustive','rows':rows},indent=2)+'\n')
if __name__=='__main__':main()
