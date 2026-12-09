"""Check saved direct Qwen lens vectors and their fixed derangement."""
import argparse,json
from pathlib import Path
import torch
from research.bpd_foundations.theta01.probe import sha_stream
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rec=json.loads((a.input/'receipt.json').read_text());keys=['D.weight','E.weight','R.weight']
    if rec['keys']!=keys:raise ValueError('unexpected key roster')
    for name,wanted in rec['outputs'].items():
        if sha_stream(a.input/name)!=wanted:raise ValueError('vector hash mismatch')
    direct=torch.load(a.input/'direct.pt',weights_only=True,map_location='cpu')
    shuffled=torch.load(a.input/'shuffled-key.pt',weights_only=True,map_location='cpu')
    if sorted(direct)!=keys or sorted(shuffled)!=keys:raise ValueError('vector schema mismatch')
    maximum=0.
    for i,key in enumerate(keys):
        value=direct[key];source=keys[(i+1)%len(keys)]
        if value.dtype!=torch.float32 or tuple(value.shape)!=(512,) or not torch.isfinite(value).all():raise ValueError('invalid vector')
        maximum=max(maximum,abs(float(value.norm())-1.))
        if rec['shuffled_sources'][key]!=source or not torch.equal(shuffled[key],direct[source]):raise ValueError('shuffled key mismatch')
    if maximum>1e-5:raise ValueError('nonunit direct vector')
    result={'status':'PASS','scope':'stored vector schema, unit norm and derangement; no Qwen rerun',
            'keys':keys,'maximum_norm_error':maximum,'input_receipt_sha256':sha_stream(a.input/'receipt.json'),
            'source_sha256':sha_stream(Path(__file__))}
    a.out.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
