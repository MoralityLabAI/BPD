"""Audit the activation-only lens displacement bound on all captured rows."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-extra-derivative-free'
SRC=ROOT.parent/'outputs/q4-datagoblin-extra'
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld/sprite-dory-Q4_K_M.gguf'
sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/gguf-py'))
import gguf
from gguf.quants import dequantize
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def main():
    reg=json.loads((OUT/'registration.json').read_text()); summary=json.loads((OUT/'summary.json').read_text())
    if summary['status']!='complete' or sha(MODEL)!=reg['model_sha256'] or sha(SRC/'fit-captures.jsonl')!=reg['fit_captures_sha256']:
        raise ValueError('study source changed')
    rows=[json.loads(s) for s in (SRC/'fit-captures.jsonl').read_text().splitlines()]; ids=reg['token_ids']
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    qt=ts['output.weight']; W=torch.from_numpy(dequantize(np.asarray(qt.data[ids]).copy(),qt.tensor_type)).float()
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32)[ids].copy())/float(reader.fields['dory.init_std'].contents())
    D=W*scale[:,None]; D=D/torch.clamp_min(D.norm(dim=1,keepdim=True),1e-12)
    def quantize(h):
        b=h.reshape(-1,10,256); idx=b.abs().argmax(dim=2,keepdim=True); signed=b.gather(2,idx)
        inv=torch.where(signed!=0,-127./signed,torch.zeros_like(signed)); q=torch.round(b*inv).clamp(max=127)
        d=torch.where(inv!=0,1./inv,torch.zeros_like(inv)); return (q*d).reshape_as(h)
    audits=[]
    for fold in range(3):
        for arm in ('forward','sham'):
            p=OUT/f'fold-{fold}-{arm}-checkpoint.pt'; r=json.loads((OUT/f'fold-{fold}-{arm}-scores.json').read_text())
            if sha(p)!=r['checkpoint_sha256']: raise ValueError('checkpoint changed')
            saved=torch.load(p,map_location='cpu',weights_only=False)
            if saved['fold']!=fold or saved['arm']!=arm or saved['step']!=reg['steps_per_arm']: raise ValueError('checkpoint identity mismatch')
            theta=saved['theta']; norms=[]
            with torch.no_grad():
                for row in rows:
                    h=torch.tensor(row['state'],dtype=torch.float32)[None,:]; site=torch.tensor([reg['sites'].index(row['site'])])
                    selected=F.linear(quantize(h),W)*scale
                    feat=torch.cat((torch.tanh(selected[0]/8.),F.one_hot(site,num_classes=6).float()[0],torch.ones(1)))
                    raw=torch.tanh(theta@feat)@D; delta=reg['displacement_bound']*raw/torch.clamp_min(raw.norm(),1.)
                    norms.append(float(delta.norm()))
            if max(norms)>reg['displacement_bound']+1e-6: raise ValueError('displacement bound violated')
            audits.append({'fold':fold,'arm':arm,'rows':len(norms),'maximum_norm':max(norms),'median_norm':float(np.median(norms)),
                           'fraction_near_bound':sum(n>=reg['displacement_bound']*.99 for n in norms)/len(norms)})
    result={'status':'passed','bound':reg['displacement_bound'],'audits':audits,
            'scope':'Checks deterministic residual norms on the captured panel, not causal effects or held-out generalization.'}
    (OUT/'displacement-audit.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result))
if __name__=='__main__': main()
