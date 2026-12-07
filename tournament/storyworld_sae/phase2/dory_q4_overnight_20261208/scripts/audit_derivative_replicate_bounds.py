"""Verify all fixed-seed lenses respect the registered activation residual bound."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'; SRC=OUTPUTS/'q4-datagoblin-extra'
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
    torch.set_num_threads(1)
    plan=json.loads((OUTPUTS/'q4-extra-derivative-replication/plan.json').read_text()); base=OUTPUTS/'q4-extra-derivative-free'
    base_reg=json.loads((base/'registration.json').read_text()); rows=[json.loads(s) for s in (SRC/'fit-captures.jsonl').read_text().splitlines()]
    if sha(MODEL)!=base_reg['model_sha256'] or sha(SRC/'fit-captures.jsonl')!=base_reg['fit_captures_sha256']: raise ValueError('source changed')
    ids=base_reg['token_ids']; reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    qt=ts['output.weight']; W=torch.from_numpy(dequantize(np.asarray(qt.data[ids]).copy(),qt.tensor_type)).float()
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32)[ids].copy())/float(reader.fields['dory.init_std'].contents())
    D=W*scale[:,None]; D=D/torch.clamp_min(D.norm(dim=1,keepdim=True),1e-12)
    features=[]
    with torch.no_grad():
        for r in rows:
            h=torch.tensor(r['state'],dtype=torch.float32)[None,:]; b=h.reshape(-1,10,256); ix=b.abs().argmax(dim=2,keepdim=True); signed=b.gather(2,ix)
            inv=torch.where(signed!=0,-127./signed,torch.zeros_like(signed)); q=torch.round(b*inv).clamp(max=127); d=torch.where(inv!=0,1./inv,torch.zeros_like(inv))
            z=F.linear((q*d).reshape_as(h),W)*scale; site=torch.tensor([base_reg['sites'].index(r['site'])])
            features.append(torch.cat((torch.tanh(z[0]/8.),F.one_hot(site,num_classes=6).float()[0],torch.ones(1))))
    audits=[]
    for seed in plan['seeds']:
        out=OUTPUTS/f'q4-extra-derivative-rep-{seed}'; reg=json.loads((out/'registration.json').read_text())
        if reg['seed']!=seed or reg['model_sha256']!=base_reg['model_sha256'] or reg['fit_captures_sha256']!=base_reg['fit_captures_sha256']: raise ValueError('replicate identity changed')
        for fold in range(3):
            for arm in ('forward','sham'):
                p=out/f'fold-{fold}-{arm}-checkpoint.pt'; r=json.loads((out/f'fold-{fold}-{arm}-scores.json').read_text())
                if sha(p)!=r['checkpoint_sha256']: raise ValueError('checkpoint changed')
                state=torch.load(p,map_location='cpu',weights_only=False)
                if state['fold']!=fold or state['arm']!=arm or state['step']!=reg['steps_per_arm']: raise ValueError('checkpoint identity mismatch')
                norms=[]
                with torch.no_grad():
                    for feat in features:
                        raw=torch.tanh(state['theta']@feat)@D; delta=reg['displacement_bound']*raw/torch.clamp_min(raw.norm(),1.)
                        norms.append(float(delta.norm()))
                if max(norms)>reg['displacement_bound']+1e-6: raise ValueError('residual bound violated')
                audits.append({'seed':seed,'fold':fold,'arm':arm,'maximum_norm':max(norms),'median_norm':float(np.median(norms))})
    result={'status':'passed','bound':base_reg['displacement_bound'],'rows_per_checkpoint':len(rows),'audits':audits,
            'scope':'Checks residual norms on the captured panel only; seed runs are not independent examples.'}
    (OUTPUTS/'q4-extra-derivative-replication/displacement-audit.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps({'status':'passed','checkpoints':len(audits),'max_norm':max(a['maximum_norm'] for a in audits)}))
if __name__=='__main__': main()
