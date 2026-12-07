"""Evaluate normalized frozen lenses on selection-exposed final prompt views."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'
SOURCE=OUTPUTS/'q4-boolean-exploratory-views'
LENSES=OUTPUTS/'q4-boolean-normalized-lens-pilot'
OUT=OUTPUTS/'q4-boolean-exploratory-readout'
SCRATCH=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=SCRATCH/'storyworld'/'sprite-dory-Q4_K_M.gguf'
SHA='7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def atomic(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for attempt in range(200):
        try: tmp.replace(path); return
        except PermissionError:
            if attempt==199: raise
            time.sleep(.05)

def register():
    source=json.loads((SOURCE/'capture-result.json').read_text())
    train=json.loads((LENSES/'registration.json').read_text())
    if source['status']!='complete' or sha(SOURCE/'view-captures.jsonl')!=source['view_captures_sha256']:
        raise ValueError('view capture incomplete or changed')
    paths={arm:LENSES/(arm+'-step-2048.pt') for arm in ('forward','reversible')}
    for arm,path in paths.items():
        summary=json.loads((LENSES/(arm+'-final.json')).read_text())
        if summary['steps']!=2048 or sha(path)!=summary['checkpoint_sha256']: raise ValueError('lens checkpoint mismatch')
    OUT.mkdir(parents=True,exist_ok=False)
    spec={'schema':'dory-q4-boolean-unspoken-readout-v1','model_sha256':SHA,'views_sha256':source['view_captures_sha256'],
          'training_registration_sha256':sha(LENSES/'registration.json'),'sites':source['sites'],
          'semantic_token_roster':source['semantic_token_roster'],'roots':source['roots'],'view_rows':source['captured_rows'],
          'lens_sha256':{arm:sha(path) for arm,path in paths.items()},'runner_sha256':sha(Path(__file__)),
          'score_plan':'For raw, forward and reversible, at each of six fixed sites report full-vocabulary target mass and top-1 plus eight-state conditional accuracy for ticks 1, 2 and 3; group by original root.',
          'scope':'Frozen normalized lenses on distinct canonical library identities from the same simplified grammar. Panel designed after earlier results; exploratory development only, not a sealed final evaluation. Intermediate labels are unspoken; no causal, BF16-transfer or free-generation claim.'}
    atomic(OUT/'registration.json',spec)
    print(json.dumps({'roots':spec['roots'],'view_rows':spec['view_rows']}),flush=True)

def run():
    import numpy as np
    import torch
    from torch import nn
    import torch.nn.functional as F
    sys.path.insert(0,str(SCRATCH/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce'/'gguf-py'))
    import gguf
    from gguf.quants import dequantize
    spec=json.loads((OUT/'registration.json').read_text())
    if (sha(Path(__file__))!=spec['runner_sha256'] or sha(MODEL)!=SHA or sha(SOURCE/'view-captures.jsonl')!=spec['views_sha256']
            or sha(LENSES/'registration.json')!=spec['training_registration_sha256']): raise ValueError('registered readout identity changed')
    for arm in ('forward','reversible'):
        if sha(LENSES/(arm+'-step-2048.pt'))!=spec['lens_sha256'][arm]: raise ValueError('lens weight changed')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.backends.cuda.matmul.allow_tf32=False
    device=torch.device('cuda:0'); reader=gguf.GGUFReader(MODEL)
    ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    q=ts['output.weight']; n=ts['output_scale.weight'].data.shape[0]
    W=torch.empty((n,2560),device=device,dtype=torch.float32)
    for start in range(0,n,1024):
        end=min(start+1024,n); W[start:end].copy_(torch.from_numpy(dequantize(q.data[start:end],q.tensor_type)).to(device))
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32).copy(),device=device)/float(reader.fields['dory.init_std'].contents())
    def head(h):
        blocks=h.reshape(-1,80,32); d=blocks.abs().amax(dim=-1,keepdim=True)/127.0
        ratio=torch.where(d>0,blocks/torch.clamp_min(d,1e-30),torch.zeros_like(blocks))
        quant=torch.sign(ratio)*torch.floor(ratio.abs()+.5)
        return F.linear((quant*d.to(torch.float16).float()).reshape_as(h),W)*scale
    native=json.loads((OUTPUTS/'q4-head-gradient/initial-native.jsonl').read_text().splitlines()[0])
    with torch.no_grad():
        reconstructed=head(torch.tensor(native['states']['result_norm'],device=device,dtype=torch.float32)[None,:])[0].cpu().numpy()
    expected=np.asarray(native['full_logits'],dtype=np.float32)
    diff=reconstructed.astype(np.float64)-expected.astype(np.float64)
    if float(np.abs(diff).max())>.0001 or float(np.sqrt(np.mean(diff*diff)))>.00001 or np.argmax(reconstructed)!=np.argmax(expected):
        raise ValueError('frozen head failed native replay')
    class Lens(nn.Module):
        def __init__(self):
            super().__init__(); self.inp=nn.Linear(2566,32); self.out=nn.Linear(32,2560)
            self.register_buffer('center',torch.zeros(6,2560)); self.register_buffer('scale',torch.ones(6))
        def forward(self,x,site):
            o=F.one_hot(site,num_classes=6).float()
            normalized=(x-self.center[site])/self.scale[site,None]
            return x+(0.2/math.sqrt(2560))*torch.tanh(self.out(F.gelu(self.inp(torch.cat((normalized,o),dim=-1)))) )
    lenses={}
    for arm in ('forward','reversible'):
        checkpoint=torch.load(LENSES/(arm+'-step-2048.pt'),map_location=device,weights_only=False)
        lens=Lens().to(device); lens.load_state_dict(checkpoint['model']); lens.eval()
        for parameter in lens.parameters(): parameter.requires_grad_(False)
        lenses[arm]=lens
    rows=[json.loads(s) for s in (SOURCE/'view-captures.jsonl').read_text().splitlines()]
    if len(rows)!=spec['view_rows']: raise ValueError('view count mismatch')
    path=OUT/'views.jsonl'
    done=[json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    identity=lambda r:(r['root'],r['start'],r['site'])
    if [identity(x) for x in done]!=[identity(x) for x in rows[:len(done)]]: raise ValueError('readout resume prefix mismatch')
    roster=spec['semantic_token_roster']; roster_t=torch.tensor(roster,device=device,dtype=torch.long)
    hb=Path(os.environ.get('Q4_READOUT_HEARTBEAT',str(OUT/'heartbeat.json')))
    with path.open('a',encoding='utf8',newline='\n') as f, torch.no_grad():
        for row in rows[len(done):]:
            h=torch.tensor(row['state'],device=device,dtype=torch.float32)[None,:]
            site=torch.tensor([spec['sites'].index(row['site'])],device=device)
            result={'root':row['root'],'start':row['start'],'site':row['site'],'semantic_states':row['semantic_states'],'arms':{}}
            for arm in ('raw','forward','reversible'):
                hidden=h if arm=='raw' else lenses[arm](h,site)
                logits=head(hidden)[0]; probs=F.softmax(logits,dim=-1)
                result['arms'][arm]={'top_token':int(logits.argmax()),'conditional_state':int(logits.index_select(0,roster_t).argmax()),
                                     'target_mass':[float(probs[roster[s]]) for s in row['semantic_states']]}
            f.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno()); done.append(result)
            if len(done)%8==0:
                atomic(hb,{'completed_views':len(done),'unix_time':time.time()})
                if len(done)%64==0: print(json.dumps({'event':'readout_progress','completed':len(done),'total':len(rows)}),flush=True)
    grouped={}
    for row in done:
        for arm,value in row['arms'].items():
            for tick,state in enumerate(row['semantic_states'],1):
                for kind,key in (('site',row['site']),('root',row['root'])):
                    group=grouped.setdefault(f'{arm}|{kind}|{key}|tick{tick}',{'n':0,'top1':0,'conditional_top1':0,'target_mass':0.})
                    group['n']+=1; group['top1']+=int(value['top_token']==roster[state]); group['conditional_top1']+=int(value['conditional_state']==state)
                    group['target_mass']+=value['target_mass'][tick-1]
    for group in grouped.values(): group['mean_target_mass']=group.pop('target_mass')/group['n']
    atomic(OUT/'summary.json',{'status':'complete','roots':spec['roots'],'views':len(done),'groups':grouped,'scope':spec['scope'],
                                'records_sha256':sha(path)})
    print(json.dumps({'event':'complete','views':len(done),'roots':spec['roots']}),flush=True)

if __name__=='__main__': {'register':register,'run':run}[sys.argv[1]]()
