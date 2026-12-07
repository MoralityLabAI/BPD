"""Post-hoc fixed-global-roster readout of cross-fit checkpoints."""
import hashlib,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUTPUTS=ROOT.parent/'outputs'
CROSS=OUTPUTS/'q4-more-gym-crossfit'
SRC=OUTPUTS/'q4-more-lens-pilot'
OUT=OUTPUTS/'q4-more-gym-conditional-readout'
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld/sprite-dory-Q4_K_M.gguf'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def atomic(p,obj):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    for i in range(200):
        try: t.replace(p); return
        except PermissionError:
            if i==199: raise
            time.sleep(.05)
def register():
    result=json.loads((CROSS/'summary.json').read_text())
    if result['status']!='complete': raise ValueError('cross-fitting must complete first')
    checkpoints={}
    for fold in range(5):
        for arm in ('forward','swap_consistency'):
            ckpt=CROSS/f'fold-{fold}-{arm}-checkpoint.pt'
            receipt=json.loads((CROSS/f'fold-{fold}-{arm}-scores.json').read_text())
            if sha(ckpt)!=receipt['checkpoint_sha256']: raise ValueError('checkpoint mismatch')
            checkpoints[f'{fold}|{arm}']=sha(ckpt)
    OUT.mkdir(parents=True,exist_ok=False)
    atomic(OUT/'registration.json',{'schema':'q4-crossfit-global-roster-posthoc-v1',
     'runner_sha256':sha(Path(__file__)),'source_summary_sha256':sha(CROSS/'summary.json'),
     'source_registration_sha256':sha(SRC/'registration.json'),'source_capture_sha256':sha(SRC/'fit-captures.jsonl'),
     'folds_sha256':sha(CROSS/'folds.json'),'model_sha256':sha(MODEL),'checkpoints':checkpoints,
     'scope':'Post-hoc exploratory fixed global 18-token roster, same previously exposed root-disjoint folds; no per-example target masking. Global roster can include actions irrelevant to a particular family. Not a final test.'})
    print('registered conditional readout')
def run():
    import numpy as np
    import torch
    from torch import nn
    import torch.nn.functional as F
    sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/gguf-py'))
    import gguf
    from gguf.quants import dequantize
    spec=json.loads((OUT/'registration.json').read_text()); source=json.loads((SRC/'registration.json').read_text())
    for p,key in ((Path(__file__),'runner_sha256'),(CROSS/'summary.json','source_summary_sha256'),
                  (SRC/'registration.json','source_registration_sha256'),(SRC/'fit-captures.jsonl','source_capture_sha256'),
                  (CROSS/'folds.json','folds_sha256'),(MODEL,'model_sha256')):
        if sha(p)!=spec[key]: raise ValueError('registered identity changed: '+str(p))
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.backends.cuda.matmul.allow_tf32=False; device=torch.device('cuda:0')
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    qt=ts['output.weight']; n=ts['output_scale.weight'].data.shape[0]
    W=torch.empty((n,2560),device=device,dtype=torch.float32)
    for start in range(0,n,1024):
        end=min(start+1024,n); W[start:end].copy_(torch.from_numpy(dequantize(qt.data[start:end],qt.tensor_type)).to(device))
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32).copy(),device=device)/float(reader.fields['dory.init_std'].contents())
    def head(h):
        blocks=h.reshape(-1,80,32); d=blocks.abs().amax(dim=-1,keepdim=True)/127.0
        ratio=torch.where(d>0,blocks/torch.clamp_min(d,1e-30),torch.zeros_like(blocks))
        q=(torch.sign(ratio)*torch.floor(ratio.abs()+.5)*d.to(torch.float16).float()).reshape_as(h)
        return F.linear(q,W)*scale
    native=json.loads((OUTPUTS/'q4-head-gradient/initial-native.jsonl').read_text().splitlines()[0])
    with torch.no_grad(): actual=head(torch.tensor(native['states']['result_norm'],device=device)[None,:])[0].cpu().numpy()
    expected=np.asarray(native['full_logits'],dtype=np.float32); delta=actual.astype(np.float64)-expected
    if np.abs(delta).max()>.0001 or np.sqrt(np.mean(delta*delta))>.00001 or np.argmax(actual)!=np.argmax(expected): raise ValueError('native head parity failed')
    class Lens(nn.Module):
        def __init__(self):
            super().__init__(); self.inp=nn.Linear(2566,32); self.out=nn.Linear(32,2560)
            self.register_buffer('center',torch.zeros(6,2560)); self.register_buffer('scale',torch.ones(6))
        def forward(self,x,site):
            z=(x-self.center[site])/self.scale[site,None]; o=F.one_hot(site,num_classes=6).float()
            return x+(0.2/math.sqrt(2560))*torch.tanh(self.out(F.gelu(self.inp(torch.cat((z,o),dim=-1)))))
    folds=json.loads((CROSS/'folds.json').read_text())['folds']
    rows=[json.loads(s) for s in (SRC/'fit-captures.jsonl').read_text().splitlines()]
    source_scores=json.loads((CROSS/'summary.json').read_text())['rows']
    key=lambda r:(r['family'],r['root'],r['site'],r['target_token'])
    original={arm:{key(r):r['top1'] for r in values} for arm,values in source_scores.items()}
    if any(len(v)!=len(rows) for v in original.values()): raise ValueError('nonunique original score rows')
    roster=source['global_semantic_token_roster']; ids=torch.tensor(roster,device=device)
    output=OUT/'scores.jsonl'; done=[json.loads(s) for s in output.read_text().splitlines()] if output.exists() else []
    expected_order=[]
    for fold,roots in enumerate(folds):
        roots={tuple(x) for x in roots}
        expected_order.extend((fold,r) for r in rows if (r['family'],r['root']) in roots)
    identity=lambda fold,r:(fold,r['family'],r['root'],r['site'],r['target_token'])
    if [identity(r['fold'],r) for r in done]!=[identity(f,r) for f,r in expected_order[:len(done)]]: raise ValueError('resume prefix mismatch')
    hb=Path(os.environ['Q4_READOUT_HEARTBEAT']); current_fold=None; lenses={}
    with output.open('a',encoding='utf8',newline='\n') as f,torch.no_grad():
        for fold,r in expected_order[len(done):]:
            if fold!=current_fold:
                current_fold=fold; lenses={}
                for arm in ('forward','swap_consistency'):
                    p=CROSS/f'fold-{fold}-{arm}-checkpoint.pt'
                    if sha(p)!=spec['checkpoints'][f'{fold}|{arm}']: raise ValueError('checkpoint changed')
                    checkpoint=torch.load(p,map_location=device,weights_only=False); lens=Lens().to(device)
                    lens.load_state_dict(checkpoint['model']); lens.eval(); lenses[arm]=lens
            x=torch.tensor(r['state'],device=device,dtype=torch.float32)[None,:]
            site=torch.tensor([source['sites'].index(r['site'])],device=device)
            record={k:r[k] for k in ('family','root','site','target_token')}; record['fold']=fold; record['arms']={}
            for arm in ('raw','forward','swap_consistency'):
                logits=head(x if arm=='raw' else lenses[arm](x,site))[0]; restricted=logits.index_select(0,ids)
                record['arms'][arm]={'conditional_top1':int(roster[int(restricted.argmax())]==r['target_token']),
                    'full_top1':int(int(logits.argmax())==r['target_token']),
                    'conditional_target_mass':float(F.softmax(restricted,dim=0)[roster.index(r['target_token'])])}
                if record['arms'][arm]['full_top1']!=original[arm][key(r)]: raise ValueError('full-vocabulary replay changed')
            f.write(json.dumps(record,separators=(',',':'))+'\n'); f.flush(); os.fsync(f.fileno()); done.append(record)
            if len(done)%8==0: atomic(hb,{'rows':len(done),'fold':fold,'unix_time':time.time()})
    atomic(OUT/'summary.json',{'status':'complete','rows':len(done),'scope':spec['scope'],'scores_sha256':sha(output)})
    print(json.dumps({'status':'complete','rows':len(done)}))
if __name__=='__main__': {'register':register,'run':run}[sys.argv[1]]()
