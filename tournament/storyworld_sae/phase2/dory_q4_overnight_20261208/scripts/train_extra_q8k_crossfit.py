"""CPU-native Q8_K extra-gym cross-fitting with a family label-rotation sham."""
import hashlib,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-extra-gym-crossfit'
SRC=ROOT.parent/'outputs/q4-datagoblin-extra'
HEAD=ROOT.parent/'outputs/q4-cpu-native-head'
GRAD=ROOT.parent/'outputs/q4-cpu-q8k-gradient/result.json'
TORCH_GATE=ROOT.parent/'outputs/q4-cpu-q8k-gradient/torch-full-head-parity.json'
SITE_GATE=ROOT.parent/'outputs/q4-extra-site-gradient/result.json'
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
def heartbeat(fold,arm,step): atomic(Path(os.environ['Q4_TRAIN_HEARTBEAT']),{'fold':fold,'arm':arm,'step':step,'unix_time':time.time()})
def event(obj):
    with (OUT/'training.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(obj,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
def main():
    import numpy as np
    import torch
    from torch import nn
    import torch.nn.functional as F
    torch.set_num_threads(2)
    sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/gguf-py'))
    import gguf
    from gguf.quants import dequantize
    reg=json.loads((OUT/'registration.json').read_text()); link=json.loads((OUT/'capture-link.json').read_text())
    capture=json.loads((SRC/'capture-result.json').read_text()); gate=json.loads(GRAD.read_text())
    checks=((Path(__file__),reg['runner_sha256']),(MODEL,reg['model_sha256']),(OUT/'folds.json',reg['folds_sha256']),
            (SRC/'cases.jsonl',reg['cases_sha256']),(SRC/'capture-result.json',link['capture_result_sha256']),
            (SRC/'fit-captures.jsonl',link['fit_captures_sha256']),(HEAD/'q8k-result.json',reg['head_gate_sha256']),
            (GRAD,reg['gradient_gate_sha256']),(TORCH_GATE,reg['torch_full_head_gate_sha256']),(SITE_GATE,reg['site_gradient_gate_sha256']))
    if any(sha(p)!=h for p,h in checks) or capture['status']!='complete' or capture['fit_captures_sha256']!=link['fit_captures_sha256']:
        raise ValueError('registered extra-gym inputs changed')
    sitegate=json.loads(SITE_GATE.read_text())
    if gate['forward_gate']!='passed' or gate['surrogate_finite_gate']!='passed' or json.loads(TORCH_GATE.read_text())['status']!='passed' or sitegate['forward_gate']!='passed' or sitegate['surrogate_finite_gate']!='passed': raise ValueError('CPU Q8_K finite, torch head, or site gate failed')
    if sitegate['plan_sha256']!=reg['site_gradient_plan_sha256'] or sitegate['source_capture_sha256']!=link['capture_result_sha256'] or sitegate['prior_head_gate_sha256']!=reg['head_gate_sha256'] or sitegate['prior_finite_gate_sha256']!=reg['gradient_gate_sha256']:
        raise ValueError('site gate is not bound to the fixed plan and completed capture')
    rows=[json.loads(s) for s in (SRC/'fit-captures.jsonl').read_text().splitlines()]
    cases=[json.loads(s) for s in (SRC/'cases.jsonl').read_text().splitlines()]
    sites=reg['sites']; roster=reg['token_ids']; roots={(r['family'],r['root']) for r in rows}
    if len(rows)!=90 or len(roots)!=15 or {(r['family'],r['root']) for r in cases}!=roots: raise ValueError('root or capture roster changed')
    expected={(c['family'],c['root']):roster[ord(c['target_code'])-65] for c in cases}
    if any(r['target_token']!=expected[(r['family'],r['root'])] for r in rows): raise ValueError('capture label mismatch')
    folds=json.loads((OUT/'folds.json').read_text())['folds']; alltest=[tuple(x) for f in folds for x in f]
    if len(alltest)!=15 or set(alltest)!=roots or len(set(alltest))!=15: raise ValueError('fold roster invalid')
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    qt=ts['output.weight']; n=ts['output_scale.weight'].data.shape[0]
    W=torch.empty((n,2560),dtype=torch.float32)
    for start in range(0,n,1024):
        end=min(start+1024,n); W[start:end].copy_(torch.from_numpy(dequantize(qt.data[start:end],qt.tensor_type)))
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32).copy())/float(reader.fields['dory.init_std'].contents())
    W.requires_grad_(False); scale.requires_grad_(False)
    def head(h):
        blocks=h.reshape(-1,10,256); idx=blocks.abs().argmax(dim=2,keepdim=True)
        signed=blocks.gather(2,idx); inv=torch.where(signed!=0,-127./signed,torch.zeros_like(signed))
        q=torch.round(blocks*inv).clamp(max=127); d=torch.where(inv!=0,1./inv,torch.zeros_like(inv))
        quant=(q*d).reshape_as(h)
        return F.linear(h+(quant-h).detach(),W)*scale
    native=json.loads((HEAD/'native.jsonl').read_text().splitlines()[0])
    with torch.no_grad(): actual=head(torch.tensor(native['states']['result_norm'],dtype=torch.float32)[None,:])[0].numpy()
    reference=np.asarray(native['full_logits'],dtype=np.float32); delta=actual.astype(np.float64)-reference.astype(np.float64)
    if np.abs(delta).max()>.0001 or np.sqrt(np.mean(delta*delta))>.00001 or np.argmax(actual)!=np.argmax(reference):
        raise ValueError('CPU-native full-head replay failed')
    event({'event':'head_replay_pass','max_abs':float(np.abs(delta).max())})
    def score(model,testrows):
        output=[]; idx=torch.tensor(roster,dtype=torch.long)
        with torch.no_grad():
            for r in testrows:
                x=torch.tensor(r['state'],dtype=torch.float32)[None,:]; site=torch.tensor([sites.index(r['site'])]); y=r['target_token']
                logits=head(x if model is None else model(x,site))[0]; choice=logits.index_select(0,idx)
                output.append({'family':r['family'],'root':r['root'],'site':r['site'],'target_token':y,
                  'full_top1':int(int(logits.argmax())==y),'conditional_top1':int(roster[int(choice.argmax())]==y),
                  'conditional_target_mass':float(F.softmax(choice,dim=0)[roster.index(y)])})
        return output
    steps=reg['steps_per_arm']
    for fold,testlist in enumerate(folds):
        done=OUT/f'fold-{fold}-result.json'
        if done.exists(): continue
        test={tuple(x) for x in testlist}; trainrows=[r for r in rows if (r['family'],r['root']) not in test]
        testrows=[r for r in rows if (r['family'],r['root']) in test]
        if {(r['family'],r['root']) for r in trainrows}&test or {(r['family'],r['root']) for r in testrows}!=test: raise ValueError('root leakage')
        arrays=[np.asarray([r['state'] for r in trainrows if r['site']==s],dtype=np.float32) for s in sites]
        centers=np.stack([a.mean(axis=0,dtype=np.float64).astype(np.float32) for a in arrays])
        scales=np.asarray([max(float(np.sqrt(np.mean((a-centers[i])**2))),1e-6) for i,a in enumerate(arrays)],dtype=np.float32)
        class Lens(nn.Module):
            def __init__(self):
                super().__init__(); self.inp=nn.Linear(2566,32); self.out=nn.Linear(32,2560)
                self.register_buffer('center',torch.as_tensor(centers)); self.register_buffer('scale',torch.as_tensor(scales))
                nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
            def forward(self,x,site):
                z=(x-self.center[site])/self.scale[site,None]; o=F.one_hot(site,num_classes=6).float()
                return x+(0.2/math.sqrt(2560))*torch.tanh(self.out(F.gelu(self.inp(torch.cat((z,o),dim=-1)))))
        trainkeys=sorted({(r['family'],r['root']) for r in trainrows}); shuffle={}
        for family in sorted({f for f,_ in trainkeys}):
            keys=[k for k in trainkeys if k[0]==family]; labels=[expected[k] for k in keys]; rotated=labels[1:]+labels[:1]
            shuffle.update(zip(keys,rotated))
        changed=sum(shuffle[k]!=expected[k] for k in trainkeys)
        schedule=np.random.default_rng(831047+fold).integers(0,len(trainrows),size=steps)
        results={'raw':score(None,testrows)}
        for arm in ('forward','sham'):
            final=OUT/f'fold-{fold}-{arm}-scores.json'
            if final.exists(): results[arm]=json.loads(final.read_text())['rows']; continue
            torch.manual_seed(831046+fold); model=Lens(); opt=torch.optim.Adam(model.parameters(),lr=.001); start=0
            ckpt=OUT/f'fold-{fold}-{arm}-checkpoint.pt'
            if ckpt.exists():
                saved=torch.load(ckpt,map_location='cpu',weights_only=False)
                if saved['fold']!=fold or saved['arm']!=arm or saved['registration_sha256']!=sha(OUT/'registration.json') or saved['capture_link_sha256']!=sha(OUT/'capture-link.json'): raise ValueError('checkpoint mismatch')
                model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); start=saved['step']
                event({'event':'resume','fold':fold,'arm':arm,'step':start})
            heartbeat(fold,arm,start)
            for step in range(start+1,steps+1):
                r=trainrows[int(schedule[step-1])]; key=(r['family'],r['root']); label=expected[key] if arm=='forward' else shuffle[key]
                x=torch.tensor(r['state'],dtype=torch.float32)[None,:]; site=torch.tensor([sites.index(r['site'])]); y=torch.tensor([label])
                opt.zero_grad(set_to_none=True); loss=F.cross_entropy(head(model(x,site)),y); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                if step%32==0 or step==steps:
                    tmp=ckpt.with_suffix('.tmp')
                    torch.save({'fold':fold,'arm':arm,'step':step,'model':model.state_dict(),'optimizer':opt.state_dict(),
                      'registration_sha256':sha(OUT/'registration.json'),'capture_link_sha256':sha(OUT/'capture-link.json')},tmp); tmp.replace(ckpt)
                    heartbeat(fold,arm,step); event({'event':'step','fold':fold,'arm':arm,'step':step,'loss':float(loss)})
            results[arm]=score(model,testrows)
            atomic(final,{'fold':fold,'arm':arm,'rows':results[arm],'checkpoint_sha256':sha(ckpt)})
        atomic(done,{'fold':fold,'heldout_roots':testlist,'train_roots':len(trainkeys),'sham_changed_train_roots':changed,
                     'sham_degenerate_families':[f for f in sorted({k[0] for k in trainkeys}) if all(shuffle[k]==expected[k] for k in trainkeys if k[0]==f)],'rows':results})
        heartbeat(fold,'complete',steps); event({'event':'fold_complete','fold':fold,'sham_changed_train_roots':changed})
    allrows={a:[] for a in ('raw','forward','sham')}
    for i in range(len(folds)):
        d=json.loads((OUT/f'fold-{i}-result.json').read_text())
        for arm in allrows: allrows[arm].extend(d['rows'][arm])
    atomic(OUT/'summary.json',{'status':'complete','scope':reg['scope'],'folds':len(folds),'roots':len(roots),'rows':allrows})
    event({'event':'complete','folds':len(folds)})
if __name__=='__main__': main()
