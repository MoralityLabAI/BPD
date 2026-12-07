"""Root-disjoint exploratory Q4 lens cross-fitting; no base model updates."""
import hashlib,json,math,os,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-more-gym-crossfit-cpu'
SRC=ROOT.parent/'outputs/q4-more-lens-pilot'
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld/sprite-dory-Q4_K_M.gguf'

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def atomic(p,obj):
    q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    for i in range(200):
        try: q.replace(p); return
        except PermissionError:
            if i==199: raise
            time.sleep(.05)
def heartbeat(fold,arm,step):
    atomic(Path(os.environ['Q4_TRAIN_HEARTBEAT']),{'fold':fold,'arm':arm,'step':step,'unix_time':time.time()})
def event(obj):
    with (OUT/'training.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(obj,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())

def run():
    import numpy as np
    import torch
    from torch import nn
    import torch.nn.functional as F
    sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/gguf-py'))
    import gguf
    from gguf.quants import dequantize
    reg=json.loads((OUT/'registration.json').read_text()); source=json.loads((SRC/'registration.json').read_text())
    for path,expected in ((Path(__file__),reg['runner_sha256']),(MODEL,reg['model_sha256']),
                          (SRC/'fit-captures.jsonl',reg['fit_data_sha256']),(OUT/'folds.json',reg['folds_sha256']),
                          (SRC/'registration.json',reg['source_registration_sha256']),
                          (ROOT.parent/'outputs/q4-head-gradient/result.json',reg['head_gate_sha256'])):
        if sha(path)!=expected: raise ValueError('registered identity mismatch: '+str(path))
    torch.set_num_threads(2)
    device=torch.device('cpu'); sites=source['sites']; roster=source['global_semantic_token_roster']
    if sha(ROOT.parent/'outputs/q4-cpu-head-preflight/result.json')!=reg['cpu_head_preflight_sha256']: raise ValueError('CPU head preflight identity changed')
    if json.loads((ROOT.parent/'outputs/q4-cpu-head-preflight/result.json').read_text())['status']!='passed': raise ValueError('CPU head preflight failed')
    for name,digest in reg['preserved_gpu_files'].items():
        if sha(OUT/name)!=digest: raise ValueError('copied GPU receipt changed: '+name)
    rows=[json.loads(s) for s in (SRC/'fit-captures.jsonl').read_text().splitlines()]
    roots={(r['family'],r['root']) for r in rows}; folds=json.loads((OUT/'folds.json').read_text())['folds']
    all_test=[tuple(x) for fold in folds for x in fold]
    if not roots or len(all_test)!=len(roots) or set(all_test)!=roots or len(set(all_test))!=len(roots): raise ValueError('fold roster invalid')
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
        return F.linear(h+(q-h).detach(),W)*scale
    native=json.loads((ROOT.parent/'outputs/q4-head-gradient/initial-native.jsonl').read_text().splitlines()[0])
    with torch.no_grad(): actual=head(torch.tensor(native['states']['result_norm'],device=device)[None,:])[0].cpu().numpy()
    expected=np.asarray(native['full_logits'],dtype=np.float32); diff=actual.astype(np.float64)-expected
    if np.abs(diff).max()>.0001 or np.sqrt(np.mean(diff*diff))>.00001 or np.argmax(actual)!=np.argmax(expected):
        raise ValueError('native frozen head replay failed')
    event({'event':'head_replay_pass','max_abs':float(np.abs(diff).max())})
    def pair_rows(subset):
        grouped={}
        for r in subset: grouped.setdefault((r['family'],r['root'],r['site']),[]).append(r)
        result=[]
        for (family,root,site),items in sorted(grouped.items()):
            items=sorted(items,key=lambda r:r['target_token']); labels=[r['target_token'] for r in items]
            if not set(labels)<=set(roster): raise ValueError('label outside roster')
            if len(items)==2:
                if labels[0]==labels[1] or items[0]['swap_tokens']!=items[1]['swap_tokens'] or set(labels)!=set(items[0]['swap_tokens']): raise ValueError('invalid pair')
            elif len(items)!=1 or 'swap_tokens' in items[0]: raise ValueError('invalid single')
            result.append({'family':family,'root':root,'site':sites.index(site),'labels':labels,
                           'x':np.asarray([r['state'] for r in items],dtype=np.float32)})
        return result
    def batch(p):
        return (torch.as_tensor(p['x'],device=device),torch.tensor([p['site']]*len(p['labels']),device=device),
                torch.tensor(p['labels'],device=device,dtype=torch.long))
    def kl(logits,labels):
        idx=torch.tensor(roster,device=device); lp=F.log_softmax(logits.index_select(1,idx),dim=-1)
        perm=list(range(len(roster))); a,b=(roster.index(int(v)) for v in labels.tolist()); perm[a],perm[b]=perm[b],perm[a]
        p,q=lp[0,perm],lp[1]; return .5*((p.exp()*(p-q)).sum()+(q.exp()*(q-p)).sum())
    def score(model,pairs):
        result=[]
        with torch.no_grad():
            for p in pairs:
                x,site,y=batch(p); logits=head(x if model is None else model(x,site)); ce=F.cross_entropy(logits,y,reduction='none')
                mass=F.softmax(logits,dim=-1).gather(1,y[:,None])[:,0]
                for i,label in enumerate(p['labels']):
                    result.append({'family':p['family'],'root':p['root'],'site':sites[p['site']],
                                   'target_token':label,'top1':int(logits[i].argmax()==label),
                                   'target_mass':float(mass[i]),'ce':float(ce[i])})
        return result
    steps=reg['steps_per_arm']
    for fold,testlist in enumerate(folds):
        done=OUT/f'fold-{fold}-result.json'
        if done.exists(): continue
        test={tuple(x) for x in testlist}; trainrows=[r for r in rows if (r['family'],r['root']) not in test]
        testrows=[r for r in rows if (r['family'],r['root']) in test]
        if {(r['family'],r['root']) for r in trainrows}&test or {(r['family'],r['root']) for r in testrows}!=test: raise ValueError('root leakage')
        arrays=[np.asarray([r['state'] for r in trainrows if r['site']==site],dtype=np.float32) for site in sites]
        centers=np.stack([a.mean(axis=0,dtype=np.float64).astype(np.float32) for a in arrays])
        scales=np.asarray([max(float(np.sqrt(np.mean((a-centers[i])**2))),1e-6) for i,a in enumerate(arrays)],dtype=np.float32)
        train,testpairs=pair_rows(trainrows),pair_rows(testrows)
        class Lens(nn.Module):
            def __init__(self):
                super().__init__(); self.inp=nn.Linear(2566,32); self.out=nn.Linear(32,2560)
                self.register_buffer('center',torch.as_tensor(centers)); self.register_buffer('scale',torch.as_tensor(scales))
                nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
            def forward(self,x,site):
                z=(x-self.center[site])/self.scale[site,None]; o=F.one_hot(site,num_classes=6).float()
                return x+(0.2/math.sqrt(2560))*torch.tanh(self.out(F.gelu(self.inp(torch.cat((z,o),dim=-1)))))
        schedule=np.random.default_rng(731047+fold).integers(0,len(train),size=steps)
        results={'raw':score(None,testpairs)}
        for arm in ('forward','swap_consistency'):
            final=OUT/f'fold-{fold}-{arm}-scores.json'
            if final.exists(): results[arm]=json.loads(final.read_text())['rows']; continue
            torch.manual_seed(731046+fold)
            model=Lens().to(device); opt=torch.optim.Adam(model.parameters(),lr=.001); start=0
            ckpt=OUT/f'fold-{fold}-{arm}-checkpoint.pt'
            if ckpt.exists():
                saved=torch.load(ckpt,map_location=device,weights_only=False)
                if saved['fold']!=fold or saved['arm']!=arm or saved['registration_sha256']!=sha(OUT/'registration.json'): raise ValueError('checkpoint identity changed')
                model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); start=saved['step']
                event({'event':'resume','fold':fold,'arm':arm,'step':start})
            heartbeat(fold,arm,start)
            for step in range(start+1,steps+1):
                p=train[int(schedule[step-1])]; x,site,y=batch(p); opt.zero_grad(set_to_none=True)
                logits=head(model(x,site)); loss=F.cross_entropy(logits,y)
                if arm=='swap_consistency' and len(p['labels'])==2: loss=loss+.1*kl(logits,y)
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
                if step%32==0 or step==steps:
                    tmp=ckpt.with_suffix('.tmp')
                    torch.save({'fold':fold,'arm':arm,'step':step,'model':model.state_dict(),'optimizer':opt.state_dict(),
                                'registration_sha256':sha(OUT/'registration.json')},tmp); tmp.replace(ckpt)
                    heartbeat(fold,arm,step); event({'event':'step','fold':fold,'arm':arm,'step':step,'loss':float(loss)})
            results[arm]=score(model,testpairs)
            atomic(final,{'fold':fold,'arm':arm,'rows':results[arm],'checkpoint_sha256':sha(ckpt)})
        atomic(done,{'fold':fold,'heldout_roots':testlist,'train_roots':len(roots-test),'rows':results})
        heartbeat(fold,'complete',steps); event({'event':'fold_complete','fold':fold})
    allrows={a:[] for a in ('raw','forward','swap_consistency')}
    for i in range(len(folds)):
        d=json.loads((OUT/f'fold-{i}-result.json').read_text())
        for arm in allrows: allrows[arm].extend(d['rows'][arm])
    atomic(OUT/'summary.json',{'status':'complete','scope':reg['scope'],'folds':len(folds),'roots':len(roots),'rows':allrows})
    event({'event':'complete','folds':len(folds)})

if __name__=='__main__': run()
