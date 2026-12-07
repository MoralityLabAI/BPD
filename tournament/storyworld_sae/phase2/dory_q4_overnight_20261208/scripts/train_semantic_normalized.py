"""Fit matched Q4 forward and semantic-transport lenses on engineering roots."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'/'q4-boolean-normalized-lens-pilot'
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld'/'sprite-dory-Q4_K_M.gguf'
SHA='7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab'
STEPS=2048
POINTS={0,1,2,4,8,16,32,64,128,256,512,1024,2048}
SEED=731046

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()

def atomic_json(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf8')
    for attempt in range(200):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt==199: raise
            time.sleep(.05)

def event(row):
    with (OUT/'training.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(row,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())

def heartbeat(arm,step): atomic_json(Path(os.environ.get('Q4_TRAIN_HEARTBEAT',str(OUT/'heartbeat.json'))),{'arm':arm,'step':step,'unix_time':time.time()})

def run():
    import numpy as np
    import torch
    from torch import nn
    import torch.nn.functional as F
    sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce'/'gguf-py'))
    import gguf
    from gguf.quants import dequantize
    spec=json.loads((OUT/'registration.json').read_text())
    gate=json.loads((ROOT.parent/'outputs/q4-head-gradient/result.json').read_text())
    if gate['forward_gate']!='passed' or gate['surrogate_finite_gate']!='passed': raise ValueError('head engineering gate did not pass')
    if (digest(MODEL)!=SHA or digest(OUT/'fit-captures.jsonl')!=spec['cases_sha256']
            or digest(Path(__file__))!=spec['runner_sha256']
            or digest(ROOT.parent/'outputs/q4-head-gradient/result.json')!=spec['head_gate_sha256']):
        raise ValueError('checkpoint or registered fit captures changed')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device=torch.device('cuda:0')
    rows=[json.loads(s) for s in (OUT/'fit-captures.jsonl').read_text().splitlines()]
    if len(rows)!=spec['captured_rows']: raise ValueError('capture count mismatch')
    sites=spec['sites']; roster=spec['global_semantic_token_roster']
    arrays=[np.asarray([r['state'] for r in rows if r['site']==site],dtype=np.float32) for site in sites]
    centers=np.stack([a.mean(axis=0,dtype=np.float64).astype(np.float32) for a in arrays])
    scales=np.asarray([max(float(np.sqrt(np.mean((a-centers[i])**2))),1e-6) for i,a in enumerate(arrays)],dtype=np.float32)
    grouped={}
    for row in rows:
        key=(row['family'],row['root'],row['start'],row['site'])
        grouped.setdefault(key,[]).append(row)
    pairs=[]
    for key,items in sorted(grouped.items()):
        items=sorted(items,key=lambda r:r['tick'])
        if len(items)!=2 or [x['tick'] for x in items]!=[1,2] or items[0]['transition']!=items[1]['transition']:
            raise ValueError('unmatched semantic tick pair')
        labels=[x['target_token'] for x in items]
        transition=items[0]['transition']
        if sorted(transition)!=list(range(8)) or transition[items[0]['semantic_state']]!=items[1]['semantic_state']:
            raise ValueError('invalid semantic transition')
        if labels!=[roster[x['semantic_state']] for x in items]: raise ValueError('semantic token roster mismatch')
        undo=[transition.index(i) for i in range(8)]
        pairs.append({'family':key[0],'root':key[1],'site':sites.index(key[3]),'labels':labels,'inverse_transition':undo,
                      'x':np.asarray([x['state'] for x in items],dtype=np.float32)})
    if len(pairs)*2!=len(rows) or len({p['root'] for p in pairs})!=spec['roots']: raise ValueError('root count mismatch')
    event({'event':'load_head_started','roots':spec['roots'],'pairs':len(pairs),'device':torch.cuda.get_device_name(0)})
    reader=gguf.GGUFReader(MODEL)
    ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    qweight=ts['output.weight']; vocab=ts['output_scale.weight'].data.shape[0]
    W=torch.empty((vocab,2560),device=device,dtype=torch.float32)
    for start in range(0,vocab,1024):
        end=min(start+1024,vocab)
        W[start:end].copy_(torch.from_numpy(dequantize(qweight.data[start:end],qweight.tensor_type)).to(device))
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32).copy(),device=device)/float(reader.fields['dory.init_std'].contents())
    W.requires_grad_(False); scale.requires_grad_(False)
    def head(h):
        blocks=h.reshape(-1,80,32)
        d=blocks.abs().amax(dim=-1,keepdim=True)/127.0
        ratio=torch.where(d>0,blocks/torch.clamp_min(d,1e-30),torch.zeros_like(blocks))
        quant=torch.sign(ratio)*torch.floor(ratio.abs()+.5)
        q=(quant*d.to(torch.float16).to(torch.float32)).reshape_as(h)
        ste=h+(q-h).detach()  # explicitly an approximate straight-through derivative
        return F.linear(ste,W)*scale
    # The head must independently reproduce a native full-vocabulary receipt on this runtime.
    native=json.loads((ROOT.parent/'outputs/q4-head-gradient/initial-native.jsonl').read_text().splitlines()[0])
    h0=torch.tensor(native['states']['result_norm'],device=device,dtype=torch.float32)[None,:]
    with torch.no_grad(): actual=head(h0)[0].cpu().numpy()
    original=np.asarray(native['full_logits'],dtype=np.float32)
    err=actual.astype(np.float64)-original.astype(np.float64)
    preflight={'max_abs':float(np.abs(err).max()),'rms':float(np.sqrt(np.mean(err*err))),
               'argmax_equal':bool(np.argmax(actual)==np.argmax(original))}
    if preflight['max_abs']>.0001 or preflight['rms']>.00001 or not preflight['argmax_equal']:
        raise ValueError('PyTorch Q8 head replay failed: '+json.dumps(preflight))
    event({'event':'head_replay_pass','metrics':preflight,'cuda_allocated':torch.cuda.memory_allocated()})
    class Lens(nn.Module):
        def __init__(self):
            super().__init__(); self.inp=nn.Linear(2566,32); self.out=nn.Linear(32,2560)
            self.register_buffer('center',torch.as_tensor(centers)); self.register_buffer('scale',torch.as_tensor(scales))
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        def forward(self,x,site):
            o=F.one_hot(site,num_classes=6).float()
            normalized=(x-self.center[site])/self.scale[site,None]
            return x+(0.2/math.sqrt(2560))*torch.tanh(self.out(F.gelu(self.inp(torch.cat((normalized,o),dim=-1)))) )
    def batch(p):
        return (torch.as_tensor(p['x'],device=device),torch.tensor([p['site']]*2,device=device),
                torch.tensor(p['labels'],device=device,dtype=torch.long))
    def kl_loss(logits,pair):
        index=torch.tensor(roster,device=device,dtype=torch.long)
        lp=F.log_softmax(logits.index_select(1,index),dim=-1)
        a0=lp[0,pair['inverse_transition']]; b0=lp[1]
        return .5*((a0.exp()*(a0-b0)).sum()+(b0.exp()*(b0-a0)).sum())
    def metrics(model):
        groups={'by_family':{},'by_root':{},'by_site':{}}
        with torch.no_grad():
            for pair in pairs:
                x,site,y=batch(pair); logits=head(model(x,site)); ce=F.cross_entropy(logits,y,reduction='none')
                mass=F.softmax(logits,dim=-1).gather(1,y[:,None])[:,0]; correct=logits.argmax(dim=-1)==y
                semantic=logits.index_select(1,torch.tensor(roster,device=device)).argmax(dim=-1)
                expected=torch.tensor([roster.index(int(v)) for v in pair['labels']],device=device)
                values=(float(ce.sum()),float(mass.sum()),int(correct.sum()),int((semantic==expected).sum()),float(kl_loss(logits,pair)))
                for group,key in (('by_family',pair['family']),('by_root',pair['root']),('by_site',sites[pair['site']])):
                    item=groups[group].setdefault(key,{'n':0,'pairs':0,'ce':0.,'target_mass':0.,'top1':0,'semantic_top1':0,'consistency_kl':0.})
                    item['n']+=2; item['pairs']+=1; item['ce']+=values[0]; item['target_mass']+=values[1]
                    item['top1']+=values[2]; item['semantic_top1']+=values[3]; item['consistency_kl']+=values[4]
        for group in groups.values():
            for item in group.values():
                item['mean_ce']=item.pop('ce')/item['n']; item['mean_target_mass']=item.pop('target_mass')/item['n']
                item['mean_consistency_kl']=item.pop('consistency_kl')/item['pairs']
        return groups
    schedule=np.random.default_rng(SEED+1).integers(0,len(pairs),size=STEPS)
    for arm in ('forward','reversible'):
        final=OUT/(arm+'-final.json')
        if final.exists(): continue
        torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
        model=Lens().to(device); opt=torch.optim.Adam(model.parameters(),lr=.001)
        checkpoints=sorted(OUT.glob(arm+'-step-*.pt'))
        start=0
        if checkpoints:
            saved=torch.load(checkpoints[-1],map_location=device,weights_only=False)
            model.load_state_dict(saved['model']); opt.load_state_dict(saved['optimizer']); start=int(saved['step'])
            event({'event':'resume','arm':arm,'step':start})
        def save(step):
            path=OUT/(f'{arm}-step-{step:04d}.pt'); tmp=path.with_suffix('.tmp')
            torch.save({'arm':arm,'step':step,'model':model.state_dict(),'optimizer':opt.state_dict(),
                        'seed':SEED,'capture_sha256':spec['cases_sha256']},tmp); tmp.replace(path)
            heartbeat(arm,step)
        if start==0:
            save(0); event({'event':'fit_metrics','arm':arm,'step':0,'scope':'in_sample_only','metrics':metrics(model)})
        for step in range(start+1,STEPS+1):
            pair=pairs[int(schedule[step-1])]; x,site,y=batch(pair)
            opt.zero_grad(set_to_none=True); logits=head(model(x,site)); ce=F.cross_entropy(logits,y)
            kl=kl_loss(logits,pair); loss=ce+(0.1*kl if arm=='reversible' else 0.0)
            if not torch.isfinite(loss): raise ValueError('nonfinite loss')
            loss.backward(); gn=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0))
            if not math.isfinite(gn): raise ValueError('nonfinite gradient')
            opt.step()
            if step in POINTS: save(step)
            if step%32==0:
                heartbeat(arm,step); event({'event':'step','arm':arm,'step':step,'loss':float(loss.detach()),'ce':float(ce.detach()),
                                           'semantic_transport_kl':float(kl.detach()),'gradient_norm_before_clip':gn})
            if step in (512,1024,2048):
                event({'event':'fit_metrics','arm':arm,'step':step,'scope':'in_sample_only','metrics':metrics(model)})
        final_metrics=metrics(model)
        atomic_json(final,{'arm':arm,'steps':STEPS,'scope':'in_sample_only','metrics':final_metrics,
                           'checkpoint_sha256':digest(OUT/(f'{arm}-step-{STEPS:04d}.pt'))})
        event({'event':'arm_complete','arm':arm,'steps':STEPS})
    atomic_json(OUT/'summary.json',{'status':'completed_in_sample_engineering_fit','arms':['forward','reversible'],
       'roots':spec['roots'],'families':spec['roots_by_family'],'steps_per_arm':STEPS,
       'scope':'Simplified Boolean-affine training captures; no held-out, native end-to-end gradient, BF16 transfer or causal claim.'})
    event({'event':'complete','status':'completed_in_sample_engineering_fit'})

if __name__=='__main__': run()
