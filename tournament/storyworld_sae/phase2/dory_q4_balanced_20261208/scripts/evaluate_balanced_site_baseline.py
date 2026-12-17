"""Post-hoc fixed A/B raw-head baseline on the same Q4 intermediate sites."""
from collections import defaultdict
import hashlib,json,os,sys,time
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
import torch.nn.functional as F

ROOT=Path('/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p')
OUT=Path('/mnt/d/Codex/q4-balanced-boolean-agn02-20261208')
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld/sprite-dory-Q4_K_M.gguf'
torch.set_num_threads(2)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def atomic(p,obj):
    tmp=p.with_name(p.name+'.'+uuid4().hex+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    for i in range(100):
        try:tmp.replace(p);return
        except PermissionError:
            if i==99:raise
            time.sleep(.05)
def heartbeat(n):atomic(Path(os.environ['Q4_CAPTURE_HEARTBEAT']),{'phase':'site_baseline','completed':n,'unix_time':time.time()})
def lines(p):return [json.loads(s) for s in p.read_text().splitlines()]
def main():
    reg=json.loads((OUT/'registration.json').read_text());cap=json.loads((OUT/'capture-result.json').read_text());df=json.loads((OUT/'df-result.json').read_text());prior=json.loads((OUT/'df-head-parity.json').read_text());plan=json.loads((OUT/'readout-plan.json').read_text())
    if prior['status']!='passed' or sha(OUT/'native.jsonl')!=cap['native_sha256'] or sha(MODEL)!=reg['model_sha256'] or sha(OUT/'cases.jsonl')!=reg['cases_sha256']:
        raise ValueError('model, capture or prior head gate changed')
    cases=lines(OUT/'cases.jsonl');native=lines(OUT/'native.jsonl');checks=lines(OUT/'df-native.jsonl')
    if [x['id'] for x in cases]!=[x['id'] for x in native] or len(checks)!=3:raise ValueError('roster mismatch')
    token_ids=[native[0]['options'][k]['token'] for k in ('A','B')]
    if any([r['options'][k]['token'] for k in ('A','B')]!=token_ids for r in native):raise ValueError('token roster changed')
    sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/gguf-py'))
    import gguf
    from gguf.quants import dequantize
    reader=gguf.GGUFReader(MODEL);ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    W=torch.from_numpy(dequantize(ts['output.weight'].data[np.asarray(token_ids)],ts['output.weight'].tensor_type).copy())
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32).copy())[token_ids]/float(reader.fields['dory.init_std'].contents())
    def head(x):
        b=x.reshape(-1,10,256);i=b.abs().argmax(2,keepdim=True);signed=b.gather(2,i)
        inv=torch.where(signed!=0,-127./signed,torch.zeros_like(signed));q=torch.round(b*inv).clamp(max=127)
        d=torch.where(inv!=0,1./inv,torch.zeros_like(inv));return F.linear((q*d).reshape_as(x),W)*scale
    errors=[]
    with torch.inference_mode():
        for i,r in enumerate(checks):
            x=torch.tensor(r['states']['result_norm'],dtype=torch.float32)[None,:]
            actual=head(x)[0].numpy();native_values=np.asarray(r['full_logits'],dtype=np.float32)[token_ids]
            error=float(np.max(np.abs(actual-native_values)));errors.append(error);heartbeat(i+1)
    if max(errors)>1e-4:raise ValueError('selected-token native parity failed')
    records=[]
    with torch.inference_mode():
        for c,r in zip(cases,native):
            if c['split']!='development':continue
            x=torch.tensor([r['states'][site] for site in plan['sites']],dtype=torch.float32)
            logits=head(x).numpy()
            for j,site in enumerate(plan['sites']):
                target=ord(c['target_code'])-65;pred=int(np.argmax(logits[j]))
                records.append({'family':c['family'],'root':c['root'],'id':c['id'],'site':site,'target':target,
                                'prediction':pred,'correct':int(pred==target),'logits':[float(v) for v in logits[j]]})
            heartbeat(3+len(records)//6)
    grouped=defaultdict(list)
    for r in records:grouped[(r['family'],r['root'])].append(r['correct'])
    if len(records)!=192 or len(grouped)!=8 or any(len(v)!=24 for v in grouped.values()):raise ValueError('development roster invalid')
    byfamily={f:{'roots':sum(k[0]==f for k in grouped),'accuracy':float(np.mean([np.mean(v) for k,v in grouped.items() if k[0]==f]))} for f in plan['families']}
    byroot=[{'family':f,'root':r,'accuracy':float(np.mean(v))} for (f,r),v in sorted(grouped.items())]
    scorepath=OUT/'site-baseline-scores.jsonl'
    if scorepath.exists():raise FileExistsError(scorepath)
    with scorepath.open('x',encoding='utf8',newline='\n') as f:
        for r in records:f.write(json.dumps(r,separators=(',',':'))+'\n')
    out={'status':'complete','equal_root_accuracy':float(np.mean([np.mean(v) for v in grouped.values()])),
         'by_family':byfamily,'by_root':byroot,'native_selected_logit_max_error':max(errors),
         'scores_sha256':sha(scorepath),'df_result_sha256':sha(OUT/'df-result.json'),'runner_sha256':sha(Path(__file__)),
         'scope':'Post-hoc descriptive raw CPU Q8_K head applied to the same intermediate sites, conditional on fixed A/B roster; no causal, free-generation or confirmation claim.'}
    atomic(OUT/'site-baseline-result.json',out);print(json.dumps({'status':'complete','accuracy':out['equal_root_accuracy'],'by_family':byfamily}),flush=True)
if __name__=='__main__':main()
