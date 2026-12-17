"""Run the registered matched-budget cross-family adaptation diagnostic."""
from collections import defaultdict
import hashlib,json,os,time
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

OUT=Path('/mnt/d/Codex/q4-balanced-boolean-agn02-20261208')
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
def heartbeat(name,step):atomic(Path(os.environ['Q4_CAPTURE_HEARTBEAT']),{'phase':'transfer','arm':name,'step':step,'unix_time':time.time()})
class Probe(nn.Module):
    def __init__(self):
        super().__init__();self.trunk=nn.Linear(2566,16);self.head=nn.Linear(16,2)
    def forward(self,x):return self.head(F.gelu(self.trunk(x)))
def main():
    p=json.loads((OUT/'transfer-plan.json').read_text());reg=json.loads((OUT/'registration.json').read_text());readplan=json.loads((OUT/'readout-plan.json').read_text());cap=json.loads((OUT/'capture-result.json').read_text())
    if sha(OUT/'registration.json')!=p['source_registration_sha256'] or sha(OUT/'readout-plan.json')!=p['readout_plan_sha256'] or sha(OUT/'native.jsonl')!=cap['native_sha256'] or sha(OUT/'cases.jsonl')!=reg['cases_sha256']:
        raise ValueError('transfer source or plan changed')
    binding={'runner_sha256':sha(Path(__file__)),'plan_sha256':sha(OUT/'transfer-plan.json'),'capture_sha256':sha(OUT/'capture-result.json')}
    bp=OUT/'transfer-binding.json'
    if bp.exists():
        if json.loads(bp.read_text())!=binding:raise ValueError('transfer binding changed')
    else:atomic(bp,binding)
    cases=[json.loads(x) for x in (OUT/'cases.jsonl').read_text().splitlines()];native=[json.loads(x) for x in (OUT/'native.jsonl').read_text().splitlines()]
    if len(cases)!=96 or [x['id'] for x in cases]!=[x['id'] for x in native]:raise ValueError('capture roster invalid')
    rows=[];sites=readplan['sites']
    for case,rec in zip(cases,native):
        for site in sites:rows.append({'family':case['family'],'root':case['root'],'split':case['split'],
          'id':case['id'],'site':site,'label':ord(case['target_code'])-65,'x':rec['states'][site]})
    states=np.asarray([r['x'] for r in rows],dtype=np.float32);sid=np.asarray([sites.index(r['site']) for r in rows]);labels=torch.tensor([r['label'] for r in rows],dtype=torch.long)
    all_scores=[];result={}
    for source,target in (('Boolean-4bit','AGN-02'),('AGN-02','Boolean-4bit')):
        name=('boolean_to_agn' if target=='AGN-02' else 'agn_to_boolean')
        src=[i for i,r in enumerate(rows) if r['family']==source and r['split']=='train']
        support=[i for i,r in enumerate(rows) if r['family']==target and r['root'] in p['target_support_roots'][target]]
        dev=[i for i,r in enumerate(rows) if r['family']==target and r['split']=='development']
        if (len(src),len(support),len(dev))!=(192,96,96):raise ValueError('transfer row counts differ from plan')
        centers=[];scales=[]
        for site in range(6):
            x=states[[i for i in src+support if sid[i]==site]];center=x.mean(0);scale=float(np.sqrt(np.mean((x-center)**2)))
            if not np.isfinite(scale) or scale<1e-6:raise ValueError('unstable normalization')
            centers.append(center);scales.append(scale)
        z=(states-np.asarray(centers,dtype=np.float32)[sid])/np.asarray(scales,dtype=np.float32)[sid,None]
        X=torch.tensor(np.concatenate([z,np.eye(6,dtype=np.float32)[sid]],axis=1))
        sham=labels.clone()
        for i in src:
            if rows[i]['root'] in readplan['sham_flip_roots'][source]:sham[i]=1-sham[i]
        def fit(model,indices,y,steps,tag,offset):
            opt=torch.optim.Adam(model.parameters(),lr=p['learning_rate']);start=0;ck=OUT/f'transfer-{name}-{tag}.pt'
            if ck.exists():
                saved=torch.load(ck,map_location='cpu',weights_only=False)
                if saved['binding_sha256']!=sha(bp) or saved['tag']!=tag:raise ValueError('transfer checkpoint mismatch')
                model.load_state_dict(saved['model']);opt.load_state_dict(saved['optimizer']);start=saved['step']
            schedule=np.random.default_rng(p['seed']+offset).choice(indices,size=(steps,p['batch']),replace=True)
            heartbeat(name+'-'+tag,start)
            for step in range(start+1,steps+1):
                batch=torch.as_tensor(schedule[step-1],dtype=torch.long);opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(model(X[batch]),y[batch]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),p['gradient_clip']);opt.step()
                if step%p['checkpoint_interval']==0 or step==steps:
                    tmp=ck.with_name(ck.name+'.tmp');torch.save({'tag':tag,'step':step,'binding_sha256':sha(bp),'model':model.state_dict(),'optimizer':opt.state_dict()},tmp);tmp.replace(ck)
                    heartbeat(name+'-'+tag,step);print(json.dumps({'direction':name,'stage':tag,'step':step,'loss':float(loss)}),flush=True)
            return sha(ck)
        direction_results={}
        for arm in p['arms']:
            torch.manual_seed(p['seed']);model=Probe();source_ck=None
            if arm!='target_only':source_ck=fit(model,src,sham if arm=='source_sham' else labels,p['pretrain_steps'],arm+'-source',0)
            torch.manual_seed(p['seed']+1000);model.head.reset_parameters()
            target_ck=fit(model,support,labels,p['adapt_steps'],arm+'-target',1)
            with torch.no_grad():
                logits=model(X[dev]);probs=torch.softmax(logits,dim=1).numpy();pred=logits.argmax(dim=1).numpy()
            groups=defaultdict(list)
            for j,i in enumerate(dev):
                r=rows[i];record={'direction':name,'arm':arm,'family':target,'root':r['root'],'id':r['id'],
                   'site':r['site'],'target':r['label'],'prediction':int(pred[j]),'correct':int(pred[j]==r['label']),
                   'target_mass':float(probs[j,r['label']])}
                all_scores.append(record);groups[r['root']].append(record)
            direction_results[arm]={'equal_root_accuracy':float(np.mean([np.mean([r['correct'] for r in values]) for values in groups.values()])),
                                    'by_root':[{'root':root,'accuracy':float(np.mean([r['correct'] for r in values]))} for root,values in sorted(groups.items())],
                                    'source_checkpoint_sha256':source_ck,'target_checkpoint_sha256':target_ck}
        result[name]={'source_family':source,'target_family':target,'source_roots':8,'target_support_roots':4,'development_roots':4,'arms':direction_results}
    scores=OUT/'transfer-scores.jsonl'
    if scores.exists():raise FileExistsError('transfer scores already exist')
    with scores.open('x',encoding='utf8',newline='\n') as f:
        for row in all_scores:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    atomic(OUT/'transfer-result.json',{'status':'complete','directions':result,'scores_sha256':sha(scores),'binding_sha256':sha(bp),
        'scope':'Development-only; matched target data/updates, extra source pretraining for transfer arms; no zero-shot, causal or confirmation claim.'})
    print(json.dumps({'status':'complete','accuracy':{k:{a:v['equal_root_accuracy'] for a,v in d['arms'].items()} for k,d in result.items()}}),flush=True)
if __name__=='__main__':main()
