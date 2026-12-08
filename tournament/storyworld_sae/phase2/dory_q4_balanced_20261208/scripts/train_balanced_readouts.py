"""Train registered shared/separate/sham activation probes on CPU Q4 captures."""
from collections import Counter,defaultdict
import hashlib,json,math,os,re,sys,time
from pathlib import Path
from uuid import uuid4
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

OUT=Path('/mnt/d/Codex/q4-balanced-boolean-agn02-20261208')
FAMILIES=('Boolean-4bit','AGN-02')
torch.set_num_threads(2)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def atomic(p,obj):
    q=p.with_name(p.name+'.'+uuid4().hex+'.tmp');q.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    for i in range(100):
        try:q.replace(p);return
        except PermissionError:
            if i==99:raise
            time.sleep(.05)
def heartbeat(arm,step):
    atomic(Path(os.environ['Q4_CAPTURE_HEARTBEAT']),{'phase':'train','arm':arm,'step':step,'unix_time':time.time()})
def features(prompt):
    words=re.findall(r'[a-z0-9_]+',prompt.lower())
    parts=['w:'+x for x in words]+['b:'+a+'|'+b for a,b in zip(words,words[1:])]
    out=np.zeros(512,dtype=np.float32)
    for text in parts:
        i=int.from_bytes(hashlib.blake2s(text.encode(),digest_size=4).digest(),'little')%512
        out[i]+=1
    return out/max(1,len(parts))**.5
class Shared(nn.Module):
    def __init__(self):
        super().__init__();self.input=nn.Linear(2566,16);self.head=nn.ModuleList([nn.Linear(16,2) for _ in FAMILIES])
    def forward(self,x,f):
        z=F.gelu(self.input(x));return torch.stack([m(z) for m in self.head],dim=1)[torch.arange(len(x)),f]
class Separate(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.ModuleList([nn.Sequential(nn.Linear(2566,8),nn.GELU(),nn.Linear(8,2)) for _ in FAMILIES])
    def forward(self,x,f):return torch.stack([m(x) for m in self.net],dim=1)[torch.arange(len(x)),f]
class Prompt(nn.Module):
    def __init__(self):
        super().__init__();self.net=nn.ModuleList([nn.Linear(512,2) for _ in FAMILIES])
    def forward(self,x,f):return torch.stack([m(x) for m in self.net],dim=1)[torch.arange(len(x)),f]

def main():
    plan=json.loads((OUT/'readout-plan.json').read_text());registration=json.loads((OUT/'registration.json').read_text())
    cap=json.loads((OUT/'capture-result.json').read_text())
    if cap['status']!='complete' or sha(OUT/'native.jsonl')!=cap['native_sha256'] or sha(OUT/'registration.json')!=plan['source_registration_sha256'] or sha(OUT/'cases.jsonl')!=registration['cases_sha256']:
        raise ValueError('registered captures or cases changed')
    binding={'training_runner_sha256':sha(Path(__file__)),'training_plan_sha256':sha(OUT/'readout-plan.json'),
             'capture_result_sha256':sha(OUT/'capture-result.json'),'native_sha256':cap['native_sha256'],
             'scope':'Observational direct probes; gradients do not pass through native Q4 model or head.'}
    bp=OUT/'training-binding.json'
    if bp.exists():
        if json.loads(bp.read_text())!=binding:raise ValueError('training input or code binding changed')
    else:atomic(bp,binding)
    cases=[json.loads(s) for s in (OUT/'cases.jsonl').read_text().splitlines()]
    native=[json.loads(s) for s in (OUT/'native.jsonl').read_text().splitlines()]
    if [c['id'] for c in cases]!=[r['id'] for r in native] or len(cases)!=96:raise ValueError('capture roster mismatch')
    rows=[];sites=plan['sites'];token_roster=None
    for case,rec in zip(cases,native):
        ids=[rec['options'][k]['token'] for k in ('A','B')]
        if token_roster is None:token_roster=ids
        if ids!=token_roster:raise ValueError('answer-token roster changed')
        raw=np.array([rec['options'][k]['logit'] for k in ('A','B')],dtype=np.float32)
        for site in sites:
            rows.append({'family':case['family'],'root':case['root'],'id':case['id'],'split':case['split'],
                         'site':site,'target':ord(case['target_code'])-65,'option_order':case['option_order'],
                         'state':rec['states'][site],'raw_logits':raw,'prompt_features':features(case['prompt'])})
    train=[i for i,r in enumerate(rows) if r['split']=='train'];dev=[i for i,r in enumerate(rows) if r['split']=='development']
    if len(train)!=384 or len(dev)!=192:raise ValueError('unexpected split size')
    states=np.asarray([r['state'] for r in rows],dtype=np.float32);site_id=np.asarray([sites.index(r['site']) for r in rows]);fam=np.asarray([FAMILIES.index(r['family']) for r in rows])
    centers=[];scales=[]
    for i in range(len(sites)):
        x=states[[j for j in train if site_id[j]==i]];center=x.mean(0);scale=float(np.sqrt(np.mean((x-center)**2)))
        if not math.isfinite(scale) or scale<1e-6:raise ValueError('unstable training normalization')
        centers.append(center);scales.append(scale)
    z=(states-np.asarray(centers,dtype=np.float32)[site_id])/np.asarray(scales,dtype=np.float32)[site_id,None]
    X=torch.tensor(np.concatenate([z,np.eye(6,dtype=np.float32)[site_id]],axis=1));P=torch.tensor(np.asarray([r['prompt_features'] for r in rows]));G=torch.tensor(fam,dtype=torch.long)
    Y=torch.tensor([r['target'] for r in rows],dtype=torch.long)
    shuffled=Y.clone()
    for i,r in enumerate(rows):
        if r['split']=='train' and r['root'] in plan['sham_flip_roots'][r['family']]:shuffled[i]=1-shuffled[i]
    byfam=[[j for j in train if fam[j]==i] for i in range(2)]
    assert all(len(v)==192 for v in byfam)
    rng=np.random.default_rng(plan['seed']); schedule=np.stack([rng.choice(v,size=(plan['steps'],plan['batch_per_family']),replace=True) for v in byfam],axis=1).reshape(plan['steps'],-1)
    arms=('shared_true','shared_sham','separate_true','separate_sham','prompt_only','prompt_only_sham')
    results={};model_counts={};checkpoints={}
    for arm in arms:
        torch.manual_seed(plan['seed']);model=Prompt() if arm.startswith('prompt') else Shared() if arm.startswith('shared') else Separate()
        model_counts[arm]=sum(p.numel() for p in model.parameters())
        optimizer=torch.optim.Adam(model.parameters(),lr=plan['learning_rate']);start=0
        ck=OUT/f'readout-{arm}.pt'
        if ck.exists():
            saved=torch.load(ck,map_location='cpu',weights_only=False)
            if saved['binding_sha256']!=sha(bp) or saved['arm']!=arm:raise ValueError('checkpoint does not match plan')
            model.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);start=saved['step']
        source=P if arm.startswith('prompt') else X;labels=shuffled if arm.endswith('sham') else Y
        heartbeat(arm,start)
        for step in range(start+1,plan['steps']+1):
            idx=torch.as_tensor(schedule[step-1],dtype=torch.long);optimizer.zero_grad(set_to_none=True)
            logits=model(source[idx],G[idx]);loss=F.cross_entropy(logits,labels[idx]);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),plan['gradient_clip']);optimizer.step()
            if step%plan['checkpoint_interval']==0 or step==plan['steps']:
                tmp=ck.with_name(ck.name+'.tmp');torch.save({'arm':arm,'step':step,'binding_sha256':sha(bp),
                    'model':model.state_dict(),'optimizer':optimizer.state_dict()},tmp);tmp.replace(ck)
                heartbeat(arm,step);print(json.dumps({'arm':arm,'step':step,'loss':float(loss)}),flush=True)
        with torch.no_grad():results[arm]=model(source[dev],G[dev]).numpy()
        checkpoints[arm]=sha(ck)
    results['raw']=np.stack([rows[i]['raw_logits'] for i in dev])
    # Ties are broken as A; the balanced construction makes this 50% per root.
    results['majority']=np.tile(np.array([0.,-1e-7],dtype=np.float32),(len(dev),1))
    groups={};allrows=[]
    for arm,logits in results.items():
        shifted=logits-logits.max(axis=1,keepdims=True);p=np.exp(shifted);p/=p.sum(axis=1,keepdims=True)
        buckets=defaultdict(list)
        for k,index in enumerate(dev):
            item=rows[index];prediction=int(np.argmax(logits[k]));target=item['target']
            record={'arm':arm,'family':item['family'],'root':item['root'],'id':item['id'],'site':item['site'],
                    'option_order':item['option_order'],'target':target,'prediction':prediction,
                    'semantic_prediction':item['option_order'][prediction],
                    'correct':int(prediction==target),'log_loss':float(-np.log(max(float(p[k,target]),1e-30)))}
            buckets[(item['family'],item['root'])].append(record);allrows.append(record)
        family_summary={}
        for family in FAMILIES:
            roots=[v for (f,_),v in buckets.items() if f==family]
            paired=defaultdict(list)
            for rr in roots:
                for z in rr:
                    _,member,perm=z['id'].rsplit(':',2)
                    paired[(z['root'],member,z['site'])].append(z)
            assert all(len(v)==2 for v in paired.values())
            family_summary[family]={'roots':len(roots),'equal_root_accuracy':float(np.mean([np.mean([z['correct'] for z in rr]) for rr in roots])),
              'equal_root_log_loss':float(np.mean([np.mean([z['log_loss'] for z in rr]) for rr in roots])),
              'semantic_option_order_consistency':float(np.mean([v[0]['semantic_prediction']==v[1]['semantic_prediction'] for v in paired.values()])),
              'both_orders_correct':float(np.mean([all(z['correct'] for z in v) for v in paired.values()]))}
        groups[arm]={'by_family':family_summary,'equal_root_accuracy':float(np.mean([np.mean([z['correct'] for z in rr]) for rr in buckets.values()])),
                     'by_root':[{'family':f,'root':root,'accuracy':float(np.mean([z['correct'] for z in rr])),
                                 'log_loss':float(np.mean([z['log_loss'] for z in rr]))} for (f,root),rr in sorted(buckets.items())]}
    scores=OUT/'readout-scores.jsonl'
    if scores.exists():raise FileExistsError('scores already exist')
    with scores.open('x',encoding='utf8',newline='\n') as f:
        for row in allrows:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    report={'status':'complete','scope':'Development-only observational A/B readout; no native Q4 head gradient or causal claim.',
            'train_roots':16,'development_roots':8,'train_site_rows':len(train),'development_site_rows':len(dev),
            'answer_token_ids':token_roster,'families':list(FAMILIES),'steps':plan['steps'],'arms':groups,
            'trainable_parameters':model_counts,'checkpoint_sha256':checkpoints,
            'normalization':{'scales':scales,'source':'training rows only'},'scores_sha256':sha(scores),
            'training_binding_sha256':sha(bp),'limitations':'Small synthetic root set; repeated sites and prompt variants within root; A/B conditional score only. Development split is selection-exposed after inspection.'}
    atomic(OUT/'readout-result.json',report)
    print(json.dumps({'status':'complete','accuracy':{k:v['equal_root_accuracy'] for k,v in groups.items()}}),flush=True)
if __name__=='__main__':main()
