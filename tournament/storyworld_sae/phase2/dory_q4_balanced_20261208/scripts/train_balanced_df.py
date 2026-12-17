"""Run preregistered, gated derivative-free Q4-head residual lens pilot."""
from collections import defaultdict
import hashlib,json,math,os,sys,time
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
def atomic(path,obj):
    tmp=path.with_name(path.name+'.'+uuid4().hex+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    for i in range(100):
        try:tmp.replace(path);return
        except PermissionError:
            if i==99:raise
            time.sleep(.05)
def heartbeat(phase,arm,step):
    atomic(Path(os.environ['Q4_CAPTURE_HEARTBEAT']),{'phase':phase,'arm':arm,'step':step,'unix_time':time.time()})
def rows(path):return [json.loads(s) for s in path.read_text().splitlines()]
def main():
    plan=json.loads((OUT/'df-plan.json').read_text());readplan=json.loads((OUT/'readout-plan.json').read_text())
    reg=json.loads((OUT/'registration.json').read_text());cap=json.loads((OUT/'capture-result.json').read_text())
    probe=json.loads((OUT/'df-native-capture-result.json').read_text())
    prior=json.loads((ROOT/'outputs/q4-extra-site-gradient/result.json').read_text())
    if prior['surrogate_finite_gate']!='failed' or sha(MODEL)!=reg['model_sha256'] or sha(OUT/'native.jsonl')!=cap['native_sha256'] or sha(OUT/'df-native.jsonl')!=probe['native_sha256'] or sha(OUT/'df-plan.json')!=probe['plan_sha256'] or sha(OUT/'readout-plan.json')!=plan['readout_plan_sha256']:
        raise ValueError('registered model, plan, capture or failed-gradient provenance changed')
    cases=rows(OUT/'cases.jsonl');native=rows(OUT/'native.jsonl');natives=rows(OUT/'df-native.jsonl')
    if len(cases)!=96 or [c['id'] for c in cases]!=[r['id'] for r in native] or len(natives)!=3:raise ValueError('case or parity roster mismatch')
    sites=readplan['sites'];families=readplan['families'];token_ids=[native[0]['options'][x]['token'] for x in ('A','B')]
    if any([r['options'][x]['token'] for x in ('A','B')]!=token_ids for r in native):raise ValueError('answer token IDs differ')
    samples=[]
    for c,r in zip(cases,native):
        for site in sites:samples.append({'family':c['family'],'root':c['root'],'id':c['id'],'split':c['split'],
            'target':ord(c['target_code'])-65,'site':site,'x':np.asarray(r['states'][site],dtype=np.float32)})
    train=[r for r in samples if r['split']=='train'];dev=[r for r in samples if r['split']=='development']
    if len(train)!=384 or len(dev)!=192:raise ValueError('split cardinality changed')
    lookup={(r['id'],r['site']):r for r in train}
    sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/gguf-py'))
    import gguf
    from gguf.quants import dequantize
    heartbeat('load_head','both',0)
    reader=gguf.GGUFReader(MODEL);ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    qt=ts['output.weight'];n=ts['output_scale.weight'].data.shape[0];W=torch.empty((n,2560),dtype=torch.float32)
    for start in range(0,n,1024):
        end=min(start+1024,n);W[start:end].copy_(torch.from_numpy(dequantize(qt.data[start:end],qt.tensor_type)))
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32).copy())/float(reader.fields['dory.init_std'].contents())
    idx=torch.tensor(token_ids,dtype=torch.long);selectedW=W.index_select(0,idx);selectedscale=scale.index_select(0,idx)
    directions=selectedW*selectedscale[:,None];directions=directions/torch.clamp_min(directions.norm(dim=1,keepdim=True),1e-12)
    def quantize(h):
        b=h.reshape(-1,10,256);i=b.abs().argmax(dim=2,keepdim=True);signed=b.gather(2,i)
        inv=torch.where(signed!=0,-127./signed,torch.zeros_like(signed));q=torch.round(b*inv).clamp(max=127)
        d=torch.where(inv!=0,1./inv,torch.zeros_like(inv));return (q*d).reshape_as(h)
    def head(h):return F.linear(quantize(h),W)*scale
    def features(x,site,family):
        selected=F.linear(quantize(x),selectedW)*selectedscale
        return torch.cat((torch.tanh(selected[0]/8.),F.one_hot(torch.tensor(site),6).float(),
                          F.one_hot(torch.tensor(family),2).float(),torch.ones(1)))
    def lens(x,feat,theta):
        raw=torch.tanh(theta@feat)@directions
        delta=plan['displacement_bound']*raw/torch.clamp_min(raw.norm(),1.)
        return x+delta[None,:],delta
    parity=[]
    with torch.inference_mode():
        for i,(selection,record) in enumerate(zip(plan['selection'],natives)):
            sample=lookup[(selection['id'],selection['site'])];x=torch.from_numpy(sample['x'])[None,:]
            if not np.array_equal(np.asarray(record['states']['result_norm'],dtype=np.float32),sample['x']):raise ValueError('parity state mismatch')
            actual=head(x)[0].numpy();ref=np.asarray(record['full_logits'],dtype=np.float32);err=actual.astype(np.float64)-ref
            mx=float(np.abs(err).max());rms=float(np.sqrt(np.mean(err*err)));argmax=bool(np.argmax(actual)==np.argmax(ref))
            parity.append({'id':selection['id'],'site':selection['site'],'max_abs':mx,'rms':rms,'argmax_equal':argmax,
                           'passed':mx<=1e-4 and rms<=1e-5 and argmax})
            heartbeat('head_replay','both',i+1)
    parity_result={'status':'passed' if all(x['passed'] for x in parity) else 'failed','states':parity,'plan_sha256':sha(OUT/'df-plan.json'),
                   'scope':'Native CPU Q8_K full-vocabulary replay on three preregistered training-site states.'}
    if not (OUT/'df-head-parity.json').exists():atomic(OUT/'df-head-parity.json',parity_result)
    if parity_result['status']!='passed':print(json.dumps(parity_result),flush=True);return
    rng=np.random.default_rng(plan['seed']);feas=[];theta0=torch.zeros((2,11),dtype=torch.float32)
    with torch.inference_mode():
        for i,sel in enumerate(plan['selection']):
            r=lookup[(sel['id'],sel['site'])];x=torch.from_numpy(r['x'])[None,:]
            feat=features(x,sites.index(r['site']),families.index(r['family']));y=torch.tensor([token_ids[r['target']]])
            base=float(F.cross_entropy(head(lens(x,feat,theta0)[0]),y));repeat=float(F.cross_entropy(head(lens(x,feat,theta0)[0]),y))
            values=[]
            for _ in range(8):
                direction=torch.from_numpy(rng.choice(np.array([-1.,1.],dtype=np.float32),size=(2,11)))
                for sign in (-1,1):values.append(float(F.cross_entropy(head(lens(x,feat,sign*plan['epsilon']*direction)[0]),y)))
            feas.append({'id':r['id'],'site':r['site'],'base_loss':base,'best_loss':min(values),'improvement':base-min(values),'repeat_difference':abs(base-repeat),'candidate_losses':values})
            heartbeat('feasibility','both',i+1)
    passed=all(x['repeat_difference']<=1e-7 for x in feas) and sum(x['improvement']>=1e-4 for x in feas)>=2
    feasibility={'status':'passed' if passed else 'failed','states':feas,'parity_sha256':sha(OUT/'df-head-parity.json'),
                 'scope':'Training-only fixed-direction feasibility; not evidence of generalization.'}
    if not (OUT/'df-feasibility.json').exists():atomic(OUT/'df-feasibility.json',feasibility)
    if not passed:print(json.dumps({'status':'feasibility_failed'}),flush=True);return
    binding={'runner_sha256':sha(Path(__file__)),'df_plan_sha256':sha(OUT/'df-plan.json'),
             'readout_plan_sha256':sha(OUT/'readout-plan.json'),'capture_sha256':sha(OUT/'capture-result.json'),
             'parity_sha256':sha(OUT/'df-head-parity.json'),'feasibility_sha256':sha(OUT/'df-feasibility.json')}
    bp=OUT/'df-training-binding.json'
    if bp.exists():
        if json.loads(bp.read_text())!=binding:raise ValueError('training binding changed')
    else:atomic(bp,binding)
    train_features=[]
    with torch.inference_mode():
        for r in train:
            x=torch.from_numpy(r['x'])[None,:];train_features.append(features(x,sites.index(r['site']),families.index(r['family'])))
    rng=np.random.default_rng(plan['seed']);schedule=rng.integers(0,len(train),size=plan['steps']);perturb=rng.choice(np.array([-1.,1.],dtype=np.float32),size=(plan['steps'],2,11))
    results={};bound={}
    for arm in ('forward','sham'):
        theta=torch.zeros((2,11));m=torch.zeros_like(theta);v=torch.zeros_like(theta);start=0;ck=OUT/f'df-{arm}.pt'
        if ck.exists():
            saved=torch.load(ck,map_location='cpu',weights_only=False)
            if saved['binding_sha256']!=sha(bp) or saved['arm']!=arm:raise ValueError('checkpoint mismatch')
            theta,m,v,start=saved['theta'],saved['m'],saved['v'],saved['step']
        heartbeat('df_train',arm,start)
        with torch.inference_mode():
            for step in range(start+1,plan['steps']+1):
                i=int(schedule[step-1]);r=train[i];label=r['target']
                if arm=='sham' and r['root'] in readplan['sham_flip_roots'][r['family']]:label=1-label
                x=torch.from_numpy(r['x'])[None,:];feat=train_features[i];y=torch.tensor([token_ids[label]]);direction=torch.from_numpy(perturb[step-1])
                plus=F.cross_entropy(head(lens(x,feat,theta+plan['epsilon']*direction)[0]),y)
                minus=F.cross_entropy(head(lens(x,feat,theta-plan['epsilon']*direction)[0]),y)
                g=((plus-minus)/(2*plan['epsilon']))*direction;g=g/torch.clamp_min(g.norm(),1.)
                m=.9*m+.1*g;v=.999*v+.001*g*g
                theta=(theta-plan['learning_rate']*(m/(1-.9**step))/(torch.sqrt(v/(1-.999**step))+1e-8)).clamp(-.5,.5)
                if step%plan['checkpoint_interval']==0 or step==plan['steps']:
                    tmp=ck.with_name(ck.name+'.tmp');torch.save({'arm':arm,'step':step,'theta':theta,'m':m,'v':v,'binding_sha256':sha(bp)},tmp);tmp.replace(ck)
                    heartbeat('df_train',arm,step);print(json.dumps({'arm':arm,'step':step,'plus_loss':float(plus),'minus_loss':float(minus)}),flush=True)
            train_maxnorm=0.
            for r,feat in zip(train,train_features):
                x=torch.from_numpy(r['x'])[None,:]
                train_maxnorm=max(train_maxnorm,float(lens(x,feat,theta)[1].norm()))
            scored=[];maxnorm=0.
            for i,r in enumerate(dev):
                x=torch.from_numpy(r['x'])[None,:];feat=features(x,sites.index(r['site']),families.index(r['family']));y=token_ids[r['target']]
                shifted,delta=lens(x,feat,theta);maxnorm=max(maxnorm,float(delta.norm()));logits=head(shifted)[0];choice=logits.index_select(0,idx)
                scored.append({'family':r['family'],'root':r['root'],'id':r['id'],'site':r['site'],'target':r['target'],
                    'conditional_top1':int(int(choice.argmax())==r['target']),'full_top1':int(int(logits.argmax())==y),
                    'conditional_target_mass':float(F.softmax(choice,dim=0)[r['target']]),'full_ce':float(F.cross_entropy(logits[None,:],torch.tensor([y])))})
                if (i+1)%16==0:heartbeat('df_score',arm,i+1)
            if max(maxnorm,train_maxnorm)>plan['displacement_bound']+1e-6:raise ValueError('displacement bound exceeded')
        results[arm]=scored;bound[arm]=maxnorm
        atomic(OUT/f'df-{arm}-scores.json',{'arm':arm,'rows':scored,'checkpoint_sha256':sha(ck),
                'max_train_displacement':train_maxnorm,'max_dev_displacement':maxnorm})
    summary={}
    for arm,data in results.items():
        grouped=defaultdict(list)
        for x in data:grouped[(x['family'],x['root'])].append(x)
        byfamily={f:{'roots':sum(k[0]==f for k in grouped),
                     'accuracy':float(np.mean([np.mean([r['conditional_top1'] for r in v]) for k,v in grouped.items() if k[0]==f]))} for f in families}
        summary[arm]={'equal_root_accuracy':float(np.mean([np.mean([r['conditional_top1'] for r in v]) for v in grouped.values()])),
                      'by_family':byfamily,'by_root':[{'family':f,'root':root,'accuracy':float(np.mean([r['conditional_top1'] for r in v]))} for (f,root),v in sorted(grouped.items())]}
    atomic(OUT/'df-result.json',{'status':'complete','arms':summary,'max_dev_displacement':bound,'head_parity_sha256':sha(OUT/'df-head-parity.json'),
           'feasibility_sha256':sha(OUT/'df-feasibility.json'),'scope':'Development-only derivative-free Q4-head readout; no model update or causal claim.'})
    print(json.dumps({'status':'complete','accuracy':{a:x['equal_root_accuracy'] for a,x in summary.items()}}),flush=True)
if __name__=='__main__':main()
