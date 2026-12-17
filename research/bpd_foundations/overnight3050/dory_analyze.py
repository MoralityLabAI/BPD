"""Fit frozen-feature one-write lens arms on fit roots; score disjoint dev roots."""
import copy,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from research.bpd_foundations.rlt01.lens import Lens
from research.bpd_foundations.rlt_gpu01.gym import teacher,digest,rollout,labels,losses,score
from research.bpd_foundations.overnight3050.dory_design import FIT_ROOTS,DEV_ROOTS,FIT_INDICES,DEV_INDICES

capture=Path(sys.argv[1]);out=Path(sys.argv[2]); deadline=float(sys.argv[3])
if time.time()>=deadline: raise RuntimeError('analysis deadline already passed')
rec=json.loads((capture/'capture.json').read_text())
fit=list(FIT_ROOTS);dev=list(DEV_ROOTS)
if rec['roots']!=fit+dev: raise ValueError('complete registered capture required')
out.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
def read(seed,group):
    path=capture/('root-%d.npz'%seed); meta=json.loads(path.with_suffix('.json').read_text())
    with np.load(path,allow_pickle=False) as z: a={k:z[k].copy() for k in z.files}
    n=16
    indices=list(FIT_INDICES if group=='fit' else DEV_INDICES)
    if meta['group']!=group or meta['seed']!=seed or meta['completed']!=n or int(a['completed'])!=n:
        raise ValueError('capture roster mismatch')
    if any(not np.isfinite(a[k]).all() for k in ('H','L','true','wrong')): raise ValueError('invalid data')
    m,tokens,tr,held,_,_,_=teacher(seed,128);h,l,s=tr if group=='fit' else held
    h,l,s=h[indices],l[indices],s[indices]
    if digest(m)!=meta['teacher_sha256'] or not all(np.array_equal(t.numpy(),a[k]) for t,k in ((h,'H'),(l,'L'),(s,'state'),(tokens,'tokens'))):
        raise ValueError('teacher or native state mismatch')
    return dict(m=m,tokens=tokens,h=h,l=l,s=s,raw=a)
fits=[read(s,'fit') for s in fit]
all_features=np.concatenate([x['raw'][k] for x in fits for k in ('true','wrong')])
center=all_features.mean(0);scale=all_features.std(0).clip(1e-6,None)
g=torch.Generator().manual_seed(1261949)
fmap=torch.linalg.qr(torch.randn((64,32),generator=g)).Q.T.contiguous()
torch.manual_seed(1261890);base=Lens().float()
arms=['true','wrong','random0','random1','random2','random3','matched_direct','original_direct']
def feature(row,name,seed):
    n=len(row['s'])
    if name in ('true','wrong'):
        return torch.tensor((row['raw'][name]-center)/scale)
    if name.startswith('random'):
        k=int(name[-1]); rng=np.random.default_rng(1261950+k+seed*7)
        v=rng.normal(size=(n,32)).astype(np.float32)
        true=(row['raw']['true']-center)/scale
        v*=np.linalg.norm(true,axis=1,keepdims=True)/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        return torch.from_numpy(v)
    return None
def direction(a,row,name,seed):
    h,l=row['h'],row['l']; feat=feature(row,name,seed)
    source=l if name=='original_direct' else l+.25*h
    if feat is not None:
        mapped=feat@fmap
        norm=mapped.norm(dim=1,keepdim=True)
        if not bool((norm>1e-8).all()): raise ValueError('zero conditioning vector')
        scale_l=l.flatten(1).norm(dim=1,keepdim=True)
        source=source+(mapped/norm*scale_l*.1).reshape_as(l)
    return a(source,1-row['s'])[-1]
def objective(a,row,name,seed):
    m,tokens,h,l,s=(row[k] for k in ('m','tokens','h','l','s'))
    source=l if name=='original_direct' else l+.25*h
    feat=feature(row,name,seed)
    if feat is not None:
        v=feat@fmap; vn=v.norm(dim=1,keepdim=True)
        if not bool((vn>1e-8).all()): raise ValueError('zero conditioning vector')
        source=source+(v/vn*l.flatten(1).norm(dim=1,keepdim=True)*.1).reshape_as(l)
    z,recon,next_,d=a(source,1-s)
    centers=torch.stack([l[s==i].mean(0) for i in range(2)])
    obs=F.mse_loss(recon,l.flatten(1)/8)+F.mse_loss(z[:,0],(2*s-1).float())+F.mse_loss(next_,centers[1-s].flatten(1)/8)
    logits=rollout(m,h,l,tokens,1-s,lambda x,y,j:d,False)
    return obs+2*losses(logits,labels(1-s,tokens)).mean()
models={};histories={}; start=time.monotonic()
for name in arms:
    a=copy.deepcopy(base);optimizer=torch.optim.AdamW(a.parameters(),lr=.004,weight_decay=.01)
    history=[]
    for step in range(96):
        if time.time()>=deadline: raise RuntimeError('analysis deadline reached')
        optimizer.zero_grad(set_to_none=True)
        for seed,row in zip(fit,fits): (objective(a,row,name,seed)/len(fits)).backward()
        optimizer.step()
        with torch.no_grad(): value=sum(float(objective(a,r,name,s)) for s,r in zip(fit,fits))/len(fits)
        if not np.isfinite(value): raise ValueError('nonfinite fit loss')
        history.append(value)
    models[name]=a.eval();histories[name]=history
    torch.save(a.state_dict(),out/(name+'.pt'))
    (out/'losses.json').write_text(json.dumps(histories,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'fit_arm':name,'loss':history[-1],'seconds':time.monotonic()-start}),flush=True)
records=[]
for seed in dev:
    if time.time()>=deadline: raise RuntimeError('analysis deadline reached')
    row=read(seed,'dev');m,tokens,h,l,s=(row[k] for k in ('m','tokens','h','l','s'))
    gold,cf=labels(s,tokens),labels(1-s,tokens)
    raw={'H':h.numpy(),'L':l.numpy(),'state':s.numpy(),'tokens':tokens.numpy(),'gold':gold.numpy(),'cf':cf.numpy()}
    with torch.no_grad():
        clean=rollout(m,h,l,tokens,1-s,None,False)
        baseline=clean.argmax(-1)==gold;raw['clean_logits']=clean.numpy()
        metrics={};certificates={}
        for name in arms:
            d=direction(models[name],row,name,seed)
            logits,cert,states=rollout(m,h,l,tokens,1-s,lambda x,y,j:d,False,True)
            metrics[name]=score(logits,gold,cf,baseline);certificates[name]=cert
            raw[name+'_logits']=logits.numpy();raw[name+'_L0']=states['L0'].numpy()
    path=out/('root-%d.npz'%seed);np.savez(path,**raw)
    records.append(dict(seed=seed,teacher_sha256=digest(m),metrics=metrics,certificates=certificates,
                        raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (out/'partial.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'dev_root':seed,'completed':len(records)}),flush=True)
pilot={'schema_version':1,'experiment_id':'BPD-ATLAS-3050-DORY','independent_unit':'independent fitted native model and symbol environment within fixed algebra',
       'alpha':'0.05','scientific_min_effect':'0.10','target_effect':'0.20','measurement_resolution':'1/16',
       'sham_quantile':'0.95','sham_confidence':'0.95','planned_comparisons':1,'confirm_units_planned':64,
       'pilot_from_development_only':True,'heldout_sealed':False,'units_independent':True,'pilot':[]}
for r in records:
    met=r['metrics'];p=(met['true']['rev2']-met['wrong']['rev2'])/16
    shams=[(met['random0']['rev2']-met['random1']['rev2'])/16,(met['random2']['rev2']-met['random3']['rev2'])/16]
    pilot['pilot'].append(dict(unit_id=str(r['seed']),paired_effect=str(p),sham_effects=list(map(str,shams))))
(out/'pilot.json').write_text(json.dumps(pilot,indent=2)+'\n',encoding='utf8')
(out/'summary.json').write_text(json.dumps(dict(scope='development only; Qwen comparator NOT RUN; gate cannot pass',
    arms=arms,roots=records,qwen_comparator='NOT RUN',gate_pass=False,elapsed_seconds=time.monotonic()-start),indent=2)+'\n',encoding='utf8')
