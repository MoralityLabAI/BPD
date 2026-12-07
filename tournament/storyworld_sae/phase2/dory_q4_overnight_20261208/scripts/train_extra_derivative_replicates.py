"""Exact-forward finite-difference lens pilot; never differentiates the Q8_K head."""
import hashlib,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'outputs/q4-extra-derivative-free'
SEED=os.environ['Q4_REP_SEED']
if SEED not in ('183901','183902','183903'): raise ValueError('unregistered replication seed')
OUT=ROOT.parent/'outputs'/('q4-extra-derivative-rep-'+SEED)
SRC=ROOT.parent/'outputs/q4-datagoblin-extra'
FOLDS=ROOT.parent/'outputs/q4-extra-gym-crossfit/folds.json'
SITE=ROOT.parent/'outputs/q4-extra-site-gradient'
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
def heartbeat(phase,fold,arm,step): atomic(Path(os.environ['Q4_TRAIN_HEARTBEAT']),{'phase':phase,'fold':fold,'arm':arm,'step':step,'unix_time':time.time()})
def event(obj):
    with (OUT/'training.jsonl').open('a',encoding='utf8') as f:
        f.write(json.dumps(obj,allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
def main(mode):
    import numpy as np
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(2)
    sys.path.insert(0,str(RUNTIME/'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce/gguf-py'))
    import gguf
    from gguf.quants import dequantize
    reg=json.loads((OUT/'registration.json').read_text()); capture=json.loads((SRC/'capture-result.json').read_text())
    checks=((Path(__file__),reg['runner_sha256']),(MODEL,reg['model_sha256']),(FOLDS,reg['folds_sha256']),
      (SRC/'cases.jsonl',reg['cases_sha256']),(SRC/'capture-result.json',reg['capture_result_sha256']),
      (SRC/'fit-captures.jsonl',reg['fit_captures_sha256']),(SITE/'plan.json',reg['site_plan_sha256']),
      (SITE/'result.json',reg['failed_ste_gate_sha256']),(SITE/'torch-full-head-parity.json',reg['site_forward_parity_sha256']))
    if any(sha(p)!=h for p,h in checks) or capture['status']!='complete': raise ValueError('registered input changed')
    prior=json.loads((SITE/'result.json').read_text()); parity=json.loads((SITE/'torch-full-head-parity.json').read_text())
    if prior['surrogate_finite_gate']!='failed' or prior['forward_gate']!='passed' or parity['status']!='passed': raise ValueError('forward or failed-STE provenance mismatch')
    if mode!='run': raise ValueError('replication only supports run')
    link=json.loads((BASE/'feasibility-link.json').read_text()); gate=json.loads((BASE/'feasibility.json').read_text())
    if sha(BASE/'feasibility.json')!=link['feasibility_sha256'] or sha(BASE/'registration.json')!=link['registration_sha256'] or gate['status']!='passed' or reg['base_feasibility_sha256']!=link['feasibility_sha256'] or reg['base_registration_sha256']!=link['registration_sha256'] or int(SEED)!=reg['seed']:
        raise ValueError('base feasibility or registered replication seed changed')
    rows=[json.loads(s) for s in (SRC/'fit-captures.jsonl').read_text().splitlines()]
    cases=[json.loads(s) for s in (SRC/'cases.jsonl').read_text().splitlines()]
    sites=reg['sites']; roster=reg['token_ids']; roots={(r['family'],r['root']) for r in rows}
    expected={(c['family'],c['root']):roster[ord(c['target_code'])-65] for c in cases}
    if len(rows)!=90 or len(roots)!=15 or set(expected)!=roots or any(r['target_token']!=expected[(r['family'],r['root'])] for r in rows): raise ValueError('root or label roster changed')
    reader=gguf.GGUFReader(MODEL); ts={t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    qt=ts['output.weight']; n=ts['output_scale.weight'].data.shape[0]
    W=torch.empty((n,2560),dtype=torch.float32)
    for start in range(0,n,1024):
        end=min(start+1024,n); W[start:end].copy_(torch.from_numpy(dequantize(qt.data[start:end],qt.tensor_type)))
    scale=torch.as_tensor(np.asarray(ts['output_scale.weight'].data,dtype=np.float32).copy())/float(reader.fields['dory.init_std'].contents())
    token_index=torch.tensor(roster,dtype=torch.long); selectedW=W.index_select(0,token_index); selectedscale=scale.index_select(0,token_index)
    directions=selectedW*selectedscale[:,None]; directions=directions/torch.clamp_min(directions.norm(dim=1,keepdim=True),1e-12)
    def quantize(h):
        b=h.reshape(-1,10,256); idx=b.abs().argmax(dim=2,keepdim=True); signed=b.gather(2,idx)
        inv=torch.where(signed!=0,-127./signed,torch.zeros_like(signed)); q=torch.round(b*inv).clamp(max=127)
        d=torch.where(inv!=0,1./inv,torch.zeros_like(inv)); return (q*d).reshape_as(h)
    def head(h): return F.linear(quantize(h),W)*scale
    def feature(h,site):
        selected=F.linear(quantize(h),selectedW)*selectedscale
        return torch.cat((torch.tanh(selected[0]/8.),F.one_hot(site,num_classes=6).float()[0],torch.ones(1)))
    def lens(h,feat,theta):
        coeff=torch.tanh(theta@feat); raw=coeff@directions; norm=raw.norm()
        delta=reg['displacement_bound']*raw/torch.clamp_min(norm,1.)
        return h+delta[None,:]
    native=json.loads((SITE/'native.jsonl').read_text().splitlines()[0]); x0=torch.tensor(native['states']['result_norm'],dtype=torch.float32)[None,:]
    with torch.inference_mode(): actual=head(x0)[0].numpy()
    ref=np.asarray(native['full_logits'],dtype=np.float32); err=actual.astype(np.float64)-ref.astype(np.float64)
    if np.abs(err).max()>.0001 or np.sqrt(np.mean(err*err))>.00001 or np.argmax(actual)!=np.argmax(ref): raise ValueError('Q8_K site head replay failed')
    event({'event':'head_replay_pass','mode':mode,'max_abs':float(np.abs(err).max())})
    if mode=='feasibility':
        selection=json.loads((SITE/'plan.json').read_text())['selections']; rng=np.random.default_rng(reg['seed'])
        outcome=[]; theta0=torch.zeros((16,23),dtype=torch.float32)
        with torch.inference_mode():
            for i,s in enumerate(selection):
                r=next(r for r in rows if r['id']==s['id'] and r['site']==s['site'])
                x=torch.tensor(r['state'],dtype=torch.float32)[None,:]; site=torch.tensor([sites.index(r['site'])]); y=torch.tensor([r['target_token']])
                feat=feature(x,site); base=float(F.cross_entropy(head(lens(x,feat,theta0)),y)); repeated=float(F.cross_entropy(head(lens(x,feat,theta0)),y))
                if abs(base-repeated)>1e-7: raise ValueError('exact-forward loss not repeatable')
                candidates=[]
                for j in range(8):
                    vec=torch.from_numpy(rng.choice(np.array([-1.,1.],dtype=np.float32),size=(16,23)))
                    for sign in (-1,1): candidates.append(float(F.cross_entropy(head(lens(x,feat,sign*reg['epsilon']*vec)),y)))
                best=min(candidates); outcome.append({'id':s['id'],'site':s['site'],'base_loss':base,'best_loss':best,
                  'improvement':base-best,'all_candidate_losses':candidates,'repeat_difference':abs(base-repeated)})
                heartbeat('feasibility',i,'probe',len(candidates)); event({'event':'feasibility_site','index':i,'improvement':base-best})
        passed=sum(x['improvement']>=.0001 for x in outcome)>=2
        result={'status':'passed' if passed else 'failed','sites':outcome,'registration_sha256':sha(OUT/'registration.json'),
          'scope':'Basic exact-forward loss-reduction feasibility on three previously exposed gym states; candidates selected after a failed STE gate. Not independent evaluation or proof of training utility.'}
        atomic(OUT/'feasibility.json',result); print(json.dumps(result),flush=True)
        if not passed: raise ValueError('derivative-free feasibility failed')
        return
    folds=json.loads(FOLDS.read_text())['folds']; alltest=[tuple(x) for fold in folds for x in fold]
    if len(alltest)!=15 or set(alltest)!=roots or len(set(alltest))!=15: raise ValueError('fold roster invalid')
    def score(theta,testrows):
        output=[]
        with torch.inference_mode():
            for r in testrows:
                x=torch.tensor(r['state'],dtype=torch.float32)[None,:]; site=torch.tensor([sites.index(r['site'])]); y=r['target_token']
                z=head(x if theta is None else lens(x,feature(x,site),theta))[0]; select=z.index_select(0,token_index)
                output.append({'family':r['family'],'root':r['root'],'site':r['site'],'target_token':y,
                  'full_top1':int(int(z.argmax())==y),'conditional_top1':int(roster[int(select.argmax())]==y),
                  'conditional_target_mass':float(F.softmax(select,dim=0)[roster.index(y)])})
        return output
    steps=reg['steps_per_arm']; eps=reg['epsilon']; lr=reg['learning_rate']
    for fold,testlist in enumerate(folds):
        done=OUT/f'fold-{fold}-result.json'
        if done.exists(): continue
        test={tuple(x) for x in testlist}; trainrows=[r for r in rows if (r['family'],r['root']) not in test]
        testrows=[r for r in rows if (r['family'],r['root']) in test]
        trainkeys=sorted({(r['family'],r['root']) for r in trainrows})
        if set(trainkeys)&test or {(r['family'],r['root']) for r in testrows}!=test: raise ValueError('root leakage')
        rotated={}
        for family in sorted({k[0] for k in trainkeys}):
            keys=[k for k in trainkeys if k[0]==family]; vals=[expected[k] for k in keys]; rotated.update(zip(keys,vals[1:]+vals[:1]))
        changed=sum(rotated[k]!=expected[k] for k in trainkeys)
        features=[]
        with torch.inference_mode():
            for r in trainrows:
                x=torch.tensor(r['state'],dtype=torch.float32)[None,:]; site=torch.tensor([sites.index(r['site'])]); features.append(feature(x,site))
        rng=np.random.default_rng(reg['seed']+fold); schedule=rng.integers(0,len(trainrows),size=steps)
        perturb=rng.choice(np.array([-1.,1.],dtype=np.float32),size=(steps,16,23))
        results={'raw':score(None,testrows)}
        for arm in ('forward','sham'):
            final=OUT/f'fold-{fold}-{arm}-scores.json'
            if final.exists(): results[arm]=json.loads(final.read_text())['rows']; continue
            theta=torch.zeros((16,23)); m=torch.zeros_like(theta); v=torch.zeros_like(theta); start=0
            ckpt=OUT/f'fold-{fold}-{arm}-checkpoint.pt'
            if ckpt.exists():
                saved=torch.load(ckpt,map_location='cpu',weights_only=False)
                if saved['fold']!=fold or saved['arm']!=arm or saved['registration_sha256']!=sha(OUT/'registration.json') or saved['feasibility_sha256']!=sha(BASE/'feasibility.json'): raise ValueError('checkpoint mismatch')
                theta,m,v,start=saved['theta'],saved['m'],saved['v'],saved['step']; event({'event':'resume','fold':fold,'arm':arm,'step':start})
            heartbeat('train',fold,arm,start)
            with torch.inference_mode():
                for step in range(start+1,steps+1):
                    index=int(schedule[step-1]); r=trainrows[index]; key=(r['family'],r['root']); label=expected[key] if arm=='forward' else rotated[key]
                    x=torch.tensor(r['state'],dtype=torch.float32)[None,:]; feat=features[index]; y=torch.tensor([label]); direction=torch.from_numpy(perturb[step-1])
                    plus=F.cross_entropy(head(lens(x,feat,theta+eps*direction)),y)
                    minus=F.cross_entropy(head(lens(x,feat,theta-eps*direction)),y)
                    g=((plus-minus)/(2*eps))*direction; g=g/torch.clamp_min(g.norm(),1.)
                    m=.9*m+.1*g; v=.999*v+.001*g*g
                    theta=(theta-lr*(m/(1-.9**step))/(torch.sqrt(v/(1-.999**step))+1e-8)).clamp(-.5,.5)
                    if step%32==0 or step==steps:
                        tmp=ckpt.with_suffix('.tmp')
                        torch.save({'fold':fold,'arm':arm,'step':step,'theta':theta,'m':m,'v':v,
                          'registration_sha256':sha(OUT/'registration.json'),'feasibility_sha256':sha(BASE/'feasibility.json')},tmp); tmp.replace(ckpt)
                        heartbeat('train',fold,arm,step); event({'event':'step','fold':fold,'arm':arm,'step':step,'plus_loss':float(plus),'minus_loss':float(minus)})
            results[arm]=score(theta,testrows)
            atomic(final,{'fold':fold,'arm':arm,'rows':results[arm],'checkpoint_sha256':sha(ckpt)})
        atomic(done,{'fold':fold,'heldout_roots':testlist,'train_roots':len(trainkeys),'sham_changed_train_roots':changed,
          'sham_degenerate_families':[f for f in sorted({k[0] for k in trainkeys}) if all(rotated[k]==expected[k] for k in trainkeys if k[0]==f)],'rows':results})
        heartbeat('fold_complete',fold,'both',steps); event({'event':'fold_complete','fold':fold})
    combined={a:[] for a in ('raw','forward','sham')}
    for i in range(len(folds)):
        d=json.loads((OUT/f'fold-{i}-result.json').read_text())
        for arm in combined: combined[arm].extend(d['rows'][arm])
    atomic(OUT/'summary.json',{'status':'complete','scope':reg['scope'],'folds':len(folds),'roots':len(roots),'rows':combined})
    event({'event':'complete','folds':len(folds)})
if __name__=='__main__': main(sys.argv[1])
