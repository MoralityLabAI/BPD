"""Native TRM cached H-boundary rank-one repair pilot; CPU development only."""
import os, resource
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
CAP=3*1024**3
resource.setrlimit(resource.RLIMIT_AS,(CAP,CAP))
import argparse, hashlib, json, math, random, signal, sys, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import torch
from spiral_ln.evaluation_cv import audit_manifest
from spiral_ln.evaluation_cv02 import Planner, audit_extension

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
SEED=2026120706
SHA='932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3'
DOSE=.1
ACTIONS=('ADD_FRESH_ROOTS','ADD_FIT_SEEDS','RESAMPLE_SPLITS')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()


def tensor_sha(x): return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@contextmanager
def arm():
    def expired(*_): raise TimeoutError('25-second arm timeout')
    old=signal.signal(signal.SIGALRM,expired); start=time.monotonic(); signal.setitimer(signal.ITIMER_REAL,25)
    try:
        yield
        if time.monotonic()-start>25: raise TimeoutError('arm exceeded 25 seconds')
    finally:
        signal.setitimer(signal.ITIMER_REAL,0); signal.signal(signal.SIGALRM,old)


def encode(q): return torch.tensor([[1 if c=='.' else int(c)+1 for c in q]],dtype=torch.long)


@torch.no_grad()
def prefix(model,q):
    x=model.encode_inputs(encode(q)); h,l=model.init_states(1)
    for _ in range(model.l_cycles): l=model.run_l_level(l,h+x)
    h=model.run_l_level(h,l)
    return h.clone(),l.clone(),x.clone()


@torch.no_grad()
def resume(model,cache,cell,direction=None):
    h,l,x=(a.clone() for a in cache); pos=model.puzzle_emb_len+cell; before=h.clone(); rec={'nominal_norm':0.,'actual_norm':0.,'relative_vector_error':0.,'off_site_max':0.}
    if direction is not None:
        d=torch.as_tensor(direction,dtype=h.dtype); d=d/d.norm(); requested=d*(h[0,pos].norm()*DOSE)
        if not torch.isfinite(requested).all() or requested.norm()==0: raise ValueError('invalid requested pulse')
        h[0,pos]+=requested; actual=h-before; delivered=actual[0,pos].clone(); actual[0,pos]=0
        rec={'nominal_norm':float(requested.norm()),'actual_norm':float(delivered.norm()),'relative_vector_error':float((delivered-requested).norm()/requested.norm()),'off_site_max':float(actual.abs().max()),'requested_sha256':tensor_sha(requested),'delivered_sha256':tensor_sha(delivered)}
        if rec['relative_vector_error']>1e-5 or rec['off_site_max']!=0: raise ValueError('signed delivery gate failed')
    for _ in range(1,model.h_cycles):
        for _ in range(model.l_cycles): l=model.run_l_level(l,h+x)
        h=model.run_l_level(h,l)
    return model.digit_logits(h)[0],rec


@torch.no_grad()
def native_logits(model,q):
    x=model.encode_inputs(encode(q)); h,l=model.init_states(1); h,l=model.act_step(h,l,x)
    return model.digit_logits(h)[0]


def capture(model,row):
    t=time.process_time(); q,corrupt,cell=row['question'],row['corrupt'],row['cell']
    with arm(): clean=prefix(model,q)
    with arm(): damaged=prefix(model,corrupt)
    pos=model.puzzle_emb_len+cell; h=damaged[0][0,pos].numpy().copy(); target=(clean[0][0,pos]-damaged[0][0,pos]).numpy().copy()
    if not np.isfinite(target).all() or np.linalg.norm(target)<1e-10: raise ValueError('uninformative state difference')
    return {'cache':damaged,'x':h,'target':target,'prefix_sha256':[tensor_sha(a) for a in damaged], 'cpu_seconds':time.process_time()-t}


def normalize(x):
    x=np.asarray(x,dtype=np.float64); n=np.linalg.norm(x,axis=-1,keepdims=True)
    if not np.isfinite(x).all() or np.any(n<1e-12): raise ValueError('degenerate direction')
    return x/n


def fit_pair(caches,seed):
    """Stochastic rank-one residual map; sham deranges targets across roots."""
    x=normalize(np.stack([c['x'] for c in caches])); y=normalize(np.stack([c['target'] for c in caches])); n,d=x.shape
    if n<2: raise ValueError('two training roots required')
    rng=np.random.default_rng(seed); order=rng.permutation(n); perm=np.empty(n,int); perm[order]=np.roll(order,1)
    assert np.all(perm!=np.arange(n))
    init=rng.normal(0,1/np.sqrt(d),(2,d)); batches=rng.integers(n,size=(12,min(n,4)))
    def train(target):
        u,v=init.copy()
        for ix in batches:
            a=x[ix]@v; e=a[:,None]*u-target[ix]
            u,v=u-.25*(e*a[:,None]).mean(0),v-.25*(x[ix]*(e@u)[:,None]).mean(0)
        return normalize(u),normalize(v)
    return train(y),train(y[perm]),perm.tolist()


def direction(factor,x):
    u,v=factor; return u*(1 if float(normalize(x)@v)>=0 else -1)


def metrics(logits,row):
    y=torch.tensor([int(c)-1 for c in row['answer']]); pred=logits.argmax(-1); blanks=torch.tensor([c=='.' for c in row['question']]); i=row['cell']
    correct=float((pred[blanks]==y[blanks]).float().mean()); z=logits[i]; target=int(y[i]); other=torch.cat((z[:target],z[target+1:]))
    return {'blank_accuracy':correct,'whole_exact':bool(torch.equal(pred,y)),'target_correct':bool(pred[i]==y[i]),'target_margin':float(z[target]-other.max()),'prediction':''.join(str(int(v)+1) for v in pred)}


def score(model,row,cache,factors):
    t=time.process_time(); result={}
    for label,factor in zip(('repair','sham'),factors[:2]):
        with arm(): logits,receipt=resume(model,cache['cache'],row['cell'],direction(factor,cache['x']))
        result[label]={**metrics(logits,row),'delivery':receipt}
    a,b=(result[k]['delivery']['actual_norm'] for k in ('repair','sham'))
    if abs(a-b)/max(a,b)>1e-5: raise ValueError('matched dose gate failed')
    result['effect']=result['repair']['blank_accuracy']-result['sham']['blank_accuracy']; result['cpu_seconds']=time.process_time()-t
    return result


def schedule():
    dev=[f'd{i:02}' for i in range(12)]; fresh=[f'f{i:02}' for i in range(4)]; sealed=['sealed-placeholder']
    rng=random.Random(SEED); tests={str(s):sorted(rng.sample(dev,4)) for s in range(7)}
    tr={s:sorted(set(dev)-set(te)) for s,te in tests.items() if int(s)<5}
    base=tuple((r,s,str(f)) for s in tr for f in (0,1) for r in tests[s]); seen=sorted({r for r,s,f in base})
    for s in ('5','6'): tests[s]=sorted(rng.sample(seen,4))
    ext={**tr,**{s:sorted(set(dev)-set(tests[s])) for s in ('5','6')}}
    c={'ADD_FRESH_ROOTS':(base+tuple((r,s,str(f)) for r in fresh for s in tr for f in (0,1)),tr),
       'ADD_FIT_SEEDS':(base+tuple((r,s,'2') for s in tr for r in tests[s]),tr),
       'RESAMPLE_SPLITS':(base+tuple((r,s,str(f)) for s in ('5','6') for f in (0,1) for r in tests[s]),ext)}
    audit_manifest(base,tr,dev+fresh,sealed)
    for a,(k,t) in c.items(): audit_extension(base,tr,k,t,a,dev+fresh,sealed)
    return base,tr,c,dev,fresh


def generate_roots(ids):
    """Native diverse Sudoku generator and exact within-roster orbit audit."""
    from mechinterp.dark_fiber_gyms.sudoku_roster import generate_diverse_solution,delete_clues,count_solutions,_is_novel_and_register
    rng=random.Random(SEED); used=set(); wl={}; corrupt_used=set(); corrupt_wl={}; rows={}
    for rid in ids:
        start=time.process_time()
        with arm():
            for attempt in range(100):
                a=generate_diverse_solution(rng); q=delete_clues(a,46,rng)
                if q is None: continue
                cell=q.index('.'); clues=[i for i,x in enumerate(q) if x!='.']; rng.shuffle(clues)
                cor=next((q[:i]+'.'+q[i+1:] for i in clues if count_solutions(q[:i]+'.'+q[i+1:])==1),None)
                if cor is None or not _is_novel_and_register(q,used,wl) or not _is_novel_and_register(cor,corrupt_used,corrupt_wl): continue
                rows[rid]={'question':q,'corrupt':cor,'answer':a,'cell':cell,'attempt':attempt+1,'generation_cpu_seconds':time.process_time()-start}; break
            else: raise RuntimeError('roster generation exhausted')
    return rows


def run(model,roster,model_id,checkpoint_hash,extensions=False):
    if model.h_cycles<2: raise ValueError('requires >=2 native H cycles')
    base,tr,c,dev,fresh=schedule(); assert set(roster)==set(dev+fresh)
    caches={}; fits={}; scores={}; zero={}; costs={'capture':[],'fit':[],'score':[]}; timing={}
    def acquire(r):
        if r not in caches:
            start=time.process_time(); cache=capture(model,roster[r]); caches[r]=cache
            with arm(): logits,_=resume(model,cache['cache'],roster[r]['cell'])
            zero[r]=metrics(logits,roster[r]); costs['capture'].append(time.process_time()-start+roster[r].get('generation_cpu_seconds',0.))
    def collect(keys,train):
        for r,s,f in keys:
            acquire(r)
            for rt in train[s]: acquire(rt)
            if (s,f) not in fits:
                start=time.process_time()
                with arm(): fits[s,f]=fit_pair([caches[rt] for rt in train[s]],SEED+100*int(s)+int(f))
                costs['fit'].append(time.process_time()-start)
            if (r,s,f) not in scores:
                v=score(model,roster[r],caches[r],fits[s,f]); scores[r,s,f]=v; costs['score'].append(v['cpu_seconds'])
    # Exact parity of the native act_step against the cached zero-edit continuation.
    first=dev[0]; acquire(first)
    with arm(): original=native_logits(model,roster[first]['corrupt'])
    with arm(): resumed,_=resume(model,caches[first]['cache'],roster[first]['cell'])
    parity=float((original-resumed).abs().max());
    if parity!=0: raise ValueError('zero-edit parity gate failed')
    collect(base,tr); basefits={(s,f) for r,s,f in base}; baseroots={r for r,s,f in base}|set().union(*map(set,tr.values()))
    # Freeze cost projections and allocation before extension scoring.
    per={k:float(np.median(v)) for k,v in costs.items()}; plans={}; manifest={}
    for a,(keys,train) in c.items():
        new=set(keys)-set(base); nf={(s,f) for r,s,f in new}-basefits; nr=({r for r,s,f in new}|set().union(*map(set,train.values())))-baseroots
        cost=len(new)*per['score']+len(nf)*per['fit']+len(nr)*per['capture']; plans[a]=(keys,train,cost); manifest[a]={'keys':keys,'train':train,'projected_cpu_seconds':cost,'new_scores':len(new),'new_fits':len(nf),'new_roots':len(nr)}
    planner=Planner(base,tr,plans,mode='root'); advice=planner.decide([scores[k]['effect'] for k in base],0.)
    # Gate floor zero is only a diagnostic. Original EvalMath confirmation gate not invoked.
    policy='ADD_FRESH_ROOTS' if advice['decision'] in ACTIONS else 'PILOT_ONLY'
    if extensions:
        for a,(keys,train) in c.items():
            before={k:len(v) for k,v in costs.items()}; collect(keys,train); timing[a]={k:sum(v[before[k]:]) for k,v in costs.items()}
    return {'schema':'BPD/CV-06/native-development/v1','model':model_id,'checkpoint_sha256':checkpoint_hash,'evidence':'engineering_only','zero_edit_max_logit_difference':parity,'dose_relative':DOSE,'pilot_keys':base,'pilot_train':tr,'roster':roster,'candidate_manifests':manifest,'advice':advice,'default_policy':policy,'measured_pilot_median_cpu_seconds':per,'extension_cpu_seconds':timing,'prefix_hashes':{k:v['prefix_sha256'] for k,v in caches.items()},'zero_scores':zero,'scores':[{'key':k,**v} for k,v in sorted(scores.items())],'fit_factors':{'/'.join(k):{'repair':[x.tolist() for x in v[0]],'sham':[x.tolist() for x in v[1]],'sham_permutation':v[2]} for k,v in sorted(fits.items())},'resource':{'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'address_space_cap_bytes':CAP},'limits':'Development-only engineering pilot; no reference-population MSE, no promotion, no historical orbit or training-corpus audit, no confirmation roots. Cost projections include per-root generation when recorded, prefix capture and zero baseline scoring; extension policies have unequal projected costs.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--extensions',action='store_true');a=p.parse_args()
    if not a.checkpoint.is_file() or sha(a.checkpoint)!=SHA: raise SystemExit('BLOCKED: pinned pretrained checkpoint missing or SHA mismatch')
    from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM
    start=time.process_time(); sd=torch.load(a.checkpoint,map_location='cpu',weights_only=True); model=PureSudokuTRM.from_state_dict(sd,dtype=torch.float32).eval(); del sd
    _,_,_,dev,fresh=schedule(); roster=generate_roots(dev+fresh); result=run(model,roster,'gaoxin492/step_21700',SHA,a.extensions); result['cpu_seconds_total']=time.process_time()-start
    from mechinterp.loopscope02.scripts import trm_sudoku
    from mechinterp.dark_fiber_gyms import sudoku_roster
    import spiral_ln.evaluation_cv as cv, spiral_ln.evaluation_cv02 as cv02
    result['source_sha256']={name:sha(path) for name,path in [('cv06.py',__file__),('trm_sudoku.py',trm_sudoku.__file__),('sudoku_roster.py',sudoku_roster.__file__),('evaluation_cv.py',cv.__file__),('evaluation_cv02.py',cv02.__file__)]}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')
    print(json.dumps({'model':result['model'],'rows':len(result['scores']),'parity':result['zero_edit_max_logit_difference'],'advice':result['advice'],'resource':result['resource'],'cpu_seconds_total':result['cpu_seconds_total']},indent=2))

if __name__=='__main__': main()
