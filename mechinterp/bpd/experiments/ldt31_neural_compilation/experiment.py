"""LDT31: frozen neural transition proposals and exact externally verified routing.
CPU engineering/observational development only. No neural causal intervention.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse, hashlib, json, math, platform, sys, time
from pathlib import Path
from collections import deque
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PRIOR=HERE/'ldt17'
sys.path[:0]=[str(PRIOR),str(PRIOR/'prior'/'ldt15')]
import importlib.util
spec=importlib.util.spec_from_file_location('ldt17_experiment',PRIOR/'experiment.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from neural import Net, TEACHER
from exact import Machine,separating_word

ARMS=('none','learned')
SEEDS=(81,82)
BUDGETS=(0,8,16,24,32)
PANELS={'uniform_65_79':(65,79),'reset_suffix':(33,64),'long_runs':(33,64),'interleaved_parity':(49,79),'uniform_16_32':(16,32)}
# Deliberately distinct full-word streams and root IDs from extraction and prior pilots.
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sec():return time.perf_counter()
def words(r,n,L,g):
    x=r.integers(0,8,(n,L),dtype=np.int64)
    if g=='reset_suffix':
        # Explicit reset of both registers, followed by an unfamiliar suffix.
        for row in x:
            i=int(r.integers(max(0,L-12),L-2));row[i:i+2]=[0,4]
    elif g=='long_runs':
        for j in range(0,L,5):x[:,j:min(j+5,L)]=r.integers(0,8,(n,1))
    elif g=='interleaved_parity':
        x[:,::2]=r.choice([2,3],(n,(L+1)//2));x[:,1::2]=r.choice([6,7],(n,L//2));x[:,0]=1
    return x

def batches(seed,n=1024):
    r=np.random.default_rng(seed)
    return [r.integers(0,8,(n//4,L),dtype=np.int64) for L in (4,8,12,16)]

def panels(nroots=24,n=32):
    out={};seen=set()
    for i,(g,(lo,hi)) in enumerate(PANELS.items()):
        roots=[]
        for j in range(nroots):
            root=331000+i*1000+j;r=np.random.default_rng(root);L=int(r.integers(lo,hi+1));x=words(r,n,L,g)
            for k,row in enumerate(x):
                while tuple(row) in seen:
                    row=words(r,1,L,g)[0];x[k]=row
                seen.add(tuple(row))
            roots.append((root,x))
        out[g]=roots
    return out

def load(seed,arm):
    base=torch.load(PRIOR/f'prior/ldt16/state/{seed}-state.pt',map_location='cpu',weights_only=True)
    path=PRIOR/f'run/{seed}-{arm}.pt';ck=torch.load(path,map_location='cpu',weights_only=True)
    # Explicitly ignore saved transition table/probabilities/start. In both
    # selected modes Feedback.forward does not consult table or start.
    m=prev.Feedback(Net,base);m.load_state_dict(ck['model']);return m.eval(),sha(path)

@torch.inference_mode()
def neural(m,arm,x):
    return m(torch.from_numpy(x),arm,None,0)

@torch.inference_mode()
def extract(m,arm,seed):
    t0=sec();counts=np.zeros((2,4,8,4),dtype=np.int64);outs=np.zeros((2,4,2),np.int64);starts=np.zeros((2,4),np.int64);calls=positions=0;hashes=[]
    for xx in batches(331900+seed,4096):
        hashes.append(hashlib.sha256(xx.tobytes()).hexdigest())
        for x in np.array_split(xx,16):
            z,u,v,_=neural(m,arm,x);ys=(z>0).numpy().astype(int)
            for j,h in enumerate((u,v)):
                s=h.argmax(-1).numpy();np.add.at(counts[j],(s[:,:-1].ravel(),x.ravel(),s[:,1:].ravel()),1)
                np.add.at(outs[j],(s.ravel(),ys.ravel()),1);np.add.at(starts[j],s[:,0],1)
            calls+=len(x);positions+=ys.size
    out=[]
    for j,name in enumerate(('first','second')):
        c=counts[j];T=c.argmax(-1);total=c.sum(-1);confidence=c.max(-1)/np.maximum(total,1); Y=outs[j].argmax(-1);start=int(starts[j].argmax())
        out.append(dict(head=name,T=T.tolist(),Y=Y.tolist(),start=start,counts=c.tolist(),output_counts=outs[j].tolist(),start_counts=starts[j].tolist(),observed_cells=int((total>0).sum()),transition_purity=float(c.max(-1).sum()/c.sum()),confidence=confidence.tolist()))
    return out,dict(seconds=sec()-t0,sequences=calls,prefix_positions=positions,extraction_input_hashes=hashes)

# Build transition lookup for all nonempty sets of four states. Unknown
# transition is allowed to reach ANY state; no learned guess is certified.
def compile_router(T,known,Y,start):
    allowed=np.where(known,1<<T,15).astype(np.uint8);lut=np.zeros((8,16),np.uint8)
    for a in range(8):
        for S in range(1,16):
            z=0
            for s in range(4):
                if S>>s&1:z|=int(allowed[s,a])
            lut[a,S]=z
    decode=np.full(16,-1,np.int8)
    for S in range(1,16):
        v={int(Y[s]) for s in range(4) if S>>s&1}
        if len(v)==1:decode[S]=v.pop()
    return lut,decode,1<<int(start)

def route(r,x):
    lut,decode,start=r;S=np.full(len(x),start,np.uint8)
    for a in x.T:S=lut[a,S]
    return decode[S]

def route1(r,w):
    lut,decode,S=r
    for a in w:S=int(lut[a,S])
    return int(decode[S])

def exact_words(T,Y,start,x):
    s=np.full(len(x),start,dtype=np.int64)
    for a in x.T:s=T[s,a]
    return Y[s]

def bfs_audit(T,Y,start,r):
    lut,decode,S=r;q=deque([(int(start),S)]);seen=set();checks=0
    while q:
        s,b=q.popleft()
        if (s,b) in seen:continue
        seen.add((s,b));assert b>>s&1
        assert decode[b]<0 or decode[b]==Y[s];checks+=1
        for a in range(8):q.append((int(T[s,a]),int(lut[a,b])))
    return checks

# Exact simulated task verifier. Its responses are paid and distinct from
# neural predictions. All state IDs and Y/start are supplied by the prior
# supervised task contract. No physical model-equivalence oracle asserted.
class Verifier:
    def __init__(self,T):self.T=T;self.calls=0
    def query(self,s,a):self.calls+=1;return int(self.T[s,a])

def make_contract(oracle,order,budget,Y,start):
    known=np.zeros((4,8),bool);values=np.zeros((4,8),np.int64)
    t=sec();before=oracle.calls
    for s,a in order[:budget]:values[s,a]=oracle.query(s,a);known[s,a]=True
    qsec=sec()-t;t=sec();r=compile_router(values,known,Y,start);csec=sec()-t
    return r,dict(calls=oracle.calls-before,query_seconds=qsec,compile_seconds=csec,known=known.astype(int).tolist())

def orders(proposal,dev,seed):
    T=np.array(proposal['T']); c=np.asarray(proposal['counts']);count=c.sum(-1);confidence=c.max(-1)/np.maximum(count,1)
    # Learn usage from observed decoded prefix transitions, not true states.
    ranked=sorted(((s,a) for s in range(4) for a in range(8)),key=lambda e:(-count[e],-confidence[e],e))
    # Grouped by symbol frequency, no model evidence. Last-token weight
    # matters for recovering certainty after previously unknown transitions.
    f=np.bincount(np.concatenate([x[:,-1] for x in dev]),minlength=8)
    freq=[(s,a) for a in sorted(range(8),key=lambda a:(-f[a],a)) for s in range(4)]
    # Candidate-aware grouped ranking: estimate the effect on terminal answer
    # of symbol-wide uncertainty using the proposed, not true, machine.
    Y=np.array(proposal['Y']);start=proposal['start'];scores=[]
    for a in range(8):
        known=np.ones((4,8),bool);known[:,a]=False;r=compile_router(T,known,Y,start)
        scores.append(sum(int((route(r,x)<0).sum()) for x in dev))
    # Verify all four transitions for a symbol together; avoid wasting a
    # budget on a set of disconnected, insufficient transition cells.
    active=[(s,a) for a in sorted(range(8),key=lambda a:(-scores[a],-f[a],a)) for s in range(4)]
    rng=np.random.default_rng(seed);rnd=[(s,a) for a in rng.permutation(8) for s in range(4)]
    return {'usage_cells':ranked,'frequency_symbols':freq,'proposal_symbols':active,'random_symbols':rnd},scores

@torch.inference_mode()
def timing(m,arm,r,panels):
    # Uniform 64-symbol sequences, separate from accuracy and extraction.
    x=np.random.default_rng(332881).integers(0,8,(256,64),dtype=np.int64);results={}
    for B in (1,32):
        groups=np.array_split(x,len(x)//B);trials=[]
        def execute(mode):
            n=0;t=sec()
            for g in groups:
                if mode=='neural':p=(neural(m,arm,g)[0][:,-1]>0).numpy().astype(np.int8)
                else:
                    p=np.array([route1(r,g[0])],np.int8) if B==1 else route(r,g)
                    ii=np.flatnonzero(p<0)
                    if len(ii):p[ii]=(neural(m,arm,g[ii])[0][:,-1]>0).numpy().astype(np.int8)
                n+=int(p.sum())
            return (sec()-t)/len(x)*1e6,n
        execute('hybrid');execute('neural')
        for trial in range(5):
            a,b=('neural','hybrid') if trial%2==0 else ('hybrid','neural');d={}
            for mode in (a,b):d[mode+'_us'],d[mode+'_checksum']=execute(mode)
            trials.append(d)
        results[str(B)]=dict(trials=trials,neural_us=float(np.median([r['neural_us'] for r in trials])),hybrid_us=float(np.median([r['hybrid_us'] for r in trials])),n=256,length=64,coverage=float((route(r,x)>=0).mean()))
    return results

@torch.inference_mode()
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE/'receipt.json');a=a.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    panel=panels();prior=json.loads((PRIOR/'prior/ldt15/regularize_receipt.json').read_text());rows=[];total_bfs=0
    for seed in SEEDS:
        r=next(x for x in prior['rows'] if x['kind']=='looped_transformer' and x['seed']==seed);truth=Machine(**r['candidates'][r['selected']]['machine']);assert separating_word(truth,TEACHER) is None
        T=np.array(truth.T);Y=np.array(truth.Y);start=truth.start
        for arm in ARMS:
            m,ch=load(seed,arm);proposals,ex=extract(m,arm,seed)
            for p in proposals:
                tp=np.array(p['T']);yp=np.array(p['Y']);p['correct_transition_cells']=int((tp==T).sum());p['correct_output_cells']=int((yp==Y).sum());p['correct_start']=bool(p['start']==start);p['task_counterexample']=separating_word(Machine(p['T'],p['Y'],p['start']),truth)
            # Explicitly freeze the second-pass head as primary before auditing.
            prop=proposals[1];guess=np.array(prop['T']);gy=np.array(prop['Y']);gs=prop['start'];dev=batches(333000+seed,1024);t=sec();ord,scores=orders(prop,dev,333100+seed);selection_seconds=sec()-t
            ref=Verifier(T);contracts={};bfs=0
            for name,order in ord.items():
                for b in BUDGETS:
                    rt,meta=make_contract(ref,order,b,Y,start);k=f'{name}:{b}';contracts[k]=(rt,meta);bfs+=bfs_audit(T,Y,start,rt)
            # Evaluate raw neural, uncertified proposal, and certified hybrid on
            # exactly the same words. Store per-root correct/certified/recovered/corrupted.
            rr=[]
            for family,roots in panel.items():
                for root,x in roots:
                    z,_,v,_=neural(m,arm,x);pred=(z[:,-1]>0).numpy().astype(np.int8);gold=exact_words(T,Y,start,x);candidate=exact_words(guess,gy,gs,x);state=v.argmax(-1).numpy();ar={}
                    for k,(rt,meta) in contracts.items():
                        c=route(rt,x);ok=c>=0;assert np.all(c[ok]==gold[ok]);h=np.where(ok,c,pred);rec=int(((h==gold)&(pred!=gold)).sum());cor=int(((h!=gold)&(pred==gold)).sum());assert cor==0
                        ar[k]=dict(certified=int(ok.sum()),correct=int((h==gold).sum()),recovered=rec,corrupted=cor,cert_neural_disagree=int((ok&(c!=pred)).sum()))
                    rr.append(dict(family=family,root=root,n=len(x),length=x.shape[1],neural_correct=int((pred==gold).sum()),proposal_correct=int((candidate==gold).sum()),proposal_agrees_neural=int((candidate==pred).sum()),decoded_consistent=int((guess[state[:,:-1],x]==state[:,1:]).sum()),decoded_transitions=x.size,arms=ar))
            # Measure fixed 16-cell and fully verified routers, separately from
            # finite accuracy. Also measure direct-from-spec full construction.
            times={k:timing(m,arm,contracts[k][0],panel) for k in ('proposal_symbols:16','proposal_symbols:32')}
            # direct full query baseline avoids neural extraction entirely.
            direct_ref=Verifier(T);_,direct_meta=make_contract(direct_ref,[(s,a) for s in range(4) for a in range(8)],32,Y,start)
            total_bfs+=bfs;rows.append(dict(seed=seed,arm=arm,checkpoint_sha256=ch,truth=truth.dump(),proposals=proposals,extraction=ex,selection_seconds=selection_seconds,proposal_symbol_scores=scores,orders={k:list(map(list,v)) for k,v in ord.items()},contracts={k:v[1] for k,v in contracts.items()},exact_bfs_states=bfs,direct_full_compile=direct_meta,root_rows=rr,timing=times))
            print(seed,arm,'cells',[(p['head'],p['correct_transition_cells'],p['correct_output_cells']) for p in proposals],'extraction',round(ex['seconds'],3),'roots',len(rr),'neural',sum(x['neural_correct'] for x in rr)/sum(x['n'] for x in rr),flush=True)
            a.out.write_text(json.dumps(dict(schema='ldt31/v1',evidence='frozen synthetic state-supervised checkpoint observational extraction; exact external task contract; CPU engineering development; no causal model-equivalence claim',source_sha256=sha(__file__),prior_source_sha256=sha(PRIOR/'experiment.py'),prior_neural_sha256=sha(PRIOR/'prior/ldt15/neural.py'),prior_reference_sha256=sha(PRIOR/'prior/ldt15/regularize_receipt.json'),torch=torch.__version__,numpy=np.__version__,cpu=platform.processor(),threads=1,panels=PANELS,budgets=BUDGETS,rows=rows,exact_bfs_states=total_bfs),indent=2,default=lambda z:z.item() if isinstance(z,np.generic) else (_ for _ in ()).throw(TypeError(type(z))))+'\n')
if __name__=='__main__':main()
