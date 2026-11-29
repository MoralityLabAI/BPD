"""LDT16: matched-budget symbolic repair of LDT15 transformers (CPU pilot)."""
import argparse, hashlib, json, time, sys
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch
from torch import nn
ARMS=('random_a','random_b','hard','mixed')
LENGTHS=(8,16,24,32)
GRAMMARS=('uniform','blocked')
PANELS={'short':(4,12,'uniform'),'long':(33,48,'uniform'),'extra_long':(49,64,'uniform'),'blocked_long':(33,48,'blocked'),'alternating':(33,48,'alternating')}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def words(r,n,L,g):
    if g=='uniform':return r.integers(0,8,size=(n,L),dtype=np.int64)
    if g=='blocked':
        k=max(1,L//4);return np.c_[r.integers(0,4,size=(n,k)),r.choice([6,7],size=(n,L-k))]
    if g=='alternating':return r.integers(0,2,size=(n,L))+np.where(np.arange(L)%2==0,2,6)
    raise ValueError(g)
def labels(m,x):
    T=np.array(m.T);Y=np.array(m.Y);s=np.full(len(x),m.start);y=np.empty((len(x),x.shape[1]+1),np.float32);y[:,0]=Y[s]
    for t in range(x.shape[1]):s=T[s,x[:,t]];y[:,t+1]=Y[s]
    return y
def tensor(x):return torch.from_numpy(np.c_[np.full(len(x),8,dtype=np.int64),x])
@torch.no_grad()
def predict(model,x):
    model.eval();return np.concatenate([model(tensor(x[i:i+128]))[0].numpy() for i in range(0,len(x),128)])
def tests(truth):
    panels={};seen=set()
    for i,(name,(lo,hi,g)) in enumerate(PANELS.items()):
        rows=[]
        for j in range(64):
            root=160000+i*1000+j;r=np.random.default_rng(root);L=int(r.integers(lo,hi+1));x=words(r,32,L,g)
            for a in range(len(x)):
                while tuple(x[a]) in seen:x[a]=words(r,1,L,g)[0]
                seen.add(tuple(x[a]))
            rows.append((root,x,labels(truth,x)))
        panels[name]=rows
    return panels,seen
def evaluate(model,panels):
    out={}
    for name,roots in panels.items():
        rows=[]
        for root,x,y in roots:
            z=predict(model,x)>0;gold=y>0;f=z[:,-1];g=gold[:,-1];tp=int((f&g).sum());tn=int((~f&~g).sum());pos=int(g.sum());neg=len(g)-pos
            rows.append(dict(root=root,length=x.shape[1],n=len(x),correct=tp+tn,tp=tp,tn=tn,pos=pos,neg=neg,prefix_correct=int((z==gold).sum()),prefix_n=int(gold.size)))
        s={k:sum(r[k] for r in rows) for k in ('n','correct','tp','tn','pos','neg','prefix_correct','prefix_n')}
        out[name]=dict(accuracy=s['correct']/s['n'],balanced_accuracy=(s['tp']/s['pos']+s['tn']/s['neg'])/2,prefix_accuracy=s['prefix_correct']/s['prefix_n'],positive_fraction=s['pos']/s['n'],rows=rows)
    return out
def mine(model,m,test_seen,seed,size):
    pools={};seen=set(test_seen);stats=[]
    for i,L in enumerate(LENGTHS):
        for j,g in enumerate(GRAMMARS):
            r=np.random.default_rng(161000+seed*71+i*11+j);x=words(r,512 if L==8 and g=='blocked' else size,L,g);keep=[]
            for v in x:
                w=tuple(v)
                if w not in seen:seen.add(w);keep.append(v)
            x=np.stack(keep);y=labels(m,x);z=predict(model,x)[:,-1];gold=y[:,-1].astype(int);err=(z>0)!=gold;loss=np.logaddexp(0,z)-gold*z;st={}
            for cls in (0,1):
                ix=np.flatnonzero(gold==cls);assert len(ix)>=16,(L,g,cls,len(ix));order=ix[np.argsort(-loss[ix],kind='stable')];hard=order[:max(16,len(ix)//4)];st[cls]=(ix,hard)
                stats.append(dict(length=L,grammar=g,label=cls,n=len(ix),hard_n=len(hard),baseline_error=float(err[ix].mean()),hard_error=float(err[hard].mean())))
            pools[L,g]=(x,y,st,err)
    return pools,stats
def train(base,pools,seed,arm,steps,batch,lr,Net):
    model=Net('looped_transformer');model.load_state_dict(base);model.train();opt=torch.optim.AdamW(model.parameters(),lr=lr);r=np.random.default_rng(170000+seed*101+ARMS.index(arm)*177);seen=set();errors=tokens=0;losses=[];start=time.perf_counter()
    for step in range(steps):
        L=LENGTHS[(step//2)%len(LENGTHS)];g=GRAMMARS[step%2];x,y,st,err=pools[L,g];ix=[]
        for cls in (0,1):
            normal,hard=st[cls];n=batch//2;nh=n if arm=='hard' else n//2 if arm=='mixed' else 0
            ix.extend(r.choice(hard,size=nh,replace=True));ix.extend(r.choice(normal,size=n-nh,replace=True))
        ix=np.asarray(ix);r.shuffle(ix);xx,yy=tensor(x[ix]),torch.from_numpy(y[ix]);z,_=model(xx);loss=nn.functional.binary_cross_entropy_with_logits(z,yy);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();tokens+=yy.numel();errors+=int(err[ix].sum());seen.update((L,g,int(i)) for i in ix);losses.append(float(loss.detach()))
    return model.eval(),dict(updates=steps,supervised_positions=tokens,word_exposures=steps*batch,unique_words=len(seen),original_error_fraction=errors/(steps*batch),final_loss=losses[-1],mean_last16=float(np.mean(losses[-16:])),train_seconds=time.perf_counter()-start)
def compact(ev):return {k:{z:round(v[z],6) for z in ('accuracy','balanced_accuracy','prefix_accuracy')} for k,v in ev.items()}
def preflight(rows):
    out=[]
    for i in range(64):
        es=[];shams=[]
        for z in rows:
            r=z['arms'];root=r['hard']['eval']['long']['rows'][i]['root'];n=r['hard']['eval']['long']['rows'][i]['n'];a={k:v['eval']['long']['rows'][i]['correct'] for k,v in r.items()};es.append(Fraction(a['hard']-max(a['random_a'],a['random_b']),n));shams.append(Fraction(a['random_a']-a['random_b'],n))
        out.append(dict(unit_id=str(root),paired_effect=str(sum(es)/len(es)),sham_effects=list(map(str,shams))))
    return dict(schema_version=1,experiment_id='LDT16-hard-repair-pilot',independent_unit='generated evaluation root, model weights shared across roots; model independence not established',alpha='1/20',scientific_min_effect='1/20',target_effect='1/10',measurement_resolution='1/32',sham_quantile='19/20',sham_confidence='19/20',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,pilot=out)
def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=128);p.add_argument('--batch',type=int,default=48);p.add_argument('--pool',type=int,default=2048);p.add_argument('--lr',type=float,default=.001);p.add_argument('--seeds',type=int,nargs='+',default=[81,82]);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(a.prior.resolve()));from neural import Net,TEACHER;from exact import Machine,separating_word
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);assert a.batch%4==0 and a.steps%8==0
    prior=json.loads((a.prior/'regularize_receipt.json').read_text());panels,test_seen=tests(TEACHER);rows=[]
    for seed in a.seeds:
        row=next(r for r in prior['rows'] if r['kind']=='looped_transformer' and r['seed']==seed);m=Machine(**row['candidates'][row['selected']]['machine']);assert separating_word(m,TEACHER) is None
        ck=a.prior/f'looped_transformer-{seed}.pt';base=torch.load(ck,map_location='cpu',weights_only=True);model=Net('looped_transformer');model.load_state_dict(base);baseline=evaluate(model,panels);print('baseline',seed,compact(baseline),flush=True)
        pools,stats=mine(model,m,test_seen,seed,a.pool);print('mined',seed,len(stats),flush=True);arms={}
        for arm in ARMS:
            repaired,t=train(base,pools,seed,arm,a.steps,a.batch,a.lr,Net);ev=evaluate(repaired,panels);arms[arm]=dict(train=t,eval=ev);torch.save(repaired.state_dict(),a.out/f'{seed}-{arm}.pt');print('arm',seed,arm,t,compact(ev),flush=True)
        assert len({r['train']['supervised_positions'] for r in arms.values()})==1
        rows.append(dict(seed=seed,checkpoint_sha256=sha(ck),machine=m.dump(),machine_verified=True,baseline=baseline,pool_stats=stats,arms=arms))
        result=dict(evidence='exposed CPU development repair pilot; matched update and supervised position counts, shared starting checkpoints, same candidate pool',source_sha256=sha(__file__),prior_receipt_sha256=sha(a.prior/'regularize_receipt.json'),prior_neural_sha256=sha(a.prior/'neural.py'),prior_exact_sha256=sha(a.prior/'exact.py'),steps=a.steps,batch=a.batch,lr=a.lr,pool_size=a.pool,panels=PANELS,rows=rows,limitations='one known task; exact compiled teacher verified using synthetic reference; frozen initial error mining, no feedback refresh; full-word dedup vs current test only; prefix overlap unavoidable, original training overlap untracked; mining overhead outside training timing; no native BPD mechanism or confirmation claim')
        (a.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    (a.out/'preflight_input.json').write_text(json.dumps(preflight(rows),indent=2)+'\n')
if __name__=='__main__':main()
