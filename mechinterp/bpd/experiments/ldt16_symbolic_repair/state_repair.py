"""LDT16B: state-label distillation with matched label-shuffle and output controls."""
import argparse, hashlib, json, sys, time
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch
from torch import nn
import repair as r
ARMS=('output','state','shuffled')

def state_labels(m,x):
    T=np.array(m.T);s=np.full(len(x),m.start);out=np.empty((len(x),x.shape[1]+1),np.int64);out[:,0]=s
    for t in range(x.shape[1]):s=T[s,x[:,t]];out[:,t+1]=s
    return out

def fresh_tests(truth,seen):
    panels={};seen=set(seen)
    for i,(name,(lo,hi,g)) in enumerate(r.PANELS.items()):
        rows=[]
        for j in range(64):
            root=180000+i*1000+j;gen=np.random.default_rng(root);L=int(gen.integers(lo,hi+1));x=r.words(gen,32,L,g)
            for a in range(len(x)):
                while tuple(x[a]) in seen:x[a]=r.words(gen,1,L,g)[0]
                seen.add(tuple(x[a]))
            rows.append((root,x,r.labels(truth,x)))
        panels[name]=rows
    return panels,seen

def batches(pools,seed,steps,batch):
    gen=np.random.default_rng(181000+seed*101);out=[]
    for i in range(steps):
        L=r.LENGTHS[(i//2)%4];g=r.GRAMMARS[i%2];x,y,st,_=pools[L,g];ix=np.concatenate([gen.choice(st[cls][0],batch//2,replace=True) for cls in (0,1)]);gen.shuffle(ix);out.append((x[ix],y[ix]))
    return out

def fit(Net,base,m,batches,arm,seed,lr):
    torch.manual_seed(182000+seed);model=Net('looped_transformer');model.load_state_dict(base);head=nn.Linear(32,len(m.Y));opt=torch.optim.AdamW(list(model.parameters())+list(head.parameters()),lr=lr);gen=np.random.default_rng(183000+seed);start=time.perf_counter();last=[]
    for x,y in batches:
        true=state_labels(m,x);target=true.copy()
        if arm=='shuffled':
            # Preserve each time-slice state histogram conditional on the true binary output.
            for t in range(y.shape[1]):
                for b in (0,1):
                    ix=np.flatnonzero(y[:,t]==b);target[ix,t]=gen.permutation(target[ix,t])
        z,h=model(r.tensor(x));s=head(h);yl=torch.from_numpy(y);tl=torch.from_numpy(target)
        main=nn.functional.binary_cross_entropy_with_logits(z,yl);aux=nn.functional.cross_entropy(s.reshape(-1,s.shape[-1]),tl.reshape(-1));loss=main+(0.5*aux if arm!='output' else 0*aux);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),2);opt.step();last.append([float(main.detach()),float(aux.detach())])
    return model.eval(),head.eval(),dict(updates=len(batches),supervised_positions=sum(y.size for _,y in batches),input_sha256=hashlib.sha256(b''.join(x.tobytes() for x,_ in batches)).hexdigest(),train_seconds=time.perf_counter()-start,mean_final16_losses=np.mean(last[-16:],axis=0).tolist())

@torch.no_grad()
def audit(model,head,m,panels):
    results={};T=np.array(m.T);Y=np.array(m.Y)
    for name,rows in panels.items():
        stats=[]
        for root,x,y in rows:
            z,h=model(r.tensor(x));s=head(h).argmax(-1).numpy();truth=state_labels(m,x);out=z.numpy()>0;gold=y>0;d=Y[s]>0;tr=T[s[:,:-1],x];f=out[:,-1];g=gold[:,-1];tp=int((f&g).sum());tn=int((~f&~g).sum());stats.append(dict(root=root,n=len(x),correct=int((f==g).sum()),tp=tp,tn=tn,pos=int(g.sum()),neg=int((~g).sum()),decoded_correct=int((d[:,-1]==g).sum()),state_correct=int((s[:,-1]==truth[:,-1]).sum()),prefix_state_correct=int((s==truth).sum()),prefix_n=s.size,transition_correct=int((tr==s[:,1:]).sum()),transition_n=tr.size))
        a={k:sum(z[k] for z in stats) for k in stats[0] if k!='root'};results[name]=dict(accuracy=a['correct']/a['n'],balanced_accuracy=(a['tp']/a['pos']+a['tn']/a['neg'])/2,decoded_accuracy=a['decoded_correct']/a['n'],state_accuracy=a['state_correct']/a['n'],prefix_state_accuracy=a['prefix_state_correct']/a['prefix_n'],transition_consistency=a['transition_correct']/a['transition_n'],rows=stats)
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=256);p.add_argument('--batch',type=int,default=48);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);sys.path.insert(0,str(a.prior.resolve()));from neural import Net,TEACHER;from exact import Machine,separating_word
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);_,seen=r.tests(TEACHER);panels,seen=fresh_tests(TEACHER,seen);prior=json.loads((a.prior/'regularize_receipt.json').read_text());rows=[]
    for seed in (81,82):
        z=next(x for x in prior['rows'] if x['kind']=='looped_transformer' and x['seed']==seed);m=Machine(**z['candidates'][z['selected']]['machine']);assert separating_word(m,TEACHER) is None
        base=torch.load(a.prior/f'looped_transformer-{seed}.pt',map_location='cpu',weights_only=True);b=Net('looped_transformer');b.load_state_dict(base);baseline=r.evaluate(b,panels);pools,_=r.mine(b,m,seen,seed+100,2048);data=batches(pools,seed,a.steps,a.batch);arms={}
        for arm in ARMS:
            model,head,t=fit(Net,base,m,data,arm,seed,.001);ev=audit(model,head,m,panels);arms[arm]=dict(train=t,eval=ev);torch.save(dict(model=model.state_dict(),head=head.state_dict()),a.out/f'{seed}-{arm}.pt');print(seed,arm,t,{k:{j:round(v[j],5) for j in ('accuracy','decoded_accuracy','state_accuracy','transition_consistency')} for k,v in ev.items()},flush=True)
        assert len({v['train']['input_sha256'] for v in arms.values()})==1
        rows.append(dict(seed=seed,baseline=baseline,arms=arms));(a.out/'receipt.json').write_text(json.dumps(dict(source_sha256=r.sha(__file__),repair_source_sha256=r.sha(r.__file__),steps=a.steps,batch=a.batch,aux_weight=.5,evidence='fresh exposed synthetic state-label distillation pilot, no causal mechanism claim',rows=rows),indent=2)+'\n')
    # No mechanistically matched perturbations or independent model roots: conservative gate.
    pilot=[]
    for i in range(64):
        eff=[];sham=[]
        for row in rows:
            z=row['arms'];d={k:v['eval']['long']['rows'][i]['correct'] for k,v in z.items()};n=z['state']['eval']['long']['rows'][i]['n'];eff.append(Fraction(d['state']-max(d['output'],d['shuffled']),n));sham.append(Fraction(d['output']-d['shuffled'],n))
        pilot.append(dict(unit_id=str(181000+i),paired_effect=str(sum(eff)/len(eff)),sham_effects=list(map(str,sham))))
    spec=dict(schema_version=1,experiment_id='LDT16B-state-repair-pilot',independent_unit='generated evaluation root; shared initial checkpoints and task; not independently trained model roots',alpha='1/20',scientific_min_effect='1/20',target_effect='1/10',measurement_resolution='1/32',sham_quantile='19/20',sham_confidence='19/20',planned_comparisons=3,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,pilot=pilot)
    (a.out/'preflight_input.json').write_text(json.dumps(spec,indent=2)+'\n')
if __name__=='__main__':main()
