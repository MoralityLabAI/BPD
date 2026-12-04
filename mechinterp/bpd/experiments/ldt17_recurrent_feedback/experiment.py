"""LDT17: prefix-state feedback between tied transformer passes. CPU pilot."""
import argparse, hashlib, json, sys, time
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
ARMS=('none','learned','shuffled','chain','oracle')
PANELS={'short':(4,12,'uniform'),'long':(33,48,'uniform'),'extra_long':(49,64,'uniform'),'blocked':(33,48,'blocked'),'alternating':(33,48,'alternating')}
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def labels(m,x):
    T=np.array(m.T);s=np.full(len(x),m.start);out=np.empty((len(x),x.shape[1]+1),np.int64);out[:,0]=s
    for t in range(x.shape[1]):s=T[s,x[:,t]];out[:,t+1]=s
    return out,np.array(m.Y)[out].astype(np.float32)
def words(r,n,L,g):
    if g=='uniform':return r.integers(0,8,size=(n,L),dtype=np.int64)
    if g=='blocked':
        k=max(1,L//4);return np.c_[r.integers(0,4,size=(n,k)),r.choice([6,7],size=(n,L-k))]
    if g=='alternating':return r.integers(0,2,size=(n,L))+np.where(np.arange(L)%2==0,2,6)
    raise ValueError(g)
def tests():
    seen=set();out={}
    for i,(name,(lo,hi,g)) in enumerate(PANELS.items()):
        rows=[]
        for j in range(64):
            root=217000+i*1000+j;r=np.random.default_rng(root);L=int(r.integers(lo,hi+1));x=words(r,32,L,g)
            for k in range(len(x)):
                while tuple(x[k]) in seen:x[k]=words(r,1,L,g)[0]
                seen.add(tuple(x[k]))
            rows.append((root,x))
        out[name]=rows
    return out,seen
def batches(m,seed,steps,batch,seen):
    r=np.random.default_rng(222000+seed);out=[];used=set()
    for i in range(steps):
        L=(8,16,24,32)[(i//2)%4];g=('uniform','blocked')[i%2];chosen=[];target=[batch//2,batch//2]
        while sum(target):
            x=words(r,max(batch,2*sum(target)),L,g);_,y=labels(m,x)
            for v,l in zip(x,y[:,-1].astype(int)):
                w=tuple(v)
                if target[l] and w not in seen:chosen.append(v);target[l]-=1;used.add(w)
        x=np.stack(chosen);r.shuffle(x);s,y=labels(m,x);out.append((x,s,y))
    return out,len(used)
def fit_table(m,data):
    counts=np.zeros((8,4,4),dtype=np.int64)
    for x,s,_ in data:np.add.at(counts,(x.ravel(),s[:,:-1].ravel(),s[:,1:].ravel()),1)
    assert (counts.sum(2)>0).all() and ((counts>0).sum(2)==1).all()
    logits=nn.Parameter(torch.zeros(8,4,4));opt=torch.optim.Adam([logits],lr=.1);target=torch.from_numpy(counts.argmax(2))
    for _ in range(120):
        loss=F.cross_entropy(logits.reshape(-1,4),target.reshape(-1));opt.zero_grad();loss.backward();opt.step()
    table=logits.detach().argmax(-1);probs=logits.detach().softmax(-1);correct=int((table.numpy()==np.array(m.T).T).sum())
    return table,probs,dict(cells=32,covered=int((counts.sum(2)>0).sum()),correct=correct,counts=counts.tolist(),loss=float(loss.detach()),mean_max_prob=float(probs.max(-1).values.mean()))
def chain_state(x,table,start):
    z=torch.full((len(x),),start,dtype=torch.long);states=[z]
    for t in range(x.shape[1]):z=table[x[:,t],z];states.append(z)
    return torch.stack(states,1)
class Feedback(nn.Module):
    def __init__(self,Net,base):
        super().__init__();self.net=Net('looped_transformer');self.net.load_state_dict(base['model']);self.state=nn.Linear(32,4);self.state.load_state_dict(base['head']);self.inject=nn.Linear(4,32,bias=False);nn.init.zeros_(self.inject.weight)
    def forward(self,x,mode,table,start,true=None,shift=1):
        tokens=torch.cat((torch.full((len(x),1),8,dtype=torch.long),x),1);n=self.net;h=n.emb(tokens)+n.pos[:tokens.shape[1]];mask=torch.ones(tokens.shape[1],tokens.shape[1],dtype=torch.bool).triu(1)
        h=n.core(h,src_mask=mask);z=self.state(n.norm(h));p=z.softmax(-1)
        if mode=='none':q=torch.full_like(p,.25)
        elif mode in ('learned','shuffle_eval','norm_shuffle_eval','zero_eval'):q=p
        elif mode=='shuffled':q=p.roll(shift,0)
        elif mode=='chain':q=F.one_hot(chain_state(x,table,start),4).float()
        elif mode=='oracle':
            if true is None:raise ValueError('oracle requires prefix labels')
            q=F.one_hot(true,4).float()
        else:raise ValueError(mode)
        delta=self.inject(q-.25);dose=delta.norm(dim=-1)
        if mode=='shuffle_eval':delta=delta.roll(shift,0)
        elif mode=='norm_shuffle_eval':
            d=delta.roll(shift,0);dn=d.norm(dim=-1);delta=torch.where((dn>1e-12).unsqueeze(-1),d*(dose/dn.clamp_min(1e-12)).unsqueeze(-1),delta)
            assert torch.allclose(delta.norm(dim=-1),dose,atol=2e-5,rtol=2e-5)
        elif mode=='zero_eval':delta=torch.zeros_like(delta)
        h=n.norm(n.core(h+delta,src_mask=mask));return n.head(h).squeeze(-1),z,self.state(h),delta.norm(dim=-1)
def fit(Net,base,m,data,table,arm,seed):
    torch.manual_seed(223000+seed);model=Feedback(Net,base);opt=torch.optim.AdamW(model.parameters(),lr=.001);r=np.random.default_rng(224000+seed);t0=time.perf_counter();last=[]
    for x,s,y in data:
        x,s,y=map(torch.from_numpy,(x,s,y));z,u,v,_=model(x,arm,table,m.start,s if arm=='oracle' else None,int(r.integers(1,len(x))))
        loss=F.binary_cross_entropy_with_logits(z,y)+.25*(F.cross_entropy(u.reshape(-1,4),s.flatten())+F.cross_entropy(v.reshape(-1,4),s.flatten()));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step();last.append(float(loss.detach()))
    return model.eval(),dict(loss=float(np.mean(last[-16:])),seconds=time.perf_counter()-t0,params=sum(p.numel() for p in model.parameters()),positions=sum(y.size for _,_,y in data),exposures=sum(len(x) for x,_,_ in data),input_sha256=hashlib.sha256(b''.join(x.tobytes() for x,_,_ in data)).hexdigest())
@torch.no_grad()
def evaluate(model,m,table,panels,mode):
    result={};T=np.array(m.T)
    for name,roots in panels.items():
        rows=[]
        for root,x in roots:
            s,y=labels(m,x);xx=torch.from_numpy(x);ss=torch.from_numpy(s);z,u,v,dose=model(xx,mode,table,m.start,ss if mode=='oracle' else None,1+root%31)
            pred=(z[:,-1]>0).numpy();gold=y[:,-1]>0;st=v.argmax(-1).numpy();fst=u.argmax(-1).numpy();pre=(z>0).numpy();pos=int(gold.sum());neg=len(x)-pos
            rows.append(dict(root=root,n=len(x),correct=int((pred==gold).sum()),tp=int((pred&gold).sum()),tn=int((~pred&~gold).sum()),pos=pos,neg=neg,prefix_correct=int((pre==(y>0)).sum()),prefix_n=y.size,first_state_correct=int((fst[:,-1]==s[:,-1]).sum()),final_state_correct=int((st[:,-1]==s[:,-1]).sum()),transition_correct=int((T[st[:,:-1],x]==st[:,1:]).sum()),transition_n=x.size,mean_dose=float(dose.mean())))
        sums={k:sum(r[k] for r in rows) for k in rows[0] if k!='root'};result[name]=dict(accuracy=sums['correct']/sums['n'],balanced_accuracy=(sums['tp']/sums['pos']+sums['tn']/sums['neg'])/2,prefix_accuracy=sums['prefix_correct']/sums['prefix_n'],first_state_accuracy=sums['first_state_correct']/sums['n'],final_state_accuracy=sums['final_state_correct']/sums['n'],transition_consistency=sums['transition_correct']/sums['transition_n'],mean_dose=sums['mean_dose']/len(rows),rows=rows)
    return result
@torch.no_grad()
def chain_audit(m,table,probs,panels):
    out={};Y=torch.tensor(m.Y)
    for name,roots in panels.items():
        hard=soft=soft_state=n=0
        for _,x in roots:
            s,y=labels(m,x);xx=torch.from_numpy(x);h=chain_state(xx,table,m.start);z=F.one_hot(torch.full((len(x),),m.start),4).float()
            for i in range(x.shape[1]):z=torch.bmm(z[:,None,:],probs[xx[:,i]]).squeeze(1)
            hard+=int((h.numpy()==s).sum());n+=s.size;soft+=int(((z@Y.float()>.5).numpy()==y[:,-1]).sum());soft_state+=int((z.argmax(1).numpy()==s[:,-1]).sum())
        out[name]=dict(hard_prefix_state_accuracy=hard/n,soft_output_accuracy=soft/(len(roots)*32),soft_final_state_accuracy=soft_state/(len(roots)*32),positions=n)
    return out
def preflight(rows):
    pilot=[]
    for i in range(64):
        effects=[];shams=[]
        for r in rows:
            a=r['arms'];base={k:a[k]['eval']['long']['rows'][i]['correct'] for k in ARMS};d=r['interventions']['norm_shuffle_eval']['long']['rows'][i]['correct'];s=r['interventions']['shuffle_eval']['long']['rows'][i]['correct'];n=a['learned']['eval']['long']['rows'][i]['n'];effects.append(Fraction(base['learned']-max(base['none'],base['shuffled']),n));shams.extend([Fraction(d-s,n),Fraction(base['none']-base['shuffled'],n)])
        pilot.append(dict(unit_id=str(218000+i),paired_effect=str(sum(effects)/len(effects)),sham_effects=list(map(str,shams))))
    return dict(schema_version=1,experiment_id='LDT17-learned-feedback-development',independent_unit='generated evaluation root, repeated model seeds and shared grammar; independence not established',alpha='1/20',scientific_min_effect='1/20',target_effect='1/10',measurement_resolution='1/32',sham_quantile='19/20',sham_confidence='19/20',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,pilot=pilot)
def main():
    p=argparse.ArgumentParser();p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--steps',type=int,default=128);p.add_argument('--batch',type=int,default=48);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);assert a.steps%8==0 and a.batch%2==0
    sys.path.insert(0,str(a.prior/'ldt15'));from neural import Net,TEACHER;from exact import Machine,separating_word
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);panels,seen=tests();prior=json.loads((a.prior/'ldt15/regularize_receipt.json').read_text());rows=[]
    for seed in (81,82):
        r=next(x for x in prior['rows'] if x['kind']=='looped_transformer' and x['seed']==seed);m=Machine(**r['candidates'][r['selected']]['machine']);assert separating_word(m,TEACHER) is None
        ck=a.prior/f'ldt16/state/{seed}-state.pt';base=torch.load(ck,map_location='cpu',weights_only=True);data,unique=batches(m,seed,a.steps,a.batch,seen);table,probs,tr=fit_table(m,data);print('transition',seed,tr['correct'],tr['covered'],flush=True)
        arms={};interventions={};baseline=Feedback(Net,base).eval();base_ev=evaluate(baseline,m,table,panels,'none');print('baseline',seed,{k:round(v['accuracy'],4) for k,v in base_ev.items()},flush=True)
        for arm in ARMS:
            model,train=fit(Net,base,m,data,table,arm,seed);ev=evaluate(model,m,table,panels,arm);arms[arm]=dict(train=train,eval=ev);torch.save(dict(model=model.state_dict(),table=table,probs=probs,start=m.start),a.out/f'{seed}-{arm}.pt');print('arm',seed,arm,round(train['seconds'],2),{k:round(v['accuracy'],4) for k,v in ev.items()},flush=True)
            if arm=='learned':
                for mode in ('shuffle_eval','norm_shuffle_eval','zero_eval'):interventions[mode]=evaluate(model,m,table,panels,mode);print('edit',seed,mode,{k:round(v['accuracy'],4) for k,v in interventions[mode].items()},flush=True)
            if arm=='chain':interventions['chain_oracle_override']=evaluate(model,m,table,panels,'oracle')
        assert len({v['train']['input_sha256'] for v in arms.values()})==len({v['train']['params'] for v in arms.values()})==1
        if tr['correct']==32:
            for name in panels:
                assert arms['chain']['eval'][name]==interventions['chain_oracle_override'][name];assert arms['chain']['eval'][name]==arms['oracle']['eval'][name]
        rows.append(dict(seed=seed,checkpoint_sha256=sha(ck),unique_train_words=unique,machine=m.dump(),transition=tr,chain_audit=chain_audit(m,table,probs,panels),baseline=base_ev,arms=arms,interventions=interventions))
        receipt=dict(evidence='exposed synthetic CPU architecture pilot; actual feedback edits; not native BPD or independent mechanistic confirmation',source_sha256=sha(__file__),prior_receipt_sha256=sha(a.prior/'ldt15/regularize_receipt.json'),steps=a.steps,batch=a.batch,aux_weight=.5,panels=PANELS,rows=rows,limitations='supervised extracted state topology and labels; same grammar as prior; current test/train full-word dedup only; no speed claim; training shuffle uses other sequences at same time; norm-matched eval preserves per-position injection norm; shared checkpoints; no sealed confirmation')
        (a.out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    (a.out/'preflight_input.json').write_text(json.dumps(preflight(rows),indent=2)+'\n')
if __name__=='__main__':main()
