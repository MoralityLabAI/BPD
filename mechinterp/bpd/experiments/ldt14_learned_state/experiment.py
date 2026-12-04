"""LDT14: learned finite-state readout and budget control; synthetic CPU development only."""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
from fractions import Fraction
import numpy as np
import torch
from torch import nn

H=(1,2,4,8,16)
MAX=14
# XOR, XNOR, AND, OR. Semantics used only in generator/labels/oracle.
TABLE=np.array([[[0,1],[1,0]],[[1,0],[0,1]],[[0,0],[0,1]],[[0,1],[1,1]]],dtype=np.int64)
SPLITS={'train':range(11001,11129),'dev':range(12001,12033),'depth':range(13001,13065),'grammar':range(14001,14065)}
HEAD=.5


def world(root,split):
    r=np.random.default_rng(20261129+root*71)
    deep=split in ('depth','grammar');g=int(r.integers(3,5) if deep else r.integers(1,4));tail=int(r.integers(8,11) if deep else r.integers(4,8));k=g+tail
    if split=='grammar':
        # Never train on a gate mixing parity-like and monotone ops.
        ops=np.r_[r.integers(0,2,size=g-1),r.integers(2,4)];r.shuffle(ops)
    elif root%4==0:ops=r.integers(2,4,size=g)
    else:ops=r.integers(0,2,size=g)
    # Ensure a nonconstant gate, otherwise matched easy/hard metric is undefined.
    def gate_table(op):
        p=np.array([0]);
        for o in op:p=TABLE[o,p.repeat(2),np.tile([0,1],len(p))]
        return p
    if not (0<gate_table(ops).sum()<(1<<g)):
        ops[0]=0 if split!='grammar' else 1
        if not (0<gate_table(ops).sum()<(1<<g)):
            # Starting at zero, first AND can be constant but a later XOR/XNOR restores balance.
            raise AssertionError((root,ops))
    ops=np.r_[ops,r.integers(0,2,size=tail)];c=int(r.integers(1,4));ratio=[2.0,3.0,4.0,5.0,6.0,8.0][(root//4)%6];A=max(1,round(ratio*tail*c));easy=int((root//24)%2)
    # Per-depth true states, indexed by the observed prefix; no future bits used.
    gs=[np.array([0])];ts=[np.array([0])]
    for i,o in enumerate(ops):
        a,b=gs[-1].repeat(2),ts[-1].repeat(2);v=np.tile([0,1],len(gs[-1]));
        if i<g:a=TABLE[o,a,v]
        else:b=TABLE[o,b,v]
        gs.append(a);ts.append(b)
    good=np.where(gs[-1],ts[-1],easy).astype(bool);gain=np.where(good,A,-A).astype(np.int64);n=len(gain)
    prob=[good.reshape(1<<t,-1).mean(1) for t in range(k+1)];means=[gain.reshape(1<<t,-1).mean(1) for t in range(k+1)];stop=[np.maximum(0,m) for m in means];V=[None]*(k+1);Q=[None]*(k+1)
    for t in range(k,-1,-1):
        q=np.stack([(V[t+d].reshape(1<<t,-1).mean(1)-d*c-stop[t]) if (d:=min(h,k-t)) else np.full(1<<t,-A) for h in H],1);Q[t]=q;V[t]=stop[t]+np.maximum(0,q.max(1))-HEAD
    fixed=np.array([z.mean()-t*c-HEAD for t,z in enumerate(stop)])
    # Known static grammar only: one-hot op sequence, declared costs and easy action.
    desc=np.zeros(5+MAX*4,np.float32);desc[:5]=[g/MAX,tail/MAX,c/A,HEAD/A,easy]
    for i,o in enumerate(ops):desc[5+i*4+o]=1
    return dict(root=root,split=split,g=g,tail=tail,k=k,n=n,c=c,A=A,easy=easy,ops=ops,gs=gs,ts=ts,gain=gain,prob=prob,means=means,stop=stop,V=V,Q=Q,fixed=fixed,desc=desc)

D=5+MAX*4
P=D+8

def inputs(w,ids):
    k,g,n=w['k'],w['g'],len(ids);x=np.zeros((n,MAX+1,P),np.float32);y=np.zeros((n,MAX+1,8),np.float32);mask=np.zeros((n,MAX+1),bool)
    x[:,:,:D]=w['desc']
    for t in range(k+1):
        p=ids>>(k-t)
        # Progress and phase are interface metadata, not hidden gate-state features.
        x[:,t,D:D+3]=[max(g-t,0)/MAX,max(k-max(t,g),0)/MAX,t/MAX]
        if t:x[:,t,D+3]=p&1;x[:,t,D+4+w['ops'][t-1]]=1
        y[:,t,0]=w['prob'][t][p];y[:,t,1:6]=w['Q'][t][p]/w['A'];y[:,t,6]=w['gs'][t][p];y[:,t,7]=w['ts'][t][p];mask[:,t]=True
    return x,y,mask

class Raw(nn.Module):
    def __init__(self,aux):
        super().__init__();self.aux=aux;self.core=nn.GRU(P,32,batch_first=True);self.head=nn.Sequential(nn.Linear(32,48),nn.SiLU(),nn.Linear(48,8))
    def forward(self,x):return self.head(self.core(x)[0])

class Automaton(nn.Module):
    """Learned binary transition table; route by known phase only. No exact state input."""
    def __init__(self):
        super().__init__();self.logits=nn.Parameter(torch.zeros(4,2,2));self.head=nn.Sequential(nn.Linear(D+5,48),nn.SiLU(),nn.Linear(48,32),nn.SiLU(),nn.Linear(32,6))
    def forward(self,x):
        n,T,_=x.shape;g=x.new_zeros(n);s=x.new_zeros(n);states=[];pred=[];trans=self.logits.sigmoid()
        for t in range(T):
            if t:
                op=x[:,t,D+4:].argmax(1);bit=x[:,t,D+3].long();active=x[:,t,D+4:].sum(1)>0
                # Gate length is static interface metadata. No oracle predicate or parity supplied.
                gate=(x[:,t,0]*MAX+.1>=t)&active;tail=(~gate)&active
                pg=(1-g)*trans[op,0,bit]+g*trans[op,1,bit];ps=(1-s)*trans[op,0,bit]+s*trans[op,1,bit]
                hg=pg+(torch.round(pg)-pg).detach();hs=ps+(torch.round(ps)-ps).detach()
                g=torch.where(gate,hg,g);s=torch.where(tail,hs,s)
            else:pg=g;ps=s
            states.append(torch.stack((g,s),1));pred.append(torch.stack((torch.where(gate,pg,g),torch.where(tail,ps,s)),1) if t else torch.stack((g,s),1))
        st=torch.stack(states,1);pr=torch.stack(pred,1).clamp(1e-5,1-1e-5);z=self.head(torch.cat((x[:,:,:D+3],st),2));return torch.cat((z,torch.logit(pr)),2)
    def hard_table(self):return (self.logits.detach()>0).long().numpy()


def train_models(worlds,seed,epochs):
    torch.manual_seed(seed);models={'raw':Raw(False),'aux_gru':Raw(True),'automaton':Automaton()};opt={k:torch.optim.AdamW(m.parameters(),lr=.003) for k,m in models.items()}
    chunks=[inputs(w,np.random.default_rng(w['root']+seed*313).integers(w['n'],size=48)) for w in worlds];x,y,mask=[torch.from_numpy(np.concatenate([z[i] for z in chunks])) for i in range(3)]
    # Teacher transition labels are drawn from training prefixes only; all 16 op/state/bit cells audited.
    counts=torch.zeros(4,2,2,2)
    for w in worlds:
        for t,o in enumerate(w['ops'],1):
            seq=w['gs'] if t<=w['g'] else w['ts'];prev=seq[t-1].repeat(2);bit=np.tile([0,1],len(seq[t-1]));new=seq[t]
            np.add.at(counts.numpy(),(np.full(len(prev),o),prev,bit,new),1)
    assert (counts.sum(3)>0).all();assert (counts.min(3).values==0).all()
    au=models['automaton'];pre=torch.optim.Adam([au.logits],lr=.1);target=counts[:,:,:,1]/counts.sum(3)
    for _ in range(100):
        loss=nn.functional.binary_cross_entropy_with_logits(au.logits,target);pre.zero_grad();loss.backward();pre.step()
    gen=torch.Generator().manual_seed(seed+800);losses={}
    for ep in range(epochs):
        for ix in torch.randperm(len(x),generator=gen).split(128):
            q=y[ix][mask[ix]]
            for name,m in models.items():
                p=m(x[ix])[mask[ix]];loss=nn.functional.binary_cross_entropy_with_logits(p[:,0],q[:,0])+10*nn.functional.smooth_l1_loss(p[:,1:6],q[:,1:6])
                # Same policy loss for all arms; expected normalized regret of softmax actions.
                pv=torch.cat((torch.zeros_like(p[:,:1]),p[:,1:6]),1);tv=torch.cat((torch.zeros_like(q[:,:1]),q[:,1:6]),1);loss+=((tv.max(1).values-(torch.softmax(pv/.08,1)*tv).sum(1))).mean()
                if name!='raw':loss+=nn.functional.binary_cross_entropy_with_logits(p[:,6:],q[:,6:])
                if name=='automaton':loss+=nn.functional.binary_cross_entropy_with_logits(au.logits,target)
                opt[name].zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5);opt[name].step();losses[name]=float(loss.detach())
        if ep in (0,epochs//2,epochs-1):print('train',seed,ep+1,losses,flush=True)
    return {k:m.eval() for k,m in models.items()},losses,counts.tolist()

@torch.no_grad()
def evaluate(models,w,seed):
    k,n,c,A=w['k'],w['n'],w['c'],w['A'];ids=np.arange(n);x,y,mask=inputs(w,ids);pred={}
    for a,m in models.items():pred[a]=np.concatenate([m(torch.from_numpy(x[j:j+512])).numpy() for j in range(0,n,512)])
    out={};schedules={};gate=w['gs'][-1].astype(bool)
    def score(name,t,calls,readout=None):
        p=ids>>(k-t)
        if readout is None:act=np.array([w['means'][tt][pp]>0 for tt,pp in zip(t,p)])
        else:act=pred[readout][ids,t,0]>0
        net=w['gain']*act-t*c-calls*HEAD;out[name]={'net':float(net.mean()),'loops':float(t.mean()),'heads':float(calls.mean()),'accuracy':float((act==(w['gain']>0)).mean()),'easy_loops':float(t[~gate].mean()),'hard_loops':float(t[gate].mean())};schedules[name]=(t.copy(),calls.copy())
    for name,depth in [('stop',0),('fixed_all',k),('root_oracle',int(w['fixed'].argmax()))]:score(name,np.full(n,depth),np.ones(n,int))
    assert abs(out['root_oracle']['net']-w['fixed'].max())<1e-8
    for name in ['oracle','raw','aux_gru','automaton','automaton_one']:
        t=np.zeros(n,int);calls=np.zeros(n,int);active=np.ones(n,bool)
        while active.any():
            j=ids[active];z=t[j];calls[j]+=1
            q=np.array([w['Q'][tt][jj>>(k-tt)] for tt,jj in zip(z,j)]) if name=='oracle' else pred[name.split('_one')[0]][j,z,1:6]*A
            if name.endswith('_one'):q=q[:,:1]
            h=q.argmax(1);d=np.minimum(np.array(H)[h],k-z);cont=(q[np.arange(len(j)),h]>0)&(d>0);active[j[~cont]]=False;t[j[cont]]+=d[cont]
        score(name,t,calls)
        if name!='oracle':score(name+'_learned_readout',t,calls,name.split('_one')[0])
    assert abs(out['oracle']['net']-w['V'][0][0])<1e-8
    for name in models:
        t,calls=schedules[name]
        for j in range(4):
            p=np.random.default_rng(w['root']*19+seed*773+j).permutation(n);z=f'{name}_sham{j}';score(z,t[p],calls[p]);assert out[z]['loops']==out[name]['loops'] and out[z]['heads']==out[name]['heads']
    states={}
    for name in models:
        p=pred[name][:,:,:];states[name]={'gate_accuracy':float(((p[:,:,6]>0)==(y[:,:,6]>0))[mask].mean()),'tail_accuracy':float(((p[:,:,7]>0)==(y[:,:,7]>0))[mask].mean()),'final_gate_accuracy':float(((p[:,k,6]>0)==(y[:,k,6]>0)).mean()),'final_tail_accuracy':float(((p[:,k,7]>0)==(y[:,k,7]>0)).mean())}
    return dict(root=w['root'],seed=seed,k=k,scale=A,cost=c,arms=out,state=states)

@torch.no_grad()
def live_timing(model,worlds,seed):
    """Actual serial incremental execution of learned table and neural head, no cached predictions."""
    table=model.hard_table();r=np.random.default_rng(seed+1947);head=model.head;rows=[]
    # Fixed-depth arm gets exact per-root optimal depth as an externally supplied schedule.
    for w in worlds[:12]:
        A,k,g=w['A'],w['k'],w['g'];desc=torch.from_numpy(w['desc']);fixed=int(w['fixed'].argmax());ids=r.integers(w['n'],size=24)
        for arm in ('root_oracle','automaton'):
            times=[];nets=[];counts=[]
            for rep in range(3):
                start=time.perf_counter_ns();total=0.;steps=0;calls=0
                for id in ids:
                    a=b=t=0
                    while True:
                        if arm=='root_oracle' and t<fixed:d=fixed-t
                        else:
                            meta=torch.tensor([max(g-t,0)/MAX,max(k-max(t,g),0)/MAX,t/MAX,float(a),float(b)]);z=head(torch.cat((desc,meta)));calls+=1
                            if arm=='root_oracle' or t==k or float(z[1:].max())<=0:
                                total+=int(w['gain'][id])*(float(z[0])>0)-t*w['c'];steps+=t;break
                            d=min(H[int(z[1:].argmax())],k-t)
                        for _ in range(d):
                            o=w['ops'][t];bit=(int(id)>>(k-t-1))&1
                            if t<g:a=int(table[o,a,bit])
                            else:b=int(table[o,b,bit])
                            t+=1
                times.append((time.perf_counter_ns()-start)/1e3/len(ids));nets.append((total-HEAD*calls)/len(ids));counts.append([steps/len(ids),calls/len(ids)])
            rows.append(dict(root=w['root'],arm=arm,us_per_assignment=float(np.median(times)),net=nets[0],loops=counts[0][0],heads=counts[0][1]))
    return rows


def summary(rows):
    return {'arms':{a:{k:float(np.mean([r['arms'][a][k] for r in rows])) for k in rows[0]['arms'][a]} for a in rows[0]['arms']},'state':{a:{k:float(np.mean([r['state'][a][k] for r in rows])) for k in rows[0]['state'][a]} for a in rows[0]['state']}}


def planning(rows,split):
    out=[]
    for root in sorted(set(r['root'] for r in rows)):
        rr=[r for r in rows if r['root']==root];effects=[];shams=[]
        for r in rr:
            a=r['arms'];s=r['scale'];v=Fraction(a['automaton']['net']);ss=[Fraction(a[f'automaton_sham{i}']['net']) for i in range(4)];effects.append((v-max(Fraction(a['root_oracle']['net']),*ss))/s);shams.extend((ss[i]-ss[j])/s for i in range(4) for j in range(i))
        out.append(dict(unit_id=str(root),paired_effect=str(sum(effects)/len(effects)),sham_effects=list(map(str,shams))))
    return dict(schema_version=1,experiment_id='LDT14-'+split,independent_unit='generated world root; shared training weights across worlds',alpha='1/20',scientific_min_effect='1/20',target_effect='1/10',measurement_resolution='1/10000',sham_quantile='19/20',sham_confidence='19/20',planned_comparisons=4,confirm_units_planned=128,pilot_from_development_only=True,heldout_sealed=False,units_independent=False,pilot=out)


def main():
    p=argparse.ArgumentParser();p.add_argument('--epochs',type=int,default=16);p.add_argument('--seeds',type=int,nargs='+',default=[61,62]);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);ws={s:[world(r,s) for r in ids] for s,ids in SPLITS.items()};runs=[]
    for seed in a.seeds:
        start=time.perf_counter();m,l,c=train_models(ws['train'],seed,a.epochs);print('trained',seed,round(time.perf_counter()-start,2),flush=True)
        record={'seed':seed,'loss':l,'transition_counts':c,'learned_table':m['automaton'].hard_table().tolist(),'table_accuracy':float((m['automaton'].hard_table()==TABLE).mean())}
        for s in ('dev','depth','grammar'):
            record[s]=[evaluate(m,w,seed) for w in ws[s]];print('scored',seed,s,flush=True)
        record['timing']=live_timing(m['automaton'],ws['grammar'],seed);runs.append(record)
        torch.save({k:v.state_dict() for k,v in m.items()},a.out/f'models-{seed}.pt')
        result=dict(evidence='synthetic CPU pilot; learned transitions with mechanism supervision; no native BPD intervention',epochs=a.epochs,seeds=a.seeds,roots={s:list(z) for s,z in SPLITS.items()},parameters={k:sum(p.numel() for p in v.parameters()) for k,v in m.items()},runs=runs,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        for s in ('dev','depth','grammar'):
            rows=[r for z in runs for r in z[s]];result[s]=summary(rows);(a.out/f'preflight-{s}.json').write_text(json.dumps(planning(rows,s),indent=2)+'\n')
        (a.out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({s:result[s] for s in ('depth','grammar')},indent=2))

if __name__=='__main__':main()
