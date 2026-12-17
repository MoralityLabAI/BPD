"""LDT15 neural pilot: output-only training, behavioral extraction, activation decoding."""
import argparse
import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from exact import Machine, gate_machine, learn, separating_word, compile_plan, simulate, worlds

TEACHER = gate_machine(0)
BOS = 8
WIDTH = 32


class Net(nn.Module):
    def __init__(self, kind):
        super().__init__(); self.kind=kind; self.emb=nn.Embedding(9,WIDTH)
        if kind=='gru': self.core=nn.GRU(WIDTH,WIDTH,batch_first=True)
        else:
            self.core=nn.TransformerEncoderLayer(WIDTH,4,64,dropout=0,batch_first=True,activation='gelu',norm_first=True)
            pos=torch.arange(80)[:,None];freq=torch.exp(torch.arange(0,WIDTH,2)*(-math.log(10000)/WIDTH))
            pe=torch.zeros(80,WIDTH);pe[:,0::2]=torch.sin(pos*freq);pe[:,1::2]=torch.cos(pos*freq);self.register_buffer('pos',pe)
            self.norm=nn.LayerNorm(WIDTH)
        self.head=nn.Linear(WIDTH,1)

    def forward(self,x):
        h=self.emb(x)
        if self.kind=='gru': h=self.core(h)[0]
        else:
            h=h+self.pos[:x.shape[1]];mask=torch.ones(x.shape[1],x.shape[1],dtype=torch.bool,device=x.device).triu(1)
            for _ in range(2): h=self.core(h,src_mask=mask)
            h=self.norm(h)
        return self.head(h).squeeze(-1),h


def random_words(seed,n,lo,hi):
    r=random.Random(seed);return [tuple(r.randrange(8) for _ in range(r.randint(lo,hi))) for _ in range(n)]


def make_batch(rng,batch,L):
    x=rng.integers(0,8,size=(batch,L));s=np.zeros(batch,dtype=int);y=np.zeros((batch,L+1),np.float32)
    T=np.array(TEACHER.T);Y=np.array(TEACHER.Y)
    for t in range(L): s=T[s,x[:,t]];y[:,t+1]=Y[s]
    return torch.from_numpy(np.c_[np.full(batch,BOS),x]),torch.from_numpy(y)


def fit(kind,seed,steps):
    torch.manual_seed(seed);rng=np.random.default_rng(seed+9182);m=Net(kind);opt=torch.optim.AdamW(m.parameters(),lr=.003);start=time.perf_counter()
    for step in range(steps):
        x,y=make_batch(rng,96,int(rng.integers(4,13)));p,_=m(x);loss=nn.functional.binary_cross_entropy_with_logits(p,y);opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
        if step in (steps//2-1,steps-1):print('fit',kind,seed,step+1,float(loss.detach()),round(time.perf_counter()-start,2),flush=True)
    return m.eval(),float(loss.detach())


class Query:
    def __init__(self,m): self.m=m;self.cache={};self.n=0
    @torch.no_grad()
    def outputs(self,words,hidden=False):
        if not words:return ([],[]) if hidden else []
        vals=np.empty(len(words),np.int64);hs=np.empty((len(words),WIDTH),np.float32) if hidden else None
        groups={}
        for i,w in enumerate(words):groups.setdefault(len(w),[]).append(i)
        for L,ix in groups.items():
            for j in range(0,len(ix),256):
                part=ix[j:j+256];x=torch.tensor([[BOS,*words[i]] for i in part],dtype=torch.long);z,h=self.m(x);vals[part]=(z[:,-1]>0).numpy()
                if hidden:hs[part]=h[:,-1].numpy()
        return (vals,hs) if hidden else vals.tolist()
    def __call__(self,ws):
        miss=list(dict.fromkeys(w for w in ws if w not in self.cache));self.n+=len(miss)
        self.cache.update(zip(miss,self.outputs(miss)));return [self.cache[w] for w in ws]


def accuracy(a,b):return float(np.mean(np.asarray(a)==np.asarray(b)))


def audit(m,kind,seed):
    query=Query(m)
    search=[w for L in range(4) for w in itertools.product(range(8),repeat=L)]+random_words(7100,1024,4,12)+random_words(7101,512,13,24)
    search_y=query(search);candidates=[]
    def eq(h):
        pred=[h.answer(w) for w in search];acc=accuracy(pred,search_y);candidates.append((acc,h));bad=[w for w,a,b in zip(search,pred,search_y) if a!=b]
        return min(bad,key=len) if bad else None
    hyp,trace=learn(tuple(range(8)),query,eq,state_cap=24,rounds=48)
    if candidates: best,h=max(candidates,key=lambda t:(t[0],-len(t[1].Y)))
    else: h=Machine([[0]*8],[int(np.mean(search_y)>.5)]);best=accuracy([h.answer(w) for w in search],search_y)
    eq_ce=separating_word(TEACHER,h)
    test={s:random_words(rs,2048,lo,hi) for s,rs,lo,hi in [('in_range',7201,4,12),('deep',7202,13,32)]}
    scores={}
    for s,ws in test.items():
        y=query(ws);gold=[TEACHER.answer(w) for w in ws];pred=[h.answer(w) for w in ws];scores[s]={'neural_accuracy':accuracy(y,gold),'machine_accuracy':accuracy(pred,gold),'machine_vs_neural':accuracy(pred,y)}
    # Decode recovered automaton states from actual activations, no latent teacher labels.
    pw=random_words(7301,4096,0,12);_,X=query.outputs(pw,True);labels=np.array([h.state(w) for w in pw]);unique=np.unique(labels)
    clf=None if len(unique)==1 else LogisticRegression(max_iter=300,C=1).fit(X,labels)
    for s,ws in test.items():
        _,X=query.outputs(ws,True);labels=np.array([h.state(w) for w in ws]);z=np.full(len(ws),unique[0]) if clf is None else clf.predict(X)
        rr=random.Random(7302);aa=[rr.randrange(8) for _ in ws];ext=[w+(a,) for w,a in zip(ws,aa)];_,XX=query.outputs(ext,True);zz=np.full(len(ws),unique[0]) if clf is None else clf.predict(XX)
        scores[s]['activation_state_accuracy']=accuracy(z,labels);scores[s]['activation_majority_baseline']=max(np.mean(labels==i) for i in range(len(h.Y)));scores[s]['decoded_transition_consistency']=accuracy(zz,[h.T[i][a] for i,a in zip(z,aa)])
    rows=[]
    for root,pairs,A,c,easy in worlds():
        if easy:continue
        p=compile_plan(h,pairs,A,c);q=compile_plan(TEACHER,pairs,A,c);v=simulate(h,TEACHER,pairs,A,c,p);f=simulate(TEACHER,TEACHER,pairs,A,c,q,True)
        rows.append(dict(root=root,A=A,c=c,adaptive=v,exact_fixed=f,exact_adaptive=q['value']/(1<<len(pairs))))
    return dict(kind=kind,seed=seed,parameters=sum(p.numel() for p in m.parameters()),status=trace['status'],table_membership_queries=trace['queries'],search_examples=len(search),search_agreement=best,states=len(h.Y),machine=h.dump(),equivalent_to_truth=eq_ce is None,shortest_true_counterexample=eq_ce,learner_trace=trace,scores=scores,decisions=rows,mean_policy_value=float(np.mean([x['adaptive']['value'] for x in rows])),mean_fixed_value=float(np.mean([x['exact_fixed']['value'] for x in rows])),mean_oracle_value=float(np.mean([x['exact_adaptive'] for x in rows])))


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=700);p.add_argument('--seeds',type=int,nargs='+',default=[81,82]);p.add_argument('--out',type=Path,default=Path('neural_receipt.json'));a=p.parse_args();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);rows=[]
    for seed in a.seeds:
        for kind in ('gru','looped_transformer'):
            m,loss=fit(kind,seed,a.steps);r=audit(m,kind,seed);r['training_loss']=loss;rows.append(r);torch.save(m.state_dict(),a.out.parent/f'{kind}-{seed}.pt');a.out.write_text(json.dumps(dict(evidence='output-only trained synthetic neural pilot; finite neural equivalence sample; not native BPD',steps=a.steps,seeds=a.seeds,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),rows=rows),indent=2)+'\n');print(json.dumps({k:r[k] for k in ('kind','seed','states','status','search_agreement','equivalent_to_truth','scores','mean_policy_value','mean_fixed_value','mean_oracle_value')}),flush=True)

if __name__=='__main__':main()
