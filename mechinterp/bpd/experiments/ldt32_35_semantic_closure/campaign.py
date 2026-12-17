"""LDT32-35: output-only finite-state learning, conformance and partial routing.
No new neural training or causal claim. Requires Python 3 and NumPy for local pools.
"""
from collections import deque
from dataclasses import dataclass
from itertools import product, combinations
from pathlib import Path
import hashlib,json,math,random,time
import numpy as np
H=Path(__file__).resolve().parent; A=tuple(range(8)); E=()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(x,m='check failed'):
 if not x:raise AssertionError(m)
@dataclass(frozen=True)
class M:
 T:tuple;Y:tuple;start:int=0
 @property
 def n(self):return len(self.Y)
 def state(self,w):
  s=self.start
  for a in w:s=self.T[s][a]
  return s
 def out(self,w):return self.Y[self.state(w)]
 def obj(self):return dict(T=self.T,Y=self.Y,start=self.start)
def machine(T,Y,start=0):return M(tuple(tuple(map(int,r)) for r in T),tuple(map(int,Y)),int(start))
def access(m):
 p={m.start:E};q=deque([m.start])
 while q:
  s=q.popleft()
  for a in A:
   t=m.T[s][a]
   if t not in p:p[t]=p[s]+(a,);q.append(t)
 return p
def separate(a,b,s=None,t=None):
 q=deque([(a.start if s is None else s,b.start if t is None else t,E)]);seen=set()
 while q:
  s,t,w=q.popleft()
  if (s,t) in seen:continue
  seen.add((s,t))
  if a.Y[s]!=b.Y[t]:return w
  for c in A:q.append((a.T[s][c],b.T[t][c],w+(c,)))
 return None
def minimize(m):
 states=list(access(m));cl={s:m.Y[s] for s in states}
 while True:
  keys={};z={s:keys.setdefault((m.Y[s],tuple(cl[t] for t in m.T[s])),len(keys)) for s in states}
  if all((z[s]==z[t])==(cl[s]==cl[t]) for s in states for t in states):break
  cl=z
 reps={}
 for s in states:reps.setdefault(z[s],s)
 v=machine([[z[t] for t in m.T[reps[i]]] for i in range(len(reps))],[m.Y[reps[i]] for i in range(len(reps))],z[m.start]);check(separate(m,v) is None);return v
def suffixes(m):
 W={E}
 for s,t in combinations(access(m),2):
  w=separate(m,m,s,t);check(w is not None,'nonminimal');W.add(w)
 return sorted(W,key=lambda x:(len(x),x))
def suite(m,n):
 P=list(access(m).values());W=suffixes(m);check(len(P)<=n);seen=set()
 for d in range(n-len(P)+2):
  for v in product(A,repeat=d):
   for p in P:
    for w in W:
     x=p+v+w
     if x not in seen:seen.add(x);yield x
class MQ:
 def __init__(self,f):self.f=f;self.memo={};self.calls=0;self.symbols=0;self.requests=0;self.seconds=0.
 def __call__(self,w):
  w=tuple(w);self.requests+=1
  if w not in self.memo:
   if self.calls>=20000:raise TimeoutError('membership budget')
   t=time.perf_counter();y=self.f(w);self.seconds+=time.perf_counter()-t;check(y in (0,1));self.memo[w]=int(y);self.calls+=1;self.symbols+=len(w)
  return self.memo[w]
 def stats(self):return dict(calls=self.calls,symbols=self.symbols,requests=self.requests)
def conform(m,n,mq):
 m=minimize(m)
 if m.n>n:return 'bound_contradiction',None,m
 for w in suite(m,n):
  if mq(w)!=m.out(w):return 'counterexample',w,m
 return 'certified',None,m
def certcheck(m,n,transcript):return m.n<=n and all(w in transcript and transcript[w]==m.out(w) for w in suite(m,n))
def lstar(mq,n,p=None):
 S={E};W={E};cex=[];rounds=0
 if p:
  p=minimize(p)
  for w in access(p).values():S.update(w[:i] for i in range(len(w)+1))
  for w in suffixes(p):W.update(w[i:] for i in range(len(w)+1))
 for _ in range(128):
  ss=sorted(S,key=lambda x:(len(x),x));ee=sorted(W,key=lambda x:(len(x),x));R={}
  def row(w):
   if w not in R:R[w]=tuple(mq(w+e) for e in ee)
   return R[w]
  rr={row(s) for s in ss};added=False
  if len(rr)>n:return 'bound_contradiction',None,cex,rounds
  for s in ss:
   for a in A:
    if row(s+(a,)) not in rr:S.add(s+(a,));added=True;break
   if added:break
  if added:continue
  for s,t in combinations(ss,2):
   if row(s)!=row(t):continue
   for a in A:
    x,y=row(s+(a,)),row(t+(a,))
    if x!=y:W.add((a,)+ee[next(i for i in range(len(ee)) if x[i]!=y[i])]);added=True;break
   if added:break
  if added:continue
  reps={}
  for s in ss:reps.setdefault(row(s),s)
  rr=list(reps);idx={v:i for i,v in enumerate(rr)}
  h=machine([[idx[row(reps[r]+(a,))] for a in A] for r in rr],[r[ee.index(E)] for r in rr],idx[row(E)]);rounds+=1
  status,w,h=conform(h,n,mq)
  if status!='counterexample':return status,h,cex,rounds
  cex.append(w);S.update(w[:i] for i in range(len(w)+1))
 return 'iteration_limit',None,cex,rounds
class Local:
 def __init__(self,p):self.p=p;self.banks={};self.timing={}
 def outs(self,T,w):
  z=np.full(len(T),self.p.start,np.uint8);ii=np.arange(len(T))
  for a in w:z=T[ii,z,a]
  return np.array(self.p.Y,np.uint8)[z]
 def get(self,r):
  if r in self.banks:return self.banks[r]
  t=time.perf_counter();p=self.p;z=np.array(p.T,np.uint8).ravel();tables=[z.copy()]
  for k in range(1,r+1):
   for ix in combinations(range(len(z)),k):
    for v in product(*[[j for j in range(p.n) if j!=z[i]] for i in ix]):
     zz=z.copy();zz[list(ix)]=v;tables.append(zz)
  T=np.array(tables,np.uint8).reshape(-1,p.n,8);ws=[w for k in range(4) for w in product(A,repeat=k)];pred=np.stack([self.outs(T,w) for w in ws],axis=1)
  self.banks[r]=(T,ws,pred);self.timing[r]=dict(seconds=time.perf_counter()-t,candidates=len(T),bytes=T.nbytes+pred.nbytes);return self.banks[r]
 def solve(self,mq,n):
  cex=[];exp=[]
  for r in (1,2):
   T,ws,pred=self.get(r);H=np.arange(len(T));active=0
   def filter_all(H):
    for w,y in mq.memo.items():
     H=H[self.outs(T[H],w)==y]
     if not len(H):break
    return H
   H=filter_all(H)
   while len(H):
    if len(H)>1:
     counts=pred[H].sum(0,dtype=np.int32);gain=np.minimum(counts,len(H)-counts)
     if gain.max()>0:
      j=int(gain.argmax());w=ws[j];check(w not in mq.memo);H=H[pred[H,j]==mq(w)];active+=1;continue
     h=machine(T[H[0]],self.p.Y,self.p.start);w=None
     for i in H[1:]:
      w=separate(h,machine(T[i],self.p.Y,self.p.start))
      if w is not None:break
     if w is not None:H=H[self.outs(T[H],w)==mq(w)];active+=1;continue
    h=machine(T[H[0]],self.p.Y,self.p.start);status,w,h=conform(h,n,mq)
    if status=='certified':exp.append([r,len(T),len(H),active]);return status,h,cex,len(exp),exp
    if status=='bound_contradiction':break
    cex.append(w);H=filter_all(H)
   exp.append([r,len(T),len(H),active])
  status,h,ws,k=lstar(mq,n,self.p);return status,h,cex+ws,k,exp

def panel(seed,n):
 r=random.Random(seed);out=[]
 for i in range(n):
  L=r.randrange(12,80)
  if i%4==0:w=tuple(r.randrange(8) for _ in range(L))
  elif i%4==1:w=tuple(r.randrange(8) for _ in range(L-4))+(0,4,1,2)
  elif i%4==2:w=tuple(a for _ in range((L+4)//5) for a in [r.randrange(8)]*5)[:L]
  else:w=(1,)+tuple(r.choice((2,3) if j%2 else (6,7)) for j in range(L-1))
  out.append(w)
 return out
# Partial transition learning: verified n distinct representative signatures
# exhaust all reachable teacher states, so suffix queries identify successors.
def cover(p,n,mq):
 p=minimize(p);P=access(p);W=suffixes(p)
 if len(P)!=n:return None
 sig=[tuple(mq(P[i]+w) for w in W) for i in range(n)]
 if len(set(sig))!=n:return None
 return dict(P=[P[i] for i in range(n)],W=W,sig=sig,start=p.start,Y=[s[W.index(E)] for s in sig],allowed=[[set(range(n)) for _ in A] for _ in range(n)])
def edge(c,i,a,mq):
 H=c['allowed'][i][a];best=max(range(len(c['W'])),key=lambda j:min(sum(c['sig'][s][j] for s in H),sum(1-c['sig'][s][j] for s in H)));y=mq(c['P'][i]+(a,)+c['W'][best]);old=len(H);H.intersection_update([s for s in H if c['sig'][s][best]==y]);check(0<len(H)<old,'inconsistent contract')
def route(c,w):
 H={c['start']}
 for a in w:H={j for i in H for j in c['allowed'][i][a]}
 ys={c['Y'][i] for i in H};return next(iter(ys)) if len(ys)==1 else None
def partial_audit(c,t):
 q=deque([(t.start,frozenset([c['start']]))]);seen=set()
 while q:
  s,H=q.popleft()
  if (s,H) in seen:continue
  seen.add((s,H));check(t.Y[s] in {c['Y'][i] for i in H})
  for a in A:q.append((t.T[s][a],frozenset(j for i in H for j in c['allowed'][i][a])))
 return len(seen)
def partial(p,t,kind,seed):
 mq=MQ(t.out);c=cover(p,4,mq)
 if c is None:return dict(status='cover_failed',**mq.stats())
 r=random.Random(seed);init=mq.calls;plan=panel(seed+100000,96);test=panel(seed+200000,192);freq=[sum(w.count(a) for w in plan) for a in A];mp={p.state(w):i for i,w in enumerate(c['P'])};demand={(i,a):0 for i in range(4) for a in A}
 for w in plan:
  s=p.start
  for a in w:
   e=(mp.get(s,-1),a)
   if e in demand:demand[e]+=1
   s=p.T[s][a]
 rows=[];audit=0;trace=[]
 for b in (0,8,16,24,32,48,64):
  while mq.calls-init<b:
   choices=[(i,a) for i in range(4) for a in A if len(c['allowed'][i][a])>1]
   if not choices:break
   if kind=='random':i,a=r.choice(choices)
   elif kind=='frequency':i,a=max(choices,key=lambda e:(freq[e[1]],-e[0],-e[1]))
   elif kind=='group':i,a=max(choices,key=lambda e:(freq[e[1]]/(1+sum(len(c['allowed'][j][e[1]])>1 for j in range(4))),-e[0],-e[1]))
   else:i,a=max(choices,key=lambda e:(demand[e],-e[0],-e[1]))
   before=mq.calls;edge(c,i,a,mq);trace.append([i,a,mq.calls-before,len(c['allowed'][i][a])]);check(len(trace)<=96)
  audit+=partial_audit(c,t);ys=[route(c,w) for w in test];wrong=sum(y is not None and y!=t.out(w) for y,w in zip(ys,test));check(wrong==0)
  rows.append(dict(budget=b,calls=mq.calls,cells=sum(len(v)==1 for row in c['allowed'] for v in row),certified=sum(y is not None for y in ys),n=len(test),wrong=wrong))
 return dict(status='ok',setup=init,**mq.stats(),rows=rows,audit=audit,trace=trace)

def cases(inp):
 P={q['seed']:machine(q['proposal']['T'],q['proposal']['Y'],q['proposal']['start']) for q in inp['proposals']};out=[]
 for q in inp['proposals']:
  s=q['seed'];t=q['truth'];out.append((f'original-{s}','original',s,machine(t['trans'],t['output'],t['start']),4))
 for q in inp['outside_cases']:
  s=q['seed'];out.append((f"prior-{s}-{q['case']}",'prior_two_edit',s,machine(q['truth'],P[s].Y,P[s].start),4))
 for j in range(48):
  r=random.Random(42001+j);s=81+j%2;p=P[s];T=[list(x) for x in p.T];Y=list(p.Y);st=p.start;kind=['fresh_1','fresh_4','output_drift','start_drift','extra_state','random4'][j%6]
  if kind.startswith('fresh_'):
   for i in r.sample(range(32),int(kind[-1])):T[i//8][i%8]=(T[i//8][i%8]+r.randrange(1,4))%4
  elif kind=='output_drift':Y[r.randrange(4)]^=1
  elif kind=='start_drift':st=(st+r.randrange(1,4))%4
  elif kind=='extra_state':
   src=r.randrange(4);T.append(T[src][:]);Y.append(Y[src]^1);T[r.randrange(4)][r.randrange(8)]=4;T[4][r.randrange(8)]=r.randrange(5)
  else:T=[[r.randrange(4) for a in A] for i in range(4)];Y=[r.randrange(2) for i in range(4)]
  out.append((f'fresh-{j}',kind,s,machine(T,Y,st),len(Y)))
 return out,P

def noise(p):
 q=len(list(suite(minimize(p),4)));rows=[]
 for prob in (.05,.1,.2):
  for r in range(1,1001,2):
   fail=q*sum(math.comb(r,j)*prob**j*(1-prob)**(r-j) for j in range(r//2+1,r+1))
   if fail<=.01:break
  rows.append(dict(p=prob,q=q,repetitions=r,physical_calls=q*r,union_bound=fail))
 count=0
 for y in (0,1):
  for v in product((0,1),repeat=3):
   if sum(a!=y for a in v)<=1:check(int(sum(v)>=2)==y);count+=1
 wrong=machine(p.T,[1-y for y in p.Y],p.start);mq=MQ(wrong.out);status,h,_,_=lstar(mq,4,p);check(status=='certified' and separate(h,p) is not None)
 z=machine([[0]*8],[0]);words=list(suite(z,4));L=max(map(len,words));hidden=machine([[i+1]*8 for i in range(L+1)]+[[L+1]*8],[0]*(L+1)+[1]);check(all(hidden.out(w)==z.out(w) for w in words));check(separate(hidden,z) is not None)
 return dict(iid_bounds=rows,bounded_error_majority_checks=count,persistent_wrong_oracle_certified=True,finite_suite_impossibility=dict(declared_bound=4,actual_states=hidden.n,max_length=L,witness=separate(hidden,z)))

def main():
 inp=json.loads((H/'inputs.json').read_text());cs,P=cases(inp);banks={s:Local(p) for s,p in P.items()};rows=[];times=[];gym=[];parts=[];wrong=[]
 for bank in banks.values():
  for r in (1,2):bank.get(r)
 for i,(id,kind,s,t,n) in enumerate(cs):
  p=P[s];row=dict(id=id,kind=kind,seed=s,bound=n,truth_states=minimize(t).n,arms={})
  for arm in ('cold_lstar','warm_lstar','proposal_then_lstar','local_expand'):
   mq=MQ(t.out);start=time.perf_counter();exp=[]
   if arm=='cold_lstar':status,h,cex,k=lstar(mq,n)
   elif arm=='warm_lstar':status,h,cex,k=lstar(mq,n,p)
   elif arm=='proposal_then_lstar':
    status,w,h=conform(p,n,mq);cex=[];k=0
    if status!='certified':status,h,cex,k=lstar(mq,n,p);cex=([w] if w is not None else [])+cex
   else:status,h,cex,k,exp=banks[s].solve(mq,n)
   times.append(dict(id=id,arm=arm,seconds=time.perf_counter()-start,oracle_seconds=mq.seconds));check(status=='certified',f'{id} {arm} {status}');check(separate(t,h) is None,'false certificate');check(certcheck(h,n,mq.memo),'transcript incomplete')
   row['arms'][arm]=dict(**mq.stats(),rounds=k,cex=cex,expansions=exp,hyp=h.obj())
   if arm=='warm_lstar':gym.append(dict(id=id,split='development' if kind in ('original','prior_two_edit') else 'pilot',alphabet=A,declared_state_bound=n,proposal=p.obj(),membership_evidence=[[w,mq.memo[w]] for w in suite(h,n)],compiled_policy=h.obj(),target=t.obj(),evidence='exact conditional synthetic contract; target for verifier only'))
  rows.append(row)
  if i%16==0:print(i,id,{a:v['calls'] for a,v in row['arms'].items()},flush=True)
  if kind not in ('prior_two_edit','extra_state'):
   for a in ('random','frequency','group','proposal'):parts.append(dict(id=id,kind=kind,arm=a,**partial(p,t,a,43201+i)))
  if kind=='extra_state' and minimize(t).n>4:
   mq=MQ(t.out);status,w,h=conform(p,4,mq);wrong.append(dict(id=id,status=status,wrong_accept=status=='certified' and separate(t,h) is not None,calls=mq.calls))
 r=dict(schema='LDT32-35-closing/v1',source_sha256=sha(__file__),input_sha256=sha(H/'inputs.json'),cases=rows,partial=parts,wrong_bounds=wrong,noise=noise(P[82]),checks=dict(equivalence=len(rows)*4,complete_conformance_certificates=len(rows)*4,partial_product_states=sum(p.get('audit',0) for p in parts),partial_panel_outputs=sum(q['n'] for p in parts for q in p.get('rows',[]))),limits='Synthetic output-only stationary deterministic Moore tasks, valid state bound assumed; prior proposals from two frozen LDT31 checkpoint families. No new neural mechanism, confirmation or statistical independence claim. Local pool construction separately timed. Warm observation tables obtain every label from membership oracle.')
 (H/'receipt.json').write_text(json.dumps(r,separators=(',',':'))+'\n');(H/'timing.json').write_text(json.dumps(dict(rows=times,bank_preparation={s:b.timing for s,b in banks.items()}),indent=2)+'\n');(H/'gym.jsonl').write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in gym));print('DONE',r['checks'],flush=True)
if __name__=='__main__':main()
