"""LDT33-35: proof-carrying output-only state cover compiler and controls."""
from campaign import *
from collections import Counter
from statistics import mean,median

def certify_suite(m,n,mq):
 # Constant output: if any contrary output is reachable, its shortest
 # access path visits at most n states, hence length at most n-1.
 m=minimize(m)
 if m.n>n:return 'bound_contradiction',None,m
 tests=(w for d in range(n) for w in product(A,repeat=d)) if m.n==1 else suite(m,n)
 for w in tests:
  if mq(w)!=m.out(w):return 'counterexample',w,m
 return 'certified',None,m

def proof_words(m,n):return (w for d in range(n) for w in product(A,repeat=d)) if m.n==1 else suite(m,n)

def find_cover(mq,n,p,stop_at_bound=True):
 # Return an exhaustive set of distinguishable access representatives, or
 # a conformance-certified smaller machine. Teacher labels always queried.
 S={E};W={E}
 if p is not None:
  p=minimize(p)
  for w in access(p).values():S.update(w[:i] for i in range(len(w)+1))
  for w in suffixes(p):W.update(w[i:] for i in range(len(w)+1))
 for _ in range(128):
  ss=sorted(S,key=lambda x:(len(x),x));ee=sorted(W,key=lambda x:(len(x),x));R={}
  def row(w):
   if w not in R:R[w]=tuple(mq(w+e) for e in ee)
   return R[w]
  reps={}
  for s in ss:reps.setdefault(row(s),s)
  if len(reps)>n:return dict(status='bound_contradiction')
  if len(reps)==n and stop_at_bound:
   sig=list(reps);P=list(reps.values());c=dict(P=P,W=ee,sig=sig,start=0,Y=[s[ee.index(E)] for s in sig],allowed=[[set(range(n)) for _ in A] for _ in range(n)])
   assert P[0]==E
   for i in range(n):
    for a in A:
     for j,w in enumerate(ee):
      v=P[i]+(a,)+w
      if v in mq.memo:c['allowed'][i][a].intersection_update(s for s in list(c['allowed'][i][a]) if sig[s][j]==mq.memo[v])
     check(c['allowed'][i][a],'cover contradicted')
   return dict(status='cover',cover=c)
  added=False
  for s in ss:
   for a in A:
    if row(s+(a,)) not in reps:S.add(s+(a,));added=True;break
   if added:break
  if added:continue
  for s,t in combinations(ss,2):
   if row(s)!=row(t):continue
   for a in A:
    x,y=row(s+(a,)),row(t+(a,))
    if x!=y:W.add((a,)+ee[next(i for i in range(len(ee)) if x[i]!=y[i])]);added=True;break
   if added:break
  if added:continue
  rr=list(reps);idx={v:i for i,v in enumerate(rr)};h=machine([[idx[row(reps[r]+(a,))] for a in A] for r in rr],[r[ee.index(E)] for r in rr],idx[row(E)])
  st,w,h=certify_suite(h,n,mq)
  if st=='certified':return dict(status=st,hyp=h)
  if st!='counterexample':return dict(status=st)
  S.update(w[:i] for i in range(len(w)+1))
 return dict(status='iteration_limit')

def coverage_certificate(c,mq):
 return dict(representatives=c['P'],suffixes=c['W'],signature=c['sig'],start=c['start'],outputs=c['Y'],allowed=[[sorted(z) for z in row] for row in c['allowed']],evidence=[[w,y] for w,y in mq.memo.items()])

def verify_cover_proof(cert,n):
 # Independent transcript checker, no truth table. Reconstruct every row
 # solely from observed suffixes. Allowed sets may conservatively enlarge
 # a surviving set but must never omit any still-consistent state.
 P=list(map(tuple,cert['representatives']));W=list(map(tuple,cert['suffixes']));T={}
 for w,y in cert['evidence']:
  w=tuple(w);check(y in (0,1) and all(a in A for a in w));check(w not in T or T[w]==y);T[w]=y
 check(len(P)==n and len(set(P))==n and E in W and E in P and len(set(W))==len(W));check(cert['start']==P.index(E));sig=[tuple(T[p+w] for w in W) for p in P];check(len(set(sig))==n);check(sig==[tuple(x) for x in cert['signature']]);check([s[W.index(E)] for s in sig]==cert['outputs'])
 allowed=cert['allowed'];check(len(allowed)==n)
 for i,row in enumerate(allowed):
  check(len(row)==len(A))
  for a,H0 in enumerate(row):
   H=set(H0);check(H and H<=set(range(n)))
   consistent={j for j in range(n) if all(P[i]+(a,)+w not in T or T[P[i]+(a,)+w]==sig[j][k] for k,w in enumerate(W))}
   check(consistent and consistent<=H,'excluded consistent successor')
 return True

def full_machine(c):return machine([[next(iter(h)) for h in row] for row in c['allowed']],c['Y'],c['start'])

def select_edge(c,kind,plan,r):
 n=len(c['P']);choices=[(i,a) for i in range(n) for a in A if len(c['allowed'][i][a])>1]
 if not choices:return None
 if kind=='random':return r.choice(choices)
 # Operation-level robust demand; prioritize groups that can be completed.
 freq=[sum(w.count(a) for w in plan) for a in A]
 if kind=='frequency':return max(choices,key=lambda e:(freq[e[1]],-e[0],-e[1]))
 # Cost-aware grouping: use remaining signature-separation entropy proxy.
 return max(choices,key=lambda e:(freq[e[1]]/(1+sum(math.ceil(math.log2(len(c['allowed'][i][e[1]]))) for i in range(n))),-e[0],-e[1]))

def run(p,t,n,seed,kind,record=False):
 mq=MQ(t.out);start=time.perf_counter();r=find_cover(mq,n,p);setup=mq.calls;init=time.perf_counter()-start;test=panel(seed+10000,192);plan=panel(seed+20000,48);rr=random.Random(seed);rows=[];proof_checks=0;states=0
 if r['status']=='certified':
  h=r['hyp'];check(separate(h,t) is None);check(all(w in mq.memo and mq.memo[w]==h.out(w) for w in proof_words(h,n)));proof={'type':'conformance','bound':n,'hyp':h.obj(),'evidence':[[w,mq.memo[w]] for w in proof_words(h,n)]}
  for b in (0,8,16,24,32,48,64,96):rows.append(dict(budget=b,queries=mq.calls,certified=len(test),n=len(test)))
  proof_checks+=1
 else:
  check(r['status']=='cover',r['status']);c=r['cover'];nedge=0
  for b in (0,8,16,24,32,48,64,96):
   while mq.calls-setup<b:
    ij=select_edge(c,kind,plan,rr)
    if ij is None:break
    edge(c,*ij,mq);nedge+=1;check(nedge<=n*8*(n-1))
   proof=coverage_certificate(c,mq);check(verify_cover_proof(proof,n));proof_checks+=1;states+=partial_audit(c,t)
   y=[route(c,w) for w in test];check(all(z is None or z==t.out(w) for z,w in zip(y,test)));rows.append(dict(budget=b,queries=mq.calls,certified=sum(z is not None for z in y),n=len(test)))
  while (ij:=select_edge(c,kind,plan,rr)) is not None:edge(c,*ij,mq)
  h=full_machine(c);check(separate(h,t) is None);proof={'type':'cover','bound':n,**coverage_certificate(c,mq)};check(verify_cover_proof(proof,n));proof_checks+=1
 return dict(status=r['status'],setup=setup,**mq.stats(),rows=rows,proof_checks=proof_checks,product_states=states,compiled=h.obj(),proof=proof if record else None),dict(seconds=time.perf_counter()-start,setup_seconds=init,oracle_seconds=mq.seconds)

def main():
 inp=json.loads((H/'inputs.json').read_text());cs,P=cases(inp);rows=[];timing=[];packets=[];rejections=0
 for i,(id,kind,s,t,n) in enumerate(cs):
  p=P[s];arms={}
  for a in ('random','frequency','group'):
   res,tm=run(p,t,n,44001+i,a,record=a=='group');proof=res.pop('proof');arms[a]=res;timing.append(dict(id=id,arm=a,**tm))
   if a=='group':
    # Separate the teacher table from the agent-facing prompt and from the
    # verified solution. This export is an interactive synthetic gym.
    packets.append(dict(id=id,split='development' if kind in ('original','prior_two_edit') else 'pilot',bound=n,proposal=p.obj(),proof=proof,solution=res['compiled'],target=t.obj()))
    if proof['type']=='cover' and rejections==0:
     import copy
     bad=copy.deepcopy(proof);bad['allowed'][0][0]=[]
     for z in (bad,dict(proof,start=(proof['start']+1)%n),dict(proof,signature=[[0]*len(proof['suffixes'])]*n),dict(proof,evidence=[])):
      try:verify_cover_proof(z,n)
      except (AssertionError,KeyError):rejections+=1
      else:raise AssertionError('tamper accepted')
  rows.append(dict(id=id,kind=kind,bound=n,seed=s,arms=arms))
  if i%24==0:print('cover',i,id,{a:v['calls'] for a,v in arms.items()},flush=True)
 # Matched timing: repeat compiler algorithms on the exact same cases,
 # exclude long-panel scoring, partial audit and certificate export.
 # Selector: obtain cover from supplied proposal seeds; if found, complete
 # each edge using suffix tests. Otherwise accept checked smaller machine.
 latency=[]
 for i,(id,kind,s,t,n) in enumerate(cs):
  p=P[s];vals={a:[] for a in ('proposal_then_lstar','cover_compile')};calls={}
  for rep in range(5):
   order=list(vals);random.Random(45001+i*7+rep).shuffle(order)
   for a in order:
    mq=MQ(t.out);st=time.perf_counter()
    if a=='proposal_then_lstar':
     status,w,h=certify_suite(p,n,mq)
     if status!='certified':status,h,_,_=lstar(mq,n,p)
     check(status=='certified')
    else:
     res=find_cover(mq,n,p)
     if res['status']=='cover':
      c=res['cover']
      for i0 in range(n):
       for a0 in A:
        while len(c['allowed'][i0][a0])>1:edge(c,i0,a0,mq)
      h=full_machine(c);check(verify_cover_proof(coverage_certificate(c,mq),n))
     else:check(res['status']=='certified');h=res['hyp']
    elapsed=time.perf_counter()-st;check(separate(t,h) is None);vals[a].append(elapsed);calls[a]=mq.calls
  latency.append(dict(id=id,kind=kind,calls=calls,seconds=vals))
 r=dict(schema='LDT33-cover-compiler/v1',source_sha256=sha(__file__),campaign_sha256=sha(H/'campaign.py'),input_sha256=sha(H/'inputs.json'),rows=rows,checks=dict(cases=len(rows),proofs=sum(x['proof_checks'] for r in rows for x in r['arms'].values()),product_states=sum(x['product_states'] for r in rows for x in r['arms'].values()),panel_outputs=sum(q['n'] for r in rows for x in r['arms'].values() for q in x['rows']),tamper_rejections=rejections,matched_latency_equivalence=len(latency)*5*2),limits='Trusted deterministic state bound required. State cover may need fresh representative/suffix discovery; if bound not reached, exact bounded-state conformance for a smaller model. All arms use oracle labels only; target tables used solely for separate audit. Measured timing is local Python CPU oracle simulation, not external/neural latency. No new model-causal claim.')
 (H/'cover_receipt.json').write_text(json.dumps(r,separators=(',',':'))+'\n');(H/'cover_timing.json').write_text(json.dumps(dict(partial=timing,matched=latency),indent=2)+'\n');(H/'cover_gym.jsonl').write_text(''.join(json.dumps(p,separators=(',',':'))+'\n' for p in packets));print('COVER DONE',r['checks'],flush=True)
if __name__=='__main__':main()
