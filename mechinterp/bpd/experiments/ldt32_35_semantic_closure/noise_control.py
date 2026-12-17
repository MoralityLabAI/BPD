"""LDT34: finite bounded oracle error and independent flip control.
Membership-only learner, correctness independently checked against true machine.
"""
from cover_compiler import *
from collections import Counter

def tail(p,r):return sum(math.comb(r,j)*p**j*(1-p)**(r-j) for j in range(r//2+1,r+1))
def repetitions(p,Q,delta):return next(r for r in range(1,1001,2) if Q*tail(p,r)<=delta)
def main():
 inp=json.loads((H/'inputs.json').read_text());cs,P=cases(inp);Q=1024;p=.1;r=repetitions(p,Q,.01);rows=[]
 for i,(id,kind,s,t,n) in enumerate(cs):
  for arm,reps in [('single',1),('iid_majority',r),('bounded_one_flip',3)]:
   rng=random.Random(47001+i);physical=0;logical=0;wrong_answers=0
   def noisy(w):
    nonlocal physical,logical,wrong_answers
    if logical>=Q:raise TimeoutError('logical query cap')
    y=t.out(w);physical+=reps;logical+=1
    if arm=='bounded_one_flip':ys=[y]*3;ys[rng.randrange(3)]^=1
    else:ys=[y^int(rng.random()<p) for _ in range(reps)]
    z=int(sum(ys)>reps//2);wrong_answers+=z!=y;return z
   mq=MQ(noisy);status='abstain';wrong=False
   try:
    out=find_cover(mq,n,P[s]);status=out['status'];h=None
    if status=='cover':
     c=out['cover']
     for j in range(n):
      for a in A:
       while len(c['allowed'][j][a])>1:edge(c,j,a,mq)
     h=full_machine(c);verify_cover_proof(coverage_certificate(c,mq),n);status='certified'
    elif status=='certified':h=out['hyp']
    if status=='certified':wrong=separate(t,h) is not None
   except (AssertionError,KeyError,TimeoutError,IndexError):status='abstain'
   if arm=='bounded_one_flip':check(not wrong and not wrong_answers and (status=='certified' or logical==Q),str((id,status,logical,wrong,wrong_answers)))
   rows.append(dict(id=id,kind=kind,arm=arm,status=status,wrong_certificate=wrong,logical_queries=logical,physical_queries=physical,wrong_logical_answers=wrong_answers))
 summary={}
 for arm in ('single','iid_majority','bounded_one_flip'):
  z=[x for x in rows if x['arm']==arm];summary[arm]=dict(cases=len(z),certified=sum(x['status']=='certified' for x in z),wrong_certificates=sum(x['wrong_certificate'] for x in z),wrong_logical_answers=sum(x['wrong_logical_answers'] for x in z),mean_logical=sum(x['logical_queries'] for x in z)/len(z),mean_physical=sum(x['physical_queries'] for x in z)/len(z),statuses=dict(Counter(x['status'] for x in z)))
 receipt=dict(schema='LDT34-noisy-membership/v1',source_sha256=sha(__file__),cover_source_sha256=sha(H/'cover_compiler.py'),input_sha256=sha(H/'inputs.json'),logical_query_cap=Q,iid_flip_probability=p,repetitions=r,union_bound_per_run=Q*tail(p,r),summary=summary,rows=rows,limits='Known stationary target and valid state bound. Independent Bernoulli flips per physical response for iid arms; adaptivity allowed under cap, union bound per run only. Bounded one flip fixture is deterministic error contract. Persistent systematic error is not protected. Synthetic cases share proposal families and no statistical confirmation claim.')
 (H/'noise_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(summary,r,receipt['union_bound_per_run'],flush=True)
if __name__=='__main__':main()
