"""Matched compiler timing and oracle-cost sensitivity. All arms use same
constant-output shortcut. No neural inference or external oracle measured."""
from cover_compiler import *
from statistics import median,mean

def main():
 inp=json.loads((H/'inputs.json').read_text());cs,P=cases(inp);rows=[];audits=0;test_queries=0
 for i,(id,kind,s,t,n) in enumerate(cs):
  p=P[s];arms={a:[] for a in ('cold_optimized','warm_optimized','proposal_first_optimized','cover_compile','proposal_first_cover')};counts={};symbols={}
  for trial in range(7):
   order=list(arms);random.Random(46001+i*11+trial).shuffle(order)
   for a in order:
    mq=MQ(t.out);st=time.perf_counter();status=None;h=None
    if a.startswith('proposal_first'):
     status,w,h=certify_suite(p,n,mq)
    if status!='certified':
     stop=a in ('cover_compile','proposal_first_cover');r=find_cover(mq,n,None if a=='cold_optimized' else p,stop_at_bound=stop)
     if r['status']=='cover':
      c=r['cover']
      for j in range(n):
       for k in A:
        while len(c['allowed'][j][k])>1:edge(c,j,k,mq)
      h=full_machine(c);check(verify_cover_proof(coverage_certificate(c,mq),n))
     else:
      check(r['status']=='certified');h=r['hyp']
    elapsed=time.perf_counter()-st
    check(separate(t,h) is None);audits+=1
    arms[a].append(elapsed);check(a not in counts or counts[a]==mq.calls);counts[a]=mq.calls;symbols[a]=mq.symbols
  rows.append(dict(id=id,kind=kind,calls=counts,symbols=symbols,times=arms));test_queries+=sum(counts.values())
  if i%32==0:print('economics',i,id,counts,flush=True)
 groups={'all':rows,'prior_two_edit':[x for x in rows if x['kind']=='prior_two_edit'],'fresh':[x for x in rows if x['kind'] not in ('original','prior_two_edit')],'original':[x for x in rows if x['kind']=='original']};summary={}
 for name,rs in groups.items():
  summary[name]={}
  for a in arms:
   summary[name][a]=dict(calls=mean(x['calls'][a] for x in rs),symbols=mean(x['symbols'][a] for x in rs),mean_root_median_us=mean(median(x['times'][a])*1e6 for x in rs),median_root_median_us=median(median(x['times'][a])*1e6 for x in rs),modeled_cost_us={str(price):mean(median(x['times'][a])*1e6+price*x['calls'][a] for x in rs) for price in (0,1,10,100,1000)})
 # A conformance sample cannot establish an unknown state bound. Finite random
 # challenges bound disagreement only under the declared iid distribution.
 challenges={str(q):1-.01**(1/q) for q in (8,32,128,512)}
 r=dict(schema='LDT35-oracle-economics/v1',source_sha256=sha(__file__),cover_source_sha256=sha(H/'cover_compiler.py'),input_sha256=sha(H/'inputs.json'),rows=rows,summary=summary,checks=audits,challenge_mismatch_upper_99pct=challenges,limits='Seven randomized serial timing trials per synthetic case. Median per case then mean/median across cases. Includes teacher simulation, compile, conformance and cover certificate check; excludes independent product equivalence audit and fixture generation. Modeled extra external membership price is added to actual local time; not measured external latency. Same two proposal families; no statistical or neural-causal claim.')
 (H/'economics_receipt.json').write_text(json.dumps(r,indent=2)+'\n');print('DONE economics',audits,flush=True)
if __name__=='__main__':main()
