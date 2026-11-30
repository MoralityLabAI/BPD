"""Independent archive audit; use campaign.py, cover_compiler.py,
noise_control.py and economics.py to regenerate observations separately.
Timing values are observations, not deterministic replay targets.
"""
from campaign import *
from cover_compiler import verify_cover_proof, proof_words
from statistics import mean,median

def main():
 inp=json.loads((H/'inputs.json').read_text());cs,P=cases(inp);truth={id:(t,n) for id,kind,s,t,n in cs};a=json.loads((H/'receipt.json').read_text());b=json.loads((H/'cover_receipt.json').read_text());c=json.loads((H/'noise_receipt.json').read_text());d=json.loads((H/'economics_receipt.json').read_text());v=0;proofs=0
 for rec,src in [(a,'campaign.py'),(b,'cover_compiler.py'),(c,'noise_control.py'),(d,'economics.py')]:check(rec['source_sha256']==sha(H/src));check(rec['input_sha256']==sha(H/'inputs.json'))
 check(b['campaign_sha256']==sha(H/'campaign.py'));check(c['cover_source_sha256']==d['cover_source_sha256']==sha(H/'cover_compiler.py'))
 for rs in (a['cases'],b['rows']):
  check(len(rs)==len(truth) and {x['id'] for x in rs}==set(truth))
  for x in rs:
   t,n=truth[x['id']];check(x['bound']==n)
   for p in x['arms'].values():
    h=machine(**p.get('hyp',p.get('compiled')));check(h.n<=n and separate(h,t) is None);v+=1
 for name in ('gym.jsonl','cover_gym.jsonl'):
  data=[json.loads(s) for s in (H/name).read_text().splitlines()];check(len(data)==len(truth) and {x['id'] for x in data}==set(truth))
  for x in data:
   t,n=truth[x['id']];p=x.get('proof');h=machine(**x.get('compiled_policy',x.get('solution')));check(separate(h,t) is None)
   if p and p['type']=='cover':
    check(verify_cover_proof(p,n));check(all(len(q)==1 for row in p['allowed'] for q in row));q=machine([[z[0] for z in row] for row in p['allowed']],p['outputs'],p['start']);check(separate(h,q) is None);ev=p['evidence']
   else:
    ev=p['evidence'] if p else x['membership_evidence'];m={tuple(w):y for w,y in ev};ws=proof_words(h,n) if p else suite(h,n);check(all(w in m and m[w]==h.out(w) for w in ws))
   check(all(t.out(w)==y for w,y in ev));proofs+=1
 check(len(c['rows'])==len(truth)*3);check(c['union_bound_per_run']<=.01)
 for arm,z in c['summary'].items():
  rr=[r for r in c['rows'] if r['arm']==arm];check(z['wrong_certificates']==sum(r['wrong_certificate'] for r in rr));check(z['certified']==sum(r['status']=='certified' for r in rr))
 for r in d['rows']:
  check(set(r['calls'])==set(r['times']));check(all(len(t)==7 and min(t)>0 for t in r['times'].values()))
 groups={'all':d['rows'],'prior_two_edit':[r for r in d['rows'] if r['kind']=='prior_two_edit'],'fresh':[r for r in d['rows'] if r['kind'] not in ('original','prior_two_edit')],'original':[r for r in d['rows'] if r['kind']=='original']}
 for group,rr in groups.items():
  for arm,z in d['summary'][group].items():
   check(z['calls']==mean(r['calls'][arm] for r in rr));check(z['mean_root_median_us']==mean(median(r['times'][arm])*1e6 for r in rr));check(all(cost==mean(median(r['times'][arm])*1e6+float(price)*r['calls'][arm] for r in rr) for price,cost in z['modeled_cost_us'].items()))
 print(json.dumps(dict(verified=True,machines=v,archived_proofs=proofs,noisy_rows=len(c['rows']),timing_trials=sum(len(t) for r in d['rows'] for t in r['times'].values()))))
if __name__=='__main__':main()
