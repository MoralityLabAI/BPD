"""Stdlib replay of archived counts and exact set-valued router soundness.
Does not execute torch or retime the neural checkpoint.
"""
import csv, json, hashlib
from collections import deque
from pathlib import Path
H=Path(__file__).resolve().parent

def separate(T,Y,start,A,B,s0):
 q=deque([(start,s0,())]);seen=set()
 while q:
  s,t,w=q.popleft()
  if (s,t) in seen:continue
  seen.add((s,t))
  if Y[s]!=B[t]:return list(w)
  for a in range(8):q.append((T[s][a],A[t][a],w+(a,)))
 return None

def bfs(T,Y,start,known):
 q=deque([(start,1<<start)]);seen=set()
 while q:
  s,b=q.popleft()
  if (s,b) in seen:continue
  seen.add((s,b));assert b>>s&1
  out={Y[i] for i in range(4) if b>>i&1};assert len(out)!=1 or Y[s] in out
  for a in range(8):
   v=0
   for i in range(4):
    if b>>i&1:v|=(1<<T[i][a]) if known[i][a] else 15
   q.append((T[s][a],v))
 return len(seen)

def main():
 S=json.loads((H/'summary.json').read_text());md=S['metadata']
 for name,digest in S['files'].items():assert hashlib.sha256((H/name).read_bytes()).hexdigest()==digest,name
 with (H/'root_rows.csv').open(newline='') as f:rows=list(csv.DictReader(f))
 assert len(rows)==480 and len({(r['seed'],r['mode'],r['root']) for r in rows})==480
 arms=S['overall']['arms'];fields=list(next(iter(arms.values())))
 def agg(rr):
  n=sum(int(r['n']) for r in rr);o={'n':n,**{k:sum(int(r[k]) for r in rr) for k in ['neural_correct','proposal_correct','proposal_agrees_neural','decoded_consistent','decoded_transitions']}}
  o['arms']={a:{f:sum(int(q[a+'|'+f]) for q in rr) for f in fields} for a in arms};return o
 assert agg(rows)==S['overall']
 for family,v in S['by_family'].items():assert agg([r for r in rows if r['family']==family])==v
 for z in md['rows']:
  a=f"{z['seed']}-{z['arm']}";assert agg([r for r in rows if int(r['seed'])==z['seed'] and r['mode']==z['arm']])==S['by_checkpoint'][a]
 for q in rows:
  n=int(q['n']);b=int(q['neural_correct']);assert 0<=b<=n
  for a in arms:
   x={k:int(q[a+'|'+k]) for k in fields};assert 0<=x['certified']<=n;assert x['corrupted']==0;assert x['correct']==b+x['recovered'];assert x['recovered']==x['cert_neural_disagree'];assert 0<=x['recovered']<=x['certified']
 checks=0
 for z in md['rows']:
  T=z['truth']['trans'];Y=z['truth']['output'];st=z['truth']['start'];local=0
  for p in z['proposals']:
   assert sum(a==b for r,s in zip(T,p['T']) for a,b in zip(r,s))==p['correct_transition_cells'];assert separate(T,Y,st,p['T'],p['Y'],p['start'])==p['task_counterexample']
  for k,c in z['contracts'].items():
   known=c['known'];assert sum(map(sum,known))==c['calls']==int(k.split(':')[1]);local+=bfs(T,Y,st,known)
  assert local==z['exact_bfs_states'];checks+=local
 assert checks==md['exact_bfs_states']
 m=json.loads((H/'membership_receipt.json').read_text());assert len(m['rows'])==4 and len(m['outside_family'])==64
 for z in m['rows']:
  assert z['candidates'] in (97,4561) and z['truth_in_family']
  for a in z['arms'].values():
   left=z['candidates']
   for i,q in enumerate(a['trace'],1):assert q['query']==i and q['before']==left and 0<q['after']<=left and q['reply'] in (0,1);left=q['after']
   assert left==a['remaining'] and len(a['trace'])==a['queries']
   for b,v in a['budgets'].items():assert 0<=v['certified']<=v['n'] and 0<v['remaining']<=z['candidates']
 assert sum(x['wrong'] for x in m['outside_family'])==S['membership']['outside_wrong']
 assert sum(x['certified'] for x in m['outside_family'])==S['membership']['outside_certified']
 ch=json.loads((H/'challenge_receipt.json').read_text());assert ch['summary']==S['challenge'];assert len(ch['rows'])==64
 for n,counts in ch['summary'].items():assert counts['rejected']==sum(x['first_rejection'] is not None and x['first_rejection']<=int(n) for x in ch['rows'])
 print(json.dumps({'verified':True,'root_rows':len(rows),'cases':S['overall']['n'],'bfs':checks,'certificate_counts':sum(a['certified'] for a in arms.values()),'outside_cases':len(m['outside_family'])}))
if __name__=='__main__':main()
