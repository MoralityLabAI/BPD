"""Compare frozen lens predictions with the same-state coda controls."""
import argparse,json
from collections import defaultdict
from pathlib import Path
import numpy as np

def main():
 p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('coda',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
 main=json.loads((a.run/'evaluation-results/aggregate.json').read_text());c=json.loads((a.coda/'results.json').read_text());groups=defaultdict(list)
 for r in c['rows']:groups[r['arm']].append(r)
 result={'scope':'development only; coda reads full same-prompt sequence and was parity checked','controls':{},'paired':{}}
 for arm,rows in groups.items():
  roots=defaultdict(list)
  for r in rows:roots[r['root_id']].append(float(r['top1']))
  root={k:float(np.mean(v)) for k,v in roots.items()};result['controls'][arm]={'root_scores':root,'top1':float(np.mean(list(root.values()))),'top10':float(np.mean([r['top10_hit'] for r in rows])),'nll':float(np.mean([r['nll'] for r in rows])),'by_visit':{str(v):float(np.mean([r['top1'] for r in rows if r['visit']==v])) for v in (29,41)}}
  for key,score in main['results'].items():
   m=score['root_scores']
   if m.keys()!=root.keys():raise ValueError('root roster mismatch')
   d={k:m[k]-root[k] for k in m};result['paired'][f'{key} minus {arm}']={'difference':float(np.mean(list(d.values()))),'wins':sum(x>0 for x in d.values()),'losses':sum(x<0 for x in d.values()),'ties':sum(x==0 for x in d.values()),'by_root':d}
 a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
