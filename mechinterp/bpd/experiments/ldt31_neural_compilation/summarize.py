"""Export deterministic compact counts and full checkpoint metadata; timings are archival."""
import csv,json,hashlib,statistics,math
from pathlib import Path
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 r=json.loads((HERE/'receipt.json').read_text());m=json.loads((HERE/'membership_receipt.json').read_text());ch=json.loads((HERE/'challenge_receipt.json').read_text());rows=r['rows'];assert len(rows)==4
 raw=[dict(seed=z['seed'],mode=z['arm'],**q) for z in rows for q in z['root_rows']];arms=list(raw[0]['arms']);fields=list(raw[0]['arms'][arms[0]])
 core=[k for k in raw[0] if k!='arms'];header=core+[a+'|'+f for a in arms for f in fields]
 with (HERE/'root_rows.csv').open('w',newline='') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(header)
  for q in raw:w.writerow([q[k] for k in core]+[q['arms'][a][k] for a in arms for k in fields])
 def aggregate(rr):
  n=sum(q['n'] for q in rr);out={'n':n,**{k:sum(q[k] for q in rr) for k in ['neural_correct','proposal_correct','proposal_agrees_neural','decoded_consistent','decoded_transitions']}}
  out['arms']={a:{f:sum(q['arms'][a][f] for q in rr) for f in fields} for a in arms};return out
 meta={k:v for k,v in r.items() if k!='rows'};meta['rows']=[{k:v for k,v in z.items() if k!='root_rows'} for z in rows]
 summary=dict(schema='ldt31-compact/v1',metadata=meta,overall=aggregate(raw),by_family={k:aggregate([q for q in raw if q['family']==k]) for k in r['panels']},by_checkpoint={f'{z["seed"]}-{z["arm"]}':aggregate(z['root_rows']) for z in rows},membership={"rows":[{'seed':q['seed'],'radius':q['radius'],'candidates':q['candidates'],'enumeration_seconds':q['enumeration_seconds'],'pool_seconds':q['pool_seconds'],'arms':{k:{f:v for f,v in a.items() if f!='trace'} for k,a in q['arms'].items()}} for q in m['rows']],"outside_cases":len(m['outside_family']),"outside_wrong_cases":sum(x['wrong']>0 for x in m['outside_family']),"outside_wrong":sum(x['wrong'] for x in m['outside_family']),"outside_certified":sum(x['certified'] for x in m['outside_family']),"checks":m['checks']},challenge=ch['summary'],preflight=json.loads((HERE/'preflight_result.json').read_text()))
 summary['files']={k:sha(HERE/k) for k in ['experiment.py','membership.py','challenge.py','summarize.py','root_rows.csv','membership_receipt.json','challenge_receipt.json','preflight_input.json','preflight_result.json','ldt17/preflight_current.py']};summary['full_receipt_sha256']=sha(HERE/'receipt.json');summary['prior_bundle_sha256']=sha(Path('/mnt/data/ldt17_reproducibility.zip')) if Path('/mnt/data/ldt17_reproducibility.zip').exists() else None
 (HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
 print('rows',len(raw),'n',summary['overall']['n'],'csv', (HERE/'root_rows.csv').stat().st_size)
if __name__=='__main__':main()
