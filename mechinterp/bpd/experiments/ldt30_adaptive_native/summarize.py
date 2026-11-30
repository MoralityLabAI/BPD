#!/usr/bin/env python3
"""Deterministic archived measurement audit; no timing threshold."""
import argparse,csv,hashlib,json,math,statistics
from pathlib import Path
from collections import defaultdict
MODES=['avx','byte','packed','support_cold','guard','light4','table4','table1']
KINDS=['sparse_repeat','sparse_fresh','dense_repeat','dense_unique','mixed','sparse_to_dense','dense_to_sparse','alternating']
COUNTS=['n_avx','n_byte','n_packed','n_support','n_guard']
def digest(p):
 b=p.read_bytes();return {'sha256':hashlib.sha256(b).hexdigest(),'git_blob':hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()}
def summarize(path, roots, trials, requests):
 groups=defaultdict(list);seen=set();proofs=coverage=0
 for r in csv.DictReader(path.open()):
  kind,mode=r['kind'],r['mode'];root,trial,cap,n,states=(int(r[k]) for k in ['root','trial','cap','requests','states'])
  key=(kind,root,trial,cap,mode);assert key not in seen;seen.add(key)
  assert kind in KINDS and mode in MODES and 0<=root<roots and 0<=trial<trials and cap in (8192,65536) and n==requests and states==4521
  x={k:float(v) for k,v in r.items() if k not in ('kind','mode')};assert all(math.isfinite(v) and v>=0 for v in x.values())
  assert sum(x[k] for k in COUNTS)==n and x['peak_payload_bound']<=cap and x['switches']<=n-1
  if mode in MODES[:5]:assert x[COUNTS[MODES.index(mode)]]==n and x['switches']==0 and x['profile_probes']==0
  elif mode=='light4':assert x['profile_probes']==n and x['switches']<=n//4-1
  elif mode=='table4':assert x['profile_probes']==8*n and x['switches']<=n//4-1
  else:assert x['profile_probes']==8*n
  assert x['total_us']+1e-6>=x['first_us']+x['second_us']+x['teardown_us']
  x.update(us_per_proof=x['total_us']/n,selection_us_per_proof=x['selection_us']/n,switch_us_per_proof=x['switch_us']/n,coverage_us_per_proof=x['coverage_us']/n,proof_us_per_proof=x['proof_us']/n,first_us_per_proof=x['first_us']/(n/2),second_us_per_proof=x['second_us']/(n/2),allocation_upper_bytes=x['cache_peak_requested_bytes']+x['history_peak_requested_bytes'])
  groups[cap,kind,mode,root].append(x);proofs+=n;coverage+=n*states
 assert len(seen)==len(KINDS)*len(MODES)*2*roots*trials and all(len(v)==trials for v in groups.values())
 cells={};roots_out={};aggregates={}
 stats=['us_per_proof','selection_us_per_proof','switch_us_per_proof','coverage_us_per_proof','proof_us_per_proof','first_us_per_proof','second_us_per_proof','switches','cache_hits','cache_misses','cache_peak_requested_bytes','history_peak_requested_bytes','allocation_upper_bytes','peak_payload_bound','column_builds','history_clears','profile_probes']+COUNTS
 for cap in (8192,65536):
  z={};rr={};aggregates[str(cap)]={}
  for kind in KINDS:
   z[kind]={};rr[kind]={}
   for mode in MODES:
    rs=[{k:statistics.median(r[k] for r in groups[cap,kind,mode,root]) for k in stats} for root in range(roots)]
    z[kind][mode]={k:statistics.median(r[k] for r in rs) for k in stats};rr[kind][mode]=rs
  cells[str(cap)]=z;roots_out[str(cap)]=rr
  for scope,kinds in [('all',KINDS),('stationary',KINDS[:5]),('shift',KINDS[5:])]:
   avgs={mode:statistics.mean(rr[k][mode][r]['us_per_proof'] for k in kinds for r in range(roots)) for mode in MODES}
   oracle=statistics.mean(min(rr[k][mode][r]['us_per_proof'] for mode in MODES[:5]) for k in kinds for r in range(roots))
   aggregates[str(cap)][scope]={'mean_root_us_per_proof':avgs,'hindsight_per_root_fixed_oracle_us':oracle,'speedup_vs_calibration_guard':{a:avgs['guard']/v for a,v in avgs.items()},'speedup_vs_avx':{a:avgs['avx']/v for a,v in avgs.items()},'root_wins_vs_guard':{a:sum(rr[k][a][r]['us_per_proof']<rr[k]['guard'][r]['us_per_proof'] for k in kinds for r in range(roots)) for a in MODES},'roots':len(kinds)*roots}
 return {'schema':'ldt30-adaptive-native-summary-v1','config':{'roots_per_kind':roots,'trials':trials,'requests':requests,'kinds':KINDS,'modes':MODES},'checks':{'rows':len(seen),'proof_checks':proofs,'coverage_checks':coverage,'support_checks':len(KINDS)*roots*requests*24},'raw':digest(path),'cells':cells,'roots':roots_out,'aggregates':aggregates}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--csv',type=Path,default=Path('receipts/native.csv'));p.add_argument('--roots',type=int,default=4);p.add_argument('--trials',type=int,default=5);p.add_argument('--requests',type=int,default=24);p.add_argument('--check',action='store_true');args=p.parse_args();r=summarize(args.csv,args.roots,args.trials,args.requests);out=json.dumps(r,indent=2)+'\n'
 if args.check:assert Path('summary.json').read_text()==out
 else:Path('summary.json').write_text(out)
 print(json.dumps({'checks':r['checks'],'aggregates':r['aggregates']},indent=2))
