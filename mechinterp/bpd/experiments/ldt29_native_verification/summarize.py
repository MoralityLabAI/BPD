#!/usr/bin/env python3
"""Validate all raw timing receipts and summarize root-level medians, stdlib only."""
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
import argparse

KINDS = ('sparse_repeat','sparse_fresh','dense_repeat','dense_unique','mixed')
MODES = ('scalar','avx','byte','packed','support_cold','guard')
FIELDS = ('init_us','prime_us','verify_us','proof_us','build_us','pattern_us','teardown_us',
          'cache_peak_requested_bytes','cache_live_requested_bytes','peak_payload_bound','hits','misses',
          'pattern_hits','pattern_misses','direct_functions','support_functions','allocations','column_builds')

def digest(b):
    return hashlib.sha256(b).hexdigest(), hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()

def summarize(base, manifest):
    source = (base/'bench.cpp').read_bytes()
    assert digest(source)==(manifest['source_sha256'],manifest['source_git_blob'])
    output = {'schema':'ldt29-native-summary-v1','source_sha256':manifest['source_sha256'],'runs':{}}
    for name, md in manifest['files'].items():
        p=base/'receipts'/name
        assert digest(p.read_bytes())==(md['sha256'],md['git_blob']),name
        groups=defaultdict(list); seen=set(); proofs=coverage=0
        with p.open(newline='') as f:
            for row in csv.DictReader(f):
                m,root,trial,warm,requests,states,cap=(int(row[k]) for k in ('m','root','trial','warm','requests','states','cap'))
                kind,mode=row['kind'],row['mode']
                key=(m,kind,root,trial,warm,mode)
                assert key not in seen and m in (8,10) and kind in KINDS and mode in MODES and warm in (0,1)
                assert 0<=root<md['roots_per_kind'] and 0<=trial<md['trials']
                assert states==sum(math.comb(m,k)*2**k for k in range(5)) and cap==md['payload_cap'] and requests==md['requests_per_pass']
                seen.add(key)
                z={k:float(row[k]) for k in FIELDS}
                assert all(math.isfinite(v) and v>=0 for v in z.values())
                assert z['proof_us']<=z['verify_us']+1e-8 and z['cache_live_requested_bytes']<=z['cache_peak_requested_bytes']
                assert z['peak_payload_bound']<=cap and (z['prime_us']>0 if warm else z['prime_us']==0)
                z['us_per_proof']=(z['verify_us']+(0 if warm else z['init_us']+z['teardown_us']))/requests
                z['two_pass_amortized_us']=(z['init_us']+z['prime_us']+z['verify_us']+z['teardown_us'])/((1+warm)*requests)
                z['proof_only_us_per_proof']=z['proof_us']/requests
                z['priming_us_per_proof']=z['prime_us']/requests
                groups[(m,kind,warm,mode,root)].append(z)
                proofs+=(1+warm)*requests; coverage+=(1+warm)*requests*states
        assert len(seen)==md['rows']==2*len(KINDS)*len(MODES)*2*md['roots_per_kind']*md['trials']
        if md['stderr'] is not None:
            assert md['stderr']==f'coverage_checks={coverage} proof_checks={proofs}'
        root_medians=defaultdict(list)
        for (m,kind,warm,mode,root),rows in groups.items():
            assert len(rows)==md['trials']
            root_medians[m,kind,warm,mode].append({'root':root,**{k:statistics.median(r[k] for r in rows) for k in rows[0]}})
        cells=[]
        for (m,kind,warm,mode),roots in sorted(root_medians.items()):
            assert len(roots)==md['roots_per_kind']
            med={k:statistics.median(r[k] for r in roots) for k in roots[0] if k!='root'}
            cells.append({'m':m,'kind':kind,'warm':warm,'mode':mode,'median':med,'root_latency_us':{str(x['root']):x['us_per_proof'] for x in sorted(roots,key=lambda x:x['root'])}})
        output['runs'][name]={'host':md['host'],'payload_cap':md['payload_cap'],'rows':len(seen),'coverage_comparisons_from_complete_rows':coverage,'proof_checks_from_complete_rows':proofs,'cells':cells}
    return output

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');args=parser.parse_args()
    base=Path(__file__).resolve().parent
    manifest=json.loads((base/'manifest.json').read_text()); out=summarize(base,manifest)
    if args.check:
        assert out==json.loads((base/'summary.json').read_text()),'summary mismatch'
    else:
        (base/'summary.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:{j:v[j] for j in ('rows','coverage_comparisons_from_complete_rows','proof_checks_from_complete_rows')} for k,v in out['runs'].items()}))
if __name__=='__main__':main()
