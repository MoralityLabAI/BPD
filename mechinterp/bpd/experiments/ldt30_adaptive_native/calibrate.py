#!/usr/bin/env python3
"""Freeze calibration from LDT29 Xeon timing archives, never from LDT30 test rows."""
import argparse,csv,hashlib,json,statistics
from pathlib import Path
from collections import defaultdict
KINDS=['sparse_repeat','sparse_fresh','dense_repeat','dense_unique','mixed']
MODES=['avx','byte','packed','support_cold','guard']
BLOBS={8192:'cf794bc820c38770ce4e7bc5b9a07d867b7d3004',65536:'e92feac5c25c06b323f6b173d800317c2a539801'}
def blob(b):return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def build(paths):
    out={'schema':'ldt30-calibration-v1','kinds':KINDS,'modes':MODES,'dimension':10,'capacities':[]}
    for cap,path in zip((8192,65536),paths):
        raw=path.read_bytes();assert blob(raw)==BLOBS[cap]
        groups=defaultdict(list); seen=set()
        for r in csv.DictReader(raw.decode().splitlines()):
            if int(r['m'])!=10 or r['mode'] not in MODES:continue
            k=(r['kind'],r['mode'],int(r['warm']),int(r['root']));key=k+(int(r['trial']),);assert key not in seen;seen.add(key)
            assert int(r['cap'])==cap
            us=float(r['verify_us']);warm=int(r['warm'])
            if not warm:us+=float(r['init_us'])+float(r['teardown_us'])
            groups[k].append(us/int(r['requests']))
        assert len(seen)==5*5*2*3*5 and all(len(v)==5 for v in groups.values())
        costs=[[[statistics.median(statistics.median(groups[k,mode,w,root]) for root in range(3)) for w in (0,1)] for mode in MODES] for k in KINDS]
        averages=[statistics.mean(costs[k][a][0] for k in range(5)) for a in range(5)]
        out['capacities'].append({'cap':cap,'source_blob':BLOBS[cap],'source_sha256':hashlib.sha256(raw).hexdigest(),'costs_us':costs,'best_fixed':MODES[min(range(5),key=averages.__getitem__)]})
    return out

def header(data):
    s=['// Generated from pinned LDT29 Xeon archives by calibrate.py.','static constexpr double CAL[2][5][5][2] = {']
    for c in data['capacities']:
        s.append('  {')
        for kind in c['costs_us']:
            s.append('    {'+', '.join('{'+', '.join(format(v,'.17g') for v in x)+'}' for x in kind)+'},')
        s.append('  },')
    s.extend(['};','static constexpr int CAL_FIXED[2] = {'+', '.join(str(MODES.index(c['best_fixed'])) for c in data['capacities'])+'};',''])
    return '\n'.join(s)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input8',type=Path,default=Path('../ldt29_native_verification/receipts/xeon_8k.csv'));p.add_argument('--input64',type=Path,default=Path('../ldt29_native_verification/receipts/xeon_64k.csv'));p.add_argument('--check',action='store_true');args=p.parse_args()
    d=build([args.input8,args.input64]);j=json.dumps(d,indent=2)+'\n';h=header(d)
    if args.check:assert Path('calibration.json').read_text()==j and Path('calibration.h').read_text()==h
    else:Path('calibration.json').write_text(j);Path('calibration.h').write_text(h)
    print(json.dumps({'calibration_ok':True,'best_fixed':[c['best_fixed'] for c in d['capacities']]}))
