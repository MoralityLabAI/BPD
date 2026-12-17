"""BLC-09B: paired inverse-table representation diagnostic (stdlib)."""
import argparse
import hashlib
import importlib.util
import json
import os
import random
import time
from pathlib import Path
from fractions import Fraction

SEED=202612052500
ARMS=('forward','inverse_search','inverse_indexed','indexed_repeat')
DEPTHS=(4,8)
CAPS=(512,1024)
MODEL='thinkingmachines/Inkling-2-Mini:peft:65536:free'
TRANSPORT_BLOB='1d94e6f6bb9db7a02e8771c38188aa69b11e5aab'

def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def invert(g): return [[row.index(j) for j in range(8)] for row in reversed(g)]
def solve(task):
    g=task['rows'] if task['direction']=='forward' else invert(task['rows'])
    x=task['node']
    for p in g: x=p[x]
    return x

def registry(roots,depths):
    seen=set()
    for root in range(SEED,SEED+roots):
        for depth in depths:
            rng=random.Random(f'blc09b:{root}:{depth}')
            while True:
                g=[rng.sample(range(8),8) for _ in range(depth)]; inv=invert(g)
                hashes={digest(g),digest(inv)}
                if len(hashes)==2 and not hashes&seen and all(int(h,16)%10>=8 for h in hashes):break
            seen.update(hashes); s=rng.randrange(8); y=solve(dict(direction='forward',rows=g,node=s))
            yield dict(root=root,depth=depth,graph=g,graph_hash=digest(g),inverse_hash=digest(inv),start=s,end=y)

def task_for(c,arm):
    if arm=='forward':return dict(direction='forward',rows=c['graph'],node=c['start']),c['end']
    if arm=='inverse_search':return dict(direction='inverse',rows=c['graph'],node=c['end']),c['start']
    if arm in ('inverse_indexed','indexed_repeat'):return dict(direction='forward',rows=invert(c['graph']),node=c['end']),c['start']
    raise ValueError('unknown arm')

def reference(task,cap):return dict(status='ok',answer=solve(task),finish='stop',usage={},latency_s=0.,stop=False)

def load_transport(path):
    b=path.read_bytes(); blob=hashlib.sha1(f'blob {len(b)}\0'.encode()+b).hexdigest()
    if blob!=TRANSPORT_BLOB:raise ValueError('BLC-08 transport source differs from pinned Git blob')
    spec=importlib.util.spec_from_file_location('blc08_transport',path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    if m.MODEL!=MODEL:raise ValueError('unexpected model route')
    return m.transport

def append(path,row):
    with path.open('a') as f:
        f.write(json.dumps(row,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())

def read_rows(path):return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []

def report(rows,planned,backend):
    groups=[]
    for depth,cap,arm in sorted({(r['depth'],r['cap'],r['arm']) for r in rows}):
        rs=[r for r in rows if (r['depth'],r['cap'],r['arm'])==(depth,cap,arm)]
        n=len(rs); exact=sum(r['exact'] for r in rs)
        costs={k:sum(r['response']['usage'][k] for r in rs) if all(k in r['response'].get('usage',{}) for r in rs) else None for k in ('prompt_tokens','completion_tokens','total_tokens')}
        total=costs['total_tokens'];groups.append(dict(depth=depth,cap=cap,arm=arm,n=n,exact=exact,capped=sum(r['response'].get('finish')=='length' for r in rs),usage=costs,tokens_per_exact=total/exact if total is not None and exact else None))
    return dict(evidence=backend,planned=planned,recorded=len(rows),complete=len(rows)==planned,groups=groups)

def behavioral_pilot(rows,roots):
    primary={(r['root'],r['arm']):r for r in rows if r['depth']==4 and r['cap']==512}
    if not all((i,a) in primary for i in range(SEED,SEED+roots) for a in ARMS):return None
    pilot=[]
    for i in range(SEED,SEED+roots):
        x={a:int(primary[i,a]['exact']) for a in ARMS}
        pilot.append(dict(unit_id=str(i),paired_effect=str(x['inverse_indexed']-x['inverse_search']),sham_effects=[str(x['inverse_indexed']-x['indexed_repeat'])]))
    return dict(schema_version=1,experiment_id='BLC-09B-behavioral-only',independent_unit='generator root under one fixed hosted model',alpha='0.05',scientific_min_effect='0.08',target_effect='0.15',measurement_resolution='0',sham_quantile='0.95',sham_confidence='0.95',planned_comparisons=1,confirm_units_planned=64,pilot_from_development_only=True,heldout_sealed=False,units_independent=True,pilot=pilot)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--backend',choices=('reference','inkling'),default='reference');p.add_argument('--roots',type=int,default=8);p.add_argument('--depths',nargs='+',choices=DEPTHS,type=int,default=[4]);p.add_argument('--caps',nargs='+',choices=CAPS,type=int,default=[512]);p.add_argument('--out',type=Path,required=True);p.add_argument('--max-requests',type=int,default=0);p.add_argument('--rps',type=float,default=.5);p.add_argument('--transport',type=Path,default=Path(__file__).resolve().parent.parent/'blc08'/'run.py');a=p.parse_args()
    if not 1<=a.roots<=64 or len(set(a.depths))!=len(a.depths) or len(set(a.caps))!=len(a.caps) or not 0<a.rps<=1:p.error('invalid grid/rate')
    if a.backend=='inkling' and (not os.getenv('TINKER_API_KEY') or a.max_requests<=0):p.error('free endpoint key and request ceiling required')
    transport=reference if a.backend=='reference' else load_transport(a.transport)
    a.out.mkdir(parents=True,exist_ok=True); cfg=dict(backend=a.backend,seed=SEED,roots=a.roots,depths=a.depths,caps=a.caps,model=MODEL,transport=TRANSPORT_BLOB,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    lock=a.out/'config.json'
    if lock.exists() and json.loads(lock.read_text())!=cfg:p.error('campaign configuration differs')
    lock.write_text(json.dumps(cfg,indent=2)+'\n'); journal=a.out/'calls.jsonl'; scores=a.out/'scores.jsonl'
    records=read_rows(journal); starts={r['id']:r for r in records if r['event']=='start'}; ends={r['id']:r['response'] for r in records if r['event']=='end'};rows=read_rows(scores);done={r['id'] for r in rows}
    last=0.;halt=False; planned=a.roots*len(a.depths)*len(a.caps)*len(ARMS)
    for c in registry(a.roots,a.depths):
        grid=[(cap,arm) for cap in a.caps for arm in ARMS];random.Random(f"order:{c['root']}:{c['depth']}").shuffle(grid)
        for cap,arm in grid:
            task,target=task_for(c,arm); cid=digest([cfg,c['graph_hash'],cap,arm]);start=dict(event='start',id=cid,task=task,cap=cap)
            if cid in done:continue
            if cid in starts:
                if starts[cid]!=start:raise RuntimeError('journal mismatch')
                resp=ends.get(cid,dict(status='error',answer=None,usage={},error='unknown_interrupted_attempt',stop=False))
            else:
                if a.backend=='inkling' and len(starts)>=a.max_requests:halt=True;break
                if a.backend=='inkling':time.sleep(max(0.,1/a.rps-(time.monotonic()-last)))
                append(journal,start);starts[cid]=start;last=time.monotonic();resp=transport(task,cap)
                append(journal,dict(event='end',id=cid,response=resp));ends[cid]=resp
            exact=resp.get('status')=='ok' and type(resp.get('answer')) is int and resp['answer']==target
            row=dict(id=cid,root=c['root'],depth=c['depth'],graph_hash=c['graph_hash'],inverse_hash=c['inverse_hash'],cap=cap,arm=arm,target=target,exact=exact,response=resp)
            append(scores,row);rows.append(row);done.add(cid)
            if resp.get('stop'):halt=True;break
        if halt:break
    summary=report(rows,planned,a.backend);(a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if a.backend=='inkling':
        pilot=behavioral_pilot(rows,a.roots)
        if pilot is not None:(a.out/'behavioral_pilot.json').write_text(json.dumps(pilot,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'},indent=2));return 0 if summary['complete'] else 2
if __name__=='__main__':raise SystemExit(main())
