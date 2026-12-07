"""LT-07W: offline-first native S/V execution harness.

No network access, checkpoint downloads, new roots, or training.
Default action is a cache inventory and immutable plan, not execution.
Explicit --execute runs only the previously registered benign cases.
"""
import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[2]
PACKAGE='Manifold.gym.looptrace07_native'
S=ROOT/'LT07S_REGISTRATION.json'
V=ROOT/'LT07V_REGISTRATION.json'
CHECKPOINTS={
 'gaoxin492':('gaoxin492/TinyRecursiveModels-Sudoku-Extreme-att','step_21700'),
 'yagizdevre':('yagizdevre/trm-sudoku-extreme-att','model.pt')}
MIN_FREE_BYTES=4*1024**3

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def read(path):return json.loads(path.read_text(encoding='utf-8'))
def write_new(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as f:
        json.dump(data,f,indent=2,allow_nan=False);f.write('\n')

def cache_dirs(env,home):
    dirs=[]
    for key in ('HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE'):
        if env.get(key):dirs.append(Path(env[key]).expanduser())
    if env.get('HF_HOME'):dirs.append(Path(env['HF_HOME']).expanduser()/'hub')
    if env.get('XDG_CACHE_HOME'):dirs.append(Path(env['XDG_CACHE_HOME']).expanduser()/'huggingface/hub')
    dirs.append(home/'.cache/huggingface/hub')
    # Explicit user paths may point to other mounted host caches.
    return list(dict.fromkeys(d.resolve() for d in dirs))

def candidates(model,cache_roots):
    repo,file=CHECKPOINTS[model];relative='models--'+repo.replace('/','--')
    return sorted({p for d in cache_roots for p in (d/relative/'snapshots').glob('*/'+file) if p.is_file()},key=str)

def resolve(model,expected,explicit,dirs):
    paths=[explicit] if explicit is not None else candidates(model,dirs)
    checked=[];valid=[];seen={}
    for p in paths:
        p=p.expanduser().absolute()
        try:
            actual=p.resolve(strict=True)
            if not actual.is_file():raise ValueError('not a file')
            if actual not in seen:seen[actual]=sha(actual)
            h=seen[actual]
            checked.append({'path':str(p),'sha256':h,'matches':h==expected})
            if h==expected:valid.append(p)
        except (OSError,ValueError) as e:
            checked.append({'path':str(p),'error':str(e),'matches':False})
    # All valid candidates have exactly the same expected bytes.
    selected=valid[0] if valid else None
    return {'checkpoint':model,'expected_sha256':expected,'candidates':checked,
            'path':str(selected) if selected else None,
            'status':'VERIFIED' if selected else 'BLOCKED_MISSING_OR_HASH_MISMATCH'}

def source_locks():
    files=[S,V,ROOT/'LT07L_REGISTRATION.json',ROOT/'checkpoint_monitor.py',
        ROOT/'checkpoint_monitor_replay.py',ROOT/'precision_semantics.py',
        ROOT/'precision_semantics_replay.py',ROOT/'noise_null_audit.py',
        ROOT/'LT07T_REGISTRATION.json',ROOT/'supervise.py',ROOT/'fit_sudoku.py',
        ROOT/'visit_atlas.py',ROOT/'monitor_root.py',ROOT/'native_portability_run.py',
        REPO/'mechinterp/loopscope02/scripts/trm_sudoku.py']
    return {p.relative_to(REPO).as_posix():sha(p) for p in files}

def tasks(out,s,v,stages):
    result=[]
    assert list(s['native_models'])==v['native_models']
    for model in s['native_models']:
        if 'monitor' in stages:
            base=out/'monitor';m=base/model
            for seed in s['calibration_seeds']+s['evaluation_seeds']:
                result.append({'stage':'monitor','model':model,'seed':seed,'mode':None,
                  'module':PACKAGE+'.checkpoint_monitor','output_base':base,
                  'folder':m/str(seed),'resource':m/f'{seed}.resource.json',
                  'expected_status':'ALL_ADMITTED','archive':'measurements.npz',
                  'archive_hash':'measurements_sha256'})
        if 'precision' in stages:
            base=out/'precision';m=base/model
            for seed in v['seeds']:
                for mode in v['modes']:
                    case=f'{seed}-{mode}'
                    result.append({'stage':'precision','model':model,'seed':seed,'mode':mode,
                      'module':PACKAGE+'.precision_semantics','output_base':base,
                      'folder':m/case,'resource':m/(case+'.resource.json'),
                      'expected_status':'PROMOTED_DELIVERY_PASSED','archive':'responses.npz',
                      'archive_hash':'responses_sha256'})
    return result

def describe(t):
    return {k:str(v) if isinstance(v,Path) else v for k,v in t.items()}

def resource_ok(r):
    return (r.get('exit_code')==0 and r.get('limit_exceeded') is None
        and 0<=r.get('elapsed_seconds',float('inf'))<=25.5
        and 0<=r.get('sampled_peak_rss_bytes',float('inf'))<=6*1024**3)

def status(t,expected):
    folder=t['folder'];resource=t['resource']
    log=resource.with_suffix('.log')
    if not (folder.exists() or resource.exists() or log.exists()):
        return 'PENDING',None
    try:
        r=read(folder/'receipt.json');res=read(resource)
        if not resource_ok(res):raise ValueError('child resource/exit gate failed')
        if r['status']!=t['expected_status']:raise ValueError('child scientific-engineering status failed')
        ident=r['identity']
        if ident['model']!=t['model'] or ident['checkpoint_sha256']!=expected:
            raise ValueError('checkpoint identity mismatch')
        if t['stage']=='monitor':
            if r['seed']!=t['seed'] or ident['registration_sha256']!=sha(S):
                raise ValueError('monitor root/registration mismatch')
        else:
            if r['root']['seed']!=t['seed'] or r['mode']!=t['mode'] or r['registration_sha256']!=sha(V):
                raise ValueError('precision root/mode/registration mismatch')
        if sha(folder/t['archive'])!=r[t['archive_hash']]:raise ValueError('array archive mismatch')
        return 'RECEIPT_PRESENT',None
    except (OSError,ValueError,KeyError,TypeError) as e:
        return 'PRESERVED_FAILURE',f'{type(e).__name__}: {e}'

def command(t,path):
    child=[sys.executable,'-m',t['module'],'--model',t['model'],
          '--checkpoint',path,'--seed',str(t['seed']),'--out',str(t['output_base'])]
    if t['mode']:child+=['--mode',t['mode']]
    return [sys.executable,'-m',PACKAGE+'.supervise','--receipt',str(t['resource']),*child]

def execute_task(t,path,expected):
    # Recheck content before each subprocess; no unverified fallback.
    if sha(Path(path))!=expected:raise ValueError('checkpoint changed after preflight')
    t['resource'].parent.mkdir(parents=True,exist_ok=True)
    log=t['resource'].with_suffix('.log')
    with log.open('x',encoding='utf-8') as f:
        subprocess.run(command(t,path),cwd=REPO,stdout=f,stderr=subprocess.STDOUT,check=False,
                       env=child_env())
    return status(t,expected)

def child_env():
    return {**os.environ,'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
            'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
            'PYTHONUNBUFFERED':'1','PYTHONOPTIMIZE':'','PYTHONPATH':str(REPO)}

def audit(out,stage):
    base=out/stage;name='checkpoint_monitor_replay' if stage=='monitor' else 'precision_semantics_replay'
    summary=base/'summary.json'
    if summary.exists():
        r=read(summary)
        if r.get('failures'):return 'PRESERVED_AUDIT_FAILURE'
        # A summary is immutable but verify the current archive again in
        # a new uniquely named receipt rather than overwriting anything.
        summary=base/f'audit-replay-{time.time_ns()}.json'
    log=summary.with_suffix('.log')
    with log.open('x',encoding='utf-8') as f:
        r=subprocess.run([sys.executable,'-m',PACKAGE+'.'+name,
             '--runs',str(base),'--out',str(summary)],cwd=REPO,
             stdout=f,stderr=subprocess.STDOUT,env=child_env(),check=False)
    return 'AUDIT_PASSED' if r.returncode==0 and summary.exists() and not read(summary).get('failures') else 'AUDIT_FAILED'

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',action='append',default=[],metavar='MODEL=PATH')
    p.add_argument('--cache-dir',action='append',type=Path,default=[],help='existing HF hub cache directory')
    p.add_argument('--stage',choices=('monitor','precision','all'),default='all')
    p.add_argument('--execute',action='store_true')
    a=p.parse_args();out=a.out.expanduser().resolve()
    if not __debug__:p.error('assertions must be enabled')
    s=read(S);v=read(V)
    explicit={}
    for item in a.checkpoint:
        model,sep,path=item.partition('=')
        if not sep or model not in CHECKPOINTS or not path or model in explicit:p.error('invalid/duplicate MODEL=PATH')
        explicit[model]=Path(path)
    dirs=cache_dirs(os.environ,Path.home())+[d.expanduser().resolve() for d in a.cache_dir]
    inventory={m:resolve(m,h,explicit.get(m),dirs) for m,h in s['native_models'].items()}
    stages=['monitor','precision'] if a.stage=='all' else [a.stage]
    planned=tasks(out,s,v,stages)
    locks=source_locks()
    env={'python':sys.version,'executable':sys.executable,'platform':sys.platform,
         'dependencies':{n:importlib.util.find_spec(n) is not None for n in ('numpy','torch','psutil','scipy')}}
    plan={'schema':'lt07w/native-portability-handoff/v1','scope':'registered benign native S/V engineering only',
        'source_locks':locks,'inventory':inventory,'environment':env,'stages':stages,
        'cases':[describe(t) for t in planned],'new_independent_roots':0,
        'limitations':['cached checkpoints only','no scientific confirmation','no operational safety claim']}
    out.mkdir(parents=True,exist_ok=True)
    write_new(out/f'preflight-{time.time_ns()}.json',plan)
    print(json.dumps({'inventory':{m:z['status'] for m,z in inventory.items()},
          'cases':len(planned),'dependencies':env['dependencies'],'execute':a.execute}),flush=True)
    if not a.execute:return 0 if all(z['path'] for z in inventory.values()) else 2
    if not all(z['path'] for z in inventory.values()) or not all(env['dependencies'].values()):
        print('BLOCKED: missing verified checkpoint or dependency; no native runs started');return 2
    if shutil.disk_usage(out).free<MIN_FREE_BYTES:
        print('BLOCKED: less than 4 GiB free');return 2
    identity={'source_locks':locks,'checkpoint_sha256':{m:z['expected_sha256'] for m,z in inventory.items()},
              'environment':env}
    marker=out/'execution-lock.json'
    if marker.exists():
        if read(marker)!=identity:raise ValueError('execution identity changed; use new output root')
    else:write_new(marker,identity)
    outcomes=[]
    for t in planned:
        expected=s['native_models'][t['model']]
        state,reason=status(t,expected)
        if state=='PENDING':
            if shutil.disk_usage(out).free<MIN_FREE_BYTES:
                state,reason='BLOCKED_DISK','less than 4 GiB free'
            else:
                try:state,reason=execute_task(t,inventory[t['model']]['path'],expected)
                except (OSError,ValueError) as e:state,reason='PRESERVED_FAILURE',str(e)
        result={**describe(t),'status':state,'reason':reason}
        outcomes.append(result);print(json.dumps({'model':t['model'],'seed':t['seed'],'mode':t['mode'],'status':state,'reason':reason}),flush=True)
    audits={}
    for stage in stages:
        z=[r for r in outcomes if r['stage']==stage]
        audits[stage]=audit(out,stage) if all(r['status']=='RECEIPT_PRESENT' for r in z) else 'INCOMPLETE_NO_IMPUTATION'
    result={'cases':outcomes,'audits':audits,'execution_lock_sha256':sha(marker),
            'scope':plan['scope'],'new_independent_roots':0}
    write_new(out/f'run-summary-{time.time_ns()}.json',result)
    print(json.dumps({'cases':len(outcomes),'receipts_present':sum(r['status']=='RECEIPT_PRESENT' for r in outcomes),'audits':audits}))
    return 0 if all(x=='AUDIT_PASSED' for x in audits.values()) else 2
if __name__=='__main__':raise SystemExit(main())
