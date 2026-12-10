"""User-authorized RTX 3050 cross-host replay supervisor; pinned gym unchanged."""
import json, os, subprocess, sys, time
from pathlib import Path
import psutil

out=Path(sys.argv[1]).resolve(); out.mkdir(parents=True,exist_ok=False)
lease=os.environ.get('VRAMORAMA_LEASE')
if not lease: raise SystemExit('no VRAMorama lease')
from research.bpd_foundations.rlt_gpu01.supervise import confirm_lease
confirm_lease(lease)
os.environ.update(CUBLAS_WORKSPACE_CONFIG=':4096:8',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1',DORY_RLT_COOL_TO_C='78')
print(f'cross-host replay lease={lease}; no elapsed-time limit (user authorized)',flush=True)
start=time.monotonic(); owner=psutil.Process()
def sample(stage):
    gpu=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=name,temperature.gpu,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=5).strip()
    name,temp,free,util=[s.strip() for s in gpu.split(',')]
    members=[owner]+owner.children(recursive=True); working=0
    for p in members:
        try: working+=p.memory_info().rss
        except psutil.Error: pass
    ram=psutil.virtual_memory().available
    size=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
    with (out/'telemetry.jsonl').open('a',encoding='utf8') as f: f.write(json.dumps(dict(stage=stage,elapsed=time.monotonic()-start,gpu=name,temp_c=int(temp),free_mib=int(free),util_pct=int(util),working=working,ram_free=ram,output_bytes=size))+'\n')
    if 'RTX 3050' not in name or int(temp)>=87 or int(free)<512: raise RuntimeError('GPU guard '+gpu)
    if working>4*2**30 or ram<2*2**30+max(0,4*2**30-working) or size>2*2**30: raise RuntimeError('host RAM or output guard')
def stage(name,args):
    print(name+' started',flush=True); sample(name)
    code=None; failure=None
    with (out/(name+'.log')).open('w',encoding='utf8') as f:
        p=subprocess.Popen([sys.executable,'-B','-u',*args],stdout=f,stderr=subprocess.STDOUT)
        try:
            while p.poll() is None:
                time.sleep(1); sample(name)
            code=p.returncode
        except Exception as e:
            failure=repr(e)
            for q in reversed(psutil.Process(p.pid).children(recursive=True)):
                try: q.kill()
                except psutil.Error: pass
            p.kill(); p.wait()
        finally:
            (out/(name+'.status.json')).write_text(json.dumps(dict(exit_code=code,guard_failure=failure,elapsed=time.monotonic()-start),indent=2))
    print(name, 'exit',code,'guard',failure,flush=True)
    if code!=0 or failure: raise SystemExit(1)

def gym(name,*args): stage(name,[str(Path(__file__).with_name('run_3050_replay.py')),'--device','cuda','--lease-id',lease,'--out',str(out/name),*map(str,args)])
def audit(name):
    # Exact pinned audit assertions; convert the NumPy boolean only for JSON output.
    expr='import json,sys; from pathlib import Path; from research.bpd_foundations.rlt_gpu04.audit import audit; r=audit(Path(sys.argv[1])); r["advancement"]=bool(r["advancement"]); print(json.dumps(r,indent=2))'
    stage(name+'-audit',['-c',expr,str(out/name)])
if len(sys.argv)>2:
    previous=Path(sys.argv[2]).resolve()
    smoke=previous.parent/'cuda-smoke'/'receipt.json'
    print(f'hash-verified resume from {previous}; reusing prior CUDA smoke {smoke}',flush=True)
    gym('cross-host-replay','--smoke-receipt',smoke,'--resume-from',previous)
else:
    gym('cuda-smoke','--smoke'); audit('cuda-smoke')
    gym('cross-host-replay','--smoke-receipt',out/'cuda-smoke'/'receipt.json')
audit('cross-host-replay')
