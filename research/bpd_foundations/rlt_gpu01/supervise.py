"""External leased run supervisor. Only terminates its own child tree."""
import json, os, subprocess, sys, time
from pathlib import Path
import psutil

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(sys.argv[1]).resolve(); OUT.mkdir(parents=True,exist_ok=False)
lease=os.environ.get('VRAMORAMA_LEASE')
if not lease: raise SystemExit('missing VRAMorama lease')
vram=r'C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe'
ledger=subprocess.run([vram,'leases'],capture_output=True,text=True)
(OUT/'lease.txt').write_text(ledger.stdout+'\n'+ledger.stderr)
if ledger.returncode or lease[:8] not in ledger.stdout: raise SystemExit('lease not visible in ledger: '+lease)
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
start=time.monotonic(); py=sys.executable
telemetry=OUT/'telemetry.jsonl'
def stage(name,args):
    with (OUT/(name+'.log')).open('w',encoding='utf8') as log, telemetry.open('a',encoding='utf8') as tel:
        p=subprocess.Popen([py,*args],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        reason=None
        while p.poll() is None:
            elapsed=time.monotonic()-start
            mem=psutil.virtual_memory().available
            try:
                proc=psutil.Process(p.pid); group=[proc]+proc.children(recursive=True)
                rss=sum(q.memory_info().rss for q in group if q.is_running())
            except psutil.Error: rss=0
            stat=subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
            try: temp,used,free=map(int,stat.stdout.strip().split(',')[:3])
            except Exception: reason='GPU telemetry unavailable'; temp=used=free=None
            size=sum(f.stat().st_size for f in OUT.rglob('*') if f.is_file())
            data=dict(stage=name,elapsed=elapsed,available_ram=mem,working_set=rss,temp=temp,gpu_used_mib=used,gpu_free_mib=free,output_bytes=size)
            tel.write(json.dumps(data)+'\n'); tel.flush()
            if elapsed>=2700: reason='45 minute deadline'
            elif mem<2*2**30: reason='host free memory below 2 GiB'
            elif rss>4*2**30: reason='host working set above 4 GiB'
            elif size>2*2**30: reason='output above 2 GiB'
            elif temp is not None and temp>=82: reason='GPU temperature at or above 82 C'
            if reason:
                for q in reversed(group if rss else []):
                    try: q.terminate()
                    except psutil.Error: pass
                try: p.terminate(); p.wait(timeout=10)
                except Exception: p.kill()
                break
            time.sleep(1)
        rc=p.wait()
    (OUT/(name+'.status.json')).write_text(json.dumps(dict(returncode=rc,stop_reason=reason,elapsed=time.monotonic()-start),indent=2))
    return rc==0 and not reason

def run(name,args):
    ok=stage(name,args)
    print(name, 'passed' if ok else 'FAILED',flush=True)
    return ok
smoke=OUT/'cuda-smoke'; dev=OUT/'development'; replay=OUT/'replay'
if not run('cuda-smoke',['-m','research.bpd_foundations.rlt_gpu01.gym','--device','cuda','--lease-id',lease,'--smoke','--out',str(smoke)]): sys.exit(1)
if not run('smoke-audit',['-m','research.bpd_foundations.rlt_gpu01.audit',str(smoke)]): sys.exit(2)
if not run('development',['-m','research.bpd_foundations.rlt_gpu01.gym','--device','cuda','--lease-id',lease,'--smoke-receipt',str(smoke/'receipt.json'),'--out',str(dev)]): sys.exit(3)
if not run('development-audit',['-m','research.bpd_foundations.rlt_gpu01.audit',str(dev)]): sys.exit(4)
if time.monotonic()-start < 2600:
    if not run('replay',['-m','research.bpd_foundations.rlt_gpu01.gym','--device','cuda','--lease-id',lease,'--smoke-receipt',str(smoke/'receipt.json'),'--out',str(replay)]): sys.exit(5)
    if not run('replay-audit',['-m','research.bpd_foundations.rlt_gpu01.audit',str(replay)]): sys.exit(6)
else: (OUT/'replay-skipped.txt').write_text('Insufficient time remaining under 45-minute deadline.\n')
