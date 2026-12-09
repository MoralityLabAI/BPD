"""Supervise one CUDA child under an inherited VRAMorama lease."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import psutil
from research.bpd_foundations.overnight3050.thermal_limits import query_limit

p=argparse.ArgumentParser()
p.add_argument('--log-dir',type=Path,required=True);p.add_argument('--watch',type=Path,required=True)
p.add_argument('--deadline',type=float,required=True);p.add_argument('--vramorama',type=Path,required=True)
p.add_argument('--temperature-limit',type=int,default=82)
p.add_argument('command',nargs=argparse.REMAINDER)
a=p.parse_args();cmd=a.command[1:] if a.command and a.command[0]=='--' else a.command
if not cmd or a.deadline<=time.time() or a.deadline>time.time()+300:p.error('command and deadline within five minutes required')
lease=os.environ.get('VRAMORAMA_LEASE')
def verify():
    ledger=json.loads(subprocess.check_output([str(a.vramorama),'leases','--json'],text=True,timeout=10))
    if not lease or not any(x.get('id')==lease and x.get('state')=='admitted' and x.get('vram_mib',0)>=3072 for x in ledger.get('leases',[])):
        raise RuntimeError('inherited 3 GiB lease not admitted')
def sample(proc=None):
    raw=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=temperature.gpu,memory.used,memory.free',
          '--format=csv,noheader,nounits'],text=True,timeout=5)
    temp,used,free=map(int,raw.strip().split(','))
    available=psutil.virtual_memory().available;rss=0
    if proc is not None:
        q=psutil.Process(proc.pid);tree=[q]+q.children(recursive=True)
        rss=sum(x.memory_info().rss for x in tree if x.is_running())
    size=sum(x.stat().st_size for base in (a.log_dir,a.watch) if base.exists()
             for x in ([base] if base.is_file() else base.rglob('*')) if x.is_file())
    return dict(epoch=time.time(),temp_c=temp,gpu_used_mib=used,gpu_free_mib=free,available_bytes=available,rss_bytes=rss,output_bytes=size)
a.log_dir.mkdir(parents=True,exist_ok=False)
limit,hardware_limits=query_limit(a.temperature_limit)
verify();initial=sample()
if initial['temp_c']>=limit or initial['available_bytes']<2*1024**3 or initial['gpu_free_mib']<3072:
    (a.log_dir/'supervisor.json').write_text(json.dumps({'status':'not_started','initial':initial})+'\n')
    raise SystemExit('resource gate failed before starting CUDA child')
start=time.monotonic();reason=None;max_temp=initial['temp_c'];peak_rss=0;peak_gpu=initial['gpu_used_mib'];min_ram=initial['available_bytes'];last_lease=0
with (a.log_dir/'stdout.log').open('w',encoding='utf8') as log, (a.log_dir/'telemetry.jsonl').open('w',encoding='utf8') as telemetry:
    child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1'})
    while child.poll() is None:
        try:
            data=sample(child);max_temp=max(max_temp,data['temp_c']);peak_rss=max(peak_rss,data['rss_bytes'])
            peak_gpu=max(peak_gpu,data['gpu_used_mib']);min_ram=min(min_ram,data['available_bytes'])
            telemetry.write(json.dumps(data)+'\n');telemetry.flush()
            if data['epoch']-last_lease>15:verify();last_lease=data['epoch']
            reason=('temperature' if data['temp_c']>=limit else 'host memory' if data['available_bytes']<2*1024**3 else
                    'RSS cap' if data['rss_bytes']>4*1024**3 else 'VRAM cap' if data['gpu_used_mib']>3072 else
                    'output cap' if data['output_bytes']>2*1024**3 else 'deadline' if data['epoch']>=a.deadline else None)
            if reason:
                q=psutil.Process(child.pid);tree=[q]+q.children(recursive=True)
                for process in reversed(tree):
                    try:process.terminate()
                    except psutil.Error:pass
                break
            time.sleep(1)
        except psutil.NoSuchProcess:break
        except Exception as exc:
            reason='telemetry or lease failure: '+repr(exc);child.terminate();break
    try:code=child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill();code=child.wait()
receipt=dict(command=cmd,lease_id=lease,initial=initial,deadline=a.deadline,exit_code=code,stop_reason=reason,
             requested_temperature_limit_c=a.temperature_limit,effective_temperature_limit_c=limit,hardware_limits_c=hardware_limits,
             wall_seconds=time.monotonic()-start,maximum_sampled_temp_c=max_temp,peak_sampled_rss_bytes=peak_rss,
             peak_sampled_gpu_mib=peak_gpu,minimum_sampled_available_bytes=min_ram)
(a.log_dir/'supervisor.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt));sys.exit(code if reason is None else 1)
