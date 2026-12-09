"""Supervise one CPU child under the overnight temperature and resource limits."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import psutil
from research.bpd_foundations.overnight3050.thermal_limits import query_limit

p=argparse.ArgumentParser()
p.add_argument('--log-dir',type=Path,required=True);p.add_argument('--watch',type=Path,required=True)
p.add_argument('--deadline',type=float,required=True);p.add_argument('command',nargs=argparse.REMAINDER)
p.add_argument('--temperature-limit',type=int,default=82)
a=p.parse_args();cmd=a.command[1:] if a.command and a.command[0]=='--' else a.command
if not cmd or a.deadline<=time.time() or a.deadline>time.time()+1200:
    p.error('a command and absolute deadline within 20 minutes are required')
a.log_dir.mkdir(parents=True,exist_ok=False)
def sample(proc=None):
    temp=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=temperature.gpu',
                '--format=csv,noheader,nounits'],text=True,timeout=5).strip())
    available=psutil.virtual_memory().available
    rss=0
    if proc is not None:
        ps=psutil.Process(proc.pid);tree=[ps]+ps.children(recursive=True)
        rss=sum(x.memory_info().rss for x in tree if x.is_running())
    size=sum(x.stat().st_size for base in (a.log_dir,a.watch) if base.exists()
             for x in ([base] if base.is_file() else base.rglob('*')) if x.is_file())
    return dict(epoch=time.time(),temp_c=temp,available_bytes=available,rss_bytes=rss,output_bytes=size)
limit,hardware_limits=query_limit(a.temperature_limit)
initial=sample()
if initial['temp_c']>=limit or initial['available_bytes']<2*1024**3:
    (a.log_dir/'supervisor.json').write_text(json.dumps({'status':'not_started','initial':initial})+'\n')
    raise SystemExit('resource gate failed before starting CPU child')
start=time.monotonic();reason=None;peak=0;minimum=initial['available_bytes'];max_temp=initial['temp_c']
with (a.log_dir/'stdout.log').open('w',encoding='utf8') as log, (a.log_dir/'telemetry.jsonl').open('w',encoding='utf8') as telemetry:
    child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,'PYTHONUTF8':'1'})
    while child.poll() is None:
        try:
            data=sample(child);peak=max(peak,data['rss_bytes']);minimum=min(minimum,data['available_bytes']);max_temp=max(max_temp,data['temp_c'])
            telemetry.write(json.dumps(data)+'\n');telemetry.flush()
            reason=('temperature' if data['temp_c']>=limit else 'host memory' if data['available_bytes']<2*1024**3 else
                    'RSS cap' if data['rss_bytes']>4*1024**3 else 'output cap' if data['output_bytes']>2*1024**3 else
                    'deadline' if data['epoch']>=a.deadline else None)
            if reason:
                tree=[psutil.Process(child.pid)]+psutil.Process(child.pid).children(recursive=True)
                for q in reversed(tree):
                    try:q.terminate()
                    except psutil.Error:pass
                break
            time.sleep(1)
        except psutil.NoSuchProcess:
            break
        except Exception as exc:
            reason='telemetry failure: '+repr(exc)
            child.terminate();break
    try:code=child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill();code=child.wait()
receipt={'command':cmd,'deadline':a.deadline,'initial':initial,'exit_code':code,'stop_reason':reason,
         'requested_temperature_limit_c':a.temperature_limit,'effective_temperature_limit_c':limit,'hardware_limits_c':hardware_limits,
         'wall_seconds':time.monotonic()-start,'peak_sampled_rss_bytes':peak,
         'minimum_sampled_available_bytes':minimum,'maximum_sampled_temp_c':max_temp}
(a.log_dir/'supervisor.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
sys.exit(code if reason is None else 1)
