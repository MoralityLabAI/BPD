"""Supervise one local GPU worker; record resources and stop stalled work."""
import argparse, hashlib, json, os, subprocess, sys, time
from pathlib import Path
import psutil


def gpu_memory_sample():
    try:
        sample = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return '', None, type(exc).__name__
    return sample.stdout.strip(), sample.returncode, None


def main():
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--heartbeat',required=True); p.add_argument('--timeout',type=int,default=600); p.add_argument('--reserve-gib',type=float,default=3)
    p.add_argument("--reserve-vram-mib", type=int, default=0)
    p.add_argument('command',nargs=argparse.REMAINDER); a=p.parse_args()
    if a.reserve_vram_mib < 0:
        p.error("the VRAM reserve must be nonnegative")
    cmd=a.command[1:] if a.command[:1]==['--'] else a.command
    if not cmd: p.error('missing worker command')
    out=Path(a.out); out.parent.mkdir(parents=True,exist_ok=True); hb=Path(a.heartbeat)
    if out.exists() or hb.exists(): raise FileExistsError('refusing to overwrite receipt')
    worker_log=out.with_suffix('.worker.log')
    if worker_log.exists():raise FileExistsError(worker_log)
    log=worker_log.open('xb')
    started=time.monotonic(); worker=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT); root=psutil.Process(worker.pid); peak=0; last_progress=started; previous=None; reason=None
    with out.open('x',encoding='utf-8') as f:
        while worker.poll() is None:
            try:
                processes=[root]+root.children(recursive=True); rss=sum(x.memory_info().rss for x in processes if x.is_running()); peak=max(peak,rss)
                progress=json.loads(hb.read_text()) if hb.exists() else {}
                stamp=hb.stat().st_mtime_ns if hb.exists() else None
                if stamp != previous: previous=stamp; last_progress=time.monotonic()
                memory, gpu_exit, gpu_error = gpu_memory_sample()
                sample={'seconds':time.monotonic()-started,'rss_bytes':rss,'peak_rss_bytes':peak,'available_bytes':psutil.virtual_memory().available,'gpu_memory_mib':memory,'gpu_query_exit':gpu_exit,'gpu_query_error':gpu_error,'progress':progress}
                f.write(json.dumps(sample,allow_nan=False)+'\n'); f.flush()
                if sample['available_bytes'] < a.reserve_gib*1024**3: reason='host_reserve'; break
                if a.reserve_vram_mib and gpu_exit == 0 and memory:
                    free_vram = memory.splitlines()[0].partition(",")[2].strip()
                    if free_vram.isdigit() and int(free_vram) < a.reserve_vram_mib:
                        reason = "gpu_reserve"
                        break
                if time.monotonic()-last_progress>a.timeout: reason='progress_timeout'; break
            except (psutil.Error,OSError,ValueError,subprocess.SubprocessError) as exc:
                if worker.poll() is not None: break
                reason='monitor_failure:'+type(exc).__name__; break
            time.sleep(2)
        if reason:
            for proc in reversed(root.children(recursive=True)):
                try: proc.terminate()
                except psutil.Error: pass
            try: root.terminate()
            except psutil.Error: pass
        try: rc=worker.wait(timeout=20)
        except subprocess.TimeoutExpired:
            worker.kill(); rc=worker.wait()
        log.flush();log.close()
        memory, gpu_exit, gpu_error = gpu_memory_sample()
        f.write(json.dumps({'final':True,'exit_code':rc,'reason':reason,'peak_rss_bytes':peak,'seconds':time.monotonic()-started,'gpu_memory_mib_after_exit':memory,'gpu_query_exit':gpu_exit,'gpu_query_error':gpu_error})+'\n')
    return rc if not reason else 1
if __name__=='__main__': sys.exit(main())
