"""WSL native Dory child with an independent resource watchdog."""
import os, signal, subprocess, sys, threading, time
from pathlib import Path

stop_file=Path(sys.argv[1])
layers=int(sys.argv[2]) if len(sys.argv)>2 else 4
timeout=float(sys.argv[3]) if len(sys.argv)>3 else 180
if layers not in (0,4) or not 0 < timeout <= 7200:
    raise ValueError('invalid layer count or deadline')
scratch='/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce'
exe='/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p/work/q4_dory_live_stream'
model=scratch+'/storyworld/sprite-dory-Q4_K_M.gguf'
env={**os.environ,'CUDA_VISIBLE_DEVICES':'0' if layers else '-1','GGML_CUDA_DISABLE_GRAPHS':'1','OMP_NUM_THREADS':'1',
     'OPENBLAS_NUM_THREADS':'1','LD_LIBRARY_PATH':scratch+'/cuda/lib:/usr/lib/wsl/lib'}
child=subprocess.Popen([exe,model,'2',str(layers),'-','512'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                       stderr=sys.stderr,text=True,bufsize=1,env=env,start_new_session=True)
start=time.monotonic()
def stop(reason):
    print('WATCHDOG_STOP '+reason,file=sys.stderr,flush=True)
    try: os.killpg(child.pid,signal.SIGTERM)
    except ProcessLookupError: pass
def monitor():
    while child.poll() is None:
        try:
            temp=int(subprocess.check_output(['/usr/lib/wsl/lib/nvidia-smi','--query-gpu=temperature.gpu',
                '--format=csv,noheader,nounits'],text=True,timeout=4).strip())
            status=Path('/proc/%d/status'%child.pid).read_text()
            rss_kb=int(next(x.split()[1] for x in status.splitlines() if x.startswith('VmRSS:')))
            mem=Path('/proc/meminfo').read_text()
            avail_kb=int(next(x.split()[1] for x in mem.splitlines() if x.startswith('MemAvailable:')))
            print('WATCHDOG temp_c=%d rss_kb=%d available_kb=%d seconds=%.2f'%(temp,rss_kb,avail_kb,time.monotonic()-start),file=sys.stderr,flush=True)
            if stop_file.exists(): stop('external marker'); return
            if temp>=82: stop('temperature'); return
            if rss_kb>(4750*1024 if layers==0 else 6*1024*1024): stop('native RSS'); return
            if avail_kb<2*1024*1024: stop('Linux available memory'); return
            if time.monotonic()-start>timeout: stop('deadline'); return
        except Exception as e:
            stop('telemetry error '+repr(e)); return
        time.sleep(1)
def feed():
    try:
        for line in sys.stdin:
            child.stdin.write(line); child.stdin.flush()
    except (BrokenPipeError,ValueError): pass
    finally:
        try: child.stdin.close()
        except (BrokenPipeError,ValueError): pass
threading.Thread(target=monitor,daemon=True).start()
threading.Thread(target=feed,daemon=True).start()
for line in child.stdout:
    sys.stdout.write(line);sys.stdout.flush()
sys.exit(child.wait())
