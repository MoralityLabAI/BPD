import json, os, subprocess, sys, time
from pathlib import Path
import psutil

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
cmd = sys.argv[2:]
start = time.monotonic(); reason = None; max_rss = 0; min_free = None
with (out / 'stdout.log').open('w', encoding='utf-8') as log:
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, 'PYTHONUTF8':'1'})
    with (out / 'telemetry.jsonl').open('w', encoding='utf-8') as telemetry:
        while p.poll() is None:
            try:
                proc = psutil.Process(p.pid)
                processes = [proc] + proc.children(recursive=True)
                rss = sum(x.memory_info().rss for x in processes if x.is_running())
                available = psutil.virtual_memory().available
                max_rss = max(max_rss, rss); min_free = available if min_free is None else min(min_free, available)
                sample = {'seconds': time.monotonic()-start, 'rss_bytes':rss, 'available_bytes':available}
                telemetry.write(json.dumps(sample)+'\n'); telemetry.flush()
                if sample['seconds'] > 1200: reason = '1200-second watchdog'
                elif rss > 4*1024**3: reason = '4-GiB working-set limit'
                elif available < 2*1024**3: reason = '2-GiB host free-memory floor'
                if reason:
                    for child in reversed(processes):
                        try: child.terminate()
                        except psutil.Error: pass
                    break
                time.sleep(1)
            except psutil.NoSuchProcess: break
    try: code = p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        p.kill(); code=p.wait()
receipt={'command':cmd,'elapsed_seconds':time.monotonic()-start,'exit_code':code,'stop_reason':reason,'peak_sampled_rss_bytes':max_rss,'minimum_sampled_available_bytes':min_free}
(out/'supervisor.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt))
sys.exit(code if reason is None else 1)
