import json
import os
from pathlib import Path
import subprocess
import sys
import time
import psutil

root = Path(__file__).resolve().parents[1]
out = root / 'outputs/upstream_parity_fixed_receipt.json'
env = os.environ.copy()
env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
proc = subprocess.Popen([sys.executable, str(root / 'work/upstream_parity.py'), str(out)], env=env)
started, peak = time.monotonic(), 0
while proc.poll() is None:
    try:
        p = psutil.Process(proc.pid)
        rss = sum(x.memory_info().rss for x in [p] + p.children(recursive=True) if x.is_running())
        peak = max(peak, rss)
        if rss > 6 * 1024**3 or time.monotonic() - started > 900:
            proc.kill()
            proc.wait()
            raise SystemExit('Resource limit exceeded; parity run terminated')
    except psutil.NoSuchProcess:
        pass
    time.sleep(0.2)
if out.exists() and proc.returncode in (0, 1):
    result = json.loads(out.read_text())
    result.update(watchdog_sampled_peak_rss_bytes=peak, watchdog_memory_limit_bytes=6 * 1024**3,
                  watchdog_time_limit_seconds=900, watchdog_elapsed_seconds=time.monotonic() - started)
    out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print('Watchdog sampled peak RSS bytes:', peak, flush=True)
raise SystemExit(proc.returncode)
