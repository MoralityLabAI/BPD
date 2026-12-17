"""Supervise one worker with RSS, host reserve, GPU telemetry and thermal stop."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import psutil

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--heartbeat', required=True)
    p.add_argument('--timeout', type=int, default=2700)
    p.add_argument('--reserve-gib', type=float, default=3)
    p.add_argument('--thermal-c', type=float, default=92)
    p.add_argument('--thermal-seconds', type=int, default=90)
    p.add_argument('--disk-reserve-gib', type=float, default=2)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command:
        p.error('missing worker command')
    out, hb = Path(a.out), Path(a.heartbeat)
    logpath = out.with_suffix('.worker.log')
    if any(path.exists() for path in (out, hb, logpath)):
        raise FileExistsError('refusing to overwrite previous receipts')
    start = last_progress = time.monotonic()
    previous = None
    hot_since = None
    peak = 0
    reason = None
    with logpath.open('xb') as log, out.open('x', encoding='utf8') as records:
        worker = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        root = psutil.Process(worker.pid)
        while worker.poll() is None:
            try:
                now = time.monotonic()
                procs = [root] + root.children(recursive=True)
                rss = sum(proc.memory_info().rss for proc in procs if proc.is_running())
                peak = max(peak, rss)
                stamp = hb.stat().st_mtime_ns if hb.exists() else None
                if stamp != previous:
                    previous, last_progress = stamp, now
                gpu = subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu',
                                      '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10, check=True)
                used, free, temp, util = map(float, gpu.stdout.strip().split(','))
                hot_since = (hot_since or now) if temp >= a.thermal_c else None
                sample = {'seconds':now-start,'rss_bytes':rss,'peak_rss_bytes':peak,
                          'available_bytes':psutil.virtual_memory().available,'gpu_used_mib':used,'gpu_free_mib':free,
                          'gpu_c':temp,'gpu_util_pct':util,'output_disk_free_bytes':shutil.disk_usage(out.parent).free,'system_disk_free_bytes':shutil.disk_usage('/mnt/c').free,
                          'heartbeat':json.loads(hb.read_text()) if hb.exists() else {}}
                records.write(json.dumps(sample,allow_nan=False)+'\n'); records.flush()
                if sample['available_bytes'] < a.reserve_gib * 1024**3:
                    reason = 'host_reserve'
                elif sample['system_disk_free_bytes'] < 1 * 1024**3:
                    reason = 'system_disk_reserve'
                elif sample['output_disk_free_bytes'] < a.disk_reserve_gib * 1024**3:
                    reason = 'output_disk_reserve'
                elif hot_since is not None and now-hot_since >= a.thermal_seconds:
                    reason = 'sustained_gpu_temperature'
                elif now-last_progress > a.timeout:
                    reason = 'progress_timeout'
                if reason:
                    break
            except (psutil.Error, OSError, ValueError, subprocess.SubprocessError) as exc:
                if worker.poll() is not None:
                    break
                reason = 'monitor_failure:' + type(exc).__name__ + ':' + str(exc)
                break
            time.sleep(5)
        if reason:
            for proc in reversed(root.children(recursive=True)):
                try: proc.terminate()
                except psutil.Error: pass
            try: root.terminate()
            except psutil.Error: pass
        try: code = worker.wait(timeout=20)
        except subprocess.TimeoutExpired:
            worker.kill(); code = worker.wait()
        records.write(json.dumps({'final':True,'exit_code':code,'reason':reason,'peak_rss_bytes':peak,
                                  'seconds':time.monotonic()-start})+'\n')
    return code if not reason else 1

if __name__ == '__main__':
    sys.exit(main())
