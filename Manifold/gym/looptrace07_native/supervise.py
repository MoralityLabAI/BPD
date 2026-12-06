"""Run a command with a 25-second and 6-GiB sampled process-tree budget."""
import argparse
import json
import subprocess
import time
from pathlib import Path

import psutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    a = p.parse_args()
    if not a.command:
        p.error('command required')
    start = time.monotonic()
    proc = subprocess.Popen(a.command)
    root = psutil.Process(proc.pid)
    peak = 0
    reason = None
    while proc.poll() is None:
        family = [root]
        try:
            family = [root, *root.children(recursive=True)]
            peak = max(peak, sum(z.memory_info().rss for z in family if z.is_running()))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        elapsed = time.monotonic() - start
        if elapsed > 25 or peak > 6 * 1024**3:
            reason = 'timeout' if elapsed > 25 else 'rss_limit'
            for child in reversed(family):
                try:
                    child.kill()
                except psutil.NoSuchProcess:
                    pass
            break
        time.sleep(.05)
    proc.wait()
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    result = {'exit_code': proc.returncode, 'limit_exceeded': reason,
              'elapsed_seconds': time.monotonic()-start, 'sampled_peak_rss_bytes': peak,
              'sampling_seconds': .05}
    a.receipt.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
