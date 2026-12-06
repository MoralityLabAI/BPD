"""Run native engineering arms with independent time and sampled RSS limits."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--edit', choices=['rank1', 'tiny'], default='rank1')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
    for dtype in ('fp32', 'bf16'):
        for mode in ('zero', 'pulse', 'persistent'):
            label = f'{dtype}-{mode}'
            start = time.monotonic()
            with (a.out / (label + '.json')).open('w', encoding='utf-8') as stdout, (a.out / (label + '.stderr')).open('w', encoding='utf-8') as stderr:
                proc = subprocess.Popen([sys.executable, '-m', 'Manifold.gym.looptrace07_native.native_gate', '--checkpoint', str(a.checkpoint), '--dtype', dtype, '--mode', mode, '--edit', a.edit], stdout=stdout, stderr=stderr, env=env)
                process = psutil.Process(proc.pid)
                peak = 0
                reason = None
                while proc.poll() is None:
                    try:
                        rss = sum(x.memory_info().rss for x in [process, *process.children(recursive=True)] if x.is_running())
                        peak = max(peak, rss)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                    if time.monotonic() - start > 25 or peak > 6 * 1024**3:
                        reason = 'timeout' if time.monotonic() - start > 25 else 'rss_limit'
                        proc.kill()
                        break
                    time.sleep(.05)
                proc.wait()
            receipt = {'exit_code': proc.returncode, 'limit_exceeded': reason, 'seconds': time.monotonic()-start,
                       'sampled_peak_rss_bytes': peak, 'sampling_seconds': .05}
            (a.out / (label + '-resource.json')).write_text(json.dumps(receipt, indent=2) + '\n')
            print(label, json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
