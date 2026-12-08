"""Cooperative cooldown at a completed-root boundary under the hard watchdog."""

import os
import subprocess
import time


def cooldown():
    target = os.environ.get('DORY_RLT_COOL_TO_C')
    if target is None:
        return
    waited = False
    start = time.monotonic()
    while True:
        reading = subprocess.check_output(
            ['nvidia-smi', '-i', '0', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'],
            text=True, timeout=3,
        )
        temperature = int(reading.strip())
        if temperature >= 82:
            raise RuntimeError(f'GPU reached {temperature} C at root boundary')
        if temperature <= int(target):
            if waited:
                print(f'Cooldown complete at {temperature} C after {time.monotonic()-start:.1f}s', flush=True)
            return
        if not waited:
            print(f'Cooling between roots from {temperature} C to {target} C', flush=True)
            waited = True
        time.sleep(3)
