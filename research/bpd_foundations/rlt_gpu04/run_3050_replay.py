"""Run the pinned GPU04 gym with user-authorized replay temperature thresholds."""
import os, subprocess, time
from research.bpd_foundations.rlt_gpu04 import gym

def replay_cooldown():
    start=time.monotonic(); waiting=False
    while True:
        value=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],text=True,timeout=3).strip())
        if value>=87: raise RuntimeError(f'GPU reached {value} C at root boundary (87 C hard stop)')
        if value<=78:
            if waiting: print(f'Cooldown complete at {value} C after {time.monotonic()-start:.1f}s',flush=True)
            return
        if not waiting:
            print(f'Cooling between roots from {value} C to 78 C',flush=True); waiting=True
        time.sleep(3)

gym.cooldown=replay_cooldown
gym.main()
