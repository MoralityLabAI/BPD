"""Temporarily suspend only this run's native child and guarantee a resume."""
import json
import os
from pathlib import Path
import signal
import time
import psutil

out = Path('/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p/outputs/q4-lens-engineering/cooldown.jsonl')
matches = []
for proc in psutil.process_iter(['pid','name','cmdline']):
    try:
        cmd = proc.info['cmdline'] or []
        if cmd and Path(cmd[0]).name == 'four_seats_native' and any(
                any('q4_engineering.py' in arg for arg in parent.cmdline()) for parent in proc.parents()):
            matches.append(proc)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        continue
if len(matches) != 1:
    raise RuntimeError(f'expected exactly one owned native child, found {len(matches)}')
proc = matches[0]
pid, born = proc.pid, proc.create_time()

def resume():
    try:
        if psutil.Process(pid).create_time() == born:
            os.kill(pid, signal.SIGCONT)
    except (psutil.NoSuchProcess, ProcessLookupError):
        pass

def log(event):
    with out.open('a', encoding='utf8') as f:
        f.write(json.dumps({'event':event,'pid':pid,'create_time':born,'unix_time':time.time()})+'\n')
        f.flush()
        os.fsync(f.fileno())

if not os.fork():
    os.setsid()
    for fd in (0,1,2):
        os.close(fd)
    time.sleep(105)
    resume()
    os._exit(0)

try:
    os.kill(pid, signal.SIGSTOP)
    log('suspended_for_thermal_cooldown')
    time.sleep(90)
finally:
    resume()
    log('resumed')
