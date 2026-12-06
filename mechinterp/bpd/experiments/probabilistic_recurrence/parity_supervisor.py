"""Run a native parity probe with a 25 s wall and sampled 6 GiB RSS limit."""
import argparse, json, subprocess, sys, time
import psutil

p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); args=p.parse_args()
cmd=[sys.executable,'-m','mechinterp.bpd.experiments.probabilistic_recurrence.native_parity','--checkpoint',args.checkpoint]
start=time.monotonic(); child=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
peak=0; reason=None; proc=psutil.Process(child.pid)
while child.poll() is None:
    try: peak=max(peak,proc.memory_info().rss)
    except psutil.Error: pass
    if peak>6*1024**3: reason='rss_limit'; child.kill(); break
    if time.monotonic()-start>25: reason='timeout'; child.kill(); break
    time.sleep(.05)
out,err=child.communicate()
print(json.dumps({'status':reason or ('completed' if child.returncode==0 else 'failed'),'wall_seconds':time.monotonic()-start,'sampled_peak_rss_bytes':peak,'returncode':child.returncode,'stdout':out,'stderr':err[-2000:]},indent=2))
