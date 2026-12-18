"""Guarded streaming access to the existing Q4 Dory GPU runtime."""
from pathlib import Path
import ctypes,json,os,queue,shutil,subprocess,threading,time

class MemoryStatus(ctypes.Structure):
    _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong),('total_phys',ctypes.c_ulonglong),('avail_phys',ctypes.c_ulonglong),
              ('total_page',ctypes.c_ulonglong),('avail_page',ctypes.c_ulonglong),('total_virtual',ctypes.c_ulonglong),
              ('avail_virtual',ctypes.c_ulonglong),('avail_extended',ctypes.c_ulonglong)]
def available_memory():
    s=MemoryStatus();s.length=ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):raise OSError('memory query failed')
    return s.avail_phys

class StreamingDory:
    def __init__(self,out):
        self.out=Path(out)
        exe='C:/Users/patri/Documents/Codex/2026-11-28/get-dor/work/vramorama/target/release/vramorama.exe'
        script='/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p/work/run_q4_trained_bridge_stream.sh'
        cmd=[exe,'run','--vram','2G','--owner','fdn07-trained-bridge','--wait','1200','--max-commit','80','--guard-power','60','--allow-display-off',
             '--','wsl.exe','-d','Ubuntu','-u','root','--','bash',script]
        self.log=(self.out/'native-runtime.log').open('xb');self.raw=(self.out/'dory-responses.jsonl').open('x',encoding='utf8',newline='\n')
        self.requests=(self.out/'dory-requests.jsonl').open('x',encoding='utf8',newline='\n')
        self.telemetry=(self.out/'telemetry.jsonl').open('x',encoding='utf8',newline='\n');self.noise=(self.out/'backend-noise.log').open('x',encoding='utf8')
        self.proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,encoding='utf8',bufsize=1)
        self.queue=queue.Queue();self.calls=0;self.last_check=0.;self.hot_since=None
        def reader():
            try:
                for line in self.proc.stdout:self.queue.put(line)
            finally:self.queue.put(None)
        threading.Thread(target=reader,daemon=True).start()
    def guard(self):
        now=time.monotonic()
        if now-self.last_check<5:return
        self.last_check=now
        r=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free,temperature.gpu,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10,check=True)
        used,free,temp,util=map(float,r.stdout.strip().split(','));mem=available_memory();c=shutil.disk_usage('C:/').free;d=shutil.disk_usage('D:/').free
        self.telemetry.write(json.dumps({'time':time.time(),'gpu_used_mib':used,'gpu_free_mib':free,'gpu_c':temp,'gpu_util_pct':util,
                                         'host_available_bytes':mem,'c_free_bytes':c,'d_free_bytes':d})+'\n');self.telemetry.flush()
        self.hot_since=(self.hot_since or now) if temp>=92 else None
        if mem<3*1024**3 or c<1024**3 or d<1.5*1024**3:raise RuntimeError('resource reserve reached')
        if self.hot_since is not None and now-self.hot_since>=90:raise RuntimeError('sustained GPU temperature limit reached')
    def infer(self,request):
        if self.proc.poll() is not None:raise RuntimeError('native Dory exited early')
        self.requests.write(json.dumps(request,separators=(',',':'))+'\n');self.requests.flush()
        self.proc.stdin.write(json.dumps(request,separators=(',',':'))+'\n');self.proc.stdin.flush();start=time.monotonic()
        while True:
            self.guard()
            if time.monotonic()-start>300:raise TimeoutError('Dory forward timed out')
            try:line=self.queue.get(timeout=1)
            except queue.Empty:continue
            if line is None:raise RuntimeError('native Dory exited before response')
            if not line.startswith('{'):self.noise.write(line);self.noise.flush();continue
            row=json.loads(line)
            if row.get('id')!=request['id'] or row.get('loops')!=2:raise ValueError('unexpected Dory response')
            self.calls+=1;self.raw.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');self.raw.flush();os.fsync(self.raw.fileno())
            return row
    def close(self):
        try:
            if self.proc.stdin and not self.proc.stdin.closed:self.proc.stdin.close()
            code=self.proc.wait(timeout=60)
            if code:raise RuntimeError('Dory runtime returned '+str(code))
        finally:
            if self.proc.poll() is None:self.proc.terminate()
            self.raw.close();self.requests.close();self.telemetry.close();self.noise.close();self.log.close()
