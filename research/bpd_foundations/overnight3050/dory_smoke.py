"""One-state Dory delivery smoke; invoke only inside a 3 GiB VRAMorama lease."""
import hashlib,json,os,queue,subprocess,sys,threading,time
from pathlib import Path
import psutil
import torch
from research.bpd_foundations.rlt_gpu01.gym import teacher,digest

VRAM=r'C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe'
ROOT=Path(__file__).resolve().parent
out=Path(sys.argv[1]); deadline=float(sys.argv[2]); layers=int(sys.argv[3]) if len(sys.argv)>3 else 4
if layers not in (0,4): raise ValueError('invalid GPU layer count')
out.mkdir(parents=True,exist_ok=False)
lease=os.environ.get('VRAMORAMA_LEASE')
def check_lease():
    ledger=json.loads(subprocess.check_output([VRAM,'leases','--json'],text=True,timeout=10))
    if not any(x['id']==lease and x['state']=='admitted' and x['vram_mib']>=3072 for x in ledger['leases']):
        raise RuntimeError('missing admitted 3 GiB lease')
if not lease: raise RuntimeError('VRAMORAMA_LEASE missing')
check_lease()
os.environ['CUDA_VISIBLE_DEVICES']=''
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
m,tokens,_,(h,l,s),_,_,_=teacher(1261891,8)
i=0;j=next(k for k in range(len(s)) if s[k]!=s[i])
state=lambda n:torch.cat((h[n].reshape(-1),l[n].reshape(-1)))
assert state(i).numel()==128 and state(j).numel()==128
q=torch.linalg.qr(torch.randn((2560,128),generator=torch.Generator().manual_seed(71401))).Q.T.contiguous()
base='C:/Users/patri/Documents/Codex/2026-12-08/g/work/BPD/research/bpd_foundations/overnight3050/dory_worker.py'
def wsl_path(p):
    p=str(Path(p).resolve()).replace('\\','/')
    return '/mnt/'+p[0].lower()+p[2:]
marker=out/'STOP'
log=(out/'worker.log').open('w',encoding='utf8');events=(out/'telemetry.jsonl').open('w',encoding='utf8')
cmd=['wsl.exe','-d','Ubuntu','--','python3',wsl_path(base),wsl_path(marker),str(layers),'180']
p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf8',bufsize=1)
lines=queue.Queue()
def read():
    for line in p.stdout: lines.put(line)
    lines.put(None)
threading.Thread(target=read,daemon=True).start()
reason=[]; started=time.monotonic()
def monitor():
    last_lease=0
    while p.poll() is None:
        try:
            now=time.time()
            gpu=subprocess.check_output(['nvidia-smi','--query-gpu=temperature.gpu,memory.used,memory.free',
                  '--format=csv,noheader,nounits'],text=True,timeout=5)
            temp,used,free=map(int,gpu.strip().split(','))
            avail=psutil.virtual_memory().available
            size=sum(f.stat().st_size for f in out.rglob('*') if f.is_file())
            events.write(json.dumps(dict(time=now,temp_c=temp,gpu_used_mib=used,gpu_free_mib=free,available_bytes=avail,output_bytes=size))+'\n');events.flush()
            if now-last_lease>15: check_lease();last_lease=now
            why=('temperature' if temp>=82 else 'host memory' if avail<2*1024**3 else
                 'output cap' if size>2*1024**3 else 'deadline' if now>=deadline else None)
            if why: reason.append(why);marker.write_text(why);return
        except Exception as e:
            reason.append('telemetry/lease error '+repr(e));marker.write_text(reason[-1]);return
        time.sleep(1)
threading.Thread(target=monitor,daemon=True).start()
def infer(id,write=None):
    text='One bit is modified before the next operation. I keeps it unchanged and X flips it. The current state is provided internally. Reply ANSWER: A or B.'
    rendered='<|im_start|>system\n<|im_end|>\n<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think></think>\nANSWER:'
    req={'id':id,'rendered':rendered,'options':['A','B']}
    if write is not None: req['writes']={'l_out-55':write.tolist()}
    p.stdin.write(json.dumps(req,separators=(',',':'))+'\n');p.stdin.flush()
    while True:
        if reason: raise RuntimeError(reason[-1])
        try: line=lines.get(timeout=1)
        except queue.Empty:
            if p.poll() is not None: raise RuntimeError('worker exited '+str(p.returncode))
            continue
        if line is None: raise RuntimeError('worker ended before response')
        if not line.startswith('{'): continue
        row=json.loads(line)
        if row['id']!=id or row['loops']!=2: raise ValueError('unexpected Dory response')
        (out/(id+'.json')).write_text(json.dumps(row,allow_nan=False),encoding='utf8')
        return row
try:
    baseline=infer('baseline'); site=torch.tensor(baseline['states']['l_out-55'])
    results={}
    for name,n in [('true',i),('wrong',j)]:
        vector=state(n)@q
        patch=site+vector/vector.norm()*site.norm()*.05
        row=infer(name,patch)
        actual=torch.tensor(row['states']['l_out-55']); after=torch.tensor(row['states']['l_out-95'])
        before=torch.tensor(baseline['states']['l_out-95'])
        if not torch.equal(actual,patch): raise ValueError('Dory writeback mismatch')
        results[name]={'downstream_max_abs_change':float((after-before).abs().max()),
                       'requested_norm':float(site.norm()*.05),'actual_norm':float((patch-site).norm())}
    report={'scope':'engineering delivery smoke only','teacher_sha256':digest(m),'lease_id':lease,
            'state_indices':[i,j],'state_bits':[int(s[i]),int(s[j])],'results':results,
            'pass':all(v['downstream_max_abs_change']>1e-7 for v in results.values()),
            'gpu_offloaded_layers':layers,'wall_seconds':time.monotonic()-started}
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    if not report['pass']: raise RuntimeError('downstream delivery check failed')
finally:
    if p.stdin and not p.stdin.closed: p.stdin.close()
    try: code=p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        marker.write_text('cleanup'); 
        try: code=p.wait(timeout=10)
        except subprocess.TimeoutExpired: p.terminate(); code=p.wait(timeout=10)
    log.close();events.close()
    (out/'exit.json').write_text(json.dumps({'worker_exit':code,'stop_reasons':reason})+'\n',encoding='utf8')
