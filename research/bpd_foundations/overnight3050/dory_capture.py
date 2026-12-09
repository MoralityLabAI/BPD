"""Capture prospectively registered pre-write Dory features, with resource stops."""
import gzip,hashlib,json,os,queue,subprocess,sys,threading,time
from pathlib import Path
import numpy as np
import psutil
import torch
from research.bpd_foundations.rlt_gpu01.gym import teacher,digest
from research.bpd_foundations.overnight3050.dory_design import FIT_ROOTS,DEV_ROOTS,FIT_INDICES,DEV_INDICES,opposite

VRAM=r'C:\Users\patri\Documents\Codex\2026-11-28\get-dor\work\vramorama\target\release\vramorama.exe'
ROOT=Path(__file__).resolve().parent
out=Path(sys.argv[1]); deadline=float(sys.argv[2]); smoke=Path(sys.argv[3])
if deadline>time.time()+7200: raise ValueError('capture deadline exceeds 120 minutes')
receipt=json.loads((smoke/'report.json').read_text())
if not receipt['pass'] or receipt['gpu_offloaded_layers']!=0:
    raise RuntimeError('zero-offload delivery smoke required')
out.mkdir(parents=True,exist_ok=False)
lease=os.environ.get('VRAMORAMA_LEASE')
def check_lease():
    data=json.loads(subprocess.check_output([VRAM,'leases','--json'],text=True,timeout=10))
    if not any(x['id']==lease and x['state']=='admitted' and x['vram_mib']>=3072 for x in data['leases']):
        raise RuntimeError('missing admitted 3 GiB lease')
if not lease: raise RuntimeError('VRAMORAMA_LEASE missing')
check_lease()
os.environ['CUDA_VISIBLE_DEVICES']=''
torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
def projection(small,large,seed):
    return torch.linalg.qr(torch.randn((large,small),generator=torch.Generator().manual_seed(seed))).Q.T.contiguous()
pin=projection(128,2560,71401);pout=projection(32,2560,71402)
np.savez(out/'projections.npz',input=pin.numpy(),output=pout.numpy())
def wsl_path(p):
    p=str(Path(p).resolve()).replace('\\','/')
    return '/mnt/'+p[0].lower()+p[2:]
marker=out/'STOP';log=(out/'worker.log').open('w',encoding='utf8');telemetry=(out/'telemetry.jsonl').open('w',encoding='utf8')
cmd=['wsl.exe','-d','Ubuntu','--','python3',wsl_path(ROOT/'dory_worker.py'),wsl_path(marker),'0',str(min(7200,max(1,deadline-time.time())))]
p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf8',bufsize=1)
lines=queue.Queue()
def reader():
    for line in p.stdout: lines.put(line)
    lines.put(None)
threading.Thread(target=reader,daemon=True).start()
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
            rss=psutil.Process().memory_info().rss
            telemetry.write(json.dumps(dict(time=now,temp_c=temp,gpu_used_mib=used,gpu_free_mib=free,available_bytes=avail,runner_rss=rss,output_bytes=size))+'\n');telemetry.flush()
            if now-last_lease>15: check_lease();last_lease=now
            why=('temperature' if temp>=82 else 'host memory' if avail<2*1024**3 else
                 'runner RSS' if rss>768*1024**2 else 'output cap' if size>2*1024**3 else
                 'deadline' if now>=deadline else None)
            if why: reason.append(why);marker.write_text(why);return
        except Exception as e:
            reason.append('telemetry/lease error '+repr(e));marker.write_text(reason[-1]);return
        time.sleep(1)
threading.Thread(target=monitor,daemon=True).start()
text='One bit is modified before the next operation. I keeps it unchanged and X flips it. The current state is provided internally. Reply ANSWER: A or B.'
rendered='<|im_start|>system\n<|im_end|>\n<|im_start|>user\n'+text+'<|im_end|>\n<|im_start|>assistant\n<think></think>\nANSWER:'
calls=0
def infer(identifier,write=None,archive=None):
    global calls
    req={'id':identifier,'rendered':rendered,'options':['A','B']}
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
        if row['id']!=identifier or row['loops']!=2: raise ValueError('unexpected Dory response')
        calls+=1
        if archive is not None:
            archive.write(json.dumps({'request':req,'response':row},separators=(',',':'),allow_nan=False)+'\n')
        return row
def save_partial(path,h,l,s,tokens,ft,fw,done,metadata):
    with path.with_suffix('.tmp').open('wb') as f:
        np.savez(f,H=h.numpy(),L=l.numpy(),state=s.numpy(),tokens=tokens.numpy(),
                 true=ft,wrong=fw,completed=np.array(done,dtype=np.int64))
    path.with_suffix('.tmp').replace(path)
    path.with_suffix('.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf8')
roots=[('fit',x) for x in FIT_ROOTS]+[('dev',x) for x in DEV_ROOTS]
completed=[]
try:
    baseline=infer('baseline')
    (out/'baseline.json').write_text(json.dumps(baseline,allow_nan=False),encoding='utf8')
    site=torch.tensor(baseline['states']['l_out-55']); before=torch.tensor(baseline['states']['l_out-95'])
    for group,seed in roots:
        m,tokens,tr,dev,_,teacher_loss,_=teacher(seed,128)
        h0,l0,s0=tr if group=='fit' else dev
        indices=list(FIT_INDICES if group=='fit' else DEV_INDICES)
        assert len(s0)==(40 if group=='fit' else 128) and len(indices)==16
        h,l,s=h0[indices],l0[indices],s0[indices]
        n=len(s)
        ft=np.full((n,32),np.nan,np.float32);fw=ft.copy();done=0
        meta=dict(seed=seed,group=group,teacher_sha256=digest(m),teacher_loss=teacher_loss,n=n,completed=0,indices=indices)
        rootfile=out/('root-%d.npz'%seed)
        with gzip.open(out/('root-%d-raw.jsonl.gz'%seed),'wt',encoding='utf8',compresslevel=3) as archive:
            try:
                for idx,original in enumerate(indices):
                    for name,k,target in [('true',original,ft),('wrong',opposite(original,group),fw)]:
                        vector=torch.cat((h0[k].reshape(-1),l0[k].reshape(-1)))@pin
                        if not torch.isfinite(vector).all() or vector.norm()<=1e-8: raise ValueError('bad state projection')
                        patch=site+vector/vector.norm()*site.norm()*.05
                        row=infer('%s-%d-%d-%s'%(group,seed,idx,name),patch,archive)
                        actual=torch.tensor(row['states']['l_out-55']); read=torch.tensor(row['states']['l_out-95'])
                        if not torch.equal(actual,patch) or not torch.isfinite(read).all(): raise ValueError('invalid Dory writeback')
                        if float((read-before).abs().max())<=1e-7: raise ValueError('Dory downstream state did not change')
                        target[idx]=(pout@read).numpy()
                    done=idx+1;meta['completed']=done
                    if done%8==0: save_partial(rootfile,h,l,s,tokens,ft,fw,done,meta);archive.flush()
            finally:
                save_partial(rootfile,h,l,s,tokens,ft,fw,done,meta)
        if done!=n: raise RuntimeError('incomplete root')
        completed.append(seed)
        print(json.dumps({'group':group,'seed':seed,'completed_roots':len(completed),'calls':calls,
                          'elapsed_seconds':time.monotonic()-started}),flush=True)
    (out/'capture.json').write_text(json.dumps(dict(status='complete',lease_id=lease,roots=completed,calls=calls,
          wall_seconds=time.monotonic()-started),indent=2)+'\n',encoding='utf8')
except Exception as exc:
    (out/'failure.json').write_text(json.dumps(dict(error=repr(exc),completed_roots=completed,calls=calls,
          wall_seconds=time.monotonic()-started,stop_reasons=reason),indent=2)+'\n',encoding='utf8')
    raise
finally:
    if p.stdin and not p.stdin.closed: p.stdin.close()
    try: code=p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        marker.write_text('cleanup')
        try: code=p.wait(timeout=10)
        except subprocess.TimeoutExpired: p.terminate();code=p.wait(timeout=10)
    log.close();telemetry.close()
    (out/'worker-exit.json').write_text(json.dumps(dict(code=code,stop_reasons=reason))+'\n',encoding='utf8')
