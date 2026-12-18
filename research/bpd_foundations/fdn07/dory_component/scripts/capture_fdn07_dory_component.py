"""Capture fixed Dory role features, recording every native response."""
from pathlib import Path
import hashlib,json,math,os,subprocess,sys,time

root=Path('/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p')
out=Path('/mnt/d/Codex/fdn07-dory-component-20261208')
runtime=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
model=runtime/'storyworld/sprite-dory-Q4_K_M.gguf'
reader=root/'work/q4_more_1024_probe'
spec=json.loads((out/'registration.json').read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
model_hash=sha(model)
assert sha(out/'requests.jsonl')==spec['requests_sha256'] and model_hash==spec['model_sha256']
requests=[json.loads(x) for x in (out/'requests.jsonl').read_text().splitlines()]
assert len(requests)==7
binding={'model_sha256':model_hash,'reader_sha256':sha(reader),'worker_sha256':sha(Path(__file__)),
         'requests_sha256':sha(out/'requests.jsonl'),'gpu_layers':4,'loops':2}
(out/'capture-binding.json').write_text(json.dumps(binding,indent=2)+'\n')
env=os.environ.copy(); env.update(CUDA_VISIBLE_DEVICES='0',LD_LIBRARY_PATH=str(runtime/'cuda/lib')+':/usr/lib/wsl/lib',
    GGML_CUDA_DISABLE_GRAPHS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
heartbeat=Path(os.environ['Q4_CAPTURE_HEARTBEAT'])
def beat(n): heartbeat.write_text(json.dumps({'phase':'dory_feature_capture','completed':n,'time':time.time()}))
beat(0)
with (out/'native.jsonl').open('x',encoding='utf8') as f,(out/'native.log').open('xb') as log:
    proc=subprocess.Popen([str(reader),str(model),'2','4',str(out/'requests.jsonl'),'512'],stdout=subprocess.PIPE,stderr=log,text=True,env=env)
    rows=[]
    try:
        for line in proc.stdout:
            row=json.loads(line)
            assert row['id']==requests[len(rows)]['id'] and row['loops']==2
            assert len(row['states']['l_out-95'])==2560 and all(math.isfinite(x) for x in row['states']['l_out-95'])
            f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'); f.flush(); os.fsync(f.fileno())
            rows.append(row); beat(len(rows)); print(json.dumps({'captured':len(rows),'total':7}),flush=True)
        status=proc.wait()
        assert status==0 and len(rows)==7,(status,len(rows))
    finally:
        if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
a=rows[0]['states']['l_out-95']; b=rows[-1]['states']['l_out-95']
err=max(abs(x-y) for x,y in zip(a,b)); fingerprint=rows[0]['full_head_fingerprint']==rows[-1]['full_head_fingerprint']
result={'status':'passed' if err<=1e-4 and fingerprint else 'failed','max_repeat_activation_error':err,
        'repeat_full_head_fingerprint_match':fingerprint,'native_sha256':sha(out/'native.jsonl'),
        'native_log_sha256':sha(out/'native.log'),'binding_sha256':sha(out/'capture-binding.json')}
(out/'capture-result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result),flush=True)
if result['status']!='passed':sys.exit(1)
