"""Obtain native full-head logits for three preselected training-site states."""
import hashlib,json,math,os,subprocess,time
from pathlib import Path
from uuid import uuid4
ROOT=Path('/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p')
OUT=Path('/mnt/d/Codex/q4-balanced-boolean-agn02-20261208')
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld/sprite-dory-Q4_K_M.gguf'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def atomic(path,obj):
    tmp=path.with_name(path.name+'.'+uuid4().hex+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    for i in range(100):
        try:tmp.replace(path);return
        except PermissionError:
            if i==99:raise
            time.sleep(.05)
def heartbeat(phase,n):atomic(Path(os.environ['Q4_CAPTURE_HEARTBEAT']),{'phase':phase,'completed':n,'unix_time':time.time()})
def rows(path):
    data=path.read_bytes()
    if data and not data.endswith(b'\n'):raise ValueError('partial parity receipt; preserve and inspect')
    return [json.loads(x) for x in data.splitlines()]
def main():
    spec=json.loads((OUT/'registration.json').read_text());plan=json.loads((OUT/'df-plan.json').read_text());cap=json.loads((OUT/'capture-result.json').read_text())
    if sha(MODEL)!=spec['model_sha256'] or sha(OUT/'native.jsonl')!=cap['native_sha256'] or sha(OUT/'registration.json')!=plan['registration_sha256']:
        raise ValueError('model or captures changed')
    cases={c['id']:c for c in rows(OUT/'cases.jsonl')};inputs={x['id']:x for x in rows(OUT/'native-input.jsonl')};native={x['id']:x for x in rows(OUT/'native.jsonl')}
    req=[]
    for i,s in enumerate(plan['selection']):
        if cases[s['id']]['split']!='train':raise ValueError('parity selection is not a training case')
        data=inputs[s['id']].copy();data['id']=f'head-parity-{i}';data['writes']={'result_norm':native[s['id']]['states'][s['site']]};req.append(data)
    path=OUT/'df-native-input.jsonl';text=''.join(json.dumps(x,separators=(',',':'))+'\n' for x in req)
    if path.exists():
        if path.read_text()!=text:raise ValueError('parity request changed')
    else:path.write_text(text)
    previous=rows(OUT/'df-native.jsonl') if (OUT/'df-native.jsonl').exists() else []
    if [x['id'] for x in previous]!=[x['id'] for x in req[:len(previous)]]:raise ValueError('parity prefix mismatch')
    if len(previous)<len(req):
        pending=OUT/('df-pending-'+uuid4().hex+'.jsonl');pending.write_text(''.join(json.dumps(x)+'\n' for x in req[len(previous):]))
        binary=ROOT/'work/q4_head_probe';log=OUT/('df-native-'+uuid4().hex+'.log')
        env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','LD_LIBRARY_PATH':str(RUNTIME/'cuda/lib')+':/usr/lib/wsl/lib','GGML_CUDA_DISABLE_GRAPHS':'1'}
        heartbeat('head_parity',len(previous))
        with (OUT/'df-native.jsonl').open('a',encoding='utf8',newline='\n') as out,log.open('xb') as l:
            p=subprocess.Popen([str(binary),str(MODEL),'2','0',str(pending)],stdout=subprocess.PIPE,stderr=l,text=True,env=env)
            try:
                for line in p.stdout:
                    r=json.loads(line); expected=req[len(previous)]
                    if r['id']!=expected['id'] or r['states']['result_norm']!=expected['writes']['result_norm'] or not all(math.isfinite(x) for x in r['full_logits']):raise ValueError('invalid native head receipt')
                    out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');out.flush();os.fsync(out.fileno())
                    previous.append(r);heartbeat('head_parity',len(previous));print(json.dumps({'completed':len(previous),'total':len(req)}),flush=True)
                if p.wait():raise RuntimeError('native head probe failed')
            finally:
                if p.poll() is None:p.terminate();p.wait(timeout=15)
    if len(previous)!=3:raise ValueError('head probe incomplete')
    result={'status':'captured','plan_sha256':sha(OUT/'df-plan.json'),'capture_result_sha256':sha(OUT/'capture-result.json'),
            'native_sha256':sha(OUT/'df-native.jsonl'),'input_sha256':sha(path),'binary_sha256':sha(ROOT/'work/q4_head_probe'),
            'runner_sha256':sha(Path(__file__))}
    if (OUT/'df-native-capture-result.json').exists():raise FileExistsError('already complete')
    atomic(OUT/'df-native-capture-result.json',result)
if __name__=='__main__':main()
