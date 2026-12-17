"""Capture a registered Q4 CPU pilot on D: with a resumable row journal."""
import hashlib,json,math,os,subprocess,sys,time
from pathlib import Path
from uuid import uuid4
ROOT=Path('/mnt/c/Users/patri/Documents/Codex/2026-12-07/dory-finished-at-11-34-p')
OUT=Path('/mnt/d/Codex/q4-balanced-boolean-agn02-20261208')
WORK=Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld/sprite-dory-Q4_K_M.gguf'
SITES=('l_out-25','l_out-45','l_out-55','l_out-65','l_out-85','l_out-95')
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
def readrows(path):
    if not path.exists():return []
    data=path.read_bytes()
    if data and not data.endswith(b'\n'):raise ValueError('partial receipt line; preserve and inspect before resume')
    return [json.loads(x) for x in data.splitlines()]
def heartbeat(phase,count):
    atomic(Path(os.environ['Q4_CAPTURE_HEARTBEAT']),{'phase':phase,'completed':count,'unix_time':time.time()})
def valid(row):
    if row['loops']!=2 or set(row['states'])!=set(SITES) or set(row['options'])!={'A','B'}:raise ValueError('site or answer roster mismatch')
    if any(len(v)!=2560 or not all(math.isfinite(x) for x in v) for v in row['states'].values()):raise ValueError('invalid state')
    if row['options']['A']['token']==row['options']['B']['token']:raise ValueError('ambiguous token codes')
def probe(binary,request,name,env):
    output=OUT/(name+'.jsonl'); log=OUT/(name+'.log')
    with output.open('xb') as f,log.open('xb') as l:
        p=subprocess.run([str(binary),str(MODEL),'2','0',str(request),'1024'],stdout=f,stderr=l,env=env,timeout=3600)
    if p.returncode:raise RuntimeError('native repeatability probe failed')
    return readrows(output)
def main():
    spec=json.loads((OUT/'registration.json').read_text()); audit=json.loads((OUT/'case-audit.json').read_text())
    if audit['status']!='passed' or sha(OUT/'cases.jsonl')!=spec['cases_sha256'] or sha(OUT/'roots.json')!=spec['roots_sha256'] or sha(MODEL)!=spec['model_sha256']:
        raise ValueError('registered case, audit or model changed')
    cases=readrows(OUT/'cases.jsonl'); binary=ROOT/'work/q4_more_1024_probe'
    sys.path.insert(0,str(WORK));import dory_bench_native as native
    info=json.loads((WORK/'storyworld_live/model_info.json').read_text()); template=native.template(info)
    requests=[{'id':x['id'],'rendered':native.render(template,x['prompt'])+'\nANSWER:','options':['A','B']} for x in cases]
    request_path=OUT/'native-input.jsonl'
    request_text=''.join(json.dumps(x,separators=(',',':'))+'\n' for x in requests)
    if request_path.exists():
        if request_path.read_text()!=request_text:raise ValueError('registered rendered prompts changed')
    else:request_path.write_text(request_text)
    binding={'model_sha256':spec['model_sha256'],'case_audit_sha256':sha(OUT/'case-audit.json'),
             'requests_sha256':sha(request_path),'capture_runner_sha256':sha(Path(__file__)),
             'reader_sha256':sha(binary),'template_sha256':hashlib.sha256(info['template'].encode()).hexdigest(),
             'sites':SITES,'scope':'CPU Q4, two loops, D: outputs, six virtual graph sites; development only.'}
    bindpath=OUT/'capture-binding.json'
    if bindpath.exists():
        if json.loads(bindpath.read_text())!=json.loads(json.dumps(binding)):raise ValueError('capture binding changed')
    else:atomic(bindpath,binding)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','LD_LIBRARY_PATH':str(RUNTIME/'cuda/lib')+':/usr/lib/wsl/lib',
         'GGML_CUDA_DISABLE_GRAPHS':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
    parity=OUT/'reader-parity.json'
    if not parity.exists():
        longest=max(requests,key=lambda x:len(x['rendered'])); check=OUT/'parity-input.jsonl'
        if check.exists():raise FileExistsError('inspect incomplete parity attempt before retry')
        check.write_text((json.dumps(longest)+'\n')*2); heartbeat('reader_repeatability',0)
        repeated=probe(binary,check,'parity-native',env)
        if len(repeated)!=2:raise ValueError('repeatability receipt count mismatch')
        for row in repeated:valid(row)
        fields=('prompt_ids','states','full_head_fingerprint','options')
        equal=all(repeated[0][k]==repeated[1][k] for k in fields)
        atomic(parity,{'status':'passed' if equal else 'failed','case':longest['id'],
                       'receipt_sha256':sha(OUT/'parity-native.jsonl'),'scope':'Exact repeated CPU read; longest by rendered characters, not guaranteed longest by tokens.'})
        if not equal:raise ValueError('reader repeatability failed')
    if json.loads(parity.read_text())['status']!='passed':raise ValueError('reader parity failed')
    saved=readrows(OUT/'native.jsonl')
    if [x['id'] for x in saved]!=[x['id'] for x in requests[:len(saved)]]:raise ValueError('saved receipt prefix mismatch')
    for row in saved:valid(row)
    if len(saved)<len(requests):
        pending=OUT/('pending-'+uuid4().hex+'.jsonl')
        pending.write_text(''.join(json.dumps(x,separators=(',',':'))+'\n' for x in requests[len(saved):]))
        log=OUT/('native-'+uuid4().hex+'.log');heartbeat('capture',len(saved))
        with (OUT/'native.jsonl').open('a',encoding='utf8',newline='\n') as out,log.open('xb') as l:
            proc=subprocess.Popen([str(binary),str(MODEL),'2','0',str(pending),'1024'],stdout=subprocess.PIPE,stderr=l,text=True,encoding='utf8',env=env)
            try:
                for line in proc.stdout:
                    row=json.loads(line);valid(row)
                    if row['id']!=requests[len(saved)]['id']:raise ValueError('capture order changed')
                    out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');out.flush();os.fsync(out.fileno())
                    saved.append(row);heartbeat('capture',len(saved));print(json.dumps({'captured':len(saved),'total':len(requests)}),flush=True)
                if proc.wait():raise RuntimeError('native reader failed')
            finally:
                if proc.poll() is None:proc.terminate();proc.wait(timeout=15)
    if len(saved)!=len(requests):raise ValueError('capture incomplete')
    result={'status':'complete','roots':spec['roots'],'cases':len(cases),'native_sha256':sha(OUT/'native.jsonl'),
            'reader_parity_sha256':sha(parity),'binding_sha256':sha(bindpath),'sites':SITES}
    if (OUT/'capture-result.json').exists():raise FileExistsError('capture already completed')
    atomic(OUT/'capture-result.json',result);print(json.dumps(result),flush=True)
if __name__=='__main__':main()
