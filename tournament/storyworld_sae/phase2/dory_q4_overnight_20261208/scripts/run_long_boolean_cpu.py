"""Resume a journalled native CPU Q4 Boolean inverse engineering trace."""
import hashlib,json,os,re,sys,threading,time
from pathlib import Path
from uuid import uuid4
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-long-boolean-cpu'
SOURCE=ROOT.parent/'outputs/q4-lens-engineering'
PRE=ROOT.parent/'outputs/q4-long-boolean-cpu-preflight-v2'
WORK=Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def atomic(p,obj):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    for i in range(200):
        try: t.replace(p); return
        except PermissionError:
            if i==199: raise
            time.sleep(.05)
def journal(p):
    if not p.exists(): return []
    raw=p.read_bytes()
    if raw and not raw.endswith(b'\n'): raise ValueError('partial final journal line; preserve and inspect before resuming')
    rows=[json.loads(s) for s in raw.splitlines()]
    if [r['index'] for r in rows]!=list(range(1,len(rows)+1)) or any(type(r['token']) is not int or r['token']<0 or r['token']>=131072 for r in rows): raise ValueError('token journal prefix invalid')
    return [r['token'] for r in rows]
def main():
    sys.path.insert(0,str(WORK)); import dory_bench_native as native
    spec=json.loads((OUT/'registration.json').read_text()); pre=json.loads((PRE/'result.json').read_text())
    checks=((Path(__file__),spec['runner_sha256']),(OUT/'case.json',spec['case_sha256']),(SOURCE/'cases.json',spec['source_cases_sha256']),
      (SOURCE/'result-03.json',spec['source_gpu_result_sha256']),(PRE/'result.json',spec['preflight_sha256']),
      (native.MODEL,spec['model_sha256']),(ROOT/'q4_long_boolean_cpu',spec['binary_sha256']),(ROOT/'q4_long_boolean_cpu.cpp',spec['source_sha256']))
    if any(sha(p)!=h for p,h in checks) or pre['status']!='passed': raise ValueError('registered long-trace identity changed')
    if (OUT/'result.json').exists(): raise FileExistsError('trace already complete')
    case=json.loads((OUT/'case.json').read_text()); tokenpath=OUT/'tokens.jsonl'; prefix=journal(tokenpath)
    if len(prefix)>spec['generation_cap']: raise ValueError('journal exceeds the registered cap')
    stop=threading.Event(); heartbeat=Path(os.environ['Q4_CAPTURE_HEARTBEAT']); started=time.monotonic()
    def monitor():
        previous=None
        while not stop.wait(5):
            size=tokenpath.stat().st_size if tokenpath.exists() else 0
            if size!=previous:
                atomic(heartbeat,{'event':'journal_progress','bytes':size,'initial_prefix_tokens':len(prefix),'elapsed_seconds':time.monotonic()-started,'unix_time':time.time()})
                previous=size
    atomic(heartbeat,{'event':'startup','initial_prefix_tokens':len(prefix),'unix_time':time.time()})
    thread=threading.Thread(target=monitor,daemon=True); thread.start()
    try:
        native.RUN=OUT; native.SAMPLED=ROOT/'q4_long_boolean_cpu'; runid=uuid4().hex[:10]
        env={'CUDA_VISIBLE_DEVICES':'-1','Q4_TOKEN_JOURNAL':str(tokenpath)}
        with native.NativeRPC(spec['loops'],'runtime-'+runid+'.log',gpu_layers=0,context_limit=spec['context'],environment_overrides=env) as worker:
            info=worker.ask({'op':'model_info'})
            if info['loops']!=spec['loops'] or hashlib.sha256(info['template'].encode()).hexdigest()!=spec['template_sha256']:
                raise ValueError('runtime template or loop mismatch')
            rendered=native.render(native.template(info),case['prompt']); tokens=worker.tokens(rendered)
            if len(tokens)+spec['generation_cap']>spec['context'] or len(tokens)>info['batch_limit']: raise ValueError('registered prompt and cap exceed context')
            request={'id':'boolean-inverse','rendered':rendered,'generate':spec['generation_cap']-len(prefix),'resume_ids':prefix}
            print(json.dumps({'event':'generation_started','prompt_tokens':len(tokens),'saved_prefix_tokens':len(prefix),'cap':spec['generation_cap']}),flush=True)
            reply=worker.ask(request)
            if reply['id']!='boolean-inverse' or reply['loops']!=spec['loops']: raise ValueError('native reply identity mismatch')
        final=journal(tokenpath); generated=reply['generated_ids']
        if final!=generated or final[:len(prefix)]!=prefix: raise ValueError('final native reply differs from journal')
        text=reply['completion'].strip(); matches=re.findall(r'(?m)^ANSWER:[ \t]*(.+)$',text)
        answer=' '.join(matches[0].upper().split()) if len(matches)==1 and text.splitlines()[-1].startswith('ANSWER:') else None
        ended='cap' if len(generated)==spec['generation_cap'] else 'native_end_of_generation'
        verdict=None if ended=='cap' else answer in case['answers']
        gpu=json.loads((SOURCE/'result-03.json').read_text())['reply']['generated_ids']; common=0
        for a,b in zip(generated,gpu):
            if a!=b: break
            common+=1
        result={'case':case,'reply':reply,'answer':answer,'stop':ended,'oracle_pass':verdict,'tokens':len(generated),
          'journal_sha256':sha(tokenpath),'prompt_tokens':len(tokens),'source_cuda_common_prefix_tokens':common,
          'source_cuda_tokens':len(gpu),'scope':spec['scope']}
        atomic(OUT/'result.json',result)
        print(json.dumps({'event':'complete','tokens':len(generated),'stop':ended,'oracle_pass':verdict,'cuda_common_prefix_tokens':common}),flush=True)
    finally:
        stop.set(); thread.join(timeout=10)
if __name__=='__main__': main()
