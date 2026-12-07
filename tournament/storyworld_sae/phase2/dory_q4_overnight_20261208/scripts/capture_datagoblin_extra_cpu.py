"""Resumable CPU-native Q4 captures for an additional source-replayed gym panel."""
import hashlib,json,math,os,subprocess,time
from pathlib import Path
from uuid import uuid4
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs/q4-datagoblin-extra'
GATE=ROOT.parent/'outputs/q4-cpu-native-head/q8k-result.json'
GRAD=ROOT.parent/'outputs/q4-cpu-q8k-gradient/result.json'
RUNTIME=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=RUNTIME/'storyworld/sprite-dory-Q4_K_M.gguf'
SITES=('l_out-25','l_out-45','l_out-55','l_out-65','l_out-85','l_out-95')
TAGS='ABCDEFGHIJKLMNOP'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()
def lines(p): return [json.loads(s) for s in p.read_text().splitlines()] if p.exists() else []
def atomic(p,obj):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    for i in range(200):
        try: t.replace(p); return
        except PermissionError:
            if i==199: raise
            time.sleep(.05)
def heartbeat(phase,count):
    atomic(Path(os.environ['Q4_CAPTURE_HEARTBEAT']),{'phase':phase,'completed':count,'unix_time':time.time()})
def main():
    spec=json.loads((OUT/'registration.json').read_text()); pre=json.loads((OUT/'vocab-preflight.json').read_text()); gate=json.loads(GATE.read_text())
    checks=((MODEL,spec['model_sha256']),(OUT/'cases.jsonl',spec['cases_sha256']),(OUT/'native-input.jsonl',spec['requests_sha256']),
       (OUT/'vocab-preflight.json',spec['vocab_preflight_sha256']),(ROOT/'q4_more_1024_probe.cpp',spec['probe_source_sha256']),
       (ROOT/'q4_more_1024_probe',spec['probe_binary_sha256']),(Path(__file__),spec['capture_runner_sha256']),(GATE,spec['cpu_head_gate_sha256']),
       (GRAD,spec['cpu_gradient_gate_sha256']))
    grad=json.loads(GRAD.read_text())
    if any(sha(p)!=h for p,h in checks) or pre['status']!='passed' or gate['status']!='passed' or grad['surrogate_finite_gate']!='passed' or grad['forward_gate']!='passed': raise ValueError('registered capture or CPU-head gate changed')
    cases=lines(OUT/'cases.jsonl'); inputs=lines(OUT/'native-input.jsonl'); saved=lines(OUT/'native.jsonl'); roster=pre['token_ids']
    if len(cases)!=spec['prompts'] or [r['id'] for r in cases]!=[r['id'] for r in inputs] or [r['id'] for r in saved]!=[r['id'] for r in inputs[:len(saved)]]: raise ValueError('receipt prefix mismatch')
    def valid(row):
        if row['loops']!=2 or set(row['states'])!=set(SITES) or [row['options'][t]['token'] for t in TAGS]!=roster:
            raise ValueError('CPU-native state or token roster mismatch')
        if any(len(x)!=2560 or not all(math.isfinite(v) for v in x) for x in row['states'].values()): raise ValueError('invalid hidden state')
    for row in saved: valid(row)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','LD_LIBRARY_PATH':str(RUNTIME/'cuda/lib')+':/usr/lib/wsl/lib','GGML_CUDA_DISABLE_GRAPHS':'1'}
    parity=OUT/'reader-parity.json'
    if not parity.exists():
        longest=max(inputs,key=lambda r:pre['prompt_lengths'][r['id']]); runid=uuid4().hex[:10]
        request=OUT/f'parity-input-{runid}.jsonl'; request.write_text((json.dumps(longest)+'\n')*2)
        output=OUT/f'parity-native-{runid}.jsonl'; log=OUT/f'parity-native-{runid}.log'
        heartbeat('determinism_probe',0)
        with output.open('xb') as f,log.open('xb') as l:
            p=subprocess.run([str(ROOT/'q4_more_1024_probe'),str(MODEL),'2','0',str(request),'1024'],stdout=f,stderr=l,env=env,timeout=3600)
        if p.returncode: raise RuntimeError('CPU repeatability probe failed')
        results=lines(output)
        if len(results)!=2: raise ValueError('missing repeatability receipts')
        for row in results: valid(row)
        equal=all(results[0][k]==results[1][k] for k in ('prompt_ids','states','full_head_fingerprint','options'))
        atomic(parity,{'status':'passed' if equal else 'failed','repeated_prompt_id':longest['id'],
          'prompt_tokens':pre['prompt_lengths'][longest['id']],'receipt_sha256':sha(output),
          'scope':'Exact repeated CPU-native 1024-context reader on the longest panel prompt. Long prompts use 512-token microbatches.'})
        if not equal: raise ValueError('CPU native reader not deterministic')
    if json.loads(parity.read_text())['status']!='passed': raise ValueError('CPU reader parity failed')
    if len(saved)<len(inputs):
        runid=uuid4().hex[:10]; pending=OUT/f'pending-{runid}.jsonl'
        with pending.open('x',encoding='utf8',newline='\n') as f:
            for row in inputs[len(saved):]: f.write(json.dumps(row,separators=(',',':'))+'\n')
        with (OUT/f'native-{runid}.log').open('xb') as log,(OUT/'native.jsonl').open('a',encoding='utf8',newline='\n') as out:
            heartbeat('capture',len(saved))
            p=subprocess.Popen([str(ROOT/'q4_more_1024_probe'),str(MODEL),'2','0',str(pending),'1024'],stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf8',env=env)
            try:
                for line in p.stdout:
                    row=json.loads(line); valid(row)
                    if row['id']!=inputs[len(saved)]['id']: raise ValueError('native capture order mismatch')
                    out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'); out.flush(); os.fsync(out.fileno())
                    saved.append(row); heartbeat('capture',len(saved)); print(json.dumps({'completed':len(saved),'total':len(inputs)}),flush=True)
                if p.wait(): raise RuntimeError('CPU-native capture failed')
            finally:
                if p.poll() is None: p.terminate(); p.wait(timeout=15)
    if len(saved)!=len(cases): raise ValueError('capture incomplete')
    resultpath=OUT/'capture-result.json'
    if resultpath.exists(): raise FileExistsError('capture already complete')
    tmp=OUT/f'fit-captures-{uuid4().hex[:10]}.tmp'; final=OUT/'fit-captures.jsonl'
    if final.exists(): raise FileExistsError('inspect existing capture before resume')
    with tmp.open('x',encoding='utf8',newline='\n') as f:
        for case,row in zip(cases,saved):
            for site in SITES:
                record={'family':case['family'],'root':case['root'],'id':case['id'],'site':site,
                        'target_token':roster[TAGS.index(case['target_code'])],'state':row['states'][site]}
                f.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(final)
    result={'status':'complete','roots':len(cases),'rows':len(cases)*len(SITES),'fit_captures_sha256':sha(final),
            'native_sha256':sha(OUT/'native.jsonl'),'token_ids':roster,'sites':SITES,
            'scope':'Previously exposed source-train roots. CPU-native Q4 capture, matched CPU-head gate, no heldout or BF16 claim; useful COG rules can tie and BSAR labels are imbalanced.'}
    atomic(resultpath,result); print(json.dumps(result),flush=True)
if __name__=='__main__': main()
