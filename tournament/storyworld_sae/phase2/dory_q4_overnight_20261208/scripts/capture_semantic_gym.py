"""Resumable native Q4 captures for Boolean semantic prefix pairs."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time
from uuid import uuid4

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'/'q4-boolean-semantic-gym'
SCRATCH=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=SCRATCH/'storyworld'/'sprite-dory-Q4_K_M.gguf'
SHA='7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab'
SITES=('l_out-16','l_out-28','l_out-40','l_out-56','l_out-68','l_out-80')
TAGS='ABCDEFGH'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''): h.update(part)
    return h.hexdigest()

def read(path):
    if not path.exists(): return []
    with path.open(encoding='utf8') as f: return [json.loads(line) for line in f if line.strip()]

def heartbeat(completed):
    path=Path(os.environ.get('Q4_CAPTURE_HEARTBEAT',str(OUT/'heartbeat.json')))
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps({'captured_prompts':completed,'unix_time':time.time()})+'\n')
    # Windows readers may briefly deny replacement of an open destination.
    for attempt in range(200):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt==199: raise
            time.sleep(.05)

def run():
    spec=json.loads((OUT/'registration.json').read_text())
    if (sha(MODEL)!=SHA or sha(OUT/'cases.jsonl')!=spec['cases_sha256'] or sha(OUT/'native-input.jsonl')!=spec['requests_sha256']
            or sha(ROOT/'q4_semantic_probe.cpp')!=spec['probe_source_sha256'] or sha(ROOT/'q4_semantic_probe')!=spec['probe_binary_sha256']
            or sha(Path(__file__))!=spec['capture_runner_sha256']): raise ValueError('registered capture identity changed')
    cases=read(OUT/'cases.jsonl'); inputs=read(OUT/'native-input.jsonl'); saved=read(OUT/'native.jsonl')
    if len(cases)!=spec['prompts'] or [r['id'] for r in inputs]!=[r['id'] for r in cases]: raise ValueError('registered prompt roster mismatch')
    if [r['id'] for r in saved]!=[r['id'] for r in inputs[:len(saved)]]: raise ValueError('existing receipt prefix is incomplete or reordered')
    roster=json.loads((ROOT.parent/'outputs/q4-datagoblin-breadth/tokenizer-result.json').read_text())['token_ids'][:8]
    def validate(row):
        if row['loops']!=2 or set(row['states'])!=set(SITES): raise ValueError('native state site mismatch')
        if [row['options'][tag]['token'] for tag in TAGS]!=roster: raise ValueError('semantic code tokenization changed')
        for site in SITES:
            x=row['states'][site]
            if len(x)!=2560 or not all(math.isfinite(value) for value in x): raise ValueError('invalid Q4 state')
    for row in saved: validate(row)
    if len(saved)<len(inputs):
        runid=uuid4().hex[:10]; pending=OUT/('pending-'+runid+'.jsonl')
        with pending.open('x',encoding='utf8',newline='\n') as f:
            for row in inputs[len(saved):]: f.write(json.dumps(row,separators=(',',':'))+'\n')
        env={**os.environ,'LD_LIBRARY_PATH':str(SCRATCH/'cuda/lib')+':/usr/lib/wsl/lib','GGML_CUDA_DISABLE_GRAPHS':'1'}
        with (OUT/('native-'+runid+'.log')).open('xb') as log, (OUT/'native.jsonl').open('a',encoding='utf8',newline='\n') as out:
            p=subprocess.Popen([str(ROOT/'q4_semantic_probe'),str(MODEL),'2','113',str(pending),'512'],
                               stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf8',env=env)
            try:
                for line in p.stdout:
                    row=json.loads(line); expected=inputs[len(saved)]['id']
                    if row['id']!=expected: raise ValueError('native output order changed')
                    validate(row); out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n'); out.flush(); os.fsync(out.fileno())
                    saved.append(row); heartbeat(len(saved))
                    if len(saved)%8==0: print(json.dumps({'event':'capture_progress','completed':len(saved),'total':len(inputs)}),flush=True)
                code=p.wait()
                if code: raise RuntimeError(f'native reader exited {code}; partial receipts retained')
            finally:
                if p.poll() is None: p.terminate(); p.wait(timeout=15)
    if len(saved)!=len(cases): raise ValueError('incomplete capture; resume using saved prefix')
    output=OUT/'fit-captures.jsonl'
    if output.exists(): raise FileExistsError('refusing to overwrite completed fit captures')
    with output.open('x',encoding='utf8',newline='\n') as f:
        for case,row in zip(cases,saved):
            token=roster[TAGS.index(case['target_code'])]
            for site in SITES:
                record={'family':'boolean_affine_single_edit_engineering','root':case['root'],'start':case['start'],
                        'tick':case['tick'],'site':site,'target_token':token,'semantic_state':case['semantic_state'],
                        'transition':case['transition'],'state':row['states'][site]}
                f.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
    result={'status':'complete','roots':spec['roots'],'prompts':len(cases),'captured_rows':len(cases)*len(SITES),
            'fit_captures_sha256':sha(output),'native_receipts_sha256':sha(OUT/'native.jsonl'),'semantic_token_roster':roster,
            'sites':SITES,'scope':'Simplified train-only engineering grammar; no heldout or competence claim.'}
    (OUT/'capture-result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result),flush=True)

if __name__=='__main__': run()
