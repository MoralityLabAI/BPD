"""Validate tokenization, then capture frozen Q4 states for the breadth panel."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'outputs'/'q4-datagoblin-breadth'
WORK=Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/work')
SCRATCH=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
MODEL=SCRATCH/'storyworld'/'sprite-dory-Q4_K_M.gguf'
SHA='7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab'
SITES=('l_out-25','l_out-45','l_out-55','l_out-65','l_out-85','l_out-95')
LETTERS='ABCDEFGHIJKLMNOP'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(8<<20),b''): h.update(part)
    return h.hexdigest()

def run():
    spec=json.loads((OUT/'registration.json').read_text())
    if (sha(MODEL)!=SHA or sha(ROOT/'q4_breadth_probe.cpp')!=spec['probe_source_sha256']
            or sha(ROOT/'q4_breadth_probe')!=spec['probe_binary_sha256']
            or sha(Path(__file__))!=spec['capture_runner_sha256']
            or sha(OUT/'cases.jsonl')!=spec['cases_sha256'] or sha(OUT/'native-input.jsonl')!=spec['requests_sha256']):
        raise ValueError('registered source, checkpoint, or cases changed')
    cases=[json.loads(x) for x in (OUT/'cases.jsonl').read_text(encoding='utf8').splitlines()]
    inputs=[json.loads(x) for x in (OUT/'native-input.jsonl').read_text(encoding='utf8').splitlines()]
    if len(cases)!=spec['roots'] or [x['id'] for x in cases]!=[x['id'] for x in inputs]: raise ValueError('roster mismatch')
    # The CPU tokenizer uses the same verified GGUF and template, with no CUDA device.
    sys.path.insert(0,str(WORK)); import dory_bench_native as native
    native.RUN=OUT; native.SAMPLED=WORK/'campaign_dec06/four_seats_native_cpu'
    with native.NativeRPC(2,'tokenizer.log',gpu_layers=0,context_limit=2048,
                          environment_overrides={'CUDA_VISIBLE_DEVICES':'-1'}) as worker:
        info=worker.ask({'op':'model_info'})
        previous=json.loads((WORK/'storyworld_live/model_info.json').read_text())
        if hashlib.sha256(info['template'].encode()).hexdigest()!=previous['prompt_template_sha256']:
            raise ValueError('template differs from registered Q4 runtime')
        roster=None; lengths=[]
        for row in inputs:
            original=worker.tokens(row['rendered']); lengths.append(len(original))
            if len(original)>512: raise ValueError('prompt exceeds Q4 reader context: '+row['id'])
            ids=[]
            for tag in LETTERS:
                test=worker.tokens(row['rendered']+' '+tag)
                if len(test)!=len(original)+1 or test[:-1]!=original: raise ValueError('letter token boundary failure: '+row['id']+'/'+tag)
                ids.append(test[-1])
            if len(set(ids))!=len(LETTERS): raise ValueError('semantic letter tokens are not unique')
            if roster is None: roster=ids
            elif roster!=ids: raise ValueError('letter token roster changes by prompt')
    (OUT/'tokenizer-result.json').write_text(json.dumps({'letters':LETTERS,'token_ids':roster,'prompt_lengths':lengths},indent=2)+'\n')
    env={**os.environ,'LD_LIBRARY_PATH':str(SCRATCH/'cuda/lib')+':/usr/lib/wsl/lib','GGML_CUDA_DISABLE_GRAPHS':'1'}
    with (OUT/'native.jsonl').open('xb') as out, (OUT/'native.log').open('xb') as log:
        p=subprocess.run([str(ROOT/'q4_breadth_probe'),str(MODEL),'2','113',str(OUT/'native-input.jsonl'),'512'],
                         stdout=out,stderr=log,env=env,timeout=1800,check=False)
    if p.returncode: raise RuntimeError(f'native capture failed with exit {p.returncode}')
    native_rows=[json.loads(x) for x in (OUT/'native.jsonl').read_text().splitlines()]
    if len(native_rows)!=len(cases) or [x['id'] for x in native_rows]!=[x['id'] for x in cases]: raise ValueError('incomplete capture')
    with (OUT/'fit-captures.jsonl').open('x',encoding='utf8',newline='\n') as f:
        for case,record in zip(cases,native_rows):
            if record['loops']!=2 or set(record['states'])!=set(SITES): raise ValueError('incomplete state roster')
            if [record['options'][tag]['token'] for tag in LETTERS]!=roster: raise ValueError('native/tokenizer roster disagreement')
            token=roster[LETTERS.index(case['target_code'])]
            for site in SITES:
                state=record['states'][site]
                if len(state)!=2560 or not all(math.isfinite(x) for x in state): raise ValueError('invalid native state')
                f.write(json.dumps({'family':case['family'],'root':case['root'],'id':case['id'],'site':site,
                                    'target_token':token,'state':state},separators=(',',':'),allow_nan=False)+'\n')
    result={'status':'complete','roots':len(cases),'captured_rows':len(cases)*len(SITES),
            'fit_captures_sha256':sha(OUT/'fit-captures.jsonl'),'native_sha256':sha(OUT/'native.jsonl'),
            'token_ids':roster,'scope':'Previously exposed train-only roots; no heldout or model competence claim.'}
    (OUT/'capture-result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result),flush=True)

if __name__=='__main__': run()
