"""Verify extra-panel Q4 token boundaries and context without loading weights."""
import hashlib,json,os,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
out=root.parent/'outputs/q4-datagoblin-extra'
scratch=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
model=scratch/'storyworld/sprite-dory-Q4_K_M.gguf'
env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','LD_LIBRARY_PATH':str(scratch/'cuda/lib')+':/usr/lib/wsl/lib'}
with (out/'vocab-preflight.log').open('xb') as log:
    p=subprocess.run([str(root/'q4_tokenizer_only'),str(model),str(out/'native-input.jsonl')],stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf8',env=env)
if p.returncode: raise RuntimeError('vocabulary preflight failed')
rows=[json.loads(s) for s in p.stdout.splitlines()]
spec=json.loads((out/'registration.json').read_text())
expected=json.loads((root.parent/'outputs/q4-datagoblin-breadth/tokenizer-result.json').read_text())['token_ids'][:16]
if len(rows)!=spec['prompts']: raise ValueError('prompt count mismatch')
failures=[]
for r in rows:
    actual=[r['option_ids'][tag] for tag in 'ABCDEFGHIJKLMNOP']
    if not r['aligned'] or actual!=expected or r['prompt_tokens']>1024:
        failures.append({'id':r['id'],'prompt_tokens':r['prompt_tokens'],'aligned':r['aligned'],'roster_matches':actual==expected})
summary={'status':'passed' if not failures else 'failed','prompts':len(rows),'max_prompt_tokens':max(r['prompt_tokens'] for r in rows),
         'failures':failures,'prompt_lengths':{r['id']:r['prompt_tokens'] for r in rows},'token_ids':expected,
         'context_limit':1024,'note':'Above 512 tokens, native inference uses chunked prefill; no equivalence to unchunked 1024 prefill is asserted.'}
(out/'vocab-preflight.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary),flush=True)
if failures: raise ValueError('extra-panel tokenizer/context check failed')
