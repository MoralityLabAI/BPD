"""Check the fixed code roster and Q4 context length without loading model weights."""
import json
import os
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parent
out=root.parent/'outputs'/'q4-datagoblin-more'
scratch=Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
model=scratch/'storyworld/sprite-dory-Q4_K_M.gguf'
env={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','LD_LIBRARY_PATH':str(scratch/'cuda/lib')+':/usr/lib/wsl/lib'}
with (out/'vocab-preflight.log').open('xb') as log:
    result=subprocess.run([str(root/'q4_tokenizer_only'),str(model),str(out/'native-input.jsonl')],capture_output=False,
                          stdout=subprocess.PIPE,stderr=log,text=True,encoding='utf8',env=env,check=False)
if result.returncode: raise RuntimeError(f'vocabulary preflight failed: {result.returncode}')
rows=[json.loads(line) for line in result.stdout.splitlines()]
expected=json.loads((root.parent/'outputs/q4-datagoblin-breadth/tokenizer-result.json').read_text())['token_ids']
if len(rows)!=15: raise ValueError('unexpected number of requests')
failures=[]
for row in rows:
    ids=[row['option_ids'][tag] for tag in 'ABCDEFGHIJKLMNOP']
    if not row['aligned'] or ids!=expected or row['prompt_tokens']>512:
        failures.append({'id':row['id'],'prompt_tokens':row['prompt_tokens'],'aligned':row['aligned'],'roster_matches':ids==expected})
summary={'status':'passed' if not failures else 'failed','prompts':len(rows),'max_prompt_tokens':max(r['prompt_tokens'] for r in rows),
         'failures':failures,'prompt_lengths':{r['id']:r['prompt_tokens'] for r in rows}}
(out/'vocab-preflight.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
print(json.dumps(summary),flush=True)
