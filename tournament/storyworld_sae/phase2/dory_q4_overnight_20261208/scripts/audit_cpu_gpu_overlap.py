"""Compare the already-exposed overlap of the CPU and GPU fold-3 runs."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent.parent/'outputs'
def events(path):
    with path.open(encoding='utf8') as f:
        return [json.loads(s) for s in f if s.strip()]
def select(rows):
    return {r['step']:r['loss'] for r in rows if r.get('event')=='step' and r.get('fold')==3 and r.get('arm')=='forward'}
gpu=select(events(root/'q4-more-gym-crossfit/training.jsonl'))
cpu=select(events(root/'q4-more-gym-crossfit-cpu/training.jsonl'))
shared=sorted(set(gpu)&set(cpu))
if not shared: raise ValueError('no matching checkpoints')
out={'scope':'Same fold, seed, schedule and initialization across the prior partial GPU run and restarted CPU run. Loss differences show numerical/backend drift; they do not prove equivalent training or generalization.',
     'comparisons':[{'step':s,'gpu_loss':gpu[s],'cpu_loss':cpu[s],'absolute_difference':abs(gpu[s]-cpu[s])} for s in shared]}
(root/'q4-more-gym-crossfit-cpu/backend-overlap-audit.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'steps':shared,'max_loss_difference':max(x['absolute_difference'] for x in out['comparisons'])}))
