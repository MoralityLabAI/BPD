"""Bind the prepared extra panel to the CPU Q8_K head and native reader."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
out=root.parent/'outputs/q4-datagoblin-extra'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
path=out/'registration.json'; spec=json.loads(path.read_text())
head=root.parent/'outputs/q4-cpu-native-head/q8k-result.json'
grad=root.parent/'outputs/q4-cpu-q8k-gradient/result.json'
vocab=out/'vocab-preflight.json'
if json.loads(vocab.read_text())['status']!='passed' or json.loads(head.read_text())['status']!='passed': raise ValueError('preflight failed')
g=json.loads(grad.read_text())
if g['forward_gate']!='passed' or g['surrogate_finite_gate']!='passed': raise ValueError('gradient gate failed')
if (out/'native.jsonl').exists(): raise ValueError('capture already started')
spec.update({'model_sha256':json.loads(head.read_text())['model_sha256'],'vocab_preflight_sha256':sha(vocab),
 'cpu_head_gate_sha256':sha(head),'cpu_gradient_gate_sha256':sha(grad),
 'probe_source_sha256':sha(root/'q4_more_1024_probe.cpp'),'probe_binary_sha256':sha(root/'q4_more_1024_probe'),
 'capture_runner_sha256':sha(root/'capture_datagoblin_extra_cpu.py'),
 'capture_plan':'CPU-native Q4, two loops, 1024 context, longest-prompt repeatability before 15 ordered captures. Above 512 tokens use chunked prefill.',
 'training_head':'CPU Q6_K output head with Q8_K activation reconstruction and straight-through surrogate; finite gate is limited to one prompt and three directions.'})
path.write_text(json.dumps(spec,indent=2)+'\n')
print('Registered CPU-native Q4 extra-panel capture.')
