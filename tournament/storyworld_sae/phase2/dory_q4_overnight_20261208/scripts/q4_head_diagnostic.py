"""Post-hoc diagnosis of CUDA Q8_1 activation rounding, not a new parity pass."""
import json
from pathlib import Path
import sys
import numpy as np

root = Path(__file__).resolve().parent
out = root.parent / 'outputs' / 'q4-head-parity'
runtime = Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
sys.path.insert(0, str(runtime / 'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce' / 'gguf-py'))
import gguf
from gguf.quants import dequantize

row = json.loads((out / 'native.jsonl').read_text().splitlines()[0])
x = np.asarray(row['states']['result_norm'], np.float32)
native = np.asarray(row['full_logits'], np.float32)
groups = x.reshape(-1, 32)
d = np.max(np.abs(groups), axis=1, keepdims=True) / np.float32(127)
ratios = np.divide(groups, d, out=np.zeros_like(groups), where=d != 0)
# CUDA roundf rounds half values away from zero; its block scale is stored as half.
q = np.sign(ratios) * np.floor(np.abs(ratios) + np.float32(.5))
xq = (q * d.astype(np.float16).astype(np.float32)).reshape(-1)
model = runtime / 'storyworld' / 'sprite-dory-Q4_K_M.gguf'
reader = gguf.GGUFReader(model)
tensors = {t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
head = tensors['output.weight']
scale = np.asarray(tensors['output_scale.weight'].data, dtype=np.float32)
init = np.float32(reader.fields['dory.init_std'].contents())
pred = np.empty(len(scale),dtype=np.float32)
for start in range(0,len(scale),1024):
    end = min(start+1024,len(scale))
    w = dequantize(head.data[start:end], head.tensor_type)
    pred[start:end] = (w @ xq) * (scale[start:end] / init)
err = pred.astype(np.float64) - native.astype(np.float64)
result = {'status':'post_hoc_diagnostic_only','candidate':'CUDA-style 32-value Q8_1 rounding and half block scale',
          'max_absolute_error':float(np.max(np.abs(err))),'rms_error':float(np.sqrt(np.mean(err*err))),
          'top_equal':bool(np.argmax(pred) == np.argmax(native)),
          'interpretation':'Uses the already-exposed parity input; prospective independent checks and true native gradient tests remain required.'}
(out / 'q8-activation-diagnostic.json').write_text(json.dumps(result,indent=2)+'\n', encoding='utf8')
print(json.dumps(result),flush=True)
