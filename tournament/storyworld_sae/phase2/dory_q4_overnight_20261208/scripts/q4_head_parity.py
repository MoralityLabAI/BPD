"""Full-vocabulary Q4-head engineering parity, not a semantic evaluation."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / 'outputs' / 'q4-head-parity'
SHA = '7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(8 << 20), b''):
            h.update(part)
    return h.hexdigest()

def register():
    OUT.mkdir(parents=True, exist_ok=False)
    prompt = '<|im_start|>system\n<|im_end|>\n<|im_start|>user\nReply with a short greeting.\n<|im_end|>\n<|im_start|>assistant\n<think></think>\n'
    rows = [{'id': f'head-parity-{i}', 'rendered': prompt, 'options': []} for i in range(2)]
    inputs = OUT / 'prompts.jsonl'
    inputs.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf8')
    spec = {'purpose':'engineering parity of Q4 native output head', 'checkpoint_sha256':SHA,
            'source_sha256':digest(ROOT / 'q4_head_probe.cpp'), 'prompts_sha256':digest(inputs),
            'probe':'same prompt repeated twice, two-loop CUDA Dory',
            'capture_sites':['l_out-16','l_out-28','l_out-40','result_norm'],
            'identity_note':'Dory virtual layer indices; no claim of correspondence to Inkling visits',
            'parity_rule':'finite logits; repeated native states and logits bit-identical; same full-vocabulary argmax; reconstructed full-head max absolute error <= 0.05 and rms error <= 0.005',
            'head':'Q6_K output.weight, F32 output_scale.weight divided by dory.init_std',
            'scope':'Engineering head test only; no lens fit, training, causal or BF16-transfer claim.'}
    (OUT / 'registration.json').write_text(json.dumps(spec, indent=2)+'\n',encoding='utf8')
    print('registered head parity', flush=True)

def run():
    import numpy as np
    from numpy.linalg import norm
    runtime = Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
    sys.path.insert(0, str(runtime / 'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce' / 'gguf-py'))
    import gguf
    from gguf.quants import dequantize
    model = runtime / 'storyworld' / 'sprite-dory-Q4_K_M.gguf'
    spec = json.loads((OUT / 'registration.json').read_text())
    if digest(model) != SHA or digest(OUT / 'prompts.jsonl') != spec['prompts_sha256'] or digest(ROOT / 'q4_head_probe.cpp') != spec['source_sha256']:
        raise ValueError('registered source, prompt or model changed')
    env = {**os.environ, 'LD_LIBRARY_PATH': str(runtime / 'cuda/lib') + ':/usr/lib/wsl/lib',
           'GGML_CUDA_DISABLE_GRAPHS':'1', 'OMP_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1'}
    with (OUT / 'native.jsonl').open('xb') as out, (OUT / 'native.log').open('xb') as log:
        p = subprocess.run([str(ROOT / 'q4_head_probe'), str(model), '2', '113', str(OUT / 'prompts.jsonl'), '512'],
                           stdout=out, stderr=log, env=env, timeout=900, check=False)
    if p.returncode:
        raise RuntimeError(f'native head probe exited {p.returncode}')
    rows = [json.loads(line) for line in (OUT / 'native.jsonl').read_text().splitlines()]
    if len(rows) != 2:
        raise ValueError('missing native head observations')
    a, b = rows
    states_equal = a['states'] == b['states'] and a['prompt_ids'] == b['prompt_ids']
    x = np.asarray(a['states']['result_norm'], dtype=np.float32)
    la = np.asarray(a['full_logits'], dtype=np.float32)
    lb = np.asarray(b['full_logits'], dtype=np.float32)
    reader = gguf.GGUFReader(model)
    tensors = {t.name:t for t in reader.tensors if t.name in ('output.weight','output_scale.weight')}
    head, scale = tensors['output.weight'], np.asarray(tensors['output_scale.weight'].data, dtype=np.float32)
    init_std = np.float32(reader.fields['dory.init_std'].contents())
    pred = np.empty(len(scale), dtype=np.float32)
    for start in range(0,len(scale),1024):
        stop = min(start + 1024, len(scale))
        matrix = dequantize(head.data[start:stop], head.tensor_type)
        pred[start:stop] = (matrix @ x) * (scale[start:stop] / init_std)
    diff = pred.astype(np.float64) - la.astype(np.float64)
    maxerr = float(np.max(np.abs(diff)))
    rmserr = float(np.sqrt(np.mean(diff * diff)))
    finite = bool(np.isfinite(pred).all() and np.isfinite(la).all())
    same_argmax = bool(np.argmax(pred) == np.argmax(la))
    logits_equal = bool(np.array_equal(la, lb))
    passed = finite and states_equal and logits_equal and same_argmax and maxerr <= .05 and rmserr <= .005
    report = {'status':'passed' if passed else 'failed', 'finite':finite,'native_states_equal':states_equal,
              'native_logits_equal':logits_equal,'same_full_vocab_argmax':same_argmax,
              'max_absolute_error':maxerr,'rms_error':rmserr,'native_top':int(np.argmax(la)),
              'reconstructed_top':int(np.argmax(pred)), 'native_logits_l2':float(norm(la)),
              'native_receipt_sha256':digest(OUT / 'native.jsonl'), 'model_sha256':SHA}
    (OUT / 'result.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report),flush=True)

if __name__ == '__main__':
    {'register':register,'run':run}[sys.argv[1]]()
