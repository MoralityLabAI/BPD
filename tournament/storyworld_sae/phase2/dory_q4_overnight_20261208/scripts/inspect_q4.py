import json
import os
import sys
from pathlib import Path

runtime = Path('/var/tmp/codex-dory-q4-1000-98a74c97ea09ac72f6ceda1559808fc0a2f447ce')
sys.path.insert(0, str(runtime / 'llama.cpp-98a74c97ea09ac72f6ceda1559808fc0a2f447ce' / 'gguf-py'))
import gguf

path = Path('/mnt/c/Users/patri/Documents/Codex/2026-11-28/get-dor/outputs/Dory1.0-4B-Q4_K_M.gguf')
reader = gguf.GGUFReader(path)
for tensor in reader.tensors:
    if tensor.name in ('output.weight', 'output_scale.weight', 'token_embd.weight'):
        print(json.dumps({'name': tensor.name, 'shape': tensor.shape.tolist(), 'data_shape': tensor.data.shape,
                          'dtype': str(tensor.data.dtype), 'type': str(tensor.tensor_type),
                          'bytes': int(tensor.n_bytes)}), flush=True)
print('init_std', reader.fields['dory.init_std'].contents(), flush=True)
print('reader_ok', flush=True)
