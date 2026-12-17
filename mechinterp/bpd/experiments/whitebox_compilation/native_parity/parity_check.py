import hashlib
import json
import os
from pathlib import Path
import sys
import time

import psutil
import torch

repo = Path(sys.argv[1])
checkpoint = Path(sys.argv[2])
receipt = Path(sys.argv[3])
sys.path.insert(0, str(repo))
from mechinterp.bpd.adapters.trm import TRMBPDAdapter, load_pretrained_trm
from mechinterp.loopscope02.scripts.trm_sudoku import TRM_CHECKPOINTS, encode_questions

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
started = time.monotonic()
sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
assert sha == TRM_CHECKPOINTS['gaoxin492']['sha256']
model = load_pretrained_trm(checkpoint, dtype=torch.float32).eval()
adapter = TRMBPDAdapter(model)
question = '53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79'
assert len(question) == 81
inputs = encode_questions([question], 'cpu')
with torch.no_grad():
    emb = model.encode_inputs(inputs)
    h0, l0 = model.init_states(1)
    h, l = model.act_step(h0, l0, emb)
    readouts, states, _, emb_adapter = adapter.rollout(inputs, adapter.calls_per_outer_step)
    n = adapter.calls_per_outer_step
    h_adapter, l_adapter = states[n - 1], states[n - 2]
    def diff(a, b):
        return float((a.float() - b.float()).abs().max().item())
    differences = {
        'input_embedding': diff(emb, emb_adapter),
        'high_state': diff(h, h_adapter),
        'low_state': diff(l, l_adapter),
        'full_logits': diff(model.lm_head(h), model.lm_head(h_adapter)),
        'digit_logits': diff(model.digit_logits(h), readouts[n - 1]),
        'q_head': diff(model.q_head(h[:, 0]), model.q_head(h_adapter[:, 0])),
    }
    assert all(v <= 1e-5 for v in differences.values()), differences
result = {
    'status': 'PASS', 'scope': 'BPD PureSudokuTRM act_step versus BPD adapter rollout; shared model and blocks, not an independent upstream implementation',
    'checkpoint_repo': 'gaoxin492/TinyRecursiveModels-Sudoku-Extreme-att',
    'checkpoint_revision': '33991b882368f425916d625a9ee614a7a85efe76',
    'checkpoint_filename': 'step_21700', 'checkpoint_sha256': sha,
    'bpd_commit': 'd93fb15ec5d9e87caefb5a7c8c983d982ef08e6c',
    'question_sha256': hashlib.sha256(question.encode()).hexdigest(),
    'case': 'single fixed public Sudoku example', 'batch_size': 1,
    'dtype': 'float32', 'device': 'cpu', 'torch_version': torch.__version__,
    'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(),
    'outer_steps': 1, 'l_level_invocations': n, 'max_abs_difference': differences,
    'tolerance': 1e-5, 'elapsed_seconds': time.monotonic() - started,
    'process_rss_bytes_at_end': psutil.Process(os.getpid()).memory_info().rss,
    'interventions': False,
}
receipt.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, indent=2))
