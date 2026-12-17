"""Compare BPD with the pinned upstream TRM, without modifying either forward."""
import hashlib
import json
import sys
import time
from pathlib import Path

root = Path(__file__).resolve().parents[1]
repo = root / 'work/BPD'
upstream = root / 'work/TinyRecursiveModels'
snapshot = root / 'work/hf-cache/hub/models--gaoxin492--TinyRecursiveModels-Sudoku-Extreme-att/snapshots/33991b882368f425916d625a9ee614a7a85efe76'
sys.path[:0] = [str(root / 'work/parity_deps'), str(upstream), str(repo)]
import einops
import psutil
import torch
import yaml
from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1
from mechinterp.bpd.adapters.trm import load_pretrained_trm
from mechinterp.loopscope02.scripts.trm_sudoku import encode_questions

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
start = time.monotonic()
checkpoint = snapshot / 'step_21700'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(checkpoint) == '932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3'
source_path = upstream / 'models/recursive_reasoning/trm.py'
assert source_path.read_bytes().replace(b'\r\n', b'\n') == (snapshot / 'trm.py').read_bytes().replace(b'\r\n', b'\n')
raw = torch.load(checkpoint, map_location='cpu', weights_only=True)
assert all(k.startswith('_orig_mod.model.') for k in raw)
upstream_sd = {k.removeprefix('_orig_mod.model.'): v for k, v in raw.items()}
config = yaml.safe_load((snapshot / 'all_config.yaml').read_text())['arch']
config.update(batch_size=1, seq_len=81, vocab_size=11, num_puzzle_identifiers=1)
question = '53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79'
inputs = encode_questions([question], 'cpu')
batch = {'inputs': inputs, 'puzzle_identifiers': torch.zeros(1, dtype=torch.long)}
def difference(a, b):
    return float((a.float() - b.float()).abs().max().item())

results = {}
for dtype in ('float32', 'bfloat16'):
    cfg = dict(config, forward_dtype=dtype)
    original = TinyRecursiveReasoningModel_ACTV1(cfg).eval()
    original.load_state_dict(upstream_sd, strict=True)
    bpd = load_pretrained_trm(checkpoint, dtype=getattr(torch, dtype)).eval()
    # The only changed values are the two rotary tables. The upstream forward
    # and all model parameters, states, input and configuration stay untouched.
    bpd.cos, bpd.sin = (x.detach().clone() for x in original.inner.rotary_emb())
    upstream_calls, bpd_calls = [], []
    hooks = [original.inner.L_level.register_forward_hook(lambda m, args, out: upstream_calls.append(out.detach().clone())),
             bpd.layers[-1].register_forward_hook(lambda m, args, out: bpd_calls.append(out.detach().clone()))]
    steps = []
    with torch.no_grad():
        carry = original.initial_carry(batch)
        h, l = bpd.init_states(1)
        input_upstream = original.inner._input_embeddings(inputs, batch['puzzle_identifiers'])
        input_bpd = bpd.encode_inputs(inputs)
        for step in range(3):
            u0, b0 = len(upstream_calls), len(bpd_calls)
            carry, out = original(carry, batch)
            h, l = bpd.act_step(h, l, input_bpd)
            a, b = upstream_calls[u0:], bpd_calls[b0:]
            assert len(a) == len(b) == 21
            logits = bpd.lm_head(h)[:, bpd.puzzle_emb_len:]
            q = bpd.q_head(h[:, 0]).float()
            boundary_diffs = [difference(x, y) for x, y in zip(a, b)]
            steps.append({'step': step + 1, 'embedding': difference(input_upstream, input_bpd),
                          'high_state': difference(carry.inner_carry.z_H, h),
                          'low_state': difference(carry.inner_carry.z_L, l),
                          'max_internal_boundary': max(boundary_diffs),
                          'first_differing_invocation_1based': next((i + 1 for i, v in enumerate(boundary_diffs) if v != 0), None),
                          'full_logits': difference(out['logits'], logits),
                          'different_digit_argmax_cells': int((out['logits'][..., 2:11].argmax(-1) != logits[..., 2:11].argmax(-1)).sum().item()),
                          'q_halt': difference(out['q_halt_logits'], q[:, 0]),
                          'q_continue': difference(out['q_continue_logits'], q[:, 1]),
                          'upstream_steps': int(carry.steps.item()), 'upstream_halted': bool(carry.halted.item())})
    for hook in hooks:
        hook.remove()
    cos, sin = original.inner.rotary_emb()
    results[dtype] = {'rope_cos_max_abs_difference': difference(cos, bpd.cos),
                      'rope_sin_max_abs_difference': difference(sin, bpd.sin), 'steps': steps}
    del original, bpd, carry, h, l, upstream_calls, bpd_calls

maximum = max(v for group in results.values() for row in group['steps'] for k, v in row.items() if k in ('embedding','high_state','low_state','max_internal_boundary','full_logits','q_halt','q_continue'))
result = {'status': 'PASS' if maximum <= 1e-5 else 'FAIL', 'tolerance': 1e-5,
          'scope': 'three outer evaluation steps, one fixed Sudoku, independent upstream TRM and BPD implementations; common checkpoint and CPU',
          'checkpoint_repo': 'gaoxin492/TinyRecursiveModels-Sudoku-Extreme-att',
          'checkpoint_revision': '33991b882368f425916d625a9ee614a7a85efe76', 'checkpoint_sha256': sha(checkpoint),
          'upstream_repository': 'https://github.com/SamsungSAILMontreal/TinyRecursiveModels',
          'upstream_commit': 'c01103738605ba39d1430519b1ee0c62f4c707f8',
          'upstream_source_sha256_raw': sha(source_path), 'checkpoint_source_sha256_raw': sha(snapshot / 'trm.py'),
          'source_files_equal_after_crlf_normalization': True,
          'layers_sha256': sha(upstream / 'models/layers.py'), 'sparse_embedding_sha256': sha(upstream / 'models/sparse_embedding.py'),
          'bpd_commit': 'd93fb15ec5d9e87caefb5a7c8c983d982ef08e6c',
          'question_sha256': hashlib.sha256(question.encode()).hexdigest(), 'batch_size': 1,
          'device': 'cpu', 'torch_version': torch.__version__, 'einops_version': einops.__version__,
          'torch_threads': torch.get_num_threads(), 'torch_interop_threads': torch.get_num_interop_threads(),
          'upstream_config_native_dtype': config['forward_dtype'], 'results': results,
          'elapsed_seconds': time.monotonic() - start, 'process_rss_bytes_at_end': psutil.Process().memory_info().rss,
          'interventions': 'BPD cosine and sine buffers replaced with upstream float32 buffers before inference; all model weights and inputs unchanged'}
output = Path(sys.argv[1])
output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
print(json.dumps(result, indent=2), flush=True)
sys.exit(0 if result['status'] == 'PASS' else 1)
