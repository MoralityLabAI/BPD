"""One exposed engineering root; local files only. See GG_BPD08A_PROTOCOL.md."""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_PROGRESS_BARS='1')

import numpy as np
import psutil
import torch
from tokenizers import Tokenizer
from pretrained_message_hook import AdditivePatchSpec, InklingAdditiveHook, _adapter_digest

PROMPT = ('Relay audit: Ava and Bea have different switch states. Bea and Cora have the same '
          'switch state. Bea is observed ON. The state of Ava is')
EXPECTED_WEIGHT_HASH = '65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1'
EXPECTED_TOKEN_HASH = '7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6'
EXPECTED_SOURCE_BLOB = '78498834e2806e83a1bb96eea5cf5447d9b1531f'


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def blob(path):
    b = Path(path).read_bytes()
    return hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\0' + b).hexdigest()


def main():
    p = argparse.ArgumentParser()
    for arg in ('weights', 'snapshot', 'tokenizer', 'research-packages', 'looped-repo', 'bpd-repo', 'out'):
        p.add_argument('--' + arg, required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    heartbeat = a.out / 'heartbeat.json'
    def beat(stage):
        heartbeat.write_text(json.dumps({'stage': stage, 'time': time.time(),
            'cuda_allocated': torch.cuda.memory_allocated(), 'cuda_reserved': torch.cuda.memory_reserved()}))
    def save(name, data):
        (a.out / name).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    try:
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        if not torch.cuda.is_available() or torch.cuda.mem_get_info()[0] < 14 * 1024**3 or psutil.virtual_memory().available < 8 * 1024**3:
            raise RuntimeError('insufficient starting resources')
        beat('hashing')
        if sha(a.weights) != EXPECTED_WEIGHT_HASH or sha(a.tokenizer) != EXPECTED_TOKEN_HASH:
            raise RuntimeError('checkpoint or tokenizer hash mismatch')
        model_source = a.research_packages / 'transformers/models/inkling2_loop/modeling_inkling2_loop.py'
        if blob(model_source) != EXPECTED_SOURCE_BLOB:
            raise RuntimeError('transformers model source mismatch')
        if sha(a.snapshot / 'model.safetensors') != 'efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5':
            raise RuntimeError('snapshot hash mismatch')
        if sha(a.looped_repo / 'research_gym/inkling_routing_01/checkpoint.py') != '62752d07695129126dadb5579a652d495fb294fedc2555987893740e1e951cee':
            raise RuntimeError('loader source mismatch')
        if sha(a.bpd_repo / 'tournament/storyworld_sae/phase2/trn08_direct_weights.py') != '1179fd9fbe00fbd2ab3126b59e0fcae69902ca3cf234f6a2879613b2f840601c':
            raise RuntimeError('direct reader source mismatch')
        sys.path[:0] = [str(a.research_packages), str(a.looped_repo), str(a.bpd_repo / 'tournament/storyworld_sae')]
        from research_gym.inkling_routing_01 import checkpoint as ck
        from phase2.trn08_direct_weights import DirectWeights
        tok = Tokenizer.from_file(str(a.tokenizer))
        ids = tok.encode(PROMPT).ids
        labels = [tok.encode(s, add_special_tokens=False).ids for s in (' OFF', ' ON')]
        if any(len(x) != 1 for x in labels):
            raise RuntimeError('contrast labels must be single tokens')
        labels = [x[0] for x in labels]
        beat('load_model')
        start = time.monotonic()
        with DirectWeights(a.weights) as weights:
            model, count = ck.load_model(a.snapshot, weights, 'cuda')
            if count != 176:
                raise RuntimeError('packed model mismatch')
            module = model.model.message_input
            x = torch.tensor([ids], device='cuda')
            def forward():
                with torch.inference_mode():
                    h = model.model(x, attention_mask=torch.ones_like(x), use_cache=False).last_hidden_state
                    return model.logit_softcap(model.lm_head(h[:, -1]).float())[0, :200058].detach().cpu()
            capture = []
            def capture_first(_module, args):
                if len(capture) == 0:
                    capture.append(args[1][0, -1].detach().cpu().float().tolist())
            beat('clean_forward')
            handle = module.register_forward_pre_hook(capture_first)
            try:
                clean = forward()
            finally:
                handle.remove()
            if len(capture) != 1:
                raise RuntimeError('failed to capture boundary')
            base = capture[0]
            norm = float(np.linalg.norm(np.asarray(base, dtype=np.float64)))
            if not np.isfinite(norm) or norm <= 0:
                raise RuntimeError('invalid boundary radius')
            save('clean.json', {'contrast': float(clean[labels[0]] - clean[labels[1]]),
                 'top1_correct': bool(clean.argmax().item() == labels[0]), 'boundary_l2': norm,
                 'prompt_sha256': hashlib.sha256(PROMPT.encode()).hexdigest(), 'label_ids': labels})
            site = hashlib.sha256(b'gg-bpd08a-exposed-engineering-root').hexdigest()
            outputs = {}
            for name, sign in [('zero', 0), ('positive', 1), ('negative', -1)]:
                delta = [0.] * len(base)
                delta[0] = float(sign * .02 * norm)
                req = {'component': 0, 'kind': 'component', 'sign': sign or 1,
                       'delta': delta, 'delta_sha256': _adapter_digest(delta)}
                spec = AdditivePatchSpec(site, req, tuple(base))
                beat(name + '_forward')
                with InklingAdditiveHook(module, spec) as hook:
                    result = forward()
                rec = hook.finish()
                difference = float((clean - result).abs().max())
                if sign == 0 and difference > .003:
                    raise RuntimeError('zero-hook full-logit parity failed')
                rec.update(arm=name, contrast=float(result[labels[0]] - result[labels[1]]),
                           top1_correct=bool(result.argmax().item() == labels[0]),
                           clean_logit_max_abs_diff=difference)
                save(name + '.json', rec)
                outputs[name] = {'contrast': rec['contrast'], 'max_logit_difference': difference,
                                 'delivered': rec['delivered']}
            save('result.json', {'status': 'ENGINEERING_PASS', 'arms': outputs,
                 'elapsed_seconds': time.monotonic()-start,
                 'peak_cuda_allocated': torch.cuda.max_memory_allocated(),
                 'peak_cuda_reserved': torch.cuda.max_memory_reserved(), 'native_model_forwards': 4})
            beat('complete')
    except Exception as exc:
        save('failure.json', {'status': 'ENGINEERING_FAIL', 'error_type': type(exc).__name__,
             'error': str(exc), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
