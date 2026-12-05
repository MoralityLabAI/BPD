"""Capture two frozen synthetic SWL01 training prompts on NDIF for same-token parity."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
BANK = PROJECT / 'outputs/swl01/bank'
OUT = PROJECT / 'outputs/swl01/contest'
SOURCE = PROJECT / 'outputs/submission'
MODEL = 'thinkingmachines/Inkling-2-Mini'
VISITS = (12, 17, 24, 29, 36, 41, 42, 47)
CASES = ('SWL01-INKLING-SPRINT-20261205/train/0000/E1/table/action',
         'SWL01-INKLING-SPRINT-20261205/train/0001/E2/table/action')
VOCAB = 200058


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def id_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype='<i4').tobytes()).hexdigest()


def main():
    source_bank = BANK / 'public/train_calibration.jsonl'
    manifest = json.loads((BANK / 'manifest.json').read_bytes())
    digest = sha(source_bank)
    assert digest == manifest['files']['public\\train_calibration.jsonl']
    indexed = {row['case_id']: row for row in map(json.loads, source_bank.read_bytes().splitlines())}
    rows = [indexed[case] for case in CASES]
    assert all(row['split'] == 'train' for row in rows)
    assert len({row['root_id'] for row in rows}) == 2
    credential = Path(sys.argv[1])
    setting = next(line for line in credential.read_text().splitlines() if 'set_default_api_key(' in line)
    key = re.search(r'\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b', setting).group()
    os.environ.update(NDIF_API_KEY=key, NDIF_HOST='https://api.ndif.us', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    for variable in ('HF_TOKEN', 'OPENAI_API_KEY', 'OPENROUTER_API_KEY', 'TINKER_API_KEY'):
        os.environ.pop(variable, None)
    sys.path.insert(0, str(SOURCE))
    import lenses
    import nnsight
    from nnsight import TransformersModel
    import torch
    from transformers import AutoTokenizer

    nnsight.register(lenses)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    ids = [tokenizer(row['model_input'], add_special_tokens=False)['input_ids'] for row in rows]
    freeze = {
        'scope': 'SWL01 independently generated synthetic training roots only; numeric runtime comparison',
        'model': MODEL, 'visits': list(VISITS), 'checkpoint_identity': 'NDIF hosted model id; remote weight digest unavailable',
        'bank_sha256': digest, 'program_sha256': sha(Path(__file__)), 'lens_source_sha256': sha(SOURCE / 'lenses.py'),
        'pre_layer_coordinate': 'first positional layer input at final sequence token, float32 capture of effective native dtype',
        'final_coordinate': 'native model output logits after softcap, final sequence token, first 200058 vocabulary ids',
        'roots': [{'id': case, 'input_ids_sha256': id_hash(tokens), 'tokens': len(tokens)}
                  for case, tokens in zip(CASES, ids, strict=True)],
    }
    regfile = OUT / 'swl-ndif-parity-freeze.json'
    if regfile.exists():
        assert json.loads(regfile.read_bytes()) == freeze
    else:
        regfile.write_text(json.dumps(freeze, indent=2) + '\n', encoding='utf-8')
    model = TransformersModel(MODEL)
    addresses = [lenses.visit_address(model.config.text_config, v) for v in VISITS]
    inputs = [torch.tensor([row]) for row in ids]
    vectors, final_logits = [], []
    start = time.monotonic()
    with model.session(remote=True):
        for tokens in inputs:
            with model.trace({'input_ids': tokens, 'attention_mask': torch.ones_like(tokens)}) as tracer:
                states = []
                for layer, run in addresses:
                    for _ in tracer.iter[run]:
                        state = lenses.layers(model)[layer].input[0, -1]
                        states.append(state.float().cpu())
                final = model.output.logits[0, -1, :VOCAB].float().cpu()
            vectors.append(states)
            final_logits.append(final)
        nnsight.save(vectors)
        nnsight.save(final_logits)
    hidden = np.stack([np.stack([x.numpy() for x in row]) for row in vectors])
    logits = np.stack([x.numpy() for x in final_logits])
    assert hidden.shape == (2, 8, 2304) and np.isfinite(hidden).all()
    assert logits.shape == (2, VOCAB) and np.isfinite(logits).all()
    dst = OUT / 'swl-ndif-parity.npz'
    temp = dst.with_suffix('.partial.npz')
    np.savez_compressed(temp, ids=np.array(CASES), input_ids_hashes=[id_hash(row) for row in ids],
                        visits=np.array(VISITS), hidden=hidden, native_final_logits=logits)
    temp.replace(dst)
    receipt = {'elapsed_seconds': time.monotonic() - start, 'freeze_sha256': sha(regfile),
               'artifact_sha256': sha(dst), 'roots': 2, 'final_vocab_size': VOCAB}
    (OUT / 'swl-ndif-parity-capture.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
    print(receipt, flush=True)


if __name__ == '__main__':
    main()
