"""Use a later completed train-only NDIF fit with the already frozen donor vectors."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

import swl_ndif_donor as pilot
import swl_ndif_donor_extension as extension
from swl_ndif_parity import MODEL, OUT, SOURCE, sha


def main():
    if datetime.now(timezone.utc) >= extension.STOP:
        return
    setting = next(line for line in Path(sys.argv[1]).read_text().splitlines() if 'set_default_api_key(' in line)
    key = re.search(r'\b[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}\b', setting).group()
    os.environ.update(NDIF_API_KEY=key, NDIF_HOST='https://api.ndif.us', HF_HUB_DISABLE_IMPLICIT_TOKEN='1')
    for name in ('HF_TOKEN', 'OPENAI_API_KEY', 'OPENROUTER_API_KEY', 'TINKER_API_KEY'):
        os.environ.pop(name, None)
    sys.path.insert(0, str(SOURCE))
    import lenses
    import nnsight
    import torch
    from nnsight import TransformersModel
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows, freeze_path = pilot.read_plan(tokenizer)
    effect_path = OUT / 'swl-ndif-donor-effects.json'
    effect = json.loads(effect_path.read_bytes())
    plan = OUT / 'swl-ndif-donor-dose.npz'
    assert effect['freeze_sha256'] == sha(freeze_path) and effect['numeric_plan_sha256'] == sha(plan)
    before = OUT / 'swl-ndif-donor-supplement.json'
    if before.exists() and json.loads(before.read_bytes()).get('status') == 'completed':
        return
    try:
        fitted, reason = extension.qualify(tokenizer, rows)
    except (AssertionError, ImportError, KeyError, OSError, ValueError) as exc:
        fitted, reason = None, f'NDIF fit provenance gate failed ({type(exc).__name__})'
    if fitted is None:
        pilot.save_json(before, {'status': reason})
        return
    nnsight.register(lenses)
    model = TransformersModel(MODEL)
    inputs = [torch.tensor([row[3]]) for row in rows]
    with np.load(plan, allow_pickle=False) as data:
        extension.effects(fitted, model, inputs, data['recipient'], data['donor'], data['proposed_deltas'],
                          data['requested_l2'], torch, nnsight, lenses, rows)


if __name__ == '__main__':
    main()
