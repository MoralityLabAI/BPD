"""One visit-entry singleton coda per fitted visit, and four late native readouts."""
import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import lenses
import questions


SINGLETON_VISITS = (11, 17, 23, 29, 35, 41)
NATIVE_VISITS = (44, 45, 46, 47)
VISITS = SINGLETON_VISITS + NATIVE_VISITS
TOP = 10
CHUNK_SIZE = 24


def tokens_for_output(tokenizer, primary, backup):
    ordered = primary.tolist() + backup.tolist()
    seen = set()
    texts = []
    for token_id, text in zip(ordered, questions.token_strings(tokenizer, ordered), strict=True):
        if token_id in tokenizer.all_special_ids or not text.strip() or len(text) > 64 or text in seen:
            continue
        seen.add(text)
        texts.append(text)
        if len(texts) == TOP:
            return texts
    raise ValueError('fewer than ten distinct vocabulary tokens among the ranked candidates')


def main():
    model_id = os.environ['MODEL_ID']
    nnsight.register(lenses)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    items = questions.load(tokenizer)
    model = TransformersModel(model_id)
    addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]
    readouts = {}
    captured_primary = []
    for start in range(0, len(items), CHUNK_SIZE):
        batch = items[start:start + CHUNK_SIZE]
        inputs = [(torch.tensor([item.ids]), item.position) for item in batch]
        primary, backup = [], []
        with model.session(remote=True):
            for ids, position in inputs:
                with model.trace({'input_ids': ids, 'attention_mask': torch.ones_like(ids)}) as tracer:
                    one_primary, one_backup = [], []
                    for index, (layer, run) in enumerate(addresses):
                        for _ in tracer.iter[run]:
                            residual = lenses.layers(model)[layer].input[0, position]
                            if index < len(SINGLETON_VISITS):
                                scores = lenses.singleton_coda(model, residual).float()
                            else:
                                scores = lenses.logit_lens(model, residual).float()
                            assert scores.ndim == 1 and scores.numel() >= 200058
                            scores = scores[:200058]
                            assert torch.isfinite(scores).all().item()
                            one_primary.append(scores.topk(TOP).indices.cpu())
                            one_backup.append(scores.topk(128).indices.cpu())
                primary.append(one_primary)
                backup.append(one_backup)
            nnsight.save(primary)
            nnsight.save(backup)
        for item, first, extra in zip(batch, primary, backup, strict=True):
            readouts[item.id] = [
                {'layer': visit, 'tokens': tokens_for_output(tokenizer, ids, reserve)}
                for visit, ids, reserve in zip(VISITS, first, extra, strict=True)
            ]
            if os.environ.get('LLC_L1_TOKEN_IDS'):
                captured_primary.append([value.tolist() for value in first])
        print(f'{questions.DATASET}: read {min(start + CHUNK_SIZE, len(items))}/{len(items)}', flush=True)
    questions.write(items, readouts)
    if audit_path := os.environ.get('LLC_L1_TOKEN_IDS'):
        import numpy as np
        values = np.asarray(captured_primary, dtype=np.int32)
        assert values.shape == (len(items), len(VISITS), TOP)
        np.savez_compressed(audit_path, ids=np.array([item.id for item in items]), visits=np.array(SINGLETON_VISITS),
                            late_visits=np.array(NATIVE_VISITS), late=values[:, len(SINGLETON_VISITS):],
                            **{'ladder/singleton_L1': values[:, :len(SINGLETON_VISITS)]})


if __name__ == '__main__':
    main()
