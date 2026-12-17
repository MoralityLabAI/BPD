"""Run a single frozen early lens and four stock late readouts."""
import os

import nnsight
import torch
from nnsight import TransformersModel
from transformers import AutoTokenizer

import frozen
import lenses
import questions
from entry_config import ARM, HUB_REPO, HUB_REVISION, WEIGHT_NAME, WEIGHT_SHA256

MODEL_ID = os.environ["MODEL_ID"]
VISITS = frozen.EARLY + frozen.LATE
TOP = 10
QUESTIONS_PER_REQUEST = 100

assert VISITS == tuple(sorted(set(VISITS))) and len(VISITS) == questions.MAX_LAYERS
if not HUB_REPO or not HUB_REVISION:
    raise RuntimeError("Set the approved Hugging Face repository and immutable revision at build time.")

nnsight.register(lenses)
nnsight.register(frozen)
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
items = questions.load(tokenizer)
model = TransformersModel(MODEL_ID)
addresses = [lenses.visit_address(model.config.text_config, visit) for visit in VISITS]

readouts = {}
for start in range(0, len(items), QUESTIONS_PER_REQUEST):
    batch = items[start : start + QUESTIONS_PER_REQUEST]
    inputs = [(torch.tensor([item.ids]), item.position) for item in batch]
    repository = HUB_REPO
    revision = HUB_REVISION
    filename = WEIGHT_NAME
    digest = WEIGHT_SHA256
    token = os.environ.get("HF_TOKEN")
    arm = ARM
    best = []
    with model.session(remote=True):
        state = frozen.fetch_frozen(repository, filename, revision, digest, token)
        for ids, position in inputs:
            with model.trace({"input_ids": ids, "attention_mask": torch.ones_like(ids)}) as tracer:
                per_visit = []
                for visit, (layer, run) in zip(VISITS, addresses):
                    for _ in tracer.iter[run]:
                        h = lenses.layers(model)[layer].input[0, position]
                        if visit < 44:
                            residual = frozen.transform(h, state, arm, visit)
                            scores = lenses.logit_lens(model, residual).float()[:200058]
                            per_visit.append(frozen.finite_top10(scores).cpu())
                        else:
                            scores = lenses.logit_lens(model, h)
                            per_visit.append(scores.float().topk(TOP).indices.cpu())
            best.append(per_visit)
        nnsight.save(best)

    for item, per_visit in zip(batch, best, strict=True):
        result = []
        for visit, token_ids in zip(VISITS, per_visit, strict=True):
            strings = questions.token_strings(tokenizer, token_ids.tolist())
            if len(strings) != TOP or any(not (isinstance(s, str) and 0 < len(s) <= 64) for s in strings):
                raise ValueError(f"{item.id}: invalid token strings at visit {visit}")
            result.append({"layer": visit, "tokens": strings})
        readouts[item.id] = result
    print(f"{questions.DATASET}: read {min(start + QUESTIONS_PER_REQUEST, len(items))} of {len(items)} questions", flush=True)

questions.write(items, readouts)
