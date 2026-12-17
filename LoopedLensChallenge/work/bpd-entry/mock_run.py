"""Exercise a candidate entry end-to-end using a local mock NDIF session."""
import contextlib
import importlib.util
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
import sys
import types
from unittest.mock import patch
import urllib.request

import torch

from build import ARMS
from frozen import EARLY, LATE, VOCAB

root = Path(__file__).resolve().parent
staged = root / "staged-official-topk"
fixtures = root / "mock-fixtures"
fixtures.mkdir(exist_ok=True)
(fixtures / "questions.jsonl").write_text("".join(json.dumps(dict(
    id=f"fixture-{i}", model_input="synthetic", read_position=0, read_token="1"
))+"\n" for i in range(2)), encoding="utf-8")
calls = {"trace": 0, "session": 0}
state = types.SimpleNamespace(input=torch.linspace(-1, 1, 2304, dtype=torch.bfloat16).reshape(1, 1, 2304))
head = torch.arange(VOCAB + 6, dtype=torch.float32)

class Tracer:
    iter = {i:[None] for i in range(3)}

class Model:
    def __init__(self, _):
        self.config = types.SimpleNamespace(text_config=types.SimpleNamespace(
            loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3, num_hidden_layers=24))
        self.model = types.SimpleNamespace(language_model=types.SimpleNamespace(layers=[state]*24, norm=lambda h: h))

    def lm_head(self, h):
        assert h.shape == (2304,) and h.dtype == torch.bfloat16
        return head

    @contextlib.contextmanager
    def session(self, remote):
        assert remote
        calls["session"] += 1
        yield

    @contextlib.contextmanager
    def trace(self, inputs):
        assert tuple(inputs["input_ids"].shape) == (1, 1)
        calls["trace"] += 1
        yield Tracer()

class Tokenizer:
    @classmethod
    def from_pretrained(cls, _):
        return cls()

    def __call__(self, prompt, add_special_tokens):
        assert prompt == "synthetic" and not add_special_tokens
        return {"input_ids":[1]}

    def decode(self, ids):
        return str(ids[0])

ndif = types.ModuleType("nnsight")
ndif.TransformersModel = Model
ndif.register = lambda _: None
ndif.save = lambda _: None
tf = types.ModuleType("transformers")
tf.AutoTokenizer = Tokenizer

for arm in ARMS:
    candidate = staged / arm.replace("/", "-")
    output = fixtures / candidate.name
    output.mkdir(exist_ok=True)
    ZIP = json.loads((candidate/"release-receipt.json").read_bytes())
    code = types.SimpleNamespace(ARM=arm, HUB_REPO="test/weights", HUB_REVISION="0"*40,
        WEIGHT_NAME="weights.safetensors", WEIGHT_SHA256=ZIP["weights_sha256"])
    raw = (candidate/"weights/weights.safetensors").read_bytes()
    calls.update(trace=0, session=0)
    os.environ.update(DATASET_NAME="mock_fixture", DATASET_PATH=str(fixtures), OUTPUT_DIR=str(output),
                      MODEL_ID="test/model")
    for name in ("questions", "lenses"):
        sys.modules.pop(name, None)
    lineup = {"nnsight":ndif, "transformers":tf, "entry_config":code}
    sys.path.insert(0,str(candidate/"submission"))
    with patch.dict(sys.modules, lineup), patch.object(urllib.request,"urlopen", return_value=BytesIO(raw)) as fetch:
        runpy.run_path(str(candidate/"submission/main.py"), run_name="__main__")
    sys.path.pop(0)
    assert calls == {"trace":2, "session":1} and fetch.call_count == 1
    rows = list(map(json.loads,(output/"readouts.jsonl").read_bytes().splitlines()))
    assert [r["id"] for r in rows] == ["fixture-0","fixture-1"]
    for row in rows:
        assert [r["layer"] for r in row["readouts"]] == [*EARLY,*LATE]
        for result in row["readouts"]:
            top = VOCAB-1 if result["layer"] in EARLY else VOCAB+5
            assert result["tokens"] == [str(i) for i in range(top, top-10,-1)]
print("Full synthetic runner passed for all five release ZIP layouts")
