"""Cold local runner audit for both source recipes, using simulated NDIF transport."""
import argparse
import contextlib
from io import BytesIO
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
import types
from unittest.mock import patch
import urllib.request
import zipfile

import numpy as np
import torch
from safetensors.torch import load

from build import DIRECT_CODA, DIRECT_LOGIT, MIXED, STAGES, VISITS, build, digest, inventory
import hybrid


def verify_probability():
    rng = torch.Generator().manual_seed(438)
    coda = (torch.randn(hybrid.VOCAB + 6, generator=rng) * 2).to(torch.bfloat16)
    bpd = torch.randn(hybrid.VOCAB + 6, generator=rng).to(torch.bfloat16)
    coda[-6:], bpd[-6:] = 200, 200
    actual = hybrid.probabilities(coda, bpd)
    expected = torch.add(torch.softmax(coda[:hybrid.VOCAB].float(), dim=0),
                         torch.softmax(bpd[:hybrid.VOCAB].float(), dim=0)).mul(0.5)
    assert actual.dtype == torch.float32 and actual.shape == (hybrid.VOCAB,)
    assert torch.equal(actual, expected) and torch.isclose(actual.sum(), torch.tensor(1.0))
    mix_logits = torch.softmax((coda[:hybrid.VOCAB].float()+bpd[:hybrid.VOCAB].float())*0.5, dim=0)
    assert not torch.equal(actual.topk(10).indices, mix_logits.topk(10).indices)
    broken = coda.clone()
    broken[23] = float("inf")
    try:
        hybrid.probabilities(broken, bpd)
    except ValueError:
        return
    raise AssertionError("nonfinite scores were accepted")


def verify_translations(sprint, stage, payload):
    captured = sprint / "work/bpd-dev/captures.npz"
    freeze = json.loads(captured.with_name("capture.json").read_bytes())
    assert digest(captured.read_bytes()) == freeze["capture_sha256"] and freeze["roots"] == 72
    state = load(payload)
    checks = 0
    with np.load(captured, allow_pickle=False) as capture:
        dims = {int(visit): j for j, visit in enumerate(capture["visits"])}
        for j, visit in enumerate(MIXED):
            for src in capture["states"][:, dims[visit]]:
                x = torch.from_numpy(src)
                rows = x.reshape(1, -1)
                f = rows @ state["bpd.bridge.W"] + state["bpd.bridge.b"][0]
                if stage == "L6":
                    f = torch.cat((f, (f - state[f"bpd.square_center.{j}"]).square()), dim=1)
                base = f"bpd.{stage}.{j}"
                expected = (rows + (f @ state[base+".W"] + state[base+".b"][0]))[0].bfloat16()
                assert torch.equal(hybrid.translate(x, state, stage, visit), expected)
                checks += 1
    assert checks == 216
    return checks


class Trace:
    iter = {i: [None] for i in range(3)}


class Block:
    attention_type = "full_attention"
    is_block_boundary = False
    input = torch.linspace(-1, 1, 4*2304).reshape(1, 4, 2304).bfloat16()

    def __call__(self, state, _bank, **_):
        return (state.float() + state[:, 0:1].float() * 0.15).bfloat16()


class Tokenizer:
    @classmethod
    def from_pretrained(cls, _):
        return cls()

    def __call__(self, text, add_special_tokens):
        assert text == "fixture" and not add_special_tokens
        return {"input_ids": [1, 2, 3, 4]}

    def decode(self, ids):
        return str(ids[0])


def execute(source, fixtures, out, payload):
    calls = dict(head=0, sessions=0, traces=0)
    reference_logits = torch.randn(hybrid.VOCAB+6, generator=torch.Generator().manual_seed(612))
    observed_mixtures = []
    original_probability = hybrid.probabilities

    def record_mixture(coda, bpd):
        observed = original_probability(coda, bpd)
        expected = (torch.softmax(coda[:hybrid.VOCAB].float(), dim=0)
                    + torch.softmax(bpd[:hybrid.VOCAB].float(), dim=0)) * 0.5
        assert torch.equal(observed, expected)
        observed_mixtures.append([str(i) for i in expected.topk(10).indices.tolist()])
        return observed

    class Model:
        def __init__(self, _):
            self.config = types.SimpleNamespace(text_config=types.SimpleNamespace(
                loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3, num_hidden_layers=24))
            core = types.SimpleNamespace(layers=[Block() for _ in range(24)],
                                         norm=lambda h: h, final_input=lambda _, state: (state,))
            self.model = types.SimpleNamespace(language_model=core)

        def lm_head(self, hidden):
            calls["head"] += 1
            assert hidden.shape == (2304,) and hidden.dtype == torch.bfloat16
            return reference_logits.roll(int(hidden.float().sum().item()) % hybrid.VOCAB)

        @contextlib.contextmanager
        def session(self, remote):
            assert remote
            calls["sessions"] += 1
            yield

        @contextlib.contextmanager
        def trace(self, data):
            assert data["input_ids"].shape == (1, 4)
            calls["traces"] += 1
            yield Trace()

    ndif = types.ModuleType("nnsight")
    ndif.TransformersModel = Model
    ndif.register = ndif.save = lambda _: None
    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Tokenizer
    masks = types.ModuleType("transformers.masking_utils")
    masks.create_causal_mask = masks.create_sliding_window_causal_mask = lambda **_: None
    injected = {"nnsight":ndif, "transformers":transformers, "transformers.masking_utils":masks}
    out.mkdir()
    variables = dict(DATASET_NAME="cold_fixture", DATASET_PATH=str(fixtures),
                     OUTPUT_DIR=str(out), MODEL_ID="test/model", HF_TOKEN="")
    sys.path.insert(0,str(source))
    try:
        with (patch.dict(os.environ, variables), patch.dict(sys.modules, injected),
              patch.object(hybrid, "probabilities", side_effect=record_mixture),
              patch.object(urllib.request, "urlopen", return_value=BytesIO(payload or b"")) as fetch):
            for name in ("lenses", "questions", "entry_config"):
                sys.modules.pop(name,None)
            runpy.run_path(str(source/"main.py"), run_name="__main__")
            assert fetch.call_count == (1 if payload is not None else 0)
            if payload is not None:
                assert fetch.call_args.args[0].full_url.endswith("/weights.safetensors")
    finally:
        sys.path.pop(0)
    rows = [json.loads(line) for line in (out/"readouts.jsonl").read_bytes().splitlines()]
    assert len(rows) == 2 and [row["id"] for row in rows] == ["fixture-0","fixture-1"]
    assert calls == dict(head=26 if payload is not None else 20, sessions=1, traces=2)
    assert all(tuple(read["layer"] for read in row["readouts"]) == VISITS for row in rows)
    assert all(len(read["tokens"]) == len(set(read["tokens"])) == 10 for row in rows for read in row["readouts"])
    if payload is not None:
        expected_readouts = [r["tokens"] for row in rows for r in row["readouts"] if r["layer"] in MIXED]
        assert observed_mixtures == expected_readouts and len(observed_mixtures) == 6
    else:
        assert not observed_mixtures
    return rows


def check(sprint, previous):
    torch.set_num_threads(4)
    verify_probability()
    audit = {}
    with tempfile.TemporaryDirectory(dir=sprint/"work/bpd-hybrid-entry") as temporary:
        temp = Path(temporary)
        (temp/"questions.jsonl").write_text("".join(json.dumps(dict(
            id=f"fixture-{i}", model_input="fixture", read_position=2, read_token="3"))+"\n"
            for i in range(2)), encoding="utf-8")
        original = execute(sprint/"outputs/coda-source", temp, temp/"base-readout", None)
        for stage in STAGES:
            base, payload, receipt = inventory(previous, sprint, stage)
            parity_checks = verify_translations(sprint, stage, payload)
            dst = temp/stage
            build(base, receipt, sprint, dst, "fixture/local", "0"*40, "weights.safetensors")
            with zipfile.ZipFile(dst/"entry.zip") as archive:
                for name in ("lenses.py","questions.py"):
                    assert archive.read(name) == base[name]
            candidate = execute(dst/"submission", temp, temp/f"out-{stage}", payload)
            verified = 0
            for before, after in zip(original,candidate,strict=True):
                for x, y in zip(before["readouts"],after["readouts"],strict=True):
                    if x["layer"] in (*DIRECT_CODA,*DIRECT_LOGIT):
                        assert x == y
                        verified += 1
            assert verified == 14
            code = (dst/"submission/main.py").read_bytes()
            audit[stage] = dict(receipt, actual_capture_translation_parity=parity_checks,
                                synthetic_direct_readouts_exact=verified, full_synthetic_runner=True,
                                mixed_fixture_readouts_exact=6, probability_math_exact=True,
                                isolated_test_zip_bytes=(dst/"entry.zip").stat().st_size,
                                generated_main_source_sha256=digest(code), remote_verified=False)
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    sprint = next(parent for parent in Path(__file__).resolve().parents
                  if (parent/"outputs/coda-source/main.py").is_file())
    audit = check(sprint,args.previous.resolve())
    args.out.write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print({stage:{k:r[k] for k in ("weight_bytes","actual_capture_translation_parity",
                                  "synthetic_direct_readouts_exact","generated_main_source_sha256")}
           for stage,r in audit.items()})
