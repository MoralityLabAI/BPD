"""Audit staged code and weights against the frozen RAM replay without a remote request."""
import argparse
import ast
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import re
from unittest.mock import patch
import urllib.request
import zipfile

import numpy as np
import torch
from safetensors.torch import load_file

from build import ARMS, BPD_ROOT, CODE, MAX_ZIP, sha
import frozen


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def function(path, name, namespace=None):
    source = ast.parse(path.read_bytes())
    node = next(node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == name)
    standalone = ast.Module(body=[node], type_ignores=[])
    result = dict(namespace or {})
    exec(compile(standalone, str(path), "exec"), result)
    return result[name]


def hidden_inputs(sprint, previous):
    trace_lib = module("lens_trace", previous / "outputs/SQUID/tools/lens_trace.py")
    corpus = (sprint / "work/squid-nvfp4/tokens").read_text().splitlines()
    banks = {visit: [] for visit in frozen.EARLY}
    capture = sprint / "outputs/native/activations.lens"
    with capture.open("rb") as stream:
        assert stream.read(8) == trace_lib.MAGIC
        for row in corpus:
            ids = list(map(int, row.split(",")))
            record = trace_lib.read_record(stream, ids)
            end = stream.tell()
            stream.seek(record["payload_offset"])
            for visit in trace_lib.VISITS:
                vector = np.frombuffer(stream.read(2304*4), "<f4").copy()
                stream.seek(2304*2, 1)
                if visit in banks:
                    banks[visit].append(torch.from_numpy(vector))
            stream.seek(end)
        assert stream.read() == b""
    return {visit: torch.stack(rows) for visit, rows in banks.items()}


def verify(previous, stages, sprint):
    torch.set_num_threads(4)
    bank = hidden_inputs(sprint, previous)
    old = previous / BPD_ROOT
    fit = type("Fit", (), {"predict": staticmethod(function(old / "lens_ladder/fit.py", "predict"))})
    translated = function(sprint / "work/ram-contenders/replay.py", "translated", {"torch": torch})
    expected_ladder = {layer: load_file(old / f"lens_ladder/evidence/fit/layer{layer}.safetensors")
                       for layer in (11, 17)}
    audit = {}
    for arm in ARMS:
        path = stages / arm.replace("/", "-")
        rec = json.loads((path / "release-receipt.json").read_bytes())
        runtime = module("entry_frozen", path / "submission/frozen.py")
        file = path / "weights/weights.safetensors"
        compressed = path / "entry.zip"
        assert rec["weights_sha256"] == sha(file) and rec["zip_sha256"] == sha(compressed)
        assert compressed.stat().st_size < MAX_ZIP and set(rec["code_files_sha256"]) == set(CODE)
        assert tuple(rec["early_visits"]) == frozen.EARLY and tuple(rec["late_visits"]) == frozen.LATE
        with zipfile.ZipFile(compressed) as handle:
            assert set(handle.namelist()) == set(CODE) and handle.testzip() is None
            for name in CODE:
                assert rec["code_files_sha256"][name] == hashlib.sha256(handle.read(name)).hexdigest()
            for name in ("lenses.py", "questions.py"):
                assert handle.read(name) == (sprint / "outputs/submission" / name).read_bytes()
        main = (path / "submission/main.py").read_text()
        assert main.count("h = lenses.layers(model)[layer].input[0, position]") == 1
        assert re.search(r"else:\s+scores = lenses.logit_lens\(model, h\)\s+per_visit.append"
                         r"\(scores.float\(\).topk\(TOP\).indices.cpu\(\)\)", main)
        raw = file.read_bytes()
        with patch.object(urllib.request, "urlopen", return_value=BytesIO(raw)) as fetch:
            state = runtime.fetch_frozen("test/weights", "weights.safetensors", "0"*40, sha(file))
            request = fetch.call_args.args[0]
            assert request.full_url == f"https://huggingface.co/test/weights/resolve/{'0'*40}/weights.safetensors"
        with patch.object(urllib.request, "urlopen", return_value=BytesIO(raw+b"invalid")):
            try:
                runtime.fetch_frozen("test/weights", "weights.safetensors", "0"*40, sha(file))
            except ValueError:
                pass
            else:
                raise AssertionError("weight checksum mismatch accepted")
        if arm.startswith("acquisition/"):
            original = load_file(old / f"acquisition/evidence/fit/{arm.split('/')[1]}.safetensors")
            def expected(x, visit):
                xm, ym, basis, dual = (original[f"{visit}.{k}"] for k in ("xm", "ym", "basis", "dual"))
                return (x + ((x - xm) @ basis.T) @ dual + ym).bfloat16()
        else:
            def expected(x, visit):
                layer = 11 if visit in (11, 23, 35) else 17
                return dict(translated(expected_ladder[layer], x, (visit-layer)//12, fit))[arm].bfloat16()
        one_by_one = batched_differences = 0
        for visit, values in bank.items():
            actual = torch.stack([runtime.transform(value, state, arm, visit) for value in values])
            single_targets = torch.cat([expected(value[None], visit) for value in values])
            batch_targets = expected(values, visit)
            assert torch.equal(actual, single_targets), (arm, visit)
            one_by_one += len(values)
            batched_differences += int((actual.view(torch.int16) != batch_targets.view(torch.int16)).sum())
        tied = torch.zeros(frozen.VOCAB)
        tied[130:150] = 1
        assert torch.equal(runtime.finite_top10(tied), tied.float().topk(10).indices)
        tied[0] = float("nan")
        try:
            runtime.finite_top10(tied)
        except ValueError:
            pass
        else:
            raise AssertionError("nonfinite early score accepted")
        audit[arm] = dict(per_prompt_input_transforms_bitwise_equal=one_by_one,
                          mismatched_bf16_elements_vs_batched_cpu_reference=batched_differences,
                          total_bf16_elements=one_by_one*2304, stock_late_source_exact=True,
                          weight_digest_transport_simulated_locally=True)
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("stages", type=Path)
    args = p.parse_args()
    current = Path(__file__).resolve().parents[2]
    audit = verify(args.previous.resolve(), args.stages.resolve(), current)
    out = args.stages / "audit.json"
    out.write_text(json.dumps(audit, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(audit))
