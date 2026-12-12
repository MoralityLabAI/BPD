"""Pack the bounded SQUID SWL01 trace into canonical activation and Q banks."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import numpy as np

from forward import load_rows, save_bank, sha, write_json

VISITS = (12, 17, 24, 29, 36, 41)
QUERY_VISITS = (17, 29, 41)


def run(args):
    sprint, old = args.sprint.resolve(), args.old.resolve()
    work = sprint / "work/swl-local"
    out = sprint / "outputs/swl01/local"
    phase = args.phase
    train = phase == "train"
    stem = "train-calibration" if train else "evaluation"
    bank = work / f"inputs-{phase}.jsonl"
    tokens = work / f"sq-{phase}.tokens"
    identity_path = old / "work/squid-behavior/identity.json"
    binary = old / "work/squid-batch-build/bin/squid5090"
    raw = work / f"sq-{phase}.lens"
    log = work / f"sq-{phase}.log"
    reference_reader = old / "outputs/SQUID/tools/lens_trace.py"
    spec = importlib.util.spec_from_file_location("squid_lens_trace", reference_reader)
    trace = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trace)
    identity = json.loads(identity_path.read_bytes())
    binary_hash = sha(binary)
    assert binary_hash == identity["binary_sha256"]
    assert identity["model_sha256"] == "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
    rows = load_rows(bank)
    assert len(rows) == (64 if train else 24)
    assert all(0 < len(row["input_ids"]) < 1024 and row["read_position"] == len(row["input_ids"]) - 1 for row in rows)
    cli_tokens = [[int(i) for i in line.split(",")] for line in tokens.read_text().splitlines()]
    assert cli_tokens == [row["input_ids"] for row in rows]
    hidden, query, final_logits, metadata = [], [], [], []
    with raw.open("rb") as stream:
        assert stream.read(8) == trace.MAGIC
        for i, row in enumerate(rows, 1):
            receipt = trace.read_record(stream, row["input_ids"])
            assert receipt["sequence"] == i
            end = stream.tell()
            stream.seek(receipt["payload_offset"])
            h, q = {}, {}
            for visit in trace.VISITS:
                h[visit] = np.frombuffer(stream.read(trace.WIDTH * 4), "<f4")
                q[visit] = np.frombuffer(stream.read(trace.WIDTH * 2), "<f2")
            logits = np.frombuffer(stream.read(trace.VOCAB * 4), "<f4")
            assert stream.tell() == end
            hidden.append(np.stack([h[v] for v in VISITS]))
            query.append(np.stack([q[v] for v in QUERY_VISITS]))
            final_logits.append(logits)
            item = {key: row[key] for key in ("case_id", "root_id", "split", "presentation",
                                              "evidence_stage", "target_query", "prompt_sha256",
                                              "token_ids_sha256", "read_position")}
            metadata.append({**item, "tokens": len(row["input_ids"]), "greedy_token": receipt["token"],
                             "greedy_logprob": receipt["logprob"], "payload_sha256": receipt["payload_sha256"],
                             "packed_prompt_ids_sha256": receipt["prompt_ids_sha256"]})
        assert stream.read(1) == b""
    dest = out / f"capture-{stem}.npz"
    arrays = {"ids": np.asarray([r["case_id"] for r in rows]), "split": np.asarray([r["split"] for r in rows]),
              "visits": np.asarray(VISITS), "activations": np.stack(hidden), "native_final_logits": np.stack(final_logits),
              "query_input": np.stack(query), "query_visits": np.asarray(QUERY_VISITS)}
    assert arrays["activations"].shape == (len(rows), 6, 2304)
    assert arrays["query_input"].shape == (len(rows), 3, 2304)
    assert arrays["native_final_logits"].shape == (len(rows), 200058)
    assert all(np.isfinite(arrays[a]).all() for a in ("activations", "query_input", "native_final_logits"))
    save_bank(dest, **arrays)
    addresses = [{"visit": v, "physical_layer": 6+(v-6)%12, "pass": (v-6)//12, "hook": "layer_input"}
                 for v in VISITS]
    provenance = {
        "schema": "swl01/activation-capture/v1", "complete": True, "expected_cases": len(rows),
        "rows": metadata, "visits": addresses, "capture_sha256": sha(dest),
        "model_id": "thinkingmachines/Inkling-2-Mini", "checkpoint_sha256": identity["model_sha256"],
        "tokenizer_sha256": identity["tokenizer_sha256"], "source_sha256": binary_hash,
        "requested_revision": None, "observed_config_revision": None,
        "read_policy": "last_prompt_token_no_specials", "hook_path": "SQUID dense layer-input trace",
        "backend": "resident SQUID NVFP4, FP8 KV, host embedding, MTP off, one greedy token",
        "trace_sha256": sha(raw), "trace_reader_sha256": sha(reference_reader), "run_log_sha256": sha(log),
        "packer_source_sha256": sha(Path(__file__)), "verified_identity_sha256": sha(identity_path),
        "tokens_sha256": sha(tokens), "normalized_bank_sha256": sha(bank), "context_limit": 1024,
        "truncation": False, "max_prompt_tokens": max(len(row["input_ids"]) for row in rows),
        "query_coordinates": "actual native layer-17 Q-projection input, float16 captured, all three recurrent visits",
        "late_visits_absent": [42, 47],
    }
    if not train:
        for filename in ("frozen/frozen.json", "feature-selection.json"):
            provenance[filename + "_sha256"] = sha(out / filename)
    manifest = out / f"capture-{stem}-manifest.json"
    write_json(manifest, provenance)
    shutil.copyfile(tokens, out / f"capture-{stem}-tokens.txt")
    print(f"Verified and packed {len(rows)} cases; {dest.name} {provenance['capture_sha256']}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sprint", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("phase", choices=("train", "evaluation"))
    run(p.parse_args())
