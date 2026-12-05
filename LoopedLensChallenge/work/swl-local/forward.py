"""Capture pre-layer and final native Inkling states with one bounded CUDA model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", HF_DEACTIVATE_ASYNC_LOAD="1")
import numpy as np

VISITS = (12, 17, 24, 29, 36, 41, 42, 47)
PHYSICAL = (12, 17, 18, 23)
VOCAB = 200058
EXPECTED_SNAPSHOT_SHA = "efa85457c3e14148cfa6c6442017b36d6cd588745857dcf3c89a59a4cb9523b5"


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load_rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def save_bank(path, **arrays):
    temp = path.with_suffix(".partial")
    with temp.open("wb") as out:
        np.savez_compressed(out, **arrays)
    temp.replace(path)


def wait_file(path, deadline):
    while not path.is_file():
        if time.monotonic() >= deadline:
            return False
        time.sleep(1)
    return True


def forward(torch, model, tokens, edits=None):
    arms = tuple(edits) if edits else ("clean",)
    batch = torch.tensor(tokens, device="cuda").repeat(len(arms), 1)
    counters = dict.fromkeys(PHYSICAL, 0)
    hidden, realized, handles = {}, {}, []
    source_visit = next((record["visit"] for record in edits.values() if record), None) if edits else None

    def capture_layer(layer):
        def hook(_module, args, kwargs):
            call = counters[layer]
            counters[layer] += 1
            visit = layer + 12 * call if layer < 18 else layer + 24
            assert visit in VISITS
            x = args[0] if args else kwargs["hidden_states"]
            if edits and visit == source_visit:
                changed = x.clone()
                for lane, (arm, edit) in enumerate(edits.items()):
                    if edit is None:
                        continue
                    delta = edit["delta"]
                    clean = x[lane, -1].float()
                    changed[lane, -1] = clean + delta
                    actual = changed[lane, -1].float() - clean
                    realized[arm] = {"requested_l2": float(delta.norm()), "delivered_l2": float(actual.norm()),
                                     "precision_error_l2": float((delta - actual).norm())}
                x = changed
                if args:
                    args = (x, *args[1:])
                else:
                    kwargs = {**kwargs, "hidden_states": x}
            hidden[visit] = x[:, -1].float().cpu().numpy()
            return args, kwargs
        return hook

    try:
        for layer in PHYSICAL:
            handles.append(model.model.layers[layer].register_forward_pre_hook(capture_layer(layer), with_kwargs=True))
        final = model.model(batch, attention_mask=torch.ones_like(batch), use_cache=False).last_hidden_state
        logits = model.logit_softcap(model.lm_head(final[:, -1]).float())[:, :VOCAB]
    finally:
        for handle in handles:
            handle.remove()
    assert counters == {12: 3, 17: 3, 18: 1, 23: 1} and tuple(sorted(hidden)) == VISITS
    assert torch.isfinite(logits).all()
    states = np.stack([hidden[visit] for visit in VISITS], axis=1)
    assert np.isfinite(states).all()
    return states, logits, realized


def capture(torch, model, bank, out, stem, identity, sample_path=None):
    rows = load_rows(bank)
    assert rows and len({row["id"] for row in rows}) == len(rows)
    hs, logits, metadata = [], [], []
    started = time.monotonic()
    for row in rows:
        token_ids = row["input_ids"]
        assert token_ids and all(isinstance(token, int) and 0 <= token < VOCAB for token in token_ids)
        hidden, result, _ = forward(torch, model, token_ids)
        hs.append(hidden[0])
        logits.append(result[0].cpu().numpy())
        metadata.append({key: row[key] for key in ("case_id", "root_id", "split", "presentation", "evidence_stage",
                                                     "target_query", "prompt_sha256", "token_ids_sha256", "read_position")})
        metadata[-1].update(tokens=len(token_ids), greedy_token=int(result[0].argmax()))
        if sample_path is not None and len({r["root_id"] for r in metadata}) <= 2:
            first_by_root = list({r["root_id"]: i for i, r in reversed(list(enumerate(metadata)))}.values())
            save_bank(sample_path, ids=np.asarray([rows[i]["id"] for i in first_by_root]),
                      visits=np.asarray(VISITS), activations=np.stack([hs[i] for i in first_by_root]),
                      native_final_logits=np.stack([logits[i] for i in first_by_root]))
        print(f"capture {row['split']} {row['id']} n={len(token_ids)} elapsed={time.monotonic()-started:.1f}s", flush=True)
    arrays = {
        "ids": np.asarray([row["id"] for row in rows], dtype=str),
        "split": np.asarray([row["split"] for row in rows], dtype=str), "visits": np.asarray(VISITS),
        "activations": np.stack(hs), "native_final_logits": np.stack(logits),
    }
    assert arrays["activations"].shape == (len(rows), 8, 2304) and arrays["native_final_logits"].shape == (len(rows), VOCAB)
    dest = out / f"capture-{stem}.npz"
    save_bank(dest, **arrays)
    addresses = [{"visit": visit, "physical_layer": 6+(visit-6)%12 if visit < 42 else visit-24,
                  "pass": (visit-6)//12 if visit < 42 else 0, "hook": "layer_input"} for visit in VISITS]
    manifest = {"schema": "swl01/activation-capture/v1", "complete": True, "expected_cases": len(rows),
                "rows": metadata, "visits": addresses, "capture_sha256": sha(dest),
                "read_policy": "last_prompt_token_no_specials", "hook_path": "model.model.layers layer input",
                **identity}
    write_json(out / f"capture-{stem}-manifest.json", manifest)
    print(f"Saved frozen captures in {time.monotonic()-started:.2f} s", flush=True)
    return dest


def intervention(torch, model, bank, plan, out):
    rows = {row["id"]: row for row in load_rows(bank)}
    with np.load(plan, allow_pickle=False) as source:
        ids, directions, strengths = (source[name] for name in ("ids", "directions", "strengths"))
        visits = source["visits"]
        arm_names = source["arms"].astype(str).tolist()
    assert directions.shape == (len(ids), len(arm_names), 2304)
    assert strengths.shape == directions.shape[:2] and visits.shape == ids.shape
    assert set(arm_names).isdisjoint({"clean", "identity"})
    assert all(rows[root]["split"] in ("test", "evaluation", "dev") for root in ids)
    results, raw_logits, deltas = [], [], []
    for i, root in enumerate(ids.tolist()):
        visit = int(visits[i])
        assert visit in VISITS[:-2]
        edits = {"clean": None, "identity": {"visit": visit, "delta": torch.zeros(2304, device="cuda")}}
        for a, arm in enumerate(arm_names):
            direction = torch.from_numpy(directions[i, a]).float().to("cuda")
            delta = direction / direction.norm() * float(strengths[i, a])
            assert torch.isfinite(delta).all()
            edits[arm] = {"visit": visit, "delta": delta}
        hs, logits, realized = forward(torch, model, rows[root]["input_ids"], edits)
        probabilities = logits.float().log_softmax(-1)
        clean_token = int(probabilities[0].argmax())
        raw_logits.append(logits.cpu().numpy())
        deltas.append(np.linalg.norm(hs - hs[0], axis=-1))
        for j, arm in enumerate(edits):
            rec = {"id": root, "source_visit": visit, "arm": arm,
                   "clean_token": clean_token, "greedy_token": int(probabilities[j].argmax()),
                   "clean_token_logprob": float(probabilities[j, clean_token]),
                   "clean_token_logprob_delta": float(probabilities[j, clean_token] - probabilities[0, clean_token]),
                   "delivered": realized.get(arm), "native_state_l2_delta": deltas[-1][j].tolist()}
            results.append(rec)
        print(f"intervention {root} at {visit}", flush=True)
    npz = out / "intervention.npz"
    save_bank(npz, ids=ids, visits=np.asarray(VISITS), source_visits=visits,
              arms=np.asarray(["clean", "identity", *arm_names]), native_logits=np.stack(raw_logits),
              native_state_l2_delta=np.stack(deltas))
    raw = out / "intervention.jsonl"
    raw.write_bytes(b"".join((json.dumps(row, allow_nan=False)+"\n").encode() for row in results))
    return {"source_plan_sha256": sha(plan), "bank_sha256": sha(bank), "raw_sha256": sha(raw),
            "npz_sha256": sha(npz), "captured_root_count": len(ids), "rows": len(results)}


def main(args):
    sprint, old = args.sprint.resolve(), args.old.resolve()
    work = sprint / "work/swl-local"
    out = sprint / "outputs/swl01/local"
    out.mkdir(parents=True, exist_ok=True)
    bank = work / "inputs-train.jsonl"
    eval_bank = work / "inputs-evaluation.jsonl"
    plan = work / "causal-plan.npz"
    sys.path[:0] = [str(old / "work/gpu-research-packages"), str(old / "outputs/LoopedTransformers")]
    import psutil
    from safetensors import safe_open
    import torch
    from research_gym.inkling_routing_01 import checkpoint as ck

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.is_available()
    started = time.monotonic()
    shard = Path("D:/models/inkling-2-mini") / ck.WEIGHTS
    snapshot = old / "work/bpd-site17/snapshot"
    verified = sprint / "work/bpd-readout/preflight.json"
    facts = json.loads(verified.read_bytes())
    stat = shard.stat()
    assert facts["native_sha256"] == ck.FILE_HASHES[ck.WEIGHTS]
    assert (stat.st_size, stat.st_mtime_ns) == (facts["native_bytes"], facts["native_mtime_ns"])
    config = (snapshot / "config.json").read_bytes()
    assert hashlib.sha1(f"blob {len(config)}\0".encode() + config).hexdigest() == ck.GIT_BLOBS["config.json"]
    snapshot_sha = sha(snapshot / "model.safetensors")
    assert snapshot_sha == EXPECTED_SNAPSHOT_SHA
    host_start = psutil.virtual_memory().available
    free, total = torch.cuda.mem_get_info()
    receipt = {"shard_sha256": facts["native_sha256"], "verified_shard_receipt_sha256": sha(verified),
               "snapshot_sha256": snapshot_sha, "config_git_blob": ck.GIT_BLOBS["config.json"],
               "checkpoint_loader_sha256": sha(Path(ck.__file__)), "forward_source_sha256": sha(Path(__file__)),
               "host_available_bytes_before_load": host_start, "cuda_free_bytes_before_load": free,
               "cuda_total_bytes": total, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    write_json(out / "preflight.json", receipt)
    with safe_open(shard, framework="pt", device="cpu") as packed_weights, torch.inference_mode():
        model, num_packed = ck.load_model(snapshot, packed_weights, "cuda")
        assert num_packed == 176
        token = int(model.config.bos_token_id or model.config.eos_token_id)
        smoke, _, _ = forward(torch, model, [token])
        assert smoke.shape == (1, 8, 2304)
        receipt.update(packed_tensor_count=num_packed, smoke_seconds=time.monotonic()-started,
                       cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       host_available_bytes_after_smoke=psutil.virtual_memory().available)
        write_json(out / "preflight.json", receipt)
        print("Native GPU preflight passed; waiting for normalized bank", flush=True)
        if not wait_file(bank, time.monotonic() + args.wait_seconds):
            return
        identity = {"model_id": ck.MODEL_ID, "checkpoint_sha256": receipt["shard_sha256"],
                    "tokenizer_sha256": ck.FILE_HASHES["tokenizer.json"], "source_sha256": sha(Path(__file__)),
                    "requested_revision": ck.MODEL_REVISION, "observed_config_revision": ck.MODEL_REVISION}
        dest = capture(torch, model, bank, out, "train-calibration", identity, work / "parity-sample.npz")
        receipt.update(train_calibration_capture_sha256=sha(dest), train_calibration_bank_sha256=sha(bank),
                       cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                       capture_seconds_through_start=time.monotonic()-started)
        write_json(out / "runtime.json", receipt)
        if not wait_file(eval_bank, time.monotonic() + args.wait_seconds):
            return
        assert (out / "frozen/frozen.json").is_file() and (out / "feature-selection.json").is_file()
        dest = capture(torch, model, eval_bank, out, "evaluation", identity)
        receipt.update(evaluation_capture_sha256=sha(dest), evaluation_bank_sha256=sha(eval_bank),
                       fit_freeze_before_evaluation_sha256=sha(out / "frozen/frozen.json"),
                       selection_before_evaluation_sha256=sha(out / "feature-selection.json"))
        write_json(out / "runtime.json", receipt)
        if wait_file(plan, time.monotonic() + args.wait_seconds):
            receipt["intervention"] = intervention(torch, model, eval_bank, plan, out)
            receipt["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            write_json(out / "runtime.json", receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sprint", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("--wait-seconds", type=int, default=420)
    main(parser.parse_args())
