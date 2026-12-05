"""Apply staged frozen readouts to each public NDIF-captured residual independently."""
import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from safetensors.torch import load_file

from build import ARMS, CHECKPOINT_SHA256, sha
from frozen import EARLY, VOCAB, finite_top10, transform


def native_tensor(shard, name):
    with shard.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        tensor = json.loads(stream.read(length))[name]
    assert tensor["dtype"] == "BF16"
    data = np.memmap(shard, dtype="<u2", mode="c", offset=8 + length + tensor["data_offsets"][0],
                     shape=tuple(tensor["shape"]))
    return torch.from_numpy(data).view(torch.bfloat16)


@torch.inference_mode()
def evaluate(sprint, shard, staged):
    start = time.perf_counter()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.is_available()
    work = sprint / "work"
    out = sprint / "outputs/bpd-dev"
    capture = work / "bpd-dev/captures.npz"
    capture_receipt = capture.with_name("capture.json")
    batched_path = out / "token-ids.npz"
    batch_receipt_path = out / "token-ids-receipt.json"
    batch_receipt = json.loads(batch_receipt_path.read_bytes())
    meta = json.loads(capture_receipt.read_bytes())
    assert sha(capture) == meta["capture_sha256"] == batch_receipt["capture_sha256"]
    assert sha(capture_receipt) == batch_receipt["capture_receipt_sha256"]
    assert sha(batched_path) == batch_receipt["npz_sha256"]
    assert meta["roots"] == 72 and meta["activation"] == "pre-layer .input[0, position]"
    preflight_path = work / "bpd-readout/preflight.json"
    preflight = json.loads(preflight_path.read_bytes())
    stat = shard.stat()
    assert sha(preflight_path) == batch_receipt["preflight_sha256"]
    assert preflight["native_sha256"] == CHECKPOINT_SHA256
    assert (stat.st_size, stat.st_mtime_ns) == (preflight["native_bytes"], preflight["native_mtime_ns"])
    head = native_tensor(shard, "model.llm.unembed.weight").cuda()
    norm = native_tensor(shard, "model.llm.norm.weight").float().cuda()
    assert head.shape == (201024, 2304) and head.dtype == torch.bfloat16
    assert norm.shape == (2304,) and norm.dtype == torch.float32

    with np.load(capture, allow_pickle=False) as captured, np.load(batched_path, allow_pickle=False) as batch:
        ids, visits = captured["ids"], captured["visits"]
        assert np.array_equal(ids, batch["ids"]) and np.array_equal(visits, batch["visits"])
        assert ids.shape == (72,) and len(set(ids.tolist())) == 72 and tuple(visits) == EARLY
        x = torch.from_numpy(captured["states"]).cuda()
        assert x.shape == (72, 6, 2304) and x.dtype == torch.float32 and torch.isfinite(x).all()
        weights = {}
        matrices = {}
        differences = {}
        for arm in ARMS:
            candidate = staged / arm.replace("/", "-")
            config = json.loads((candidate / "release-receipt.json").read_bytes())
            assert arm == config["arm"] and config["checkpoint_sha256"] == CHECKPOINT_SHA256
            assert sha(candidate / "submission/frozen.py") == sha(Path(__file__).with_name("frozen.py"))
            file = candidate / "weights/weights.safetensors"
            assert sha(file) == config["weights_sha256"]
            state = load_file(file, device="cuda")
            assert all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in state.values())
            weights[arm] = dict(audit_weight_sha256=sha(file), source_checksums=config["source_checksums"],
                                source_freeze_sha256=config["source_freeze_sha256"])
            result = np.empty((72, 6, 10), dtype=np.int32)
            finite = 0
            for i in range(72):
                for j, visit in enumerate(visits):
                    residual = transform(x[i, j], state, arm, int(visit))
                    assert residual.shape == (2304,) and residual.dtype == torch.bfloat16
                    z = residual.float()
                    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
                    z = (norm * z).bfloat16()
                    # The standalone entry applies the full native BF16 head before slicing.
                    scores = torch.nn.functional.linear(z, head).float()[:VOCAB]
                    top = finite_top10(scores)
                    result[i, j] = top.cpu().numpy()
                    finite += 1
            original = batch[arm]
            assert finite == 432 and result.shape == original.shape == (72, 6, 10)
            assert ((result >= 0) & (result < VOCAB)).all()
            current_sets = np.sort(result, axis=-1)
            prior_sets = np.sort(original, axis=-1)
            assert (np.diff(current_sets, axis=-1) > 0).all()
            same_order = (result == original).all(axis=-1)
            same_sets = (current_sets == prior_sets).all(axis=-1)
            differences[arm] = dict(
                finite_vectors=finite, distinct_top10_ids_in_every_vector=True,
                top1_changes=int((result[:, :, 0] != original[:, :, 0]).sum()),
                ordered_top10_changes=int((~same_order).sum()),
                top10_membership_changes=int((~same_sets).sum()),
                reordered_same_membership_vectors=int((~same_order & same_sets).sum()),
                roots_with_any_top10_change=int((~same_order).any(axis=1).sum()),
                changed_rank_positions=int((result != original).sum()),
            )
            matrices[arm] = result
            print(arm, differences[arm], flush=True)
    torch.cuda.synchronize()
    target = out / "standalone-ids.npz"
    with target.open("xb") as stream:
        np.savez_compressed(stream, ids=ids, visits=visits, **matrices)
    with np.load(target, allow_pickle=False) as check:
        assert set(check.files) == {"ids", "visits", *ARMS}
        assert np.array_equal(check["ids"], ids) and np.array_equal(check["visits"], visits)
        assert all(np.array_equal(check[arm], matrices[arm]) for arm in ARMS)
    receipt = dict(scope="72 public development prompts; six NDIF-captured pre-layer residuals each",
        device=torch.cuda.get_device_name(), torch=str(torch.__version__), elapsed_seconds=time.perf_counter()-start,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), capture_sha256=sha(capture),
        capture_receipt_sha256=sha(capture_receipt), batched_ids_sha256=sha(batched_path),
        batched_receipt_sha256=sha(batch_receipt_path), model_preflight_sha256=sha(preflight_path),
        model_sha256=CHECKPOINT_SHA256, output_sha256=sha(target), shape=[72, 6, 10],
        frozen_transform_source_sha256=sha(Path(__file__).with_name("frozen.py")),
        scoring_source_sha256=sha(Path(__file__)), visits=EARLY, checked_scores=5*72*6,
        arithmetic="One residual per call. FP32 translation, BF16 norm input, FP32 norm, BF16 normalized output, full BF16 native head then first 200058 logits. Float32 topk(10).",
        weights=weights, differences_against_batched=differences)
    (out / "standalone-ids-receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(receipt=target.name, elapsed=receipt["elapsed_seconds"], sha=receipt["output_sha256"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("staged", type=Path)
    args = p.parse_args()
    evaluate(Path(__file__).resolve().parents[2], args.shard.resolve(), args.staged.resolve())
