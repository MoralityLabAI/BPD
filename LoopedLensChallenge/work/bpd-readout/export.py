"""Apply frozen Inkling readouts to development-only NDIF residuals without labels."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import load_file

VISITS = (11, 17, 23, 29, 35, 41)
VOCAB = 200058
TOP = 10
PRIOR = "ladder/prior"
MODEL_SHA = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, obj):
    data = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.replace(path)


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_bytes())


def setup(sprint, old):
    bpd = old / "outputs/BPD/mechinterp/bpd/experiments/inkling_loop_lens"
    ladder = bpd / "lens_ladder/evidence/fit"
    acquisition = bpd / "acquisition/evidence/fit"
    fit_file = bpd / "lens_ladder/fit.py"
    formula_file = sprint / "work/ram-contenders/replay.py"
    return ladder, acquisition, fit_file, formula_file


def prepare(sprint, old, shard):
    ladder, acquisition, fit_file, formula_file = setup(sprint, old)
    started = time.perf_counter()
    print("Verifying the frozen Inkling shard and readouts", flush=True)
    native_sha = sha(shard)
    assert native_sha == MODEL_SHA
    sources = {}
    for family, folder in (("ladder", ladder), ("acquisition", acquisition)):
        manifest = folder / "freeze.json"
        frozen = read(manifest)
        assert frozen["native_sha256"] == native_sha
        for filename, expected in frozen["files"].items():
            path = folder / filename
            assert sha(path) == expected
            sources[f"{family}/{path.stem}"] = {"file": path.relative_to(old).as_posix(),
                                                 "sha256": expected, "freeze_sha256": sha(manifest)}
    assert len(sources) == 11
    stat = shard.stat()
    receipt = {"native_sha256": native_sha, "native_bytes": stat.st_size, "native_mtime_ns": stat.st_mtime_ns,
               "sources": sources, "fit_formula_sha256": sha(fit_file), "translation_source_sha256": sha(formula_file),
               "seconds": time.perf_counter() - started}
    dump(sprint / "work/bpd-readout/preflight.json", receipt)
    print("Frozen inputs verified", flush=True)


def load_captures(path):
    before = sha(path)
    with np.load(path, allow_pickle=False) as file:
        assert set(file.files) >= {"states", "ids", "visits"}
        states = file["states"]
        ids = file["ids"]
        visits = file["visits"]
    assert states.shape == (72, 6, 2304) and states.dtype == np.float32
    assert ids.shape == (72,) and ids.dtype.kind in ("U", "S")
    ids = ids.astype(str)
    assert all(ids) and len(set(ids)) == len(ids)
    assert tuple(visits) == VISITS and np.issubdtype(visits.dtype, np.integer)
    assert np.isfinite(states).all()
    assert (np.linalg.norm(states, axis=-1) > 0).all()
    assert sha(path) == before
    return ids, visits, states, before


def load_verified(path, expected, device):
    assert sha(path) == expected
    state = load_file(path, device=device.type)
    assert all(p.dtype == torch.float32 and torch.isfinite(p).all() for p in state.values())
    return state


def collect_ties(logits, top, visits, ids, start, slot, arm, rows):
    cutoff = top.values[:, [-1]]
    counts = (logits == cutoff).sum(dim=1)
    selected = (top.values == cutoff).sum(dim=1)
    ambiguous = (counts > selected).nonzero().flatten().tolist()
    tied_inside = int((top.values[:, :-1] == top.values[:, 1:]).any(dim=1).sum())
    choices = {}
    for j in ambiguous:
        options = (logits[j] == cutoff[j]).nonzero().flatten().tolist()
        chosen = top.indices[j, top.values[j] == cutoff[j]].tolist()
        assert len(options) > len(chosen) and set(chosen) <= set(options)
        choices[j] = options[:len(chosen)]
        rows.append(dict(arm=arm, id=ids[start + j], visit=int(visits[slot]),
                         cutoff_score=float(cutoff[j].item()), selected_at_cutoff=chosen,
                         all_token_ids_at_cutoff=options))
    stable = []
    for j, (token_ids, scores) in enumerate(zip(top.indices.tolist(), top.values.tolist(), strict=True)):
        if j in choices:
            strict = [(token, score) for token, score in zip(token_ids, scores, strict=True) if score > scores[-1]]
            pairs = strict + [(token, scores[-1]) for token in choices[j]]
        else:
            pairs = list(zip(token_ids, scores, strict=True))
        stable.append([token for token, _ in sorted(pairs, key=lambda pair: (-pair[1], pair[0]))])
    return len(ambiguous), tied_inside, np.asarray(stable, dtype=np.int32)


def write_bank(path, ids, visits, matrices):
    temp = path.with_suffix(".tmp")
    existing = path.exists()
    if not existing:
        with temp.open("wb") as out:
            np.savez_compressed(out, ids=ids, visits=visits, **matrices)
    with np.load(path if existing else temp, allow_pickle=False) as checked:
        assert set(checked.files) == {"ids", "visits", *matrices}
        for arm, array in matrices.items():
            assert np.array_equal(checked[arm], array)
        assert np.array_equal(checked["ids"], ids) and np.array_equal(checked["visits"], visits)
    if existing:
        temp.unlink(missing_ok=True)
    else:
        temp.replace(path)


@torch.inference_mode()
def score(sprint, old, shard, capture, device, batch_size):
    started = time.perf_counter()
    ladder, acquisition, fit_file, formula_file = setup(sprint, old)
    preflight_path = sprint / "work/bpd-readout/preflight.json"
    preflight = read(preflight_path)
    stat = shard.stat()
    assert preflight["native_sha256"] == MODEL_SHA
    assert (stat.st_size, stat.st_mtime_ns) == (preflight["native_bytes"], preflight["native_mtime_ns"])
    assert sha(fit_file) == preflight["fit_formula_sha256"]
    assert sha(formula_file) == preflight["translation_source_sha256"]
    fit = import_path("bpd_ladder_fit", fit_file)
    reference = import_path("ram_tournament_reference", formula_file)
    ids, visits, states, capture_sha = load_captures(capture)
    capture_receipt = capture.with_name("capture.json")
    capture_meta = read(capture_receipt)
    assert capture_meta["capture_sha256"] == capture_sha and capture_meta["roots"] == len(ids)
    assert set(visits).issubset(capture_meta["visits"])
    assert capture_meta["activation"] == "pre-layer .input[0, position]"
    source = preflight["sources"]
    acq = {arm: load_verified(old / r["file"], r["sha256"], device) for arm, r in source.items()
           if arm.startswith("acquisition/")}
    norm = fit.native_tensor(shard, "model.llm.norm.weight").to(device=device, dtype=torch.float32)
    head_weight = fit.native_tensor(shard, "model.llm.unembed.weight")
    assert head_weight.dtype == torch.bfloat16
    assert head_weight.shape == (201024, 2304)
    head = head_weight[:VOCAB].contiguous().to(device=device)
    x = torch.from_numpy(states).to(device=device)
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
    matrices, stable_matrices, tie_rows = {}, {}, []
    finiteness = Counter()
    ambiguous_counts, inside_counts = Counter(), Counter()
    ordering = {int(v): i for i, v in enumerate(visits)}
    previous_arms = None
    for layer in (11, 17):
        name = f"ladder/layer{layer}"
        ladder_receipt = source[name]
        state = load_verified(old / ladder_receipt["file"], ladder_receipt["sha256"], device)
        for pass_idx in range(3):
            computing = time.perf_counter()
            visit = layer + 12 * pass_idx
            idx = ordering[visit]
            residual = x[:, idx, :]
            # The historical formula's helper creates CPU indices. Supply matching
            # indices on the tensor device while using the same algebra and source.
            def predict(tensors, key, values, group):
                return fit.predict(tensors, key, values, group.to(values.device))

            translator = SimpleNamespace(predict=predict)
            transforms = dict(reference.translated(state, residual, pass_idx, translator))
            for arm, tensors in acq.items():
                xm, ym, basis, dual = (tensors[f"{visit}.{key}"] for key in ("xm", "ym", "basis", "dual"))
                transforms[arm] = residual + ((residual - xm) @ basis.T) @ dual + ym
            assert len(transforms) == 23
            if previous_arms is not None:
                assert set(transforms) == previous_arms
            previous_arms = set(transforms)
            for arm, transformed in transforms.items():
                assert transformed.dtype == torch.float32 and torch.isfinite(transformed).all()
                array = matrices.setdefault(arm, np.full((len(ids), len(visits), TOP), -1, dtype=np.int32))
                stable_array = stable_matrices.setdefault(arm, np.full_like(array, -1))
                for start in range(0, len(ids), batch_size):
                    raw = transformed[start:start + batch_size].bfloat16()
                    z = raw.float()
                    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
                    z = (norm * z).to(raw.dtype)
                    logits = torch.nn.functional.linear(z, head).float()
                    assert logits.shape[1] == VOCAB and torch.isfinite(logits).all()
                    top = logits.topk(TOP, dim=-1)
                    array[start:start + len(z), idx] = top.indices.cpu().numpy()
                    finiteness[arm] += len(z)
                    boundary, inside, stable = collect_ties(logits, top, visits, ids, start, idx, arm, tie_rows)
                    stable_array[start:start + len(z), idx] = stable
                    ambiguous_counts[arm] += boundary
                    inside_counts[arm] += inside
            print(f"Scored {len(transforms)} readouts on visit {visit} in {time.perf_counter()-computing:.2f} s", flush=True)

    assert all((arr >= 0).all() and (arr < VOCAB).all() for arr in matrices.values())
    assert all((np.diff(np.sort(arr, axis=-1), axis=-1) > 0).all() for arr in matrices.values())
    assert all((arr >= 0).all() and (arr < VOCAB).all() for arr in stable_matrices.values())
    assert all((np.diff(np.sort(arr, axis=-1), axis=-1) > 0).all() for arr in stable_matrices.values())
    assert all(finiteness[arm] == len(ids) * len(visits) for arm in matrices)
    output = sprint / "outputs/bpd-dev"
    output.mkdir(exist_ok=True)
    target = output / "token-ids.npz"
    stable_target = output / "token-ids-stable.npz"
    write_bank(target, ids, visits, matrices)
    write_bank(stable_target, ids, visits, stable_matrices)
    stable_membership_change = {
        arm: int(np.any(np.sort(array, axis=-1) != np.sort(stable_matrices[arm], axis=-1), axis=-1).sum())
        for arm, array in matrices.items()
    }
    ties = output / "topk-cutoff-ties.jsonl"
    tie_data = b"".join((json.dumps(row, separators=(",", ":")) + "\n").encode() for row in tie_rows)
    if ties.exists():
        assert ties.read_bytes() == tie_data
    else:
        ties.write_bytes(tie_data)
    assertions = dict(ranked_vocabulary=VOCAB, finite_full_vocabulary_rows_by_arm=dict(finiteness),
                      finite_input_values=states.size, all_rank_arrays_valid=True,
                      label_fields_read=[])
    receipt = {
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "peak_cuda_bytes_since_head_loaded": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__), "wall_seconds": time.perf_counter() - started, "batch_size": batch_size,
        "native_sha256": MODEL_SHA, "preflight_sha256": sha(preflight_path),
        "sources": source, "scorer_sha256": sha(Path(__file__)),
        "fit_formula_sha256": preflight["fit_formula_sha256"],
        "translation_source_sha256": preflight["translation_source_sha256"],
        "capture_sha256": capture_sha, "capture_receipt_sha256": sha(capture_receipt),
        "capture_shape": list(states.shape), "capture_dtype": str(states.dtype),
        "capture_coordinate": "final designated prompt position, pre-layer single residual entering physical layer 11 or 17; NDIF",
        "capture_ids_sha256": hashlib.sha256(json.dumps(ids.tolist(), separators=(",", ":")).encode()).hexdigest(),
        "visits": list(VISITS), "npz_sha256": sha(target), "arm_names": sorted(matrices),
        "controls": {PRIOR: "activation-dependent x plus fixed per-pass mean training residual correction; supervised-prior control"},
        "excluded": {"ladder/L1": "singleton native coda requires model execution; absent from the frozen residual-readout family",
                     "prior_only": "would score the fixed training-derived correction without the live activation; unavailable and ineligible"},
        "arithmetic": "FP32 frozen translation, BF16 input to native RMS norm (FP32 calculation, BF16 normalized output), BF16 linear head, float32-cast logits",
        "topk": "torch.topk(10) on float32 logits, as in supplied contest runner; PyTorch does not specify tied-index order",
        "stable_tie_diagnostic": {
            "file": stable_target.name, "sha256": sha(stable_target),
            "policy": "descending score, ascending token ID for exactly equal scores; diagnostic only",
            "top10_membership_change_rows_by_arm": stable_membership_change,
        },
        "cutoff_ties": {"file": ties.name, "sha256": sha(ties), "rows": len(tie_rows),
                        "ambiguous_boundary_rows_by_arm": dict(ambiguous_counts),
                        "any_adjacent_equal_score_within_top10_rows_by_arm": dict(inside_counts)},
        "assertions": assertions,
    }
    dump(output / "token-ids-receipt.json", receipt)
    print(f"Saved {len(matrices)} arms, {len(tie_rows)} cutoff ties, device {device}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sprint", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("--shard", type=Path, default=Path("D:/models/inkling-2-mini/model-00001-of-00001.safetensors"))
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    sprint, old = args.sprint.resolve(), args.old.resolve()
    torch.set_num_threads(4)
    if args.prepare:
        prepare(sprint, old, args.shard)
    else:
        assert args.device != "cuda" or torch.cuda.is_available(), "CUDA requires the installed CUDA Torch environment"
        if args.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
        capture = args.capture or sprint / "work/bpd-dev/captures.npz"
        score(sprint, old, args.shard, capture, torch.device(args.device), args.batch_size)
