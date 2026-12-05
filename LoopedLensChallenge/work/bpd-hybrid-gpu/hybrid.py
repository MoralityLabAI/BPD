"""Export fixed same-visit CUDA probability mixtures on development captures."""
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import torch
from safetensors.torch import load_file

VOCAB = 200058
TOP = 10
BLEND_VISITS = (17, 29, 41)
REFERENCE_VISITS = (12, 17, 24, 29, 36, 41, 42, 44, 46, 47)
MODES = ("L5", "L6")
MODEL_SHA = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_captures(path):
    capture_sha = sha(path)
    with np.load(path, allow_pickle=False) as capture:
        ids = capture["ids"]
        blend_visits = capture["blend_visits"]
        visits = capture["visits"]
        states = capture["states"]
        coda = capture["coda_logits"]
        reference = capture["reference_ids"]
    assert sha(path) == capture_sha
    assert ids.shape == (72,) and ids.dtype.kind in ("U", "S")
    assert len(set(ids.tolist())) == 72 and np.all(ids.astype(str) != "")
    assert blend_visits.shape == (3,) and np.issubdtype(blend_visits.dtype, np.integer)
    assert tuple(blend_visits) == BLEND_VISITS
    assert visits.shape == (10,) and np.issubdtype(visits.dtype, np.integer)
    assert tuple(visits) == REFERENCE_VISITS
    assert states.shape == (72, 3, 2304) and states.dtype == np.float32 and np.isfinite(states).all()
    assert np.linalg.norm(states, axis=-1).min() > 0
    assert coda.shape == (72, 3, VOCAB) and coda.dtype in (np.dtype("uint16"), np.dtype("float32"))
    assert reference.shape == (72, 10, TOP) and np.issubdtype(reference.dtype, np.integer)
    assert (reference >= 0).all()
    assert (np.diff(np.sort(reference, axis=-1), axis=-1) > 0).all()
    return ids, visits, states, coda, reference, capture_sha


def bpd_states(state, x, visit_idx):
    activity = x @ state["bpd.bridge.W"] + state["bpd.bridge.b"][0]
    centered = activity - state[f"bpd.square_center.{visit_idx}"]
    features = {"L5": activity, "L6": torch.cat((activity, centered.square()))}
    return {mode: x + (feat @ state[f"bpd.{mode}.{visit_idx}.W"] +
                       state[f"bpd.{mode}.{visit_idx}.b"][0]) for mode, feat in features.items()}


def native_head(hidden, w_norm, head):
    raw = hidden.to(torch.bfloat16)
    state = raw.float()
    state = state * torch.rsqrt(state.square().mean() + 1e-6)
    return torch.nn.functional.linear((w_norm * state).to(raw.dtype), head).float()


def save_bank(output, ids, visits, reference, arrays, scored_slots):
    unchanged = [i for i in range(len(visits)) if i not in scored_slots]
    assert len(unchanged) == 7
    for arr in arrays.values():
        assert arr.dtype == reference.dtype
        assert np.ascontiguousarray(arr[:, unchanged]).tobytes() == np.ascontiguousarray(reference[:, unchanged]).tobytes()
        assert (arr[:, scored_slots] >= 0).all() and (arr[:, scored_slots] < VOCAB).all()
        assert (np.diff(np.sort(arr, axis=-1), axis=-1) > 0).all()
    target = output / "hybrid-ids.npz"
    temp = output / "hybrid-ids.tmp"
    with temp.open("wb") as stream:
        np.savez_compressed(stream, ids=ids, visits=visits, reference=reference, **arrays)
    with np.load(temp, allow_pickle=False) as checked:
        assert set(checked.files) == {"ids", "visits", "reference", *arrays}
        assert checked["reference"].dtype == reference.dtype
        assert checked["reference"].tobytes() == reference.tobytes()
        for mode, arr in arrays.items():
            assert checked[mode].dtype == arr.dtype and checked[mode].tobytes() == arr.tobytes()
    temp.replace(target)
    return target, unchanged


@torch.inference_mode()
def score(sprint, old, shard, capture):
    started = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    preflight_path = sprint / "work/bpd-readout/preflight.json"
    preflight = read(preflight_path)
    assert preflight["native_sha256"] == MODEL_SHA
    stat = shard.stat()
    assert (stat.st_size, stat.st_mtime_ns) == (preflight["native_bytes"], preflight["native_mtime_ns"])
    fit_path = old / "outputs/BPD/mechinterp/bpd/experiments/inkling_loop_lens/lens_ladder/fit.py"
    assert sha(fit_path) == preflight["fit_formula_sha256"]
    fit = import_path("native_tensor_reader", fit_path)
    source = preflight["sources"]["ladder/layer17"]
    weight_path = old / source["file"]
    assert sha(weight_path) == source["sha256"]
    state = load_file(weight_path, device="cuda")
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all() for t in state.values())
    w_norm = fit.native_tensor(shard, "model.llm.norm.weight").to(device=device, dtype=torch.float32)
    head = fit.native_tensor(shard, "model.llm.unembed.weight")[:VOCAB].to(device)
    assert w_norm.shape == (2304,) and head.shape == (VOCAB, 2304) and head.dtype == torch.bfloat16
    ids, visits, states, coda, reference, capture_sha = load_captures(capture)
    slots = [int(np.flatnonzero(visits == visit)[0]) for visit in BLEND_VISITS]
    arrays = {name: reference.copy() for name in MODES}
    coda_parity, mix_changes = defaultdict(int), defaultdict(lambda: defaultdict(int))
    coda_parity_by_visit = defaultdict(lambda: defaultdict(int))
    mass_min, mass_max = float("inf"), 0.0
    finite_counts = defaultdict(int)
    print("Verified captures, layer-17 frozen weights, and native norm/head", flush=True)
    states = torch.from_numpy(states).to(device)
    if coda.dtype == np.uint16:
        coda = torch.from_numpy(coda).view(torch.bfloat16).to(device)
        coda_storage = "uint16 interpreted bit-for-bit as BF16, then FP32"
    else:
        coda = torch.from_numpy(coda).to(device)
        coda_storage = "native FP32 preserved without rounding"
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for visit_idx, (visit, reference_slot) in enumerate(zip(BLEND_VISITS, slots, strict=True)):
        visit_started = time.perf_counter()
        for root in range(len(ids)):
            x = states[root, visit_idx]
            coda_logit = coda[root, visit_idx].float()
            assert coda_logit.shape == (VOCAB,) and torch.isfinite(coda_logit).all()
            finite_counts["coda_logit_vectors"] += 1
            coda_top = coda_logit.topk(TOP).indices.tolist()
            original = reference[root, reference_slot].tolist()
            coda_parity["set_match"] += set(coda_top) == set(original)
            coda_parity["order_match"] += coda_top == original
            coda_parity["total"] += 1
            coda_parity_by_visit[visit]["set_match"] += set(coda_top) == set(original)
            coda_parity_by_visit[visit]["order_match"] += coda_top == original
            coda_parity_by_visit[visit]["total"] += 1
            coda_prob = torch.softmax(coda_logit, dim=0, dtype=torch.float32)
            for mode, adjusted in bpd_states(state, x, visit_idx).items():
                bpd_logit = native_head(adjusted, w_norm, head)
                assert bpd_logit.shape == (VOCAB,) and torch.isfinite(bpd_logit).all()
                finite_counts[f"{mode}_bpd_logit_vectors"] += 1
                bpd_prob = torch.softmax(bpd_logit, dim=0, dtype=torch.float32)
                mixed = 0.5 * coda_prob + 0.5 * bpd_prob
                assert mixed.shape == (VOCAB,) and mixed.dtype == torch.float32
                assert torch.isfinite(mixed).all()
                mass = float(mixed.sum())
                assert abs(mass - 1.0) < 2e-6, (mode, visit, root, mass)
                mass_min, mass_max = min(mass_min, mass), max(mass_max, mass)
                new_top = mixed.topk(TOP).indices.tolist()
                arrays[mode][root, reference_slot] = new_top
                finite_counts[f"{mode}_mixture_vectors"] += 1
                mix_changes[mode][visit] += set(new_top) != set(original)
        print(f"Scored both one-vector mixtures at visit {visit} in {time.perf_counter()-visit_started:.2f} s", flush=True)
    assert coda_parity["total"] == 216 and set(finite_counts.values()) == {216}
    target, unchanged = save_bank(sprint / "outputs/bpd-hybrid", ids, visits, reference, arrays, slots)
    receipt = {
        "input_capture_sha256": capture_sha, "output_npz_sha256": sha(target),
        "scorer_sha256": sha(Path(__file__)), "native_shard_sha256": MODEL_SHA,
        "verified_shard_preflight_sha256": sha(preflight_path), "native_tensor_loader_sha256": sha(fit_path),
        "layer17_frozen_fit": source,
        "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "wall_seconds": time.perf_counter() - started, "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "roots": len(ids), "visits": visits.tolist(), "blend_visits": list(BLEND_VISITS),
        "preserved_visits_byte_exact": visits[unchanged].tolist(),
        "vocabulary_size": VOCAB, "source_coda_storage": coda_storage,
        "reference_ids_at_or_above_unpadded_vocab": int((reference >= VOCAB).sum()),
        "bpd_operand": "individual pre-layer residual; one vector at a time through original FP32 L5 or L6 adjustment and checkpoint BF16 norm/head",
        "formula": "0.5 * softmax(coda_logits.float()) + 0.5 * softmax(bpd_logits.float()) over all 200058 IDs",
        "topk": "torch.topk(10) only after full-vocabulary probability mixing",
        "independence": "fixed L5 or L6 run independently for each root and blend visit; no other captured state or pass used in mixture",
        "labels_read": [], "finite_vector_counts": dict(finite_counts),
        "mixture_probability_mass_range": [mass_min, mass_max],
        "pure_coda_top10_vs_reference_at_blend_visits": dict(coda_parity),
        "pure_coda_top10_vs_reference_by_blend_visit": coda_parity_by_visit,
        "mixture_top10_membership_changes_vs_reference": mix_changes,
    }
    write_json(target.with_name("hybrid-ids-receipt.json"), receipt)
    print(f"Saved exact reference and both hybrid banks in {receipt['wall_seconds']:.2f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sprint", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--shard", type=Path, default=Path("D:/models/inkling-2-mini/model-00001-of-00001.safetensors"))
    args = parser.parse_args()
    sprint = args.sprint.resolve()
    capture = args.capture or sprint / "work/bpd-hybrid/captures.npz"
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    score(sprint, args.old.resolve(), args.shard, capture)
