"""Bind the frozen hybrid scorer to the single-request replicate paths."""
import argparse
import importlib.util
from pathlib import Path


def run(sprint, old, shard):
    original = sprint / "outputs/bpd-hybrid"
    destination = original / "replicate"
    source = sprint / "work/bpd-hybrid-gpu/hybrid.py"
    capture = sprint / "work/bpd-hybrid-replicate/captures.npz"
    outputs = ("hybrid-ids.npz", "hybrid-ids-receipt.json", "hybrid-ids.tmp", "binding.json")
    destination.mkdir(exist_ok=True)
    assert not any((destination / name).exists() for name in outputs), "Replicate artifacts already exist"
    spec = importlib.util.spec_from_file_location("frozen_hybrid", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_receipt = original / "hybrid-ids-receipt.json"
    prior = module.read(original_receipt)
    source_hash = module.sha(source)
    assert prior["scorer_sha256"] == source_hash
    original_hashes = {name: module.sha(original / name) for name in outputs[:2]}
    original_save_bank = module.save_bank

    def save_replicate(path, *args):
        assert path == original
        return original_save_bank(destination, *args)

    module.save_bank = save_replicate
    assert module.torch.cuda.is_available()
    module.torch.set_num_threads(4)
    module.score(sprint, old, shard, capture)
    after = module.read(destination / "hybrid-ids-receipt.json")
    assert source_hash == module.sha(source) == after["scorer_sha256"]
    assert all(module.sha(original / name) == digest for name, digest in original_hashes.items())
    module.write_json(destination / "binding.json", {
        "scorer_path": source.relative_to(sprint).as_posix(),
        "scorer_sha256_original_and_replicate": source_hash,
        "wrapper_path": Path(__file__).resolve().relative_to(sprint).as_posix(),
        "wrapper_sha256": module.sha(Path(__file__)),
        "input_capture": capture.relative_to(sprint).as_posix(),
        "output_directory": destination.relative_to(sprint).as_posix(),
        "input_capture_sha256": after["input_capture_sha256"],
        "output_npz_sha256": after["output_npz_sha256"],
        "original_output_hashes_unchanged": original_hashes,
        "binding": "Passed replicate capture path to frozen score; redirected the original save_bank call to the replicate directory.",
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sprint", type=Path)
    p.add_argument("old", type=Path)
    p.add_argument("--shard", type=Path, default=Path("D:/models/inkling-2-mini/model-00001-of-00001.safetensors"))
    a = p.parse_args()
    run(a.sprint.resolve(), a.old.resolve(), a.shard)
