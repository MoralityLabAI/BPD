"""Package one existing frozen lens for an official NDIF release."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import zipfile

import torch
from safetensors.torch import load_file, save_file

from frozen import EARLY, LATE

ARMS = ("ladder/bpd.L4", "ladder/bpd.L5", "ladder/bpd.L6",
        "acquisition/bpd-1", "acquisition/bpd-2")
CODE = ("main.py", "frozen.py", "entry_config.py", "lenses.py", "questions.py", "LICENSE")
MAX_ZIP = 200_000_000
OFFICIAL = "https://github.com/ndif-team/looped-lens-challenge"
STARTER_REVISION = "c595881e163230ac91a2503c9505d8c32b72a154"
BPD_ROOT = Path("outputs/BPD/mechinterp/bpd/experiments/inkling_loop_lens")
CHECKPOINT_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
TOKENIZER_SHA256 = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select(archive, arm):
    is_ladder = arm.startswith("ladder/")
    kind = arm.rsplit(".", 1)[-1]
    meta_dir = archive / ("lens_ladder" if is_ladder else "acquisition") / "evidence/fit"
    freeze = meta_dir / "freeze.json"
    meta = json.loads(freeze.read_bytes())
    assert meta["native_sha256"] == CHECKPOINT_SHA256 and meta["tokenizer_sha256"] == TOKENIZER_SHA256
    paths = ([meta_dir / f"layer{layer}.safetensors" for layer in (11, 17)] if is_ladder
             else [meta_dir / (arm.split("/")[1] + ".safetensors")])
    result = {}
    sources = {}
    for path in paths:
        digest = sha(path)
        assert digest == meta["files"][path.name]
        sources[path.name] = digest
        data = load_file(path, device="cpu")
        if is_ladder:
            layer = int(path.stem[5:])
            bases = ["bpd.bridge"] + (["bpd.L4"] if kind == "L4"
                                     else [f"bpd.{kind}.{i}" for i in range(3)])
            keys = [base + "." + part for base in bases for part in ("W", "b")]
            if kind == "L6":
                keys.extend(f"bpd.square_center.{i}" for i in range(3))
            result.update({f"{layer}.{key}": data[key] for key in keys})
        else:
            keys = [f"{v}.{part}" for v in EARLY for part in ("xm", "ym", "basis", "dual")]
            result.update({key: data[key] for key in keys})
    assert all(t.dtype == torch.float32 and torch.isfinite(t).all().item() for t in result.values())
    return result, sources, sha(freeze), paths


def build(args):
    own = Path(__file__).resolve().parent
    sprint = next(p for p in own.parents if (p / "outputs/submission/main.py").is_file())
    archive = args.previous.resolve() / BPD_ROOT
    out = args.out.resolve()
    if bool(args.hub_repo) != bool(args.hub_revision):
        raise ValueError("Provide both Hugging Face repository and revision or leave both unset for staged local packaging.")
    if args.hub_repo and not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.hub_repo):
        raise ValueError("invalid Hugging Face model repository")
    if args.hub_revision and not re.fullmatch(r"[0-9a-f]{40}", args.hub_revision):
        raise ValueError("Hugging Face revision must be an immutable 40-character commit")

    state, input_hashes, freeze_hash, paths = select(archive, args.arm)
    baseline = sprint / "outputs/submission"
    incumbent = json.loads((sprint / "outputs/submission-hashes.json").read_bytes())
    for name in ("lenses.py", "questions.py", "LICENSE"):
        assert sha(baseline / name) == incumbent["files_sha256"][name]
    out.mkdir(parents=True, exist_ok=False)
    entry = out / "submission"
    artifact = out / "weights"
    entry.mkdir()
    artifact.mkdir()
    name = "weights.safetensors"
    weights = artifact / name
    save_file(dict(sorted(state.items())), str(weights))
    drop_file = load_file(weights, device="cpu")
    assert set(drop_file) == set(state)
    assert all(torch.equal(drop_file[key], state[key]) for key in state)
    checksum = sha(weights)
    for source in ("main.py", "frozen.py"):
        shutil.copyfile(own / source, entry / source)
    for source in ("lenses.py", "questions.py", "LICENSE"):
        shutil.copyfile(baseline / source, entry / source)
    shutil.copyfile(archive / "lens_ladder/evidence/fit/LICENSE", artifact / "LICENSE")
    (artifact / "README.md").write_text(
        "# Frozen Inkling readout weights\n\n"
        f"Selected arm `{args.arm}`. The float32 tensors reproduce the frozen local research readout. "
        "The fitting activations came from Thinking Machines Lab’s Inkling-2-Mini. "
        "See the included Apache 2.0 license and the adjacent release receipt. "
        "[Inkling-2-Mini model page](https://huggingface.co/thinkingmachines/Inkling-2-Mini)\n",
        encoding="utf-8",
    )
    config = dict(ARM=args.arm, HUB_REPO=args.hub_repo, HUB_REVISION=args.hub_revision,
                  WEIGHT_NAME=name, WEIGHT_SHA256=checksum)
    (entry / "entry_config.py").write_text("".join(f"{k} = {v!r}\n" for k, v in config.items()), encoding="utf-8")
    files = {n: sha(entry / n) for n in CODE}
    for source in entry.glob("*.py"):
        compile(source.read_bytes(), str(source), "exec")
    release = out / "entry.zip"
    with zipfile.ZipFile(release, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        for n in sorted(CODE):
            meta = zipfile.ZipInfo(n, (2026, 12, 5, 0, 0, 0))
            meta.compress_type = zipfile.ZIP_DEFLATED
            handle.writestr(meta, (entry / n).read_bytes())
    assert release.stat().st_size <= MAX_ZIP
    with zipfile.ZipFile(release) as handle:
        assert sorted(handle.namelist()) == sorted(CODE) and handle.testzip() is None
    receipt = dict(arm=args.arm, early_visits=EARLY, late_visits=LATE, head="native", maximum_top_tokens=10,
        zip_bytes=release.stat().st_size, zip_sha256=sha(release), code_files_sha256=files,
        weights_bytes=weights.stat().st_size, weights_format="safetensors FP32",
        weights_tensor_count=len(state), weights_sha256=checksum,
        source_checksums=input_hashes, source_freeze_sha256=freeze_hash,
        source_file_bytes={p.name: p.stat().st_size for p in paths},
        weights_transport="Hugging Face fetched server-side once per NDIF request",
        hub_repository=args.hub_repo, hub_revision=args.hub_revision,
        remote_eligible_configuration=bool(args.hub_repo), remote_qualification="pending",
        official_repository=OFFICIAL, official_source_commit=STARTER_REVISION,
        official_max_zip_bytes=MAX_ZIP, official_max_runtime_minutes=60,
        checkpoint_sha256=CHECKPOINT_SHA256, tokenizer_sha256=TOKENIZER_SHA256)
    (out / "release-receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
    print(args.arm, weights.stat().st_size, release.stat().st_size, checksum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hub-repo", default="")
    parser.add_argument("--hub-revision", default="")
    build(parser.parse_args())


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
